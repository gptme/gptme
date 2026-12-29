import copy
import logging
import os
import sys
import threading
import time
from collections.abc import Callable, Generator, Iterable
from contextlib import ExitStack
from contextvars import ContextVar
from pathlib import Path
from typing import cast

from .codeblock import find_unterminated_heredocs
from .commands import append_cli_resume_prompt, execute_cmd, is_resume_only_prompt
from .config import ChatConfig, get_config, require_workspace_exists
from .constants import (
    DECLINED_CONTENT,
    INTERRUPT_CONTENT,
    LLM_REQUEST_FAILED_PREFIX,
    MAX_MESSAGE_LENGTH,
    MAX_PROMPT_QUEUE_SIZE,
    MAX_STEPS_STOP_PREFIX,
)
from .constants import prompt_user as prompt_user_styled
from .hooks import HookType, StopPropagation, trigger_hook
from .init import init
from .llm import (
    EmptyStreamError,
    is_llm_reply_error,
    reply,
)
from .llm.credential_errors import describe_provider_failure
from .llm.models import get_default_model, get_model
from .llm.partial_reply import save_partial_reply
from .logmanager import Log, LogManager, prepare_messages
from .message import (
    Message,
    MessageMetadata,
    MessageTimings,
    get_output_format,
    is_other_run_msg,
    is_output_json,
    is_output_quiet,
    len_tokens,
    set_output_format,
    turn_messages,
)
from .prompt_queue import drain_prompt_queue, park_prompts
from .telemetry import set_conversation_context, trace_function
from .tools import (
    ToolFormat,
    ToolSpec,
    ToolUse,
    execute_msg,
    get_native_tools,
    get_tool_format,
    has_tool,
)
from .tools._url_safety import set_session_allow_hosts
from .tools.base import unanswered_call_ids
from .tools.complete import (
    SessionCompleteException,
    answered_auto_reply_nudge,
    is_turn_end_marker,
)
from .util import console, path_with_tilde
from .util.auto_naming import MAX_ASSISTANT_MSGS_FOR_NAMING, try_auto_name
from .util.content import is_message_command
from .util.context import include_paths
from .util.context_measurement import anchor_context_usage, input_log_digest
from .util.cost import log_costs
from .util.cost_display import print_inline_cost
from .util.interrupt import clear_interruptible, set_interruptible
from .util.piped_prompt import fit_piped_input
from .util.program_status import (
    mark_turn_cancelled,
    mark_turn_done,
    session_status,
    turn_start,
    turn_status,
)
from .util.reduce import ContextLimitError
from .util.sound import print_bell
from .util.terminal import flush_stdin, set_current_conv_name, terminal_state_title
from .util.turn_state import has_pending_tooluse as _has_pending_tooluse
from .util.turn_state import mid_turn_hook_msg
from .util.unrun_results import correction_after_step

logger = logging.getLogger(__name__)

# logdir -> in-flight auto-naming thread (see the naming block in step loop)
_naming_threads: dict[Path, threading.Thread] = {}
_naming_threads_lock = threading.Lock()

# After Ctrl-C, deliver idle notifications without auto-continuing until the
# user submits a real prompt. Matches TUI interrupt suppression.
_idle_autowake_blocked: ContextVar[bool] = ContextVar(
    "idle_autowake_blocked", default=False
)


# True while a non-interactive chat loop runs; step() uses it to decide whether
# an empty reply after a tool result may end the session (see below).
_headless_run: ContextVar[bool] = ContextVar("headless_run", default=False)


def _empty_reply_ends_turn(
    messages: list[Message], output_schema: type | None = None, arrived: bool = False
) -> bool:
    """Whether an empty reply right now ends this turn: headless, or if it `arrived`.

    Models answer a last tool result (or an auto-reply nudge) with an empty
    message, and a replay repeats it until the run fails (#7024). Without
    `complete` the run ends; with it auto_reply_hook treats the hidden marker as
    a reply without tools, so no empty assistant turn is kept (#4222). An
    `output_schema` request stays an error: an empty reply cannot satisfy it.
    """
    if not (arrived or _headless_run.get()) or output_schema is not None:
        return False
    if answered_auto_reply_nudge(messages):
        return True
    if not messages or messages[-1].role != "system":
        return False
    # Only this turn's tool results count: a newer user prompt (even one
    # followed by a STEP_PRE notice) is owed a real answer.
    saw_tool_step = False
    for msg in reversed(messages):
        if msg.role == "user":
            # A compaction checkpoint request whose replies so far were all
            # tool steps still owes its written checkpoint: ending here would
            # skip applying it and resuming the interrupted task.
            return saw_tool_step and "compaction_checkpoint_view" not in (
                msg.metadata or {}
            )
        if msg.role == "assistant":
            if not any(True for _ in ToolUse.iter_from_content(msg.content)):
                # The last reply has no tool call (nothing ran since), or an
                # earlier tool-free reply already answered the last prompt.
                return saw_tool_step
            saw_tool_step = True
    return saw_tool_step


class IdleNotificationWake:
    """Idle prompt released to deliver child/watch events; not user input."""


def _start_auto_naming_thread(
    logdir: Path,
    chat_config: ChatConfig,
    messages: list[Message],
    model: str,
    on_named: Callable[[str], None] | None = None,
) -> None:
    """Start at most one auto-naming worker for *logdir*."""

    def _run() -> None:
        try:
            name = try_auto_name(chat_config, messages, model)
            if name and on_named is not None:
                try:
                    on_named(name)
                except Exception:
                    logger.debug("auto-naming callback failed", exc_info=True)
        finally:
            with _naming_threads_lock:
                if _naming_threads.get(logdir) is threading.current_thread():
                    del _naming_threads[logdir]

    with _naming_threads_lock:
        if logdir in _naming_threads:
            return
        thread = threading.Thread(target=_run, daemon=True)
        _naming_threads[logdir] = thread
        try:
            thread.start()
        except Exception:
            del _naming_threads[logdir]
            raise


def maybe_start_auto_naming(
    logdir: Path,
    messages: list[Message],
    on_named: Callable[[str], None] | None = None,
) -> None:
    """Auto-name the conversation in the background, if it is time to.

    Shared by the CLI chat loop and the TUI; call after each step. The naming
    itself is :func:`gptme.util.auto_naming.try_auto_name`. Pre-checks the
    assistant count so no thread is spawned (or config read) once the naming
    window (``MAX_ASSISTANT_MSGS_FOR_NAMING``) has closed. *on_named* gets the
    new name, on the naming thread.
    """
    current_model = get_default_model()
    assistant_count = sum(1 for m in messages if m.role == "assistant")
    if not current_model or not 1 <= assistant_count <= MAX_ASSISTANT_MSGS_FOR_NAMING:
        return
    chat_config = ChatConfig.from_logdir(logdir)
    # One naming call per conversation: the thread runs across several loop
    # iterations (each tool step re-enters here), so without this guard every
    # step before the first name lands spawns another thread and the log shows
    # three "Auto-generated conversation name" lines for one conversation.
    if chat_config.name:
        return
    _start_auto_naming_thread(
        logdir,
        chat_config,
        copy.deepcopy(messages),
        current_model.full,
        on_named,
    )


# Store an immutable int. copy_context() (server/TUI/ACP step threads) copies
# the binding, not the value: a list would be shared by reference and a child
# step() would mutate the parent's running total. Rebinding via .set() keeps
# each context isolated while still letting every step() in the same context
# contribute to one total.
_session_tokens: ContextVar[int | None] = ContextVar("session_tokens", default=None)


def _reset_token_accumulator() -> None:
    _session_tokens.set(0)


def _get_session_tokens() -> int:
    """Return the running total for the current chat context."""
    return _session_tokens.get() or 0


def _log_token_usage(msgs: list[Message], msg_response: Message, model: str) -> None:
    """Print running token totals after each LLM call (enabled by GPTME_TRACK_TOKENS)."""
    try:
        # Resolve once from the caller-supplied name (alias or full). Tokenizer
        # and context metadata then share that ModelMeta; passing .full back
        # into get_model() is the lookup 48225d823 avoided.
        resolved = get_model(model)
        n_in = len_tokens(msgs, resolved.full)
        n_out = len_tokens(msg_response, resolved.full)
        context_limit = resolved.context
        n_used = n_in + n_out
        session_tokens = (_session_tokens.get() or 0) + n_used
        _session_tokens.set(session_tokens)

        # Occupancy is input+output: output tokens also consume the context
        # window, so an n_in-only percentage understates how close we are to
        # the limit (and to overflow on the next turn).
        context_display = f"{context_limit:,}" if context_limit else "unknown"
        pct_display = (
            f" ({100.0 * n_used / context_limit:.1f}%)" if context_limit else ""
        )
        print(
            f"[track-tokens] context: {n_used:,} / {context_display}{pct_display} | "
            f"+{n_out:,} out | session total: {session_tokens:,}",
            file=sys.stderr,
            flush=True,
        )
    except Exception as e:
        # Informational only — never crash the main chat loop over token display.
        # KeyboardInterrupt/SystemExit are BaseException and still propagate.
        logger.warning("track-tokens failed: %s", e)


def _leading_system_messages(msgs: Iterable[Message]) -> list[Message]:
    """Return the leading contiguous run of system messages."""
    leading: list[Message] = []
    for msg in msgs:
        if msg.role != "system":
            break
        leading.append(msg)
    return leading


def _apply_resume_msgs(manager: LogManager, resume_msgs: list[Message]) -> None:
    """Append prompt messages that must take effect when resuming an existing log.

    ``initial_msgs`` only seeds a *new* log — ``LogManager.load`` keeps the
    persisted history when one exists — so a message meant to be (re-)applied on
    resume (e.g. an agent profile) would be discarded.

    Messages are keyed by ``resume_key`` metadata, never by content substring:
    substring matching over the whole log let any user or assistant message that
    merely quoted the marker suppress the prompt, and a profile edit kept the
    stale copy.  A message already embedded in the persisted startup prompt is
    left alone — re-applying it would duplicate the profile captured at
    conversation creation.

    The message is appended (preserving chronology and dual-writing to any
    restored compacted view), and ``prepare_messages`` hoists the newest message
    per key into the leading system block so it keeps system authority.
    """
    if not resume_msgs:
        return

    for msg in resume_msgs:
        key = msg.metadata.get("resume_key") if msg.metadata else None
        content = msg.content if isinstance(msg.content, str) else ""

        latest = next(
            (
                m
                for m in reversed(list(manager.log))
                if key
                and m.metadata
                and m.metadata.get("resume_key") == key
                and not is_other_run_msg(m)
            ),
            None,
        )
        if latest is not None and latest.content == content:
            continue

        # Already part of the persisted startup prompt (exact match only)?
        # Substring matching is intentionally avoided: a profile edit that
        # shortens the system_prompt to text contained in the old startup
        # prompt would never be re-applied, silently leaving a stale profile
        # in effect.  Embedded copies (profile text inside a larger block) are
        # stripped by _hoist_resume_msgs so the provider receives only the
        # newest standalone copy; here we only skip appending when the startup
        # message IS the profile exactly, meaning the profile was already
        # captured at conversation creation and has not changed.
        if content and any(
            isinstance(m.content, str) and m.content == content
            for m in _leading_system_messages(manager.log)
        ):
            continue

        manager.append(msg)


@trace_function(name="chat.main", attributes={"component": "chat"})
def chat(
    prompt_msgs: list[Message],
    initial_msgs: list[Message],
    logdir: Path,
    workspace: Path,
    model: str | None,
    stream: bool = True,
    no_confirm: bool = False,
    interactive: bool = True,
    show_hidden: bool = False,
    tool_allowlist: list[str] | None = None,
    tool_format: ToolFormat | None = None,
    output_schema: type | None = None,
    output_format: str = "text",
    resume_msgs: list[Message] | None = None,
    stop_on_answer: bool = False,
    piped_input: str | None = None,
) -> bool:
    """
    Run the chat loop. Returns True if a non-interactive run was interrupted.

    prompt_msgs: list of messages to execute in sequence.
    initial_msgs: list of history messages.
    workspace: path to workspace directory.
    resume_msgs: messages to (re-)apply when resuming an existing conversation,
        e.g. a runtime-config-derived prompt that would otherwise be discarded
        because ``initial_msgs`` only seeds a new log. Applied idempotently by
        ``resume_key`` metadata (see ``_apply_resume_msgs``).

    Callable from other modules.
    """
    # Save the previous token accumulator so nested chat() calls (inline subagents)
    # restore the outer chat's running total on return.  The actual reset is
    # deferred to inside the try block so the finally clause always runs to
    # restore _prev_tokens even if pre-try setup code raises an exception.
    _prev_tokens = _session_tokens.get()

    # Set initial terminal title with conversation name
    conv_name = logdir.name
    set_current_conv_name(conv_name)

    # Set conversation context for telemetry
    # This propagates to all spans in this conversation
    set_conversation_context(conversation_id=conv_name)

    # tool_format should already be resolved by this point
    assert tool_format is not None, (
        "tool_format should be resolved before calling chat()"
    )

    # Apply output format (must happen before any rendering).
    # Save the caller's format so nested chat() calls (inline subagents) can
    # restore it on exit instead of unconditionally resetting to "text".
    _prev_output_format = get_output_format()
    skill_lifecycle = ExitStack()
    idle_block_token = _idle_autowake_blocked.set(False)
    try:
        # Reset here (inside try) so the finally clause always restores
        # _prev_tokens if any setup code above raises before reaching this point.
        _reset_token_accumulator()
        set_output_format(output_format)
        skill_lifecycle.enter_context(session_status())
        if interactive:
            from .util.prompt import idle_prompt_scope

            skill_lifecycle.enter_context(idle_prompt_scope())

        # init
        # Mode detection for confirmation hooks is now handled inside init_hooks()
        init(model, interactive, tool_allowlist, tool_format, no_confirm)

        # Apply session-level host allowlist for web tools (if configured)
        chat_config = get_config().chat
        if chat_config is not None:
            set_session_allow_hosts(chat_config.allow_hosts)

        # Trigger session start hooks
        if session_start_msgs := trigger_hook(
            HookType.SESSION_START,
            logdir=logdir,
            workspace=workspace,
            initial_msgs=initial_msgs,
        ):
            # Process any messages from session start hooks
            for hook_msg in session_start_msgs:
                initial_msgs = initial_msgs + [hook_msg]

        default_model = get_default_model()
        # Only require default_model if no explicit model was passed
        # Use nested if/else for proper mypy type narrowing
        if model is None:
            if default_model is None:
                raise ValueError("No model loaded and no model specified")
            model_to_use = default_model.full
        else:
            model_to_use = model
        modelmeta = get_model(model_to_use)
        if not modelmeta.supports_streaming and stream:
            logger.info(
                "Disabled streaming for '%s/%s' model (not supported)",
                modelmeta.provider,
                modelmeta.model,
            )
            stream = False

        if not is_output_json() and not is_output_quiet():
            console.log(f"Using logdir: {path_with_tilde(logdir)}")
        manager = LogManager.load(logdir, initial_msgs=initial_msgs, create=True)
        # Repair before resume injections: a user-role injection would hide
        # the trailing unanswered assistant call from recovery. History replay
        # below displays the repair, so do not also print it while appending.
        _close_interrupted_tool_calls(manager, quiet=True)

        # ``initial_msgs`` is ignored when the log already has history, so
        # resume-only injections (e.g. a re-applied agent profile) must be
        # applied after load to actually reach the model.
        _apply_resume_msgs(manager, resume_msgs or [])
        if tool_format:
            append_cli_resume_prompt(manager, model=model, tool_format=tool_format)

        from .lessons.skill_events import skill_session

        skill_lifecycle.enter_context(skill_session(logdir))

        # Note: todo replay is now handled via SESSION_START hook

        # Initialize workspace
        if not is_output_json() and not is_output_quiet():
            console.log(f"Using workspace: {path_with_tilde(workspace)}")
        require_workspace_exists(workspace)
        os.chdir(workspace)

        # print log (suppressed in JSON output mode and in quiet mode)
        if not is_output_json() and not is_output_quiet():
            # only draw a separator if any past messages were actually shown
            if manager.log.print(show_hidden=show_hidden):
                console.rule("[dim]past messages[/]", style="dim")

        # Note: todo replay is now handled via SESSION_START hook
        # Note: Confirmation is now handled within ToolUse.execute() using the hook system,
        # so we no longer need to create and pass confirm_func.

        # Clear any stale prompt-queue-closed sentinel from a previous run.
        # Planner-mode subagents reuse the same logdir (same agent_id); the
        # sentinel from a prior run would otherwise falsely block steering of
        # the new run even though subagent_steer()'s started_at guard already
        # handles this — belt-and-suspenders cleanup at the start of each run.
        if logdir is not None:
            (logdir / "prompt-queue-closed").unlink(missing_ok=True)

        # Convert prompt_msgs to a queue for unified handling
        prompt_queue = fit_piped_input(
            list(prompt_msgs), piped_input, logdir, modelmeta
        )

        interrupted = _run_chat_loop(
            manager,
            prompt_queue,
            stream,
            tool_format=tool_format,
            model=None,  # Pass None to allow dynamic model switching via /model command
            interactive=interactive,
            no_confirm=no_confirm,
            logdir=logdir,
            output_schema=output_schema,
            stop_on_answer=stop_on_answer,
        )
        # Includes session-end hook messages. A successful return is the
        # acknowledgement; previously streamed tokens are only provisional.
        manager.write(sync=True)
        return interrupted
    except SessionCompleteException as e:
        # Trigger session end hooks
        if session_end_msgs := trigger_hook(
            HookType.SESSION_END, logdir=logdir, manager=manager
        ):
            for msg in session_end_msgs:
                manager.append(msg)
        manager.write(sync=True)
        if not is_output_json() and not is_output_quiet():
            console.log(f"Autonomous mode: {e}. Exiting.")
    finally:
        skill_lifecycle.close()
        # Safety-net sentinel write for exit paths not handled at the break/raise
        # points inside _run_chat_loop. touch() is idempotent.
        if logdir is not None:
            (logdir / "prompt-queue-closed").touch()
        # Restore the caller's format so nested chat() calls (inline subagents)
        # don't clobber the parent's JSON mode when they exit.
        set_output_format(_prev_output_format)
        # Restore the outer chat's token accumulator so same-context nested
        # chat() calls don't corrupt the parent's running total.
        # Thread-mode subagents start with a fresh contextvars context, so
        # their totals are already isolated; folding inner into parent here
        # would not see the parent total across threads.
        _session_tokens.set(_prev_tokens)
        _idle_autowake_blocked.reset(idle_block_token)
    return False


def _run_chat_loop(
    manager,
    prompt_queue,
    stream,
    tool_format=None,
    model=None,
    interactive=True,
    no_confirm=False,
    logdir=None,
    output_schema=None,
    stop_on_answer: bool = False,
) -> bool:
    """Main chat loop - extracted to allow clean exception handling."""
    headless_token = _headless_run.set(not interactive)
    try:
        return _run_chat_loop_inner(
            manager,
            prompt_queue,
            stream,
            tool_format=tool_format,
            model=model,
            interactive=interactive,
            no_confirm=no_confirm,
            logdir=logdir,
            output_schema=output_schema,
            stop_on_answer=stop_on_answer,
        )
    finally:
        _headless_run.reset(headless_token)


def _run_chat_loop_inner(
    manager,
    prompt_queue,
    stream,
    tool_format=None,
    model=None,
    interactive=True,
    no_confirm=False,
    logdir=None,
    output_schema=None,
    stop_on_answer: bool = False,
) -> bool:
    # After an exhausted interactive provider failure, skip drain/consume until
    # the user submits a normal (non-command) message. Slash commands must not
    # immediately retry parked work under a fresh budget.
    hold_queued_prompts = False
    headless_interrupt = False  # stopped by Ctrl-C with no user: main exits 130
    parked_waiting = False
    # One bounded closing window per session for owned subagents still
    # running when a non-interactive prompt queue is exhausted.
    drain_window = _new_drain_window(interactive)
    while True:
        consume_queue = not hold_queued_prompts
        if consume_queue:
            _drain_external_prompt_queue(manager, prompt_queue)
        hold_queued_prompts = False
        msg: Message | None = None
        try:
            # Process next message (either from prompt queue or user input)
            if consume_queue and prompt_queue:
                msg = prompt_queue.pop(0)
                assert msg is not None, "prompt_queue contained None"
                msg = include_paths(msg, manager.workspace)
                manager.append(msg)

                if msg.role == "user" and execute_cmd(
                    msg, manager, report_errors=interactive
                ):
                    if parked_waiting:
                        hold_queued_prompts = True
                    continue

                if msg.role == "user":
                    _idle_autowake_blocked.set(False)
                    _trigger_turn_pre(manager)

                # Process the message and get response
                if _process_message_conversation(
                    manager,
                    stream,
                    tool_format,
                    model,
                    output_schema,
                    subagent_drain=drain_window.deadline is not None,
                ):
                    # A stopped response is not permission to keep waiting.
                    drain_window.closed = True
                    if _ended_on_user_interrupt(manager.log):
                        # As in the KeyboardInterrupt handler below: deliver
                        # queued prompts, then generate nothing more.
                        _flush_queued_prompts(manager, prompt_queue)
                        if not interactive:
                            # No user will speak again: stop before the exit drain.
                            headless_interrupt = True
                            break
                        hold_queued_prompts = True
                        parked_waiting = True
            else:
                # Get user input or exit if non-interactive
                if not interactive:
                    logger.debug("Non-interactive and exhausted prompts")
                    if _await_owned_subagents(manager, drain_window, prompt_queue):
                        # A child finished in the closing window: deliver it, permit
                        # one budgeted continuation, then go on to LOOP_CONTINUE.
                        if _deliver_idle_notifications(manager) and (
                            _process_message_conversation(
                                manager,
                                stream,
                                tool_format,
                                model,
                                output_schema,
                                subagent_drain=True,
                            )
                        ):
                            drain_window.closed = True
                            if _ended_on_user_interrupt(manager.log):
                                _flush_queued_prompts(manager, prompt_queue)
                                headless_interrupt = True
                                break
                    else:
                        if prompt_queue:
                            # Accepted steering interrupts the wait without
                            # closing or extending the fixed child window.
                            continue
                        _warn_unfinished_subagents(manager, drain_window)
                        # Write sentinel BEFORE the final drain so there is no window
                        # where a concurrent subagent_steer() can append after the
                        # top-of-loop drain but before the sentinel is visible. Any
                        # steer arriving after this touch() sees the sentinel and
                        # raises ValueError; any steer that arrived before it is
                        # caught by the drain below.
                        if logdir is not None:
                            (logdir / "prompt-queue-closed").touch()
                        _drain_external_prompt_queue(manager, prompt_queue)
                        if prompt_queue:
                            # A steer arrived in the window — keep the loop alive.
                            if logdir is not None:
                                (logdir / "prompt-queue-closed").unlink(missing_ok=True)
                            logger.debug(
                                "steer arrived at drain boundary, %d prompt(s) queued, continuing",
                                len(prompt_queue),
                            )
                            continue
                        break
                else:
                    if not consume_queue:
                        # Commands can mask the failure marker in the log, but
                        # they are not permission to restart provider generation.
                        user_input = _get_user_input(
                            manager.log,
                            manager.workspace,
                            force_prompt=True,
                            manager=manager,
                        )
                    else:
                        user_input = _get_user_input(
                            manager.log, manager.workspace, manager=manager
                        )
                    if isinstance(user_input, IdleNotificationWake):
                        if not consume_queue:
                            # Held after a provider failure: show notices, wait
                            # for a real prompt. Autowake is not permission to retry.
                            continue
                        interrupted = _process_message_conversation(
                            manager,
                            stream,
                            tool_format,
                            model,
                            output_schema,
                        )
                        if interrupted:
                            _idle_autowake_blocked.set(True)
                        if interrupted and parked_waiting:
                            hold_queued_prompts = True
                            continue
                        if parked_waiting:
                            _drain_external_prompt_queue(manager, prompt_queue)
                        parked_waiting = False
                    elif user_input is None:
                        # Either user wants to exit OR we should generate response directly
                        if not consume_queue or _should_prompt_for_input(
                            manager.log, manager
                        ):
                            # User wants to exit
                            break
                        # Don't prompt for input, generate response directly (crash recovery, etc.)
                        # Process existing log without adding new message
                        _process_message_conversation(
                            manager,
                            stream,
                            tool_format,
                            model,
                            output_schema,
                        )
                    else:
                        # Normal case: user provided input
                        msg = user_input
                        manager.append(msg)

                        if msg.role == "user" and execute_cmd(
                            msg, manager, from_user=True, report_errors=True
                        ):
                            if parked_waiting:
                                hold_queued_prompts = True
                            continue

                        # A real (non-command) prompt re-enables idle autowake.
                        _idle_autowake_blocked.set(False)
                        _trigger_turn_pre(manager)

                        # Process the message and get response
                        interrupted = _process_message_conversation(
                            manager,
                            stream,
                            tool_format,
                            model,
                            output_schema,
                        )
                        if interrupted and parked_waiting:
                            # Cancelling a resume is not permission to release held
                            # intent, including the in-memory parking fallback.
                            hold_queued_prompts = True
                            continue
                        # Restore older held work before LOOP_CONTINUE appends new
                        # messages, preserving the queue's pre-failure FIFO order.
                        if parked_waiting:
                            _drain_external_prompt_queue(manager, prompt_queue)
                        parked_waiting = False

            if not interactive and drain_window.closed:
                # Explicit stops must not restart generation through any hook.
                continue

            def child_ready_for_drain() -> bool:
                # Progress/foreign records cannot interrupt shell waiting. A
                # timely owned result yields back to the bounded admission path.
                from .tools.subagent.drain import has_owned_completion

                return (
                    manager.logdir is not None
                    and has_owned_completion(manager.logdir, manager.current_branch)
                    and drain_window.remaining() > 0
                )

            if not interactive and not prompt_queue:
                from .tools.shell_background import background_job_wait_hook

                for shell_notice in background_job_wait_hook(
                    manager,
                    interactive=False,
                    prompt_queue=prompt_queue,
                    subagent_notifications=child_ready_for_drain,
                ):
                    if isinstance(shell_notice, Message):
                        prompt_queue.append(shell_notice)
                if prompt_queue:
                    continue

            # Trigger LOOP_CONTINUE hooks to check if we should continue/exit
            # This handles auto-reply mechanism and other loop control logic
            if loop_msgs := trigger_hook(
                HookType.LOOP_CONTINUE,
                manager=manager,
                interactive=interactive,
                prompt_queue=prompt_queue,
                no_confirm=no_confirm,
                stop_on_answer=stop_on_answer,
                subagent_drain=not interactive and drain_window.deadline is not None,
                subagent_notifications=(
                    child_ready_for_drain
                    if not interactive and not prompt_queue
                    else True
                ),
            ):
                for msg in loop_msgs:
                    # Add hook-generated messages to prompt queue with size limit
                    if len(prompt_queue) >= MAX_PROMPT_QUEUE_SIZE:
                        logger.warning(
                            f"Prompt queue limit ({MAX_PROMPT_QUEUE_SIZE}) reached, "
                            "dropping message from hook"
                        )
                        break
                    prompt_queue.append(msg)
                    if not is_output_json() and not is_output_quiet():
                        console.log(f"[Loop control] {msg.content[:100]}...")
                continue  # Process the queued messages

        except SessionCompleteException as exc:
            from .tools.subagent.drain import DrainCancelled

            if isinstance(exc, DrainCancelled):
                # A consumed cancel control record must not be mistaken for
                # ordinary complete(), which permits chained prompts to run.
                if logdir is not None:
                    (logdir / "prompt-queue-closed").touch()
                raise
            # Queued turns and explicit user resumes share the same completion
            # boundary: complete finishes this prompt, not pending intent.
            # Write sentinel BEFORE draining so there is no window
            # where the queue file is gone but the sentinel is not yet
            # visible. A concurrent subagent_steer() in that gap would
            # otherwise falsely report success with no remaining drain point.
            if logdir is not None:
                (logdir / "prompt-queue-closed").touch()
            _drain_external_prompt_queue(manager, prompt_queue)
            if not prompt_queue:
                raise
            # More chained prompts remain — reopen steering and consume them.
            if logdir is not None:
                (logdir / "prompt-queue-closed").unlink(missing_ok=True)
            parked_waiting = False
            logger.debug(
                "complete called but %d chained prompts remain, continuing",
                len(prompt_queue),
            )
            continue
        except KeyboardInterrupt:
            if not is_output_json() and not is_output_quiet():
                console.log("Interrupted.")
            manager.append(Message("system", INTERRUPT_CONTENT))
            # Deliver queued prompts instead of dropping them; hold until the
            # user's next message.
            _flush_queued_prompts(manager, prompt_queue)
            _idle_autowake_blocked.set(True)
            # Signals end the closing window; teardown stays bounded.
            drain_window.closed = True
            if not interactive:
                # No next user message: stop before the exit drain, as above.
                headless_interrupt = True
                break
            hold_queued_prompts = True
            parked_waiting = True
            continue
        except Exception as e:
            # A failed LLM reply (provider outage or detected degeneration) must
            # not kill an interactive session: report it and hand control back
            # to the user, who can retry or switch model. Expected context-limit
            # failures during preparation are recoverable too. Other errors must
            # be tagged at the provider call inside `reply()` — tool/hook SDK
            # errors must not be swallowed. Non-interactive runs fail loudly.
            if not isinstance(e, ContextLimitError) and not is_llm_reply_error(e):
                raise
            # Park remaining intent before interactive continue or headless
            # raise so a later explicit resume can recover it. Consuming the
            # in-memory queue here would retry those prompts under a fresh
            # recovery budget while the provider is still failing.
            try:
                parked = _park_remaining_prompts(manager, prompt_queue, logdir)
            except OSError:
                logger.exception("Failed to park queued prompts after provider failure")
                parked = 0
            if not interactive:
                raise
            reason = describe_provider_failure(e)
            logger.error("%s %s", LLM_REQUEST_FAILED_PREFIX, reason)
            manager.append(Message("system", f"{LLM_REQUEST_FAILED_PREFIX} {reason}"))
            hold_queued_prompts = True
            parked_waiting = True
            if parked and not is_output_json() and not is_output_quiet():
                console.log(
                    f"[yellow]Held {parked} queued prompt(s) after provider "
                    "failure; they will run after your next message.[/yellow]"
                )
            elif prompt_queue and not is_output_json() and not is_output_quiet():
                console.log(
                    "[yellow]Could not save queued prompts; they remain held "
                    "in this session until your next message.[/yellow]"
                )
            continue

    # Trigger session end hooks when exiting normally
    if session_end_msgs := trigger_hook(
        HookType.SESSION_END, logdir=logdir, manager=manager
    ):
        for msg in session_end_msgs:
            manager.append(msg)
    return headless_interrupt


def _park_remaining_prompts(
    manager: LogManager,
    prompt_queue: list[Message],
    logdir: Path | None,
) -> int:
    """Persist remaining in-memory prompts so exhaustion does not discard them."""
    remaining = [message for message in prompt_queue if message is not None]
    if not remaining:
        return 0
    # Drain reads manager.logdir; park to the same path so resume can find it.
    target = getattr(manager, "logdir", None)
    if target is None:
        target = logdir
    if target is None:
        logger.warning(
            "Cannot park %d queued prompt(s) after provider failure: no logdir",
            len(remaining),
        )
        return 0
    parked = park_prompts(target, remaining)
    prompt_queue.clear()
    if parked:
        logger.info(
            "Parked %d queued prompt(s) after LLM request failure in %s",
            parked,
            target,
        )
    return parked


def _trigger_turn_pre(manager: LogManager) -> None:
    """Run turn.pre hooks as the start of the turn's working state.

    The turn is already being processed, so terminal consumers see it working
    while slow hooks run; _process_message_conversation reports its outcome.
    """
    with turn_start():
        turn_pre_msgs = trigger_hook(HookType.TURN_PRE, manager=manager)
    for hook_msg in turn_pre_msgs or []:
        manager.append(hook_msg)


def _flush_queued_prompts(manager: LogManager, prompt_queue: list[Message]) -> int:
    """Ctrl-C: deliver queued and durable prompts into the log without generating.

    Durable prompts are where steering and messages from other sessions land, so
    an interrupt must not drop them (#6370). They become ordinary user messages
    that the next turn sees; the caller holds generation until the user speaks.

    Slash commands are not prompts: appending one would feed the model the
    literal ``/commit`` as conversation text. They stay queued (durably when a
    logdir exists) and run through the normal consume path on the next turn.
    """
    _drain_external_prompt_queue(manager, prompt_queue)
    flushed = 0
    held: list[Message] = []
    for msg in prompt_queue:
        if msg is None or not str(msg.content).strip():
            continue
        if msg.role == "user" and is_message_command(msg.content):
            held.append(msg)
            continue
        manager.append(include_paths(msg, manager.workspace))
        flushed += 1
    prompt_queue.clear()
    if held:
        if manager.logdir is not None:
            requeued = park_prompts(manager.logdir, held, prepend=True)
            if requeued != len(held):
                logger.warning("Held only %d of %d commands", requeued, len(held))
        else:
            # No durable home: keep them in memory so the next consume runs them.
            prompt_queue.extend(held)
    if flushed:
        # The flushed user messages mask the original interrupt on reload.
        # Persist the stop after them too, so resume waits for real user input
        # rather than treating queued context as an unfinished user turn.
        manager.append(Message("system", INTERRUPT_CONTENT))
    return flushed


def _drain_external_prompt_queue(
    manager: LogManager, prompt_queue: list[Message]
) -> None:
    """Merge any durable queued prompts into the in-memory queue."""
    capacity = MAX_PROMPT_QUEUE_SIZE - len(prompt_queue)
    if capacity <= 0:
        return

    drained = drain_prompt_queue(
        manager.logdir, max_items=capacity, branch=manager.current_branch
    )
    if not drained:
        return

    prompt_queue.extend(drained)
    logger.info("Loaded %d queued prompt(s) for %s", len(drained), manager.logdir.name)


@turn_status(success_exceptions=(SessionCompleteException,))
def _process_message_conversation(
    manager: LogManager,
    stream: bool,
    tool_format: ToolFormat,
    model: str | None,
    output_schema: type | None = None,
    *,
    subagent_drain: bool = False,
) -> bool:
    """Process a message until no tools remain; return whether explicitly stopped.

    Note: Confirmation is now handled within ToolUse.execute() using the hook system.
    """
    from .tools.subagent.stop import stop_turn_subagents

    turn_started_at = time.time()
    interrupted = False
    max_steps: int | None = None
    max_steps_str = os.environ.get("GPTME_MAX_STEPS")
    if max_steps_str:
        try:
            max_steps = int(max_steps_str)
        except ValueError:
            logger.warning(
                f"Invalid GPTME_MAX_STEPS value: {max_steps_str!r}, ignoring"
            )
    step_count = 0
    # Set when a compaction checkpoint request is injected: records whether
    # the interrupted task still owed a model response, so the turn that
    # completes the checkpoint can resume it instead of stopping.
    checkpoint_followup = False
    persister = StepPersister(manager)

    while True:
        try:
            set_interruptible()

            # Trigger pre-process hooks (step.pre - before each step in a turn)
            if pre_msgs := trigger_hook(
                HookType.STEP_PRE,
                manager=manager,
                notification_branch=manager.current_branch,
                subagent_drain=subagent_drain,
            ):
                for msg in pre_msgs:
                    manager.append(msg)

            # Restore a saved checkpoint's follow-up before its response can
            # replace the request with a compacted view (including restarts
            # between the checkpoint's tool calls).
            from .tools.autocompact.hook import _pending_checkpoint_turn

            pending_checkpoint = _pending_checkpoint_turn(
                manager.log.messages, manager.current_view or ""
            )
            if pending_checkpoint is not None and pending_checkpoint[1] is None:
                checkpoint_followup = bool(
                    (manager.log.messages[pending_checkpoint[0]].metadata or {}).get(
                        "compaction_checkpoint_needs_continuation"
                    )
                )

            response_msgs = list(
                step(
                    manager.log,
                    stream,
                    # Read the live format each step: `/model` can switch it
                    # mid-session, and step() decides from it whether to send
                    # tool schemas (#5192 item 10).
                    tool_format=get_tool_format(),
                    workspace=manager.workspace,
                    model=model,
                    output_schema=output_schema,
                    # Persist the reply before tools run: thread-mode subagent
                    # transcripts are read live, and an interrupt mid-tool must
                    # not lose the step record.
                    on_before_tool_execution=persister.before_tools,
                    logdir=manager.logdir,
                )
            )
        except SessionCompleteException as exc:
            # A completion signal raised inside step() or by a STEP_PRE hook
            # must still run post-turn hooks (pre-commit checks, autocommit)
            # before the session ends. A failing hook must not replace the
            # completion signal — chat() would skip SESSION_END and report a
            # failed run instead of the intended budget stop.
            _finish_stopped_turn(manager, exc)
            raise
        except KeyboardInterrupt as interrupt:
            if not is_output_json() and not is_output_quiet():
                console.log("Interrupted during response generation.")
            save_partial_reply(manager, interrupt)
            if not _close_interrupted_tool_calls(manager):
                manager.append(Message("system", INTERRUPT_CONTENT))
            clear_interruptible()  # a second Ctrl-C must not cut the cleanup short
            stop_turn_subagents(manager, turn_started_at)
            interrupted = True
            _idle_autowake_blocked.set(True)
            break
        finally:
            clear_interruptible()

        command_consumed = False
        for response_msg in response_msgs:
            persister.append(response_msg)
            # run any user-commands, if msg is from user
            if response_msg.role == "user" and execute_cmd(response_msg, manager):
                command_consumed = True
                break
            # Show per-message cost if GPTME_SHOW_COST=1 (no-op otherwise)
            if response_msg.role == "assistant":
                print_inline_cost(response_msg)

        if command_consumed:
            break

        # step() ended the turn on an empty reply (see _empty_reply_ends_turn):
        # the last assistant message still holds the previous tool call, so
        # the runnable check below would otherwise generate again.
        if any(is_turn_end_marker(msg) for msg in response_msgs):
            break

        # Tool execution can consume Ctrl-C itself and yield paired results.
        # Stop before compaction or another generation, just as for a decline.
        ctrl_c_consumed = any(
            msg.role == "system"
            and not msg.call_id
            and (msg.metadata or {}).get("interrupt_marker") is True
            for msg in response_msgs
        )
        if ctrl_c_consumed or any(
            msg.content == DECLINED_CONTENT for msg in response_msgs
        ):
            if not is_output_json() and not is_output_quiet():
                console.log("Execution stopped, returning to prompt.")
            # Declining a call alone is not a stop: sub-agents keep working then.
            # A Ctrl-C in the same step is, whatever else the step declined.
            if ctrl_c_consumed:
                stop_turn_subagents(manager, turn_started_at)
            interrupted = True
            _idle_autowake_blocked.set(True)
            break

        # The reply and all tool results are now visible to step observers.
        try:
            for post_msg in trigger_hook(HookType.STEP_POST, manager=manager):
                manager.append(mid_turn_hook_msg(post_msg))
        except SessionCompleteException as exc:
            _finish_stopped_turn(manager, exc)
            raise

        pending_continuation = _has_pending_tooluse(manager.log)
        mid_turn_compacted = _run_post_tool_compaction(manager)
        checkpoint_requested = bool(
            manager.log.messages
            and manager.log.messages[-1].role == "user"
            and "compaction_checkpoint_view"
            in (manager.log.messages[-1].metadata or {})
        )
        # Auto-generate display name in background thread to avoid blocking.
        # Shared with the TUI; the naming itself is shared with the server
        # (gptme/util/auto_naming.py::try_auto_name).
        maybe_start_auto_naming(manager.logdir, manager.log.messages)

        # Check step limit (GPTME_MAX_STEPS)
        step_count += 1
        if max_steps is not None and step_count >= max_steps:
            if not is_output_json() and not is_output_quiet():
                console.log(f"Reached max steps limit ({max_steps}), stopping.")
            manager.append(
                Message(
                    "system",
                    f"{MAX_STEPS_STOP_PREFIX} ({max_steps})",
                    metadata={"max_steps_stop": True},
                )
            )
            interrupted = True
            if _turn_reply_completed(manager.log):
                # The budget stopped a turn that had finished its work: a
                # completion, not a user interrupt. A stop that cut pending
                # tool calls short leaves the user at the prompt instead, so
                # the decorator's idle default stands (same rule as the TUI).
                mark_turn_done()
            _idle_autowake_blocked.set(True)
            break

        # Check if there are any runnable tools left. After a mid-turn
        # compaction the resumed view ends with the summary resume instead of
        # the assistant's tool call, so the content-based check would wrongly
        # end the turn — keep the pre-compaction continuation decision.
        if mid_turn_compacted and checkpoint_followup:
            # The checkpoint turn just completed: the resumed view ends with
            # the checkpoint summary instead of the pre-compaction task
            # state, so the content-based checks cannot see the pending
            # work. Resume the task the original turn still owed a response
            # to, then fall back to the normal continuation decision.
            checkpoint_followup = False
            has_runnable = True
        elif mid_turn_compacted:
            has_runnable = pending_continuation
        elif checkpoint_requested:
            # Autocompaction injected a user request for a normal checkpoint
            # turn. Re-enter step() immediately even when the completed task
            # response had no tool call (especially important for -n runs,
            # whose outer loop exits when the prompt queue is empty).
            checkpoint_followup = bool(
                (manager.log.messages[-1].metadata or {}).get(
                    "compaction_checkpoint_needs_continuation"
                )
            )
            has_runnable = True
        else:
            last_content = next(
                (m.content for m in reversed(manager.log) if m.role == "assistant"),
                "",
            )
            # A native call to a tool that isn't runnable still gets an error
            # result (execute_msg), which the model needs to see.
            has_runnable = any(
                tooluse.is_runnable or tooluse.call_id
                for tooluse in ToolUse.iter_from_content(last_content)
            )
        # A reply that reports what no tool did gets one more step.
        if not (mid_turn_compacted or checkpoint_requested) and (
            correction := correction_after_step(manager.log.messages, manager.workspace)
        ):
            manager.append(correction)
            has_runnable = True
        if not has_runnable:
            break

    _trigger_turn_post(manager)
    return interrupted


def _warn_unterminated_heredocs(msg: Message) -> None:
    """Log once when an unterminated heredoc made the parser drop code blocks.

    Dropping them is accepted behaviour (gptme/gptme#5287); this only makes
    the loss visible. Checked on the complete reply, never while streaming,
    where an open heredoc is just an unfinished message.
    """
    if get_tool_format() == "xml":
        return
    if not (losses := find_unterminated_heredocs(msg.content)):
        return
    first = losses[0]
    logger.warning(
        "Unterminated heredoc (<<%s) in the %s block at line %d of the reply: "
        "that block and every later code block in it were not run",
        first.delimiter,
        first.lang,
        first.line,
    )


def _finish_stopped_turn(manager: "LogManager", exc: SessionCompleteException) -> None:
    from .tools.subagent.drain import DrainCancelled

    if isinstance(exc, DrainCancelled):
        # Cancelled work is not a completed turn: the turn scope would
        # otherwise report done, since DrainCancelled subclasses the
        # completion signal (_run_chat_loop makes the same distinction,
        # but only after this turn has already reported its outcome).
        mark_turn_cancelled()
    try:
        _trigger_turn_post(manager)
    except Exception:
        logger.exception("TURN_POST during session-complete failed")


def _trigger_turn_post(manager: "LogManager") -> None:
    """Trigger post-process hooks after message processing completes (turn.post).

    Note: pre-commit checks and autocommit are now handled by hooks.
    """
    if post_msgs := trigger_hook(
        HookType.TURN_POST,
        manager=manager,
    ):
        for msg in post_msgs:
            manager.append(msg)
    # Returning to the prompt acknowledges this turn, including hook output.
    manager.write(sync=True)


def _turn_reply_completed(log: Log) -> bool:
    """True if the last assistant reply finished its work.

    Nonempty and with no runnable tool left, as the TUI's own completion
    check requires: the two interfaces must not disagree about whether a
    step-budget stop ended completed or abandoned work.
    """
    last_content = next(
        (m.content for m in reversed(log) if m.role == "assistant"),
        "",
    )
    return bool(last_content.strip()) and not _has_pending_tooluse(log)


def _ended_on_user_interrupt(log: Log) -> bool:
    """Whether the turn ended on Ctrl-C, not a decline or a max-steps stop.

    TURN_POST hooks (pre-commit, autocommit) append their output after the
    interrupt marker, so scan the trailing system messages, not just the last.
    """
    for msg in reversed(log.messages):
        if msg.role != "system":
            return False
        if msg.content == INTERRUPT_CONTENT:
            return True
    return False


def _close_interrupted_tool_calls(manager: LogManager, *, quiet: bool = False) -> bool:
    """Answer unfinished tool calls, then mark the turn interrupted.

    Replies are persisted before their tools run (:class:`StepPersister`), so a
    hard kill mid-tool, or cancellation before the executor starts, can leave
    a trailing assistant message whose structured calls have no result.
    Native-tool providers reject that history
    (``tool_use`` without ``tool_result``). Pair each unanswered call with an
    error result and add the interrupt marker, so resume returns to the prompt
    exactly as after Ctrl-C. Returns True if the log was changed.
    """
    open_ids = unanswered_call_ids(manager.log.messages)
    if not open_ids:
        return False
    for call_id in open_ids:
        manager.append(
            Message(
                "system",
                "Tool call interrupted: the session ended before it returned a result.",
                call_id=call_id,
                quiet=quiet,
            )
        )
    manager.append(Message("system", INTERRUPT_CONTENT, quiet=quiet))
    return True


def _run_post_tool_compaction(manager: LogManager) -> bool:
    """Run always-on compaction after tool results are on the CLI log.

    Mirrors the server's ``_compact_after_tool_results``: TURN_POST fires only
    after the *final* assistant message of the turn, so a large tool result
    appended mid-turn would otherwise ride the continuation request past the
    context budget with only ``limit_log`` as a last-resort guard (which drops
    messages abruptly). The hook no-ops cheaply when the log is under budget.

    Returns True if compaction switched the active view mid-turn (the caller
    must keep the pre-compaction continuation decision, since the resumed log
    ends with the summary resume instead of the assistant's tool call).
    """
    from .tools.autocompact.hook import autocompact_hook  # fmt: skip

    view_before = manager.current_view
    try:
        for hook_msg in autocompact_hook(manager):
            if isinstance(hook_msg, StopPropagation):
                continue
            manager.append(hook_msg)
    except Exception:
        logger.exception("Post-tool compaction failed in CLI chat loop")
    return manager.current_view != view_before


def _should_prompt_for_input(log: Log, manager: LogManager | None = None) -> bool:
    """Whether to ask the user for input (True) or generate a response (False)."""
    # Context-only hook messages carry data for the provider, not turn intent.
    # Remove them from all control-marker and crash-recovery decisions.
    log = Log([m for m in log if not (m.metadata or {}).get("context_only")])

    # Budget reminders and idle child/watch notices are transparent to the
    # last-message decision. Other system messages may be markdown tool
    # results without a call_id, including results from older saved logs.
    # Preserve their continuation.
    turns = turn_messages(log)
    effective_last = turns[-1] if turns else None
    # Answering right after /undo would bring back what the user took back
    if manager is not None and turns == manager.undone_to:
        return True

    # Scan the whole suffix after the last assistant/user for control markers.
    # A later tool result must not mask a decline, interrupt, or provider error;
    # a newer user turn supersedes the marker. Tool output with a call_id is
    # never itself a control marker, even if its text matches one.
    has_recent_return_to_prompt = False
    for msg in reversed(log):
        if msg.role in ("assistant", "user"):
            break
        if (
            msg.role == "system"
            and not msg.call_id
            and (
                msg.content in (INTERRUPT_CONTENT, DECLINED_CONTENT)
                or msg.content.startswith(LLM_REQUEST_FAILED_PREFIX)
                or (msg.metadata or {}).get("max_steps_stop") is True
                or is_turn_end_marker(msg)
            )
        ):
            has_recent_return_to_prompt = True
            break

    # Ask for input when:
    # - No messages at all
    # - Last non-reminder message was from assistant, or command output for the user
    # - There was an interrupt, decline, or provider error after the last assistant
    # - Last message was pinned (except resume-only prompts like a re-applied
    #   agent profile: those are appended after saved turns, so treating them
    #   as "needs input" would break crash recovery on an unanswered user turn)
    # - No user messages exist in the entire log
    last_msg_is_resume_prompt = bool(
        effective_last
        and effective_last.pinned
        and is_resume_only_prompt(effective_last)
    )
    if last_msg_is_resume_prompt:
        # The resume-only prompt carries no turn semantics: decide from the
        # saved log as if the resume prompt were not there. Stripping the
        # resume prompts and re-entering keeps the normal decision path
        # intact — a trailing tool result still auto-continues an
        # interrupted turn, an unanswered user turn still auto-generates
        # (crash recovery), and a completed assistant turn asks for input
        # (no unsolicited generation on a normal interactive resume).
        trimmed = Log([m for m in log if not is_resume_only_prompt(m)])
        return _should_prompt_for_input(trimmed)
    return (
        not effective_last
        or effective_last.role == "assistant"
        or (effective_last.metadata or {}).get("command_output") is True
        or has_recent_return_to_prompt
        or (
            effective_last is not None
            and effective_last.pinned
            and not last_msg_is_resume_prompt
        )
        or not any(role == "user" for role in [m.role for m in log])
    )


def _new_drain_window(interactive: bool):
    """Closing window for owned subagents; interactive sessions never wait."""
    from .tools.subagent.drain import DrainWindow, drain_timeout

    return DrainWindow(timeout=0.0 if interactive else drain_timeout())


def _await_owned_subagents(
    manager: LogManager, window, prompt_queue: list[Message] | None = None
) -> bool:
    """Event-wait in the closing window; True when an owned result is queued."""
    if window.closed or window.timeout <= 0 or manager.logdir is None:
        return False
    from .tools.subagent.drain import wait_for_owned_completion

    branch = manager.current_branch
    if window.deadline is None and not is_output_json() and not is_output_quiet():
        console.log(
            f"Waiting up to {window.timeout:g}s for running subagent(s) before exiting."
        )

    # No prompt is active here, so SIGINT must raise instead of printing the
    # input-safeguard hint; the loop's KeyboardInterrupt handler closes the window.
    def prompt_ready() -> bool:
        if prompt_queue is None:
            return False
        from .prompt_queue import drain_steer_prompts

        _drain_external_prompt_queue(manager, prompt_queue)
        if prompt_queue:
            # Leave steering for STEP_PRE so the first resumed response sees
            # it, rather than scheduling it after the regular queued turn.
            return True
        capacity = MAX_PROMPT_QUEUE_SIZE - len(prompt_queue)
        if capacity > 0:
            prompt_queue.extend(
                drain_steer_prompts(
                    manager.logdir, max_items=capacity, branch=manager.current_branch
                )
            )
        return bool(prompt_queue)

    set_interruptible()
    try:
        return wait_for_owned_completion(
            manager.logdir, window, branch=branch, prompt_ready=prompt_ready
        )
    finally:
        clear_interruptible()


def _warn_unfinished_subagents(manager: LogManager, window) -> None:
    """Warn before a non-interactive exit cancels still-running owned children."""
    if manager.logdir is None:
        return
    from .tools.subagent.drain import DRAIN_TIMEOUT_ENV, unfinished_owned_subagents

    unfinished = unfinished_owned_subagents(manager.logdir)
    if not unfinished:
        return
    names = ", ".join(unfinished)
    if window.timeout > 0 and not window.closed:
        reason = f"still running after the {window.timeout:g}s closing window"
    elif window.closed:
        reason = "still running after interruption"
    else:
        reason = (
            f"still running; set {DRAIN_TIMEOUT_ENV} or [subagent] drain_timeout "
            "to wait for them"
        )
    text = (
        f"Ending non-interactive session; cancelling {len(unfinished)} "
        f"subagent(s) {reason}: {names}"
    )
    logger.warning(text)
    if not is_output_json() and not is_output_quiet():
        from rich.markup import escape

        console.log(f"[yellow]{escape(text)}[/yellow]")


def _idle_autowake_enabled() -> bool:
    """True when idle child/watch events may start generation without a prompt."""
    config = get_config()
    return config.chat is None or config.chat.watch_autowake is not False


def _deliver_idle_notifications(manager: LogManager, *, autowake: bool = True) -> bool:
    """Drain parent-scoped events at idle. Return True to auto-continue."""
    from .tools.subagent.hooks import (
        _completion_message,
        progress_message,
        take_queued_completions,
        take_queued_progress,
    )
    from .tools.watch import format_watch_event, take_queued_watch_events

    branch = manager.current_branch
    messages = [
        progress_message(agent, text)
        for agent, text in take_queued_progress(manager.logdir, branch=branch)
    ]
    terminal = [
        _completion_message(agent, status, text)
        for agent, status, text, _ in take_queued_completions(
            manager.logdir, branch=branch
        )
    ]
    terminal.extend(
        Message("system", format_watch_event(watch_id, text, status))
        for watch_id, text, status in take_queued_watch_events(
            manager.logdir, branch=branch
        )
    )
    for msg in messages + terminal:
        meta = dict(msg.metadata or {})
        meta["idle_notification"] = True
        manager.append(msg.replace(metadata=cast(MessageMetadata, meta)))
    return (
        bool(terminal)
        and autowake
        and _idle_autowake_enabled()
        and not _idle_autowake_blocked.get()
        # After /undo the notice is shown, but the next message is the user's
        and turn_messages(manager.log) != manager.undone_to
    )


def _finalize_user_inquiry(
    inquiry: str,
    log: Log,
    workspace: Path | None,
    manager: LogManager | None,
    hold: bool,
) -> Message | IdleNotificationWake | None:
    """Build a user message from submitted prompt text; None on EOF (exit)."""
    suffix = "\n\n[Message truncated due to length]"
    if len(inquiry) > MAX_MESSAGE_LENGTH:
        logger.warning(
            f"Message truncated from {len(inquiry)} to {MAX_MESSAGE_LENGTH} chars"
        )
        inquiry = inquiry[: MAX_MESSAGE_LENGTH - len(suffix)] + suffix
    msg = Message("user", inquiry, quiet=True)
    # Path inclusion walks the filesystem: Ctrl-C cancels this message, not the session
    set_interruptible()
    try:
        return include_paths(msg, workspace)
    except EOFError:
        return None
    except KeyboardInterrupt:  # re-prompt, with autowake blocked as at the prompt
        _idle_autowake_blocked.set(True)
        return _get_user_input(log, workspace, force_prompt=hold, manager=manager)
    finally:
        clear_interruptible()


def _get_user_input(
    log: Log,
    workspace: Path | None,
    *,
    force_prompt: bool = False,
    manager: LogManager | None = None,
) -> Message | IdleNotificationWake | None:
    """Get user input, returning None if user wants to exit."""
    clear_interruptible()  # Don't interrupt during user input

    if not force_prompt and not _should_prompt_for_input(log, manager):
        # Last message was from user (crash recovery, edited log): let it reply
        return None
    # print diff between now and last user message timestamp
    if get_config().get_env_bool("GPTME_SHOW_WORKED"):
        last_user_msg = next((m for m in reversed(log) if m.role == "user"), None)
        if last_user_msg and log:
            diff = log[-1].timestamp - last_user_msg.timestamp
            console.log(f"Worked for {diff.total_seconds():.2f} seconds")

    if manager is None:
        try:
            inquiry = prompt_user()
        except (EOFError, KeyboardInterrupt):
            return None
        if not isinstance(inquiry, str):
            return IdleNotificationWake()
        return _finalize_user_inquiry(inquiry, log, workspace, None, force_prompt)

    from .util.notification_ready import subscribe
    from .util.prompt import (
        NOTIFICATION_WAKE,
        arm_idle_prompt,
        disarm_idle_prompt,
        request_idle_wake,
    )

    # Register before the final queue check so an event between drain and
    # prompt() cannot be lost. Confirmation prompts never arm this path.
    arm_idle_prompt()
    unsub = subscribe(manager.logdir, request_idle_wake)
    submitted: str | object | None = None
    try:
        while True:
            if _deliver_idle_notifications(manager, autowake=not force_prompt):
                return IdleNotificationWake()
            try:
                submitted = prompt_user()
            except (EOFError, KeyboardInterrupt):
                return None
            if submitted is NOTIFICATION_WAKE:
                continue
            if isinstance(submitted, str):
                break
    finally:
        unsub()
        disarm_idle_prompt()
    # URL/tool confirmation shares PromptSession; it must run unarmed.
    assert isinstance(submitted, str)
    return _finalize_user_inquiry(submitted, log, workspace, manager, force_prompt)


def _reply_with_overflow_recovery(
    *,
    log: Log,
    msgs: list[Message],
    model: str,
    stream: bool,
    tools: list[ToolSpec] | None,
    workspace: Path | None,
    output_schema: type | None,
    on_token: Callable[[str], None] | None,
    on_thinking: Callable[[bool], None] | None,
    logdir: Path | None,
    max_tokens: int | None = None,
) -> Message:
    """Generate with shared, view-preserving context-overflow recovery."""
    # Dynamic catalogs may fail on a second lookup after a successful reply.
    model_meta = get_model(model)

    def generate(messages: list[Message]) -> Message:
        manager = LogManager.get_current_log()
        stored_input = (
            manager.log.messages
            if manager is not None
            and logdir is not None
            and manager.logdir.resolve() == logdir.resolve()
            else log.messages
        )
        input_count = len(stored_input)
        input_digest = input_log_digest(stored_input)
        response = reply(
            messages,
            model_meta.full,
            stream,
            tools,
            workspace,
            output_schema,
            on_token=on_token,
            on_thinking=on_thinking,
            max_tokens=max_tokens,
        )
        anchor_context_usage(response, input_count, input_digest, model_meta.full)
        return response

    from .tools.autocompact.recovery import recover_reply

    manager = LogManager.get_current_log()
    if (
        manager is None
        or manager.log is not log
        or logdir is None
        or manager.logdir.resolve() != logdir.resolve()
    ):
        manager = None
    from .llm.recovery import recovery_scope

    # Overflow changes the request view, not its spending/recovery allowance.
    # All physical sends and transient retries share this generation budget.
    with recovery_scope():
        return recover_reply(
            manager,
            msgs,
            model_meta.full,
            generate,
            lambda messages: prepare_messages(messages, workspace, logdir=logdir),
        )


class StepPersister:
    """Append :func:`step` output to a log, persisting each reply before its tools run.

    ``step()`` yields an assistant message only after all of its tools finish,
    so it can carry tool timings. Without this, a long-running tool leaves the
    reply invisible to anyone reading the log live (e.g. the TUI inspecting a
    running thread-mode subagent), and an interrupt or crash mid-tool loses the
    step record entirely.

    Pass :meth:`before_tools` as ``step(on_before_tool_execution=...)`` and
    :meth:`append` every message ``step()`` yields. The reply is saved once,
    with generation timings only; the completed copy is not appended or used
    to rewrite history. Tool results are appended normally. Buffered consumers
    of ``step()`` still receive the completed reply with tool timings.
    """

    def __init__(self, manager: LogManager) -> None:
        self.manager = manager
        self._early: Message | None = None

    def before_tools(self, msg: Message) -> None:
        self.manager.append(msg)
        self._early = msg

    def append(self, msg: Message) -> None:
        early = self._early
        if (
            early is not None
            and msg.role == "assistant"
            and msg.timestamp == early.timestamp
        ):
            self._early = None
            # Already saved before execution. Do not rewrite it for timings,
            # or reintroduce it if a tool compacted it out of the active view.
            return
        self.manager.append(msg)


@trace_function(name="chat.step", attributes={"component": "chat"})
def step(
    log: Log | list[Message],
    stream: bool,
    tool_format: ToolFormat = "markdown",
    workspace: Path | None = None,
    model: str | None = None,
    output_schema: type | None = None,
    on_token: Callable[[str], None] | None = None,
    on_thinking: Callable[[bool], None] | None = None,
    on_before_tool_execution: Callable[[Message], None] | None = None,
    logdir: Path | None = None,
    max_tokens: int | None = None,
    on_tool_execution: Callable[[int, ToolUse], None] | None = None,
    stream_tool_outputs: bool = False,
) -> Generator[Message, None, None]:
    """Generate a response and execute tools.

    With ``stream_tool_outputs``, yield the reply before tools run and each
    result as it completes. The reply then carries no aggregate tool timings.
    """
    default_model = get_default_model()
    # Only require default_model if no explicit model was passed
    # Use nested if/else for proper mypy type narrowing
    if model is None:
        if default_model is None:
            raise ValueError("No model loaded and no model specified")
        model = default_model.full
    if isinstance(log, list):
        log = Log(log)

    # Generate response and run tools
    try:
        set_interruptible()

        # performs reduction/context trimming, if necessary
        msgs = prepare_messages(log.messages, workspace, logdir=logdir)

        tools = None
        if tool_format == "tool":
            tools = get_native_tools()

        # generate response — `reply()` tags only the provider call, after
        # GENERATION_PRE hooks, so tool/hook failures still propagate.
        from .llm.recovery import empty_reply_ends_turn

        empty_ends_turn = _empty_reply_ends_turn(log.messages, output_schema)
        try:
            with (
                terminal_state_title("🤔 generating"),
                empty_reply_ends_turn(empty_ends_turn),
            ):
                msg_response = _reply_with_overflow_recovery(
                    log=log,
                    msgs=msgs,
                    model=model,
                    stream=stream,
                    tools=tools,
                    workspace=workspace,
                    output_schema=output_schema,
                    on_token=on_token,
                    on_thinking=on_thinking,
                    logdir=logdir,
                    max_tokens=max_tokens,
                )
        except EmptyStreamError as exc:
            # Only a normal finish is the model ending its turn; a malformed or
            # cut-off response stays a provider error.
            arrived = exc.empty_message
            if not exc.normal_finish or not (
                _empty_reply_ends_turn(log.messages, output_schema, arrived)
            ):
                raise
            level = logging.DEBUG if arrived else logging.WARNING
            logger.log(level, "Model ended the turn with an empty reply")
            # End the turn through the normal loop (background jobs still get
            # their wait) and leave a hidden stop marker so a resume returns to
            # the prompt instead of regenerating. No empty assistant message.
            yield Message(
                "system",
                "Model ended the turn with an empty reply.",
                ui_only=True,
                hide=True,
                metadata={"empty_reply": True}  # auto_reply_hook decides
                if has_tool("complete")
                else {"session_stop_outcome": "completed"},
            )
            return
        # Retain the parser even for replies with no calls: XML examples in a
        # markdown explanation must not become writes after a format switch.
        msg_response = msg_response.replace(
            metadata={**(msg_response.metadata or {}), "tool_format": get_tool_format()}
        )
        # Overflow recovery may have switched the active LogManager to a
        # compacted view. Use that active log for tool execution below.
        manager = LogManager.get_current_log()
        if (
            manager is not None
            and logdir is not None
            and manager.logdir.resolve() == logdir.resolve()
        ):
            log = manager.log

        if get_config().get_env_bool("GPTME_COSTS"):
            log_costs(msgs + [msg_response])
        if get_config().get_env_bool("GPTME_TRACK_TOKENS"):
            _log_token_usage(msgs, msg_response, model)

        # Trigger generation post hooks (e.g., TTS)
        if generation_post_msgs := trigger_hook(
            HookType.GENERATION_POST,
            message=msg_response,
            workspace=workspace,
        ):
            for msg in generation_post_msgs:
                logger.debug(f"Generation post hook yielded: {msg}")

        # log response and run tools
        if msg_response:
            tool_timings: dict[str, float] = {}
            # Text streaming already rendered the assistant response token by
            # token, so suppress the later LogManager print in that mode. JSON
            # output is non-streaming and needs this structured assistant event.
            msg_response = msg_response.replace(quiet=not is_output_json())
            # By default, buffer outputs to attach per-step timing to the
            # assistant message *before* it is yielded. The yielded message is
            # therefore only available once all tools in this step complete.
            # Callers whose log is observed live, or must survive an interrupt
            # mid-tool, persist the reply once from on_before_tool_execution
            # and skip the completed copy (see StepPersister). Only buffered
            # consumers receive tool timings on the reply; adding persistent
            # timing updates would need an explicit append-only event contract.
            # Notify caller before tool execution so UIs can update state
            # (e.g. clear stream preview, show "running tool" indicator)
            # before a potentially long-running tool blocks the thread.
            if on_before_tool_execution is not None:
                on_before_tool_execution(msg_response)
            _warn_unterminated_heredocs(msg_response)
            tool_output_iter = execute_msg(
                msg_response,
                log=log,
                workspace=workspace,
                tool_timings=tool_timings,
                on_tool_execution=on_tool_execution,
            )
            if stream_tool_outputs:
                # Cancellable consumers need each result before the next tool
                # boundary can abort the iterator and discard buffered output.
                yield msg_response
                yield from tool_output_iter
                return
            # Exhaust the iterator to populate aggregate timings in-place.
            tool_outputs = list(tool_output_iter)
            if tool_timings:
                # Preserve aggregates for buffered step() consumers. CLI/TUI
                # persist the early reply unchanged; durable per-call timings
                # are already attached to the completed tool results.
                from typing import cast

                from .message import (
                    MessageMetadata,
                )

                existing_meta = (
                    dict(msg_response.metadata) if msg_response.metadata else {}
                )
                _raw_timings = existing_meta.get("timings")
                existing_timings = cast(
                    MessageTimings,
                    dict(_raw_timings) if isinstance(_raw_timings, dict) else {},
                )
                existing_timings["tool_ms"] = round(sum(tool_timings.values()), 1)
                existing_timings["tool_ms_by_name"] = {
                    k: round(v, 1) for k, v in tool_timings.items()
                }
                existing_meta["timings"] = existing_timings
                msg_response = msg_response.replace(
                    metadata=cast(MessageMetadata, existing_meta)
                )
            yield msg_response
            yield from tool_outputs

    finally:
        clear_interruptible()


def prompt_user(value=None) -> str | object:  # pragma: no cover
    from .util.prompt import NOTIFICATION_WAKE, add_history

    print_bell()
    flush_stdin()
    response: str | object = ""
    # Get user name from config for the prompt display
    user_name = get_config().user.user.name
    styled_prompt = prompt_user_styled(user_name)
    with terminal_state_title("⌨️ waiting for input"):
        while not response:
            try:
                set_interruptible()
                response = prompt_input(styled_prompt, value)
                if response is NOTIFICATION_WAKE:
                    break
                if isinstance(response, str) and response:
                    add_history(response)
            except KeyboardInterrupt:
                _idle_autowake_blocked.set(True)
                print("\nInterrupted. Press Ctrl-D to exit.")
            except EOFError:
                raise  # Let _get_user_input handle the normal exit flow
    clear_interruptible()
    return response


def prompt_input(prompt: str, value=None) -> str | object:  # pragma: no cover
    """Get input using prompt_toolkit with fish-style suggestions."""
    prompt = prompt.strip() + ": "
    if value:
        console.print(prompt + value)
        return value

    from .util.prompt import get_input

    return get_input(prompt)
