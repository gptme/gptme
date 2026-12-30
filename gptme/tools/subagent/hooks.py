"""Subagent hook system — completion, progress, and session-end cleanup.

Handles the "fire-and-forget-then-get-alerted" pattern where subagent
completions and intermediate progress updates are delivered via the
LOOP_CONTINUE hook as system messages.

Also handles SESSION_END teardown: cancels orphaned subagents when the
parent conversation closes (server or CLI), preventing leaked subprocess
children and zombie threads with dangling concurrency slots.
"""

import logging
import threading
from collections.abc import Generator
from contextlib import nullcontext
from itertools import chain
from pathlib import Path
from typing import TYPE_CHECKING

from ...hooks.types import StopPropagation
from ...message import Message
from ...prompt_queue import QUEUE_FILENAME, drain_steer_prompts
from .control import CONTROL_FILENAME, drain_control_ops
from .types import (
    ReturnType,
    Status,
    Subagent,
    _completion_queue,
    _progress_queue,
    _shadowed_subagents,
    _subagent_results,
    _subagent_results_lock,
    _subagents,
    _subagents_lock,
    set_subagent_result_if_absent,
)

if TYPE_CHECKING:
    from ...logmanager import LogManager  # fmt: skip

logger = logging.getLogger(__name__)


def _subagent_control_hook(manager: "LogManager") -> Generator[Message, None, None]:
    """Apply cancel and steer operations at each STEP_PRE boundary.

    Stop: checks the thread's published timeout or cancellation signal, or reads
    ``logdir/control.jsonl`` for a cancellation record. Appends a note and raises
    ``SessionCompleteException`` so ``chat()`` exits cleanly, preserving any
    terminal result already published.

    Steer: drains steer-flagged messages from the prompt queue (written by
    ``subagent_steer()`` with ``steer=True``) and yields them as user messages
    so the very next LLM call in the same turn sees the orchestrator's guidance
    without waiting for the current agentic turn to finish.

    Fast paths (one ``stat()`` per step each) keep overhead negligible for
    normal conversations that have neither a control file nor a steer queue.
    """
    # Search by logdir, not logdir.name: thread subagent logdirs have a random suffix
    # (subagent-{agent_id}-{suffix}), so logdir.name != agent_id for thread mode.
    with _subagents_lock:
        sa = next(
            (
                s
                for s in chain(reversed(_subagents), reversed(_shadowed_subagents))
                if s.logdir == manager.logdir
            ),
            None,
        )
    agent_id = sa.agent_id if sa is not None else manager.logdir.name

    # Publication in memory precedes disk persistence. A blocked write must
    # not let an already timed-out worker begin another step.
    if sa is not None and sa.execution_mode == "thread":
        outcome = sa._cached_result()
        if outcome is not None and outcome.status == "timeout":
            from ..complete import SessionCompleteException

            try:
                manager.append(
                    Message(
                        "system", "Subagent timed out; ending at this step boundary."
                    )
                )
            except Exception:
                logger.exception("Could not record subagent timeout in the transcript")
            raise SessionCompleteException("Subagent timed out")

    # ── Cancel check ─────────────────────────────────────────────────────────
    # Explicit cancellation uses the in-memory signal when the file write fails.
    in_memory_cancel = sa is not None and sa.cancel_event.is_set()

    has_cancel = in_memory_cancel
    if not in_memory_cancel and (manager.logdir / CONTROL_FILENAME).exists():
        try:
            operations = drain_control_ops(manager.logdir)
        except OSError:
            # Control file existed but became unreadable or could not be removed.
            # Treat as a cancel: a cancel op may have been written and must not be lost.
            logger.warning(
                "Could not drain control ops from %s; treating as cancel",
                manager.logdir,
            )
            operations = [{"op": "cancel", "agent_id": agent_id}]

        if any(operation.get("op") == "cancel" for operation in operations):
            has_cancel = True
            for operation in operations:
                candidate_agent_id = operation.get("agent_id")
                if operation.get("op") == "cancel" and isinstance(
                    candidate_agent_id, str
                ):
                    agent_id = candidate_agent_id
                    break

    if has_cancel:
        from ..complete import SessionCompleteException

        manager.append(
            Message(
                "system",
                "Subagent cancellation requested by orchestrator; ending at this step boundary.",
            )
        )
        set_subagent_result_if_absent(
            agent_id, ReturnType("cancelled", "Cancelled by orchestrator"), attempt=sa
        )
        raise SessionCompleteException("Subagent cancelled by orchestrator")

    # ── Steer check ───────────────────────────────────────────────────────────
    # Drain steer-flagged messages mid-turn so the next LLM step sees them
    # immediately, without waiting for the agentic turn to finish naturally.
    # Regular (non-steer) queued prompts remain on disk for between-turn draining.
    if (manager.logdir / QUEUE_FILENAME).exists():
        for msg in drain_steer_prompts(manager.logdir, branch=manager.current_branch):
            logger.debug(
                "Mid-turn steer injection for %s: %r", agent_id, msg.content[:80]
            )
            yield msg


# Python built-in types that are valid as values in a {field_name: python_type} mapping.
# Any dict whose values are all in this set is treated as a field-type map and converted
# to JSON Schema.  Any other dict (including all real JSON Schema dicts) is returned as-is.
_PYTHON_FIELD_TYPES: frozenset[type] = frozenset(
    {int, float, bool, str, bytes, list, dict, tuple, set}
)


def _dict_to_jsonschema(d: dict) -> dict:
    """Convert a simple ``{field: type}`` dict to a JSON Schema object.

    Handles two cases:
    - Plain Python ``{str: type}`` mapping (all values are Python type objects) →
      converted to an ``object`` schema with ``properties`` derived from the Python
      type names (``int`` → ``"integer"``, ``float`` → ``"number"``,
      ``bool`` → ``"boolean"``, everything else → ``"string"``).
    - Anything else (empty dict, or any value that is not a Python type object) →
      returned as-is.  This covers all valid JSON Schema dicts regardless of which
      keywords they use (``type``, ``properties``, ``items``, ``minimum``,
      ``format``, ``$ref``, etc.).

    Args:
        d: A dict that is either an existing JSON Schema or a ``{field: type}`` mapping.

    Returns:
        A JSON Schema dict.
    """
    # Pass through empty dicts and any dict that is not a pure {field: PythonType} map.
    # JSON Schema dicts always have at least one value that is not a Python type object
    # (e.g. string literals like "string"/"object", nested dicts, lists, numbers, …).
    # `isinstance(v, type)` short-circuits before the `in` check, which avoids
    # a TypeError on unhashable values (dicts, lists, etc.) from real JSON Schema dicts.
    if not d or not all(
        isinstance(v, type) and v in _PYTHON_FIELD_TYPES for v in d.values()
    ):
        return d

    type_map = {int: "integer", float: "number", bool: "boolean"}
    props = {}
    for key, val in d.items():
        json_type = type_map.get(val, "string")
        props[key] = {"type": json_type}
    return {
        "type": "object",
        "properties": props,
        "required": list(d.keys()),
    }


def _render_signal_block(tool: str, content: str, tool_format: str | None) -> str:
    """Render a signal-tool example in the child's own tool dialect.

    Subagent children run in their model's native format (see
    ``execution._child_tool_format``), so a markdown-fenced example would be
    unparseable for an ``xml`` child and misleading for a native-tool child.
    ``None`` means the dialect is unknown — omit the dialect-specific example
    rather than assert a syntax the child may not be running in.
    """
    if tool_format == "xml":
        return f"<tool-use>\n<{tool}>\n{content}\n</{tool}>\n</tool-use>"
    if tool_format == "tool":
        # Native tool calling has no textual syntax: name the tool and let the
        # model's structured tool schema carry the argument.
        return (
            f"Call the `{tool}` tool as a native tool call; "
            f"pass this as the tool argument:\n{content}"
        )
    if tool_format is None:
        return f"Use the `{tool}` tool (in your active tool format):\n{content}"
    return f"```{tool}\n{content}\n```"


# A fork's history ends right before the parent launches it, so the obvious next
# step in that history is the launch itself. Without this the child resumes the
# parent's request and forks again instead of doing its task.
_FORK_TASK_INSTRUCTION = (
    "You are now a subagent, forked from the conversation above. That "
    "conversation is your parent's, copied here as background: the parent is "
    "still running and handles the requests in it itself. Do not continue or "
    "repeat them, including any subagent launch they ask for.\n"
    "Your only task is the user message that follows this one. It comes from "
    "your parent."
)


def _get_complete_instruction(
    target: str = "orchestrator",
    *,
    supports_progress: bool = True,
    output_schema: "type | dict | None" = None,
    tool_format: str | None = "markdown",
    text_signals: bool = False,
) -> str:
    """Get the standard instruction for using the complete tool.

    Used by both thread and subprocess modes to ensure consistent behavior.
    The instruction is intentionally minimal - profile system prompts and
    task context should guide what the complete answer should contain.

    Args:
        target: Who will review the result ("orchestrator", "parent", "planner")
        supports_progress: Whether to include the progress block instructions
        output_schema: Optional schema for the complete block. Accepted forms:
            - Pydantic model class: ``model.model_json_schema()`` is used.
            - Plain ``{field: type}`` dict: converted to a JSON Schema object.
            - Raw JSON Schema dict (has ``"type"``/``"properties"``): used as-is.
            When set, the instruction is extended with the expected schema.
        tool_format: The child's tool dialect ("markdown", "xml", or "tool"),
            or ``None`` when it cannot be determined. Signal examples are
            rendered in this dialect so they stay parseable; ``None`` renders a
            dialect-free instruction instead of a wrong example.
        text_signals: The signal tools are callable as fenced text blocks but
            may be missing from the child's native tool schema (a fork keeps its
            parent's schema), so say so and render every example as text.
    """
    if text_signals:
        tool_format = "markdown"
    if output_schema is not None:
        import json

        if hasattr(output_schema, "model_json_schema"):
            schema = output_schema.model_json_schema()
        elif isinstance(output_schema, dict):
            schema = _dict_to_jsonschema(output_schema)
        else:
            schema = {"type": "object"}
        schema_str = json.dumps(schema, indent=2)
        complete_block_hint = f"Valid JSON matching this schema:\n{schema_str}"
    else:
        complete_block_hint = "Your complete answer here."

    instruction = (
        "When finished, use the `complete` tool with your full answer/result.\n"
        f"Include everything the {target} needs - they shouldn't need to read the full log.\n"
        f"{_render_signal_block('complete', complete_block_hint, tool_format)}\n"
        f"If you cannot proceed without more information from the {target}, use `clarify` instead:\n"
        f"{_render_signal_block('clarify', 'Your specific question here.', tool_format)}"
    )
    if output_schema is not None:
        instruction += (
            "\n"
            "IMPORTANT: Your `complete` block MUST contain valid JSON matching the schema above. "
            "Do not include any text outside the JSON object."
        )
    # Native tool calls cannot carry a text body and `progress` declares no
    # argument, so a native `progress` call would deliver an empty update.
    # Advertise it only in dialects that can express the message.
    if supports_progress and tool_format != "tool":
        instruction += (
            "\n"
            f"To send an intermediate progress update to the {target} (without stopping), use `progress`:\n"
            f"{_render_signal_block('progress', 'Brief status update: what you have done so far and what remains.', tool_format)}"
        )
    if text_signals:
        instruction += (
            "\n"
            "If the remaining work waits on something external (CI, a review), use `yield`:\n"
            + _render_signal_block(
                "yield",
                '{"wait_for": "...", "next_action": "...", "artifacts": []}',
                tool_format,
            )
            + "\nWrite these as fenced text blocks in your reply, exactly as shown, "
            "even though they may be missing from your native tool list."
        )
    return instruction


def _notification_parent(
    agent_id: str,
    *,
    parent_logdir: Path | None = None,
) -> Path | None:
    """Return the owning parent logdir for this originating run.

    Agent IDs are not globally unique and completed entries stay in
    ``_subagents``. Never resolve ownership from the newest matching ID —
    that cross-routes an older run onto a later conversation that reused
    the same ID. Prefer the originating run's stored ``parent_logdir``.
    """
    if parent_logdir is not None:
        return Path(parent_logdir).resolve()

    current = threading.current_thread()
    with _subagents_lock:
        matches = [item for item in _subagents if item.agent_id == agent_id]
    if not matches:
        return None
    for item in reversed(matches):
        if item.thread is current:
            return item.parent_logdir
    if len(matches) == 1:
        return matches[0].parent_logdir
    logger.warning(
        "Reused agent_id '%s' has %d registry entries; "
        "pass parent_logdir from the originating run",
        agent_id,
        len(matches),
    )
    return None


def notify_completion(
    agent_id: str,
    status: Status,
    summary: str,
    *,
    parent_logdir: Path | None = None,
    parent_branch: str | None = None,
    run: Subagent | None = None,
) -> None:
    """Deliver to the owning server session or queue for the parent to consume.

    Pass the originating ``run`` so the notice is dropped when the parent already
    read the result (see ``mark_result_delivered``). The agent ID can't tell:
    a continuation reuses it. Server clients get their event either way.
    """
    parent_logdir = _notification_parent(agent_id, parent_logdir=parent_logdir)
    parent_branch = _notification_branch(agent_id, parent_logdir, parent_branch)
    queued = False
    # Held across the wake. A parent that reads the result meanwhile can't leave
    # its tool call until the lock is free, so the wake finds it busy and the
    # notice is queued, where the read then drops it.
    with run._delivery_lock if run is not None else nullcontext():
        delivered = run is not None and run.result_delivered
        woken = _notify_server(
            parent_logdir,
            agent_id,
            status,
            summary,
            wake=not delivered,
            branch=parent_branch,
        )
        if not woken and not delivered:
            notice = (parent_logdir, agent_id, status, summary, parent_branch)
            _completion_queue.put(notice)
            if run is not None:
                object.__setattr__(run, "queued_notice", notice)
            queued = True
    if not queued:
        _play_completion_cue(status)
        return
    from ...util.notification_ready import signal

    signal(parent_logdir)
    logger.debug(
        "Queued completion notification for subagent '%s': %s",
        agent_id,
        status,
    )


def mark_result_delivered(run: Subagent) -> None:
    """Record that the parent has ``run``'s result, and drop its queued notice.

    A result is published before its notice is queued, so a wait can return in
    between: the mark then makes ``notify_completion`` skip the notice.
    """
    with run._delivery_lock:
        object.__setattr__(run, "result_delivered", True)
        notice = run.queued_notice
        object.__setattr__(run, "queued_notice", None)
        if notice is None:
            return
        with _completion_queue.mutex:
            try:
                _completion_queue.queue.remove(notice)
            except ValueError:
                return  # already announced
    _play_completion_cue(notice[2])


def _notify_server(
    parent_logdir: Path | None,
    agent_id: str,
    status: Status,
    summary: str,
    *,
    wake: bool = True,
    branch: str = "main",
) -> bool:
    """Expose a notification over SSE and optionally wake its server session."""
    if parent_logdir is None:
        return False
    try:
        from ...server.session_models import SessionManager

        conversation_id = parent_logdir.name
        sessions = SessionManager.get_sessions_for_conversation(conversation_id)
        if not sessions:
            return False
        SessionManager.add_event(
            conversation_id,
            {
                "type": "watch_event",
                "kind": "subagent",
                "status": status,
                "ref": agent_id,
                "message": summary,
            },
        )
        if not wake:
            return True
        return SessionManager.request_watch_wake(
            conversation_id,
            _completion_message(agent_id, status, summary),
            branch=branch,
        )
    except Exception:
        # CLI-only deployments need no server package or session state. Delivery
        # remains queued for STEP_PRE/LOOP_CONTINUE even when server wake fails.
        logger.debug("Could not wake server for subagent %s", agent_id, exc_info=True)
        return False


def _session_end_subagent_cleanup(
    manager: "LogManager",
    **kwargs,
) -> Generator[Message | StopPropagation, None, None]:
    """Cancel orphaned subagents when the parent session ends.

    Registered as a SESSION_END hook via ToolSpec.hooks so it is only
    loaded when the subagent tool is active.  Snapshots the running
    subagent list under the module lock and cancels each still-running
    subagent that has no terminal cached result.

    Only cancels subagents whose ``parent_logdir`` matches the ending
    session's logdir, preventing cross-conversation interference in
    multi-session server deployments.  Subagents with no ``parent_logdir``
    (spawned outside a tracked session) are skipped conservatively.

    Subprocess-mode subagents receive SIGTERM → SIGKILL after 5s (handled
    by ``subagent_cancel`` internally).  Thread-mode subagents have their
    result pre-marked as cancelled so the orchestrator will not block
    waiting for them. The tool they are running is stopped, and the thread
    ends at its next checkpoint or when the process exits.

    Bounded: the per-agent cancel wait is capped at ~5s (subprocess
    SIGKILL escalation); the overall hook never blocks indefinitely.
    """
    from .api import subagent_cancel  # avoid circular import

    session_logdir = manager.logdir

    with _subagents_lock:
        snapshot = list(_subagents)

    for sa in snapshot:
        # Only cancel subagents that belong to this session.
        # Skipping unknown-owner subagents (parent_logdir=None) is the safe
        # default: we can't prove ownership, so we don't risk cross-session kills.
        if sa.parent_logdir is None or sa.parent_logdir != session_logdir:
            continue

        with _subagent_results_lock:
            has_terminal = sa.agent_id in _subagent_results

        if has_terminal:
            continue
        if not sa.is_running():
            continue

        logger.warning("SESSION_END: cancelling unfinished subagent '%s'", sa.agent_id)
        try:
            subagent_cancel(sa.agent_id)
        except Exception as e:
            logger.warning(
                "SESSION_END: error cancelling subagent '%s': %s", sa.agent_id, e
            )

    yield from ()


def _remember_progress(
    agent_id: str,
    message: str,
    parent_logdir: Path | None,
    parent_branch: str | None,
    *,
    run: Subagent | None = None,
) -> None:
    """Attach the latest progress to its exact originating Subagent run.

    Queues only carry delivery; draining one must not erase what a snapshot
    shows. Exact identity comes from an explicit ``run`` or the executing thread for
    thread-mode progress. There is no newest-by-agent_id fallback: a late
    update from an old run whose ID was reused must never overwrite the
    successor's progress. Branch and owner are checked even when a thread
    matches, because callers can pass explicit ownership that disagrees.
    """
    if parent_logdir is None:
        return
    branch = parent_branch or "main"
    if run is None:
        current = threading.current_thread()
        with _subagents_lock:
            matches = [
                s
                for s in _subagents
                if s.agent_id == agent_id
                and s.thread is current
                and s.parent_logdir == parent_logdir
                and (s.parent_branch or "main") == branch
            ]
        run = matches[-1] if matches else None
    if (
        run is None
        or run.agent_id != agent_id
        or run.parent_logdir != parent_logdir
        or (run.parent_branch or "main") != branch
    ):
        return
    # Subagent is frozen; this runtime-only field is mutated like the other
    # post-spawn fields (process, thread, acp_session_id).
    object.__setattr__(run, "latest_progress", message)


def notify_progress(
    agent_id: str,
    message: str,
    *,
    parent_logdir: Path | None = None,
    parent_branch: str | None = None,
) -> None:
    """Queue progress for delivery to its owning parent conversation."""
    parent_logdir = _notification_parent(agent_id, parent_logdir=parent_logdir)
    # Keep the legacy direct-library tuple when no owner exists. Owned updates
    # capture their run's branch now, never by a reused agent ID at drain time.
    if parent_logdir is None:
        _progress_queue.put((parent_logdir, agent_id, message))
    else:
        parent_branch = _notification_branch(agent_id, parent_logdir, parent_branch)
        _progress_queue.put(
            (
                parent_logdir,
                agent_id,
                message,
                parent_branch,
            )
        )
    _remember_progress(agent_id, message, parent_logdir, parent_branch)
    from ...util.notification_ready import signal

    signal(parent_logdir)
    logger.debug(f"Queued progress notification for subagent '{agent_id}'")
    _notify_server(parent_logdir, agent_id, "running", message, wake=False)


def _subagent_completion_hook(
    manager: "LogManager",
    interactive: bool = False,
    prompt_queue: object | None = None,
    no_confirm: bool = False,
    notification_branch: str | None = None,
    subagent_drain: bool = False,
) -> Generator[Message, None, None]:
    """Check for completed subagents and yield notification messages.

    This hook is triggered during each chat loop iteration via LOOP_CONTINUE.
    It checks the completion queue and yields system messages for any
    finished subagents, allowing the orchestrator to react naturally.

    Also drains the progress queue and delivers intermediate updates as
    ⏳ system messages.
    """

    if subagent_drain:
        # The closing loop admits terminal records through its fixed deadline
        # and watch_autowake policy, not incidental STEP_PRE boundaries.
        return
    manager_logdir = getattr(manager, "logdir", None)

    # Drain only this parent's records and leave foreign records queued.
    progress_updates: list[tuple[str, str]] = []
    with _progress_queue.mutex:
        retained_progress = type(_progress_queue.queue)()
        for item in _progress_queue.queue:
            parent_logdir, agent_id, message, *origin = item
            if (parent_logdir is None or parent_logdir == manager_logdir) and (
                notification_branch is None
                or (origin[0] if origin else "main") == notification_branch
            ):
                progress_updates.append((agent_id, message))
            else:
                retained_progress.append(item)
        _progress_queue.queue = retained_progress

    for agent_id, message in progress_updates:
        msg = progress_message(agent_id, message)
        logger.debug("Delivering subagent progress notification: %s", msg.content)
        yield msg

    notifications: list[tuple[str, Status, str]] = []
    with _completion_queue.mutex:
        retained_completions = type(_completion_queue.queue)()
        for item in _completion_queue.queue:
            parent_logdir, agent_id, status, summary, _parent_branch = (
                _unpack_completion(item)
            )
            if (parent_logdir is None or parent_logdir == manager_logdir) and (
                notification_branch is None
                or (_parent_branch or "main") == notification_branch
            ):
                notifications.append((agent_id, status, summary))
            else:
                retained_completions.append(item)
        _completion_queue.queue = retained_completions

    for agent_id, status, summary in notifications:
        _play_completion_cue(status)
        message = _completion_message(agent_id, status, summary)
        logger.debug("Delivering subagent notification: %s", message.content)
        yield message


def _subagent_loop_completion_hook(
    manager: "LogManager",
    interactive: bool = False,
    prompt_queue: object | None = None,
    no_confirm: bool = False,
    notification_branch: str | None = None,
    subagent_drain: bool = False,
) -> Generator[Message, None, None]:
    """LOOP_CONTINUE delivery scoped to the active branch, like STEP_PRE.

    Records for another branch stay queued until that branch is current,
    instead of entering whichever branch happens to be active.
    """
    if subagent_drain:
        return
    if notification_branch is None:
        branch = getattr(manager, "current_branch", None)
        notification_branch = branch if isinstance(branch, str) else None
    if not interactive and not prompt_queue:
        from .drain import drain_timeout

        if drain_timeout() > 0:
            # Opt-in closing windows admit results through their fixed deadline.
            return
        # Disabled draining avoids waiting for running children, not delivery
        # of terminal results already queued by the final response. Progress
        # alone must not restart generation at this boundary.
        if manager.logdir is not None:
            for agent_id, status, summary, _ in take_queued_completions(
                manager.logdir, branch=notification_branch
            ):
                yield _completion_message(agent_id, status, summary)
        return
    yield from _subagent_completion_hook(
        manager,
        interactive=interactive,
        prompt_queue=prompt_queue,
        no_confirm=no_confirm,
        notification_branch=notification_branch,
    )


def progress_message(agent_id: str, message: str) -> Message:
    """Format a progress update identically for CLI hooks and server wakeups."""
    return Message("system", f"⏳ Subagent '{agent_id}' progress: {message}")


def _same_parent(left: Path | None, right: Path) -> bool:
    if left is None:
        return False
    return Path(left).resolve() == Path(right).resolve()


def take_queued_progress(
    parent_logdir: Path, *, branch: str | None = None
) -> list[tuple[str, str]]:
    """Remove queued progress belonging to one parent conversation."""
    parent = Path(parent_logdir).resolve()
    taken: list[tuple[str, str]] = []
    with _progress_queue.mutex:
        retained = type(_progress_queue.queue)()
        for item in _progress_queue.queue:
            item_parent, agent_id, message, *origin = item
            if _same_parent(item_parent, parent) and (
                branch is None or (origin[0] if origin else "main") == branch
            ):
                taken.append((agent_id, message))
            else:
                retained.append(item)
        _progress_queue.queue = retained
    return taken


def _unpack_completion(
    item: tuple,
) -> tuple[Path | None, str, Status, str, str | None]:
    """Normalize a queued completion, including legacy 4-tuples without a branch."""
    parent_logdir, agent_id, status, summary, *rest = item
    parent_branch = rest[0] if rest else None
    return parent_logdir, agent_id, status, summary, parent_branch


def _play_completion_cue(status: Status) -> None:
    """Signal delivery to the server or local parent, outside queue locks.

    Status polls and waits may observe the same result many times. Only its
    notification makes a sound, or the first read that replaces it.
    Explicit cancellation
    is acknowledged directly in the API and may never queue a notification.
    """
    from ...util.sound import play_tool_sound

    if status in ("success", "timeout"):
        play_tool_sound(status)
    elif status in ("failure", "budget_exceeded"):
        play_tool_sound("error")


def take_queued_completions(
    parent_logdir: Path,
    *,
    branch: str | None = None,
    play_cues: bool = True,
) -> list[tuple[str, Status, str, str]]:
    """Remove one parent's completions. Server retries defer cues until acceptance."""
    parent = Path(parent_logdir).resolve()
    taken: list[tuple[str, Status, str, str]] = []
    with _completion_queue.mutex:
        retained = type(_completion_queue.queue)()
        for item in _completion_queue.queue:
            item_parent, agent_id, status, summary, parent_branch = _unpack_completion(
                item
            )
            if _same_parent(item_parent, parent) and (
                branch is None or (parent_branch or "main") == branch
            ):
                taken.append((agent_id, status, summary, parent_branch or "main"))
            else:
                retained.append(item)
        _completion_queue.queue = retained
    if play_cues:
        for _, status, _, _ in taken:
            _play_completion_cue(status)
    return taken


def _notification_branch(
    agent_id: str,
    parent_logdir: Path | None,
    parent_branch: str | None = None,
) -> str:
    """Return the originating run's captured branch, never a later reused ID."""
    if parent_branch:
        return parent_branch

    current = threading.current_thread()
    with _subagents_lock:
        matches = [item for item in _subagents if item.agent_id == agent_id]

    for item in matches:
        if item.thread is current and item.parent_branch:
            return item.parent_branch

    if parent_logdir is not None:
        resolved = Path(parent_logdir).resolve()
        parent_matches = [
            item
            for item in matches
            if item.parent_logdir is not None
            and Path(item.parent_logdir).resolve() == resolved
            and item.parent_branch
        ]
        if len(parent_matches) == 1:
            return parent_matches[0].parent_branch or "main"
        if len(parent_matches) > 1:
            logger.warning(
                "Reused agent_id '%s' has %d parent-branch candidates; "
                "pass parent_branch from the originating run",
                agent_id,
                len(parent_matches),
            )
            return "main"

    if len(matches) == 1 and matches[0].parent_branch:
        return matches[0].parent_branch
    return "main"


def _timeout_is_resumable(agent_id: str) -> bool:
    """Whether a timed-out child can resume in the same conversation.

    Unknown or reused IDs cannot identify the originating run, so omit the
    hint. The optional conversation-path check must never suppress delivery
    of the timeout notice if the filesystem is unavailable.
    """
    with _subagents_lock:
        matches = [s for s in _subagents if s.agent_id == agent_id]
    if len(matches) != 1:
        return False
    # Outside the registry lock: continuation_blocker() reads the result cache
    # through Subagent._cached_result(), which takes _subagents_lock itself.
    try:
        return matches[0].continuation_blocker() is None
    except OSError:
        logger.debug("Could not check continuation for %s", agent_id, exc_info=True)
        return False


def _completion_message(agent_id: str, status: Status, summary: str) -> Message:
    """Format a completion identically for CLI hooks and server wakeups."""
    if status == "success":
        content = f"✅ Subagent '{agent_id}' completed: {summary}"
    elif status == "clarification_needed":
        content = (
            f"❓ Subagent '{agent_id}' needs clarification: {summary}\n"
            f"Call subagent_reply('{agent_id}', '<your answer>') to continue."
        )
    elif status == "timeout":
        content = f"⏱️ Subagent '{agent_id}' timed out: {summary}"
        if _timeout_is_resumable(agent_id):
            content += (
                "\nIts conversation is intact. Once its execution has stopped, "
                f"call subagent_continue('{agent_id}', "
                "'<next instruction>') to resume it instead of redoing its work."
            )
    elif status == "blocked_external":
        content = (
            f"⏸️ Subagent '{agent_id}' yielded, blocked on an external condition: "
            f"{summary}\n"
            f"Once the condition is met, call subagent_continue('{agent_id}', "
            "'<message>') to resume the same conversation."
        )
    else:
        content = f"❌ Subagent '{agent_id}' failed: {summary}"
    return Message(
        "system",
        content,
        metadata={"subagent_completion": {"agent_id": agent_id, "status": status}},
    )


def _subagent_cancel_checkpoint(
    manager: "LogManager",
) -> Generator[Message, None, None]:
    """STEP_PRE cooperative cancel checkpoint for thread-mode subagents.

    Registered at STEP_PRE so it fires before each LLM generation step.

    Fast-path design: two O(1) guards keep overhead minimal for the common case
    (no cancel, not inside a subagent thread):
      1. Thread-local check — no-op when called in the parent's loop.
      2. One stat() per step — no-op when logdir/control.jsonl doesn't exist.

    On cancel op: appends a partial-work note to the conversation, writes
    ``cancelled`` status to the result cache (first-writer-wins), then raises
    ``SessionCompleteException`` so ``chat()`` exits cleanly and the thread's
    semaphore slot is released.
    """
    import json

    # Fast path: hook fires in every loop, including the parent's own loop in
    # thread mode.  Only subagent threads have agent_id set in thread-local.
    from .execution import get_current_agent_id  # avoid circular at module level

    agent_id = get_current_agent_id()
    if agent_id is None:
        return

    # Fast path: one stat() per step — no allocation when no control file.
    control_file = manager.logdir / "control.jsonl"
    if not control_file.exists():
        return

    try:
        content = control_file.read_text(encoding="utf-8")
    except OSError:
        return

    for line in content.splitlines():
        try:
            entry = json.loads(line)
        except json.JSONDecodeError:
            continue
        if entry.get("op") == "cancel":
            # Import here to avoid circular at module level (complete → hooks is safe,
            # but execution → hooks already creates a cycle if we put it at top).
            from ..complete import SessionCompleteException

            yield Message(
                "system",
                f"Subagent '{agent_id}' received cancel signal — stopping at cooperative checkpoint.",
            )
            # First-writer-wins: keeps 'success' if agent already completed naturally.
            cancelled_result = ReturnType(
                "cancelled", "Cancelled by orchestrator via checkpoint"
            )
            set_subagent_result_if_absent(agent_id, cancelled_result)
            raise SessionCompleteException("Cancelled at cooperative checkpoint")
