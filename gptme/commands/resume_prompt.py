"""Replacement startup prompt for a CLI/TUI resume that asks for another one.

A resume keeps the persisted system prompt, which names the model and tool
format the conversation was created with. ``-m <other-model>`` switches both,
so the frontend appends a fresh prompt generation, as ``/model`` does. An
explicit ``--system``, ``--context``, ``--no-workspace``, agent profile or tool
choice that differs from the conversation's own does the same. ``-w`` and
``--agent-path`` replace the old workspace's or agent's instructions with those
of the new place.
"""

import logging
import os
from dataclasses import asdict, dataclass, field
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Iterable
    from pathlib import Path

    from click import Context

    from ..logmanager import LogManager
    from ..message import Message, MessageMetadata
    from ..profiles import Profile
    from ..prompts import ContextMode

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ResumePromptArgs:
    """The explicit prompt choices of a run, for a later replacement prompt.

    ``--system``, ``--no-workspace`` and ``--context-include`` are not part of
    the chat config. :func:`stamp_prompt_args` records them on the prompt they
    shaped, so a replacement does not fall back to the default prompt.
    """

    system_prompt: str | None = None
    context_mode: "ContextMode | None" = None
    context_include: list[str] | None = None
    # Whether this run chose the conversation's tools (``--tools``, an
    # ``--agent-profile`` that is not the one already saved, or the same
    # profile when it replaces the saved tool list). Repeating the saved
    # profile without changing its tools is not a new choice. About the run,
    # not the prompt, so it is not recorded.
    tools_given: bool = field(default=False, compare=False)
    # A replacement may describe an environment-only tool override. Restore its
    # tool instructions when a later resume loads the saved conversation's tools.
    tools_for_this_run: bool = field(default=False, compare=False)
    # The ``--agent-profile`` typed for this run.
    profile_given: str | None = field(default=None, compare=False)
    # Likewise for ``--context``/``--no-workspace`` typed for this run.
    context_given: bool = field(default=False, compare=False)


def cli_resume_prompt_args(
    ctx: "Context",
    system_prompt: str | None,
    context_include: tuple[str, ...],
    no_workspace: bool,
    tools_for_this_run: bool,
) -> ResumePromptArgs:
    """Select explicit CLI choices; environment values must not change a resume.

    With -m, -w, --agent-path, another --system, context, profile or tools,
    chat() appends a replacement prompt, from this run's choices or else the
    recorded ones. GPTME_PROMPT_SYSTEM, GPTME_NO_WORKSPACE and GPTME_CONTEXT
    don't count: the environment never changes a resumed conversation for good.
    Repeating the profile already saved with the conversation is not a new
    tool choice.
    """
    from click.core import ParameterSource

    from ..config import get_config  # fmt: skip

    def command_line(param: str) -> bool:
        return ctx.get_parameter_source(param) == ParameterSource.COMMANDLINE

    system_given = command_line("prompt_system")
    context_given = command_line("context_include") or command_line("no_workspace")
    profile_given = (
        ctx.params.get("agent_profile") if command_line("agent_profile") else None
    )
    saved_profile = get_config()._cli_resume_saved_profile
    tools_changed = get_config()._cli_resume_tools_changed
    return ResumePromptArgs(
        system_prompt if system_given else None,
        *(
            context_selection(context_include, no_workspace)
            if context_given
            else (None, None)
        ),
        tools_given=not tools_for_this_run
        and (
            command_line("tool_allowlist")
            or tools_changed
            or profile_given is not None
            and profile_given != saved_profile
        ),
        tools_for_this_run=tools_for_this_run,
        profile_given=profile_given,
        context_given=context_given,
    )


def stamp_prompt_args(
    messages: "list[Message]", args: ResumePromptArgs
) -> "list[Message]":
    """Record ``args`` on the first message of a startup prompt."""
    if not messages or args == ResumePromptArgs():
        return messages
    first = messages[0]
    prompt_args = asdict(args)
    for about_the_run in (
        "tools_given",
        "tools_for_this_run",
        "profile_given",
        "context_given",
    ):
        del prompt_args[about_the_run]
    metadata: MessageMetadata = {
        **(first.metadata or {}),
        "prompt_args": {**prompt_args, "source": "cli"},
    }
    return [first.replace(metadata=metadata), *messages[1:]]


def saved_prompt_args(
    log: "Iterable[Message]", *, chat_system_prompt: str | None = None
) -> ResumePromptArgs:
    """The prompt choices the newest startup prompt in ``log`` was made with."""
    from ..prompts.workspace import has_no_workspace  # fmt: skip

    messages = list(log)
    for msg in reversed(messages):
        saved = (msg.metadata or {}).get("prompt_args")
        if saved:
            system_prompt = saved.get("system_prompt")
            # Older replacements recorded the server's added text as --system.
            # New stamps distinguish explicit CLI text even when it is identical.
            if saved.get("source") != "cli" and system_prompt == chat_system_prompt:
                system_prompt = None
            return ResumePromptArgs(
                system_prompt,
                saved.get("context_mode"),
                saved.get("context_include"),
            )
    if has_no_workspace(messages):
        return ResumePromptArgs(None, "selective", [])
    return ResumePromptArgs()


def _prompt_args_were_recorded(log: "Iterable[Message]") -> bool:
    """Whether a prompt in ``log`` recorded its ``--system`` choice.

    ``stamp_prompt_args`` writes ``prompt_args`` whenever any choice differs
    from the defaults, including ``system_prompt`` set to nothing. That record
    says no custom ``--system`` was used. A log with no ``prompt_args`` at all
    does not.
    """
    return any((msg.metadata or {}).get("prompt_args") for msg in log)


def is_resume_only_prompt(msg: "Message") -> bool:
    """True for a prompt appended after the saved turns on resume.

    Agent-profile re-applications (``resume_key``) and replacement prompt
    generations (``prompt_generation``) carry no turn semantics, so they must
    not decide whether a resumed conversation waits for input.
    """
    meta = msg.metadata
    return bool(meta) and ("resume_key" in meta or "prompt_generation" in meta)  # type: ignore[operator]


def context_selection(
    context_include: tuple[str, ...], no_workspace: bool
) -> "tuple[ContextMode | None, list[str] | None]":
    """Map ``--context-include``/``--no-workspace`` to ``get_prompt`` arguments.

    Either flag implies selective mode; ``--no-workspace`` includes nothing.
    """
    mode: ContextMode | None = (
        "selective" if (context_include or no_workspace) else None
    )
    if no_workspace:
        return mode, []
    if context_include:
        return mode, [item for val in context_include for item in val.split(",")]
    return mode, None


def _prompt_is_stale(
    log: "Iterable[Message]", model: str, tool_format: str, *, fallback: bool
) -> bool:
    """Whether the newest startup prompt in ``log`` targets another model/format.

    Prompts stamp the model and tool format they were generated for, so a retry
    after a startup failure (config already saved, prompt never appended) still
    sees the mismatch. An empty stamped model (the server had none configured)
    is unknown, not stale. Logs from before the stamp fall back to ``fallback``.
    """
    for msg in reversed(list(log)):
        meta = msg.metadata or {}
        if "prompt_tool_format" in meta:
            prompt_model = meta.get("prompt_model")
            return meta["prompt_tool_format"] != tool_format or bool(
                prompt_model and prompt_model != model
            )
    return fallback


def _prompt_is_elsewhere(
    log: "Iterable[Message]",
    workspace: "Path | None",
    agent: "Path | None",
    *,
    fallback: bool,
) -> bool:
    """Whether the newest startup prompt in ``log`` was made for another place.

    ``-w`` and ``--agent-path`` change the workspace and agent whose files
    (``AGENTS.md``, context_cmd, ...) the prompt carries. Where the prompt does
    not name a workspace (from before the stamp, or made without one), the
    saved config decides: ``fallback``.
    """
    from ..prompts import _stamp_path  # fmt: skip

    for msg in reversed(list(log)):
        meta = msg.metadata or {}
        if "prompt_tool_format" in meta:
            prompt_workspace = meta.get("prompt_workspace")
            if not prompt_workspace:
                return fallback
            return prompt_workspace != _stamp_path(workspace) or (
                meta.get("prompt_agent") != _stamp_path(agent)
            )
    return fallback


def _prompt_has_other_tools(
    log: "Iterable[Message]", *, only_transient: bool = False
) -> bool:
    """Whether the newest startup prompt in ``log`` describes other tools than loaded.

    A prompt from before the tools were stamped counts as another one.
    """
    from ..tools import get_tools  # fmt: skip

    for msg in reversed(list(log)):
        meta = msg.metadata or {}
        if "prompt_tool_format" in meta:
            if only_transient and not meta.get("prompt_tools_transient"):
                return False
            return meta.get("prompt_tools") != sorted(t.name for t in get_tools())
    return not only_transient


def _prompt_has_other_profile(
    log: "Iterable[Message]", profile: str | None, *, saved_profile: str | None
) -> bool:
    """Whether the newest startup prompt in ``log`` was made with another profile.

    A prompt from before the profile was stamped uses the profile saved with
    the conversation. Repeating that one is not a change: the prompt has no
    recorded ``--system``, and rebuilding it would drop that text.
    """
    for msg in reversed(list(log)):
        meta = msg.metadata or {}
        if "prompt_tool_format" in meta:
            if "prompt_profile" in meta:
                return meta.get("prompt_profile") != profile
            return saved_profile != profile
    return saved_profile != profile


def _prompt_generation_is_incomplete(log: "Iterable[Message]") -> bool:
    """Whether the newest replacement prompt was saved before all of it.

    The first message carries ``prompt_generation_len``. Fewer messages than
    that means an interrupt landed between them. A prompt from before the
    length was recorded has no such key and is left alone.
    """
    messages = list(log)
    latest: str | None = None
    for msg in reversed(messages):
        generation = (msg.metadata or {}).get("prompt_generation")
        if generation:
            latest = generation
            break
    if latest is None:
        return False
    count = 0
    expected: int | None = None
    for msg in messages:
        meta = msg.metadata or {}
        if meta.get("prompt_generation") != latest:
            continue
        count += 1
        length = meta.get("prompt_generation_len")
        if isinstance(length, int):
            expected = length
    return expected is not None and count < expected


# Saved together by a resume that switches them, so restored together.
_MODEL_FIELDS = ("model", "tool_format")
_PROFILE_FIELDS = ("agent_profile", "tools", "implicit_watch", "profile_tool_spec")


def undo_unfinished_model_switch() -> None:
    """Put the saved chat config back if a ``-m`` switch never took effect.

    ``-m`` is saved before the provider starts. If startup then fails (missing
    key, mistyped model, Ctrl-C), the conversation would stay on a model that
    doesn't work, and a retry would see no switch and keep the old prompt.
    """
    from ..config import ChatConfig, _config_var  # fmt: skip
    from ..config.chat import chat_config_lock  # fmt: skip

    # Not get_config(): this also runs when the config file could not be read,
    # and loading it again would raise in place of the error already shown.
    config = _config_var.get()
    if config is None:
        return
    undo, config._cli_resume_undo = config._cli_resume_undo, None
    if undo is None or config.chat is None:
        return
    before, written = undo
    logdir = before._logdir
    if logdir is None:
        return
    try:
        # No other process saves between the comparison and the write.
        with chat_config_lock(logdir):
            saved = ChatConfig.from_logdir(logdir)
            # Put back only what is still as this run saved it: another process
            # may have switched the model or profile since, and its choice stays.
            restored = False
            for fields in (_MODEL_FIELDS, _PROFILE_FIELDS):
                # A key that save() leaves out has the field's default.
                ours = {f: written.get(f, getattr(ChatConfig, f)) for f in fields}
                if any(getattr(before, f) != ours[f] for f in fields) and all(
                    getattr(saved, f) == ours[f] for f in fields
                ):
                    for f in fields:
                        setattr(saved, f, getattr(before, f))
                    restored = True
            if restored:
                saved.save()
    except (OSError, ValueError) as e:
        logger.warning("Could not restore the conversation's model: %s", e)


def append_cli_resume_prompt(manager, *, model: str | None, tool_format: str) -> None:
    """Append a replacement prompt when this run's flags ask for another one."""
    from ..config import get_config  # fmt: skip
    from ..prompts import _full_model_name  # fmt: skip
    from .llm import _replacement_prompt  # fmt: skip

    config = get_config()
    args, changed = config._cli_resume_prompt, config._cli_resume_model_changed
    if args is None or config.chat is None:
        return
    # Used once: a nested chat() in this process must not see it.
    config._cli_resume_prompt = None
    # A log from before the stamps may hold a custom --system nobody recorded.
    # Keep it unless the format changed or an explicit prompt/tool choice replaces it.
    saved_format = config._cli_resume_saved_format
    fallback = bool(changed) and saved_format != tool_format
    # Without -m the saved config already holds any model a failed earlier start
    # persisted, so the stamp check still catches the stale prompt on a retry.
    full_model = _full_model_name(model or config.chat.model)
    # Repeating the recorded --system changes nothing. One that was never recorded
    # replaces the prompt once: gptme.toml may have changed since, so its value
    # does not tell which prompt the conversation has.
    saved = saved_prompt_args(manager.log, chat_system_prompt=config.chat.system_prompt)
    other_system = (
        bool(args.system_prompt) and args.system_prompt != saved.system_prompt
    )
    other_context = args.context_given and (
        (args.context_mode, args.context_include)
        != (saved.context_mode, saved.context_include)
    )
    # A prompt made under a run-only tool override is replaced even when this
    # run chose no tools: the saved tools are back.
    other_tools = _prompt_has_other_tools(
        manager.log, only_transient=not args.tools_given
    )
    # A previous process may have saved the profile before publishing its prompt.
    # Compare persistent state even on a plain resume; environment profiles remain
    # run-only and must not replace the persistent prompt.
    other_profile = _prompt_has_other_profile(
        manager.log,
        args.profile_given or config.chat.agent_profile,
        saved_profile=config._cli_resume_saved_profile,
    )
    # Repeating the saved name is not itself a change. It is once that
    # profile's instructions were edited and the unmarked prompt still holds
    # the old copy: --agent-profile NAME is how the warning says to keep only
    # the new ones. An environment profile must not take this path.
    if (
        not other_profile
        and args.profile_given
        and args.profile_given == config._cli_resume_saved_profile
        and _edited_profile_left_in_unstamped_prompt(manager.log, args.profile_given)
    ):
        other_profile = True
    stale = _prompt_is_stale(manager.log, full_model, tool_format, fallback=fallback)
    incomplete = _prompt_generation_is_incomplete(manager.log)
    # -w or --agent-path: the prompt carries the old workspace's or agent's files.
    elsewhere = _prompt_is_elsewhere(
        manager.log,
        config.chat.workspace,
        config.chat.agent,
        fallback=bool(config._cli_resume_place_changed),
    )
    unstamped = not any("prompt_tool_format" in (m.metadata or {}) for m in manager.log)
    if unstamped:
        # Don't drop a custom --system nobody recorded just because the place moved.
        if elsewhere and not (
            stale
            or incomplete
            or other_system
            or other_context
            or other_tools
            or other_profile
        ):
            logger.warning(
                "This conversation is from an older gptme, so its system prompt is "
                "kept: the model is not given the instructions of the new workspace "
                "or agent. To load them, resume with --system full."
            )
        elsewhere = False
    if not (
        other_system
        or other_context
        or other_tools
        or other_profile
        or elsewhere
        or stale
        or incomplete
    ):
        project = config.project
        if not args.system_prompt and project and project.system == "full-noexamples":
            logger.warning(
                "System prompt full-noexamples has no effect when resuming an "
                "existing conversation; the persisted system prompt is kept unchanged"
            )
        config._cli_resume_undo = None
        return
    # A startup prompt is the leading pinned system run. A headless failure
    # logs an unpinned error before any prompt exists, and tool output is a
    # system message later on. Neither is an old prompt.
    has_old_prompt = any(m.pinned for m in _leading_system_messages(manager.log))
    if (
        unstamped
        and has_old_prompt
        and not args.system_prompt
        and not saved.system_prompt
        and not _prompt_args_were_recorded(manager.log)
    ):
        # gptme#8269: nothing says whether this prompt came from a custom
        # --system. The old prompt stays in the log, but the model stops getting it.
        logger.warning(
            "This conversation is from an older gptme, which did not record "
            "whether it was started with --system. Its system prompt is replaced "
            "now, so custom instructions given with --system no longer reach the "
            "model; the old prompt stays in %s. To give them again, resume with "
            "--system 'YOUR INSTRUCTIONS'.",
            manager.logfile,
        )
    # The live chat config carries this run's modes; the saved one is the
    # conversation's original, so a headless run would get an interactive prompt.
    messages = list(
        _replacement_prompt(
            config.chat,
            model=full_model,
            tool_format=tool_format,  # type: ignore[arg-type]
            previous_messages=manager.log,
            system_prompt=args.system_prompt,
            context_mode=args.context_mode,
            context_include=args.context_include,
        )
    )
    if messages:
        messages[0] = messages[0].replace(
            metadata={
                **(messages[0].metadata or {}),
                "prompt_generation_len": len(messages),
            }
        )
    for msg in messages:
        if args.tools_for_this_run and "prompt_tool_format" in (msg.metadata or {}):
            msg = msg.replace(
                metadata={**(msg.metadata or {}), "prompt_tools_transient": True}
            )
        manager.append(msg)
        # The first message carries the prompt's model, tools and profile. From here
        # on the saved config belongs to it: an interrupt must not undo only that.
        get_config()._cli_resume_undo = None


def with_replaced_section(log: "Iterable[Message]", msg: "Message") -> "Message":
    """Name the profile section of the startup prompt that ``msg`` replaces.

    Only a section stamped as ``prompt_profile_text`` counts. Text that merely
    looks like one, in a custom ``--system``, is the user's own and stays.
    """
    if (msg.metadata or {}).get("resume_key") != "agent_profile":
        return msg
    for prompt in reversed(list(log)):
        meta = prompt.metadata or {}
        if "prompt_tool_format" in meta:
            text = meta.get("prompt_profile_text")
            if not text or text == msg.content:
                return msg
            return msg.replace(
                metadata={**(msg.metadata or {}), "resume_replaces": text}
            )
    return msg


def _edited_profile_left_in_unstamped_prompt(
    log: "Iterable[Message]", name: str
) -> bool:
    """Whether an unmarked prompt still holds an older copy of profile ``name``.

    Unmarked means no ``prompt_profile``. A 0.41.3 prompt can still carry
    ``prompt_tool_format``, and that stamp does not mark the section.
    The current instructions differ from the section in the prompt, including
    an edit that only shortens it. The header has to be there too: a prompt
    that never held this profile is not edited.
    """
    from ..profiles import get_profile  # fmt: skip

    profile = get_profile(name)
    if profile is None:
        return False
    if any("prompt_profile" in (m.metadata or {}) for m in log):
        return False
    # Empty instructions are a real edit: the old section would otherwise stay.
    current = profile.system_prompt or ""
    for msg in _leading_system_messages(log):
        if not isinstance(msg.content, str):
            continue
        body = _embedded_profile_body(msg.content, name)
        if body is not None and body != current:
            return True
    return False


def _embedded_profile_body(content: str, name: str) -> str | None:
    """The text under this profile's header, to the end of ``content``.

    The profile section is the last part of the core prompt. A heading inside
    the instructions is part of them: cutting there would make an unchanged
    profile look edited. A shorter edit is still contained in the old text, so
    checking whether the new text occurs anywhere in the message would miss it.
    """
    header = f"# Agent Profile: {name}\n\n"
    start = content.find(header)
    if start < 0:
        return None
    return content[start + len(header) :]


def _profile_left_in_old_prompt(log: "Iterable[Message]", msg: "Message") -> str | None:
    """The profile whose instructions ``msg`` leaves in an unmarked prompt.

    A startup prompt from before ``prompt_profile_text`` does not mark its profile
    section, and the user's own ``--system`` text may look like one, so it stays
    (gptme#8269). Such a prompt was made with the profile saved with the
    conversation, unless an older resume added that profile as its own message.
    One that has no instructions today is taken to have added none.

    A same-name ``GPTME_AGENT_PROFILE`` is re-applied without ``run_scope``.
    When its instructions were edited, that message is still a second copy.
    """
    from ..config import get_config  # fmt: skip
    from ..profiles import get_profile  # fmt: skip

    meta = msg.metadata or {}
    if meta.get("resume_key") != "agent_profile" or "resume_replaces" in meta:
        return None
    for prompt in reversed(list(log)):
        prompt_meta = prompt.metadata or {}
        if "prompt_tool_format" in prompt_meta:
            # Stamped together with prompt_profile_text, which marks the section.
            if "prompt_profile" in prompt_meta:
                return None
            break
    name = get_config()._cli_resume_saved_profile
    if not name:
        return None
    # Already the text this run would send. A matching header is not enough,
    # and neither is the new text being a prefix of a longer old section.
    if _prompt_has_this_profile_text(log, msg):
        return None
    # An older resume may have added the profile as a message of its own, which
    # this one supersedes. That message's text missing from the prompt is not
    # enough: an edit leaves the old copy in the prompt and the new text only
    # in the message. The profile was never in the prompt when its header is
    # absent too.
    applied = next(
        (
            m
            for m in reversed(list(log))
            if (m.metadata or {}).get("resume_key") == "agent_profile"
            and "run_scope" not in (m.metadata or {})
        ),
        None,
    )
    if applied is not None and not _leading_contains(
        log, applied.content, skip=applied
    ):
        header = f"# Agent Profile: {name}\n\n"
        if not _leading_contains(log, header, skip=applied):
            return None
    profile = get_profile(name)
    if profile is not None and not profile.system_prompt:
        return None
    return name


def _leading_system_messages(msgs: "Iterable[Message]") -> "list[Message]":
    """Return the leading contiguous run of system messages."""
    leading: list[Message] = []
    for msg in msgs:
        if msg.role != "system":
            break
        leading.append(msg)
    return leading


def _profile_message_parts(content: str) -> tuple[str, str] | None:
    """``(name, body)`` of a ``# Agent Profile:`` message, if it is one."""
    prefix = "# Agent Profile: "
    if not content.startswith(prefix):
        return None
    name, sep, body = content[len(prefix) :].partition("\n\n")
    if not sep or not name or "\n" in name:
        return None
    return name, body


def _prompt_has_this_profile_text(log: "Iterable[Message]", msg: "Message") -> bool:
    """Whether the leading prompt already holds exactly ``msg``'s instructions.

    Containment is the wrong test: a shortened profile is a prefix of the old
    section, and that is a case the warning exists for.
    """
    content = msg.content if isinstance(msg.content, str) else ""
    if not content:
        return False
    leading = _leading_system_messages(log)
    if any(isinstance(m.content, str) and m.content == content for m in leading):
        return True
    parsed = _profile_message_parts(content)
    if parsed is None:
        return False
    name, body = parsed
    return any(
        isinstance(m.content, str) and _embedded_profile_body(m.content, name) == body
        for m in leading
    )


def _leading_contains(
    log: "Iterable[Message]", text: str, *, skip: "Message | None" = None
) -> bool:
    """Whether a leading system message other than ``skip`` contains ``text``."""
    return any(
        m is not skip and isinstance(m.content, str) and text in m.content
        for m in _leading_system_messages(log)
    )


def _message_is_env_profile(msg: "Message") -> bool:
    """Whether ``msg`` is this run's ``GPTME_AGENT_PROFILE``.

    A different name sets ``run_scope``. The same name is re-applied without
    it, and the environment variable is what distinguishes that from a plain
    resume of the saved profile.
    """
    if (msg.metadata or {}).get("run_scope"):
        return True
    chosen = os.environ.get("GPTME_AGENT_PROFILE")
    content = msg.content if isinstance(msg.content, str) else ""
    return bool(chosen) and content.startswith(f"# Agent Profile: {chosen}\n")


def _apply_resume_msgs(manager: "LogManager", resume_msgs: "list[Message]") -> None:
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
    from ..message import is_other_run_msg  # fmt: skip

    if not resume_msgs:
        return

    for msg in resume_msgs:
        key = msg.metadata.get("resume_key") if msg.metadata else None
        content = msg.content if isinstance(msg.content, str) else ""
        msg = with_replaced_section(manager.log, msg)
        replaces = (msg.metadata or {}).get("resume_replaces")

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
            if replaces == (latest.metadata or {}).get("resume_replaces"):
                continue
        # Nothing of its own to say: needed only where an earlier one still applies.
        only_replaces = (msg.metadata or {}).get("resume_only_replaces")
        if only_replaces and latest is None and not replaces:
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

        # Only a profile message this run sends, and only when that profile
        # has instructions of its own. A duplicate, an instruction-less
        # profile, or text already in the startup prompt must not say the
        # run gets both.
        if not only_replaces and (
            kept := _profile_left_in_old_prompt(manager.log, msg)
        ):
            if _message_is_env_profile(msg):
                logger.warning(
                    "This conversation's system prompt is from an older gptme and "
                    "holds the instructions of profile '%s', which gptme cannot take "
                    "out of it. This run gets those as well as the instructions of "
                    "GPTME_AGENT_PROFILE. To use only the new profile, resume with "
                    "--agent-profile NAME: that saves it with the conversation and "
                    "replaces the old prompt.",
                    kept,
                )
            else:
                logger.warning(
                    "This conversation's system prompt is from an older gptme and "
                    "holds the instructions of profile '%s', which gptme cannot take "
                    "out of it. Those are an older copy: this run also sends the "
                    "profile's current instructions. To use only the current ones, "
                    "resume with --agent-profile %s.",
                    kept,
                    kept,
                )

        manager.append(msg)


def profile_resume_message(profile: "Profile", *, this_run_only: bool) -> "Message":
    """The resume message that applies ``profile``'s instructions.

    The saved log has no profile message when the conversation started without a
    profile, or in an older version. ``resume_key`` makes applying it idempotent
    across resumes, without looking at the text of other messages.

    ``resume_key`` replaces an earlier profile's message, so a profile without a
    prompt of its own still ends the previous one's. ``run_scope`` keeps one that
    only this run selected (``GPTME_AGENT_PROFILE``) out of later runs.
    """
    from ..message import RUN_SCOPE, Message

    metadata: MessageMetadata = {"resume_key": "agent_profile"}
    if not profile.system_prompt:
        metadata["resume_only_replaces"] = True
    if this_run_only:
        metadata["run_scope"] = RUN_SCOPE
    return Message(
        "system",
        f"# Agent Profile: {profile.name}\n\n"
        + (profile.system_prompt or "This profile adds no instructions."),
        hide=True,
        pinned=True,
        metadata=metadata,
    )
