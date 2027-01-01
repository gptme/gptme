"""Replacement startup prompt for a CLI/TUI resume that asks for another one.

A resume keeps the persisted system prompt, which names the model and tool
format the conversation was created with. ``-m <other-model>`` switches both,
so the frontend appends a fresh prompt generation, as ``/model`` does. An
explicit ``--system``, ``--context``, ``--no-workspace``, agent profile or
tool choice that differs from the conversation's own does the same.
"""

import logging
from dataclasses import asdict, dataclass, field
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Iterable

    from ..message import Message, MessageMetadata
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
    # Whether this run chose the conversation's tools (``--tools``,
    # ``--agent-profile``). About the run, not the prompt, so it is not recorded.
    tools_given: bool = field(default=False, compare=False)
    # A replacement may describe an environment-only tool override. Restore its
    # tool instructions when a later resume loads the saved conversation's tools.
    tools_for_this_run: bool = field(default=False, compare=False)
    # Likewise for ``--context``/``--no-workspace`` typed for this run.
    context_given: bool = field(default=False, compare=False)
    # The ``--agent-profile`` typed for this run.
    profile_given: str | None = field(default=None, compare=False)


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
        "context_given",
        "profile_given",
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


def _prompt_has_other_profile(log: "Iterable[Message]", profile: str) -> bool:
    """Whether the newest startup prompt in ``log`` was made with another profile.

    A prompt from before the profile was stamped counts as another one.
    """
    for msg in reversed(list(log)):
        meta = msg.metadata or {}
        if "prompt_tool_format" in meta:
            return meta.get("prompt_profile") != profile
    return True


def undo_unfinished_model_switch() -> None:
    """Put the saved chat config back if a ``-m`` switch never took effect.

    ``-m`` is saved before the provider starts. If startup then fails (missing
    key, mistyped model, Ctrl-C), the conversation would stay on a model that
    doesn't work, and a retry would see no switch and keep the old prompt.
    """
    from ..config import ChatConfig, _config_var  # fmt: skip

    # Not get_config(): this also runs when the config file could not be read,
    # and loading it again would raise in place of the error already shown.
    config = _config_var.get()
    if config is None:
        return
    before, config._cli_resume_undo = config._cli_resume_undo, None
    if before is None or before._logdir is None or config.chat is None:
        return
    try:
        saved = ChatConfig.from_logdir(before._logdir)
        if saved.model != config.chat.model:
            return  # someone else switched it since
        saved.model, saved.tool_format = before.model, before.tool_format
        if saved.agent_profile != before.agent_profile:
            # The profile and the tools it brought were saved with the switch.
            saved.agent_profile = before.agent_profile
            saved.tools = before.tools
            saved.implicit_watch = before.implicit_watch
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
    # Replace its prompt only when the tool format changed and it has to go.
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
    other_tools = _prompt_has_other_tools(
        manager.log, only_transient=not args.tools_given
    )
    other_profile = bool(args.profile_given) and _prompt_has_other_profile(
        manager.log, args.profile_given or ""
    )
    if not (
        other_system or other_context or other_tools or other_profile
    ) and not _prompt_is_stale(manager.log, full_model, tool_format, fallback=fallback):
        project = config.project
        if not args.system_prompt and project and project.system == "full-noexamples":
            logger.warning(
                "System prompt full-noexamples has no effect when resuming an "
                "existing conversation; the persisted system prompt is kept unchanged"
            )
        config._cli_resume_undo = None
        return
    # The live chat config carries this run's modes; the saved one is the
    # conversation's original, so a headless run would get an interactive prompt.
    for msg in _replacement_prompt(
        config.chat,
        model=full_model,
        tool_format=tool_format,  # type: ignore[arg-type]
        previous_messages=manager.log,
        system_prompt=args.system_prompt,
        context_mode=args.context_mode,
        context_include=args.context_include,
    ):
        if args.tools_for_this_run and "prompt_tool_format" in (msg.metadata or {}):
            msg = msg.replace(
                metadata={**(msg.metadata or {}), "prompt_tools_transient": True}
            )
        manager.append(msg)
    # Both the saved config and the prompt are for the new model now.
    get_config()._cli_resume_undo = None
