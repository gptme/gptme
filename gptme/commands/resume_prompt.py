"""Replacement startup prompt for a CLI/TUI resume that switched models with ``-m``.

A resume keeps the persisted system prompt, which names the model and tool
format the conversation was created with. ``-m <other-model>`` switches both,
so the frontend appends a fresh prompt generation, as ``/model`` does.
"""

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Iterable

    from ..message import Message
    from ..prompts import ContextMode


@dataclass(frozen=True)
class ResumePromptArgs:
    """This run's prompt choices, for a replacement prompt on a ``-m`` resume.

    ``--system``, ``--no-workspace`` and ``--context-include`` are not persisted
    with a conversation, so a replacement prompt can only honour the values the
    resuming command line carries.
    """

    system_prompt: str | None = None
    context_mode: "ContextMode | None" = None
    context_include: list[str] | None = None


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
    sees the mismatch. Logs from before the stamp fall back to ``fallback``,
    the comparison of ``-m`` with the saved model.
    """
    for msg in reversed(list(log)):
        meta = msg.metadata or {}
        if "prompt_tool_format" in meta:
            return (
                meta["prompt_tool_format"] != tool_format
                or meta.get("prompt_model") != model
            )
    return fallback


def append_cli_resume_prompt(manager, *, model: str | None, tool_format: str) -> None:
    """Append a replacement prompt when ``-m`` switched an existing conversation."""
    from ..config import get_config  # fmt: skip
    from ..prompts import _full_model_name  # fmt: skip
    from .llm import _replacement_prompt  # fmt: skip

    config = get_config()
    args, changed = config._cli_resume_prompt, config._cli_resume_model_changed
    if args is None or config.chat is None:
        return
    # Without -m the saved config already holds any model a failed earlier start
    # persisted, so the stamp check still catches the stale prompt on a retry.
    full_model = _full_model_name(model or config.chat.model)
    if not _prompt_is_stale(
        manager.log, full_model, tool_format, fallback=bool(changed)
    ):
        return
    # The live chat config carries this run's modes; the saved one is the
    # conversation's original, so a headless run would get an interactive prompt.
    chat_config = replace(
        config.chat, system_prompt=args.system_prompt or config.chat.system_prompt
    )
    for msg in _replacement_prompt(
        chat_config,
        model=full_model,
        tool_format=tool_format,  # type: ignore[arg-type]
        previous_messages=manager.log,
        context_mode=args.context_mode,
        context_include=args.context_include,
    ):
        manager.append(msg)
