"""Make ``--name`` resuming an existing conversation visible (gptme/gptme#6383).

``gptme --name X "prompt"`` appends to conversation ``X`` if it already exists.
That is the documented way to resume, but a scripted run that reuses a name
after recreating its workspace silently continues a history that no longer
matches the files. These helpers say so, and let scripts refuse it (``--new``).
"""

import logging
import time
from pathlib import Path
from typing import TYPE_CHECKING

import click

from ..dirs import create_logs_dir

if TYPE_CHECKING:
    from ..message import Message
    from ..tools.base import ToolFormat

logger = logging.getLogger(__name__)

_CREATING_TOOLS = ("save", "append")
# "tool" also parses markdown blocks; xml is separate.
_FORMATS: "tuple[ToolFormat, ...]" = ("tool", "xml")


def _already_exists(logdir: Path) -> click.UsageError:
    return click.UsageError(
        f"Conversation {logdir.name!r} already exists and --new was given. "
        "Use a different --name, or drop --new to resume it."
    )


def ensure_new_conversation(logdir: Path, *, new: bool) -> bool:
    """Refuse to open an existing conversation when ``--new`` was given.

    Returns whether the logdir already existed, so the caller can clean up an
    aborted run without re-checking (and without racing a concurrent one).

    The check alone is a race: two concurrent scripted runs could both see the
    logdir as absent and then share it. So ``--new`` also claims the directory
    atomically here, before anything opens it.
    """
    preexisting = logdir.name != "random" and logdir.exists()
    if not new:
        return preexisting
    if preexisting:
        raise _already_exists(logdir)
    try:
        create_logs_dir(logdir, exist_ok=False)
    except FileExistsError:
        raise _already_exists(logdir) from None
    return False


def _format_age(seconds: float) -> str:
    for unit, size in (("d", 86400), ("h", 3600), ("m", 60)):
        if seconds >= size:
            return f"{int(seconds // size)}{unit}"
    return f"{max(int(seconds), 0)}s"


def _saved_paths(messages: "list[Message]", workspace: Path) -> set[Path]:
    """Workspace files that ``save``/``append`` calls in ``messages`` wrote to."""
    from ..tools.base import ToolUse, get_path

    paths: set[Path] = set()
    for msg in messages:
        if msg.role != "assistant":
            continue
        for fmt in _FORMATS:
            for use in ToolUse.iter_from_content(msg.content, fmt):
                if use.tool not in _CREATING_TOOLS:
                    continue
                try:
                    path = get_path(use.content, use.args, use.kwargs)
                except ValueError:
                    continue
                if not str(path):
                    continue
                path = path if path.is_absolute() else workspace / path
                if path.is_relative_to(workspace):
                    paths.add(path)
    return paths


def warn_named_resume(logdir: Path, workspace: Path, *, prompt_given: bool) -> None:
    """Report that ``--name`` opened an existing conversation, and check its workspace.

    Best effort: this is purely diagnostic and runs before the normal
    conversation-loading error handling, so it must never abort resumption of a
    conversation that would otherwise open (or reach its own clean error path).
    """
    try:
        _report_named_resume(logdir, workspace, prompt_given=prompt_given)
    except Exception as e:
        logger.debug("Could not inspect existing conversation %s: %s", logdir.name, e)


def _report_named_resume(logdir: Path, workspace: Path, *, prompt_given: bool) -> None:
    from ..logmanager import Log

    log_file = logdir / "conversation.jsonl"
    messages = Log.read_jsonl(log_file).messages
    age = _format_age(time.time() - log_file.stat().st_mtime)
    notice = (
        f"Resuming existing conversation {logdir.name!r} "
        f"({len(messages)} messages, last updated {age} ago) in workspace {workspace}."
    )
    if prompt_given:
        # A prompt alongside --name is the scripted case where resuming is
        # most likely a surprise, so make it loud.
        logger.warning(notice + " Use a different --name, or --new to refuse resuming.")
    else:
        logger.info(notice)

    if not workspace.is_dir():
        logger.warning(
            f"The conversation's workspace {workspace} no longer exists; "
            "its history may not match the files."
        )
        return
    missing = sorted(p for p in _saved_paths(messages, workspace) if not p.exists())
    if missing:
        examples = ", ".join(str(p.relative_to(workspace)) for p in missing[:3])
        logger.warning(
            f"{len(missing)} file(s) this conversation saved are missing from "
            f"{workspace} (e.g. {examples}). The workspace may have been "
            "recreated; the conversation history may not match the files."
        )
