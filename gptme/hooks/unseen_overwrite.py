"""Stop ``save`` from replacing a file the model does not know is there.

A model that wants a scratch file picks an obvious name, such as
``test_pages.py``. If the user already has a file with that name, ``save``
replaced it and the only sign was "(overwritten)" in the result. Cheap models
then often delete "their" scratch file, and the user's file is gone.

The first ``save`` over an existing file that neither the user nor a tool result
has mentioned is refused. The model's own words don't count: "I'll write a quick
test_pages.py" doesn't show that it knows the file is there. The refusal names
the file, so a second ``save`` goes through: this costs one step and never blocks
a deliberate overwrite.
"""

import logging
import re
from pathlib import Path
from typing import TYPE_CHECKING

from . import HookType, register_hook

if TYPE_CHECKING:
    from collections.abc import Generator

    from ..message import Message
    from .types import ToolExecutePreData

logger = logging.getLogger(__name__)

# The shell tool's result starts by repeating the command, inline or fenced.
_COMMAND_ECHO = re.compile(
    r"\ARan (?:allowlisted )?command:(?: `[^\n]*`|\n(`{3,})[^\n]*\n.*?\n\1)", re.DOTALL
)


def register() -> None:
    register_hook(
        "unseen_overwrite",
        HookType.TOOL_EXECUTE_PRE,
        unseen_overwrite_hook,
        priority=100,  # after the guardrails (200), before auto snapshots (90)
    )


def _mentions(messages: "list[Message]", target: Path) -> bool:
    """Whether ``messages`` name or attach the file at ``target``.

    A bare file name counts, as ``ls`` prints it. A name with a directory counts
    only if that path is ``target``.
    """
    from ..util.workspace import resolve_in_workspace

    pattern = re.compile(
        rf"(?<![\w.~/-])((?:[\w.~-]*/)*){re.escape(target.name)}(?![\w-]|\.\w)"
    )

    def is_target(path: str) -> bool:
        try:
            return resolve_in_workspace(Path(path).expanduser()) == target
        except (OSError, ValueError, RuntimeError):
            return False

    return any(
        any(is_target(str(f)) for f in msg.files)
        or any(
            not match[1] or is_target(match[0])
            for match in pattern.finditer(_COMMAND_ECHO.sub("", msg.content))
        )
        for msg in messages
    )


def unseen_overwrite_hook(
    data: "ToolExecutePreData",
) -> "Generator[Message, None, None]":
    from ..tools.base import get_path
    from ..util.workspace import resolve_in_workspace

    tool_use = data.tool_use
    if tool_use is None or tool_use.tool != "save" or data.log is None:
        return

    messages = [msg for msg in data.log if msg.role != "assistant"]
    if not messages:
        return

    try:
        path = get_path(tool_use.content, tool_use.args, tool_use.kwargs)
        target = resolve_in_workspace(path)
        if not target.is_file() or target.stat().st_size == 0:
            return
    except (OSError, ValueError, RuntimeError):
        return  # save reports an unusable path itself

    if _mentions(messages, target):
        return

    data.deny(
        f"{path} already exists and has not come up in this conversation. "
        "Nothing was written. If you want a new file, use another name. If you "
        "mean to replace this one, read it first and then save again."
    )
    return
    yield  # make generator (hook protocol shape; the registry always iterates)
