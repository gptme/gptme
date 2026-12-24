"""Stop ``save`` from replacing a file the model does not know is there.

A model that wants a scratch file picks an obvious name, such as
``test_pages.py``. If the user already has a file with that name, ``save``
replaced it and the only sign was "(overwritten)" in the result. Cheap models
then often delete "their" scratch file, and the user's file is gone.

The first ``save`` over an existing file that neither the user nor a tool result
has mentioned is refused. The model's own words don't count: "I'll write a quick
test_pages.py" doesn't show that it knows the file is there. The refusal names
the file, so a ``save`` in a later reply goes through: this costs one step and
never blocks a deliberate overwrite.
"""

import logging
import os
import re
from pathlib import Path, PurePath
from typing import TYPE_CHECKING

from . import HookType, register_hook
from ._policy_block import TOOL_DENIAL_PREFIX

if TYPE_CHECKING:
    from collections.abc import Generator

    from ..message import Message
    from .types import ToolExecutePreData

logger = logging.getLogger(__name__)

# The shell tool's result starts by repeating the command, inline or fenced.
_COMMAND_ECHO = re.compile(
    r"\ARan (?:allowlisted )?command:(?: `[^\n]*`|\n(`{3,})[^\n]*\n.*?\n\1)", re.DOTALL
)
# The part of a command that prints a file: its output seldom repeats the name.
_READ_COMMAND = re.compile(
    r"(?<![\w./-])(?:cat|head|tail|nl|less|more|bat|sed|grep|rg)[ \t][^|;&<>\n]*"
)
# The file a command replaced with ``>``. ``>>`` adds to a file that may be the user's.
_WRITTEN_FILE = re.compile(r"(?<![>&\d])>[ \t]*['\"]?([^\s|;&<>()'\"`]+)")


def register() -> None:
    register_hook(
        "unseen_overwrite",
        HookType.TOOL_EXECUTE_PRE,
        unseen_overwrite_hook,
        priority=100,  # after the guardrails (200), before auto snapshots (90)
    )


def _mentions(messages: "list[Message]", path: Path, target: Path) -> bool:
    """Whether ``messages`` name or attach a file called like ``path``.

    Only the name is compared: telling which directory a mention means takes
    path parsing that, when wrong, would refuse a deliberate overwrite forever.
    A file that a shell command wrote does need the same path: a scratch file
    elsewhere says nothing about the user's file of that name.
    """
    name = path.name
    same_file = {os.path.normpath(path), str(target)}
    pattern = re.compile(rf"(?<![\w.-]){re.escape(name)}(?![\w-]|\.\w)")

    def reads(echo: re.Match[str]) -> str:
        written = _WRITTEN_FILE.findall(echo[0])
        if any(os.path.normpath(file) in same_file for file in written):
            return name
        return "\n".join(_READ_COMMAND.findall(echo[0]))

    return any(
        pattern.search(_COMMAND_ECHO.sub(reads, msg.content))
        or any(PurePath(str(f)).name == name for f in msg.files)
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

    # A refusal after the last reply is not a mention yet: when one reply saves
    # the same file twice, the model has not read the first refusal.
    last_reply = max(
        (i for i, msg in enumerate(data.log) if msg.role == "assistant"), default=-1
    )
    messages = [
        msg
        for i, msg in enumerate(data.log)
        if msg.role != "assistant"
        and not (i > last_reply and msg.content.startswith(TOOL_DENIAL_PREFIX))
    ]
    # A log starts with gptme's own instructions, whose examples use names such
    # as hello.py. The project's files come in later messages.
    if messages and data.log[0].role == "system":
        messages = messages[1:]
    if not messages:
        return

    try:
        path = get_path(tool_use.content, tool_use.args, tool_use.kwargs)
        target = resolve_in_workspace(path)
        if not target.is_file() or target.stat().st_size == 0:
            return
    except (OSError, ValueError, RuntimeError):
        return  # save reports an unusable path itself

    if _mentions(messages, path, target):
        return

    data.deny(
        f"{path} already exists and has not come up in this conversation. "
        "Nothing was written. If you want a new file, use another name. If you "
        "mean to replace this one, read it first and then save again."
    )
    return
    yield  # make generator (hook protocol shape; the registry always iterates)
