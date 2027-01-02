"""Keep the text of a reply that was stopped or broke off, excluding unexecuted tool calls.

Keeping those calls could execute them via /replay or send them without results.
"""

from __future__ import annotations

import logging
import re
from typing import TYPE_CHECKING, cast

from ..constants import INTERRUPTED_SUFFIX
from ..message import Message, is_output_json
from ..tools import ToolUse, get_tool_for_langtag

if TYPE_CHECKING:
    from ..logmanager import LogManager
    from ..message import MessageMetadata
    from ..tools import ToolFormat

logger = logging.getLogger(__name__)

_PARTIAL_REPLY_ATTR = "_gptme_partial_reply"

_THINK_OPEN = re.compile(r"<think(?:ing)?\b[^>\n]*>")
# Anthropic redacted blocks end in "</think redacted>".
_THINK_CLOSE = re.compile(r"</think(?:ing)?\b[^>\n]*>")
_FENCE = re.compile(r"(`{3,})([^`]*)")
_NATIVE_CALL = re.compile(r"@[^\r\n]+?\([\w\-:.]+\):")
# The last line can stop anywhere inside the header of a native call.
_NATIVE_CALL_START = re.compile(r"@[\w.\-]*(?:\([\w\-:.]*\)?:?)?\s*")
_THINKING = re.compile(rf"{_THINK_OPEN.pattern}.*?{_THINK_CLOSE.pattern}", re.DOTALL)
_XML_CALL = re.compile(r"<(?:tool-use|function_calls)>")


def _text_before_tool_calls(content: str, tool_format: ToolFormat) -> str:
    """Cut before tool calls or unclosed reasoning that would hide later text."""
    thinking: int | None = None
    fence: str | None = None
    pos = 0
    lines = content.splitlines(keepends=True)
    for index, raw in enumerate(lines):
        line = raw.rstrip("\r\n")
        start, pos = pos, pos + len(raw)
        unfinished = index == len(lines) - 1 and line == raw
        if thinking is not None:
            if _THINK_CLOSE.search(line):
                thinking = None
            continue
        if fence is None and _THINK_OPEN.match(line):
            if not _THINK_CLOSE.search(line):
                thinking = start
            continue
        if tool_format == "xml":
            if call := _XML_CALL.search(line):
                return content[: start + call.start()]
            continue
        if match := _FENCE.fullmatch(line):
            mark, lang = match.groups()
            if fence is not None:
                if not lang.strip() and len(mark) >= len(fence):
                    fence = None
                continue
            # The language of an unfinished line can still become a tool.
            if unfinished or get_tool_for_langtag(lang.strip()):
                return content[:start]
            fence = mark
        elif (
            tool_format == "tool"
            and fence is None
            and (
                _NATIVE_CALL.match(line)
                or (unfinished and _NATIVE_CALL_START.fullmatch(line))
            )
        ):
            return content[:start]
    return content if thinking is None else content[:thinking]


def partial_reply(
    content: str, tool_format: ToolFormat, metadata: MessageMetadata | None = None
) -> Message | None:
    """Build a stopped reply, or None; never let a save error prevent stopping."""
    try:
        return _partial_reply(content, tool_format, metadata)
    except Exception:
        logger.exception("Failed to keep the text of the stopped reply")
        return None


def _partial_reply(
    content: str, tool_format: ToolFormat, metadata: MessageMetadata | None
) -> Message | None:
    text = _text_before_tool_calls(content, tool_format)
    # Fall back to the first block if unusual nesting hid a call from the scan.
    if any(ToolUse.iter_from_content(text, tool_format)):
        text = re.split(
            r"^(?:```|@|<tool-use|<function_calls)",
            text,
            maxsplit=1,
            flags=re.MULTILINE,
        )[0]
    text = text.rstrip()
    if not _THINKING.sub("", text).strip():
        return None
    return Message(
        "assistant",
        text + INTERRUPTED_SUFFIX,
        metadata=cast(
            "MessageMetadata", {**(metadata or {}), "tool_format": tool_format}
        ),
    )


def attach_partial_reply(error: BaseException, message: Message | None) -> None:
    """Let the error carry the unfinished reply to whoever owns the log."""
    setattr(error, _PARTIAL_REPLY_ATTR, message)


def pass_on_partial_reply(source: BaseException, target: BaseException) -> None:
    """Move the unfinished reply along when ``target`` ends the turn instead."""
    attach_partial_reply(target, getattr(source, _PARTIAL_REPLY_ATTR, None))


def save_partial_reply(manager: LogManager, error: BaseException) -> Message | None:
    """Append the reply that ``error`` cut off, if any text of it was shown."""
    message: Message | None = getattr(error, _PARTIAL_REPLY_ATTR, None)
    if message is None:
        return None
    # Text streaming already printed it.
    return manager.append(message.replace(quiet=not is_output_json()))
