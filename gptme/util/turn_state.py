"""Questions about where a turn stands, read from its log."""

from ..logmanager import Log
from ..message import Message
from ..tools.base import ToolUse


def tool_uses(msg: Message) -> list[ToolUse]:
    """The tool calls in ``msg``, read in the format it was written in.

    A server serves conversations in several formats, so the process default may
    be another one.
    """
    written_in = (msg.metadata or {}).get("tool_format")
    return list(ToolUse.iter_from_content(msg.content, tool_format_override=written_in))


def has_pending_tooluse(log: Log) -> bool:
    """True if the latest assistant message has a tool use whose result the model needs.

    That is a runnable tool use, or any native call: one to a tool that isn't
    runnable is answered with an error result.
    """
    last = next((m for m in reversed(log) if m.role == "assistant"), None)
    return last is not None and any(
        tooluse.is_runnable or tooluse.call_id for tooluse in tool_uses(last)
    )
