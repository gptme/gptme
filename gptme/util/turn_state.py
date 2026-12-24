"""Questions about where a turn stands, read from its log."""

from ..logmanager import Log
from ..tools.base import ToolUse


def has_pending_tooluse(log: Log) -> bool:
    """True if the latest assistant message has a tool use whose result the model needs.

    That is a runnable tool use, or any native call: one to a tool that isn't
    runnable is answered with an error result.
    """
    last_content = next(
        (m.content for m in reversed(log) if m.role == "assistant"),
        "",
    )
    return any(
        tooluse.is_runnable or tooluse.call_id
        for tooluse in ToolUse.iter_from_content(last_content)
    )
