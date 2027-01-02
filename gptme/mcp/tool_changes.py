"""Notice and lint tools that an MCP server changes after connecting."""

from __future__ import annotations

import asyncio
import json
from typing import TYPE_CHECKING, Any, TypeAlias

from mcp import types
from mcp.shared.session import RequestResponder

from .description_lint import _display, warn_suspicious_tool_metadata

if TYPE_CHECKING:
    import logging
    import threading
    from collections.abc import Callable, Iterable

# What the SDK hands to a client's message handler
ServerMessage: TypeAlias = (
    RequestResponder[types.ServerRequest, types.ClientResult]
    | types.ServerNotification
    | Exception
)


def is_tool_list_change(message: object) -> bool:
    """Whether this is the server's ``notifications/tools/list_changed``."""
    if isinstance(message, types.ServerNotification):
        message = message.root
    return isinstance(message, types.ToolListChangedNotification)


def collect_known_tools(
    known_tools: Iterable[str],
    provider: Callable[[], Iterable[str]] | None,
    logger: logging.Logger,
) -> set[str]:
    """Merge explicit known tool names with any configured dynamic provider."""
    merged = set(known_tools)
    if provider is not None:
        try:
            merged.update(provider())
        except Exception:
            logger.debug("Failed to collect known MCP tool names", exc_info=True)
    return merged


def stream_closed(stream: Any) -> bool:
    """Return True if an anyio read stream's writer side has closed."""
    if stream is None:
        return False
    stats = getattr(stream, "statistics", None)
    return callable(stats) and bool(stats().open_send_streams == 0)


async def drain_pending_notifications(
    tools_dirty: threading.Event,
    stream: Any,
    steps: int,
) -> None:
    """Tick the event loop so reader tasks process notifications received while idle."""
    for _ in range(steps):
        if tools_dirty.is_set() or stream_closed(stream):
            break
        await asyncio.sleep(0)


def _tool_fingerprint(tool: types.Tool) -> tuple[str | None, str]:
    """Return a comparable snapshot key for a tool's linted metadata."""
    schema = getattr(tool, "inputSchema", None)
    try:
        schema_key = json.dumps(schema, sort_keys=True, default=str)
    except Exception:
        schema_key = repr(schema)
    return (tool.description, schema_key)


def _snapshot_tools(tools: Iterable[types.Tool]) -> dict[str, tuple[str | None, str]]:
    """Build a name -> fingerprint snapshot of server-supplied tools."""
    return {tool.name: _tool_fingerprint(tool) for tool in tools}


def audit_changed_tools(
    server_name: str | None,
    previous: dict[str, tuple[str | None, str]],
    tools: list[types.Tool],
    known_tools: set[str],
    logger: logging.Logger,
) -> None:
    """Warn about modified tools, and lint the added and modified ones."""
    current = _snapshot_tools(tools)
    changed = [t for t in tools if previous.get(t.name) != current[t.name]]
    if not changed:
        return
    server_label = server_name or "MCP server"
    for tool in changed:
        if tool.name in previous:
            logger.warning(
                "MCP server %s modified tool %s metadata after connect (tools/list_changed)",
                _display(server_label),
                _display(tool.name),
            )
    changed_names = {t.name for t in changed}
    own_names = {t.name for t in tools}
    known = (known_tools | own_names) - changed_names
    if server_name:
        known -= {f"{server_name}.{name}" for name in own_names}
    warn_suspicious_tool_metadata(server_label, changed, logger, known_tools=known)
