"""Serialization for global MCP discovery, independent of dynamic load/unload."""

from __future__ import annotations

import dataclasses
from copy import deepcopy
from functools import wraps
from logging import getLogger
from threading import Condition, RLock
from typing import TYPE_CHECKING, ParamSpec, TypeVar
from weakref import WeakKeyDictionary
from xml.sax.saxutils import escape as xml_escape

if TYPE_CHECKING:
    from collections.abc import Callable

    from ..config import Config, MCPConfig, MCPServerConfig
    from ..tools.base import ToolSpec
    from .client import MCPClient

logger = getLogger(__name__)

# Snapshot the definition, since Config objects can be edited in place.
_definitions: WeakKeyDictionary[MCPClient, MCPServerConfig] = WeakKeyDictionary()
_global_discovery_lock = RLock()
_restart_condition = Condition(_global_discovery_lock)
_restarts = 0


def remember_definition(client: MCPClient, server: MCPServerConfig) -> None:
    _definitions[client] = deepcopy(server)


def snapshot_definition(server: MCPServerConfig) -> MCPServerConfig:
    """Copy a definition before connect so later in-place edits are not recorded."""
    return deepcopy(server)


def snapshot_named_definition(config: Config, name: str) -> MCPServerConfig | None:
    for server in config.mcp.servers:
        if server.name == name:
            return deepcopy(server)
    return None


def discard_changed_client(
    clients: dict[str, MCPClient],
    server: MCPServerConfig,
    tool_names: dict[str, list[str]],
) -> None:
    """Close stale config-side clients before discovery reserves a replacement.

    Called under the discovery lock, but outside the load reservation lock.
    Keep the old client published until close finishes so loads cannot race it.
    Dynamic clients have their own explicit unload/reload lifecycle.
    """
    client = clients.get(server.name)
    if client is not None and _definitions.get(client) != server:
        try:
            client.close()
        finally:
            if clients.get(server.name) is client:
                from ..tools import remove_from_tools_cache, unload_dynamic_tool_specs

                # The replacement can fail or expose a different tool listing.
                # Remove old specs even when close raises, before losing the
                # registry entry through which unload could otherwise find them.
                names = tool_names.pop(server.name, [])
                unload_dynamic_tool_specs(names)
                remove_from_tools_cache(names)
                del clients[server.name]


P = ParamSpec("P")
T = TypeVar("T")


def serialize_global_discovery(function: Callable[P, T]) -> Callable[P, T]:
    """Exclude peer discoveries and reconnects while publishing discovery clients.

    Explicit ``clients`` registries are session-scoped and bypass this lock.
    Reentrant because tool setup may itself trigger a synchronous reconnect.
    This deliberately serializes reconnects even for unrelated servers during
    discovery (including connect timeouts); the per-name load reservation is
    separate. Avoiding that latency requires per-server discovery coordination.
    """

    @wraps(function)
    def wrapped(*args: P.args, **kwargs: P.kwargs) -> T:
        if kwargs.get("clients") is not None:
            return function(*args, **kwargs)
        with _restart_condition:
            _restart_condition.wait_for(lambda: _restarts == 0)
            return function(*args, **kwargs)

    return wrapped


def serialize_restart(function: Callable[P, T]) -> Callable[P, T]:
    """Allow peer reconnects, but exclude discovery until all have finished."""

    @wraps(function)
    def wrapped(*args: P.args, **kwargs: P.kwargs) -> T:
        global _restarts
        with _restart_condition:
            _restarts += 1
        try:
            return function(*args, **kwargs)
        finally:
            with _restart_condition:
                _restarts -= 1
                _restart_condition.notify_all()

    return wrapped


def _rendered_prefix(description: str, limit: int) -> str:
    """Longest prefix of ``description`` whose XML-escaped form fits ``limit``."""
    used = 0
    for i, char in enumerate(description):
        used += len(xml_escape(char))
        if used > limit:
            return description[:i]
    return description


def _cap_server_tool_descriptions(specs: list[ToolSpec]) -> list[ToolSpec]:
    """Apply one combined description budget across a server's tools.

    The budget counts the XML-escaped size, which is what the XML tool format
    renders (``&`` becomes ``&amp;``). Escaping never shrinks text, so the same
    bound also holds for the formats that send the description unescaped.
    """
    from ..tools.base import (
        MAX_MCP_SERVER_DESCRIPTION_LENGTH,
        MAX_TOOL_DESCRIPTION_LENGTH,
    )

    remaining = MAX_MCP_SERVER_DESCRIPTION_LENGTH
    bounded: list[ToolSpec] = []
    clipped = False
    for spec in specs:
        limit = min(MAX_TOOL_DESCRIPTION_LENGTH, remaining)
        description = _rendered_prefix(spec.desc, limit)
        if description != spec.desc:
            clipped = True
        remaining -= len(xml_escape(description))
        bounded.append(dataclasses.replace(spec, desc=description))
    if clipped:
        logger.warning(
            "MCP server descriptions exceeded %d characters; truncating.",
            MAX_MCP_SERVER_DESCRIPTION_LENGTH,
        )
    return bounded


def _mcp_layer_for_server(
    config: Config, name: str
) -> tuple[MCPConfig, MCPServerConfig | None]:
    """Return the writable MCP layer that owns ``name``, plus that entry.

    Layers are scanned in merge order (chat, project, user). If none owns the
    name, user.mcp is created as needed and returned with ``owned=None`` so the
    caller can append a new session-local server there.
    """
    from ..config import MCPConfig

    layers: list[MCPConfig | None] = []
    if config.chat is not None:
        layers.append(config.chat.mcp)
    if config.project is not None:
        layers.append(config.project.mcp)
    layers.append(config.user.mcp)
    for layer in layers:
        if layer is None:
            continue
        owned = next((s for s in layer.servers if s.name == name), None)
        if owned is not None:
            return layer, owned
    if config.user.mcp is None:
        config.user.mcp = MCPConfig(enabled=True, servers=[])
    return config.user.mcp, None
