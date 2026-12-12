"""Serialization for global MCP discovery, independent of dynamic load/unload."""

from __future__ import annotations

from copy import deepcopy
from functools import wraps
from threading import RLock
from typing import TYPE_CHECKING, ParamSpec, TypeVar
from weakref import WeakKeyDictionary

if TYPE_CHECKING:
    from collections.abc import Callable

    from ..config import Config, MCPServerConfig
    from .client import MCPClient

# Snapshot the definition, since Config objects can be edited in place.
_definitions: WeakKeyDictionary[MCPClient, MCPServerConfig] = WeakKeyDictionary()
_global_discovery_lock = RLock()


def remember_definition(client: MCPClient, server: MCPServerConfig) -> None:
    _definitions[client] = deepcopy(server)


def remember_config_definition(client: MCPClient, config: Config, name: str) -> None:
    for server in config.mcp.servers:
        if server.name == name:
            remember_definition(client, server)
            break


def discard_changed_client(
    clients: dict[str, MCPClient], server: MCPServerConfig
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
                del clients[server.name]


P = ParamSpec("P")
T = TypeVar("T")


def serialize_global_discovery(function: Callable[P, T]) -> Callable[P, T]:
    """Serialize discovery and restart publication into the global registries.

    Explicit ``clients`` registries are session-scoped and bypass this lock.
    Reentrant because tool setup may itself trigger a synchronous reconnect.
    """

    @wraps(function)
    def wrapped(*args: P.args, **kwargs: P.kwargs) -> T:
        if kwargs.get("clients") is not None:
            return function(*args, **kwargs)
        with _global_discovery_lock:
            return function(*args, **kwargs)

    return wrapped
