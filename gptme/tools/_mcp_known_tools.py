"""Tool names of the other MCP servers, for the cross-server description lint."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from ._mcp_project_scope import WorkspaceClients

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Mapping

    from ..mcp.client import MCPClient


def _make_known_tools_provider(
    server_name: str, client_registry: dict[str, MCPClient]
) -> Callable[[], set[str]]:
    def provider() -> set[str]:
        return _known_tool_names(exclude_server=server_name, clients=client_registry)

    return provider


def _known_tool_names(
    *,
    exclude_server: str | None = None,
    exclude_tools: Iterable[Any] = (),
    clients: Mapping[str, MCPClient] | None = None,
    extra_servers: Iterable[tuple[str, Iterable[Any]]] = (),
) -> set[str]:
    """Collect tool names known from other MCP servers."""
    # Imported here: mcp_adapter imports this module.
    from .mcp_adapter import _dynamic_servers, _mcp_clients, get_mcp_clients

    names: set[str] = set()

    def _add_server_tools(srv_name: str, srv_tools: Iterable[Any]) -> None:
        if srv_name == exclude_server:
            return
        for tool in srv_tools:
            tool_name = getattr(tool, "name", None)
            if isinstance(tool_name, str) and tool_name:
                names.add(tool_name)
                names.add(f"{srv_name}.{tool_name}")

    is_custom_registry = (
        clients is not None
        and clients is not _mcp_clients
        and clients is not _dynamic_servers
        and not isinstance(clients, WorkspaceClients)
    )
    client_sources: list[Mapping[str, MCPClient]] = []
    if is_custom_registry and clients is not None:
        client_sources.append(clients)
    else:
        client_sources.append(get_mcp_clients())
        if clients is not None:
            client_sources.append(clients)

    for source in client_sources:
        for srv_name, client in source.items():
            tools_res = getattr(client, "tools", None)
            srv_tools = getattr(tools_res, "tools", None)
            if srv_tools is not None:
                _add_server_tools(srv_name, srv_tools)

    for srv_name, srv_tools in extra_servers:
        _add_server_tools(srv_name, srv_tools)

    if not is_custom_registry:
        from . import _get_available_tools_cache, get_tools

        for spec_list in (get_tools(), _get_available_tools_cache() or ()):
            for spec in spec_list:
                # Built-in names ("read", "save", "shell") are ordinary words in
                # descriptions, so only other MCP servers' tools count.
                if not spec.is_mcp:
                    continue
                if exclude_server and spec.name.startswith(f"{exclude_server}."):
                    continue
                names.add(spec.name)
                if "." in spec.name:
                    names.add(spec.name.split(".", 1)[1])

    for own_tool in exclude_tools:
        own_name = getattr(own_tool, "name", None)
        if isinstance(own_name, str) and own_name:
            names.discard(own_name)
            if exclude_server:
                names.discard(f"{exclude_server}.{own_name}")

    return names
