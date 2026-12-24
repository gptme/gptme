"""Which workspace owns a project-defined MCP server.

The MCP client registries in :mod:`gptme.tools.mcp_adapter` are process-wide
and keyed by server name. A long-lived server runs many workspaces, and a
project's trust can be revoked while its servers are still connected. This
module records the workspace whose project config started each server, so a
session only reaches a project server that its own trusted config still
defines. User-configured servers are not recorded and stay visible everywhere.
"""

from __future__ import annotations

import threading
from typing import TYPE_CHECKING, Any

from gptme.config import get_config

if TYPE_CHECKING:
    from pathlib import Path

    from gptme.config import Config, MCPConfig, MCPServerConfig

# Server name -> workspace (or project ``.mcp.json`` directory) that defined it.
_project_mcp_servers: dict[str, Path] = {}

# Held while a client and its owner are published together, and while a tool
# call checks that pair, so a reader never sees workspace B's client next to
# workspace A's owner (or the reverse).
publish_lock = threading.RLock()


def _project_workspace(config: Config) -> Path | None:
    """Workspace that owns *config*'s project layer (``None`` without one)."""
    if config.project is None:
        return None
    return config.project._workspace or (
        config.chat.workspace if config.chat is not None else None
    )


def _same_dir(a: Path | None, b: Path | None) -> bool:
    if a is None or b is None:
        return False
    try:
        return a.resolve() == b.resolve()
    except (OSError, RuntimeError, ValueError):
        return a == b


def _owner_for(
    config: Config, layer: MCPConfig | None, project_dir: Path | None
) -> Path | None:
    """Workspace (or ``.mcp.json`` directory) that owns a server, if project-sourced."""
    project_ws = _project_workspace(config)
    if (
        project_ws is not None
        and config.project is not None
        and config.project.mcp is not None
        and layer is config.project.mcp
    ):
        return project_ws
    return project_dir


def record_project_mcp_server(
    config: Config, name: str, layer: MCPConfig | None, project_dir: Path | None
) -> tuple[Path | None, Path | None]:
    """Remember which workspace's project config defined server *name*.

    ``project_dir`` covers a project ``.mcp.json`` import, which is not part of
    the ``gptme.toml`` layer. Returns ``(replaced, recorded)`` owners, which
    :func:`withdraw_client` needs to undo the record.
    """
    replaced = _project_mcp_servers.get(name)
    owner = _owner_for(config, layer, project_dir)
    if owner is not None:
        _project_mcp_servers[name] = owner
    else:
        _project_mcp_servers.pop(name, None)
    return replaced, owner


def publish_client(
    clients: dict[str, Any],
    name: str,
    client: Any,
    *,
    record: tuple[Config, MCPConfig | None] | None,
) -> Any:
    """Store *client* and its owner together; return the client it replaced.

    The caller closes the returned client afterwards: closing can block on an
    in-flight call, and the registry must not pair the new client with the old
    workspace's owner meanwhile.
    """
    with publish_lock:
        previous = clients.get(name)
        clients[name] = client
        if record is not None:
            record_project_mcp_server(record[0], name, record[1], None)
    return previous


def withdraw_client(
    clients: dict[str, Any],
    name: str,
    client: Any,
    owners: tuple[Path | None, Path | None],
) -> None:
    """Undo a publication: drop *client* and put back the owner record it replaced.

    *owners* is what :func:`record_project_mcp_server` returned. The record is
    shared by name with any configured client, so it is swapped back rather
    than kept or dropped. A record somebody changed since is left alone.
    """
    previous_owner, published_owner = owners
    with publish_lock:
        if clients.get(name) is not client:
            return
        del clients[name]
        if _project_mcp_servers.get(name) is not published_owner:
            return
        if previous_owner is None:
            _project_mcp_servers.pop(name, None)
        else:
            _project_mcp_servers[name] = previous_owner


def live_client_reusable(
    live: Any, config: Config, server_config: MCPServerConfig, layer: MCPConfig | None
) -> bool:
    """True if *live* is this workspace's own connected client for *server_config*.

    Only then may discovery reuse it instead of reconnecting: the client must
    be connected, built from an identical definition, and owned by the same
    workspace that would own it now.
    """
    if live is None or live.session is None or live.tools is None:
        return False
    if not any(s == server_config for s in live.config.mcp.servers):
        return False
    expected = _owner_for(config, layer, None)
    recorded = _project_mcp_servers.get(server_config.name)
    if expected is None or recorded is None:
        return expected is None and recorded is None
    return _same_dir(expected, recorded)


def _is_project_mcp_server_authorized(server_name: str, *, dynamic: bool) -> bool:
    """Return True if the active config still authorizes a project MCP server.

    The server must still be defined by the current, trusted config, and by the
    same workspace that started it: another workspace defining a server with
    the same name must not reach this one's live client.
    """
    config = get_config()
    owner = _project_mcp_servers.get(server_name)
    defined_here = any(s.name == server_name for s in config.mcp.servers)
    if not dynamic:
        return bool(
            config.mcp.enabled
            and any(s.name == server_name and s.enabled for s in config.mcp.servers)
            and _same_dir(owner, _project_workspace(config))
        )
    if defined_here and _same_dir(owner, _project_workspace(config)):
        return True
    from ..mcp.imports import find_imported_server, project_server_trusted

    imported = find_imported_server(config, server_name)
    return (
        imported is not None
        and project_server_trusted(imported)
        and _same_dir(owner, imported.project_dir)
    )


def project_server_visible(server_name: str, *, dynamic: bool) -> bool:
    """False for a project server the active session may no longer use."""
    return server_name not in _project_mcp_servers or (
        _is_project_mcp_server_authorized(server_name, dynamic=dynamic)
    )


def registry_client(
    clients: dict[str, Any],
    server_name: str,
    config_clients: dict[str, Any],
    dynamic_clients: dict[str, Any],
) -> Any:
    """Look up a client for a tool call, enforcing project-server ownership.

    The registries are keyed by server name only, so a same-named server started
    by another workspace (or one the active config no longer authorizes) must
    not serve this session's tool calls.
    """
    with publish_lock:
        client = clients.get(server_name)
        if client is None:
            return None
        if clients is config_clients and not project_server_visible(
            server_name, dynamic=False
        ):
            return None
        if clients is dynamic_clients and not project_server_visible(
            server_name, dynamic=True
        ):
            return None
        return client
