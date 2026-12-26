"""Which workspace owns a project-defined MCP server.

A long-lived gptme server runs many workspaces in one process, and a project's
trust can be revoked while its servers are still connected. A session may only
reach a project server that its own trusted config still defines.

Servers a project's config starts live in that workspace's own registry
(:class:`WorkspaceClients`), so two projects can use the same server name.
Servers loaded with ``/mcp load`` share one registry keyed by name; for those,
this module records the workspace that owns them. User-configured servers have
no owner and stay visible everywhere.
"""

from __future__ import annotations

import threading
from typing import TYPE_CHECKING, Any

from gptme.config import MCPConfig, get_config

if TYPE_CHECKING:
    from pathlib import Path

    from gptme.config import Config, MCPServerConfig

# Loaded server -> workspace (or project ``.mcp.json`` directory) that defined it.
_project_mcp_servers: dict[str, Path] = {}


class WorkspaceClients(dict[str, Any]):
    """Clients started by one workspace's project config, keyed by server name."""

    def __init__(self, owner: Path) -> None:
        super().__init__()
        self.owner = owner
        # ToolSpec names each server registered, so unload removes exactly those.
        self.tool_names: dict[str, list[str]] = {}


_workspace_clients: dict[Path, WorkspaceClients] = {}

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


def _resolved(path: Path) -> Path:
    try:
        return path.resolve()
    except (OSError, RuntimeError, ValueError):
        return path


def _mcp_layer_for_server(
    config: Config, name: str
) -> tuple[MCPConfig, MCPServerConfig | None]:
    """Return the writable MCP layer that owns ``name``, plus that entry.

    Layers are scanned in merge order (chat, project, user). If none owns the
    name, user.mcp is created as needed and returned with ``owned=None`` so the
    caller can append a new session-local server there.
    """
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


def session_registry(config: Config) -> WorkspaceClients | None:
    """The registry of *config*'s workspace, if its project started any server."""
    workspace = _project_workspace(config)
    return _workspace_clients.get(_resolved(workspace)) if workspace else None


def config_registry(
    config: Config, layer: MCPConfig | None, shared: dict[str, Any]
) -> dict[str, Any]:
    """Where a server started from *layer* belongs: its workspace's or *shared*."""
    owner = _owner_for(config, layer, None)
    if owner is None:
        return shared
    with publish_lock:
        return _workspace_clients.setdefault(_resolved(owner), WorkspaceClients(owner))


def take_dropped_clients(config: Config) -> list[Any]:
    """Remove and return this workspace's clients its project no longer enables.

    After an edit, or once trust is revoked, nothing can reach them. The caller
    closes them. Only the project layer counts: another conversation in the same
    workspace may still use a server this one has disabled.
    """
    # Never guess from the current directory: a config that names no workspace is
    # not this project's session, and would close servers others are using.
    workspace = _project_workspace(config) or (
        config.chat.workspace if config.chat is not None else None
    )
    with publish_lock:
        clients = _workspace_clients.get(_resolved(workspace)) if workspace else None
        if clients is None:
            return []
        dropped = [name for name in clients if not _project_enables(config, name)]
        for name in dropped:
            clients.tool_names.pop(name, None)
        return [clients.pop(name) for name in dropped]


def _project_enables(config: Config, name: str) -> bool:
    mcp = config.project.mcp if config.project is not None else None
    if mcp is None:
        return False
    # A project that doesn't say whether MCP is on inherits the user's setting.
    # A conversation may also switch it on for itself.
    decides = mcp if mcp.enabled_declared else config.user.mcp
    enabled = config.mcp.enabled or (decides is not None and decides.enabled)
    return enabled and any(s.name == name and s.enabled for s in mcp.servers)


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


def withdraw_client(
    clients: dict[str, Any],
    name: str,
    client: Any,
    owners: tuple[Path | None, Path | None],
) -> None:
    """Undo a publication: drop *client* and put back the owner record it replaced.

    *owners* is what :func:`record_project_mcp_server` returned. A record
    somebody changed since is left alone.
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


def live_client_reusable(live: Any, server_config: MCPServerConfig) -> bool:
    """True if *live* is connected and was built from an identical definition.

    Only then may discovery reuse it instead of reconnecting. *live* comes from
    the registry of the workspace that would own the new client.
    """
    if live is None or live.session is None or live.tools is None:
        return False
    return any(s == server_config for s in live.config.mcp.servers)


def _is_project_mcp_server_authorized(server_name: str) -> bool:
    """Return True if the active config still authorizes a loaded project server.

    The server must still be defined by the current, trusted config, and by the
    same workspace that started it: another workspace defining a server with
    the same name must not reach this one's live client.
    """
    config = get_config()
    owner = _project_mcp_servers.get(server_name)
    defined_here = any(s.name == server_name for s in config.mcp.servers)
    if defined_here and _same_dir(owner, _project_workspace(config)):
        return True
    from ..mcp.imports import find_imported_server, project_server_trusted

    imported = find_imported_server(config, server_name)
    return (
        imported is not None
        and project_server_trusted(imported)
        and _same_dir(owner, imported.project_dir)
    )


def _workspace_server_authorized(clients: WorkspaceClients, server_name: str) -> bool:
    """True if the active session uses *clients*' workspace's own server of this name.

    Not if its conversation defines the name itself: that one is started from the
    chat layer and lives in the shared registry.
    """
    config = get_config()
    # First, because the layer lookup below adds a user layer for unknown names.
    if config.project is None or not _project_enables(config, server_name):
        return False
    layer, entry = _mcp_layer_for_server(config, server_name)
    return bool(
        config.mcp.enabled
        and layer is config.project.mcp
        and entry is not None
        and entry.enabled
        and _same_dir(clients.owner, _project_workspace(config))
    )


def project_server_visible(server_name: str) -> bool:
    """False for a loaded project server the active session may no longer use."""
    return server_name not in _project_mcp_servers or _is_project_mcp_server_authorized(
        server_name
    )


def owns_loaded_server(server_name: str) -> bool:
    """True if the active session's own project loaded this server by hand."""
    return server_name in _project_mcp_servers and project_server_visible(server_name)


def registry_client(
    clients: dict[str, Any], server_name: str, dynamic_clients: dict[str, Any]
) -> Any:
    """Look up a client for a tool call, enforcing project-server ownership.

    A tool built in one workspace must not run once the active session is
    another workspace's, or its config no longer authorizes the server.
    """
    with publish_lock:
        client = clients.get(server_name)
        if client is None:
            return None
        if isinstance(clients, WorkspaceClients):
            allowed = _workspace_server_authorized(clients, server_name)
        else:
            allowed = clients is not dynamic_clients or project_server_visible(
                server_name
            )
        return client if allowed else None
