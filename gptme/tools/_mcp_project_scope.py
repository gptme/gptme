"""Which workspace owns a project-defined MCP server.

The MCP client registries in :mod:`gptme.tools.mcp_adapter` are process-wide
and keyed by server name. A long-lived server runs many workspaces, and a
project's trust can be revoked while its servers are still connected. This
module records the workspace whose project config started each server, so a
session only reaches a project server that its own trusted config still
defines. User-configured servers are not recorded and stay visible everywhere.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from gptme.config import get_config

if TYPE_CHECKING:
    from pathlib import Path

    from gptme.config import Config, MCPConfig

# Server name -> workspace (or project ``.mcp.json`` directory) that defined it.
_project_mcp_servers: dict[str, Path] = {}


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


def record_project_mcp_server(
    config: Config, name: str, layer: MCPConfig | None, project_dir: Path | None
) -> None:
    """Remember which workspace's project config defined server *name*.

    ``project_dir`` covers a project ``.mcp.json`` import, which is not part of
    the ``gptme.toml`` layer.
    """
    project_ws = _project_workspace(config)
    if (
        project_ws is not None
        and config.project is not None
        and config.project.mcp is not None
        and layer is config.project.mcp
    ):
        _project_mcp_servers[name] = project_ws
    elif project_dir is not None:
        _project_mcp_servers[name] = project_dir
    else:
        _project_mcp_servers.pop(name, None)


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
