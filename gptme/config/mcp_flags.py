"""Validation of MCP server activation flags in config files.

Kept out of ``user.py`` so that module stays under the file-size ratchet;
``user.py`` re-exports both names, so existing imports keep working.
"""

from pathlib import Path

import tomlkit

from .models import _require_bool


class InvalidConfigError(ValueError, tomlkit.exceptions.TOMLKitError):
    """A config file failed to parse or validate; the message names the file.

    Subclasses both ValueError and TOMLKitError so existing handlers for either
    (onboard recovery, ChatConfig.from_logdir, ...) keep working.
    """


def _validate_mcp_server_flags(config: dict, source: str | Path) -> None:
    """Reject invalid activation flags before merge can discard an override.

    A table-shaped ``servers`` (``[mcp.servers.NAME]`` instead of
    ``[[mcp.servers]]``) must also fail here: the merge replaces a
    non-list override with ``[]``, so a disable written that way would
    be silently dropped and the server would stay enabled.
    """
    mcp = config.get("mcp")
    if not isinstance(mcp, dict) or "servers" not in mcp:
        return
    servers = mcp["servers"]
    if not isinstance(servers, list):
        raise InvalidConfigError(
            f"Invalid config {source}: mcp.servers must be a list of "
            f"tables, got {type(servers).__name__}; declare each server "
            f"with [[mcp.servers]] (not [mcp.servers.NAME])"
        )
    for server in servers:
        if isinstance(server, dict) and "enabled" in server:
            try:
                _require_bool("mcp.servers.enabled", server["enabled"])
            except ValueError as exc:
                raise InvalidConfigError(f"Invalid config {source}: {exc}") from exc
