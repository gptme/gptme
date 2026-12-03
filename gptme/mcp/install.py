"""
Register gptme's own MCP server in other MCP clients.

The counterpart of :mod:`gptme.mcp.imports`: ``gptme-util mcp install`` adds an
entry named ``gptme`` to Claude Code, Codex, Cursor or Claude Desktop, and
``gptme-util mcp uninstall`` removes it. Only that entry is touched, and only if
it runs gptme's server: an unrelated server that happens to be called ``gptme``
is left alone.

Claude Code rewrites ``~/.claude.json`` all the time under its own lock, so it is
changed through the ``claude`` command. The other clients' files are edited in
place. For Codex that is preferred over ``codex mcp add``, which drops comments
on the other servers' entries.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Any

import tomlkit
import tomlkit.exceptions
import tomlkit.items
import tomllib

from ..config.models import MCPServerConfig
from ..util.file_write import write_private_text
from .imports import (
    _claude_code_config_path,
    _claude_desktop_config_path,
    _codex_config_path,
    _cursor_config_path,
    _is_gptme_server,
    _str_list,
    _tilde,
    _up_to_git_root,
)

if TYPE_CHECKING:
    from collections.abc import Callable

SERVER_NAME = "gptme"
_EXECUTABLE = "gptme-mcp-server"

# Coding agents have their own shell and file tools, so they get the profile
# that adds what they lack. Claude Desktop has none and gets the default set.
CLIENT_PROFILES: dict[str, str] = {
    "claude-code": "agent",
    "codex": "agent",
    "cursor": "agent",
    "claude-desktop": "default",
}

# Directories uvx builds its throwaway environments in. An executable there
# disappears when uv prunes its cache.
_EPHEMERAL_DIRS = {"archive-v0", "builds-v0", "environments-v2"}


class InstallError(Exception):
    """The client's configuration could not be changed."""


# --- what to register ---------------------------------------------------------


def server_command() -> list[str]:
    """Command that starts gptme's MCP server, by absolute path.

    GUI clients don't inherit the shell's PATH, so a bare name would not start.
    """
    installed = shutil.which(_EXECUTABLE, path=str(Path(sys.executable).parent))
    on_path = shutil.which(_EXECUTABLE)
    ephemeral = not _EPHEMERAL_DIRS.isdisjoint(Path(sys.prefix).parts)
    if installed and not ephemeral:
        # Same file through PATH (a pipx, uv or Homebrew link): that path stays
        # valid when the environment behind it is replaced by an upgrade.
        if on_path and os.path.realpath(on_path) == os.path.realpath(installed):
            installed = on_path
        return [os.path.abspath(installed)]
    if on_path and _EPHEMERAL_DIRS.isdisjoint(Path(os.path.realpath(on_path)).parts):
        return [os.path.abspath(on_path)]
    uvx = shutil.which("uvx")
    if uvx:
        return [os.path.abspath(uvx), "--from", "gptme", _EXECUTABLE]
    raise InstallError(f"Found neither {_EXECUTABLE} nor uvx. Is gptme installed?")


def server_args(client: str, tools: str | None) -> list[str]:
    """Arguments for ``client``: an explicit tool list, or its default profile."""
    if tools is not None:
        names = [t.strip() for t in tools.split(",") if t.strip()]
        if not names:
            raise InstallError("--tools needs at least one tool name")
        return ["--tools", ",".join(names)]
    profile = CLIENT_PROFILES[client]
    return [] if profile == "default" else ["--profile", profile]


def _desired_entry(client: str, tools: str | None) -> dict[str, Any]:
    command, *args = server_command()
    return {"command": command, "args": [*args, *server_args(client, tools)]}


def _require_own(entry: Any, where: str) -> None:
    """Refuse to touch an entry that is not gptme's server."""
    if isinstance(entry, dict):
        server = MCPServerConfig(
            name=SERVER_NAME,
            command=str(entry.get("command") or ""),
            args=_str_list(entry.get("args")),
        )
        if _is_gptme_server(server):
            return
    raise InstallError(
        f"{where} already has a server named {SERVER_NAME!r} that is not gptme's. "
        "Rename or remove it first."
    )


def _is_current(existing: dict[str, Any], entry: dict[str, Any]) -> bool:
    return all(existing.get(k) == v for k, v in entry.items())


# --- file access --------------------------------------------------------------


def _read_text(path: Path) -> str:
    """Contents of ``path``, or ``""`` if it does not exist."""
    try:
        return path.read_text(encoding="utf-8-sig")
    except FileNotFoundError:
        return ""
    except (OSError, UnicodeDecodeError) as e:
        raise InstallError(f"Could not read {_tilde(path)}: {e}") from e


def _write_text(path: Path, text: str) -> None:
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        write_private_text(path, text)
    except OSError as e:
        raise InstallError(f"Could not write {_tilde(path)}: {e}") from e


def _read_json(path: Path) -> dict[str, Any]:
    text = _read_text(path)
    if not text.strip():
        return {}
    try:
        data = json.loads(text)
    except ValueError as e:
        # Neither client documents comments, but both tolerate some non-strict
        # JSON. Rewriting it would lose them.
        raise InstallError(f"{_tilde(path)} is not valid JSON: {e}") from e
    if not isinstance(data, dict):
        raise InstallError(f"{_tilde(path)} is not a JSON object")
    return data


def _table(data: dict[str, Any], key: str, path: Path) -> dict[str, Any]:
    table = data.get(key)
    if table is None:
        return {}
    if not isinstance(table, dict):
        raise InstallError(f"{key} in {_tilde(path)} is not a table")
    return table


# --- Cursor, Claude Desktop ---------------------------------------------------


def _install_json(path: Path, entry: dict[str, Any]) -> str:
    data = _read_json(path)
    servers = _table(data, "mcpServers", path)
    existing = servers.get(SERVER_NAME)
    if existing is not None:
        _require_own(existing, _tilde(path))
        if _is_current(existing, entry):
            return f"Already registered in {_tilde(path)}"
        entry = {**existing, **entry}
    data["mcpServers"] = {**servers, SERVER_NAME: entry}
    _write_text(path, json.dumps(data, indent=2, ensure_ascii=False) + "\n")
    return f"{'Updated' if existing is not None else 'Registered'} in {_tilde(path)}"


def _uninstall_json(path: Path) -> str:
    data = _read_json(path)
    servers = _table(data, "mcpServers", path)
    if SERVER_NAME not in servers:
        return f"Not registered in {_tilde(path)}"
    _require_own(servers[SERVER_NAME], _tilde(path))
    del servers[SERVER_NAME]
    _write_text(path, json.dumps(data, indent=2, ensure_ascii=False) + "\n")
    return f"Removed from {_tilde(path)}"


# --- Codex --------------------------------------------------------------------


def _edit_codex(path: Path, change: Callable[[Any], dict[str, Any] | None]) -> None:
    """Apply ``change`` to ``[mcp_servers]``, keeping comments and formatting.

    ``change`` edits the table in place and returns the ``gptme`` entry the file
    must then hold. The result is parsed again and compared before it is written,
    so a formatting-preserving edit that went wrong can't reach the user's file.
    """
    text = _read_text(path)
    try:
        before = tomllib.loads(text)
        doc = tomlkit.parse(text)
    except (tomllib.TOMLDecodeError, tomlkit.exceptions.TOMLKitError) as e:
        raise InstallError(f"{_tilde(path)} is not valid TOML: {e}") from e
    servers = dict(_table(before, "mcp_servers", path))
    by_hand = (
        f"Could not edit {_tilde(path)} without changing other settings. "
        f"Edit [mcp_servers.{SERVER_NAME}] by hand."
    )
    try:
        if "mcp_servers" not in doc:
            doc["mcp_servers"] = tomlkit.table(is_super_table=True)
        entry = change(doc["mcp_servers"])
        servers.pop(SERVER_NAME, None)
        if entry is not None:
            servers[SERVER_NAME] = entry
        elif not servers:
            del doc["mcp_servers"]
        new_text = tomlkit.dumps(doc)
        after = tomllib.loads(new_text)
    except (tomlkit.exceptions.TOMLKitError, ValueError, TypeError, KeyError) as e:
        # tomlkit can't edit every valid layout; TOMLDecodeError is a ValueError
        raise InstallError(by_hand) from e
    expected = {k: v for k, v in before.items() if k != "mcp_servers"}
    if servers:
        expected["mcp_servers"] = servers
    if after != expected:
        raise InstallError(by_hand)
    _write_text(path, new_text)


def _read_codex_servers(path: Path) -> dict[str, Any]:
    try:
        data = tomllib.loads(_read_text(path))
    except tomllib.TOMLDecodeError as e:
        raise InstallError(f"{_tilde(path)} is not valid TOML: {e}") from e
    return _table(data, "mcp_servers", path)


def _install_codex(path: Path, entry: dict[str, Any]) -> str:
    existing = _read_codex_servers(path).get(SERVER_NAME)
    if existing is not None:
        _require_own(existing, _tilde(path))
        if _is_current(existing, entry):
            return f"Already registered in {_tilde(path)}"

    def change(servers: Any) -> dict[str, Any]:
        if existing is None:
            inline = isinstance(servers, tomlkit.items.InlineTable)
            new = tomlkit.inline_table() if inline else tomlkit.table()
            new.update(entry)
            servers[SERVER_NAME] = new
        else:
            servers[SERVER_NAME].update(entry)
        return {**(existing or {}), **entry}

    _edit_codex(path, change)
    return f"{'Updated' if existing is not None else 'Registered'} in {_tilde(path)}"


def _uninstall_codex(path: Path) -> str:
    servers = _read_codex_servers(path)
    if SERVER_NAME not in servers:
        return f"Not registered in {_tilde(path)}"
    _require_own(servers[SERVER_NAME], _tilde(path))

    def change(table: Any) -> None:
        del table[SERVER_NAME]

    _edit_codex(path, change)
    return f"Removed from {_tilde(path)}"


# --- Claude Code --------------------------------------------------------------


def _claude(*args: str) -> None:
    claude = shutil.which("claude")
    if not claude:
        raise InstallError("The claude command was not found on PATH")
    try:
        result = subprocess.run(
            [claude, "mcp", *args],
            capture_output=True,
            text=True,
            stdin=subprocess.DEVNULL,
            timeout=60,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as e:
        # str(TimeoutExpired) would repeat the whole command line
        reason = "timed out" if isinstance(e, subprocess.TimeoutExpired) else str(e)
        raise InstallError(f"claude mcp {args[0]}: {reason}") from e
    if result.returncode != 0:
        detail = (result.stderr.strip() or result.stdout.strip())[:500]
        raise InstallError(f"claude mcp {args[0]} failed: {detail}")


def _claude_code_entry(scope: str) -> Any | None:
    """The ``gptme`` entry in ``scope``, read without starting any server."""
    path = _claude_code_config_path(dict(os.environ))
    data = _read_json(path)
    if scope == "local":
        # Claude Code keys local-scope servers by the project's root directory.
        projects = _table(data, "projects", path)
        for directory in _up_to_git_root(Path.cwd()):
            if isinstance(projects.get(str(directory)), dict):
                data = projects[str(directory)]
                break
        else:
            return None
    return _table(data, "mcpServers", path).get(SERVER_NAME)


def _install_claude_code(entry: dict[str, Any], scope: str) -> str:
    where = f"Claude Code ({scope} scope)"
    entry = {"type": "stdio", **entry}

    def add(value: dict[str, Any]) -> None:
        _claude("add-json", "-s", scope, SERVER_NAME, json.dumps(value))

    existing = _claude_code_entry(scope)
    if existing is None:
        add(entry)
        return f"Registered in {where}"
    _require_own(existing, where)
    if _is_current({"type": "stdio", **existing}, entry):
        return f"Already registered in {where}"
    if existing.get("env"):
        # The entry would go through the command line, which other local users
        # can read, and these values can be credentials.
        raise InstallError(
            f"The entry in {where} sets environment variables. Update it there, "
            "or run `gptme-util mcp uninstall --client claude-code` first."
        )
    # add-json refuses a name that exists, so updating means replacing it.
    _claude("remove", "-s", scope, SERVER_NAME)
    try:
        add({**existing, **entry})
    except InstallError as e:
        try:
            add(existing)
        except InstallError:
            raise InstallError(
                f"{e}. The previous entry was removed and could not be restored: "
                f"{json.dumps(existing)}"
            ) from e
        raise
    return f"Updated in {where}"


def _uninstall_claude_code(scope: str) -> str:
    where = f"Claude Code ({scope} scope)"
    existing = _claude_code_entry(scope)
    if existing is None:
        return f"Not registered in {where}"
    _require_own(existing, where)
    _claude("remove", "-s", scope, SERVER_NAME)
    return f"Removed from {where}"


# --- public API ---------------------------------------------------------------


def _json_path(client: str) -> Path:
    return (
        _cursor_config_path() if client == "cursor" else _claude_desktop_config_path()
    )


def install(client: str, tools: str | None = None, scope: str = "user") -> str:
    """Register gptme's MCP server in ``client``; returns what was done.

    Running it again updates the entry, or does nothing if it is current.
    ``scope`` applies to Claude Code only.
    """
    entry = _desired_entry(client, tools)
    if client == "claude-code":
        return _install_claude_code(entry, scope)
    if client == "codex":
        return _install_codex(_codex_config_path(dict(os.environ)), entry)
    return _install_json(_json_path(client), entry)


def uninstall(client: str, scope: str = "user") -> str:
    """Remove the entry :func:`install` added; returns what was done."""
    if client == "claude-code":
        return _uninstall_claude_code(scope)
    if client == "codex":
        return _uninstall_codex(_codex_config_path(dict(os.environ)))
    return _uninstall_json(_json_path(client))
