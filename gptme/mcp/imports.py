"""
Discover MCP servers configured in other MCP clients.

Many users already configured their MCP servers in Claude Code, Codex, Cursor or
Claude Desktop. This module reads those clients' config files so gptme can offer
the same servers without copying them into ``config.toml``.

Imported servers are *discovered, not started*: they never connect at startup.
They show up in ``/mcp list`` and ``gptme-util mcp list``, and connect only when
loaded with ``/mcp load <name>`` or tested with ``gptme-util mcp test <name>``.

Discovered servers are deliberately kept out of :attr:`gptme.config.Config.mcp`.
That merged config is snapshotted into conversation config files, and imported
entries can carry another client's secrets (``env`` and ``headers`` values),
which must not be written anywhere by gptme. Loading one adds an enabled copy
to the in-memory user layer for the current process only, the same way
registry and override loads do; the snapshot paths build a fresh config from
disk, so that copy is never persisted.

Claude Code project ``.mcp.json`` is imported only when the user approved
those servers in the project's ``~/.claude.json`` entry
(``enableAllProjectMcpServers`` or ``enabledMcpjsonServers``, minus
``disabledMcpjsonServers``) *and* the workspace has passed gptme project
trust when a ``gptme.toml`` is present. A cloned repo cannot approve itself:
approvals in committed ``.claude/settings.json`` are ignored. Cursor's
``.cursor/mcp.json`` is still not imported (no equivalent user-owned
approval list). Logins are not shared either: an HTTP server that another
client signed in to with OAuth goes through gptme's own OAuth flow on first
connect.

Set ``GPTME_MCP_IMPORT`` to control discovery:

- unset, empty, or ``1`` / ``true`` / ``on`` / ``yes`` / ``all``: import from
  every supported client
- ``0`` / ``false`` / ``off`` / ``none``: disable importing
- a comma-separated list of client ids (``claude-code,codex``): only those
"""

from __future__ import annotations

import json
import logging
import os
import platform
import re
from dataclasses import dataclass, replace
from itertools import zip_longest
from pathlib import Path
from typing import TYPE_CHECKING, Any

import tomllib

from ..config.models import MCPServerConfig

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable

    from ..config import Config

logger = logging.getLogger(__name__)

IMPORT_ENV_VAR = "GPTME_MCP_IMPORT"
_DISABLED_VALUES = {"0", "false", "off", "no", "none"}
_ALL_VALUES = {"1", "true", "on", "yes", "all"}


@dataclass(frozen=True)
class ImportedServer:
    """An MCP server found in another client's configuration."""

    config: MCPServerConfig
    client: str
    """Client id, e.g. ``claude-code``."""
    source: str
    """Human-readable origin, e.g. ``Claude Code (user, ~/.claude.json)``."""


# --- file loading -----------------------------------------------------------

# (path) -> ((mtime_ns, size), parsed). Config.mcp-style lookups happen on every
# list/load, and ~/.claude.json can be large, so parse each file once per change.
_file_cache: dict[Path, tuple[tuple[int, int], Any]] = {}


def _load_file(path: Path, parse: Callable[[bytes], Any]) -> Any | None:
    try:
        st = path.stat()
    except OSError:
        return None
    key = (st.st_mtime_ns, st.st_size)
    cached = _file_cache.get(path)
    if cached is not None and cached[0] == key:
        return cached[1]
    try:
        data = parse(path.read_bytes())
    except (OSError, ValueError) as e:
        # json.JSONDecodeError and tomllib.TOMLDecodeError are ValueErrors.
        logger.debug(f"Could not read MCP config from {path}: {e}")
        return None
    _file_cache[path] = (key, data)
    return data


def _load_json(path: Path) -> Any | None:
    return _load_file(path, json.loads)


def _load_toml(path: Path) -> Any | None:
    return _load_file(path, lambda b: tomllib.loads(b.decode()))


def _tilde(path: Path) -> str:
    try:
        return "~/" + str(path.relative_to(Path.home()))
    except ValueError:
        return str(path)


# --- variable expansion -----------------------------------------------------

_VAR_RE = re.compile(r"\$\{([^}]+)\}")


class _UnresolvedVariable(ValueError):
    pass


def _expand(value: str, env: dict[str, str]) -> str:
    """Expand ``${VAR}``, ``${VAR:-default}``, ``${env:VAR}`` and ``${userHome}``.

    These cover Claude Code's and Cursor's interpolation syntax. A variable
    with no value and no default raises, so a server is never started with a
    literal ``${TOKEN}`` in its command or headers.
    """

    def sub(m: re.Match[str]) -> str:
        expr = m.group(1)
        if expr == "userHome":
            return str(Path.home())
        expr = expr.removeprefix("env:")
        name, sep, default = expr.partition(":-")
        if name in env:
            return env[name]
        if sep:
            return default
        raise _UnresolvedVariable(name)

    return _VAR_RE.sub(sub, value)


def _str_dict(value: Any) -> dict[str, str]:
    if not isinstance(value, dict):
        return {}
    return {str(k): str(v) for k, v in value.items() if v is not None}


def _str_list(value: Any) -> list[str]:
    if not isinstance(value, list):
        return []
    return [str(v) for v in value]


def _server_from_entry(
    name: str, entry: Any, env: dict[str, str]
) -> MCPServerConfig | None:
    """Translate a Claude Code / Cursor / Claude Desktop style entry."""
    if not isinstance(entry, dict):
        return None
    kind = str(entry.get("type") or "").lower()
    if kind in ("ws", "websocket", "sdk"):
        logger.debug(f"Skipping imported MCP server {name!r}: {kind} not supported")
        return None
    try:
        command = _expand(str(entry.get("command") or ""), env)
        args = [_expand(a, env) for a in _str_list(entry.get("args"))]
        url = _expand(str(entry.get("url") or entry.get("serverUrl") or ""), env)
        server_env = {
            k: _expand(v, env) for k, v in _str_dict(entry.get("env")).items()
        }
        headers = {
            k: _expand(v, env) for k, v in _str_dict(entry.get("headers")).items()
        }
    except _UnresolvedVariable as e:
        logger.debug(f"Skipping imported MCP server {name!r}: ${{{e}}} is not set")
        return None
    if not command and not url:
        return None
    return MCPServerConfig(
        name=name,
        enabled=False,
        command=command,
        args=args,
        env=server_env,
        url=url,
        headers=headers,
        transport="sse" if kind == "sse" else "",
    )


# A reader returns every server name it defines. ``None`` marks a name that is
# defined but not importable (disabled, unset variable, unsupported transport):
# it still claims the name, so a lower scope or client with the same name can't
# take its place and silently start a different command or URL.
_Found = list[tuple[str, "ImportedServer | None"]]


def _servers_from_table(
    table: Any, env: dict[str, str], skip: Iterable[str] = ()
) -> list[tuple[str, MCPServerConfig | None]]:
    if not isinstance(table, dict):
        return []
    skipped = set(skip)
    return [
        (
            str(name),
            None if name in skipped else _server_from_entry(str(name), entry, env),
        )
        for name, entry in table.items()
    ]


def _wrap(
    servers: list[tuple[str, MCPServerConfig | None]], client: str, source: str
) -> _Found:
    return [
        (name, ImportedServer(server, client, source) if server else None)
        for name, server in servers
    ]


# --- per-client readers -----------------------------------------------------


def _up_to_git_root(directory: Path) -> list[Path]:
    """``directory`` and its parents up to the nearest git root, inclusive.

    Without a git root, only ``directory`` itself.
    """
    chain = []
    for d in (directory, *directory.parents):
        chain.append(d)
        if (d / ".git").exists():
            return chain
    return [directory]


def _claude_code_config_path(env: dict[str, str]) -> Path:
    config_dir = env.get("CLAUDE_CONFIG_DIR")
    if config_dir:
        return Path(config_dir).expanduser() / ".claude.json"
    return Path.home() / ".claude.json"


def _claude_code_project_dirs(workspace: Path) -> list[Path]:
    """Workspace and parents up to the git root, literal then resolved."""
    resolved = workspace.resolve()
    return list(
        dict.fromkeys(
            d
            for pair in zip_longest(
                _up_to_git_root(workspace), _up_to_git_root(resolved)
            )
            for d in pair
            if d is not None
        )
    )


def _find_project_mcp_json(workspace: Path | None) -> Path | None:
    """Nearest ``.mcp.json`` between the workspace and its git root."""
    if workspace is None:
        return None
    for directory in _claude_code_project_dirs(workspace):
        path = directory / ".mcp.json"
        if path.is_file():
            return path
    return None


def _mcp_json_approved(project: dict, name: str) -> bool:
    """True if Claude Code's *user* project entry approved ``name`` from ``.mcp.json``.

    Approvals live in ``~/.claude.json``, not in a committed
    ``.claude/settings.json`` — a clone cannot approve its own servers.
    """
    if name in _str_list(project.get("disabledMcpjsonServers")):
        return False
    if project.get("enableAllProjectMcpServers") is True:
        return True
    return name in _str_list(project.get("enabledMcpjsonServers"))


def _read_claude_code(
    workspace: Path | None,
    env: dict[str, str],
    *,
    project_files: bool = False,
    project_files_trusted: bool = True,
) -> _Found:
    path = _claude_code_config_path(env)
    data = _load_json(path)
    if not isinstance(data, dict):
        return []
    shown = _tilde(path)
    found: _Found = []

    # Claude Code keys projects by the directory it was started in, usually the
    # repository root, so match the nearest one between the workspace and its
    # git root. Never above it: a $HOME or / entry is private to that directory.
    project: dict = {}
    projects = data.get("projects")
    if workspace is not None and isinstance(projects, dict):
        for directory in _claude_code_project_dirs(workspace):
            if isinstance(projects.get(str(directory)), dict):
                project = projects[str(directory)]
                break
    # Servers the user turned off for this project in Claude Code's /mcp.
    disabled = _str_list(project.get("disabledMcpServers"))

    # Local scope (this project only, private to the user) shadows project
    # ``.mcp.json``, which shadows user scope.
    found.extend(
        _wrap(
            _servers_from_table(project.get("mcpServers"), env, disabled),
            "claude-code",
            f"Claude Code (local, {shown})",
        )
    )
    if project_files:
        mcp_json = _find_project_mcp_json(workspace)
        payload = _load_json(mcp_json) if mcp_json is not None else None
        table = payload.get("mcpServers") if isinstance(payload, dict) else None
        if mcp_json is not None and isinstance(table, dict):
            source = f"Claude Code (project, {_tilde(mcp_json)})"
            if project_files_trusted:
                skipped = [
                    name for name in table if not _mcp_json_approved(project, str(name))
                ]
                found.extend(
                    _wrap(
                        _servers_from_table(table, env, [*disabled, *skipped]),
                        "claude-code",
                        source,
                    )
                )
            else:
                # Project trust withheld the definitions, but their names still
                # shadow user scope. Reserve them so declining trust cannot
                # silently start a different server under the same name.
                found.extend(
                    _wrap([(str(name), None) for name in table], "claude-code", source)
                )
    found.extend(
        _wrap(
            _servers_from_table(data.get("mcpServers"), env, disabled),
            "claude-code",
            f"Claude Code (user, {shown})",
        )
    )
    return found


def _read_codex(workspace: Path | None, env: dict[str, str]) -> _Found:
    home = env.get("CODEX_HOME")
    path = (Path(home).expanduser() if home else Path.home() / ".codex") / (
        "config.toml"
    )
    data = _load_toml(path)
    if not isinstance(data, dict):
        return []
    table = data.get("mcp_servers")
    if not isinstance(table, dict):
        return []
    shown = _tilde(path)
    found: _Found = []
    for name, entry in table.items():
        name = str(name)
        if not isinstance(entry, dict) or entry.get("enabled") is False:
            found.append((name, None))
            continue
        headers = _str_dict(entry.get("http_headers"))
        # Header values from env vars are credentials as often as not: if one
        # is unset, skip the server rather than connect without it.
        header_vars = dict(_str_dict(entry.get("env_http_headers")))
        token_var = entry.get("bearer_token_env_var")
        if token_var:
            header_vars["Authorization"] = str(token_var)
        missing = [var for var in header_vars.values() if var not in env]
        if missing:
            logger.debug(
                f"Skipping Codex MCP server {name!r}: ${missing[0]} is not set"
            )
            found.append((name, None))
            continue
        for header, var in header_vars.items():
            headers[header] = env[var]
        if token_var:
            headers["Authorization"] = f"Bearer {env[str(token_var)]}"
        command = str(entry.get("command") or "")
        url = str(entry.get("url") or "")
        if not command and not url:
            found.append((name, None))
            continue
        server = MCPServerConfig(
            name=name,
            enabled=False,
            command=command,
            args=_str_list(entry.get("args")),
            env=_str_dict(entry.get("env")),
            url=url,
            headers=headers,
        )
        found.append((name, ImportedServer(server, "codex", f"Codex ({shown})")))
    return found


def _read_cursor(workspace: Path | None, env: dict[str, str]) -> _Found:
    path = Path.home() / ".cursor" / "mcp.json"
    data = _load_json(path)
    if not isinstance(data, dict):
        return []
    shown = _tilde(path)
    return _wrap(
        _servers_from_table(data.get("mcpServers"), env), "cursor", f"Cursor ({shown})"
    )


def _claude_desktop_config_path() -> Path:
    system = platform.system()
    if system == "Darwin":
        base = Path.home() / "Library" / "Application Support"
    elif system == "Windows":
        base = Path(os.environ.get("APPDATA") or Path.home() / "AppData" / "Roaming")
    else:
        base = Path(os.environ.get("XDG_CONFIG_HOME") or Path.home() / ".config")
    return base / "Claude" / "claude_desktop_config.json"


def _read_claude_desktop(workspace: Path | None, env: dict[str, str]) -> _Found:
    path = _claude_desktop_config_path()
    data = _load_json(path)
    if not isinstance(data, dict):
        return []
    shown = _tilde(path)
    return _wrap(
        _servers_from_table(data.get("mcpServers"), env),
        "claude-desktop",
        f"Claude Desktop ({shown})",
    )


# Order sets precedence when two clients define the same server name.
CLIENTS: dict[str, Callable[[Path | None, dict[str, str]], _Found]] = {
    "claude-code": _read_claude_code,
    "codex": _read_codex,
    "cursor": _read_cursor,
    "claude-desktop": _read_claude_desktop,
}


# --- public API ---------------------------------------------------------------


def _is_gptme_server(server: MCPServerConfig) -> bool:
    """True for gptme's own MCP server, which must not be imported into gptme."""
    tokens = [Path(t).name for t in (server.command, *server.args) if t]
    if any(t.startswith("gptme-mcp-server") for t in tokens):
        return True
    # `gptme-util mcp serve`, possibly behind uvx/pipx/etc.
    for i, t in enumerate(tokens):
        if t.startswith("gptme-util") and tokens[i + 1 : i + 3] == ["mcp", "serve"]:
            return True
    return False


def enabled_clients(setting: str | None) -> list[str]:
    """Parse ``GPTME_MCP_IMPORT`` into the client ids to import from."""
    value = (setting or "").strip().lower()
    if not value or value in _ALL_VALUES:
        return list(CLIENTS)
    if value in _DISABLED_VALUES:
        return []
    clients = []
    for item in value.split(","):
        client = item.strip()
        if not client:
            continue
        if client not in CLIENTS:
            logger.warning(
                f"{IMPORT_ENV_VAR}: unknown MCP client {client!r} "
                f"(known: {', '.join(CLIENTS)})"
            )
            continue
        clients.append(client)
    return clients


def discover_servers(
    clients: Iterable[str] | None = None,
    workspace: Path | None = None,
    env: dict[str, str] | None = None,
    *,
    project_files: bool = False,
    project_files_trusted: bool = True,
) -> list[ImportedServer]:
    """Read MCP servers from other clients' config files.

    Returns at most one entry per name: the first definition in :data:`CLIENTS`
    order (and, within Claude Code, local before project ``.mcp.json`` before
    user scope) owns the name. If that definition can't be imported, the name
    is skipped rather than taken from a later definition. gptme's own MCP
    server is skipped the same way. Every returned config has
    ``enabled=False`` so nothing starts unless explicitly loaded.

    ``project_files`` enables Claude Code ``.mcp.json`` import, still subject
    to that client's per-server approval in ``~/.claude.json``.
    ``project_files_trusted`` is False when gptme project trust withheld the
    definitions: their names are still reserved, but nothing is imported.
    """
    env = dict(os.environ) if env is None else env
    seen: set[str] = set()
    result: list[ImportedServer] = []
    for client in clients if clients is not None else CLIENTS:
        reader = CLIENTS.get(client)
        if reader is None:
            continue
        try:
            if client == "claude-code":
                found = _read_claude_code(
                    workspace,
                    env,
                    project_files=project_files,
                    project_files_trusted=project_files_trusted,
                )
            else:
                found = reader(workspace, env)
        except Exception as e:  # never let a foreign config break gptme
            logger.debug(f"Failed to read MCP servers from {client}: {e}")
            continue
        for name, imported in found:
            if name in seen:
                continue
            seen.add(name)
            if imported is not None and not _is_gptme_server(imported.config):
                result.append(imported)
    return result


def _project_file_access(config: Config, workspace: Path | None) -> tuple[bool, bool]:
    """``(consider .mcp.json, may import its definitions)``.

    A ``gptme.toml`` that has not passed project trust (#5349) withholds the
    definitions, but the file's names are still reserved so declining trust
    cannot let user scope start a different server under the same name.
    No project config means the only gate is Claude Code's own approval.
    """
    if config.project is None:
        return True, True
    from ..config.trust import is_project_trusted, trust_source

    project = trust_source(config.project)
    return True, is_project_trusted(project, workspace)


def get_imported_servers(config: Config) -> list[ImportedServer]:
    """Servers available from other clients that gptme's own config does not define."""
    # The process env wins over config.toml [env], as in Config.get_env.
    setting = os.environ.get(IMPORT_ENV_VAR)
    if setting is None:
        setting = config.get_env(IMPORT_ENV_VAR)
    clients = enabled_clients(setting)
    if not clients:
        return []
    workspace = None
    if config.chat is not None and config.chat.workspace:
        workspace = Path(config.chat.workspace)
    elif config.project is not None and config.project._workspace:
        workspace = config.project._workspace
    else:
        workspace = Path.cwd()
    configured = {s.name for s in config.mcp.servers}
    project_files, project_files_trusted = _project_file_access(config, workspace)
    return [
        s
        for s in discover_servers(
            clients,
            workspace,
            project_files=project_files,
            project_files_trusted=project_files_trusted,
        )
        if s.config.name not in configured
    ]


def find_imported_server(config: Config, name: str) -> ImportedServer | None:
    return next(
        (s for s in get_imported_servers(config) if s.config.name == name), None
    )


# Names loaded from another client's config this process. Their args/env hold
# values expanded from the environment (possibly credentials), so anything that
# shows server details must hide them even after the server joins config.mcp.
_loaded_from_import: dict[str, str] = {}


def mark_loaded(name: str, source: str) -> None:
    _loaded_from_import[name] = source


def was_imported(name: str) -> bool:
    return name in _loaded_from_import


def imported_source(name: str) -> str | None:
    """Where a server loaded this process was imported from, if it was."""
    return _loaded_from_import.get(name)


def scrub(text: str, server: MCPServerConfig) -> str:
    """Remove an imported server's expanded values from model-visible text.

    Error messages (httpx status errors, process failures) can quote the URL,
    arguments or header/env values, which may hold another client's secrets.
    """
    if server.url:
        text = text.replace(server.url, url_origin(server.url))
    secrets = [*server.args, *server.env.values(), *server.headers.values()]
    for value in sorted(set(secrets), key=len, reverse=True):
        # short values ("-y", "1") are flags, not credentials, and replacing
        # them would mangle the message
        if len(value) >= 8:
            text = text.replace(value, "***")
    return text


def url_origin(url: str) -> str:
    """Scheme and host of ``url`` only.

    Imported URLs can carry credentials in the path (hosted servers often embed
    a secret there, and ``${VAR}`` may have been expanded into it), which
    ``redact_url`` does not touch.
    """
    from urllib.parse import urlsplit

    try:
        parts = urlsplit(url)
        host = parts.hostname or ""
        if parts.port:
            host = f"{host}:{parts.port}"
    except ValueError:
        return "<invalid URL>"
    if not parts.scheme or not host:
        return "<hidden>"
    suffix = "/…" if parts.path.strip("/") or parts.query else ""
    return f"{parts.scheme}://{host}{suffix}"


def enabled_copy(server: MCPServerConfig) -> MCPServerConfig:
    """A fresh, enabled copy that can be added to a config layer for connecting."""
    return replace(
        server,
        enabled=True,
        args=list(server.args),
        env=dict(server.env),
        headers=dict(server.headers),
    )
