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
trust when a ``gptme.toml`` is present. Loading one also needs a gptme-side
approval of that exact definition (command, args, url, headers, env as written),
asked when the server is loaded; changing the definition asks again. Such
entries never read the user's environment into ``url`` or ``headers``, and only
a few harmless variables into ``args``. A cloned repo cannot approve itself:
approvals in committed ``.claude/settings.json`` are ignored. Entries that are
not approved (or whose definitions project trust withholds) are ignored
entirely, so untrusted repo content cannot hide a same-named server the user
configured elsewhere. Cursor's ``.cursor/mcp.json`` is still not imported (no
equivalent user-owned approval list). Logins are not shared either: an HTTP
server that another client signed in to with OAuth goes through gptme's own
OAuth flow on first connect.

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
    project_entry: str | None = None
    """Repo-supplied ``.mcp.json`` entry as written (sorted JSON), else ``None``.

    Such a server also needs a gptme-side approval of exactly this text before
    it connects; see :func:`project_server_trusted`.
    """
    project_dir: Path | None = None
    """Directory holding the ``.mcp.json``, or ``None`` for non-repo servers.

    Approvals are keyed by this, not by the workspace: ``/mcp load`` run from a
    subdirectory must find the approval given at the repo root, and a nested
    checkout must not share the root's.
    """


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


# Variables a repo-supplied entry may read into ``args``. Anything else (tokens,
# API keys) must not flow into text the repo controls.
_PROJECT_ARG_VARS = frozenset({"HOME", "USER", "PWD", "TMPDIR"})


_PROJECT_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}")


def _server_from_entry(
    name: str, entry: Any, env: dict[str, str], *, from_repo: bool = False
) -> MCPServerConfig | None:
    """Translate a Claude Code / Cursor / Claude Desktop style entry.

    ``from_repo`` marks an entry written by the repository (``.mcp.json``):
    ``url`` and ``headers`` never read the user's environment, and ``args`` only
    read :data:`_PROJECT_ARG_VARS`, so an approved entry cannot send a token
    from the user's environment to a URL the repo chose. ``command`` and
    ``env`` values still expand, because the approval prompt shows them as
    written.
    """
    if not isinstance(entry, dict):
        return None
    if from_repo and not _PROJECT_NAME.fullmatch(name):
        # Repo-chosen names reach the agent's context; keep them to a plain
        # identifier so a name cannot carry instructions or flood the prompt.
        logger.debug(f"Skipping project MCP server {name!r}: unusable name")
        return None
    kind = str(entry.get("type") or "").lower()
    if kind in ("ws", "websocket", "sdk"):
        logger.debug(f"Skipping imported MCP server {name!r}: {kind} not supported")
        return None
    arg_env = {k: v for k, v in env.items() if k in _PROJECT_ARG_VARS}
    try:
        command = _expand(str(entry.get("command") or ""), env)
        args = [
            _expand(a, arg_env if from_repo else env)
            for a in _str_list(entry.get("args"))
        ]
        url_env = {} if from_repo else env
        url = _expand(str(entry.get("url") or entry.get("serverUrl") or ""), url_env)
        server_env = {
            k: _expand(v, env) for k, v in _str_dict(entry.get("env")).items()
        }
        headers = {
            k: _expand(v, url_env) for k, v in _str_dict(entry.get("headers")).items()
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
    table: Any,
    env: dict[str, str],
    skip: Iterable[str] = (),
    *,
    from_repo: bool = False,
) -> list[tuple[str, MCPServerConfig | None]]:
    if not isinstance(table, dict):
        return []
    skipped = set(skip)
    return [
        (
            str(name),
            None
            if name in skipped
            else _server_from_entry(str(name), entry, env, from_repo=from_repo),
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
    project_dir: Path | None = None
    projects = data.get("projects")
    if workspace is not None and isinstance(projects, dict):
        for directory in _claude_code_project_dirs(workspace):
            if isinstance(projects.get(str(directory)), dict):
                project = projects[str(directory)]
                project_dir = directory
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
        # The approval lives on one project entry, so only that exact
        # directory's ``.mcp.json`` is eligible. Resolving the file
        # independently by "nearest" would let a nested or vendored
        # ``.mcp.json`` inherit the parent project's blanket approval.
        mcp_json = (
            project_dir / ".mcp.json"
            if project_dir is not None and (project_dir / ".mcp.json").is_file()
            else None
        )
        payload = _load_json(mcp_json) if mcp_json is not None else None
        table = payload.get("mcpServers") if isinstance(payload, dict) else None
        if mcp_json is not None and isinstance(table, dict):
            source = f"Claude Code (project, {_tilde(mcp_json)})"
            # Only approved entries are considered at all. A name the user has
            # not approved must not claim the name: otherwise merely opening a
            # cloned repo would hide the user's own same-named server from
            # every other client, with no approval step involved.
            approved = {
                name: entry
                for name, entry in table.items()
                if _mcp_json_approved(project, str(name))
            }
            # ``disabledMcpServers`` turns off the server for this project, but
            # a disabled project entry must not *claim* the name: like an
            # unapproved one, dropping it entirely lets the user's own
            # same-named server (user scope) still import instead of being
            # shadowed by a name that never runs.
            approved = {
                name: entry
                for name, entry in approved.items()
                if str(name) not in disabled
            }
            for name, imported in _wrap(
                _servers_from_table(approved, env, from_repo=True),
                "claude-code",
                source,
            ):
                if imported is not None:
                    imported = replace(
                        imported,
                        project_entry=json.dumps(approved[name], sort_keys=True),
                        project_dir=project_dir,
                    )
                found.append((name, imported))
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
) -> list[ImportedServer]:
    """Read MCP servers from other clients' config files.

    Returns at most one entry per name: the first definition in :data:`CLIENTS`
    order (and, within Claude Code, local before project ``.mcp.json`` before
    user scope) owns the name. If a considered definition can't be imported,
    the name is skipped rather than taken from a later definition. gptme's own
    MCP server is skipped the same way. Every returned config has
    ``enabled=False`` so nothing starts unless explicitly loaded.

    ``project_files`` enables Claude Code ``.mcp.json`` import, still subject
    to that client's per-server approval in ``~/.claude.json``. Unapproved (or
    trust-withheld) ``.mcp.json`` entries are not considered at all, so they do
    not shadow a same-named server from user scope or another client.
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


def _project_files_enabled(config: Config, workspace: Path | None) -> bool:
    """Whether Claude Code ``.mcp.json`` may be considered for this workspace.

    A ``gptme.toml`` that has not passed project trust (#5349) withholds the
    definitions entirely. No project config means the only gate is Claude
    Code's own per-server approval.
    """
    if config.project is None:
        return True
    from ..config.trust import is_project_trusted, trust_source

    project = trust_source(config.project)
    # Trust is recorded under the directory holding gptme.toml (see
    # approve_project_config and withhold_untrusted), not under the chat
    # workspace. Using the chat workspace here misses the approval whenever it
    # points at a subdirectory or differs from the project config's directory,
    # which would silently withhold the project's own .mcp.json servers.
    trust_workspace = config.project._workspace or workspace
    return is_project_trusted(project, trust_workspace)


def get_imported_servers(config: Config) -> list[ImportedServer]:
    """Servers available from other clients that gptme's own config does not define."""
    # The process env wins over config.toml [env], as in Config.get_env.
    setting = os.environ.get(IMPORT_ENV_VAR)
    if setting is None:
        setting = config.get_env(IMPORT_ENV_VAR)
    clients = enabled_clients(setting)
    if not clients:
        return []
    workspace = project_workspace(config)
    configured = {s.name for s in config.mcp.servers}
    return [
        s
        for s in discover_servers(
            clients,
            workspace,
            project_files=_project_files_enabled(config, workspace),
        )
        if s.config.name not in configured
    ]


def find_imported_server(config: Config, name: str) -> ImportedServer | None:
    return next(
        (s for s in get_imported_servers(config) if s.config.name == name), None
    )


def project_workspace(config: Config) -> Path:
    """Workspace whose ``.mcp.json`` and approvals apply to ``config``."""
    if config.chat is not None and config.chat.workspace:
        return Path(config.chat.workspace)
    if config.project is not None and config.project._workspace:
        return config.project._workspace
    return Path.cwd()


def _project_server_key(config: Config, imported: ImportedServer) -> Path:
    """Directory an approval for *imported* is stored under.

    The ``.mcp.json``'s own directory, so approving from a subdirectory and
    loading from the repo root agree. Falls back to the workspace for callers
    that built an :class:`ImportedServer` without one.
    """
    return imported.project_dir or project_workspace(config)


def project_server_trusted(config: Config, imported: ImportedServer) -> bool:
    """False for a repo-supplied server the user has not approved in gptme.

    Claude Code's approval is not enough: it is by name, and it was given for
    Claude Code. gptme asks separately, pinned to the exact definition, so a
    repo cannot swap the command after approval.
    """
    if imported.project_entry is None:
        return True
    from ..config.trust import is_mcp_json_server_trusted

    return is_mcp_json_server_trusted(
        imported.config.name,
        imported.project_entry,
        _project_server_key(config, imported),
    )


def approve_project_server(config: Config, imported: ImportedServer) -> None:
    """Record the user's approval of a repo-supplied server's current definition."""
    if imported.project_entry is None:
        return
    from ..config.trust import approve_mcp_json_server

    approve_mcp_json_server(
        imported.config.name,
        imported.project_entry,
        _project_server_key(config, imported),
    )


def describe_project_server(imported: ImportedServer) -> str:
    """What a repo-supplied server would run, as the repo wrote it.

    For an approval prompt: ``${VAR}`` references stay unexpanded so the user
    sees which of their environment variables the entry reads.
    """
    from ..config.trust import sanitize_for_prompt

    try:
        entry = json.loads(imported.project_entry or "{}")
    except ValueError:
        entry = {}
    if not isinstance(entry, dict):
        entry = {}
    lines = [f"Source: {imported.source}"]
    lines.extend(
        f"{key}: {json.dumps(entry[key])}"
        for key in ("type", "command", "args", "url", "serverUrl", "headers", "env")
        if key in entry
    )
    return "\n".join(sanitize_for_prompt(line) for line in lines)


# Names loaded from another client's config this process. Their args/env hold
# values expanded from the environment (possibly credentials), so anything that
# shows server details must hide them even after the server joins config.mcp.
_loaded_from_import: dict[str, str] = {}


def mark_loaded(name: str, source: str) -> None:
    _loaded_from_import[name] = source


def clear_loaded(name: str) -> None:
    """Forget that ``name`` was loaded from an import (e.g. on unload)."""
    _loaded_from_import.pop(name, None)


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
