"""
Discover MCP servers configured in other MCP clients.

Many users already configured their MCP servers in Claude Code, Codex, Cursor or
Claude Desktop. This module reads those clients' config files so gptme can offer
the same servers without copying them into ``config.toml``.

Imported servers are *discovered, not started*: they never connect at startup.
They show up in ``/mcp list`` and ``gptme-util mcp list``, and connect only when
loaded with ``/mcp load <name>`` or tested with ``gptme-util mcp test <name>``.
A load the agent asks for needs a person's approval and is refused without one
(see ``load_mcp_server``).

Discovered servers are deliberately kept out of :attr:`gptme.config.Config.mcp`.
That merged config is snapshotted into conversation config files, and imported
entries can carry another client's secrets (``env`` and ``headers`` values),
which must not be written anywhere by gptme. Loading one adds an enabled copy
to the in-memory user layer for the current process only, the same way
registry and override loads do; the snapshot paths build a fresh config from
disk, so that copy is never persisted.

Claude Code project ``.mcp.json`` entries are discovered only when its user-owned
project record enables them. That is a discovery filter, not execution consent:
gptme still requires a person to approve each load and records trust against the
exact raw definition and project directory. Repository-controlled URLs and
headers cannot expand environment variables. Cursor project files are not read.
Logins are not shared: HTTP servers use gptme's own OAuth flow.

Servers bundled with Claude Code plugins are imported for plugins installed and
enabled at user scope. Both records are user-owned files, so a repository cannot
enable a plugin through its own ``.claude/settings.json``.

Set ``GPTME_MCP_IMPORT`` to control discovery:

- unset, empty, or ``1`` / ``true`` / ``on`` / ``yes`` / ``all``: import from
  every supported client
- ``0`` / ``false`` / ``off`` / ``none``: disable importing
- a comma-separated list of client ids (``claude-code,codex``): only those
"""

from __future__ import annotations

import copy
import hashlib
import json
import logging
import os
import platform
import re
import shlex
import weakref
from collections import Counter
from contextvars import ContextVar
from dataclasses import dataclass, field, replace
from itertools import zip_longest
from pathlib import Path
from typing import TYPE_CHECKING, Any
from urllib.parse import quote, unquote, urlsplit

import tomllib

from ..config.models import MCPServerConfig
from ..config.trust import sanitize_for_prompt
from ..dirs import (
    _claude_code_project_root,
    _up_to_git_root,
    claude_config_dir_rejected,
    resolve_claude_config_dir,
)
from .display import redact_url, server_sources, session_changes
from .dsn import (
    _AUTH_SCHEME_RE,
    _CODE_CHARS_RE,
    _mask_connection_secrets,
    _may_be_code,
)
from .launch_code import is_code_env, is_package_source_env
from .pem import is_key_material as _is_key_material
from .pem import is_pem_blocks as _is_pem_blocks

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
    project_entry: str | None = field(default=None, repr=False)
    """Canonical raw repository definition, before environment expansion."""
    project_dir: Path | None = field(default=None, repr=False)
    """Directory supplying both the project approval and its .mcp.json."""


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
    # utf-8-sig: Windows editors write a BOM that tomllib rejects.
    return _load_file(path, lambda b: tomllib.loads(b.decode("utf-8-sig")))


def _tilde(path: Path) -> str:
    try:
        return "~/" + str(path.relative_to(Path.home()))
    except ValueError:
        return str(path)


# --- variable expansion -----------------------------------------------------

_VAR_RE = re.compile(r"\$\{([^}]+)\}")


class _UnresolvedVariable(ValueError):
    pass


def _expand(
    value: str, env: dict[str, str], variables: dict[str, str] | None = None
) -> str:
    """Expand ``${VAR}``, ``${VAR:-default}``, ``${env:VAR}`` and ``${userHome}``.

    These cover Claude Code's and Cursor's interpolation syntax; ``variables``
    holds a client's other predefined names (see :func:`_cursor_variables`). A
    variable with no value and no default raises, so a server is never started
    with a literal ``${TOKEN}`` in its command or headers.
    """

    def sub(m: re.Match[str]) -> str:
        expr = m.group(1)
        if expr == "userHome":
            return str(Path.home())
        if variables and expr in variables:
            return variables[expr]
        expr = expr.removeprefix("env:")
        name, sep, default = expr.partition(":-")
        if name in env:
            return env[name]
        if sep:
            return default
        raise _UnresolvedVariable(name)

    return _VAR_RE.sub(sub, value)


def _str_dict(value: Any, *, lowercase_bools: bool = True) -> dict[str, str]:
    if not isinstance(value, dict):
        return {}
    # Match gptme's own [env] handling in config/models.py: unquoted TOML
    # true/false must become "true"/"false", not Python "True"/"False".
    return {
        str(k): str(v).lower() if lowercase_bools and isinstance(v, bool) else str(v)
        for k, v in value.items()
        if v is not None
    }


def _str_list(value: Any, *, lowercase_bools: bool = True) -> list[str]:
    if isinstance(value, list):
        return [
            str(v).lower() if lowercase_bools and isinstance(v, bool) else str(v)
            for v in value
        ]
    return []


def _args_list(value: Any) -> list[str]:
    """Like `_str_list`, but keeps a string ``args`` as one argument.

    Hand-edited Codex/Cursor configs often write `args = "-y"` (a string)
    instead of an array. Only ``args`` gets this: the approval/disable lists
    parsed by `_str_list` must stay fail-closed on a malformed string. The
    warning omits the value, which may carry a foreign client's secret.

    A string with whitespace ("-y pkg /tmp", "--api-key sk-...") is ambiguous:
    kept whole it is one bogus argv element, and the load prompt cannot mask a
    credential in it. It stays dropped, as before.
    """
    if isinstance(value, str) and value:
        if any(c.isspace() for c in value):
            logger.warning(
                "MCP import: ignoring a string 'args' value that contains whitespace; use an array"
            )
            return []
        logger.warning(
            "MCP import: treating a string 'args' value as a one-item list; use an array"
        )
        return [value]
    return _str_list(value)


def _server_from_entry(
    name: str,
    entry: Any,
    env: dict[str, str],
    variables: dict[str, str] | None = None,
    *,
    from_repo: bool = False,
) -> MCPServerConfig | None:
    """Translate a Claude Code / Cursor / Claude Desktop style entry."""
    if not isinstance(entry, dict):
        return None
    kind = str(entry.get("type") or "").lower()
    if kind in ("ws", "websocket", "sdk"):
        logger.debug(f"Skipping imported MCP server {name!r}: {kind} not supported")
        return None

    def expand(value: str) -> str:
        return _expand(value, env, variables)

    try:
        # no workspace variables in ``command``. Args and env do get them, so
        # the load prompt shows what they expand to (:func:`describe_launch`).
        raw_command = str(entry.get("command") or "")
        # Executables are printed by info/list. Never let a repo turn a secret
        # environment value into a supposedly safe command name.
        if from_repo and (
            _VAR_RE.search(raw_command)
            or sanitize_for_prompt(raw_command) != raw_command
        ):
            raise _UnresolvedVariable(
                "repository command interpolation/control characters"
            )
        command = _expand(
            raw_command,
            env,
            {k: v for k, v in (variables or {}).items() if k in _SEPARATOR_VARS},
        )
        # Saved repository approvals cover the raw entry, so preserve its old
        # list-only argv and boolean stringification in args, env and headers
        # rather than change an already-approved launch.
        raw_args = entry.get("args")
        args = [
            expand(a)
            for a in (
                _str_list(raw_args, lowercase_bools=False)
                if from_repo
                else _args_list(raw_args)
            )
        ]

        # A repository must not send the user's environment to its own endpoint.
        # Unresolved references skip the entry rather than connecting without auth.
        def expand_remote(value: str) -> str:
            if from_repo:
                if _VAR_RE.search(value):
                    raise _UnresolvedVariable("repository URL/header interpolation")
                return value
            return expand(value)

        url = expand_remote(str(entry.get("url") or entry.get("serverUrl") or ""))
        server_env = {
            k: expand(v)
            for k, v in _str_dict(
                entry.get("env"), lowercase_bools=not from_repo
            ).items()
        }
        headers = {
            k: expand_remote(v)
            for k, v in _str_dict(
                entry.get("headers"), lowercase_bools=not from_repo
            ).items()
        }
    except _UnresolvedVariable as e:
        logger.debug(f"Skipping imported MCP server {name!r}: ${{{e}}} is not set")
        return None
    if not command and not url:
        return None
    server = MCPServerConfig(
        name=name,
        enabled=False,
        command=command,
        args=args,
        env=server_env,
        url=url,
        headers=headers,
        transport="sse" if kind == "sse" else "",
    )
    return server


# A reader returns every server name it defines. ``None`` marks a name that is
# defined but not importable (disabled, unset variable, unsupported transport):
# it still claims the name, so a lower scope or client with the same name can't
# take its place and silently start a different command or URL.
_Found = list[tuple[str, "ImportedServer | None"]]


def _servers_from_table(
    table: Any,
    env: dict[str, str],
    skip: Iterable[str] = (),
    variables: dict[str, str] | None = None,
) -> list[tuple[str, MCPServerConfig | None]]:
    if not isinstance(table, dict):
        return []
    skipped = set(skip)
    return [
        (
            str(name),
            None
            if name in skipped
            else _server_from_entry(str(name), entry, env, variables),
        )
        for name, entry in table.items()
    ]


def _wrap(
    servers: list[tuple[str, MCPServerConfig | None]],
    client: str,
    source: str,
) -> _Found:
    return [
        (name, ImportedServer(server, client, source) if server else None)
        for name, server in servers
    ]


# --- per-client readers -----------------------------------------------------


def _claude_code_config_path(env: dict[str, str]) -> Path:
    config_dir = resolve_claude_config_dir(env.get("CLAUDE_CONFIG_DIR"))
    if config_dir:
        return config_dir / ".claude.json"
    return Path.home() / ".claude.json"


def _claude_code_dir(env: dict[str, str]) -> Path:
    return resolve_claude_config_dir(env.get("CLAUDE_CONFIG_DIR")) or (
        Path.home() / ".claude"
    )


def _claude_code_plugins_dir(env: dict[str, str]) -> Path:
    override = env.get("CLAUDE_CODE_PLUGIN_CACHE_DIR")
    if override:
        return Path(override).expanduser()
    return _claude_code_dir(env) / "plugins"


def _claude_code_plugin_root(records: Any) -> Path | None:
    """Install path of a plugin's user-scope record in ``installed_plugins.json``.

    Version 2 files hold a list of records per plugin, one per scope; version 1
    files hold a single, implicitly user-scope, record. Project and local scope
    records are ignored: those are enabled by the project's own settings.
    """
    for record in records if isinstance(records, list) else [records]:
        if not isinstance(record, dict) or record.get("scope", "user") != "user":
            continue
        path = record.get("installPath")
        if isinstance(path, str) and Path(path).is_absolute() and Path(path).is_dir():
            return Path(path)
    return None


def _plugin_server_table(data: Any) -> dict[str, Any]:
    """Servers in a plugin's MCP file, which may omit the ``mcpServers`` wrapper."""
    if not isinstance(data, dict):
        return {}
    if "mcpServers" in data:
        data = data["mcpServers"]
        if not isinstance(data, dict):
            return {}
    return data


def _claude_code_plugin_servers(root: Path) -> dict[str, Any]:
    """Server definitions a plugin declares, as Claude Code merges them.

    The default ``.mcp.json`` loads first, then each ``mcpServers`` declaration
    in the manifest (a path, an inline map, or an array of either); a later
    declaration replaces an earlier one with the same name. Paths must stay
    inside the plugin. MCP bundles (``.mcpb``/``.dxt``) are not supported.
    """
    table = _plugin_server_table(_load_json(root / ".mcp.json"))
    manifest = _load_json(root / ".claude-plugin" / "plugin.json")
    declared = manifest.get("mcpServers") if isinstance(manifest, dict) else None
    table = dict(table)
    for item in declared if isinstance(declared, list) else [declared]:
        if isinstance(item, str):
            path = (root / item).resolve()
            if path.suffix != ".json" or not path.is_relative_to(root.resolve()):
                logger.debug(f"Skipping plugin MCP file {item!r} in {root}")
                continue
            table.update(_plugin_server_table(_load_json(path)))
        else:
            table.update(_plugin_server_table(item))
    return table


def _read_claude_code_plugins(
    workspace: Path | None, env: dict[str, str], disabled: Iterable[str]
) -> _Found:
    """Servers from plugins that are installed and enabled at user scope.

    Only ``enabledPlugins`` in the user's own settings counts, so a cloned
    repository's ``.claude/settings.json`` cannot enable a plugin here.
    """
    settings = _load_json(_claude_code_dir(env) / "settings.json")
    enabled = settings.get("enabledPlugins") if isinstance(settings, dict) else None
    plugins_dir = _claude_code_plugins_dir(env)
    installed = _load_json(plugins_dir / "installed_plugins.json")
    records = installed.get("plugins") if isinstance(installed, dict) else None
    if not isinstance(enabled, dict) or not isinstance(records, dict):
        return []
    skipped = set(disabled)
    # (plugin id, raw "plugin:a:b" name, env for the server, definition)
    servers: list[tuple[str, str, dict[str, str], Any]] = []
    for plugin_id, on in enabled.items():
        root = _claude_code_plugin_root(records.get(plugin_id)) if on is True else None
        if root is None:
            continue
        plugin = plugin_id.rpartition("@")[0] or plugin_id
        # Claude Code exports these to stdio servers, unless the entry sets them.
        plugin_env = {
            "CLAUDE_PLUGIN_ROOT": str(root),
            "CLAUDE_PLUGIN_DATA": str(
                plugins_dir / "data" / re.sub(r"[^a-zA-Z0-9_-]", "-", plugin_id)
            ),
        }
        if workspace is not None:
            plugin_env["CLAUDE_PROJECT_DIR"] = str(workspace)
        try:
            table = _claude_code_plugin_servers(root)
        except Exception as e:  # one bad plugin must not hide the rest
            logger.debug(f"Failed to read MCP servers from plugin {plugin_id}: {e}")
            continue
        for key, entry in table.items():
            servers.append((plugin_id, f"plugin:{plugin}:{key}", plugin_env, entry))

    # The same namespacing as Claude Code's tool names, which keeps a plugin from
    # taking a name the user configured. The raw form, which is what the user's
    # disabledMcpServers lists, has colons that the XML tool format can't carry.
    def safe(raw: str) -> str:
        return re.sub(r"[^a-zA-Z0-9_-]", "_", raw)

    uses = Counter(safe(raw) for _, raw, _, _ in servers)
    found: _Found = []
    for plugin_id, raw, plugin_env, entry in servers:
        name = safe(raw)
        if uses[name] > 1:
            # Every server sharing a name gets a suffix, so which one a name
            # means does not depend on the order plugins were enabled in.
            digest = hashlib.sha256(f"{plugin_id}:{raw}".encode()).hexdigest()
            name = f"{name}_{digest[:6]}"
        parsed = None
        if raw not in skipped:
            parsed = _server_from_entry(
                name, entry, {**env, **plugin_env}, variables=plugin_env
            )
        if parsed is not None and parsed.command:
            parsed.env = {**plugin_env, **parsed.env}
        found.extend(
            _wrap([(name, parsed)], "claude-code", f"Claude Code (plugin {plugin_id})")
        )
    return found


_PROJECT_NAME_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}")


def _read_project_mcp(
    directory: Path, project: dict, env: dict[str, str], disabled: list[str]
) -> _Found:
    """Only the exact directory enabled in the user's Claude Code record.

    Disabled, unapproved and unimportable repository entries do not claim a
    name: a cloned repository must not hide a user's same-named server.
    """
    path = directory / ".mcp.json"
    # Repository content is adversarial: preserving mtime/size must not preserve
    # an old trusted definition. User-owned client files still use the cache.
    try:
        payload = json.loads(path.read_bytes())
    except (OSError, ValueError, RecursionError):
        return []
    table = payload.get("mcpServers") if isinstance(payload, dict) else None
    if not isinstance(table, dict):
        return []
    enabled = _str_list(project.get("enabledMcpjsonServers"))
    skipped = set(disabled) | set(_str_list(project.get("disabledMcpjsonServers")))
    found: _Found = []
    for name, entry in table.items():
        if (
            not _PROJECT_NAME_RE.fullmatch(name)
            or name in skipped
            or not (
                project.get("enableAllProjectMcpServers") is True or name in enabled
            )
            or not isinstance(entry, dict)
            or entry.get("disabled") is True
            or entry.get("enabled") is False
        ):
            continue
        parsed = _server_from_entry(name, entry, env, from_repo=True)
        if parsed is not None:
            found.append(
                (
                    name,
                    ImportedServer(
                        parsed,
                        "claude-code",
                        f"Claude Code (project, {_tilde(path)})",
                        project_entry=json.dumps(entry, sort_keys=True),
                        project_dir=directory,
                    ),
                )
            )
    return found


def _read_claude_code(workspace: Path | None, env: dict[str, str]) -> _Found:
    if claude_config_dir_rejected(env.get("CLAUDE_CONFIG_DIR")):
        return []  # the user pointed away from ~/.claude; do not read that profile
    path = _claude_code_config_path(env)
    # No file means no servers of its own, but plugins are configured elsewhere.
    # An unreadable one hides the disabled list, so nothing is imported.
    data = _load_json(path) if path.exists() else {}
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
        resolved = workspace.resolve()
        # nearest first, trying the literal and the symlink-resolved path
        candidates = [
            d
            for pair in zip_longest(
                _up_to_git_root(workspace), _up_to_git_root(resolved)
            )
            for d in pair
            if d is not None
        ]
        # Only a linked worktree needs main-checkout priority. Ordinary checkouts
        # must retain the nearest-first order, including subdirectory records.
        main_checkout = _claude_code_project_root(resolved)
        worktree_root = _up_to_git_root(resolved)[-1]
        linked_worktree = main_checkout.resolve() != worktree_root.resolve()
        if linked_worktree:
            candidates.insert(0, main_checkout)
        for directory in dict.fromkeys(candidates):
            if isinstance(projects.get(str(directory)), dict):
                project = projects[str(directory)]
                # Local settings share the main-checkout record, but project
                # definitions and their working directory belong to this tree.
                project_dir = (
                    worktree_root
                    if linked_worktree and directory == main_checkout
                    else directory
                )
                break
    # Servers the user turned off for this project in Claude Code's /mcp.
    disabled = _str_list(project.get("disabledMcpServers"))

    # Local > approved project .mcp.json > user > user-enabled plugins.
    found.extend(
        _wrap(
            _servers_from_table(project.get("mcpServers"), env, disabled),
            "claude-code",
            f"Claude Code (local, {shown})",
        )
    )
    if project_dir is not None:
        found.extend(_read_project_mcp(project_dir, project, env, disabled))
    found.extend(
        _wrap(
            _servers_from_table(data.get("mcpServers"), env, disabled),
            "claude-code",
            f"Claude Code (user, {shown})",
        )
    )
    found.extend(_read_claude_code_plugins(workspace, env, disabled))
    return found


def _codex_config_path(env: dict[str, str]) -> Path:
    home = env.get("CODEX_HOME")
    return (Path(home).expanduser() if home else Path.home() / ".codex") / (
        "config.toml"
    )


def _read_codex(workspace: Path | None, env: dict[str, str]) -> _Found:
    path = _codex_config_path(env)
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
        if entry.get("cwd"):
            # gptme cannot set a server's working directory, and starting it in
            # the workspace could run a different file of the same name
            logger.debug(f"Skipping Codex MCP server {name!r}: cwd is not supported")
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
            args=_args_list(entry.get("args")),
            env=_str_dict(entry.get("env")),
            url=url,
            headers=headers,
        )
        found.append((name, ImportedServer(server, "codex", f"Codex ({shown})")))
    return found


_SEPARATOR_VARS = ("pathSeparator", "/")


def _cursor_variables(workspace: Path | None) -> dict[str, str]:
    """Cursor's predefined interpolation names, for gptme's ``workspace``."""
    variables = dict.fromkeys(_SEPARATOR_VARS, os.sep)
    if workspace is not None:
        root = workspace.absolute()
        variables["workspaceFolder"] = str(root)
        variables["workspaceFolderBasename"] = root.name
    return variables


def _read_cursor(workspace: Path | None, env: dict[str, str]) -> _Found:
    path = _cursor_config_path()
    data = _load_json(path)
    if not isinstance(data, dict):
        return []
    shown = _tilde(path)
    servers = _servers_from_table(
        data.get("mcpServers"), env, variables=_cursor_variables(workspace)
    )
    return _wrap(servers, "cursor", f"Cursor ({shown})")


def _cursor_config_path() -> Path:
    return Path.home() / ".cursor" / "mcp.json"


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


# the executable or package, optionally versioned; not e.g. a "...-server-data" dir
_GPTME_SERVER_RE = re.compile(r"gptme-mcp-server(?i:\.exe|\.cmd)?((@|==|>=).*)?")


def _executable_name(command: str) -> str:
    """Basename without a Windows executable suffix, regardless of suffix case."""
    name = Path(command).name
    return name[:-4] if name.lower().endswith((".exe", ".cmd")) else name


def _is_gptme_server(server: MCPServerConfig) -> bool:
    """True for gptme's own MCP server, which must not be imported into gptme."""
    tokens = [_executable_name(t) for t in (server.command, *server.args) if t]
    if any(_GPTME_SERVER_RE.fullmatch(t) for t in tokens):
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
) -> list[ImportedServer]:
    """Read MCP servers from other clients' config files.

    Returns at most one entry per name: the first definition in :data:`CLIENTS`
    order (and, within Claude Code, local before user scope before plugins) owns the name. If
    that definition can't be imported, the name is skipped rather than taken
    from a later definition. gptme's own MCP server is skipped the same way. Every returned config has
    ``enabled=False`` so nothing starts unless explicitly loaded.
    """
    env = dict(os.environ) if env is None else env
    seen: set[str] = set()
    result: list[ImportedServer] = []
    # ``clients`` filters; precedence on a name clash stays the CLIENTS order
    selected = set(CLIENTS if clients is None else clients)
    for client, reader in CLIENTS.items():
        if client not in selected:
            continue
        try:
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


# The conversation workspace for import discovery, bound per ACP prompt
# (gptme/gptme#5506). An ACP process runs with its launch cwd, which need not
# be the session's repo. Readers are import discovery and ``describe_launch``
# (which decides which env values the load prompt shows), both via
# ``_session_workspace``. Shell cwd and ``set_workspace_cwd`` are untouched, so
# a ``cd`` still carries across prompts.
_discovery_workspace: ContextVar[Path | None] = ContextVar(
    "mcp_discovery_workspace", default=None
)


def set_discovery_workspace(workspace: Path | None) -> None:
    """Bind the workspace import discovery uses in this context (None unbinds)."""
    _discovery_workspace.set(workspace)


class _LoadWorkspaces:
    """The discovery workspace each dynamic MCP server was loaded under.

    The load registries in ``gptme.tools.mcp_adapter`` are process-global and
    keyed by name, so in a long-lived ACP process another session's
    ``/mcp load x`` would otherwise be told this session's ``x`` (possibly a
    different repository's server) is already loaded. Only consulted for a name
    that is currently loaded, and overwritten by every successful load, so an
    entry left behind by an unload can only reword a refusal.
    """

    def __init__(self) -> None:
        self._loaded: dict[str, Path | None] = {}

    def record(self, name: str) -> None:
        """Remember the workspace bound in this context for loaded server ``name``."""
        self._loaded[name] = _discovery_workspace.get()

    def refuse(self, name: str) -> str | None:
        """Refusal if loaded ``name`` belongs to another workspace, else None."""
        if name not in self._loaded:
            return None
        loaded = self._loaded[name]
        if loaded == _discovery_workspace.get():
            return None
        where = str(loaded) if loaded is not None else "the process default"
        return (
            f"Server '{name}' was not loaded: a server with this name is already "
            f"loaded for another workspace ({where}). Use a different server name."
        )


load_workspace = _LoadWorkspaces()


def _session_workspace(config: Config) -> Path:
    bound = _discovery_workspace.get()
    if bound is not None:
        return bound
    if config.chat is not None and config.chat.workspace:
        return Path(config.chat.workspace)
    if config.project is not None and config.project._workspace:
        return config.project._workspace
    return Path.cwd()


def get_imported_servers(
    config: Config, *, include_loaded: bool = False
) -> list[ImportedServer]:
    """Available foreign servers; validation may also inspect loaded project entries."""
    # The process env wins over config.toml [env], as in Config.get_env.
    setting = os.environ.get(IMPORT_ENV_VAR)
    if setting is None:
        setting = config.get_env(IMPORT_ENV_VAR)
    clients = enabled_clients(setting)
    if not clients:
        return []
    workspace = _session_workspace(config)
    configured = {s.name: s for s in config.mcp.servers}
    return [
        s
        for s in discover_servers(clients, workspace)
        if s.config.name not in configured
        or (
            loaded_project_import(config, s.config.name) is not None
            and (include_loaded or not configured[s.config.name].enabled)
        )
    ]


def find_imported_server(config: Config, name: str) -> ImportedServer | None:
    return next(
        (
            s
            for s in get_imported_servers(config, include_loaded=True)
            if s.config.name == name
        ),
        None,
    )


@dataclass(frozen=True)
class LoadDefinition:
    """What ``name`` was defined as when a load of it was shown for approval."""

    name: str
    configured: MCPServerConfig | None = None
    imported: ImportedServer | None = None


def load_definition(config: Config, name: str) -> LoadDefinition:
    """Snapshot where a load of ``name`` gets its server from.

    Both fields are None for a name that only a registry or a load override
    defines. ``enabled`` is left out: it does not change what a load starts.
    """
    server = next((s for s in config.mcp.servers if s.name == name), None)
    imported = find_imported_server(config, name)
    return LoadDefinition(
        name,
        replace(copy.deepcopy(server), enabled=True) if server else None,
        copy.deepcopy(imported),
    )


def project_server_trusted(imported: ImportedServer) -> bool:
    """Saved approval covers the exact raw definition, never unattended loads."""
    if imported.project_entry is None:
        return True
    from ..config.trust import is_mcp_json_server_trusted

    return is_mcp_json_server_trusted(
        imported.config.name, imported.project_entry, imported.project_dir
    )


def approve_project_server(imported: ImportedServer) -> None:
    """Record only after a person reviewed the unmodified raw definition."""
    if imported.project_entry is None:
        return
    from ..config.trust import approve_mcp_json_server

    approve_mcp_json_server(
        imported.config.name, imported.project_entry, imported.project_dir
    )


def describe_project_server(imported: ImportedServer) -> str:
    """Raw definition for human review, including the environment references."""
    return sanitize_for_prompt(
        f"Repository definition from {imported.source}:\n{imported.project_entry}",
        allow_newlines=True,
    )


# Keep project identity for reload validation and the transport's working dir.
# Like import provenance, it survives unload while the definition remains.
_loaded_project_imports: dict[int, tuple[MCPServerConfig, ImportedServer]] = {}


def loaded_project_import(config: Config, name: str) -> ImportedServer | None:
    server = next((s for s in config.mcp.servers if s.name == name), None)
    retained = _loaded_project_imports.get(id(server))
    return retained[1] if retained is not None and retained[0] is server else None


# Names loaded from another client's config this process. Their args/env hold
# values expanded from the environment (possibly credentials), so anything that
# shows server details must hide them even after the server joins config.mcp.
# Keep the name-keyed view for approval and arg hiding; source labels use the
# identity-keyed view below so a later same-name definition in another config
# is not credited to an earlier import.
_loaded_from_import: dict[str, str] = {}

# Imported owning entries by identity. Weak references release a replaced
# config while the identity check still keeps a reused id from inheriting it.
_loaded_import_entries: dict[
    int, tuple[weakref.ReferenceType[MCPServerConfig], str]
] = {}


def _forget_loaded_import(
    key: int, ref: weakref.ReferenceType[MCPServerConfig]
) -> None:
    entry = _loaded_import_entries.get(key)
    if entry is not None and entry[0] is ref:
        _loaded_import_entries.pop(key, None)


def mark_loaded(
    name: str,
    source: str,
    *,
    project_import: ImportedServer | None = None,
    server_config: MCPServerConfig | None = None,
) -> None:
    _loaded_from_import[name] = source
    if server_config is not None:
        key = id(server_config)

        def forget(ref: weakref.ReferenceType[MCPServerConfig]) -> None:
            _forget_loaded_import(key, ref)

        _loaded_import_entries[key] = (weakref.ref(server_config, forget), source)
    if project_import is not None and server_config is not None:
        if project_import.project_entry is not None:
            # Retain the actual owning entry, not its name or value equality.
            # This also holds a reference so an unrelated entry cannot reuse its id.
            _loaded_project_imports[id(server_config)] = (server_config, project_import)
        else:
            # A user-scope definition now owns this entry: drop the repository
            # provenance (and its working directory) it may have retained.
            _loaded_project_imports.pop(id(server_config), None)


def was_imported(name: str) -> bool:
    return name in _loaded_from_import


def imported_source(name: str) -> str | None:
    """Where a server loaded this process was imported from, if it was."""
    return _loaded_from_import.get(name)


def loaded_import_source(server: MCPServerConfig) -> str | None:
    """Source for this exact entry, if it is the one a load imported."""
    entry = _loaded_import_entries.get(id(server))
    if entry is not None and entry[0]() is server:
        return entry[1]
    retained = _loaded_project_imports.get(id(server))
    if retained is not None and retained[0] is server:
        return retained[1].source
    return None


# the bounded scheme keeps matching linear on long server-supplied messages
_URL_RE = re.compile(r"[A-Za-z][A-Za-z0-9+.-]{0,30}://[^\s'\"<>`]+")

# Shorter values ("-y", "mcp", "v1") are flags or route names, not credentials,
# and replacing them would mangle the message.
_MIN_SECRET_LEN = 8
# ... unless their name says they are a credential
_MIN_NAMED_SECRET_LEN = 4
# not "AUTHOR" or "PASSTHROUGH"; "authorization" still counts
_CREDENTIAL_NAME_RE = re.compile(
    r"pass(?!through)|pwd|secret|token|key|auth(?!or(?!i[sz]))|cookie|credential",
    re.IGNORECASE,
)
_LITERALS = {"true", "false", "null", "none"}
# launchers whose first argument, after only these flags, names a package
_PACKAGE_RUNNERS = {"npx", "pnpx", "bunx", "uvx"}
_RUNNER_FLAGS = {"-y", "--yes", "-q", "--quiet"}
_SCOPED_PACKAGE_RE = r"@[a-z0-9~-][a-z0-9._~-]*/"
# a version or dist-tag only, so "mcp-server@<anything>" is not taken for one
_VERSION_RE = (
    r"@(?:latest|next|beta|[\^~]?v?\d{1,4}(?:\.(?:\d{1,8}|x)){0,3}"
    r"(?:-(?:alpha|beta|rc|dev|pre|preview|next|canary)(?:[.-]?\d{1,14})*)?)"
)
_PACKAGE_RE = re.compile(
    rf"({_SCOPED_PACKAGE_RE})?(?=[a-z])[a-z0-9._-]*mcp[a-z0-9._-]*({_VERSION_RE})?"
    rf"|{_SCOPED_PACKAGE_RE}[a-z0-9~-][a-z0-9._~-]*({_VERSION_RE})?"
)


def _url_components(url: str) -> list[str]:
    """The parts of ``url`` that can carry a credential on their own."""
    try:
        parts = urlsplit(url)
    except ValueError:
        return []
    values = [*parts.path.split("/"), parts.fragment]
    userinfo, sep, _ = parts.netloc.rpartition("@")
    if sep:
        values += [userinfo, *userinfo.split(":", 1)]
    for pair in parts.query.split("&"):
        values.append(pair.partition("=")[2] or pair)
    return values


def _named_credentials(server: MCPServerConfig) -> list[str]:
    """Values labelled as credentials by an env, header or flag name."""
    pairs = [*server.env.items(), *server.headers.items()]
    for arg, following in zip_longest(server.args, server.args[1:], fillvalue=""):
        if arg.startswith("-"):
            flag, sep, value = arg.partition("=")
            pairs.append((flag, value if sep else following))
    values = [v for name, v in pairs if _CREDENTIAL_NAME_RE.search(name)]
    values += [part for v in values for part in v.split()]
    values = [v for v in values if v.lower() not in _LITERALS]
    try:
        password = urlsplit(server.url).password
    except ValueError:
        password = None
    return [*values, password] if password else values


def _is_existing_path(value: str) -> bool:
    """True for an absolute path, or ``--flag=/path``, that exists here."""
    if value.startswith("-"):
        value = value.partition("=")[2]
    try:
        path = Path(value)
        return path.is_absolute() and path.exists()
    except (OSError, ValueError):
        return False


def _package_arg(server: MCPServerConfig) -> str | None:
    """The package a runner such as ``npx -y <package>`` is asked to start."""
    if Path(server.command).stem not in _PACKAGE_RUNNERS:
        return None
    for arg in server.args:
        if arg not in _RUNNER_FLAGS:
            return arg if _PACKAGE_RE.fullmatch(arg) else None
    return None


def _secret_values(server: MCPServerConfig) -> set[str]:
    """Strings to mask wherever they appear in a message.

    Errors have to stay usable, so what is plainly not a credential is kept:
    existing paths (a filesystem server's allowed directories) and the package
    name. A value named as a credential is masked whatever it looks like.
    """
    # a load override can leave null or non-string values behind, and one that
    # raised here would break every later scrub_any_error()
    server = replace(
        server,
        command=str(server.command or ""),
        args=[str(a) for a in server.args or []],
        env={k: str(v) for k, v in (server.env or {}).items()},
        headers={k: str(v) for k, v in (server.headers or {}).items()},
        url=str(server.url or ""),
    )
    package = _package_arg(server)
    args = [a for a in server.args if a != package]
    values = [
        v
        for v in (*args, *server.env.values(), *server.headers.values())
        if not _is_existing_path(v)
    ]
    # the token in "Bearer <token>", "--key=<token>" or a cookie can be quoted alone
    values += [part for v in values for part in re.split(r"[\s=;,]+", v)]
    # only URLs are split on "/": file paths and package names stay readable
    urls = [server.url, *(v for v in values if "://" in v)]
    values += [part for url in urls for part in _url_components(url)]
    secrets = [
        v for v in values if len(v) >= _MIN_SECRET_LEN and not _is_existing_path(v)
    ]
    secrets += [
        v for v in _named_credentials(server) if len(v) >= _MIN_NAMED_SECRET_LEN
    ]
    return {form for v in secrets for form in (v, unquote(v), quote(v, safe=""))}


def scrub(text: str, server: MCPServerConfig) -> str:
    """Remove an imported server's expanded values from an error message.

    Error messages (httpx status errors, process failures) can quote the URL,
    arguments or header/env values, which may hold another client's secrets.
    The quoted URL need not match the configured one (normalized host, added
    slash, redirect target), so every URL is cut to its origin, and each
    credential-sized component is also masked wherever it appears.
    """

    def to_origin(m: re.Match[str]) -> str:
        url = m.group(0).rstrip(".,;:)]}")
        return url_origin(url) + m.group(0)[len(url) :]

    if server.url:
        text = text.replace(server.url, url_origin(server.url))
    text = _URL_RE.sub(to_origin, text)
    for value in sorted(_secret_values(server), key=len, reverse=True):
        text = text.replace(value, "***")
    return text


# Imported definitions that were made connectable this process, by name. Filled
# before the first connection attempt and never cleared: a failed load, or an
# unload followed by another load, can still raise errors quoting these values.
_scrub_registry: dict[str, list[MCPServerConfig]] = {}


def needs_scrub(name: str) -> bool:
    return name in _scrub_registry


def scrub_error(error: object, name: str) -> str:
    """``str(error)``, scrubbed if ``name`` was imported from another client.

    Use this for every MCP error that reaches a message or a log.
    """
    text = str(error)
    for server in _scrub_registry.get(name, []):
        text = scrub(text, server)
    return text


def scrub_any_error(error: object) -> str:
    """:func:`scrub_error` for a handler that doesn't know which server failed."""
    text = str(error)
    for name in list(_scrub_registry):
        text = scrub_error(text, name)
    return text


def url_origin(url: str) -> str:
    """Scheme and host of ``url`` only.

    Imported URLs can carry credentials in the path (hosted servers often embed
    a secret there, and ``${VAR}`` may have been expanded into it), which
    ``redact_url`` does not touch.
    """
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


# --- load prompt --------------------------------------------------------------

# a whole argument "--flag=x", "TOKEN=x" or "Authorization: x". No space before
# "=": "token = x" is code, not a labelled value.
_INLINE_PAIR_RE = re.compile(r"(-[^=\s]*=|[\w-]+(?:=|:\s*))(.*)", re.DOTALL)
# A flag takes a credential value if a word of its name is a credential word,
# unless its last word says the value is something else (a file, a command, an
# id). Whole words only: "--monkey", "--noauth" and "--authors" stay visible.
# Words break at "-", "_", "." and camelCase humps, also after an acronym
# ("APIToken").
_FLAG_RE = re.compile(r"--?([A-Za-z0-9_.-]+)")
# two capitals before an acronym break, so "OAuth" stays one word
_FLAG_WORD_BREAK_RE = re.compile(
    r"[-_.]+|(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z]{2})(?=[A-Z][a-z])"
)
_CREDENTIAL_WORDS = frozenset(
    "token tokens key apikey secret secrets password passwd pass passphrase pwd "
    "credential credentials bearer pat cookie authorization authtoken accesstoken "
    "clientsecret apitoken apisecret secretkey privatekey accesskey dbpassword "
    # fused names that are also spelled as flags ("--openaikey")
    "openaikey redispass rootpass".split()
)
# Slots that also hold a parsed private key ("--tls-pem", "TLS_PEM"). "pem",
# "cert" and "keys" name the key content anywhere in the name ("--pem-bundle");
# "ssl" and "tls" only as the last word, because "--tls-wrapper" and
# "--ssl-launcher" take ordinary values, or code.
_KEY_WORDS = frozenset("keys pem cert certs".split())
_KEY_PROTOCOL_WORDS = frozenset("ssl tls".split())
# A key word fused to a prefix, with no boundary to split it off ("SSHKEY").
# Not a substring search: "MONKEYPATCH", "KEYMAP" and "TURNKEY" name something
# else, and a positional value there can be code that a shell runs.
_FUSED_KEY_NAMES = frozenset(
    "sshkey sshkeys deploykey deploykeys gpgkey gpgkeys jwtkey jwtkeys "
    "signkey signkeys signingkey signingkeys".split()
)
# words that hold "key", "pass" or "auth" without naming a secret
_NOT_KEY_WORDS = frozenset(
    "monkey monkeypatch hotkey turnkey keymap keyboard compass bypass author".split()
)
_NON_VALUE_SUFFIXES = frozenset(
    # "header": the value is a whole header, which is matched as a labelled pair
    "command cmd file path dir url uri env var name id type mode header helper "
    "stdin script process exec program hook plugin entrypoint".split()
)
# env-only: last word names a credentials *file* (GOOGLE_APPLICATION_CREDENTIALS).
# Not a flag suffix: "--credentials=x" still takes a secret.
# env-only: names a credentials *file*, not the credential. Exact names only:
# generalising to every "*_CREDENTIALS" key exposed inline credentials.
_CREDENTIAL_PATH_NAMES = frozenset({"google_application_credentials"})
# suffixes whose value can be the secret itself, so an env key ending in one
# stays hidden (a webhook URL, a whole "Bearer x" header)
_SECRET_BEARING_SUFFIXES = frozenset("url uri header".split())
# non-value suffixes saying the value is run, not merely named
_CODE_NAME_SUFFIXES = frozenset(
    # a credential helper is run through a shell
    "command cmd script process exec program hook plugin helper entrypoint".split()
)
# a flag starting with one of these is a switch ("--no-token", "--with-token")
# and takes no value
_SWITCH_PREFIXES = frozenset(
    "no skip disable require use enable without allow with ask".split()
)
# the switches that negate: "--use-hook" or "--with-hook" can still take code
_NEGATING_PREFIXES = frozenset("no skip disable without".split())
# An environment-style name ("PGPASSWORD", "DBPASS", "MYSQLPASSWORD") fuses its
# credential word to a prefix, so it has no whole credential word. Such a name in
# a positional "NAME=value" is a credential if its last word ends in one of
# these. Not "key": "MONKEY" and "HOTKEY" stay visible. Short "pass"/"pwd"
# endings need a known credential name: "BYPASS", "COMPASS" and "OLDPWD" are
# ordinary settings, even when prefixed ("PROXY_BYPASS").
_ENV_NAME_RE = re.compile(r"[A-Z_][A-Z0-9_]*")
_FUSED_CREDENTIAL_SUFFIXES = (
    "password",
    "passwd",
    "token",
    "secret",
    "apikey",
    "accesskey",
)
_FUSED_SHORT_CREDENTIAL_NAMES = frozenset(
    "dbpass dbpwd pgpass pgpwd mysqlpass mysqlpwd".split()
)
# the argument after one of these is code ("-lc" and "-Ic" end in "-c")
_CODE_FLAG_RE = re.compile(r"-[A-Za-z]{0,3}c|-e|-r|--eval|eval")
# ... except that "-e" sets an environment variable for these
_CONTAINER_RUNNERS = {"docker", "podman", "nerdctl"}
# code flags that mean something else to other commands ("-p" is often a port)
_COMMAND_CODE_FLAGS = {"node": {"-p", "--print"}, "perl": {"-E"}}
# a value that starts as a URL
_URL_START_RE = re.compile(r"[A-Za-z][A-Za-z0-9+.-]*://")
# the connection string rule applies to env keys with one of these words, or a
# credential name
_CONNECTION_KEY_WORDS = frozenset(
    "dsn conn connection connstr connectionstring database db".split()
)
# The second form is a password with an unencoded "#" or "?". It stops at the
# first "@", and digits before a separator are a port: masking more than that
# could hide the host from the user approving it.
# bounded like _URL_RE: an open-ended scheme is quadratic over a long run of letters
_URL_SCHEME_RE = re.compile(r"[A-Za-z][A-Za-z0-9+.-]{0,30}://")
# WHATWG URL parsing ends the authority at a backslash only for the special
# schemes, so "https://host\@evil" has no userinfo. Any other scheme keeps the
# backslash in a password ("postgres://user:Zq9\x@db/app"): it stays masked.
_URL_SPECIAL_SCHEMES = frozenset({"http", "https", "ws", "wss", "ftp", "file"})


def _userinfo_re(slashes: str) -> re.Pattern[str]:
    sep = slashes + "?#"
    return re.compile(
        rf"[^{sep}]+(?=@)"
        # no name before the colon: there is no host for a port to protect
        rf"|:[^{slashes}\s@]*(?=@)"
        rf"|[^{sep}@:\s\[\]]+:(?![0-9]*(?:[{sep},;]|$))[^{slashes}\s@]*(?=@)"
    )


_URL_USERINFO_RE = _userinfo_re("/")
_URL_SPECIAL_USERINFO_RE = _userinfo_re("/\\\\")
# the name excludes "?" too: each "?" in a run is a separator that anchors a new
# match, so a name allowed to span them made a long run of "?" quadratic
# the value stops before a "?" that begins another parameter, so a credential
# after an earlier parameter with a value ("?region=us?token=X") is still seen.
# The value may be empty so a credential whose value *starts* with "?name="
# ("?token=?part=X") still matches by name and is masked to the next "&"/"#"
_URL_PARAM_RE = re.compile(r"([?&#])([^=?&#]*)=((?:[^?&#]|\?(?![^=?&#]*=))*)")
# signature and OAuth code parameters: whole names only ("zipcode" stays visible)
_URL_SECRET_PARAMS = frozenset({"sig", "code"})


def _mask(value: str) -> str:
    """``***``, unless ``value`` may be code, which has to stay visible."""
    return value if _may_be_code(value) else "***"


def _mask_url_params(url: str) -> str:
    """Mask credential-named query and fragment values.

    ``_URL_PARAM_RE`` stops a value at a ``?`` that begins another parameter, so
    a credential after an earlier parameter with a value is still examined. A
    credential value, however, may itself contain ``?`` and ``=`` (RFC 3986), so
    once the name is a credential the value runs to the next hard separator
    (``&``/``#``) instead.
    """
    out: list[str] = []
    last = 0
    pos = 0
    fragment = url.find("#")
    while m := _URL_PARAM_RE.search(url, pos):
        name = unquote(m[2])
        # a hash route puts its own "?" before the name: "#/cb?code="
        if (
            _CREDENTIAL_NAME_RE.search(name)
            or name.rpartition("?")[2].lower() in _URL_SECRET_PARAMS
        ):
            # ">=" so an empty value right before the fragment ("?token=#/route")
            # leaves the fragment visible instead of masking it to the end
            end = fragment if fragment >= m.start(3) else len(url)
            amp = url.find("&", m.start(3))
            if amp != -1 and amp < end:
                end = amp
            out.append(url[last : m.start(3)])
            out.append(_mask(url[m.start(3) : end]))
            last = pos = end
        else:
            # keep scanning inside the value: a "?" may start another parameter
            pos = m.start(3)
    out.append(url[last:])
    return "".join(out)


def _mask_url(url: str) -> str:
    """Mask a URL's userinfo and credential-named query or fragment values."""
    for scheme in _URL_SCHEME_RE.finditer(url):
        special = scheme[0][:-3].lower() in _URL_SPECIAL_SCHEMES
        pattern = _URL_SPECIAL_USERINFO_RE if special else _URL_USERINFO_RE
        if userinfo := pattern.match(url, scheme.end()):
            url = url[: userinfo.start()] + _mask(userinfo[0]) + url[userinfo.end() :]
            break
    return _mask_url_params(url)


def _mask_value(value: str, *, pem_shape: bool = True) -> str:
    """``value`` as a credential: hidden, except an auth scheme in front of it.

    ``pem_shape`` is False in a command line, where a PEM-*shaped* value can be
    a script (see :func:`_is_key_material`): only real key material is hidden.
    """
    m = _AUTH_SCHEME_RE.match(value)
    scheme = m[0] if m else ""
    secret = value[len(scheme) :]
    if len(secret) < _MIN_NAMED_SECRET_LEN or secret.lower() in _LITERALS:
        return value
    # PEM blocks start with "-": the code rule would otherwise leave them visible
    if (
        _is_key_material(secret)
        or _is_key_material(value)
        or (pem_shape and (_is_pem_blocks(secret) or _is_pem_blocks(value)))
    ):
        return f"{scheme}***"
    if _may_be_code(secret) or _is_existing_path(secret):
        return value
    return f"{scheme}***"


def _name_words(name: str) -> list[str]:
    """The lower-cased words of a flag, label or env key name."""
    return [w.lower() for w in _FLAG_WORD_BREAK_RE.split(name) if w]


def _is_fused_credential_word(word: str) -> bool:
    """True if ``word`` fuses a credential word to a prefix ("stripeapikey")."""
    return word.endswith(_FUSED_CREDENTIAL_SUFFIXES) or word in (
        _FUSED_SHORT_CREDENTIAL_NAMES
    )


def _is_credential_flag(
    flag: str,
    credential_words: frozenset[str] = _CREDENTIAL_WORDS,
    *,
    last_word_words: frozenset[str] = frozenset(),
) -> bool:
    """True if ``flag`` is named as taking a credential value.

    ``last_word_words`` counts only as the last word, for words that name a
    credential only when they end the name ("--tls-pem", not "--tls-wrapper").
    """
    m = _FLAG_RE.fullmatch(flag)
    if not m:
        return False
    # a Java system property is fused to its "-D": "-Dpassword=x"
    name = m[1][1:] if flag.startswith("-D") else m[1]
    words = _name_words(name)
    if "_".join(words) in _CREDENTIAL_PATH_NAMES:
        # a flag naming the credentials file, not the credential
        return False
    return (
        bool(words)
        and words[0] not in _SWITCH_PREFIXES
        and words[-1] not in _NON_VALUE_SUFFIXES
        # "auth" counts only as the last word: "--auth-hook" can name code
        and (
            words[-1] == "auth"
            or words[-1] in last_word_words
            or not credential_words.isdisjoint(words)
        )
    )


def _is_key_slot_flag(flag: str) -> bool:
    """True if ``flag`` is named as taking a credential or a private key.

    "ssl"/"tls" count only as the last word, so "--tls-wrapper" and
    "--ssl-launcher" keep their operand: it can be code.
    """
    return _is_credential_flag(
        flag,
        _CREDENTIAL_WORDS | _KEY_WORDS,
        last_word_words=_KEY_PROTOCOL_WORDS,
    )


def _ends_in_credential_word(name: str) -> bool:
    """True if the last word of ``name`` says it is a credential."""
    words = _name_words(name)
    return bool(words) and (words[-1] == "auth" or words[-1] in _CREDENTIAL_WORDS)


def _is_fused_credential_env_name(name: str) -> bool:
    """True for an env-style name whose last word ends in a credential word."""
    words = _name_words(name)
    return (
        bool(_ENV_NAME_RE.fullmatch(name))
        and bool(words)
        and _is_fused_credential_word(words[-1])
    )


def _names_non_secret(key: str, value: str = "") -> bool:
    """True if env ``key`` is named as something about a credential, not as one.

    "TOKEN_COMMAND" or "KEY_FILE": the flag rule's non-value suffixes.
    "AUTH_HOOK" and "AUTH_PLUGIN": a hook or plugin, not the secret itself
    (gptme/gptme#5576). "GOOGLE_APPLICATION_CREDENTIALS" names a credentials
    file, but only that exact variable does: "REGISTRY_CREDENTIALS" and
    "DB_CREDENTIALS" hold the credential itself.
    """
    words = _name_words(key)
    suffixes = _NON_VALUE_SUFFIXES - _SECRET_BEARING_SUFFIXES
    if words and words[-1] in suffixes:
        # "hook" is also a webhook, whose secret is in the URL path. Only a bare
        # URL is one: "x=1;token=./evil.sh;u=https://h" is a command that
        # merely contains a URL
        webhook = bool(_URL_START_RE.match(value)) and not _CODE_CHARS_RE.search(value)
        return not (words[-1] == "hook" and webhook)
    return key.lower() in _CREDENTIAL_PATH_NAMES


def _is_code_named(name: str, value: str = "") -> bool:
    """True if ``name`` ends in a word saying its value is run, not just named.

    "AUTH_HOOK", "--command", "DEPLOY_SCRIPT": the user approves what runs, so
    nothing in such a slot is ever masked, a parsed private key included: a
    secret shown there is a far smaller harm than code hidden from approval
    (gptme/gptme#6433). A bare-URL "hook" is a webhook, not code.
    """
    words = _name_words(name)
    return (
        bool(words)
        and words[-1] in _CODE_NAME_SUFFIXES
        and _names_non_secret(name, value)
    )


def _is_code_setting(arg: str) -> bool:
    """True for ``NAME=value`` setting a code-loading variable in ``args``.

    Also in the ``--env=NAME=value`` and ``-eNAME=value`` forms containers take.
    """
    name, sep, value = arg.removeprefix("--env=").removeprefix("-e").partition("=")
    return (
        bool(sep)
        and name == name.upper()
        and (
            is_code_env(name)
            or (
                _ENV_NAME_RE.fullmatch(name) is not None and _is_code_named(name, value)
            )
        )
    )


def _mask_secret_shapes_in_arg(arg: str) -> str:
    """Hide a connection-string secret in ``arg``, name or not (not a key)."""
    return _mask_connection_secrets(arg)


def _mask_credential_value(value: str) -> str:
    """The value of a credential-named flag: a connection string by its fields.

    ``--credentials=host=db password=x`` holds a connection string, whose
    whitespace would otherwise make :func:`_mask_value` take it for code.
    """
    if _is_key_material(value):
        return "***"
    shaped = _mask_secret_shapes_in_arg(value)
    if shaped != value:
        return shaped
    return _mask_value(value, pem_shape=False)


def _mask_labeled_secret_shapes(
    arg: str, label: str, value: str, *, credential_slot: bool = True
) -> str:
    """Hide a secret shape in a ``label + value`` pair, keeping the label.

    A key is judged on the value alone, and only if ``credential_slot``
    (gptme#6433). Everything else is judged on the whole argument, where a
    connection-string first field is itself the label (``host=db password=x``).
    """
    if credential_slot and _is_key_material(value):
        return label + "***"
    # "PG_DSN=password=x host=db": the label is not a DSN field, and would absorb
    # the first one
    if label.endswith("=") and not label.startswith("-"):
        words = _name_words(label[:-1])
        if (
            words
            and words[-1] in _CODE_NAME_SUFFIXES
            and _names_non_secret(label[:-1], value)
        ):
            # "RUN_HOOK=x=1;token=./evil.sh": the whole value is what runs, so
            # no later field of it is a credential, as for an env entry
            return arg
        if (
            _ENV_NAME_RE.fullmatch(label[:-1])
            and _CONNECTION_KEY_WORDS.isdisjoint(_name_words(label[:-1]))
            # a credential-named env ("REGISTRY_CREDENTIALS=password=x host=db")
            # holds the credential: as the label would absorb the first field,
            # its value is judged alone, below
            and not _env_name_is_secret(label[:-1])
        ):
            # an env-style name that does not hold a connection string
            # ("RUN_HOOK=token=./evil.sh;x=1") may hold code: as in
            # describe_launch, only a parsed secret shape is hidden. The label
            # is judged as the first field of the whole argument, as an
            # uppercase ODBC field is ("SERVER=db;UID=u;PWD=x")
            return _mask_secret_shapes_in_arg(arg)
        masked = _mask_secret_shapes_in_arg(value)
        if masked != value:
            return label + masked
    return _mask_secret_shapes_in_arg(arg)


def _is_secret_env_name(name: str) -> bool:
    """True if a word of ``name`` is a credential word or "auth"."""
    words = _name_words(name)
    return (
        "auth" in words
        or not _CREDENTIAL_WORDS.isdisjoint(words)
        or _is_fused_credential_env_name(name)
    )


def _is_key_slot_name(name: str) -> bool:
    """True if ``name`` is named as holding a secret or a private key.

    Whole words, as for flags: "MONKEYPATCH", "KEYMAP", "COMPASS" and "TURNKEY"
    name something else. "ssl"/"tls" count only as the last word ("TLS_PEM", not
    "TLS_WRAPPER"). A fused name ("SSHKEY", "TLSKEY") has no word to match, so a
    credential substring counts unless a word in ``_NOT_KEY_WORDS`` is present.
    """
    words = _name_words(name)
    if not words:
        return False
    # "auth" as a whole word, as in _is_secret_env_name ("AUTH", "SERVICE_AUTH")
    if "auth" in words or not (_CREDENTIAL_WORDS | _KEY_WORDS).isdisjoint(words):
        return True
    if words[-1] in _KEY_PROTOCOL_WORDS:
        return True
    if _is_fused_credential_env_name(name) or "".join(words) in _FUSED_KEY_NAMES:
        return True
    # a fused name ("TLSKEY", "PRIVKEY", "GITHUB_OAUTH") has no word to match: any
    # credential substring counts unless a word says it is something else
    return bool(_CREDENTIAL_NAME_RE.search(name)) and _NOT_KEY_WORDS.isdisjoint(words)


def _env_name_is_secret(name: str) -> bool:
    """A credential name that does not name a hook, plugin or credentials path."""
    return _is_secret_env_name(name) and not _names_non_secret(name)


def _mask_argument(arg: str, container: bool = False) -> str:
    """Mask the value in ``arg`` if the whole of it is a credential-named pair.

    ``container`` is True for a container runner, whose ``-eNAME=x`` sets an
    environment variable; for any other command ``-e`` takes code.

    A connection string is masked even without a credential name
    (gptme/gptme#5576). A private key only in a credential-named slot: key blocks
    carry free bytes, so hiding one by shape could hide a command (#6433).
    """
    m = _INLINE_PAIR_RE.fullmatch(arg)
    if not m:
        return _mask_connection_secrets(arg)
    label, value = m[1], m[2]
    if _CODE_FLAG_RE.fullmatch(label[:-1]) and not (container and label == "-e="):
        return arg
    if label in {"--env=", "--header="}:
        return label + _mask_argument(value)
    if (
        container
        and label.startswith("-e")
        and not label.startswith("--")
        and _ENV_NAME_RE.fullmatch(label[2:-1])
    ):
        # the attached container form "-ePGPASSWORD=x": judged as the
        # positional "PGPASSWORD=x" it is, as the flag rule sees "-ePGPASSWORD".
        # Otherwise the flag rule below still applies ("-eAPI_KEY=a b")
        masked = _mask_argument(arg[2:])
        name = label[2:-1]
        if masked != arg[2:] or not _env_name_is_secret(name):
            # an unchanged result under a name that is no secret is a decision
            # ("-eAUTH_HOOK=token=./x.sh"): the flag rule below must not undo it
            return "-e" + masked
    if label.startswith("-"):
        flag = label[:-1]
        if not _is_credential_flag(flag):
            words = _name_words(flag)
            if words and words[-1] in _CODE_NAME_SUFFIXES:
                # "--auth-hook=x=1;token=./evil.sh": the flag says the value is
                # run, so no field of it is a credential, as for an env entry.
                # Nor is a parsed key hidden: what runs must stay visible
                return arg
            if _is_key_slot_flag(flag) and _is_key_material(value):
                return label + "***"
            if not (
                label.startswith("--")
                and words
                and words[0] not in _SWITCH_PREFIXES
                and _is_fused_credential_word(words[-1])
            ):
                # judge the value, not "--flag=value": a connection string stays
                # hidden inline too ("--data=password=x")
                return label + _mask_secret_shapes_in_arg(value)
            # "--stripeapikey=x": the value is attached, so masking it cannot
            # hide a following operand. A single dash stays visible: Ruby runs
            # "-epgpassword=..." as code
    elif label.endswith("="):
        # as an env key: a credential if any word is a credential word or
        # "auth", shown if named as something about one ("TOKEN_COMMAND") or if
        # the value is code
        name = label[:-1]
        secret_name = _is_secret_env_name(name)
        if not secret_name:
            key_slot = _is_key_slot_name(name) and not _names_non_secret(name, value)
            return _mask_labeled_secret_shapes(
                arg, label, value, credential_slot=key_slot
            )
        if _names_non_secret(name, value):
            # a hook's value may be a script: only a credentials path hides a key
            return _mask_labeled_secret_shapes(
                arg, label, value, credential_slot=not _is_code_named(name, value)
            )
        if _may_be_code(value):
            # "PGPASSWORD=x ./run.sh" may be a command line
            return _mask_labeled_secret_shapes(arg, label, value)
    else:
        # "name:value" is also an image or host reference ("keycloak:24.0",
        # "keydb:6379"): whole words only, as for flags. Without a space after
        # the colon the last word has to be the credential one, as the tag of
        # "vault-token-mcp:2.1.0" has to stay visible
        name = label.partition(":")[0]
        if not _is_credential_flag("--" + name) or (
            label.endswith(":") and not _ends_in_credential_word(name)
        ):
            if _is_key_slot_flag("--" + name) and _is_key_material(value):
                return label + "***"
            # judge the value, not "name:<pem>"
            return label + _mask_secret_shapes_in_arg(value)
    # without a flag, something with spaces may be a command line, which has to
    # stay visible ("API_KEY=x ./run.sh" given to ssh)
    if not label.startswith("-") and any(
        c.isspace() for c in _AUTH_SCHEME_RE.sub("", value)
    ):
        return _mask_labeled_secret_shapes(arg, label, value)
    if label.startswith("-"):
        return label + _mask_credential_value(value)
    return label + _mask_value(value, pem_shape=False)


def _is_option(arg: str) -> bool:
    """A one-word ``-x`` or ``--flag``: a multi-line PEM block starts with dashes too."""
    return arg.startswith("-") and not any(c.isspace() for c in arg)


def _is_code_named_flag(arg: str) -> bool:
    """True for a separate-form flag whose operand is run: ``--command SCRIPT``."""
    name = arg.lstrip("-")  # "--no-hook" is a switch: it takes no operand
    switch = _NEGATING_PREFIXES.intersection(_name_words(name)[:1])
    return (
        arg.startswith("-") and "=" not in arg and not switch and _is_code_named(name)
    )


def _shown_args(command: str, args: list[str]) -> list[str]:
    """``args`` as the load confirmation shows them.

    Much narrower than :func:`_secret_values`: the user is approving this
    command, so visibility wins ties. The value of a credential-named flag or
    pair, a PEM block, a connection-string secret field, and URL credentials
    are masked. A value found there is never replaced anywhere else, and the
    operand of a code flag is not treated as a value. Whether a value was
    substituted from the environment makes no difference: any argument may be
    what a launcher is asked to run.
    """
    container = Path(command).stem in _CONTAINER_RUNNERS
    shown = []
    previous = ""
    # after a shell's "-c" ("bash -c -x SCRIPT") it takes its options first, so
    # the operand is not always right behind the flag; "server -c cfg" is not a shell
    is_shell = Path(command).stem in {"sh", "bash", "zsh", "dash", "ksh"}
    in_code = False
    code_flags = _COMMAND_CODE_FLAGS.get(Path(command).stem, set())
    for arg in args:
        if _is_code_setting(arg):
            # never masked: it selects what code runs
            shown.append(sanitize_for_prompt(arg))
            previous = arg
            continue
        code_flag = previous in code_flags or (
            _CODE_FLAG_RE.fullmatch(previous) and not (container and previous == "-e")
        )
        in_code = in_code or bool(code_flag and is_shell and previous.endswith("c"))
        # only the script is code ("-o posix" takes an argument)
        script = in_code and not _is_option(arg) and not _is_credential_flag(previous)
        # "-o posix", "-xo posix": the option's name; "+x": an option
        script = script and not re.fullmatch(r"[-+][A-Za-z]*[oO]|--rcfile", previous)
        script = script and not re.fullmatch(r"\+[A-Za-z]+", arg)
        in_code = in_code and not script
        if code_flag or script or _is_code_named_flag(previous):
            value = arg
        elif (
            _is_key_slot_flag(previous)
            and not previous.startswith("-D")
            and _is_key_material(arg)
        ):
            value = "***"
        elif (
            _is_credential_flag(previous)
            # a "-D" property takes no next argument (it may be the class to run)
            and not previous.startswith("-D")
            # an option, not the "-----BEGIN" line of a key block
            and not (arg.startswith("--") and _is_option(arg))
        ):
            value = _mask_credential_value(arg)
        else:
            value = _mask_argument(arg, container)
        value = _URL_RE.sub(lambda m: _mask_url(m[0]), value)
        # a newline or escape sequence must not redraw the prompt
        shown.append(sanitize_for_prompt(value))
        previous = arg
    return shown


def describe_launch(config: Config, name: str, override: object = None) -> str | None:
    """What ``/mcp load name`` would start, if a config file defines ``name``.

    That is gptme's own config or another MCP client's. For the load
    confirmation: the user has to see the expanded command and arguments (a
    Cursor entry can point them into the workspace, and a project ``gptme.toml``
    comes with the repository) and which file they came from. ``override`` is the load command's config override.
    """
    server = next((s for s in config.mcp.servers if s.name == name), None)
    imported = None
    own = False
    if server is None or loaded_project_import(config, name) is not None:
        imported = find_imported_server(config, name)
        if imported is None:
            return None
        server, source = imported.config, imported.source
    elif loaded := loaded_import_source(server):
        source = loaded
        if session_changes(server)[1]:
            source += ", changed by an earlier load override"
    else:
        own = True
        source = next(iter(server_sources(config, name)), "gptme config")

    # wrongly typed fields are rejected by the load itself
    types = {"command": str, "url": str, "args": list, "env": dict, "headers": dict}
    changed: dict[str, Any] = {
        k: v
        for k, v in (override if isinstance(override, dict) else {}).items()
        if k in types and isinstance(v, types[k])
    }
    if "args" in changed:
        changed["args"] = _str_list(changed["args"])
    if "env" in changed:
        changed["env"] = _str_dict(changed["env"])
    server = replace(server, **changed)

    lines = [f"Source: {sanitize_for_prompt(source)}"]
    directory = imported.project_dir if imported is not None else None
    if directory is not None:
        lines.append(f"Working directory: {sanitize_for_prompt(str(directory))}")
    if changed:
        lines.append(f"Overridden by this load: {', '.join(sorted(changed))}")
    if server.is_http:
        if not own:
            url = url_origin(server.url)
        else:
            # an override is shown as it is anyway
            url = server.url if "url" in changed else redact_url(server.url)
        lines.append(f"URL: {sanitize_for_prompt(url)}")
    else:
        # the executable is never masked: it is what the user approves
        argv = [sanitize_for_prompt(server.command)]
        argv += _shown_args(server.command, server.args)
        lines.append(f"Command: {shlex.join(argv)}")
    if server.env:
        # values can change what runs (PYTHONPATH, NODE_OPTIONS): show those
        # that do, may be code, are a path in the workspace or that this load
        # sets, except for the secret shapes above in keys that cannot hold code
        workspace = _session_workspace(config).absolute()
        root = str(workspace) if workspace.parent != workspace else None
        entries = []
        for key, value in server.env.items():
            secret_shapes = not (
                is_code_env(key)
                or is_package_source_env(key)
                or _names_non_secret(key, value)
            )
            credential = secret_shapes and bool(_CREDENTIAL_NAME_RE.search(key))
            # a key is hidden only under a credential name, as in args (#6433)
            code_named = _is_code_named(key, value)
            runs = is_code_env(key) or is_package_source_env(key) or code_named
            key_slot = not runs and _is_key_slot_name(key)
            if (secret_shapes and key_slot and _is_pem_blocks(value)) or (
                key_slot and _is_key_material(value)
            ):
                entries.append(f"{sanitize_for_prompt(key)} (value hidden)")
                continue
            # only keys that hold one: "MCP_INIT" or "SERVER_ARGS" may hold code
            connection = credential or (
                secret_shapes and not _CONNECTION_KEY_WORDS.isdisjoint(_name_words(key))
            )
            masked = _mask_connection_secrets(value) if connection else value
            if is_code_env(key):
                # shown whatever the name or origin suggests
                text = value
            elif is_package_source_env(key):
                # where the code is downloaded from: only URL credentials are
                text = _URL_RE.sub(lambda m: _mask_url(m[0]), value)
            else:
                # a workspace path may be code even under a credential-like name
                workspace_value = root is not None and (
                    value == root or value.startswith((f"{root}/", root + os.sep))
                )
                plugin_path = key in {
                    "CLAUDE_PLUGIN_ROOT",
                    "CLAUDE_PLUGIN_DATA",
                    "CLAUDE_PROJECT_DIR",
                }
                code = _may_be_code(value)
                visible = (
                    code
                    or code_named
                    or "env" in changed
                    or workspace_value
                    or plugin_path
                )
                if _CREDENTIAL_NAME_RE.search(key) and not workspace_value:
                    # "TOKEN_COMMAND" names what the server runs or reads
                    visible = code or _names_non_secret(key, value)
                if not visible:
                    entries.append(f"{sanitize_for_prompt(key)} (value hidden)")
                    continue
                text = _URL_RE.sub(lambda m: _mask_url(m[0]), masked)
            entries.append(
                f"{sanitize_for_prompt(key)}={shlex.quote(sanitize_for_prompt(text))}"
            )
        lines.append(f"Environment: {', '.join(entries)}")
    return "\n".join(lines)


def enabled_copy(server: MCPServerConfig) -> MCPServerConfig:
    """A fresh, enabled copy that can be added to a config layer for connecting.

    Also registers the server for :func:`scrub_error`.
    """
    copy = replace(
        server,
        enabled=True,
        args=list(server.args),
        env=dict(server.env),
        headers=dict(server.headers),
    )
    # both: a load override edits the copy, and a failed load restores it
    known = _scrub_registry.setdefault(server.name, [])
    known.extend(s for s in (server, copy) if s not in known)
    return copy
