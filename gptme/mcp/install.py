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
import math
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

from ..util.file_write import (
    _NO_REPLACE_ERRNOS,
    _rewrite_in_place,
    write_private_text,
    write_text_preserving_original,
)
from .imports import (
    _GPTME_SERVER_RE,
    _claude_code_config_path,
    _claude_code_project_root,
    _claude_desktop_config_path,
    _codex_config_path,
    _cursor_config_path,
    _executable_name,
    _str_list,
    _tilde,
)

if TYPE_CHECKING:
    from collections.abc import Callable

SERVER_NAME = "gptme"
_EXECUTABLE = "gptme-mcp-server"
_WINDOWS = os.name == "nt"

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


def _which(cmd: str, path: str | None = None) -> str | None:
    """``shutil.which`` without implicit cwd or relative PATH lookup on Windows.

    On Windows ``shutil.which`` searches the current directory first, so a
    ``gptme-mcp-server.exe`` or ``claude.exe`` planted in a repository would be
    recorded in a client's config and later run by it. Explicit absolute search
    entries are still honoured, even when they name the working directory.
    """
    found = shutil.which(cmd, path=path)
    if not (found and _WINDOWS):
        return found
    cwd = os.path.normcase(os.path.abspath(os.getcwd()))
    if (
        os.path.isabs(found)
        and os.path.normcase(os.path.dirname(os.path.abspath(found))) != cwd
    ):
        return found
    # The hit came from the cwd or a relative entry (possibly a subdirectory).
    # `shutil.which` cannot skip the cwd, so search the entries ourselves.
    # Relative entries (".", "bin") resolve against the cwd, so they are skipped;
    # an absolute entry is kept even when it is the working directory, e.g. a
    # user running from `.venv\Scripts`.
    extensions = [
        ext for ext in os.environ.get("PATHEXT", ".EXE;.CMD;.BAT").split(";") if ext
    ]
    names = (
        [cmd]
        if any(cmd.lower().endswith(ext.lower()) for ext in extensions)
        else [cmd + ext for ext in extensions]
    )
    search = path if path is not None else os.environ.get("PATH", "")
    for entry in search.split(os.pathsep):
        if not os.path.isabs(entry):
            continue
        for name in names:
            candidate = os.path.join(entry, name)
            if os.path.isfile(candidate) and os.access(candidate, os.F_OK | os.X_OK):
                return candidate
    return None


def server_command() -> list[str]:
    """Command that starts gptme's MCP server, by absolute path.

    GUI clients don't inherit the shell's PATH, so a bare name would not start.
    """
    installed = _which(_EXECUTABLE, path=str(Path(sys.executable).parent))
    on_path = _which(_EXECUTABLE)
    ephemeral = not _EPHEMERAL_DIRS.isdisjoint(Path(sys.prefix).parts)
    if installed and not ephemeral:
        # Same file through PATH (a pipx, uv or Homebrew link): that path stays
        # valid when the environment behind it is replaced by an upgrade.
        if on_path and os.path.realpath(on_path) == os.path.realpath(installed):
            installed = on_path
        return [os.path.abspath(installed)]
    if on_path and _EPHEMERAL_DIRS.isdisjoint(Path(os.path.realpath(on_path)).parts):
        return [os.path.abspath(on_path)]
    uvx = _which("uvx")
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


# Launchers, as the words that come before their own options.
_LAUNCHERS = (["uvx"], ["uv", "tool", "run"], ["uv", "run"], ["pipx", "run"])
_LAUNCHER_VALUE_OPTIONS = {"--from", "--spec", "--with", "--python", "-p"}
_UV_FLAG_OPTIONS = {"--refresh", "--isolated", "--offline", "-q", "--quiet"}


def _launched(argv: list[str]) -> list[str]:
    """``argv`` without a uvx/uv/pipx launcher in front of the program it runs.

    Empty for a launcher option this doesn't know, whose value could be mistaken
    for the program.
    """
    for launcher in _LAUNCHERS:
        if argv[: len(launcher)] != launcher:
            continue
        rest = argv[len(launcher) :]
        while rest and rest[0].startswith("-"):
            if launcher[0] in {"uv", "uvx"} and rest[0] in _UV_FLAG_OPTIONS:
                rest = rest[1:]
                continue
            option, sep, _ = rest[0].partition("=")
            if option not in _LAUNCHER_VALUE_OPTIONS:
                return []
            rest = rest[1:] if sep else rest[2:]
        return [_executable_name(rest[0]), *rest[1:]] if rest else []
    return argv


def _runs_gptme(entry: Any) -> bool:
    """Whether the program ``entry`` starts is gptme's MCP server.

    Stricter than the check that keeps gptme from importing its own server: that
    one may look at any argument, this one decides what gets overwritten.
    """
    if not isinstance(entry, dict):
        return False
    name = _executable_name(str(entry.get("command") or ""))
    argv = _launched([name, *_str_list(entry.get("args"))])
    if not argv:
        return False
    if argv[0] == "gptme-util":
        return argv[1:3] == ["mcp", "serve"]
    return bool(_GPTME_SERVER_RE.fullmatch(argv[0]))


def _require_own(entry: Any, where: str) -> None:
    """Refuse to touch an entry that is not gptme's server."""
    if _runs_gptme(entry):
        return
    raise InstallError(
        f"{where} already has a server named {SERVER_NAME!r} that is not gptme's. "
        "Rename or remove it first."
    )


def _update_entry(
    existing: dict[str, Any], entry: dict[str, Any], keep_selection: bool
) -> dict[str, Any]:
    # We own the executable, not hand-added server or launcher options.
    # Only the plain package selector is safe to replace with a direct command.
    name = _executable_name(str(existing.get("command") or ""))
    raw = [name, *_str_list(existing.get("args"))]
    argv = _launched(raw)
    prefix = raw[: len(raw) - len(argv)]
    plain_launchers = [
        [*launcher, *options]
        for launcher in _LAUNCHERS
        for options in (
            [],
            ["--from", "gptme"],
            ["--from=gptme"],
            ["--spec", "gptme"],
            ["--spec=gptme"],
        )
    ]
    if (prefix and prefix not in plain_launchers) or argv[0] not in {
        "gptme-util",
        "gptme-mcp-server",
    }:
        raise InstallError(
            "The gptme entry has custom arguments in its launcher. Update it in "
            "the client's configuration; left it unchanged."
        )
    selection = argv[3:] if argv[:3] == ["gptme-util", "mcp", "serve"] else argv[1:]
    args = selection
    while args:
        option, sep, _ = args[0].partition("=")
        if option not in {"--profile", "--tools"} or (not sep and len(args) < 2):
            raise InstallError(
                "The gptme entry has custom arguments. Update it in the client's "
                "configuration; left it unchanged."
            )
        args = args[1:] if sep else args[2:]
    if keep_selection:
        desired_args = _str_list(entry.get("args"))
        desired_name = _executable_name(entry["command"])
        desired_argv = _launched([desired_name, *desired_args])
        launcher_args = desired_args[: len(desired_args) - len(desired_argv) + 1]
        return {**entry, "args": [*launcher_args, *selection]}
    return entry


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


def _write_text(path: Path, text: str, original: str) -> None:
    """Write ``text``, unless the file is no longer the ``original`` it came from."""
    if _read_text(path) != original:
        raise InstallError(f"{_tilde(path)} was changed meanwhile. Try again.")
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        # write_private_text replaces the file, which would silently leave other
        # names for the same inode (a hard link) holding the old config.
        if path.exists() and path.resolve().stat().st_nlink > 1:
            raise InstallError(
                f"{_tilde(path)} is hard-linked; replacing it would split the "
                "link. Make it a regular file or a symlink, then try again."
            )
        if path.exists():
            # Keep explicit ACLs/security descriptors on Windows and macOS;
            # refuse metadata we cannot retain on other platforms. New configs
            # still use the private writer's 0600 creation policy.
            try:
                write_text_preserving_original(
                    path, text, newline="", keep_history=False
                )
            except OSError as e:
                if e.errno not in _NO_REPLACE_ERRNOS:
                    raise
                # The file cannot be replaced (a single-file bind mount, or a
                # directory we may not write), but it may still be writable.
                # Keep its inode and access rules rather than creating a new
                # file; an unwritable file still fails when opened.
                target = path.resolve()
                _rewrite_in_place(target, target.stat(), text.encode("utf-8"))
        else:
            write_private_text(path, text)
    except (OSError, ValueError) as e:
        raise InstallError(f"Could not write {_tilde(path)}: {e}") from e


def _parse_json(text: str, path: Path) -> dict[str, Any]:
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


def _install_json(path: Path, entry: dict[str, Any], keep_selection: bool) -> str:
    text = _read_text(path)
    data = _parse_json(text, path)
    servers = _table(data, "mcpServers", path)
    existing = servers.get(SERVER_NAME)
    if existing is not None:
        _require_own(existing, _tilde(path))
        entry = _update_entry(existing, entry, keep_selection)
        if _is_current(existing, entry):
            return f"Already registered in {_tilde(path)}"
        entry = {**existing, **entry}
    data["mcpServers"] = {**servers, SERVER_NAME: entry}
    _write_text(path, json.dumps(data, indent=2, ensure_ascii=False) + "\n", text)
    return f"{'Updated' if existing is not None else 'Registered'} in {_tilde(path)}"


def _uninstall_json(path: Path) -> str:
    text = _read_text(path)
    data = _parse_json(text, path)
    servers = _table(data, "mcpServers", path)
    if SERVER_NAME not in servers:
        return f"Not registered in {_tilde(path)}"
    _require_own(servers[SERVER_NAME], _tilde(path))
    del servers[SERVER_NAME]
    _write_text(path, json.dumps(data, indent=2, ensure_ascii=False) + "\n", text)
    return f"Removed from {_tilde(path)}"


# --- Codex --------------------------------------------------------------------


def _edit_codex(
    path: Path, text: str, change: Callable[[Any], dict[str, Any] | None]
) -> None:
    """Apply ``change`` to ``[mcp_servers]``, keeping comments and formatting.

    ``change`` edits the table in place and returns the ``gptme`` entry the file
    must then hold. The result is parsed again and compared before it is written,
    so a formatting-preserving edit that went wrong can't reach the user's file.
    """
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
        table = doc["mcp_servers"]
        keep_empty = isinstance(table, tomlkit.items.InlineTable) or (
            isinstance(table, tomlkit.items.Table) and not table.is_super_table()
        )
        entry = change(table)
        servers.pop(SERVER_NAME, None)
        if entry is not None:
            servers[SERVER_NAME] = entry
        elif not servers and not keep_empty:
            del doc["mcp_servers"]
        new_text = tomlkit.dumps(doc)
        after = tomllib.loads(new_text)
    except (tomlkit.exceptions.TOMLKitError, ValueError, TypeError, KeyError) as e:
        # tomlkit can't edit every valid layout; TOMLDecodeError is a ValueError
        raise InstallError(by_hand) from e
    expected = {k: v for k, v in before.items() if k != "mcp_servers"}
    if servers or keep_empty:
        expected["mcp_servers"] = servers
    if not _toml_equiv(after, expected):
        raise InstallError(by_hand)
    _write_text(path, new_text, text)


def _toml_equiv(left: Any, right: Any) -> bool:
    """Like ``==`` for parsed TOML, except corresponding NaN values match.

    ``tomllib`` turns ``nan``, ``+nan`` and ``-nan`` into IEEE NaN, which is not
    equal to itself. The installer still has to reject a real unrelated change.
    """
    if isinstance(left, float) and isinstance(right, float):
        return (math.isnan(left) and math.isnan(right)) or left == right
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(
            _toml_equiv(left[key], right[key]) for key in left
        )
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(map(_toml_equiv, left, right))
    return left == right


def _codex_servers(text: str, path: Path) -> dict[str, Any]:
    try:
        data = tomllib.loads(text)
    except tomllib.TOMLDecodeError as e:
        raise InstallError(f"{_tilde(path)} is not valid TOML: {e}") from e
    return _table(data, "mcp_servers", path)


def _install_codex(path: Path, entry: dict[str, Any], keep_selection: bool) -> str:
    text = _read_text(path)
    existing = _codex_servers(text, path).get(SERVER_NAME)
    if existing is not None:
        _require_own(existing, _tilde(path))
        entry = _update_entry(existing, entry, keep_selection)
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

    _edit_codex(path, text, change)
    return f"{'Updated' if existing is not None else 'Registered'} in {_tilde(path)}"


def _uninstall_codex(path: Path) -> str:
    text = _read_text(path)
    servers = _codex_servers(text, path)
    if SERVER_NAME not in servers:
        return f"Not registered in {_tilde(path)}"
    _require_own(servers[SERVER_NAME], _tilde(path))

    def change(table: Any) -> None:
        del table[SERVER_NAME]

    _edit_codex(path, text, change)
    return f"Removed from {_tilde(path)}"


# --- Claude Code --------------------------------------------------------------


def _claude(*args: str) -> None:
    claude = _which("claude")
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


def _claude_code_project() -> Path:
    """Directory Claude Code stores the current project's local scope under."""
    return _claude_code_project_root(Path.cwd())


def _claude_code_entry(scope: str) -> Any | None:
    """The ``gptme`` entry in ``scope``, read without starting any server."""
    path = _claude_code_config_path(dict(os.environ))
    data = _parse_json(_read_text(path), path)
    if scope == "local":
        projects = _table(data, "projects", path)
        data = _table(projects, str(_claude_code_project()), path)
    return _table(data, "mcpServers", path).get(SERVER_NAME)


def _install_claude_code(
    entry: dict[str, Any], scope: str, keep_selection: bool
) -> str:
    where = f"Claude Code ({scope} scope)"
    entry = {"type": "stdio", **entry}

    def add(value: dict[str, Any]) -> None:
        _claude("add-json", "-s", scope, SERVER_NAME, json.dumps(value))

    existing = _claude_code_entry(scope)
    if existing is None:
        add(entry)
        return f"Registered in {where}"
    _require_own(existing, where)
    entry = _update_entry(existing, entry, keep_selection)
    if _is_current({"type": "stdio", **existing}, entry):
        return f"Already registered in {where}"
    if existing.get("env"):
        # The entry would go through the command line, which other local users
        # can read, and these values can be credentials.
        raise InstallError(
            f"The entry in {where} sets environment variables. Update it there, "
            "or run `gptme-util mcp uninstall --client claude-code` first."
        )
    # Detect intervening edits before remove. Claude has no compare-and-remove
    # command, so the final check-to-command race cannot be eliminated here.
    if _claude_code_entry(scope) != existing:
        raise InstallError(f"The entry in {where} was changed meanwhile. Try again.")
    # add-json refuses a name that exists, so updating means replacing it.
    try:
        _claude("remove", "-s", scope, SERVER_NAME)
    except InstallError:
        # Removal can have saved successfully before the command failed. Only
        # continue if absent; otherwise preserve the entry and report the error.
        if _claude_code_entry(scope) is not None:
            raise
    try:
        add({**existing, **entry})
    except InstallError as e:
        # A failed command (notably a timeout) may already have saved the entry.
        # Never try to restore over an entry that is actually present.
        current = _claude_code_entry(scope)
        if current == {**existing, **entry}:
            return f"Updated in {where} (confirmed after command error)"
        if current is not None:
            raise InstallError(
                f"{e}. An entry is still present in {where}; "
                "left it unchanged. Inspect it before retrying."
            ) from e
        try:
            add(existing)
        except InstallError:
            if _claude_code_entry(scope) == existing:
                raise InstallError(
                    f"{e}. The previous entry was restored "
                    "(confirmed after command error)."
                ) from e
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


def _validate_scope(client: str, scope: str) -> None:
    if scope == "local" and client != "claude-code":
        raise InstallError("local scope is only supported for Claude Code")


def install(client: str, tools: str | None = None, scope: str = "user") -> str:
    """Register gptme's MCP server in ``client``; returns what was done.

    Running it again updates the executable, keeping the tool/profile selection
    unless ``tools`` is explicit, or does nothing if it is current.
    ``scope`` applies to Claude Code only.
    """
    _validate_scope(client, scope)
    entry = _desired_entry(client, tools)
    if client == "claude-code":
        return _install_claude_code(entry, scope, tools is None)
    if client == "codex":
        return _install_codex(
            _codex_config_path(dict(os.environ)), entry, tools is None
        )
    return _install_json(_json_path(client), entry, tools is None)


def uninstall(client: str, scope: str = "user") -> str:
    """Remove the entry :func:`install` added; returns what was done."""
    _validate_scope(client, scope)
    if client == "claude-code":
        return _uninstall_claude_code(scope)
    if client == "codex":
        return _uninstall_codex(_codex_config_path(dict(os.environ)))
    return _uninstall_json(_json_path(client))
