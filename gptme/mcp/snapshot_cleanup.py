"""Opt-in cleanup of inherited MCP secrets in saved conversation configs.

Since gptme/gptme#5488 a conversation's ``config.toml`` no longer gets a copy of
the global MCP secrets, and saving a conversation strips matching old copies.
Conversations nobody opens again keep whatever was snapshotted before. This
module finds and, on request, removes those leftovers from conversation-log
roots the caller names.

Scope, deliberately narrow:

- Only ``config.toml`` files directly under the given roots are read or written.
  User and project config are only read, never written, and no MCP server is
  started.
- A row is changed only when it matches a *current* global server by name and
  destination, exactly the rule ``ChatConfig.save()`` applies
  (:func:`gptme.config.models.strip_inherited_mcp_secrets_dict`). Anything else
  that holds a secret (conversation-only servers, servers whose global
  definition changed or vanished) is reported and left alone, because a stored
  secret cannot be proven to be an inherited copy.
- Secret values are never returned or printed, only server and key names.
- Writes are compare-and-replace: the file is re-read right before the atomic
  replace and skipped if it changed since planning.
"""

from __future__ import annotations

import logging
import os
import stat
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

import tomlkit

from ..config.chat import chat_config_lock
from ..config.models import (
    MCPConfig,
    MCPServerConfig,
    mcp_dict_has_secret_values,
    mcp_row_secret_keys,
    mcp_server_destination,
    mcp_servers_by_name,
    strip_inherited_mcp_secrets_dict,
)
from ..config.user import (
    _group_grants_more_than_other,
    get_user_config_paths,
    get_user_config_runtime_path,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable

logger = logging.getLogger(__name__)

# Actions on a row.
REMOVE = "remove"  # row only repeats the global server: delete it
STRIP = "strip"  # keep the row, drop its secret keys
# Rows that hold a secret but are not provably inherited: reported, kept.
KEPT_NO_GLOBAL = "kept-no-global"
KEPT_DESTINATION_CHANGED = "kept-destination-changed"

# File statuses.
CLEAN = "clean"
PLANNED = "planned"
KEPT = "kept"  # holds secrets, but none that this cleanup may remove
APPLIED = "applied"
SKIPPED = "skipped"  # deliberately not read (symlink): nothing claimed
UNVERIFIED = "unverified"  # could not be read or checked: secrets may remain
FAILED = "failed"  # a planned write could not be made: secrets remain
CHANGED = "changed-concurrently"

# Older gptme wrote conversation configs without naming an encoding and some
# Windows editors add a UTF-8 BOM, which tomlkit rejects. A BOM is lossless to
# strip, so do that before decoding; other encodings stay unverified.
_BOM = "\ufeff"
_BOM_BYTES = _BOM.encode("utf-8")


@dataclass
class RowFinding:
    """What happens to one ``[[mcp.servers]]`` row. Holds key names only."""

    server: str
    action: str
    keys: list[str]

    @property
    def writes(self) -> bool:
        return self.action in (REMOVE, STRIP)


@dataclass
class FileReport:
    path: Path
    status: str
    findings: list[RowFinding] = field(default_factory=list)
    reason: str = ""
    # Private to apply: the bytes the plan was computed from and the new text.
    _original: bytes = b""
    _new_text: str = ""


def find_conversation_configs(
    roots: Iterable[Path],
) -> tuple[list[Path], list[Path], list[tuple[Path, str]]]:
    """``config.toml`` files of conversations under each root.

    Returns ``(configs, linked, unlistable)``. ``linked`` are the symlinked
    child directories that were not followed, so the caller can name them.
    ``unlistable`` are roots that could not be listed, with the reason: their
    snapshots were never checked, so the caller must not read them as clean.

    A root is either a conversation directory (holds ``config.toml``) or a
    directory of them. Nothing is searched deeper than one level. Symlinked
    ``config.toml`` files *and* symlinked child directories are skipped, so a
    link cannot redirect a write outside the selected roots. A root the caller
    names is resolved as given (it may itself be a link).
    """
    found: list[Path] = []
    linked: list[Path] = []
    unlistable: list[tuple[Path, str]] = []
    seen: set[Path] = set()

    def add(candidate: Path) -> None:
        if candidate in seen:
            return
        seen.add(candidate)
        found.append(candidate)

    for root in roots:
        root = Path(root)
        direct = root / "config.toml"
        if direct.is_symlink() or direct.is_file():
            add(direct)
            continue
        try:
            # `is_dir()` follows links, so a child that is a symlink to another
            # directory would let a regular config.toml there pass the
            # file-only symlink check and be rewritten outside the root.
            children = sorted(p for p in root.iterdir() if p.is_dir())
        except OSError as error:
            logger.warning("Cannot list %s: %s", root, error)
            unlistable.append((root, f"cannot list directory: {type(error).__name__}"))
            continue
        for child in children:
            if child.is_symlink():
                linked.append(child)
                continue
            candidate = child / "config.toml"
            try:
                # Not `is_file()`: from Python 3.13 it reads every OSError as
                # "absent", which would drop an unlistable conversation
                # directory without a word.
                os.lstat(candidate)
            except (FileNotFoundError, NotADirectoryError):
                continue
            except OSError:
                pass  # unreadable directory: plan_file reports it
            add(candidate)
    return found, linked, unlistable


def ensure_project_config_readable(workspace: Path) -> None:
    """Raise ``OSError`` if a project config file exists but cannot be read.

    ``get_project_config`` treats an unreadable ``gptme.toml`` as absent. For a
    chat it only loses a setting; here the missing layer could hide a project
    server that overrides a user one, and the row would be removed as an
    inherited copy. A file that is absent is fine.
    """
    for directory in (workspace, workspace / ".github"):
        for name in ("gptme.toml", "gptme.local.toml"):
            path = directory / name
            try:
                st = os.stat(path)
            except (FileNotFoundError, NotADirectoryError):
                if path.is_symlink():  # a broken link is an existing config
                    raise
                continue
            if not stat.S_ISREG(st.st_mode):
                raise OSError(f"not a regular file: {path}")
            path.read_bytes()
            # Any other OSError (permissions, a directory, I/O) propagates.


def _is_user_config(path: Path) -> bool:
    """Whether ``path`` is a file of the live user config, also through a link.

    Every global server matches itself, so cleaning that file would delete the
    servers and the only copy of their credentials.
    """
    for own in (*get_user_config_paths(), get_user_config_runtime_path()):
        try:
            if path.samefile(own):
                return True
        except OSError:
            continue  # that layer does not exist
    return False


def _project_workspace(
    raw: dict[str, Any], conversation_dir: Path
) -> tuple[Path | None, str]:
    """Workspace whose ``gptme.toml`` conversation loading would also consult.

    Mirrors ``ChatConfig.from_dict``: an explicit absolute ``chat.workspace`` is
    used as-is, ``@log`` resolves to ``<conversation_dir>/workspace``, and a
    conversation without a ``workspace`` uses ``<conversation_dir>/workspace``
    when it exists, else the conversation directory itself. Returning ``None``
    for these would ignore a project layer that overrides a user server and make
    the cleanup strip a row the project still supplies.

    Returns ``(path, "")`` or ``(None, reason)`` when a named workspace cannot
    be resolved safely.
    """
    chat = raw.get("chat")
    value = chat.get("workspace") if isinstance(chat, dict) else None
    if value is None:
        nested = conversation_dir / "workspace"
        return (nested if nested.exists() else conversation_dir), ""
    if not isinstance(value, str):
        return None, "chat.workspace is not a string"
    if value == "@log":
        return (conversation_dir / "workspace"), ""
    path = Path(value).expanduser()
    if not path.is_absolute():
        return None, "chat.workspace is relative; cannot resolve its project config"
    return path.resolve(), ""


def _classify_kept(
    mcp_dict: dict, global_by_name: dict[str, MCPServerConfig]
) -> list[RowFinding]:
    """Rows that hold a secret and that the strip rule does not touch."""
    findings: list[RowFinding] = []
    for srv in mcp_dict.get("servers") or []:
        if not isinstance(srv, dict):
            continue
        keys = mcp_row_secret_keys(srv)
        if not keys:
            continue
        name = srv.get("name")
        source = global_by_name.get(name) if isinstance(name, str) else None
        if source is None:
            action = KEPT_NO_GLOBAL
        elif mcp_server_destination(srv) != mcp_server_destination(source):
            action = KEPT_DESTINATION_CHANGED
        else:
            continue  # matches the global server: the strip rule handles it
        findings.append(RowFinding(str(name), action, keys))
    return findings


def _edit_document(doc: tomlkit.TOMLDocument, plan: list[tuple[int, str, list[str]]]):
    """Apply removals and key drops to the TOML document in place.

    Edits only the touched rows, so comments and layout elsewhere survive.
    """
    mcp = doc["mcp"]
    servers = mcp["servers"]
    for index, action, keys in sorted(plan, reverse=True):
        if action == REMOVE:
            del servers[index]
            continue
        row = servers[index]
        for dotted in keys:
            field_name, _, key = dotted.partition(".")
            del row[field_name][key]
    if not len(servers):
        del mcp["servers"]
        if not mcp:
            # Without an explicit [mcp] header the empty table would vanish.
            doc["mcp"] = tomlkit.table()


def plan_file(
    path: Path,
    user_mcp: MCPConfig | None,
    project_loader: Callable[[Path], MCPConfig | None],
) -> FileReport:
    """Compute what cleaning ``path`` would do, without writing anything.

    ``project_loader(workspace) -> MCPConfig | None`` supplies the project MCP
    layer and may raise ``OSError``/``ValueError``.
    """
    try:
        st = os.lstat(path)
        if stat.S_ISLNK(st.st_mode):
            return FileReport(path, SKIPPED, reason="config.toml is a symlink")
        if not stat.S_ISREG(st.st_mode):
            return FileReport(
                path, UNVERIFIED, reason="config.toml is not a regular file"
            )
        if _is_user_config(path):
            return FileReport(
                path, UNVERIFIED, reason="this is your user config, not a conversation"
            )
        original = path.read_bytes()
        has_bom = original.startswith(_BOM_BYTES)
        text = original[len(_BOM_BYTES) :] if has_bom else original
        doc = tomlkit.loads(text.decode("utf-8"))
    except (OSError, UnicodeDecodeError, tomlkit.exceptions.TOMLKitError) as error:
        # The file may still hold credentials: the caller must not read the
        # skipped line as a clean result.
        return FileReport(
            path, UNVERIFIED, reason=f"unreadable: {type(error).__name__}"
        )
    raw = doc.unwrap()
    mcp_dict = raw.get("mcp")
    if not isinstance(mcp_dict, dict) or not mcp_dict_has_secret_values(mcp_dict):
        return FileReport(path, CLEAN)

    try:
        workspace, reason = _project_workspace(raw, path.parent)
    except (OSError, RuntimeError, ValueError) as error:
        # An unknown ``~user``, a symlink loop or a NUL byte.
        workspace, reason = None, f"bad chat.workspace: {type(error).__name__}"
    if reason:
        # Without the project layer we cannot tell which rows are inherited
        # copies, so this file is unchecked rather than clean.
        return FileReport(path, UNVERIFIED, reason=reason)
    project_mcp = None
    if workspace is not None:
        try:
            project_mcp = project_loader(workspace)
        except (OSError, RuntimeError, ValueError) as error:
            return FileReport(
                path,
                UNVERIFIED,
                reason=f"could not load project config: {type(error).__name__}",
            )
    global_by_name = mcp_servers_by_name(project_mcp, user_mcp)

    changes: list[tuple[int, str, list[str]]] = []
    new_mcp = strip_inherited_mcp_secrets_dict(
        mcp_dict,
        global_by_name,
        on_change=lambda i, action, keys: changes.append((i, action, keys)),
    )
    servers = mcp_dict.get("servers") or []
    findings = [
        RowFinding(str(servers[i].get("name")), action, keys)
        for i, action, keys in sorted(changes)
    ] + _classify_kept(mcp_dict, global_by_name)
    if not changes:
        return FileReport(path, KEPT if findings else CLEAN, findings)

    try:
        _edit_document(doc, changes)
        new_text = tomlkit.dumps(doc)
        expected = dict(raw)
        expected["mcp"] = new_mcp
        if "servers" in expected["mcp"] and not expected["mcp"]["servers"]:
            expected["mcp"] = {
                k: v for k, v in expected["mcp"].items() if k != "servers"
            }
        if tomlkit.loads(new_text).unwrap() != expected:
            raise ValueError("edited document differs from the intended result")
    except (
        KeyError,
        IndexError,
        TypeError,
        ValueError,
        tomlkit.exceptions.TOMLKitError,
    ):
        return FileReport(
            path,
            FAILED,
            findings,
            reason="could not edit this file's TOML layout safely",
        )
    if has_bom:
        # Keep the file's own byte order mark; only the touched rows change.
        new_text = _BOM + new_text
    return FileReport(path, PLANNED, findings, _original=original, _new_text=new_text)


def apply_file(report: FileReport) -> FileReport:
    """Write a planned change if the file is byte-identical to what was planned."""
    if report.status != PLANNED or not any(f.writes for f in report.findings):
        return report
    try:
        # The lock the server and auto-naming hold while they rewrite this file.
        with chat_config_lock(report.path.parent):
            return _replace_file(report)
    except OSError as error:
        report.status = FAILED
        report.reason = f"write failed: {type(error).__name__}"
        return report


def _replace_file(report: FileReport) -> FileReport:
    """Compare-and-replace; the caller holds the lock and handles ``OSError``."""
    path = report.path
    if (
        not stat.S_ISREG(os.lstat(path).st_mode)
        or path.read_bytes() != report._original
    ):
        report.status = CHANGED
        report.reason = "file changed since it was read; not written"
        return report
    destination_stat = path.stat()
    fd, tmp_name = tempfile.mkstemp(
        dir=path.parent, prefix=".config.toml.", suffix=".tmp"
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as handle:
            handle.write(report._new_text)
            handle.flush()
            mode = destination_stat.st_mode & 0o7777
            # A replacement gets the directory/process group, not the
            # destination's. Restore the group before granting group access,
            # or a retained 0640 mode could expose secrets to another group.
            # Only when the group has access 'other' lacks; the move is
            # pointless (and may fail) otherwise.
            if (
                _group_grants_more_than_other(mode)
                and hasattr(os, "fchown")
                and os.fstat(handle.fileno()).st_gid != destination_stat.st_gid
            ):
                os.fchown(handle.fileno(), -1, destination_stat.st_gid)
            os.fsync(handle.fileno())
        os.chmod(tmp_name, mode)
        # Narrow the race again right before the swap.
        if (
            not stat.S_ISREG(os.lstat(path).st_mode)
            or path.read_bytes() != report._original
        ):
            report.status = CHANGED
            report.reason = "file changed since it was read; not written"
            return report
        os.replace(tmp_name, path)
    finally:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
    report.status = APPLIED
    return report
