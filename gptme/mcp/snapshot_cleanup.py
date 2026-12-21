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
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

import tomlkit

from ..config.models import (
    MCPConfig,
    MCPServerConfig,
    mcp_dict_has_secret_values,
    mcp_row_secret_keys,
    mcp_server_destination,
    mcp_servers_by_name,
    strip_inherited_mcp_secrets_dict,
)
from ..config.user import _group_grants_more_than_other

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


def find_conversation_configs(roots: Iterable[Path]) -> list[Path]:
    """``config.toml`` files of conversations under each root.

    A root is either a conversation directory (holds ``config.toml``) or a
    directory of them. Nothing is searched deeper than one level. Symlinked
    ``config.toml`` files *and* symlinked child directories are skipped, so a
    link cannot redirect a write outside the selected roots. A root the caller
    names is resolved as given (it may itself be a link).
    """
    found: list[Path] = []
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
            children = sorted(
                p for p in root.iterdir() if p.is_dir() and not p.is_symlink()
            )
        except OSError as error:
            logger.warning("Cannot list %s: %s", root, error)
            continue
        for child in children:
            candidate = child / "config.toml"
            if candidate.is_symlink() or candidate.is_file():
                add(candidate)
    return found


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


def plan_file(
    path: Path,
    user_mcp: MCPConfig | None,
    project_loader: Callable[[Path], MCPConfig | None],
) -> FileReport:
    """Compute what cleaning ``path`` would do, without writing anything.

    ``project_loader(workspace) -> MCPConfig | None`` supplies the project MCP
    layer and may raise ``OSError``/``ValueError``.
    """
    if path.is_symlink():
        return FileReport(path, SKIPPED, reason="config.toml is a symlink")
    try:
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

    workspace, reason = _project_workspace(raw, path.parent)
    if reason:
        # Without the project layer we cannot tell which rows are inherited
        # copies, so this file is unchecked rather than clean.
        return FileReport(path, UNVERIFIED, reason=reason)
    project_mcp = None
    if workspace is not None:
        try:
            project_mcp = project_loader(workspace)
        except (OSError, ValueError) as error:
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
    path = report.path
    try:
        if path.is_symlink() or path.read_bytes() != report._original:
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
            if path.read_bytes() != report._original:
                report.status = CHANGED
                report.reason = "file changed since it was read; not written"
                return report
            os.replace(tmp_name, path)
        finally:
            if os.path.exists(tmp_name):
                os.unlink(tmp_name)
    except OSError as error:
        report.status = FAILED
        report.reason = f"write failed: {type(error).__name__}"
        return report
    report.status = APPLIED
    return report
