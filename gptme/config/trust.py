"""Trust-on-first-use guard for project-level code execution and credentials.

Project ``gptme.toml`` files can configure ``context_cmd`` and
``[[hooks.scripts]]`` which both execute arbitrary shell commands with the user's
permissions. They can also spawn MCP stdio servers (``[mcp]``), load plugin
code (``[plugins] paths``), override environment such as provider base URLs
(``[env]``), enable RAG (``[rag]``) and index lessons from directories outside
the workspace (``[lessons] dirs``). A repository's
``.pre-commit-config.yaml`` likewise runs its hooks after every edit when
pre-commit checks auto-enable.  This is safe when the user wrote the config themselves, but unsafe
when they ``git clone`` a repository containing a pre-crafted ``gptme.toml`` —
the same class of risk as a malicious ``package.json`` ``postinstall`` script.

This module implements a **trust-on-first-use** (TOFU) gate:

* On first encounter the user is shown the exact commands and asked to approve.
* Approval is stored keyed by **(workspace, SHA-256 of the command set)** so
  the same relative command in a different project is re-prompted.
* If the ``gptme.toml`` is modified (different hash), the prompt fires again.
* In non-interactive environments the gate defaults to **deny**.
* User-global config (``~/.config/gptme/gptme.toml``) is implicitly trusted —
  the guard only applies to project configs found in workspace directories.
* Until approved, the non-shell surfaces are withheld from the loaded project
  config (see :func:`withhold_untrusted`), so no consumer can reach them.
"""

from __future__ import annotations

import dataclasses
import errno
import hashlib
import json
import logging
import os
import re
import shlex
import stat
import sys
import threading
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .models import ProjectConfig

logger = logging.getLogger(__name__)

# env var that bypasses the prompt (useful for CI / ``--no-confirm`` equivalents)
_ENV_TRUST_ALL = "GPTME_TRUST_PROJECT_SHELL"
# Read once, when gptme is first imported: only the launcher may set this. Values
# added to ``os.environ`` later must not be able to switch the gate off.
_launcher_trusts_all = os.environ.get(_ENV_TRUST_ALL, "").lower() in {
    "1",
    "true",
    "yes",
}

# Set in server processes: a request handler or worker thread must never block on,
# or take an approval from, the console the server was started in.
_prompts_disabled = False

# In-process decisions so init() and prompt construction share one answer.
_session_decisions: dict[tuple[str, str], bool] = {}
_session_decisions_lock = threading.RLock()
_session_decisions_db_sig: tuple | None = None
# Approvals ``_record`` could not write; they exist only in ``_session_decisions``.
# Each maps to the ``at`` of a denial already stored for the same hash when the
# approval was given (``None`` if there was none): that denial is older than the
# approval and is not a revocation.
_unsaved_approvals: dict[tuple[str, str], str | None] = {}
# Unapproved configs already warned about. Several places check the same config
# at startup, and each check would print the whole notice again.
_warned_unapproved: set[tuple[str, str]] = set()
_MAX_DB_FINGERPRINT_BYTES = 1_048_576  # 1 MiB; real trust dbs are tens of KB


def _db_fingerprint() -> tuple:
    """Snapshot key for ``project-trust.toml`` so external edits invalidate the cache.

    Hashes regular files up to 1 MiB so an in-place overwrite with the same
    byte length within one coarse filesystem mtime tick is still detected.
    Non-regular files (directories, FIFOs) are never opened.
    """
    p = _trust_db_path()
    try:
        st = p.stat()
        if not stat.S_ISREG(st.st_mode):
            return (str(p), None)
        digest = (
            hashlib.blake2b(p.read_bytes(), digest_size=16).digest()
            if st.st_size <= _MAX_DB_FINGERPRINT_BYTES
            else b""
        )
    except OSError:
        return (str(p), None)
    return (str(p), st.st_dev, st.st_ino, st.st_mtime_ns, st.st_size, digest)


def _sync_session_decisions() -> tuple:
    """Drop cached approvals whenever ``project-trust.toml`` changed.

    Denials stay: a "no" given in this session holds for the session, and one
    that ``_save_db`` could not write exists only here. Clearing it would let
    an older approval in the db (such as a pre-upgrade shell approval) run
    what the user just refused.

    An approval that could not be saved also stays, unless the db now denies
    it or has been emptied. It was never in the db, so an edit there can revoke
    it only by an explicit denial or by wiping the db (deleting or truncating
    the file is how a user resets trust). Dropping it on any other write,
    including this process's own in-place denial, would withhold what the user
    approved mid-session.
    """
    global _session_decisions_db_sig
    sig = _db_fingerprint()
    with _session_decisions_lock:
        # Callers (and tests) may clear ``_session_decisions`` directly.
        for k in [k for k in _unsaved_approvals if not _session_decisions.get(k)]:
            del _unsaved_approvals[k]
        if sig != _session_decisions_db_sig:
            db = _load_db() if _unsaved_approvals else {}
            wiped = not db.get("workspaces")
            for key in [k for k, v in _session_decisions.items() if v]:
                if (
                    key in _unsaved_approvals
                    and not wiped
                    and _db_denial_at(db, key) in (None, _unsaved_approvals[key])
                ):
                    continue
                del _session_decisions[key]
                _unsaved_approvals.pop(key, None)
            _session_decisions_db_sig = sig
    return sig


def _db_denial_at(db: dict, cache_key: tuple[str, str]) -> str | None:
    """Return the ``at`` stamp of the stored denial for ``cache_key``, else ``None``.

    A denial without a usable stamp reads as ``""`` so it still counts as one.
    """
    workspaces = db.get("workspaces")
    entries = workspaces.get(cache_key[0]) if isinstance(workspaces, dict) else None
    entry = entries.get(cache_key[1]) if isinstance(entries, dict) else None
    if not isinstance(entry, dict) or entry.get("approved") is not False:
        return None
    at = entry.get("at")
    return at if isinstance(at, str) else ""


def _get_session_decision(cache_key: tuple[str, str]) -> bool | None:
    with _session_decisions_lock:
        _sync_session_decisions()
        return _session_decisions.get(cache_key)


def _set_session_decision(
    cache_key: tuple[str, str], decision: bool, *, denial_at: str | None = None
) -> bool:
    """Cache a decision ``_record`` could not save (or a denial it did save).

    ``denial_at`` is the denial stamp ``_record`` read under the write lock
    *before* the user answered, so it predates the approval. Returns False when
    an approval is not cached because the db holds a denial newer than it.
    """
    with _session_decisions_lock:
        _sync_session_decisions()
        if decision:
            if _db_denial_at(_load_db(), cache_key) not in (None, denial_at):
                # Another process denied this config after the user said yes.
                # Caching the approval would pin it: the denial's stamp would
                # differ from the baseline and be honoured only at the next
                # db change. Drop it now instead.
                _session_decisions.pop(cache_key, None)
                _unsaved_approvals.pop(cache_key, None)
                return False
            _session_decisions[cache_key] = decision
            _unsaved_approvals[cache_key] = denial_at
        else:
            _session_decisions[cache_key] = decision
            _unsaved_approvals.pop(cache_key, None)
        return True


def _adopt_saved_approval(cache_key: tuple[str, str], workspace: Path | None) -> bool:
    """Cache an approval we just wrote, only if the db still holds it.

    The db is checked against one fingerprint, so a revocation by another
    process between our write and the cache update is not adopted.
    """
    with _session_decisions_lock:
        sig = _sync_session_decisions()
        if not is_trusted(cache_key[1], workspace) or _db_fingerprint() != sig:
            return False
        _session_decisions[cache_key] = True
        return True


def _workspace_key(workspace: Path | None) -> str:
    """Stable absolute path string for a workspace, or ``""`` if unknown."""
    if workspace is None:
        return ""
    try:
        return str(workspace.resolve())
    except (OSError, RuntimeError):
        return str(workspace)


def _shell_content(context_cmd: str | None, hook_commands: list[str]) -> dict:
    """Return a canonical dict of the shell-only parts of a project config."""
    return {"context_cmd": context_cmd, "hooks": sorted(hook_commands)}


def _hash_content(content: dict) -> str:
    canonical = json.dumps(content, sort_keys=True, default=str)
    digest = hashlib.sha256(canonical.encode()).hexdigest()
    return f"sha256:{digest}"


def compute_shell_hash(context_cmd: str | None, hook_commands: list[str]) -> str:
    """Return ``sha256:<hex>`` for the canonical shell content of a project config."""
    return _hash_content(_shell_content(context_cmd, hook_commands))


# Zero-width and bidi controls are invisible but reorder or hide what follows.
# The Unicode tag block (U+E0000-E007F) is invisible too and encodes ASCII text
# ("ASCII smuggling").
_CONTROL_CHARS = re.compile(
    "[\x00-\x1f\x7f-\x9f\u200b-\u200f\u2028-\u202e\u2060-\u2069\ufeff"
    "\U000e0000-\U000e007f]"
)


def sanitize_for_prompt(text: str, *, allow_newlines: bool = False) -> str:
    """Make attacker-controlled text safe to show in a confirmation prompt.

    Control characters (ANSI escapes, carriage returns, bidi overrides) could
    redraw or hide part of the prompt, so the user would approve something other
    than what runs. Each one is replaced by a visible escape. ``allow_newlines``
    keeps ``\\n`` for multi-line text whose line structure the caller composed.
    """

    def _escape(match: re.Match[str]) -> str:
        code = ord(match.group())
        if allow_newlines and code == 0x0A:
            return "\n"
        if code <= 0xFF:
            return f"\\x{code:02x}"
        return f"\\u{code:04x}" if code <= 0xFFFF else f"\\U{code:08x}"

    return _CONTROL_CHARS.sub(_escape, text)


def _is_outside_workspace(dir_str: str, workspace: Path | None) -> bool:
    """Whether a project directory setting leads out of *workspace*.

    Symlinks are followed: a repository can ship one that points anywhere.
    """
    path = Path(dir_str)
    if workspace is None:
        return path.is_absolute() or ".." in path.parts
    try:
        root = workspace.resolve()
        return not (root / path).resolve().is_relative_to(root)
    except (OSError, RuntimeError, ValueError):
        # Symlink loop, over-long name or NUL byte: not provably inside.
        return True


def _outside_lesson_dirs(project: ProjectConfig) -> list[str]:
    return [
        d for d in project.lessons.dirs if _is_outside_workspace(d, project._workspace)
    ]


def _without_outside_lesson_dirs(project: ProjectConfig) -> ProjectConfig:
    outside = _outside_lesson_dirs(project)
    if not outside:
        return project
    dirs = [d for d in project.lessons.dirs if d not in outside]
    return dataclasses.replace(
        project, lessons=dataclasses.replace(project.lessons, dirs=dirs)
    )


def _sensitive_extras(project: ProjectConfig) -> dict:
    """Non-shell project settings that can run code, redirect credentials or read
    files outside the workspace.

    Only non-empty surfaces are included, so a shell-only config keeps the hash
    it had before these surfaces were covered (existing approvals stay valid).
    """
    extras: dict = {}
    if project.mcp is not None:
        mcp = project.mcp.to_dict()
        if mcp["servers"] or project.mcp.enabled or project.mcp.auto_start:
            extras["mcp"] = mcp
    if project.env:
        extras["env"] = dict(project.env)
    if project.plugins.paths:
        extras["plugin_paths"] = list(project.plugins.paths)
    if project.plugins.enabled is not None:
        # The user allowlist and the project allowlist are unioned, so a project
        # list can widen what the user opted into. An empty one turns plugins
        # off, which also changes what runs.
        extras["plugin_enabled"] = list(project.plugins.enabled)
    if project.rag.enabled:
        extras["rag"] = dataclasses.asdict(project.rag)
    if outside := _outside_lesson_dirs(project):
        extras["lesson_dirs"] = outside
    return extras


def trust_source(project: ProjectConfig) -> ProjectConfig:
    """Return the full project config, even if its sensitive parts are withheld."""
    return project._untrusted_original or project


def project_trust_content(project: ProjectConfig) -> dict:
    """Canonical content a trust approval covers for *project*."""
    project = trust_source(project)
    content = _shell_content(*commands_from_project(project))
    content.update(_sensitive_extras(project))
    return content


def compute_project_hash(project: ProjectConfig) -> str:
    """Return ``sha256:<hex>`` over every trust-gated surface of *project*."""
    return _hash_content(project_trust_content(project))


def _needs_trust(content: dict) -> bool:
    # An empty plugin allowlist is falsy but still a setting: it turns plugins off.
    return any(content.values()) or "plugin_enabled" in content


def _project_lines(content: dict) -> list[str]:
    lines = []
    if content.get("context_cmd"):
        lines.append(f"  context_cmd: {content['context_cmd']}")
    lines.extend(f"  hook: {cmd}" for cmd in content.get("hooks", []))
    for server in content.get("mcp", {}).get("servers", []):
        if server.get("command"):
            import shlex

            argv = shlex.join([server["command"], *map(str, server.get("args", []))])
            lines.append(f"  mcp server {server.get('name')!r} runs: {argv}")
        else:
            lines.append(
                f"  mcp server {server.get('name')!r} connects to: {server.get('url')}"
            )
        for key, value in server.items():
            if key not in {"name", "command", "args", "url"}:
                if isinstance(value, dict):
                    lines.extend(f"    {key}: {k}={v}" for k, v in value.items())
                else:
                    lines.append(f"    {key}: {value}")
    if mcp := content.get("mcp"):
        flags = {k: mcp[k] for k in ("enabled", "auto_start") if k in mcp}
        if flags:
            lines.append(f"  mcp settings: {flags}")
    lines.extend(
        f"  plugin path (loads code): {path}"
        for path in content.get("plugin_paths", [])
    )
    lines.extend(
        f"  plugin enabled (widens the allowlist): {name}"
        for name in content.get("plugin_enabled", [])
    )
    if content.get("plugin_enabled") == []:
        lines.append("  plugin enabled: [] (no plugins, unless your config lists some)")
    lines.extend(
        f"  env: {key}={value}" for key, value in content.get("env", {}).items()
    )
    for key, value in content.get("rag", {}).items():
        lines.append(f"  rag {key}: {value}")
    lines.extend(
        f"  lessons from outside the workspace: {path}"
        for path in content.get("lesson_dirs", [])
    )
    return [sanitize_for_prompt(line) for line in lines]


def commands_from_project(project: ProjectConfig) -> tuple[str | None, list[str]]:
    """Return ``(context_cmd, hook_commands)`` for a project config.

    Both trust-check call sites must use this so they hash the same command set.
    """
    hook_commands = [h.command for h in project.hooks.scripts]
    return project.context_cmd, hook_commands


def _trust_db_path() -> Path:
    from ..dirs import get_config_dir

    return get_config_dir() / "project-trust.toml"


def _load_db() -> dict:
    # tomllib, not tomlkit: startup reads this several times, and on a 30 KB db
    # tomlkit takes 10x (0.15) to 350x (0.13) as long.
    import tomllib

    p = _trust_db_path()
    if not p.exists():
        return {}
    try:
        from .user import _config_write_lock, _read_config_text

        text = _read_config_text(p)
        if not text or text.startswith("\x00"):
            # ``_write_in_place`` is halfway through, or a crash cut it off.
            # Wait for the writer and read once more; a file that is still
            # torn then fails to parse below.
            with _config_write_lock(p):
                text = _read_config_text(p)
        return tomllib.loads(text)
    except Exception as exc:  # pragma: no cover
        logger.warning("Could not read project trust db %s: %s", p, exc)
        return {}


def _log_save_failure(p: Path, exc: Exception, *, records_denial: bool) -> None:
    if records_denial:
        logger.error(
            "Could not save your denial to project trust db %s: %s. It "
            "applies to this session only; an unattended run may still use "
            "an earlier approval stored there.",
            p,
            exc,
        )
    else:
        logger.warning("Could not write project trust db %s: %s", p, exc)


def _write_in_place(p: Path, text: str) -> None:
    """Overwrite *p* in place so that a torn write is never a valid, partial db.

    A plain truncate-and-write can be cut off at a table boundary, leaving valid
    TOML that holds an earlier approval but not the later denial that overrides
    it. So the file is written with its first byte replaced by NUL, which TOML
    rejects (and ``_load_db`` then reads as an empty db, which fails closed),
    flushed to disk, and only then given its real first byte back.
    """
    data = text.encode("utf-8")
    if not data:
        p.write_bytes(data)
        return
    with open(p, "r+b" if p.exists() else "w+b") as f:
        f.truncate(0)
        f.write(b"\x00" + data[1:])
        f.flush()
        os.fsync(f.fileno())
        f.seek(0)
        f.write(data[:1])
        f.flush()
        os.fsync(f.fileno())


def _publish(p: Path, text: str, *, records_denial: bool = False) -> None:
    """Atomically replace the trust db, falling back to an in-place write.

    The atomic write stages a temp file beside the db and renames it over, which
    needs write access to the directory (and a file that is not bind-mounted on
    its own). An in-place write needs only the file. When the file is writable but
    the rename is refused, the db is written in place: dropping a denial would
    leave an earlier approval standing for the next unattended run, and dropping
    an approval would make every run ask again. The in-place write is poisoned
    until complete (see ``_write_in_place``), so a torn write fails closed.

    An approval is written in place only while this thread holds a real
    cross-process lock. Without one, two processes can read the same db and the
    one saving an unrelated approval can overwrite a denial the other just wrote,
    reviving an earlier approval. The atomic path never has that problem (a failed
    rename leaves the file untouched), so a refused approval is just not saved.
    A denial is still written in place: losing it is the worse failure.
    """
    from .user import _held_config_locks, _write_config_text

    try:
        _write_config_text(p, text)
    except OSError as exc:
        if not (isinstance(exc, PermissionError) or exc.errno == errno.EBUSY):
            raise
        if p.exists() and not p.stat().st_mode & 0o222:
            # A file made read-only on purpose; root could still open it, but
            # that is not a blocked rename, and the operator froze this db.
            raise
        # ``_config_write_lock`` registers a target only once the lock is really
        # taken; a save that degraded to unlocked is not registered.
        held = _held_config_locks.__dict__.get("paths", set())
        if not records_denial and str(p.resolve()) not in held:
            logger.warning(
                "Could not atomically replace project trust db %s (%s), and "
                "no cross-process lock is held; not writing the approval in "
                "place, where it could overwrite a concurrent denial.",
                p,
                exc,
            )
            raise
        logger.warning(
            "Could not atomically replace project trust db %s (%s); writing "
            "it in place.",
            p,
            exc,
        )
        _write_in_place(p, text)


def _save_db(db: dict, *, records_denial: bool = False) -> bool:
    """Write the trust db atomically, logging (not raising) if it cannot be written.

    Returns whether the db was written.

    ``_load_db`` reads through ``_read_config_text``, which may have guessed a
    legacy codec, so the original bytes are backed up before the db is
    rewritten as UTF-8, and a failed backup normally refuses the rewrite.

    A denial is the exception. Refusing it would leave the earlier file in
    place, and an unattended run would then honour whatever approval that file
    still holds (such as a pre-upgrade shell-only approval) -- the user's "no"
    would fail open. The trust db is gptme-generated: a misread can only garble
    a workspace-path key, and losing that costs a re-prompt, which fails
    closed. So a denial is written even when its backup cannot be made.
    """
    import tomlkit

    from .user import (
        _back_up_before_reencoding,
        _encoding_unverified,
    )

    p = _trust_db_path()
    try:
        p.parent.mkdir(parents=True, exist_ok=True)
        try:
            _back_up_before_reencoding(p)
        except OSError as exc:
            if not records_denial:
                raise
            logger.error(
                "Could not back up project trust db %s before rewriting it as "
                "UTF-8 (%s). Writing it anyway so that your denial is kept; "
                "the original bytes are not preserved.",
                p,
                exc,
            )
            _publish(p, tomlkit.dumps(db), records_denial=records_denial)
            # The file is UTF-8 now; there are no unpreserved bytes left to
            # protect, so later saves in this process need not retry the backup.
            _encoding_unverified.discard(str(p.resolve()))
            return True
        _publish(p, tomlkit.dumps(db), records_denial=records_denial)
        return True
    except Exception as exc:
        _log_save_failure(p, exc, records_denial=records_denial)
        return False


def _lookup_entry(db: dict, workspace: Path | None, trust_hash: str) -> dict | None:
    """Return the stored trust entry dict for *(workspace, trust_hash)*, or None."""
    workspaces = db.get("workspaces")
    if not isinstance(workspaces, dict):
        return None
    ws_entries = workspaces.get(_workspace_key(workspace))
    if not isinstance(ws_entries, dict):
        return None
    entry = ws_entries.get(trust_hash)
    return entry if isinstance(entry, dict) else None


def is_trusted(shell_hash: str, workspace: Path | None) -> bool:
    """Return True iff *shell_hash* is approved for *workspace*."""
    entry = _lookup_entry(_load_db(), workspace, shell_hash)
    return entry is not None and entry.get("approved") is True


def _prior_denial_at(shell_hash: str, workspace: Path | None) -> str | None:
    """Denial stamp stored for this config *before* the user is asked.

    Must be called before ``_prompt_user``: a denial written after the answer
    has to read as newer than the approval, so the baseline is whatever the db
    held when the question was asked. A denial without a usable stamp reads as
    ``None`` (unknown) and never pins an unsaved approval, because it cannot be
    told apart from a later revocation.
    """
    from .user import _config_write_lock

    try:
        with _config_write_lock(_trust_db_path()):
            return (
                _db_denial_at(_load_db(), (_workspace_key(workspace), shell_hash))
                or None
            )
    except Exception as exc:
        _log_save_failure(_trust_db_path(), exc, records_denial=False)
        return None


def _record(shell_hash: str, approved: bool, workspace: Path | None) -> bool:
    """Store a decision in the db. Returns whether it was written."""
    import datetime

    from .user import _config_write_lock

    p = _trust_db_path()
    ws_key = _workspace_key(workspace)
    records_denial = not approved
    saved = False
    try:
        with _config_write_lock(p):
            db = _load_db()
            workspaces = db.get("workspaces")
            if not isinstance(workspaces, dict):
                if workspaces is not None:
                    logger.warning(
                        "Ignoring malformed [workspaces] table in project trust db %s",
                        p,
                    )
                workspaces = {}
                db["workspaces"] = workspaces
            entries = workspaces.get(ws_key)
            if not isinstance(entries, dict):
                if entries is not None:
                    logger.warning(
                        "Ignoring malformed workspace entry %r in project trust db %s",
                        ws_key,
                        p,
                    )
                entries = {}
                workspaces[ws_key] = entries
            entries[shell_hash] = {
                "approved": approved,
                "at": datetime.datetime.now(tz=datetime.timezone.utc).isoformat(),
            }
            saved = _save_db(db, records_denial=records_denial)
    except Exception as exc:
        _log_save_failure(p, exc, records_denial=records_denial)
    # Our own write changes the fingerprint, so the next lookup re-reads every
    # cached approval from the db; denials survive that.
    with _session_decisions_lock:
        _session_decisions.pop((ws_key, shell_hash), None)
        _unsaved_approvals.pop((ws_key, shell_hash), None)
    return saved


def _approved_hashes(db: dict) -> dict[str, list[str]]:
    """The approved hashes of each workspace that has any."""
    workspaces = db.get("workspaces")
    if not isinstance(workspaces, dict):
        return {}
    approved = {
        key: [
            trust_hash
            for trust_hash, entry in entries.items()
            if isinstance(entry, dict) and entry.get("approved") is True
        ]
        for key, entries in workspaces.items()
        if isinstance(entries, dict)
    }
    return {key: hashes for key, hashes in approved.items() if hashes}


def approved_workspaces() -> list[str]:
    """Paths of the workspaces with at least one stored approval."""
    return sorted(key for key in _approved_hashes(_load_db()) if key)


def revoke_approvals(workspace: Path) -> tuple[int, bool]:
    """Turn every approval of *workspace* into a denial.

    A denial rather than a deletion: running sessions drop a cached approval for
    it, and an older approval of only the shell commands cannot take its place.
    Returns how many approvals there were, and whether all changes were saved.
    """
    hashes = _approved_hashes(_load_db()).get(_workspace_key(workspace), [])
    saved = [_record(trust_hash, False, workspace) for trust_hash in hashes]
    return len(hashes), all(saved)


def _prompt_user(
    lines: list[str],
    workspace: Path | None,
    *,
    title: str = "Project wants to run shell commands",
    subtitle: str = "These come from a project-level gptme.toml",
) -> bool:
    """Show what the project wants to run and ask the user whether to trust it.

    Returns True if approved, False if denied.
    """
    from rich.console import Console
    from rich.markup import escape
    from rich.panel import Panel
    from rich.text import Text

    console = Console(stderr=True)

    # Plain Text: project-controlled strings must not be parsed as Rich markup,
    # and control characters must not redraw the prompt.
    body = Text(
        "\n".join(sanitize_for_prompt(line) for line in lines)
        if lines
        else "(no commands)"
    )

    ws_str = (
        f" in [bold]{escape(sanitize_for_prompt(str(workspace)))}[/bold]"
        if workspace
        else ""
    )
    console.print(
        Panel(
            body,
            title=f"[yellow]⚠ {title}{ws_str}[/yellow]",
            subtitle=f"[dim]{subtitle}[/dim]",
            border_style="yellow",
        )
    )
    if workspace:
        # Name the directory: the approval may belong to a parent of the cwd.
        # Not wrapped, so the command can be copied.
        path = _workspace_key(workspace)
        quoted = f'"{path}"' if os.name == "nt" else shlex.quote(path)
        console.print(
            Text(f"Undo later: gptme-util trust revoke {sanitize_for_prompt(quoted)}"),
            style="dim",
            soft_wrap=True,
        )
    console.print(
        "[bold]Trust and run these commands?[/bold] "
        "([green]y[/green]es / [red]N[/red]o, stored per workspace): ",
        end="",
    )

    try:
        answer = input().strip().lower()
    except (EOFError, OSError):
        # EOF: piped /dev/null. OSError: pytest capturing stdin (DontReadFromInput).
        answer = ""

    return answer in {"y", "yes"}


def disable_prompts() -> None:
    """Never prompt for trust in this process; only existing approvals count."""
    global _prompts_disabled
    _prompts_disabled = True


def can_prompt() -> bool:
    """True when a person can answer on this process's terminal; never in the server.

    Unlike the trust question, callers here may read through prompt_toolkit, which
    reads the terminal's file descriptor, so a write-only ``sys.stdin`` (set after
    a piped prompt) still counts: only ``isatty()`` is required.
    """
    try:
        return sys.stdin.isatty() and not _prompts_disabled
    except (AttributeError, ValueError, OSError):
        return False


def _stdin_can_answer() -> bool:
    """True when stdin is a terminal we can also read an answer from.

    After reading a piped prompt the CLI sets ``sys.stdin = sys.stdout``: that is
    a terminal, but a write-only one, so ``input()`` raises and the question
    would be recorded as "denied by user" without anyone being asked.
    """
    try:
        return sys.stdin.isatty() and sys.stdin.readable()
    except (AttributeError, ValueError, OSError):
        return False


def _can_prompt(interactive: bool | None) -> bool:
    """True only when this process can actually ask the user."""
    if interactive is None:
        interactive = _stdin_can_answer()
    return bool(interactive) and not _prompts_disabled and _stdin_can_answer()


def _legacy_shell_approved(project: ProjectConfig, workspace: Path | None) -> bool:
    """True if a pre-upgrade shell-only hash is already approved for *workspace*."""
    context_cmd, hook_commands = commands_from_project(project)
    if not context_cmd and not hook_commands:
        return False
    return is_trusted(compute_shell_hash(context_cmd, hook_commands), workspace)


def _is_denied(trust_hash: str, workspace: Path | None) -> bool:
    """True if this session or the db holds ``approved=False`` for *trust_hash*.

    A missing entry is not a denial. ``is_trusted`` only reports approvals, so
    a stored ``no`` would otherwise be indistinguishable from "never asked".
    """
    cache_key = (_workspace_key(workspace), trust_hash)
    cached = _get_session_decision(cache_key)
    if cached is not None:
        return cached is False
    entry = _lookup_entry(_load_db(), workspace, trust_hash)
    return entry is not None and entry.get("approved") is False


def _is_approved(trust_hash: str, workspace: Path | None) -> bool:
    """Non-prompting check: env override, this session's decision, or the db."""
    approved = _lookup_approval(trust_hash, workspace)
    if approved:
        # Warn again if this approval is revoked later.
        _warned_unapproved.discard((_workspace_key(workspace), trust_hash))
    return approved


def _lookup_approval(trust_hash: str, workspace: Path | None) -> bool:
    if _launcher_trusts_all:
        return True
    cache_key = (_workspace_key(workspace), trust_hash)
    with _session_decisions_lock:
        sig = _sync_session_decisions()
        if cache_key in _session_decisions:
            return _session_decisions[cache_key]
    if is_trusted(trust_hash, workspace):
        # Only approvals are cached here: a miss must not pre-empt the prompt.
        # Skip caching if the db changed mid-read so a concurrent revocation
        # cannot be overwritten with a stale approval.
        with _session_decisions_lock:
            if _db_fingerprint() == sig:
                _session_decisions[cache_key] = True
        return True
    return False


def _unapproved_log_level(key: tuple[str, str]) -> int:
    """WARNING the first time *key* is skipped as unapproved, then DEBUG."""
    if key in _warned_unapproved:
        return logging.DEBUG
    _warned_unapproved.add(key)
    return logging.WARNING


def _check_trust(
    trust_hash: str,
    lines: list[str],
    workspace: Path | None,
    *,
    interactive: bool | None,
    what: str,
    **prompt_kwargs,
) -> bool:
    if _launcher_trusts_all:
        logger.debug("Project trust bypassed via %s", _ENV_TRUST_ALL)
        return True

    cache_key = (_workspace_key(workspace), trust_hash)
    cached = _get_session_decision(cache_key)
    if cached is not None:
        return cached
    if _is_approved(trust_hash, workspace):
        return True

    # Determine interactivity. ``interactive=True`` is not enough on its own:
    # get_prompt() defaults to True, pytest captures stdin, and piped
    # invocations cannot actually prompt. Require a real TTY before calling
    # input().
    can_prompt = _can_prompt(interactive)

    if not can_prompt:
        logger.log(
            _unapproved_log_level(cache_key),
            "%s in %s has not been approved. Skipping it in non-interactive mode. "
            "Run gptme interactively once to approve, or set %s=1 to trust all.",
            what,
            workspace or "unknown workspace",
            _ENV_TRUST_ALL,
        )
        # Do not cache a miss: a later interactive approval (or one written by
        # another process) must still be visible in this long-lived process.
        return False

    # The user sees the question now; announce it again if they later revoke.
    _warned_unapproved.discard(cache_key)
    # Read the baseline before the question, not after: a denial written while
    # the user is answering must be newer than the approval, not part of it.
    prior_denial_at = _prior_denial_at(trust_hash, workspace)
    approved = _prompt_user(lines, workspace, **prompt_kwargs)
    saved = _record(trust_hash, approved, workspace)
    if approved and saved:
        if not _adopt_saved_approval(cache_key, workspace):
            # Another process revoked or replaced the db between our write and
            # now. Caching the approval would pin it to the revoked file's
            # fingerprint.
            logger.warning(
                "Project trust db changed while saving your approval for %s; "
                "it was not kept.",
                workspace or "unknown workspace",
            )
            return False
        # Adopting already cached it. Writing it again would re-sync to a
        # fingerprint a revocation just changed and then store True over it.
    elif not _set_session_decision(cache_key, approved, denial_at=prior_denial_at):
        logger.warning(
            "Project trust db changed while saving your approval for %s; "
            "it was not kept.",
            workspace or "unknown workspace",
        )
        return False

    if not approved:
        logger.info("%s denied by user; it will not be used this session.", what)
    return approved


def check_project_shell_trust(
    context_cmd: str | None,
    hook_commands: list[str],
    workspace: Path | None,
    *,
    interactive: bool | None = None,
) -> bool:
    """Gate project-level shell execution behind a TOFU trust check.

    Prefer ``check_project_trust()``, which also covers the non-shell
    surfaces. This covers only ``context_cmd`` and hook commands.

    Returns:
        True if the commands should be executed, False if they should be skipped.
    """
    if not context_cmd and not hook_commands:
        return True  # nothing to check
    content = _shell_content(context_cmd, hook_commands)
    return _check_trust(
        _hash_content(content),
        _project_lines(content),
        workspace,
        interactive=interactive,
        what="Project gptme.toml shell commands (context_cmd / hooks.scripts)",
    )


def _earlier_versions(project: ProjectConfig) -> list[ProjectConfig]:
    """*project* as approvals saw it before its newest surfaces were covered.

    Lesson directories outside the workspace and an empty plugin allowlist (which
    used to mean "all plugins") were once left out of the hash.
    """
    inside = _without_outside_lesson_dirs(project)
    versions = [inside] if inside is not project else []
    if project.plugins.enabled == []:
        versions.extend(
            dataclasses.replace(
                version, plugins=dataclasses.replace(version.plugins, enabled=None)
            )
            for version in [project, *versions]
        )
    return versions


def _project_denied(project: ProjectConfig, workspace: Path | None) -> bool:
    """Honor pre-upgrade denials too, unless the new full config was approved."""
    project = trust_source(project)
    current_hash = compute_project_hash(project)
    if _is_approved(current_hash, workspace):
        return False
    return any(
        _is_denied(compute_project_hash(version), workspace)
        for version in [project, *_earlier_versions(project)]
    )


def _approved_earlier_version(
    project: ProjectConfig, workspace: Path | None
) -> ProjectConfig | None:
    """*project* minus surfaces that became gated later, if the rest is approved.

    Keep honouring such an approval for what it covered, and withhold only the
    newly gated settings, instead of dropping MCP, ``[env]`` and the rest of an
    unchanged config. An explicit "no" to the full config still wins.
    """
    project = trust_source(project)
    versions = _earlier_versions(project)
    if not versions or _project_denied(project, workspace):
        return None
    for version in versions:
        content = project_trust_content(version)
        if not _needs_trust(content) or not _is_approved(
            _hash_content(content), workspace
        ):
            continue
        # Withheld fields must not count as set, or a merge clears the base's.
        explicit = version._explicit_fields
        if explicit is not None:
            withheld = set()
            if version.plugins != project.plugins and not version.plugins.paths:
                withheld.add("plugins")
            if version.lessons != project.lessons and not version.lessons.dirs:
                withheld.add("lessons")
            explicit = explicit - withheld
        return dataclasses.replace(
            version, _explicit_fields=explicit, _untrusted_original=project
        )
    return None


def check_project_trust(
    project: ProjectConfig,
    workspace: Path | None,
    *,
    interactive: bool | None = None,
) -> bool:
    """Gate every code-execution and credential surface of a project config.

    Covers ``context_cmd``, hook commands, MCP servers, plugin paths, ``[env]``,
    RAG enablement and lesson directories outside the workspace under one
    approval. May prompt.
    """
    project = trust_source(project)
    content = project_trust_content(project)
    if not _needs_trust(content):
        return True
    if not _can_prompt(interactive) and _approved_earlier_version(project, workspace):
        outside = _outside_lesson_dirs(trust_source(project))
        if outside and not is_project_trusted(project, workspace):
            logger.warning(
                "Ignoring [lessons] dirs outside the workspace %s until you approve "
                "them by running gptme interactively once: %s",
                workspace or "(unknown)",
                sanitize_for_prompt(", ".join(outside)),
            )
        return True
    if not _can_prompt(interactive) and _legacy_shell_approved(project, workspace):
        # An explicit full-config "no" wins over a pre-upgrade shell approval.
        # Otherwise every later unattended run would execute context_cmd/hooks
        # the user just refused. Interactive re-prompt of a stored "no" is
        # unchanged: only this unattended fallback is skipped.
        if _project_denied(project, workspace):
            return False
        if _sensitive_extras(project):
            logger.warning(
                "Project gptme.toml in %s has a stored shell approval, but MCP, "
                "plugins, [env], RAG or outside lesson dirs have not been "
                "approved yet. Keeping "
                "context_cmd/hooks and withholding the new surfaces until you "
                "run gptme interactively once.",
                workspace or "unknown workspace",
            )
        return True
    return _check_trust(
        _hash_content(content),
        _project_lines(content),
        workspace,
        interactive=interactive,
        what="Project gptme.toml (shell commands, MCP servers, plugins, env, rag, "
        "lesson dirs)",
        title="Project wants to run code or change settings",
    )


def approve_project_config(
    interactive: bool,
    *,
    server: bool = False,
    workspace: Path | None = None,
) -> bool:
    """Restore approved settings before CLI defaults, plugins or tools read them.

    Also takes the one startup decision on the repository's pre-commit config;
    the automatic post-edit hook only reads it and never prompts.
    """
    from .core import get_config

    if server:
        # init() runs before create_app(), and must not prompt either.
        disable_prompts()
    config = get_config()
    approved = True
    if config.project is not None:
        project = trust_source(config.project)
        project_workspace = project._workspace or (
            config.chat.workspace if config.chat is not None else None
        )
        approved = check_project_trust(
            project, project_workspace, interactive=interactive
        )
        # Restore extras only on a full-hash approval. A legacy shell-only
        # approval keeps hooks/context_cmd (approved=True) but must not
        # re-introduce MCP, plugins, [env] or RAG.
        if approved and is_project_trusted(project, project_workspace):
            config.project = project
        elif not approved:
            # A "no" just now also revokes what an older approval let through.
            config.project = withhold_untrusted(project)
    # After the project decision, so an approved ``[env] GPTME_CHECK`` applies.
    approve_precommit_config(
        interactive=interactive, server=server, workspace=workspace
    )
    return approved


def is_project_trusted(
    project: ProjectConfig, workspace: Path | None, *, stored_only: bool = False
) -> bool:
    """Non-prompting form of :func:`check_project_trust`.

    ``stored_only`` ignores this process's launcher override and session
    decisions, to tell what another process (a scheduled run) will see.
    """
    content = project_trust_content(project)
    if not _needs_trust(content):
        return True
    if stored_only:
        return is_trusted(_hash_content(content), workspace)
    return _is_approved(_hash_content(content), workspace)


def mcp_json_trust_hash(name: str, entry_json: str) -> str:
    """Trust one raw repository definition, including unexpanded references."""
    return _hash_content({"mcp_json_server": {name: entry_json}})


def is_mcp_json_server_trusted(
    name: str, entry_json: str, workspace: Path | None
) -> bool:
    """A shell-trust launcher override is not consent to repository MCP code."""
    return workspace is not None and is_trusted(
        mcp_json_trust_hash(name, entry_json), workspace
    )


def approve_mcp_json_server(name: str, entry_json: str, workspace: Path | None) -> None:
    """Store a human's approval without persisting the definition or its secrets."""
    if workspace is not None:
        _record(mcp_json_trust_hash(name, entry_json), True, workspace)


def withhold_untrusted(project: ProjectConfig) -> ProjectConfig:
    """Return *project* with untrusted non-shell surfaces removed.

    ``context_cmd`` and hooks stay visible because their call sites run their
    own check (they also need the prompt). MCP servers, plugin paths, ``[env]``,
    RAG enablement and lesson directories outside the workspace are dropped until
    the project is approved, so readers of the loaded config (tool init,
    ``get_env``, lessons, ``/plugins``) never see them. The full config stays
    reachable via :func:`trust_source` for the prompt.
    """
    if not _sensitive_extras(project):
        return project
    if is_project_trusted(project, project._workspace):
        return project
    if rest := _approved_earlier_version(project, project._workspace):
        return rest
    mcp = project.mcp
    if mcp is not None and mcp.enabled is False and mcp.enabled_declared:
        # Keep an explicit enabled=false so it still overrides the user's
        # global MCP. Drop servers and auto-start; those are the extras.
        mcp = dataclasses.replace(
            mcp,
            servers=[],
            auto_start=False,
            auto_start_declared=False if mcp.auto_start else mcp.auto_start_declared,
            servers_declared=False if mcp.servers else mcp.servers_declared,
        )
    else:
        # An untrusted enablement or server list must not leak. mcp=None
        # means this layer does not override the user's MCP config.
        mcp = None
    inside = _without_outside_lesson_dirs(project)
    explicit = project._explicit_fields
    if explicit is not None:
        withheld_fields: set[str] = set()
        if project.env:
            withheld_fields.add("env")
        if mcp is None:
            withheld_fields.add("mcp")
        if project.plugins.paths or project.plugins.enabled is not None:
            withheld_fields.add("plugins")
        if project.rag.enabled:
            withheld_fields.add("rag")
        if inside is not project and not inside.lessons.dirs:
            withheld_fields.add("lessons")
        explicit = explicit - withheld_fields
    return dataclasses.replace(
        inside,
        env={},
        mcp=mcp,
        plugins=dataclasses.replace(project.plugins, paths=[], enabled=None),
        rag=dataclasses.replace(project.rag, enabled=False),
        _explicit_fields=explicit,
        _untrusted_original=trust_source(project),
    )


def precommit_trust_hash(config_path: Path) -> str:
    """Hash of a pre-commit config, keyed on its location and content.

    Raises ``OSError`` if *config_path* cannot be resolved or read as a bounded
    regular file (never hashes ``b""`` on failure, which would collide with an
    approved empty file).
    """
    try:
        resolved = str(config_path.resolve())
    except RuntimeError as exc:
        raise OSError(str(exc)) from exc
    # Bounded, non-blocking, regular files only: same read as repo .mcp.json.
    from ..mcp.repo_json import read_repo_bytes

    data = read_repo_bytes(config_path)
    return _hash_content(
        {
            "precommit_config": resolved,
            "sha256": hashlib.sha256(data).hexdigest(),
        }
    )


def find_precommit_config(workspace: Path | None) -> Path | None:
    """Nearest pre-commit runner config at or above *workspace*, within the repo.

    Mirrors the runner preference in ``gptme.tools.precommit``: ``prek`` reads
    ``prek.toml`` first, the reference implementation reads
    ``.pre-commit-config.yaml``. Stops at the repository root so a config above
    the checkout is not approved for a repo that would never use it.
    """
    if workspace is None:
        return None
    import shutil

    runner = next((r for r in ("pre-commit", "prek") if shutil.which(r)), None)
    if runner is None:
        return None
    names = (
        ("prek.toml", ".pre-commit-config.yaml")
        if runner == "prek"
        else (".pre-commit-config.yaml",)
    )
    try:
        resolved = workspace.resolve()
    except (OSError, RuntimeError):
        resolved = workspace
    parents = (resolved, *resolved.parents)
    git_root = next((p for p in parents if os.path.exists(p / ".git")), None)
    if git_root is None:
        # No repo: do not walk to /. Match runtime ``_resolve_check_config``.
        return None
    for parent in parents:
        for name in names:
            candidate = parent / name
            if os.path.isfile(candidate):
                return candidate
        if parent == git_root:
            break
    return None


def approve_precommit_config(
    *,
    interactive: bool,
    server: bool = False,
    workspace: Path | None = None,
) -> bool:
    """Ask once, at interactive startup, to auto-run the repo's pre-commit hooks.

    Automatic post-edit checks never prompt (they call
    :func:`check_precommit_trust` with ``prompt=False``). In non-interactive or
    server mode this only reports an existing approval and logs why the hooks
    stay disabled, so startup can never block on stdin even if one is attached.
    An explicit ``GPTME_CHECK`` already settles the question, so nothing is asked.
    """
    from .core import get_config

    flag = (get_config().get_env("GPTME_CHECK", "") or "").lower()
    if flag in {"0", "false", "no"}:
        return False
    if flag in {"1", "true", "yes"}:
        return True

    if workspace is None:
        config = get_config()
        if config.project is not None:
            workspace = config.project._workspace
        if workspace is None and config.chat is not None:
            workspace = config.chat.workspace
    config_path = find_precommit_config(workspace)
    if config_path is None:
        return False

    # Key on the config's own directory: the post-edit hook may run from a
    # nested or symlinked cwd, and a different workspace key would miss the
    # approval recorded here.
    trust_workspace = config_path.parent
    can_prompt = bool(interactive) and not server and _stdin_can_answer()
    if not can_prompt:
        approved = check_precommit_trust(config_path, trust_workspace, prompt=False)
        if not approved:
            try:
                content_key = precommit_trust_hash(config_path)
            except OSError:
                content_key = str(config_path)
            logger.log(
                _unapproved_log_level((_workspace_key(trust_workspace), content_key)),
                "Repository pre-commit hooks in %s are not approved; skipping them "
                "in %s mode. Run gptme interactively once to approve them, or set "
                "GPTME_CHECK=false to silence this.",
                config_path,
                "server" if server else "non-interactive",
            )
        return approved
    return check_precommit_trust(
        config_path, trust_workspace, interactive=True, prompt=True
    )


def check_precommit_trust(
    config_path: Path,
    workspace: Path | None,
    *,
    interactive: bool | None = None,
    prompt: bool = True,
) -> bool:
    """Gate automatic pre-commit runs on a repository's hook config.

    Auto-enabled checks run every hook in *config_path* after file edits, so the
    config is approved like a project ``gptme.toml``: per workspace and per
    content hash. With ``prompt=False`` this only reports an existing approval.
    """
    try:
        trust_hash = precommit_trust_hash(config_path)
    except OSError as exc:
        logger.warning(
            "Could not read pre-commit config %s (%s); skipping pre-commit hooks.",
            config_path,
            exc,
        )
        return False
    if not prompt:
        return _is_approved(trust_hash, workspace)
    return _check_trust(
        trust_hash,
        [f"  pre-commit hooks from: {config_path}"],
        workspace,
        interactive=interactive,
        what=f"Pre-commit config {config_path}",
        title="Repository pre-commit hooks would run after every edit",
        subtitle="Approve to auto-run them; set GPTME_CHECK=false to never run them",
    )
