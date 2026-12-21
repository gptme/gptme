"""Layered memory store: union reads across roots, scoped writes, index generation."""

from __future__ import annotations

import errno
import json
import logging
import os
import re
import stat
import sys
import time
from contextlib import contextmanager
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from collections.abc import Iterable

    from .policy import IndexPolicy

from .._startup_env import cache_base as _trusted_cache_base
from .roots import MemoryRoot, default_write_root, resolve_roots
from .schema import (
    TYPE_ORDER,
    MemoryEntry,
    MemoryFrontmatterError,
    MemoryParseError,
    entry_from_text,
    has_keywords_in_frontmatter,
    is_index_file,
    parse_entry,
    slugify,
)

logger = logging.getLogger(__name__)

INDEX_FILENAME = "MEMORY.md"
INDEX_HEADER = "# Persistent Memory"
# Claude Code loads only the first 200 lines of MEMORY.md into a new session.
CC_INDEX_LINE_LIMIT = 200
LOCK_FILENAME = ".memory.lock"

# ---------------------------------------------------------------------------
# Metadata disk cache for MemoryStore (same security model as lessons/index.py)
# ---------------------------------------------------------------------------
# Entries are keyed by absolute path and validated by (mtime_ns, size, dev, ino).
# Bodies are intentionally omitted so cache load stays tiny (<1 ms for ~250 files);
# callers that need bodies read only the files they actually use.
# GPTME_MEMORY_CACHE=0 disables the disk cache.
_MEMORY_CACHE_FORMAT = 1
# Same racy-clean window as the lesson cache (gptme.lessons.index).
_RACY_WINDOW_NS = 2_000_000_000
_MEMORY_META_CACHE: dict[
    str, tuple[int, int, int, int, dict[str, Any] | None, str | None]
] = {}
_memory_cache_loaded = False
_memory_cache_dirty = False


def _memory_cache_path() -> Path | None:
    if os.environ.get("GPTME_MEMORY_CACHE", "1").lower() in ("0", "false", "no", "off"):
        return None
    return Path(_trusted_cache_base) / "gptme" / "memory-cache.json"


def _memory_cache_key() -> list[Any]:
    from . import schema

    stamps: list[list[int] | None] = []
    for module_file in (__file__, schema.__file__):
        try:
            st = os.stat(module_file)
            stamps.append([st.st_mtime_ns, st.st_size])
        except (OSError, TypeError):
            stamps.append(None)
    return [_MEMORY_CACHE_FORMAT, *stamps]


def _encode_json_value(value: Any) -> Any:
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, list):
        return [_encode_json_value(v) for v in value]
    if isinstance(value, dict):
        return {str(k): _encode_json_value(v) for k, v in value.items()}
    import datetime

    if isinstance(value, datetime.datetime):
        return {"__gptme_datetime__": value.isoformat()}
    if isinstance(value, datetime.date):
        return {"__gptme_date__": value.isoformat()}
    return str(value)


def _decode_json_value(value: Any) -> Any:
    if isinstance(value, list):
        return [_decode_json_value(v) for v in value]
    if isinstance(value, dict):
        if len(value) == 1:
            if "__gptme_datetime__" in value and isinstance(
                value["__gptme_datetime__"], str
            ):
                import datetime

                return datetime.datetime.fromisoformat(value["__gptme_datetime__"])
            if "__gptme_date__" in value and isinstance(value["__gptme_date__"], str):
                import datetime

                return datetime.date.fromisoformat(value["__gptme_date__"])
        return {k: _decode_json_value(v) for k, v in value.items()}
    return value


def _entry_to_meta_dict(entry: MemoryEntry) -> dict[str, Any]:
    return {
        "name": entry.name,
        "description": entry.description,
        "type": entry.type,
        "title": entry.title,
        "status": entry.status,
        "supersedes": list(entry.supersedes),
        "superseded_by": entry.superseded_by,
        "provenance": _encode_json_value(entry.provenance),
        "confidence": entry.confidence,
        "keywords": list(entry.keywords),
        "recheck": entry.recheck,
        "metadata": _encode_json_value(entry.metadata),
    }


def _meta_dict_to_entry(
    data: dict[str, Any], *, path: Path, scope: str | None
) -> MemoryEntry:
    return MemoryEntry(
        name=data["name"],
        description=data.get("description", ""),
        type=data.get("type", "general"),
        body="",
        title=data.get("title"),
        status=data.get("status", "living"),
        supersedes=list(data.get("supersedes", ())),
        superseded_by=data.get("superseded_by"),
        provenance=_decode_json_value(data.get("provenance", {})),
        confidence=data.get("confidence"),
        keywords=list(data.get("keywords", ())),
        recheck=data.get("recheck"),
        metadata=_decode_json_value(data.get("metadata", {})),
        path=path,
        scope=scope,
    )


def _load_memory_cache() -> None:
    global _memory_cache_loaded
    if _memory_cache_loaded:
        return
    _memory_cache_loaded = True
    path = _memory_cache_path()
    if path is None:
        return
    try:
        st = os.stat(path)
        if os.name == "posix" and (
            st.st_uid != os.getuid() or st.st_mode & (stat.S_IWGRP | stat.S_IWOTH)
        ):
            logger.debug(
                "Ignoring memory disk cache not private to this user: %s", path
            )
            return
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
    except FileNotFoundError:
        return
    except Exception as exc:
        logger.debug("Ignoring memory disk cache: %s", exc)
        return
    if not isinstance(data, dict) or data.get("key") != _memory_cache_key():
        return
    entries = data.get("entries")
    if not isinstance(entries, dict):
        return
    for entry_path, record in entries.items():
        try:
            if not os.path.isabs(entry_path) or entry_path in _MEMORY_META_CACHE:
                continue
            mtime_ns, size, dev, ino, meta, err = record
            _MEMORY_META_CACHE[entry_path] = (mtime_ns, size, dev, ino, meta, err)
        except Exception:
            continue


def _save_memory_cache() -> None:
    global _memory_cache_dirty
    path = _memory_cache_path()
    if not _memory_cache_dirty or path is None:
        return
    entries = {
        k: [mtime_ns, size, dev, ino, meta, err]
        for k, (mtime_ns, size, dev, ino, meta, err) in _MEMORY_META_CACHE.items()
        if os.path.isabs(k)
    }
    tmp: Path | None = None
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        import tempfile

        fd, tmp_name = tempfile.mkstemp(
            dir=path.parent, prefix=f"{path.name}.", suffix=".tmp"
        )
        tmp = Path(tmp_name)
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(
                {"key": _memory_cache_key(), "entries": entries},
                f,
                separators=(",", ":"),
            )
        os.replace(tmp, path)
        _memory_cache_dirty = False
    except Exception as exc:
        logger.debug("Could not write memory disk cache: %s", exc)
        if tmp is not None:
            try:
                tmp.unlink()
            except OSError:
                pass


def clear_memory_cache() -> None:
    """Clear the in-memory and persisted memory metadata cache."""
    global _memory_cache_loaded, _memory_cache_dirty
    _MEMORY_META_CACHE.clear()
    _memory_cache_loaded = True
    _memory_cache_dirty = False
    path = _memory_cache_path()
    if path is not None:
        try:
            path.unlink()
        except OSError:
            pass


def _preserve_mode(tmp: Path, dest: Path) -> None:
    """Copy ownership, access ACL and mode; fail closed on preservation errors."""
    try:
        original = dest.stat()
    except FileNotFoundError:
        return
    if os.name == "posix":
        staged = tmp.stat()
        if (staged.st_uid, staged.st_gid) != (original.st_uid, original.st_gid):
            # chown can clear permission bits, so do it before ACL/mode copying.
            os.chown(tmp, original.st_uid, original.st_gid)
    if sys.platform == "linux":
        try:
            acl = os.getxattr(dest, "system.posix_acl_access")
        except OSError as exc:
            if exc.errno not in (errno.ENODATA, errno.ENOTSUP):
                raise
            # A temp can inherit its directory's default ACL even when dest
            # has none. Remove it before chmod could enable named-user access.
            try:
                os.removexattr(tmp, "system.posix_acl_access")
            except OSError as remove_exc:
                if remove_exc.errno not in (errno.ENODATA, errno.ENOTSUP):
                    raise
        else:
            # Apply the ACL before chmod: stat's group bits are the ACL mask,
            # not the owning group's permissions. chmod alone can widen access.
            os.setxattr(tmp, "system.posix_acl_access", acl)
    os.chmod(tmp, stat.S_IMODE(original.st_mode))


def _atomic_write(path: Path, text: str | bytes) -> None:
    """Write ``text`` to ``path`` via a same-directory temp file and ``os.replace``.

    Staging the content first means ENOSPC cannot truncate the destination.
    ``os.replace`` is atomic on POSIX when source and dest share a filesystem.
    Existing destination permission bits are copied onto the staged file so a
    private ``0600`` memory file is not rewritten as world-readable.

    The temp file is opened with a restrictive mode (0o600) so that a private
    destination is never readable by other users even during the staging window.
    ``_preserve_mode`` then adjusts the mode to match the destination before the
    atomic rename, restoring broader read bits when the destination is public.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        fd = os.open(tmp, os.O_CREAT | os.O_WRONLY | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "wb") as f:
            f.write(text.encode("utf-8") if isinstance(text, str) else text)
        _preserve_mode(tmp, path)
        os.replace(tmp, path)
    except OSError:
        tmp.unlink(missing_ok=True)
        raise


def _commit_replacements(pairs: list[tuple[Path, str]]) -> None:
    """Replace each destination with staged content; restore on failure.

    All payloads land in sibling temp files before any destination is renamed
    into place, so a disk-full error during staging leaves originals untouched.
    Destinations already renamed are restored from the in-memory snapshot.
    Existing destination modes are copied onto each staged file before replace.
    """
    staged: list[tuple[Path, Path, bytes | None]] = []
    replaced: list[tuple[Path, bytes | None]] = []
    try:
        for dest, text in pairs:
            original = dest.read_bytes() if dest.is_file() else None
            dest.parent.mkdir(parents=True, exist_ok=True)
            tmp = dest.with_name(f".{dest.name}.{os.getpid()}.tmp")
            fd = os.open(tmp, os.O_CREAT | os.O_WRONLY | os.O_TRUNC, 0o600)
            # Track the temp before writing so a partial-write failure is cleaned up.
            staged.append((dest, tmp, original))
            with os.fdopen(fd, "wb") as f:
                f.write(text.encode("utf-8"))
            _preserve_mode(tmp, dest)
        for dest, tmp, original in staged:
            os.replace(tmp, dest)
            replaced.append((dest, original))
    except OSError:
        for _dest, tmp, _original in staged:
            tmp.unlink(missing_ok=True)
        restore_errors: list[OSError] = []
        for dest, original in replaced:
            try:
                if original is None:
                    dest.unlink(missing_ok=True)
                else:
                    _atomic_write(dest, original)
            except OSError as restore_exc:
                restore_errors.append(restore_exc)
        if restore_errors:
            raise OSError(
                f"write failed and rollback incomplete ({restore_errors[0]})"
            ) from restore_errors[0]
        raise


@dataclass(frozen=True)
class AuditIssue:
    """One actionable consistency problem in a memory root."""

    code: str
    entry: str
    detail: str


_fcntl_loaded = False
_fcntl: Any = None
_msvcrt: Any = None


def _load_lock_backend() -> tuple[Any, Any]:
    global _fcntl_loaded, _fcntl, _msvcrt
    if not _fcntl_loaded:
        import importlib

        try:
            _fcntl = importlib.import_module("fcntl")
        except ImportError:  # pragma: no cover - Windows
            _fcntl = None
        try:
            _msvcrt = importlib.import_module("msvcrt")
        except ImportError:  # pragma: no cover - POSIX
            _msvcrt = None
        _fcntl_loaded = True
    return _fcntl, _msvcrt


@contextmanager
def _locked_root(root_path: Path, *, lock_name: str = LOCK_FILENAME):
    """Exclusive lock covering one memory root's read-validate-commit window.

    Index updates and paired entry/index saves replace ``MEMORY.md`` atomically,
    so it cannot be the lock target: ``os.replace`` would leave the flock on a
    replaced inode. A dedicated lock file stays put for the whole window.

    Unix uses ``fcntl.flock``; Windows uses ``msvcrt.locking`` on a 1-byte
    sidecar (same pattern as ``gptme.logmanager.eventlog``).
    """
    fcntl_mod, msvcrt_mod = _load_lock_backend()
    root_path.mkdir(parents=True, exist_ok=True)
    with open(root_path / lock_name, "a+b") as lock:
        if fcntl_mod is not None:
            fcntl_mod.flock(lock, fcntl_mod.LOCK_EX)
        elif msvcrt_mod is not None:  # pragma: no cover - Windows
            if lock.seek(0, os.SEEK_END) == 0:
                lock.write(b"\0")
                lock.flush()
            lock.seek(0)
            msvcrt_mod.locking(lock.fileno(), msvcrt_mod.LK_LOCK, 1)
        try:
            yield
        finally:
            if fcntl_mod is not None:
                fcntl_mod.flock(lock, fcntl_mod.LOCK_UN)
            elif msvcrt_mod is not None:  # pragma: no cover - Windows
                lock.seek(0)
                msvcrt_mod.locking(lock.fileno(), msvcrt_mod.LK_UNLCK, 1)


@contextmanager
def _locked_legacy_index(index_path: Path):
    """Lock the resolved target across rendering, publication and rollback.

    Different roots can share an index through symlinks. Its stable sidecar,
    rather than the replaced index inode or either root lock, serializes them.
    Callers acquire their root lock first; this lock never acquires a root lock.
    """
    target = index_path.resolve()
    with _locked_root(target.parent, lock_name=f".{target.name}.memory.lock"):
        yield target


def update_index_line(memory_dir: Path, entry: MemoryEntry) -> None:
    """Update a legacy pointer, or regenerate a policy-managed root's view.

    **Legacy root (no .memory-index.json)**: upserts a ``- [title](file) —
    description`` pointer in ``MEMORY.md`` for living entries, or removes the
    pointer for retired entries without rewriting unrelated index prose.

    **Policy-managed root**: regenerates the full selected view from
    ``.memory-index.json``.  Only the explicitly selected entries appear in the
    always-on index; ``entry`` is reflected only if its filename is already in
    the policy's ``selected`` list.  Direct-file writers that want their entry
    visible in the always-on view must add it to the policy first.  This is
    intentional: the policy is the authoritative selection list; appending
    unselected pointers would bypass its byte-budget guarantee.
    """
    from .policy import IndexPolicy

    with _locked_root(memory_dir):
        policy = IndexPolicy.read(memory_dir)
        if policy is None:
            _upsert_index_line(memory_dir, entry)
        else:
            store = MemoryStore([MemoryRoot("explicit", memory_dir)])
            text = store._render_with_policy(store.index_entries(), policy)
            _atomic_write(store.index_path(), text)


def _upsert_index_line(memory_dir: Path, entry: MemoryEntry) -> None:
    """Upsert a living entry's pointer, or remove a retired entry's pointer.

    This is the Claude Code convention: append a pointer line, never rewrite
    the whole index. It is what ``save`` does so a hand-curated index is never
    clobbered; full regeneration is the explicit ``index --write`` path.

    The file name is the key, so renaming an entry's title updates the same
    line instead of adding a duplicate. The caller holds the root lock; the
    target sidecar also serialises roots sharing a symlinked index.
    """
    with _locked_legacy_index(memory_dir / INDEX_FILENAME) as index_path:
        index_text = _legacy_index_text(index_path, entry)
        if index_text is not None:
            _atomic_write(index_path, index_text)


def _legacy_index_text(index_path: Path, entry: MemoryEntry) -> str | None:
    """Render one legacy pointer update without publishing it.

    Callers hold the root and resolved-target locks so reading the curated index
    and committing its replacement are serialized even when its inode changes.
    """
    try:
        content = index_path.read_text(encoding="utf-8")
    except FileNotFoundError:
        if not entry.is_living:
            return None
        content = ""
    line = entry.index_line()
    if not content and entry.is_living:
        return f"{INDEX_HEADER}\n\n{line}\n"
    matched = False
    updated = []
    for old_line in content.split("\n"):
        if _is_legacy_pointer(old_line, entry.filename):
            matched = True
            if entry.is_living:
                updated.append(line)
        else:
            updated.append(old_line)
    if matched or not entry.is_living:
        return "\n".join(updated)
    if not content.endswith("\n"):
        content += "\n"
    lines = content.split("\n")[:-1]
    if len(lines) < CC_INDEX_LINE_LIMIT:
        return content + line + "\n"
    # Appending would put the pointer past Claude Code's always-on window, so a
    # new memory would be invisible to the next CC session. Insert it at the top
    # of the first pointer list instead (or after the title when no pointer is
    # inside the window). Existing lines keep their order.
    position = next(
        (
            i
            for i, old_line in enumerate(lines[: CC_INDEX_LINE_LIMIT - 1])
            if _is_legacy_pointer(old_line, None)
        ),
        min(2, len(lines)),
    )
    logger.info(
        "MEMORY.md has %d lines; inserted %s at line %d so Claude Code still loads it",
        len(lines),
        entry.filename,
        position + 1,
    )
    lines.insert(position, line)
    return "\n".join(lines) + "\n"


def _is_legacy_pointer(line: str, filename: str | None) -> bool:
    """Match the leading pointer in linear time, including nested title brackets.

    ``filename=None`` matches a pointer to a local entry filename, not a
    checklist item or a link to a URL or another directory.
    """
    if not line.startswith("- ["):
        return False
    depth = 1
    escaped = False
    has_escape = False
    for pos in range(3, len(line)):
        char = line[pos]
        if escaped:
            escaped = False
            continue
        if char == "\\":
            escaped = True
            has_escape = True
            continue
        if char == "[":
            depth += 1
        elif char == "]":
            depth -= 1
            if depth == 0:
                # Stop at the outer title boundary; description links are not keys.
                if filename is None and not has_escape:
                    if not line.startswith("(", pos + 1):
                        return False
                    destination, separator, _ = line[pos + 2 :].partition(")")
                    return bool(separator) and _is_memory_filename(destination)
                if not has_escape and line.startswith("(", pos + 1):
                    return line.startswith(f"({filename})", pos + 1)
                break
    # index_line() writes raw titles, including unmatched or mixed escaped
    # brackets. Recover only an unambiguous destination at a record boundary.
    # A separator in the title/description can create multiple candidates; leave
    # those lines alone rather than overwrite another memory's pointer.
    candidates = []
    for fragment in line.split("](")[1:]:
        destination, separator, _ = fragment.partition(") — ")
        if separator:
            candidates.append(destination)
    if filename is None:
        return len(candidates) == 1 and _is_memory_filename(candidates[0])
    return candidates == [filename]


def _is_memory_filename(destination: str) -> bool:
    """Entry pointers name sibling Markdown files, not paths or URLs."""
    return re.fullmatch(r"[^/\\:?#()\s]+\.md", destination) is not None


class MemoryStore:
    """Reads union every root (nearest layer wins on name); writes target one scope."""

    def __init__(self, roots: Iterable[MemoryRoot]):
        self.roots = list(roots)
        self.errors: list[tuple[Path, str]] = []

    @classmethod
    def from_workspace(
        cls, workspace: Path | None = None, **kwargs: Any
    ) -> MemoryStore:
        return cls(resolve_roots(workspace, **kwargs))

    # -- reads -------------------------------------------------------------

    def root(self, scope: str | None) -> MemoryRoot:
        if scope is None:
            return default_write_root(self.roots)
        for r in self.roots:
            if r.scope == scope:
                return r
        available = ", ".join(r.scope for r in self.roots) or "none"
        raise KeyError(f"no memory root for scope {scope!r} (available: {available})")

    def _entries_from_roots(
        self,
        roots: Iterable[MemoryRoot],
        *,
        deduplicate: bool = True,
        include_body: bool = True,
        keywords_only: bool = False,
    ) -> list[MemoryEntry]:
        global _memory_cache_dirty
        self.errors = []
        seen: dict[str, MemoryEntry] = {}
        seen_names: set[str] = set()
        root_list = list(roots)
        use_cache = not include_body and _memory_cache_path() is not None
        if use_cache:
            _load_memory_cache()
        # Raw-text prefilter is safe when cache is disabled and no cross-root
        # shadowing can occur (single existing root).
        existing_roots = [r for r in root_list if r.path.is_dir()]
        raw_kw_prefilter = (
            keywords_only and not use_cache and deduplicate and len(existing_roots) == 1
        )
        cache_misses = 0

        for r in existing_roots:
            try:
                with os.scandir(r.path) as it:
                    md_entries = sorted(
                        (
                            de
                            for de in it
                            if de.name.endswith(".md")
                            and not de.name.upper().startswith("MEMORY")
                        ),
                        key=lambda de: de.name,
                    )
            except OSError:
                continue

            for de in md_entries:
                path_str = de.path
                path = Path(path_str)
                if use_cache:
                    try:
                        st = de.stat()
                    except OSError as e:
                        self.errors.append((path, str(e)))
                        continue
                    sig = (st.st_mtime_ns, st.st_size, st.st_dev, st.st_ino)
                    cached = _MEMORY_META_CACHE.get(path_str)
                    if cached is not None and cached[:4] == sig:
                        meta, err = cached[4], cached[5]
                        if meta is None:
                            self.errors.append((path, err or "parse error"))
                            continue
                        entry_name = meta["name"]
                        if deduplicate:
                            if entry_name in seen_names:
                                continue
                            seen_names.add(entry_name)
                        if keywords_only and not meta.get("keywords"):
                            continue
                        entry = _meta_dict_to_entry(meta, path=path, scope=r.scope)
                        key = entry_name if deduplicate else path_str
                        seen.setdefault(key, entry)
                        continue

                    # Cache miss: parse file and store metadata. Racily clean
                    # files (written within the timestamp granularity of now, or
                    # stamped in the future) are parsed but not cached: an
                    # in-place rewrite could keep (mtime, size, dev, ino) and the
                    # cached entry would hide the edit. Same rule as the lesson cache.
                    cacheable = (
                        os.path.isabs(path_str)
                        and st.st_mtime_ns <= time.time_ns() - _RACY_WINDOW_NS
                    )
                    try:
                        entry = parse_entry(path, scope=r.scope)
                    except (MemoryParseError, OSError, UnicodeDecodeError) as e:
                        self.errors.append((path, str(e)))
                        # Cache only content-determined failures. A permission
                        # fix changes ctime, not the signature, so a cached
                        # OSError would hide the entry until its content changed.
                        if cacheable and not isinstance(e, OSError):
                            _MEMORY_META_CACHE[path_str] = (*sig, None, str(e))
                            _memory_cache_dirty = True
                            cache_misses += 1
                        continue
                    if cacheable:
                        _MEMORY_META_CACHE[path_str] = (
                            *sig,
                            _entry_to_meta_dict(entry),
                            None,
                        )
                        _memory_cache_dirty = True
                        cache_misses += 1
                    if deduplicate:
                        if entry.name in seen_names:
                            continue
                        seen_names.add(entry.name)
                    if keywords_only and not entry.keywords:
                        continue
                    key = entry.name if deduplicate else path_str
                    seen.setdefault(key, entry)
                    continue

                if raw_kw_prefilter:
                    try:
                        text = path.read_text(encoding="utf-8")
                    except (OSError, UnicodeDecodeError) as e:
                        self.errors.append((path, str(e)))
                        continue
                    if not has_keywords_in_frontmatter(text):
                        continue
                    try:
                        entry = entry_from_text(text, path=path, scope=r.scope)
                    except MemoryParseError as e:
                        self.errors.append((path, str(e)))
                        continue
                    seen.setdefault(entry.name, entry)
                    continue

                try:
                    entry = parse_entry(path, scope=r.scope)
                except (MemoryParseError, OSError, UnicodeDecodeError) as e:
                    self.errors.append((path, str(e)))
                    continue
                # Layered retrieval shadows by name; a physical index must
                # retain every filename, including entries with duplicate names.
                key = entry.name if deduplicate else path_str
                seen.setdefault(key, entry)

        if cache_misses:
            _save_memory_cache()
        return list(seen.values())

    def entries(
        self,
        *,
        type: str | None = None,
        status: str | None = None,
        scope: str | None = None,
        include_body: bool = True,
        keywords_only: bool = False,
    ) -> list[MemoryEntry]:
        if scope is None:
            roots = self.roots
        else:
            roots = [r for r in self.roots if r.scope == scope]
        out = self._entries_from_roots(
            roots, include_body=include_body, keywords_only=keywords_only
        )
        if type is not None:
            out = [e for e in out if e.type == type]
        if status is not None:
            out = [e for e in out if e.status == status]
        return sorted(out, key=lambda e: e.name)

    def index_entries(self, scope: str | None = None) -> list[MemoryEntry]:
        """Entries that belong in the index of one physical root.

        ``entries(scope=...)`` unions every root with that scope name, which
        would put later-directory filenames into the first directory's
        ``MEMORY.md``. Index generation is always per-directory.

        Policy-managed roots reference entries by filename, so every physical
        file must appear even when two share the same ``name`` field
        (``deduplicate=False``).  Legacy roots keep the original deduplication
        behaviour to avoid emitting duplicate lines on upgrade.
        """
        from .policy import IndexPolicy

        root = self.root(scope)
        has_policy = IndexPolicy.read(root.path) is not None
        return self._entries_from_roots(
            [root], deduplicate=not has_policy, include_body=False
        )

    def get(self, name: str, scope: str | None = None) -> MemoryEntry | None:
        wanted = {name, slugify(name)}
        for e in self.entries(scope=scope):
            if e.name in wanted or e.path is not None and e.path.stem in wanted:
                return e
        return None

    # -- writes ------------------------------------------------------------

    def save(
        self,
        name: str,
        description: str,
        body: str | None = None,
        *,
        type: str | None = None,
        scope: str | None = None,
        title: str | None = None,
        metadata: dict[str, Any] | None = None,
        keywords: list[str] | None = None,
    ) -> Path:
        """Write an entry, preserving existing lifecycle and omitted metadata.

        A policy-managed root regenerates its selected view within the stored
        budget, committing entry and index together. New entries remain available
        to recall but are not selected automatically. Legacy roots upsert living
        pointers and remove retired pointers, preserving unrelated index prose
        and committing the curated index and the entry together as well.

        The root lock serialises this write against concurrent ``supersede`` and
        ``update_index_line`` calls. It stays valid across index inode replacement.
        """
        requested_name = name.strip()
        slug = slugify(name)
        if slug.upper().startswith("MEMORY"):
            raise ValueError(
                f"memory name {name!r} is reserved for memory indexes; "
                "choose a name that does not start with 'memory'"
            )
        from .policy import IndexPolicy

        root = self.root(scope)
        root.path.mkdir(parents=True, exist_ok=True)
        path = root.path / f"{slug}.md"
        with _locked_root(root.path):
            policy = IndexPolicy.read(root.path)
            if path.exists():
                previous = parse_entry(path, scope=root.scope, strict=True)
                existing_source = previous.metadata.get("source_name")
                # Allow updating via:
                # 1. the explicit canonical filename stem (requested_name == slug), or
                # 2. the same original name (case-insensitively, so case-only updates work).
                # Entries without a recorded source_name default to their canonical slug.
                effective_source = str(existing_source or slug)
                if (
                    requested_name != slug
                    and requested_name.casefold() != effective_source.casefold()
                ):
                    raise ValueError(
                        f"memory slug {slug!r} already exists for {effective_source!r}; "
                        f"cannot overwrite with distinct name {requested_name!r} "
                        f"(update it via {slug!r})"
                    )
            else:
                previous = MemoryEntry(name=slug, path=path, scope=root.scope)
            merged_metadata = {**previous.metadata, **(metadata or {})}
            if requested_name != slug:
                merged_metadata.setdefault("source_name", requested_name)
            entry = replace(
                previous,
                description=description.strip(),
                body=body if body is not None else previous.body,
                type=type if type is not None else previous.type,
                title=title if title is not None else previous.title,
                metadata=merged_metadata,
                keywords=keywords if keywords is not None else previous.keywords,
            )
            text = entry.to_markdown()
            entry = entry_from_text(text, path=path, scope=root.scope, strict=True)
            if policy is None:
                with _locked_legacy_index(self.index_path(scope)) as index_path:
                    index_text = _legacy_index_text(index_path, entry)
                    replacements = [(path, text)]
                    if index_text is not None:
                        replacements.append((index_path, index_text))
                    _commit_replacements(replacements)
            else:
                entries = [e for e in self.index_entries(scope) if e.path != path]
                entries.append(entry)
                index_text = self._render_with_policy(entries, policy)
                _commit_replacements(
                    [(path, text), (self.index_path(scope), index_text)]
                )
        logger.debug("saved memory %s to %s", entry.name, entry.path)
        return path

    def supersede(
        self, old_name: str, new_name: str, *, scope: str | None = None
    ) -> tuple[MemoryEntry, MemoryEntry]:
        """Mark ``old_name`` superseded by ``new_name`` and link both entries.

        Supersession is scoped to one root so a project memory can never mutate
        a same-named user memory. Strict parsing prevents the write from
        normalizing malformed frontmatter through the lenient read fallback.
        A root-scoped lock serializes concurrent supersedes so two replacements
        cannot both observe the same living entry and corrupt the links.
        """
        from .policy import POLICY_FILENAME, IndexPolicy

        root = self.root(scope)
        with _locked_root(root.path):
            policy = IndexPolicy.read(root.path)
            old = self.get(old_name, scope=root.scope)
            new = self.get(new_name, scope=root.scope)
            if old is None:
                raise KeyError(f"no memory entry named {old_name!r} in {root.scope}")
            if new is None:
                raise KeyError(f"no memory entry named {new_name!r} in {root.scope}")
            # Reject cross-root supersession: both entries must live in the locked root.
            assert old.path is not None and new.path is not None
            if old.path.parent != root.path:
                raise KeyError(
                    f"entry {old_name!r} lives in {old.path.parent}, not the locked root {root.path}"
                )
            if new.path.parent != root.path:
                raise KeyError(
                    f"entry {new_name!r} lives in {new.path.parent}, not the locked root {root.path}"
                )
            if old.path == new.path:
                raise ValueError("an entry cannot supersede itself")
            old_path, new_path = old.path, new.path
            old = parse_entry(old_path, scope=root.scope, strict=True)
            new = parse_entry(new_path, scope=root.scope, strict=True)
            if not new.is_living:
                raise ValueError(f"replacement entry {new.name!r} is not living")
            if not old.is_living and old.superseded_by != new.name:
                raise ValueError(f"entry {old.name!r} is not living")

            old = replace(old, status="superseded", superseded_by=new.name)
            new_supersedes = list(new.supersedes)
            if old.name not in new_supersedes:
                new_supersedes.append(old.name)
            new = replace(new, supersedes=new_supersedes)
            old_text = old.to_markdown()
            new_text = new.to_markdown()

            # Validate both complete serializations before the first write.
            old = entry_from_text(
                old_text, path=old_path, scope=root.scope, strict=True
            )
            new = entry_from_text(
                new_text, path=new_path, scope=root.scope, strict=True
            )

            updated_entries = []
            for entry in self.index_entries(root.scope):
                if entry.path == old_path:
                    updated_entries.append(old)
                elif entry.path == new_path:
                    updated_entries.append(new)
                else:
                    updated_entries.append(entry)
            seen_paths = {entry.path for entry in updated_entries}
            if old_path not in seen_paths:
                updated_entries.append(old)
            if new_path not in seen_paths:
                updated_entries.append(new)
            if policy is not None:
                policy = policy.supersede(old.filename, new.filename)
            index_text = self._render_with_policy(updated_entries, policy)
            replacements = [
                (old_path, old_text),
                (new_path, new_text),
            ]
            if policy is not None:
                replacements.append((root.path / POLICY_FILENAME, policy.to_json()))
            replacements.append((self.index_path(root.scope), index_text))
            _commit_replacements(replacements)
            return old, new

    def audit(self, *, scope: str | None = None) -> list[AuditIssue]:
        """Return parse and supersession consistency issues for one root."""
        root = self.root(scope)
        entries: dict[str, MemoryEntry] = {}
        issues: list[AuditIssue] = []
        if not root.path.is_dir():
            return issues
        for path in sorted(root.path.glob("*.md")):
            if is_index_file(path):
                continue
            try:
                entry = parse_entry(path, scope=root.scope, strict=True)
            except MemoryFrontmatterError as exc:
                issues.append(AuditIssue("invalid-yaml", path.name, str(exc)))
                continue
            except (MemoryParseError, OSError, UnicodeDecodeError) as exc:
                issues.append(AuditIssue("invalid-entry", path.name, str(exc)))
                continue
            if entry.name in entries:
                issues.append(
                    AuditIssue(
                        "duplicate-name",
                        path.name,
                        f"name {entry.name!r} is also used by {entries[entry.name].path}",
                    )
                )
                continue
            entries[entry.name] = entry

        for entry in entries.values():
            if entry.superseded_by:
                replacement = entries.get(entry.superseded_by)
                if replacement is None:
                    issues.append(
                        AuditIssue(
                            "dangling-superseded-by",
                            entry.name,
                            f"replacement {entry.superseded_by!r} does not exist",
                        )
                    )
                elif entry.name not in replacement.supersedes:
                    issues.append(
                        AuditIssue(
                            "asymmetric-supersession",
                            entry.name,
                            f"{entry.superseded_by!r} does not point back to this entry",
                        )
                    )
            for old_name in entry.supersedes:
                old = entries.get(old_name)
                if old is None:
                    issues.append(
                        AuditIssue(
                            "dangling-supersedes",
                            entry.name,
                            f"superseded entry {old_name!r} does not exist",
                        )
                    )
                elif old.superseded_by != entry.name:
                    issues.append(
                        AuditIssue(
                            "asymmetric-supersession",
                            entry.name,
                            f"{old_name!r} does not point back to this entry",
                        )
                    )
        return issues

    # -- index -------------------------------------------------------------

    @staticmethod
    def render_index(
        entries: Iterable[MemoryEntry], *, budget: int | None = None
    ) -> str:
        """Generate the always-on index: living entries grouped by type, one line each.

        ``budget`` caps the output in bytes. Entries that do not fit — including
        every later type group — are replaced by one trailing line naming how
        many were omitted. The marker is included in the cap, so the returned
        text never exceeds ``budget``.
        """
        if budget is not None and budget <= 0:
            raise ValueError(f"budget {budget} is too small for the index header")

        living = [e for e in entries if e.is_living]
        groups: dict[str, list[MemoryEntry]] = {}
        for e in living:
            groups.setdefault(e.type, []).append(e)
        order = [t for t in TYPE_ORDER if t in groups] + sorted(
            t for t in groups if t not in TYPE_ORDER
        )
        grouped: list[tuple[str, list[str]]] = [
            (
                f"## {t.capitalize()}",
                [e.index_line() for e in sorted(groups[t], key=lambda e: e.name)],
            )
            for t in order
        ]
        total = sum(len(lines) for _, lines in grouped)

        def build(n_entries: int) -> str:
            omitted = total - n_entries
            lines = [INDEX_HEADER, ""]
            remaining = n_entries
            for header, entry_lines in grouped:
                if remaining <= 0:
                    break
                take = min(len(entry_lines), remaining)
                lines.append(header)
                lines.extend(entry_lines[:take])
                lines.append("")
                remaining -= take
            while lines and lines[-1] == "":
                lines.pop()
            if omitted:
                lines.extend(
                    [
                        "",
                        f"- … {omitted} more entries omitted (budget {budget} bytes)",
                    ]
                )
            return "\n".join(lines) + "\n"

        if budget is None:
            return build(total)

        n = total
        while True:
            text = build(n)
            if len(text.encode()) <= budget:
                return text
            if n == 0:
                raise ValueError(f"budget {budget} is too small for the index header")
            n -= 1

    def _render_with_policy(
        self,
        entries: list[MemoryEntry],
        policy: IndexPolicy | None,
        *,
        budget: int | None = None,
    ) -> str:
        if policy is None:
            return self.render_index(entries, budget=budget)
        # Required selection is never truncated. A one-shot CLI budget may
        # tighten the stored cap, but cannot bypass it.
        limit = min(policy.budget, budget) if budget is not None else policy.budget
        text = self.render_index(policy.entries(entries))
        size = len(text.encode("utf-8"))
        if size > limit:
            raise ValueError(
                f"selected memory index needs {size} bytes, exceeds budget {limit}; "
                "shorten descriptions or revise .memory-index.json before writing"
            )
        return text

    def render_root_index(
        self, scope: str | None = None, *, budget: int | None = None
    ) -> str:
        """Render one root using its persistent selection and budget, if present.

        Falls back to an unlocked read on read-only roots: no concurrent writer
        can mutate a read-only root, so the TOCTOU race is not a concern there.
        """
        root_path = self.root(scope).path
        try:
            with _locked_root(root_path):
                return self._render_root_index(scope, budget=budget)
        except OSError:
            return self._render_root_index(scope, budget=budget)

    def _render_root_index(
        self, scope: str | None = None, *, budget: int | None = None
    ) -> str:
        """Caller holds the root lock across the entries/policy snapshot."""
        from .policy import IndexPolicy

        root = self.root(scope)
        return self._render_with_policy(
            self.index_entries(scope), IndexPolicy.read(root.path), budget=budget
        )

    def index_path(self, scope: str | None = None) -> Path:
        return self.root(scope).path / INDEX_FILENAME

    def write_index(
        self, scope: str | None = None, *, budget: int | None = None
    ) -> Path:
        root = self.root(scope)
        path = root.path / INDEX_FILENAME
        with _locked_root(root.path):
            text = self._render_root_index(scope, budget=budget)
            _atomic_write(path, text)
        return path

    def check_index(
        self, scope: str | None = None, *, budget: int | None = None
    ) -> bool:
        """True when the on-disk index equals the regenerated one byte for byte.

        Falls back to an unlocked read on read-only roots (same reasoning as
        ``render_root_index``).
        """
        path = self.root(scope).path / INDEX_FILENAME
        try:
            with _locked_root(path.parent):
                expected = self._render_root_index(scope, budget=budget)
                return path.is_file() and path.read_text(encoding="utf-8") == expected
        except OSError:
            expected = self._render_root_index(scope, budget=budget)
            return path.is_file() and path.read_text(encoding="utf-8") == expected
