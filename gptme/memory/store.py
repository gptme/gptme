"""Layered memory store: union reads across roots, scoped writes, index generation."""

from __future__ import annotations

import errno
import importlib
import logging
import os
import re
import stat
import sys
import unicodedata
from contextlib import contextmanager
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from collections.abc import Iterable
    from pathlib import Path

from .policy import POLICY_FILENAME, IndexPolicy
from .roots import (
    MemoryLookupError,
    MemoryRoot,
    default_write_root,
    resolve_roots,
)
from .schema import (
    TYPE_ORDER,
    MemoryEntry,
    MemoryFrontmatterError,
    MemoryParseError,
    entry_from_text,
    is_index_file,
    name_if_no_keywords,
    parse_entry,
    slugify,
)

logger = logging.getLogger(__name__)

INDEX_FILENAME = "MEMORY.md"
INDEX_HEADER = "# Persistent Memory"
# Claude Code loads only the first 200 lines of MEMORY.md into a new session.
CC_INDEX_LINE_LIMIT = 200
LOCK_FILENAME = ".memory.lock"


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


def _commit_replacements(
    pairs: list[tuple[Path, str]], *, delete: Path | None = None
) -> None:
    """Replace each destination with staged content; restore on failure.

    ``delete`` is removed last, so a file that cannot be deleted (open in
    another program on Windows) also restores the replaced destinations.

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
        if delete is not None:
            delete.unlink()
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


try:
    _fcntl: Any = importlib.import_module("fcntl")
except ImportError:  # pragma: no cover - Windows
    _fcntl = None

try:
    _msvcrt: Any = importlib.import_module("msvcrt")
except ImportError:  # pragma: no cover - POSIX
    _msvcrt = None


def _fold(name: str) -> str:
    """A name in comparison form: the same text in composed or decomposed spelling matches."""
    return unicodedata.normalize("NFC", name).casefold()


@contextmanager
def _locked_root(root_path: Path, *, lock_name: str = LOCK_FILENAME):
    """Exclusive lock covering one memory root's read-validate-commit window.

    Index updates and paired entry/index saves replace ``MEMORY.md`` atomically,
    so it cannot be the lock target: ``os.replace`` would leave the flock on a
    replaced inode. A dedicated lock file stays put for the whole window.

    Unix uses ``fcntl.flock``; Windows uses ``msvcrt.locking`` on a 1-byte
    sidecar (same pattern as ``gptme.logmanager.eventlog``).
    """
    root_path.mkdir(parents=True, exist_ok=True)
    lock_path = root_path / lock_name
    if lock_path.is_symlink():
        raise ValueError(f"memory lock {lock_path} must not be a symlink")
    with open(lock_path, "a+b") as lock:
        if _fcntl is not None:
            _fcntl.flock(lock, _fcntl.LOCK_EX)
        elif _msvcrt is not None:  # pragma: no cover - Windows
            if lock.seek(0, os.SEEK_END) == 0:
                lock.write(b"\0")
                lock.flush()
            lock.seek(0)
            _msvcrt.locking(lock.fileno(), _msvcrt.LK_LOCK, 1)
        try:
            yield
        finally:
            if _fcntl is not None:
                _fcntl.flock(lock, _fcntl.LOCK_UN)
            elif _msvcrt is not None:  # pragma: no cover - Windows
                lock.seek(0)
                _msvcrt.locking(lock.fileno(), _msvcrt.LK_UNLCK, 1)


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


def _refuse_links_out_of_project(root: MemoryRoot, *paths: Path) -> None:
    """Fail when a checked-in link would make a change touch a file outside the project.

    Changes follow a linked index, so that roots of the user's own can share one.
    In a project the link comes with the repository.
    """
    if root.scope != "project":
        return
    project = root.path.parent.resolve()
    for path in paths:
        if not path.resolve().is_relative_to(project):
            raise ValueError(f"{path} links to a file outside the project")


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


def _is_typed_path(wanted: str) -> bool:
    """Whether ``wanted`` is written as a path; "/" counts on Windows too."""
    return "/" in wanted or os.sep in wanted or wanted.startswith("~")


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
        raise MemoryLookupError(
            f"no memory root for scope {scope!r} (available: {available})"
        )

    def _entries_from_roots(
        self,
        roots: Iterable[MemoryRoot],
        *,
        deduplicate: bool = True,
        keyworded_only: bool = False,
    ) -> list[MemoryEntry]:
        self.errors = []
        # None: an entry without keywords, kept because it still shadows its name.
        seen: dict[str, MemoryEntry | None] = {}
        for r in roots:
            if not r.path.is_dir():
                continue
            for path in sorted(r.path.glob("*.md")):
                if is_index_file(path):
                    continue
                # A project entry that is a symlink out of the root would read
                # an arbitrary file into the prompt.
                if (
                    r.scope == "project"
                    and path.is_symlink()
                    and not path.resolve().is_relative_to(r.path.resolve())
                ):
                    continue
                try:
                    text = path.read_text(encoding="utf-8")
                    if keyworded_only and (name := name_if_no_keywords(text)):
                        seen.setdefault(name, None)
                        continue
                    entry = entry_from_text(text, path=path, scope=r.scope)
                except (MemoryParseError, OSError, UnicodeDecodeError) as e:
                    self.errors.append((path, str(e)))
                    continue
                # Layered retrieval shadows by name; a physical index must
                # retain every filename, including entries with duplicate names.
                key = entry.name if deduplicate else str(path)
                seen.setdefault(key, entry)
        return [e for e in seen.values() if e is not None]

    def keyworded_entries(self) -> list[MemoryEntry]:
        """Living entries with keywords, same as filtering ``entries()``.

        Runs on every prompt and tool call, where most entries have no keywords:
        those are recognised without parsing their YAML.
        """
        entries = self._entries_from_roots(self.roots, keyworded_only=True)
        return sorted(
            (e for e in entries if e.keywords and e.is_living), key=lambda e: e.name
        )

    def entries(
        self,
        *,
        type: str | None = None,
        status: str | None = None,
        scope: str | None = None,
    ) -> list[MemoryEntry]:
        if scope is None:
            roots = self.roots
        else:
            roots = [r for r in self.roots if r.scope == scope]
        out = self._entries_from_roots(roots)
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
        root = self.root(scope)
        has_policy = IndexPolicy.read(root.path) is not None
        return self._entries_from_roots([root], deduplicate=not has_policy)

    def get(self, name: str, scope: str | None = None) -> MemoryEntry | None:
        """The first entry whose name, slug or file stem matches ``name``, or None."""
        wanted = {name, slugify(name)}
        for e in self.entries(scope=scope):
            if e.name in wanted or e.path is not None and e.path.stem in wanted:
                return e
        # The name as typed: an older gptme kept only its ASCII letters.
        typed = _fold(name.strip())
        for e in self.entries(scope=scope):
            if _fold(str(e.metadata.get("source_name") or "")) == typed != "":
                return e
        return None

    # -- writes ------------------------------------------------------------

    def _existing_path(self, root: MemoryRoot, name: str, path: Path) -> Path:
        """The file an older gptme wrote for ``name`` when ``path`` is not there."""
        if path.exists():
            return path
        folded = _fold(name)
        matches = [
            e
            for e in self._entries_from_roots([root], deduplicate=False)
            if e.path is not None
            and _fold(str(e.metadata.get("source_name") or "")) == folded
        ]
        return matches[0].path if len(matches) == 1 and matches[0].path else path

    def destination(self, name: str, scope: str | None = None) -> Path:
        """The file a save of ``name`` writes, so a prompt can name the real one.

        Raises what the save would raise for the file already there, so nobody is
        asked to approve a save that is then refused.
        """
        root = self.root(scope)
        path = self._existing_path(
            root, name.strip(), root.path / f"{slugify(name)}.md"
        )
        if path.exists():
            self._replaceable_entry(root, name.strip(), path)
        return path

    @staticmethod
    def _replaceable_entry(root: MemoryRoot, name: str, path: Path) -> MemoryEntry:
        """The entry at ``path``, if a save of ``name`` may replace it.

        Allowed via the canonical filename stem, or via the same original name
        (case-insensitively, so case-only updates work). Entries without a
        recorded source_name default to their canonical slug.
        """
        previous = parse_entry(path, scope=root.scope, strict=True)
        slug = slugify(name)
        source = str(previous.metadata.get("source_name") or slug)
        if name != slug and _fold(name) != _fold(source):
            raise ValueError(
                f"memory slug {slug!r} already exists for {source!r}; "
                f"cannot overwrite with distinct name {name!r} "
                f"(update it via {slug!r})"
            )
        return previous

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
        if not any(c.isalnum() for c in name):
            raise ValueError(
                f"memory name {name!r} has no letters or digits; choose another name"
            )
        if slug.upper().startswith("MEMORY"):
            raise ValueError(
                f"memory name {name!r} is reserved for memory indexes; "
                "choose a name that does not start with 'memory'"
            )
        root = self.root(scope)
        root.path.mkdir(parents=True, exist_ok=True)
        path = root.path / f"{slug}.md"
        _refuse_links_out_of_project(root, path, self.index_path(scope))
        with _locked_root(root.path):
            policy = IndexPolicy.read(root.path)
            path = self._existing_path(root, requested_name, path)
            if path.exists():
                previous = self._replaceable_entry(root, requested_name, path)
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
        root = self.root(scope)
        with _locked_root(root.path):
            policy = IndexPolicy.read(root.path)
            old = self.get(old_name, scope=root.scope)
            new = self.get(new_name, scope=root.scope)
            if old is None:
                raise MemoryLookupError(
                    f"no memory entry named {old_name!r} in {root.scope}"
                )
            if new is None:
                raise MemoryLookupError(
                    f"no memory entry named {new_name!r} in {root.scope}"
                )
            # Reject cross-root supersession: both entries must live in the locked root.
            assert old.path is not None and new.path is not None
            if old.path.parent != root.path:
                raise MemoryLookupError(
                    f"entry {old_name!r} lives in {old.path.parent}, not the locked root {root.path}"
                )
            if new.path.parent != root.path:
                raise MemoryLookupError(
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

    def find_exact(self, name: str, *, scope: str | None = None) -> MemoryEntry:
        """The one entry ``name`` stands for, for changes that can't be undone.

        Unlike :meth:`get`, a name that only shares its slug with an entry does
        not match ("C# tips" is not "C++ tips"), and a name that several files
        use is refused. The path of the file always works as ``name``, its file
        name too when only one root has it.
        """
        if scope is not None:
            self.root(scope)  # an unknown scope is an error, not "not found"
        wanted = name.strip()
        wanted_folded = _fold(wanted)
        # A typed path may be relative or start with "~"; entry paths are absolute.
        as_path = None
        if _is_typed_path(wanted):
            as_path = os.path.realpath(os.path.expanduser(wanted))
        found: list[MemoryEntry] = []
        roots = [r for r in self.roots if scope in (None, r.scope)]
        for e in self._entries_from_roots(roots, deduplicate=False):
            source = str(e.metadata.get("source_name") or "")
            if (
                wanted_folded == _fold(e.name)
                or (
                    e.path is not None
                    and (
                        wanted in (e.path.stem, e.path.name, str(e.path))
                        or (as_path is not None and os.path.realpath(e.path) == as_path)
                    )
                )
                or (wanted_folded and wanted_folded == _fold(source))
            ):
                found.append(e)
        if len(found) > 1:
            where = ", ".join(f"{e.path} ({e.scope})" for e in found)
            raise ValueError(
                f"{name!r} names {len(found)} memories, "
                f"pass the path of one instead: {where}"
            )
        if not found:
            similar = self.get(name, scope=scope)
            hint = f"; did you mean {similar.name!r}?" if similar else ""
            raise ValueError(f"no memory entry named {name!r}{hint}")
        return found[0]

    def delete(self, entry: MemoryEntry) -> None:
        """Remove an entry's file, its index line and its place in the policy.

        ``entry`` is what the user was shown: a file that changed since then is
        left alone. An entry that replaced others stays until those are deleted:
        without it they would point nowhere, and their outdated text would look
        current.
        """
        path = entry.path
        root = next((r for r in self.roots if path and r.path == path.parent), None)
        if path is None or root is None:
            raise ValueError(f"memory {entry.name!r} is not in this store")
        _refuse_links_out_of_project(root, root.path / INDEX_FILENAME)
        with _locked_root(root.path):
            entries = self._entries_from_roots([root], deduplicate=False)
            if entry not in entries:
                raise ValueError(
                    f"{path} changed since it was read, nothing deleted; try again"
                )
            others = [e for e in entries if e.path != path]
            twins = [e for e in others if e.name == entry.name]
            replaced = [e.name for e in others if e.superseded_by == entry.name]
            # A file of the same name takes over only if it lists what this one replaced.
            if replaced and not any(set(replaced) <= set(e.supersedes) for e in twins):
                raise ValueError(
                    f"{entry.name!r} replaced {', '.join(map(repr, replaced))}; "
                    "delete the replaced memory first"
                )
            replacements: list[tuple[Path, str]] = []
            for i, other in enumerate(others):
                if entry.name not in other.supersedes or other.path is None:
                    continue
                # The claim stays only if a remaining namesake points back to it.
                if any(t.superseded_by == other.name for t in twins):
                    continue
                other = parse_entry(other.path, scope=root.scope, strict=True)
                kept = [n for n in other.supersedes if n != entry.name]
                others[i] = other = replace(other, supersedes=kept)
                assert other.path is not None
                replacements.append((other.path, other.to_markdown()))
            policy = IndexPolicy.read(root.path)
            if policy is None:
                with _locked_legacy_index(root.path / INDEX_FILENAME) as index_path:
                    index_text = _legacy_index_text(
                        index_path, replace(entry, status="historical")
                    )
                    if index_text is not None:
                        replacements.append((index_path, index_text))
                    _commit_replacements(replacements, delete=path)
            else:
                policy = policy.without(path.name)
                replacements.append((root.path / POLICY_FILENAME, policy.to_json()))
                index_text = self._render_with_policy(others, policy)
                replacements.append((root.path / INDEX_FILENAME, index_text))
                _commit_replacements(replacements, delete=path)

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

        A missing index is also fine while the root holds no memory files.

        Falls back to an unlocked read on read-only roots (same reasoning as
        ``render_root_index``).
        """
        path = self.root(scope).path / INDEX_FILENAME

        def matches() -> bool:
            expected = self._render_root_index(scope, budget=budget)
            if not path.exists():
                return not any(path.parent.glob("*.md"))
            return path.is_file() and path.read_text(encoding="utf-8") == expected

        try:
            with _locked_root(path.parent):
                return matches()
        except OSError:
            return matches()
