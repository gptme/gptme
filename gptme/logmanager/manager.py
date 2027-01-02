"""Core log management: Log data structure, LogManager orchestrator, and message processing.

Log is an immutable wrapper around a list of Messages with JSON serialization.
LogManager handles conversation persistence, branching, views, and file locking.
"""

import atexit
import errno
import hashlib
import importlib
import itertools
import json
import logging
import os
import shutil
import stat
import textwrap
import threading
import time
import weakref
from typing import Any

try:
    fcntl: Any = importlib.import_module("fcntl")
except ImportError:
    fcntl = None

_msvcrt: Any = None
if os.name == "nt":
    try:
        import msvcrt as _msvcrt
    except ImportError:
        pass
from collections import Counter
from collections.abc import Callable, Generator, Iterable, Iterator, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field, fields, replace
from datetime import datetime, timezone
from difflib import SequenceMatcher
from io import BytesIO, FileIO, TextIOWrapper
from itertools import islice, zip_longest
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory
from typing import (
    Literal,
    TextIO,
    TypeAlias,
)

from dateutil.parser import isoparse
from rich import print
from rich.markup import escape

from ..config import ChatConfig
from ..dirs import get_logs_dir
from ..message import (
    Message,
    _migrate_metadata,
    attachment_hash_key,
    is_other_run_msg,
    len_tokens,
    print_msg,
)
from ..tools import ToolUse
from ..util import resolve_path
from ..util.clock import isoformat_with_offset
from ..util.content import is_message_command
from ..util.context import enrich_messages_with_context
from ..util.conversation_ids import conversation_id_error, validate_conversation_id
from ..util.env_flag import env_flag
from ..util.generate_name import display_name_from_id
from ..util.reduce import (
    _drop_orphaned_tool_pairs,
    limit_log,
)
from ..util.terminal import strip_escape_sequences
from ..util.uri import URI
from . import eventlog
from .durability import existing_parent, sync_directories, sync_directory
from .lazy import LazyLogs, RawTranscript

PathLike: TypeAlias = str | Path

logger = logging.getLogger(__name__)

RoleLiteral = Literal["user", "assistant", "system"]


class UnreadableConversationError(ValueError):
    """An existing nonempty conversation contains no usable messages."""

    def __init__(self, logfile: Path) -> None:
        super().__init__(
            f"No valid messages in '{logfile}'. "
            "The transcript was left unchanged. "
            "Restore a readable copy or start a new conversation."
        )


@dataclass
class _WindowsLockState:
    fd: FileIO
    refcount: int = 1


# Share one OS lock across same-process managers until the final user releases it.
# Required on Windows (a second handle cannot read the locked byte) and POSIX
# (closing the first owner must not leave a reused manager unprotected).
_windows_lock_owners_guard = threading.Lock()
_windows_lock_owners: dict[Path, _WindowsLockState] = {}


def _reset_lock_owners_after_fork() -> None:
    """Discard inherited ownership without unlocking the parent's descriptions."""
    global _windows_lock_owners_guard, _windows_lock_owners
    # A vanished parent thread may have held the old guard. Never acquire it.
    inherited = _windows_lock_owners
    _windows_lock_owners_guard = threading.Lock()
    _windows_lock_owners = {}
    for state in inherited.values():
        # FileIO is unbuffered: no inherited buffered-I/O mutex to wait for.
        # Close only: LOCK_UN would also release the parent's lock.
        try:
            state.fd.close()
        except OSError:
            pass  # Already closed; logging may itself use inherited thread locks.


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_reset_lock_owners_after_fork)

# Managers to unlock at exit. Weak on purpose: an exit callback per manager
# would keep each one, its whole log and its lock alive until the process ends.
# A manager's lock file, its open descriptor and its key in the owner registry
_LockState = tuple[Path | None, FileIO | None, Path | None]
_lock_holders: "weakref.WeakSet[LogManager]" = weakref.WeakSet()


@atexit.register
def _release_locks_at_exit() -> None:
    for manager in list(_lock_holders):
        manager._release_lock()


# Field names accepted by Message.__init__, used to drop unknown keys when
# reading stored logs (forward-compatibility with logs from newer versions).
_MESSAGE_FIELD_NAMES = frozenset(
    f.name
    for f in fields(Message)
    if f.name not in ("unknown_fields", "_unknown_fields_content")
)


def workspace_for_logdir(logdir: Path) -> Path:
    """Workspace of the conversation in *logdir*, read without loading its log."""
    ws = logdir / "workspace"
    if ws.is_symlink() or ws.exists():
        return ws.resolve()
    # Fallback: if symlink creation failed (e.g. Windows without symlink privileges),
    # retrieve the canonical workspace from the saved chat config.
    try:
        from ..config.chat import ChatConfig

        return ChatConfig.from_logdir(logdir).workspace
    except Exception:
        return ws.resolve()


def conversation_name_error(value: str) -> str | None:
    """Return a validation error for unsafe conversation names, if any."""
    return conversation_id_error(value)


def _unchanged_since_persisted(log: "Log", path: Path) -> bool:
    """Whether *log* is locally unchanged since loading or writing *path*.

    Such a log has nothing of ours to persist. Another manager may have
    appended to the file since, and a full rewrite triggered by the disk-size
    drift in :py:meth:`Log._can_append` would silently drop those messages.
    """
    baseline = log.loaded if log.loaded is not None else log.persisted
    return (
        log.persisted_path is not None
        and path.exists()
        and log.persisted_path == path.resolve()
        and log.persisted_size is not None
        and not log._truncated_in_place(path)
        and len(baseline) == len(log)
        and all(old is new for old, new in zip(baseline, log))
    )


def _jsonl_ends_with_newline(output: Path) -> bool:
    """True when ``output`` exists and its last byte is a newline."""
    try:
        with output.open("rb") as file:
            file.seek(-1, os.SEEK_END)
            return file.read(1) == b"\n"
    except OSError:
        return False


def _append_payload_if_size(
    output: Path,
    payload: str | bytes,
    expected_size: int,
    expected_file_id: tuple[int, int] | None = None,
    *,
    on_write: Callable[[int, int, tuple[int, int]], None] | None = None,
) -> tuple[Literal["ok", "mismatch", "raced"], int, tuple[int, int] | None]:
    """Append only to the expected inode and size, without writing on mismatch.

    The undo retry supplies bytes to make a single unbuffered append. Its
    observer receives the actual byte count and end offset from this file
    description before fstat or close can raise. A short write leaves only
    the prefix acknowledged by that syscall; there is no implicit flush.
    """
    with (
        open(output, "ab", buffering=0)
        if isinstance(payload, bytes)
        else open(output, "a", encoding="utf-8")
    ) as file:
        info = os.fstat(file.fileno())
        size_now = info.st_size
        file_id = (info.st_dev, info.st_ino)
        if size_now != expected_size or (
            expected_file_id is not None and file_id != expected_file_id
        ):
            return "mismatch", size_now, file_id
        if isinstance(payload, bytes):
            count = os.write(file.fileno(), payload)
            if count and on_write is not None:
                on_write(count, os.lseek(file.fileno(), 0, os.SEEK_CUR), file_id)
            if count != len(payload):
                raise OSError(errno.EIO, "short transcript append", output)
            payload_size = len(payload)
        else:
            file.write(payload)  # type: ignore[arg-type]
            file.flush()
            payload_size = _text_append_bytes(payload)
        size_after = os.fstat(file.fileno()).st_size
    if size_after != expected_size + payload_size:
        return "raced", size_after, file_id
    return "ok", size_after, file_id


def _log_from_disk(log: "Log", output: Path) -> "Log":
    """Acknowledge ``log`` as the messages actually stored in ``output``."""
    disk = Log.read_jsonl(output)
    return log.replace(
        loaded=None,
        messages=list(disk.messages),
        persisted=tuple(disk.messages),
        persisted_path=output.resolve(),
        persisted_size=disk.persisted_size,
        persisted_file_id=disk.persisted_file_id,
        _retry=_TranscriptRetry(),
    )


def _encoded_append(payload: str) -> bytes:
    """Bytes text-mode ``open(..., "a")`` writes for ``payload``.

    The default newline translation expands each line feed to ``os.linesep``.
    ``json.dumps`` escapes every other control character, so the separators
    added after each JSON object are the only ones that expand.
    """
    raw = payload.encode("utf-8")
    linesep = os.linesep.encode("utf-8")
    if linesep != b"\n":
        raw = raw.replace(b"\n", linesep)
    return raw


def _text_append_bytes(payload: str) -> int:
    return len(_encoded_append(payload))


def _append_covers_foreign_bytes(
    cursor: int | None, written_size: int, payload: str
) -> bool:
    """Whether this inode holds bytes besides the cursor and this append.

    A writer that appends between ``_can_append`` and ``open("a")`` extends
    the same file. ``fstat`` after our write then covers that line, and
    storing it as the cursor would let a later undo or edit rewrite it away.
    """
    expected = 0 if cursor is None else cursor
    return written_size - _text_append_bytes(payload) != expected


def _jsonl_row_fingerprint(row: str) -> bytes:
    """Compare complete serialized rows independent of JSON object key order."""
    normalized = json.dumps(json.loads(row), sort_keys=True)
    return hashlib.sha256(normalized.encode("utf-8")).digest()


@dataclass(frozen=True)
class _RetryFragment:
    file_id: tuple[int, int]
    start: int
    pending_offset: int
    row: bytes
    size: int


@dataclass
class _UndoRebase:
    """Fingerprint of the exact JSONL prefix replaced before a failed sync."""

    rows: int
    saved_pending: int
    digest: bytes
    # Pending offsets whose guarded writes published complete rows.
    emitted: dict[int, bytes] = field(default_factory=dict)
    fragment: _RetryFragment | None = None
    # A published local edit may have inserted/deleted rows before a foreign tail.
    edited: tuple[Message, ...] | None = None
    local_positions: tuple[int, ...] = ()
    emitted_messages: dict[int, Message] = field(default_factory=dict)
    emitted_starts: dict[int, int] = field(default_factory=dict)


# How long startup waits for a short-lived holder of our released lock.
_FOREIGN_LOCK_HOLDER_TIMEOUT = 2.0

#: A `.lineage` sidecar names the snapshots an edit is derived from: each entry
#: is a 64-char hex id plus a separator, so the read budget below covers
#: `_LINEAGE_MAX_PARENTS` entries (~65 KiB). Bounding the file bounds the cost of
#: an edit on a transcript with a very long concurrent tail.
_LINEAGE_MAX_PARENTS = 1000
_LINEAGE_MARKER_READ = 65 * _LINEAGE_MAX_PARENTS + 128


def _disk_snapshot(
    merged: "_MergedSnapshot", raw: bytes, target: Path
) -> "_MergedSnapshot":
    """The merged snapshot as the file actually holds it.

    ``merged.messages`` mixes our in-memory prefix, taken before load-time
    attachment migration, with rows read from disk. A writer that appended
    publishes the migrated rows and fingerprints those, so naming our copy would
    miss its cursor. Re-parse the bytes instead.
    """
    try:
        mtime = datetime.fromtimestamp(target.stat().st_mtime, tz=timezone.utc)
    except OSError:
        return merged
    disk = [
        msg
        for line in raw.decode("utf-8", "replace").split("\n")
        if (msg := _parse_jsonl_message(line, target, mtime)) is not None
    ]
    if len(disk) != len(merged.messages):
        return merged
    return _MergedSnapshot(merged.file_id, merged.size, tuple(disk))


@dataclass(frozen=True)
class _MergedSnapshot:
    """The on-disk transcript a local edit was merged with (persisted + tail)."""

    file_id: tuple[int, int] | None
    size: int | None
    messages: tuple[Message, ...]


def _snapshot_id(
    file_id: tuple[int, int] | None, size: int | None, messages: Sequence[Message]
) -> str:
    """Identify an exact persisted snapshot, before attachment migration.

    Timestamps are excluded: a row written before transcripts carried a
    ``timestamp`` field gets the file mtime at read time, so two readers of the
    same bytes derive different timestamps for it. Including them made a stale
    writer's cursor unmatchable on legacy transcripts, and its next append
    reverted the edit. The byte size, inode and every other row field still
    pin the snapshot.
    """
    digest = hashlib.sha256()
    digest.update(str((file_id, size)).encode())
    for msg in messages:
        row = msg.to_dict()
        row.pop("timestamp", None)
        digest.update(json.dumps(row, sort_keys=True).encode())
    return digest.hexdigest()


@dataclass
class _TranscriptRetry:
    """Shared by pending messages until the next persisted cursor is created."""

    undo_rebased: _UndoRebase | None = None


@dataclass(frozen=True, repr=False)
class Log:
    messages: list[Message] = field(default_factory=list)
    # The exact message objects last written to ``persisted_path``. Compared by
    # identity, not count: an in-place edit of an already-persisted message
    # (``messages[i] = msg.replace(...)``) keeps the count but must still force
    # a full rewrite, or the edit would never reach disk. The path prevents a
    # cursor recorded for conversation.jsonl from being reused for a branch or
    # view file containing different bytes.
    persisted: tuple[Message, ...] = field(default=(), compare=False, repr=False)
    persisted_path: Path | None = field(default=None, compare=False, repr=False)
    persisted_size: int | None = field(default=None, compare=False, repr=False)
    # Atomic undo/edit replaces the inode; only repair shrinkage of the same
    # file, not a newer writer's intentionally shorter history.
    persisted_file_id: tuple[int, int] | None = field(
        default=None, compare=False, repr=False
    )
    # In-memory baseline after load-time attachment snapshotting. Unlike
    # persisted, these objects may contain hashes not yet present on disk.
    loaded: tuple[Message, ...] | None = field(default=None, compare=False, repr=False)
    _retry: _TranscriptRetry = field(
        default_factory=_TranscriptRetry, compare=False, repr=False
    )

    def __getitem__(self, key):
        return self.messages[key]

    def __len__(self) -> int:
        return len(self.messages)

    def len_tokens(self, model: str) -> int:
        return len_tokens(self.messages, model)

    def __iter__(self) -> Generator[Message, None, None]:
        yield from self.messages

    def __repr__(self) -> str:
        return f"Log(messages=<{len(self.messages)} msgs>)"

    @property
    def persisted_messages(self) -> int:
        """Number of messages known to be on disk already."""
        return len(self.persisted)

    def replace(self, **kwargs) -> "Log":
        return replace(self, **kwargs)

    def append(self, msg: Message) -> "Log":
        return self.replace(messages=self.messages + [msg])

    def pop(self) -> "Log":
        return self.replace(messages=self.messages[:-1])

    @classmethod
    def read_jsonl(
        cls, path: PathLike, limit=None, *, raw: RawTranscript | None = None
    ) -> "Log":
        output = Path(path).resolve()
        snapshot: list[os.stat_result] = []
        gen: Iterator[Message] = _gen_read_jsonl(output, snapshot=snapshot, raw=raw)
        if limit:
            gen = islice(gen, limit)
        messages = list(gen)
        info = snapshot[0]
        return Log(
            messages,
            persisted=tuple(messages),
            persisted_path=output,
            persisted_size=info.st_size,
            persisted_file_id=(info.st_dev, info.st_ino),
        )

    def _replaced(self, info: os.stat_result) -> bool:
        return (
            self.persisted_file_id is not None
            and (info.st_dev, info.st_ino) != self.persisted_file_id
        )

    def _truncated_in_place(self, output: Path) -> bool:
        info = output.stat()
        return (
            self.persisted_size is not None
            and info.st_size < self.persisted_size
            and not self._replaced(info)
        )

    def _can_append(self, output: Path) -> bool:
        """Whether the persisted prefix is still intact, so we may append.

        Requires every already-written message to still be the *same object* at
        the same index.  Callers that edit history in place replace the list
        entry with a new ``Message`` (dataclasses are frozen), so identity
        catches truncation, reordering, and in-place edits alike.
        """
        target = output.resolve()
        if self.persisted_path != target:
            return False
        prefix = self.persisted
        if len(prefix) > len(self.messages):
            return False
        if not prefix:
            if not output.exists():
                return True
            # A zero-byte file we loaded (cursor at offset 0) is still safe to
            # append to while it stays empty. Anything else would duplicate
            # existing lines.
            try:
                return self.persisted_size == 0 and output.stat().st_size == 0
            except OSError:
                return False
        try:
            if (
                self.persisted_size is None
                or output.stat().st_size != self.persisted_size
            ):
                return False
            with output.open("rb") as file:
                # An edit can replace the inode without changing byte length.
                if self._replaced(os.fstat(file.fileno())):
                    return False
                # Two edits can restore both size and inode. Only a marker
                # covering at least our prefix can belong to that chain.
                marker = target.with_name(target.name + ".lineage")
                if marker.is_file():
                    try:
                        with marker.open("rb") as stream:
                            rows = int(stream.read(32).split(b":", 1)[0])
                    except (OSError, ValueError):
                        rows = 0
                    if rows >= len(prefix):
                        edited = self._undone_prefix(output)
                        # Edits may also return to the original content. Let
                        # that cursor append without rebasing forever.
                        if edited is not None and [m.to_dict() for m in edited] != [
                            m.to_dict() for m in prefix
                        ]:
                            return False
                file.seek(-1, os.SEEK_END)
                if file.read(1) != b"\n":
                    return False
        except OSError:
            return False
        return all(old is new for old, new in zip(prefix, self.messages))

    def _local_suffix_start(self) -> int:
        """Only an intact history has a separable suffix of pending appends."""
        baseline = self.loaded if self.loaded is not None else self.persisted
        # An insertion can shift old rows past the original cursor. Keep the
        # entire edited snapshot together, ahead of any concurrent tail.
        if any(old is not new for old, new in zip(baseline, self.messages)):
            return len(self.messages)
        return min(len(self.persisted), len(self.messages))

    def _concurrent_tail(
        self, output: Path
    ) -> tuple[int, tuple[Message, ...], int | None, tuple[int, int] | None]:
        """Foreign messages appended since our persisted snapshot.

        Returns ``(skipped, tail, read_size, read_file_id)``. ``skipped`` counts our own new
        messages that already form the leading run of the on-disk extension (a
        retry whose cursor did not advance). ``tail`` is the rest: another
        writer's messages, which must stay where they were written.
        ``read_size`` is the file size ``Log.read_jsonl`` recorded for that
        snapshot, or ``None`` when there is no tail. An append must fstat its
        own fd and skip the write when the file is no longer that size: a line
        written after the read is on disk but not in ``tail``. ``read_file_id``
        is the ``(st_dev, st_ino)`` of that snapshot; the append also skips the
        write when its fd is another inode, since a same-size replacement
        passes the size check.

        An append-mode writer that loaded an earlier copy must not drop
        messages that landed on disk while it was working. When the file is a
        strict extension of our persisted prefix, that extension stays in
        place and our not-yet-written messages go after it. Putting them first
        reorders the file, so the other writer's next append sees a mismatched
        prefix and deletes the message. Truncation, in-place edits or a
        different destination are not appends and keep rewrite semantics.
        """
        if self.persisted_path != output.resolve():
            return 0, (), None, None
        # With nothing persisted, only a zero-byte cursor proves the whole file
        # is another writer's tail; otherwise it may be rows we failed to read.
        if not self.persisted and self.persisted_size != 0:
            return 0, (), None, None
        try:
            if (
                self.persisted_size is None
                or output.stat().st_size <= self.persisted_size
            ):
                return 0, (), None, None
            on_disk_log = Log.read_jsonl(output)
            on_disk = on_disk_log.messages
            read_size = on_disk_log.persisted_size
            read_file_id = on_disk_log.persisted_file_id
        except (OSError, ValueError):
            return 0, (), None, None
        if len(on_disk) <= len(self.persisted):
            return 0, (), None, None
        if any(old != new for old, new in zip(self.persisted, on_disk)):
            return 0, (), None, None
        tail = on_disk[len(self.persisted) :]
        # A failed write can leave our *own* new messages on disk while the
        # caller keeps its old cursor: a complete appended line flushed before
        # an error, or a rewrite whose ``os.replace`` succeeded before
        # ``sync_directory`` failed. Skip that leading run so a retry does not
        # merge our own messages back as somebody else's tail.
        # Compare what each message serializes to, not ``Message.__eq__`` (role
        # and content only): another writer's identical "continue" differs by
        # timestamp or attachments and must survive.
        own_new = self.messages[self._local_suffix_start() :]
        skipped = 0
        while (
            skipped < len(tail)
            and skipped < len(own_new)
            and tail[skipped].to_dict()
            == json.loads(json.dumps(own_new[skipped].to_dict()))
        ):
            skipped += 1
        return skipped, tuple(tail[skipped:]), read_size, read_file_id

    def _edit_parent(self) -> str:
        """Identify the exact persisted snapshot, before attachment migration."""
        return _snapshot_id(self.persisted_file_id, self.persisted_size, self.persisted)

    @staticmethod
    def _edit_ancestors(marker: Path, raw: bytes) -> list[bytes]:
        """Accept ancestry only for the exact published prefix, allowing later appends."""
        try:
            with marker.open("rb") as stream:
                count, digest, *parents = stream.read(_LINEAGE_MARKER_READ).split(b":")
            rows = int(count)
        except (OSError, ValueError):
            return []
        lines = raw.splitlines(keepends=True)
        if not 0 < rows <= len(lines):
            return []
        if hashlib.sha256(b"".join(lines[:rows])).hexdigest().encode() != digest:
            return []
        return [p for p in parents if len(p) == 64]

    def _tail_cursors(
        self, merged: "_MergedSnapshot", raw: bytes, target: Path
    ) -> list[bytes]:
        """Snapshot ids at each row boundary strictly inside the foreign tail."""
        # Blank lines count toward the byte offset but are not rows. A line
        # holding only a BOM is blank to `_parse_jsonl_message`, which strips
        # it first, so strip it here too or the row counts disagree.
        ends: list[int] = []
        lines: list[bytes] = []
        offset = 0
        for line in raw.splitlines(keepends=True):
            offset += len(line)
            if line.removeprefix(b"\xef\xbb\xbf").strip():
                ends.append(offset)
                lines.append(line)
        # Accepted-message count after each row. The reader skips unparsable
        # rows (hand-edit typo, wrong field type), so they are not in
        # `merged.messages`; a writer that loaded the file after one holds
        # the byte size past it, paired with the messages accepted so far.
        # Keep every row boundary, or lineage is lost and a stale writer's
        # append reverts the edit.
        accepted = list(range(1, len(ends) + 1))
        if len(ends) != len(merged.messages):
            mtime = datetime.fromtimestamp(0, tz=timezone.utc)
            accepted = []
            count = 0
            for line in lines:
                if (
                    _parse_jsonl_message(line.decode("utf-8", "replace"), target, mtime)
                    is not None
                ):
                    count += 1
                accepted.append(count)
            if count != len(merged.messages):
                return []
        ids = [
            _snapshot_id(merged.file_id, end, merged.messages[:k]).encode()
            for end, k in list(zip(ends, accepted, strict=True))[:-1]
            if k > len(self.persisted)
            or (k == len(self.persisted) and end > (self.persisted_size or 0))
        ]
        # Every writer that contributed to the tail holds one of these boundaries
        # as its cursor, so dropping one can let that writer's stale append win.
        # Keep the first and last halves if a tail somehow exceeds the cap: the
        # earliest writer is the stalest and the most likely to append next.
        if len(ids) > _LINEAGE_MAX_PARENTS:
            half = _LINEAGE_MAX_PARENTS // 2
            ids = ids[:half] + ids[-half:]
        return ids

    def _record_edit(
        self, target: Path, child: bytes, merged: "_MergedSnapshot | None" = None
    ) -> None:
        # Publish before the transcript. A failed replace leaves a harmless
        # marker: readers require both the original snapshot and the new bytes.
        marker = target.with_name(target.name + ".lineage")
        rows = len(self.persisted)
        parents = [self._edit_parent().encode()]
        file_id, size = self.persisted_file_id, self.persisted_size
        raw: bytes | None = None
        if merged is not None:
            # The edit was merged with another writer's tail. That writer holds
            # the merged snapshot as its cursor, so name it as a parent too.
            rows = len(merged.messages)
            file_id, size = merged.file_id, merged.size
        # Bound the sidecar to the last 32 edits. Only inherit from the
        # transcript we actually loaded, never from an unrelated replacement.
        if merged is not None or marker.is_file():
            with target.open("rb") as stream:
                info = os.fstat(stream.fileno())
                if (info.st_dev, info.st_ino) == file_id and info.st_size == size:
                    raw = stream.read()
        if raw is not None:
            if merged is not None:
                # Fingerprint the merged snapshot exactly as the file holds it:
                # our in-memory prefix predates load-time attachment migration,
                # while the other writer's cursor covers the migrated rows.
                merged = _disk_snapshot(merged, raw, target)
                parents.insert(
                    0,
                    _snapshot_id(merged.file_id, merged.size, merged.messages).encode(),
                )
                # Several writers may have produced the tail. Each one holds the
                # file up to its own last row as a cursor, so name every row
                # boundary inside the tail, not only the end of the file.
                parents[1:1] = self._tail_cursors(merged, raw, target)
            if marker.is_file():
                room = max(0, _LINEAGE_MAX_PARENTS - len(parents))
                parents.extend(self._edit_ancestors(marker, raw)[:room])
        elif merged is not None:
            # The file changed between the merge and the marker write; the
            # snapshot we merged with is still a legitimate ancestor.
            parents.insert(
                0, _snapshot_id(merged.file_id, merged.size, merged.messages).encode()
            )
        if len(parents) > _LINEAGE_MAX_PARENTS:
            # Keep the merged snapshot first and our own persisted snapshot
            # last. A very long tail otherwise serializes past
            # `_LINEAGE_MARKER_READ`, truncating the last parents when the
            # marker is read back, so a writer holding one of them would miss
            # the edit.
            middle = parents[1:-1]
            half = max(0, _LINEAGE_MAX_PARENTS - 2) // 2
            parents = [parents[0], *middle[:half], *middle[-half:], parents[-1]]
        path: Path | None = None
        try:
            with NamedTemporaryFile(dir=target.parent, delete=False) as tmp:
                path = Path(tmp.name)
                tmp.write(
                    b":".join(
                        [
                            str(rows).encode(),
                            child.hex().encode(),
                            *parents,
                        ]
                    )
                )
                # Shared transcripts must also have a readable edit marker.
                mode = target.stat().st_mode & 0o777
                if hasattr(os, "fchmod"):
                    os.fchmod(tmp.fileno(), mode)
                else:
                    os.chmod(path, mode)
            os.replace(path, marker)
        finally:
            if path is not None:
                path.unlink(missing_ok=True)

    def _matches_edit(self, output: Path, raw: bytes) -> bool:
        target = output.resolve()
        marker = target.with_name(target.name + ".lineage")
        return self._edit_parent().encode() in self._edit_ancestors(marker, raw)

    def _undone_prefix(self, output: Path) -> "Log | None":
        """History left by a verified same-length edit or a shorter undo.

        Another manager's undo replaces the file (new inode) with a strict
        prefix of our loaded history. That manager also snapshots attachments
        on load, so the bytes it writes carry content hashes; comparing them
        against raw ``persisted`` rows (legacy ``{}`` or a missing store
        entry) looks like divergence and would resurrect the undone
        messages. Use ``loaded`` for the local identity check, and allow
        load-time hash migrations in the serialized prefix comparison. Returns
        ``None`` unless it is exactly that: the same-inode shrink of a
        damaged file, a diverging rewrite, or an unreadable file keep
        rewrite semantics, as does any local change to the persisted prefix
        (our own edit must win over their undo).
        """
        # Snapshotting attachments on load can replace objects without an edit.
        baseline = self.loaded if self.loaded is not None else self.persisted
        if (
            self.persisted_path != output.resolve()
            or self.persisted_file_id is None
            or not self.persisted
            or len(self.messages) < len(self.persisted)
            or any(old is not new for old, new in zip(baseline, self.messages))
        ):
            return None
        try:
            # Two atomic edits can recycle the original inode. In that
            # case require verified ancestry, never infer an undo from size.
            if not self._replaced(output.stat()):
                target = output.resolve()
                if not target.with_name(target.name + ".lineage").is_file():
                    return None
            # Parse and fingerprint a single snapshot. A concurrent append
            # between independent reads used to raise EAGAIN in LogManager.append.
            with output.open("rb") as stream:
                current = os.fstat(stream.fileno())
                raw_bytes = stream.read()
            replaced = self._replaced(current)
            mtime = datetime.fromtimestamp(current.st_mtime, tz=timezone.utc)
            on_disk: list[Message] = []
            for line in raw_bytes.splitlines():
                if not line.strip():
                    continue
                msg = _parse_jsonl_message(
                    line.decode("utf-8", errors="replace"), output, mtime
                )
                if msg is None:
                    return None  # A skipped row is damage, not an undo.
                on_disk.append(msg)
        except (OSError, ValueError):
            return None
        snapshot = Log(
            messages=on_disk,
            persisted=tuple(on_disk),
            persisted_path=output.resolve(),
            persisted_size=len(raw_bytes),
            persisted_file_id=(current.st_dev, current.st_ino),
        )
        if len(on_disk) >= len(self.persisted):
            # Older or external editors may leave no marker. Preserve the
            # previous equal-size append behavior, using the replacement rows.
            if self._matches_edit(output, raw_bytes) or (
                replaced
                and len(raw_bytes) == self.persisted_size
                and raw_bytes.endswith(b"\n")
            ):
                return snapshot
            return None
        if not replaced:
            return None
        from ..util.file_storage import get_stored_path

        logdir = _conversation_logdir(output)
        for raw, old, disk in zip(self.persisted, baseline, on_disk):
            # Either load may have skipped a missing/unreadable attachment.
            # Only hashes without a valid original snapshot may migrate;
            # preserve divergence for real edits to an existing snapshot.
            hashes = dict(disk.file_hashes)
            for filepath in raw.files:
                if not isinstance(filepath, Path):
                    continue  # URI attachments are not snapshotted on load.
                key = str(filepath)
                original = raw.file_hashes.get(key)
                if not original or not get_stored_path(
                    logdir, original, filepath.suffix
                ):
                    if key in old.file_hashes:
                        hashes[key] = old.file_hashes[key]
                    else:
                        hashes.pop(key, None)
            candidate = disk.replace(file_hashes=hashes)
            if candidate.to_dict() != json.loads(json.dumps(old.to_dict())):
                return None
        return snapshot

    def _retry_undo_rebase(self, output: Path, rebase: _UndoRebase) -> "Log | None":
        """Sync a known published prefix, preserving any append to that prefix."""
        target = output.resolve()
        baseline = self.loaded if self.loaded is not None else self.persisted
        if rebase.edited is not None:
            baseline = rebase.edited
        pending = self.messages[len(baseline) :]
        published_local = baseline
        if rebase.edited is not None:
            published_local += tuple(
                rebase.emitted_messages[offset]
                for offset in sorted(rebase.emitted_messages)
            )

        def row_key(message: Message) -> str:
            return json.dumps(message.to_dict(), sort_keys=True)

        def row_changed(old: Message, new: Message) -> bool:
            if old is new:
                return False
            # A reconstructed identical row must not move new appends ahead
            # of the foreign tail. Keep the original identity guard for undo.
            return rebase.edited is None or row_key(old) != row_key(new)

        changed = len(self.messages) < len(published_local) or any(
            row_changed(old, new) for old, new in zip(published_local, self.messages)
        )
        if (
            target != self.persisted_path
            or len(pending) < rebase.saved_pending
            or (changed and rebase.edited is None)
        ):
            return None  # A local edit or a different destination wins.
        try:
            with target.open("rb") as file:
                info = os.fstat(file.fileno())
                mtime = datetime.fromtimestamp(info.st_mtime, tz=timezone.utc)
                digest = hashlib.sha256()
                messages: list[Message] = []
                damaged = False
                file_id = (info.st_dev, info.st_ino)
                repair = None
                read_size = 0
                row_positions: dict[int, int] = {}
                emitted_rows: dict[int, bytes] = {}
                for index, raw in enumerate(file):
                    start = read_size
                    row_positions[start] = len(messages)
                    read_size += len(raw)
                    if index < rebase.rows:
                        digest.update(raw)
                    elif index == rebase.rows and digest.digest() != rebase.digest:
                        return None  # A divergent rewrite is not a retry.
                    if not raw.endswith(b"\n"):
                        fragment = rebase.fragment
                        if (
                            index >= rebase.rows
                            and fragment is not None
                            and file_id == fragment.file_id
                            and start == fragment.start
                            and raw == fragment.row[: fragment.size]
                        ):
                            repair = fragment
                        else:
                            damaged = True
                    elif raw.strip():
                        msg = _parse_jsonl_message(
                            raw.decode("utf-8", errors="replace"), target, mtime
                        )
                        if msg is None:
                            damaged = True
                        else:
                            emitted_rows[start] = _jsonl_row_fingerprint(
                                json.dumps(msg.to_dict())
                            )
                            messages.append(msg)
        except FileNotFoundError:
            return None
        if digest.digest() != rebase.digest:
            return None
        if damaged:
            # A live writer may be finishing a row. Do not replace its file.
            raise BlockingIOError(
                errno.EAGAIN, "incomplete undo retry transcript", target
            )
        first_saved = rebase.rows - rebase.saved_pending
        if any(
            disk.to_dict() != json.loads(json.dumps(ours.to_dict()))
            for disk, ours in zip(messages[first_saved : rebase.rows], pending)
        ):
            return None  # The caller changed values which it had already written.

        # The tempfile was already fsynced. Retry the failed namespace barrier
        # before acknowledging its contents or appending any additional rows.
        sync_directory(target.parent)
        if changed:
            # The prefix digest does not cover later emitted rows. A different
            # writer may have replaced that suffix while retaining the prefix;
            # a byte offset alone is not evidence that we still own its row.
            # A foreign rewrite that drops a row ahead of ours shifts its byte
            # offset. Find a moved row again by content.
            starts: dict[int, int] = {}
            # One on-disk row can only back one emitted offset. Byte-identical
            # pending rows share a fingerprint, so a relocated match must not
            # be handed to two offsets (duplicate positions would collapse one
            # slot in ``local_slots`` below).
            used: set[int] = set()
            # Rows the caller still wants on disk. A byte-identical row that
            # moved later is only adopted as ours when one of these is still
            # pending; otherwise it may be a foreign copy we must not consume.
            wanted = {
                _jsonl_row_fingerprint(json.dumps(msg.to_dict())) for msg in pending
            }
            for offset, start in rebase.emitted_starts.items():
                fingerprint = rebase.emitted[offset]
                if emitted_rows.get(start) == fingerprint and start not in used:
                    starts[offset] = start
                    used.add(start)
                    continue
                # Look for our row by content before treating the offset as
                # replaced. A foreign rewrite that drops an earlier row shifts
                # every later row up by that row's length, and a following row
                # of equal length can land exactly on our old offset. Equal
                # lengths are common (same role, same-length content, fixed
                # width timestamps), so an occupied offset is not proof that
                # our row is gone.
                # A drop only shifts rows towards the start of the file, so
                # an earlier match can be ours; take the earliest unused one
                # (identical rows are interchangeable). If there is none, our
                # row is either gone from disk (removed, or its slot now holds
                # another row) or was shifted later. Never raise here, because
                # the rebase would survive and every later append would raise
                # again; never drop the whole rebase, because the fallback
                # rewrite would discard foreign rows.
                candidates = [
                    found
                    for found, row in emitted_rows.items()
                    if row == fingerprint
                    and found not in used
                    and row_positions[found] >= rebase.rows
                ]
                earlier = [found for found in candidates if found < start]
                if earlier:
                    starts[offset] = earlier[0]
                    used.add(earlier[0])
                    continue
                # A later match is ambiguous: a foreign copy, or our row
                # shifted later by a row ahead being rewritten longer or
                # inserted ahead. Adopt it only when the caller still wants
                # the row (it is in ``pending``); otherwise re-emitting would
                # duplicate a byte-identical row. When the caller dropped it,
                # leave the possibly-foreign row alone rather than delete it.
                later = (
                    [found for found in candidates if found > start]
                    if fingerprint in wanted
                    else []
                )
                if later:
                    starts[offset] = later[0]
                    used.add(later[0])
                    continue
                del rebase.emitted[offset]
                del rebase.emitted_messages[offset]
                del rebase.emitted_starts[offset]
                return self._retry_undo_rebase(output, rebase)
            rebase.emitted_starts = starts
            # Local rows can straddle foreign rows (attachment migration plus
            # append), and a backup may have published further pending rows.
            # Apply the new local history to those slots, not to an assumed
            # contiguous prefix. The complete disk snapshot is the cursor.
            positions = list(rebase.local_positions)
            positions.extend(
                row_positions[start]
                for start in sorted(starts.values())
                if start in row_positions
            )
            # Unchanged local rows anchor edits to their original slots, even
            # when an editor reconstructs Message objects. Only local history
            # participates in matching; identical foreign rows stay untouched.
            matcher = SequenceMatcher(
                a=[row_key(msg) for msg in published_local],
                b=[row_key(msg) for msg in self.messages],
                autojunk=False,
            )
            replacements: dict[int, list[Message]] = {
                index: [] for index in range(len(positions))
            }
            for tag, old_start, old_end, new_start, new_end in matcher.get_opcodes():
                if tag == "insert":
                    # Insert before the next local anchor, or after the last.
                    slot = min(old_start, len(positions) - 1)
                    replacements.setdefault(slot, []).extend(
                        self.messages[new_start:new_end]
                    )
                else:
                    for slot in range(old_start, old_end):
                        end = (
                            new_end
                            if slot == old_end - 1
                            else min(new_start + 1, new_end)
                        )
                        replacements[slot].extend(self.messages[new_start:end])
                        new_start = end
            local_slots = {
                position: replacements[index]
                for index, position in enumerate(positions)
            }
            updated: list[Message] = []
            for index, msg in enumerate(messages):
                if index in local_slots:
                    updated.extend(local_slots[index])
                else:
                    updated.append(msg)
            if not positions:
                updated = [*self.messages, *messages]
            rebased_log = self.replace(
                messages=updated,
                persisted=tuple(messages),
                loaded=None,
                persisted_size=read_size,
                persisted_file_id=file_id,
                _retry=_TranscriptRetry(),
            )
            try:
                return rebased_log.write_jsonl(output, append=True)
            finally:
                if (retry := rebased_log._retry.undo_rebased) is not None:
                    # The temporary rebased view includes foreign rows. Keep
                    # the original caller's boundary if its rewrite also fails.
                    local_ids = {id(msg) for msg in self.messages}
                    retry.edited = tuple(self.messages)
                    retry.local_positions = tuple(
                        index
                        for index, msg in enumerate(updated)
                        if id(msg) in local_ids
                    )
                    self._retry.undo_rebased = retry
        retained: Counter[bytes] = Counter()
        if rebase.emitted:
            fingerprints = set(rebase.emitted.values())
            for msg in messages[rebase.rows :]:
                fingerprint = _jsonl_row_fingerprint(json.dumps(msg.to_dict()))
                if fingerprint in fingerprints:
                    retained[fingerprint] += 1
        extra: list[tuple[int, Message, str, bytes]] = []
        for offset, msg in enumerate(
            pending[rebase.saved_pending :], start=rebase.saved_pending
        ):
            row = json.dumps(msg.to_dict())
            fingerprint = _jsonl_row_fingerprint(row)
            if rebase.emitted.get(offset) == fingerprint and retained[fingerprint]:
                # Like the regular append retry, consume each exact row once.
                retained[fingerprint] -= 1
            else:
                extra.append((offset, msg, row, fingerprint))
        rows = [_encoded_append(row + "\n") for _, _, row, _ in extra]
        skip = 0
        if repair is not None:
            if not extra or (extra[0][0], rows[0]) != (
                repair.pending_offset,
                repair.row,
            ):
                raise BlockingIOError(
                    errno.EAGAIN, "pending row changed during undo retry", target
                )
            skip = repair.size
        if extra:
            payload = rows[0][skip:] + b"".join(rows[1:])

            def record_write(count: int, end: int, written_id: tuple[int, int]) -> None:
                # O_APPEND places the bytes after any independent append. The
                # descriptor offset belongs to this write, not the global EOF.
                pos = end - count
                for (offset, msg, _, fingerprint), row in zip(extra, rows):
                    needed = len(row) - skip if offset == extra[0][0] else len(row)
                    if count < needed:
                        if count:
                            prefix = len(row) - needed
                            rebase.fragment = _RetryFragment(
                                written_id, pos - prefix, offset, row, prefix + count
                            )
                        break
                    rebase.emitted[offset] = fingerprint
                    rebase.emitted_messages[offset] = msg
                    rebase.emitted_starts[offset] = pos - (len(row) - needed)
                    rebase.fragment = None
                    pos += needed
                    count -= needed

            status, read_size, actual_id = _append_payload_if_size(
                target, payload, read_size, file_id, on_write=record_write
            )
            current = target.stat()
            if status == "mismatch" or actual_id != (current.st_dev, current.st_ino):
                # Another writer changed the snapshot; let the caller retry
                # rather than replacing the log and discarding their writes.
                raise BlockingIOError(
                    errno.EAGAIN, "transcript changed during undo retry", target
                )
            if status == "raced":
                latest = Log.read_jsonl(target)
                if latest.persisted_file_id != file_id:
                    raise BlockingIOError(
                        errno.EAGAIN, "transcript changed during undo retry", target
                    )
                return latest
            messages.extend(msg for _, msg, _, _ in extra)
        return self.replace(
            loaded=None,
            messages=messages,
            persisted=tuple(messages),
            persisted_path=target,
            persisted_size=read_size,
            persisted_file_id=file_id,
            _retry=_TranscriptRetry(),
        )

    def _resume_append(self, output: Path, pending: list[Message]) -> "Log":
        """Keep disk order and append only missing, unacknowledged rows.

        A replacement may already contain any subset of our pending rows.
        Match full serialized values once each, including timestamps and
        metadata. Never restore a removed persisted row. Missing pending
        rows still belong to this write and go after any retained siblings.
        """
        for _ in range(3):
            live = Log.read_jsonl(output)
            size = live.persisted_size
            if size is None:
                continue
            separator = ""
            if size and not _jsonl_ends_with_newline(output):
                # An external editor can omit the final newline. Never seal a
                # partial row left by an active writer; retry the snapshot.
                raw = output.read_bytes()
                if len(raw) != size:
                    continue
                last = raw.rsplit(b"\n", 1)[-1]
                try:
                    row = json.loads(last)
                except (ValueError, UnicodeError):
                    continue
                if (
                    not isinstance(row, dict)
                    or "role" not in row
                    or "content" not in row
                ):
                    continue
                separator = "\n"
            # Do not count an identical row in the unchanged old prefix
            # as acknowledgement of a new append.
            start = 0
            for old, current in zip(self.persisted, live):
                if json.loads(json.dumps(old.to_dict())) != current.to_dict():
                    break
                start += 1
            retained = Counter(
                json.dumps(m.to_dict(), sort_keys=True) for m in live.messages[start:]
            )
            missing = []
            for msg in pending:
                key = json.dumps(msg.to_dict(), sort_keys=True)
                if retained[key]:
                    retained[key] -= 1
                else:
                    missing.append(msg)
            if not missing:
                return live
            payload = "".join(json.dumps(m.to_dict()) + "\n" for m in missing)
            status, _, written_id = _append_payload_if_size(
                output, separator + payload, size, live.persisted_file_id
            )
            if status != "mismatch":
                saved = Log.read_jsonl(output)
                if saved.persisted_file_id == written_id:
                    return saved
        raise BlockingIOError(
            errno.EAGAIN, "transcript changed during append retry", output
        )

    def write_jsonl(self, path: PathLike, *, append: bool = False) -> "Log":
        return self._write_jsonl(Path(path), append=append, retries=2)

    def _write_jsonl(self, output: Path, *, append: bool, retries: int) -> "Log":
        path = output
        if append and (rebase := self._retry.undo_rebased) is not None:
            recovered = self._retry_undo_rebase(output, rebase)
            if recovered is not None:
                return recovered
        if append and self.persisted_path == output.resolve() and output.exists():
            # Preserve concurrent replacements as well as growth. A shorter
            # replacement may be an intentional undo/edit, not file damage.
            if (
                self.persisted_size is not None
                and not self._truncated_in_place(output)
                and len(self.persisted) == len(self)
                and all(old is new for old, new in zip(self.persisted, self))
            ):
                return self
            # Load-time attachment snapshotting alone is not a local change:
            # defer that migration rather than write a stale copy over a newer
            # transcript. Real local changes and truncation still rewrite below.
            if (
                self.persisted_size is not None
                and (
                    output.stat().st_size != self.persisted_size
                    or self._replaced(output.stat())
                )
                and _unchanged_since_persisted(self, output)
            ):
                return self
        append_safe = append and self._can_append(output)
        start = len(self.persisted) if append_safe else 0
        messages = self.messages
        written_directly = False
        acked_size = 0
        acked_file_id: tuple[int, int] | None = None
        resume_cursor: tuple[int, int | None, tuple[int, int] | None] | None = None
        merged: _MergedSnapshot | None = None
        # Observe before reading the tail, including a currently empty tail.
        guard = append and not append_safe and self.persisted_path == output.resolve()
        before = output.stat() if guard and output.exists() else None
        undone = self._undone_prefix(output) if append and not append_safe else None
        if undone is not None:
            messages = [*undone, *messages[len(self.persisted) :]]
            if len(undone) >= len(self.persisted):
                # Rebase on the verified edit cursor. Normal append handling
                # picks up growth since the read without replacing a live inode.
                return undone.replace(messages=messages).write_jsonl(path, append=True)
        elif append and not append_safe:
            # Keep appends that landed after our snapshot. Without this the
            # size/id mismatch below would rewrite the transcript from our
            # stale copy and silently drop them (e.g. a resume/A2A append that
            # arrives while a server step is generating).
            skipped, tail, read_size, read_file_id = self._concurrent_tail(output)
            if tail:
                # Already-written messages stay in front of ours. The other
                # writer's persisted prefix then remains a prefix of the file.
                own = messages
                # Same objects: the caller did not edit, undo, or drop the
                # persisted prefix. Appending the unsaved suffix then matches
                # a rewrite. Replacing the file would drop a line written
                # after the tail was read. A partial last line still rewrites.
                prefix_intact = len(own) >= len(self.persisted) and all(
                    old is new
                    for old, new in zip(self.persisted, own[: len(self.persisted)])
                )
                for attempt in (1, 2):
                    pivot = self._local_suffix_start() + skipped
                    unsaved = own[pivot:]
                    messages = [*own[:pivot], *tail, *unsaved]
                    # An edit keeps no own suffix (pivot covers it), so the
                    # file it merged with is exactly persisted + tail.
                    merged = (
                        None
                        if prefix_intact or skipped
                        else _MergedSnapshot(
                            read_file_id, read_size, (*self.persisted, *tail)
                        )
                    )
                    if (
                        not prefix_intact
                        or read_size is None
                        or not _jsonl_ends_with_newline(output)
                    ):
                        break
                    payload = "".join(
                        json.dumps(msg.to_dict()) + "\n" for msg in unsaved
                    )
                    status, observed, written_id = _append_payload_if_size(
                        output, payload, read_size, read_file_id
                    )
                    if status == "ok":
                        written_directly = True
                        acked_size = observed
                        acked_file_id = written_id
                        # The replacement may already hold our suffix. Resume
                        # from the snapshot this append was based on.
                        resume_cursor = (pivot + len(tail), read_size, read_file_id)
                        break
                    if status == "raced":
                        # The suffix is on disk, and so is a line that was not
                        # in this snapshot. Return the file, not the stale list.
                        return _log_from_disk(self, output)
                    if attempt == 2:
                        return self._resume_append(output, own[len(self.persisted) :])
                    skipped, tail, read_size, read_file_id = self._concurrent_tail(
                        output
                    )
                    if not tail:
                        messages = own
                        merged = None
                        break
        if written_directly:
            info = output.stat()
            if (
                resume_cursor is not None
                and acked_file_id is not None
                and (info.st_dev, info.st_ino) != acked_file_id
            ):
                return self._resume_append(output, messages[resume_cursor[0] :])
            if info.st_size != acked_size:
                return _log_from_disk(self, output)
            return self.replace(
                loaded=None,
                messages=messages,
                persisted=tuple(messages),
                persisted_path=output.resolve(),
                persisted_size=acked_size,
                persisted_file_id=(info.st_dev, info.st_ino),
                _retry=_TranscriptRetry(),
            )
        if append_safe:
            # Materialize only the unsaved suffix so its byte length can be
            # compared with the inode. A full rewrite below still streams.
            lines = [json.dumps(msg.to_dict()) + "\n" for msg in messages[start:]]
            payload = "".join(lines)
            with open(output, "a", encoding="utf-8") as file:
                file.writelines(lines)
                file.flush()
                written = os.fstat(file.fileno())
            current = output.stat()
            if (written.st_dev, written.st_ino) != (current.st_dev, current.st_ino):
                return self._resume_append(output, messages[start:])
            if _append_covers_foreign_bytes(
                self.persisted_size, written.st_size, payload
            ):
                # Same inode, but it grew by more than this append. Those
                # bytes are not in memory. Re-read instead of advancing the
                # cursor over them.
                return Log.read_jsonl(output)
        else:
            # Never truncate an acknowledged transcript in place. A failed
            # rewrite leaves the old inode recoverable until replacement.
            #
            # Replace through the symlink, not the link itself: a transcript
            # symlinked onto another disk must keep pointing there. The
            # temporary file goes in the *target* directory so the replacement
            # stays on one filesystem. The append path follows symlinks too.
            target = output.resolve()
            _preserve_skipped_rows(target)
            existing_mode = target.stat().st_mode if target.exists() else None
            temp_path: Path | None = None
            digest = hashlib.sha256() if undone is not None or guard else None

            baseline = self.loaded if self.loaded is not None else self.persisted
            # A same-count edit, possibly merged ahead of another writer's
            # tail. That writer's next stale append needs the marker too.
            foreign = len(merged.messages) - len(self.persisted) if merged else 0
            edited_rows = messages[: len(messages) - foreign]
            edit = (
                self.persisted_path == target
                and self.persisted_file_id is not None
                and len(edited_rows) == len(self.persisted)
                and any(a is not b for a, b in zip(baseline, edited_rows))
                and undone is None
            )
            edit_digest = hashlib.sha256() if edit else None

            def rewritten_rows() -> Iterator[str]:
                for msg in messages[start:]:
                    row = json.dumps(msg.to_dict())
                    if digest is not None:
                        # Match default text-mode newline translation.
                        digest.update((row + os.linesep).encode("utf-8"))
                    if edit_digest is not None:
                        edit_digest.update((row + os.linesep).encode("utf-8"))
                    yield row + "\n"

            try:
                with NamedTemporaryFile(
                    mode="w", encoding="utf-8", dir=target.parent, delete=False
                ) as temp:
                    temp_path = Path(temp.name)
                    temp.writelines(rewritten_rows())
                    temp.flush()
                    if existing_mode is not None:
                        # fchmod is Unix-only; chmod-by-path is the Windows
                        # fallback. Either way the mode lands before fsync so
                        # a crash after replacement cannot revive the temp
                        # file's default permissions.
                        if hasattr(os, "fchmod"):
                            os.fchmod(temp.fileno(), existing_mode)
                        else:
                            os.chmod(temp_path, existing_mode)
                    os.fsync(temp.fileno())
                    written = os.fstat(temp.fileno())

                def drifted() -> bool:
                    if not guard:
                        return False
                    try:
                        now = target.stat()
                    except FileNotFoundError:
                        now = None
                    return (before is None) != (now is None) or (
                        before is not None
                        and now is not None
                        and (
                            not os.path.samestat(before, now)
                            or before.st_size != now.st_size
                        )
                    )

                # Check before the marker too: it is shared, and a drifted
                # attempt cannot inherit the new transcript's ancestry, so its
                # marker would overwrite the other writer's (gptme#6364).
                drift = drifted()
                if edit_digest is not None and not drift:
                    try:
                        self._record_edit(target, edit_digest.digest(), merged)
                    except OSError as exc:
                        # Lineage only helps stale writers recognize an edit.
                        logger.warning(
                            "Could not record edit lineage for %s: %s", target, exc
                        )
                    drift = drifted()
                if drift:
                    if not retries:
                        raise BlockingIOError(
                            errno.EAGAIN,
                            "transcript changed during rewrite",
                            target,
                        )
                    return self._write_jsonl(output, append=True, retries=retries - 1)
                os.replace(temp_path, target)
                # Direct rewrite callers (fork, undo, edit) acknowledge here
                # without a later write(sync=True). No-op on Windows.
                try:
                    sync_directory(target.parent)
                except OSError:
                    if digest is not None:
                        local_ids = {id(msg) for msg in self.messages}
                        self._retry.undo_rebased = _UndoRebase(
                            len(messages),
                            len(self.messages) - len(self.persisted)
                            if undone is not None
                            else 0,
                            digest.digest(),
                            edited=tuple(self.messages) if undone is None else None,
                            local_positions=tuple(
                                index
                                for index, msg in enumerate(messages)
                                if id(msg) in local_ids
                            )
                            if undone is None
                            else (),
                        )
                    raise
            finally:
                if temp_path is not None:
                    temp_path.unlink(missing_ok=True)
        # The cursor belongs to the handle we wrote, not a later append or
        # replacement that may have landed on the path. Keep later drift visible.
        return self.replace(
            loaded=None,
            messages=messages,
            persisted=tuple(messages),
            persisted_path=output.resolve(),
            persisted_size=written.st_size,
            persisted_file_id=(written.st_dev, written.st_ino),
            _retry=_TranscriptRetry(),
        )

    def print(self, show_hidden: bool = False) -> int:
        """Prints the log to the console. Returns the number of messages shown."""
        return print_msg(self.messages, oneline=False, show_hidden=show_hidden)


# Context-local storage for current LogManager instance
# Each context (thread/async task) gets its own independent reference
_current_log_var: ContextVar["LogManager | None"] = ContextVar(
    "current_log", default=None
)


def _is_backup_branch(name: str, branches: Iterable[str]) -> bool:
    """True for ``{parent}-{edit|undo}-{n}`` when ``parent`` is in ``branches``.

    ``LogManager._save_backup_branch`` names snapshots that way. They are not
    user-created branches, and must not block updating main's stored views.
    """
    for kind in ("edit", "undo"):
        parent, found, suffix = name.rpartition(f"-{kind}-")
        if found and parent in branches and suffix.isdigit():
            return True
    return False


def _legacy_alias_hashes(
    files: list[Path | URI], file_hashes: dict[str, str]
) -> dict[str, str]:
    """Map attachments to a hash stored under another spelling of their path.

    Empty if a local attachment has neither its own hash nor a legacy alias.
    Resolves each stored path once: a message can carry hundreds of files.

    A legacy log keeps one attach-time hash per file. An alias is matched by
    resolving it *today*, so a retargeted symlink can point at another attached
    file. When some attachment has no hash at all, a stray alias may be its
    attach-time hash, and adopting it for a different file would be a guess.
    Missing or inaccessible attachments still count: they may have owned an
    alias when attached, regardless of whether they can be snapshotted today.
    """
    keys = {path: attachment_hash_key(Path(path)) for path in file_hashes}
    claimed = set(keys.values())
    if any(
        not isinstance(f, URI) and attachment_hash_key(f) not in claimed for f in files
    ):
        return {}
    aliases: dict[str, str] = {}
    for path, key in keys.items():
        if path != key:
            aliases.setdefault(key, file_hashes[path])
    return aliases


class ConversationLockedError(RuntimeError):
    """Another process holds the conversation's writer lock."""


class LogManager:
    """Manages a conversation log.

    Can be used as a context manager to ensure locks are properly released:
        with LogManager.load(logdir) as manager:
            # use manager
            pass
    """

    _lock_fd: FileIO | None = None
    _windows_lock_key: Path | None = None
    _tmpdir: TemporaryDirectory | None = None  # Store to prevent premature GC
    # What the last /undo left: until that changes, the next message is the user's
    undone_to: list[Message] | None = None

    @classmethod
    def get_current_log(cls) -> "LogManager | None":
        """Get the current LogManager instance for this context."""
        return _current_log_var.get()

    @classmethod
    @contextmanager
    def preserve_current(cls) -> Iterator[None]:
        """Keep incidental log reads inside a tool from replacing its caller."""
        token = _current_log_var.set(_current_log_var.get())
        try:
            yield
        finally:
            _current_log_var.reset(token)

    def __enter__(self) -> "LogManager":
        """Enter context manager."""
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        """Exit context manager, ensuring lock is released."""
        self._release_lock()
        return

    def __init__(
        self,
        log: list[Message] | None = None,
        logdir: PathLike | None = None,
        branch: str | None = None,
        lock: bool = True,
        view: str | None = None,
        _lifecycle_locked: bool = False,
    ):
        # Cleanup callbacks and descriptors survive os.fork(), ownership does not.
        self._lock_pid = os.getpid()
        self.current_branch = branch or "main"
        # View branch support: compacted views stored separately from user branches
        # When current_view is set, new messages go to BOTH master AND the view
        self.current_view: str | None = view
        if logdir:
            self.logdir = Path(logdir).resolve()
        else:
            # generate tmpfile - store TemporaryDirectory instance to prevent
            # premature garbage collection and ensure proper cleanup
            self._tmpdir = TemporaryDirectory()
            logger.warning(
                f"No logfile specified, using tmpfile at {self._tmpdir.name}"
            )
            self.logdir = Path(self._tmpdir.name)
        self.chat_id = self.logdir.name

        # Create and optionally lock the directory
        self._sync_root = existing_parent(self.logdir)
        is_pytest = "PYTEST_CURRENT_TEST" in os.environ
        if lock and not is_pytest:
            from contextlib import nullcontext

            from .locking import conversation_lifecycle_lock

            # Cleanup must not remove the directory between startup's mkdir
            # and acquisition of the lifetime lock.
            self.logdir.parent.mkdir(parents=True, exist_ok=True)
            gate = (
                nullcontext()
                if _lifecycle_locked
                else conversation_lifecycle_lock(self.logdir)
            )
            with gate:
                self.logdir.mkdir(parents=True, exist_ok=True)
                self._open_lock()
        else:
            self.logdir.mkdir(parents=True, exist_ok=True)

        # Snapshot attached files before the first provider render. Startup
        # prompt files must stay byte-identical even if their live source changes.
        initial_messages = self.snapshot_message_files(log or [])

        # Adjacent files are read here but parsed on first access: most
        # callers only need the active branch or view.
        # Unreadable transcripts are remembered independently of the active
        # branch. An empty parse is not permission to replace its source file.
        self._unreadable_transcripts: dict[str, Path] = {}
        self._branches = LazyLogs(self._load_branch)
        self._branches[self.current_branch] = Log(initial_messages)
        main_path = self.logdir / "conversation.jsonl"
        if "main" not in self._branches and main_path.exists():
            self._branches.add_file("main", main_path)
        for file in self.logdir.glob("branches/*.jsonl"):
            if file.name != self.logdir.name and file.stem not in self._branches:
                self._branches.add_file(file.stem, file)

        # Lossless snapshot (written by manual compaction to preserve full history)
        self._main_lossless = LazyLogs(self._load_snapshotted)
        lossless_path = self.logdir / "lossless.jsonl"
        if lossless_path.exists():
            self._main_lossless.add_file("main", lossless_path)

        # Non-main archives belong to the branch, never the shared main history.
        self._branch_lossless_logs = LazyLogs(self._load_snapshotted)
        # Retain reads of this PR's earlier layout; new writes use a separate
        # namespace so archive directories cannot collide with branch transcripts.
        for archive in self.logdir.glob("branches/*/lossless.jsonl"):
            self._branch_lossless_logs.add_file(archive.parent.name, archive)
        for archive in self.logdir.glob("branch-archives/*.jsonl"):
            self._branch_lossless_logs.add_file(archive.stem, archive)

        # View branches (compacted views stored in views/ directory)
        self._views = LazyLogs(self._load_snapshotted)
        self._view_branches = self._load_view_branches()
        for file in self.logdir.glob("views/*.jsonl"):
            self._views.add_file(file.stem, file)

        # Restore the last active view unless the caller selected one.
        # Compaction switches are otherwise in-memory and lost on the next
        # LogManager.load() (server tool workers, resumed CLI sessions).
        # Views dual-write to main; restoring one while on another branch
        # would redirect appends away from the requested branch.
        if view is None and self.current_branch == "main":
            self._restore_current_view()
        elif self.current_view and self.current_view not in self._views:
            logger.warning(
                "Requested view %r does not exist; staying on branch %s",
                self.current_view,
                self.current_branch,
            )
            self.current_view = None

        # Publish only a fully initialized manager. In particular, a failed
        # lock acquisition must leave the caller's current log untouched.
        _current_log_var.set(self)

    def _open_lock(self) -> None:
        """Take the lifetime lock. Caller holds the lifecycle gate."""
        self._lockfile = self.logdir / ".lock"
        self._lockfile.touch(exist_ok=True)
        self._lock_fd = FileIO(self._lockfile, "r+")
        self._acquire_lock()

    def _acquire_lock_fd(self) -> bool:
        """Acquire the OS lock and record ownership; false means same-process reuse."""
        assert self._lock_fd is not None, "_acquire_lock_fd called without open fd"

        if fcntl is not None or _msvcrt is not None:
            lock_key = self._lockfile.resolve()
            with _windows_lock_owners_guard:
                state = _windows_lock_owners.get(lock_key)
                if state is not None:
                    state.refcount += 1
                    self._lock_fd.close()
                    self._lock_fd = None
                    self._windows_lock_key = lock_key
                    return False
                self._platform_lock(self._lock_fd)
                self._lock_fd.seek(0)
                self._lock_fd.truncate()
                self._lock_fd.write(str(os.getpid()).encode("ascii"))
                self._lock_fd.flush()
                _windows_lock_owners[lock_key] = _WindowsLockState(self._lock_fd)
                self._windows_lock_key = lock_key
                if os.name == "nt":
                    self._lock_fd = None
                return True

        self._platform_lock(self._lock_fd)
        self._lock_fd.seek(0)
        self._lock_fd.truncate()
        self._lock_fd.write(str(os.getpid()).encode("ascii"))
        self._lock_fd.flush()
        return True

    def _acquire_lock(self):
        """Acquire an exclusive lock on the conversation directory.

        Handles:
        - Same-process detection (for server mode)
        - Stale lock recovery (dead process left lock)
        - PID tracking for debugging

        Uses fcntl on Unix, msvcrt on Windows.
        """
        assert self._lock_fd is not None, "_acquire_lock called without open fd"

        try:
            reused = not self._acquire_lock_fd()
            _lock_holders.add(self)
            if reused:
                return
        except (BlockingIOError, OSError, PermissionError) as e:
            if e.errno in (errno.ENOSPC, errno.EDQUOT):
                # We hold the lock but can't write our PID: the disk is full,
                # and no other instance is involved.
                self._lock_fd.close()
                self._lock_fd = None
                raise
            # Lock is held - check if it's us or another process
            lock_pid = self._read_lock_pid()

            if lock_pid == os.getpid():
                # A same-process owner is reused through the registry in
                # _acquire_lock_fd and never gets here. Our PID left by an
                # earlier release means another descriptor holds the flock,
                # such as cleanup discovery's probe. Wait for that transient
                # holder; never return without the lock (gptme#5975).
                deadline = time.monotonic() + _FOREIGN_LOCK_HOLDER_TIMEOUT
                while time.monotonic() < deadline:
                    time.sleep(0.02)
                    try:
                        self._acquire_lock_fd()
                    except (BlockingIOError, OSError, PermissionError):
                        continue
                    _lock_holders.add(self)
                    return
                self._lock_fd.close()
                self._lock_fd = None
                raise ConversationLockedError(
                    f"Another gptme instance is using {self.logdir}"
                ) from None

            if lock_pid is not None:
                # Check if that process is still running
                try:
                    os.kill(lock_pid, 0)  # Signal 0 just checks if process exists
                    # Process is alive - can't acquire lock
                    self._lock_fd.close()
                    self._lock_fd = None
                    raise ConversationLockedError(
                        f"Another gptme instance (PID {lock_pid}) is using "
                        f"{self.logdir}"
                    )
                except (ProcessLookupError, OSError):
                    # Process is dead - stale lock, recover it
                    logger.warning(f"Removing stale lock from dead process {lock_pid}")
                    assert self._lock_fd is not None
                    self._lock_fd.close()
                    self._lockfile.unlink()
                    self._lockfile.touch(exist_ok=True)
                    self._lock_fd = FileIO(self._lockfile, "r+")
                    # Retry lock acquisition
                    reused = not self._acquire_lock_fd()
                    _lock_holders.add(self)
                    if reused:
                        return
                    return

            # Could not read PID - fail with generic message
            self._lock_fd.close()
            self._lock_fd = None
            raise ConversationLockedError(
                f"Another gptme instance is using {self.logdir}"
            ) from None

    @staticmethod
    def _platform_lock(fd: TextIO | FileIO) -> None:
        """Acquire a non-blocking exclusive lock using platform-appropriate API."""
        if fcntl is not None:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        elif _msvcrt is not None:
            # msvcrt.locking operates on a byte range; lock 1 byte at position 0
            _msvcrt.locking(fd.fileno(), _msvcrt.LK_NBLCK, 1)
        else:
            # No locking available — proceed without lock
            pass

    @staticmethod
    def _platform_unlock(fd: TextIO | FileIO) -> None:
        """Release a lock using platform-appropriate API."""
        if fcntl is not None:
            fcntl.flock(fd, fcntl.LOCK_UN)
        elif _msvcrt is not None:
            # Unlock the same byte range we locked
            try:
                fd.seek(0)
                _msvcrt.locking(fd.fileno(), _msvcrt.LK_UNLCK, 1)
            except OSError:
                pass  # Lock already released or file closed

    def _read_lock_pid(self) -> int | None:
        """Read PID from lock file, or None if unreadable."""
        try:
            with open(self._lockfile, encoding="utf-8") as f:
                lock_pid_str = f.read().strip()
                if lock_pid_str.isdigit():
                    return int(lock_pid_str)
        except (OSError, ValueError) as e:
            logger.warning(f"Could not read lock holder: {e}")
        return None

    def _release_lock(self):
        """Release this manager's reference to the conversation lock."""
        if self._lock_pid != os.getpid():
            # The open-file description is shared with the living parent.
            # Do not unlock it or touch the child's fresh ownership registry.
            self._windows_lock_key = None
            fd, self._lock_fd = self._lock_fd, None
            if fd is not None:
                try:
                    fd.close()
                except OSError:
                    pass
            return
        if self._windows_lock_key is not None:
            lock_key = self._windows_lock_key
            self._windows_lock_key = None
            self._lock_fd = None
            with _windows_lock_owners_guard:
                state = _windows_lock_owners.get(lock_key)
                if state is None:
                    return
                state.refcount -= 1
                if state.refcount == 0:
                    try:
                        self._platform_unlock(state.fd)
                        state.fd.close()
                    except (OSError, ValueError) as e:
                        logger.warning(f"Error releasing lock: {e}")
                    finally:
                        _windows_lock_owners.pop(lock_key, None)
            return

        if self._lock_fd:
            try:
                self._platform_unlock(self._lock_fd)
                self._lock_fd.close()
                self._lock_fd = None
            except (OSError, ValueError) as e:
                logger.warning(f"Error releasing lock: {e}")

    def __del__(self):
        """Release the lock on garbage collection.

        During interpreter shutdown, module globals (``os``, the Windows lock
        registry, ``logger``) may already be cleared to ``None`` before this
        instance is finalized, which would otherwise crash ``_release_lock``
        with an ``AttributeError``/``TypeError``. There's nothing meaningful
        to do at that point, so swallow it.
        """
        try:
            self._release_lock()
        except (AttributeError, TypeError):
            pass

    @property
    def workspace(self) -> Path:
        """Path to workspace directory (resolves symlink if exists)."""
        return workspace_for_logdir(self.logdir)

    @property
    def log(self) -> Log:
        # If viewing a compacted view, return that; otherwise return branch log
        if self.current_view is not None:
            return self._views[self.current_view]
        return self._branches[self.current_branch]

    @log.setter
    def log(self, value: Log | list[Message]) -> None:
        if isinstance(value, list):
            value = Log(value)
        if self.current_view is not None:
            self._views[self.current_view] = value
        else:
            self._branches[self.current_branch] = value

    @property
    def logfile(self) -> Path:
        if self.current_branch == "main":
            return self.logdir / "conversation.jsonl"
        return self.logdir / "branches" / f"{self.current_branch}.jsonl"

    @property
    def name(self) -> str:
        """The name from ChatConfig, or one derived from chat_id."""
        chat_config = ChatConfig.from_logdir(self.logdir)
        return chat_config.name or display_name_from_id(self.chat_id)

    def _write_event_log(self, event_type: str, **extra: object) -> None:
        """Write an event to the event log and optionally a checkpoint.

        Writes a ``message_append``, ``message_edit``, or ``undo`` event
        followed by a checkpoint if one is due. Main events live beside
        ``conversation.jsonl``; branch events live under
        ``branches/<branch>/events.jsonl`` so branch histories stay isolated.
        Silent-noop when the log directory is not set up yet.
        """
        if self.current_branch == "main":
            event_dir = self.logdir
        else:
            event_dir = self.logdir / "branches" / self.current_branch
        event_dir.mkdir(parents=True, exist_ok=True)
        if event_type == eventlog.EVENT_MESSAGE_APPEND:
            # Record the message the caller appended, not ``messages[-1]``: a
            # concurrent-tail merge can leave another writer's message last.
            message = extra.get("message")
            if not isinstance(message, Message):
                if not self.log.messages:
                    return
                message = self.log.messages[-1]

            def build_event(seq: int) -> dict[str, object]:
                return eventlog.build_message_append_event(seq, message)

        elif event_type == eventlog.EVENT_MESSAGE_EDIT:
            snapshot = extra.get("messages")
            messages = list(
                snapshot if isinstance(snapshot, list) else self.log.messages
            )

            def build_event(seq: int) -> dict[str, object]:
                return eventlog.build_message_edit_event(seq, messages)

        elif event_type == eventlog.EVENT_UNDO:
            n_raw = extra.get("n", 1)
            n = n_raw if isinstance(n_raw, int) else 1

            def build_event(seq: int) -> dict[str, object]:
                return eventlog.build_undo_event(seq, n=n)

        else:
            return  # unknown type, skip

        event = eventlog.append_next_event(event_dir, build_event)
        seq = event["seq"]

        # Recovery replays the branch, not its selected compacted view.
        # A view checkpoint would supersede a full-branch repair/edit event.
        if eventlog.should_checkpoint(seq):
            eventlog.write_checkpoint(
                event_dir,
                [m.to_dict() for m in self._branches[self.current_branch].messages],
            )

    def _record_merged_transcript(self) -> None:
        """Record the whole branch transcript after a concurrent-tail merge.

        Used when the merged file does not end with the message just appended:
        that write had already landed and another writer extended it. An
        incremental append would replay our message after theirs.
        """
        self._write_event_log(
            eventlog.EVENT_MESSAGE_EDIT,
            messages=self._branches[self.current_branch].messages,
        )

    def append(self, msg: Message) -> Message:
        """Appends a message to the log, writes the log, prints the message.

        Returns the stored message, which carries its attachment snapshots.

        When on a view branch, implements dual-write:
        - Appends to the current branch (preserves full history)
        - Appends to current view (maintains compacted context)
        """
        self._require_writable_transcript()
        # Store files by content hash and update message with hashes
        msg = self._store_message_files(msg)
        if msg.role == "assistant":
            self.undone_to = None

        # If on a view branch, dual-write to both its branch AND view
        if self.current_view and self.current_view in self._views:
            # A compacted view is a projection of its current branch, not main.
            self._branches[self.current_branch] = self._branches[
                self.current_branch
            ].append(msg)
            if self.current_branch == "main" and self._lossless_log is not None:
                self._lossless_log = self._lossless_log.append(msg)
            elif self.current_branch in self._branch_lossless_logs:
                self._branch_lossless_logs[self.current_branch] = (
                    self._branch_lossless_logs[self.current_branch].append(msg)
                )
            # Also append to the current view
            # (log getter returns view when current_view is set, no setter needed)
            self._views[self.current_view] = self._views[self.current_view].append(msg)
        else:
            # Not on a view, append to current branch normally (no dual-write)
            self.log = self.log.append(msg)
            # Keep lossless snapshot current when on main (manual-compact path)
            if self.current_branch == "main" and self._lossless_log is not None:
                self._lossless_log = self._lossless_log.append(msg)
            elif self.current_branch in self._branch_lossless_logs:
                self._branch_lossless_logs[self.current_branch] = (
                    self._branch_lossless_logs[self.current_branch].append(msg)
                )

        self.write()
        if self._branches[self.current_branch].messages[-1] is msg:
            self._write_event_log(eventlog.EVENT_MESSAGE_APPEND, message=msg)
        else:
            self._record_merged_transcript()
        if not msg.quiet:
            print_msg(msg, oneline=False)
        return msg

    def _store_message_files(
        self, msg: Message, *, preserve_existing: bool = False
    ) -> Message:
        """Store attached files by content hash and return updated message."""
        if not msg.files:
            return msg

        from ..util.file_storage import get_stored_path, store_file

        file_hashes = dict(msg.file_hashes)  # Start with existing hashes
        # Judged on the hashes as loaded: the loop adds snapshots as it goes.
        aliases = (
            _legacy_alias_hashes(msg.files, msg.file_hashes)
            if preserve_existing
            else {}
        )
        for filepath in msg.files:
            # Skip URIs - they can't be stored locally
            if isinstance(filepath, URI):
                continue
            try:
                key = attachment_hash_key(filepath)
                # Before #5991 the attach-time hash was keyed by the path as
                # typed, so a reload missed it and snapshotted the file's
                # current content under the resolved key. That alias is the
                # version the user attached: adopt it.
                alias_hash = aliases.get(key)
                if alias_hash and get_stored_path(
                    self.logdir, alias_hash, filepath.suffix
                ):
                    file_hashes[key] = alias_hash
                existing_hash = file_hashes.get(key)
                if (
                    preserve_existing
                    and existing_hash
                    and get_stored_path(self.logdir, existing_hash, filepath.suffix)
                ):
                    continue
                if not filepath.is_file():
                    continue
                # Store by hash and record the mapping
                file_hash, _stored_name = store_file(self.logdir, filepath)
            except OSError as exc:
                logger.warning("Could not snapshot attached file %s: %s", filepath, exc)
                continue
            # Use full path as key to avoid collisions with same-named files
            file_hashes[key] = file_hash

        if file_hashes == msg.file_hashes:
            return msg
        # Return message with updated hashes (Message is frozen, so replace)
        return replace(msg, file_hashes=file_hashes)

    def _load_snapshotted(self, _name: str, raw: RawTranscript) -> Log:
        """Parse a transcript and snapshot its attachments.

        Snapshotting can replace a message object (a legacy row without file
        hashes, or a deleted store entry) without changing what is on disk, so
        the snapshotted objects are the unchanged-since-load baseline. Keeping
        the raw reads there would make an untouched log look modified, and
        write() would rewrite it from this stale copy over other managers'
        appends.
        """
        log = Log.read_jsonl(raw.path, raw=raw)
        messages = self.snapshot_message_files(log.messages)
        return log.replace(messages=messages, loaded=tuple(messages))

    def _load_branch(self, name: str, raw: RawTranscript) -> Log:
        log = self._load_snapshotted(name, raw)
        if not log.messages and log.persisted_size:
            self._unreadable_transcripts[name] = raw.path
        return log

    @property
    def _lossless_log(self) -> Log | None:
        return self._main_lossless.get("main")

    @_lossless_log.setter
    def _lossless_log(self, log: Log) -> None:
        self._main_lossless["main"] = log

    def snapshot_message_files(self, msgs: list[Message]) -> list[Message]:
        """Snapshot message attachments while preserving valid existing hashes."""
        return [self._store_message_files(msg, preserve_existing=True) for msg in msgs]

    def _require_writable_transcript(self, branch: str | None = None) -> None:
        if branch is None:
            branch = self.current_branch
        self._branches.get(branch)  # parse it: that is what finds it unreadable
        if path := self._unreadable_transcripts.get(branch):
            raise UnreadableConversationError(path)

    def _flush_before_switch(self) -> None:
        # An unreadable current branch is only reachable from an unlocked load,
        # holds nothing of ours to save, and write() would refuse it. Leaving it
        # must not require writing it.
        if self.current_branch not in self._unreadable_transcripts:
            self.write()

    def write(self, branches=True, sync=False) -> None:
        """
        Writes to the conversation log.

        Args:
            branches: Whether to write other branches
            sync: Sync written transcripts, recovery logs and namespace before
                returning. POSIX barrier failures propagate to the caller.
        """
        try:
            self._write_once(branches=branches, sync=sync)
        except BlockingIOError as exc:
            if exc.errno != errno.EAGAIN:
                raise
            # A concurrent writer won every bounded re-read in Log._write_jsonl.
            # That is a lost race, not something the CLI or server caller can
            # act on, so try once more. Each persisted part records its own
            # progress, so a repeat skips what the first attempt already wrote.
            logger.info("Transcript changed during write; retrying once: %s", exc)
            self._write_once(branches=branches, sync=sync)

    def _write_once(self, branches: bool, sync: bool) -> None:
        self._require_writable_transcript()
        # create directory if it doesn't exist
        Path(self.logfile).parent.mkdir(parents=True, exist_ok=True)
        paths: set[Path] = set()

        # Persist the recall archive before advancing the active transcript.
        # A failed archive write must leave the on-disk conversation unchanged.
        # A sibling nobody looked up has no local changes: its file is only synced.
        lossless_path = self.logdir / "lossless.jsonl"
        if self.current_branch != "main" and self._main_lossless.nothing_to_write(
            "main", lossless_path
        ):
            paths.add(lossless_path)
        elif self._lossless_log is not None and self.logdir:
            if self.current_branch == "main" or not _unchanged_since_persisted(
                self._lossless_log, lossless_path
            ):
                self._lossless_log = self._lossless_log.write_jsonl(
                    lossless_path, append=True
                )
            paths.add(lossless_path)

        for branch in self._branch_lossless_logs:
            if not branches and branch != self.current_branch:
                continue
            archive_path = self.logdir / "branch-archives" / f"{branch}.jsonl"
            # A prior append may have written without syncing. Keep unchanged
            # archives in the final durability barrier without rewriting them.
            paths.add(archive_path)
            # One still in the legacy layout is not at archive_path: migrate it.
            if (
                branch != self.current_branch
                and self._branch_lossless_logs.nothing_to_write(branch, archive_path)
            ):
                continue
            archive = self._branch_lossless_logs[branch]
            # A loaded, locally unchanged archive is not ours to rewrite: another
            # manager may have appended since load. Disk-size drift must not turn
            # this no-op into a stale full rewrite via Log._can_append(). An
            # unchanged legacy snapshot must also defer to a migrated archive.
            baseline = (
                archive.loaded
                if branch != self.current_branch and archive.loaded is not None
                else archive.persisted
            )
            if (
                archive.persisted_path is not None
                and archive_path.exists()
                and archive.persisted_size is not None
                and not archive._truncated_in_place(archive_path)
                and len(baseline) == len(archive)
                and all(old is new for old, new in zip(baseline, archive))
            ):
                continue
            archive_path.parent.mkdir(parents=True, exist_ok=True)
            self._branch_lossless_logs[branch] = archive.write_jsonl(
                archive_path, append=True
            )

        # Write the underlying current branch, not its compacted view.
        # Views are persisted separately in views/; main stays in conversation.jsonl.
        if self.current_view is not None:
            branch_log = self._branches[self.current_branch]
            self._branches[self.current_branch] = branch_log.write_jsonl(
                self.logfile, append=True
            )
            paths.add(self.logfile)
        else:
            self.log = self.log.write_jsonl(self.logfile, append=True)
            paths.add(self.logfile)

        # write other branches
        if branches:
            branches_dir = self.logdir / "branches"
            branches_dir.mkdir(parents=True, exist_ok=True)
            for branch in self._branches:
                stored = self.logdir / "conversation.jsonl"
                if branch != "main":
                    stored = branches_dir / f"{branch}.jsonl"
                if self._branches.nothing_to_write(branch, stored):
                    paths.add(stored)
                    continue
                log = self._branches[branch]
                if branch in self._unreadable_transcripts:
                    continue
                if branch == "main":
                    # when on a non-main branch, also persist main to conversation.jsonl
                    if self.current_branch != "main":
                        main_path = self.logdir / "conversation.jsonl"
                        main_path.parent.mkdir(parents=True, exist_ok=True)
                        paths.add(main_path)
                        if not _unchanged_since_persisted(log, main_path):
                            self._branches[branch] = log.write_jsonl(
                                main_path, append=True
                            )
                    continue
                branch_path = branches_dir / f"{branch}.jsonl"
                paths.add(branch_path)
                # The current branch was written above (directly or through
                # its view's underlying branch); others may belong to a
                # concurrent manager, so leave them alone when unchanged here.
                if not _unchanged_since_persisted(log, branch_path):
                    self._branches[branch] = log.write_jsonl(branch_path, append=True)

            # Write view branches
            if self._views:
                views_dir = self.logdir / "views"
                views_dir.mkdir(parents=True, exist_ok=True)
                for view_name in self._views:
                    view_path = views_dir / f"{view_name}.jsonl"
                    paths.add(view_path)
                    if self._views.nothing_to_write(view_name, view_path):
                        continue
                    log = self._views[view_name]
                    if view_name == self.current_view or not _unchanged_since_persisted(
                        log, view_path
                    ):
                        self._views[view_name] = log.write_jsonl(view_path, append=True)

        # Persist model selection trace alongside the conversation
        trace_path = self.write_model_trace()

        # Force sync to disk if requested
        if sync:
            if trace_path is not None:
                paths.add(trace_path)
            for path in paths:
                # Windows requires a writable handle for fsync.
                with path.open("r+b" if os.name == "nt" else "rb") as f:
                    os.fsync(f.fileno())
            event_dirs = {self.logdir}
            if branches:
                event_dirs.update(
                    self.logdir / "branches" / branch
                    for branch in self._branches
                    if branch != "main"
                )
            elif self.current_branch != "main":
                event_dirs.add(self.logdir / "branches" / self.current_branch)
            for directory in event_dirs:
                if (directory / eventlog.EVENT_LOG_NAME).exists():
                    eventlog.sync_events(directory)
            sync_directories(
                {path.parent for path in paths}
                | {directory for directory in event_dirs if directory.exists()},
                root=self._sync_root,
            )

    _TRACE_FILENAME = "model_selection_trace.json"

    def write_model_trace(self) -> Path | None:
        """Persist the active ModelSelectionTrace and return its path.

        Called automatically by write(). No-op when no trace is active in the
        current context (e.g. tests or sessions that pre-date Phase 0).
        """
        from ..model_attestation import get_selection_trace

        trace = get_selection_trace()
        if trace is None:
            return None
        trace_path = self.logdir / self._TRACE_FILENAME
        with NamedTemporaryFile(
            encoding="utf-8",
            mode="w",
            dir=self.logdir,
            prefix=f".{self._TRACE_FILENAME}.",
            suffix=".tmp",
            delete=False,
        ) as temp_file:
            temp_file.write(trace.to_json() + "\n")
            temp_file.flush()
            os.fsync(temp_file.fileno())
            temp_path = Path(temp_file.name)
        try:
            temp_path.replace(trace_path)
        finally:
            temp_path.unlink(missing_ok=True)
        return trace_path

    def read_model_trace(self):
        """Read the persisted ModelSelectionTrace from logdir, or None if absent.

        Returns:
            ModelSelectionTrace if model_selection_trace.json exists, else None.
        """
        from ..model_attestation import ModelSelectionTrace

        trace_path = self.logdir / self._TRACE_FILENAME
        if not trace_path.exists():
            return None
        try:
            data = json.loads(trace_path.read_text(encoding="utf-8"))
            return ModelSelectionTrace.from_dict(data)
        except (json.JSONDecodeError, ValueError):
            logger.warning(
                "Failed to parse model_selection_trace.json in %s", self.logdir
            )
            return None

    def _save_backup_branch(self, type="edit") -> None:
        """backup the current log to a new branch, usually before editing/undoing"""
        branch_prefix = f"{self.current_branch}-{type}-"
        n = len([b for b in self._branches if b.startswith(branch_prefix)])
        name = f"{branch_prefix}{n}"
        self._branches[name] = self.log.replace(persisted=(), loaded=None)
        if self.full_log is not self.log:
            self._branch_lossless_logs[name] = self.full_log.replace(
                persisted=(), loaded=None
            )
        # Saving the backup also flushes the active transcript. If that
        # recovers a failed edit, the recovered log includes foreign rows
        # the caller never saw. Keep the caller's edit boundary for the
        # following undo/edit, which revalidates the published fingerprint.
        local = self.log
        retry = local._retry.undo_rebased
        self.write()
        if retry is not None and retry.edited is not None:
            self.log = local

    def edit(self, new_log: Log | list[Message]) -> None:
        """Edits the log."""
        self._require_writable_transcript()
        self._save_backup_branch(type="edit")
        previous = self.log
        # The edited rows may come from a list or a different Log. Their
        # parent is the current branch snapshot, not the caller's cursor.
        # Preserve any pending directory sync across a subsequent edit.
        new_log = previous.replace(
            messages=list(new_log),
            _retry=_TranscriptRetry(undo_rebased=previous._retry.undo_rebased),
        )
        self._reconcile_branch_history(previous, new_log)
        self.log = self._mark_deleted_acp_prompts(previous, new_log)
        self.write()
        self._write_event_log(eventlog.EVENT_MESSAGE_EDIT)

    def _mark_deleted_acp_prompts(self, previous: Log, updated: Log) -> Log:
        # Main's lossless archive intentionally retains deleted messages. Mark
        # removed ACP prompts there so an in-flight reply cannot mistake edit
        # deletion for compaction. Backup branches retain the pre-edit state.
        # A prompt in the updated view is not deleted, even when an earlier
        # edit removed it: clear its marker in every copy, including
        # ``updated`` itself, and return ``updated``.
        retained_ids = {
            pid
            for m in updated
            if m.role == "user"
            and isinstance(pid := (m.metadata or {}).get("acp_prompt_id"), str)
        }

        def unmark(m: Message) -> Message:
            metadata = m.metadata or {}
            if not (
                m.role == "user"
                and metadata.get("acp_prompt_deleted")
                and metadata.get("acp_prompt_id") in retained_ids
            ):
                return m
            new_metadata = metadata.copy()
            new_metadata.pop("acp_prompt_deleted", None)
            return m.replace(metadata=new_metadata)

        unmarked = [unmark(m) for m in updated]
        if any(new is not old for new, old in zip(unmarked, updated.messages)):
            updated = updated.replace(messages=unmarked)
        # Track every removed ID, separately from the key fallback: duplicate
        # prompts share a key, so a dict keyed on it would drop all but one ID.
        removed_ids: set[str] = set()
        removed: dict[tuple, str | None] = {}
        for m in previous:
            pid = (m.metadata or {}).get("acp_prompt_id")
            if m.role != "user" or not isinstance(pid, str) or pid in retained_ids:
                continue
            removed_ids.add(pid)
            key = (m.timestamp, m.content)
            # A key shared by several removed IDs cannot name one of them.
            removed[key] = pid if removed.get(key, pid) == pid else None

        def mark_copy(messages: list[Message]) -> list[Message]:
            counts = Counter(
                (m.timestamp, m.content) for m in messages if m.role == "user"
            )

            def mark(m: Message) -> Message:
                if m.role != "user":
                    return m
                m = unmark(m)
                metadata = m.metadata or {}
                stored = metadata.get("acp_prompt_id")
                key = (m.timestamp, m.content)
                # A view-local ordinal cannot identify one of several identical
                # untagged archive prompts. Never give them all the deleted ID.
                pid = stored or (removed.get(key) if counts[key] == 1 else None)
                if pid not in removed_ids:
                    return m
                return m.replace(
                    metadata={
                        **metadata,
                        "acp_prompt_id": pid,
                        "acp_prompt_deleted": True,
                    }
                )

            return [mark(m) for m in messages]

        self.map_logs(mark_copy, write=False)
        return updated

    def insert_after(
        self,
        match: Callable[[Message], bool],
        msg: Message,
        *,
        append_if_missing: bool = True,
    ) -> None:
        """Insert ``msg`` right after the first message ``match`` selects.

        Like ``append``, this writes every stored copy of the current branch
        (the branch, its active compacted view and its lossless archive), so
        the message survives switching views. A copy with no matching message
        gets ``msg`` appended at its end, or is left unchanged when
        ``append_if_missing`` is false.
        """
        self._require_writable_transcript()
        msg = self._store_message_files(msg)

        def inserted(log: Log) -> Log:
            messages = list(log.messages)
            index = next((i + 1 for i, m in enumerate(messages) if match(m)), None)
            if index is None:
                if not append_if_missing:
                    return log
                index = len(messages)
            messages.insert(index, msg)
            return log.replace(messages=messages)

        branch = self.current_branch
        self._branches[branch] = inserted(self._branches[branch])
        if self.current_view is not None and self.current_view in self._views:
            self._views[self.current_view] = inserted(self._views[self.current_view])
        if branch == "main" and self._lossless_log is not None:
            self._lossless_log = inserted(self._lossless_log)
        if branch in self._branch_lossless_logs:
            self._branch_lossless_logs[branch] = inserted(
                self._branch_lossless_logs[branch]
            )
        self.write()
        self._write_event_log(
            eventlog.EVENT_MESSAGE_EDIT,
            messages=self._branches[branch].messages,
        )

    def map_logs(
        self,
        fn: Callable[[list[Message]], list[Message]],
        *,
        write: bool = True,
    ) -> bool:
        """Apply ``fn`` to the messages of every stored copy of the current branch.

        The copies are the branch, its lossless archive and its compacted
        views. An inactive view is updated when it was created on the current
        branch. For a view stored before the creating branch was recorded,
        that is only known when the current branch is main and main is the
        only user branch (edit/undo backup branches are ignored for that
        check); otherwise such a view is left alone. The active view is always
        updated.
        Writing through ``self.log`` alone reaches only the active view, so
        a change made under a view would be lost when the conversation later
        runs on full history.
        ``fn`` gets one copy's messages and returns them, reusing the
        message objects it leaves alone. No backup branch is saved. Writes
        when ``write`` is true, and returns whether anything changed.
        """
        self._require_writable_transcript()
        changed = False

        def updated(log: Log) -> Log:
            nonlocal changed
            messages = fn(list(log.messages))
            if len(messages) == len(log.messages) and all(
                new is old for new, old in zip(messages, log.messages)
            ):
                return log
            changed = True
            return log.replace(messages=messages)

        branch = self.current_branch
        self._branches[branch] = updated(self._branches[branch])
        # A named branch can own views too (/compact trim), and so can a
        # selected edit/undo backup. Views without a recorded branch predate
        # the record: they are known to be main's only while on main with main
        # as the sole user branch.
        user_branches = {
            name
            for name in self._branches
            if not _is_backup_branch(name, self._branches)
        }
        sole_main = branch == "main" and user_branches == {"main"}
        views = [
            name
            for name in self._views
            if name == self.current_view
            or self._view_branches.get(name, branch if sole_main else None) == branch
        ]
        for name in views:
            self._views[name] = updated(self._views[name])
        if branch == "main" and self._lossless_log is not None:
            self._lossless_log = updated(self._lossless_log)
        if branch in self._branch_lossless_logs:
            self._branch_lossless_logs[branch] = updated(
                self._branch_lossless_logs[branch]
            )
        if changed and write:
            self.write()
        return changed

    def update_messages(
        self, update: Callable[[Message], Message], *, write: bool = True
    ) -> bool:
        """Apply ``update`` to each message of every stored copy (see ``map_logs``).

        ``update`` returns its argument unchanged to leave a message alone.
        """
        return self.map_logs(
            lambda messages: [update(m) for m in messages], write=write
        )

    def revise(
        self,
        match: Callable[[Message], bool],
        content: str,
        metadata: Callable[[Message], dict | None] | None = None,
    ) -> bool:
        """Set the content of the messages ``match`` selects, in place.

        For a revised transcript (a longer final text for an utterance that
        was already posted), not a user edit: no backup branch is saved.
        Every stored copy of the current branch is updated (see
        ``update_messages``), so switching views afterwards keeps the
        revision. *metadata*, if given, maps a revised message to its new
        metadata. Returns whether anything changed.
        """

        def revise_message(msg: Message) -> Message:
            if not match(msg):
                return msg
            new_metadata = metadata(msg) if metadata else msg.metadata
            if msg.content == content and msg.metadata == new_metadata:
                return msg
            return msg.replace(content=content, metadata=new_metadata)

        changed = self.update_messages(revise_message)
        if changed:
            # The event log sits beside the branch file: record the branch.
            self._write_event_log(
                eventlog.EVENT_MESSAGE_EDIT,
                messages=self._branches[self.current_branch].messages,
            )
        return changed

    def _reconcile_branch_history(self, previous: Log, updated: Log) -> None:
        """Retain hidden inherited history, but replace edited visible messages.

        The backup branch retains the original archive. Main's existing recall
        archive contract is unchanged; this reconciles only branch-owned history.
        Removed archive slots become inert placeholders so saved result IDs do
        not shift. In-place replacements, deletions and tail additions are safe;
        reject insertion/reordering rather than replaying it in a different order.
        """
        if self.current_branch == "main":
            return

        def reconcile(history: Log, *, stable_slots: bool) -> Log:
            # Editor round-trips reconstruct objects but preserve timestamps.
            # Match occurrences, not a set: equal messages may occur twice.
            # Without persisted occurrence IDs a retained subset of identical
            # messages cannot be assigned safely, even after an editor reload.
            # Reject it rather than changing a hidden operation's archive slot.
            for message in previous:
                matches = sum(
                    old.timestamp == message.timestamp and old == message
                    for old in history
                )
                retained = sum(
                    old.timestamp == message.timestamp and old == message
                    for old in previous
                )
                kept = sum(
                    old.timestamp == message.timestamp and old == message
                    for old in updated
                )
                if matches > retained or (0 < kept < matches):
                    raise ValueError(
                        "Cannot apply an ambiguous retained occurrence inside "
                        "compacted branch history; identical hidden messages exist."
                    )
            remaining = list(enumerate(history.messages))
            visible_slots: dict[int, int] = {}
            for position, message in enumerate(previous):
                match = next(
                    (
                        (i, slot)
                        for i, (slot, old) in enumerate(remaining)
                        if old.timestamp == message.timestamp and old == message
                    ),
                    None,
                )
                if match is not None:
                    i, slot = match
                    visible_slots[position] = slot
                    remaining.pop(i)

            available = list(enumerate(previous.messages))
            replacements: dict[int, Message] = {}
            additions: list[Message] = []
            last_slot = -1
            for message in updated:
                match = next(
                    (
                        (i, position)
                        for i, (position, old) in enumerate(available)
                        if old.timestamp == message.timestamp and old == message
                    ),
                    None,
                )
                if match is None:
                    candidates = [
                        (i, position)
                        for i, (position, old) in enumerate(available)
                        if old.timestamp == message.timestamp
                        and old.role == message.role
                        and old.call_id == message.call_id
                    ]
                    if len(candidates) > 1:
                        raise ValueError(
                            "Cannot apply an ambiguous replacement inside compacted "
                            "branch history; retain the original message identity."
                        )
                    match = candidates[0] if candidates else None
                if match is None:
                    additions.append(message)
                    continue
                i, position = match
                available.pop(i)
                matched_slot = visible_slots.get(position)
                if matched_slot is None:
                    # Summary/catalog context is not part of full history.
                    continue
                if matched_slot < last_slot or additions:
                    raise ValueError(
                        "Cannot reorder or insert messages inside compacted branch "
                        "history; edit in place, remove messages, or append instead."
                    )
                last_slot = matched_slot
                replacements[matched_slot] = message

            slots = set(visible_slots.values())
            result: list[Message] = []
            for slot, message in enumerate(history):
                if slot in replacements:
                    result.append(replacements[slot])
                elif slot not in slots:
                    result.append(message)
                elif stable_slots:
                    # Recall IDs are positional. Retire removed slots without
                    # retaining executable todo commands or shifting later IDs.
                    result.append(
                        Message(
                            "system",
                            "",
                            timestamp=message.timestamp,
                            hide=True,
                            ui_only=True,
                        )
                    )
            return Log(result + additions)

        branch = self._branches[self.current_branch]
        archive = self._branch_lossless_logs.get(self.current_branch)
        if archive is None and self.current_view:
            archive = branch
        reconciled_archive = (
            reconcile(archive, stable_slots=True) if archive is not None else None
        )
        reconciled_branch = (
            reconcile(branch, stable_slots=False) if self.current_view else None
        )
        # Compute both before mutating either: unsupported edits are atomic.
        if reconciled_archive is not None:
            self._branch_lossless_logs[self.current_branch] = reconciled_archive
        if reconciled_branch is not None:
            self._branches[self.current_branch] = reconciled_branch

    def undo(self, n: int = 1, quiet=False) -> None:
        """Removes the last ``n`` messages from the log.

        A trailing ``/undo`` command line counts like any other message: the
        command wrapper auto-undoes it before ``cmd_undo`` runs.
        """
        self._require_writable_transcript()
        # Skip the backup only when every removed message is a user command.
        # A prompt starting with an absolute path is ordinary conversation.
        if n > 0 and any(
            msg.role != "user" or not is_message_command(msg.content)
            for msg in self.log.messages[-n:]
        ):
            self._save_backup_branch(type="undo")

        peek = self.log[-1] if self.log else None
        if not peek:
            self.write()
            print("[yellow]Nothing to undo.[/]")
            return

        if not quiet:
            print("[yellow]Undoing messages:[/yellow]")
        previous = self.log
        updated = previous
        for _ in range(n):
            if not updated:
                break
            undid = updated[-1]
            updated = updated.pop()
            if not quiet:
                # The model's or a tool's text: no sequence or markup of its own.
                start = escape(
                    textwrap.shorten(
                        strip_escape_sequences(undid.content),
                        width=50,
                        placeholder="...",
                    )
                )
                print(f"[red]  {undid.role}: {start}[/]")
            peek = updated[-1] if updated else None
        self._reconcile_branch_history(previous, updated)
        self.log = self._mark_deleted_acp_prompts(previous, updated)
        self.write()
        self._write_event_log(eventlog.EVENT_UNDO, n=n)

    @classmethod
    def load(
        cls,
        logdir: PathLike,
        initial_msgs: list[Message] | None = None,
        branch: str = "main",
        create: bool = False,
        lock: bool = True,
        **kwargs,
    ) -> "LogManager":
        """Load history and establish ownership under cleanup's lifecycle gate."""
        from contextlib import nullcontext

        from .locking import conversation_lifecycle_lock

        if str(logdir).endswith(".jsonl"):
            logdir = Path(logdir).parent
        logdir = Path(logdir)
        if not logdir.is_absolute():
            # Resolve once, relative to the logs root rather than the current workspace.
            logdir = get_logs_dir() / logdir
        locking = lock and "PYTEST_CURRENT_TEST" not in os.environ
        if create:
            logdir.parent.mkdir(parents=True, exist_ok=True)
        gate = conversation_lifecycle_lock(logdir) if locking else nullcontext()
        with gate:
            return cls._load_owned(
                logdir,
                initial_msgs,
                branch,
                create,
                lock,
                _lifecycle_locked=locking,
                **kwargs,
            )

    @classmethod
    def _load_owned(
        cls,
        logdir: Path,
        initial_msgs: list[Message] | None,
        branch: str,
        create: bool,
        lock: bool,
        **kwargs,
    ) -> "LogManager":
        """Load the normalized directory under the caller's startup admission."""
        if branch == "main":
            logfile = logdir / "conversation.jsonl"
        else:
            logfile = logdir / f"branches/{branch}.jsonl"

        sync_root = existing_parent(logdir)
        if not Path(logfile).exists():
            if create:
                # logger.debug(f"Creating new logfile {logfile}")
                Path(logfile).parent.mkdir(parents=True, exist_ok=True)
                Log([]).write_jsonl(logfile)
            else:
                raise FileNotFoundError(f"Could not find logfile {logfile}")

        log = Log.read_jsonl(logfile)
        # The tolerant reader may skip every row of a damaged or incompatible
        # transcript. Do not let the first write replace it with a fresh chat.
        unreadable = not log.messages and bool(log.persisted_size)
        if unreadable and (lock or create or initial_msgs is not None):
            raise UnreadableConversationError(logfile)
        msgs = log.messages or initial_msgs or []
        manager = cls(msgs, logdir=logdir, branch=branch, lock=lock, **kwargs)
        manager._sync_root = sync_root
        # Read-only consumers such as search can examine the empty view. Some
        # callers also write with lock=False under their own lock, so a plain
        # unlocked load of this transcript must still prohibit later writes.
        if unreadable:
            manager._unreadable_transcripts[branch] = logfile
        if not log.messages:
            # A zero-byte file still gets a cursor at offset 0 with the file's
            # identity, so the first write takes the append path and merges
            # rows another writer appended meanwhile instead of replacing the
            # file. ``loaded`` stays unset: initial messages are ours to write.
            branch_log = manager._branches[manager.current_branch]
            manager._branches[manager.current_branch] = branch_log.replace(
                persisted=log.persisted,
                persisted_path=log.persisted_path,
                persisted_size=log.persisted_size,
                persisted_file_id=log.persisted_file_id,
            )
        else:
            # Attach append-cursor metadata to the branch we just loaded, not
            # to manager.log — that may already be a restored compacted view.
            branch_log = manager._branches[manager.current_branch]
            manager._branches[manager.current_branch] = branch_log.replace(
                loaded=tuple(branch_log.messages),
                persisted=log.persisted,
                persisted_path=log.persisted_path,
                persisted_size=log.persisted_size,
                persisted_file_id=log.persisted_file_id,
            )
        return manager

    def preserve_lossless_log(self) -> None:
        """Write the current branch's full history to its lossless.jsonl.

        Call before manual compaction to ensure the original transcript is
        preserved even after the active branch log is replaced. Raises on
        failure so callers can abort before touching the active transcript.
        """
        self._require_writable_transcript()
        if not self.logdir:
            return
        lossless_path = (
            self.logdir / "lossless.jsonl"
            if self.current_branch == "main"
            else self.logdir / "branch-archives" / f"{self.current_branch}.jsonl"
        )
        lossless_path.parent.mkdir(parents=True, exist_ok=True)
        # Re-compaction must not overwrite the branch's full transcript with
        # its already compacted active log, or import divergent main history.
        written = self.full_log.write_jsonl(lossless_path, append=True)
        if self.current_branch == "main":
            self._lossless_log = written
        else:
            self._branch_lossless_logs[self.current_branch] = written

    def branch(self, name: str) -> None:
        """Switches to a branch."""
        self._require_writable_transcript(name)
        if name not in self._branches:
            # Creating a branch inherits history; an unreadable source is not
            # an empty history, even if a readable view is selected.
            self._require_writable_transcript()
        self._flush_before_switch()
        if name == self.current_branch:
            return
        if name not in self._branches:
            logger.info(f"Creating a new branch '{name}'")
            self._branches[name] = self.log.replace(persisted=(), loaded=None)
            if self.full_log is not self.log:
                self._branch_lossless_logs[name] = self.full_log.replace(
                    persisted=(), loaded=None
                )
        self.current_branch = name
        self.current_view = None
        if name == "main":
            self._restore_current_view()

    def diff(self, branch: str) -> str | None:
        """Prints the diff between the current branch and another branch."""
        if branch not in self._branches:
            logger.warning(f"Branch '{branch}' does not exist.")
            return None

        # walk the log forwards until we find a message that is different
        diff_i: int | None = None
        for i, (msg1, msg2) in enumerate(zip_longest(self.log, self._branches[branch])):
            diff_i = i
            if msg1 != msg2:
                break
        else:
            # no difference
            return None

        # output the continuing messages on the current branch as +
        # and the continuing messages on the other branch as -
        diff = [f"+ {msg.format()}" for msg in self.log[diff_i:]]
        diff.extend(f"- {msg.format()}" for msg in self._branches[branch][diff_i:])

        if diff:
            return "\n".join(diff)
        return None

    # ==================== View Branch Methods ====================
    # Views are compacted versions of the conversation stored separately.
    # When on a view, new messages go to BOTH master AND the view (dual-write).

    def create_view(self, name: str, log: Log | list[Message]) -> None:
        """Create a new view branch with compacted content.

        The view belongs to the current branch; see :meth:`map_logs`.

        Args:
            name: View name (e.g., 'compacted-001')
            log: The compacted log to store
        """
        self._require_writable_transcript()
        if isinstance(log, list):
            log = Log(log)
        self._views[name] = log

        # Write to views directory
        views_dir = self.logdir / "views"
        views_dir.mkdir(parents=True, exist_ok=True)
        view_path = views_dir / f"{name}.jsonl"
        # Owner first: a view without one is treated as possibly main's.
        # Re-read it: another manager may have created views since we loaded.
        self._view_branches |= self._load_view_branches()
        self._view_branches[name] = self.current_branch
        self._persist_view_branches()
        self._views[name] = log.write_jsonl(view_path)
        logger.info(f"Created view branch: {name} ({len(log)} messages)")

    def switch_view(self, name: str) -> None:
        """Switch to a view branch.

        Args:
            name: View name to switch to
        """
        if name not in self._views:
            raise ValueError(f"View '{name}' does not exist")
        self._flush_before_switch()  # Save current state first
        self.current_view = name
        self._persist_current_view()
        # log getter now returns view when current_view is set
        logger.info(f"Switched to view: {name}")

    def switch_to_master(self) -> None:
        """Switch back to master (full uncompacted history)."""
        self._flush_before_switch()  # Save current state first
        self.current_view = None
        self._persist_current_view()
        # log getter now returns branch when current_view is None
        logger.info("Switched to master branch")

    def _view_branches_path(self) -> Path:
        return self.logdir / "views" / ".branches.json"

    def _load_view_branches(self) -> dict[str, str]:
        """The branch each stored view was created on, where recorded."""
        try:
            data = json.loads(self._view_branches_path().read_text(encoding="utf-8"))
        except FileNotFoundError:
            return {}
        except (OSError, ValueError) as e:
            logger.warning("Could not read view branches: %s", e)
            return {}
        if not isinstance(data, dict):
            logger.warning("Ignoring invalid view branches: %r", data)
            return {}
        return {k: v for k, v in data.items() if isinstance(v, str)}

    def _persist_view_branches(self) -> None:
        path = self._view_branches_path()
        tmp = path.with_name(path.name + ".tmp")
        try:
            tmp.write_text(json.dumps(self._view_branches), encoding="utf-8")
            tmp.replace(path)
        except OSError as e:
            logger.warning("Could not persist view branches: %s", e)

    def _current_view_marker(self) -> Path:
        return self.logdir / "views" / ".current"

    def _persist_current_view(self) -> None:
        """Record the active main view so the next main load restores it."""
        # Non-main views are intentionally not restored because doing so would
        # redirect later appends away from the requested branch. They must not
        # overwrite or clear the marker owned by the main branch either.
        # Inspecting an unreadable main may select views in memory only.
        if (
            self.current_branch != "main"
            or self.current_branch in self._unreadable_transcripts
        ):
            return
        marker = self._current_view_marker()
        if self.current_view is None:
            try:
                marker.unlink()
            except FileNotFoundError:
                return
            except OSError as e:
                logger.warning("Could not clear current view marker: %s", e)
            return
        try:
            marker.parent.mkdir(parents=True, exist_ok=True)
            marker.write_text(self.current_view + "\n", encoding="utf-8")
        except OSError as e:
            logger.warning("Could not persist current view marker: %s", e)

    def _restore_current_view(self) -> None:
        """Restore the active view from the on-disk marker, if valid."""
        marker = self._current_view_marker()
        try:
            name = marker.read_text(encoding="utf-8").strip()
        except FileNotFoundError:
            return
        except OSError as e:
            logger.warning("Could not read current view marker: %s", e)
            return
        if not name or "/" in name or "\\" in name or name not in self._views:
            logger.warning("Ignoring invalid current view marker: %r", name)
            return
        view = self._views[name]
        if not view.messages and view.persisted_size:
            # Bytes but no readable rows: selecting it would hide the readable
            # history. Stay on master; a rewrite keeps its rows in a sidecar.
            logger.warning(
                "Ignoring current view %r: %s has no readable messages",
                name,
                view.persisted_path,
            )
            return
        self.current_view = name
        logger.info("Restored active view: %s", name)

    def get_next_view_name(self) -> str:
        """Generate the next sequential view name."""
        existing = [
            int(v.split("-")[1])
            for v in self._views
            if v.startswith("compacted-") and v.split("-")[1].isdigit()
        ]
        next_num = max(existing, default=0) + 1
        return f"compacted-{next_num:03d}"

    @property
    def full_log(self) -> Log:
        """Full history owned by the current branch, including its inherited prefix."""
        if self.current_branch == "main":
            return self.master_log
        return self._branch_lossless_logs.get(
            self.current_branch, self._branches[self.current_branch]
        )

    @property
    def master_log(self) -> Log:
        """Get the master log (always the full lossless history)."""
        if self._lossless_log is not None:
            return self._lossless_log
        return self._branches.get("main", self._branches[self.current_branch])

    @property
    def history_log(self) -> Log:
        """The current branch's full history, ignoring a compacted view.

        ``log`` returns the active view once compaction has replaced what the
        model sees. A view is a summary plus a retained tail, so messages it
        summarised are gone. Hooks whose state must survive compaction (the
        policy-block budget counts ``[policy-block]`` markers) have to read this
        instead, or compaction silently resets their counter mid-episode.

        A non-main branch created from a compacted view stores that view as
        the branch log and the inherited full history in
        ``_branch_lossless_logs``. ``full_log`` already reads that archive.
        """
        return self.full_log

    def fork(self, name: str) -> None:
        """
        Copy the conversation folder to a new name and continue there.

        A workspace inside the folder is copied with it. The lock moves along:
        the original can be opened elsewhere, the fork can't. If any step fails,
        the original stays open and locked, and the partial copy is removed.
        """
        from contextlib import nullcontext

        from .locking import conversation_lifecycle_lock

        validate_conversation_id(name)
        self.write()
        source, chat_id, old_sync_root = self.logdir, self.chat_id, self._sync_root
        dest = resolve_path(get_logs_dir() / name)
        sync_root = existing_parent(dest)
        dest.parent.mkdir(parents=True, exist_ok=True)
        locked = self._lock_fd is not None or self._windows_lock_key is not None
        old_lock = self._lock_state()
        transcripts = [(logs, logs.entries()) for logs in self._transcripts()]
        # Another process opening the fork waits here until it is complete.
        with conversation_lifecycle_lock(dest) if locked else nullcontext():
            dest.mkdir()
            try:
                self._copy_logdir(source, dest)
                self.logdir, self.chat_id, self._sync_root = dest, name, sync_root
                if locked:
                    self._set_lock_state((None, None, None))
                    self._open_lock()
                self._point_files_at_copy(source, dest)
                self.write()
            except BaseException:
                if locked:
                    if self._lock_state() != old_lock:
                        self._release_lock()
                    self._set_lock_state(old_lock)
                self.logdir, self.chat_id = source, chat_id
                self._sync_root = old_sync_root
                for logs, entries in transcripts:
                    logs.restore(entries)
                shutil.rmtree(dest, ignore_errors=True)
                raise
            if locked:
                new_lock = self._lock_state()
                self._set_lock_state(old_lock)
                self._release_lock()
                self._set_lock_state(new_lock)

    def _lock_state(self) -> "_LockState":
        return getattr(self, "_lockfile", None), self._lock_fd, self._windows_lock_key

    def _set_lock_state(self, state: "_LockState") -> None:
        lockfile, self._lock_fd, self._windows_lock_key = state
        if lockfile is not None:
            self._lockfile = lockfile

    def _transcripts(self) -> tuple[LazyLogs, ...]:
        return (
            self._branches,
            self._views,
            self._main_lossless,
            self._branch_lossless_logs,
        )

    def _point_files_at_copy(self, source: Path, dest: Path) -> None:
        """Name the fork's own copies of attached files, not the original's."""
        from .fork import point_messages_at_workspace_copy

        for logs in self._transcripts():
            for name, log in list(logs.items()):
                messages = point_messages_at_workspace_copy(log.messages, source, dest)
                if any(new is not old for new, old in zip(messages, log.messages)):
                    logs[name] = log.replace(messages=messages)

    @staticmethod
    def _copy_logdir(source: Path, dest: Path) -> None:
        """Copy a conversation folder, giving the copy its own workspace."""
        from .fork import _retarget_links, copy_workspace_for_fork

        workspace: Path | None = None
        try:
            config = ChatConfig.from_logdir(source, create_workspace=False)
            if config._logdir is not None and not config._degraded:
                workspace = resolve_path(config.workspace)
        except ValueError:
            pass  # unreadable config: copy the folder as it is
        root = resolve_path(source)
        own = (
            workspace
            if workspace and workspace != root and workspace.is_relative_to(root)
            else None
        )

        def ignore(directory: str, names: list[str]) -> list[str]:
            if Path(directory) == source:
                skipped = [".lock", "file-history"]
            else:
                skipped = []
            if own and resolve_path(Path(directory)) == own.parent:
                skipped.append(own.name)  # copied below
            return skipped

        shutil.copytree(source, dest, symlinks=True, ignore=ignore, dirs_exist_ok=True)
        copy = dest if workspace == root else None
        if own:
            copy = copy_workspace_for_fork(own, source, dest)
        if copy is not None and (dest / "config.toml").exists():
            replace(config, _logdir=dest, workspace=copy).save()
        _retarget_links(dest, [source])

    def to_dict(self, branches=False) -> dict:
        """Returns a dict representation of the log, for clients of the server."""

        def rows(msgs: Iterable[Message]) -> list[dict]:
            return [
                {**msg.to_dict(), "timestamp": isoformat_with_offset(msg.timestamp)}
                for msg in msgs
            ]

        d: dict[str, Any] = {
            "id": self.chat_id,
            "name": self.name,
            "log": rows(self.log),
            "logfile": str(self.logfile),
        }
        if branches:
            d["branches"] = {
                branch: rows(self.log if branch == self.current_branch else msgs)
                for branch, msgs in self._branches.items()
            }
        return d


def prune_ephemeral_messages(msgs: list[Message]) -> list[Message]:
    """Remove messages whose ephemeral_ttl has been exceeded.

    ``ephemeral_ttl=N`` means: keep the message for N later assistant turns, then drop it.
    Walk backward counting assistant messages seen *after* each message; drop
    ephemeral messages once the count exceeds their TTL.  Pinned messages are
    never dropped regardless of TTL.
    """
    assistant_turns_after = 0
    kept_reversed: list[Message] = []

    for msg in reversed(msgs):
        if msg.pinned:
            kept_reversed.append(msg)
            if msg.role == "assistant":
                assistant_turns_after += 1
            continue

        ttl = msg.ephemeral_ttl
        if ttl is not None and assistant_turns_after > ttl:
            # Expired — drop from context window (not from the log on disk).
            # Do NOT increment assistant_turns_after: dropped messages must not
            # inflate the turn count seen by earlier messages with longer TTLs.
            continue

        kept_reversed.append(msg)
        if msg.role == "assistant":
            assistant_turns_after += 1

    pruned = list(reversed(kept_reversed))

    # Enforce tool call / tool result atomicity: dropping an assistant message
    # that contains tool calls must also drop its companion tool results, and
    # vice versa — otherwise the Responses API returns 400.
    pruned = _drop_orphaned_tool_pairs(msgs, pruned)

    return _merge_consecutive_messages(pruned)


def _merge_consecutive_messages(msgs: list[Message]) -> list[Message]:
    """Merge adjacent same-role messages created by ephemeral pruning.

    Dropping an assistant turn between two user turns creates a sequence strict
    providers reject.  Merge the adjacent messages while preserving attachments
    and message flags via Message.concat().

    Exceptions: system messages with a call_id are structured tool results,
    the explicit prompt-cache boundary must remain a standalone message, and
    messages from different prompt generations must stay separate. Concat keeps
    the first message's metadata, so merging generations would send stale +
    current instructions under the earlier generation marker.
    Merging tool results would discard all but the first call_id, causing
    providers that use the Responses API (Codex/OpenAI) to return 400 "No tool
    output found for function call <id>" on the next multi-tool-call turn.
    """
    from ..prompts import SYSTEM_PROMPT_CACHE_BOUNDARY

    def _generation(msg: Message) -> str | None:
        if not msg.metadata:
            return None
        value = msg.metadata.get("prompt_generation")
        return value if isinstance(value, str) else None

    def _has_compaction_block(m: Message) -> bool:
        return bool(m.metadata and m.metadata.get("anthropic_compaction_block"))

    merged: list[Message] = []
    for msg in msgs:
        if (
            merged
            and merged[-1].role == msg.role
            and not msg.call_id
            and not merged[-1].call_id
            and msg.content != SYSTEM_PROMPT_CACHE_BOUNDARY
            and merged[-1].content != SYSTEM_PROMPT_CACHE_BOUNDARY
            and _generation(merged[-1]) == _generation(msg)
            and not _has_compaction_block(msg)
            and not _has_compaction_block(merged[-1])
            # Responses assistant items carry distinct phases/boundaries. Concat
            # keeps only the first metadata and would silently discard the rest.
            and not (msg.metadata or {}).get("responses_output")
            and not (merged[-1].metadata or {}).get("responses_output")
        ):
            merged[-1] = merged[-1].concat(msg)
        else:
            merged.append(msg)
    return merged


def ephemeral_cache_boundary(
    msgs_after_pruning: list[Message],
) -> int | None:
    """Return the index (in msgs_after_pruning) of the last message before the
    first surviving ephemeral message, or None if no ephemeral messages remain.

    This is the stable boundary that should receive a cache breakpoint: it's the
    last message in the non-ephemeral prefix that will remain stable across turns
    as the ephemeral block continues to expire.
    """
    first_ephemeral_idx = next(
        (i for i, m in enumerate(msgs_after_pruning) if m.ephemeral_ttl is not None),
        None,
    )
    if first_ephemeral_idx is None or first_ephemeral_idx == 0:
        return None
    return first_ephemeral_idx - 1


def _active_prompt_generation(msgs: list[Message]) -> list[Message]:
    """Move the newest generated prompt to the front of provider context.

    Runtime configuration changes append a marked prompt generation. Older
    generated prompts remain on disk for auditability, while the provider gets
    only the newest generation followed by intact conversation history. The
    unmarked contiguous pinned-system prefix is the legacy startup prompt.
    """
    latest = next(
        (
            msg.metadata["prompt_generation"]
            for msg in reversed(msgs)
            if msg.metadata and "prompt_generation" in msg.metadata
        ),
        None,
    )
    if latest is None:
        return msgs

    legacy_prompt_ids: set[int] = set()
    for msg in msgs:
        if (
            msg.role != "system"
            or not msg.pinned
            or (msg.metadata and "prompt_generation" in msg.metadata)
        ):
            break
        legacy_prompt_ids.add(id(msg))

    active = [
        msg
        for msg in msgs
        if msg.metadata and msg.metadata.get("prompt_generation") == latest
    ]
    history = [
        msg
        for msg in msgs
        if id(msg) not in legacy_prompt_ids
        and not (msg.metadata and "prompt_generation" in msg.metadata)
    ]
    return active + history


def _hoist_resume_msgs(msgs: list[Message]) -> list[Message]:
    """Move resume-only prompt messages into the leading system block.

    Resume messages (e.g. a re-applied agent profile) are ``append``-ed to the
    log for a truthful chronology, but a trailing system message is
    down-converted to user content by providers without native
    mid-conversation system messages, and it is dropped when a newer
    replacement prompt generation supersedes the legacy prompt block. Provider
    context therefore hoists the newest message per ``resume_key`` to just
    after the leading system block.

    Only the newest message per key survives: a changed profile appends a new
    copy and the superseded copy must not stay provider-visible. A resume
    message already embedded in the active prompt generation (e.g. a /model or
    /tools switch carried the profile into the replacement prompt) is dropped —
    sending both copies would duplicate the instructions in model context.
    """
    # A message written for another process's run stays on disk but is not sent.
    msgs = [m for m in msgs if not (m.metadata and is_other_run_msg(m))]
    latest: dict[str, Message] = {}
    for msg in msgs:
        key = msg.metadata.get("resume_key") if msg.metadata else None
        if key:
            latest[key] = msg
    if not latest:
        return msgs

    # The persisted startup prompt (the leading system block) can also carry a
    # profile captured at conversation creation — it is not a prompt_generation,
    # so it needs its own embedding check.
    leading_len = 0
    for m in msgs:
        if m.role != "system":
            break
        leading_len += 1
    embed_bases = [
        m for m in msgs if m.metadata and "prompt_generation" in m.metadata
    ] + list(msgs[:leading_len])

    # Drop resume messages whose content is already embedded in a replacement
    # prompt generation that survived the generation filter (it is in `msgs`),
    # or in the persisted startup prompt.
    embedded: set[str] = set()
    embedded_ids: set[int] = set()
    for key, msg in latest.items():
        content = msg.content if isinstance(msg.content, str) else ""
        # A shortened section is also contained in the longer one it replaces.
        replaces = (msg.metadata or {}).get("resume_replaces")
        if content and any(
            m is not msg
            and isinstance(m.content, str)
            and content in (m.content.replace(replaces, "") if replaces else m.content)
            for m in embed_bases
        ):
            embedded.add(key)
            embedded_ids.add(id(msg))
    for key in embedded:
        del latest[key]

    # Keys whose newest copy is embedded are fully superseded: drop every saved
    # copy of that key, not just the newest, or an older profile would stay
    # provider-visible alongside the current instructions in the replacement.
    keys = set(latest) | embedded
    remaining = [
        m
        for m in msgs
        if id(m) not in embedded_ids
        and not (m.metadata and m.metadata.get("resume_key") in keys)
    ]
    if not latest:
        # Every resume message was embedded in a prompt generation; drop them all.
        return remaining

    # Older copies of a key may be embedded verbatim in the persisted startup
    # prompt (legacy conversations captured the profile there at creation).
    # Strip those embedded copies from the provider-visible leading block so
    # the hoisted newest copy is the only version the model sees.
    older_copies = [
        m.content
        for m in msgs
        if m.metadata
        and m.metadata.get("resume_key") in latest
        and id(m) != id(latest[m.metadata["resume_key"]])
        and isinstance(m.content, str)
        and m.content
    ]
    # The startup prompt records its own profile section; the message names it.
    older_copies += [
        replaces
        for m in latest.values()
        if (replaces := (m.metadata or {}).get("resume_replaces"))
    ]
    if older_copies:
        stripped: list[Message] = []
        for i, m in enumerate(remaining):
            if i >= leading_len or not isinstance(m.content, str):
                stripped.append(m)
                continue
            content = m.content
            # Strip full sections before historical prefixes, or an edited
            # profile's trailing instructions can survive its removal.
            for old in sorted(older_copies, key=len, reverse=True):
                if old in content:
                    content = content.replace(old, "", 1)
            stripped.append(m if content == m.content else replace(m, content=content))
        remaining = stripped

    # A prompt section captured at conversation creation (e.g. an agent
    # profile) is a standalone message in the startup block with the same
    # "# <Section>:" header as the re-applied copy, but no resume_key
    # metadata. When a newer copy of the same section is hoisted, replace the
    # legacy section instead of sending both versions to the model.
    # Scoped to known section kinds: a generic first-line prefix match could
    # drop an unrelated user-authored section that happens to share the header.
    # The core prompt is never such a section: it holds the user's --system text,
    # which may start with the same header. Before v0.34.0 a profile was added
    # after the core prompt; since then it is joined into it.
    SECTION_HEADER_BY_KEY = {"agent_profile": "# Agent Profile:"}
    drop_prefixes = {
        SECTION_HEADER_BY_KEY[key] for key in latest if key in SECTION_HEADER_BY_KEY
    }
    if drop_prefixes:

        def _is_standalone_profile_section(content: str, prefix: str) -> bool:
            """Return True only if content is a pure profile section.

            A pure section starts with the known prefix and contains no other
            top-level section headers (lines starting with ``# `` and ending
            with ``:``).  This guards against dropping a user-authored startup
            message that happens to begin with ``# Agent Profile:`` but also
            carries other content beyond the profile block.
            """
            if not content.startswith(prefix):
                return False
            for line in content.split("\n")[1:]:
                if line.startswith("# ") and line.rstrip().endswith(":"):
                    return False
            return True

        startup = list(itertools.takewhile(lambda m: m.role == "system", remaining))
        # A failed start can log an unpinned error before the core prompt.
        core = next((m for m in startup if m.pinned), startup[0] if startup else None)
        sections = {id(m) for m in startup if m is not core}
        remaining = [
            m
            for m in remaining
            if not (
                id(m) in sections
                and isinstance(m.content, str)
                # A prompt that records its profile needs no guess from its text.
                and "prompt_profile" not in (m.metadata or {})
                and any(
                    _is_standalone_profile_section(m.content, p) for p in drop_prefixes
                )
            )
        ]

    insert_at = 0
    for msg in remaining:
        if msg.role != "system" or (
            msg.metadata and msg.metadata.get("resume_key") in keys
        ):
            break
        insert_at += 1

    hoisted = [latest[key] for key in latest]
    return remaining[:insert_at] + hoisted + remaining[insert_at:]


def prepare_messages(
    msgs: list[Message],
    workspace: Path | None = None,
    logdir: Path | None = None,
    *,
    limit: bool = True,
) -> list[Message]:
    """
    Prepares the messages before sending to the LLM.
    - Takes the stored gptme conversation log
    - Enhances it with context such as file contents
    - Transforms it to the format expected by LLM providers

    ``limit=False`` skips the last-resort ``limit_log`` window cut. Callers that
    bound the request themselves (the compaction summarizer, which chunk-summarizes
    what does not fit) must see the whole history: ``limit_log`` would silently
    drop the oldest messages before they could be summarized.
    """

    from gptme.llm.models import get_default_model  # fmt: skip

    # Drop UI/status messages (compaction progress, hook notices). They are kept
    # in the log for display but must never be sent to the provider: they are not
    # model-facing content, they inflate the measured token count, and they can
    # break strict providers (e.g. a status message between a tool call and its
    # result). Filtering here is the single provider-visibility gate.
    filtered = [m for m in msgs if not m.ui_only]

    # A runtime model/tool change appends a replacement generated prompt. Keep
    # the historical prompts on disk, but only send the newest generation.
    # Must run BEFORE merging consecutive same-role turns: a ui_only status
    # between two generations would otherwise glue them together (concat keeps
    # the earlier generation marker) and the provider would see stale + current
    # instructions as one prompt.
    msgs = _active_prompt_generation(filtered)

    # Resume-only prompt messages (e.g. a re-applied agent profile) live at the
    # end of the log but belong in the leading system block for the provider.
    msgs = _hoist_resume_msgs(msgs)

    # Always merge after the filter/reorder. A length-change guard misses the
    # same-count case: a single tagged prompt sitting between two same-role
    # turns is pulled to the front without dropping a message, leaving those
    # turns adjacent. ui_only filtering can also drop a separator. The helper
    # is a no-op when nothing is adjacent.
    msgs = _merge_consecutive_messages(msgs)

    # Enrich with enabled context enhancements (RAG, fresh context)
    msgs = enrich_messages_with_context(msgs, workspace)

    # Prune expired ephemeral messages (e.g. thinking blocks).
    # Adjacent same-role messages created by pruning are merged before provider
    # formatting; strict APIs reject consecutive user/assistant turns.
    msgs_pruned = prune_ephemeral_messages(msgs)
    if len(msgs) != len(msgs_pruned):
        logger.debug(
            "Pruned/merged "
            f"{len(msgs) - len(msgs_pruned)} messages during ephemeral cleanup"
        )

    model = get_default_model()
    if model is None:
        raise ValueError("No model loaded")

    # Last-resort hard limit against the provider window.
    # This should never fire in normal operation — compaction (via the TURN_POST
    # autocompact hook) keeps the log below the context budget before we get here.
    # If it fires, something bypassed compaction; log a warning so it's visible.
    msgs_limited = _merge_consecutive_messages(
        limit_log(msgs_pruned) if limit else msgs_pruned
    )
    if len(msgs_pruned) != len(msgs_limited):
        tokens_before = len_tokens(msgs_pruned, model.model)
        tokens_after = len_tokens(msgs_limited, model.model)
        logger.warning(
            "limit_log fired as last resort: dropped %d messages (%d→%d tokens). "
            "Compaction should have prevented this — check autocompact is enabled.",
            len(msgs_pruned) - len(msgs_limited),
            tokens_before,
            tokens_after,
        )

    # Evidence replay: re-inject relevant earlier messages lost to compaction.
    # Enabled with GPTME_EVIDENCE_REPLAY=1. Only activates when logdir is known.
    if env_flag("GPTME_EVIDENCE_REPLAY") and logdir is not None:
        master_logfile = logdir / "conversation.jsonl"
        if master_logfile.exists():
            from ..util.replay import inject_relevant_evidence  # fmt: skip

            msgs_limited = inject_relevant_evidence(msgs_limited, master_logfile)

    return msgs_limited


def check_for_modifications(
    log: Log, *, ignore_precommit_success: bool = False
) -> bool:
    """Check if the turn has file modifications that were not checked yet.

    Scans every assistant message since the last user message: the CLI runs
    TURN_POST once, after the step loop has ended on a final message that by
    definition has no tool call, so the edit is in an earlier step.

    The scan also stops at the last pre-commit/autocommit output (metadata
    ``modification_check``). Edits before it were already checked; counting
    them again would re-run pre-commit after the agent answers a failure with
    text alone, and loop. Successful pre-commit output only consumes edits for
    pre-commit; autocommit sets ``ignore_precommit_success`` to see those edits
    until its own output consumes them. Failed checks remain a shared boundary.
    """
    assistants: list[Message] = []
    for m in reversed(log):
        if m.role == "user":
            break
        if m.role == "system":
            metadata = m.metadata or {}
            if metadata.get("modification_check") or (
                not ignore_precommit_success and metadata.get("precommit_success")
            ):
                break
            continue  # Skip other system messages (tool results, hook outputs)
        assistants.append(m)
    else:
        return False  # No user message: nothing to attribute the edits to

    return any(
        tu.tool in ["save", "patch", "append", "morph"]
        for m in assistants
        for tu in ToolUse.iter_from_content(m.content)
    )


def _conversation_logdir(output: Path) -> Path:
    """The conversation logdir (home of ``files/``) a transcript path belongs to.

    Transcripts live in the logdir itself, or in ``branches/``, ``views/``,
    ``branch-archives/`` or legacy ``branches/<name>/`` below it. The directory
    holding ``conversation.jsonl`` wins, so a conversation whose id is literally
    ``branches`` or ``views`` still resolves to itself.
    """
    candidates = [output.parent, *output.parent.parents[:2]]
    for candidate in candidates:
        if (candidate / "conversation.jsonl").is_file():
            return candidate
    logdir = output.parent
    if logdir.name in ("branches", "views", "branch-archives"):
        return logdir.parent
    if logdir.parent.name == "branches":
        return logdir.parent.parent
    return logdir


def _gen_read_jsonl(
    path: PathLike,
    *,
    snapshot: list[os.stat_result] | None = None,
    raw: RawTranscript | None = None,
) -> Generator[Message, None, None]:
    # errors="replace": a log truncated mid-character or otherwise corrupted must
    # not make the conversation (and every listing that reads it) unreadable.
    with (
        TextIOWrapper(BytesIO(raw.data), encoding="utf-8", errors="replace")
        if raw is not None
        else open(path, encoding="utf-8", errors="replace")
    ) as file:
        # Bind the cursor to the descriptor whose messages we read, never to a
        # pathname that another writer may have replaced after the read.
        info = raw.info if raw is not None else os.fstat(file.fileno())
        if snapshot is not None:
            snapshot.append(info)
        _file_mtime = datetime.fromtimestamp(info.st_mtime, tz=timezone.utc)
        for line in iter(file.readline, ""):
            message = _parse_jsonl_message(line, path, _file_mtime)
            if message is not None:
                yield message
        if snapshot is not None:
            # Record the bytes actually consumed, including appends observed
            # during iteration, without adopting bytes appended after EOF.
            fields = list(info)
            fields[6] = file.tell()
            snapshot[0] = os.stat_result(fields)


def _preserve_skipped_rows(target: Path) -> None:
    """Copy rows the tolerant reader skips to ``<name>.skipped`` before a rewrite.

    A full rewrite writes only parsed messages, so an unreadable row (a hand-edit
    typo, a field of the wrong type) would otherwise vanish from the logdir
    on the next undo/edit/fork. The raw bytes are kept; the suffix keeps the
    sidecar out of ``*.jsonl`` globs.
    """
    if not target.exists():
        return
    mtime = datetime.fromtimestamp(target.stat().st_mtime, tz=timezone.utc)
    skipped = [
        raw.rstrip(b"\r\n")
        for raw in target.read_bytes().splitlines(keepends=True)
        if raw.strip()
        and _parse_jsonl_message(raw.decode("utf-8", errors="replace"), target, mtime)
        is None
    ]
    if not skipped:
        return
    sidecar = target.with_name(target.name + ".skipped")
    # Read and append through the same validated descriptor. Do not follow a
    # recovery name that points at another file, even on platforms without
    # O_NOFOLLOW (the lstat/fstat identity check covers that fallback).
    flags = (
        os.O_RDWR
        | os.O_APPEND
        | getattr(os, "O_BINARY", 0)
        | getattr(os, "O_NOFOLLOW", 0)
        | getattr(os, "O_NONBLOCK", 0)
    )
    mode = target.stat().st_mode & 0o777
    try:
        fd = os.open(sidecar, flags | os.O_CREAT | os.O_EXCL, mode)
        created = True
    except FileExistsError:
        info = sidecar.lstat()
        if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
            raise ValueError(f"Unsafe recovery file: {sidecar}") from None
        fd = os.open(sidecar, flags)
        opened = os.fstat(fd)
        if (opened.st_dev, opened.st_ino) != (info.st_dev, info.st_ino):
            os.close(fd)
            raise ValueError(
                f"Recovery file changed while opening: {sidecar}"
            ) from None
        created = False
    with os.fdopen(fd, "a+b") as file:
        if os.name != "nt" and os.fstat(file.fileno()).st_mode & 0o077 & ~mode:
            raise ValueError(f"Recovery file permissions exceed transcript: {sidecar}")
        file.seek(0)
        existing = file.read()
        known = set(existing.splitlines())
        new = [row for row in dict.fromkeys(skipped) if row not in known]
        if created:
            # Match the transcript's explicit sharing even under a restrictive
            # umask. Do not chmod an existing sidecar owned by another writer.
            if hasattr(os, "fchmod"):
                os.fchmod(file.fileno(), mode)
            else:
                os.chmod(sidecar, mode)
        # A previous interrupted write may have left an unterminated fragment.
        # Keep it, but separate it from the next row so recovery stays usable.
        if existing and not existing.endswith(b"\n"):
            file.write(b"\n")
        file.writelines(row + b"\n" for row in new)
        file.flush()
        os.fsync(file.fileno())
    # Persist the recovery name before replacing the only original copy. Retry
    # the barriers even when all rows are known after an earlier failed sync.
    sync_directory(sidecar.parent)
    logger.warning(f"Kept {len(new)} unreadable row(s) from {target} in {sidecar}")


def _parse_jsonl_message(
    line: str, path: PathLike, file_mtime: datetime
) -> Message | None:
    """Parse a transcript line, skipping rows the log reader cannot use."""
    # Windows editors may prefix the first row with a UTF-8 BOM.
    line = line.removeprefix("\ufeff").strip()
    if not line:
        return None
    try:
        return _message_from_json_line(line, path, file_mtime)
    except json.JSONDecodeError:
        logger.warning(f"Skipping malformed JSON line in {path}")
    except (ValueError, TypeError, AttributeError, KeyError, RecursionError) as e:
        logger.warning(f"Skipping invalid message line in {path}: {e}")
    return None


def _parse_iso_timestamp(value: str) -> datetime:
    # fromisoformat is much faster; dateutil covers the forms it rejects
    try:
        return datetime.fromisoformat(value)
    except ValueError:
        return isoparse(value)


def _message_from_json_line(line: str, path: PathLike, file_mtime: datetime) -> Message:
    from ..util.uri import parse_file_reference

    json_data = json.loads(line)
    if not isinstance(json_data, dict):
        raise ValueError("expected a JSON object")
    if not isinstance(json_data.get("role"), str) or not isinstance(
        json_data.get("content"), str
    ):
        raise ValueError("'role' and 'content' must be strings")
    files = [parse_file_reference(f) for f in json_data.pop("files", [])]
    file_hashes = json_data.pop("file_hashes", {})
    if "timestamp" in json_data:
        json_data["timestamp"] = _parse_iso_timestamp(json_data["timestamp"]).replace(
            fold=json_data.pop("timestamp_fold", 0)
        )
    else:
        # Old messages lack timestamps; use file mtime instead of
        # datetime.now() (the Message default) to avoid making old
        # conversations appear as created "today".
        json_data["timestamp"] = file_mtime
    # Migrate flat metadata format to nested usage format
    if json_data.get("metadata"):
        json_data["metadata"] = _migrate_metadata(json_data["metadata"], from_json=True)
    # Set aside unknown keys so logs written by a newer gptme version (with
    # message fields this version doesn't know about) stay readable instead of
    # crashing the whole read with a TypeError. They are written back by
    # Message.to_dict, so a full rewrite does not delete them.
    unknown = {k: json_data.pop(k) for k in set(json_data) - _MESSAGE_FIELD_NAMES}
    if unknown:
        logger.warning(f"Keeping unknown message field(s) {sorted(unknown)} in {path}")
    return Message(
        **json_data,
        files=files,
        file_hashes=file_hashes,
        unknown_fields=unknown,
        _unknown_fields_content=json_data["content"] if unknown else None,
    )
