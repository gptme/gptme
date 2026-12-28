"""Persistent mtime-invalidated SQLite metadata index and fast search prefilter.

Accelerates conversation listing and content search over large log directories
(10,000+ conversations) while staying 100% consistent with on-disk files:

- Metadata entries are validated by a signature at least as strong as the
  in-process ``_fast_meta_cached`` key: (mtime_ns, size, inode, mode) of
  conversation.jsonl, config.toml and metadata.toml, the resolved ``workspace``
  link target and the branches directory mtime (detail rows). Files modified
  within the last two seconds are not cached, since a same-tick in-place
  rewrite could keep the whole signature.
- The agent's name, avatar and links are not stored: they come from other files
  (and the project's trust), so each listing reads them.
- Rows go when their conversation goes: they hold its title and last message.
- Content search prefilters raw JSONL bytes (single-threaded for the newest
  conversations so common queries pay zero thread-pool overhead, then bounded
  parallel batches for deep/rare scans) before loading ``LogManager`` objects.
- Fails open on any SQLite/filesystem error (corrupt, read-only, locked DB).
- Disabled with ``GPTME_CONVERSATIONS_INDEX=0``.
"""

from __future__ import annotations

import json
import logging
import os
import re
import sqlite3
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

from .._startup_env import cache_base as _trusted_cache_base

if TYPE_CHECKING:
    from .conversations import ConversationMeta

logger = logging.getLogger(__name__)

_INDEX_SCHEMA_VERSION = 4
_RACY_WINDOW_NS = 2_000_000_000
# Non-ASCII code points whose str.lower() contains these ASCII letters
# (U+0130 -> 'i', U+212A KELVIN SIGN -> 'k'): bytes.lower() cannot fold them.
_RAW_PREFILTER_UNFOLDABLE = frozenset({"i", "k"})
_RAW_PREFILTER_FORBIDDEN = frozenset({"\\", '"', "\n", "\r", "\t"})
_ESCAPED_PLAIN_CHAR = re.compile(rb"\\u00[2-7]|\\/")
_SYNC_SEARCH_HEAD = 32
_PARALLEL_SEARCH_BATCH = 128
# Logs dirs whose rows this process has already compared with the disk.
_cleaned_logs_dirs: set[str] = set()


def _index_db_path() -> Path | None:
    if os.environ.get("GPTME_CONVERSATIONS_INDEX", "1").lower() in (
        "0",
        "false",
        "no",
        "off",
    ):
        return None
    return Path(_trusted_cache_base) / "gptme" / "conversations-index.sqlite"


def _stat_mtime_ns(path: Path) -> int:
    try:
        return os.stat(path).st_mtime_ns
    except OSError:
        return 0


def _open_db() -> sqlite3.Connection | None:
    """Open the per-user SQLite index, enforcing private ownership/permissions."""
    db_path = _index_db_path()
    if db_path is None:
        return None
    try:
        db_path.parent.mkdir(parents=True, exist_ok=True)
        if os.name == "posix" and db_path.exists():
            st = os.stat(db_path)
            if st.st_uid != os.getuid():
                logger.debug("Ignoring another user's conversations index: %s", db_path)
                return None
            if st.st_mode & 0o077:
                # Others could open it, or its sidecars: start a private one.
                for suffix in ("", "-wal", "-shm"):
                    Path(f"{db_path}{suffix}").unlink(missing_ok=True)
        if not db_path.exists():
            # Create with 0o600 before SQLite opens it so other users cannot read it.
            fd = os.open(db_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
            os.close(fd)
    except FileExistsError:
        pass
    except OSError as exc:
        logger.debug("Could not prepare conversations index %s: %s", db_path, exc)
        return None

    try:
        conn = sqlite3.connect(str(db_path), timeout=2.0)
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA synchronous=NORMAL")
        conn.execute("PRAGMA busy_timeout=2000")
        # Overwrite deleted rows: they quote conversations the user deleted.
        conn.execute("PRAGMA secure_delete=ON")
        _ensure_schema(conn)
        return conn
    except sqlite3.Error as exc:
        logger.debug("Could not open conversations index %s: %s", db_path, exc)
        return None


def _ensure_schema(conn: sqlite3.Connection) -> None:
    version = conn.execute("PRAGMA user_version").fetchone()[0]
    if version != _INDEX_SCHEMA_VERSION:
        conn.executescript(
            """
            DROP TABLE IF EXISTS conv_meta;
            DROP TABLE IF EXISTS conv_fts_state;
            DROP TABLE IF EXISTS conv_fts;
            CREATE TABLE conv_meta (
                logs_dir TEXT NOT NULL,
                conv_id TEXT NOT NULL,
                detail INTEGER NOT NULL,
                sig TEXT NOT NULL,
                payload TEXT NOT NULL,
                PRIMARY KEY (logs_dir, conv_id, detail)
            );
            """
        )
        conn.execute(f"PRAGMA user_version = {_INDEX_SCHEMA_VERSION}")
        conn.commit()


def _meta_to_json(meta: ConversationMeta) -> str:
    return json.dumps(
        {
            "id": meta.id,
            "name": meta.name,
            "path": meta.path,
            "created": meta.created,
            "modified": meta.modified,
            "messages": meta.messages,
            "branches": meta.branches,
            "workspace": meta.workspace,
            "agent_path": meta.agent_path,
            "model": meta.model,
            "total_cost": meta.total_cost,
            "total_input_tokens": meta.total_input_tokens,
            "total_output_tokens": meta.total_output_tokens,
            "total_cache_read_tokens": meta.total_cache_read_tokens,
            "models_usage": meta.models_usage,
            "last_message_role": meta.last_message_role,
            "last_message_preview": meta.last_message_preview,
            "starred": meta.starred,
            "description": meta.description,
            "tags": list(meta.tags),
            "pinned_order": meta.pinned_order,
        },
        separators=(",", ":"),
    )


def _meta_from_json(payload: str) -> ConversationMeta:
    from .conversations import ConversationMeta

    data = json.loads(payload)
    return ConversationMeta(**data)


def _stat_key(path: Path) -> list[int] | None:
    try:
        st = os.stat(path)
    except OSError:
        return None
    return [st.st_mtime_ns, st.st_size, st.st_ino, st.st_mode]


def _workspace_link_key(conv_dir: Path) -> str | None:
    link = conv_dir / "workspace"
    try:
        return os.path.realpath(link) if link.is_symlink() else None
    except (OSError, ValueError):
        return None


def meta_signature(conv_dir: Path, conv_stat: os.stat_result, *, detail: bool) -> str:
    """The cache key for one conversation's metadata row, as a JSON string."""
    return json.dumps(
        [
            [
                conv_stat.st_mtime_ns,
                conv_stat.st_size,
                conv_stat.st_ino,
                conv_stat.st_mode,
            ],
            _stat_key(conv_dir / "config.toml"),
            _stat_key(conv_dir / "metadata.toml"),
            _workspace_link_key(conv_dir),
            _stat_mtime_ns(conv_dir / "branches") if detail else 0,
        ],
        separators=(",", ":"),
    )


def _is_racily_clean(sig: str) -> bool:
    """True if any file in ``sig`` was modified within the racy window."""
    cutoff = time.time_ns() - _RACY_WINDOW_NS
    conv, cfg, meta, _, branches_mtime_ns = json.loads(sig)
    return branches_mtime_ns > cutoff or any(
        key is not None and key[0] > cutoff for key in (conv, cfg, meta)
    )


def get_cached_metas(
    logs_dir: Path,
    items: list[tuple[Path, os.stat_result]],
    *,
    detail: bool,
) -> dict[str, ConversationMeta]:
    """Batch-fetch valid cached ConversationMeta rows for ``items``."""
    if not items:
        return {}
    from .conversations import _agent_fields

    conn = _open_db()
    if conn is None:
        return {}
    logs_key = str(logs_dir.resolve())
    detail_int = 1 if detail else 0
    ids = [conv_fn.parent.name for conv_fn, _ in items]
    hits: dict[str, ConversationMeta] = {}
    agents: dict[str, dict[str, Any]] = {}
    try:
        # Query in chunks to stay well under SQLite's parameter limit (999).
        rows_by_id: dict[str, tuple[Any, ...]] = {}
        chunk_size = 500
        for i in range(0, len(ids), chunk_size):
            chunk = ids[i : i + chunk_size]
            placeholders = ",".join("?" for _ in chunk)
            cur = conn.execute(
                f"SELECT conv_id, sig, payload "
                f"FROM conv_meta WHERE logs_dir = ? AND detail = ? "
                f"AND conv_id IN ({placeholders})",
                [logs_key, detail_int, *chunk],
            )
            for row in cur:
                rows_by_id[row[0]] = row

        for conv_fn, conv_stat in items:
            conv_id = conv_fn.parent.name
            row = rows_by_id.get(conv_id)
            if row is None:
                continue
            _, sig, payload = row
            if sig != meta_signature(conv_fn.parent, conv_stat, detail=detail):
                continue
            try:
                meta = _meta_from_json(payload)
                if meta.agent_path:
                    if meta.agent_path not in agents:
                        agents[meta.agent_path] = _agent_fields(Path(meta.agent_path))
                    meta = replace(meta, **agents[meta.agent_path])
                hits[conv_id] = meta
            except Exception:
                continue
    except sqlite3.Error as exc:
        logger.debug("Conversations meta cache read failed: %s", exc)
    finally:
        conn.close()
    return hits


def put_cached_metas(
    logs_dir: Path,
    records: list[tuple[str, ConversationMeta]],
    *,
    detail: bool,
) -> None:
    """Batch-upsert ``(signature, meta)`` rows in one transaction.

    Each signature must come from :func:`meta_signature` taken *before* the
    metadata was read, so a file changed mid-listing leaves a row that no
    longer validates instead of fresh-looking stale content.
    """
    logs_key = str(logs_dir.resolve())
    rows = [
        (logs_key, meta.id, 1 if detail else 0, sig, _meta_to_json(meta))
        for sig, meta in records
        if not _is_racily_clean(sig)
    ]
    if not rows:
        return
    conn = _open_db()
    if conn is None:
        return
    try:
        conn.executemany(
            "INSERT OR REPLACE INTO conv_meta "
            "(logs_dir, conv_id, detail, sig, payload) VALUES (?, ?, ?, ?, ?)",
            rows,
        )
        _drop_rows_of_deleted(conn, logs_key)
        conn.commit()
    except sqlite3.Error as exc:
        logger.debug("Conversations meta cache write failed: %s", exc)
    finally:
        conn.close()


def _drop_rows_of_deleted(conn: sqlite3.Connection, logs_key: str) -> None:
    """Drop rows of conversations and logs dirs removed without telling us."""
    for (other,) in conn.execute("SELECT DISTINCT logs_dir FROM conv_meta").fetchall():
        if not os.path.isdir(other):
            conn.execute("DELETE FROM conv_meta WHERE logs_dir = ?", (other,))
    try:
        existing = set(os.listdir(logs_key))
    except OSError:
        return
    ids = conn.execute(
        "SELECT DISTINCT conv_id FROM conv_meta WHERE logs_dir = ?", (logs_key,)
    ).fetchall()
    conn.executemany(
        "DELETE FROM conv_meta WHERE logs_dir = ? AND conv_id = ?",
        [(logs_key, conv_id) for (conv_id,) in ids if conv_id not in existing],
    )


def _open_existing_db() -> sqlite3.Connection | None:
    db_path = _index_db_path()
    return _open_db() if db_path is not None and db_path.exists() else None


def clean_up_once(logs_dir: Path) -> None:
    """Drop rows of conversations that are gone, once per process and logs dir."""
    logs_key = str(logs_dir.resolve())
    if logs_key in _cleaned_logs_dirs:
        return
    _cleaned_logs_dirs.add(logs_key)
    conn = _open_existing_db()
    if conn is None:
        return
    try:
        _drop_rows_of_deleted(conn, logs_key)
        conn.commit()
    except sqlite3.Error as exc:
        logger.debug("Conversations meta cache clean-up failed: %s", exc)
    finally:
        conn.close()


def forget_conversation(conv_dir: Path) -> None:
    """Drop a deleted conversation's rows, which quote its last message."""
    conn = _open_existing_db()
    if conn is None:
        return
    try:
        conn.execute(
            "DELETE FROM conv_meta WHERE logs_dir = ? AND conv_id = ?",
            (str(conv_dir.parent.resolve()), conv_dir.name),
        )
        conn.commit()
    except sqlite3.Error as exc:
        logger.debug("Conversations meta cache delete failed: %s", exc)
    finally:
        conn.close()


def can_use_raw_bytes_prefilter(query: str) -> bool:
    """True if ``query`` can be safely prefiltered directly on raw JSONL UTF-8 bytes.

    JSON strings preserve printable ASCII characters verbatim except ``\\`` and
    ``"`` (and control characters like newlines/tabs). Any other plain ASCII
    query must appear verbatim (case-insensitively) in the raw JSONL bytes if it
    appears in any decoded ``content`` field.
    """
    if not query or not query.isascii():
        return False
    return not any(
        ch in _RAW_PREFILTER_FORBIDDEN
        or ch.lower() in _RAW_PREFILTER_UNFOLDABLE
        or ord(ch) < 32
        for ch in query
    )


def _extract_searchable_text_from_bytes(raw: bytes) -> str:
    """Extract concatenated message ``content`` strings from raw JSONL bytes."""
    parts: list[str] = []
    for line in raw.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
        except (json.JSONDecodeError, UnicodeDecodeError):
            continue
        if isinstance(obj, dict):
            content = obj.get("content")
            if isinstance(content, str) and content:
                parts.append(content)
    return "\n".join(parts)


def active_transcript(conv_fn: Path) -> Path:
    """The transcript ``LogManager.load()`` shows: the active view, else ``conv_fn``.

    Mirrors ``LogManager._restore_current_view()``, so search hits and their
    message numbers match what ``read_chat()`` opens for a compacted conversation.
    """
    views_dir = conv_fn.parent / "views"
    try:
        name = (views_dir / ".current").read_text(encoding="utf-8").strip()
    except OSError:
        return conv_fn
    if not name or "/" in name or "\\" in name:
        return conv_fn
    view = views_dir / f"{name}.jsonl"
    try:
        size = view.stat().st_size
    except OSError:
        return conv_fn
    if size:
        from .manager import Log  # fmt: skip

        try:
            if not Log.read_jsonl(view).messages:
                return conv_fn  # bytes but no readable rows: LogManager stays on main
        except OSError:
            return conv_fn
    return view


def _file_matches_query(
    conv_fn: Path,
    *,
    use_raw_prefilter: bool,
    needle_bytes: bytes,
    query_lower: str,
) -> bool:
    """Return True if ``conv_fn`` may contain ``query`` (no false negatives)."""
    try:
        raw = active_transcript(conv_fn).read_bytes()
    except OSError:
        return False
    if use_raw_prefilter:
        if needle_bytes in raw.lower():
            return True
        # gptme never escapes plain characters, but another writer may.
        if not _ESCAPED_PLAIN_CHAR.search(raw):
            return False
    return query_lower in _extract_searchable_text_from_bytes(raw).lower()


def iter_search_candidates(
    query: str,
    scanned: list[tuple[Path, os.stat_result]],
    *,
    logs_dir: Path,
    deadline: float | None = None,
    progress: dict[str, int | bool] | None = None,
):
    """Yield ``(conv_fn, conv_stat)`` candidates matching ``query`` in newest-first order.

    Prefilters raw JSONL bytes before callers instantiate full ``LogManager``
    objects:
    - The newest ``_SYNC_SEARCH_HEAD`` conversations are checked synchronously so
      common queries exit early with zero thread-pool overhead.
    - Deeper scans use bounded parallel batches via ``ThreadPoolExecutor`` so
      rare/full-corpus queries saturate disk/CPU while preserving newest-first
      ordering and accurate ``deadline`` checks.
    """
    use_raw_prefilter = can_use_raw_bytes_prefilter(query)
    needle_bytes = query.lower().encode("ascii") if use_raw_prefilter else b""
    query_lower = query.lower()

    examined = 0
    try:
        head_end = min(len(scanned), _SYNC_SEARCH_HEAD)
        for idx in range(head_end):
            if deadline is not None and examined and time.monotonic() >= deadline:
                if progress is not None:
                    progress["timed_out"] = True
                return
            conv_fn, st = scanned[idx]
            examined += 1
            if _file_matches_query(
                conv_fn,
                use_raw_prefilter=use_raw_prefilter,
                needle_bytes=needle_bytes,
                query_lower=query_lower,
            ):
                yield conv_fn, st

        if head_end >= len(scanned):
            return

        workers = min(8, os.cpu_count() or 4)

        def _check(item: tuple[Path, os.stat_result]) -> bool | None:
            # None: not examined because the deadline passed first.
            if deadline is not None and time.monotonic() >= deadline:
                return None
            return _file_matches_query(
                item[0],
                use_raw_prefilter=use_raw_prefilter,
                needle_bytes=needle_bytes,
                query_lower=query_lower,
            )

        with ThreadPoolExecutor(max_workers=workers) as executor:
            for start in range(head_end, len(scanned), _PARALLEL_SEARCH_BATCH):
                if deadline is not None and time.monotonic() >= deadline:
                    if progress is not None:
                        progress["timed_out"] = True
                    return
                batch = scanned[start : start + _PARALLEL_SEARCH_BATCH]
                matches = list(executor.map(_check, batch))
                batch_timed_out = False
                for (conv_fn, st), is_match in zip(batch, matches, strict=True):
                    if is_match is None:
                        batch_timed_out = True
                        continue
                    examined += 1
                    if is_match:
                        yield conv_fn, st
                if batch_timed_out or (
                    deadline is not None and time.monotonic() >= deadline
                ):
                    if progress is not None:
                        progress["timed_out"] = True
                    return
    finally:
        if progress is not None:
            progress["scanned"] = examined


def clear_conversations_index() -> None:
    """Remove the persisted SQLite conversations index (useful for tests)."""
    db_path = _index_db_path()
    if db_path is None:
        return
    for suffix in ("", "-wal", "-shm"):
        p = Path(f"{db_path}{suffix}")
        try:
            p.unlink()
        except OSError:
            pass
