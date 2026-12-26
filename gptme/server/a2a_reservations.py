"""Durable peer-task ownership and per-grant active reservation limits.

This ledger deliberately does not infer task state or expire active
reservations: after an interrupted server run, unknown tasks must still count
against their grant. Only an explicit release frees a slot, and task ownership
survives that release. Released rows are retained within bounded age/count
limits so the ledger cannot grow without bound.
"""

import sqlite3
import time
from collections.abc import Iterator
from contextlib import closing, contextmanager
from pathlib import Path

DEFAULT_RETENTION_SECONDS = 30 * 24 * 60 * 60
DEFAULT_MAX_RELEASED_ROWS = 10_000


class PeerTaskStore:
    """A process-safe SQLite ledger shared by servers using the same logs root.

    Each write operation opens its own connection and uses BEGIN IMMEDIATE so
    ownership checks and cap accounting cannot race across threads or processes.
    Reads never create the ledger or wait for another writer's lock; a missing
    ledger is treated as empty. SQLite/filesystem errors propagate; callers must
    never interpret a persistence failure as a granted reservation.
    """

    def __init__(
        self,
        logs_dir: Path,
        *,
        retention_seconds: int = DEFAULT_RETENTION_SECONDS,
        max_released_rows: int = DEFAULT_MAX_RELEASED_ROWS,
    ) -> None:
        if retention_seconds <= 0:
            raise ValueError("retention_seconds must be positive")
        if max_released_rows < 0:
            raise ValueError("max_released_rows must be non-negative")
        logs_dir.mkdir(parents=True, exist_ok=True)
        self._path = logs_dir / "a2a-reservations.sqlite3"
        self._retention_seconds = retention_seconds
        self._max_released_rows = max_released_rows

    @contextmanager
    def _write_connection(self) -> Iterator[sqlite3.Connection]:
        # Connection.__exit__ commits/rolls back but does not close the handle.
        # Keep SQLite's durable default journal/synchronous settings and bound
        # lock contention rather than waiting indefinitely for another writer.
        with (
            closing(
                sqlite3.connect(self._path, timeout=5.0, isolation_level=None)
            ) as connection,
            connection,
        ):
            connection.execute("BEGIN IMMEDIATE")
            self._ensure_schema(connection)
            yield connection

    def _ensure_schema(self, connection: sqlite3.Connection) -> None:
        connection.execute(
            "CREATE TABLE IF NOT EXISTS peer_tasks ("
            "task_id TEXT PRIMARY KEY NOT NULL, "
            "grant_id TEXT NOT NULL, "
            "active INTEGER NOT NULL CHECK (active IN (0, 1)), "
            "generation INTEGER NOT NULL DEFAULT 0, "
            "updated_at INTEGER NOT NULL DEFAULT 0)"
        )
        columns = {
            row[1] for row in connection.execute("PRAGMA table_info(peer_tasks)")
        }
        if "generation" not in columns:
            connection.execute(
                "ALTER TABLE peer_tasks ADD COLUMN generation INTEGER NOT NULL DEFAULT 0"
            )
        if "updated_at" not in columns:
            connection.execute(
                "ALTER TABLE peer_tasks ADD COLUMN updated_at INTEGER NOT NULL DEFAULT 0"
            )
            # The age of these rows is unknown. Count it from now, or the next
            # prune would delete the ownership of every task released so far.
            connection.execute(
                "UPDATE peer_tasks SET updated_at = ?", (int(time.time()),)
            )
        connection.execute(
            "CREATE INDEX IF NOT EXISTS peer_tasks_active_grant "
            "ON peer_tasks (grant_id) WHERE active = 1"
        )

    def _prune(self, connection: sqlite3.Connection) -> None:
        """Bound released rows; active reservations are never auto-pruned.

        The count bound is per grant, so a busy peer cannot push out the
        ownership of another peer's finished tasks.
        """
        cutoff = int(time.time()) - self._retention_seconds
        connection.execute(
            "DELETE FROM peer_tasks WHERE active = 0 AND updated_at < ?",
            (cutoff,),
        )
        if self._max_released_rows == 0:
            connection.execute("DELETE FROM peer_tasks WHERE active = 0")
            return
        connection.execute(
            "DELETE FROM peer_tasks WHERE active = 0 AND task_id NOT IN ("
            "SELECT task_id FROM (SELECT task_id, ROW_NUMBER() OVER ("
            "PARTITION BY grant_id ORDER BY updated_at DESC, task_id DESC) AS place "
            "FROM peer_tasks WHERE active = 0) WHERE place <= ?)",
            (self._max_released_rows,),
        )

    def _read_row(self, query: str, params: tuple[str, ...]) -> tuple | None:
        """Run a single read without creating the file or taking a write lock."""
        if not self._path.exists():
            return None
        # Not mode=ro: after a crash mid-write, a read-only connection cannot roll
        # the journal back, and every read would fail until the next write.
        uri = f"{self._path.resolve().as_uri()}?mode=rw"
        with closing(
            sqlite3.connect(uri, uri=True, timeout=5.0, isolation_level=None)
        ) as connection:
            try:
                return connection.execute(query, params).fetchone()
            except sqlite3.OperationalError as exc:
                if "no such table" in str(exc):
                    return None
                raise

    def reserve(
        self, task_id: str, grant_id: str, limit: int, *, reuse_active: bool = True
    ) -> bool:
        """Reserve a slot, or return False if this grant is already at its cap.

        An active task owned by this grant is idempotently successful only when
        reuse_active is true. Fresh execution claims set it false so another
        process cannot win the same task between a read and this transaction.
        A released task must reacquire a slot under the current cap. Ownership by another
        grant raises ValueError, even if the task was previously released.
        """
        if isinstance(limit, bool) or not isinstance(limit, int) or limit <= 0:
            raise ValueError("limit must be a positive integer")

        with self._write_connection() as connection:
            self._prune(connection)
            row = connection.execute(
                "SELECT grant_id, active FROM peer_tasks WHERE task_id = ?",
                (task_id,),
            ).fetchone()
            if row is not None:
                if row[0] != grant_id:
                    raise ValueError("task is owned by another grant")
                if row[1]:
                    return reuse_active

            active = connection.execute(
                "SELECT COUNT(*) FROM peer_tasks WHERE grant_id = ? AND active = 1",
                (grant_id,),
            ).fetchone()[0]
            if active >= limit:
                return False

            now = int(time.time())
            if row is None:
                connection.execute(
                    "INSERT INTO peer_tasks "
                    "(task_id, grant_id, active, generation, updated_at) "
                    "VALUES (?, ?, 1, 1, ?)",
                    (task_id, grant_id, now),
                )
            else:
                connection.execute(
                    "UPDATE peer_tasks "
                    "SET active = 1, generation = generation + 1, updated_at = ? "
                    "WHERE task_id = ?",
                    (now, task_id),
                )
            return True

    def owner(self, task_id: str) -> str | None:
        """Return the durable owner, including for released tasks."""
        row = self._read_row(
            "SELECT grant_id FROM peer_tasks WHERE task_id = ?", (task_id,)
        )
        return row[0] if row is not None else None

    def generation(self, task_id: str) -> int:
        """Identity of the latest acquisition, retained across releases."""
        try:
            row = self._read_row(
                "SELECT generation FROM peer_tasks WHERE task_id = ?", (task_id,)
            )
        except sqlite3.OperationalError as exc:
            if "no such column: generation" not in str(exc):
                raise
            # Older schema: generation defaults to 0 until the next write
            # migrates the table, so only absence of the task is an error.
            exists = self._read_row(
                "SELECT 1 FROM peer_tasks WHERE task_id = ?", (task_id,)
            )
            if exists is None:
                raise ValueError("task has no reservation") from exc
            return 0
        if row is None:
            raise ValueError("task has no reservation")
        return int(row[0])

    def release(
        self, task_id: str, grant_id: str, *, generation: int | None = None
    ) -> None:
        """Free a slot without removing ownership; unknown tasks are a no-op."""
        with self._write_connection() as connection:
            row = connection.execute(
                "SELECT grant_id, active FROM peer_tasks WHERE task_id = ?",
                (task_id,),
            ).fetchone()
            if row is None:
                return
            if row[0] != grant_id:
                raise ValueError("task is owned by another grant")
            now = int(time.time())
            if generation is None:
                connection.execute(
                    "UPDATE peer_tasks SET active = 0, updated_at = ? WHERE task_id = ?",
                    (now, task_id),
                )
            else:
                connection.execute(
                    "UPDATE peer_tasks SET active = 0, updated_at = ? "
                    "WHERE task_id = ? AND generation = ?",
                    (now, task_id, generation),
                )
            self._prune(connection)

    def repair(
        self, task_id: str, *, grant_id: str | None = None
    ) -> tuple[str, bool] | None:
        """Release a stuck reservation after an operator verified the task stopped.

        Returns ``(owner, was_active)``, or ``None`` when the task is unknown.
        An optional ``grant_id`` guards against repairing the wrong task.
        """
        with self._write_connection() as connection:
            row = connection.execute(
                "SELECT grant_id, active FROM peer_tasks WHERE task_id = ?",
                (task_id,),
            ).fetchone()
            if row is None:
                return None
            if grant_id is not None and row[0] != grant_id:
                raise ValueError("task is owned by another grant")
            was_active = bool(row[1])
            if was_active:
                connection.execute(
                    "UPDATE peer_tasks SET active = 0, updated_at = ? WHERE task_id = ?",
                    (int(time.time()), task_id),
                )
            self._prune(connection)
            return row[0], was_active

    def is_active(self, task_id: str) -> bool:
        """Return whether the task currently holds an active reservation."""
        row = self._read_row(
            "SELECT active FROM peer_tasks WHERE task_id = ?", (task_id,)
        )
        return bool(row[0]) if row is not None else False
