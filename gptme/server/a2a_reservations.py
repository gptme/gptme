"""Durable peer-task ownership and per-grant active reservation limits.

This ledger deliberately does not infer task state or expire reservations: after
an interrupted server run, unknown tasks must still count against their grant.
Only an explicit release frees a slot, and task ownership survives that release.
"""

import sqlite3
from collections.abc import Iterator
from contextlib import closing, contextmanager
from pathlib import Path


class PeerTaskStore:
    """A process-safe SQLite ledger shared by servers using the same logs root.

    Each operation opens and closes its own connection. Writes, including schema
    initialization, use BEGIN IMMEDIATE so ownership checks and cap accounting
    cannot race across threads or processes. SQLite/filesystem errors propagate;
    callers must never interpret a persistence failure as a granted reservation.
    """

    def __init__(self, logs_dir: Path) -> None:
        logs_dir.mkdir(parents=True, exist_ok=True)
        self._path = logs_dir / "a2a-reservations.sqlite3"
        with self._connection(write=True) as connection:
            connection.execute(
                "CREATE TABLE IF NOT EXISTS peer_tasks ("
                "task_id TEXT PRIMARY KEY NOT NULL, "
                "grant_id TEXT NOT NULL, "
                "active INTEGER NOT NULL CHECK (active IN (0, 1)), "
                "generation INTEGER NOT NULL DEFAULT 0)"
            )
            columns = {
                row[1] for row in connection.execute("PRAGMA table_info(peer_tasks)")
            }
            if "generation" not in columns:
                connection.execute(
                    "ALTER TABLE peer_tasks ADD COLUMN generation INTEGER NOT NULL DEFAULT 0"
                )
            connection.execute(
                "CREATE INDEX IF NOT EXISTS peer_tasks_active_grant "
                "ON peer_tasks (grant_id) WHERE active = 1"
            )

    @contextmanager
    def _connection(self, *, write: bool = False) -> Iterator[sqlite3.Connection]:
        # Connection.__exit__ commits/rolls back but does not close the handle.
        # Keep SQLite's durable default journal/synchronous settings and bound
        # lock contention rather than waiting indefinitely for another writer.
        with (
            closing(
                sqlite3.connect(self._path, timeout=5.0, isolation_level=None)
            ) as connection,
            connection,
        ):
            if write:
                connection.execute("BEGIN IMMEDIATE")
            yield connection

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

        with self._connection(write=True) as connection:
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

            if row is None:
                connection.execute(
                    "INSERT INTO peer_tasks (task_id, grant_id, active, generation) VALUES (?, ?, 1, 1)",
                    (task_id, grant_id),
                )
            else:
                connection.execute(
                    "UPDATE peer_tasks SET active = 1, generation = generation + 1 WHERE task_id = ?",
                    (task_id,),
                )
            return True

    def owner(self, task_id: str) -> str | None:
        """Return the durable owner, including for released tasks."""
        with self._connection() as connection:
            row = connection.execute(
                "SELECT grant_id FROM peer_tasks WHERE task_id = ?", (task_id,)
            ).fetchone()
            return row[0] if row is not None else None

    def generation(self, task_id: str) -> int:
        """Identity of the latest acquisition, retained across releases."""
        with self._connection() as connection:
            row = connection.execute(
                "SELECT generation FROM peer_tasks WHERE task_id = ?", (task_id,)
            ).fetchone()
            if row is None:
                raise ValueError("task has no reservation")
            return int(row[0])

    def release(
        self, task_id: str, grant_id: str, *, generation: int | None = None
    ) -> None:
        """Free a slot without removing ownership; unknown tasks are a no-op."""
        with self._connection(write=True) as connection:
            row = connection.execute(
                "SELECT grant_id FROM peer_tasks WHERE task_id = ?", (task_id,)
            ).fetchone()
            if row is None:
                return
            if row[0] != grant_id:
                raise ValueError("task is owned by another grant")
            if generation is None:
                connection.execute(
                    "UPDATE peer_tasks SET active = 0 WHERE task_id = ?", (task_id,)
                )
            else:
                connection.execute(
                    "UPDATE peer_tasks SET active = 0 WHERE task_id = ? AND generation = ?",
                    (task_id, generation),
                )

    def is_active(self, task_id: str) -> bool:
        """Return whether the task currently holds an active reservation."""
        with self._connection() as connection:
            row = connection.execute(
                "SELECT active FROM peer_tasks WHERE task_id = ?", (task_id,)
            ).fetchone()
            return bool(row[0]) if row is not None else False
