"""Real SQLite tests for the independent, durable peer-task reservation ledger."""

import sqlite3
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier

import pytest

from gptme.server.a2a_reservations import PeerTaskStore


def test_reserve_is_idempotent_and_cap_is_per_grant(tmp_path: Path) -> None:
    store = PeerTaskStore(tmp_path)
    assert store.owner("one") is None
    assert not store.is_active("one")
    assert store.reserve("one", "grant-a", 1)
    assert store.reserve("one", "grant-a", 1)
    assert not store.reserve("two", "grant-a", 1)
    assert store.owner("two") is None
    assert not store.is_active("two")
    assert store.reserve("two", "grant-b", 1)
    assert store.owner("one") == "grant-a"
    assert store.owner("two") == "grant-b"
    assert store.is_active("one")
    assert store.is_active("two")


def test_limit_greater_than_one(tmp_path: Path) -> None:
    store = PeerTaskStore(tmp_path)
    assert store.reserve("one", "grant", 2)
    assert store.reserve("two", "grant", 2)
    assert not store.reserve("three", "grant", 2)
    store.release("one", "grant")
    assert store.reserve("three", "grant", 2)
    # Idempotence is not a new allocation, even if the caller lowers the cap.
    assert store.reserve("two", "grant", 1)
    assert not store.reserve("four", "grant", 1)


def test_release_retains_owner_and_resume_checks_cap(tmp_path: Path) -> None:
    store = PeerTaskStore(tmp_path)
    assert store.reserve("one", "grant", 1)
    store.release("one", "grant")
    store.release("one", "grant")
    assert store.owner("one") == "grant"
    assert not store.is_active("one")
    assert store.reserve("two", "grant", 1)
    assert not store.reserve("one", "grant", 1)
    assert store.owner("one") == "grant"
    assert not store.is_active("one")
    store.release("two", "grant")
    assert store.reserve("one", "grant", 1)
    assert store.is_active("one")
    assert not store.reserve("three", "grant", 1)


@pytest.mark.parametrize("active", [True, False])
def test_other_grant_cannot_take_or_release_ownership(
    tmp_path: Path, active: bool
) -> None:
    store = PeerTaskStore(tmp_path)
    assert store.reserve("task", "owner", 1)
    if not active:
        store.release("task", "owner")
    with pytest.raises(ValueError, match="owner|grant"):
        store.reserve("task", "intruder", 100)
    with pytest.raises(ValueError, match="owner|grant"):
        store.release("task", "intruder")
    assert store.owner("task") == "owner"
    assert store.is_active("task") is active
    assert store.reserve("other-task", "intruder", 1)


def test_release_unknown_task_does_not_claim_it(tmp_path: Path) -> None:
    store = PeerTaskStore(tmp_path)
    store.release("missing", "grant")
    assert store.owner("missing") is None
    assert not store.is_active("missing")
    assert store.reserve("missing", "other-grant", 1)


@pytest.mark.parametrize("limit", [0, -1, True, False, 1.0, "1", None])
def test_limit_must_be_a_positive_integer(tmp_path: Path, limit: object) -> None:
    store = PeerTaskStore(tmp_path)
    with pytest.raises(ValueError, match="positive integer"):
        store.reserve("task", "grant", limit)  # type: ignore[arg-type]
    assert store.owner("task") is None
    assert store.reserve("task", "grant", 1)
    # Validation also applies to an existing active reservation.
    with pytest.raises(ValueError, match="positive integer"):
        store.reserve("task", "grant", limit)  # type: ignore[arg-type]
    assert store.is_active("task")


def test_reopen_preserves_unknown_active_and_released_ownership(tmp_path: Path) -> None:
    logs_dir = tmp_path / "new" / "logs"
    first = PeerTaskStore(logs_dir)
    assert first.reserve("running", "grant", 2)
    assert first.reserve("terminal", "grant", 2)
    first.release("terminal", "grant")

    reopened = PeerTaskStore(logs_dir)
    assert reopened.owner("running") == "grant"
    assert reopened.is_active("running")
    assert reopened.owner("terminal") == "grant"
    assert not reopened.is_active("terminal")
    assert not reopened.reserve("new", "grant", 1)
    assert not reopened.reserve("terminal", "grant", 1)
    reopened.release("running", "grant")
    assert reopened.reserve("terminal", "grant", 1)
    # Independent existing instances observe committed changes immediately.
    assert not first.is_active("running")
    assert first.is_active("terminal")


def test_concurrent_initialization_and_reservations_enforce_cap(tmp_path: Path) -> None:
    workers = 12
    barrier = Barrier(workers)

    def reserve(index: int) -> bool:
        barrier.wait(timeout=10)
        # Every caller initializes against the same initially absent database.
        store = PeerTaskStore(tmp_path / "logs")
        return store.reserve(f"task-{index}", "grant", 1)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(reserve, range(workers)))
    assert sum(results) == 1
    store = PeerTaskStore(tmp_path / "logs")
    for index, reserved in enumerate(results):
        assert store.is_active(f"task-{index}") is reserved
        assert store.owner(f"task-{index}") == ("grant" if reserved else None)


def test_concurrent_same_task_is_idempotent(tmp_path: Path) -> None:
    store = PeerTaskStore(tmp_path)
    workers = 8
    barrier = Barrier(workers)

    def reserve(_: int) -> bool:
        barrier.wait(timeout=10)
        return store.reserve("same-task", "grant", 1)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        assert all(pool.map(reserve, range(workers)))
    assert not store.reserve("other-task", "grant", 1)


def test_concurrent_ownership_claim_has_one_winner(tmp_path: Path) -> None:
    store = PeerTaskStore(tmp_path)
    barrier = Barrier(2)

    def reserve(grant: str) -> str | None:
        barrier.wait(timeout=10)
        try:
            assert store.reserve("task", grant, 1)
        except ValueError:
            return None
        return grant

    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(reserve, ["grant-a", "grant-b"]))
    winners = [grant for grant in results if grant is not None]
    assert len(winners) == 1
    assert store.owner("task") == winners[0]
    assert store.is_active("task")


def test_persistence_failure_is_not_a_reservation(tmp_path: Path) -> None:
    store = PeerTaskStore(tmp_path)
    # A real SQLite trigger makes the write fail after the cap check.
    database = next(tmp_path.glob("*.sqlite3"))
    connection = sqlite3.connect(database)
    try:
        table = connection.execute(
            "SELECT name FROM sqlite_master WHERE type = 'table'"
        ).fetchone()[0]
        connection.execute(
            f'CREATE TRIGGER reject_insert BEFORE INSERT ON "{table}" '
            "BEGIN SELECT RAISE(ABORT, 'disk write rejected'); END"
        )
        connection.commit()
        with pytest.raises(sqlite3.DatabaseError, match="disk write rejected"):
            store.reserve("task", "grant", 1)
        assert store.owner("task") is None
        assert not store.is_active("task")
        connection.execute("DROP TRIGGER reject_insert")
        connection.commit()
        assert store.reserve("task", "grant", 1)
    finally:
        connection.close()


def test_unusable_logs_root_raises(tmp_path: Path) -> None:
    not_a_directory = tmp_path / "file"
    not_a_directory.write_text("not a directory")
    with pytest.raises(FileExistsError):
        PeerTaskStore(not_a_directory)


def test_fresh_execution_claim_cannot_reuse_competing_reservation(
    tmp_path: Path,
) -> None:
    store = PeerTaskStore(tmp_path)
    assert store.reserve("task", "grant", 1)
    store.release("task", "grant")
    barrier = Barrier(2)

    def reserve(_: int) -> bool:
        barrier.wait(timeout=5)
        return PeerTaskStore(tmp_path).reserve("task", "grant", 1, reuse_active=False)

    with ThreadPoolExecutor(max_workers=2) as pool:
        assert sorted(pool.map(reserve, range(2))) == [False, True]
    assert store.reserve("task", "grant", 1, reuse_active=True)


def test_old_completion_cannot_release_new_acquisition(tmp_path: Path) -> None:
    store = PeerTaskStore(tmp_path)
    assert store.reserve("task", "grant", 1)
    old = store.generation("task")
    store.release("task", "grant", generation=old)
    assert store.reserve("task", "grant", 1, reuse_active=False)
    current = store.generation("task")
    assert current > old
    PeerTaskStore(tmp_path).release("task", "grant", generation=old)
    assert store.is_active("task")
    assert not store.reserve("other", "grant", 1)
    store.release("task", "grant", generation=current)
    assert not store.is_active("task")


def test_older_ledger_adds_acquisition_generation(tmp_path: Path) -> None:
    database = tmp_path / "a2a-reservations.sqlite3"
    with sqlite3.connect(database) as connection:
        connection.execute(
            "CREATE TABLE peer_tasks (task_id TEXT PRIMARY KEY, grant_id TEXT NOT NULL, active INTEGER NOT NULL)"
        )
        connection.execute("INSERT INTO peer_tasks VALUES ('task', 'grant', 1)")
    store = PeerTaskStore(tmp_path)
    assert store.generation("task") == 0
    assert store.is_active("task")
    store.release("task", "grant", generation=0)
    assert store.reserve("task", "grant", 1, reuse_active=False)
    assert store.generation("task") == 1
