"""A manager that loaded a zero-byte transcript still has an append cursor."""

import json
from pathlib import Path

import pytest

from gptme.logmanager import Log, LogManager
from gptme.message import Message


def test_manager_loaded_from_zero_byte_file_keeps_other_writers_rows(tmp_path: Path):
    """A manager that loaded an empty transcript must not replace later rows.

    Both managers load the same zero-byte ``conversation.jsonl``. A writes a
    message first; B's first write must append after it, not replace the file.
    """
    logdir = tmp_path / "conv"
    logdir.mkdir()
    path = logdir / "conversation.jsonl"
    path.touch()

    a = LogManager.load(logdir, lock=False)
    b = LogManager.load(logdir, lock=False)

    a.append(Message("user", "from a"))
    b.append(Message("user", "from b"))

    def contents() -> list[str]:
        return [json.loads(line)["content"] for line in path.read_text().splitlines()]

    assert contents() == ["from a", "from b"]
    # B learned A's row, so a later write keeps both and does not duplicate.
    b.append(Message("user", "b again"))
    assert contents() == ["from a", "from b", "b again"]


def test_manager_loaded_from_zero_byte_file_appends_when_still_empty(tmp_path: Path):
    """With no concurrent writer the first write appends in place."""
    logdir = tmp_path / "conv"
    logdir.mkdir()
    path = logdir / "conversation.jsonl"
    path.touch()
    inode = path.stat().st_ino

    manager = LogManager.load(logdir, lock=False)
    manager.append(Message("user", "hello"))

    assert path.stat().st_ino == inode
    assert [m.content for m in Log.read_jsonl(path)] == ["hello"]


def test_zero_byte_cursor_recreates_deleted_file(tmp_path: Path) -> None:
    """Removing the empty file after load must not prevent the first write."""
    path = tmp_path / "conversation.jsonl"
    path.touch()
    log = Log.read_jsonl(path).append(Message("user", "hello"))
    path.unlink()

    written = log.write_jsonl(path, append=True)

    assert [m.content for m in Log.read_jsonl(path)] == ["hello"]
    assert written.persisted == tuple(written.messages)


def test_zero_byte_cursor_stat_error_disallows_append(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A stat failure after the existence check cannot prove the file empty."""
    path = tmp_path / "conversation.jsonl"
    path.touch()
    log = Log.read_jsonl(path).append(Message("user", "hello"))
    real_stat = Path.stat
    real_exists = Path.exists
    checked_exists = False

    def exists(self: Path) -> bool:
        nonlocal checked_exists
        result = real_exists(self)
        if self == path:
            checked_exists = True
        return result

    def fail_stat(self: Path, *args, **kwargs):
        if self == path and checked_exists:
            raise PermissionError("stat denied after exists")
        return real_stat(self, *args, **kwargs)

    monkeypatch.setattr(Path, "exists", exists)
    monkeypatch.setattr(Path, "stat", fail_stat)

    assert not log._can_append(path)
    assert checked_exists
    assert path.read_bytes() == b""


def test_empty_prefix_with_nonzero_cursor_does_not_adopt_foreign_tail(
    tmp_path: Path,
) -> None:
    """Rows skipped by the reader are not evidence of an empty transcript."""
    path = tmp_path / "conversation.jsonl"
    path.write_text("\n")
    log = Log.read_jsonl(path)
    assert not log.messages
    assert log.persisted_size == 1
    with path.open("a") as file:
        file.write(json.dumps(Message("user", "later row").to_dict()) + "\n")

    assert not log._can_append(path)
    assert log._concurrent_tail(path) == (0, (), None, None)
