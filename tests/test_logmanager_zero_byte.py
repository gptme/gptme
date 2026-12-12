"""A manager that loaded a zero-byte transcript still has an append cursor."""

import json
from pathlib import Path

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
