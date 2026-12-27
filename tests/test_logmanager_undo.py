from pathlib import Path

import pytest

from gptme.logmanager import Log, LogManager
from gptme.message import Message


@pytest.mark.parametrize(
    "last",
    [
        Message("user", "/home/me/notes.md please summarize this file"),
        Message("assistant", "/help"),
    ],
)
def test_undo_backs_up_slash_prefixed_messages(tmp_path: Path, last: Message) -> None:
    manager = LogManager.load(tmp_path / "conv", create=True, lock=False)
    manager.append(Message("user", "first", quiet=True))
    manager.append(last)

    manager.undo(quiet=True)

    backup = Log.read_jsonl(manager.logdir / "branches" / "main-undo-0.jsonl")
    assert [m.content for m in backup] == ["first", last.content]
    assert [m.content for m in Log.read_jsonl(manager.logfile)] == ["first"]


def test_undo_skips_backup_only_for_commands(tmp_path: Path) -> None:
    manager = LogManager.load(tmp_path / "conv", create=True, lock=False)
    manager.append(Message("user", "first", quiet=True))
    command = Message("user", "/log /tmp/notes", quiet=True)
    manager.append(command)
    manager.undo(quiet=True)
    backup = manager.logdir / "branches" / "main-undo-0.jsonl"
    assert not backup.exists()

    manager.append(command)
    manager.undo(2, quiet=True)
    assert [m.content for m in Log.read_jsonl(backup)] == ["first", command.content]
