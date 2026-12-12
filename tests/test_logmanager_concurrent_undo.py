"""Stale-manager appends versus another manager's undo (gptme/gptme#6050)."""

import json
from pathlib import Path

from gptme.logmanager import Log, LogManager
from gptme.message import Message


def _contents(path: Path) -> list[str]:
    return [json.loads(line)["content"] for line in path.read_text().splitlines()]


def test_stale_manager_append_does_not_resurrect_undone_message(tmp_path: Path):
    """#6050: another manager's undo must survive a stale manager's append."""
    logdir = tmp_path / "conv"
    LogManager(
        [Message("system", "sys"), Message("user", "p"), Message("assistant", "x")],
        logdir=logdir,
        lock=False,
    ).write()
    undoer = LogManager.load(logdir, lock=False)
    stale = LogManager.load(logdir, lock=False)

    undoer.undo(quiet=True)
    path = logdir / "conversation.jsonl"
    assert _contents(path) == ["sys", "p"]

    stale.append(Message("user", "y"))

    assert _contents(path) == ["sys", "p", "y"]
    assert [m.content for m in stale.log] == ["sys", "p", "y"]
    # The rebased manager keeps appending cleanly onto the shorter file.
    stale.append(Message("assistant", "z"))
    assert _contents(path) == ["sys", "p", "y", "z"]


def test_write_jsonl_undo_of_everything_then_stale_append(tmp_path: Path):
    """Undoing every message leaves an empty file; the stale append still lands."""
    jsonl_file = tmp_path / "conversation.jsonl"
    stale = Log([Message("user", "x")]).write_jsonl(jsonl_file, append=True)
    Log([]).write_jsonl(jsonl_file)

    stale.append(Message("user", "y")).write_jsonl(jsonl_file, append=True)

    assert _contents(jsonl_file) == ["y"]


def test_write_jsonl_in_place_truncation_still_repaired(tmp_path: Path):
    """A same-inode shrink is file damage, not an undo: rewrite our copy."""
    jsonl_file = tmp_path / "conversation.jsonl"
    stale = Log([Message("user", "p"), Message("assistant", "x")]).write_jsonl(
        jsonl_file, append=True
    )
    first_line = jsonl_file.read_text().splitlines(keepends=True)[0]
    with open(jsonl_file, "r+", encoding="utf-8") as file:
        file.write(first_line)
        file.truncate()

    stale.append(Message("user", "y")).write_jsonl(jsonl_file, append=True)

    assert _contents(jsonl_file) == ["p", "x", "y"]


def test_write_jsonl_local_edit_wins_over_other_managers_undo(tmp_path: Path):
    """Our own in-place edit of the persisted prefix is not discarded by their undo."""
    jsonl_file = tmp_path / "conversation.jsonl"
    stale = Log([Message("user", "p"), Message("assistant", "x")]).write_jsonl(
        jsonl_file, append=True
    )
    Log.read_jsonl(jsonl_file).pop().write_jsonl(jsonl_file)

    stale.messages[0] = stale.messages[0].replace(content="p (edited)")
    stale.write_jsonl(jsonl_file, append=True)

    assert _contents(jsonl_file) == ["p (edited)", "x"]


def test_write_jsonl_skipped_own_messages_with_other_writer_and_unsaved(
    tmp_path: Path,
):
    """A retry (skipped > 0) must keep a foreign tail and still add unsaved messages."""
    jsonl_file = tmp_path / "conversation.jsonl"
    stale = Log([Message("user", "prompt")]).write_jsonl(jsonl_file, append=True)
    reply = Message("assistant", "reply")
    stale = stale.append(reply)

    # Our write landed but the cursor did not advance; another writer then appended.
    landed = (
        Log.read_jsonl(jsonl_file).append(reply).write_jsonl(jsonl_file, append=True)
    )
    landed.append(Message("user", "resume")).write_jsonl(jsonl_file, append=True)

    stale = stale.append(Message("assistant", "second"))
    stale = stale.write_jsonl(jsonl_file, append=True)

    assert _contents(jsonl_file) == ["prompt", "reply", "resume", "second"]
    assert [m.content for m in stale.messages] == [
        "prompt",
        "reply",
        "resume",
        "second",
    ]
