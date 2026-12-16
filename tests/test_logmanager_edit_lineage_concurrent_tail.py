"""A same-count edit merged with a concurrent tail must survive the original
writer's next stale append (gptme/gptme#6138, finding r4933858477 on #6273)."""

import json
from pathlib import Path

import pytest

from gptme.logmanager import Log, LogManager
from gptme.message import Message


def _contents(path: Path) -> list[str]:
    return [json.loads(line)["content"] for line in path.read_text().splitlines()]


@pytest.mark.parametrize(
    "api", ["manager.edit(list)", "manager.edit(Log)", "Log.write_jsonl"]
)
def test_same_count_edit_merged_with_concurrent_tail(tmp_path: Path, api: str):
    logdir = tmp_path / "conv"
    path = logdir / "conversation.jsonl"
    LogManager(
        [Message("user", "a"), Message("assistant", "b")], logdir=logdir, lock=False
    ).write()
    editor = LogManager.load(logdir, lock=False)
    writer = LogManager.load(logdir, lock=False)
    writer.append(Message("user", "c"))

    rows = list(editor.log)
    rows[0] = rows[0].replace(content="a longer edit")
    if api == "manager.edit(list)":
        editor.edit(rows)
    elif api == "manager.edit(Log)":
        editor.edit(Log(rows))
    else:
        editor.log = editor.log.pop().pop().append(rows[0]).append(rows[1])
        editor.write()
    assert _contents(path) == ["a longer edit", "b", "c"]

    writer.append(Message("assistant", "d"))
    assert _contents(path) == ["a longer edit", "b", "c", "d"]


def test_edit_then_stale_append_keeps_edit(tmp_path: Path):
    """The issue's own repro: edit [a,b,c] then a stale writer appends d."""
    logdir = tmp_path / "conv"
    path = logdir / "conversation.jsonl"
    LogManager(
        [Message("user", "a"), Message("assistant", "b"), Message("user", "c")],
        logdir=logdir,
        lock=False,
    ).write()
    editor = LogManager.load(logdir, lock=False)
    writer = LogManager.load(logdir, lock=False)
    rows = list(editor.log)
    rows[0] = rows[0].replace(content="a longer edit")
    editor.edit(rows)
    writer.append(Message("assistant", "d"))
    assert _contents(path) == ["a longer edit", "b", "c", "d"]


def test_edit_merged_with_tail_of_two_writers_keeps_edit_for_both(tmp_path: Path):
    """The merged file is only the *last* writer's cursor; the first writer's
    cursor is an intermediate snapshot of the tail and must be a parent too."""
    logdir = tmp_path / "conv"
    path = logdir / "conversation.jsonl"
    LogManager(
        [Message("user", "a"), Message("assistant", "b")], logdir=logdir, lock=False
    ).write()
    editor = LogManager.load(logdir, lock=False)
    first = LogManager.load(logdir, lock=False)
    second = LogManager.load(logdir, lock=False)
    first.append(Message("user", "c"))
    second.append(Message("user", "e"))
    assert _contents(path) == ["a", "b", "c", "e"]

    rows = list(editor.log)
    rows[0] = rows[0].replace(content="a longer edit")
    editor.edit(rows)
    assert _contents(path) == ["a longer edit", "b", "c", "e"]

    first.append(Message("assistant", "d"))
    assert _contents(path) == ["a longer edit", "b", "c", "e", "d"]
    second.append(Message("assistant", "f"))
    assert _contents(path) == ["a longer edit", "b", "c", "e", "d", "f"]


def test_edit_merged_with_a_long_tail_keeps_edit_for_the_first_writer(tmp_path: Path):
    logdir = tmp_path / "conv"
    path = logdir / "conversation.jsonl"
    LogManager(
        [Message("user", "a"), Message("assistant", "b")], logdir=logdir, lock=False
    ).write()
    editor = LogManager.load(logdir, lock=False)
    first = LogManager.load(logdir, lock=False)
    second = LogManager.load(logdir, lock=False)
    first.append(Message("user", "c"))
    for i in range(12):
        second.append(Message("user", f"x{i}"))
    before = _contents(path)
    assert len(before) == 15

    rows = list(editor.log)
    rows[0] = rows[0].replace(content="a longer edit")
    editor.edit(rows)

    first.append(Message("assistant", "d"))
    assert _contents(path) == ["a longer edit", *before[1:], "d"]


def test_tail_cursor_offsets_count_blank_lines(tmp_path: Path):
    logdir = tmp_path / "conv"
    logdir.mkdir()
    path = logdir / "conversation.jsonl"
    rows = [Message("user", "a"), Message("assistant", "b")]
    path.write_text(
        json.dumps(rows[0].to_dict()) + "\n\n" + json.dumps(rows[1].to_dict()) + "\n"
    )
    editor = LogManager.load(logdir, lock=False)
    first = LogManager.load(logdir, lock=False)
    second = LogManager.load(logdir, lock=False)
    first.append(Message("user", "c"))
    second.append(Message("user", "e"))

    edited = list(editor.log)
    edited[0] = edited[0].replace(content="a longer edit")
    editor.edit(edited)

    first.append(Message("assistant", "d"))
    assert [c for c in _contents(path) if c] == ["a longer edit", "b", "c", "e", "d"]


def test_edit_merged_with_a_tail_longer_than_the_cursor_cap(tmp_path: Path):
    """A tail with more boundaries than the old 24-cursor cap still names the
    first writer's cursor (gptme/gptme#6373 P2: `ids[-24:]` dropped it, so a
    stale append from the earliest writer overwrote the edit)."""
    logdir = tmp_path / "conv"
    path = logdir / "conversation.jsonl"
    LogManager(
        [Message("user", "a"), Message("assistant", "b")], logdir=logdir, lock=False
    ).write()
    editor = LogManager.load(logdir, lock=False)
    first = LogManager.load(logdir, lock=False)
    second = LogManager.load(logdir, lock=False)
    first.append(Message("user", "c"))
    for i in range(25):
        second.append(Message("user", f"x{i}"))
    before = _contents(path)
    assert len(before) == 28

    rows = list(editor.log)
    rows[0] = rows[0].replace(content="a longer edit")
    editor.edit(rows)

    first.append(Message("assistant", "d"))
    assert _contents(path) == ["a longer edit", *before[1:], "d"]


@pytest.mark.parametrize("stored_hash", [None, "missing-store-entry"])
def test_merged_parent_matches_disk_after_attachment_resnapshot(
    tmp_path: Path, stored_hash: str | None
) -> None:
    """The merged parent must fingerprint the rows as they are on disk, not the
    pre-migration copy we loaded (gptme/gptme#6373 P1 714594ec9109).

    A legacy attachment row without hashes is re-snapshotted on load; the other
    writer's append publishes the hashed row and its cursor fingerprints that.
    """
    attachment = tmp_path / "attached.txt"
    attachment.write_text("attached content")
    logdir = tmp_path / "conv"
    logdir.mkdir()
    path = logdir / "conversation.jsonl"
    Log(
        [
            Message("user", "a"),
            Message(
                "assistant",
                "b",
                files=[attachment],
                file_hashes={str(attachment): stored_hash} if stored_hash else {},
            ),
        ]
    ).write_jsonl(path)
    editor = LogManager.load(logdir, lock=False)
    writer = LogManager.load(logdir, lock=False)
    writer.append(Message("user", "c"))
    assert _contents(path) == ["a", "b", "c"]

    rows = list(editor.log)
    rows[0] = rows[0].replace(content="a longer edit")
    editor.edit(rows)
    assert _contents(path) == ["a longer edit", "b", "c"]

    writer.append(Message("assistant", "d"))
    assert _contents(path) == ["a longer edit", "b", "c", "d"]
