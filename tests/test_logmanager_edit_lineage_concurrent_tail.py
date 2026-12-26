"""A same-count edit merged with a concurrent tail must survive the original
writer's next stale append (gptme/gptme#6138, finding r4933858477 on #6273)."""

import json
import os
from pathlib import Path

import pytest

from gptme.logmanager import Log, LogManager
from gptme.message import Message


def _contents(path: Path) -> list[str]:
    return [
        json.loads(line)["content"]
        for line in path.read_text(encoding="utf-8").splitlines()
    ]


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


def test_marker_stays_within_the_read_budget_for_a_huge_tail(tmp_path: Path):
    """The marker must fit `_LINEAGE_MARKER_READ` (gptme/gptme#6373 P2
    0c4ee621e4b6): the tail cursors plus the merged id plus our own persisted id
    used to exceed the read budget, so the trailing parents were truncated on
    read and a writer holding one of them reverted the edit."""
    logdir = tmp_path / "conv"
    path = logdir / "conversation.jsonl"
    LogManager(
        [Message("user", "a"), Message("assistant", "b")], logdir=logdir, lock=False
    ).write()
    editor = LogManager.load(logdir, lock=False)
    stale = LogManager.load(logdir, lock=False)
    tail = [f"x{i}" for i in range(1005)]
    with path.open("a", encoding="utf-8") as stream:
        for content in tail:
            stream.write(json.dumps(Message("user", content).to_dict()) + "\n")
    before = _contents(path)
    assert len(before) == 2 + len(tail)

    rows = list(editor.log)
    rows[0] = rows[0].replace(content="a longer edit")
    editor.edit(rows)
    assert _contents(path) == ["a longer edit", *before[1:]]

    marker = path.with_name(path.name + ".lineage")
    assert len(marker.read_bytes()) <= 65 * 1000 + 128

    stale.append(Message("assistant", "d"))
    assert _contents(path) == ["a longer edit", *before[1:], "d"]


def test_edit_merged_with_legacy_rows_keeps_edit_for_the_writer(tmp_path: Path):
    """Rows written before transcripts carried timestamps fall back to the file
    mtime, which differs per reader (gptme/gptme#6373 P2 5aadfce36069). The
    writer's cursor must still match the published parents."""
    logdir = tmp_path / "conv"
    logdir.mkdir()
    path = logdir / "conversation.jsonl"
    path.write_text(
        "".join(
            json.dumps(row) + "\n"
            for row in [
                {"role": "user", "content": "a"},
                {"role": "assistant", "content": "b"},
            ]
        )
    )
    loaded_at = 1_600_000_000
    os.utime(path, (loaded_at, loaded_at))
    editor = LogManager.load(logdir, lock=False)
    writer = LogManager.load(logdir, lock=False)
    # The writer's append advances the mtime a timestamp-less row falls back to.
    os.utime(path, (loaded_at + 3600, loaded_at + 3600))
    writer.append(Message("user", "c"))
    assert _contents(path) == ["a", "b", "c"]

    rows = list(editor.log)
    rows[0] = rows[0].replace(content="a longer edit")
    editor.edit(rows)
    assert _contents(path) == ["a longer edit", "b", "c"]

    writer.append(Message("assistant", "d"))
    assert _contents(path) == ["a longer edit", "b", "c", "d"]


def test_tail_cursor_offsets_ignore_a_bom_only_line(tmp_path: Path):
    """A line holding only a BOM is not a row to `_parse_jsonl_message`, so the
    cursor offsets must not count it either (gptme/gptme#6373 P2: the row
    counts disagreed and `_tail_cursors` published no cursor at all)."""
    logdir = tmp_path / "conv"
    logdir.mkdir()
    path = logdir / "conversation.jsonl"
    rows = [Message("user", "a"), Message("assistant", "b")]
    path.write_bytes(
        b"\xef\xbb\xbf\n"
        + "".join(json.dumps(row.to_dict()) + "\n" for row in rows).encode()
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


def test_tail_cursor_offsets_skip_an_unparsable_row(tmp_path: Path):
    """An unparsable row is skipped by the reader, so it is not in the merged
    rows. It must not disable edit lineage: a stale append would otherwise
    revert the edit and drop another writer's row (gptme/gptme#6454)."""
    logdir = tmp_path / "conv"
    path = logdir / "conversation.jsonl"
    LogManager(
        [Message("user", "a"), Message("assistant", "b")], logdir=logdir, lock=False
    ).write()
    lines = path.read_text().splitlines()
    bad = json.dumps({"role": 5, "content": ["x"]})
    path.write_text("\n".join([lines[0], bad, lines[1]]) + "\n")

    editor = LogManager.load(logdir, lock=False)
    first = LogManager.load(logdir, lock=False)
    second = LogManager.load(logdir, lock=False)
    first.append(Message("user", "c"))
    second.append(Message("user", "e"))

    edited = list(editor.log)
    edited[0] = edited[0].replace(content="a longer edit")
    editor.edit(edited)
    assert [c for c in _contents(path) if c] == ["a longer edit", "b", "c", "e"]

    first.append(Message("assistant", "d"))
    assert [c for c in _contents(path) if c] == ["a longer edit", "b", "c", "e", "d"]


def test_tail_cursor_covers_writer_that_loaded_past_an_unparsable_row(tmp_path: Path):
    """A writer that loaded the file after a trailing unparsable row holds the
    byte size past it. Its cursor must be named too, or its next append
    reverts the edit (review finding on gptme/gptme#6458)."""
    logdir = tmp_path / "conv"
    path = logdir / "conversation.jsonl"
    LogManager(
        [Message("user", "a"), Message("assistant", "b")], logdir=logdir, lock=False
    ).write()

    editor = LogManager.load(logdir, lock=False)
    first = LogManager.load(logdir, lock=False)
    second = LogManager.load(logdir, lock=False)
    first.append(Message("user", "c"))
    with path.open("a") as f:
        f.write(json.dumps({"role": 5, "content": ["x"]}) + "\n")
    third = LogManager.load(logdir, lock=False)
    second.append(Message("user", "e"))

    edited = list(editor.log)
    edited[0] = edited[0].replace(content="a longer edit")
    editor.edit(edited)
    assert [c for c in _contents(path) if c][:4] == ["a longer edit", "b", "c", "e"]

    third.append(Message("assistant", "d"))
    assert [c for c in _contents(path) if c] == ["a longer edit", "b", "c", "e", "d"]
