"""Stale-manager appends versus another manager's undo (gptme/gptme#6050)."""

import json
import os
import stat
from pathlib import Path

import pytest

from gptme.logmanager import Log, LogManager, eventlog
from gptme.message import Message


def _contents(path: Path) -> list[str]:
    return [
        json.loads(line)["content"]
        for line in path.read_text(encoding="utf-8").splitlines()
    ]


@pytest.mark.parametrize("as_log", [False, True])
@pytest.mark.parametrize("index", [0, 1])
def test_insert_before_concurrent_append_preserves_edit_snapshot(
    tmp_path: Path, as_log: bool, index: int
) -> None:
    logdir = tmp_path / "conv"
    LogManager(
        [Message("user", "a"), Message("assistant", "b")], logdir=logdir, lock=False
    ).write()
    editor = LogManager.load(logdir, lock=False)
    writer = LogManager.load(logdir, lock=False)
    writer.append(Message("user", "c"))
    writer.append(Message("assistant", "d"))
    rows = list(editor.log)
    rows.insert(index, Message("system", "x"))
    editor.edit(Log(rows) if as_log else rows)

    expected = [m.content for m in rows] + ["c", "d"]
    assert _contents(logdir / "conversation.jsonl") == expected
    assert [m.content for m in editor.log] == expected
    edits = [
        e
        for e in eventlog.read_events(logdir)
        if e["type"] == eventlog.EVENT_MESSAGE_EDIT
    ]
    assert [m["content"] for m in edits[-1]["payload"]["messages"]] == expected


@pytest.mark.parametrize("as_log", [False, True])
@pytest.mark.parametrize("content", ["after!", "a longer edit"])
def test_stale_manager_preserves_fresh_edit(
    tmp_path: Path, as_log: bool, content: str
) -> None:
    logdir = tmp_path / "conv"
    LogManager([Message("user", "before")], logdir=logdir, lock=False).write()
    editor = LogManager.load(logdir, lock=False)
    stale = LogManager.load(logdir, lock=False)
    rows = [editor.log[0].replace(content=content)]
    editor.edit(Log(rows) if as_log else rows)
    stale.append(Message("assistant", "reply"))
    assert [m.content for m in stale.log] == [content, "reply"]
    editor.append(Message("user", "next"))
    assert _contents(logdir / "conversation.jsonl") == [content, "reply", "next"]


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


@pytest.mark.parametrize("stored_hash", [None, "missing-store-entry"])
@pytest.mark.parametrize("local_edit", [False, True])
def test_stale_manager_undo_with_resnapshotted_attachment(
    tmp_path: Path, stored_hash: str | None, local_edit: bool
) -> None:
    """Snapshotting is not an edit, but an actual edit must still win."""
    attachment = tmp_path / "attached.txt"
    attachment.write_text("attached content")
    logdir = tmp_path / "conv"
    logdir.mkdir()
    path = logdir / "conversation.jsonl"
    # Write raw rows so load must snapshot a legacy or missing-store attachment.
    Log(
        [
            Message("user", "p"),
            Message(
                "assistant",
                "x",
                files=[attachment],
                file_hashes={str(attachment): stored_hash} if stored_hash else {},
            ),
        ]
    ).write_jsonl(path)
    undoer = LogManager.load(logdir, lock=False)
    stale = LogManager.load(logdir, lock=False)
    assert stale.log.messages[1] is not stale.log.persisted[1]
    assert stale.log.messages[1].file_hashes[str(attachment)] != stored_hash

    undoer.undo(quiet=True)
    assert _contents(path) == ["p"]
    if local_edit:
        stale.log.messages[0] = stale.log.messages[0].replace(content="p (edited)")
    stale.append(Message("user", "y"))

    expected = ["p (edited)", "x", "y"] if local_edit else ["p", "y"]
    assert _contents(path) == expected
    assert [m.content for m in stale.log] == expected
    stale.append(Message("assistant", "z"))
    assert _contents(path) == [*expected, "z"]


@pytest.mark.parametrize("stored_hash", [None, "missing-store-entry"])
@pytest.mark.parametrize("local_edit", [False, True])
def test_stale_manager_undo_with_resnapshotted_retained_attachment(
    tmp_path: Path, stored_hash: str | None, local_edit: bool
) -> None:
    """The undoer writes snapshotted hashes on a *retained* attachment.

    Comparing that on-disk prefix against raw ``persisted`` rows (legacy
    ``{}`` or a missing-store hash) looks like divergence, so the stale
    append rewrites and resurrects the undone message. Snapshotting is
    still not a local edit; a genuine edit of the retained row still wins.
    """
    attachment = tmp_path / "attached.txt"
    attachment.write_text("attached content")
    logdir = tmp_path / "conv"
    logdir.mkdir()
    path = logdir / "conversation.jsonl"
    Log(
        [
            Message(
                "user",
                "p",
                files=[attachment],
                file_hashes={str(attachment): stored_hash} if stored_hash else {},
            ),
            Message("assistant", "x"),
        ]
    ).write_jsonl(path)
    undoer = LogManager.load(logdir, lock=False)
    stale = LogManager.load(logdir, lock=False)
    assert stale.log.messages[0] is not stale.log.persisted[0]
    assert stale.log.messages[0].file_hashes[str(attachment)] != stored_hash

    undoer.undo(quiet=True)
    assert _contents(path) == ["p"]
    if local_edit:
        stale.log.messages[0] = stale.log.messages[0].replace(content="p (edited)")
    stale.append(Message("user", "y"))

    expected = ["p (edited)", "x", "y"] if local_edit else ["p", "y"]
    assert _contents(path) == expected
    assert [m.content for m in stale.log] == expected
    stale.append(Message("assistant", "z"))
    assert _contents(path) == [*expected, "z"]


@pytest.mark.parametrize("stored_hash", [None, "missing-store-entry"])
@pytest.mark.parametrize("stale_snapshots", [False, True])
@pytest.mark.parametrize("failure", ["missing", "unreadable"])
@pytest.mark.parametrize("local_edit", [False, True])
def test_stale_manager_undo_with_different_attachment_snapshots(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    stored_hash: str | None,
    stale_snapshots: bool,
    failure: str,
    local_edit: bool,
) -> None:
    """A failed snapshot in either manager is not a divergent history edit."""
    from gptme.util import file_storage

    attachment = tmp_path / "attached.txt"
    attachment.write_text("attached content")
    logdir = tmp_path / "conv"
    logdir.mkdir()
    path = logdir / "conversation.jsonl"
    Log(
        [
            Message(
                "user",
                "p",
                files=[attachment],
                file_hashes={str(attachment): stored_hash} if stored_hash else {},
            ),
            Message("assistant", "x"),
        ]
    ).write_jsonl(path)

    def fail_store(*args, **kwargs):
        raise OSError("attachment unreadable")

    # Use real loads; make only one of them fail to snapshot the retained row.
    if stale_snapshots:
        stale = LogManager.load(logdir, lock=False)
    else:
        undoer = LogManager.load(logdir, lock=False)
    with monkeypatch.context() as patch:
        if failure == "missing":
            attachment.unlink()
        else:
            patch.setattr(file_storage, "store_file", fail_store)
        if stale_snapshots:
            undoer = LogManager.load(logdir, lock=False)
        else:
            stale = LogManager.load(logdir, lock=False)
    attachment.write_text("attached content")
    assert stale.log.messages[0].file_hashes != undoer.log.messages[0].file_hashes

    undoer.undo(quiet=True)
    assert _contents(path) == ["p"]
    if local_edit:
        stale.log.messages[0] = stale.log.messages[0].replace(content="p (edited)")
    stale.append(Message("user", "y"))

    expected = ["p (edited)", "x", "y"] if local_edit else ["p", "y"]
    assert _contents(path) == expected
    assert [m.content for m in stale.log] == expected
    stale.append(Message("assistant", "z"))
    assert _contents(path) == [*expected, "z"]


@pytest.mark.parametrize("stored_snapshot", [False, True])
def test_stale_manager_attachment_change_and_undo(
    tmp_path: Path, stored_snapshot: bool
) -> None:
    """Repair migrations, but do not conflate an edit to a valid stored hash."""
    from gptme.util.file_storage import store_file

    attachment = tmp_path / "attached.txt"
    attachment.write_text("old content")
    logdir = tmp_path / "conv"
    logdir.mkdir()
    hashes = {}
    if stored_snapshot:
        hashes[str(attachment)] = store_file(logdir, attachment)[0]
    path = logdir / "conversation.jsonl"
    Log(
        [
            Message("user", "p", files=[attachment], file_hashes=hashes),
            Message("assistant", "x"),
        ]
    ).write_jsonl(path)
    stale = LogManager.load(logdir, lock=False)
    attachment.write_text("new content")
    undoer = LogManager.load(logdir, lock=False)
    if stored_snapshot:
        # An explicit edit to a valid snapshot is divergence, not migration.
        new_hash = store_file(logdir, attachment)[0]
        undoer.log.messages[0] = undoer.log.messages[0].replace(
            file_hashes={str(attachment): new_hash}
        )
    undoer.undo(quiet=True)
    disk_hashes = Log.read_jsonl(path).messages[0].file_hashes
    assert disk_hashes != stale.log.messages[0].file_hashes

    stale.append(Message("user", "y"))

    assert _contents(path) == (["p", "x", "y"] if stored_snapshot else ["p", "y"])
    if not stored_snapshot:
        assert Log.read_jsonl(path).messages[0].file_hashes == disk_hashes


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


def test_unparseable_replacement_rows_are_not_an_undo(tmp_path: Path) -> None:
    """Rows the tolerant reader skips shorten the parse, but nothing was undone."""
    logdir = tmp_path / "conv"
    LogManager(
        [Message("user", "p"), Message("assistant", "x")], logdir=logdir, lock=False
    ).write()
    stale = LogManager.load(logdir, lock=False)
    path = logdir / "conversation.jsonl"
    keep = json.loads(path.read_text().splitlines()[0])
    replacement = tmp_path / "replacement.jsonl"
    # A row of the wrong type is skipped on read; it is data, not an undo.
    replacement.write_text(
        json.dumps(keep) + "\n" + json.dumps({"role": 1, "content": "x"}) + "\n"
    )
    replacement.replace(path)

    stale.append(Message("user", "y"))

    assert [m.content for m in stale.log] == ["p", "x", "y"]
    assert "y" in _contents_lenient(path)


def test_replacement_with_no_parseable_rows_is_not_an_undo(tmp_path: Path) -> None:
    logdir = tmp_path / "conv"
    LogManager(
        [Message("user", "p"), Message("assistant", "x")], logdir=logdir, lock=False
    ).write()
    stale = LogManager.load(logdir, lock=False)
    path = logdir / "conversation.jsonl"
    replacement = tmp_path / "replacement.jsonl"
    replacement.write_text("not json\n")
    replacement.replace(path)

    stale.append(Message("user", "y"))

    assert [m.content for m in stale.log] == ["p", "x", "y"]


def _contents_lenient(path: Path) -> list[str]:
    out = []
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            out.append(json.loads(line)["content"])
        except (ValueError, KeyError):
            pass
    return out


@pytest.mark.parametrize(
    "rel",
    [
        "conversation.jsonl",
        "lossless.jsonl",
        "branch-archives/dev.jsonl",
        "branches/dev.jsonl",
        "views/dev.jsonl",
        "branches/dev/lossless.jsonl",
    ],
)
@pytest.mark.parametrize("conv_id", ["conv", "branches", "views"])
def test_conversation_logdir_resolves_transcript_paths(
    tmp_path: Path, rel: str, conv_id: str
) -> None:
    from gptme.logmanager.manager import _conversation_logdir

    logdir = tmp_path / conv_id
    logdir.mkdir()
    (logdir / "conversation.jsonl").write_text("")
    output = logdir / rel
    output.parent.mkdir(parents=True, exist_ok=True)
    assert _conversation_logdir(output) == logdir


@pytest.mark.parametrize("extra", [False, True])
def test_stale_append_preserves_another_managers_edit(
    tmp_path: Path, extra: bool
) -> None:
    path = tmp_path / "conversation.jsonl"
    stale = Log([Message("user", "prompt"), Message("assistant", "x")]).write_jsonl(
        path
    )
    edited = (
        Log.read_jsonl(path)
        .pop()
        .append(Message("assistant", "x-edited"))
        .write_jsonl(path)
    )
    expected = ["prompt", "x-edited"]
    if extra:
        edited.append(Message("user", "z")).write_jsonl(path, append=True)
        expected.append("z")
    stale.append(Message("user", "y")).write_jsonl(path, append=True)
    assert _contents(path) == [*expected, "y"]


def test_unwritable_lineage_does_not_abort_edit(tmp_path: Path) -> None:
    path = tmp_path / "conversation.jsonl"
    log = Log([Message("user", "before")]).write_jsonl(path)
    # Replacing a directory with the marker fails even when running as root.
    marker = tmp_path / "conversation.jsonl.lineage"
    marker.mkdir()
    before = set(tmp_path.iterdir())
    edited = log.pop().append(Message("user", "after")).write_jsonl(path)
    assert _contents(path) == ["after"]
    assert set(tmp_path.iterdir()) == before
    edited.append(Message("user", "next")).write_jsonl(path, append=True)
    assert _contents(path) == ["after", "next"]


@pytest.mark.parametrize("blocked", [False, True])
def test_stale_append_preserves_equal_size_edit_without_marker(
    tmp_path: Path, blocked: bool
) -> None:
    path = tmp_path / "conversation.jsonl"
    stale = Log([Message("user", "before")]).write_jsonl(path)
    edited = stale[0].replace(content="after!")
    if blocked:
        (tmp_path / "conversation.jsonl.lineage").mkdir()
        stale.pop().append(edited).write_jsonl(path)
    else:
        Log([edited]).write_jsonl(path)
    assert path.stat().st_size == stale.persisted_size
    saved = stale.append(Message("assistant", "reply")).write_jsonl(path, append=True)
    assert [m.content for m in saved] == ["after!", "reply"]
    assert _contents(path) == ["after!", "reply"]


@pytest.mark.parametrize(("index", "extra"), [(0, False), (1, False), (1, True)])
@pytest.mark.parametrize("reuse_inode", [False, True])
def test_stale_append_preserves_chained_edits(
    tmp_path: Path,
    index: int,
    extra: bool,
    reuse_inode: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    logdir = tmp_path / "conv"
    LogManager(
        [Message("user", "a"), Message("assistant", "b")], logdir=logdir, lock=False
    ).write()
    editor = LogManager.load(logdir, lock=False)
    stale = LogManager.load(logdir, lock=False)
    editor.edit([editor.log[0].replace(content="first edit"), editor.log[1]])
    if extra:
        editor.append(Message("user", "extra"))
    rows = list(editor.log)
    rows[index] = rows[index].replace(content="second edit")
    editor.edit(rows)
    if reuse_inode:
        # Linux can recycle the original inode on the second replacement.
        monkeypatch.setattr(Log, "_replaced", lambda self, info: False)
    stale.append(Message("user", "stale"))
    assert _contents(logdir / "conversation.jsonl") == [m.content for m in rows] + [
        "stale"
    ]


@pytest.mark.parametrize("final", ["c", "a"])
def test_equal_size_recycled_inode_refreshes_cursor(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, final: str
) -> None:
    path = tmp_path / "conversation.jsonl"
    stale = Log([Message("user", "a")]).write_jsonl(path)
    editor = Log.read_jsonl(path)
    for content in ("b", final):
        editor = (
            editor.pop().append(editor[0].replace(content=content)).write_jsonl(path)
        )
    assert path.stat().st_size == stale.persisted_size
    monkeypatch.setattr(Log, "_replaced", lambda self, info: False)
    saved = stale.append(Message("assistant", "reply")).write_jsonl(path, append=True)
    assert [m.content for m in saved.persisted] == [final, "reply"]
    saved.pop().write_jsonl(path)
    assert _contents(path) == [final]


@pytest.mark.parametrize("marker", [b"broken", b"0:bad:parent", b"42:bad:parent"])
def test_invalid_marker_does_not_hide_current_edit(
    tmp_path: Path, marker: bytes
) -> None:
    path = tmp_path / "conversation.jsonl"
    stale = Log([Message("user", "old")]).write_jsonl(path)
    (tmp_path / "conversation.jsonl.lineage").write_bytes(marker)
    stale.pop().append(Message("user", "a new edit")).write_jsonl(path)
    stale.append(Message("assistant", "reply")).write_jsonl(path, append=True)
    assert _contents(path) == ["a new edit", "reply"]


def test_unrelated_replacement_does_not_inherit_edit_marker(tmp_path: Path) -> None:
    path = tmp_path / "conversation.jsonl"
    stale = Log([Message("user", "old")]).write_jsonl(path)
    Log.read_jsonl(path).pop().append(Message("user", "edit")).write_jsonl(path)
    Log([Message("user", "other")]).write_jsonl(path)
    stale.append(Message("assistant", "reply")).write_jsonl(path, append=True)
    assert _contents(path) == ["old", "reply"]


@pytest.mark.skipif(os.name == "nt", reason="POSIX group permissions")
@pytest.mark.parametrize("mode", [0o640, 0o600, 0o660])
def test_edit_marker_inherits_transcript_mode(tmp_path: Path, mode: int) -> None:
    path = tmp_path / "conversation.jsonl"
    log = Log([Message("user", "before")]).write_jsonl(path)
    path.chmod(mode)
    log.pop().append(Message("user", "after")).write_jsonl(path)
    assert (
        stat.S_IMODE((tmp_path / "conversation.jsonl.lineage").stat().st_mode) == mode
    )


def test_append_during_edit_snapshot_keeps_both_writers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "conversation.jsonl"
    stale = Log([Message("user", "before")]).write_jsonl(path)
    # Different sizes bypass the fast append probe so the first binary
    # open below really is the edit snapshot, not its trailing-newline check.
    Log.read_jsonl(path).pop().append(Message("user", "longer edit")).write_jsonl(path)
    assert path.stat().st_size != stale.persisted_size
    original = Path.open
    injected = False

    def open_with_append(self: Path, mode: str = "r", *args, **kwargs):
        nonlocal injected
        if self == path and mode == "rb" and not injected:
            injected = True
            with original(path, "a", encoding="utf-8") as out:
                out.write(
                    json.dumps(Message("assistant", "concurrent").to_dict()) + "\n"
                )
        return original(self, mode, *args, **kwargs)

    monkeypatch.setattr(Path, "open", open_with_append)
    stale.append(Message("user", "pending")).write_jsonl(path, append=True)
    assert injected
    assert _contents(path) == ["longer edit", "concurrent", "pending"]


def test_append_after_edit_snapshot_preserves_live_inode(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "conversation.jsonl"
    stale = Log([Message("user", "before")]).write_jsonl(path)
    editor = (
        Log.read_jsonl(path).pop().append(Message("user", "edited")).write_jsonl(path)
    )
    original = Log._matches_edit

    def append_after_read(self: Log, output: Path, raw: bytes) -> bool:
        nonlocal editor
        # Only inject the race on the stale snapshot, not on its rebased retry.
        if self.persisted != stale.persisted:
            return original(self, output, raw)
        assert original(self, output, raw)
        editor = editor.append(Message("user", "z")).write_jsonl(path, append=True)
        return True

    monkeypatch.setattr(Log, "_matches_edit", append_after_read)
    saved = stale.append(Message("user", "pending")).write_jsonl(path, append=True)
    assert saved.persisted_file_id == editor.persisted_file_id
    assert [m.content for m in saved] == ["edited", "z", "pending"]
    editor.append(Message("assistant", "next")).write_jsonl(path, append=True)
    assert _contents(path) == ["edited", "z", "pending", "next"]
