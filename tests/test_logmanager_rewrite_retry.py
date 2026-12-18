"""Concurrent transcript writes during edits and directory sync retries."""

import json
import os
from pathlib import Path

import pytest

from gptme.logmanager import Log
from gptme.logmanager import manager as storage
from gptme.message import Message


def _seed(path: Path) -> Log:
    return Log([Message("user", c) for c in "abc"]).write_jsonl(path)


@pytest.mark.parametrize(
    "shape", ["middle", "last", "replace", "insert", "reconstructed"]
)
def test_edit_sync_retry_keeps_concurrent_tail(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, shape: str
) -> None:
    path = tmp_path / "conversation.jsonl"
    original = _seed(path)
    a, b, c = original.messages
    x = Message("user", "x")
    rows = {
        "middle": [a, c],
        "last": [a, b],
        "reconstructed": [a, b],
        "replace": [a, x, c],
        "insert": [a, x, b, c],
    }[shape]
    edited = original.replace(messages=rows)
    original.append(Message("user", "foreign")).write_jsonl(path, append=True)

    def fail(directory: Path) -> None:
        raise OSError("sync failed")

    with monkeypatch.context() as patch:
        patch.setattr(storage, "sync_directory", fail)
        with pytest.raises(OSError, match="sync failed"):
            edited.write_jsonl(path, append=True)
    expected = [m.content for m in rows] + ["foreign"]
    assert [m.content for m in Log.read_jsonl(path)] == expected
    Log.read_jsonl(path).append(Message("user", "later")).write_jsonl(path, append=True)
    if shape == "reconstructed":
        edited = edited.replace(messages=[a.replace(), b])
    saved = edited.append(Message("user", "next")).write_jsonl(path, append=True)
    assert [m.content for m in saved] == expected + ["later", "next"]
    assert saved.messages == Log.read_jsonl(path).messages


def test_append_during_rewrite(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = tmp_path / "conversation.jsonl"
    original = _seed(path)
    edited = original.pop()
    fsync = os.fsync

    def race(fd: int) -> None:
        fsync(fd)
        monkeypatch.setattr(os, "fsync", fsync)
        original.append(Message("user", "late")).write_jsonl(path, append=True)

    monkeypatch.setattr(os, "fsync", race)
    saved = edited.write_jsonl(path, append=True)
    assert [m.content for m in saved] == ["a", "b", "late"]
    assert saved.messages == Log.read_jsonl(path).messages


@pytest.mark.parametrize("action", ["undo", "edit"])
def test_second_history_change_after_failed_sync(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, action: str
) -> None:
    path = tmp_path / "conversation.jsonl"
    original = _seed(path)
    edited = original.pop()
    original.append(Message("user", "foreign")).write_jsonl(path, append=True)

    def fail(directory: Path) -> None:
        raise OSError("sync failed")

    with monkeypatch.context() as patch:
        patch.setattr(storage, "sync_directory", fail)
        with pytest.raises(OSError, match="sync failed"):
            edited.write_jsonl(path, append=True)
    Log.read_jsonl(path).append(Message("user", "later")).write_jsonl(path, append=True)
    changed = (
        edited.pop()
        if action == "undo"
        else edited.replace(messages=[edited[0], Message("user", "new")])
    )
    saved = changed.write_jsonl(path, append=True)
    assert [m.content for m in saved] == [m.content for m in changed] + [
        "foreign",
        "later",
    ]
    assert saved.messages == Log.read_jsonl(path).messages


@pytest.mark.parametrize("action", ["undo", "edit"])
def test_manager_reedit_after_failed_sync(
    action: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    logdir = tmp_path / "conv"
    logdir.mkdir()
    path = logdir / "conversation.jsonl"
    original = _seed(path)
    editor = storage.LogManager.load(logdir, lock=False)
    original.append(Message("user", "foreign")).write_jsonl(path, append=True)
    sync = storage.sync_directory

    def fail(directory: Path) -> None:
        if directory == logdir and [m.content for m in Log.read_jsonl(path)] == [
            "a",
            "b",
            "foreign",
        ]:
            raise OSError("sync failed")
        sync(directory)

    with monkeypatch.context() as patch:
        patch.setattr(storage, "sync_directory", fail)
        with pytest.raises(OSError, match="sync failed"):
            editor.undo(quiet=True)
    if action == "undo":
        editor.undo(quiet=True)
        assert [m.content for m in Log.read_jsonl(path)] == ["a", "foreign"]
        return
    editor.edit([editor.log[0], Message("user", "replacement")])
    assert [m.content for m in Log.read_jsonl(path)] == ["a", "replacement", "foreign"]


@pytest.mark.parametrize("action", ["undo", "edit"])
@pytest.mark.parametrize("duplicate", [False, True])
@pytest.mark.parametrize("blank_line", [False, True])
def test_manager_changes_pending_row_after_backup_retry(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    action: str,
    duplicate: bool,
    blank_line: bool,
) -> None:
    logdir = tmp_path / "conv"
    logdir.mkdir()
    path = logdir / "conversation.jsonl"
    original = _seed(path)
    editor = storage.LogManager.load(logdir, lock=False)
    original.append(Message("user", "foreign")).write_jsonl(path, append=True)
    sync = storage.sync_directory

    def fail(directory: Path) -> None:
        if directory == logdir and [m.content for m in Log.read_jsonl(path)] == [
            "a",
            "b",
            "foreign",
        ]:
            raise OSError("sync failed")
        sync(directory)

    with monkeypatch.context() as patch:
        patch.setattr(storage, "sync_directory", fail)
        with pytest.raises(OSError, match="sync failed"):
            editor.undo(quiet=True)
        with pytest.raises(OSError, match="sync failed"):
            editor.append(Message("user", "pending"))
    if duplicate:
        Log.read_jsonl(path).append(editor.log[-1]).write_jsonl(path, append=True)
    if blank_line:
        with path.open("ab") as file:
            file.write(b"\n")
    if action == "undo":
        editor.undo(quiet=True)
        expected = ["a", "b", "foreign"] + (["pending"] if duplicate else [])
    else:
        editor.edit([*editor.log.messages[:-1], Message("user", "replacement")])
        expected = (
            ["a", "b", "foreign"] + (["pending"] if duplicate else []) + ["replacement"]
        )
    assert [m.content for m in Log.read_jsonl(path)] == expected
    assert [m.content for m in editor.log] == expected


@pytest.mark.parametrize(
    "action",
    ["undo", "edit", "delete-first", "clone-last", "insert-first", "replace-first"],
)
@pytest.mark.parametrize("fail_again", [False, True])
def test_migration_append_then_history_change_after_failed_sync(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, action: str, fail_again: bool
) -> None:
    attachment = tmp_path / "attached.txt"
    attachment.write_text("attached content")
    logdir = tmp_path / "conv"
    logdir.mkdir()
    path = logdir / "conversation.jsonl"
    original = Log([Message("user", "prompt", files=[attachment])]).write_jsonl(path)
    editor = storage.LogManager.load(logdir, lock=False)
    assert editor.log.loaded is not None
    assert editor.log.persisted[0].file_hashes != editor.log[0].file_hashes
    original.append(Message("user", "foreign")).write_jsonl(path, append=True)
    sync = storage.sync_directory

    def fail(directory: Path) -> None:
        if directory == logdir:
            raise OSError("sync failed")
        sync(directory)

    with monkeypatch.context() as patch:
        patch.setattr(storage, "sync_directory", fail)
        with pytest.raises(OSError, match="sync failed"):
            editor.append(Message("user", "pending"))
    assert [m.content for m in Log.read_jsonl(path)] == ["prompt", "foreign", "pending"]
    if fail_again:
        changed = editor.log.replace(
            messages=[editor.log[0], Message("user", "second")]
        )
        calls = 0

        def fail_rewrite(directory: Path) -> None:
            nonlocal calls
            calls += 1
            if calls == 2:
                raise OSError("sync failed")
            sync(directory)

        with monkeypatch.context() as patch:
            patch.setattr(storage, "sync_directory", fail_rewrite)
            with pytest.raises(OSError, match="sync failed"):
                changed.write_jsonl(path, append=True)
        editor.log = changed
        assert [m.content for m in Log.read_jsonl(path)] == [
            "prompt",
            "foreign",
            "second",
        ]
    if action == "undo":
        editor.undo(quiet=True)
        expected = ["prompt", "foreign"]
    elif action in ("delete-first", "clone-last"):
        pending = editor.log[-1]
        editor.edit([pending.replace() if action == "clone-last" else pending])
        expected = ["foreign", pending.content]
    elif action == "insert-first":
        pending = editor.log[-1]
        editor.edit([Message("user", "inserted"), *editor.log.messages])
        expected = ["inserted", "prompt", "foreign", pending.content]
    elif action == "replace-first":
        pending = editor.log[-1]
        editor.edit([Message("user", "replacement"), pending])
        expected = ["replacement", "foreign", pending.content]
    else:
        editor.edit([editor.log[0], Message("user", "replacement")])
        expected = ["prompt", "foreign", "replacement"]
    assert [m.content for m in Log.read_jsonl(path)] == expected
    assert [m.content for m in editor.log] == expected


@pytest.mark.parametrize("replace_inode", [False, True])
def test_changed_retry_does_not_claim_replaced_emitted_row(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, replace_inode: bool
) -> None:
    path = tmp_path / "conversation.jsonl"
    original = _seed(path)
    edited = original.pop()
    original.append(Message("user", "foreign")).write_jsonl(path, append=True)

    def fail_sync(directory: Path) -> None:
        raise OSError("sync failed")

    with monkeypatch.context() as patch:
        patch.setattr(storage, "sync_directory", fail_sync)
        with pytest.raises(OSError, match="sync failed"):
            edited.write_jsonl(path, append=True)
    pending = edited.append(Message("user", "pending"))
    append = storage._append_payload_if_size

    def fail_after_write(*args: object, **kwargs: object) -> None:
        append(*args, **kwargs)  # type: ignore[arg-type]
        raise OSError("append failed")

    with monkeypatch.context() as patch:
        patch.setattr(storage, "_append_payload_if_size", fail_after_write)
        with pytest.raises(OSError, match="append failed"):
            pending.write_jsonl(path, append=True)
    assert [m.content for m in Log.read_jsonl(path)] == ["a", "b", "foreign", "pending"]
    rows = path.read_bytes().splitlines(keepends=True)
    replacement = json.dumps(Message("user", "replacement").to_dict()) + "\n"
    payload = b"".join(rows[:-1]) + replacement.encode()
    if replace_inode:
        other = tmp_path / "replacement.jsonl"
        other.write_bytes(payload)
        other.replace(path)
    else:
        path.write_bytes(payload)
    # The replaced slot is not ours: we stop tracking our row without raising (no
    # EAGAIN loop) and keep the foreign rows, so the next write succeeds.
    _assert_recovers(path, pending.pop(), ("foreign", "replacement"))


@pytest.mark.parametrize("drop_ours", [False, True])
def test_changed_retry_survives_foreign_rewrite_dropping_earlier_row(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, drop_ours: bool
) -> None:
    """A foreign atomic rewrite that drops a row before our emitted row shifts
    its byte offset. Later writes must not raise EAGAIN forever."""
    path = tmp_path / "conversation.jsonl"
    original = _seed(path)
    edited = original.pop()
    original.append(Message("user", "foreign")).write_jsonl(path, append=True)

    def fail_sync(directory: Path) -> None:
        raise OSError("sync failed")

    with monkeypatch.context() as patch:
        patch.setattr(storage, "sync_directory", fail_sync)
        with pytest.raises(OSError, match="sync failed"):
            edited.write_jsonl(path, append=True)
    # A second foreign row lands after the retry prefix, ahead of our own row.
    Log.read_jsonl(path).append(Message("user", "second")).write_jsonl(
        path, append=True
    )
    pending = edited.append(Message("user", "pending"))
    append = storage._append_payload_if_size

    def fail_after_write(*args: object, **kwargs: object) -> None:
        append(*args, **kwargs)  # type: ignore[arg-type]
        raise OSError("append failed")

    with monkeypatch.context() as patch:
        patch.setattr(storage, "_append_payload_if_size", fail_after_write)
        with pytest.raises(OSError, match="append failed"):
            pending.write_jsonl(path, append=True)
    assert [m.content for m in Log.read_jsonl(path)] == [
        "a",
        "b",
        "foreign",
        "second",
        "pending",
    ]

    # The foreign writer atomically rewrites without its second row (and ours,
    # in the second case), so every later row moves up.
    kept = [
        r for r in path.read_bytes().splitlines(keepends=True) if b'"second"' not in r
    ]
    if drop_ours:
        kept = [r for r in kept if b'"pending"' not in r]
    other = tmp_path / "foreign-rewrite.jsonl"
    other.write_bytes(b"".join(kept))
    other.replace(path)

    saved = pending.pop().write_jsonl(path, append=True)
    assert [m.content for m in Log.read_jsonl(path)] == [m.content for m in saved]
    # ``pending.pop()`` removes our emitted row, and the foreign row survives.
    assert [m.content for m in saved] == ["a", "b", "foreign"]
    # A plain append after the recovery must also succeed.
    after = saved.append(Message("user", "later")).write_jsonl(path, append=True)
    assert [m.content for m in Log.read_jsonl(path)][-1] == "later"
    assert after.messages == Log.read_jsonl(path).messages


def test_changed_retry_survives_offset_coincidence_after_foreign_drop(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A dropped earlier row can shift a *different* row onto our old offset.

    Rows of equal length are common (same role, same-length content, fixed
    width timestamps). When a following row lands exactly on our emitted row's
    old offset, the row is still present one row earlier and must be relocated
    by content instead of raising EAGAIN forever.
    """
    path = tmp_path / "conversation.jsonl"
    original = _seed(path)
    edited = original.pop()
    original.append(Message("user", "foreign")).write_jsonl(path, append=True)

    def fail_sync(directory: Path) -> None:
        raise OSError("sync failed")

    with monkeypatch.context() as patch:
        patch.setattr(storage, "sync_directory", fail_sync)
        with pytest.raises(OSError, match="sync failed"):
            edited.write_jsonl(path, append=True)
    Log.read_jsonl(path).append(Message("user", "secondx")).write_jsonl(
        path, append=True
    )
    pending = edited.append(Message("user", "pending"))
    append = storage._append_payload_if_size

    def fail_after_write(*args: object, **kwargs: object) -> None:
        append(*args, **kwargs)  # type: ignore[arg-type]
        raise OSError("append failed")

    with monkeypatch.context() as patch:
        patch.setattr(storage, "_append_payload_if_size", fail_after_write)
        with pytest.raises(OSError, match="append failed"):
            pending.write_jsonl(path, append=True)
    assert [m.content for m in Log.read_jsonl(path)] == [
        "a",
        "b",
        "foreign",
        "secondx",
        "pending",
    ]

    a_row, b_row, foreign_row, _second_row, pending_row = path.read_bytes().splitlines(
        keepends=True
    )
    # Same byte length as our row, so it lands exactly on our old offset once
    # the "second" row ahead of it is dropped.
    tail_row = pending_row.replace(b'"pending"', b'"tailxxx"')
    assert len(tail_row) == len(pending_row)
    payload = b"".join([a_row, b_row, foreign_row, pending_row, tail_row])
    other = tmp_path / "foreign-rewrite.jsonl"
    other.write_bytes(payload)
    other.replace(path)

    saved = pending.pop().write_jsonl(path, append=True)
    # Our popped row is gone; the foreign tail row survives.
    assert [m.content for m in saved] == ["a", "b", "foreign", "tailxxx"]
    assert [m.content for m in Log.read_jsonl(path)] == [m.content for m in saved]
    # A plain append after the recovery must also succeed.
    after = saved.append(Message("user", "later")).write_jsonl(path, append=True)
    assert [m.content for m in Log.read_jsonl(path)][-1] == "later"
    assert after.messages == Log.read_jsonl(path).messages


def _emitted_rows_on_disk(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    pending_msgs: list[Message],
    foreign_after_sync: list[str],
) -> tuple[Path, Log, list[bytes]]:
    """Leave ``pending_msgs`` emitted (appended, then the call failed) after a
    failed directory sync, with ``foreign_after_sync`` rows ahead of them."""
    path = tmp_path / "conversation.jsonl"
    original = _seed(path)
    edited = original.pop()
    original.append(Message("user", "foreign")).write_jsonl(path, append=True)

    def fail_sync(directory: Path) -> None:
        raise OSError("sync failed")

    with monkeypatch.context() as patch:
        patch.setattr(storage, "sync_directory", fail_sync)
        with pytest.raises(OSError, match="sync failed"):
            edited.write_jsonl(path, append=True)
    for content in foreign_after_sync:
        Log.read_jsonl(path).append(Message("user", content)).write_jsonl(
            path, append=True
        )
    pending = edited
    for msg in pending_msgs:
        pending = pending.append(msg)
    append = storage._append_payload_if_size

    def fail_after_write(*args: object, **kwargs: object) -> None:
        append(*args, **kwargs)  # type: ignore[arg-type]
        raise OSError("append failed")

    with monkeypatch.context() as patch:
        patch.setattr(storage, "_append_payload_if_size", fail_after_write)
        with pytest.raises(OSError, match="append failed"):
            pending.write_jsonl(path, append=True)
    return path, pending, path.read_bytes().splitlines(keepends=True)


def _rewrite(tmp_path: Path, path: Path, rows: list[bytes]) -> None:
    other = tmp_path / "foreign-rewrite.jsonl"
    other.write_bytes(b"".join(rows))
    other.replace(path)


def _assert_recovers(path: Path, log: Log, keep: tuple[str, ...]) -> None:
    """The failed path must not raise, must keep the foreign rows ``keep``, and
    the next write must succeed too."""
    first = log.write_jsonl(path, append=True)
    assert all(c in [m.content for m in Log.read_jsonl(path)] for c in keep)
    assert [m.content for m in Log.read_jsonl(path)] == [m.content for m in first]
    second = first.append(Message("user", "later")).write_jsonl(path, append=True)
    assert [m.content for m in Log.read_jsonl(path)][-1] == "later"
    assert second.messages == Log.read_jsonl(path).messages


def test_changed_retry_our_row_removed_with_a_row_after_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Our emitted row is the only one dropped and another row follows it, so
    that row starts at exactly our old offset and matches no fingerprint."""
    path, pending, rows = _emitted_rows_on_disk(
        tmp_path, monkeypatch, [Message("user", "pending")], []
    )
    a, b, foreign, ours = rows
    tail = ours.replace(b'"pending"', b'"tailxxx"')
    _rewrite(tmp_path, path, [a, b, foreign, tail])
    _assert_recovers(path, pending.pop(), ("foreign", "tailxxx"))


def test_changed_retry_does_not_claim_foreign_copy_of_our_row(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A byte-identical foreign copy past our slot is not our row."""
    path, pending, rows = _emitted_rows_on_disk(
        tmp_path, monkeypatch, [Message("user", "pending")], []
    )
    a, b, foreign, ours = rows
    replacement = json.dumps(Message("user", "replacement").to_dict()).encode() + b"\n"
    _rewrite(tmp_path, path, [a, b, foreign, replacement, ours])
    _assert_recovers(path, pending.pop(), ("foreign", "replacement", "pending"))


def test_changed_retry_adopts_later_row_when_caller_keeps_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A row inserted ahead shifts our row later; keeping it must not
    duplicate it. The later byte-identical row is adopted as ours because the
    caller still wants it, even though a foreign copy is indistinguishable."""
    path, pending, rows = _emitted_rows_on_disk(
        tmp_path, monkeypatch, [Message("user", "pending")], []
    )
    a, b, foreign, ours = rows
    inserted = json.dumps(Message("user", "inserted").to_dict()).encode() + b"\n"
    _rewrite(tmp_path, path, [a, b, foreign, inserted, ours])
    edited = pending.replace(
        messages=[Message("user", "edited"), pending[1], pending[-1]]
    )
    first = edited.write_jsonl(path, append=True)
    contents = [m.content for m in Log.read_jsonl(path)]
    assert contents.count("pending") == 1
    assert "inserted" in contents
    assert [m.content for m in first] == contents


def test_changed_retry_two_identical_emitted_rows_that_both_shift(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    twin = Message("user", "twin")
    path, pending, rows = _emitted_rows_on_disk(
        tmp_path, monkeypatch, [twin, twin], ["s" * 400]
    )
    a, b, foreign, _long, ours, ours2 = rows
    _rewrite(tmp_path, path, [a, b, foreign, ours, ours2])
    _assert_recovers(path, pending.pop(), ("foreign", "twin"))
