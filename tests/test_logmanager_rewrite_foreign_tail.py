"""A local rewrite must keep another writer's tail (gptme/gptme#6355)."""

import errno
import json
from pathlib import Path

import pytest

from gptme.logmanager import Log, LogManager
from gptme.logmanager import manager as manager_module
from gptme.message import Message


def _contents(path: Path) -> list[str]:
    return [json.loads(line)["content"] for line in path.read_text().splitlines()]


def _edit(rows: list[Message], shape: str) -> tuple[list[Message], list[str]]:
    rows = list(rows)
    if shape == "delete-middle":
        del rows[1]
    elif shape == "delete-last":
        del rows[-1]
    else:
        rows[1] = rows[1].replace(content="x-edited")
    return rows, [m.content for m in rows]


SHAPES = ["delete-middle", "delete-last", "replace"]


@pytest.mark.parametrize("shape", SHAPES)
def test_edit_keeps_concurrent_tail(tmp_path: Path, shape: str) -> None:
    logdir = tmp_path / "conv"
    LogManager(
        [Message("user", "a"), Message("assistant", "x"), Message("user", "b")],
        logdir=logdir,
        lock=False,
    ).write()
    editor = LogManager.load(logdir, lock=False)
    writer = LogManager.load(logdir, lock=False)
    writer.append(Message("assistant", "c"))

    rows, expected = _edit(list(editor.log), shape)
    editor.edit(rows)

    path = logdir / "conversation.jsonl"
    assert _contents(path) == [*expected, "c"]
    assert [m.content for m in editor.log] == [*expected, "c"]
    editor.append(Message("user", "d"))
    assert _contents(path) == [*expected, "c", "d"]


def _stale_edit(path: Path, shape: str) -> tuple[Log, list[str]]:
    """A loaded log edited locally while another writer appended ``c``."""
    Log(
        [Message("user", "a"), Message("assistant", "x"), Message("user", "b")]
    ).write_jsonl(path)
    stale = Log.read_jsonl(path)
    Log.read_jsonl(path).append(Message("assistant", "c")).write_jsonl(
        path, append=True
    )
    rows, expected = _edit(list(stale), shape)
    return stale.replace(messages=rows), expected


@pytest.mark.parametrize("shape", SHAPES)
def test_rewrite_keeps_append_between_tail_read_and_replace(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, shape: str
) -> None:
    path = tmp_path / "conversation.jsonl"
    stale, expected = _stale_edit(path, shape)

    real_read = Log.read_jsonl
    armed = True

    def read_then_append(cls, source, limit=None):
        nonlocal armed
        log = real_read(source, limit)
        if armed and Path(source).resolve() == path.resolve():
            # Lands after the tail read, before the temp file replaces it.
            armed = False
            real_read(source).append(Message("user", "injected")).write_jsonl(
                source, append=True
            )
        return log

    monkeypatch.setattr(Log, "read_jsonl", classmethod(read_then_append))
    saved = stale.write_jsonl(path, append=True)
    monkeypatch.undo()

    assert not armed
    assert _contents(path) == [*expected, "c", "injected"]
    assert [m.content for m in saved] == _contents(path)
    saved.append(Message("assistant", "d")).write_jsonl(path, append=True)
    assert _contents(path) == [*expected, "c", "injected", "d"]


def test_rewrite_gives_up_when_snapshot_keeps_changing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "conversation.jsonl"
    stale, _ = _stale_edit(path, "delete-middle")
    real_read = Log.read_jsonl
    injected = 0

    def read_then_append(cls, source, limit=None):
        nonlocal injected
        log = real_read(source, limit)
        if Path(source).resolve() == path.resolve():
            injected += 1
            real_read(source).append(Message("user", f"i{injected}")).write_jsonl(
                source, append=True
            )
        return log

    monkeypatch.setattr(Log, "read_jsonl", classmethod(read_then_append))
    with pytest.raises(BlockingIOError) as exc:
        stale.write_jsonl(path, append=True)
    monkeypatch.undo()

    assert exc.value.errno == errno.EAGAIN
    # Nothing was replaced: every foreign row is still on disk.
    assert _contents(path) == ["a", "x", "b", "c"] + [
        f"i{n}" for n in range(1, injected + 1)
    ]
    assert not list(tmp_path.glob("tmp*"))


@pytest.mark.parametrize("shape", SHAPES)
@pytest.mark.parametrize("failures", [1, 2])
def test_failed_directory_sync_advances_cursor_past_merged_tail(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, shape: str, failures: int
) -> None:
    path = tmp_path / "conversation.jsonl"
    stale, expected = _stale_edit(path, shape)
    real_sync = manager_module.sync_directory
    calls = 0

    def failing_sync(directory: Path) -> None:
        nonlocal calls
        calls += 1
        if calls <= failures:
            raise OSError(errno.EIO, "injected directory fsync failure")
        real_sync(directory)

    monkeypatch.setattr(manager_module, "sync_directory", failing_sync)
    with pytest.raises(OSError, match="injected"):
        stale.write_jsonl(path, append=True)
    # The replacement is visible even though its namespace barrier failed.
    assert _contents(path) == [*expected, "c"]

    pending = stale.append(Message("assistant", "d"))
    for _ in range(failures - 1):
        # A repeated barrier failure keeps the retry marker.
        with pytest.raises(OSError, match="injected"):
            pending.write_jsonl(path, append=True)
    saved = pending.write_jsonl(path, append=True)

    assert calls == failures + 1  # The failed barrier was retried.
    assert _contents(path) == [*expected, "c", "d"]
    assert [m.content for m in saved] == _contents(path)
    saved.append(Message("user", "e")).write_jsonl(path, append=True)
    assert _contents(path) == [*expected, "c", "d", "e"]


def test_failed_directory_sync_marker_ignored_after_local_edit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Changing what was written keeps rewrite semantics instead of rebasing."""
    path = tmp_path / "conversation.jsonl"
    stale, _ = _stale_edit(path, "delete-middle")

    def failing_sync(directory: Path) -> None:
        raise OSError(errno.EIO, "injected directory fsync failure")

    monkeypatch.setattr(manager_module, "sync_directory", failing_sync)
    with pytest.raises(OSError, match="injected"):
        stale.write_jsonl(path, append=True)
    monkeypatch.undo()

    # Drop the first row too: not an extension of what the failed call wrote.
    edited = stale.replace(messages=stale.messages[1:])
    assert edited._retry.replaced is not None
    edited.write_jsonl(path, append=True)
    # The local edit wins; the marker did not resurrect the dropped row.
    assert _contents(path)[0] == "b"
    assert "a" not in _contents(path)
