"""Regression coverage for retrying failed transcript writes."""

from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

import pytest

from gptme.logmanager import Log
from gptme.logmanager import manager as manager_module
from gptme.message import Message


@pytest.mark.parametrize(
    ("undo_all", "unsaved_count", "failure_count", "reused_inode"),
    [
        pytest.param(False, 1, 1, False, id="equal-length"),
        pytest.param(False, 1, 1, True, id="equal-length-reused-inode"),
        pytest.param(False, 2, 1, False, id="longer-than-persisted"),
        pytest.param(True, 1, 1, False, id="undo-all"),
        pytest.param(False, 1, 2, False, id="repeated-sync-failure"),
    ],
)
def test_write_jsonl_retry_after_undo_does_not_resurrect_message(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    undo_all: bool,
    unsaved_count: int,
    failure_count: int,
    reused_inode: bool,
) -> None:
    """Retry the failed directory sync without replacing the recovered log."""
    jsonl_file = tmp_path / "conversation.jsonl"
    prompt = Message("user", "p")
    undone = Message(
        "assistant", "x", timestamp=datetime(2026, 1, 1, tzinfo=timezone.utc)
    )
    unsaved = [
        Message(
            "assistant",
            chr(ord("y") + index),
            timestamp=datetime(2026, 1, 2, tzinfo=timezone.utc),
        )
        for index in range(unsaved_count)
    ]
    stale = Log([prompt, undone]).write_jsonl(jsonl_file, append=True)

    prefix = [] if undo_all else [prompt]
    Log(prefix).write_jsonl(jsonl_file)
    for message in unsaved:
        stale = stale.append(message)

    real_sync = manager_module.sync_directory
    sync_paths: list[Path] = []

    def sync_directory(path: Path) -> None:
        sync_paths.append(path)
        if len(sync_paths) <= failure_count:
            raise OSError("injected directory I/O failure")
        real_sync(path)

    monkeypatch.setattr(manager_module, "sync_directory", sync_directory)
    with pytest.raises(OSError, match="injected directory I/O failure"):
        stale.write_jsonl(jsonl_file, append=True)

    expected = [m.content for m in [*prefix, *unsaved]]
    assert [m.content for m in Log.read_jsonl(jsonl_file)] == expected
    if not undo_all and unsaved_count == 1:
        assert jsonl_file.stat().st_size == stale.persisted_size
    if reused_inode:
        # Model the filesystem reusing the stale inode, regardless of the
        # allocator's choice during this test run. The old cursor still holds
        # the pre-undo messages and the same byte size.
        info = jsonl_file.stat()
        stale = stale.replace(persisted_file_id=(info.st_dev, info.st_ino))

    saved = jsonl_file.read_bytes()
    real_replace = manager_module.os.replace
    replacements: list[Path] = []

    def record_replace(source: Path, target: Path) -> None:
        real_replace(source, target)
        if target == jsonl_file:
            replacements.append(target)

    monkeypatch.setattr(manager_module.os, "replace", record_replace)
    for _ in range(failure_count - 1):
        with pytest.raises(OSError, match="injected directory I/O failure"):
            stale.write_jsonl(jsonl_file, append=True)
        assert jsonl_file.read_bytes() == saved
    recovered = stale.write_jsonl(jsonl_file, append=True)
    assert replacements == []
    assert jsonl_file.read_bytes() == saved

    assert [m.content for m in Log.read_jsonl(jsonl_file)] == expected
    assert [m.content for m in recovered.messages] == expected
    assert sync_paths == [jsonl_file.parent] * (failure_count + 1)


def test_write_jsonl_retry_after_undo_appends_only_missing_suffix(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A retry can carry more messages than the write that failed to sync."""
    jsonl_file = tmp_path / "conversation.jsonl"
    prompt = Message("user", "prompt")
    removed = Message("assistant", "removed message")
    stale = Log([prompt, removed]).write_jsonl(jsonl_file, append=True)
    Log([prompt]).write_jsonl(jsonl_file)
    stale = stale.append(Message("assistant", "first unsaved message"))
    real_sync = manager_module.sync_directory
    sync_count = 0

    def fail_sync_once(path: Path) -> None:
        nonlocal sync_count
        sync_count += 1
        if sync_count == 1:
            raise OSError("injected directory I/O failure")
        real_sync(path)

    monkeypatch.setattr(manager_module, "sync_directory", fail_sync_once)
    with pytest.raises(OSError, match="injected directory I/O failure"):
        stale.write_jsonl(jsonl_file, append=True)

    stale = stale.append(Message("user", "new since failed write"))
    recovered = stale.write_jsonl(jsonl_file, append=True)
    expected = ["prompt", "first unsaved message", "new since failed write"]
    assert [m.content for m in Log.read_jsonl(jsonl_file)] == expected
    assert [m.content for m in recovered.messages] == expected
    assert sync_count == 2


@pytest.mark.parametrize(
    ("new_pending", "foreign_text", "guard_race"),
    [
        pytest.param(False, "z", False, id="ack"),
        pytest.param(True, "y", False, id="append-missing"),
        pytest.param(True, "z", True, id="guard-race"),
    ],
)
def test_write_jsonl_retry_after_undo_keeps_foreign_append(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    new_pending: bool,
    foreign_text: str,
    guard_race: bool,
) -> None:
    """Another writer can append to the file left by the failed directory sync."""
    jsonl_file = tmp_path / "conversation.jsonl"
    prompt = Message("user", "p")
    removed = Message("assistant", "x")
    own = Message("assistant", "y", timestamp=datetime(2026, 1, 1, tzinfo=timezone.utc))
    # The foreign row can have the same role and content as our row, but
    # is a distinct event. Value equality alone would conflate them.
    foreign = own.replace(
        content=foreign_text, timestamp=datetime(2026, 1, 2, tzinfo=timezone.utc)
    )
    stale = Log([prompt, removed]).write_jsonl(jsonl_file, append=True).append(own)
    Log([prompt]).write_jsonl(jsonl_file)
    real_sync = manager_module.sync_directory
    sync_count = 0

    def fail_sync_once(path: Path) -> None:
        nonlocal sync_count
        sync_count += 1
        if sync_count == 1:
            raise OSError("injected directory I/O failure")
        real_sync(path)

    monkeypatch.setattr(manager_module, "sync_directory", fail_sync_once)
    with pytest.raises(OSError, match="injected directory I/O failure"):
        stale.write_jsonl(jsonl_file, append=True)
    Log.read_jsonl(jsonl_file).append(foreign).write_jsonl(jsonl_file, append=True)
    expected = [prompt, own, foreign]
    prefix = jsonl_file.read_bytes()

    if new_pending:
        pending = Message("user", "new since failed write")
        stale = stale.append(pending)
        expected.append(pending)
    if guard_race:
        late = Message("user", "append at guard")
        real_append = manager_module._append_payload_if_size

        def append_at_guard(
            output: Path,
            payload: str,
            expected_size: int,
            expected_file_id: tuple[int, int] | None = None,
        ) -> tuple[Literal["ok", "mismatch", "raced"], int, tuple[int, int] | None]:
            monkeypatch.setattr(manager_module, "_append_payload_if_size", real_append)
            Log.read_jsonl(output).append(late).write_jsonl(output, append=True)
            return real_append(output, payload, expected_size, expected_file_id)

        monkeypatch.setattr(manager_module, "_append_payload_if_size", append_at_guard)
        with pytest.raises(
            BlockingIOError, match="transcript changed during undo retry"
        ):
            stale.write_jsonl(jsonl_file, append=True)
        expected.insert(3, late)
        assert [m.content for m in Log.read_jsonl(jsonl_file)] == [
            "p",
            "y",
            "z",
            late.content,
        ]
    recovered = stale.write_jsonl(jsonl_file, append=True)
    assert [m.to_dict() for m in recovered.messages] == [m.to_dict() for m in expected]
    assert jsonl_file.read_bytes().startswith(prefix)
    assert recovered.persisted_size == jsonl_file.stat().st_size
    assert sync_count == (3 if guard_race else 2)


def test_write_jsonl_retry_does_not_adopt_divergent_rewrite(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A rewrite with our old pending row is not evidence of a saved prefix."""
    jsonl_file = tmp_path / "conversation.jsonl"
    prompt = Message("user", "p")
    removed = Message("assistant", "x")
    own = Message("assistant", "y")
    stale = Log([prompt, removed]).write_jsonl(jsonl_file, append=True).append(own)
    Log([prompt]).write_jsonl(jsonl_file)
    real_sync = manager_module.sync_directory
    sync_count = 0

    def fail_sync_once(path: Path) -> None:
        nonlocal sync_count
        sync_count += 1
        if sync_count == 1:
            raise OSError("injected directory I/O failure")
        real_sync(path)

    monkeypatch.setattr(manager_module, "sync_directory", fail_sync_once)
    with pytest.raises(OSError, match="injected directory I/O failure"):
        stale.write_jsonl(jsonl_file, append=True)
    Log([Message("user", "different prompt"), own, Message("user", "z")]).write_jsonl(
        jsonl_file
    )

    recovered = stale.write_jsonl(jsonl_file, append=True)
    assert [m.content for m in recovered.messages] == ["p", "x", "y"]
    assert [m.content for m in Log.read_jsonl(jsonl_file)] == ["p", "x", "y"]
