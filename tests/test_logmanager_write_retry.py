"""Regression coverage for retrying failed transcript writes."""

import json
from collections.abc import Callable
from datetime import datetime, timezone
from os import stat_result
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
            payload: str | bytes,
            expected_size: int,
            expected_file_id: tuple[int, int] | None = None,
            *,
            on_write: Callable[[int, int, tuple[int, int]], None] | None = None,
        ) -> tuple[Literal["ok", "mismatch", "raced"], int, tuple[int, int] | None]:
            monkeypatch.setattr(manager_module, "_append_payload_if_size", real_append)
            Log.read_jsonl(output).append(late).write_jsonl(output, append=True)
            return real_append(
                output,
                payload,
                expected_size,
                expected_file_id,
                on_write=on_write,
            )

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


def _failed_undo_rebase(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> tuple[Path, Log]:
    """Publish [p, y] but leave the stale cursor at [p, x]."""
    output = tmp_path / "conversation.jsonl"
    prompt = Message("user", "p")
    stale = Log([prompt, Message("assistant", "x")]).write_jsonl(output, append=True)
    Log([prompt]).write_jsonl(output)
    stale = stale.append(Message("assistant", "y"))
    real_sync = manager_module.sync_directory

    def fail_sync(path: Path) -> None:
        monkeypatch.setattr(manager_module, "sync_directory", real_sync)
        raise OSError("injected directory I/O failure")

    monkeypatch.setattr(manager_module, "sync_directory", fail_sync)
    with pytest.raises(OSError, match="injected directory I/O failure"):
        stale.write_jsonl(output, append=True)
    assert [m.content for m in Log.read_jsonl(output)] == ["p", "y"]
    return output, stale


@pytest.mark.parametrize("partial", [False, True], ids=["all-retained", "some-missing"])
def test_write_jsonl_retry_after_undo_does_not_repeat_published_append(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, partial: bool
) -> None:
    """A replacement can preserve our guarded append before we acknowledge it."""
    output, stale = _failed_undo_rebase(tmp_path, monkeypatch)
    extra = Message("assistant", "z")
    stale = stale.append(extra)
    missing = Message(
        "assistant", "w", timestamp=datetime(2026, 1, 1, tzinfo=timezone.utc)
    )
    if partial:
        stale = stale.append(missing)
    foreign = missing.replace(timestamp=datetime(2026, 1, 2, tzinfo=timezone.utc))
    real_append = manager_module._append_payload_if_size
    replaced: list[Message] = []

    def replace_after_append(
        path: Path,
        payload: str | bytes,
        expected_size: int,
        expected_file_id: tuple[int, int] | None = None,
        *,
        on_write: Callable[[int, int, tuple[int, int]], None] | None = None,
    ) -> tuple[Literal["ok", "mismatch", "raced"], int, tuple[int, int] | None]:
        monkeypatch.setattr(manager_module, "_append_payload_if_size", real_append)
        result = real_append(
            path,
            payload,
            expected_size,
            expected_file_id,
            on_write=on_write,
        )
        assert result[0] == "ok"
        disk = Log.read_jsonl(path)
        assert [m.content for m in disk] == (
            ["p", "y", "z", "w"] if partial else ["p", "y", "z"]
        )
        if partial:
            disk = disk.pop()
        disk = disk.append(foreign)
        disk.write_jsonl(path)
        replaced.extend(disk.messages)
        return result

    monkeypatch.setattr(manager_module, "_append_payload_if_size", replace_after_append)
    with pytest.raises(BlockingIOError, match="transcript changed during undo retry"):
        stale.write_jsonl(output, append=True)
    assert [m.content for m in replaced] == ["p", "y", "z", "w"]
    prefix = output.read_bytes()

    recovered = stale.write_jsonl(output, append=True)
    expected = [*replaced, missing] if partial else replaced
    assert [m.to_dict() for m in recovered] == [m.to_dict() for m in expected]
    assert [m.to_dict() for m in Log.read_jsonl(output)] == [
        m.to_dict() for m in expected
    ]
    assert output.read_bytes().startswith(prefix)


def test_write_jsonl_retry_does_not_ack_append_that_missed_its_guard(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An identical foreign row is not ours if the helper wrote nothing."""
    output, stale = _failed_undo_rebase(tmp_path, monkeypatch)
    extra = Message("assistant", "z")
    stale = stale.append(extra)
    real_append = manager_module._append_payload_if_size

    def foreign_at_guard(
        path: Path,
        payload: str | bytes,
        expected_size: int,
        expected_file_id: tuple[int, int] | None = None,
        *,
        on_write: Callable[[int, int, tuple[int, int]], None] | None = None,
    ) -> tuple[Literal["ok", "mismatch", "raced"], int, tuple[int, int] | None]:
        monkeypatch.setattr(manager_module, "_append_payload_if_size", real_append)
        Log.read_jsonl(path).append(extra).write_jsonl(path, append=True)
        result = real_append(
            path,
            payload,
            expected_size,
            expected_file_id,
            on_write=on_write,
        )
        assert result[0] == "mismatch"
        return result

    monkeypatch.setattr(manager_module, "_append_payload_if_size", foreign_at_guard)
    with pytest.raises(BlockingIOError, match="transcript changed during undo retry"):
        stale.write_jsonl(output, append=True)
    assert [m.content for m in Log.read_jsonl(output)] == ["p", "y", "z"]

    recovered = stale.write_jsonl(output, append=True)
    assert [m.content for m in recovered] == ["p", "y", "z", "z"]
    assert [m.to_dict() for m in recovered] == [
        m.to_dict() for m in Log.read_jsonl(output)
    ]


def test_write_jsonl_retry_keeps_append_between_size_check_and_write(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Use the on-disk order when the guard observes another append after writing."""
    output, stale = _failed_undo_rebase(tmp_path, monkeypatch)
    extra = Message("assistant", "z")
    stale = stale.append(extra)
    foreign = Message("user", "w")
    real_append = manager_module._append_payload_if_size
    real_fstat = manager_module.os.fstat
    published = False

    def raced_append(
        path: Path,
        payload: str | bytes,
        expected_size: int,
        expected_file_id: tuple[int, int] | None = None,
        *,
        on_write: Callable[[int, int, tuple[int, int]], None] | None = None,
    ) -> tuple[Literal["ok", "mismatch", "raced"], int, tuple[int, int] | None]:
        def stat_then_publish(fd: int) -> stat_result:
            nonlocal published
            before = real_fstat(fd)
            if not published:
                published = True
                Log.read_jsonl(path).append(foreign).write_jsonl(path, append=True)
            return before

        with monkeypatch.context() as patch:
            patch.setattr(manager_module.os, "fstat", stat_then_publish)
            result = real_append(
                path,
                payload,
                expected_size,
                expected_file_id,
                on_write=on_write,
            )
        assert result[0] == "raced"
        return result

    monkeypatch.setattr(manager_module, "_append_payload_if_size", raced_append)
    recovered = stale.write_jsonl(output, append=True)
    assert published
    assert [m.content for m in recovered] == ["p", "y", "w", "z"]
    assert [m.to_dict() for m in recovered] == [
        m.to_dict() for m in Log.read_jsonl(output)
    ]


def test_write_jsonl_retry_does_not_overwrite_unfinished_foreign_row(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    output, stale = _failed_undo_rebase(tmp_path, monkeypatch)
    with output.open("ab") as file:
        file.write(b'{"role":"user","content":"still writing')
    saved = output.read_bytes()

    with pytest.raises(BlockingIOError, match="incomplete undo retry transcript"):
        stale.write_jsonl(output, append=True)
    assert output.read_bytes() == saved


@pytest.mark.parametrize(
    "case",
    [
        "none",
        "partial",
        "complete",
        "torn-row",
        "torn-second",
        "foreign-before-write",
        "foreign-before-complete",
    ],
)
def test_write_jsonl_retry_after_undo_reconciles_failed_append(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, case: str
) -> None:
    """Inject at the real write boundary, then retry through Log.write_jsonl."""
    output, stale = _failed_undo_rebase(tmp_path, monkeypatch)
    pending = Message("assistant", "z")
    # An identical row is already present, but belongs to another writer.
    Log.read_jsonl(output).append(pending).write_jsonl(output, append=True)
    stale = stale.append(pending).append(Message("assistant", "ω"))
    real_write = manager_module.os.write
    real_fstat = manager_module.os.fstat
    written_fd = None

    def write(fd: int, payload: bytes) -> int:
        nonlocal written_fd
        written_fd = fd
        first, second = payload.splitlines(keepends=True)
        if case.startswith("foreign-before-"):
            with output.open("ab", buffering=0) as other:
                real_write(other.fileno(), second)
        part = {
            "none": b"",
            "partial": first,
            "complete": payload,
            "torn-row": first[:20],
            "torn-second": first + second[:-1],
            "foreign-before-write": first,
            "foreign-before-complete": payload,
        }[case]
        return real_write(fd, part)

    def fstat(fd: int) -> stat_result:
        if case in {"complete", "foreign-before-complete"} and fd == written_fd:
            raise OSError("injected post-write failure")
        return real_fstat(fd)

    with monkeypatch.context() as patch:
        patch.setattr(manager_module.os, "write", write)
        patch.setattr(manager_module.os, "fstat", fstat)
        with pytest.raises(OSError, match="short transcript append|post-write failure"):
            stale.write_jsonl(output, append=True)
    expected = ["p", "y", "z", "z", "ω"]
    if case.startswith("foreign-before-"):
        expected = ["p", "y", "z", "ω", "z", "ω"]
    prefix = output.read_bytes()
    recovered = stale.write_jsonl(output, append=True)
    assert [m.content for m in recovered] == expected
    assert [m.content for m in Log.read_jsonl(output)] == expected
    assert output.read_bytes().startswith(prefix)
    assert recovered.persisted_size == output.stat().st_size


def test_write_jsonl_retry_does_not_complete_foreign_fragment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    output, stale = _failed_undo_rebase(tmp_path, monkeypatch)
    pending = Message("assistant", "z")
    stale = stale.append(pending)
    # Even the same bytes as our pending row are not proof of ownership.
    row = manager_module._encoded_append(json.dumps(pending.to_dict()) + "\n")
    original = output.read_bytes()
    with output.open("ab", buffering=0) as foreign:
        foreign.write(row[:20])
        with pytest.raises(BlockingIOError, match="incomplete undo retry transcript"):
            stale.write_jsonl(output, append=True)
        assert output.read_bytes() == original + row[:20]
        foreign.write(row[20:])
    assert [m.content for m in stale.write_jsonl(output, append=True)] == [
        "p",
        "y",
        "z",
        "z",
    ]
