"""An append between the tail read and the file replace must stay on disk."""

import errno
import json
import os
from pathlib import Path
from unittest.mock import patch

import pytest

from gptme.logmanager import Log
from gptme.logmanager import manager as manager_module
from gptme.message import Message


def test_write_jsonl_keeps_append_between_read_and_replace(tmp_path: Path):
    """An append landing after the tail is read must still be on disk.

    ``_concurrent_tail`` reads the transcript, then a rewrite used to
    ``os.replace`` a copy that omitted anything written in that gap. When the
    persisted prefix is unchanged the unsaved messages are appended instead.
    The returned log has to name the same messages as the file. A cursor that
    skips the foreign line while its size covers those bytes makes the next
    append diverge and a later rewrite drop the line.
    """
    jsonl_file = tmp_path / "conversation.jsonl"
    stale = Log([Message("user", "prompt")]).write_jsonl(jsonl_file, append=True)
    Log.read_jsonl(jsonl_file).append(Message("user", "resume")).write_jsonl(
        jsonl_file, append=True
    )
    stale = stale.append(Message("assistant", "reply"))

    real_read = Log.read_jsonl
    armed = True

    def read_then_inject(path, limit=None):
        nonlocal armed
        log = real_read(path, limit)
        if armed and Path(path).resolve() == jsonl_file.resolve():
            armed = False
            real_read(path).append(Message("user", "injected")).write_jsonl(
                path, append=True
            )
        return log

    with patch.object(Log, "read_jsonl", side_effect=read_then_inject):
        saved = stale.write_jsonl(jsonl_file, append=True)

    disk = real_read(jsonl_file)
    assert [m.content for m in disk] == [
        "prompt",
        "resume",
        "injected",
        "reply",
    ]
    assert [m.content for m in saved] == [m.content for m in disk]
    assert saved.persisted_size == jsonl_file.stat().st_size

    saved = saved.append(Message("assistant", "after")).write_jsonl(
        jsonl_file, append=True
    )
    disk = real_read(jsonl_file)
    assert [m.content for m in disk] == [
        "prompt",
        "resume",
        "injected",
        "reply",
        "after",
    ]
    assert [m.content for m in saved] == [m.content for m in disk]

    real_read(jsonl_file).append(Message("user", "later")).write_jsonl(
        jsonl_file, append=True
    )
    saved = saved.append(Message("assistant", "own")).write_jsonl(
        jsonl_file, append=True
    )
    disk = real_read(jsonl_file)
    assert [m.content for m in disk] == [
        "prompt",
        "resume",
        "injected",
        "reply",
        "after",
        "later",
        "own",
    ]
    assert [m.content for m in saved] == [m.content for m in disk]
    assert saved.persisted_size == jsonl_file.stat().st_size


def test_write_jsonl_same_size_replace_after_tail_append_is_not_adopted(tmp_path: Path):
    """A same-size ``os.replace`` after a tail append must not be our cursor.

    The post-write check compared lengths only. A rewrite that landed a
    different inode of the same size was acknowledged as the append: the
    returned log kept the in-memory messages and the replacement's file id,
    and the lines written to the orphaned inode were gone.
    """
    jsonl_file = tmp_path / "conversation.jsonl"
    stale = Log([Message("user", "prompt")]).write_jsonl(jsonl_file, append=True)
    Log.read_jsonl(jsonl_file).append(Message("user", "resume")).write_jsonl(
        jsonl_file, append=True
    )
    stale = stale.append(Message("assistant", "reply"))

    real_append = manager_module._append_payload_if_size
    raced = False

    def append_then_replace(output, payload, expected_size, expected_file_id=None):
        nonlocal raced
        result = real_append(output, payload, expected_size, expected_file_id)
        if (
            not raced
            and result[0] == "ok"
            and Path(output).resolve() == jsonl_file.resolve()
        ):
            raced = True
            data = jsonl_file.read_bytes()
            old, new = b'"reply"', b'"other"'
            assert data.count(old) == 1
            swapped = data.replace(old, new, 1)
            assert len(swapped) == len(data)
            temporary = jsonl_file.with_name("conversation.jsonl.swap")
            temporary.write_bytes(swapped)
            os.replace(temporary, jsonl_file)
        return result

    with patch.object(
        manager_module, "_append_payload_if_size", side_effect=append_then_replace
    ):
        saved = stale.write_jsonl(jsonl_file, append=True)

    assert raced
    disk = Log.read_jsonl(jsonl_file)
    assert [m.content for m in disk] == ["prompt", "resume", "other", "reply"]
    assert [m.content for m in saved] == [m.content for m in disk]
    info = jsonl_file.stat()
    assert saved.persisted_file_id == (info.st_dev, info.st_ino)
    assert saved.persisted_size == info.st_size

    saved = saved.append(Message("assistant", "after")).write_jsonl(
        jsonl_file, append=True
    )
    disk = Log.read_jsonl(jsonl_file)
    assert [m.content for m in disk] == [
        "prompt",
        "resume",
        "other",
        "reply",
        "after",
    ]
    assert [m.content for m in saved] == [m.content for m in disk]
    assert saved.persisted_size == jsonl_file.stat().st_size


def _stale_with_tail(jsonl_file: Path) -> Log:
    """A log whose cursor is behind a foreign ``resume`` line, with ``reply`` unsaved."""
    stale = Log([Message("user", "prompt")]).write_jsonl(jsonl_file, append=True)
    Log.read_jsonl(jsonl_file).append(Message("user", "resume")).write_jsonl(
        jsonl_file, append=True
    )
    return stale.append(Message("assistant", "reply"))


def _foreign_line(path: Path, content: str) -> None:
    with open(path, "ab") as file:
        file.write((json.dumps(Message("user", content).to_dict()) + "\n").encode())


def _contents(log: Log) -> list[str]:
    return [m.content for m in log]


def test_same_size_replace_before_open_is_not_adopted(tmp_path: Path):
    """A same-size ``os.replace`` between the tail read and ``open('a')`` mismatches.

    The size check alone cannot tell the replacement from the file whose tail we
    read; the inode of the opened fd has to match the one the tail came from.
    """
    jsonl_file = tmp_path / "conversation.jsonl"
    stale = _stale_with_tail(jsonl_file)

    real_check = manager_module._jsonl_ends_with_newline
    swapped = False

    def swap_then_check(output):
        nonlocal swapped
        if not swapped and Path(output).resolve() == jsonl_file.resolve():
            swapped = True
            data = jsonl_file.read_bytes()
            assert data.count(b'"resume"') == 1
            temporary = jsonl_file.with_name("conversation.jsonl.swap")
            temporary.write_bytes(data.replace(b'"resume"', b'"RESUME"', 1))
            os.replace(temporary, jsonl_file)
        return real_check(output)

    with patch.object(
        manager_module, "_jsonl_ends_with_newline", side_effect=swap_then_check
    ):
        saved = stale.write_jsonl(jsonl_file, append=True)

    assert swapped
    disk = Log.read_jsonl(jsonl_file)
    assert _contents(disk) == ["prompt", "RESUME", "reply"]
    assert _contents(saved) == _contents(disk)
    info = jsonl_file.stat()
    assert saved.persisted_file_id == (info.st_dev, info.st_ino)
    assert saved.persisted_size == info.st_size


def test_two_consecutive_inode_mismatches_keep_the_live_replacement(
    tmp_path: Path,
) -> None:
    """Retry exhaustion must not rewrite from the previous rejected snapshot.

    Two same-size replacements before ``open('a')`` both mismatch. The second
    failure used to fall through with ``messages`` from the first replacement,
    so the temp-file rewrite reverted the live foreign edit.
    """
    jsonl_file = tmp_path / "conversation.jsonl"
    stale = _stale_with_tail(jsonl_file)
    real_append = manager_module._append_payload_if_size
    swaps = [(b'"resume"', b'"RESUME"'), (b'"RESUME"', b'"Resume"')]

    def swap_then_append(output, payload, expected_size, expected_file_id=None):
        if Path(output).resolve() == jsonl_file.resolve() and swaps:
            old, new = swaps.pop(0)
            data = jsonl_file.read_bytes()
            assert data.count(old) == 1
            swapped = data.replace(old, new, 1)
            assert len(swapped) == len(data)
            temporary = jsonl_file.with_name("conversation.jsonl.swap")
            temporary.write_bytes(swapped)
            os.replace(temporary, jsonl_file)
        return real_append(output, payload, expected_size, expected_file_id)

    with patch.object(
        manager_module, "_append_payload_if_size", side_effect=swap_then_append
    ):
        saved = stale.write_jsonl(jsonl_file, append=True)

    assert swaps == []
    disk = Log.read_jsonl(jsonl_file)
    assert _contents(disk) == ["prompt", "Resume", "reply"]
    assert [m.to_dict() for m in saved] == [m.to_dict() for m in disk]
    info = jsonl_file.stat()
    assert saved.persisted_file_id == (info.st_dev, info.st_ino)
    assert saved.persisted_size == info.st_size

    saved = saved.pop().write_jsonl(jsonl_file, append=True)
    disk = Log.read_jsonl(jsonl_file)
    assert _contents(disk) == ["prompt", "Resume"]
    assert [m.to_dict() for m in saved] == [m.to_dict() for m in disk]


def test_replacement_that_already_holds_our_append_is_not_duplicated(tmp_path: Path):
    """The inode-mismatch retry resumes from the tail snapshot, not the old cursor.

    A writer read the file after our append landed on the old inode, then
    replaced it with ``prompt, resume, reply, B1``. Retrying from the stale
    cursor sees ``reply`` as foreign and appends our own copy again.
    """
    jsonl_file = tmp_path / "conversation.jsonl"
    stale = _stale_with_tail(jsonl_file)

    real_append = manager_module._append_payload_if_size
    replaced = False

    def append_then_replace(output, payload, expected_size, expected_file_id=None):
        nonlocal replaced
        result = real_append(output, payload, expected_size, expected_file_id)
        if not replaced and result[0] == "ok":
            replaced = True
            _foreign_line(jsonl_file, "B1")
            temporary = jsonl_file.with_name("conversation.jsonl.swap")
            temporary.write_bytes(jsonl_file.read_bytes())
            os.replace(temporary, jsonl_file)
        return result

    with patch.object(
        manager_module, "_append_payload_if_size", side_effect=append_then_replace
    ):
        saved = stale.write_jsonl(jsonl_file, append=True)

    assert replaced
    disk = Log.read_jsonl(jsonl_file)
    assert _contents(disk) == ["prompt", "resume", "reply", "B1"]
    assert _contents(saved) == _contents(disk)
    assert saved.persisted_size == jsonl_file.stat().st_size


def test_replacement_without_our_append_gets_it_appended_once(tmp_path: Path):
    """The same retry still writes our suffix when the replacement lacks it."""
    jsonl_file = tmp_path / "conversation.jsonl"
    stale = _stale_with_tail(jsonl_file)

    real_append = manager_module._append_payload_if_size
    replaced = False

    def append_then_replace(output, payload, expected_size, expected_file_id=None):
        nonlocal replaced
        result = real_append(output, payload, expected_size, expected_file_id)
        if not replaced and result[0] == "ok":
            replaced = True
            temporary = jsonl_file.with_name("conversation.jsonl.swap")
            lines = [
                json.dumps(Message("user", c).to_dict()) + "\n"
                for c in ("prompt", "resume", "B1")
            ]
            temporary.write_text("".join(lines))
            os.replace(temporary, jsonl_file)
        return result

    with patch.object(
        manager_module, "_append_payload_if_size", side_effect=append_then_replace
    ):
        saved = stale.write_jsonl(jsonl_file, append=True)

    assert replaced
    disk = Log.read_jsonl(jsonl_file)
    assert _contents(disk) == ["prompt", "resume", "B1", "reply"]
    assert _contents(saved) == _contents(disk)


def test_same_size_replacement_with_edited_tail_is_reloaded(tmp_path: Path) -> None:
    """The retry must not acknowledge the old tail over an edited replacement."""
    jsonl_file = tmp_path / "conversation.jsonl"
    stale = _stale_with_tail(jsonl_file)
    before_append = jsonl_file.read_bytes()
    real_append = manager_module._append_payload_if_size
    replaced = False

    def append_then_replace(output, payload, expected_size, expected_file_id=None):
        nonlocal replaced
        result = real_append(output, payload, expected_size, expected_file_id)
        if not replaced and result[0] == "ok":
            replaced = True
            temporary = jsonl_file.with_name("conversation.jsonl.swap")
            edited = before_append.replace(b'"resume"', b'"RESUME"', 1)
            assert len(edited) == expected_size
            assert edited != before_append
            temporary.write_bytes(edited)
            os.replace(temporary, jsonl_file)
        return result

    with patch.object(
        manager_module, "_append_payload_if_size", side_effect=append_then_replace
    ):
        saved = stale.write_jsonl(jsonl_file, append=True)

    assert replaced
    disk = Log.read_jsonl(jsonl_file)
    assert _contents(disk) == ["prompt", "RESUME", "reply"]
    assert [m.to_dict() for m in saved] == [m.to_dict() for m in disk]
    info = jsonl_file.stat()
    assert saved.persisted_file_id == (info.st_dev, info.st_ino)
    assert saved.persisted_size == info.st_size

    # A later undo rewrite must not restore the stale lowercase foreign tail.
    saved = saved.pop().write_jsonl(jsonl_file, append=True)
    disk = Log.read_jsonl(jsonl_file)
    assert _contents(disk) == ["prompt", "RESUME"]
    assert [m.to_dict() for m in saved] == [m.to_dict() for m in disk]


def test_compacted_replacement_keeps_foreign_messages(tmp_path: Path) -> None:
    """Equivalent JSON can shrink below the old cursor's byte size."""
    jsonl_file = tmp_path / "conversation.jsonl"
    stale = _stale_with_tail(jsonl_file)
    original = jsonl_file.read_bytes()
    jsonl_file.write_bytes(original.rstrip(b"\r\n") + b" " * 10000 + b"\n")
    real_append = manager_module._append_payload_if_size
    replaced = False

    def append_then_replace(output, payload, expected_size, expected_file_id=None):
        nonlocal replaced
        result = real_append(output, payload, expected_size, expected_file_id)
        if not replaced and result[0] == "ok":
            replaced = True
            rows = [json.loads(line) for line in jsonl_file.read_text().splitlines()]
            rows.append(Message("user", "B1").to_dict())
            temporary = jsonl_file.with_name("conversation.jsonl.swap")
            temporary.write_text("".join(json.dumps(row) + "\n" for row in rows))
            assert temporary.stat().st_size < expected_size
            os.replace(temporary, jsonl_file)
        return result

    with patch.object(
        manager_module, "_append_payload_if_size", side_effect=append_then_replace
    ):
        saved = stale.write_jsonl(jsonl_file, append=True)

    assert replaced
    disk = Log.read_jsonl(jsonl_file)
    assert _contents(disk) == ["prompt", "resume", "reply", "B1"]
    assert [m.to_dict() for m in saved] == [m.to_dict() for m in disk]
    assert saved.persisted_size == jsonl_file.stat().st_size


def test_foreign_line_during_append_returns_the_file(tmp_path: Path):
    """A line landing inside ``open('a')`` makes the fd bigger than we wrote.

    The status is ``raced``; the returned log must be what is on disk.
    """
    jsonl_file = tmp_path / "conversation.jsonl"
    stale = _stale_with_tail(jsonl_file)

    real_open = open

    class RacingFile:
        def __init__(self, file):
            self._file = file

        def __enter__(self):
            self._file.__enter__()
            return self

        def __exit__(self, *exc):
            return self._file.__exit__(*exc)

        def fileno(self):
            return self._file.fileno()

        def flush(self):
            return self._file.flush()

        def write(self, data):
            written = self._file.write(data)
            self._file.flush()
            _foreign_line(jsonl_file, "foreign")
            return written

    raced = False

    def racing_open(path, mode="r", *args, **kwargs):
        nonlocal raced
        file = real_open(path, mode, *args, **kwargs)
        if mode == "a" and not raced and Path(path).resolve() == jsonl_file.resolve():
            raced = True
            return RacingFile(file)
        return file

    with patch.object(manager_module, "open", racing_open, create=True):
        saved = stale.write_jsonl(jsonl_file, append=True)

    assert raced
    disk = Log.read_jsonl(jsonl_file)
    assert _contents(disk) == ["prompt", "resume", "reply", "foreign"]
    assert _contents(saved) == _contents(disk)
    assert saved.persisted_size == jsonl_file.stat().st_size


def test_foreign_line_after_append_returns_the_file(tmp_path: Path):
    """A line landing after the append's fstat but before the final stat.

    The cursor must not cover bytes that are not in memory.
    """
    jsonl_file = tmp_path / "conversation.jsonl"
    stale = _stale_with_tail(jsonl_file)

    real_append = manager_module._append_payload_if_size
    injected = False

    def append_then_foreign(output, payload, expected_size, expected_file_id=None):
        nonlocal injected
        result = real_append(output, payload, expected_size, expected_file_id)
        if not injected and result[0] == "ok":
            injected = True
            _foreign_line(jsonl_file, "foreign")
        return result

    with patch.object(
        manager_module, "_append_payload_if_size", side_effect=append_then_foreign
    ):
        saved = stale.write_jsonl(jsonl_file, append=True)

    assert injected
    disk = Log.read_jsonl(jsonl_file)
    assert _contents(disk) == ["prompt", "resume", "reply", "foreign"]
    assert _contents(saved) == _contents(disk)
    assert saved.persisted_size == jsonl_file.stat().st_size


def test_read_snapshot_identity_belongs_to_read_descriptor(tmp_path: Path):
    jsonl_file = tmp_path / "conversation.jsonl"
    stale = _stale_with_tail(jsonl_file)
    real_gen = manager_module._gen_read_jsonl
    replaced = False

    def read_then_replace(path, *args, **kwargs):
        nonlocal replaced
        yield from real_gen(path, *args, **kwargs)
        if not replaced:
            replaced = True
            temporary = jsonl_file.with_suffix(".swap")
            temporary.write_bytes(
                jsonl_file.read_bytes().replace(b'"resume"', b'"RESUME"')
            )
            os.replace(temporary, jsonl_file)

    with patch.object(manager_module, "_gen_read_jsonl", side_effect=read_then_replace):
        saved = stale.write_jsonl(jsonl_file, append=True)

    assert replaced
    assert _contents(saved) == _contents(Log.read_jsonl(jsonl_file))
    assert _contents(saved) == ["prompt", "RESUME", "reply"]
    saved.pop().write_jsonl(jsonl_file, append=True)
    assert _contents(Log.read_jsonl(jsonl_file)) == ["prompt", "RESUME"]


@pytest.mark.parametrize("edit_tail", [False, True])
@pytest.mark.parametrize("insert_before_reply", [False, True])
def test_edited_foreign_tail_keeps_already_written_reply_once(
    tmp_path: Path, edit_tail: bool, insert_before_reply: bool
):
    jsonl_file = tmp_path / "conversation.jsonl"
    stale = _stale_with_tail(jsonl_file)
    real_append = manager_module._append_payload_if_size
    replaced = False

    def append_then_replace(output, payload, expected_size, expected_file_id=None):
        nonlocal replaced
        result = real_append(output, payload, expected_size, expected_file_id)
        if not replaced and result[0] == "ok":
            replaced = True
            _foreign_line(jsonl_file, "B1")
            temporary = jsonl_file.with_suffix(".swap")
            data = jsonl_file.read_bytes()
            if edit_tail:
                data = data.replace(b'"resume"', b'"RESUME"')
            if insert_before_reply:
                rows = data.splitlines(keepends=True)
                rows[2], rows[3] = rows[3], rows[2]
                data = b"".join(rows)
            temporary.write_bytes(data)
            os.replace(temporary, jsonl_file)
        return result

    with patch.object(
        manager_module, "_append_payload_if_size", side_effect=append_then_replace
    ):
        saved = stale.write_jsonl(jsonl_file, append=True)

    assert replaced
    assert _contents(saved) == _contents(Log.read_jsonl(jsonl_file))
    expected_tail = ["B1", "reply"] if insert_before_reply else ["reply", "B1"]
    assert _contents(saved) == [
        "prompt",
        "RESUME" if edit_tail else "resume",
        *expected_tail,
    ]


@pytest.mark.parametrize("remove_first", [False, True])
def test_retained_multi_message_suffix_with_interleaved_foreign_row(
    tmp_path: Path, remove_first: bool
):
    jsonl_file = tmp_path / "conversation.jsonl"
    stale = _stale_with_tail(jsonl_file).append(Message("assistant", "reply2"))
    real_append = manager_module._append_payload_if_size
    replaced = False

    def append_then_replace(output, payload, expected_size, expected_file_id=None):
        nonlocal replaced
        result = real_append(output, payload, expected_size, expected_file_id)
        if not replaced and result[0] == "ok":
            replaced = True
            _foreign_line(jsonl_file, "B1")
            rows = jsonl_file.read_bytes().splitlines(keepends=True)
            rows[3], rows[4] = rows[4], rows[3]
            if remove_first:
                rows.pop(2)
            temporary = jsonl_file.with_suffix(".swap")
            temporary.write_bytes(b"".join(rows))
            os.replace(temporary, jsonl_file)
        return result

    with patch.object(
        manager_module, "_append_payload_if_size", side_effect=append_then_replace
    ):
        saved = stale.write_jsonl(jsonl_file, append=True)
    assert replaced
    assert _contents(saved) == _contents(Log.read_jsonl(jsonl_file))
    expected = (
        ["prompt", "resume", "B1", "reply2", "reply"]
        if remove_first
        else ["prompt", "resume", "reply", "B1", "reply2"]
    )
    assert _contents(saved) == expected


def test_read_cursor_counts_append_observed_during_iteration(tmp_path: Path):
    jsonl_file = tmp_path / "conversation.jsonl"
    Log([Message("user", "prompt")]).write_jsonl(jsonl_file, append=True)
    original_size = jsonl_file.stat().st_size
    real_parse = manager_module._parse_jsonl_message
    appended = False

    def parse_then_append(*args, **kwargs):
        nonlocal appended
        message = real_parse(*args, **kwargs)
        if not appended:
            appended = True
            _foreign_line(jsonl_file, "resume")
        return message

    with patch.object(
        manager_module, "_parse_jsonl_message", side_effect=parse_then_append
    ):
        loaded = Log.read_jsonl(jsonl_file)
    assert _contents(loaded) == ["prompt", "resume"]
    assert loaded.persisted_size == jsonl_file.stat().st_size
    with open(jsonl_file, "r+b") as file:
        file.truncate(original_size)
    saved = loaded.append(Message("assistant", "reply")).write_jsonl(
        jsonl_file, append=True
    )
    assert _contents(saved) == _contents(Log.read_jsonl(jsonl_file))
    assert _contents(saved) == ["prompt", "resume", "reply"]


def test_size_only_retry_exhaustion_never_rewrites(tmp_path: Path) -> None:
    path = tmp_path / "conversation.jsonl"
    stale = _stale_with_tail(path)
    append = manager_module._append_payload_if_size
    additions = iter(["one", "two"])

    def race(
        output: Path, payload: str, size: int, file_id: tuple[int, int] | None = None
    ) -> tuple[str, int, tuple[int, int] | None]:
        if content := next(additions, None):
            _foreign_line(path, content)
        return append(output, payload, size, file_id)

    with (
        patch.object(manager_module, "_append_payload_if_size", side_effect=race),
        patch.object(os, "replace", side_effect=AssertionError("unsafe rewrite")),
    ):
        saved = stale.write_jsonl(path, append=True)
    assert _contents(saved) == ["prompt", "resume", "one", "two", "reply"]
    assert _contents(Log.read_jsonl(path)) == _contents(saved)


@pytest.mark.parametrize("tail", [False, True])
def test_replaced_prefix_and_interleaved_reply(tmp_path: Path, tail: bool) -> None:
    path = tmp_path / "conversation.jsonl"
    stale = Log([Message("user", "prompt")]).write_jsonl(path)
    if tail:
        _foreign_line(path, "resume")
    pending = stale.append(Message("assistant", "reply"))
    real_stat = Path.stat
    switched = False

    def swap(target: Path, *, follow_symlinks: bool = True) -> os.stat_result:
        nonlocal switched
        if not switched and target == path and b'"reply"' in path.read_bytes():
            switched = True
            rows = path.read_bytes().splitlines(keepends=True)
            tmp = path.with_suffix(".swap")
            tmp.write_bytes(b"".join(rows[:-1]).replace(b'"prompt"', b'"edited"'))
            _foreign_line(tmp, "foreign")
            with tmp.open("ab") as f:
                f.write(rows[-1])
            os.replace(tmp, path)
        return real_stat(target, follow_symlinks=follow_symlinks)

    with patch.object(Path, "stat", swap):
        saved = pending.write_jsonl(path, append=True)
    assert switched
    assert _contents(saved) == [
        "edited",
        *(["resume"] if tail else []),
        "foreign",
        "reply",
    ]
    assert _contents(saved) == _contents(Log.read_jsonl(path))


def test_resume_append_rereads_half_written_tail(tmp_path: Path) -> None:
    """A foreign writer's unfinished last line is retried, not an instant EAGAIN."""
    path = tmp_path / "conversation.jsonl"
    stale = _stale_with_tail(path)
    line = json.dumps(Message("user", "foreign").to_dict()) + "\n"
    with open(path, "ab") as file:
        file.write(line[:10].encode())
    real = manager_module._jsonl_ends_with_newline
    calls = 0

    def finish_line(output: Path) -> bool:
        nonlocal calls
        calls += 1
        result = real(output)
        if calls == 1:
            with open(output, "ab") as file:
                file.write(line[10:].encode())
        return result

    with patch.object(
        manager_module, "_jsonl_ends_with_newline", side_effect=finish_line
    ):
        saved = stale._resume_append(path, [Message("assistant", "reply")])
    assert calls >= 2
    assert _contents(saved) == ["prompt", "resume", "foreign", "reply"]
    assert _contents(Log.read_jsonl(path)) == _contents(saved)


def test_resume_append_raises_eagain_after_retries(tmp_path: Path) -> None:
    """Every attempt racing a foreign append ends in EAGAIN, without a rewrite."""
    path = tmp_path / "conversation.jsonl"
    stale = _stale_with_tail(path)
    append = manager_module._append_payload_if_size
    attempts = 0

    def race(
        output: Path, payload: str, size: int, file_id: tuple[int, int] | None = None
    ) -> tuple[str, int, tuple[int, int] | None]:
        nonlocal attempts
        attempts += 1
        _foreign_line(path, f"foreign-{attempts}")
        return append(output, payload, size, file_id)

    with (
        patch.object(manager_module, "_append_payload_if_size", side_effect=race),
        patch.object(os, "replace", side_effect=AssertionError("unsafe rewrite")),
        pytest.raises(BlockingIOError) as excinfo,
    ):
        stale._resume_append(path, [Message("assistant", "reply")])
    assert excinfo.value.errno == errno.EAGAIN
    assert attempts == 3
    assert "reply" not in _contents(Log.read_jsonl(path))


@pytest.mark.parametrize("partial", [False, True])
def test_resume_append_without_newline(tmp_path: Path, partial: bool) -> None:
    path = tmp_path / "conversation.jsonl"
    stale = _stale_with_tail(path)
    data = path.read_bytes().rstrip(b"\r\n")
    path.write_bytes(data[:-2] if partial else data)
    read = Log.read_jsonl
    attempts = 0

    def snapshot(output: Path) -> Log:
        nonlocal attempts
        attempts += 1
        # Keep the first snapshot incomplete through the newline/JSON check.
        # The independent writer finishes only before the second snapshot.
        if partial and attempts == 2:
            path.write_bytes(data + b"\n")
        return read(output)

    with patch.object(Log, "read_jsonl", side_effect=snapshot):
        saved = stale._resume_append(path, [stale[-1]])
    assert _contents(saved) == ["prompt", "resume", "reply"]
    assert _contents(Log.read_jsonl(path)) == _contents(saved)


def test_resume_append_does_not_seal_partial_row(tmp_path: Path) -> None:
    path = tmp_path / "conversation.jsonl"
    stale = _stale_with_tail(path)
    data = path.read_bytes() + b'{"role":'
    path.write_bytes(data)
    with pytest.raises(BlockingIOError, match="transcript changed"):
        stale._resume_append(path, [stale[-1]])
    assert path.read_bytes() == data


def test_append_right_after_replace_survives(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "conversation.jsonl"
    stale = Log([Message("user", c) for c in "axb"]).write_jsonl(path)
    Log.read_jsonl(path).append(Message("user", "c")).write_jsonl(path, append=True)
    edited = stale.replace(messages=[stale[0], stale[2]])

    real_replace = manager_module.os.replace
    armed = True

    def replace_then_append(
        src: str | os.PathLike[str], dst: str | os.PathLike[str]
    ) -> None:
        nonlocal armed
        real_replace(src, dst)
        if armed and Path(dst) == path.resolve():
            armed = False
            _foreign_line(Path(dst), "late")

    monkeypatch.setattr(manager_module.os, "replace", replace_then_append)
    saved = edited.write_jsonl(path, append=True)
    monkeypatch.undo()
    assert not armed

    saved = saved.append(Message("user", "d")).write_jsonl(path, append=True)
    saved.replace(messages=saved.messages[1:]).write_jsonl(path, append=True)
    assert "late" in _contents(Log.read_jsonl(path))


def test_rewrite_keeps_append_between_tail_read_and_replace(tmp_path: Path) -> None:
    """gptme#6123: the rewrite path must keep an append landing after the tail read.

    The persisted prefix is edited, so the unsaved suffix cannot simply be
    appended. Another writer's tail is already on disk, and a third append lands
    right after ``_concurrent_tail`` reads it. The drift check before
    ``os.replace`` has to notice that and merge again instead of replacing the
    file with a copy that omits the late line.
    """
    path = tmp_path / "conversation.jsonl"
    stale = Log([Message("user", "prompt"), Message("assistant", "a1")]).write_jsonl(
        path, append=True
    )
    Log.read_jsonl(path).append(Message("user", "resume")).write_jsonl(
        path, append=True
    )
    stale = stale.pop().append(Message("assistant", "a1-edited"))

    real_read = Log.read_jsonl
    armed = True

    def read_then_inject(file: Path, limit: int | None = None) -> Log:
        nonlocal armed
        log = real_read(file, limit)
        if armed and Path(file).resolve() == path.resolve():
            armed = False
            real_read(file).append(Message("user", "injected")).write_jsonl(
                file, append=True
            )
        return log

    with patch.object(Log, "read_jsonl", side_effect=read_then_inject):
        saved = stale.write_jsonl(path, append=True)
    assert not armed

    disk = real_read(path)
    assert _contents(disk) == ["prompt", "a1-edited", "resume", "injected"]
    assert _contents(saved) == _contents(disk)
