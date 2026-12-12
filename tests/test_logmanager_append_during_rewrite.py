"""An append between the tail read and the file replace must stay on disk."""

import os
from pathlib import Path
from unittest.mock import patch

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

    def append_then_replace(output, payload, expected_size):
        nonlocal raced
        result = real_append(output, payload, expected_size)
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


def test_rewrite_keeps_append_between_tail_read_and_replace(tmp_path: Path):
    """An append during a prefix rewrite must not be replaced away.

    The persisted prefix changed (an edit/undo), so ``write_jsonl`` has to
    rewrite the transcript rather than append the unsaved suffix. A tail read
    supplies the foreign messages already on disk, but another writer can
    append after that read and before ``os.replace``. The rewrite then drops
    the line it never saw. Re-checking the tail before replacement keeps it.
    """
    jsonl_file = tmp_path / "conversation.jsonl"
    stale = Log([Message("user", "prompt"), Message("assistant", "a1")]).write_jsonl(
        jsonl_file, append=True
    )
    Log.read_jsonl(jsonl_file).append(Message("user", "resume")).write_jsonl(
        jsonl_file, append=True
    )
    # The edited prefix differs from the persisted one -> rewrite path.
    stale = stale.pop().append(Message("assistant", "a1-edited"))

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
        "a1-edited",
        "resume",
        "injected",
    ]
    assert [m.content for m in saved] == [m.content for m in disk]

    saved = saved.append(Message("assistant", "after")).write_jsonl(
        jsonl_file, append=True
    )
    assert [m.content for m in real_read(jsonl_file)] == [
        "prompt",
        "a1-edited",
        "resume",
        "injected",
        "after",
    ]
    assert [m.content for m in saved] == [m.content for m in real_read(jsonl_file)]
