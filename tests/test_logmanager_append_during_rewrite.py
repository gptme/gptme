"""An append between the tail read and the file replace must stay on disk."""

from pathlib import Path
from unittest.mock import patch

from gptme.logmanager import Log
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
