"""An append between the transcript read and the cursor stat (gptme/gptme#5976)."""

import json
from pathlib import Path

import pytest

from gptme.logmanager import Log
from gptme.logmanager import manager as manager_module
from gptme.message import Message


def test_read_jsonl_does_not_swallow_append_during_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """The cursor must cover only the bytes that were actually parsed.

    A writer that appends after the reader consumed the file but before it
    records ``persisted_size`` used to land inside the cursor without being in
    ``messages``. ``_concurrent_tail`` then saw no extension and a later
    rewrite dropped the appended line.
    """
    jsonl = tmp_path / "conversation.jsonl"
    writer = Log([Message("user", "u1", quiet=True)]).write_jsonl(jsonl, append=True)
    size_before_append = jsonl.stat().st_size

    real_gen = manager_module._gen_read_jsonl
    fired: list[bool] = []

    def read_then_append(path, **kwargs):
        yield from real_gen(path, **kwargs)
        if not fired and Path(path).resolve() == jsonl.resolve():
            fired.append(True)
            nonlocal writer
            # Lands between the read and the cursor stat on the old code.
            writer = writer.append(Message("assistant", "w1", quiet=True)).write_jsonl(
                jsonl, append=True
            )

    monkeypatch.setattr(manager_module, "_gen_read_jsonl", read_then_append)
    reader = Log.read_jsonl(jsonl)
    monkeypatch.setattr(manager_module, "_gen_read_jsonl", real_gen)

    assert fired
    assert [m.content for m in reader] == ["u1"]
    assert reader.persisted_size == size_before_append
    assert json.loads(jsonl.read_text().splitlines()[-1])["content"] == "w1"

    reader = reader.append(Message("user", "r1", quiet=True)).write_jsonl(
        jsonl, append=True
    )
    writer = writer.append(Message("assistant", "w2", quiet=True)).write_jsonl(
        jsonl, append=True
    )
    reader = reader.append(Message("user", "r2", quiet=True)).write_jsonl(
        jsonl, append=True
    )

    assert [m.content for m in Log.read_jsonl(jsonl)] == [
        "u1",
        "w1",
        "r1",
        "w2",
        "r2",
    ]
