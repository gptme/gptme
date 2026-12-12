"""An append racing another manager's rewrite (gptme/gptme#5974)."""

import builtins
from pathlib import Path

import pytest

from gptme.logmanager import Log
from gptme.logmanager import manager as manager_module
from gptme.message import Message


def test_write_jsonl_append_racing_a_replace_is_rewritten(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """An append that lands on an inode another writer just replaced is kept.

    gptme/gptme#5974: the append opened the old file, another manager's rewrite
    ``os.replace``d it before the cursor was read, and the reply went down with
    the orphaned inode while the cursor matched the new file.
    """
    jsonl_file = tmp_path / "conversation.jsonl"
    stale = Log([Message("user", "prompt")]).write_jsonl(jsonl_file, append=True)
    stale = stale.append(Message("assistant", "reply"))

    real_open = builtins.open
    raced: list[bool] = []

    class RacingAppend:
        def __init__(self, *args, **kwargs):
            self._file = real_open(*args, **kwargs)

        def __enter__(self):
            return self._file

        def __exit__(self, *exc):
            self._file.close()
            if not raced:
                raced.append(True)
                # Another manager rewrites the transcript (new inode).
                Log([Message("user", "prompt"), Message("user", "resume")]).write_jsonl(
                    jsonl_file
                )
            return False

    def racing_open(file, mode="r", *args, **kwargs):
        if mode == "a" and Path(file) == jsonl_file:
            return RacingAppend(file, mode, *args, **kwargs)
        return real_open(file, mode, *args, **kwargs)

    monkeypatch.setattr(manager_module, "open", racing_open, raising=False)
    saved = stale.write_jsonl(jsonl_file, append=True)

    assert raced
    on_disk = [m.content for m in Log.read_jsonl(jsonl_file)]
    assert on_disk == ["prompt", "resume", "reply"]
    assert [m.content for m in saved.messages] == on_disk
    assert saved.persisted_size == jsonl_file.stat().st_size
