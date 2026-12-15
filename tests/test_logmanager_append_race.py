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


def test_write_jsonl_replace_after_inode_check_keeps_written_cursor(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """A replace after the check must not be adopted as our append cursor."""
    jsonl_file = tmp_path / "conversation.jsonl"
    prompt = Message("user", "prompt")
    stale = Log([prompt]).write_jsonl(jsonl_file, append=True)
    original_id = stale.persisted_file_id
    stale = stale.append(Message("assistant", "reply"))

    real_fstat = manager_module.os.fstat
    real_stat = Path.stat
    written = None
    raced = False

    def capture_fstat(fd):
        nonlocal written
        info = real_fstat(fd)
        # Only our append's handle: the injected rewrite fstats its temp file.
        if not raced:
            written = info
        return info

    def racing_stat(path, *args, **kwargs):
        nonlocal raced
        info = real_stat(path, *args, **kwargs)
        if path == jsonl_file and written is not None and not raced:
            raced = True
            # The check sees the append inode, but a rewrite lands before
            # write_jsonl can take its final path-based cursor snapshot.
            Log([prompt, Message("user", "resume")]).write_jsonl(jsonl_file)
        return info

    monkeypatch.setattr(manager_module.os, "fstat", capture_fstat)
    monkeypatch.setattr(Path, "stat", racing_stat)
    saved = stale.write_jsonl(jsonl_file, append=True)

    assert raced and written is not None
    assert saved.persisted_file_id == original_id
    assert saved.persisted_size == written.st_size
    assert saved.persisted_file_id != (
        jsonl_file.stat().st_dev,
        jsonl_file.stat().st_ino,
    )

    # The next write must detect the replacement instead of silently adopting
    # its cursor and leaving the acknowledged reply on the orphaned inode.
    saved = saved.append(Message("assistant", "next reply")).write_jsonl(
        jsonl_file, append=True
    )
    on_disk = [m.content for m in Log.read_jsonl(jsonl_file)]
    # The replacement diverged from our acknowledged prefix, so existing
    # rewrite semantics retain our local history rather than merging it.
    assert on_disk == ["prompt", "reply", "next reply"]
    assert [m.content for m in saved] == on_disk
    assert saved.persisted_size == jsonl_file.stat().st_size
