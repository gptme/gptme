"""Concurrent transcript writes during edits and directory sync retries."""

import os
from pathlib import Path

import pytest

from gptme.logmanager import Log
from gptme.logmanager import manager as storage
from gptme.message import Message


def _seed(path: Path) -> Log:
    return Log([Message("user", c) for c in "abc"]).write_jsonl(path)


@pytest.mark.parametrize("shape", ["middle", "last", "replace", "insert"])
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
