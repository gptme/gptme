"""An append between the cursor check and open('a') (gptme/gptme#6049)."""

import builtins
import json
from pathlib import Path

import pytest

from gptme.logmanager import Log, LogManager
from gptme.logmanager import manager as manager_module
from gptme.message import Message


def _inject_before_append(monkeypatch: pytest.MonkeyPatch, jsonl: Path) -> list[bool]:
    """Append one foreign line on the first text-mode append of ``jsonl``.

    The injection runs inside ``open`` before the real file is opened, which is
    after ``_can_append`` has already accepted the cursor.
    """
    real_open = builtins.open
    raced: list[bool] = []

    def racing_open(file, mode="r", *args, **kwargs):
        target = file if isinstance(file, Path) else Path(file)
        if mode == "a" and target == jsonl and not raced:
            raced.append(True)
            line = json.dumps(Message("user", "injected").to_dict()) + "\n"
            with real_open(file, "a", encoding="utf-8") as foreign:
                foreign.write(line)
        return real_open(file, mode, *args, **kwargs)

    monkeypatch.setattr(manager_module, "open", racing_open, raising=False)
    return raced


def test_append_between_check_and_open_survives_undo(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """A foreign line adopted into the cursor must survive the next undo.

    ``LogManager.undo`` pops the last message and writes the rest. If the
    cursor advanced over a line this writer never loaded, that rewrite drops it.
    """
    jsonl = tmp_path / "conversation.jsonl"
    log = Log([Message("user", "prompt")]).write_jsonl(jsonl, append=True)
    log = log.append(Message("assistant", "reply"))
    raced = _inject_before_append(monkeypatch, jsonl)

    saved = log.write_jsonl(jsonl, append=True)

    assert raced
    on_disk = [m.content for m in Log.read_jsonl(jsonl)]
    assert on_disk == ["prompt", "injected", "reply"]
    assert [m.content for m in saved] == on_disk
    assert saved.persisted_size == jsonl.stat().st_size

    # Same write ``LogManager.undo`` performs after popping the reply.
    undone = saved.pop().write_jsonl(jsonl, append=True)
    on_disk = [m.content for m in Log.read_jsonl(jsonl)]
    assert on_disk == ["prompt", "injected"]
    assert [m.content for m in undone] == on_disk


def test_logmanager_undo_keeps_append_between_check_and_open(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """The manager undo path keeps the foreign message, not only ``Log.pop``."""
    logdir = tmp_path / "conversation"
    manager = LogManager(
        [Message("user", "prompt", quiet=True)],
        logdir=logdir,
        lock=False,
    )
    manager.write()
    jsonl = logdir / "conversation.jsonl"
    raced = _inject_before_append(monkeypatch, jsonl)

    manager.append(Message("assistant", "reply", quiet=True))

    assert raced
    assert [m.content for m in manager.log] == ["prompt", "injected", "reply"]
    manager.undo(quiet=True)
    on_disk = [m.content for m in Log.read_jsonl(jsonl)]
    assert on_disk == ["prompt", "injected"]
    assert [m.content for m in manager.log] == on_disk
