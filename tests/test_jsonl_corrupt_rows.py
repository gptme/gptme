"""Corrupt transcript rows must not break resume or hide valid messages."""

import logging
from pathlib import Path

import pytest

from gptme.logmanager import Log, LogManager
from gptme.message import Message

GOOD = '{"role":"user","content":"hello","timestamp":"2026-01-01T00:00:00"}\n'
REPLY = '{"role":"assistant","content":"hi","timestamp":"2026-01-01T00:00:01"}\n'


@pytest.mark.parametrize("via_manager", [False, True])
def test_deeply_nested_row_is_skipped(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, via_manager: bool
) -> None:
    deep = '{"role":"user","content":"x","metadata":' + "[" * 5000 + "]" * 5000 + "}\n"
    path = tmp_path / "conversation.jsonl"
    original = GOOD + deep + REPLY
    path.write_text(original, encoding="utf-8")
    with caplog.at_level(logging.WARNING):
        log = (
            LogManager.load(tmp_path, lock=False, create=False).log
            if via_manager
            else Log.read_jsonl(path)
        )
    assert [m.content for m in log.messages] == ["hello", "hi"]
    assert "Skipping invalid message line" in caplog.text
    assert path.read_text(encoding="utf-8") == original


@pytest.mark.parametrize("via_manager", [False, True])
def test_bom_prefixed_first_row_is_kept(tmp_path: Path, via_manager: bool) -> None:
    path = tmp_path / "conversation.jsonl"
    path.write_bytes(b"\xef\xbb\xbf" + (GOOD + REPLY).encode())
    log = (
        LogManager.load(tmp_path, lock=False, create=False).log
        if via_manager
        else Log.read_jsonl(path)
    )
    assert [m.content for m in log.messages] == ["hello", "hi"]
    # Resume must not duplicate or discard the first message during append.
    log.append(Message("user", "resume")).write_jsonl(path, append=True)
    assert [m.content for m in Log.read_jsonl(path).messages] == [
        "hello",
        "hi",
        "resume",
    ]
