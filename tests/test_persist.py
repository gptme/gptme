"""Tests for the ``--persist`` budget: pushback on early ``complete``."""

import os
from datetime import datetime, timedelta
from unittest.mock import patch

import pytest

from gptme.cli.main import main as gptme_main
from gptme.message import Message
from gptme.tools.complete import (
    _TASK_COMPLETE_MSG,
    SessionCompleteException,
    complete_hook,
)
from gptme.util import clock
from gptme.util.persist import early_complete_pushback, parse_duration

T0 = datetime(2026, 12, 16, 9, 0).astimezone()
COMPLETE = "Done.\n```complete\n```"
WORK = "Working.\n```save a.txt\nhello\n```"


@pytest.fixture(autouse=True)
def _init_tools(monkeypatch):
    from gptme.tools import init_tools

    init_tools(allowlist=["complete", "save"])
    for var in ("GPTME_PERSIST", "GPTME_PERSIST_MAX_PUSHBACKS"):
        monkeypatch.delenv(var, raising=False)


def _at(minutes: float) -> datetime:
    return T0 + timedelta(minutes=minutes)


def _m(role, content, minutes=0.0) -> Message:
    return Message(role, content, timestamp=_at(minutes))


def _complete_turn(minutes: float) -> list[Message]:
    return [
        _m("assistant", COMPLETE, minutes),
        _m("system", _TASK_COMPLETE_MSG, minutes),
    ]


def _run_hook(messages: list[Message], minutes: float, monkeypatch) -> list[Message]:
    monkeypatch.setattr(clock, "now", lambda: _at(minutes))
    return list(complete_hook(messages, workspace=None))


def test_parse_duration():
    assert parse_duration("2h") == timedelta(hours=2)
    assert parse_duration("90m") == timedelta(minutes=90)
    assert parse_duration("1h30m") == timedelta(minutes=90)
    assert parse_duration("45s") == timedelta(seconds=45)
    for bad in ("", "90", "abc", "0m", "2x", "1h foo"):
        with pytest.raises(ValueError, match="duration"):
            parse_duration(bad)


def test_no_budget_configured_completes(monkeypatch):
    messages = [_m("user", "task"), *_complete_turn(1)]
    with pytest.raises(SessionCompleteException):
        _run_hook(messages, 1, monkeypatch)


def test_early_complete_is_pushed_back(monkeypatch):
    monkeypatch.setenv("GPTME_PERSIST", "2h")
    messages = [_m("user", "task"), *_complete_turn(10)]
    out = _run_hook(messages, 10, monkeypatch)
    assert len(out) == 1
    assert "1h 50min of 2h" in out[0].content


def test_complete_after_budget_expires(monkeypatch):
    monkeypatch.setenv("GPTME_PERSIST", "2h")
    messages = [_m("user", "task"), *_complete_turn(121)]
    with pytest.raises(SessionCompleteException):
        _run_hook(messages, 121, monkeypatch)


def test_insisting_without_other_work_completes(monkeypatch):
    """Complete -> pushback -> complete again with no tool call between: stop."""
    monkeypatch.setenv("GPTME_PERSIST", "2h")
    messages = [_m("user", "task"), *_complete_turn(10), *_complete_turn(11)]
    with pytest.raises(SessionCompleteException):
        _run_hook(messages, 11, monkeypatch)


def test_other_work_between_completes_is_pushed_back_again(monkeypatch):
    monkeypatch.setenv("GPTME_PERSIST", "2h")
    messages = [
        _m("user", "task"),
        *_complete_turn(10),
        _m("assistant", WORK, 20),
        _m("system", "Saved", 20),
        *_complete_turn(30),
    ]
    assert len(_run_hook(messages, 30, monkeypatch)) == 1


def _busy_loop(attempts: int) -> list[Message]:
    """``attempts`` complete calls, each followed by real work (a save)."""
    messages = [_m("user", "task")]
    for i in range(attempts):
        minute = 10 * i
        messages += [
            *_complete_turn(minute + 1),
            _m("assistant", WORK, minute + 2),
            _m("system", "Saved", minute + 2),
        ]
    return [*messages, *_complete_turn(10 * attempts + 1)]


def test_pushback_cap_ends_a_busy_loop(monkeypatch):
    monkeypatch.setenv("GPTME_PERSIST", "10h")
    monkeypatch.setenv("GPTME_PERSIST_MAX_PUSHBACKS", "2")
    # Two earlier attempts were pushed back; the third may stop.
    with pytest.raises(SessionCompleteException):
        _run_hook(_busy_loop(2), 30, monkeypatch)
    # With only one earlier attempt the cap is not reached yet.
    assert len(_run_hook(_busy_loop(1), 20, monkeypatch)) == 1


def test_new_user_message_renews_the_budget(monkeypatch):
    """The budget runs from the last human message, not the session start."""
    monkeypatch.setenv("GPTME_PERSIST", "1h")
    messages = [
        _m("user", "first"),
        *_complete_turn(5),
        _m("user", "second", 100),
        *_complete_turn(110),
    ]
    assert len(_run_hook(messages, 110, monkeypatch)) == 1


def test_early_complete_pushback_ignores_invalid_budget(monkeypatch):
    monkeypatch.setenv("GPTME_PERSIST", "soon")
    episode = _complete_turn(1)
    assert early_complete_pushback(episode, T0, _TASK_COMPLETE_MSG, _at(1)) is None


def test_cli_option_rejects_bad_duration_and_sets_deadline():
    from click.testing import CliRunner

    result = CliRunner().invoke(gptme_main, ["--persist", "forever"])
    assert result.exit_code == 2
    assert "invalid duration" in result.output

    from gptme.cli.persist_option import _apply_persist

    with patch.dict(os.environ):
        for var in ("GPTME_PERSIST", "GPTME_SESSION_START", "GPTME_SESSION_DEADLINE"):
            os.environ.pop(var, None)
        _apply_persist(None, None, "90m")  # type: ignore[arg-type]
        assert os.environ["GPTME_PERSIST"] == "90m"
        start = datetime.fromisoformat(os.environ["GPTME_SESSION_START"])
        deadline = datetime.fromisoformat(os.environ["GPTME_SESSION_DEADLINE"])
        assert deadline - start == timedelta(minutes=90)
