"""Tests for the ``--persist`` budget: pushback on early ``complete``."""

import os
import subprocess
from datetime import datetime, timedelta
from pathlib import Path

import pytest

from gptme.cli.main import main as gptme_main
from gptme.hooks import StopPropagation
from gptme.message import Message
from gptme.tools.complete import (
    _TASK_COMPLETE_MSG,
    SessionCompleteException,
    complete_hook,
    current_episode,
)
from gptme.util import clock
from gptme.util.persist import (
    count_pushbacks,
    early_complete_pushback,
    parse_duration,
    pushback_marker,
)

T0 = datetime(2026, 12, 16, 9, 0).astimezone()
COMPLETE = "Done.\n```complete\n```"
WORK = "Working.\n```save a.txt\nhello\n```"


_LOGDIR: dict[str, Path] = {}


@pytest.fixture(autouse=True)
def _init_tools(monkeypatch, tmp_path):
    from gptme.tools import init_tools

    init_tools(allowlist=["complete", "save"])
    for var in (
        "GPTME_PERSIST",
        "GPTME_PERSIST_MAX_PUSHBACKS",
        "GPTME_SUBAGENT_AGENT_ID",
    ):
        monkeypatch.delenv(var, raising=False)
    _LOGDIR["root"] = tmp_path
    _set_interactive(monkeypatch, False)


def _set_interactive(monkeypatch, interactive: bool) -> None:
    from types import SimpleNamespace

    monkeypatch.setattr(
        "gptme.tools.complete._effective_chat",
        lambda manager: SimpleNamespace(interactive=interactive),
    )


def _at(minutes: float) -> datetime:
    return T0 + timedelta(minutes=minutes)


def _m(role, content, minutes=0.0) -> Message:
    return Message(role, content, timestamp=_at(minutes))


def _complete_turn(minutes: float) -> list[Message]:
    return [
        _m("assistant", COMPLETE, minutes),
        _m("system", _TASK_COMPLETE_MSG, minutes),
    ]


def _pushed_back_turn(minutes: float) -> list[Message]:
    """A complete the hook pushed back: its ack plus the hidden pushback marker."""
    return [*_complete_turn(minutes), pushback_marker()]


def _run_hook(
    messages: list[Message], minutes: float, monkeypatch, **kwargs
) -> list[Message | StopPropagation]:
    monkeypatch.setattr(clock, "now", lambda: _at(minutes))
    kwargs.setdefault("workspace", None)
    if "manager" not in kwargs:
        # Pushback needs an owning log to record its marker in.
        kwargs["manager"] = _manager(_LOGDIR["root"] / "owner", messages)
    return list(complete_hook(messages, **kwargs))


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
    assert isinstance(out[0], Message)
    assert "1h 50min of 2h" in out[0].content


def test_early_complete_with_budget_beyond_datetime_range(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("GPTME_PERSIST", "5000000d")
    now = T0 + timedelta(days=1)
    pushback = early_complete_pushback(_complete_turn(24 * 60), T0, now=now)
    assert pushback is not None
    assert "4999999d of 5000000d remains" in pushback.content


def test_complete_after_budget_expires(monkeypatch):
    monkeypatch.setenv("GPTME_PERSIST", "2h")
    messages = [_m("user", "task"), *_complete_turn(121)]
    with pytest.raises(SessionCompleteException):
        _run_hook(messages, 121, monkeypatch)


def test_insisting_without_other_work_completes(monkeypatch):
    """Complete -> pushback -> complete again with no tool call between: stop."""
    monkeypatch.setenv("GPTME_PERSIST", "2h")
    messages = [_m("user", "task"), *_pushed_back_turn(10), *_complete_turn(11)]
    with pytest.raises(SessionCompleteException):
        _run_hook(messages, 11, monkeypatch)


def test_other_work_between_completes_is_pushed_back_again(monkeypatch):
    monkeypatch.setenv("GPTME_PERSIST", "2h")
    messages = [
        _m("user", "task"),
        *_pushed_back_turn(10),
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
            *_pushed_back_turn(minute + 1),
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
        *_pushed_back_turn(5),
        _m("user", "second", 100),
        *_complete_turn(110),
    ]
    assert len(_run_hook(messages, 110, monkeypatch)) == 1


def test_early_complete_pushback_ignores_invalid_budget(monkeypatch):
    monkeypatch.setenv("GPTME_PERSIST", "soon")
    episode = _complete_turn(1)
    assert early_complete_pushback(episode, T0, _at(1)) is None


def test_cli_option_rejects_bad_duration_and_leaves_deadline_alone(monkeypatch):
    from click.testing import CliRunner

    from gptme.cli.persist_option import _apply_persist

    result = CliRunner().invoke(gptme_main, ["--persist", "forever"])
    assert result.exit_code == 2
    assert "invalid duration" in result.output

    for var in ("GPTME_SESSION_START", "GPTME_SESSION_DEADLINE"):
        monkeypatch.delenv(var, raising=False)
    # Registers GPTME_PERSIST for restore: the callback writes os.environ directly.
    monkeypatch.setenv("GPTME_PERSIST", "unset-by-test")
    _apply_persist(None, None, "90m")  # type: ignore[arg-type]
    assert os.environ["GPTME_PERSIST"] == "90m"
    # Reminders count from process start, persistence from the last human
    # message; setting a deadline here made the two disagree.
    assert "GPTME_SESSION_START" not in os.environ
    assert "GPTME_SESSION_DEADLINE" not in os.environ


def test_cli_ignores_invalid_persist_env_on_unrelated_commands():
    """Ambient GPTME_PERSIST=soon must not break --version (gptme/gptme#6426)."""
    from click.testing import CliRunner

    from gptme.__version__ import __version__

    result = CliRunner().invoke(
        gptme_main, ["--version"], env={"GPTME_PERSIST": "soon"}
    )
    assert result.exit_code == 0, result.output
    # Click 8.2+ mixes streams in result.output; stdout stays script-usable.
    assert result.stdout == f"{__version__}\n"
    assert "ignoring invalid GPTME_PERSIST='soon'" in result.stderr


def test_apply_persist_warns_and_ignores_invalid_env():
    import click
    from click.core import ParameterSource

    from gptme.cli.persist_option import _apply_persist

    ctx = click.Context(click.Command("main"))
    param = click.Option(["--persist"])
    ctx.set_parameter_source("persist", ParameterSource.ENVIRONMENT)
    assert _apply_persist(ctx, param, "soon") is None


@pytest.mark.parametrize("resilient", [False, True])
def test_persist_env_warning_respects_resilient_parsing(monkeypatch, capsys, resilient):
    """Completion stays silent; normal invocation still warns for the same value."""
    monkeypatch.setenv("GPTME_PERSIST", "soon")
    with gptme_main.make_context("gptme", [], resilient_parsing=resilient):
        pass
    stderr = capsys.readouterr().err
    if resilient:
        assert stderr == ""
    else:
        assert "ignoring invalid GPTME_PERSIST='soon'" in stderr


def test_invalid_persist_env_shell_completion():
    """Exercise Click's actual completion entry point, not just the callback."""
    from click.testing import CliRunner

    result = CliRunner().invoke(
        gptme_main,
        [],
        prog_name="gptme",
        env={
            "GPTME_PERSIST": "soon",
            "_GPTME_COMPLETE": "bash_complete",
            "COMP_WORDS": "gptme --per",
            "COMP_CWORD": "1",
        },
    )
    assert result.exit_code == 0, result.output
    assert "--persist" in result.stdout
    assert result.stderr == ""


def _manager(tmp_path, messages: list[Message]):
    from gptme.logmanager import LogManager

    manager = LogManager(logdir=tmp_path / "session", lock=False)
    for m in messages:
        manager.append(m)
    return manager


def test_pushed_back_completes_do_not_spend_verification_retries(tmp_path, monkeypatch):
    """Pushed-back completes never ran the check, so they are not retries.

    Defaults: 5 pushbacks, 3 verification retries. The sixth complete is
    accepted by persistence; verification must still run (it passes here) and
    not report ``verification_failed`` for retries it never made.
    """
    monkeypatch.setenv("GPTME_PERSIST", "10h")
    monkeypatch.setenv("GPTME_VERIFY_COMPLETION", "exit 0")
    monkeypatch.setenv("GPTME_VERIFY_COMPLETION_MAX_RETRIES", "1")
    monkeypatch.setenv("GPTME_PERSIST_MAX_PUSHBACKS", "5")
    messages = [_m("user", "task")]
    for i in range(5):
        messages += [
            *_pushed_back_turn(10 * i + 1),
            _m("assistant", WORK, 10 * i + 2),
            _m("system", "Saved", 10 * i + 2),
        ]
    messages += [_m("assistant", COMPLETE, 60), _m("system", _TASK_COMPLETE_MSG, 60)]
    manager = _manager(tmp_path, messages)
    ran: list[str] = []

    def fake_verify(cmd, *args, **kwargs):
        ran.append(cmd)
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr("gptme.tools.complete._run_verify_cmd", fake_verify)
    with pytest.raises(SessionCompleteException) as stopped:
        _run_hook(manager.log.messages, 60, monkeypatch, workspace=tmp_path)
    assert ran, "verification never ran: pushbacks were counted as retries"
    assert stopped.value.outcome != "verification_failed"


def test_compaction_does_not_reset_persistence_state(tmp_path, monkeypatch):
    """State lives in the full history, not in a compacted prepared view."""
    monkeypatch.setenv("GPTME_PERSIST", "1h")
    monkeypatch.setenv("GPTME_PERSIST_MAX_PUSHBACKS", "1")
    history = [
        _m("user", "task", 0),
        *_pushed_back_turn(5),
        _m("assistant", WORK, 6),
        _m("system", "Saved", 6),
        _m("assistant", COMPLETE, 70),
        _m("system", _TASK_COMPLETE_MSG, 70),
    ]
    manager = _manager(tmp_path, history)
    # The model sees a summary plus the tail: no human anchor, no earlier marker.
    compacted = [_m("system", "Summary of earlier work", 6), *history[-2:]]
    # The anchor is 70 minutes old (budget spent) and the cap is reached: stop.
    with pytest.raises(SessionCompleteException):
        _run_hook(compacted, 70, monkeypatch, manager=manager)
    # Within the budget the compacted view alone would look like a fresh
    # episode with budget left; the one earlier pushback must still hit the cap.
    monkeypatch.setenv("GPTME_PERSIST", "10h")
    with pytest.raises(SessionCompleteException):
        _run_hook(compacted, 70, monkeypatch, manager=manager)


def test_pushback_is_recorded_in_the_owning_log(tmp_path, monkeypatch):
    monkeypatch.setenv("GPTME_PERSIST", "2h")
    manager = _manager(
        tmp_path,
        [
            _m("user", "task"),
            _m("assistant", COMPLETE, 1),
            _m("system", _TASK_COMPLETE_MSG, 1),
        ],
    )
    out = _run_hook(manager.log.messages, 1, monkeypatch, manager=manager)
    assert len(out) == 1
    assert count_pushbacks(current_episode(manager.history_log.messages)) == 1


def test_pushback_instruction_stays_in_provider_context(tmp_path, monkeypatch):
    """The instruction is logged, so a later tool call still sees it (gptme#6427).

    GENERATION_PRE yields are added only to that generation's copy. A hidden
    ui_only marker is dropped by prepare_messages, leaving just the complete
    ack. Persist the instruction itself so resume and the next tool call keep
    the remaining-budget / re-check text.
    """
    monkeypatch.setenv("GPTME_PERSIST", "2h")
    manager = _manager(
        tmp_path,
        [_m("user", "task"), *_complete_turn(1)],
    )
    out = _run_hook(manager.log.messages, 1, monkeypatch, manager=manager)
    assert len(out) == 1
    instruction = out[0]
    assert isinstance(instruction, Message)
    assert "re-read the original request" in instruction.content
    assert instruction.ui_only is False

    logged = [
        m
        for m in manager.history_log.messages
        if (m.metadata or {}).get("persist_pushback")
    ]
    assert len(logged) == 1
    assert logged[0].content == instruction.content
    assert logged[0].ui_only is False

    # Next tool call: the following generation is built from the log, and
    # prepare_messages drops ui_only entries.
    manager.append(_m("assistant", WORK, 2))
    manager.append(_m("system", "Saved", 2))
    from gptme.logmanager import LogManager, prepare_messages

    prepared = prepare_messages(manager.history_log.messages, limit=False)
    assert any("re-read the original request" in m.content for m in prepared)
    assert any("session is not ending yet" in m.content for m in prepared)

    resumed = LogManager.load(manager.logdir, lock=False)
    resumed_prepared = prepare_messages(resumed.history_log.messages, limit=False)
    assert any("re-read the original request" in m.content for m in resumed_prepared)


def test_pushback_instruction_is_hidden_from_chat_output(tmp_path, monkeypatch):
    """The persisted instruction is provider-visible, not terminal output.

    The hidden ``ui_only`` stub this replaced was display-only. Persisting the
    text must not turn a harness nag into chat output (or ``/log`` clutter);
    ``hide`` is display-only, so ``prepare_messages`` still keeps it.
    """
    from unittest.mock import patch

    monkeypatch.setenv("GPTME_PERSIST", "2h")
    manager = _manager(tmp_path, [_m("user", "task"), *_complete_turn(1)])
    # The hook appends through LogManager.append, which prints unless hidden.
    with patch("gptme.message.console") as mock_console:
        out = _run_hook(manager.log.messages, 1, monkeypatch, manager=manager)
    assert len(out) == 1
    instruction = out[0]
    assert isinstance(instruction, Message)
    assert instruction.hide is True
    assert instruction.quiet is False
    mock_console.print.assert_not_called()


def test_retry_of_a_pushed_back_call_is_pushed_back_again(tmp_path, monkeypatch):
    """A context-window retry re-runs the hook for the same ``complete`` call.

    The first run recorded the marker after that call. The retry must not read
    it as the model insisting, and must not record a second marker.
    """
    monkeypatch.setenv("GPTME_PERSIST", "2h")
    manager = _manager(
        tmp_path,
        [_m("user", "task"), *_complete_turn(1)],
    )
    first = _run_hook(manager.log.messages, 1, monkeypatch, manager=manager)
    assert len(first) == 1
    # Same call again, now with its instruction in the log (as after a retry).
    # Do not yield a second copy: prepare_messages already has the first
    # (possibly merged with the complete ack, which drops the metadata).
    from gptme.logmanager import prepare_messages

    retry = _run_hook(
        prepare_messages(manager.log.messages, limit=False),
        1,
        monkeypatch,
        manager=manager,
    )
    assert retry == []
    assert count_pushbacks(current_episode(manager.history_log.messages)) == 1
    # The model then really insists: a new complete with no work in between.
    manager.append(_m("assistant", COMPLETE, 2))
    manager.append(_m("system", _TASK_COMPLETE_MSG, 2))
    with pytest.raises(SessionCompleteException):
        _run_hook(manager.log.messages, 2, monkeypatch, manager=manager)


def test_pushed_back_stub_survives_prepare_messages(tmp_path, monkeypatch):
    """The compact stand-in must behave like the persisted instruction.

    A ``ui_only`` stub is dropped by ``prepare_messages``, so the retry's yield
    guard would see no pushback and emit a duplicate.
    """
    monkeypatch.setenv("GPTME_PERSIST", "2h")
    manager = _manager(tmp_path, [_m("user", "task"), *_pushed_back_turn(1)])
    from gptme.logmanager import prepare_messages

    prepared = prepare_messages(manager.log.messages, limit=False)
    # Merging with the complete ack keeps only the first message's metadata, so
    # the instruction text is what remains visible in the snapshot.
    assert any("Persistence budget:" in m.content for m in prepared)
    assert _run_hook(prepared, 1, monkeypatch, manager=manager) == []


def test_retry_does_not_count_toward_the_cap(tmp_path, monkeypatch):
    monkeypatch.setenv("GPTME_PERSIST", "10h")
    monkeypatch.setenv("GPTME_PERSIST_MAX_PUSHBACKS", "1")
    manager = _manager(tmp_path, [_m("user", "task"), *_pushed_back_turn(1)])
    # One pushback recorded for this very call: the retry must not complete
    # (and must not yield a duplicate; the snapshot already has the marker).
    assert _run_hook(manager.log.messages, 1, monkeypatch, manager=manager) == []


def test_retry_re_yields_when_compacted_view_dropped_the_instruction(
    tmp_path, monkeypatch
):
    """Compaction can drop the persisted instruction from the prepared view."""
    monkeypatch.setenv("GPTME_PERSIST", "2h")
    manager = _manager(tmp_path, [_m("user", "task"), *_complete_turn(1)])
    first = _run_hook(manager.log.messages, 1, monkeypatch, manager=manager)
    assert len(first) == 1
    compacted = [
        _m("system", "Summary of earlier work", 1),
        _m("assistant", COMPLETE, 1),
        _m("system", _TASK_COMPLETE_MSG, 1),
    ]
    retry = _run_hook(compacted, 1, monkeypatch, manager=manager)
    assert len(retry) == 1
    assert isinstance(retry[0], Message)
    assert "re-read the original request" in retry[0].content
    assert count_pushbacks(current_episode(manager.history_log.messages)) == 1


def test_tool_output_that_mentions_the_budget_is_not_a_pushback(monkeypatch):
    """A tool result printing the budget text is not a saved pushback.

    It is a system message after the last assistant message, but it carries a
    ``call_id`` and no ``persist_pushback`` metadata. Reading it as a pushback
    made ``early_complete_pushback`` drop a marker that did not exist and raise
    ``IndexError``; the hook registry swallowed that and skipped verification.
    """
    monkeypatch.setenv("GPTME_PERSIST", "2h")
    episode = [
        _m("user", "task"),
        _m("assistant", COMPLETE, 1),
        Message(
            "system",
            "Persistence budget: 2h of 2h remains",
            timestamp=_at(1),
            call_id="call-1",
        ),
    ]
    pushback = early_complete_pushback(episode, T0, _at(1))
    assert pushback is not None
    assert "re-read the original request" in pushback.content


def test_tool_output_does_not_suppress_the_pushback_yield(tmp_path, monkeypatch):
    """The complete hook still pushes back when a tool printed the budget text.

    Same reply runs a shell command that prints ``Persistence budget:`` and then
    calls ``complete``. The prepared snapshot contains that output, but it is
    not the persisted instruction, so the pushback must still be yielded.
    """
    monkeypatch.setenv("GPTME_PERSIST", "2h")
    messages = [
        _m("user", "task"),
        _m(
            "assistant",
            "Checking.\n```shell\necho 'Persistence budget: 2h'\n```\n" + COMPLETE,
            1,
        ),
        Message(
            "system",
            "Persistence budget: 2h of 2h remains",
            timestamp=_at(1),
            call_id="call-1",
        ),
    ]
    out = _run_hook(
        messages,
        1,
        monkeypatch,
        manager=_manager(tmp_path / "owner", messages),
    )
    assert len(out) == 1
    assert isinstance(out[0], Message)
    assert "re-read the original request" in out[0].content


def test_markdown_tool_output_does_not_suppress_the_pushback_yield(
    tmp_path, monkeypatch
):
    """A Markdown tool result has no ``call_id`` but is still not the instruction.

    The same reply prints ``Persistence budget:`` through a Markdown tool and
    calls ``complete``; the hook must still yield the real instruction.
    """
    monkeypatch.setenv("GPTME_PERSIST", "2h")
    messages = [
        _m("user", "task"),
        _m(
            "assistant",
            "Checking.\n```markdown\nPersistence budget: 2h\n```\n" + COMPLETE,
            1,
        ),
        Message("system", "Persistence budget: 2h", timestamp=_at(1)),
    ]
    out = _run_hook(
        messages, 1, monkeypatch, manager=_manager(tmp_path / "owner", messages)
    )
    assert len(out) == 1
    assert isinstance(out[0], Message)
    assert "re-read the original request" in out[0].content


def test_tool_output_containing_persist_source_does_not_suppress_first_yield(
    tmp_path, monkeypatch
):
    """Reading persist.py in a Markdown tool result must not suppress first pushback.

    In Markdown tool format, tool results are system messages with no call_id.
    If the output contains both instruction literals (e.g. from reading
    gptme/util/persist.py), the first pushback for that complete must still be
    yielded because messages was prepared before owner.append(pushback).
    """
    monkeypatch.setenv("GPTME_PERSIST", "2h")
    messages = [
        _m("user", "task"),
        _m(
            "assistant",
            "Inspecting persist.py.\n```shell\ncat gptme/util/persist.py\n```\n"
            + COMPLETE,
            1,
        ),
        Message(
            "system",
            '_INSTRUCTION_OPEN = "<system>Persistence budget:"\n'
            '_INSTRUCTION_BODY = "re-read the original request"\n',
            timestamp=_at(1),
        ),
        _m("system", _TASK_COMPLETE_MSG, 1),
    ]
    out = _run_hook(
        messages, 1, monkeypatch, manager=_manager(tmp_path / "owner", messages)
    )
    assert len(out) == 1
    assert isinstance(out[0], Message)
    assert "re-read the original request" in out[0].content


def test_no_owning_log_means_no_pushback(monkeypatch):
    """Without a log to record markers in the cap could never fire: fail open."""
    from gptme.logmanager import LogManager

    monkeypatch.setenv("GPTME_PERSIST", "2h")
    monkeypatch.setattr(clock, "now", lambda: _at(1))
    monkeypatch.setattr(LogManager, "get_current_log", staticmethod(lambda: None))
    messages = [_m("user", "task"), *_complete_turn(1)]
    with pytest.raises(SessionCompleteException):
        list(complete_hook(messages, workspace=None))


def test_subagents_are_not_pushed_back(monkeypatch):
    monkeypatch.setenv("GPTME_PERSIST", "2h")
    monkeypatch.setenv("GPTME_SUBAGENT_AGENT_ID", "child")
    messages = [_m("user", "task"), *_complete_turn(1)]
    with pytest.raises(SessionCompleteException):
        _run_hook(messages, 1, monkeypatch)


def test_interactive_sessions_are_not_pushed_back(monkeypatch):
    """A human is present (including ``-y`` and server/web chats): let it end."""
    monkeypatch.setenv("GPTME_PERSIST", "2h")
    _set_interactive(monkeypatch, True)
    messages = [_m("user", "task"), *_complete_turn(1)]
    with pytest.raises(SessionCompleteException):
        _run_hook(messages, 1, monkeypatch)
