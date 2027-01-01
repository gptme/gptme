"""Times in lists are in the user's time zone, not UTC without saying so."""

import re
import subprocess
import time
from datetime import datetime
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from click.testing import CliRunner

import gptme.commands  # noqa: F401 - registers the commands
from gptme.cli.checkpoint import main as checkpoint_main
from gptme.cli.util import main as util_main
from gptme.commands.base import handle_cmd
from gptme.util.clock import format_stored


@pytest.fixture(autouse=True)
def kolkata(monkeypatch, tmp_path):
    """UTC+05:30 all year, so a UTC time is never mistaken for a local one."""
    if not hasattr(time, "tzset"):
        pytest.skip("time.tzset() not available on this platform")
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    monkeypatch.setenv("TZ", "Asia/Kolkata")
    time.tzset()
    yield
    monkeypatch.undo()
    time.tzset()


def _assert_shows_now(output: str) -> None:
    shown = re.search(r"\d{4}-\d\d-\d\d \d\d:\d\d", output)
    assert shown, output
    at = datetime.strptime(shown[0], "%Y-%m-%d %H:%M")  # noqa: DTZ007
    age = datetime.now() - at  # noqa: DTZ005
    assert abs(age.total_seconds()) < 300, output


@pytest.fixture
def repo(tmp_path):
    path = tmp_path / "repo"
    path.mkdir()
    (path / "a.txt").write_text("a\n")
    for args in (
        ["init", "-q"],
        ["add", "a.txt"],
        ["-c", "user.name=T", "-c", "user.email=t@example.com"]
        + ["-c", "core.hooksPath=/dev/null", "commit", "-q", "-m", "init"],
    ):
        subprocess.run(["git", *args], cwd=path, check=True)
    result = CliRunner().invoke(checkpoint_main, ["create", str(path)])
    assert result.exit_code == 0, result.output
    return path


def test_checkpoint_cli(repo):
    result = CliRunner().invoke(checkpoint_main, ["list", str(repo)])
    assert result.exit_code == 0, result.output
    _assert_shows_now(result.output)


def test_checkpoint_command(repo, capsys):
    list(handle_cmd("/checkpoint list", MagicMock(workspace=repo)))
    _assert_shows_now(capsys.readouterr().out)


def test_backtrack_command(tmp_path, capsys):
    manager = MagicMock(logdir=tmp_path)
    manager.log.messages = []
    list(handle_cmd("/backtrack mark here", manager))
    capsys.readouterr()
    list(handle_cmd("/backtrack list", manager))
    _assert_shows_now(capsys.readouterr().out)


def test_snapshot_cli(tmp_path):
    from gptme.workspace_snapshot import init_shadow, snapshot

    ws = tmp_path / "ws"
    ws.mkdir()
    shadow = init_shadow(ws)
    (ws / "a.txt").write_text("a\n")
    snapshot(shadow, label="here")
    result = CliRunner().invoke(util_main, ["snapshot", "list", "-w", str(ws)])
    assert result.exit_code == 0, result.output
    _assert_shows_now(result.output)


def test_resume_cli(tmp_path, monkeypatch):
    session = tmp_path / "logs" / "a-session"
    session.mkdir(parents=True)
    (session / "conversation.jsonl").write_text('{"role": "user", "content": "q"}\n')
    monkeypatch.setattr("gptme.cli.cmd_resume._get_logs_dir", lambda: session.parent)
    result = CliRunner().invoke(util_main, ["resume", "--list"])
    assert result.exit_code == 0, result.output
    _assert_shows_now(result.output)


def test_chat_history_prompt(monkeypatch):
    from gptme import logmanager
    from gptme.message import Message
    from gptme.prompts.chat_history import prompt_chat_history

    conv = SimpleNamespace(
        name="c", path="/c/conversation.jsonl", modified=time.time(), messages=4
    )
    log = [
        Message("user", "please look at the failing export test in this project"),
        Message("assistant", "I looked at it and the export test now passes again."),
    ] * 2
    monkeypatch.setenv("GPTME_CHAT_HISTORY", "true")
    monkeypatch.setattr(logmanager, "list_conversations", lambda **kw: [conv])
    loaded = SimpleNamespace(full_log=SimpleNamespace(messages=log))
    monkeypatch.setattr(logmanager.LogManager, "load", lambda *a, **kw: loaded)
    (msg,) = prompt_chat_history()
    _assert_shows_now(msg.content)
    assert "UTC+05:30" in msg.content


@pytest.mark.parametrize(
    ("stored", "shown"),
    [
        ("2026-07-01T20:00:00.123456+00:00", "2026-07-02 01:30:00"),
        ("2026-07-01T20:00:00", "2026-07-01 20:00:00"),
        ("yesterday", "yesterday"),
        ("", ""),
    ],
)
def test_format_stored(stored, shown):
    assert format_stored(stored) == shown


@pytest.mark.parametrize("error", [OSError, OverflowError])
def test_format_stored_shows_a_time_the_platform_cannot_convert(monkeypatch, error):
    monkeypatch.setattr("gptme.util.clock.to_local", MagicMock(side_effect=error))
    assert format_stored("1969-12-31T00:00:00+00:00") == "1969-12-31 00:00:00"
