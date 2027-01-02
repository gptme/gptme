"""An unset shell variable (``-w "$DIR"``) must not silently mean "the default"."""

import pytest
from click.testing import CliRunner
from test_cli_resume_model_tool_format import (
    _run_cli,
    _saved,
    isolate,  # noqa: F401 - autouse fixture
)

from gptme.cli.main import main as gptme_main


@pytest.mark.parametrize("value", ["", "  "])
@pytest.mark.parametrize("option", ["--agent-profile", "--workspace", "--agent-path"])
def test_gptme_refuses_a_blank_value(tmp_path, monkeypatch, option, value):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("GPTME_LOGS_HOME", str(tmp_path / "logs"))

    result = CliRunner().invoke(
        gptme_main, ["-n", "-m", "mock/echo", option, value, "hi"]
    )

    assert result.exit_code == 2, result.output
    assert option in result.output
    assert not (tmp_path / "logs").exists()


def test_gptme_tui_refuses_a_blank_workspace(tmp_path, monkeypatch):
    pytest.importorskip("textual")
    from gptme.tui import main as tui

    def started(*args):
        raise AssertionError("the TUI started")

    monkeypatch.setattr(tui, "_select_logdir", started)
    monkeypatch.chdir(tmp_path)
    result = CliRunner().invoke(tui.main, ["--workspace", ""])

    assert result.exit_code == 2, result.output
    assert "value cannot be empty" in result.output


def test_blank_profile_on_a_resume_keeps_the_saved_one(tmp_path):
    first = _run_cli(
        tmp_path, "-m", "mock/echo", "--agent-profile", "explorer", "hi", tools=None
    )
    assert first.returncode == 0, first.stderr

    blank = _run_cli(tmp_path, "--agent-profile", "", "again", tools=None)

    assert blank.returncode == 2, blank.stderr
    saved = _saved(tmp_path / "logs" / "resume-fmt")
    assert saved["agent_profile"] == "explorer"
    assert saved["tools"] == ["read", "chats"]


def test_an_empty_profile_variable_still_means_unset(tmp_path):
    res = _run_cli(
        tmp_path, "-m", "mock/echo", "hi", extra_env={"GPTME_AGENT_PROFILE": ""}
    )
    assert res.returncode == 0, res.stderr
