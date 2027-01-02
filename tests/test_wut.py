"""Tests for `gptme-wut`."""

import subprocess
import sys
from unittest.mock import Mock

import pytest

from gptme.cli import wut


@pytest.fixture
def run(monkeypatch: pytest.MonkeyPatch) -> Mock:
    """A pane of six rows: one line from above it, four of text, two blank rows."""
    monkeypatch.setenv("TMUX", "/tmp/tmux,1,0")
    monkeypatch.setenv("TMUX_PANE", "%0")
    pane = "above\n$ make\nerror: one\n\nerror: two\n\n\n"
    run = Mock(return_value=subprocess.CompletedProcess([], 0, stdout=pane))
    monkeypatch.setattr(subprocess, "run", run)
    return run


@pytest.mark.parametrize(
    ("lines", "expected"),
    [
        (1, "error: two\n"),
        (3, "error: one\n\nerror: two\n"),
        (50, "above\n$ make\nerror: one\n\nerror: two\n"),
    ],
)
def test_lines_are_counted_from_the_end(run: Mock, lines: int, expected: str) -> None:
    assert wut.get_tmux_content(lines) == expected


@pytest.mark.parametrize("value", ["0", "-3", "x"])
def test_lines_must_be_positive(value: str) -> None:
    with pytest.raises(SystemExit):
        wut.build_parser().parse_args(["--lines", value])


@pytest.mark.skipif(sys.platform == "win32", reason="needs tmux")
def test_starts_this_installs_gptme(run: Mock, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys, "argv", ["gptme-wut", "-l", "1"])
    with pytest.raises(SystemExit) as exit_info:
        wut.main()
    assert exit_info.value.code == 0
    assert run.call_args.args[0][:4] == [sys.executable, "-P", "-m", "gptme"]
    assert run.call_args.kwargs["input"] == "error: two\n"


@pytest.mark.skipif(sys.platform == "win32", reason="needs tmux")
@pytest.mark.parametrize(
    ("argv", "passed_on"),
    [
        (["-m", "local/x", "why?"], ["-m", "local/x", "why?"]),
        (["why?", "--name", "a", "-l", "1", "-n"], ["why?", "--name", "a", "-n"]),
        (["-l", "1", "--", "-m", "local/x"], ["-m", "local/x"]),
        ([], []),
    ],
)
def test_other_arguments_reach_gptme_in_order(
    run: Mock, monkeypatch: pytest.MonkeyPatch, argv: list[str], passed_on: list[str]
) -> None:
    monkeypatch.setattr(sys, "argv", ["gptme-wut", *argv])
    with pytest.raises(SystemExit):
        wut.main()
    assert run.call_args.args[0][5:] == passed_on


@pytest.mark.skipif(sys.platform == "win32", reason="needs tmux")
@pytest.mark.parametrize(("returncode", "status"), [(3, 3), (-9, 137)])
def test_returns_the_exit_status_of_gptme(
    run: Mock, monkeypatch: pytest.MonkeyPatch, returncode: int, status: int
) -> None:
    monkeypatch.setattr(sys, "argv", ["gptme-wut"])
    pane = run.return_value
    run.side_effect = [pane, subprocess.CompletedProcess([], returncode)]
    with pytest.raises(SystemExit) as exit_info:
        wut.main()
    assert exit_info.value.code == status
