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
    wut.main()
    assert run.call_args.args[0][:4] == [sys.executable, "-P", "-m", "gptme"]
    assert run.call_args.kwargs["input"] == "error: two\n"
