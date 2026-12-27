"""Promotion reports the remaining hard timeout to the model and terminal user."""

import re
import sys
import threading
import time
from collections.abc import Generator
from pathlib import Path
from typing import Any
from unittest.mock import Mock

import pytest

import gptme.tools.shell as shell_module
from gptme.tools.shell import ShellSession, _get_timeout, execute_shell_impl, set_shell
from gptme.tools.shell_background import reset_background_jobs

pytestmark = pytest.mark.skipif(
    sys.platform == "win32", reason="promotion is POSIX-only"
)


@pytest.fixture(autouse=True)
def _clean_jobs(monkeypatch: pytest.MonkeyPatch) -> Generator[None, None, None]:
    reset_background_jobs()
    yield
    reset_background_jobs()


@pytest.mark.parametrize(
    ("first_command", "timeout_env", "timeout"),
    [("", None, 1200), ("", "5", 5), ("sleep 0.4\n", "5", 5)],
)
def test_promotion_reports_current_command_timeout(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    first_command: str,
    timeout_env: str | None,
    timeout: int,
) -> None:
    """The deadline belongs to the running statement, even after an earlier one."""
    monkeypatch.setenv("GPTME_SHELL_FOREGROUND_TIMEOUT", "2")
    if timeout_env is None:
        monkeypatch.delenv("GPTME_SHELL_TIMEOUT", raising=False)
    else:
        monkeypatch.setenv("GPTME_SHELL_TIMEOUT", timeout_env)
    shell = ShellSession(cwd=str(tmp_path))
    set_shell(shell)
    statement_starts = []
    run_pipe = shell._run_pipe

    def observe_statement(command: str, **kwargs: Any) -> tuple[int | None, str, str]:
        statement_starts.append(time.time())
        return run_pipe(command, **kwargs)

    monkeypatch.setattr(shell, "_run_pipe", observe_statement)

    (message,) = execute_shell_impl(
        first_command + "sleep 30", logdir=None, timeout=_get_timeout()
    )
    elapsed = time.time() - statement_starts[-1]
    assert len(statement_starts) == (2 if first_command else 1)

    for content in (message.content, message.terminal_display_content):
        assert content is not None
        remaining = re.search(r"about ([\d.]+)s left", content)
        assert remaining is not None
        # Setup can delay the timer's start. It must not consume the previous
        # statement's time or report more than a full command budget.
        assert timeout - elapsed - 0.1 <= float(remaining[1]) <= timeout
        assert f"GPTME_SHELL_TIMEOUT={timeout}s per command" in content
        assert "background: true" in content
        assert "no shell timeout" in content
        assert "this job's timeout is unchanged" in content


@pytest.mark.parametrize("clock_step", [-300, 300])
def test_promotion_deadline_uses_the_enforced_timeout_clock(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, clock_step: int
) -> None:
    monkeypatch.setenv("GPTME_SHELL_FOREGROUND_TIMEOUT", "0.05")
    wall_time = [1000.0]
    clock = Mock(wraps=time)
    clock.time.side_effect = lambda: wall_time[0]
    monkeypatch.setattr(shell_module, "time", clock)
    shell = ShellSession(cwd=str(tmp_path))
    set_shell(shell)
    reader_started = threading.Event()
    read_output = shell._read_output_unix

    def observe_reader(*args: Any, **kwargs: Any) -> tuple[int | None, str, str]:
        reader_started.set()
        return read_output(*args, **kwargs)

    monkeypatch.setattr(shell, "_read_output_unix", observe_reader)
    replace_shell = shell_module._replace_promoted_shell

    def step_clock(shell: ShellSession) -> None:
        replace_shell(shell)
        assert reader_started.wait(5), "the command's timeout timer never started"
        wall_time[0] += clock_step

    monkeypatch.setattr(shell_module, "_replace_promoted_shell", step_clock)
    (message,) = execute_shell_impl("sleep 30", logdir=None, timeout=1200)

    for content in (message.content, message.terminal_display_content):
        assert content is not None
        assert f"about {1200 - clock_step:.1f}s left" in content


def test_promotion_with_timeout_disabled_does_not_warn_of_a_deadline(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("GPTME_SHELL_FOREGROUND_TIMEOUT", "0.05")
    monkeypatch.setenv("GPTME_SHELL_TIMEOUT", "0")
    set_shell(ShellSession(cwd=str(tmp_path)))

    (message,) = execute_shell_impl("sleep 30", logdir=None, timeout=_get_timeout())

    for content in (message.content, message.terminal_display_content):
        assert content is not None
        assert "Promoted to background shell job" in content
        assert "hard timeout" not in content
        assert "left" not in content
        assert "background: true" not in content


def test_deadline_is_cleared_between_statements_and_spared_by_recovery(
    tmp_path: Path,
) -> None:
    """A finished statement leaves no deadline; recovery setup never replaces one."""
    shell = ShellSession(cwd=str(tmp_path))
    try:
        shell._run_pipe("true", timeout=30)
        assert shell._command_deadline is None

        shell._command_deadline = 12345.0
        shell._restarting = True
        try:
            shell._run_pipe("true", timeout=None)
        finally:
            shell._restarting = False
        assert shell._command_deadline == 12345.0
    finally:
        shell.close()


def test_promotion_of_a_command_that_finishes_meanwhile_reports_no_time_left(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Promotion setup can outlast the command: no deadline is left to report."""
    monkeypatch.setenv("GPTME_SHELL_FOREGROUND_TIMEOUT", "0.05")
    monkeypatch.delenv("GPTME_SHELL_TIMEOUT", raising=False)
    shell = ShellSession(cwd=str(tmp_path))
    set_shell(shell)
    replace_shell = shell_module._replace_promoted_shell

    def slow_replace(shell: ShellSession) -> None:
        replace_shell(shell)
        time.sleep(1.5)  # the 0.3s command ends while promotion is still setting up

    monkeypatch.setattr(shell_module, "_replace_promoted_shell", slow_replace)
    (message,) = execute_shell_impl("sleep 0.3", logdir=None, timeout=_get_timeout())

    for content in (message.content, message.terminal_display_content):
        assert content is not None
        assert "Promoted to background shell job" in content
        assert "left" not in content
        assert "hard timeout" not in content
