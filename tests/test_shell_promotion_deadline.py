"""Promotion reports the remaining hard timeout to the model and terminal user."""

import re
import time
from collections.abc import Generator
from pathlib import Path

import pytest

from gptme.tools.shell import ShellSession, _get_timeout, execute_shell_impl, set_shell
from gptme.tools.shell_background import reset_background_jobs


@pytest.fixture(autouse=True)
def _clean_jobs() -> Generator[None, None, None]:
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
    monkeypatch.setenv("GPTME_SHELL_FOREGROUND_TIMEOUT", "0.8")
    if timeout_env is None:
        monkeypatch.delenv("GPTME_SHELL_TIMEOUT", raising=False)
    else:
        monkeypatch.setenv("GPTME_SHELL_TIMEOUT", timeout_env)
    shell = ShellSession(cwd=str(tmp_path))
    set_shell(shell)

    started = time.monotonic()
    (message,) = execute_shell_impl(
        first_command + "sleep 30", logdir=None, timeout=_get_timeout()
    )
    elapsed = time.monotonic() - started

    for content in (message.content, message.terminal_display_content):
        assert content is not None
        remaining = re.search(r"about ([\d.]+)s left", content)
        assert remaining is not None
        # A previous statement gets its own budget; subtract only time spent
        # in the current statement. Leave room for setup and rounding.
        expected = timeout - elapsed + (0.4 if first_command else 0)
        assert float(remaining[1]) == pytest.approx(expected, abs=0.2)
        assert f"GPTME_SHELL_TIMEOUT={timeout}s per command" in content
        assert "background: true" in content
        assert "no shell timeout" in content
        assert "this job's timeout is unchanged" in content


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
