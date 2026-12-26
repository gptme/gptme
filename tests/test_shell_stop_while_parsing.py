"""A Stop that lands while the next shell call is still being parsed."""

import contextlib
import os
import threading
from collections.abc import Iterator
from pathlib import Path

import pytest

import gptme.tools.shell as shell_module
from gptme.tools.shell import ShellSession, get_shell, set_shell


@pytest.fixture(autouse=True)
def _close_shell() -> Iterator[None]:
    yield
    get_shell().close()


def test_stop_while_parsing_spares_the_jobs_the_previous_call_started(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Call 1 starts `sleep ... &`, call 2 is stopped before its first statement.

    The keep set must be taken when call 2 begins, not left over from call 1's
    start, which does not list the job call 1 itself started.
    """
    shell = ShellSession(cwd=str(tmp_path))
    set_shell(shell)
    code, out, _ = shell.run("sleep 120 & echo $!", output=False)
    assert code == 0
    job = int(out.strip())

    parsing = threading.Event()
    release = threading.Event()
    real_split = shell_module.split_commands

    def slow_split(code: str) -> list[str]:
        parsing.set()
        assert release.wait(10)
        return real_split(code)

    monkeypatch.setattr(shell_module, "split_commands", slow_split)
    ran = tmp_path / "ran"
    worker = threading.Thread(
        target=shell.run, args=(f"touch {ran}; true",), kwargs={"output": False}
    )
    worker.start()
    try:
        assert parsing.wait(5)
        shell.interrupt_list()
        release.set()
        worker.join(10)
        assert not worker.is_alive()
        shell.restart_after_interrupt()

        assert not ran.exists()
        os.kill(job, 0)  # the earlier call's job is still there
    finally:
        release.set()
        with contextlib.suppress(OSError):
            os.kill(job, 9)
