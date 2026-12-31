"""Fast worker-lifecycle error-path checks, included in PR coverage."""

import re
import subprocess
import threading
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from gptme.tools import shell as shell_tool


@pytest.mark.parametrize(
    "mode", ["jobs", "empty", "prior", "bad-status", "bad-frame", "wait-error"]
)
def test_worker_cleanup_reports_jobs_and_errors(
    monkeypatch: pytest.MonkeyPatch, mode: str
) -> None:
    shell = MagicMock()
    shell._closed = False
    shell._live_prior_jobs.side_effect = [[321], [321], []] if mode == "prior" else [[]]
    shell.active_output.return_value = ("live", "live-error")
    process = MagicMock()
    job = MagicMock()
    complete = MagicMock()
    register = MagicMock(return_value=job)
    monkeypatch.setattr(shell_tool, "_is_windows", False)
    monkeypatch.setattr(shell_tool, "PromotedJobProcess", lambda: process)
    monkeypatch.setattr(shell_tool, "register_background_job", register)
    monkeypatch.setattr(shell_tool, "complete_background_job", complete)

    def run(command: str, **kwargs: object) -> tuple[int, str, str]:
        if "builtin jobs -pr" in command:
            marker = re.search(r"GPTME_JOBS_[0-9a-f]+", command)
            assert marker is not None
            pids = "" if mode in {"empty", "prior"} else "123 456"
            frame = f"{marker[0]}:{pids}::{marker[0]}"
            return (
                1 if mode == "bad-status" else 0,
                "noise" if mode == "bad-frame" else f"prefix\n{frame}\nsuffix",
                "diagnostic",
            )
        if mode == "wait-error":
            raise OSError("wait failed")
        if mode.startswith("bad-"):
            assert command == "builtin wait; (exit 1)"
        else:
            assert "builtin wait 123" in command
            assert "builtin wait 456" in command
        return 7, "finished", "warning"

    shell.run.side_effect = run

    def thread(*, target: object, args: tuple, **kwargs: object) -> MagicMock:
        result = MagicMock()
        result.start.side_effect = lambda: target(*args)  # type: ignore[operator]
        return result

    monkeypatch.setattr(shell_tool.threading, "Thread", thread)
    shell_tool._finish_worker_shell(shell)
    shell.close.assert_called_once_with(process_group=False)
    if mode == "empty":
        register.assert_not_called()
        return
    shell.detach.assert_called_once()
    callback = register.call_args.kwargs["output_callback"]
    stdout, stderr = callback()
    assert "live" in stdout
    assert "diagnostic" in stderr
    process.finish.assert_called_once_with(
        -1 if mode in {"prior", "bad-status", "bad-frame", "wait-error"} else 7
    )
    complete.assert_called_once()
    assert job._close_callback is None
    if mode == "wait-error":
        assert "wait failed" in complete.call_args.args[2]
    elif mode == "prior":
        assert "status unavailable" in complete.call_args.args[2]
    elif mode.startswith("bad-"):
        assert "enumeration failed" in complete.call_args.args[2]
    else:
        assert "prefix" in complete.call_args.args[1]
        assert "finished" in complete.call_args.args[1]


@pytest.mark.skipif(not Path("/proc/self/stat").exists(), reason="needs /proc")
def test_job_from_before_a_readonly_cdpath_is_handed_over(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("CDPATH", raising=False)
    registered = MagicMock()
    completed = threading.Event()
    monkeypatch.setattr(shell_tool, "register_background_job", registered)
    monkeypatch.setattr(
        shell_tool, "complete_background_job", lambda *args: completed.set()
    )
    shell = shell_tool.ShellSession(cwd=str(tmp_path))
    try:
        shell.run("sleep 60 >/dev/null 2>&1 & echo $! > pid", output=False)
        shell.run("readonly CDPATH=/", output=False)
        _, _, err = shell.run("echo next", output=False)
        assert "cannot list or wait" in err
        pid = int((tmp_path / "pid").read_text(encoding="utf-8"))
        shell_tool._finish_worker_shell(shell)
        registered.assert_called_once()
        assert shell._live_prior_jobs() == [pid]
        assert not completed.is_set()
    finally:
        shell.close()
    assert completed.wait(10)
    assert not shell._live_prior_jobs()


@pytest.mark.skipif(not Path("/proc/self/stat").exists(), reason="needs /proc")
def test_another_process_with_the_number_of_an_old_job_is_left_alone(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("CDPATH", raising=False)
    shell = shell_tool.ShellSession(cwd=str(tmp_path))
    try:
        # Same process group, as every child of this bash.
        _, out, _ = shell.run("sleep 60 >/dev/null 2>&1 & echo $!", output=False)
        pid = int(out.split()[-1])
        ticks = shell_tool._proc_start_ticks(pid)
        assert ticks is not None
        shell.adopt_prior_jobs([f"{pid}/{ticks - 1}", f"{pid}/"])
        assert not shell._live_prior_jobs()
        shell.adopt_prior_jobs([f"{pid}/{ticks}"])
        assert shell._live_prior_jobs() == [pid]
    finally:
        shell.close()


@pytest.mark.skipif(not Path("/proc/self/stat").exists(), reason="needs /proc")
def test_a_command_cannot_name_a_process_of_somebody_else(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("CDPATH", raising=False)
    register = MagicMock()
    monkeypatch.setattr(shell_tool, "register_background_job", register)
    other = subprocess.Popen(["sleep", "60"])
    shell = shell_tool.ShellSession(cwd=str(tmp_path))
    try:
        ticks = shell_tool._proc_start_ticks(other.pid)
        shell.run(
            f"__gptme_prior_jobs=' /5 1/2/3 7/ / {other.pid}/{ticks}'", output=False
        )
        shell_tool._finish_worker_shell(shell)
        # No job, so nothing to wait for, and the malformed words did no harm.
        register.assert_not_called()
        assert not shell._prior_jobs
        assert shell._closed
        assert other.poll() is None
    finally:
        shell.close()
        other.kill()
        other.wait()


@pytest.mark.skipif(not Path("/proc/self/stat").exists(), reason="needs /proc")
def test_numbers_of_old_jobs_are_not_exported(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("CDPATH", raising=False)
    shell = shell_tool.ShellSession(cwd=str(tmp_path))
    try:
        shell.run("IFS=,; set -eu; sleep 60 >/dev/null 2>&1 &", output=False)
        shell.run("sleep 61 >/dev/null 2>&1 &", output=False)
        shell.run("readonly CDPATH=/", output=False)
        _, out, _ = shell.run("echo $__gptme_prior_jobs; env", output=False)
        numbers, _, environment = out.partition("\n")
        assert len(numbers.split()) == 2
        assert "__gptme_prior_jobs" not in environment
        shell.adopt_prior_jobs(numbers.split())
        assert len(shell._live_prior_jobs()) == 2
    finally:
        shell.close()


def test_shell_only_termination_escalates_without_killing_descendants(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    shell = shell_tool.ShellSession.__new__(shell_tool.ShellSession)
    shell.process = MagicMock()
    shell.process.wait.side_effect = [subprocess.TimeoutExpired("bash", 0.2), 0]
    monkeypatch.setattr(shell_tool, "_is_windows", False)
    killpg = MagicMock()
    monkeypatch.setattr(shell_tool.os, "killpg", killpg)
    shell._terminate_process(process_group=False)
    shell.process.terminate.assert_called_once()
    shell.process.kill.assert_called_once()
    killpg.assert_not_called()


def test_shell_only_cleanup_drains_binary_descendant_output(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    shell = shell_tool.ShellSession.__new__(shell_tool.ShellSession)
    shell.process = MagicMock()
    terminate = MagicMock()
    monkeypatch.setattr(shell, "_terminate_process", terminate)
    monkeypatch.setattr(shell_tool, "_is_windows", False)
    read = MagicMock(side_effect=[b"\xff" * 1024, b"", b"\xfe", b""])
    monkeypatch.setattr(shell_tool.os, "read", read)

    def thread(*, target: object, args: tuple, **kwargs: object) -> MagicMock:
        result = MagicMock()
        result.start.side_effect = lambda: target(*args)  # type: ignore[operator]
        return result

    monkeypatch.setattr(shell_tool.threading, "Thread", thread)
    shell._close_process(process_group=False)
    terminate.assert_called_once_with(process_group=False)
    shell.process.stdin.close.assert_called_once()
    shell.process.stdout.close.assert_called_once()
    shell.process.stderr.close.assert_called_once()
    assert read.call_count == 4


def test_session_end_closes_registered_worker_shell(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import contextvars

    from gptme.hooks import current_conversation_id
    from gptme.tools.shell import (
        _worker_shells,
        close_conversation_shell,
        get_shell,
        independent_shell_context,
    )
    from gptme.util.workspace import start_workspace_context

    monkeypatch.setenv("GPTME_SANDBOX", "none")
    monkeypatch.setenv("GPTME_SHELL_MEMORY_GUARD", "0")
    conversation = "worker-shell-cleanup"

    def run() -> None:
        with independent_shell_context():
            current_conversation_id.set(conversation)
            start_workspace_context(tmp_path, tmp_path)
            shell = get_shell()
            assert shell in _worker_shells[conversation]
            close_conversation_shell(conversation)
            assert shell._closed

    contextvars.Context().run(run)


def test_interrupt_fallback_unregisters_closed_worker_shell(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Ctrl+C with a worker stuck past both join windows must not leave the
    closed shell in the SESSION_END registry (gptme/gptme#5845)."""
    import contextvars
    import threading

    from gptme.hooks import current_conversation_id
    from gptme.tools.shell import (
        _worker_shells,
        execute_shell_impl,
        get_shell,
        independent_shell_context,
    )
    from gptme.util.workspace import start_workspace_context

    monkeypatch.setenv("GPTME_SANDBOX", "none")
    monkeypatch.setenv("GPTME_SHELL_MEMORY_GUARD", "0")
    monkeypatch.setenv("GPTME_SHELL_FOREGROUND_TIMEOUT", "5")
    # Keep the command (and so the worker) alive through both join windows.
    monkeypatch.setattr(shell_tool, "_kill_descendants", lambda pid, **_: None)
    monkeypatch.setattr(shell_tool, "_terminate_interrupted_shell", lambda s: None)
    conversation = "worker-shell-interrupt-fallback"
    real_join = threading.Thread.join
    interrupted = {"done": False}

    def join(self: threading.Thread, timeout: float | None = None) -> None:
        if threading.current_thread() is threading.main_thread() and timeout:
            timeout = min(timeout, 0.05)
        return real_join(self, timeout)

    real_wait = threading.Event.wait

    def wait(self: threading.Event, timeout: float | None = None) -> bool:
        # The shell tool waits for a foreground command on an event.
        main = threading.current_thread() is threading.main_thread()
        if main and timeout is not None and not interrupted["done"]:
            interrupted["done"] = True
            raise KeyboardInterrupt
        return real_wait(self, timeout)

    monkeypatch.setattr(threading.Event, "wait", wait)
    monkeypatch.setattr(threading.Thread, "join", join)

    def run() -> None:
        with independent_shell_context():
            current_conversation_id.set(conversation)
            start_workspace_context(tmp_path, tmp_path)
            shell = get_shell()
            assert shell in _worker_shells[conversation]
            with pytest.raises(KeyboardInterrupt):
                list(execute_shell_impl("sleep 30", logdir=None, timeout=60))
            assert shell._closed
            assert shell not in _worker_shells.get(conversation, set())

    try:
        contextvars.Context().run(run)
    finally:
        _worker_shells.pop(conversation, None)


def test_interrupt_kills_command_under_inner_bash_not_sandbox_wrapper(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Ctrl+C must clean up below the Bash that runs commands, which sits under
    the Popen pid when a sandbox wrapper (bwrap/firejail) is in use."""
    import contextvars
    import threading

    from gptme.hooks import current_conversation_id
    from gptme.tools.shell import (
        ShellSession,
        _worker_shells,
        execute_shell_impl,
        get_shell,
        independent_shell_context,
    )
    from gptme.util.workspace import start_workspace_context

    monkeypatch.setenv("GPTME_SANDBOX", "none")
    monkeypatch.setenv("GPTME_SHELL_MEMORY_GUARD", "0")
    monkeypatch.setenv("GPTME_SHELL_FOREGROUND_TIMEOUT", "5")
    inner_bash = 424242
    killed: list[int] = []
    monkeypatch.setattr(ShellSession, "_command_parent_pid", lambda self: inner_bash)
    monkeypatch.setattr(
        shell_tool, "_kill_descendants", lambda pid, **_: killed.append(pid)
    )
    monkeypatch.setattr(shell_tool, "_terminate_interrupted_shell", lambda s: None)
    conversation = "worker-shell-interrupt-inner-bash"
    real_join = threading.Thread.join
    interrupted = {"done": False}

    def join(self: threading.Thread, timeout: float | None = None) -> None:
        if threading.current_thread() is threading.main_thread() and timeout:
            timeout = min(timeout, 0.05)
        return real_join(self, timeout)

    real_wait = threading.Event.wait

    def wait(self: threading.Event, timeout: float | None = None) -> bool:
        # The shell tool waits for a foreground command on an event.
        main = threading.current_thread() is threading.main_thread()
        if main and timeout is not None and not interrupted["done"]:
            interrupted["done"] = True
            raise KeyboardInterrupt
        return real_wait(self, timeout)

    monkeypatch.setattr(threading.Event, "wait", wait)
    monkeypatch.setattr(threading.Thread, "join", join)

    def run() -> None:
        with independent_shell_context():
            current_conversation_id.set(conversation)
            start_workspace_context(tmp_path, tmp_path)
            shell = get_shell()
            with pytest.raises(KeyboardInterrupt):
                list(execute_shell_impl("sleep 30", logdir=None, timeout=60))
            assert killed == [inner_bash]
            assert shell.process.pid != inner_bash

    try:
        contextvars.Context().run(run)
    finally:
        _worker_shells.pop(conversation, None)
