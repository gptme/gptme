"""Persistent-shell death and restart semantics.

Every way the persistent bash can die (``exit``, ``exec``, ``kill -9 $$``,
``set -e`` + failure, closing its stdout, an external kill, a command timeout)
must:

* return promptly instead of spinning on the closed pipe until the timeout,
* restart the shell with the working directory and exported variables
  restored from the snapshot taken after the last completed command,
* queue a note that the tool response shows the model,
* never re-run the command that killed the shell (it may have executed).

Simple command timeouts retain Bash. Compound timeouts discard pending control flow.
"""

import os
import shlex
import signal
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, call

import pytest

import gptme.tools.shell as shell_module
import gptme.tools.shell_process as shell_process
from gptme.tools.shell import ShellSession, execute_shell_impl, get_shell, set_shell

pytestmark = pytest.mark.skipif(
    sys.platform == "win32", reason="POSIX process semantics"
)


@pytest.fixture
def shell(tmp_path):
    sh = ShellSession()
    sh.run(f"cd {tmp_path} && export RESTART_MARKER=alive", output=False)
    yield sh
    sh.close()


def _state(sh: ShellSession) -> tuple[str, str, int]:
    rc, out, _ = sh.run("echo $PWD $RESTART_MARKER", output=False)
    assert rc == 0
    cwd, _, marker = out.strip().partition(" ")
    return cwd, marker, sh.process.pid


@pytest.mark.slow
@pytest.mark.parametrize(
    ("cmd", "expected_rc"),
    [
        ("exit 3", 3),
        ("exec true", 0),
        ("kill -9 $$", -signal.SIGKILL),
        ("kill -- -$$", -signal.SIGTERM),
        ("set -e; false", 1),
    ],
)
def test_shell_death_restarts_and_restores_state(shell, tmp_path, cmd, expected_rc):
    old_pid = shell.process.pid
    start = time.monotonic()
    rc, _, _ = shell.run(cmd, output=False)  # no timeout: must not spin
    assert time.monotonic() - start < 6.0
    assert rc == expected_rc

    cwd, marker, pid = _state(shell)
    assert pid != old_pid
    assert cwd == str(tmp_path)
    assert marker == "alive"

    notice = shell.consume_restart_notice()
    assert notice and "fresh shell" in notice
    assert "restored from a snapshot" in notice
    assert shell.consume_restart_notice() is None


@pytest.mark.slow
def test_stdout_closed_but_shell_alive_is_restarted(shell, tmp_path):
    """``exec 1>&-; echo`` leaves bash alive but mute: restart instead of wedging."""
    old_pid = shell.process.pid
    start = time.monotonic()
    rc, _, _ = shell.run("exec 1>&-; echo hi", output=False, timeout=30)
    assert time.monotonic() - start < 8.0
    assert rc != 0
    cwd, marker, pid = _state(shell)
    assert (pid != old_pid, cwd, marker) == (True, str(tmp_path), "alive")


@pytest.mark.slow
def test_closed_pipe_preserves_existing_restart_notice(shell):
    """Two shell deaths before notice consumption must both reach the model."""
    os.kill(shell.process.pid, signal.SIGKILL)
    shell.process.wait(timeout=5)

    shell.run("exec 1>&-", output=False, timeout=30)

    notice = shell.consume_restart_notice()
    assert notice
    assert "before this command" in notice
    assert "during this command" in notice
    assert notice.index("before this command") < notice.index("during this command")


@pytest.mark.slow
def test_killed_between_commands_restarts_before_next_command(shell, tmp_path):
    """External kill (OOM killer, registry close from another thread)."""
    os.kill(shell.process.pid, signal.SIGKILL)
    shell.process.wait(timeout=5)

    rc, out, _ = shell.run("echo alive-again", output=False)
    assert (rc, out.strip()) == (0, "alive-again")
    notice = shell.consume_restart_notice()
    assert notice and "before this command" in notice
    assert _state(shell)[:2] == (str(tmp_path), "alive")


def test_explicitly_closed_shell_stays_closed(shell):
    """SESSION_END cleanup must not be undone by a stale ContextVar reference."""
    shell.close()
    previous = shell.process
    shell.restart()
    assert shell.process is previous
    with pytest.raises(RuntimeError, match="Shell session is closed"):
        shell.run("echo back", output=False)


def test_close_racing_with_eof_does_not_restart_shell(shell):
    """SESSION_END must win when an active read sees the pipes close."""
    command_started = threading.Event()
    run_finished = threading.Event()

    def run_command():
        command_started.set()
        try:
            shell.run("sleep 30", output=False)
        finally:
            run_finished.set()

    thread = threading.Thread(target=run_command)
    thread.start()
    assert command_started.wait(timeout=1)
    time.sleep(0.1)

    shell.close()
    thread.join(timeout=5)

    assert run_finished.is_set()
    assert shell._closed
    assert shell.process.poll() is not None


@pytest.mark.parametrize("list_timeout", [False, True])
def test_close_during_restart_is_terminal(
    list_timeout: bool,
    shell: ShellSession,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A cancellation between recovery cleanup and spawn must prevent revival."""
    entered, release = threading.Event(), threading.Event()
    original_init = shell._init
    errors: list[str] = []
    marker = tmp_path / "must-not-run"

    def paused_init() -> None:
        entered.set()
        assert release.wait(5)
        original_init()

    def run_commands() -> None:
        try:
            if list_timeout:
                shell._abort_timed_out_list(None)
                return
            shell.run(
                f"exit 0\nprintf revived > {shlex.quote(str(marker))}", output=False
            )
        except RuntimeError as error:
            errors.append(str(error))

    monkeypatch.setattr(shell, "_init", paused_init)
    worker = threading.Thread(target=run_commands)
    worker.start()
    try:
        assert entered.wait(5)
        shell.close()
    finally:
        release.set()
        worker.join(5)
    assert not worker.is_alive()
    assert shell._closed
    assert shell.process.poll() is not None
    assert not marker.exists()
    assert errors == ["Shell session is closed"]


@pytest.mark.slow
@pytest.mark.skipif(not Path("/proc").is_dir(), reason="requires procfs")
def test_close_on_first_unlock_after_timeout(
    shell: ShellSession, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Deliver SESSION_END as soon as the timeout path releases its lock."""
    from collections.abc import Iterator
    from contextlib import contextmanager

    status, out, _ = shell.run("(trap '' TERM; sleep 60 & echo $!)", output=False)
    assert status == 0
    pid = int(out)
    lock = shell._lifecycle_lock

    @contextmanager
    def close_on_unlock() -> Iterator[None]:
        with lock:
            yield
        monkeypatch.setattr(shell, "_lifecycle_lock", lock)
        shell.close()

    try:
        assert os.getpgid(pid) == shell.process.pid
        assert pid not in shell_module._snapshot_descendants(shell.process.pid)
        monkeypatch.setattr(shell, "_lifecycle_lock", close_on_unlock())
        shell._abort_timed_out_list(None)
        assert shell._closed
        for _ in range(100):
            if not _process_is_running(pid):
                break
            time.sleep(0.01)
        assert not _process_is_running(pid)
    finally:
        if _process_is_running(pid):
            os.kill(pid, signal.SIGKILL)


@pytest.mark.skipif(not Path("/proc").is_dir(), reason="requires procfs")
@pytest.mark.filterwarnings("error::pytest.PytestUnhandledThreadExceptionWarning")
def test_close_during_restart_with_live_writer(
    shell: ShellSession, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Pause a drain between reads while SESSION_END closes the old shell."""
    status, out, _ = shell.run(
        "(while [ ! -e start ]; do sleep 0.05; done; "
        "while :; do echo writing; sleep 0.05; done) & echo $!",
        output=False,
    )
    assert status == 0
    pid = int(out)
    protected = shell_module._snapshot_descendants(shell.process.pid)
    assert pid in protected
    pipe = shell.process.stdout
    assert pipe is not None
    fd = pipe.fileno()
    reading, release = threading.Event(), threading.Event()
    reader: list[threading.Thread] = []
    read = os.read

    def pause_read(number: int, size: int) -> bytes:
        data = read(number, size)
        if number == fd and data and not reading.is_set():
            reader.append(threading.current_thread())
            reading.set()
            assert release.wait(5)
        return data

    def close_during_setup() -> None:
        (tmp_path / "start").touch()
        assert reading.wait(5)
        shell.close()
        assert not pipe.closed

    monkeypatch.setattr(os, "read", pause_read)
    monkeypatch.setattr(shell, "_init", close_during_setup)
    try:
        shell._abort_timed_out_list(protected)
    finally:
        release.set()
        for thread in reader:
            thread.join(5)
    assert pipe.closed
    assert shell.consume_restart_notice() is None


@pytest.mark.skipif(not Path("/proc").is_dir(), reason="requires procfs")
@pytest.mark.parametrize("failed_init", [False, True])
@pytest.mark.filterwarnings("error::pytest.PytestUnhandledThreadExceptionWarning")
def test_draining_group_cleanup(
    shell: ShellSession, monkeypatch: pytest.MonkeyPatch, failed_init: bool
) -> None:
    """A reparented writer shares the old group but escapes the PID snapshot."""
    status, out, _ = shell.run("(sleep 60 & echo $!)", output=False)
    assert status == 0
    pid = int(out)
    original_init = shell._init

    def interrupt_setup() -> None:
        assert _process_is_running(pid)
        if failed_init:
            raise OSError("setup failed")
        shell.close()

    try:
        assert os.getpgid(pid) == shell.process.pid
        protected = shell_module._snapshot_descendants(shell.process.pid)
        assert pid not in protected
        monkeypatch.setattr(shell, "_init", interrupt_setup)
        if failed_init:
            with pytest.raises(OSError, match="setup failed"):
                shell._abort_timed_out_list(protected)
            monkeypatch.setattr(shell, "_init", original_init)
            shell.restart()
        else:
            shell._abort_timed_out_list(protected)
        for _ in range(100):
            if not _process_is_running(pid):
                break
            time.sleep(0.01)
        assert not _process_is_running(pid)
    finally:
        if _process_is_running(pid):
            os.kill(pid, signal.SIGKILL)


@pytest.mark.skipif(not Path("/proc").is_dir(), reason="requires procfs")
@pytest.mark.filterwarnings("error::pytest.PytestUnhandledThreadExceptionWarning")
@pytest.mark.parametrize("during_setup", [True, False])
def test_draining_group_after_spawn(
    shell: ShellSession, monkeypatch: pytest.MonkeyPatch, during_setup: bool
) -> None:
    old_pid = shell.process.pid
    status, out, _ = shell.run("(sleep 60 & echo $!)", output=False)
    assert status == 0
    pid = int(out)
    entered = threading.Event()
    release = threading.Event()
    original_run = shell._run

    def pause_setup(*args, **kwargs):
        entered.set()
        assert release.wait(5)
        return original_run(*args, **kwargs)

    def restart() -> None:
        try:
            shell._abort_timed_out_list(None)
        except RuntimeError as exc:
            assert str(exc) == "Shell session is closed"

    if during_setup:
        monkeypatch.setattr(shell, "_run", pause_setup)
    worker = threading.Thread(target=restart)
    worker.start()
    try:
        if during_setup:
            assert entered.wait(5)
        else:
            worker.join(5)
            assert not worker.is_alive()
        assert shell.process.pid != old_pid
        assert os.getpgid(pid) == old_pid
        assert _process_is_running(pid)
        shell.close()
        for _ in range(100):
            if not _process_is_running(pid):
                break
            time.sleep(0.01)
        assert not _process_is_running(pid)
    finally:
        release.set()
        worker.join(5)
        if _process_is_running(pid):
            os.kill(pid, signal.SIGKILL)


@pytest.mark.parametrize("probe_error", [None, PermissionError])
def test_draining_group_skips_reused_pid(
    monkeypatch: pytest.MonkeyPatch, probe_error: type[OSError] | None
) -> None:
    shell = ShellSession.__new__(ShellSession)
    shell.process = Mock(pid=123)
    shell._draining_pipes = True
    shell._prior_pgids = {123}
    probe = Mock(side_effect=probe_error)
    killpg = Mock()
    monkeypatch.setattr(os, "kill", probe)
    monkeypatch.setattr(os, "killpg", killpg)
    shell._close_process()
    killpg.assert_not_called()
    probe.assert_called_once_with(123, 0)


@pytest.mark.parametrize("error", [ProcessLookupError, PermissionError])
def test_draining_group_unavailable(
    monkeypatch: pytest.MonkeyPatch, error: type[OSError]
) -> None:
    shell = ShellSession.__new__(ShellSession)
    shell.process = Mock(pid=123)
    shell._draining_pipes = True
    shell._prior_pgids = {123}
    monkeypatch.setattr(os, "kill", Mock(side_effect=ProcessLookupError))
    killpg = Mock(side_effect=error)
    monkeypatch.setattr(os, "killpg", killpg)
    shell._close_process(process_group=False)
    killpg.assert_not_called()
    shell._close_process()
    killpg.assert_called_once_with(123, signal.SIGKILL)
    shell.process.stdout.close.assert_not_called()
    shell.process.stderr.close.assert_not_called()


@pytest.mark.slow
def test_command_that_kills_shell_is_not_rerun(shell, tmp_path):
    marker = tmp_path / "ran"
    rc, _, _ = shell.run(f"{{ echo x >> {marker}; kill -9 $$; }}", output=False)
    assert rc == -signal.SIGKILL
    shell.run("true", output=False)
    assert marker.read_text() == "x\n"


@pytest.mark.slow
def test_broken_pipe_zero_bytes_retries_command(shell, tmp_path, monkeypatch):
    """EPIPE before any bytes landed: the command was never received, retry once."""
    marker = tmp_path / "ran"
    orig_write = os.write
    stdin_fd = shell.process.stdin.fileno()
    raised = {"done": False}

    def write_fd(fd, data):
        if fd == stdin_fd and not raised["done"]:
            raised["done"] = True
            raise BrokenPipeError
        return orig_write(fd, data)

    monkeypatch.setattr(os, "write", write_fd)
    rc, _, _ = shell.run(f"echo x >> {marker}", output=False)
    assert rc == 0
    assert marker.read_text() == "x\n"
    notice = shell.consume_restart_notice()
    assert notice and "before this command was received" in notice
    assert shell.run("echo ok", output=False)[1].strip() == "ok"


@pytest.mark.slow
@pytest.mark.parametrize("cut", [1, 37, -1])
def test_broken_pipe_partial_write_is_not_retried(shell, tmp_path, monkeypatch, cut):
    """EPIPE mid-payload must not re-send: the statement may have run.

    Tests the no-retry invariant directly: after BrokenPipeError fires on the
    second write (the rest of the shell protocol), the command bytes must never
    be re-sent to the restarted shell's stdin. With the quoted eval transport,
    bash is still parsing the argument at this point; the recovery path remains
    conservative about any partial delivery.

    Whether bash actually executed the delivered command before being restarted
    is inherently racy (bash scheduling), so the assertion watches stdin writes
    after the restart rather than depending on a marker file.
    """
    marker = tmp_path / "must-not-replay"
    command = f"printf '%s\\n' \"it's quoted\" >> {shlex.quote(str(marker))}"
    # This stable token survives shell quoting, unlike the complete command.
    cmd_bytes = b"must-not-replay"
    orig_write = os.write
    stdin_fd = shell.process.stdin.fileno()
    state: dict = {
        "partial": False,
        "raised": False,
        "retried": False,
        "post_epipe": bytearray(),
    }

    def _is_shell_stdin(fd: int) -> bool:
        # The restarted shell gets a fresh stdin pipe; descriptor-number reuse
        # is an implementation detail, so compare against the *current* stdin
        # rather than the fd captured at setup. Otherwise a retry delivered on
        # a different fd would be missed and this test would pass vacuously.
        stdin = shell.process.stdin
        return bool(stdin) and not stdin.closed and fd == stdin.fileno()

    def write_fd(fd, data):
        # Cut inside the envelope prefix, the quoted block, or immediately
        # before the terminating newline. No raw-command substring assumptions.
        if fd == stdin_fd and not state["partial"]:
            state["partial"] = True
            # The line before the block resets CDPATH.
            start = data.index(b"builtin eval -- ")
            assert data.endswith(b" </dev/null\n")
            end = start + cut if cut > 0 else len(data) + cut
            return orig_write(fd, data[:end])
        # Second write: simulate mid-payload EPIPE.
        if fd == stdin_fd and not state["raised"]:
            state["raised"] = True
            raise BrokenPipeError
        # After the restart: accumulate all stdin writes into a buffer so that
        # a retry delivered in chunks (across multiple os.write calls) is still
        # detected. A per-write substring check would miss such cases.
        if state["raised"] and _is_shell_stdin(fd):
            state["post_epipe"] += data
            if cmd_bytes in state["post_epipe"]:
                state["retried"] = True
        return orig_write(fd, data)

    monkeypatch.setattr(os, "write", write_fd)
    shell.run(command, output=False)
    assert state["partial"], (
        "write_fd never delivered the command — test is misconfigured"
    )
    assert state["raised"], (
        "BrokenPipeError was never triggered — test is misconfigured"
    )
    # The no-retry invariant: the command must not be re-sent after EPIPE.
    assert not state["retried"], (
        "command was re-sent to the restarted shell (retry bug)"
    )
    notice = shell.consume_restart_notice()
    assert notice and "during this command" in notice
    assert shell.run("echo ok", output=False)[1].strip() == "ok"


@pytest.mark.parametrize(
    "command",
    [
        "echo 'a;b'",
        "echo a\\;b",
        "echo ok; # comment",
        "sleep 30 | cat",
        "cat <<EOF\na;b\nEOF",
        "bash -c 'sleep 30; echo later'",
    ],
)
def test_non_list_semicolons(command: str) -> None:
    assert not shell_module._restart_on_timeout(command)


def test_close_checks_old_job_identity(monkeypatch: pytest.MonkeyPatch) -> None:
    shell = ShellSession.__new__(ShellSession)
    shell._lifecycle_lock = threading.RLock()
    shell._closed = False
    shell._prior_jobs = {200: 1, 201: 2, 202: 3, 203: 4}
    monkeypatch.setattr(
        Path,
        "read_text",
        Mock(side_effect=["(job) S", "(job) S", "(job) Z", FileNotFoundError()]),
    )
    monkeypatch.setattr(shell_module, "_proc_start_ticks", Mock(side_effect=[1, 99, 1]))
    cleanup = Mock()
    kill = Mock()
    monkeypatch.setattr(shell_module, "_kill_descendants", cleanup)
    monkeypatch.setattr(shell_module.os, "kill", kill)
    monkeypatch.setattr(shell, "_close_process", Mock())
    shell.close()
    cleanup.assert_called_once_with(200)
    kill.assert_called_once_with(200, signal.SIGKILL)


@pytest.mark.parametrize("gone", [False, True])
def test_list_timeout_stops_interpreter_before_child_cleanup(
    monkeypatch: pytest.MonkeyPatch, gone: bool
) -> None:
    shell = ShellSession.__new__(ShellSession)
    shell._lifecycle_lock = threading.RLock()
    shell._closed = False
    shell._prior_jobs = {}
    shell.process = Mock(pid=100)
    events = Mock()
    if gone:
        events.signal.side_effect = ProcessLookupError
    monkeypatch.setattr(shell_module.os, "kill", events.signal)
    monkeypatch.setattr(shell_module, "_kill_descendants", events.cleanup)
    monkeypatch.setattr(shell, "_retire_process", events.retire)
    monkeypatch.setattr(shell, "_start_replacement", events.restart)
    monkeypatch.setattr(shell_module.time, "time", lambda: 10.0)
    result = shell._read_output_unix(
        "sleep 30; touch marker",
        False,
        ["partial"],
        ["err"],
        None,
        True,
        "START_1",
        "END_1",
        8.0,
        1.0,
        protected_pids={200: 123},
    )
    assert result == (-124, "partial", "err")
    expected = [call.signal(100, signal.SIGSTOP)]
    if not gone:
        expected.extend(
            [call.cleanup(100, keep={200: 123}), call.signal(100, signal.SIGKILL)]
        )
    assert events.mock_calls == [
        *expected,
        call.retire(preserve_jobs=True),
        call.restart(),
    ]
    notice = shell.consume_restart_notice() or ""
    assert "shell options, traps and umask" in notice
    shell._closed = True
    shell._abort_timed_out_list(None)
    events.restart.assert_called_once()


def test_list_timeout_keeps_output_when_replacement_cannot_start(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A replacement shell that fails to start must not discard the output."""
    shell = ShellSession.__new__(ShellSession)
    shell._lifecycle_lock = threading.RLock()
    shell._closed = False
    shell._starting = False
    shell._prior_jobs = {}
    shell.process = Mock(pid=100)
    monkeypatch.setattr(shell_module.os, "kill", Mock())
    monkeypatch.setattr(shell_module, "_kill_descendants", Mock())
    monkeypatch.setattr(shell, "_retire_process", Mock())
    monkeypatch.setattr(
        shell, "_start_replacement", Mock(side_effect=FileNotFoundError("no bash"))
    )
    monkeypatch.setattr(shell_module.time, "time", lambda: 10.0)
    rc, stdout, stderr = shell._read_output_unix(
        "sleep 30; touch marker",
        False,
        ["partial"],
        ["err"],
        None,
        True,
        "START_1",
        "END_1",
        8.0,
        1.0,
    )
    assert (rc, stdout) == (-124, "partial")
    assert stderr.startswith("err")
    assert "A fresh shell could not be started: no bash" in stderr
    # No replacement started, so do not claim that Bash restarted.
    assert shell.consume_restart_notice() is None


@pytest.mark.slow
@pytest.mark.parametrize(
    "command",
    [
        "sleep 30; touch marker",
        "{ sleep 30; touch marker; }",
        "sleep 30 || touch marker",
        "{\nsleep 30\ntouch marker\n}",
        "for i in 1; do\nsleep 30\ntouch marker\ndone",
        "for i in 1 2; do sleep 30; done",
        "f() { sleep 30; touch marker; }; f",
        "while :; do sleep 30; touch marker; break; done",
    ],
)
def test_timeout_stops_list(shell: ShellSession, tmp_path: Path, command: str) -> None:
    rc, _, _ = shell.run(command, output=False, timeout=0.5)
    assert rc == -124
    assert not (tmp_path / "marker").exists()
    assert "list timed out" in (shell.consume_restart_notice() or "")
    assert _state(shell)[:2] == (str(tmp_path), "alive")


@pytest.mark.slow
@pytest.mark.skipif(not Path("/proc").is_dir(), reason="requires procfs")
def test_list_timeout_preserves_previous_job(
    shell: ShellSession, tmp_path: Path
) -> None:
    rc, out, _ = shell.run("sleep 60 >/dev/null 2>&1 & echo $!", output=False)
    assert rc == 0
    job = int(out)
    try:
        rc, _, _ = shell.run("sleep 30; touch marker", output=False, timeout=0.5)
        assert rc == -124
        assert _process_is_running(job)
        shell.close()
        for _ in range(100):
            if not _process_is_running(job):
                break
            time.sleep(0.01)
        assert not _process_is_running(job)
        assert not (tmp_path / "marker").exists()
    finally:
        if _process_is_running(job):
            os.kill(job, signal.SIGTERM)


@pytest.mark.slow
def test_timeout_kills_command_but_keeps_shell(shell, tmp_path):
    pid = shell.process.pid
    start = time.monotonic()
    rc, _, _ = shell.run("sleep 30", output=False, timeout=1.0)
    assert time.monotonic() - start < 5.0
    assert rc == -124
    assert shell.process.pid == pid
    assert shell.process.poll() is None
    assert _state(shell) == (str(tmp_path), "alive", pid)
    assert shell.consume_restart_notice() is None


@pytest.mark.slow
def test_timeout_kills_grandchildren_and_term_ignoring_children(shell, tmp_path):
    # Use a unique sleep duration so pgrep doesn't match concurrent parallel test
    # workers that also use `sleep 30` (pytest-xdist runs up to 16 workers; other
    # test files start `sleep 30` processes that would cause a false count).
    pid = shell.process.pid
    rc, _, _ = shell.run(
        "bash -c 'trap \"\" TERM; (sleep 7979); sleep 7979'", output=False, timeout=1.0
    )
    assert rc == -124
    assert shell.process.pid == pid
    rc, out, _ = shell.run("pgrep -f 'sleep 7979$' | wc -l", output=False)
    assert out.strip() == "0"


def test_timeout_signals_only_unprotected_descendants(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    children = {100: [200, 300], 200: [201], 201: [202], 300: [301]}
    signals: list[tuple[int, int]] = []

    def advance_process_tree(_seconds: float) -> None:
        # Both jobs spawn a child between SIGTERM and SIGKILL.
        children[202] = [203]
        children[300].append(302)

    monkeypatch.setattr(shell_process, "_child_pids", lambda pid: children.get(pid, []))
    monkeypatch.setattr(
        shell_module.os, "kill", lambda pid, sig: signals.append((pid, sig))
    )
    monkeypatch.setattr(shell_module.time, "sleep", advance_process_tree)

    shell_module._kill_descendants(100, keep={200: None, 201: None, 400: None})

    assert signals == [
        (300, signal.SIGTERM),
        (301, signal.SIGTERM),
        (300, signal.SIGKILL),
        (301, signal.SIGKILL),
        (302, signal.SIGKILL),
    ]


@pytest.mark.parametrize("advancing", [False, True], ids=["waiting", "advancing"])
def test_unix_timeout_retries_cleanup_before_returning(
    monkeypatch: pytest.MonkeyPatch, advancing: bool
) -> None:
    shell = ShellSession.__new__(ShellSession)
    shell.process = Mock(pid=100)
    shell.stdout_fd, shell.stderr_fd = 101, 102
    shell._cleared_processes = set()
    shell.delimiter = "END"
    restart = Mock()
    monkeypatch.setattr(shell, "_restart_after_death", restart)

    now = 10.0
    signals: list[tuple[float, int, int]] = []

    def child_pids(pid: int) -> list[int]:
        if pid != 100:
            return []
        if advancing:
            return [200, 300 if now < 12.0 else 301]
        return [200]

    def wait_readable(fds: list[int], _timeout: float | None) -> list[int]:
        nonlocal now
        if fds == [shell.stderr_fd]:
            return []  # Nothing left to drain after the delimiter.
        now += 1
        return [shell.stdout_fd] if now == 13.0 else []

    fake_time = SimpleNamespace(
        time=lambda: now, monotonic=lambda: now, sleep=lambda _: None
    )
    monkeypatch.setattr(shell_module, "time", fake_time)
    monkeypatch.setattr(shell_process, "time", fake_time)
    monkeypatch.setattr(shell_process, "_child_pids", child_pids)
    monkeypatch.setattr(
        shell_module.os, "kill", lambda pid, sig: signals.append((now, pid, sig))
    )
    monkeypatch.setattr(shell_module, "_wait_readable", wait_readable)
    monkeypatch.setattr(shell_module.os, "read", lambda *_: b"ReturnCode:137 END_1\n")

    result = shell._read_output_unix(
        "unused",
        False,
        [],
        [],
        None,
        True,
        "START_1",
        "END_1",
        8.0,
        1.0,
        protected_pids={200: None},
    )

    assert result == (-124, "", "")
    restart.assert_not_called()
    retry_targets = [
        (12.0, 301 if advancing else 200, signal.SIGTERM),
        (12.0, 301 if advancing else 200, signal.SIGKILL),
    ]
    assert (
        signals
        == (
            [(10.0, 300, signal.SIGTERM), (10.0, 300, signal.SIGKILL)]
            if advancing
            else []
        )
        + retry_targets
    )


@pytest.mark.parametrize("replaced", [False, True], ids=["same-shell", "new-shell"])
def test_shell_run_shares_prior_job_snapshot_across_lines(
    monkeypatch: pytest.MonkeyPatch, replaced: bool
) -> None:
    shell = ShellSession.__new__(ShellSession)
    shell.process = Mock(pid=100)
    shell._echo_muted = False
    snapshot = Mock(return_value={200: None})

    def run_segment(*args: object, **kwargs: object) -> tuple[int, str, str]:
        if replaced:
            shell.process = Mock(pid=101)
        return 0, "", ""

    run = Mock(side_effect=run_segment)
    monkeypatch.setattr(shell_module, "_snapshot_descendants", snapshot)
    monkeypatch.setattr(shell, "_run", run)

    assert shell.run("first\nsecond", output=False, timeout=1) == (0, "", "")
    snapshot.assert_called_once_with(100)
    assert run.call_args_list == [
        call(
            "first",
            output=False,
            timeout=1,
            protected_pids={200: None},
            reset_errexit=True,
        ),
        call(
            "second",
            output=False,
            timeout=1,
            protected_pids=None if replaced else {200: None},
            reset_errexit=False,
        ),
    ]


def test_timeout_does_not_protect_a_reused_pid(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 200 is still the earlier job; 300 exited and its pid was reused.
    children = {100: [200, 300]}
    ticks = {200: 5, 300: 9}
    signals: list[tuple[int, int]] = []
    monkeypatch.setattr(shell_process, "_child_pids", lambda pid: children.get(pid, []))
    monkeypatch.setattr(shell_process, "_proc_start_ticks", ticks.get)
    monkeypatch.setattr(
        shell_module.os, "kill", lambda pid, sig: signals.append((pid, sig))
    )
    monkeypatch.setattr(shell_module.time, "sleep", lambda _: None)

    shell_module._kill_descendants(100, keep={200: 5, 300: 7})

    assert signals == [(300, signal.SIGTERM), (300, signal.SIGKILL)]


def _fake_procfs(monkeypatch: pytest.MonkeyPatch, present: bool) -> None:
    """Pin the procfs probe in ``_snapshot_descendants`` regardless of the host."""
    real_exists = Path.exists

    def exists(self: Path, *args, **kwargs) -> bool:
        if str(self) == "/proc/self/stat":
            return present
        return real_exists(self, *args, **kwargs)

    monkeypatch.setattr(shell_module.Path, "exists", exists)


@pytest.mark.parametrize(
    ("has_procfs", "expected"),
    [
        # 300 exited between listing and the stat read; with procfs its pid
        # must not stay trusted.
        (True, {200: 5}),
        # Without procfs no start time is ever readable, so every child is
        # kept unverified rather than dropped (the non-procfs fallback).
        (False, {200: 5, 300: None}),
    ],
    ids=["procfs", "no-procfs"],
)
def test_snapshot_drops_a_child_that_exited_before_its_start_time_was_read(
    monkeypatch: pytest.MonkeyPatch,
    has_procfs: bool,
    expected: dict[int, int | None],
) -> None:
    _fake_procfs(monkeypatch, has_procfs)
    monkeypatch.setattr(shell_process, "_descendant_pids", lambda pid: [200, 300])
    monkeypatch.setattr(shell_process, "_proc_start_ticks", {200: 5}.get)

    assert shell_module._snapshot_descendants(100) == expected


def test_unix_timeout_restarts_without_retry_when_no_child_is_visible(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Bash itself is stuck (e.g. a builtin loop): a retry has nothing to stop.
    shell = ShellSession.__new__(ShellSession)
    shell.process = Mock(pid=100)
    shell.process.poll.return_value = -9
    shell.stdout_fd, shell.stderr_fd = 101, 102
    restart = Mock()
    monkeypatch.setattr(shell, "_restart_after_death", restart)

    now = 10.0

    def wait_readable(_fds: list[int], _timeout: float | None) -> list[int]:
        nonlocal now
        now += 1
        return []

    fake_time = SimpleNamespace(
        time=lambda: now, monotonic=lambda: now, sleep=lambda _: None
    )
    monkeypatch.setattr(shell_module, "time", fake_time)
    monkeypatch.setattr(shell_process, "time", fake_time)
    monkeypatch.setattr(shell_process, "_child_pids", lambda _pid: [])
    monkeypatch.setattr(shell_module, "_wait_readable", wait_readable)
    monkeypatch.setattr(shell_module.os, "getpgid", lambda pid: pid)
    monkeypatch.setattr(shell_module.os, "killpg", Mock())

    result = shell._read_output_unix(
        "unused", False, [], [], None, True, "START_1", "END_1", 8.0, 1.0
    )

    assert result == (-124, "", "")
    restart.assert_called_once()
    # Timed out at 10.0; restarted at the first grace deadline, not 2s later.
    assert now == 12.0


def test_command_parent_pid_follows_sandbox_wrapper_chain(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    comms = {100: "bwrap", 101: "bwrap", 102: "bash", 103: "sleep"}
    children = {100: [101], 101: [102], 102: [103]}
    monkeypatch.setattr(shell_process, "_proc_comm", comms.get)
    monkeypatch.setattr(shell_process, "_child_pids", lambda pid: children.get(pid, []))

    assert shell_module._command_parent_pid(100) == 102
    assert shell_module._command_parent_pid(102) == 102
    # Ambiguous or unreadable chains fall back to the Popen pid.
    children[101] = [102, 104]
    assert shell_module._command_parent_pid(100) == 100
    assert shell_module._command_parent_pid(999) == 999

    shell = ShellSession.__new__(ShellSession)
    shell.process = Mock(pid=100)
    assert shell._command_parent_pid() == 100  # unwrapped: never walks
    children[101] = [102]
    shell._shell_wrapped, shell._command_parent = True, None
    assert shell._command_parent_pid() == 102
    children[101] = []  # cached for this process
    assert shell._command_parent_pid() == 102


def test_proc_comm_and_wrapper_chain_depth(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    if Path("/proc/self/comm").exists():
        assert shell_module._proc_comm(os.getpid())
    assert shell_module._proc_comm(2**30) is None
    # A wrapper chain deeper than the walk limit falls back to the Popen pid.
    monkeypatch.setattr(shell_process, "_proc_comm", lambda pid: "bwrap")
    monkeypatch.setattr(shell_process, "_child_pids", lambda pid: [pid + 1])
    assert shell_module._command_parent_pid(100) == 100


def test_kill_promoted_targets_inner_bash_under_sandbox(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, isolate_user_config: Path
) -> None:
    import gptme.config as config_module
    from gptme.tools.shell_background import (
        list_background_jobs,
        reset_background_jobs,
    )

    reset_background_jobs()
    shell = ShellSession(cwd=str(tmp_path))
    set_shell(shell)
    killed: list[int] = []
    inner_bash = 424242
    # The env var stays on the shared fixture monkeypatch: undoing it early is
    # harmless, and pytest restores it after every fixture has torn down.
    monkeypatch.setenv("GPTME_SHELL_FOREGROUND_TIMEOUT", "0.05")
    # Attribute patches go on a private MonkeyPatch. Undoing the shared one
    # before cleanup would also undo the autouse isolation fixtures (config
    # path, memory dirs, ...) while the promotion's publish thread still runs
    # (gptme/gptme#6238).
    with pytest.MonkeyPatch.context() as local:
        local.setattr(ShellSession, "_command_parent_pid", lambda self: inner_bash)
        local.setattr(shell_module, "_kill_descendants", killed.append)
        local.setattr(
            "gptme.tools.shell_background._current_log_dir",
            lambda: tmp_path / "log",
        )
        job = None
        try:
            messages = list(
                shell_module.execute_shell_impl("sleep 5", logdir=None, timeout=10)
            )
            assert "Promoted" in messages[-1].content
            job = list_background_jobs()[0]
            assert job.log_dir == tmp_path / "log"
            job.kill()
            assert killed == [inner_bash]
        finally:
            shell.close()
            reset_background_jobs()
            # Publishing ends by clearing the close callback. Wait for it while
            # the local patches still apply; it must not outlive this test.
            deadline = time.monotonic() + 10
            while job is not None and job._close_callback is not None:
                assert time.monotonic() < deadline, "promoted job never published"
                time.sleep(0.01)
    assert job is not None
    assert job.is_output_complete()
    # Cleanup ran with the fixture isolation intact, and left it intact.
    assert config_module.config_path == str(isolate_user_config)


def _bwrap_works() -> bool:
    import shutil
    import subprocess

    if not shutil.which("bwrap"):
        return False
    probe = subprocess.run(
        ["bwrap", "--ro-bind", "/", "/", "--dev", "/dev", "true"],
        capture_output=True,
        check=False,
    )
    return probe.returncode == 0


@pytest.mark.slow
@pytest.mark.timeout(30)
def test_bwrap_timeout_keeps_shell_and_earlier_job(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    if not _bwrap_works():
        pytest.skip("bwrap unavailable")
    monkeypatch.setenv("GPTME_SANDBOX", "bwrap")
    shell = ShellSession()
    try:
        shell.run("sleep 7171 &", output=False)
        wrapper = shell.process.pid
        bash = shell._command_parent_pid()
        assert bash != wrapper
        job = [
            pid
            for pid in shell_module._descendant_pids(bash)
            if shell_module._proc_comm(pid) == "sleep"
        ]
        assert len(job) == 1

        rc, _, _ = shell.run("sleep 60", output=False, timeout=1)

        assert rc == -124
        assert shell.process.pid == wrapper
        assert _process_is_running(job[0])
    finally:
        shell.close()


def _process_is_running(pid: int) -> bool:
    try:
        stat = Path(f"/proc/{pid}/stat").read_text(encoding="utf-8")
    except (FileNotFoundError, ProcessLookupError):
        # A process reaped between open() and read() raises ESRCH, not ENOENT.
        return False
    return stat.rsplit(")", 1)[1].split()[0] != "Z"


@pytest.mark.skipif(not Path("/proc").is_dir(), reason="requires procfs")
def test_process_is_running_treats_esrch_from_stat_read_as_gone(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A process reaped between open() and read() raises ESRCH, not ENOENT."""
    real_read_text = Path.read_text

    def read_text(self: Path, *args, **kwargs):
        if self == Path(f"/proc/{os.getpid()}/stat"):
            raise ProcessLookupError(3, "No such process")
        return real_read_text(self, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", read_text)
    assert _process_is_running(os.getpid()) is False


@pytest.mark.slow
@pytest.mark.skipif(not Path("/proc").is_dir(), reason="requires procfs")
@pytest.mark.timeout(30)
def test_timeout_preserves_earlier_background_job(
    shell: ShellSession, tmp_path: Path
) -> None:
    bash_pid = shell.process.pid
    rc, out, err = shell.run(
        "sleep 60 >/dev/null 2>&1 & printf '%s\n' \"$!\"",
        output=False,
        timeout=5,
    )
    assert rc == 0, (rc, out, err)
    background_pid = int(out)
    assert _process_is_running(background_pid)

    rc, out, err = shell.run(
        """sh -c 'echo "$$" > foreground.pid; exec sleep 30'""",
        output=False,
        timeout=1,
    )
    assert rc == -124, (rc, out, err)
    foreground_pid = int((tmp_path / "foreground.pid").read_text())
    assert not _process_is_running(foreground_pid), "timed-out foreground job survived"
    assert _process_is_running(background_pid), "timeout killed earlier background job"
    assert _state(shell) == (str(tmp_path), "alive", bash_pid)
    assert shell.consume_restart_notice() is None


@pytest.mark.slow
@pytest.mark.skipif(not Path("/proc").is_dir(), reason="requires procfs")
@pytest.mark.timeout(30)
def test_timeout_stops_advancing_command_without_killing_earlier_job(
    shell: ShellSession, tmp_path: Path
) -> None:
    bash_pid = shell.process.pid
    rc, out, err = shell.run(
        "sleep 60 >/dev/null 2>&1 & printf '%s\\n' \"$!\"",
        output=False,
    )
    assert rc == 0, (rc, out, err)
    earlier_pid = int(out)

    # Killing the TERM-resistant child must not start another iteration.
    rc, out, err = shell.run(
        """for iteration in first second; do
            printf '%s\\n' "$iteration"
            bash -c 'trap "" TERM; exec sleep 30'
        done""",
        output=False,
        timeout=1,
    )

    assert (rc, out) == (-124, "first"), err
    assert _process_is_running(earlier_pid)
    assert shell.process.pid != bash_pid
    assert "list timed out" in (shell.consume_restart_notice() or "")


@pytest.mark.slow
@pytest.mark.parametrize("separator", [" ", "\n"], ids=["same-line", "split-lines"])
@pytest.mark.skipif(not Path("/proc").is_dir(), reason="requires procfs")
@pytest.mark.timeout(30)
def test_timeout_cleans_up_background_jobs_from_any_line_of_the_same_call(
    shell: ShellSession, tmp_path: Path, separator: str
) -> None:
    bash_pid = shell.process.pid
    rc, out, err = shell.run(
        "sleep 60 >/dev/null 2>&1 &"
        f"{separator}printf '%s\\n' \"$!\" > background.pid;"
        f"{separator}sleep 30",
        output=False,
        timeout=1,
    )

    assert rc == -124, (rc, out, err)
    assert not _process_is_running(int((tmp_path / "background.pid").read_text()))
    if separator == " ":
        # A same-line list is discarded as a unit. The snapshot restores
        # exported state, while Bash control flow is deliberately lost.
        assert _state(shell)[:2] == (str(tmp_path), "alive")
        assert shell.process.pid != bash_pid
        assert "list timed out" in (shell.consume_restart_notice() or "")
    else:
        assert _state(shell) == (str(tmp_path), "alive", bash_pid)
        assert shell.consume_restart_notice() is None


@pytest.mark.slow
@pytest.mark.parametrize("command", ["wait", 'wait "$WAIT_JOB_PID"'])
@pytest.mark.timeout(30)
def test_timeout_waiting_for_earlier_job_keeps_shell(
    shell: ShellSession, tmp_path: Path, command: str
) -> None:
    bash_pid = shell.process.pid
    rc, out, err = shell.run(
        "WAIT_LOCAL_STATE=kept\n"
        'wait_state() { printf "%s\\n" "$WAIT_LOCAL_STATE"; }\n'
        "sleep 60 >/dev/null 2>&1 &\n"
        "WAIT_JOB_PID=$!\n"
        "jobs -pr",
        output=False,
        timeout=5,
    )
    assert rc == 0 and out.strip().isdigit(), (rc, out, err)

    rc, out, err = shell.run(command, output=False, timeout=1)
    assert rc == -124, (rc, out, err)
    assert shell.process.pid == bash_pid
    assert shell.consume_restart_notice() is None
    assert _state(shell) == (str(tmp_path), "alive", bash_pid)
    assert shell.run("wait_state; jobs -pr", output=False)[:2] == (0, "kept")


@pytest.mark.slow
def test_timeout_fallback_when_bash_itself_stalls(shell, tmp_path):
    """A pure-bash busy loop (no child to kill) still ends in a restart."""
    pid = shell.process.pid
    start = time.monotonic()
    rc, _, _ = shell.run("while true; do :; done", output=False, timeout=1.0)
    assert rc == -124
    assert time.monotonic() - start < 8.0
    assert shell.process.pid != pid
    assert "timed out" in (shell.consume_restart_notice() or "")
    assert _state(shell)[:2] == (str(tmp_path), "alive")


@pytest.mark.slow
def test_snapshot_failure_does_not_kill_shell_under_set_e(shell):
    """A failing state-snapshot redirect must not take bash down under `set -e`.

    Without ``|| true``, a failed redirect (read-only tmp dir, full disk)
    returns non-zero and, with sticky ``set -e``, exits the persistent shell —
    the exact spurious shell death this PR exists to eliminate.
    """
    pid = shell.process.pid
    shell._state_path = "/nonexistent-dir-xyz/state"  # redirect will fail
    shell.run("set -e", output=False)
    rc, _, _ = shell.run("echo after", output=False)
    assert rc == 0
    assert shell.process.pid == pid  # same shell, no restart
    assert shell.consume_restart_notice() is None


def test_snapshot_is_written_before_run_returns(shell, tmp_path):
    """A successful run must not expose stale state to an immediate restart."""
    shell.run(f"cd {tmp_path} && export SNAPSHOT_MARKER=current", output=False)
    assert shell._state_path
    with open(shell._state_path, encoding="utf-8") as state_file:
        snapshot = state_file.read()
    assert f"cd -- {tmp_path}" in snapshot
    assert 'SNAPSHOT_MARKER="current"' in snapshot


@pytest.mark.slow
def test_state_file_removed_on_close():
    sh = ShellSession()
    path = sh._state_path
    assert path and os.path.exists(path)
    sh.run("true", output=False)
    sh.restart()
    assert os.path.exists(path)  # kept across restart
    sh.close()
    assert not os.path.exists(path)


@pytest.mark.slow
def test_tool_response_carries_restart_note(tmp_path):
    from gptme.tools import shell as shell_module

    sh = get_shell()
    sh.run(f"cd {tmp_path} && export RESTART_MARKER=alive", output=False)
    try:
        content = "\n".join(m.content for m in execute_shell_impl("exit 3", None))
        assert "Return code: 3" in content or "code 3" in content
        assert "fresh shell" in content
        assert str(tmp_path) in content

        content = "\n".join(
            m.content for m in execute_shell_impl('echo "$PWD" "$RESTART_MARKER"', None)
        )
        assert f"{tmp_path} alive" in content
        assert "fresh shell" not in content
    finally:
        sh.close()
        shell_module._shell_var.set(None)
