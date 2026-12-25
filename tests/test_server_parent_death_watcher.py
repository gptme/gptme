"""Tests for the gptme-server parent-death watcher (gptme/gptme#2260)."""

import os
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

pytest.importorskip(
    "flask", reason="flask not installed, install server extras (-E server)"
)

import gptme.server.cli as cli
from gptme.server.cli import (
    _install_sigterm_handler,
    _pid_alive,
    _pid_alive_windows,
    _start_parent_death_watcher,
)


def test_pid_alive_follows_a_process_from_start_to_exit():
    child = subprocess.Popen(
        [sys.executable, "-c", "input()"],
        stdin=subprocess.PIPE,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        assert _pid_alive(child.pid)
        # The check must not disturb the process (Windows: signal 0 is Ctrl+C).
        assert child.poll() is None
    finally:
        child.communicate(b"\n", timeout=30)
    assert not _pid_alive(child.pid)


def _fake_kernel32(handle, wait_result):
    """Stands in for ``ctypes.WinDLL("kernel32")`` so the Windows liveness check
    runs on any platform. Mocks, because the code sets ``restype``/``argtypes``
    on the functions."""
    kernel32 = MagicMock()
    kernel32.OpenProcess.return_value = handle
    kernel32.WaitForSingleObject.return_value = wait_result
    return kernel32


@pytest.mark.parametrize(
    ("handle", "wait_result", "alive"),
    [
        (1234, 0x00000102, True),  # WAIT_TIMEOUT: handle not signalled, still running
        (1234, 0x00000000, False),  # WAIT_OBJECT_0: process has exited
        (None, 0x00000102, False),  # OpenProcess failed: no such process
    ],
)
def test_pid_alive_windows_maps_kernel32_results(handle, wait_result, alive):
    kernel32 = _fake_kernel32(handle, wait_result)
    with patch("ctypes.WinDLL", return_value=kernel32, create=True):
        assert _pid_alive_windows(4242) is alive
    # Only SYNCHRONIZE is requested, and an opened handle is always closed.
    kernel32.OpenProcess.assert_called_once_with(0x00100000, False, 4242)
    if handle:
        kernel32.CloseHandle.assert_called_once_with(handle)
    else:
        kernel32.CloseHandle.assert_not_called()


def test_pid_alive_dispatches_to_windows_check_on_win32():
    with (
        patch("gptme.server.cli.sys.platform", "win32"),
        patch("gptme.server.cli._pid_alive_windows", return_value=True) as win,
        patch("gptme.server.cli.os.kill", side_effect=AssertionError("signal 0")),
    ):
        assert _pid_alive(4242)
    win.assert_called_once_with(4242)


def test_pid_alive_for_self():
    assert _pid_alive(os.getpid())


def test_pid_alive_returns_false_for_dead_pid():
    # PID 0 / very high never-allocated PIDs always look dead.
    # PID 1 is init/launchd, always alive on POSIX, so use a guaranteed-dead pid.
    assert not _pid_alive(2_147_483_646)


def test_watcher_skips_when_already_orphaned():
    # When watch_pid <= 1 we treat as already-orphaned and don't spawn the thread.
    threads_before = threading.active_count()
    _start_parent_death_watcher(watch_pid=1, poll_interval=0.01)
    _start_parent_death_watcher(watch_pid=0, poll_interval=0.01)
    # Give any (incorrectly-spawned) thread time to start.
    time.sleep(0.05)
    assert threading.active_count() == threads_before


def test_watcher_sends_sigterm_when_watched_pid_disappears():
    """When the watched PID is gone the watcher SIGTERMs the current process."""
    received: list[int] = []
    original = signal.getsignal(signal.SIGTERM)

    def _handler(signum, _frame):
        received.append(signum)

    signal.signal(signal.SIGTERM, _handler)
    try:
        # _pid_alive returns False immediately → watcher fires SIGTERM on the
        # first poll. Use a dead PID so we don't depend on real process state.
        with patch("gptme.server.cli._pid_alive", return_value=False):
            _start_parent_death_watcher(watch_pid=99_999_999, poll_interval=0.01)
            # Wait for the watcher to fire.
            for _ in range(50):
                if received:
                    break
                time.sleep(0.01)
        assert received == [signal.SIGTERM]
    finally:
        signal.signal(signal.SIGTERM, original)


def test_watcher_sends_sigterm_when_logging_raises():
    """A failing log call must not skip the shutdown.

    The desktop sidecar's stdout is a pipe read by the Tauri parent. When that
    parent dies, Rich's Console turns the BrokenPipeError into SystemExit(1),
    which silently ends the watcher thread before it reaches os.kill, leaving
    the sidecar orphaned on its port.
    """
    received: list[int] = []
    original = signal.getsignal(signal.SIGTERM)

    def _handler(signum, _frame):
        received.append(signum)

    signal.signal(signal.SIGTERM, _handler)
    try:
        with (
            patch("gptme.server.cli._pid_alive", return_value=False),
            patch("gptme.server.cli.logger.warning", side_effect=SystemExit(1)),
        ):
            _start_parent_death_watcher(watch_pid=99_999_999, poll_interval=0.01)
            for _ in range(500):
                if received:
                    break
                time.sleep(0.01)
        assert received == [signal.SIGTERM]
    finally:
        signal.signal(signal.SIGTERM, original)


def test_watcher_raises_sigterm_without_os_kill_on_windows():
    """On Windows ``os.kill(pid, SIGTERM)`` is TerminateProcess, which skips the
    SIGTERM handler and the server's ``finally:`` cleanup (token file removal,
    telemetry flush), so the watcher must raise the signal in-process."""
    received: list[int] = []
    original = signal.getsignal(signal.SIGTERM)
    signal.signal(signal.SIGTERM, lambda signum, _frame: received.append(signum))
    try:
        with (
            patch("gptme.server.cli._pid_alive", return_value=False),
            patch("gptme.server.cli.sys.platform", "win32"),
            patch(
                "gptme.server.cli.os.kill",
                side_effect=AssertionError("os.kill would TerminateProcess"),
            ) as kill,
        ):
            _start_parent_death_watcher(watch_pid=99_999_999, poll_interval=0.01)
            for _ in range(50):
                if received:
                    break
                time.sleep(0.01)
        assert received == [signal.SIGTERM]
        kill.assert_not_called()
    finally:
        signal.signal(signal.SIGTERM, original)


def test_install_sigterm_handler_raises_keyboardinterrupt():
    """SIGTERM should re-raise as KeyboardInterrupt so the server's graceful
    shutdown path (Werkzeug catches KeyboardInterrupt → `finally` cleanup runs)
    fires on `systemctl stop` / container scale-down, not just on Ctrl+C."""
    original = signal.getsignal(signal.SIGTERM)
    try:
        # Reset to SIG_DFL so the callable-preservation guard doesn't skip
        # installation if a previous test left a callable handler in place.
        signal.signal(signal.SIGTERM, signal.SIG_DFL)
        _install_sigterm_handler()
        handler = signal.getsignal(signal.SIGTERM)
        assert callable(handler)
        # Invoking the handler directly must raise KeyboardInterrupt, which is
        # what routes SIGTERM into Werkzeug's clean-shutdown path.
        with pytest.raises(KeyboardInterrupt):
            handler(signal.SIGTERM, None)
    finally:
        signal.signal(signal.SIGTERM, original)


def test_sigterm_handlers_raise_keyboardinterrupt_when_stderr_is_broken():
    """A dead stderr pipe must not turn the shutdown signal into BrokenPipeError.

    The Tauri sidecar's stderr is a pipe read by the parent; once the parent is
    gone, ``os.write(2, ...)`` raises ``BrokenPipeError``.
    """
    original = signal.getsignal(signal.SIGTERM)
    try:
        signal.signal(signal.SIGTERM, signal.SIG_DFL)
        _install_sigterm_handler()
        upgraded = signal.getsignal(signal.SIGTERM)
        assert callable(upgraded)
        for handler in (cli._startup_sigterm_handler, upgraded):
            cli._sigterm_received = False
            with (
                patch("gptme.server.cli.os.write", side_effect=BrokenPipeError),
                pytest.raises(KeyboardInterrupt),
            ):
                handler(signal.SIGTERM, None)
    finally:
        cli._sigterm_received = False
        signal.signal(signal.SIGTERM, original)


def _run_sigterm_probe(setup: str, check: str) -> subprocess.CompletedProcess:
    """Exercise ``_install_sigterm_handler()`` in a pristine subprocess.

    Signal dispositions are process-global, so an in-process test would be at
    the mercy of whatever else in the suite touched SIGTERM.  A subprocess also
    pins PYTHONPATH to the repo root so a pre-installed site-packages gptme
    cannot shadow the worktree package.
    """
    repo_root = str(Path(__file__).resolve().parents[1])
    env = os.environ.copy()
    env["PYTHONPATH"] = repo_root + (
        os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else ""
    )
    return subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import signal, sys;"
                # Import FIRST: the module-level guard also installs a handler,
                # so applying `setup` before it would test that guard instead
                # of _install_sigterm_handler() (which is what this file owns).
                "from gptme.server.cli import _install_sigterm_handler;"
                f"{setup}"
                "_install_sigterm_handler();"
                "h = signal.getsignal(signal.SIGTERM);"
                f"sys.exit(0 if {check} else 1)"
            ),
        ],
        capture_output=True,
        timeout=30,
        check=False,
        cwd=repo_root,
        env=env,
    )


def test_install_sigterm_handler_preserves_custom_callable_handler():
    """A callable handler is the only disposition that proves embedder intent.

    POSIX resets callable handlers to ``SIG_DFL`` across ``execve``, so one that
    is still installed can only have been set by the current process — a
    deliberate choice that ``_install_sigterm_handler()`` must leave intact
    (gptme/gptme#3597 P2).
    """
    result = _run_sigterm_probe(
        setup="marker = lambda s, f: None;signal.signal(signal.SIGTERM, marker);",
        check="h is marker",
    )
    assert result.returncode == 0, (
        "Expected a custom callable SIGTERM handler to survive "
        "_install_sigterm_handler(), but the upgrade overrode it "
        "(gptme/gptme#3597 P2).\n"
        f"stdout: {result.stdout.decode(errors='replace')}\n"
        f"stderr: {result.stderr.decode(errors='replace')}"
    )


def test_install_sigterm_handler_upgrades_inherited_sig_ign():
    """``SIG_IGN`` is treated as vacant, exactly like ``SIG_DFL``.

    Unlike a callable handler, ``SIG_IGN`` *is* inherited across ``execve``, so
    a daemon supervisor or test runner that ignores SIGTERM silently imposes it
    on every child.  Honouring that as an embedder choice would disable the
    graceful-shutdown path from gptme/gptme#3589 for those servers, so we
    upgrade it (gptme/gptme#3597 P2).
    """
    result = _run_sigterm_probe(
        setup="signal.signal(signal.SIGTERM, signal.SIG_IGN);",
        check="callable(h)",
    )
    assert result.returncode == 0, (
        "Expected an inherited SIG_IGN to be upgraded to the graceful-shutdown "
        "handler, but it survived _install_sigterm_handler() "
        "(gptme/gptme#3589).\n"
        f"stdout: {result.stdout.decode(errors='replace')}\n"
        f"stderr: {result.stderr.decode(errors='replace')}"
    )
