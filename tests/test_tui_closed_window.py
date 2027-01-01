"""Closing the terminal window must not leave gptme-tui's background work running."""

import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

pytest.importorskip("textual")

from click.testing import CliRunner

from gptme.tui import main as tui_main
from gptme.tui.app import GptmeApp
from gptme.util import interrupt

pytestmark = pytest.mark.skipif(os.name == "nt", reason="POSIX signals")


@pytest.mark.parametrize("inline", [False, True])
@pytest.mark.parametrize("name", ["SIGHUP", "SIGTERM"])  # Windows has no SIGHUP
def test_termination_unwinds_so_cleanup_runs(
    tmp_path: Path,
    isolate_user_config: Path,
    monkeypatch: pytest.MonkeyPatch,
    name: str,
    inline: bool,
) -> None:
    signum = getattr(signal, name)
    monkeypatch.setattr("gptme.init._init_done", False)
    monkeypatch.setattr("gptme.init.init_model", lambda *_: None)
    monkeypatch.setattr(tui_main, "get_prompt", lambda *args, **kwargs: [])

    def run(self: GptmeApp, **kwargs: bool) -> None:
        assert kwargs.get("inline", False) is inline
        # The default action would take pytest down with it.
        assert signal.getsignal(signum) != signal.SIG_DFL
        signal.raise_signal(signum)

    monkeypatch.setattr(GptmeApp, "run", run)
    # Both: after one of them gptme handles the other too.
    previous = {
        s: signal.signal(s, signal.SIG_DFL) for s in (signal.SIGHUP, signal.SIGTERM)
    }
    # Whoever started pytest may have blocked it.
    mask = signal.pthread_sigmask(signal.SIG_UNBLOCK, {signum})
    try:
        args = ["--name", "closed-window", "--workspace", str(tmp_path)]
        result = CliRunner().invoke(
            tui_main.main, [*args, "--inline"] if inline else args
        )
        assert result.exit_code == 128 + signum, result.output
        # A second one must not end the process before its atexit cleanup.
        signal.raise_signal(signum)
        # But a host that goes on can be stopped again, and so can its children.
        assert signal.getsignal(signum) not in (signal.SIG_DFL, signal.SIG_IGN)
    finally:
        signal.pthread_sigmask(signal.SIG_SETMASK, mask)
        for s, handler in previous.items():
            signal.signal(s, handler)


# The real app in a real terminal, with a background job and a busy turn thread.
BUSY_APP = """
import inspect, sys, time
from pathlib import Path

import gptme.init
from gptme.tools.shell_background import start_background_job
from gptme.tui import main as tui_main
from gptme.tui.app import GptmeApp

ready = Path(sys.argv[1])
gptme.init.init_model = lambda *_: None
tui_main.get_prompt = lambda *args, **kwargs: []
on_mount = GptmeApp.on_mount

async def mount(self):
    result = on_mount(self)
    if inspect.isawaitable(result):
        await result
    job = start_background_job("exec sleep 300")

    def turn():
        temporary = ready.with_suffix(".tmp")
        temporary.write_text(str(job.process.pid))
        temporary.replace(ready)
        time.sleep(60)  # like a model that doesn't answer

    self.run_worker(turn, thread=True)

GptmeApp.on_mount = mount
tui_main.main(["--name", "busy", "--workspace", str(ready.parent)])
"""


def _running(pid: int) -> bool:
    state = subprocess.run(
        ["ps", "-o", "stat=", "-p", str(pid)],
        capture_output=True,
        text=True,
        check=False,
    ).stdout.strip()
    return bool(state) and not state.startswith("Z")


@pytest.mark.parametrize("name", ["SIGHUP", "SIGTERM"])
def test_ending_during_a_turn_stops_jobs_and_restores_the_terminal(
    tmp_path: Path, name: str
) -> None:
    import pty
    import termios
    import threading

    ready = tmp_path / "ready"
    env = {
        key: value
        for key, value in os.environ.items()
        if not key.startswith(("GPTME_", "OPENAI_", "ANTHROPIC_", "OPENROUTER_"))
    }
    env.update(
        PYTHONPATH=str(Path(__file__).resolve().parents[1]),
        HOME=str(tmp_path / "home"),
        XDG_CONFIG_HOME=str(tmp_path / "config"),
        XDG_DATA_HOME=str(tmp_path / "data"),
        XDG_STATE_HOME=str(tmp_path / "state"),
        TERM="xterm-256color",
    )
    window, terminal = pty.openpty()
    settings = termios.tcgetattr(terminal)
    output = bytearray()

    def drain() -> None:  # or the app blocks on a full terminal
        try:
            while data := os.read(window, 65536):
                output.extend(data)
        except OSError:
            pass

    job = None
    with subprocess.Popen(
        [sys.executable, "-c", BUSY_APP, str(ready)],
        cwd=tmp_path,
        env=env,
        stdin=terminal,
        stdout=terminal,
        stderr=terminal,
        start_new_session=True,
    ) as process:
        threading.Thread(target=drain, daemon=True).start()
        try:
            deadline = time.monotonic() + 40
            while not ready.exists():
                assert process.poll() is None, "gptme-tui ended before the turn"
                assert time.monotonic() < deadline, "gptme-tui did not start"
                time.sleep(0.05)
            job = int(ready.read_text())
            assert _running(job)
            assert termios.tcgetattr(terminal) != settings
            process.send_signal(getattr(signal, name))
            process.wait(timeout=20)
            # After SIGTERM the shell goes on in this terminal.
            assert termios.tcgetattr(terminal) == settings
            deadline = time.monotonic() + 5
            while b"\x1b[?1049l" not in output:  # leaves the alternate screen
                assert time.monotonic() < deadline, "terminal not restored"
                time.sleep(0.05)
            deadline = time.monotonic() + 5
            while _running(job):
                assert time.monotonic() < deadline, "background job still running"
                time.sleep(0.05)
        finally:
            process.kill()
            if job is not None and _running(job):
                os.kill(job, signal.SIGKILL)
            os.close(terminal)
            os.close(window)


# A turn that outlasts the grace period, and an exit callback that takes a while.
LATE_TURN = """
import atexit, os, signal, sys, threading, time
from pathlib import Path

from gptme.tui import main as tui_main

mode, log = sys.argv[1], Path(sys.argv[2])
signal.signal(signal.SIGHUP, signal.SIG_DFL)
signal.pthread_sigmask(signal.SIG_UNBLOCK, {signal.SIGHUP})
tui_main.TERMINATION_GRACE_S = 0.3
if mode == "blocked":
    tui_main.TERMINATION_CLEANUP_S = 0.5

def callback(name, seconds):
    with log.open("a") as f:
        f.write(name + " starts\\n")
    time.sleep(seconds)
    with log.open("a") as f:
        f.write(name + " ends\\n")

atexit.register(callback, "second", 0.2)
atexit.register(callback, "first", 60 if mode == "blocked" else 1)

class App:
    def stop_turn(self):
        pass

if mode == "thread":  # Python waits for it before the atexit callbacks
    threading.Thread(target=time.sleep, args=(60,)).start()

with tui_main._ending_on_termination(App()):
    try:
        os.kill(os.getpid(), signal.SIGHUP)
        time.sleep(60)
    finally:
        if mode not in ("idle", "thread"):
            time.sleep(0.6)  # the turn ends while the helper thread cleans up
"""


@pytest.mark.parametrize(
    ("mode", "expected"),
    [
        ("late", ["first starts", "first ends", "second starts", "second ends"]),
        ("idle", ["first starts", "first ends", "second starts", "second ends"]),
        ("thread", ["first starts", "first ends", "second starts", "second ends"]),
        ("blocked", ["first starts"]),
    ],
)
def test_exit_cleanup_runs_once_and_has_a_time_limit(
    tmp_path: Path, mode: str, expected: list[str]
) -> None:
    log = tmp_path / "log"
    result = subprocess.run(
        [sys.executable, "-c", LATE_TURN, mode, str(log)],
        env={**os.environ, "PYTHONPATH": str(Path(__file__).resolve().parents[1])},
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert result.returncode == 128 + signal.SIGHUP, result.stderr
    assert log.read_text().splitlines() == expected


def test_a_host_can_be_stopped_again_after_the_cleanup_time() -> None:
    code = """
import signal
from gptme.util import interrupt

signal.signal(signal.SIGTERM, signal.SIG_DFL)
signal.pthread_sigmask(signal.SIG_UNBLOCK, {signal.SIGTERM})
restore = interrupt.handle_termination_signals()
try:
    signal.raise_signal(signal.SIGTERM)
except SystemExit:
    pass
restore()
signal.raise_signal(signal.SIGTERM)
print("still here", flush=True)
interrupt.TERMINATION_CLEANUP_S = 0
signal.raise_signal(signal.SIGTERM)
print("not stopped", flush=True)
"""
    result = subprocess.run(
        [sys.executable, "-c", code],
        env={**os.environ, "PYTHONPATH": str(Path(__file__).resolve().parents[1])},
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert result.stdout.split("\n") == ["still here", ""], result.stderr
    assert result.returncode == -signal.SIGTERM


def test_a_repeated_signal_does_not_cut_the_unwinding_short(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    now = 100.0
    monkeypatch.setattr(interrupt.time, "monotonic", lambda: now)
    previous = signal.signal(signal.SIGTERM, signal.SIG_DFL)
    mask = signal.pthread_sigmask(signal.SIG_UNBLOCK, {signal.SIGTERM})
    try:
        interrupt.handle_termination_signals()
        with pytest.raises(interrupt.CliTermination):
            signal.raise_signal(signal.SIGTERM)
        now += interrupt.TERMINATION_CLEANUP_S - 1
        signal.raise_signal(signal.SIGTERM)  # ignored
        now += 1
        with pytest.raises(interrupt.CliTermination):  # the cleanup is stuck
            signal.raise_signal(signal.SIGTERM)
    finally:
        signal.pthread_sigmask(signal.SIG_SETMASK, mask)
        signal.signal(signal.SIGTERM, previous)


def test_a_second_run_in_the_same_process_handles_signals_again() -> None:
    previous = signal.signal(signal.SIGTERM, signal.SIG_DFL)
    mask = signal.pthread_sigmask(signal.SIG_UNBLOCK, {signal.SIGTERM})
    try:
        for _ in range(2):
            restore = interrupt.handle_termination_signals()
            with pytest.raises(interrupt.CliTermination):
                signal.raise_signal(signal.SIGTERM)
            restore()
        interrupt.handle_termination_signals()()  # a run without a signal
        assert signal.getsignal(signal.SIGTERM) == signal.SIG_DFL
    finally:
        signal.pthread_sigmask(signal.SIG_SETMASK, mask)
        signal.signal(signal.SIGTERM, previous)


def test_the_signal_handler_starts_no_thread(monkeypatch: pytest.MonkeyPatch) -> None:
    """The signal may interrupt a holder of the lock that Thread.start() takes."""
    handlers = []

    def handle(on_signal):
        handlers.append(on_signal)
        return lambda: None

    class App:
        def stop_turn(self) -> None:
            pass

    monkeypatch.setattr(tui_main, "handle_termination_signals", handle)
    monkeypatch.setattr(tui_main, "_register_shutdown_hook", lambda fn: None)
    monkeypatch.setattr(tui_main.atexit, "register", lambda fn: None)
    with (
        tui_main._ending_on_termination(App()),  # type: ignore[arg-type]
        monkeypatch.context() as m,
    ):
        m.setattr(
            tui_main.threading.Thread,
            "start",
            lambda self: pytest.fail("started a thread"),
        )
        handlers[0](143)
