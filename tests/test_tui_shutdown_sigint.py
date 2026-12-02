"""Ctrl+C after gptme-tui quits must not print a traceback or cut cleanup short."""

import os
import signal
import subprocess
import sys
import textwrap
from collections.abc import Iterator

import pytest

from gptme.tui import main as tui_main


@pytest.fixture(autouse=True)
def _restore_sigint(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    # Don't leave a shutdown hook in the test process.
    monkeypatch.setattr(tui_main, "_register_shutdown_hook", lambda fn: None)
    previous = signal.getsignal(signal.SIGINT)
    try:
        yield
    finally:
        signal.signal(signal.SIGINT, previous)


def _fail_exit(code: int) -> None:
    raise AssertionError(f"os._exit({code}) called")


def _pin_clock(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(tui_main.time, "monotonic", lambda: 100.0)


def test_reflexive_ctrl_c_is_ignored(monkeypatch: pytest.MonkeyPatch) -> None:
    # Pin the clock inside the grace period and stub os._exit, so a slow
    # worker fails this test instead of being killed by it.
    _pin_clock(monkeypatch)
    monkeypatch.setattr(tui_main.os, "_exit", _fail_exit)
    with tui_main._quiet_sigint_during_shutdown():
        assert signal.getsignal(signal.SIGINT) is not signal.default_int_handler
        # Would raise KeyboardInterrupt with the default handler.
        os.kill(os.getpid(), signal.SIGINT)


def test_after_cleanup_grace_holds_then_previous_handler_returns(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    now = [100.0]
    monkeypatch.setattr(tui_main.time, "monotonic", lambda: now[0])
    calls: list[int] = []

    def previous(signum: int, frame: object) -> None:
        calls.append(signum)

    signal.signal(signal.SIGINT, previous)
    with tui_main._quiet_sigint_during_shutdown():
        pass
    # Between cleanup and the interpreter's shutdown hook (sys.exit unwinding),
    # a reflexive press is still ignored.
    os.kill(os.getpid(), signal.SIGINT)
    assert calls == []
    # After the grace period the previous handler is back and gets the press.
    now[0] += tui_main.SHUTDOWN_SIGINT_GRACE_S + 1
    os.kill(os.getpid(), signal.SIGINT)
    assert calls == [signal.SIGINT]
    assert signal.getsignal(signal.SIGINT) is previous


def test_late_ctrl_c_during_cleanup_unwinds(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(tui_main, "SHUTDOWN_SIGINT_GRACE_S", 0.0)
    monkeypatch.setattr(tui_main.os, "_exit", _fail_exit)
    cleaned = []
    with pytest.raises(SystemExit) as exc, tui_main._quiet_sigint_during_shutdown():
        try:
            os.kill(os.getpid(), signal.SIGINT)
        finally:
            cleaned.append(True)
    assert exc.value.code == 130
    assert cleaned == [True]


def test_late_ctrl_c_at_interpreter_exit_is_immediate(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class HardExit(Exception):
        pass

    def fake_exit(code: int) -> None:
        raise HardExit(code)

    monkeypatch.setattr(tui_main, "SHUTDOWN_SIGINT_GRACE_S", 0.0)
    monkeypatch.setattr(tui_main.os, "_exit", fake_exit)
    tui_main._quiet_sigint_at_exit()
    with pytest.raises(HardExit) as exc:
        os.kill(os.getpid(), signal.SIGINT)
    assert exc.value.args == (130,)


def test_off_main_thread_is_a_no_op() -> None:
    """Embedded callers off the main thread can't set handlers; nothing breaks."""
    import threading

    previous = signal.getsignal(signal.SIGINT)
    ran: list[bool] = []

    def worker() -> None:
        with tui_main._quiet_sigint_during_shutdown():
            ran.append(True)
        tui_main._quiet_sigint_at_exit()

    t = threading.Thread(target=worker)
    t.start()
    t.join(timeout=10)
    assert ran == [True]
    assert signal.getsignal(signal.SIGINT) is previous


SHUTDOWN_WITH_WORKER = textwrap.dedent(
    """
    import signal, sys, threading
    from gptme.tui import main as tui_main

    tui_main.SHUTDOWN_SIGINT_GRACE_S = float(sys.argv[1])

    def ready():
        # threading runs these hooks in reverse registration order, so this
        # one (registered first) runs after gptme's has installed its handler.
        protected = signal.getsignal(signal.SIGINT) is not signal.default_int_handler
        print("joining" if protected else "unprotected", flush=True)

    threading._register_atexit(ready)
    # A non-daemon worker that outlives main(): Python joins it at shutdown,
    # before atexit callbacks run. It blocks until the parent closes stdin,
    # which the parent does only after sending SIGINT, so the signal always
    # lands during the join.
    threading.Thread(target=sys.stdin.read).start()
    with tui_main._quiet_sigint_during_shutdown():
        pass
    sys.exit(0)
    """
)


@pytest.mark.parametrize(
    ("grace", "returncode"),
    [
        (60.0, 0),  # reflexive press inside the grace period: ignored
        (0.0, 130),  # late press: shutdown looks stuck, exit at once
    ],
)
def test_ctrl_c_while_joining_threads_is_quiet(grace: float, returncode: int) -> None:
    """End to end: Ctrl+C while Python joins a worker at exit prints nothing."""
    proc = subprocess.Popen(
        [sys.executable, "-c", SHUTDOWN_WITH_WORKER, str(grace)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    assert proc.stdout is not None
    # Sent only once the shutdown hook has run, while the worker is joined.
    assert proc.stdout.readline().strip() == "joining"
    proc.send_signal(signal.SIGINT)
    _, err = proc.communicate(timeout=30)  # closes stdin, releasing the worker
    assert proc.returncode == returncode, err
    assert "Traceback" not in err and "KeyboardInterrupt" not in err
