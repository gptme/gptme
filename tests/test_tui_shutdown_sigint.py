"""Ctrl+C after gptme-tui quits must not print a traceback or cut cleanup short."""

import os
import signal
from collections.abc import Iterator

import pytest

from gptme.tui import main as tui_main


@pytest.fixture(autouse=True)
def _restore_sigint(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    # Don't leave an atexit hook in the test process.
    monkeypatch.setattr(tui_main.atexit, "register", lambda fn: fn)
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


def test_previous_handler_restored(monkeypatch: pytest.MonkeyPatch) -> None:
    _pin_clock(monkeypatch)
    previous = signal.getsignal(signal.SIGINT)
    with tui_main._quiet_sigint_during_shutdown():
        assert signal.getsignal(signal.SIGINT) is not previous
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
