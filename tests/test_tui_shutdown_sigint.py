"""Ctrl+C after gptme-tui quits must not print a traceback or cut cleanup short."""

import os
import signal
from collections.abc import Iterator

import pytest

from gptme.tui import main as tui_main


@pytest.fixture(autouse=True)
def _restore_sigint() -> Iterator[None]:
    previous = signal.getsignal(signal.SIGINT)
    try:
        yield
    finally:
        signal.signal(signal.SIGINT, previous)


def test_reflexive_ctrl_c_is_ignored() -> None:
    tui_main._quiet_sigint_during_shutdown()
    # Would raise KeyboardInterrupt with the default handler.
    os.kill(os.getpid(), signal.SIGINT)


def test_late_ctrl_c_exits_immediately(monkeypatch: pytest.MonkeyPatch) -> None:
    exits: list[int] = []
    monkeypatch.setattr(tui_main, "SHUTDOWN_SIGINT_GRACE_S", 0.0)
    monkeypatch.setattr(tui_main.os, "_exit", exits.append)
    tui_main._quiet_sigint_during_shutdown()
    os.kill(os.getpid(), signal.SIGINT)
    assert exits == [130]
