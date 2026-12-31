"""Closing the terminal window must not leave gptme-tui's background work running."""

import os
import signal
from pathlib import Path

import pytest

pytest.importorskip("textual")

from click.testing import CliRunner

from gptme.tui import main as tui_main
from gptme.tui.app import GptmeApp

pytestmark = pytest.mark.skipif(os.name == "nt", reason="POSIX signals")


@pytest.mark.parametrize("signum", [signal.SIGHUP, signal.SIGTERM])
def test_termination_unwinds_so_cleanup_runs(
    tmp_path: Path,
    isolate_user_config: Path,
    monkeypatch: pytest.MonkeyPatch,
    signum: signal.Signals,
) -> None:
    monkeypatch.setattr("gptme.init._init_done", False)
    monkeypatch.setattr("gptme.init.init_model", lambda *_: None)
    monkeypatch.setattr(tui_main, "get_prompt", lambda *args, **kwargs: [])

    def run(self: GptmeApp) -> None:
        # The default action would take pytest down with it.
        assert signal.getsignal(signum) != signal.SIG_DFL
        signal.raise_signal(signum)

    monkeypatch.setattr(GptmeApp, "run", run)
    previous = signal.signal(signum, signal.SIG_DFL)
    try:
        result = CliRunner().invoke(
            tui_main.main, ["--name", "closed-window", "--workspace", str(tmp_path)]
        )
        assert result.exit_code == 128 + signum, result.output
        assert signal.getsignal(signum) == signal.SIG_DFL, "handler left behind"
    finally:
        signal.signal(signum, previous)
