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

pytestmark = pytest.mark.skipif(os.name == "nt", reason="POSIX signals")


@pytest.mark.parametrize("name", ["SIGHUP", "SIGTERM"])  # Windows has no SIGHUP
def test_termination_unwinds_so_cleanup_runs(
    tmp_path: Path,
    isolate_user_config: Path,
    monkeypatch: pytest.MonkeyPatch,
    name: str,
) -> None:
    signum = getattr(signal, name)
    monkeypatch.setattr("gptme.init._init_done", False)
    monkeypatch.setattr("gptme.init.init_model", lambda *_: None)
    monkeypatch.setattr(tui_main, "get_prompt", lambda *args, **kwargs: [])

    def run(self: GptmeApp) -> None:
        # The default action would take pytest down with it.
        assert signal.getsignal(signum) != signal.SIG_DFL
        signal.raise_signal(signum)

    monkeypatch.setattr(GptmeApp, "run", run)
    # Both: after one of them gptme ignores the other too, and a process started
    # by a later test would inherit that.
    previous = {
        s: signal.signal(s, signal.SIG_DFL) for s in (signal.SIGHUP, signal.SIGTERM)
    }
    # Whoever started pytest may have blocked it.
    mask = signal.pthread_sigmask(signal.SIG_UNBLOCK, {signum})
    try:
        result = CliRunner().invoke(
            tui_main.main, ["--name", "closed-window", "--workspace", str(tmp_path)]
        )
        assert result.exit_code == 128 + signum, result.output
        # A second one must not end the process before its atexit cleanup.
        assert signal.getsignal(signum) == signal.SIG_IGN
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


def test_closing_the_window_during_a_turn_stops_background_jobs(tmp_path: Path) -> None:
    import pty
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

    def drain() -> None:  # or the app blocks on a full terminal
        try:
            while os.read(window, 65536):
                pass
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
        os.close(terminal)
        threading.Thread(target=drain, daemon=True).start()
        try:
            deadline = time.monotonic() + 40
            while not ready.exists():
                assert process.poll() is None, "gptme-tui ended before the turn"
                assert time.monotonic() < deadline, "gptme-tui did not start"
                time.sleep(0.05)
            job = int(ready.read_text())
            assert _running(job)
            process.send_signal(signal.SIGHUP)
            process.wait(timeout=20)
            deadline = time.monotonic() + 5
            while _running(job):
                assert time.monotonic() < deadline, "background job still running"
                time.sleep(0.05)
        finally:
            process.kill()
            if job is not None and _running(job):
                os.kill(job, signal.SIGKILL)
            os.close(window)
