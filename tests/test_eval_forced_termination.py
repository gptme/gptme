"""Which output and resources survive a forced eval timeout (gptme/gptme#7877)."""

import multiprocessing
import os
import shutil
import signal
import subprocess
import sys
import time
from collections.abc import Iterator
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pytest

from gptme.eval import execute
from gptme.eval import run as eval_run
from gptme.eval.agents import Agent

if TYPE_CHECKING:
    from gptme.eval.filestore import FileStore
    from gptme.eval.types import EvalSpec


TIMEOUT = 1  # seconds


class HangingAgent(Agent):
    """Leaves buffered output, an exit callback and a temp workspace, then hangs."""

    marker_dir: Path
    slow_cleanup: bool

    def act(
        self, files: dict[str, str | bytes] | None, prompt: str
    ) -> dict[str, str | bytes]:
        import atexit

        from gptme.eval.filestore import FileStore

        # Reproduce startup taking longer than the deadline.
        time.sleep(TIMEOUT + 0.5)
        marker_dir = self.marker_dir
        print("partial-output-without-newline", end="")
        sys.stderr.write("partial-error")
        atexit.register(lambda: (marker_dir / "atexit").write_text("ran"))
        store = FileStore()
        (marker_dir / "temp_workspace").write_text(str(store.working_dir))
        # A real agent command can outlive the worker, including when it ignores
        # SIGTERM. Signal readiness only once the descendant has its handler.
        descendant = subprocess.Popen(
            [
                sys.executable,
                "-c",
                (
                    "import os, signal, sys, time; from pathlib import Path; "
                    "signal.signal(signal.SIGTERM, signal.SIG_IGN); "
                    "Path(sys.argv[1]).write_text(str(os.getpid())); time.sleep(120)"
                ),
                str(marker_dir / "descendant"),
            ],
            cwd=store.working_dir,
        )
        while not (marker_dir / "descendant").exists():
            assert descendant.poll() is None, "descendant exited before readiness"
            time.sleep(0.01)
        if self.slow_cleanup:

            def slow_cleanup(cls: type[FileStore]) -> None:
                (marker_dir / "cleanup_started").touch()
                time.sleep(120)

            patch = pytest.MonkeyPatch()
            patch.setattr(FileStore, "_cleanup_all", classmethod(slow_cleanup))
        (marker_dir / "ready").touch()
        try:
            time.sleep(120)
        finally:
            (marker_dir / "finally").write_text("ran")
        return {}


@pytest.mark.slow
@pytest.mark.parametrize("start_method", multiprocessing.get_all_start_methods())
@pytest.mark.parametrize("slow_cleanup", [False, True])
def test_execute_timeout_forced_termination_guarantees(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    start_method: str,
    slow_cleanup: bool,
) -> None:
    """Real execute() timeout, after readiness, under every available start method.

    Cleanup succeeds for a small workspace, but a blocked cleanup is killed
    within the parent's grace period. Output survives even in that case.
    """

    context: Any = multiprocessing.get_context(start_method)
    monkeypatch.setattr(eval_run, "Manager", context.Manager)

    class ReadyProcess:
        """Parent-only proxy; the real Process remains spawn-pickleable."""

        def __init__(self, *args: Any, **kwargs: Any) -> None:
            self.process = context.Process(*args, **kwargs)
            self.first_join = True

        def __getattr__(self, name: str) -> Any:
            return getattr(self.process, name)

        def join(self, timeout: float | None = None) -> None:
            if self.first_join:
                self.first_join = False
                # Only test startup is synchronized. execute() still owns the
                # real join deadline, SIGTERM, escalation and result handling.
                deadline = time.monotonic() + 30
                while not (tmp_path / "ready").exists() and self.process.is_alive():
                    assert time.monotonic() < deadline, "eval worker never became ready"
                    time.sleep(0.01)
                assert (tmp_path / "ready").exists(), (
                    "eval worker exited during startup"
                )
            self.process.join(timeout)

    monkeypatch.setattr(eval_run, "Process", ReadyProcess)
    test: EvalSpec = {
        "name": "forced-termination",
        "files": {},
        "prompt": "hang",
        "run": "true",
        "expect": {},
    }
    agent = HangingAgent(model="claude-code/test")
    # Pickled instance data also works with a forkserver already running;
    # changing os.environ would leave it using the first test's markers.
    agent.marker_dir = tmp_path
    agent.slow_cleanup = slow_cleanup

    result = execute(test=test, agent=agent, timeout=TIMEOUT, parallel=True)

    temp_workspace = Path((tmp_path / "temp_workspace").read_text())
    descendant_pid = int((tmp_path / "descendant").read_text())

    def descendant_running() -> bool:
        # An orphan can briefly remain as a zombie until init reaps it. ps works
        # on Linux and macOS; kill(pid, 0) alone mistakes a zombie for live work.
        state = subprocess.run(
            ["ps", "-o", "stat=", "-p", str(descendant_pid)],
            capture_output=True,
            text=True,
            check=False,
        )
        assert state.returncode in (0, 1), state.stderr
        return bool(state.stdout.strip()) and not state.stdout.lstrip().startswith("Z")

    try:
        assert result.status == "timeout"
        assert result.gen_stdout == "partial-output-without-newline"
        assert result.gen_stderr == "partial-error"
        assert temp_workspace.exists() == slow_cleanup
        assert (tmp_path / "cleanup_started").exists() == slow_cleanup
        assert not (tmp_path / "atexit").exists()
        assert not (tmp_path / "finally").exists()
        deadline = time.monotonic() + 2
        while descendant_running() and time.monotonic() < deadline:
            time.sleep(0.01)
        assert not descendant_running(), "agent descendant survived the timeout"
    finally:
        # Also clean up when checking a pre-fix implementation that leaks it.
        try:
            os.kill(descendant_pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        # The blocked-cleanup case intentionally leaves its workspace behind.
        shutil.rmtree(temp_workspace, ignore_errors=True)


@pytest.fixture
def live_filestore() -> Iterator["FileStore"]:
    """A different test/fixture may still need its registered workspace."""
    from gptme.eval.filestore import FileStore

    store = FileStore()
    try:
        yield store
        assert store.working_dir.exists(), "another fixture's workspace was deleted"
    finally:
        store.cleanup()


def test_filestore_cleanup_all_skips_directories_of_other_processes(
    tmp_path: Path, live_filestore: "FileStore"
) -> None:
    """A forked eval process must not delete a temp dir its parent still uses."""
    from gptme.eval.filestore import FileStore

    inherited = tmp_path / "inherited"
    inherited.mkdir()
    # Restore the real registry before live_filestore's teardown checks it.
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(FileStore, "_temp_dirs", {inherited: os.getpid() + 1})
        FileStore._cleanup_all()
        assert inherited.exists()
        assert inherited in FileStore._temp_dirs
