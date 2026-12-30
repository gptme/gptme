"""Which output and resources survive a forced eval timeout (gptme/gptme#7877)."""

import os
import sys
from pathlib import Path
from typing import TYPE_CHECKING

from gptme.eval import execute
from gptme.eval.agents import Agent

if TYPE_CHECKING:
    from gptme.eval.types import EvalSpec


class HangingAgent(Agent):
    """Leaves buffered output, an exit callback and a temp workspace, then hangs."""

    def act(
        self, files: dict[str, str | bytes] | None, prompt: str
    ) -> dict[str, str | bytes]:
        import atexit
        import time

        from gptme.eval.filestore import FileStore

        marker_dir = Path(os.environ["GPTME_TEST_EVAL_MARKERS"])
        print("partial-output-without-newline", end="")
        sys.stderr.write("partial-error")
        atexit.register(lambda: (marker_dir / "atexit").write_text("ran"))
        store = FileStore()
        (marker_dir / "temp_workspace").write_text(str(store.working_dir))
        try:
            time.sleep(120)
        finally:
            (marker_dir / "finally").write_text("ran")
        return {}


def test_execute_timeout_forced_termination_guarantees(tmp_path, monkeypatch):
    """Pin which output and resources survive a real execute() timeout.

    Kept: stdout/stderr captured before SIGTERM. Cleaned up: FileStore temp
    workspaces (their atexit hook cannot run). Lost by design: ``finally``
    blocks and ``atexit`` callbacks of the killed eval process.
    """
    monkeypatch.setenv("GPTME_TEST_EVAL_MARKERS", str(tmp_path))
    test: EvalSpec = {
        "name": "forced-termination",
        "files": {},
        "prompt": "hang",
        "run": "true",
        "expect": {},
    }
    agent = HangingAgent(model="claude-code/test")

    result = execute(test=test, agent=agent, timeout=2, parallel=True)

    assert result.status == "timeout"
    assert result.gen_stdout == "partial-output-without-newline"
    assert result.gen_stderr == "partial-error"
    temp_workspace = Path((tmp_path / "temp_workspace").read_text())
    assert not temp_workspace.exists()
    assert not (tmp_path / "atexit").exists()
    assert not (tmp_path / "finally").exists()


def test_filestore_cleanup_all_skips_directories_of_other_processes(tmp_path):
    """A forked eval process must not delete a temp dir its parent still uses."""
    from gptme.eval.filestore import FileStore

    inherited = tmp_path / "inherited"
    inherited.mkdir()
    FileStore._temp_dirs[inherited] = os.getpid() + 1
    try:
        FileStore._cleanup_all()
        assert inherited.exists()
    finally:
        FileStore._temp_dirs.pop(inherited, None)
