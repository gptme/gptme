"""Offline process fixture for the pipeline interpreter-shutdown regression."""

import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any
from unittest.mock import patch

from gptme.cli import main as cli
from gptme.tools.subagent import api, batch, execution, subagent_pipeline
from gptme.tools.subagent.types import Subagent


def main(root: Path, phase: str) -> None:
    release = root / "release"
    ready = root / "ready"
    spawned = batch.subagent
    terminate = execution._terminate_pipeline_subprocess
    monitor = execution._monitor_subprocess
    monitor_finished = threading.Event()

    def wait_for(path: Path) -> None:
        until = time.monotonic() + 12
        while not path.exists():
            if time.monotonic() >= until:
                raise RuntimeError(f"timed out waiting for {path}")
            time.sleep(0.01)

    def launch(**kwargs: object) -> subprocess.Popen:
        process = subprocess.Popen(
            [
                sys.executable,
                "-c",
                """
import os, signal, sys, time
from pathlib import Path
from typing import Any
from unittest.mock import patch
signal.signal(signal.SIGTERM, signal.SIG_IGN)
ready = Path(sys.argv[1])
ready.write_text(str(os.getpid()))
if sys.argv[2] == "healthy":
    time.sleep(0.2)
else:
    until = time.monotonic() + 18
    while not ready.with_name("force-exit").exists() and time.monotonic() < until:
        time.sleep(0.02)
""",
                str(ready),
                phase,
            ],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        wait_for(ready)
        if phase == "unpublished":
            wait_for(release)
        return process

    def spawn(**kwargs: Any) -> Subagent:
        attempt = spawned(**kwargs)
        if phase == "late-return":
            # The attempt has been published, but the item worker has not
            # yet returned from spawn to register it. The declaration before
            # launcher.start() must be enough for the timeout sweep to find it.
            until = time.monotonic() + 12
            while attempt.process is None:
                if time.monotonic() >= until:
                    raise RuntimeError("subprocess did not publish")
                time.sleep(0.01)
            wait_for(release)
        return attempt

    def reap(attempt: Subagent, process: subprocess.Popen) -> None:
        with (root / "cancel").open("a") as calls:
            calls.write("reaper\n")
        terminate(attempt, process)
        (root / "reaped").write_text(str(process.returncode))

    def monitor_child(attempt: Subagent) -> None:
        monitor(attempt)
        if phase == "healthy":
            # A healthy stage can return its result while its daemon monitor
            # is still finishing unrelated bookkeeping.
            monitor_finished.set()
            threading.Event().wait(10)

    # These hooks outlive main(): the fixture observes workers running while
    # this interpreter is exiting.
    patch.object(cli, "get_logdir", lambda name: root / name).start()
    patch.object(api, "current_workspace", lambda: root).start()
    patch.object(execution, "_run_subagent_subprocess", launch).start()
    patch.object(execution, "_terminate_pipeline_subprocess", reap).start()
    patch.object(execution, "_monitor_subprocess", monitor_child).start()
    patch.object(batch, "subagent", spawn).start()
    rows = subagent_pipeline(
        [("item", "offline fixture")],
        lambda item, prev: item,
        timeout=5 if phase == "healthy" else 1.5,
        use_subprocess=True,
        model="test/test",
        workdir=root,
    )
    assert ready.exists(), rows
    if phase == "healthy":
        assert rows[0][0]["status"] not in ("running", "timeout"), rows
        assert monitor_finished.wait(2)
    else:
        assert rows[0][0]["status"] == "timeout", rows
    (root / "snapshot").touch()
    # Return immediately: no joins and no atexit hook waiting for the child.


if __name__ == "__main__":
    main(Path(sys.argv[1]), sys.argv[2])
