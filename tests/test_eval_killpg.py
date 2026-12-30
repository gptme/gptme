"""Tests for eval process-group cleanup (_graceful_killpg), gptme/gptme#7728."""

import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

from gptme.eval.agents import Agent
from gptme.eval.run import execute

pytestmark = pytest.mark.skipif(
    sys.platform == "win32", reason="process groups are POSIX"
)

_STUBBORN = (
    "import os, signal, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); "
    "print(os.getpid(), flush=True); time.sleep(60)"
)

_KILLPG_SCRIPT = """
import os, signal, subprocess, sys, time
from gptme.eval.run import _graceful_killpg
os.setpgrp()
child = subprocess.Popen([sys.executable, '-c', sys.argv[1]], stdout=subprocess.PIPE)
child.stdout.readline()
signal.signal(signal.SIGTERM, signal.SIG_IGN)
start = time.time()
_graceful_killpg(os.getpgrp(), grace_period=float(sys.argv[2]))
print('SURVIVED %.2f' % (time.time() - start))
child.wait(timeout=5)
"""


def _is_running(pid: int) -> bool:
    out = subprocess.run(
        ["ps", "-o", "stat=", "-p", str(pid)],
        check=False,
        capture_output=True,
        text=True,
    ).stdout.strip()
    return bool(out) and not out.startswith("Z")


def _cleanup_seconds(child_code: str, grace: float) -> float:
    p = subprocess.run(
        [sys.executable, "-c", _KILLPG_SCRIPT, child_code, str(grace)],
        check=False,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert p.returncode == 0, p.stderr
    assert p.stdout.startswith("SURVIVED")
    return float(p.stdout.split()[1])


def test_cleanup_does_not_wait_for_or_kill_the_caller():
    """The child dies of SIGTERM, so there is nothing left to wait for."""
    child = "import time; print(1, flush=True); time.sleep(60)"
    assert _cleanup_seconds(child, grace=10) < 5


def test_cleanup_kills_a_child_that_ignores_sigterm():
    """``child.wait()`` in the script only returns in time if it was killed."""
    assert _cleanup_seconds(_STUBBORN, grace=0.5) >= 0.5


class _OverrunningAgent(Agent):
    """Finishes just after the timeout."""

    def act(self, files, prompt):
        time.sleep(2.5)
        return {}


class _StubbornChildAgent(Agent):
    """Leaves a child that ignores SIGTERM; its PID goes to the file ``prompt``."""

    def act(self, files, prompt):
        with open(prompt, "w", encoding="utf-8") as f:
            subprocess.Popen([sys.executable, "-c", _STUBBORN], stdout=f)
        time.sleep(60)
        return {}


def _execute_with_timeout(agent: type[Agent], prompt: str) -> str:
    result = execute(
        test={
            "name": "overrun",
            "files": {},
            "prompt": prompt,
            "run": "true",
            "expect": {},
        },
        agent=agent(model="test/model"),
        timeout=2,
        parallel=True,
    )
    return result.status


def test_timed_out_eval_does_not_go_on_to_report_success():
    """The worker must exit after SIGTERM, not go back into the agent."""
    assert _execute_with_timeout(_OverrunningAgent, "") == "timeout"


def test_timed_out_eval_leaves_no_child(tmp_path: Path):
    """The parent stops waiting before the worker's own SIGKILL is due."""
    pid_file = tmp_path / "pid"
    status = _execute_with_timeout(_StubbornChildAgent, str(pid_file))
    pid = int(pid_file.read_text(encoding="utf-8"))
    try:
        assert status == "timeout"
        deadline = time.time() + 5
        while _is_running(pid) and time.time() < deadline:
            time.sleep(0.05)
        assert not _is_running(pid)
    finally:
        if _is_running(pid):
            os.kill(pid, signal.SIGKILL)
