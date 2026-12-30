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
from gptme.eval.types import EvalResult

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
        print("partial output")
        time.sleep(2.5)
        return {}


class _NoGroupAgent(Agent):
    """Ignores SIGTERM and gives up its process group, so the parent must kill it."""

    def act(self, files, prompt):
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        os.setpgid(0, os.getpgid(os.getppid()))
        time.sleep(60)
        return {}


class _StubbornChildAgent(Agent):
    """Leaves a child that ignores SIGTERM; its PID goes to the file ``prompt``."""

    def act(self, files, prompt):
        with open(prompt, "w", encoding="utf-8") as f:
            subprocess.Popen([sys.executable, "-c", _STUBBORN], stdout=f)
        time.sleep(60)
        return {}


def _execute_with_timeout(agent: type[Agent], prompt: str = "") -> EvalResult:
    return execute(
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


def test_timed_out_eval_does_not_go_on_to_report_success():
    """The worker must exit after SIGTERM, not go back into the agent.

    What it had captured until then is kept.
    """
    result = _execute_with_timeout(_OverrunningAgent)
    assert result.status == "timeout"
    assert "partial output" in result.gen_stdout


def test_killing_a_worker_without_its_own_group_spares_the_parent():
    """There is no group with the worker's PID, so only the worker is killed."""
    bystander = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    try:
        assert _execute_with_timeout(_NoGroupAgent).status == "timeout"
        assert bystander.poll() is None
    finally:
        bystander.kill()
        bystander.wait()


def test_timed_out_eval_leaves_no_child(tmp_path: Path):
    """The parent stops waiting before the worker's own SIGKILL is due."""
    pid_file = tmp_path / "pid"
    status = _execute_with_timeout(_StubbornChildAgent, str(pid_file)).status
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
