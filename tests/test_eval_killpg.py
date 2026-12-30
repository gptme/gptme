"""Tests for eval process-group cleanup (_graceful_killpg), gptme/gptme#7728."""

import os
import signal
import subprocess
import sys
import time
from multiprocessing.process import BaseProcess
from pathlib import Path

import pytest

from gptme.eval.agents import Agent
from gptme.eval.run import execute
from gptme.eval.types import EvalResult

pytestmark = [
    pytest.mark.slow,
    pytest.mark.skipif(sys.platform == "win32", reason="process groups are POSIX"),
]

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
group = os.getpgrp()
assert os.getpgid(child.pid) == group
signal.signal(signal.SIGTERM, signal.SIG_IGN)
if sys.argv[3] == 'detach':
    os.setpgid(0, os.getpgid(os.getppid()))
    assert os.getpgrp() != group
    assert os.getpgid(child.pid) == group
start = time.time()
_graceful_killpg(group, grace_period=float(sys.argv[2]))
assert os.getpgrp() != group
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


def _cleanup_seconds(
    child_code: str, grace: float, detach_first: bool = False
) -> float:
    p = subprocess.run(
        [
            sys.executable,
            "-c",
            _KILLPG_SCRIPT,
            child_code,
            str(grace),
            "detach" if detach_first else "stay",
        ],
        check=False,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert p.returncode == 0, p.stderr
    assert p.stdout.startswith("SURVIVED")
    return float(p.stdout.split()[1])


@pytest.mark.skipif(not hasattr(os, "waitid"), reason="requires non-reaping waitid")
def test_exited_child_keeps_its_pid_until_reaped():
    """Natural exit does not free the PID used by the parent's killpg call."""
    child = subprocess.Popen([sys.executable, "-c", "pass"])
    try:
        exited = os.waitid(os.P_PID, child.pid, os.WEXITED | os.WNOWAIT)
        assert exited is not None and exited.si_pid == child.pid
        assert os.getpgid(child.pid) == os.getpgrp()
    finally:
        child.wait(timeout=5)


_STATUS_SCRIPT = """
import os, subprocess, sys
from gptme.eval.run import _graceful_killpg
os.setpgrp()
group = os.getpgrp()
child = subprocess.Popen(
    [sys.executable, '-c', 'raise SystemExit(3)'],
    start_new_session=sys.argv[1] == 'own_group',
)
exited = os.waitid(os.P_PID, child.pid, os.WEXITED | os.WNOWAIT)
assert exited.si_status == 3
_graceful_killpg(group, grace_period=1)
print('STATUS', child.wait(timeout=5))
"""


@pytest.mark.skipif(not hasattr(os, "WNOWAIT"), reason="requires non-reaping waitid")
@pytest.mark.parametrize(
    ("placement", "expected"),
    [
        # Terminal teardown reaps it: Python then reads ECHILD as status 0.
        pytest.param("in_group", 0, id="group-member-status-is-lost"),
        pytest.param("own_group", 3, id="own-session-keeps-status"),
    ],
)
def test_cleanup_takes_over_exit_status_of_group_children(
    placement: str, expected: int
):
    """Group cleanup reaps exited members, so a ``Popen`` of theirs loses its status.

    gptme/gptme#7879: a child that failed (exit 3) reads as 0 afterwards. That is
    accepted because ``act_process`` is the only caller, runs it after the eval
    result is stored, and reads no child status afterwards. Children of
    ``execenv`` start their own session, so they are outside the group and keep
    their status. A new caller that needs a status must read it first.
    """
    p = subprocess.run(
        [sys.executable, "-c", _STATUS_SCRIPT, placement],
        check=False,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert p.returncode == 0, p.stderr
    assert p.stdout.split() == ["STATUS", str(expected)]


def test_cleanup_does_not_wait_for_or_kill_the_caller():
    """The child dies of SIGTERM, so there is nothing left to wait for."""
    child = "import time; print(1, flush=True); time.sleep(60)"
    assert _cleanup_seconds(child, grace=10) < 5


@pytest.mark.parametrize("detach_first", [False, True])
def test_cleanup_kills_a_child_that_ignores_sigterm(detach_first: bool):
    """The child stays in its group when the worker leaves, and gets killed."""
    bystander = subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep(60)"], start_new_session=True
    )
    try:
        assert _cleanup_seconds(_STUBBORN, grace=0.5, detach_first=detach_first) >= 0.5
        assert bystander.poll() is None
    finally:
        bystander.kill()
        bystander.wait(timeout=5)


class _OverrunningAgent(Agent):
    """Would finish when the timeout's SIGTERM handler returns."""

    def act(self, files, prompt):
        print("partial output")
        Path(prompt).write_text("ready", encoding="utf-8")
        signal.pause()
        return {}


class _NoGroupAgent(Agent):
    """Ignores SIGTERM and gives up its process group, so the parent must kill it."""

    def act(self, files, prompt):
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        os.setpgid(0, os.getpgid(os.getppid()))
        Path(prompt).write_text("ready", encoding="utf-8")
        time.sleep(60)
        return {}


class _StubbornChildAgent(Agent):
    """Leaves a child that ignores SIGTERM; its PID goes to the file ``prompt``."""

    wait_for_timeout = True
    child_code = _STUBBORN

    def act(self, files, prompt):
        child = subprocess.Popen(
            [sys.executable, "-c", self.child_code], stdout=subprocess.PIPE, text=True
        )
        assert child.stdout is not None
        # Publication follows the child's acknowledgment that SIGTERM is ignored.
        Path(prompt).write_text(child.stdout.readline(), encoding="utf-8")
        if self.wait_for_timeout:
            signal.pause()
        return {}


class _CompletingChildAgent(_StubbornChildAgent):
    wait_for_timeout = False


class _InterruptingChildAgent(_CompletingChildAgent):
    # Signal precisely when the real worker starts its graceful cleanup.
    child_code = (
        "import os, signal, time; "
        "signal.signal(signal.SIGTERM, "
        "lambda *_: os.kill(os.getppid(), signal.SIGINT)); "
        "print(os.getpid(), flush=True); time.sleep(60)"
    )

    def act(self, files, prompt):
        # A shell starts background jobs with SIGINT ignored, and the worker keeps
        # it so. The interrupt would do nothing and cleanup take its whole grace.
        signal.signal(signal.SIGINT, signal.default_int_handler)
        return super().act(files, prompt)


class _InterruptingTimeoutChildAgent(_InterruptingChildAgent):
    wait_for_timeout = True


class _InterruptingErrorChildAgent(_InterruptingChildAgent):
    def act(self, files, prompt):
        super().act(files, prompt)
        raise RuntimeError("agent failed")


class _InterruptingExpiredChildAgent(_InterruptingChildAgent):
    def act(self, files, prompt):
        super().act(files, prompt)
        raise subprocess.TimeoutExpired("test-agent", 1)


_TIMEOUT = 30  # only a hang gets there


def _execute_with_timeout(
    agent: type[Agent], prompt: str = "", timeout: int = 2
) -> EvalResult:
    return execute(
        test={
            "name": "overrun",
            "files": {},
            "prompt": prompt,
            "run": "true",
            "expect": {},
        },
        agent=agent(model="test/model"),
        timeout=timeout,
        parallel=True,
    )


@pytest.fixture
def expire_when_ready(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    """Let the eval's timeout expire as soon as the agent has written this file.

    A short real timeout also counts the worker's start, which takes seconds on a
    loaded machine that spawns workers (macOS), so it can expire before the agent runs.
    """
    ready = tmp_path / "ready"
    join = BaseProcess.join

    def join_until_ready(self: BaseProcess, timeout: float | None = None) -> None:
        if timeout != _TIMEOUT:
            return join(self, timeout)
        deadline = time.monotonic() + timeout
        while self.is_alive() and time.monotonic() < deadline:
            if ready.exists() and ready.read_text(encoding="utf-8"):
                return None
            time.sleep(0.02)
        return None

    monkeypatch.setattr(BaseProcess, "join", join_until_ready)
    return ready


def test_timed_out_eval_does_not_go_on_to_report_success(expire_when_ready: Path):
    """The worker must exit after SIGTERM, not go back into the agent.

    What it had captured until then is kept.
    """
    result = _execute_with_timeout(_OverrunningAgent, str(expire_when_ready), _TIMEOUT)
    assert result.status == "timeout"
    assert "partial output" in result.gen_stdout


def test_killing_a_worker_without_its_own_group_spares_the_parent(
    expire_when_ready: Path,
):
    """There is no group with the worker's PID, so only the worker is killed."""
    bystander = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    try:
        assert (
            _execute_with_timeout(
                _NoGroupAgent, str(expire_when_ready), _TIMEOUT
            ).status
            == "timeout"
        )
        assert expire_when_ready.exists()
        assert bystander.poll() is None
    finally:
        bystander.kill()
        bystander.wait()


@pytest.mark.parametrize(
    ("agent", "expected"),
    [
        (_StubbornChildAgent, "timeout"),
        (_CompletingChildAgent, "success"),
        pytest.param(_InterruptingChildAgent, "success", id="interrupted-cleanup"),
        pytest.param(
            _InterruptingTimeoutChildAgent, "timeout", id="interrupted-sigterm"
        ),
        pytest.param(_InterruptingErrorChildAgent, "error", id="interrupted-error"),
        pytest.param(
            _InterruptingExpiredChildAgent, "timeout", id="interrupted-expired"
        ),
    ],
)
def test_eval_leaves_no_child(
    request: pytest.FixtureRequest,
    tmp_path: Path,
    agent: type[_StubbornChildAgent],
    expected: str,
):
    """Both normal completion and the parent's timeout clean up stubborn children."""
    if agent.wait_for_timeout:
        pid_file = request.getfixturevalue("expire_when_ready")
    else:
        pid_file = tmp_path / "pid"
    status = _execute_with_timeout(agent, str(pid_file), _TIMEOUT).status
    pid = int(pid_file.read_text(encoding="utf-8"))
    try:
        assert status == expected
        deadline = time.time() + 5
        while _is_running(pid) and time.time() < deadline:
            time.sleep(0.05)
        assert not _is_running(pid)
    finally:
        if _is_running(pid):
            os.kill(pid, signal.SIGKILL)
