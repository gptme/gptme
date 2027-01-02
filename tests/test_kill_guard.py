"""The guard in conftest.py: a test can't signal a process it didn't start.

Nothing here sends a dangerous signal for real. Either the target is a process of
this test, or the real ``os.kill`` is replaced by a recorder.
"""

import functools
import os
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

import kill_guard
import pytest

pytestmark = pytest.mark.skipif(sys.platform == "win32", reason="POSIX signals only")


@pytest.fixture
def sent(monkeypatch: pytest.MonkeyPatch) -> list[tuple[int, int]]:
    """What this test would have sent to the real os.kill and os.killpg.

    A thread left over from an earlier test may still ask after its own process.
    """
    calls: list[tuple[int, int]] = []
    test_thread = threading.get_ident()

    def record(real, *call) -> None:
        if threading.get_ident() == test_thread:
            calls.append(call)
        else:
            real(*call)

    for name in ("_real_kill", "_real_killpg"):
        real = getattr(kill_guard, name)
        monkeypatch.setattr(kill_guard, name, functools.partial(record, real))
    return calls


@pytest.fixture(params=["procfs", "ps"])
def older_process(request, monkeypatch: pytest.MonkeyPatch):
    """A process group that was there before the "test run", seen in both ways."""
    if request.param == "procfs" and kill_guard._run_started is None:
        pytest.skip("no procfs here")
    process = subprocess.Popen(["sleep", "60"], start_new_session=True)
    if request.param == "procfs":
        ticks = kill_guard._start_ticks(process.pid)
        assert ticks is not None
        monkeypatch.setattr(kill_guard, "_run_started", ticks + 1)
    else:
        monkeypatch.setattr(kill_guard, "_run_started", None)
        monkeypatch.setattr(kill_guard, "_pids_before", {process.pid})
        monkeypatch.setattr(kill_guard, "_groups_before", {process.pid})
    yield process
    monkeypatch.undo()
    process.kill()
    process.wait()


def test_guard_is_on_for_every_test():
    assert os.kill is kill_guard.kill
    assert os.killpg is kill_guard.killpg


@pytest.mark.parametrize("pid", [1, 0, -1])
def test_pid_1_everything_and_own_group_are_refused(pid: int, sent):
    with pytest.raises(ProcessLookupError):
        os.kill(pid, signal.SIGKILL)
    with pytest.raises(ProcessLookupError):
        os.killpg(pid, signal.SIGKILL)
    assert sent == []


def test_older_process_and_its_group_are_refused(older_process, sent):
    pid = older_process.pid
    for send, target in ((os.kill, pid), (os.kill, -pid), (os.killpg, pid)):
        with pytest.raises(ProcessLookupError):
            send(target, signal.SIGKILL)
    assert sent == []


@pytest.mark.parametrize("older_process", ["procfs"], indirect=True)
def test_patched_file_reads_dont_switch_the_guard_off(
    older_process, sent, monkeypatch: pytest.MonkeyPatch
):
    def missing(*args, **kwargs):
        raise FileNotFoundError

    monkeypatch.setattr(Path, "read_text", missing)
    monkeypatch.setattr("builtins.open", missing)
    with pytest.raises(ProcessLookupError):
        os.kill(older_process.pid, signal.SIGKILL)
    assert sent == []


def test_new_thread_of_an_older_process_is_refused(monkeypatch, sent):
    if kill_guard._run_started is None:
        pytest.skip("needs procfs")
    code = (
        "import sys, threading, time\n"
        "input()\n"
        "thread = threading.Thread(target=time.sleep, args=(60,), daemon=True)\n"
        "thread.start()\n"
        "print(thread.native_id, flush=True)\n"
        "sys.stdin.read()\n"
    )
    with subprocess.Popen(
        [sys.executable, "-c", code],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
    ) as process:
        assert process.stdin is not None
        assert process.stdout is not None
        ticks = kill_guard._start_ticks(process.pid)
        assert ticks is not None
        time.sleep(0.05)  # start times count in 1/100 s
        process.stdin.write("\n")
        process.stdin.flush()
        thread_id = int(process.stdout.readline())
        monkeypatch.setattr(kill_guard, "_run_started", ticks + 1)
        thread_ticks = kill_guard._start_ticks(thread_id)
        assert thread_ticks is not None
        assert thread_ticks > ticks, "the thread has to look younger"
        with pytest.raises(ProcessLookupError):
            os.kill(thread_id, signal.SIGTERM)
        assert sent == []


def test_signal_0_still_finds_an_older_process(older_process):
    os.kill(older_process.pid, 0)
    os.killpg(older_process.pid, 0)


def test_older_group_without_its_leader_is_refused(monkeypatch, sent):
    if kill_guard._run_started is None:
        pytest.skip("needs procfs")
    leader = subprocess.Popen(
        ["bash", "-c", "sleep 60 >/dev/null & echo $!"],
        start_new_session=True,
        stdout=subprocess.PIPE,
        text=True,
    )
    member = int(leader.communicate()[0])
    try:
        os.killpg(leader.pid, signal.SIGKILL)  # ours, so it goes through
        assert sent == [(leader.pid, signal.SIGKILL)]
        ticks = kill_guard._start_ticks(member)
        assert ticks is not None
        monkeypatch.setattr(kill_guard, "_run_started", ticks + 1)
        # A test that patches os.listdir doesn't hide the members from the guard.
        monkeypatch.setattr(os, "listdir", lambda *_: [])
        with pytest.raises(ProcessLookupError):
            os.killpg(leader.pid, signal.SIGKILL)
        assert len(sent) == 1
    finally:
        monkeypatch.undo()
        os.kill(member, signal.SIGKILL)


def test_an_older_process_survives_for_real():
    """The whole way, in a Python that starts after its victim."""
    victim = subprocess.Popen(["sleep", "60"], start_new_session=True)
    try:
        time.sleep(0.05)  # start times count in 1/100 s
        code = (
            "import os, signal, sys, kill_guard\n"
            "kill_guard.install()\n"
            "try:\n"
            "    os.killpg(os.getpgid(int(sys.argv[1])), signal.SIGKILL)\n"
            "except ProcessLookupError:\n"
            "    print('refused')\n"
        )
        tests = Path(__file__).parent
        done = subprocess.run(
            [sys.executable, "-c", code, str(victim.pid)],
            env={**os.environ, "PYTHONPATH": str(tests)},
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        assert done.stdout == "refused\n", done.stderr
        time.sleep(0.1)
        assert victim.poll() is None, "the older process was killed"
    finally:
        victim.kill()
        victim.wait()


def test_own_processes_can_still_be_killed():
    for stop in (
        lambda process: os.kill(process.pid, signal.SIGKILL),
        lambda process: os.killpg(process.pid, signal.SIGKILL),
        lambda process: process.kill(),
    ):
        process = subprocess.Popen(["sleep", "60"], start_new_session=True)
        stop(process)
        assert process.wait(timeout=10) == -signal.SIGKILL
