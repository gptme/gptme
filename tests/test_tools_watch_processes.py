"""What a watch starts: Ctrl-C leaves it alone, cancel and exit stop all of it."""

import contextlib
import os
import shlex
import signal
import subprocess
import sys
import threading
import time
from collections.abc import Generator
from pathlib import Path

import pytest

from gptme.message import Message
from gptme.tools import watch

pytestmark = pytest.mark.skipif(os.name == "nt", reason="POSIX process groups")


@pytest.fixture(autouse=True)
def _stop_all() -> Generator[None, None, None]:
    yield
    watch._stop_watches()
    for w in watch._watches.values():
        if w.thread is not None:
            w.thread.join(timeout=2)
    watch._watches.clear()
    watch._pending_deliveries.clear()


def _watch(args: str) -> Message:
    out = watch._watch(args, None, None)
    assert isinstance(out, Message)
    return out


def _wait_until(condition, timeout: float = 5) -> bool:
    end = time.monotonic() + timeout
    while not condition():
        if time.monotonic() > end:
            return False
        time.sleep(0.02)
    return True


def _gone(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return True
    # In a container nothing may reap an orphan: ended, but still in the list.
    state = subprocess.run(
        ["ps", "-o", "stat=", "-p", str(pid)],
        capture_output=True,
        text=True,
        check=False,
    ).stdout.strip()
    return state.startswith("Z")


def _child_command(pidfile: Path, *, ignore_term: bool = False) -> str:
    """A command whose work is done by a child of the shell, as `make test`."""
    script = pidfile.with_suffix(".sh")
    trap = "trap '' TERM; " if ignore_term else ""
    script.write_text(
        f"({trap}exec sleep 60) &\necho $! > {pidfile}.tmp\n"
        f"mv {pidfile}.tmp {pidfile}\nwait\n"
    )
    return f"bash {shlex.quote(str(script))}"


@pytest.mark.parametrize("verb", ["run", "stream", "until"])
def test_ctrl_c_does_not_reach_watched_process(tmp_path: Path, verb: str):
    """The terminal sends Ctrl-C to gptme's whole process group."""
    pidfile = tmp_path / "pid"
    _watch(f"{verb} {_child_command(pidfile)}")
    assert _wait_until(pidfile.exists)
    child = int(pidfile.read_text())
    assert os.getpgid(child) != os.getpgrp()


@pytest.mark.parametrize("verb", ["run", "stream", "until"])
def test_cancel_stops_the_command_below_the_shell(tmp_path: Path, verb: str):
    pidfile = tmp_path / "pid"
    out = _watch(f"{verb} {_child_command(pidfile)}")
    assert _wait_until(pidfile.exists)
    child = int(pidfile.read_text())
    assert not _gone(child)
    _watch(f"cancel {out.content.split()[2]}")
    assert _wait_until(lambda: _gone(child)), "cancelled, but still running"


def test_cancel_stops_a_child_that_ignores_sigterm(tmp_path: Path):
    pidfile = tmp_path / "pid"
    command = _child_command(pidfile, ignore_term=True)
    out = _watch(f"run {command}")
    assert _wait_until(pidfile.exists)
    child = int(pidfile.read_text())
    _watch(f"cancel {out.content.split()[2]}")
    assert _wait_until(lambda: _gone(child)), "cancelled, but still running"


def test_exit_stops_what_finished_commands_left_at_the_same_time(tmp_path: Path):
    """A closing terminal doesn't wait two seconds for each of them."""
    pidfiles = [tmp_path / f"pid{i}" for i in range(4)]
    for pidfile in pidfiles:
        script = pidfile.with_suffix(".sh")
        script.write_text(
            f"(trap '' TERM; exec sleep 60) >/dev/null 2>&1 &\necho $! > {pidfile}\n"
        )
        _watch(f"run bash {shlex.quote(str(script))}")
    assert _wait_until(lambda: all(w.fired for w in watch._watches.values()))
    children = [int(pidfile.read_text()) for pidfile in pidfiles]
    start = time.monotonic()
    watch._stop_watches()
    assert time.monotonic() - start < 5, "stopped one after the other"
    for child in children:
        assert _wait_until(lambda pid=child: _gone(pid)), "still running"


@pytest.mark.parametrize("verb", ["run", "stream", "until"])
def test_ctrl_c_while_arming_leaves_no_unknown_command(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, verb: str
):
    """Ctrl-C lands on the arming thread, even right after the command started."""
    arming = threading.current_thread()
    started: list[subprocess.Popen] = []
    popen = subprocess.Popen

    def interrupted_popen(*args, **kwargs):
        proc = popen(*args, **kwargs)
        started.append(proc)
        if threading.current_thread() is arming:
            raise KeyboardInterrupt
        return proc

    monkeypatch.setattr(watch.subprocess, "Popen", interrupted_popen)
    try:
        with contextlib.suppress(KeyboardInterrupt):
            _watch(f"{verb} sleep 60")
        assert _wait_until(lambda: bool(started))
        watch._stop_watches()
        assert _wait_until(lambda: started[0].poll() is not None), "still running"
    finally:
        for proc in started:
            if proc.poll() is None:
                os.killpg(proc.pid, signal.SIGKILL)
                proc.wait()


def test_ctrl_c_before_the_thread_starts_leaves_no_armed_watch(
    monkeypatch: pytest.MonkeyPatch,
):
    def interrupted_start(self):
        raise KeyboardInterrupt

    with monkeypatch.context() as m:
        m.setattr(threading.Thread, "start", interrupted_start)
        with pytest.raises(KeyboardInterrupt):
            _watch("run sleep 60")
    (w,) = watch._watches.values()
    assert w.status == "cancelled"
    assert w.proc is None
    w.thread = None  # never started, so the fixture can't join it


@pytest.mark.parametrize("verb", ["run", "stream"])
def test_a_command_that_cannot_start_is_not_called_armed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, verb: str
):
    """E.g. the workspace was deleted: the error comes at once, as a tool error."""
    monkeypatch.setattr(watch, "current_workspace", lambda: tmp_path / "deleted")
    with pytest.raises(FileNotFoundError):
        _watch(f"{verb} sleep 60")
    assert not watch._watches
    assert not watch.take_queued_watch_events(None)


@pytest.mark.parametrize("verb", ["run", "stream"])
def test_ctrl_c_while_the_command_starts_stops_it(
    monkeypatch: pytest.MonkeyPatch, verb: str
):
    """Ctrl-C ends the wait for the start; the command may come up after it."""
    started: list[subprocess.Popen] = []
    interrupted = threading.Event()
    popen = subprocess.Popen

    def slow_popen(*args, **kwargs):
        assert interrupted.wait(timeout=5)
        proc = popen(*args, **kwargs)
        started.append(proc)
        return proc

    def interrupted_result(self, timeout=None):
        interrupted.set()
        raise KeyboardInterrupt

    monkeypatch.setattr(watch.subprocess, "Popen", slow_popen)
    monkeypatch.setattr(watch.Future, "result", interrupted_result)
    with pytest.raises(KeyboardInterrupt):
        _watch(f"{verb} sleep 60")
    (w,) = watch._watches.values()
    assert w.status == "cancelled"
    assert w.thread is not None
    w.thread.join(timeout=5)
    assert all(proc.poll() is not None for proc in started), "still running"


def _leaving_command(pidfile: Path, code: int = 0) -> str:
    """A command that starts something in the background and exits, as `./start.sh`."""
    script = pidfile.with_suffix(".sh")
    script.write_text(
        f"sleep 60 >/dev/null 2>&1 &\necho $! >> {pidfile}\nexit {code}\n"
    )
    return f"bash {shlex.quote(str(script))}"


@pytest.mark.parametrize("verb", ["run", "stream", "until"])
def test_cancel_stops_what_a_finished_command_left(tmp_path: Path, verb: str):
    pidfile = tmp_path / "pid"
    out = _watch(f"{verb} {_leaving_command(pidfile)}")
    watch_id = out.content.split()[2]
    w = watch._watches[watch_id]
    assert _wait_until(lambda: w.fired)
    assert w.proc is not None and w.proc.poll() is not None
    child = int(pidfile.read_text())
    assert not _gone(child)
    _watch(f"cancel {watch_id}")
    assert _wait_until(lambda: _gone(child)), "cancelled, but still running"


def test_cancel_stops_the_child_of_a_shell_that_ends_meanwhile(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """The shell may end between the look at it and the look at its group."""
    pidfile = tmp_path / "pid"
    proc = subprocess.Popen(
        f"exec {_leaving_command(pidfile)}", shell=True, start_new_session=True
    )
    poll = proc.poll
    proc.wait()
    child = int(pidfile.read_text())
    answers = iter([None, None])  # still running, for _group_left and _signal_proc
    monkeypatch.setattr(proc, "poll", lambda: next(answers, poll()))
    try:
        watch._kill_proc(proc)
        assert _wait_until(lambda: _gone(child)), "cancelled, but still running"
    finally:
        with contextlib.suppress(ProcessLookupError):
            os.kill(child, signal.SIGKILL)


def test_cancel_stops_what_every_probe_left(tmp_path: Path):
    pidfile = tmp_path / "pid"
    command = _leaving_command(pidfile, code=1)
    out = _watch(f"until {command} --every 0.1s")
    assert _wait_until(
        lambda: pidfile.exists() and len(pidfile.read_text().split()) >= 3
    )
    _watch(f"cancel {out.content.split()[2]}")
    for pid in pidfile.read_text().split():
        assert _wait_until(lambda pid=int(pid): _gone(pid)), (
            "a probe's child still runs"
        )


def test_no_command_starts_after_cancel(tmp_path: Path):
    """The poller may be just before its next probe when the watch is cancelled."""
    w = watch.Watch(
        id="w", kind="until", description="", created=time.time(), cwd=tmp_path
    )
    watch._cancel(w)
    assert watch._start(w, "touch started") is None
    assert w.proc is None


def test_until_cancelled_just_before_a_probe_ends_without_one(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    w = watch.Watch(
        id="w", kind="until", description="", created=time.time(), cwd=tmp_path
    )
    start = watch._start

    def cancelled_start(*args, **kwargs):
        watch._cancel(w)  # after the poller looked at w.cancelled
        return start(*args, **kwargs)

    monkeypatch.setattr(watch, "_start", cancelled_start)
    watch._poll_until(w, "touch started", every=0)
    assert not (tmp_path / "started").exists()
    assert not w.fired


def test_a_command_in_gptmes_own_group_is_stopped_alone():
    """Signalling its group would end gptme itself."""
    proc = subprocess.Popen(
        ["bash", "-c", "trap '' TERM; echo ready; while :; do sleep 0.1; done"],
        stdout=subprocess.PIPE,
    )
    try:
        assert proc.stdout is not None
        assert proc.stdout.readline() == b"ready\n"
        assert os.getpgid(proc.pid) == os.getpgrp()
        watch._kill_proc(proc)
        assert proc.returncode == -signal.SIGKILL
    finally:
        proc.kill()
        proc.wait()
        if proc.stdout is not None:
            proc.stdout.close()


def test_a_pid_reused_by_another_user_is_left_alone(monkeypatch: pytest.MonkeyPatch):
    """Looking at such a process is refused, and nothing may be sent to its group."""
    ended = subprocess.Popen(["true"])
    ended.wait()
    signalled = []

    def refused(pid: int, signum: int) -> None:
        raise PermissionError

    monkeypatch.setattr(watch.os, "kill", refused)
    monkeypatch.setattr(watch.os, "killpg", lambda *args: signalled.append(args))
    watch._kill_proc(ended)
    assert not signalled


def test_a_reused_pid_is_left_alone(tmp_path: Path):
    """Long after a command ended, its PID can belong to an unrelated process."""
    other = subprocess.Popen(["sleep", "60"], start_new_session=True)
    try:
        ended = subprocess.Popen(["true"])
        ended.wait()
        ended.pid = other.pid
        watch._kill_proc(ended)
        time.sleep(0.1)
        assert other.poll() is None
    finally:
        other.kill()
        other.wait()


def test_watched_process_stops_when_gptme_exits(tmp_path: Path):
    pidfile = tmp_path / "pid"
    script = (
        "import sys, time; from pathlib import Path; "
        "from gptme.tools.watch import _watch; "
        "_watch('run ' + sys.argv[1], None, None); "
        "p = Path(sys.argv[2])\n"
        "while not p.exists(): time.sleep(0.02)"
    )
    subprocess.run(
        [sys.executable, "-c", script, _child_command(pidfile), str(pidfile)],
        check=True,
        timeout=30,
        stdout=subprocess.DEVNULL,
    )
    child = int(pidfile.read_text())
    assert _wait_until(lambda: _gone(child)), "gptme is gone, its watch still runs"
