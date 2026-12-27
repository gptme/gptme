"""Keep a made-up PID in a test from hitting a real process.

A test that fakes a process with ``pid = 12345`` and forgets to fake the kill
sends a real signal to whoever has that number on this machine. With PID 1 it is
worse: ``os.killpg(1, SIGKILL)`` is ``kill(-1)``, every process of the user.

While the tests run, ``os.kill`` and ``os.killpg`` therefore answer "no such
process" for anything the test run cannot have started: PID 1, "everything", our
own process group, and processes that are older than the test run. Signal 0 only
asks whether a process exists, so it always goes through.

It covers this Python process and its forks (``Popen.kill`` included), not a
``kill`` in a shell command or in a Python that a test starts.
"""

import errno
import os
import subprocess
import sys
from io import FileIO

# Bound here, so a test that patches os doesn't change the guard.
_real_kill = os.kill
_real_killpg = getattr(os, "killpg", None)  # Windows has none
_real_getpgid = getattr(os, "getpgid", None)
_listdir = os.listdir


def _start_ticks(pid: int) -> int | None:
    """Field 22 of ``/proc/<pid>/stat``, or None without procfs or process.

    gptme has the same function, but it reads with ``Path.read_text``, and tests
    that patch that would switch the guard off.
    """
    try:
        with FileIO(f"/proc/{pid}/stat") as file:
            return int(file.read().rsplit(b")", 1)[1].split()[19])
    except OSError:
        return None


def _process_of(pid: int) -> int:
    """The process that thread ``pid`` belongs to, or ``pid`` itself.

    ``kill`` also takes a thread ID and signals the thread's whole process, but
    ``/proc/<tid>/stat`` has the start time of the thread.
    """
    try:
        with FileIO(f"/proc/{pid}/status") as file:
            for line in file.read().splitlines():
                if line.startswith(b"Tgid:"):
                    return int(line.split()[1])
    except OSError:
        pass
    return pid


_run_started = _start_ticks(os.getpid())
# Without procfs (macOS): the PIDs and process groups there were at the start.
# If the numbers wrap around during the run, a new process can get an old one's PID
# and is spared too: a leaked process then, never a kill of somebody else's.
_pids_before: set[int] = set()
_groups_before: set[int] = set()


def _process_is_older(pid: int) -> bool:
    if _run_started is None:
        return pid in _pids_before
    started = _start_ticks(_process_of(pid))
    return started is not None and started < _run_started


def _group_is_older(pgid: int) -> bool:
    if _run_started is None:
        return pgid in _groups_before
    if _start_ticks(pgid) is not None:
        return _process_is_older(pgid)
    # The leader is gone, but the group lives on while it has members.
    return any(
        _process_is_older(int(entry))
        for entry in _listdir("/proc")
        if entry.isdigit() and _pgid(int(entry)) == pgid
    )


def _pgid(pid: int) -> int | None:
    assert _real_getpgid is not None
    try:
        return _real_getpgid(pid)
    except OSError:
        return None


def _no_such_process() -> ProcessLookupError:
    return ProcessLookupError(errno.ESRCH, os.strerror(errno.ESRCH))


def kill(pid: int, sig: int, /) -> None:
    if sig != 0:
        # 0 is our own group, -1 is everything, and below that it is a group.
        if -1 <= pid <= 1:
            raise _no_such_process()
        if _process_is_older(pid) if pid > 1 else _group_is_older(-pid):
            raise _no_such_process()
    _real_kill(pid, sig)


def killpg(pgid: int, sig: int, /) -> None:
    assert _real_killpg is not None
    if sig != 0 and (pgid <= 1 or _group_is_older(pgid)):
        raise _no_such_process()
    _real_killpg(pgid, sig)


def install() -> None:
    """Guard ``os.kill`` and ``os.killpg`` for the rest of this process."""
    if sys.platform == "win32":
        return
    if _run_started is None:
        listing = subprocess.run(
            ["ps", "-axo", "pid=,pgid="], capture_output=True, text=True, check=True
        ).stdout
        for line in listing.splitlines():
            pid, pgid = map(int, line.split())
            if pid != os.getpid():
                _pids_before.add(pid)
                _groups_before.add(pgid)
    os.kill = kill
    os.killpg = killpg
