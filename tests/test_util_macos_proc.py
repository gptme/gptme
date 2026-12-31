"""The kernel's answers about processes and pipes on macOS."""

import os
import signal
import subprocess
import sys
import time

import pytest

from gptme.util import macos_proc

pytestmark = pytest.mark.skipif(sys.platform != "darwin", reason="needs macOS")


def _pids() -> set[int]:
    return {pid for pid, _start in macos_proc.running_processes()}


def test_running_processes_lists_the_living_with_a_steady_start_time():
    before = macos_proc.running_processes()
    child = subprocess.Popen(["sleep", "30"])
    try:
        now = macos_proc.running_processes()
        ((_pid, start),) = {p for p in now if p[0] == child.pid}
        assert abs(start / 1_000_000 - time.time()) < 10
        assert {p for p in before if p[0] == os.getpid()} <= now
        child.kill()
        # Not waited for, so it stays as a zombie, which has no descriptors.
        deadline = time.monotonic() + 5
        while child.pid in _pids() and time.monotonic() < deadline:
            time.sleep(0.01)
        assert child.pid not in _pids()
    finally:
        child.kill()
        child.wait()


def test_a_child_that_inherited_the_pipe_shows_the_same_ends():
    read_end, write_end = os.pipe()
    child = subprocess.Popen(["sleep", "30"], stderr=write_end)
    try:
        ours = macos_proc.pipe_ends(os.getpid(), read_end)
        assert all(ours)
        assert macos_proc.pipe_ends(child.pid, 2) == ours[::-1]
        assert 2 in macos_proc.pipe_descriptors(child.pid)
    finally:
        child.kill()
        child.wait()
        os.close(read_end)
        os.close(write_end)


def test_pipe_descriptors_finds_a_high_one_among_few():
    """The kernel cuts the list at a descriptor number, not at a full buffer."""
    resource = pytest.importorskip("resource")
    read_end, write_end = os.pipe()
    limits = resource.getrlimit(resource.RLIMIT_NOFILE)
    try:
        resource.setrlimit(resource.RLIMIT_NOFILE, (4096, limits[1]))
        for high in (300, 3000):
            os.dup2(write_end, high)
            try:
                found = macos_proc.pipe_descriptors(os.getpid())
            finally:
                os.close(high)
            assert {read_end, write_end, high} <= set(found)
    finally:
        resource.setrlimit(resource.RLIMIT_NOFILE, limits)
        os.close(read_end)
        os.close(write_end)


def test_an_orphan_keeps_its_coalition_and_a_service_has_another():
    ours = macos_proc.coalition(os.getpid())
    service = int(subprocess.check_output(["pgrep", "-x", "logd"]).split()[0])
    assert macos_proc.coalition(service) != ours
    # Its parent exits at once, so launchd adopts it, mostly before its exec.
    orphan = int(
        subprocess.check_output(["sh", "-c", "sleep 30 >/dev/null 2>&1 & echo $!"])
    )
    try:
        parent = ["ps", "-o", "ppid=", "-p", str(orphan)]
        deadline = time.monotonic() + 5
        while int(subprocess.check_output(parent)) != 1:
            assert time.monotonic() < deadline
            time.sleep(0.01)
        assert macos_proc.coalition(orphan) == ours
    finally:
        os.kill(orphan, signal.SIGKILL)


def test_failures_are_the_same_errors_as_from_proc():
    child = subprocess.Popen(["true"])
    child.wait()
    with pytest.raises(ProcessLookupError):
        macos_proc.pipe_descriptors(child.pid)
    with pytest.raises(ProcessLookupError):
        macos_proc.coalition(child.pid)
    if os.geteuid():
        with pytest.raises(PermissionError):
            macos_proc.pipe_descriptors(1)
