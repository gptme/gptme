"""Tests for eval process-group cleanup (_graceful_killpg), gptme/gptme#7728."""

import signal
import subprocess
import sys

import pytest

from gptme.eval.run import _pgrp_members

_KILLPG_SCRIPT = """
import os, signal, subprocess, sys, time
from gptme.eval.run import _graceful_killpg
os.setpgrp()
signal.signal(signal.SIGTERM, signal.SIG_IGN)
{setup}
start = time.time()
_graceful_killpg(os.getpgrp(), grace_period={grace})
print('SURVIVED %.2f' % (time.time() - start))
{after}
"""


@pytest.mark.skipif(sys.platform == "win32", reason="process groups are POSIX")
def test_graceful_killpg_does_not_wait_for_or_kill_caller():
    """The caller is in the group and ignores SIGTERM: it must neither stall
    for the whole grace period nor SIGKILL itself (#7728)."""
    code = _KILLPG_SCRIPT.format(setup="", grace=5.0, after="")
    p = subprocess.run(
        [sys.executable, "-c", code],
        check=False,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert p.returncode == 0, p.stderr
    assert p.stdout.startswith("SURVIVED")
    assert float(p.stdout.split()[1]) < 2.0


@pytest.mark.skipif(sys.platform == "win32", reason="process groups are POSIX")
def test_graceful_killpg_kills_sigterm_ignoring_children_but_not_caller():
    setup = (
        "child = subprocess.Popen([sys.executable, '-c', "
        "'import signal,time; signal.signal(signal.SIGTERM, signal.SIG_IGN); "
        "print(1, flush=True); time.sleep(60)'], stdout=subprocess.PIPE)\n"
        "child.stdout.readline()"
    )
    after = "print('CHILD', child.wait(timeout=5))"
    code = _KILLPG_SCRIPT.format(setup=setup, grace=0.5, after=after)
    p = subprocess.run(
        [sys.executable, "-c", code],
        check=False,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert p.returncode == 0, p.stderr
    assert "SURVIVED" in p.stdout
    assert f"CHILD {-signal.SIGKILL}" in p.stdout


@pytest.mark.skipif(
    not sys.platform.startswith("linux"), reason="needs a writable /proc/self/comm"
)
def test_pgrp_members_survives_process_name_that_is_not_utf8():
    """The scan covers every process, so one odd name must not break cleanup."""
    child = subprocess.Popen(
        [
            sys.executable,
            "-c",
            "import time; open('/proc/self/comm', 'wb').write(b'\\xff) \\xfe');"
            " print(1, flush=True); time.sleep(60)",
        ],
        stdout=subprocess.PIPE,
        start_new_session=True,
    )
    try:
        assert child.stdout is not None
        child.stdout.readline()
        with open(f"/proc/{child.pid}/stat", "rb") as f:
            assert b"\xff" in f.read()
        assert _pgrp_members(child.pid) == [child.pid]
    finally:
        child.kill()
        child.wait()
