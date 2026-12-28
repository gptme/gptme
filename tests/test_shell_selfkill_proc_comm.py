"""A process name that is not UTF-8 must not break the /proc parent lookup."""

import subprocess
import sys

import pytest

from gptme.tools.shell_selfkill import _proc_ppid

pytestmark = pytest.mark.skipif(
    not sys.platform.startswith("linux"), reason="needs /proc and prctl"
)

_SET_COMM = (
    "import ctypes, sys, time\n"
    "ctypes.CDLL(None).prctl(15, b'caf\\xe9', 0, 0, 0)\n"  # PR_SET_NAME
    "print('ready', flush=True)\n"
    "time.sleep(30)\n"
)


def test_proc_ppid_survives_non_utf8_comm():
    child = subprocess.Popen(
        [sys.executable, "-c", _SET_COMM], stdout=subprocess.PIPE, text=True
    )
    try:
        assert child.stdout is not None
        assert child.stdout.readline().strip() == "ready"
        assert _proc_ppid(child.pid) is not None
    finally:
        child.kill()
        child.wait()
