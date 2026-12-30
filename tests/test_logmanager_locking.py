"""Tests for conversation locking helpers."""

import os
import subprocess
import sys
from contextlib import contextmanager
from pathlib import Path

import pytest

from gptme.logmanager.locking import held_by_another_process


@contextmanager
def _locked_by_child(logdir: Path, pid_text: str):
    if os.name == "nt":
        pytest.skip("POSIX flock test")
    (logdir / ".lock").write_text(pid_text)
    proc = subprocess.Popen(
        [
            sys.executable,
            "-c",
            (
                "import fcntl, sys; "
                "f = open(sys.argv[1], 'r+'); "
                "fcntl.flock(f, fcntl.LOCK_EX); "
                "sys.stdout.write('ready\\n'); sys.stdout.flush(); "
                "sys.stdin.read()"
            ),
            str(logdir / ".lock"),
        ],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
    )
    try:
        assert proc.stdout is not None and proc.stdout.readline().strip() == "ready"
        yield
    finally:
        if proc.stdin is not None:
            proc.stdin.close()
        proc.wait(timeout=5)


@pytest.mark.parametrize("bad_pid", ["0", "-1", "-42"])
def test_held_by_another_process_ignores_non_positive_pid(
    tmp_path: Path, bad_pid: str
) -> None:
    """Non-positive PIDs in .lock must not be passed to os.kill()."""
    logdir = tmp_path / "conv"
    logdir.mkdir()
    with _locked_by_child(logdir, bad_pid):
        assert not held_by_another_process(logdir)
