import os
import subprocess
import time
from pathlib import Path

import pytest

from gptme.tui import statusline


def _fake_spawn(monkeypatch, command: list[str]):
    """Make os.posix_spawn run a real child in its own session for the test."""
    # Keep each Popen alive: a dropped Popen's __del__ polls with waitpid and
    # can reap the child before the code under test does (ChildProcessError
    # on a busy machine). The closure lives as long as the monkeypatch.
    procs: list[subprocess.Popen] = []

    def fake(path, argv, env, **kwargs):
        proc = subprocess.Popen(
            command,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            start_new_session=True,
        )
        procs.append(proc)
        return proc.pid

    monkeypatch.setattr(statusline.os, "posix_spawn", fake)


def _fake_spawn_stdio(monkeypatch):
    """Make os.posix_spawn run argv with the requested stdio pipes."""
    procs: list[subprocess.Popen] = []  # see _fake_spawn

    def fake(path, argv, env, **kwargs):
        sources: dict[int, int] = {}
        for action in kwargs.get("file_actions") or []:
            if action[0] == os.POSIX_SPAWN_DUP2:
                sources[action[2]] = action[1]
        duped = {dst: os.dup(src) for dst, src in sources.items()}
        try:
            proc = subprocess.Popen(
                argv,
                stdin=duped.get(0),
                stdout=duped.get(1),
                stderr=duped.get(2),
                start_new_session=True,
            )
        finally:
            for fd in duped.values():
                os.close(fd)
        procs.append(proc)
        return proc.pid

    monkeypatch.setattr(statusline.os, "posix_spawn", fake)


@pytest.mark.parametrize("exc", [OSError("nope"), NotImplementedError("no setsid")])
def test_darwin_spawn_failure_falls_back(monkeypatch, exc):
    def fail(*args, **kwargs):
        raise exc

    monkeypatch.setattr(statusline.os, "posix_spawn", fail)
    assert statusline._run_statusline_darwin("echo ok", {}, Path(".")) is None


def test_darwin_pipe_failure_falls_back(monkeypatch):
    def fail():
        raise OSError("no pipe")

    monkeypatch.setattr(statusline.os, "pipe", fail)
    assert statusline._run_statusline_darwin("echo ok", {}, Path(".")) is None


def test_darwin_timeout_kills_group(monkeypatch):
    monkeypatch.setattr(statusline, "TIMEOUT", 0.2)
    _fake_spawn(monkeypatch, ["/bin/sleep", "5"])
    start = time.monotonic()
    assert statusline._run_statusline_darwin("sleep 5", {}, Path(".")) is None
    assert time.monotonic() - start < 2.5


def test_darwin_write_timeout(monkeypatch):
    monkeypatch.setattr(statusline, "TIMEOUT", 0.1)
    monkeypatch.setattr(statusline.select, "select", lambda *a, **k: ([], [], []))
    _fake_spawn(monkeypatch, ["/bin/sleep", "5"])
    assert statusline._run_statusline_darwin("sleep 5", {}, Path(".")) is None


def test_darwin_timeout_after_child_reaped(monkeypatch):
    # The shell exits immediately but its background child holds stdout open.
    monkeypatch.setattr(statusline, "TIMEOUT", 0.2)
    _fake_spawn_stdio(monkeypatch)
    assert statusline._run_statusline_darwin("(sleep 5) &", {}, Path(".")) is None


def test_darwin_nonzero_and_broken_pipe(monkeypatch):
    _fake_spawn(monkeypatch, ["/bin/sh", "-c", "exit 3"])

    def broken_write(fd, data):
        raise BrokenPipeError

    monkeypatch.setattr(statusline.os, "write", broken_write)
    assert statusline._run_statusline_darwin("exit 3", {}, Path(".")) is None


def test_darwin_success(monkeypatch):
    _fake_spawn_stdio(monkeypatch)
    assert statusline._run_statusline_darwin("printf 'ok\\n'", {}, Path(".")) == "ok"


def test_darwin_nonzero_stderr(monkeypatch):
    _fake_spawn_stdio(monkeypatch)
    assert (
        statusline._run_statusline_darwin(
            "printf 'ok'; printf 'bad' >&2; exit 3", {}, Path(".")
        )
        is None
    )


def test_darwin_blocking_write(monkeypatch):
    _fake_spawn_stdio(monkeypatch)
    orig_write = os.write
    calls = {"n": 0}

    def write(fd, data):
        calls["n"] += 1
        if calls["n"] == 1:
            raise BlockingIOError
        return orig_write(fd, data)

    monkeypatch.setattr(statusline.os, "write", write)
    assert statusline._run_statusline_darwin("printf 'ok\\n'", {}, Path(".")) == "ok"
