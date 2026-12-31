"""Regression tests for watch subprocess stdin isolation (gptme/gptme#7843)."""

from __future__ import annotations

import os
import select
import sys
import time
from contextlib import contextmanager
from typing import TYPE_CHECKING

import pytest

from gptme.logmanager.manager import _current_log_var
from gptme.tools import watch

if TYPE_CHECKING:
    from collections.abc import Iterator
    from pathlib import Path

if sys.platform == "win32":
    pytest.skip("PTY stdin isolation tests require POSIX pty", allow_module_level=True)

import pty
import tty


@contextmanager
def _disposable_pty_stdin() -> Iterator[tuple[int, int]]:
    """Attach a disposable raw PTY slave to fd 0 and restore fd 0 on exit."""
    master_fd, slave_fd = pty.openpty()
    tty.setraw(slave_fd)
    saved_fd = os.dup(0)
    try:
        os.dup2(slave_fd, 0)
        yield master_fd, slave_fd
    finally:
        os.dup2(saved_fd, 0)
        os.close(saved_fd)
        os.close(master_fd)
        os.close(slave_fd)


def _read_all_available(fd: int, expected_len: int, timeout: float = 1.0) -> bytes:
    """Read up to ``expected_len`` bytes from ``fd`` within ``timeout`` seconds."""
    buf = bytearray()
    deadline = time.monotonic() + timeout
    while len(buf) < expected_len:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            break
        ready, _, _ = select.select([fd], [], [], min(0.05, remaining))
        if not ready:
            continue
        chunk = os.read(fd, expected_len - len(buf))
        if not chunk:
            break
        buf.extend(chunk)
    return bytes(buf)


def _wait_for_events(
    watch_id: str, *, min_events: int = 1, timeout: float = 5.0
) -> list[str]:
    """Poll watch events until at least ``min_events`` arrive or ``timeout`` expires."""
    collected: list[str] = []
    deadline = time.monotonic() + timeout
    while len(collected) < min_events and time.monotonic() < deadline:
        for wid, text, _status in watch.take_queued_watch_events(None):
            if wid == watch_id:
                collected.append(text)
        if len(collected) < min_events:
            time.sleep(0.05)
    return collected


@pytest.fixture(autouse=True)
def _clean_watches() -> Iterator[None]:
    def _reset() -> None:
        for w in list(watch._watches.values()):
            w.cancelled = True
            w.cancel_event.set()
            watch._kill_proc(w.proc)
            if w.thread is not None:
                w.thread.join(timeout=2)
        watch._watches.clear()
        with watch._pending_lock:
            watch._pending_deliveries.clear()

    _reset()
    yield
    _reset()


def _arm(body: str) -> str:
    token = _current_log_var.set(None)
    try:
        msg = watch._watch(body, None, None)
    finally:
        _current_log_var.reset(token)
    assert msg.content.startswith("Armed watch "), msg.content
    return msg.content.split()[2]


def _cancel(watch_id: str) -> str:
    token = _current_log_var.set(None)
    try:
        msg = watch._watch(f"cancel {watch_id}", None, None)
    finally:
        _current_log_var.reset(token)
    return msg.content


# Child script that reads available bytes from fd 0 without blocking indefinitely
# on an open PTY: on /dev/null os.read(0, 64) immediately returns b"" (EOF);
# on an inherited PTY with queued input it steals the queued bytes.
_CHILD_READ_STDIN = (
    "import os, select; "
    "r, _, _ = select.select([0], [], [], 0.2); "
    "data = os.read(0, 64) if r else b'<timeout>'; "
    "print(f'GOT:{data!r}', flush=True)"
)


def test_watch_run_stdin_is_devnull_on_pty() -> None:
    payload = b"hello-tui-run-keystrokes\n"
    cmd = f'{sys.executable} -c "{_CHILD_READ_STDIN}"'
    with _disposable_pty_stdin() as (master_fd, slave_fd):
        os.write(master_fd, payload)
        wid = _arm(f"run {cmd}")
        events = _wait_for_events(wid, min_events=1, timeout=5.0)
        parent_got = _read_all_available(slave_fd, len(payload), timeout=0.5)
    assert events, "watch run did not emit completion event"
    assert "GOT:b''" in events[0], f"child read from stdin instead of EOF: {events}"
    assert parent_got == payload


def test_watch_stream_stdin_is_devnull_on_pty() -> None:
    payload = b"hello-tui-stream-keystrokes\n"
    cmd = f'{sys.executable} -c "{_CHILD_READ_STDIN}"'
    with _disposable_pty_stdin() as (master_fd, slave_fd):
        os.write(master_fd, payload)
        wid = _arm(f"stream {cmd}")
        events = _wait_for_events(wid, min_events=1, timeout=5.0)
        parent_got = _read_all_available(slave_fd, len(payload), timeout=0.5)
    assert events, "watch stream did not emit line event"
    assert any("GOT:b''" in ev for ev in events), f"child read from stdin: {events}"
    assert parent_got == payload


def test_watch_until_repeated_probes_stdin_is_devnull_on_pty(tmp_path: Path) -> None:
    payload = b"hello-tui-until-keystrokes\n"
    counter = tmp_path / "count.txt"
    reads = tmp_path / "reads.txt"
    probe = tmp_path / "probe.py"
    probe.write_text(
        "import os, pathlib, select, sys\n"
        f"c = pathlib.Path({str(counter)!r})\n"
        f"r = pathlib.Path({str(reads)!r})\n"
        "n = int(c.read_text()) + 1 if c.exists() else 1\n"
        "c.write_text(str(n))\n"
        "ready, _, _ = select.select([0], [], [], 0.2)\n"
        "data = os.read(0, 64) if ready else b'<timeout>'\n"
        "with r.open('a') as fh:\n"
        "    fh.write(f'{n}:{data!r}\\n')\n"
        "sys.exit(0 if n >= 2 else 1)\n",
        encoding="utf-8",
    )
    with _disposable_pty_stdin() as (master_fd, slave_fd):
        os.write(master_fd, payload)
        wid = _arm(f"until {sys.executable} {probe} --every 0.1s --timeout 5s")
        events = _wait_for_events(wid, min_events=1, timeout=5.0)
        parent_got = _read_all_available(slave_fd, len(payload), timeout=0.5)
    assert events, "watch until did not fire after second probe"
    assert reads.read_text(encoding="utf-8").splitlines() == ["1:b''", "2:b''"]
    assert parent_got == payload


def test_watch_run_preserves_explicit_pipe_input_and_cancellation() -> None:
    py = sys.executable
    wid = _arm(
        f"""run sh -c 'printf "piped-ok" | {py} -c "import sys; print(sys.stdin.read())"'"""
    )
    events = _wait_for_events(wid, min_events=1, timeout=5.0)
    assert events and "piped-ok" in events[0]

    # `exec` so the shell is replaced by the sleeper: _kill_proc terminates only
    # the Popen pid, and a non-exec shell (dash) would leave the child running.
    wid2 = _arm(f'run exec {py} -c "import time; time.sleep(30)"')
    deadline = time.monotonic() + 5
    while watch._watches[wid2].proc is None and time.monotonic() < deadline:
        time.sleep(0.02)
    proc = watch._watches[wid2].proc
    assert proc is not None
    assert "Cancelled" in _cancel(wid2)
    assert proc.poll() is not None, "cancel did not terminate the child"
