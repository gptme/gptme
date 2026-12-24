"""Command-driven status line for the TUI (``[tui] statusline`` in config.toml).

The command gets a JSON payload on stdin and prints the status line (one or
more lines, ANSI colors allowed). Field names follow Claude Code's statusline
protocol where they map, so one script can serve both; gptme-only data lives
under a ``"gptme"`` key.
"""

import contextlib
import json
import logging
import os
import select
import signal
import subprocess
import sys
import time
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

from ..message import Message
from ..tools import ToolUse
from ..util.content import is_message_command

logger = logging.getLogger(__name__)

# The command must be quick: it runs on every status change.
TIMEOUT = 2.0


@dataclass
class LogStats:
    """Turn/step/tool counts, updated incrementally as the log grows."""

    turns: int = 0
    steps: int = 0
    tools: Counter = field(default_factory=Counter)
    _seen: int = 0

    def update(self, log: list[Message]) -> None:
        if len(log) < self._seen:  # log rewritten (undo, compact, …): recount
            self.turns, self.steps, self.tools, self._seen = 0, 0, Counter(), 0
        for msg in log[self._seen :]:
            if msg.role == "user" and not is_message_command(msg.content):
                self.turns += 1
            elif msg.role == "assistant":
                self.steps += 1
                for tool_use in ToolUse.iter_from_content(msg.content):
                    if tool_use.is_runnable:
                        self.tools[tool_use.tool] += 1
        self._seen = len(log)


def build_payload(
    *,
    session: str,
    name: str | None = None,
    logdir: Path,
    workspace: Path,
    model: str | None,
    context_size: int | None,
    tokens: int | None,
    cost: float,
    duration_ms: int,
    state: str,
    queued: int,
    stats: LogStats,
) -> dict:
    """The JSON sent to the statusline command.

    ``session_name`` is the conversation's display name, or its ID if unnamed.
    """
    payload: dict = {
        "session_id": session,
        "session_name": name or session,
        "cwd": str(workspace),
        "workspace": {"current_dir": str(workspace), "project_dir": str(workspace)},
        "model": {"id": model, "display_name": model or "<no model set>"},
        "cost": {
            "total_cost_usd": cost,
            "total_duration_ms": duration_ms,
        },
        "gptme": {
            "logdir": str(logdir),
            "state": state,
            "queued": queued,
            "turns": stats.turns,
            "steps": stats.steps,
            "tools": dict(stats.tools),
        },
    }
    if context_size and tokens is not None:
        payload["context_window"] = {
            "context_window_size": context_size,
            "used_percentage": 100 * tokens / context_size,
            "current_usage": {"input_tokens": tokens},
            "measurement": "last_provider_input",
        }
    return payload


def _run_statusline_darwin(command: str, payload: dict, cwd: Path) -> str | None:
    """Run the statusline via posix_spawn on macOS.

    Popen with cwd=/start_new_session= forces fork/vfork on macOS; the forked
    child trips libmalloc's atfork handler and writes "MallocStackLogging:
    can't turn off..." to the inherited stderr, corrupting the TUI. posix_spawn
    avoids the fork and supports setsid(), so the command still gets its own
    process group that a timeout can kill.
    """
    # Popen(shell=True) uses /bin/sh on POSIX; keep that exact shell instead
    # of a PATH-resolved one.
    sh = "/bin/sh"
    fds: list[int] = []
    try:
        in_r, in_w = os.pipe()
        fds.extend((in_r, in_w))
        out_r, out_w = os.pipe()
        fds.extend((out_r, out_w))
        err_r, err_w = os.pipe()
        fds.extend((err_r, err_w))
        actions: list[tuple[int, ...]] = []
        for src_fd, dst_fd in ((in_r, 0), (out_w, 1), (err_w, 2)):
            if src_fd != dst_fd:
                actions.append((os.POSIX_SPAWN_DUP2, src_fd, dst_fd))
                actions.append((os.POSIX_SPAWN_CLOSE, src_fd))
        actions.extend((os.POSIX_SPAWN_CLOSE, fd) for fd in (in_w, out_r, err_r))
        # POSIX_SPAWN has no chdir on macOS: run a prologue that changes
        # directory before starting the command shell. A failed cd exits
        # before any part of `command` runs (unlike a trailing `&&` on a
        # compound command).
        script = 'cd "$1" || exit 127; exec "$2" -c "$3"'
        argv = [sh, "-c", script, "statusline", str(cwd), sh, command]
        pid = os.posix_spawn(
            sh,
            argv,
            os.environ,
            file_actions=actions or None,
            setsid=True,
            setsigdef=[signal.SIGPIPE],
        )
    except (OSError, NotImplementedError) as e:
        for fd in fds:
            with contextlib.suppress(OSError):
                os.close(fd)
        logger.warning("statusline command failed: %s", e)
        return None
    for fd in (in_r, out_w, err_w):
        with contextlib.suppress(OSError):
            os.close(fd)
    out_chunks: list[bytes] = []
    err_chunks: list[bytes] = []
    readers = {out_r: out_chunks, err_r: err_chunks}
    open_fds = [out_r, err_r]
    deadline = time.monotonic() + TIMEOUT
    status: int | None = None

    def _kill_group() -> None:
        with contextlib.suppress(ProcessLookupError, PermissionError):
            os.killpg(pid, signal.SIGKILL)
        if status is not None:
            return  # already reaped by the main loop
        # Reap without blocking forever if the kill was not permitted or the
        # child is stuck in the kernel.
        end = time.monotonic() + 1.0
        while time.monotonic() < end:
            with contextlib.suppress(ChildProcessError):
                finished, _ = os.waitpid(pid, os.WNOHANG)
                if finished == pid:
                    return
            time.sleep(0.01)

    try:
        os.set_blocking(in_w, False)
        view = memoryview(json.dumps(payload).encode())
        while view:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                logger.warning("statusline command timed out after %ss", TIMEOUT)
                _kill_group()
                return None
            _, writable, _ = select.select([], [in_w], [], min(0.05, remaining))
            if not writable:
                continue
            try:
                view = view[os.write(in_w, view) :]
            except BlockingIOError:
                continue
            except (BrokenPipeError, OSError):
                break
        with contextlib.suppress(OSError):
            os.close(in_w)
        in_w = -1
        while True:
            if status is None:
                finished, st = os.waitpid(pid, os.WNOHANG)
                if finished == pid:
                    status = st
            if status is not None and not open_fds:
                break
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                logger.warning("statusline command timed out after %ss", TIMEOUT)
                _kill_group()
                return None
            if open_fds:
                ready, _, _ = select.select(open_fds, [], [], min(0.05, remaining))
                for fd in ready:
                    chunk = os.read(fd, 65536)
                    if chunk:
                        readers[fd].append(chunk)
                    else:
                        open_fds.remove(fd)
                        os.close(fd)
            else:
                time.sleep(min(0.01, remaining))
    finally:
        if in_w >= 0:
            with contextlib.suppress(OSError):
                os.close(in_w)
        for fd in open_fds:
            with contextlib.suppress(OSError):
                os.close(fd)
    returncode = os.waitstatus_to_exitcode(status) if status is not None else -1
    stdout = b"".join(out_chunks).decode("utf-8", errors="replace")
    stderr = b"".join(err_chunks).decode("utf-8", errors="replace")
    if returncode != 0:
        logger.warning(
            "statusline command exited %d: %s", returncode, stderr.strip()[:200]
        )
        return None
    return stdout.rstrip("\n") or None


def run_statusline(command: str, payload: dict, cwd: Path) -> str | None:
    """Run the command; its output, or None if it failed (use the built-in)."""
    if sys.platform == "darwin":
        return _run_statusline_darwin(command, payload, cwd)
    try:
        proc = subprocess.Popen(
            command,
            shell=True,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            errors="replace",
            cwd=cwd,
            # own process group, so a timeout stops the command, not just the shell
            start_new_session=os.name == "posix",
        )
    except OSError as e:
        logger.warning("statusline command failed: %s", e)
        return None
    try:
        stdout, stderr = proc.communicate(json.dumps(payload), timeout=TIMEOUT)
    except subprocess.TimeoutExpired:
        logger.warning("statusline command timed out after %ss", TIMEOUT)
        _kill(proc)
        return None
    if proc.returncode != 0:
        logger.warning(
            "statusline command exited %d: %s", proc.returncode, stderr.strip()[:200]
        )
        return None
    return stdout.rstrip("\n") or None


def _kill(proc: subprocess.Popen) -> None:
    if os.name == "posix":
        with contextlib.suppress(ProcessLookupError, PermissionError):
            os.killpg(proc.pid, signal.SIGKILL)
    else:
        proc.kill()
    with contextlib.suppress(subprocess.TimeoutExpired):
        proc.communicate(timeout=1)
