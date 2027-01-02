"""Process-tree and process-identity helpers for the shell tool.

Pure functions with no ``ShellSession`` state: enumerate a process tree, follow
a sandbox wrapper chain to the inner Bash, kill descendants while sparing
background jobs, and identify a live process across pid reuse. The subprocess
subagent parent verifies the shell's recorded start markers with the same
``_process_start_marker``, so the two sides cannot drift apart in format.

Tests that stub a helper used by another helper here must patch this module:
``gptme.tools.shell`` only re-exports the names.
"""

import os
import signal
import subprocess
import time
from pathlib import Path


def _child_pids(pid: int) -> list[int]:
    """Return the direct children of ``pid`` (Linux ``/proc``, else ``pgrep``)."""
    task_dir = f"/proc/{pid}/task"
    try:
        children: list[int] = []
        for tid in os.listdir(task_dir):
            with open(f"{task_dir}/{tid}/children", encoding="utf-8") as f:
                children.extend(int(p) for p in f.read().split())
        return children
    except (OSError, ValueError):
        pass
    try:
        out = subprocess.run(
            ["pgrep", "-P", str(pid)],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        ).stdout
        return [int(p) for p in out.split()]
    except (OSError, subprocess.SubprocessError, ValueError):
        return []


def _descendant_pids(pid: int) -> list[int]:
    """Return every live descendant of ``pid`` (breadth-first), excluding ``pid``."""
    seen: set[int] = set()
    queue = [pid]
    while queue:
        for child in _child_pids(queue.pop()):
            if child not in seen:
                seen.add(child)
                queue.append(child)
    return sorted(seen)


def _snapshot_descendants(pid: int) -> dict[int, int | None]:
    """Map each live descendant of ``pid`` to its start time (None without procfs).

    The start time lets cleanup tell an earlier job apart from a later process
    that reused its pid. A child that exits between listing and the start-time
    read is dropped when procfs exists: it needs no protection, and keeping it
    as ``None`` would trust that pid unconditionally after it is recycled.
    """
    has_procfs = Path("/proc/self/stat").exists()
    snapshot: dict[int, int | None] = {}
    for child in _descendant_pids(pid):
        ticks = _proc_start_ticks(child)
        if ticks is None and has_procfs:
            continue
        snapshot[child] = ticks
    return snapshot


def _proc_comm(pid: int) -> str | None:
    try:
        return (
            Path(f"/proc/{pid}/comm")
            .read_text(encoding="utf-8", errors="replace")
            .strip()
        )
    except OSError:
        return None


def _command_parent_pid(pid: int) -> int:
    """Return the Bash process under a sandbox wrapper chain, or ``pid``.

    bwrap and firejail fork the shell, so the Popen pid is the wrapper and Bash
    is one of its descendants. Each wrapper has exactly one child. Falls back
    to ``pid`` when the chain cannot be followed.
    """
    current = pid
    for _ in range(4):
        comm = _proc_comm(current)
        if comm is None:
            return pid
        if comm == "bash":
            return current
        children = _child_pids(current)
        if len(children) != 1:
            return pid
        current = children[0]
    return pid


def _kill_descendants(
    pid: int,
    *,
    keep: dict[int, int | None] | None = None,
    stop_kept_if_idle: bool = False,
) -> None:
    """SIGTERM then SIGKILL descendants without touching ``pid``.

    Used on command timeout so the persistent bash survives: killing the whole
    process group (bash is its leader) would take the shell down with the
    command, losing cwd/env and triggering a restart on the next command.

    Preserve processes in ``keep`` and their descendants, such as background jobs
    started by earlier calls. ``keep`` maps each pid to its start time; a pid
    whose start time changed was reused and is not protected. On a retry,
    ``stop_kept_if_idle`` lets Bash recover from waiting on an older job, but
    only while no unprotected child is visible.
    """
    for sig in (signal.SIGTERM, signal.SIGKILL):
        targets = set(_descendant_pids(pid))
        if keep:
            unprotected = targets.copy()
            # A background job can start a child between the two signals.
            for root, ticks in keep.items():
                if root in unprotected and (
                    ticks is None or _proc_start_ticks(root) == ticks
                ):
                    unprotected.remove(root)
                    unprotected.difference_update(_descendant_pids(root))
            # A command list may advance to another child after cleanup.
            # Once we see one, keep protecting earlier jobs for this pass.
            if unprotected:
                stop_kept_if_idle = False
            if not stop_kept_if_idle:
                targets = unprotected
        for child in sorted(targets):
            try:
                os.kill(child, sig)
            except (ProcessLookupError, PermissionError):
                pass
        if sig == signal.SIGTERM:
            time.sleep(0.1)


def _stop_process_tree(proc: subprocess.Popen[bytes]) -> list[int]:
    """Kill ``proc`` and its descendants; return those that belong to another user.

    Only root can stop what ``sudo`` started. ``proc`` is suspended first, so that a
    Bash doesn't go on to its next command when the current one is killed.
    """
    if proc.poll() is not None:
        return []  # its number may already belong to another process
    try:
        proc.send_signal(signal.SIGSTOP)
        descendants = _descendant_pids(proc.pid)
        _kill_descendants(proc.pid)
    finally:
        proc.kill()
        proc.wait()
    return [pid for pid in descendants if _belongs_to_another_user(pid)]


def _belongs_to_another_user(pid: int) -> bool:
    """Whether ``pid`` is running, and we may not send it signals."""
    try:
        os.kill(pid, 0)
    except PermissionError:
        return True
    except ProcessLookupError:
        pass
    return False


def _proc_start_ticks(pid: int) -> int | None:
    """Field 22 of ``/proc/<pid>/stat``, or None without procfs."""
    try:
        stat = Path(f"/proc/{pid}/stat").read_text(encoding="utf-8", errors="replace")
        return int(stat.rsplit(")", 1)[1].split()[19])
    except (OSError, IndexError, ValueError):
        return None


def _process_start_marker(pid: int) -> str | None:
    """A stable identity string for this live shell, or None.

    Prefers the procfs start time; falls back to ``ps`` so the parent can
    still verify the shell on platforms without procfs (macOS). Two reads of
    the same live process compare equal, while a recycled pid does not.
    """
    ticks = _proc_start_ticks(pid)
    if ticks is not None:
        return str(ticks)
    try:
        result = subprocess.run(
            ["ps", "-o", "lstart=", "-p", str(pid)],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if result.returncode != 0:
        return None
    marker = result.stdout.strip()
    return marker or None
