"""Look up running processes without a dependency."""

import os
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import IO


def list_processes() -> list[tuple[int, int, int]]:
    """Return ``(pid, ppid, pgid)`` for every visible process.

    Linux reads procfs directly: slim container images ship without ``ps``.
    """
    processes = []
    if sys.platform == "linux":
        for entry in os.listdir("/proc"):
            if not entry.isdigit():
                continue
            try:
                stat = Path(f"/proc/{entry}/stat").read_bytes()
            except OSError:  # exited since the listing, or hidden from us
                continue
            # The parenthesised command name may contain spaces or ")".
            fields = stat.rpartition(b")")[2].split()
            processes.append((int(entry), int(fields[1]), int(fields[2])))
        return processes
    listing = subprocess.run(
        ["ps", "-A", "-o", "pid=,ppid=,pgid="],
        capture_output=True,
        text=True,
        check=True,
        timeout=5,
    )
    for line in listing.stdout.splitlines():
        pid, ppid, pgid = map(int, line.split())
        processes.append((pid, ppid, pgid))
    return processes


def list_descendants(roots: set[int]) -> set[int]:
    """Return ``roots`` and every process below them.

    A child whose parent has exited belongs to init, so call this while the
    root is still running.
    """
    children: dict[int, list[int]] = {}
    for pid, ppid, _ in list_processes():
        children.setdefault(ppid, []).append(pid)
    found = set(roots)
    todo = list(roots)
    while todo:
        for child in children.get(todo.pop(), []):
            if child not in found:
                found.add(child)
                todo.append(child)
    return found


def list_pipe_holders(files: Sequence[IO[str] | None]) -> set[int]:
    """Return the other processes that hold the same pipes open as ``files``.

    Finds a process whose parent already exited, which parentage cannot. Linux
    only: elsewhere there is no cheap exact lookup, so nothing is found.
    """
    if sys.platform != "linux":
        return set()
    wanted = set()
    for file in files:
        if file is None:
            continue
        try:
            wanted.add(os.readlink(f"/proc/self/fd/{file.fileno()}"))
        except (OSError, ValueError):  # closed already
            pass
    holders: set[int] = set()
    for entry in os.listdir("/proc"):
        if not entry.isdigit() or int(entry) == os.getpid():
            continue
        try:
            for fd in os.listdir(f"/proc/{entry}/fd"):
                try:
                    if os.readlink(f"/proc/{entry}/fd/{fd}") in wanted:
                        holders.add(int(entry))
                        break
                except OSError:
                    continue
        except OSError:  # exited since the listing, or hidden from us
            continue
    return holders
