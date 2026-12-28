"""Look up running processes without a dependency."""

import os
import subprocess
import sys
from pathlib import Path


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
