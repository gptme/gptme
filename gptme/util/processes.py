"""Look up running processes without a dependency."""

import os
import subprocess
import sys
import uuid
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
            _, sep, rest = stat.rpartition(b")")
            if not sep:
                continue
            fields = rest.split()
            if len(fields) < 3:
                continue
            try:
                processes.append((int(entry), int(fields[1]), int(fields[2])))
            except ValueError:
                continue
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


def marked_env() -> tuple[dict[str, str], str]:
    """Return an environment for a child process, and the marker in it.

    Every process below that child inherits the marker, so ``list_marked`` finds
    it after its parent exited, which parentage cannot. The variable has a name
    of its own, so a marked process that marks its children keeps both.
    """
    name = f"GPTME_RUN_{uuid.uuid4().hex}"
    return {**os.environ, name: "1"}, f"{name}=1"


def list_marked(marker: str) -> set[int]:
    """Return the processes started with ``marker`` in their environment.

    Linux only: elsewhere nothing is found. A process that is just being started
    has no readable environment for a moment, so one empty result proves nothing.
    """
    if sys.platform != "linux":
        return set()
    found = set()
    for entry in os.listdir("/proc"):
        if not entry.isdigit():
            continue
        try:
            environ = Path(f"/proc/{entry}/environ").read_bytes()
        except OSError:  # exited since the listing, or not ours
            continue
        if marker.encode() in environ.split(b"\0"):
            found.add(int(entry))
    return found
