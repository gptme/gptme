"""Subprocess pipes and process trees on Windows.

``os.set_blocking`` only works on Windows pipes from Python 3.12. Before that
a reader that calls ``os.read`` on an idle pipe blocks until the next byte,
so it cannot be stopped. ``PeekNamedPipe`` reports how many bytes are ready
without reading, which lets a reader on 3.11 poll the same way.
"""

from __future__ import annotations

import os
import subprocess
import sys


def set_nonblocking(fd: int) -> bool:
    """Make ``fd`` non-blocking. Return False when the platform cannot.

    A False result means the caller must check ``pipe_bytes_available``
    before each ``os.read``.
    """
    try:
        os.set_blocking(fd, False)
    except (OSError, AttributeError):  # pipes need 3.12+ on Windows
        return False
    return True


def pipe_bytes_available(fd: int) -> int | None:
    """Return the bytes ready to read from pipe ``fd``, or None if unknown.

    None means the pipe is closed or broken, or this is not Windows: the caller
    should read, which then reports EOF or the real error.
    """
    if sys.platform != "win32":
        return None
    return _peek_windows_pipe(fd)  # pragma: no cover - Windows only


def _peek_windows_pipe(fd: int) -> int | None:  # pragma: no cover - Windows only
    """Ask ``PeekNamedPipe`` how many bytes are ready on ``fd``."""
    if sys.platform != "win32":
        return None
    import ctypes
    import msvcrt
    from ctypes import wintypes

    try:
        handle = msvcrt.get_osfhandle(fd)
    except OSError:
        return None
    available = wintypes.DWORD(0)
    ok = ctypes.windll.kernel32.PeekNamedPipe(
        wintypes.HANDLE(handle), None, 0, None, ctypes.byref(available), None
    )
    return int(available.value) if ok else None


def _taskkill_path() -> str:
    """Return the system ``taskkill.exe``, never one found through the cwd.

    Windows resolves a bare ``taskkill`` from the current directory first, and
    gptme changes the working directory into the user's repository.
    """
    system_root = os.environ.get("SystemRoot") or os.environ.get("windir")
    if system_root:
        return os.path.join(system_root, "System32", "taskkill.exe")
    return r"C:\Windows\System32\taskkill.exe"


def kill_process_tree(process: subprocess.Popen) -> None:
    """Kill a Windows process and everything it started.

    Git's ``bin\\bash.exe`` is a launcher that runs the real bash as a child, so
    killing only that process leaves the command running.
    """
    if process.poll() is not None:
        return
    try:
        subprocess.run(
            [_taskkill_path(), "/F", "/T", "/PID", str(process.pid)],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            check=False,
            timeout=10,
        )
    except (OSError, subprocess.TimeoutExpired):
        pass
    if process.poll() is None:
        process.kill()  # taskkill missing or failed: at least stop the launcher
