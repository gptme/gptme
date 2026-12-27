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
import weakref

_CREATE_SUSPENDED = 0x4
# Job object handle per process, so kill_process_tree can find the whole tree.
_jobs: weakref.WeakKeyDictionary[subprocess.Popen, int] = weakref.WeakKeyDictionary()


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


def taskkill_path() -> str:
    """Return the system ``taskkill.exe``, never one found through the cwd.

    Windows resolves a bare ``taskkill`` from the current directory first, and
    gptme changes the working directory into the user's repository.
    """
    system_root = os.environ.get("SystemRoot") or os.environ.get("windir")
    if system_root:
        return os.path.join(system_root, "System32", "taskkill.exe")
    return r"C:\Windows\System32\taskkill.exe"


def process_tree_kwargs() -> dict[str, int]:
    """``Popen`` arguments for a process passed to ``track_process_tree`` next."""
    if sys.platform != "win32":
        return {}
    return {"creationflags": _CREATE_SUSPENDED}  # pragma: no cover - Windows only


def track_process_tree(process: subprocess.Popen) -> None:
    """Let ``kill_process_tree`` reach everything ``process`` will start.

    ``taskkill /T`` follows parent PIDs, but Git Bash starts its own programs
    (``sleep``, ``make``) through a process that exits at once, so their parent is
    gone. A job object holds every descendant. The process starts suspended, to
    join the job before it can start a child, and is resumed here.
    """
    if sys.platform == "win32":  # pragma: no cover - Windows only
        _track_windows_process_tree(process)


def _track_windows_process_tree(
    process: subprocess.Popen,
) -> None:  # pragma: no cover - Windows only
    if sys.platform != "win32":
        return
    import ctypes
    from ctypes import wintypes

    kernel32 = ctypes.WinDLL("kernel32")
    kernel32.CreateJobObjectW.argtypes = [wintypes.LPVOID, wintypes.LPCWSTR]
    kernel32.CreateJobObjectW.restype = wintypes.HANDLE
    kernel32.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
    kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
    resume = ctypes.WinDLL("ntdll").NtResumeProcess
    resume.argtypes = [wintypes.HANDLE]
    resume.restype = ctypes.c_long

    handle = int(process._handle)  # type: ignore[attr-defined, unused-ignore]
    if job := kernel32.CreateJobObjectW(None, None):
        if kernel32.AssignProcessToJobObject(job, handle):
            _jobs[process] = job
            # Closing the handle does not end the processes in the job.
            weakref.finalize(process, kernel32.CloseHandle, job)
        else:  # kill_process_tree falls back to taskkill
            kernel32.CloseHandle(job)
    if resume(handle) < 0:
        process.kill()
        raise OSError("could not resume the new process")


def _terminate_job(job: int) -> None:  # pragma: no cover - Windows only
    if sys.platform != "win32":
        return
    import ctypes
    from ctypes import wintypes

    terminate = ctypes.WinDLL("kernel32").TerminateJobObject
    terminate.argtypes = [wintypes.HANDLE, wintypes.UINT]
    terminate(job, 1)


def kill_process_tree(process: subprocess.Popen, *, after_exit: bool = False) -> None:
    """Kill a Windows process and everything it started.

    Git's ``bin\\bash.exe`` is a launcher that runs the real bash as a child, so
    killing only that process leaves the command running.

    ``after_exit`` also kills what the process left behind once it has exited.
    Only the job object can reach those.
    """
    exited = process.poll() is not None
    if exited and not after_exit:
        return
    if job := _jobs.get(process):
        _terminate_job(job)
    if exited:
        return
    if job:
        try:
            process.wait(timeout=2)
            return
        except subprocess.TimeoutExpired:
            pass
    try:
        subprocess.run(
            [taskkill_path(), "/F", "/T", "/PID", str(process.pid)],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            check=False,
            timeout=10,
        )
    except (OSError, subprocess.TimeoutExpired):
        pass
    if process.poll() is None:
        process.kill()  # taskkill missing or failed: at least stop the launcher
