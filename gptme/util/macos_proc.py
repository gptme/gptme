"""What Linux answers through ``/proc``, asked of macOS: who runs, and who holds a pipe.

Plain ``libproc`` and ``sysctl`` calls, which need no root for the user's own
processes. Every failure is an ``OSError``, as it is when reading ``/proc``.
"""

import ctypes
import functools
import os
import struct
from typing import NoReturn

# <sys/sysctl.h>, <sys/proc.h>
_CTL_KERN, _KERN_PROC, _KERN_PROC_ALL = 1, 14, 0
_SZOMB = 5
# struct kinfo_proc: the start time (seconds, microseconds), p_stat and p_pid.
_KINFO_PROC = struct.Struct("=qi24xb3xi604x")

# <sys/proc_info.h>
_PROC_PIDLISTFDS = 1
_PROC_PIDFDPIPEINFO = 6
_PROX_FDTYPE_PIPE = 6
# struct proc_fdinfo: descriptor and type.
_PROC_FDINFO = struct.Struct("=iI")
# struct pipe_fdinfo: the handles of this end of the pipe and of the other one.
_PIPE_FDINFO = struct.Struct("=160xQQ8x")

# Private: bsd/sys/proc_info_private.h in Apple's xnu source, not in the SDK.
_PROC_PIDCOALITIONINFO = 20
# struct proc_pidcoalitioninfo: the ids of the resource and of the jetsam coalition.
_PROC_PIDCOALITIONINFO_IDS = struct.Struct("=QQ24x")


@functools.lru_cache(maxsize=1)
def _libc() -> ctypes.CDLL:
    libc = ctypes.CDLL(None, use_errno=True)  # libSystem, which includes libproc
    int_, pointer = ctypes.c_int, ctypes.c_void_p
    size_pointer = ctypes.POINTER(ctypes.c_size_t)
    libc.sysctl.argtypes = [
        ctypes.POINTER(int_),
        ctypes.c_uint,
        pointer,
        size_pointer,
        pointer,
        ctypes.c_size_t,
    ]
    libc.proc_pidinfo.argtypes = [int_, int_, ctypes.c_uint64, pointer, int_]
    libc.proc_pidfdinfo.argtypes = [int_, int_, int_, pointer, int_]
    return libc


def _raise_errno() -> NoReturn:
    errno = ctypes.get_errno()
    raise OSError(errno, os.strerror(errno))


def running_processes() -> set[tuple[int, int]]:
    """Every process as (pid, start time in microseconds), without zombies.

    A reused pid has another start time.
    """
    mib = (ctypes.c_int * 3)(_CTL_KERN, _KERN_PROC, _KERN_PROC_ALL)
    size = ctypes.c_size_t()
    if _libc().sysctl(mib, 3, None, ctypes.byref(size), None, 0):
        _raise_errno()
    # Room for processes that start between the two calls.
    size.value += 64 * _KINFO_PROC.size
    buffer = ctypes.create_string_buffer(size.value)
    if _libc().sysctl(mib, 3, buffer, ctypes.byref(size), None, 0):
        _raise_errno()
    return {
        (pid, seconds * 1_000_000 + microseconds)
        for seconds, microseconds, stat, pid in _KINFO_PROC.iter_unpack(
            buffer.raw[: size.value]
        )
        if stat != _SZOMB
    }


def pipe_ends(pid: int, fd: int) -> tuple[int, int]:
    """The kernel's handles of the pipe end at ``fd`` of ``pid`` and of its other end."""
    buffer = ctypes.create_string_buffer(_PIPE_FDINFO.size)
    ctypes.set_errno(0)
    size = _libc().proc_pidfdinfo(pid, fd, _PROC_PIDFDPIPEINFO, buffer, len(buffer))
    if size != len(buffer):
        _raise_errno()
    this, other = _PIPE_FDINFO.unpack(buffer.raw)
    return this, other


def _list_descriptors(pid: int, buffer: ctypes.Array | None) -> int:
    ctypes.set_errno(0)
    size = _libc().proc_pidinfo(
        pid, _PROC_PIDLISTFDS, 0, buffer, len(buffer) if buffer else 0
    )
    if size <= 0 and ctypes.get_errno():
        _raise_errno()
    return size


def pipe_descriptors(pid: int) -> list[int]:
    """The descriptors of ``pid`` that are pipes.

    Raises PermissionError for another user's process.
    """
    # Without a buffer, the answer is the size of the whole descriptor table. A
    # smaller buffer can lose high descriptors without being full.
    buffer = ctypes.create_string_buffer(max(_list_descriptors(pid, None), 1))
    size = _list_descriptors(pid, buffer)
    return [
        fd
        for fd, kind in _PROC_FDINFO.iter_unpack(buffer.raw[:size])
        if kind == _PROX_FDTYPE_PIPE
    ]


def coalition(pid: int) -> int:
    """The coalition of ``pid``, what macOS has instead of a cgroup.

    launchd makes a new one for each job, and children inherit it. Works for other
    users' processes too. The parent can't answer this: launchd adopts orphans, and
    after an exec even the kernel's record of the first parent says launchd.
    """
    buffer = ctypes.create_string_buffer(_PROC_PIDCOALITIONINFO_IDS.size)
    ctypes.set_errno(0)
    size = _libc().proc_pidinfo(pid, _PROC_PIDCOALITIONINFO, 0, buffer, len(buffer))
    if size != len(buffer):
        _raise_errno()
    resource, _jetsam = _PROC_PIDCOALITIONINFO_IDS.unpack(buffer.raw)
    return resource
