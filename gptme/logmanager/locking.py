"""Short-lived lifecycle gate shared by startup, queue publication and cleanup.

Gate files live outside the removable directory and are never unlinked: waiters
must keep referring to the same inode even after a conversation is deleted.
"""

import errno
import hashlib
import os
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path


@contextmanager
def conversation_lifecycle_lock(
    logdir: Path, *, blocking: bool = True
) -> Iterator[None]:
    from .manager import LogManager, _msvcrt, fcntl

    if fcntl is None and _msvcrt is None:
        raise OSError("Conversation lifecycle locking is unavailable")
    logdir = logdir.resolve()
    lockdir = logdir.parent / ".conversation-locks"
    lockdir.mkdir(exist_ok=True)
    key = hashlib.sha256(logdir.name.encode()).hexdigest()
    with (lockdir / key).open("a+") as fd:
        # Windows byte-range locks may cover bytes beyond EOF. Do not initialise
        # byte zero before locking: a concurrent first opener may already own it.
        while True:
            fd.seek(0)
            try:
                LogManager._platform_lock(fd)
                break
            except OSError as exc:
                if not blocking or exc.errno not in (
                    errno.EACCES,
                    errno.EAGAIN,
                    errno.EDEADLK,
                ):
                    raise
                time.sleep(0.01)
        try:
            yield
        finally:
            LogManager._platform_unlock(fd)


@contextmanager
def unowned_conversation(logdir: Path) -> Iterator[None]:
    """Strictly acquire the real lifetime lock, never reuse a same-process owner.

    Advisory discovery may probe without a lifecycle gate. Deletion must hold
    that gate through removal: close this descriptor first for Windows, while
    the gate prevents startup from acquiring a replacement lifetime lock.
    """
    from .manager import LogManager

    lockfile = logdir / ".lock"
    if not lockfile.exists():
        yield
        return
    with lockfile.open("r+") as fd:
        fd.seek(0)
        LogManager._platform_lock(fd)
        try:
            yield
        finally:
            LogManager._platform_unlock(fd)


def held_by_another_process(logdir: Path) -> bool:
    """Whether another live process, such as a terminal, owns the conversation.

    For server work that loads the log with ``lock=False`` but goes on to write
    to it. The answer is a snapshot: nothing stays locked, so readers and
    writers in this process are unaffected. The probe runs under the lifecycle
    gate, where a starting process waits for it instead of failing on it.
    """
    from .manager import (
        LogManager,
        _msvcrt,
        _windows_lock_owners,
        _windows_lock_owners_guard,
        fcntl,
    )

    lockfile = logdir / ".lock"
    if (fcntl is None and _msvcrt is None) or not lockfile.exists():
        return False
    with conversation_lifecycle_lock(logdir):
        with _windows_lock_owners_guard:
            if lockfile.resolve() in _windows_lock_owners:
                return False
        with lockfile.open("r+") as fd:
            try:
                LogManager._platform_lock(fd)
            except OSError:
                pass
            else:
                LogManager._platform_unlock(fd)
                return False
            # An owner writes its PID under the gate. No PID, our own or a dead
            # one is left over from an earlier owner: whoever has the lock now
            # is a short probe (cleanup, peer discovery), not an owner.
            try:
                pid = int(fd.read())
            except ValueError:
                return False
            except OSError:  # Windows: the locked byte can't be read
                return True
    if pid == os.getpid():
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except OSError:
        pass
    return True


def opened_by_another_process(logdir: Path) -> bool:
    """Whether another process owned the conversation after this one last did."""
    try:
        return int((logdir / ".lock").read_text()) != os.getpid()
    except (OSError, ValueError):
        return False


@contextmanager
def hold_conversation(logdir: Path) -> Iterator[None]:
    """Own the conversation without loading its log.

    Managers of this process share the lock, so its readers and writers go on;
    another process is refused until the last owner here is done.
    """
    from .manager import LogManager, _msvcrt, fcntl

    if (
        (fcntl is None and _msvcrt is None)
        or not logdir.is_dir()
        or "PYTEST_CURRENT_TEST" in os.environ  # as in LogManager.__init__
    ):
        yield
        return
    holder = LogManager.__new__(LogManager)
    holder.logdir = logdir
    holder._lock_pid = os.getpid()
    with conversation_lifecycle_lock(logdir):
        holder._open_lock()
    try:
        yield
    finally:
        holder._release_lock()
