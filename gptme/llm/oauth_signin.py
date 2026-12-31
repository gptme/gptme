"""What the sign-in and token refresh of the subscription providers share."""

import logging
import os
import threading
from collections.abc import Callable, Generator
from contextlib import contextmanager
from pathlib import Path

logger = logging.getLogger(__name__)

# Without a cancel event a flow may sleep until its deadline. With one it looks
# at the event this often, so that the callback port is free soon after a cancel.
CANCEL_POLL_S = 0.5
# How long a connected client may take to send its request while a cancel must
# still get through. Browsers open spare connections and leave them silent.
CANCEL_READ_TIMEOUT_S = 2.0

# Receives the function that stores the credentials, instead of it being called.
DeferSave = Callable[[Callable[[], object]], object]


class SignInCancelled(Exception):
    """The user cancelled the sign-in; nothing was stored."""


def raise_if_cancelled(cancel: threading.Event | None) -> None:
    if cancel is not None and cancel.is_set():
        raise SignInCancelled("Sign-in was cancelled.")


@contextmanager
def refresh_file_lock(token_path: Path) -> Generator[None, None, None]:
    """Serialize token refreshes across processes sharing ``token_path``.

    A refresh token may work only once, so two processes must not send the same
    one. Read the stored tokens again after taking the lock.

    Best effort: a token in a folder we can't write to (a read-only secret mount)
    must stay usable, so without a lock file the caller goes on unlocked.
    """
    try:
        import fcntl
    except ImportError:
        yield
        return

    lock_path = token_path.parent / (token_path.name + ".lock")
    fd = None
    locked = False
    try:
        # Missing on a first run that only has the grok CLI's own login.
        lock_path.parent.mkdir(parents=True, exist_ok=True)
        fd = os.open(lock_path, os.O_CREAT | os.O_RDWR, 0o600)
        fcntl.flock(fd, fcntl.LOCK_EX)
        locked = True
    except OSError as e:
        logger.debug(f"No lock for token refresh ({lock_path}): {e}")
    try:
        yield
    finally:
        if fd is not None:
            if locked:
                fcntl.flock(fd, fcntl.LOCK_UN)
            os.close(fd)
