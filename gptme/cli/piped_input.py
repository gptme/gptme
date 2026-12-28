"""Read what another command pipes into gptme (``make test | gptme 'fix it'``)."""

from __future__ import annotations

import codecs
import contextlib
import os
import select
import sys
import threading
import time
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from pathlib import Path

# How long to wait for the first byte. In automation stdin is often an open pipe
# that nobody writes to.
_STDIN_PIPE_GRACE_PERIOD = 1.0

# Once input has begun, say after this many seconds that gptme is still reading.
_NOTICE_AFTER = 3.0


def _say_still_reading() -> None:
    print(
        "Still reading piped input, until the other command ends (Ctrl-C to stop)",
        file=sys.stderr,
        flush=True,
    )


def _say_not_waiting() -> None:
    # Otherwise the model answers about output it never got, and nobody knows why.
    print(
        f"Nothing arrived on stdin within {_STDIN_PIPE_GRACE_PERIOD:g}s, so gptme is "
        "not waiting for it. If you piped a slow command, save its output to a file "
        "and give gptme the file.",
        file=sys.stderr,
        flush=True,
    )


def _read_first_chunk_windows(
    fd: int, timeout: float
) -> tuple[bool, bytes | None]:  # pragma: no cover - Windows
    """Bounded initial read on Windows using ``PeekNamedPipe`` for pipes."""
    if sys.platform != "win32":
        return False, None

    import ctypes
    import msvcrt

    file_type_disk = 0x0001
    file_type_pipe = 0x0003
    error_broken_pipe = 109

    try:
        handle = msvcrt.get_osfhandle(fd)
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.GetFileType.argtypes = [ctypes.c_void_p]
        kernel32.GetFileType.restype = ctypes.c_uint32
        file_type = kernel32.GetFileType(handle)
        if file_type == file_type_disk:
            return False, os.read(fd, 4096)
        if file_type != file_type_pipe:
            return True, None

        kernel32.PeekNamedPipe.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_uint32,
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_uint32),
            ctypes.c_void_p,
        ]
        kernel32.PeekNamedPipe.restype = ctypes.c_int

        deadline = time.monotonic() + timeout
        avail = ctypes.c_uint32(0)
        while True:
            if kernel32.PeekNamedPipe(handle, None, 0, None, ctypes.byref(avail), None):
                if avail.value > 0:
                    return False, os.read(fd, 4096)
            else:
                return (
                    False,
                    b"" if ctypes.get_last_error() == error_broken_pipe else None,
                )
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return True, None
            time.sleep(min(0.01, remaining))
    except TimeoutError:
        raise
    except (OSError, ValueError):
        return False, None


def _read_first_chunk_with_timeout(
    fd: int, timeout: float
) -> tuple[bool, bytes | None]:
    """Read an initial chunk from ``fd`` with a bounded wait.

    Used when ``select.select`` is unsupported on ``fd`` (e.g. Windows pipes,
    or POSIX fds above ``FD_SETSIZE``) so an open idle pipe still returns
    promptly without leaving a background reader blocking on ``fd`` and
    swallowing late bytes.

    Returns ``(timed_out, chunk)``. When ``timed_out`` is False, ``chunk`` is
    the bytes read (``b""`` on EOF) or ``None`` if reading failed.
    """
    if sys.platform == "win32":  # pragma: no cover - Windows
        return _read_first_chunk_windows(fd, timeout)

    changed_blocking = False
    deadline = time.monotonic() + timeout
    try:
        if os.get_blocking(fd):
            os.set_blocking(fd, False)
            changed_blocking = True
        while True:
            try:
                return False, os.read(fd, 4096)
            except BlockingIOError:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return True, None
                time.sleep(min(0.01, remaining))
    except TimeoutError:
        raise
    except (OSError, ValueError):
        return False, None
    finally:
        if changed_blocking:
            with contextlib.suppress(OSError):
                os.set_blocking(fd, True)


def _wait_for_fd_readable(fd: int, timeout: float | None) -> bool:
    """Wait until ``fd`` is readable (data or EOF) or ``timeout`` expires.

    Returns True if the caller should retry ``os.read``, False if ``timeout``
    expired without readability.
    """
    try:
        readable, _, _ = select.select([fd], [], [], timeout)
        return bool(readable)
    except TimeoutError:
        raise
    except (OSError, ValueError):
        # select() unsupported on this fd; sleep briefly before retrying os.read.
        time.sleep(0.01 if timeout is None else min(0.01, timeout))
        return True


def read_stdin() -> str:
    try:
        fd = sys.stdin.fileno()
    except (OSError, ValueError, AttributeError):
        # No real fd (e.g. StringIO in tests or piped stdin where fileno fails).
        # Use blocking read — safe because non-pipe fds return immediately.
        return sys.stdin.read()

    # In automation, stdin is often an open pipe with no bytes pending yet.
    # Wait briefly for readability so we don't block forever on read-until-EOF,
    # while still giving moderately slow pipeline producers time to write.
    initial_deadline = time.monotonic() + _STDIN_PIPE_GRACE_PERIOD
    initial_chunk: bytes | None = None
    try:
        readable, _, _ = select.select([fd], [], [], _STDIN_PIPE_GRACE_PERIOD)
    except TimeoutError:
        raise
    except (OSError, ValueError):
        # select() does not support pipe/file fds on some platforms (e.g. Windows)
        # or fds >= FD_SETSIZE on POSIX. Fall back to a bounded initial read so
        # an idle open pipe still returns "" promptly instead of blocking.
        timed_out, initial_chunk = _read_first_chunk_with_timeout(
            fd, _STDIN_PIPE_GRACE_PERIOD
        )
        if timed_out:
            _say_not_waiting()
        if timed_out or not initial_chunk:
            return ""
    else:
        if not readable:
            _say_not_waiting()
            return ""

    # stdin is readable (data available or EOF). Read raw bytes until EOF and
    # decode incrementally so multibyte UTF-8 characters split across 4096-byte
    # read boundaries are preserved and producers pausing between chunks are
    # not truncated.
    decoder = codecs.getincrementaldecoder("utf-8")("replace")
    parts: list[str] = []
    saw_data = False

    if initial_chunk is not None:
        parts.append(decoder.decode(initial_chunk))
        saw_data = True

    # Only the end of the input ends the wait, as with cat or jq. Say so when it
    # takes a while, or a writer that never closes the pipe looks like a hang.
    notice = threading.Timer(_NOTICE_AFTER, _say_still_reading)
    notice.daemon = True
    notice.start()
    try:
        while True:
            try:
                chunk = os.read(fd, 4096)
            except BlockingIOError:
                # Non-blocking fd with no data ready yet (producer paused).
                # Wait for more data or EOF without finalizing the decoder.
                if not saw_data:
                    remaining = initial_deadline - time.monotonic()
                    if remaining <= 0 or not _wait_for_fd_readable(fd, remaining):
                        _say_not_waiting()
                        break
                else:
                    _wait_for_fd_readable(fd, None)
                continue
            if not chunk:
                break  # EOF
            saw_data = True
            parts.append(decoder.decode(chunk))
    except TimeoutError:
        raise
    except (OSError, ValueError):
        pass
    finally:
        notice.cancel()
        notice.join()

    parts.append(decoder.decode(b"", final=True))
    return "".join(parts)


def shorten_for_model(text: str, logdir: Path, context: int) -> str:
    """Keep input the model has no room for as a file, and show its start and end.

    A file named with ``@`` is cut too, but the model can open it again. A pipe can
    be read only once, and in the output of a build or a test run the end counts.
    """
    # Logs, code and Chinese have 1.7 to 3.7 characters per token: as many characters
    # as the window has tokens leave room for the instructions and an answer.
    if len(text) <= context:
        return text

    from ..constants import CONTENT_SIZE_WARN_THRESHOLD
    from ..util.output_storage import save_large_output

    where = "It could not be saved."
    with contextlib.suppress(OSError):
        _, path = save_large_output(text, logdir, output_type="stdin")
        where = f"All of it is in {path}"
    half = min(context, CONTENT_SIZE_WARN_THRESHOLD) // 2
    left_out = len(text) - 2 * half
    print(
        f"The piped input is too long for the model ({len(text):,} characters): "
        f"it sees the start and the end. {where}",
        file=sys.stderr,
        flush=True,
    )
    note = f"[{left_out:,} of {len(text):,} characters left out here. {where}]"
    return f"{text[:half]}\n\n{note}\n\n{text[-half:]}"
