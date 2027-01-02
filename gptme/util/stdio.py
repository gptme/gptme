"""Utilities for the process stdio streams."""

from __future__ import annotations

import codecs
import io
import os
import sys
from contextlib import contextmanager, suppress
from typing import IO, TYPE_CHECKING, TextIO

if TYPE_CHECKING:
    from collections.abc import Iterator

# The real stdout while ``reserve_json_stdout()`` is in effect.
_json_stdout: TextIO | None = None
# Its fd, if ``reserve_json_stdout()`` redirected fd 1 (not for an embedded stdout).
_real_stdout_fd: int | None = None


def allow_unencodable_stdout() -> None:
    """Escape characters stdout cannot encode instead of raising.

    A redirected stdout on Windows uses the ANSI code page (often cp1252), so
    printing an emoji raises ``UnicodeEncodeError``. Python already escapes on
    stderr; do the same on stdout. Handlers that never raise on an emoji, for
    example from ``PYTHONIOENCODING=cp1252:replace``, are kept.
    """
    stdout = sys.stdout
    if not isinstance(stdout, io.TextIOWrapper):
        return
    # "surrogateescape" is Python's default on Windows, where it does not help
    # with an emoji. It is also the default in the C.UTF-8 locale: keep it
    # there, so undecodable file names are still written as their own bytes.
    if stdout.errors == "strict" or (
        stdout.errors == "surrogateescape"
        and codecs.lookup(stdout.encoding).name != "utf-8"
    ):
        stdout.reconfigure(errors="backslashreplace")


def capture_stdio_transport() -> tuple[IO[bytes], IO[bytes]]:
    """Capture real stdin/stdout fds, then redirect fd 1 to fd 2 and empty fd 0.

    After this call:
    - The returned (stdin_file, stdout_file) are the only way to talk to the
      real stdin/stdout JSON-RPC channel.
    - fd 1 points to stderr, so print(), sys.stdout.write(), and C extensions
      writing to stdout cannot corrupt the protocol stream.
    - fd 0 is at its end, so ``input()`` and child processes cannot take messages
      out of the protocol stream: they get EOF.
    - No monkey-patching or import-order sensitivity is required.
    """
    real_stdin_fd = os.dup(0)
    real_stdout_fd = os.dup(1)

    os.dup2(2, 1)
    sys.stdout = open(1, "w", encoding="utf-8", buffering=1, closefd=False)

    null_fd = os.open(os.devnull, os.O_RDONLY)
    os.dup2(null_fd, 0)
    os.close(null_fd)

    real_stdin = os.fdopen(real_stdin_fd, "rb", buffering=0)
    real_stdout = os.fdopen(real_stdout_fd, "wb", buffering=0)

    return real_stdin, real_stdout


def json_stdout() -> TextIO:
    """Return the stream for JSONL events: the reserved stdout, else ``sys.stdout``."""
    return _json_stdout or sys.stdout


@contextmanager
def reserve_json_stdout(until_exit: bool = True) -> Iterator[None]:
    """Keep stdout for JSONL events; everything else printed goes to stderr.

    Tools echo their output live, and child processes inherit fd 1, so the
    redirect happens on the fd, not at each ``print()``. With ``until_exit`` it
    lasts until the process ends, because exit handlers and background threads
    can still print; an embedder, which goes on after the call, passes False to
    get fd 1 back. An embedded stdout (``CliRunner``, pytest) has no fd 1 of its
    own: there only ``sys.stdout`` is swapped, and put back on exit.
    """
    global _json_stdout, _real_stdout_fd
    if _json_stdout is not None:
        yield
        return

    stdout = sys.stdout
    try:
        owns_fd = stdout.fileno() == 1
    except (AttributeError, OSError, ValueError):
        owns_fd = False

    if owns_fd:
        stdout.flush()
        # Started with stderr closed (``2>&-``), fd 2 is free or some other file.
        # Opened before the dup, which would otherwise take fd 2.
        stderr_closed = sys.__stderr__ is None
        target = os.open(os.devnull, os.O_WRONLY) if stderr_closed else 2
        _real_stdout_fd = os.dup(1)
        _json_stdout = open(
            _real_stdout_fd,
            "w",
            encoding=stdout.encoding,
            errors=stdout.errors,
            closefd=False,
        )
        os.dup2(target, 1)
        if stderr_closed:
            os.close(target)
        line_buffering = getattr(stdout, "line_buffering", False)
        if isinstance(stdout, io.TextIOWrapper):
            stdout.reconfigure(line_buffering=True)  # keep order with stderr
        if until_exit:
            yield
            return
        try:
            yield
        finally:
            try:
                try:
                    stdout.flush()  # still to stderr
                except OSError:
                    # stderr is gone. What is still buffered was meant for it:
                    # drop it, or the restored fd 1 would carry it to stdout.
                    devnull = os.open(os.devnull, os.O_WRONLY)
                    os.dup2(devnull, 1)
                    os.close(devnull)
                    with suppress(OSError):
                        stdout.flush()
                    raise
            finally:
                try:
                    _json_stdout.close()  # flushes, but leaves the fd open
                finally:
                    os.dup2(_real_stdout_fd, 1)
                    os.close(_real_stdout_fd)
                    _json_stdout = _real_stdout_fd = None
                    if isinstance(stdout, io.TextIOWrapper):
                        stdout.reconfigure(line_buffering=line_buffering)
        return

    _json_stdout, sys.stdout = stdout, sys.stderr
    try:
        yield
    finally:
        _json_stdout, sys.stdout = None, stdout


def release_json_stdout() -> None:
    """Point fd 1 back at the real stdout, for a process that replaces this one."""
    if _json_stdout is None or _real_stdout_fd is None:
        return
    sys.stdout.flush()
    _json_stdout.flush()
    os.dup2(_real_stdout_fd, 1)
