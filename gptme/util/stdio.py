"""Utilities for the process stdio streams."""

from __future__ import annotations

import codecs
import io
import os
import sys
from typing import IO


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
    """Capture real stdin/stdout fds, then redirect fd 1 to fd 2.

    After this call:
    - The returned (stdin_file, stdout_file) are the only way to talk to the
      real stdin/stdout JSON-RPC channel.
    - fd 1 points to stderr, so print(), sys.stdout.write(), and C extensions
      writing to stdout cannot corrupt the protocol stream.
    - No monkey-patching or import-order sensitivity is required.
    """
    real_stdin_fd = os.dup(0)
    real_stdout_fd = os.dup(1)

    os.dup2(2, 1)
    sys.stdout = open(1, "w", encoding="utf-8", buffering=1, closefd=False)

    real_stdin = os.fdopen(real_stdin_fd, "rb", buffering=0)
    real_stdout = os.fdopen(real_stdout_fd, "wb", buffering=0)

    return real_stdin, real_stdout
