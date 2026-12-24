"""Keep log lines off the terminal line that a streamed reply is being written to.

The reply printer reports whether its last write left a line unfinished, and the
log handler ends that line before it writes a record.
"""

import os
import sys
from typing import IO

_unfinished = False


def reply_wrote(text: str) -> None:
    """Note reply text that was just written to stdout."""
    global _unfinished
    if text:
        _unfinished = not text.endswith("\n")


def reply_line_done() -> None:
    """Note that the cursor is back at the start of a line."""
    global _unfinished
    _unfinished = False


def end_reply_line(log_file: IO[str]) -> None:
    """End an unfinished reply line, if ``log_file`` shows up in the same place.

    With only one of the two redirected (``2>log``) nothing is written: the reply
    on stdout must not gain a line break that the model did not send.
    """
    if _unfinished and _same_output(sys.stdout, log_file):
        sys.stdout.write("\n")
        sys.stdout.flush()
        reply_line_done()


def _same_output(a: IO[str], b: IO[str]) -> bool:
    if a is b:
        return True
    try:
        if a.isatty() and b.isatty():
            return True
        return os.path.sameopenfile(a.fileno(), b.fileno())
    except (OSError, ValueError, AttributeError):
        return False
