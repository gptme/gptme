"""What a slash command prints, for a client that can't see the server's stdout."""

from __future__ import annotations

import io
import sys
import threading
from contextlib import contextmanager
from typing import TYPE_CHECKING, Any, TextIO, cast

from rich.text import Text

from ..commands.base import as_command_output
from ..message import Message
from ..util.context import md_codeblock

if TYPE_CHECKING:
    from collections.abc import Generator

# `/log` prints the whole conversation, which the note would add to it once more.
_MAX_CHARS = 20_000


class _Nowhere(io.TextIOBase):
    """Where print() goes in a process without a console (`sys.stdout` is None)."""

    def write(self, text: str) -> int:
        return len(text)


class _PerThreadStdout:
    """Keeps what registered threads print; the others print as before.

    ``redirect_stdout`` alone is for the whole process: a command in one
    conversation would collect what another conversation prints.
    """

    def __init__(self, stdout: TextIO | None) -> None:
        self.stdout = stdout
        self._others = cast("TextIO", _Nowhere()) if stdout is None else stdout
        self.buffers: dict[int, io.StringIO] = {}

    def _target(self) -> TextIO:
        return self.buffers.get(threading.get_ident(), self._others)

    def write(self, text: str) -> int:
        return self._target().write(text)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._target(), name)


_lock = threading.Lock()


@contextmanager
def capture_printed() -> Generator[io.StringIO, None, None]:
    """Collect what this thread prints."""
    buffer = io.StringIO()
    thread = threading.get_ident()
    with _lock:
        current: Any = sys.stdout
        proxy = (
            current
            if isinstance(current, _PerThreadStdout)
            else _PerThreadStdout(current)
        )
        sys.stdout = cast("TextIO", proxy)
        outer = proxy.buffers.get(thread)
        proxy.buffers[thread] = buffer
    try:
        yield buffer
    finally:
        with _lock:
            if outer is None:
                del proxy.buffers[thread]
            else:
                proxy.buffers[thread] = outer
            if not proxy.buffers and sys.stdout is cast("TextIO", proxy):
                sys.stdout = cast("TextIO", proxy.stdout)


def printed_note(name: str, printed: str) -> Message | None:
    """The printed text as a message that is shown but never sent to the model.

    Only the command's name is repeated: its arguments may hold a secret.
    """
    text = "\n".join(
        line.rstrip() for line in Text.from_ansi(printed).plain.splitlines()
    ).strip("\n")
    if not text:
        return None
    if len(text) > _MAX_CHARS:
        text = f"{text[:_MAX_CHARS]}\n[cut: {len(text) - _MAX_CHARS} more characters]"
    content = f"Output of `/{name}`:\n\n{md_codeblock('text', text)}"
    return as_command_output(Message("system", content, ui_only=True))
