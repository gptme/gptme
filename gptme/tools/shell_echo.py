"""Copy command output to the user's terminal without flooding it."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import IO

# About 2500 full lines: more than a long build or test run prints, less than
# what makes a terminal stall and pushes the conversation out of its scrollback.
MAX_ECHO_CHARS = 200_000
MAX_ECHO_LINE_CHARS = 10_000
TAIL_CHARS = 2_000
TAIL_LINES = 10
# A line with its ending. Matched one at a time: splitting the whole text first
# would cost many times its size for an output of millions of lines.
_LINE = re.compile(r"[^\r\n]*(?:\r\n|[\r\n])|[^\r\n]+")


@dataclass
class _Stream:
    total: int = 0
    shown: int = 0
    line: int = 0  # length so far of the unfinished line
    tail: str | None = None  # the end of the output, once the echo has stopped


class TerminalEcho:
    """Echo one command's output, and stop early when it is very long.

    The rest of a line past ``MAX_ECHO_LINE_CHARS`` is left out. After
    ``MAX_ECHO_CHARS`` only the end is kept, and ``finish()`` prints it. Each
    stream has its own limits: a flood on stdout must not hide an error on
    stderr. Only a terminal is limited; output redirected to a file or a pipe is
    copied whole.
    """

    def __init__(self) -> None:
        self._streams: dict[IO[str], _Stream] = {}
        self._mid_line = False  # whether the last text printed lacks a newline
        # Set when the command moves to the background: it must stop writing
        # into the prompt, and its output is reported when it ends.
        self.muted = False

    def write(self, text: str, stream: IO[str]) -> None:
        if not text or self.muted:
            return
        if not stream.isatty():
            print(text, end="", file=stream)
            return
        state = self._streams.setdefault(stream, _Stream())
        state.total += len(text)
        if state.tail is None:
            fits: list[str] = []
            pos = 0
            for match in _LINE.finditer(text):
                piece = match.group()
                shown = self._clip(piece, state)
                if state.shown + len(shown) > MAX_ECHO_CHARS:
                    break
                state.shown += len(shown)
                fits.append(shown)
                pos += len(piece)
            self._print("".join(fits), stream)
            if pos == len(text):
                return
            text = text[max(pos, len(text) - TAIL_CHARS) :]
            state.tail = ""
            self._notice(
                "Long output: the rest is not shown here, only its end", stream
            )
        tail = (state.tail + text)[-TAIL_CHARS:]
        state.tail = "".join(tail.splitlines(keepends=True)[-TAIL_LINES:])

    def finish(self) -> None:
        """Print the end of an output that was cut, and its full size."""
        if self.muted:
            return
        for stream, state in self._streams.items():
            if state.tail is not None:
                self._print(state.tail, stream)
                self._notice(
                    f"End of long output ({state.total:,} characters in total)", stream
                )
        self._streams = {}

    def _clip(self, piece: str, state: _Stream) -> str:
        """Return what to show of ``piece``, a line or a part of one."""
        room = max(MAX_ECHO_LINE_CHARS - state.line, 0)
        already_cut = state.line > MAX_ECHO_LINE_CHARS
        body = piece.rstrip("\r\n")
        end = piece[len(body) :]
        state.line = 0 if end else state.line + len(body)
        if already_cut:
            return end
        if len(body) <= room:
            return piece
        return body[:room] + "\033[0m [rest of this long line not shown]" + end

    def _print(self, text: str, stream: IO[str]) -> None:
        if text:
            print(text, end="", file=stream)
            self._mid_line = not text.endswith("\n")

    def _notice(self, text: str, stream: IO[str]) -> None:
        # Reset colors: the cut may have dropped the sequence that ends them.
        start = "\n" if self._mid_line else ""
        print(f"\033[0m{start}[gptme] {text}", file=stream, flush=True)
        self._mid_line = False
