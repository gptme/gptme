"""Copy command output to the user's terminal without flooding it."""

from __future__ import annotations

from typing import IO

# About 2500 full lines: more than a long build or test run prints, less than
# what makes a terminal stall and pushes the conversation out of its scrollback.
MAX_ECHO_CHARS = 200_000
MAX_ECHO_LINE_CHARS = 10_000
TAIL_CHARS = 2_000
TAIL_LINES = 10


class TerminalEcho:
    """Echo one command's output, and stop early when it is very long.

    The rest of a line past ``MAX_ECHO_LINE_CHARS`` is left out. After
    ``MAX_ECHO_CHARS`` only the end is kept, and ``finish()`` prints it. Only a
    terminal is limited; output redirected to a file or a pipe is copied whole.
    """

    def __init__(self) -> None:
        self._total = 0
        self._shown = 0
        self._line: dict[IO[str], int] = {}  # length so far of the unfinished line
        self._mid_line = False  # whether the last text printed lacks a newline
        self._stopped_on: IO[str] | None = None
        self._tails: dict[IO[str], str] = {}

    def write(self, text: str, stream: IO[str]) -> None:
        if not text:
            return
        if not stream.isatty():
            print(text, end="", file=stream)
            return
        self._total += len(text)
        if self._stopped_on is None:
            text = self._clip_lines(text, stream)
            room = MAX_ECHO_CHARS - self._shown
            if len(text) <= room:
                self._shown += len(text)
                self._print(text, stream)
                return
            # Stop at a line end if there is one.
            cut = text.rfind("\n", 0, room) + 1 or room
            self._print(text[:cut], stream)
            text = text[cut:]
            self._stopped_on = stream
            self._notice("Long output: the rest is not shown here, only its end")
        tail = (self._tails.get(stream, "") + text)[-TAIL_CHARS:]
        self._tails[stream] = "".join(tail.splitlines(keepends=True)[-TAIL_LINES:])

    def finish(self) -> None:
        """Print the end of an output that was cut, and its full size."""
        if self._stopped_on is None:
            return
        for stream, tail in self._tails.items():
            self._print(tail, stream)
        self._notice(f"End of long output ({self._total / 1e6:.1f} MB in total)")
        self._stopped_on = None
        self._tails = {}

    def _clip_lines(self, text: str, stream: IO[str]) -> str:
        line = self._line.get(stream, 0)
        out: list[str] = []
        for piece in text.splitlines(keepends=True):
            before = line
            line += len(piece)
            ended = piece.endswith(("\n", "\r"))
            if line <= MAX_ECHO_LINE_CHARS:
                out.append(piece)
            else:
                if before <= MAX_ECHO_LINE_CHARS:
                    out.append(piece[: MAX_ECHO_LINE_CHARS - before])
                    out.append("\033[0m [rest of this long line not shown]")
                if ended:
                    out.append(piece[-1])
            if ended:
                line = 0
        self._line[stream] = line
        return "".join(out)

    def _print(self, text: str, stream: IO[str]) -> None:
        if text:
            print(text, end="", file=stream)
            self._mid_line = not text.endswith("\n")

    def _notice(self, text: str) -> None:
        # Reset colors: the cut may have dropped the sequence that ends them.
        start = "\n" if self._mid_line else ""
        print(f"\033[0m{start}[gptme] {text}", file=self._stopped_on, flush=True)
        self._mid_line = False
