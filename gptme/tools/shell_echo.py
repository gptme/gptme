"""Copy command output to the user's terminal without flooding it."""

from __future__ import annotations

import sys
from typing import IO

# About 2500 full lines: more than a long build or test run prints, less than
# what makes a terminal stall and pushes the conversation out of its scrollback.
MAX_ECHO_CHARS = 200_000
MAX_ECHO_LINE_CHARS = 10_000
TAIL_CHARS = 2_000
TAIL_LINES = 10


class TerminalEcho:
    """Echo one command's output, and stop early when it is very long.

    After ``MAX_ECHO_CHARS`` only the end is kept, and ``finish()`` prints it.
    The rest of a line past ``MAX_ECHO_LINE_CHARS`` is left out. Only a terminal
    is limited; output redirected to a file or a pipe is copied whole.
    """

    def __init__(self) -> None:
        self._total = 0
        self._shown = 0
        self._line = 0  # length so far of the line being echoed
        self._stopped = False
        self._tails: dict[str, str] = {}

    def write(self, text: str, stream: IO[str]) -> None:
        if not text:
            return
        if not stream.isatty():
            print(text, end="", file=stream)
            return
        self._total += len(text)
        if self._stopped:
            self._keep_tail(text, stream)
            return
        head, rest = text, ""
        room = MAX_ECHO_CHARS - self._shown
        if len(text) > room:
            # Stop at a line end if there is one.
            cut = text.rfind("\n", 0, room) + 1 or room
            head, rest = text[:cut], text[cut:]
        self._shown += len(head)
        head = self._clip_lines(head)
        if head:
            print(head, end="", file=stream)
        if rest:
            self._stopped = True
            self._notice("Long output: the rest is not shown here, only its end")
            self._keep_tail(rest, stream)

    def finish(self) -> None:
        """Print the end of an output that was cut, and its full size."""
        if not self._stopped:
            return
        for name, tail in self._tails.items():
            print(tail, end="", file=sys.stderr if name == "stderr" else sys.stdout)
        self._line = 0 if "".join(self._tails.values()).endswith("\n") else 1
        self._notice(f"End of long output ({self._total / 1e6:.1f} MB in total)")
        self._stopped = False
        self._tails = {}

    def _clip_lines(self, text: str) -> str:
        out: list[str] = []
        for piece in text.splitlines(keepends=True):
            before = self._line
            self._line += len(piece)
            ended = piece.endswith(("\n", "\r"))
            if self._line <= MAX_ECHO_LINE_CHARS:
                out.append(piece)
            else:
                if before <= MAX_ECHO_LINE_CHARS:
                    out.append(piece[: MAX_ECHO_LINE_CHARS - before])
                    out.append("\033[0m [rest of this long line not shown]")
                if ended:
                    out.append(piece[-1])
            if ended:
                self._line = 0
        return "".join(out)

    def _keep_tail(self, text: str, stream: IO[str]) -> None:
        name = "stderr" if stream is sys.stderr else "stdout"
        tail = (self._tails.get(name, "") + text[-TAIL_CHARS:])[-TAIL_CHARS:]
        self._tails[name] = "".join(tail.splitlines(keepends=True)[-TAIL_LINES:])

    def _notice(self, text: str) -> None:
        # Reset colors: the cut may have dropped the sequence that ends them.
        start = "\n" if self._line else ""
        print(f"\033[0m{start}[gptme] {text}", file=sys.stdout, flush=True)
        self._line = 0
