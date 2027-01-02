"""The "new conversation or load previous?" menu shown by a bare ``gptme``."""

from __future__ import annotations

import codecs
import importlib
import os
import re
import sys
import time
from collections.abc import Container
from itertools import islice
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from pathlib import Path


def _ask_number(count: int) -> int:
    """Ask for one of the listed numbers until we get one. Enter means the first."""
    while True:
        answer = input("Select option number [0]: ").strip()
        if not answer:
            return 0
        if answer.isdecimal() and int(answer) < count:
            return int(answer)
        print(f"Enter a number from 0 to {count - 1}.")


# Asks the terminal to mark pasted text, and the marks it then puts around the text
PASTE_ON, PASTE_OFF = "\x1b[?2004h", "\x1b[?2004l"
PASTE_START, PASTE_END = "\x1b[200~", "\x1b[201~"
_PASTED = re.compile(
    f"{re.escape(PASTE_START)}(.*?)(?:{re.escape(PASTE_END)}|$)", re.DOTALL
)


def _apply_keys(typed: str) -> str:
    """The text that typing or pasting this leaves in a prompt."""
    text: list[str] = []
    for i, part in enumerate(_PASTED.split(typed)):
        part = part.replace("\r\n", "\n").replace("\r", "\n")
        if i % 2:  # between the marks of a paste: text, whatever it contains
            text.extend(part)
            continue
        part = re.sub(r"\x1b(\[[0-?]*[ -/]*[@-~]|O.)?", "", part)  # arrows and the like
        for char in part:
            if char in "\x7f\b":  # Backspace
                del text[-1:]
            elif char >= " " or char in "\n\t":
                text.append(char)
    return "".join(text)


class _TypedQuestion(Container[int]):
    """The menu's ``quit_keys``: a question typed into the menu ends it.

    The menu asks for each key whether it is in here. ``j`` and ``k`` move the
    cursor. A single one right before the text belongs to it ("just ...",
    "k8s ..."), but several don't ("jjjWhat ..."). Enter always chooses the
    marked entry; only the terminal's own mark for a paste (``PASTE_ON``) tells
    the empty first line of a pasted text from that.
    """

    def __init__(self) -> None:
        self.text = ""
        self._input = ""  # what ``text`` comes from, with the marks of a paste
        self._decoder = codecs.getincrementaldecoder("utf-8")("ignore")
        self._escape = ""  # a key the menu doesn't know, such as ESC [ 1 ; 5 A,
        # as far as it has arrived
        self._escape_at = 0.0

    def __contains__(self, key: object) -> bool:
        if not isinstance(key, int):
            return False
        if not 32 <= key < 256 or key == 127:  # arrows, Enter, Backspace
            self._escape = "\x1b" if key == 27 else ""
            self._escape_at = time.monotonic()
            self.text = ""
            return False
        # The rest of such a key comes at once. After a pause it is the Esc key,
        # and then text: "Okay, ..."
        at_once = time.monotonic() - self._escape_at < 0.02
        if self._escape == "\x1b" and chr(key) in "[O" and at_once:
            self._escape += chr(key)
            return False
        if len(self._escape) > 1:
            self._escape += chr(key)
            if 0x40 <= key <= 0x7E:  # its last character
                pasted = self._escape == PASTE_START
                self._escape = ""
                return pasted and self._has_pasted_text()
            return False
        self._escape = ""
        self.text += self._decoder.decode(bytes([key]))
        if not self.text.strip(" jk"):
            return False
        moves, letter = self.text[:-1], self.text[-1]
        if moves not in ("j", "k"):
            self.text = letter
        return True

    def _has_pasted_text(self) -> bool:
        self._input = PASTE_START
        self.add_waiting_input()
        if not self.text.strip():
            self.text = self._input = ""
        return bool(self.text)

    def add_waiting_input(self) -> None:
        """Add what is already typed, so that no line of a paste is sent alone."""
        import select
        import termios
        import tty

        self._input = self._input or self.text
        fd = sys.stdin.fileno()
        before = termios.tcgetattr(fd)
        try:
            tty.setcbreak(fd, termios.TCSANOW)  # the default would discard it
            while select.select([fd], [], [], self._patience())[0] and (
                data := os.read(fd, 4096)
            ):
                self._input += self._decoder.decode(data)
        finally:
            termios.tcsetattr(fd, termios.TCSANOW, before)
        self.text = _apply_keys(self._input)

    def _patience(self) -> float:
        """Seconds without input that end it. A paste can pause, as over SSH."""
        in_paste = self._input.rfind(PASTE_START) > self._input.rfind(PASTE_END)
        return 2 if in_paste else 0.05


def pick_log(limit: int = 20) -> Path:
    """Let the user start a new conversation or load a previous one.

    Skips the menu when there is nothing to load.
    """
    return _pick(limit, None) or _new_logdir()


def pick_log_or_question() -> tuple[Path, str]:
    """Like ``pick_log``, and text typed into the menu starts a new conversation.

    Returns the conversation and its first question, which is empty unless the
    user typed one.
    """
    # Reading what is typed needs termios, which Windows doesn't have.
    typed = _TypedQuestion() if sys.platform != "win32" else None
    logdir = _pick(20, typed)
    question = ""
    if typed and typed.text:
        from ..util.prompt import get_input

        typed.add_waiting_input()
        answer = get_input("New conversation:", default=typed.text.strip("\n"))
        question = answer.strip() if isinstance(answer, str) else ""
    # Created only now: Ctrl-C at the question leaves no directory behind.
    return logdir or _new_logdir(), question


def _new_logdir() -> Path:
    from .main import get_logdir

    return get_logdir("random")


def _shorten_esc_delay() -> None:
    """Let the menu see the Esc key after 0.025 seconds.

    By default it waits a second for the rest of a longer key, and then hands
    over Esc and what was typed since in one go, as if they belonged together.
    A key such as F1 comes in one piece; nobody types Esc and a letter that fast.
    """
    import curses

    # not every build of Python has it
    if set_escdelay := getattr(curses, "set_escdelay", None):
        set_escdelay(25)


def _pick(limit: int, typed: _TypedQuestion | None) -> Path | None:
    """Show the menu. None means a new conversation."""
    from ..logmanager import get_user_conversations
    from ..util import epoch_to_age
    from .main import get_logdir

    # one more than we show, to know whether there is anything left to load
    convs = list(islice(get_user_conversations(), limit + 1))
    if not convs:
        return None
    has_more = len(convs) > limit
    convs = convs[:limit]

    try:
        pick = importlib.import_module("pick").pick
    except (ImportError, AttributeError):
        pick = None

    title = "New conversation or load previous? "
    if typed is not None and pick is not None:
        title += "Or type a question. "
    NEW_CONV = "New conversation"
    LOAD_MORE = "Load more"

    try:
        terminal_width = os.get_terminal_size().columns
    except OSError:
        terminal_width = 80  # Default fallback for Windows/non-TTY

    prev_convs: list[str] = []
    for conv in convs:
        metadata = f"{epoch_to_age(conv.modified)}  {conv.messages:4d} msgs"
        spacing = terminal_width - len(conv.name) - len(metadata) - 6
        prev_convs.append(" ".join([conv.name, spacing * " ", metadata]))

    options = [NEW_CONV, *prev_convs]
    if has_more:
        options.append(LOAD_MORE)

    index: int
    if pick is None:
        # Fallback when pick library is unavailable (e.g. Windows)
        from ..util import console

        console.print(f"[bold]{title}[/bold]")
        for i, option in enumerate(options):
            console.print(f"  {i}: {option}", markup=False)
        index = _ask_number(len(options))
    else:
        if typed is not None:
            print(PASTE_ON, end="", flush=True)
            _shorten_esc_delay()
        try:
            _, index = pick(options, title, quit_keys=typed)
        finally:
            if typed is not None:
                print(PASTE_OFF, end="", flush=True)
    if index <= 0:  # -1: typed a question
        return None
    if index > len(convs):
        return _pick(limit + 100, typed)
    return get_logdir(convs[index - 1].id)
