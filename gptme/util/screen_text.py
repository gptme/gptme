"""Long text that the model gets in full, shortened for the terminal."""

from __future__ import annotations

# Above this many lines, the terminal shows only the first and last few.
_MAX_LINES = 40
_LINES_EACH_END = 10
# One line of JSON can fill as many rows as a whole log.
_MAX_LINE_CHARS = 500


def shorten_for_screen(text: str) -> str:
    """The first and last lines of ``text``, and the start of very long ones.

    A whole log or document, printed back to the person who named it, would push
    their question and the answer to it far up the screen. The fences of a code
    block are its first and last line, so they stay.
    """
    lines = text.rstrip("\n").split("\n")
    shown = lines
    if len(lines) > _MAX_LINES:
        n = _LINES_EACH_END
        note = f"[{len(lines) - 2 * n:,} of {len(lines):,} lines not shown here]"
        shown = [*lines[:n], "", note, "", *lines[-n:]]
    shown = [_clip_line(line) for line in shown]
    return text if shown == lines else "\n".join(shown)


def _clip_line(line: str) -> str:
    left_out = len(line) - _MAX_LINE_CHARS
    if left_out <= 0:
        return line
    return f"{line[:_MAX_LINE_CHARS]}... [{left_out:,} more characters not shown here]"
