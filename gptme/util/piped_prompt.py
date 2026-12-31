"""Fit what another command piped into gptme into the model's window."""

from __future__ import annotations

import contextlib
import sys
from typing import TYPE_CHECKING

from ..constants import CONTENT_SIZE_WARN_THRESHOLD
from .output_storage import save_large_output
from .tokens import len_tokens

if TYPE_CHECKING:
    from pathlib import Path

    from ..llm.models import ModelMeta
    from ..message import Message

# The longest token in OpenAI's tokenizers: 128 spaces. Longer text can't fit, so
# don't count it. Tables padded with spaces come to 30 characters per token.
_MAX_CHARS_PER_TOKEN = 128

# Above this many lines, the terminal shows only the first and last few of the input.
_ECHO_LINES = 40
_ECHO_LINES_EACH_END = 10
# One line of JSON can fill as many rows as a whole log.
_ECHO_LINE_CHARS = 500


def fit_piped_input(
    prompt_msgs: list[Message], piped_input: str | None, logdir: Path, model: ModelMeta
) -> list[Message]:
    """Shorten ``piped_input`` in the first prompt if the model has no room for it.

    The terminal shows only its first and last lines, and the start of long ones: the whole log of a build,
    printed back, would push the answer to it far down the screen.
    """
    if not piped_input or not prompt_msgs:
        return prompt_msgs
    # It comes last in the message; the user's own words before it stay as they are.
    before, found, after = prompt_msgs[0].content.rpartition(piped_input)
    if not found:
        return prompt_msgs
    short = shorten_piped_input(piped_input, logdir, model.context, model.model)
    first = prompt_msgs[0].replace(content=f"{before}{short}{after}")
    lines = piped_input.rstrip("\n").split("\n")
    shown_lines = lines
    if len(lines) > _ECHO_LINES:
        n = _ECHO_LINES_EACH_END
        note = f"[{len(lines) - 2 * n:,} of {len(lines):,} lines not shown here]"
        shown_lines = [*lines[:n], "", note, "", *lines[-n:]]
    shown_lines = [_clip_line(line) for line in shown_lines]
    if shown_lines != lines:
        shown = "\n".join(shown_lines)
        first = first.replace(terminal_display_content=f"{before}{shown}{after}")
    return [first, *prompt_msgs[1:]]


def _clip_line(line: str) -> str:
    left_out = len(line) - _ECHO_LINE_CHARS
    if left_out <= 0:
        return line
    return f"{line[:_ECHO_LINE_CHARS]}... [{left_out:,} more characters not shown here]"


def shorten_piped_input(text: str, logdir: Path, context: int, model: str) -> str:
    """Keep input that doesn't fit as a file, and show the model its start and end.

    A file named with ``@`` is cut too, but the model can open it again. A pipe can
    be read only once, and in the output of a build or a test run the end counts.
    """
    if not context:  # the window is unknown, so nothing says that it doesn't fit
        return text
    room = context * 3 // 4  # the rest is for the instructions and an answer
    if (
        len(text) <= context * _MAX_CHARS_PER_TOKEN and len_tokens(text, model) <= room
    ) or len(text) < 2:
        return text

    half = min(len(text), CONTENT_SIZE_WARN_THRESHOLD) // 2
    while half > 1:
        tokens = len_tokens(text[:half] + text[-half:], model)
        if tokens <= room:
            break
        half = max(1, min(half - 1, half * room // tokens))

    where = "It could not be saved."
    with contextlib.suppress(OSError):
        _, path = save_large_output(text, logdir, output_type="stdin")
        where = f"All of it is in {path}"
    print(
        f"The piped input is too long for the model ({len(text):,} characters): "
        f"it sees the start and the end. {where}",
        file=sys.stderr,
        flush=True,
    )
    left_out = len(text) - 2 * half
    note = f"[{left_out:,} of {len(text):,} characters left out here. {where}]"
    return f"{text[:half]}\n\n{note}\n\n{text[-half:]}"
