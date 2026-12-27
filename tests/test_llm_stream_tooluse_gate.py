"""The streaming tool-use pre-check must not change where generation breaks."""

import random

from gptme.llm import _may_complete_tooluse
from gptme.tools import init_tools
from gptme.tools.base import ToolUse

F = chr(96) * 3


def _runnable(text: str) -> bool:
    return any(t.is_runnable for t in ToolUse.iter_from_content(text, streaming=True))


def _first_break(text: str, gated: bool) -> int | None:
    pos = 0
    while (nl := text.find("\n", pos)) >= 0:
        pos = nl + 1
        out = text[: nl + 1]
        if gated and not _may_complete_tooluse(out, "\n"):
            continue
        if _runnable(out):
            return nl
    return None


def test_gate_skips_ordinary_lines_and_keeps_fence_and_blank_lines():
    assert not _may_complete_tooluse("hello\nworld\n", "\n")
    assert not _may_complete_tooluse(F + "shell\necho hi\n", "\n")
    assert _may_complete_tooluse(F + "shell\necho hi\n" + F + "\n", "\n")
    assert _may_complete_tooluse(F + "shell\necho hi\n" + F + "\n\n", "\n")
    assert not _may_complete_tooluse("~~~\n", "\n")  # not a fence to the parser
    # A blank line only matters right after a fence line (past other blanks).
    assert not _may_complete_tooluse(F + "shell\necho hi\n\n", "\n")
    assert not _may_complete_tooluse("hello\n \n\n", "\n")
    assert not _may_complete_tooluse("\n", "\n")
    assert _may_complete_tooluse(F + "save a\nx\n" + F + "\n \n", "\n")
    assert _may_complete_tooluse(F + "save a\nx\n" + F + "\n\n\n", "\n")
    # The parser reads a lone "\r" as a line end.
    assert _may_complete_tooluse(F + "save a\nx\r" + F + "\n", "\n")
    assert _may_complete_tooluse(F + "save a\nx\r" + F + "\n\n", "\n")
    assert _may_complete_tooluse(F + "save a\nx\n" + F + "\rhello\n", "\n")
    assert _may_complete_tooluse(F + "save a\nx\n" + F + "\n\rhello\n", "\n")
    assert not _may_complete_tooluse(F + "save a\r\nx\r\n", "\n")
    assert _may_complete_tooluse("x", "x")  # non-newline chars are never gated here


def test_gate_never_changes_the_break_position():
    init_tools(None)
    rng = random.Random(7)
    langs = ["shell", "python", "save", "append", "patch", "text", "json", "tmux", ""]
    lines = [
        "echo hi",
        "x = 1",
        "",
        "",
        " ",
        "hello",
        "<<EOF",
        "EOF",
        "$(date)",
        "'q",
        "  ind",
    ]
    newlines = ["\n"] * 8 + ["\r\n", "\r"]
    ran = 0
    for _ in range(1500):
        parts = []
        for _ in range(rng.randint(1, 14)):
            r = rng.random()
            if r < 0.35:
                parts.append(F + rng.choice(langs))
            elif r < 0.55:
                parts.append(F + rng.choice(["", " "]))
            elif r < 0.6:
                parts.append(rng.choice(["~~~", chr(96) * 4, F + F]))
            else:
                parts.append(rng.choice(lines))
        text = parts[0]
        for part in parts[1:]:
            text += rng.choice(newlines) + part
        text += rng.choice(["", "\n"])
        base = _first_break(text, gated=False)
        gated = _first_break(text, gated=True)
        assert base == gated, repr(text)
        ran += base is not None
    assert ran > 10  # the corpus does contain runnable calls
