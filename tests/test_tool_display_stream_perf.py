"""Streaming ToolCallDisplay must not rescan an open fence on every chunk."""

import random
import re
import time

from gptme.util.tool_display import ToolCallDisplay

_FENCE = re.compile(r" {0,3}(`{3,}|~{3,})(.*)")


def _reference_skip_state(content: str):
    """The original from-scratch scan, kept as an oracle."""
    ranges: list[tuple[int, int]] = []
    fence = ""
    start = None
    pos = 0
    while pos <= len(content):
        newline = content.find("\n", pos)
        line_end = len(content) if newline == -1 else newline
        match = _FENCE.fullmatch(content[pos:line_end])
        if match:
            mark, info = match.groups()
            if start is None:
                fence = mark
                start = pos
            elif mark[0] == fence[0] and len(mark) >= len(fence) and not info.strip():
                ranges.append((start, line_end))
                start = None
                fence = ""
        if newline == -1:
            break
        pos = newline + 1
    if start is not None:
        ranges.append((start, len(content)))
    return ranges, start


def test_incremental_skip_state_matches_reference():
    from gptme.util.tool_display import _FenceScan, _skip_state

    rng = random.Random(1234)
    pieces = [
        "```",
        "~~~",
        "````",
        "python",
        " ",
        "  ",
        "x",
        "\n",
        "\n",
        "@t(c): {}",
        "`",
    ]
    for _ in range(400):
        text = "".join(rng.choice(pieces) for _ in range(rng.randint(0, 40)))
        scan = _FenceScan()
        i = 0
        while i <= len(text):
            i += rng.randint(1, 7)
            prefix = text[:i]
            assert _skip_state(prefix, scan) == _reference_skip_state(prefix), (
                text,
                i,
            )


def test_long_open_fence_streams_in_linear_time():
    """64 KB shell block fed in 8-char chunks took ~18 s (quadratic) before."""
    text = "```shell\n" + "echo hello world\n" * 4000
    display = ToolCallDisplay()
    start = time.perf_counter()
    shown: list[str] = []
    for i in range(0, len(text), 8):
        shown.extend(str(p) for p in display.feed(text[i : i + 8]))
    shown.append(display.finish())
    elapsed = time.perf_counter() - start
    assert "".join(shown) == text
    assert elapsed < 3, f"streaming display took {elapsed:.1f}s"


def test_growing_single_line_fence_body_is_not_reclassified_per_chunk(monkeypatch):
    """A fenced minified-JSON/base64 payload with no newline keeps the last line
    growing. Only a line that starts like a fence can matter, so the body line must
    not be copied and fullmatch-ed on every chunk (the reviewer's P2 on this PR)."""
    from gptme.util import tool_display

    calls = 0
    real = tool_display._classify_fence_line

    def counting(*args, **kwargs):
        nonlocal calls
        calls += 1
        return real(*args, **kwargs)

    monkeypatch.setattr(tool_display, "_classify_fence_line", counting)
    text = '```json\n{"data": "' + "A" * 4000 + '"}\n```\n'
    display = ToolCallDisplay()
    shown: list[str] = []
    for i in range(0, len(text), 8):
        shown.extend(str(p) for p in display.feed(text[i : i + 8]))
    shown.append(display.finish())
    assert "".join(shown) == text
    # Opening "```json" and closing "```" lines may be classified while unfinished;
    # the 4000-char body line (500 chunks) must not be.
    assert calls < 20, calls
