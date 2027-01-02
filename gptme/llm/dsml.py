"""Normalize DeepSeek DSML tool calls leaked as plain text.

Some OpenAI-compatible providers return DeepSeek's DSML markup in assistant
text or reasoning instead of structured ``tool_calls``. In the native ``tool``
format these helpers rewrite each DSML call into gptme's ``@tool(call_id):
{json}`` syntax, so the normal tool parser can execute it.
"""

from __future__ import annotations

import json
import re
import uuid
from typing import TYPE_CHECKING, Any

from ..tools.native_names import canonical_tool_name

if TYPE_CHECKING:
    from ..tools.base import ToolFormat

# The vertical bar is U+FF5C FULLWIDTH VERTICAL LINE.
_MARKER = "<\uff5cDSML\uff5c"
_CALLS_RE = re.compile(
    r"<\uff5cDSML\uff5c\s*calls>(.*?)</\uff5cDSML\uff5c\s*calls>", re.DOTALL
)
_INVOKE_RE = re.compile(
    r'<\uff5cDSML\uff5c\s*invoke\s+name="([^"]+)"\s*>'
    r"((?:(?!<\uff5cDSML\uff5c\s*invoke\b).)*?)"
    r"</\uff5cDSML\uff5c\s*invoke>",
    re.DOTALL,
)
_PARAM_RE = re.compile(
    r'<\uff5cDSML\uff5c\s*parameter\s+name="([^"]+)"'
    r'(?:\s+string="(true|false)")?\s*>(.*?)</\uff5cDSML\uff5c\s*parameter>',
    re.DOTALL,
)
_TRAILING_THINK_CLOSE_RE = re.compile(
    r"(?:</think(?:ing)?(?:\s+redacted)?>\s*)*", re.IGNORECASE
)
_THINK_OPEN_RE = re.compile(r"<think(?:ing)?(?:\s+redacted)?>", re.IGNORECASE)
_THINK_CLOSE_RE = re.compile(r"</think(?:ing)?(?:\s+redacted)?>", re.IGNORECASE)


def _has_think_block(content: str) -> bool:
    return bool(_THINK_OPEN_RE.search(content))


def _execution_allowed(content: str, pos: int) -> bool:
    last_open = max(
        (m.end() for m in _THINK_OPEN_RE.finditer(content) if m.end() <= pos),
        default=-1,
    )
    last_close = max(
        (m.end() for m in _THINK_CLOSE_RE.finditer(content) if m.end() <= pos),
        default=-1,
    )
    if last_open > last_close:
        return True  # inside the reasoning block
    # After reasoning: only a pure tool-call turn, no visible prose before it.
    return last_close != -1 and content[last_close:pos].strip() == ""


def _parse_invokes(text: str) -> list[tuple[str, dict[str, Any]]]:
    calls: list[tuple[str, dict[str, Any]]] = []
    for invoke in _INVOKE_RE.finditer(text):
        name = canonical_tool_name(invoke.group(1).strip())
        kwargs: dict[str, Any] = {}
        for param in _PARAM_RE.finditer(invoke.group(2)):
            value: Any = param.group(3)
            if param.group(2) == "false":
                try:
                    value = json.loads(value)
                except json.JSONDecodeError:
                    pass
            kwargs[param.group(1)] = value
        calls.append((name, kwargs))
    return calls


def _starts_inside(pos: int, ranges: list[tuple[int, int]]) -> bool:
    return any(r_start <= pos < r_end for r_start, r_end in ranges)


def _existing_native_calls(
    content: str, fence_ranges: list[tuple[int, int]]
) -> list[tuple[str, Any]]:
    from ..tools.base import find_json_end, toolcall_re

    calls: list[tuple[str, Any]] = []
    for match in toolcall_re.finditer(content):
        start = match.start(3)
        end = find_json_end(content, start)
        if end is None or _starts_inside(match.start(), fence_ranges):
            continue
        try:
            kwargs = json.loads(content[start:end])
        except json.JSONDecodeError:
            continue
        calls.append((canonical_tool_name(match.group(1)), kwargs))
    return calls


def normalize_dsml_tool_calls(
    content: str,
    tool_format: ToolFormat | None = None,
    *,
    model: str | None = None,
) -> str:
    """Rewrite leaked DSML tool calls as native ``@tool(call_id): {json}``.

    No-op unless DSML is present and the active tool format is ``tool``.
    DSML markup outside fenced code blocks is removed. Only a call at the very
    end of the reply is executed (the shape DeepSeek emits when it finishes
    reasoning with a DSML call, or right after it in the content section);
    quoted examples, abandoned drafts and copies beside a structured tool call
    are stripped without running. When the model is known, only DeepSeek
    models are eligible, and execution requires a reasoning block in the reply.
    """
    if _MARKER not in content:
        return content
    if model is not None and "deepseek" not in model.lower():
        return content
    if tool_format is None:
        from ..tools import get_tool_format

        tool_format = get_tool_format()
    if tool_format != "tool":
        return content

    from ..tools.base import _codeblock_char_ranges  # fmt: skip

    fence_ranges = _codeblock_char_ranges(content)
    entries: list[tuple[tuple[int, int], list[tuple[str, dict[str, Any]]]]] = []
    wrapper_spans: list[tuple[int, int]] = []
    for call_block in _CALLS_RE.finditer(content):
        span = call_block.span()
        if _starts_inside(span[0], fence_ranges):
            continue
        parsed = _parse_invokes(call_block.group(1))
        if parsed:
            entries.append((span, parsed))
            wrapper_spans.append(span)
    for invoke in _INVOKE_RE.finditer(content):
        span = invoke.span()
        if _starts_inside(span[0], fence_ranges):
            continue
        if any(ws <= span[0] and span[1] <= we for ws, we in wrapper_spans):
            continue
        parsed = _parse_invokes(invoke.group(0))
        if parsed:
            entries.append((span, parsed))
    if not entries:
        return content
    entries.sort(key=lambda entry: entry[0][0])

    existing = _existing_native_calls(content, fence_ranges)
    has_think = _has_think_block(content)
    trailing: list[tuple[tuple[int, int], list[tuple[str, dict[str, Any]]]]] = []
    if not existing:
        tail = content[entries[-1][0][1] :]
        last_span = entries[-1][0]
        # Require a reasoning block and either trailing reasoning or a pure
        # content-section call (no visible prose before it). A reply with no
        # reasoning at all is more likely to be quoting the format.
        if (
            has_think
            and _execution_allowed(content, last_span[0])
            and _TRAILING_THINK_CLOSE_RE.fullmatch(tail.strip())
        ):
            trailing.append(entries[-1])
            prev_start = last_span[0]
            for entry in reversed(entries[:-1]):
                if content[entry[0][1] : prev_start].strip():
                    break
                trailing.append(entry)
                prev_start = entry[0][0]
            trailing.reverse()

    pieces: list[str] = []
    last = 0
    for (start, end), _ in entries:
        pieces.append(content[last:start])
        last = end
    pieces.append(content[last:])
    stripped = "".join(pieces)

    rendered: list[str] = []
    for _, calls in trailing:
        for name, kwargs in calls:
            call_id = f"call_dsml_{uuid.uuid4().hex[:16]}"
            rendered.append(f"@{name}({call_id}): {json.dumps(kwargs)}")

    if not rendered:
        return stripped
    return (stripped.rstrip() + "\n\n" if stripped.strip() else "") + "\n".join(
        rendered
    )


def new_dsml_call_lines(before: str, after: str) -> str:
    """Return synthesized ``@...call_dsml_...`` lines added by normalization."""
    old = set(before.splitlines())
    return "\n".join(
        line for line in after.splitlines() if "call_dsml_" in line and line not in old
    )
