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
_DSML_TAG_RE = re.compile(r"</?\uff5cDSML\uff5c[^>\n]*>")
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
_LEADING_THINK_RE = re.compile(r"^\s*<think(?:ing)?(?:\s+redacted)?>", re.IGNORECASE)


def _leading_think_close(content: str) -> int | None:
    """End offset of the leading synthetic reasoning block, or None if absent."""
    match = _LEADING_THINK_RE.match(content)
    if not match:
        return None
    close = _THINK_CLOSE_RE.search(content, match.end())
    return close.start() if close else -1


def _execution_allowed(content: str, first_pos: int) -> bool:
    """Whether a trailing DSML cluster is a real content-section tool call."""
    close_start = _leading_think_close(content)
    if close_start is None:
        # No reasoning block: allow only a reply that is just the DSML call(s).
        return _only_dsml_or_space(content[:first_pos])
    if close_start == -1 or first_pos < close_start:
        # Inside reasoning: strip only; the model may be drafting or rejecting.
        return False
    close_match = _THINK_CLOSE_RE.search(content, close_start)
    assert close_match is not None
    # After reasoning: only a pure tool-call turn, no visible prose before it.
    return _only_dsml_or_space(content[close_match.end() : first_pos])


_PARAM_TAG_RE = re.compile(r"<(/?)\uff5cDSML\uff5c\s*parameter\b[^>\n]*>")


def _has_open_parameter(text: str) -> bool:
    """Whether ``text`` leaves a ``parameter`` element unclosed.

    A call that follows such an opener lies inside a parameter's content (e.g.
    a string parameter quoting DSML), so it is data, not a tool call.
    """
    depth = 0
    for match in _PARAM_TAG_RE.finditer(text):
        depth += -1 if match.group(1) else 1
    return depth > 0


def _only_dsml_or_space(text: str) -> bool:
    return _DSML_TAG_RE.sub("", text).strip() == ""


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

    reasoning_end = 0
    leading = _LEADING_THINK_RE.match(content)
    if leading:
        close = _THINK_CLOSE_RE.search(content, leading.end())
        reasoning_end = close.end() if close else len(content)
    calls: list[tuple[str, Any]] = []
    for match in toolcall_re.finditer(content):
        start = match.start(3)
        end = find_json_end(content, start)
        if (
            end is None
            or match.start() < reasoning_end
            or _starts_inside(match.start(), fence_ranges)
        ):
            continue
        try:
            kwargs = json.loads(content[start:end])
        except json.JSONDecodeError:
            continue
        calls.append((canonical_tool_name(match.group(1)), kwargs))
    return calls


def _native_call_arg_spans(
    content: str, fence_ranges: list[tuple[int, int]]
) -> list[tuple[int, int]]:
    from ..tools.base import find_json_end, toolcall_re

    spans: list[tuple[int, int]] = []
    for match in toolcall_re.finditer(content):
        if _starts_inside(match.start(), fence_ranges):
            continue
        start = match.start(3)
        end = find_json_end(content, start)
        if end is not None:
            spans.append((start, end))
    return spans


def _merge_spans(spans: list[tuple[int, int]]) -> list[tuple[int, int]]:
    merged: list[tuple[int, int]] = []
    for start, end in sorted(spans):
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))
    return merged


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
    reasoning with a DSML call, or right after it in a pure tool-call content
    section); quoted examples, abandoned drafts and copies beside a structured
    tool call are stripped without running. When the model is known, only
    DeepSeek models are eligible.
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
    for invoke in _INVOKE_RE.finditer(content):
        span = invoke.span()
        if _starts_inside(span[0], fence_ranges):
            continue
        parsed = _parse_invokes(invoke.group(0))
        if parsed:
            entries.append((span, parsed))
    entries.sort(key=lambda entry: entry[0][0])

    if not entries and _DSML_TAG_RE.search(content) is None:
        return content

    protected = _native_call_arg_spans(content, fence_ranges)
    remove_spans = [span for span, _ in entries]
    remove_spans.extend(
        m.span()
        for m in _DSML_TAG_RE.finditer(content)
        if not _starts_inside(m.start(), fence_ranges)
        and not any(
            m.start() < p_end and m.end() > p_start for p_start, p_end in protected
        )
    )

    existing = _existing_native_calls(content, fence_ranges)
    trailing: list[tuple[tuple[int, int], list[tuple[str, dict[str, Any]]]]] = []
    if entries and not existing:
        last_span = entries[-1][0]
        tail = _DSML_TAG_RE.sub("", content[last_span[1] :])
        if _TRAILING_THINK_CLOSE_RE.fullmatch(tail.strip()):
            trailing.append(entries[-1])
            prev_start = last_span[0]
            for entry in reversed(entries[:-1]):
                if not _only_dsml_or_space(content[entry[0][1] : prev_start]):
                    break
                trailing.append(entry)
                prev_start = entry[0][0]
            trailing.reverse()
            first_pos = trailing[0][0][0]
            section_start = 0
            for close in _THINK_CLOSE_RE.finditer(content, 0, first_pos):
                section_start = close.end()
            if not _execution_allowed(content, first_pos) or _has_open_parameter(
                content[section_start:first_pos]
            ):
                trailing.clear()

    pieces: list[str] = []
    last = 0
    for start, end in _merge_spans(remove_spans):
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
