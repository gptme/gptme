"""Normalize DeepSeek DSML tool calls leaked as plain text.

Some OpenAI-compatible providers return DeepSeek's DSML markup in assistant
text or reasoning instead of structured ``tool_calls``. In the native ``tool``
format these helpers rewrite each DSML call into gptme's ``@tool(call_id):
{json}`` syntax, so the normal tool parser can execute it.
"""

from __future__ import annotations

import hashlib
import json
import re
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
    r'<\uff5cDSML\uff5c\s*invoke\s+name="([^"]+)"\s*>(.*?)</\uff5cDSML\uff5c\s*invoke>',
    re.DOTALL,
)
_PARAM_RE = re.compile(
    r'<\uff5cDSML\uff5c\s*parameter\s+name="([^"]+)"'
    r'(?:\s+string="(true|false)")?\s*>(.*?)</\uff5cDSML\uff5c\s*parameter>',
    re.DOTALL,
)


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


def _existing_native_calls(content: str) -> list[tuple[str, Any]]:
    from ..tools.base import find_json_end, toolcall_re

    calls: list[tuple[str, Any]] = []
    for match in toolcall_re.finditer(content):
        start = match.start(3)
        end = find_json_end(content, start)
        if end is None:
            continue
        try:
            kwargs = json.loads(content[start:end])
        except json.JSONDecodeError:
            continue
        calls.append((canonical_tool_name(match.group(1)), kwargs))
    return calls


def normalize_dsml_tool_calls(
    content: str, tool_format: ToolFormat | None = None
) -> str:
    """Rewrite leaked DSML tool calls as native ``@tool(call_id): {json}``.

    No-op unless DSML is present and the active tool format is ``tool``.
    DSML copies that duplicate an already-present native tool call (the model
    drafted the call in reasoning and also emitted it as a structured call) are
    removed without adding a second invocation.
    """
    if _MARKER not in content:
        return content
    if tool_format is None:
        from ..tools import get_tool_format

        tool_format = get_tool_format()
    if tool_format != "tool":
        return content

    calls: list[tuple[str, dict[str, Any]]] = []
    spans: list[tuple[int, int]] = []
    wrapper_spans: list[tuple[int, int]] = []
    for call_block in _CALLS_RE.finditer(content):
        parsed = _parse_invokes(call_block.group(1))
        if parsed:
            calls.extend(parsed)
            wrapper_spans.append(call_block.span())
            spans.append(call_block.span())
    for invoke in _INVOKE_RE.finditer(content):
        start, end = invoke.span()
        if any(ws <= start and end <= we for ws, we in wrapper_spans):
            continue
        parsed = _parse_invokes(invoke.group(0))
        if parsed:
            calls.extend(parsed)
            spans.append((start, end))
    if not calls:
        return content
    spans.sort()

    pieces: list[str] = []
    last = 0
    for start, end in spans:
        pieces.append(content[last:start])
        last = end
    pieces.append(content[last:])
    stripped = "".join(pieces).strip()

    existing = _existing_native_calls(content)
    rendered: list[str] = []
    for index, (name, kwargs) in enumerate(calls):
        if any(n == name and k == kwargs for n, k in existing):
            continue
        digest = hashlib.sha1(
            f"{name}:{json.dumps(kwargs, sort_keys=True)}:{index}".encode()
        ).hexdigest()[:16]
        rendered.append(f"@{name}(call_dsml_{digest}): {json.dumps(kwargs)}")
    # Drop dangling blank lines left by removing the block.
    stripped = re.sub(r"\n{3,}", "\n\n", stripped)
    return (stripped + "\n\n" if stripped else "") + "\n".join(rendered)
