"""Narrow, content-validated assistant phase roundtripping for Responses APIs.

Only text, optional phase strings and call-ID ordering anchors are retained.
Never persist provider output objects, reasoning, encrypted data or call arguments.
"""

from __future__ import annotations

import hashlib
import json
import re
from typing import TYPE_CHECKING, Any

from ..tools.base import ToolUse, find_json_end, toolcall_re
from ..tools.native_names import native_tool_name
from .openai_responses import _obj_get

if TYPE_CHECKING:
    from collections.abc import Iterable, Iterator

    from ..message import (
        MessageMetadata,
        ResponsesCallItem,
        ResponsesOutput,
        ResponsesTextItem,
    )


_THINK_SIG = re.compile(r"<!--\s*think-sig:.*?-->\s*", re.DOTALL)


def _reasoning_spans(
    content: str, *, drop_unclosed: bool, preserve_inline_tags: bool
) -> Iterator[tuple[int, int]]:
    """Use the shared fence scan while retaining offsets for item replay."""
    from ..context.compress import _reasoning_segments

    offset = text_start = 0
    for kind, segment in _reasoning_segments(
        content, drop_unclosed=drop_unclosed, preserve_inline_tags=preserve_inline_tags
    ):
        if kind != "text":
            for sig in _THINK_SIG.finditer(content, text_start, offset):
                yield sig.span()
            if kind == "reasoning":
                yield offset, offset + len(segment)
            text_start = offset + len(segment)
        offset += len(segment)
    for sig in _THINK_SIG.finditer(content, text_start, offset):
        yield sig.span()


def _normalize_prose(
    parts: list[str],
    separator: str = "",
    *,
    drop_unclosed: bool = False,
    preserve_inline_tags: bool = False,
) -> Iterator[str]:
    """Scan rendered prose but return text using only the original item spans."""
    content = separator.join(parts)
    spans = _reasoning_spans(
        content, drop_unclosed=drop_unclosed, preserve_inline_tags=preserve_inline_tags
    )
    span = next(spans, None)
    start = 0
    for part in parts:
        end = start + len(part)
        cursor = start
        kept = []
        while span is not None and span[0] < end:
            lo, hi = span
            # Keep the shared fence scan, but do not pair literal markers
            # across items. A signature may consume trailing separator space.
            if start <= lo and lo + len(content[lo:hi].rstrip()) <= end:
                kept.append(content[cursor:lo])
                cursor = min(hi, end)
            span = next(spans, None)
        kept.append(content[cursor:end])
        yield "".join(kept)
        start = end + len(separator)


def _prose(content: str) -> str:
    """Preserve the normal compactor's edge handling for a single item."""
    from ..context.compress import remove_reasoning

    if re.search(r"<think(?:ing)?>", content) and not _THINK_SIG.search(content):
        return remove_reasoning(
            content, drop_unclosed=True, preserve_edges=True, preserve_inline_tags=True
        )
    return next(
        _normalize_prose([content], drop_unclosed=True, preserve_inline_tags=True)
    )


def _native_parts(content: str) -> tuple[list[str], list[ToolUse], list[str]] | None:
    """Parse unchanged content, returning outside prose and exact native spans."""
    calls = [
        call for call in ToolUse.iter_from_content(content, "tool") if call.call_id
    ]
    prose: list[str] = []
    raw_calls: list[str] = []
    cursor = 0
    for call in calls:
        start = call.start
        if start is None or start < cursor:
            return None
        match = toolcall_re.match(content, start)
        end = find_json_end(content, match.start(3)) if match else None
        if end is None:
            return None
        prose.append(content[cursor:start])
        raw_calls.append(content[start:end])
        cursor = end
    prose.append(content[cursor:])
    return prose, calls, raw_calls


def _digest(content: str) -> str:
    return hashlib.sha256(content.encode()).hexdigest()


def _strip_prose_around_calls(
    prose: list[str], raw_calls: list[str], *, preserve_inline_tags: bool
) -> str | None:
    normalized = list(
        _normalize_prose(prose, preserve_inline_tags=preserve_inline_tags)
    )
    if normalized == prose:
        return None
    leading = prose[0][: len(prose[0]) - len(prose[0].lstrip())]
    trailing = prose[-1][len(prose[-1].rstrip()) :]
    stripped = "".join(
        text + (raw_calls[i] if i < len(raw_calls) else "")
        for i, text in enumerate(normalized)
    )
    # Drop line breaks exposed at the edges by reasoning removal while
    # retaining original edge whitespace and any indentation on visible text.
    return (
        leading
        + stripped.removeprefix(leading).removesuffix(trailing).strip("\r\n")
        + trailing
    )


def _stripped_content(
    content: str,
    prose: list[str],
    raw_calls: list[str],
    *,
    preserve_inline_tags: bool,
) -> str | None:
    """Choose one compaction result without changing or hiding any native call."""
    from ..context.compress import remove_reasoning

    # Prefer the normal compactor's output. Its whitespace cleanup must not
    # change literal native arguments or make a call disappear from replay.
    if any(re.search(r"<think(?:ing)?>", part) for part in prose):
        stripped = remove_reasoning(content, preserve_inline_tags=preserve_inline_tags)
        parts = _native_parts(stripped)
        if stripped != content and parts is not None and parts[2] == raw_calls:
            return stripped

    # Literal tags in native JSON can make the whole-message strip unsafe.
    # Strip only the original prose slices, keep the calls byte-for-byte, and
    # check that they are still parsed as calls before authorizing the digest.
    safe = _strip_prose_around_calls(
        prose, raw_calls, preserve_inline_tags=preserve_inline_tags
    )
    if safe is not None:
        parts = _native_parts(safe)
        if parts is not None and parts[2] == raw_calls:
            return safe
    return None


def _message_item_count(items: Iterable[object]) -> int:
    return sum(
        isinstance(item, dict) and item.get("type") == "message" for item in items
    )


def strip_responses_reasoning(
    content: str, output: ResponsesOutput | None = None
) -> str:
    """Apply a reasoning-only edit, preserving visible text in saved phase anchors."""
    preserve_inline_tags = True
    if output is not None:
        captured = output.get("items") if isinstance(output, dict) else None
        if not isinstance(captured, list):
            return content
        preserve_inline_tags = _message_item_count(captured) == 1

    if (parts := _native_parts(content)) is not None:
        prose, _, raw_calls = parts
        stripped = _stripped_content(
            content, prose, raw_calls, preserve_inline_tags=preserve_inline_tags
        )
        if stripped is not None and (
            output is None or replay_responses_output(stripped, output) is not None
        ):
            return stripped
    return content


def _comparison_text(text: str) -> str:
    # Streaming can normalize the spelling of thinking tags. The exact digest
    # still guards edits, and replay uses the captured item's original spelling.
    text = text.replace("<thinking>", "<think>").replace("</thinking>", "</think>")
    return re.sub(r"\n\n\n+", "\n\n", text).strip()


def _replay_arguments(call: ToolUse, raw_call: str) -> str:
    match = toolcall_re.match(raw_call)
    if match is not None:
        arguments = match[3]
        try:
            json.loads(arguments)
        except json.JSONDecodeError:
            pass  # Keep supporting legacy arguments accepted by JSON repair.
        else:
            return arguments
    return json.dumps(call.kwargs or {})


def replay_responses_output(
    content: str, output: object
) -> list[dict[str, Any]] | None:
    """Validate current text AND parsed calls before restoring original order.

    The tool parser may buffer calls until after all prose. Compare text and
    call sequences separately: output indexes, not flattened display positions,
    define replay order. All positions below are recomputed from current content.
    Malformed/hand-edited persistence data falls back to ordinary conversion.
    """
    if not isinstance(output, dict):
        return None
    digest = _digest(content)
    if digest not in (
        output.get("content_digest"),
        output.get("reasoning_stripped_digest"),
    ):
        return None
    captured = output.get("items")
    if not isinstance(captured, list):
        return None
    parts = _native_parts(content)
    if parts is None:
        return None
    text_parts, calls, raw_calls = parts
    # Calls and kwargs come from UNCHANGED current content. Strip reasoning only
    # after removing their spans, so literal tags/signatures in JSON survive.
    # Comparison only: normalize the same blank-line runs as each item below.
    # Replay text, current native kwargs and the exact edit digest stay untouched.
    # Keep single-item replay's established treatment of interrupted thinking.
    # With multiple message items an unmatched literal opener cannot consume a
    # later answer. This also rejects older stored anchors missing that text.
    message_count = _message_item_count(captured)
    single_message = message_count == 1
    normalized_prose = "".join(
        _normalize_prose(
            text_parts,
            drop_unclosed=single_message,
            preserve_inline_tags=single_message,
        )
    )
    remaining = [_comparison_text(normalized_prose)]
    # Flattening erases boundaries between adjacent provider text items.
    # Also compare the unstripped text against the already-normalized anchors.
    if message_count > 1:
        remaining.insert(0, _comparison_text("".join(text_parts)))
    items: list[dict[str, Any]] = []
    call_index = 0
    for item in captured:
        if not isinstance(item, dict):
            return None
        if item.get("type") == "message":
            text = item.get("text")
            if not isinstance(text, str):
                return None
            # Item whitespace is retained in replay, while display separators
            # and reasoning-strip whitespace are not item content.
            match = _comparison_text(text)
            if single_message and match != remaining[0]:
                # Older anchors could truncate at a literal tag. Recover only
                # when the saved text matches the entire legacy normalization.
                legacy_prose = "".join(_normalize_prose(text_parts, drop_unclosed=True))
                if match == _comparison_text(legacy_prose):
                    leading = text[: len(text) - len(text.lstrip())]
                    text = leading + normalized_prose.strip()
                    match = remaining[0]
            remaining = [
                candidate[len(match) :]
                for candidate in map(str.lstrip, remaining)
                if candidate.startswith(match)
            ]
            if not remaining:
                return None
            message: dict[str, Any] = {"role": "assistant", "content": text}
            if "phase" in item:
                if not isinstance(item["phase"], str):
                    return None
                message["phase"] = item["phase"]
            items.append(message)
        elif item.get("type") == "function_call":
            if call_index >= len(calls) or calls[call_index].call_id != item.get(
                "call_id"
            ):
                return None
            call = calls[call_index]
            items.append(
                {
                    "type": "function_call",
                    "call_id": call.call_id,
                    "name": native_tool_name(call.tool),
                    "arguments": _replay_arguments(call, raw_calls[call_index]),
                }
            )
            call_index += 1
        else:
            return None
    return (
        items
        if call_index == len(calls) and any(not text.strip() for text in remaining)
        else None
    )


class ResponsesPhaseCapture:
    """Observe text-item boundaries alongside (not inside) the tool parser."""

    def __init__(self) -> None:
        self.items: dict[int, ResponsesTextItem | ResponsesCallItem] = {}

    def output_item(self, index: int, item: Any) -> None:
        kind = _obj_get(item, "type")
        if kind == "message":
            previous = self.items.get(index)
            text = "".join(
                _obj_get(part, "text", "")
                if _obj_get(part, "type") == "output_text"
                else _obj_get(part, "refusal", "")
                if _obj_get(part, "type") == "refusal"
                else ""
                for part in (_obj_get(item, "content", None) or [])
            )
            captured: ResponsesTextItem = {"type": "message", "text": text}
            if previous and previous["type"] == "message":
                captured = {**previous, "text": text or previous["text"]}
            phase = _obj_get(item, "phase")
            if isinstance(phase, str):
                # SDK documents commentary/final_answer. Codex also has
                # partial_answer; unknown optional strings are preserved, not
                # coerced into either known value or an end-turn policy.
                captured["phase"] = phase
            self.items[index] = captured
        elif kind == "function_call":
            call_id = _obj_get(item, "call_id", "") or _obj_get(item, "id", "")
            if isinstance(call_id, str):
                self.items[index] = {"type": "function_call", "call_id": call_id}

    def events(self, events: Iterable[Any]) -> Iterator[Any]:
        for event in events:
            kind = _obj_get(event, "type")
            index = _obj_get(event, "output_index", 0)
            if kind in ("response.output_item.added", "response.output_item.done"):
                self.output_item(index, _obj_get(event, "item"))
            elif kind == "response.output_text.delta":
                item = self.items.get(index)
                if item and item["type"] == "message":
                    item["text"] += _obj_get(event, "delta", "") or ""
            elif kind in ("response.completed", "response.done", "response.incomplete"):
                response = _obj_get(event, "response")
                for i, output in enumerate(_obj_get(response, "output", None) or []):
                    self.output_item(i, output)
            yield event

    def metadata(
        self,
        metadata: MessageMetadata | None,
        content: str,
        *,
        prose_separator: str = "\n",
    ) -> MessageMetadata | None:
        ordered = [item for _, item in sorted(self.items.items())]
        if not any(item["type"] == "message" and "phase" in item for item in ordered):
            return metadata
        # A terminal function item is not proof that the parser accepted it.
        # Keep only anchors for native calls actually present in current output.
        parts = _native_parts(content)
        if parts is None:
            return metadata
        prose, parsed_calls, raw_calls = parts
        calls = [call.call_id for call in parsed_calls]
        filtered: list[ResponsesTextItem | ResponsesCallItem] = []
        text_items = [item["text"] for item in ordered if item["type"] == "message"]
        single_message = len(text_items) == 1
        normalized = (
            iter([_prose(text_items[0])])
            if single_message
            else _normalize_prose(text_items, prose_separator)
        )
        for item in ordered:
            if item["type"] == "function_call":
                if item["call_id"] not in calls:
                    continue
                calls.remove(item["call_id"])
            else:
                item = {**item, "text": next(normalized)}
            filtered.append(item)
        output: ResponsesOutput = {
            "content_digest": _digest(content),
            "items": filtered,
        }
        # Allow a prose-only reasoning-strip edit, never a transform of argument
        # strings. Every native span is copied byte-for-byte into this anchor.
        stripped = _stripped_content(
            content, prose, raw_calls, preserve_inline_tags=single_message
        )
        if stripped is not None:
            output["reasoning_stripped_digest"] = _digest(stripped)
            if replay_responses_output(stripped, output) is None:
                del output["reasoning_stripped_digest"]
        if replay_responses_output(content, output) is None:
            return metadata
        return {**(metadata or {}), "responses_output": output}
