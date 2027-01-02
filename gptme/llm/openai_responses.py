"""Shared helpers for OpenAI Responses API providers."""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, TypedDict

import httpx
from typing_extensions import NotRequired

from ..tools.base import _codeblock_char_ranges, truncate_tool_description
from ..tools.native_names import canonical_tool_name, native_tool_name
from .utils import (
    ThinkDelimiterSanitizer,
    extract_tool_uses_from_assistant_message,
    parameters2dict,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Generator, Iterable

    from ..message import Message
    from ..tools import ToolSpec
    from .models import ModelMeta

logger = logging.getLogger(__name__)

# Responses API rejects `instructions` longer than 1,048,576 characters.
_RESPONSES_INSTRUCTIONS_MAX_CHARS = 1_048_576
_RESPONSES_INSTRUCTIONS_TRUNCATION_MARKER = "\n\n[... middle of instructions truncated to fit the Responses API character cap ...]\n\n"


# With a text tool format (markdown, xml) the request carries no API tool list.
# OpenAI's models are trained to treat that list as the whole truth about their
# tools: with it empty they say "no tool is available", make up the output, or
# announce a step and stop, though the prompt describes the tools. Measured with
# gptme's five basic evals on gpt-6-luna; the wording matters, so measure a change.
TEXT_TOOL_FORMAT_NOTE = (
    "The API's own tool list is empty in this deployment on purpose, because it does "
    "not carry your tools. Your tools are described in this prompt and every one of "
    "them is available. To use a tool, write the call as text in your reply, in the "
    "format shown in this prompt (never as a function call). If a task needs a tool, "
    "call it in your first reply. Never say a tool is unavailable, and never guess "
    "what a tool would have returned. Start your reply with the call itself: a reply "
    "that only says what you will do ends your turn and nothing happens. The result "
    "comes back in the next message, never within the same reply."
)


def text_tool_format_note(tools: list[Any] | None, instructions: str | None) -> str:
    """The note for a request that carries tools only as text, else ``""``.

    The note says the tools are described in the prompt, so it is only sent when
    ``instructions`` holds the tools overview: not for a title or summary request
    built from its own short prompt while the session has tools loaded. A request
    that must not call tools, but sends the conversation, passes ``tools=[]``.
    """
    if tools is not None:
        return ""
    from ..tools import get_tool_format, get_tools  # fmt: skip

    tool_format = get_tool_format()
    if tool_format == "tool" or not get_tools():
        return ""
    overview = "<tools>" if tool_format == "xml" else "# Tools Overview"
    if not instructions or overview not in instructions:
        return ""
    return TEXT_TOOL_FORMAT_NOTE


def clamp_responses_instructions(
    text: str | list[str],
    limit: int = _RESPONSES_INSTRUCTIONS_MAX_CHARS,
    marker: str = _RESPONSES_INSTRUCTIONS_TRUNCATION_MARKER,
) -> str:
    """Keep Responses `instructions` within the API character cap.

    Pass separate system messages to preserve their boundaries. A pre-joined
    string uses paragraphs as a best-effort fallback for direct callers.
    When possible, cut only the middle of the largest message; this preserves
    every smaller instruction and avoids sacrificing roughly half the prompt for
    a small overflow. The largest message keeps both ends because
    `prepare_messages` merges adjacent system messages, so trailing guidance may
    sit at its tail. If no single message can absorb the excess, fall back to
    retaining both ends of the joined text.
    """
    parts = list(text) if isinstance(text, list) else text.split("\n\n")
    text = "\n\n".join(parts)
    if len(text) <= limit:
        return text

    overflow = len(text) - limit
    largest_index = max(range(len(parts)), key=lambda index: len(parts[index]))
    largest = parts[largest_index]
    keep = len(largest) - overflow - len(marker)
    if keep > 0:
        head_len = keep // 2
        tail_start = len(largest) - (keep - head_len)
        parts[largest_index] = largest[:head_len] + marker + largest[tail_start:]
        clamped = "\n\n".join(parts)
    else:
        head_len = (limit - len(marker)) // 2
        tail_len = limit - len(marker) - head_len
        clamped = text[:head_len] + marker + text[-tail_len:]

    logger.warning(
        "Responses instructions exceeded %d chars (%d); removed %d chars to fit the API cap",
        limit,
        len(text),
        overflow,
    )
    return clamped


class ResponsesStreamError(httpx.RemoteProtocolError):
    """Explicit generation failure in a Responses API result or stream."""

    def __init__(self, event_type: str, code: str, message: str):
        self.event_type = event_type
        self.code = code
        self.message = message
        self.body = {"code": code, "message": message}
        super().__init__(f"Responses stream {event_type}: {code}: {message}")

    @classmethod
    def from_error(cls, event_type: str, error: Any) -> ResponsesStreamError:
        """Keep the provider code for retries without exposing the full response."""
        code = _obj_get(error, "code") or "unknown_error"
        message = _obj_get(error, "message") or "Generation failed"
        return cls(event_type, code, message)


class ContentPart(TypedDict):
    """A content part in a multimodal message."""

    type: str
    text: NotRequired[str]
    image_url: NotRequired[dict[str, str]]


MessageContent = str | list[ContentPart | str] | None


class ToolCallFunction(TypedDict):
    """Function details in a tool call."""

    name: str
    arguments: str


class ToolCall(TypedDict):
    """A tool call in an assistant message."""

    id: str
    type: str
    function: ToolCallFunction


class MessageDict(TypedDict):
    """Dictionary representation of a chat message for API calls."""

    role: str
    content: MessageContent
    tool_calls: NotRequired[list[ToolCall]]
    tool_call_id: NotRequired[str]
    call_id: NotRequired[str]
    reasoning_content: NotRequired[str]
    files: NotRequired[list[str]]
    # Only the Responses preparation path populates these validated items.
    responses_items: NotRequired[list[dict[str, Any]]]


@dataclass(frozen=True)
class UsageTokenCounts:
    input_tokens: int | None
    output_tokens: int | None
    cache_read_tokens: int | None
    cache_creation_tokens: int | None
    total_tokens: int | None
    reasoning_tokens: int | None = None


def _obj_get(obj: Any, key: str, default: Any = None) -> Any:
    if isinstance(obj, dict):
        return obj.get(key, default)
    return getattr(obj, key, default)


def served_model_from(obj: Any) -> str | None:
    """Return ``obj.model`` (dict key or attribute) if it is a non-empty string.

    Used to record the model id the provider reports in its response as
    ``MessageMetadata.served_model``. Anything else (missing, ``None``, empty,
    or a non-string such as a test mock) yields ``None`` so the key stays absent.
    """
    if obj is None:
        return None
    value = _obj_get(obj, "model", None)
    if isinstance(value, str) and value.strip():
        return value
    return None


def _longest_suffix_prefix(text: str, pattern: str) -> str:
    """Return the longest suffix of ``text`` that could continue ``pattern``."""
    max_len = min(len(text), len(pattern) - 1)
    for size in range(max_len, 0, -1):
        suffix = text[-size:]
        if pattern.startswith(suffix):
            return suffix
    return ""


def _filter_duplicate_thinking_text(
    text: str, *, in_thinking_block: bool
) -> tuple[str, str, bool]:
    """Strip raw <thinking>...</thinking> spans after structured reasoning events."""

    open_tag = "<thinking>"
    close_tag = "</thinking>"
    output_parts: list[str] = []
    remaining = text

    while remaining:
        if in_thinking_block:
            close_index = remaining.find(close_tag)
            if close_index == -1:
                pending = _longest_suffix_prefix(remaining, close_tag)
                return "".join(output_parts), pending, True
            remaining = remaining[close_index + len(close_tag) :]
            in_thinking_block = False
            continue

        open_index = remaining.find(open_tag)
        if open_index == -1:
            pending = _longest_suffix_prefix(remaining, open_tag)
            if pending:
                output_parts.append(remaining[: -len(pending)])
            else:
                output_parts.append(remaining)
            return "".join(output_parts), pending, False

        output_parts.append(remaining[:open_index])
        remaining = remaining[open_index + len(open_tag) :]
        in_thinking_block = True

    return "".join(output_parts), "", in_thinking_block


def _content_to_text(content: MessageContent) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content

    text_parts: list[str] = []
    for part in content:
        if isinstance(part, str):
            text_parts.append(part)
        elif isinstance(part, dict) and part.get("type") == "text":
            text_parts.append(part.get("text", ""))
    return "".join(text_parts)


def _content_to_responses_input(content: MessageContent) -> str | list[dict[str, Any]]:
    if content is None:
        return ""
    if isinstance(content, str):
        return content

    converted: list[dict[str, Any]] = []
    for part in content:
        if isinstance(part, str):
            converted.append({"type": "input_text", "text": part})
            continue
        if not isinstance(part, dict):
            raise TypeError(f"Unsupported content part type: {type(part)!r}")

        part_type = part.get("type")
        if part_type == "text":
            converted.append({"type": "input_text", "text": part.get("text", "")})
        elif part_type == "image_url":
            image_url = _obj_get(part.get("image_url", {}), "url")
            if not image_url:
                raise ValueError("image_url content part missing url")
            converted.append(
                {
                    "type": "input_image",
                    "image_url": image_url,
                    "detail": "auto",
                }
            )
        else:
            raise ValueError(f"Unsupported responses input part type: {part_type!r}")

    if all(item["type"] == "input_text" for item in converted):
        return "".join(item["text"] for item in converted)
    return converted


def _tool_spec_to_responses_tool(spec: ToolSpec) -> dict[str, Any]:
    """Convert a ToolSpec to the flat Responses API function tool format."""
    name = native_tool_name(spec.name)
    # Prefer a format-specific compact summary verbatim (see _spec2tool).
    description = (
        spec.instructions_format.get("tool")
        or spec.get_instructions("tool")
        or spec.desc
        or ""
    )
    description = truncate_tool_description(description, spec.name)
    tool: dict[str, Any] = {
        "type": "function",
        "name": name,
        "description": description,
        "parameters": parameters2dict(spec.parameters),
    }
    # Responses defaults to strict schemas, which make every property required.
    if any(not param.required for param in spec.parameters):
        tool["strict"] = False
    return tool


def _mark_call_turn(
    call_turns: dict[int, int],
    items: list[dict[str, Any]],
    start: int,
    turn: int,
) -> None:
    """Record the originating assistant turn for newly appended function_call items."""
    for idx in range(start, len(items)):
        if items[idx].get("type") == "function_call":
            call_turns[idx] = turn


def _pair_missing_tool_results(
    items: list[dict[str, Any]],
    call_turns: dict[int, int] | None = None,
) -> list[dict[str, Any]]:
    """Keep interrupted or unexecuted tool calls replayable without inventing results.

    A result belongs to the nearest preceding turn with an unpaired call of its
    ID, and within that turn to the earliest unanswered call, so a reused ID
    neither hides a later orphaned call nor reverses calls in the same turn.
    """
    pending: dict[str, list[tuple[int, int]]] = {}
    matched_output_indices: set[int] = set()
    for idx, item in enumerate(items):
        if item.get("type") == "function_call":
            turn = call_turns.get(idx, idx) if call_turns is not None else idx
            pending.setdefault(item["call_id"], []).append((turn, idx))
        elif item.get("type") == "function_call_output":
            calls = pending.get(item["call_id"])
            if calls:
                latest_turn = calls[-1][0]
                match_pos = next(
                    i for i, (turn, _) in enumerate(calls) if turn == latest_turn
                )
                calls.pop(match_pos)
                matched_output_indices.add(idx)
    orphan_calls = {idx for calls in pending.values() for _, idx in calls}

    paired_items: list[dict[str, Any]] = []
    for idx, item in enumerate(items):
        if (
            item.get("type") == "function_call_output"
            and idx not in matched_output_indices
        ):
            # Drop orphaned results — no preceding unpaired call was recorded.
            # Sending an unmatched result to the Responses API causes a 400 error.
            logger.warning(
                "Dropping orphaned tool result for call_id %s (no preceding call recorded)",
                item["call_id"],
            )
            continue
        paired_items.append(item)
        if idx in orphan_calls:
            logger.warning("No tool result recorded for call_id %s", item["call_id"])
            paired_items.append(
                {
                    "type": "function_call_output",
                    "call_id": item["call_id"],
                    "output": "Error: No tool result was recorded for this call. "
                    "Execution may have been skipped or interrupted; do not assume it succeeded.",
                }
            )
    return paired_items


def _route_system_text(
    text: str, instructions_parts: list[str], items: list[dict[str, Any]]
) -> None:
    """Place a system message so the cacheable request prefix stays stable.

    Leading system messages (before any conversation item) form the static system
    prompt, sent first (``with_instructions``). Later ones (time updates, token
    warnings, hook-injected notices) are kept in place as ``developer`` input
    items. Folding them into the system prompt rewrites the very top of the prompt whenever one appears,
    which invalidates the provider's prefix cache for the whole conversation
    (cache read collapses to the static system prompt on that turn).
    """
    if items:
        items.append({"role": "developer", "content": text})
    else:
        instructions_parts.append(text)


def with_instructions(
    input_items: list[dict[str, Any]], instructions: str | None
) -> list[dict[str, Any]]:
    """Put the system prompt in front of ``input_items`` as a ``developer`` item.

    In the top-level ``instructions`` field, GPT-6.2 and newer never read it from
    the prompt cache, so every call paid for the whole system prompt again. As the
    first input item it is cached on every model, and Codex sends it that way too.
    """
    if instructions is None:
        return input_items
    return [{"role": "developer", "content": instructions}, *input_items]


def _messages_dicts_to_responses_input(
    messages_dicts: list[MessageDict],
) -> tuple[str | None, list[dict[str, Any]]]:
    instructions_parts: list[str] = []
    items: list[dict[str, Any]] = []
    call_turns: dict[int, int] = {}

    for turn, message in enumerate(messages_dicts):
        role = message["role"]
        tool_call_id = _obj_get(message, "tool_call_id") or _obj_get(message, "call_id")

        if role == "system" and tool_call_id:
            items.append(
                {
                    "type": "function_call_output",
                    "call_id": tool_call_id,
                    "output": _content_to_text(message["content"]),
                }
            )
            continue

        if role == "tool":
            items.append(
                {
                    "type": "function_call_output",
                    "call_id": tool_call_id,
                    "output": _content_to_text(message["content"]),
                }
            )
            continue

        if role == "system":
            text = _content_to_text(message["content"]).strip()
            if text:
                _route_system_text(text, instructions_parts, items)
            continue

        if role == "assistant" and "responses_items" in message:
            start = len(items)
            items.extend(message["responses_items"])
            _mark_call_turn(call_turns, items, start, turn)
            continue

        if role == "assistant" and message.get("tool_calls"):
            # Ordinary fallback must retain processed image parts alongside calls.
            content = _content_to_responses_input(message.get("content"))
            if isinstance(content, str):
                content = content.strip()
            if content:
                items.append({"role": "assistant", "content": content})
            start = len(items)
            for tool_call in message["tool_calls"]:
                function = tool_call["function"]
                items.append(
                    {
                        "type": "function_call",
                        "call_id": tool_call["id"],
                        "name": function["name"],
                        "arguments": function["arguments"],
                    }
                )
            _mark_call_turn(call_turns, items, start, turn)
            continue

        items.append(
            {
                "role": role,
                "content": _content_to_responses_input(message["content"]),
            }
        )

    instructions = (
        clamp_responses_instructions(instructions_parts) if instructions_parts else None
    )
    return instructions, _pair_missing_tool_results(items, call_turns)


def _files_to_responses_input(
    msg: Message, model: ModelMeta | None
) -> str | list[dict[str, Any]]:
    """The attached files of a message: pictures as input parts, or why one is missing.

    Text files are already embedded in the content (embed_attached_file_content).
    """
    if model is None or not msg.files:
        return ""
    from .llm_openai import _process_file  # fmt: skip

    files = {"role": "user", "content": "", "files": [str(f) for f in msg.files]}
    return _content_to_responses_input(_process_file(files, model)["content"])


def _messages_to_responses_input(
    messages: list[Message], model: ModelMeta | None = None
) -> tuple[str | None, list[dict[str, Any]]]:
    """Convert gptme messages to Responses API instructions and input items.

    With ``model``, attached pictures are sent too. The API takes them from the
    user only, so a tool's or system message's pictures become a user message.
    Those of the leading system messages follow after the last of them: an item
    in between would push the rest out of the instructions.
    """
    instructions_parts: list[str] = []
    items: list[dict[str, Any]] = []
    leading_pictures: list[dict[str, Any]] = []
    call_turns: dict[int, int] = {}

    for turn, msg in enumerate(messages):
        attached = (
            "" if msg.role == "assistant" else _files_to_responses_input(msg, model)
        )
        pictures = attached if isinstance(attached, list) else []
        # No picture among the files: only the reasons why
        content = (
            f"{msg.content}\n\n{attached}" if attached and not pictures else msg.content
        )

        if leading_pictures and (msg.role != "system" or msg.call_id):
            items.append({"role": "user", "content": leading_pictures})
            leading_pictures = []

        if msg.role == "system" and msg.call_id:
            items.append(
                {
                    "type": "function_call_output",
                    "call_id": msg.call_id,
                    "output": content,
                }
            )
            if pictures:
                items.append({"role": "user", "content": pictures})
            continue

        if msg.role == "system":
            text = _content_to_text(content).strip()
            if text:
                _route_system_text(text, instructions_parts, items)
            if pictures and items:
                items.append({"role": "user", "content": pictures})
            else:
                leading_pictures.extend(pictures)
            continue

        if msg.role == "assistant":
            from .responses_phase import replay_responses_output

            captured = (msg.metadata or {}).get("responses_output")
            # Text-only capture cannot validate attachments, which are not sent
            # for the assistant: use the ordinary conversion.
            replay = (
                replay_responses_output(msg.content, captured)
                if captured and not (msg.files or msg.file_hashes)
                else None
            )
            if replay is not None:
                start = len(items)
                items.extend(replay)
                _mark_call_turn(call_turns, items, start, turn)
                continue
            content_parts, tool_uses = extract_tool_uses_from_assistant_message(
                msg.content, tool_format_override="tool"
            )
            text = "".join(
                part["text"] if isinstance(part, dict) else str(part)
                for part in content_parts
            ).strip()
            if text:
                items.append({"role": "assistant", "content": text})
            elif not tool_uses:
                items.append({"role": "assistant", "content": msg.content})
            start = len(items)
            items.extend(
                {
                    "type": "function_call",
                    "name": native_tool_name(tooluse.tool),
                    "call_id": tooluse.call_id or "",
                    "arguments": json.dumps(tooluse.kwargs or {}),
                }
                for tooluse in tool_uses
            )
            _mark_call_turn(call_turns, items, start, turn)
            continue

        if pictures:
            text_parts = [{"type": "input_text", "text": content}] if content else []
            items.append({"role": "user", "content": [*text_parts, *pictures]})
            continue

        items.append(
            {"role": msg.role, "content": _content_to_responses_input(content)}
        )

    if leading_pictures:
        items.append({"role": "user", "content": leading_pictures})

    instructions = (
        clamp_responses_instructions(instructions_parts) if instructions_parts else None
    )
    return instructions, _pair_missing_tool_results(items, call_turns)


@dataclass
class _ResponseFunctionCall:
    """Withhold executable syntax until streamed arguments can be reconciled."""

    name: str = ""
    call_id: str = ""
    item_id: str = ""
    arguments: str = ""
    complete_arguments: str | None = None
    invalid: bool = False

    def snapshot(self, item: Any) -> None:
        for key in ("name", "call_id"):
            value = _obj_get(item, key, "") or ""
            previous = getattr(self, key)
            if value and previous and value != previous:
                self.invalid = True
            if value:
                setattr(self, key, value)
        arguments = _obj_get(item, "arguments", None)
        if isinstance(arguments, str):
            if not arguments.startswith(self.arguments):
                self.invalid = True
            if (
                self.complete_arguments is not None
                and arguments != self.complete_arguments
            ):
                self.invalid = True
            self.complete_arguments = arguments
        if _obj_get(item, "status", None) == "incomplete":
            self.invalid = True

    def chunk(self) -> str:
        arguments = self.complete_arguments
        if arguments is None:
            arguments = self.arguments
        try:
            valid = isinstance(json.loads(arguments), dict)
        except (ValueError, TypeError):
            valid = False
        if (
            self.invalid
            or not valid
            or not self.name
            or not (self.call_id or self.item_id)
        ):
            logger.warning("Skipping incomplete or conflicting Responses function call")
            return ""
        return f"\n@{canonical_tool_name(self.name)}({self.call_id or self.item_id}): {arguments}"


class _ResponseFunctionCalls:
    """Resolve item IDs, call IDs and output positions without mixing calls."""

    def __init__(self) -> None:
        self.calls: list[_ResponseFunctionCall] = []
        self.items: dict[str, _ResponseFunctionCall] = {}
        self.ids: dict[str, _ResponseFunctionCall] = {}
        self.indices: dict[int, _ResponseFunctionCall] = {}

    def get(self, event: Any, item: Any = None) -> _ResponseFunctionCall:
        item_id = _obj_get(item, "id", "") or _obj_get(event, "item_id", "")
        call_id = _obj_get(item, "call_id", "") or _obj_get(event, "call_id", "")
        index = _obj_get(event, "output_index", None)
        # Older subscription events omit all routing fields for their sole call.
        if index is None and not item_id and not call_id:
            if len(self.calls) == 1:
                return self.calls[0]
            if self.calls:
                # With parallel calls, guessing index zero can execute another
                # call's arguments or poison a later authoritative snapshot.
                # Keep this fragment out of every routing table.
                return _ResponseFunctionCall(invalid=True)
            index = 0
        matches = [
            call
            for call in (
                self.items.get(item_id),
                self.ids.get(call_id),
                self.indices.get(index),
            )
            if call is not None
        ]
        if matches:
            call = matches[0]
            if any(other is not call for other in matches):
                for other in matches:
                    other.invalid = True
        elif (
            index is None
            and len(self.calls) == 1
            and not self.calls[0].item_id
            and not self.calls[0].call_id
        ):
            call = self.calls[0]
        else:
            call = _ResponseFunctionCall()
            self.calls.append(call)
        if item_id:
            if call.item_id and call.item_id != item_id:
                call.invalid = True
            call.item_id = item_id
            self.items[item_id] = call
        if call_id:
            if call.call_id and call.call_id != call_id:
                call.invalid = True
            call.call_id = call_id
            self.ids[call_id] = call
        if index is not None:
            self.indices[index] = call
        return call


def _completed_output_chunks(response_obj: Any) -> Generator[str, None, None]:
    """Rebuild text/tool-call chunks from a terminal response's ``output``."""
    for item in _obj_get(response_obj, "output", None) or []:
        item_type = _obj_get(item, "type")
        if item_type == "message":
            for part in _obj_get(item, "content", None) or []:
                part_type = _obj_get(part, "type")
                if part_type == "output_text":
                    text = _obj_get(part, "text", "")
                elif part_type == "refusal":
                    text = _obj_get(part, "refusal", "")
                else:
                    continue
                if text:
                    yield text
        elif item_type == "function_call":
            name = _obj_get(item, "name", "")
            call_id = _obj_get(item, "call_id", "") or _obj_get(item, "id", "")
            arguments = _obj_get(item, "arguments", "") or ""
            yield f"\n@{canonical_tool_name(name)}({call_id}): {arguments}"


def _is_empty_message(items: list[Any]) -> bool:
    """Whether the closed output items hold a message, and its text is empty.

    ChatGPT ends a turn like this when the model has nothing to add. An unclosed
    message, or one without a text part, is no proof that nothing was lost.
    """
    messages = [item for item in items if _obj_get(item, "type") == "message"]
    return bool(messages) and all(
        _obj_get(message, "status") == "completed"
        and (parts := _obj_get(message, "content", None))
        and all(
            _obj_get(part, "type") == "output_text" and _obj_get(part, "text") == ""
            for part in parts
        )
        for message in messages
    )


def _keep_calls_outside_fences(
    chunks: list[tuple[str, bool]], separator: str = ""
) -> list[str]:
    """Move native calls after prose when output-item order puts them in a fence."""
    prose = [text for text, is_call in chunks if not is_call]
    calls = [text for text, is_call in chunks if is_call]
    if calls:
        fences = _codeblock_char_ranges(separator.join(prose))
        offset = 0
        for text, is_call in chunks:
            if is_call:
                if any(start < offset < end for start, end in fences):
                    # Keep the calls in order. Phase replay restores the provider's
                    # item order from its separate anchors.
                    return prose + calls
            else:
                offset += len(text) + len(separator)
    return [text for text, _ in chunks]


def _stream_responses_events(
    event_iter: Iterable[Any],
    *,
    usage_callback: Callable[[Any], None] | None = None,
    model_callback: Callable[[str], None] | None = None,
    incomplete_callback: Callable[[], None] | None = None,
    empty_message_callback: Callable[[], None] | None = None,
) -> Generator[str, None, None]:
    """Process a Responses API event stream, yielding formatted text chunks.

    Reconcile native calls with terminal output even after prose/reasoning
    deltas. Call syntax is withheld until reconciliation so partial or conflicting
    JSON can never become executable. Text retains the no-delta fallback without
    replaying text already streamed. Empty streams log shape, never content.

    ``empty_message_callback`` is called when the stream produced nothing because
    the model's message is empty, as opposed to a message that never arrived.
    """
    event_types: dict[str, int] = {}
    terminal: dict[str, Any] = {}
    calls = _ResponseFunctionCalls()
    message_emitted = False
    emitted_ws = ""
    reasoning: list[str] = []
    closed_items: list[Any] = []

    def _counted(events: Iterable[Any]) -> Generator[Any, None, None]:
        nonlocal message_emitted, emitted_ws
        for event in events:
            event_type = str(_obj_get(event, "type", "") or "?")
            event_types[event_type] = event_types.get(event_type, 0) + 1
            if event_type == "response.output_item.done":
                closed_items.append(_obj_get(event, "item", None))
            # The renderer wraps reasoning in <think> tags. Neither those nor
            # reasoning deltas mean the answer itself has been streamed.
            if not message_emitted:
                delta = _obj_get(event, "delta", "") or ""
                if event_type in (
                    "response.output_text.delta",
                    "response.refusal.delta",
                ):
                    if delta.strip():
                        message_emitted = True
                        reasoning.clear()
                    else:
                        emitted_ws += delta
                elif (
                    event_type
                    in ("response.reasoning_text.delta", "response.reasoning.delta")
                    and delta
                ):
                    reasoning.append(delta)
            yield event

    yield from _stream_responses_event_chunks(
        _counted(event_iter),
        usage_callback=usage_callback,
        model_callback=model_callback,
        incomplete_callback=incomplete_callback,
        terminal=terminal,
        calls=calls,
    )

    response_obj = terminal.get("response")
    # Some streams echo the reasoning verbatim as a terminal message.
    streamed_reasoning = "".join(reasoning)
    strip_prefix = emitted_ws
    last_message_index: int | None = None
    ordered_output: list[str | _ResponseFunctionCall] = []
    for index, item in enumerate(_obj_get(response_obj, "output", None) or []):
        if _obj_get(item, "type") == "function_call":
            last_message_index = None
            call = calls.get({"output_index": index}, item)
            call.snapshot(item)
            if not any(previous is call for previous in ordered_output):
                ordered_output.append(call)
        elif not message_emitted and _obj_get(item, "type") == "message":
            for chunk in _completed_output_chunks({"output": [item]}):
                # The streamed whitespace is already in the output. If the
                # terminal text repeats it, yielding both would add it twice
                # (four leading spaces turn a heading into a code block). Only
                # the very start of the reply is affected: later parts keep
                # their own indentation.
                if strip_prefix:
                    chunk = chunk.removeprefix(strip_prefix)
                    strip_prefix = ""
                if chunk and chunk != streamed_reasoning:
                    if last_message_index is not None and index != last_message_index:
                        ordered_output.append("\n")
                    last_message_index = index
                    ordered_output.append(chunk)
    # Terminal order is authoritative; retain calls from delta-only providers.
    ordered_output.extend(
        call
        for call in calls.calls
        if not any(previous is call for previous in ordered_output)
    )
    # Render only after all snapshots: a later item can invalidate an earlier call.
    recovered: list[tuple[str, bool]] = []
    for part in ordered_output:
        chunk = part.chunk() if isinstance(part, _ResponseFunctionCall) else part
        if chunk:
            recovered.append((chunk, not isinstance(part, str)))
    if recovered:
        logger.debug(
            "Responses stream reconciled %d chunk(s) from function calls/terminal output",
            len(recovered),
        )
        yield from _keep_calls_outside_fences(recovered)
        return
    if event_types and not message_emitted and not streamed_reasoning:
        output_items = _obj_get(response_obj, "output", None) or []
        # An item that was opened and never closed may have held the answer. A
        # rejected call leaves nothing either, and that is not an empty message.
        opened = event_types.get("response.output_item.added", 0)
        if (
            not calls.calls
            and (output_items or opened <= len(closed_items))
            and _is_empty_message([*closed_items, *output_items])
        ):
            logger.debug("Responses stream closed with an empty message")
            if empty_message_callback is not None:
                empty_message_callback()
            return
        logger.warning(
            "Responses stream produced no content: events=%s output_items=%s",
            event_types,
            [_obj_get(item, "type") for item in output_items],
        )


def _stream_responses_event_chunks(
    event_iter: Iterable[Any],
    *,
    usage_callback: Callable[[Any], None] | None = None,
    model_callback: Callable[[str], None] | None = None,
    incomplete_callback: Callable[[], None] | None = None,
    terminal: dict[str, Any] | None = None,
    calls: _ResponseFunctionCalls | None = None,
) -> Generator[str, None, None]:
    """Delta-level worker for :func:`_stream_responses_events`.

    Works with both OpenAI SDK event objects and raw SSE dicts from the
    subscription provider — ``_obj_get()`` handles both dict and attribute access.
    Accepts ``response.reasoning_text.delta`` (SDK) or ``response.reasoning.delta``
    (chatgpt.com backend) interchangeably.

    ``usage_callback`` is called with the usage object from ``response.completed``
    and ``response.done`` events (subscription streams use ``response.done``).

    ``model_callback`` is called with the provider-reported model id
    (``response.model``) whenever a ``response.created``,
    ``response.in_progress``, ``response.completed`` or ``response.done`` event
    carries a non-empty one, so callers keeping the last value get the
    completed/done model when present. On completed/done it fires before
    ``usage_callback`` so usage recording can include it.
    """
    saw_terminal = False
    in_reasoning_block = False
    seen_reasoning_delta = False
    in_duplicate_thinking_block = False
    pending = ""
    last_message: int | str | None = None
    reasoning_sanitizer = ThinkDelimiterSanitizer()
    if calls is None:
        calls = _ResponseFunctionCalls()

    for event in event_iter:
        event_type = _obj_get(event, "type", "")

        # Separate nonempty message items, keeping their parts and deltas together.
        if event_type in (
            "response.output_text.delta",
            "response.refusal.delta",
        ) and _obj_get(event, "delta"):
            message = _obj_get(event, "output_index", _obj_get(event, "item_id", 0))
            if last_message is not None and message != last_message:
                yield "\n"
            last_message = message

        if event_type in ("error", "response.failed"):
            # HTTP 200 only establishes the stream, not successful generation.
            if event_type == "response.failed":
                error = _obj_get(_obj_get(event, "response", None), "error", None)
            else:
                error = _obj_get(event, "error", None) or event
            raise ResponsesStreamError.from_error(event_type, error)

        elif event_type in (
            "response.reasoning_text.delta",
            "response.reasoning.delta",
        ):
            delta = _obj_get(event, "delta", "")
            if delta:
                last_message = None
                if not in_reasoning_block:
                    if pending:
                        yield pending.replace("<thinking>", "<think>").replace(
                            "</thinking>", "</think>"
                        )
                        pending = ""
                    yield "<think>\n"
                    in_reasoning_block = True
                    seen_reasoning_delta = True
                if cleaned := reasoning_sanitizer.feed(delta):
                    yield cleaned

        elif event_type == "response.output_text.delta":
            if in_reasoning_block:
                if held := reasoning_sanitizer.flush():
                    yield held
                yield "\n</think>\n"
                in_reasoning_block = False
                reasoning_sanitizer = ThinkDelimiterSanitizer()

            delta = _obj_get(event, "delta", "")
            if delta:
                text = pending + delta
                pending = ""

                if seen_reasoning_delta:
                    text, pending, in_duplicate_thinking_block = (
                        _filter_duplicate_thinking_text(
                            text, in_thinking_block=in_duplicate_thinking_block
                        )
                    )
                else:
                    for tag in ("<thinking>", "</thinking>"):
                        pending = _longest_suffix_prefix(text, tag)
                        if pending:
                            text = text[: -len(pending)]
                            break
                    text = text.replace("<thinking>", "<think>").replace(
                        "</thinking>", "</think>"
                    )

                if text:
                    yield text

        elif event_type == "response.refusal.delta":
            # A refusal replaces the message text; render it like chat() does
            # instead of ending the turn with an empty reply.
            if in_reasoning_block:
                if held := reasoning_sanitizer.flush():
                    yield held
                yield "\n</think>\n"
                in_reasoning_block = False
                reasoning_sanitizer = ThinkDelimiterSanitizer()
            delta = _obj_get(event, "delta", "")
            if delta:
                # Flush text held back as a possible partial tag before the
                # refusal, or it would be emitted after the refusal at the end
                # of the stream and garble the ordering.
                if pending and not in_duplicate_thinking_block:
                    yield pending.replace("<thinking>", " thinking").replace(
                        "</thinking>", "</think>"
                    )
                pending = ""
                yield delta

        elif event_type in ("response.output_item.added", "response.output_item.done"):
            if in_reasoning_block:
                if held := reasoning_sanitizer.flush():
                    yield held
                yield "\n</think>\n"
                in_reasoning_block = False
                reasoning_sanitizer = ThinkDelimiterSanitizer()
            if pending and not in_duplicate_thinking_block:
                yield pending.replace("<thinking>", "<think>").replace(
                    "</thinking>", "</think>"
                )
            pending = ""

            item = _obj_get(event, "item", None)
            if item is not None and _obj_get(item, "type") == "function_call":
                last_message = None
                call = calls.get(event, item)
                # Added items carry a placeholder, not a completed snapshot.
                # Metadata can arrive after argument deltas.
                if event_type == "response.output_item.done":
                    call.snapshot(item)
                else:
                    call.snapshot(
                        {
                            "name": _obj_get(item, "name", ""),
                            "call_id": _obj_get(item, "call_id", ""),
                        }
                    )

        elif event_type == "response.function_call_arguments.delta":
            call = calls.get(event)
            delta = _obj_get(event, "delta", "")
            if delta:
                call.arguments += delta
                if (
                    call.complete_arguments is not None
                    and not call.complete_arguments.startswith(call.arguments)
                ):
                    call.invalid = True

        elif event_type == "response.function_call_arguments.done":
            calls.get(event).snapshot(event)

        elif event_type in ("response.created", "response.in_progress"):
            if model_callback is not None:
                served = served_model_from(_obj_get(event, "response", None))
                if served is not None:
                    model_callback(served)

        elif event_type in (
            "response.completed",
            "response.done",
            "response.incomplete",
        ):
            saw_terminal = True
            response_obj = _obj_get(event, "response", None)
            if terminal is not None:
                terminal["response"] = response_obj
            if event_type == "response.incomplete":
                details = _obj_get(response_obj, "incomplete_details", None)
                logger.warning(
                    "Responses API stream ended incomplete (reason=%s); "
                    "output may be truncated",
                    _obj_get(details, "reason", None) or "unknown",
                )
                if incomplete_callback is not None:
                    incomplete_callback()
            if model_callback is not None:
                served = served_model_from(response_obj)
                if served is not None:
                    model_callback(served)
            if usage_callback is not None:
                if response_obj is not None:
                    usage = _obj_get(response_obj, "usage", None)
                    if usage is not None:
                        usage_callback(usage)
            break

    # Reaching this point means real iterator exhaustion, not a consumer close.
    # Do not reconcile native arguments from an HTTP-200 truncated stream.
    if not saw_terminal:
        raise httpx.RemoteProtocolError(
            "Responses stream ended without terminal response.completed/response.done"
        )

    if in_reasoning_block:
        if held := reasoning_sanitizer.flush():
            yield held
        yield "\n</think>\n"
    if pending and not in_duplicate_thinking_block:
        yield pending.replace("<thinking>", "<think>").replace(
            "</thinking>", "</think>"
        )


def _extract_usage_token_counts(
    usage: Any, *, hides_reasoning: bool = False
) -> UsageTokenCounts:
    """Normalize Chat Completions and Responses API usage token fields.

    Handles both SDK objects (attribute access) and raw dicts (subscription SSE).

    ``output_tokens`` always includes reasoning tokens, as OpenAI reports them.
    ``hides_reasoning`` is for a provider that counts them in the total only,
    without naming them.
    """
    prompt_tokens = _obj_get(usage, "prompt_tokens", None)
    output_tokens = _obj_get(usage, "completion_tokens", None)
    details = _obj_get(usage, "prompt_tokens_details", None)
    if prompt_tokens is None:
        prompt_tokens = _obj_get(usage, "input_tokens", None)
        details = _obj_get(usage, "input_tokens_details", None)
    if output_tokens is None:
        output_tokens = _obj_get(usage, "output_tokens", None)
    cache_read_tokens = (
        _obj_get(details, "cached_tokens", None) if details is not None else None
    )
    cache_creation_tokens = _obj_get(usage, "cache_creation_input_tokens", None)
    # OpenAI and OpenRouter name it in the details, in both API shapes
    if cache_creation_tokens is None and details is not None:
        cache_creation_tokens = _obj_get(details, "cache_write_tokens", None)
    total_tokens = _obj_get(usage, "total_tokens", None)
    # Reasoning tokens: Chat Completions nests them under
    # completion_tokens_details, the Responses API under output_tokens_details.
    # OpenRouter (with usage accounting) mirrors the Chat Completions shape.
    output_details = _obj_get(usage, "completion_tokens_details", None)
    if output_details is None:
        output_details = _obj_get(usage, "output_tokens_details", None)
    reasoning_tokens = (
        _obj_get(output_details, "reasoning_tokens", None)
        if output_details is not None
        else None
    )
    if not isinstance(reasoning_tokens, int):
        reasoning_tokens = None

    # Some providers leave reasoning out of the output count, although they bill
    # it as output: xAI names it in the details, Gemini shows it only in the total.
    if isinstance(prompt_tokens, int) and isinstance(total_tokens, int):
        visible_tokens = output_tokens if isinstance(output_tokens, int) else 0
        uncounted = total_tokens - prompt_tokens - visible_tokens
        if uncounted > 0 and (
            reasoning_tokens == uncounted
            or (reasoning_tokens is None and hides_reasoning)
        ):
            reasoning_tokens = uncounted
            output_tokens = visible_tokens + uncounted

    if isinstance(prompt_tokens, int):
        cache_read = cache_read_tokens if isinstance(cache_read_tokens, int) else 0
        cache_create = (
            cache_creation_tokens if isinstance(cache_creation_tokens, int) else 0
        )
        input_tokens = prompt_tokens - cache_read - cache_create
    else:
        input_tokens = None

    return UsageTokenCounts(
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        cache_read_tokens=cache_read_tokens,
        cache_creation_tokens=cache_creation_tokens,
        total_tokens=total_tokens,
        reasoning_tokens=reasoning_tokens,
    )
