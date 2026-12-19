"""Voice transcript turns, including the voice agent's own tool calls.

A live voice call posts its speech turns and, as ``system`` turns, the realtime
model's tool calls. The server builds a tool call's text from validated fields,
so a voice turn never carries free-form system content.
"""

from __future__ import annotations

import math
import re
from typing import TYPE_CHECKING, Literal

if TYPE_CHECKING:
    from collections.abc import Iterable

    from ..message import Message

_TOOL_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]{0,63}")
_TOOL_STATUS = re.compile(r"[a-z_]{1,32}")
TOOL_ARGS_CHARS = 200


def voice_tool_call(tool_call: object) -> tuple[str, dict] | None:
    """Text and kept fields for a tool call: name, status, duration, args preview."""
    if not isinstance(tool_call, dict):
        return None
    name = tool_call.get("name")
    if not isinstance(name, str) or not _TOOL_NAME.fullmatch(name):
        return None
    status = tool_call.get("status")
    if not isinstance(status, str) or not _TOOL_STATUS.fullmatch(status):
        status = "unknown"
    kept: dict = {"name": name, "status": status}
    text = f"Voice tool call: {name} → {status}"
    duration = tool_call.get("duration_s")
    if isinstance(duration, int | float) and not isinstance(duration, bool):
        try:
            seconds = float(duration)  # a huge JSON int overflows here
        except OverflowError:
            seconds = math.inf
        if math.isfinite(seconds) and 0 <= seconds <= 86400:
            kept["duration_s"] = seconds
            text += f" ({seconds:.1f}s)"
    arguments = tool_call.get("arguments")
    if isinstance(arguments, str) and arguments.strip():
        preview = " ".join(arguments.split())
        if len(preview) > TOOL_ARGS_CHARS:
            preview = preview[: TOOL_ARGS_CHARS - 1] + "…"
        kept["arguments"] = preview
        text += f"\nArguments: {preview}"
    at = tool_call.get("at")
    if isinstance(at, str) and len(at) <= 64:
        kept["at"] = at
    return text, kept


def parse_voice_turn(
    turn: dict,
) -> tuple[Literal["system", "user", "assistant"], str, dict | None] | None:
    """``(role, text, tool_call)`` for a turn to store, or None to skip it.

    Speech turns are user/assistant text. A system turn is stored only as a
    structured tool call with a turn_id; raw system text is never accepted.
    """
    role = turn.get("role")
    if role == "system" and turn.get("turn_id"):
        built = voice_tool_call(turn.get("tool_call"))
        return None if built is None else ("system", built[0], built[1])
    text = (turn.get("text") or "").strip()
    if not text or role not in ("user", "assistant"):
        return None
    return ("user" if role == "user" else "assistant"), text, None


def seen_voice_turns(
    messages: Iterable[Message], call_sid: str
) -> dict[str, tuple[str, str, dict | None]]:
    """Stored role, text and structured tool call for each turn in this call."""
    seen: dict[str, tuple[str, str, dict | None]] = {}
    for msg in messages:
        voice = (msg.metadata or {}).get("voice_call") or {}
        turn_id = voice.get("turn_id")
        if voice.get("call_sid") == call_sid and isinstance(turn_id, str) and turn_id:
            tool_call = voice.get("tool_call")
            seen[turn_id] = (
                msg.role,
                msg.content,
                tool_call if isinstance(tool_call, dict) else None,
            )
    return seen


def voice_call_recorded(messages: Iterable[Message], call_sid: str) -> bool:
    """Whether a post-call transcript has already been promoted."""
    return any(
        ((msg.metadata or {}).get("voice_call") or {}).get("call_sid") == call_sid
        for msg in messages
    )


def revise_voice_message(msg: Message, text: str, tool_call: dict | None) -> Message:
    """Replace a pending batch message, preserving its call and turn identifiers."""
    return msg.replace(
        content=text,
        metadata=with_tool_call(msg, tool_call)
        if tool_call is not None
        else msg.metadata,
    )


def with_tool_call(msg: Message, tool_call: dict) -> dict:
    """*msg*'s metadata with its voice tool call replaced (for revisions)."""
    metadata: dict = dict(msg.metadata or {})
    voice_call = metadata.get("voice_call")
    metadata["voice_call"] = {
        **(voice_call if isinstance(voice_call, dict) else {}),
        "tool_call": tool_call,
    }
    return metadata
