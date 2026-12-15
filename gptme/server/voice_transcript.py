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


def with_tool_call(msg: Message, tool_call: dict) -> dict:
    """*msg*'s metadata with its voice tool call replaced (for revisions)."""
    metadata: dict = dict(msg.metadata or {})
    voice_call = metadata.get("voice_call")
    metadata["voice_call"] = {
        **(voice_call if isinstance(voice_call, dict) else {}),
        "tool_call": tool_call,
    }
    return metadata
