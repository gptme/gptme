"""Voice transcript turns, including the voice agent's own tool calls.

A live voice call posts its speech turns and, as ``system`` turns, the realtime
model's tool calls. The server builds a tool call's text from validated fields;
free-form argument previews stay in metadata, not model-visible system content.
"""

from __future__ import annotations

import functools
import math
import re
from typing import TYPE_CHECKING, Literal

from ..message import Message

if TYPE_CHECKING:
    from collections.abc import Iterable

    from ..logmanager import LogManager

_TOOL_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]{0,63}")
_TOOL_STATUS = re.compile(r"[a-z_]{1,32}")
TOOL_ARGS_CHARS = 200


def voice_tool_call(tool_call: object) -> tuple[str, dict] | None:
    """Build status text and kept fields, including a metadata-only args preview."""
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
            tool_call = voice.get("tool_call") if msg.role == "system" else None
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


def collect_voice_turns(
    messages: Iterable[Message],
    turns: Iterable[dict],
    call_sid: str,
    call_metadata: dict,
) -> tuple[list[Message], dict[str, str], dict[str, dict]]:
    """Messages to append, plus text and tool call for each turn to revise."""
    seen_turns = seen_voice_turns(messages, call_sid)
    # The log's state before this batch: a retry can hold several states of one
    # turn (e.g. [running, ok]) whose net effect is the stored state.
    stored_turns = dict(seen_turns)
    added: list[Message] = []
    # A provider can revise a turn after it was posted (e.g. a longer final
    # transcript for the same utterance): update it in place.
    revised: dict[str, str] = {}  # turn_id -> revised text
    revised_tool_calls: dict[str, dict] = {}
    appended: dict[str, int] = {}  # turn_id -> index in added
    for turn in turns:
        parsed = parse_voice_turn(turn)
        if parsed is None:  # empty, unknown role or raw system text
            continue
        role, text, tool_call = parsed
        turn_id = turn.get("turn_id")
        if turn_id and turn_id in seen_turns:
            # A revision keeps the role: a re-posted id may not turn a
            # server-built tool call into free text, or the reverse.
            seen_role, seen_text, seen_tool_call = seen_turns[turn_id]
            if role != seen_role or (text, tool_call) == (seen_text, seen_tool_call):
                continue
            seen_turns[turn_id] = (role, text, tool_call)
            if turn_id in appended:
                index = appended[turn_id]
                added[index] = revise_voice_message(added[index], text, tool_call)
            else:
                revised[turn_id] = text
                if tool_call is not None:
                    revised_tool_calls[turn_id] = tool_call
            continue

        metadata = dict(call_metadata)
        metadata.pop("tool_call", None)
        if tool_call is not None:
            metadata["tool_call"] = tool_call
        if turn_id:
            metadata["turn_id"] = turn_id
            seen_turns[turn_id] = (role, text, tool_call)
            appended[turn_id] = len(added)
        added.append(
            Message(role=role, content=text, metadata={"voice_call": metadata})
        )
    # Drop revisions that end where the log already is, so a retried batch is
    # acked instead of broadcasting an edit that changes nothing.
    for turn_id in list(revised):
        if stored_turns.get(turn_id) == seen_turns[turn_id]:
            del revised[turn_id]
            revised_tool_calls.pop(turn_id, None)
    return added, revised, revised_tool_calls


def revise_voice_turns(
    manager: LogManager,
    revised: dict[str, str],
    revised_tool_calls: dict[str, dict],
    call_sid: str,
) -> None:
    """Apply posted turn revisions to the messages already in the log."""
    for turn_id, text in revised.items():
        tool_call = revised_tool_calls.get(turn_id)
        manager.revise(
            functools.partial(is_voice_turn, call_sid=call_sid, turn_id=turn_id),
            text,
            metadata=(
                functools.partial(with_tool_call, tool_call=tool_call)
                if tool_call is not None
                else None
            ),
        )


def is_voice_turn(msg: Message, call_sid: str, turn_id: str) -> bool:
    """Whether *msg* stores the given turn of this call."""
    voice_call = (msg.metadata or {}).get("voice_call") or {}
    return (
        voice_call.get("call_sid") == call_sid and voice_call.get("turn_id") == turn_id
    )


def first_revised_index(
    messages: Iterable[Message], revised: dict[str, str], call_sid: str
) -> int:
    """Index of the first message a revision touched, or 0."""
    return next(
        (
            i
            for i, msg in enumerate(messages)
            if any(is_voice_turn(msg, call_sid, turn_id) for turn_id in revised)
        ),
        0,
    )
