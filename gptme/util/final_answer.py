"""Ask for an answer when a run would end without a word to the user.

Some models finish a headless run with a bare ``complete`` call: they computed
the total the user asked for, and the user never sees it. The first such
``complete`` in an episode is answered with one instruction to say the result.
"""

from __future__ import annotations

import re
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ..message import Message

_INSTRUCTION = (
    "<system>The session is not ending yet: you have written nothing to the user "
    "since your last tool call, so they see no answer. Do not call a tool now. "
    "Write the result as plain text: answer what they asked, or say in a sentence "
    "or two what you did, which files hold it and what did not work.</system>"
)


def _prose(content: str) -> str:
    """The text of a reply without reasoning and tool calls.

    A code block that is no tool call stays: a table or a command can be the answer.
    """
    from ..context.compress import remove_reasoning
    from ..tools.base import ToolUse, find_json_end, toolcall_re

    def drop_call(match: re.Match[str]) -> str:
        block = match.group(0)
        return "" if any(ToolUse.iter_from_content(block)) else block

    text = remove_reasoning(content, drop_unclosed=True)
    while match := toolcall_re.search(text):
        end = find_json_end(text, match.start(3))
        text = text[: match.start()] + (text[end:] if end is not None else "")
    text = re.sub(r"(?s)<(tool-use|function_calls)>.*?(</\1>|\Z)", "", text)
    text = re.sub(r"(?ms)^ {0,3}(`{3,}).*?(^ {0,3}\1`*\s*$|\Z)", drop_call, text)
    return text.strip()


def _has_answer(episode: list[Message]) -> bool:
    """Whether the user was told something after the last working tool call.

    Text beside an earlier call ("Let me look at the files") announces work; it
    is not the result. Without any working tool call there is nothing to report.
    """
    from ..tools.base import ToolUse

    for m in reversed(episode):
        if m.role != "assistant":
            continue
        calls = list(ToolUse.iter_from_content(m.content))
        completes = [c for c in calls if c.tool == "complete"]
        if any((c.kwargs or {}).get("result") for c in completes):
            return True
        works = len(calls) > len(completes)
        if (completes or not works) and _prose(m.content):
            return True
        if works:
            return False
    return True


def _is_marker(m: Message) -> bool:
    return m.role == "system" and bool((m.metadata or {}).get("answer_pushback"))


def count_answer_pushbacks(episode: list[Message]) -> int:
    """How many ``complete`` calls in this episode were asked for an answer."""
    return sum(1 for m in episode if _is_marker(m))


def missing_answer_pushback(episode: list[Message]) -> Message | None:
    """The instruction for a ``complete`` without an answer, once per episode.

    A retry of the call that was just pushed back returns its existing marker.
    """
    from ..message import Message
    from .persist import _in_subagent

    for m in reversed(episode):
        if m.role == "assistant":
            break
        if _is_marker(m):
            return m
    if count_answer_pushbacks(episode) or _in_subagent() or _has_answer(episode):
        return None
    return Message(
        "system",
        _INSTRUCTION,
        quiet=False,
        hide=True,
        metadata={"answer_pushback": True},
    )
