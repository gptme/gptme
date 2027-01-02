"""Persistence budget: a harness policy that resists early ``complete``.

``--persist 2h`` (or ``GPTME_PERSIST=2h``) gives a non-interactive session a
time budget. While budget remains, a ``complete`` call is answered with a
pushback that reports the remaining time and asks the model to re-check its
work, instead of ending the session. This is a harness policy, not an effort
level: it works the same for every provider.

Persistence stops pushing back when any of these holds:

- the budget is spent,
- the model insists: it called ``complete`` again without doing any other
  tool call since the previous ``complete`` (nothing left to do),
- the pushback cap is reached (``GPTME_PERSIST_MAX_PUSHBACKS``, default 5),
  so a run that keeps doing trivial tool calls cannot burn the whole budget.

The budget runs from the start of the current episode (the last human
message), so it survives resume and a new user message renews it.

Each pushback is persisted as a system message in the conversation log (with
``persist_pushback`` metadata), not only yielded into the current generation.
The instruction stays in context after later tool calls and on resume.
Persistence counts these messages, not the ``complete`` acknowledgements:
completion verification counts the acknowledgements as retries, and a pushed
back ``complete`` never reached verification. The caller must read the
pushbacks and the anchor from the full history, because a compacted view
drops both.
"""

from __future__ import annotations

import os
import re
from datetime import datetime, timedelta
from typing import TYPE_CHECKING

from . import clock

if TYPE_CHECKING:
    from ..message import Message

PERSIST_ENV = "GPTME_PERSIST"
MAX_PUSHBACKS_ENV = "GPTME_PERSIST_MAX_PUSHBACKS"
DEFAULT_MAX_PUSHBACKS = 5
# Tools that never count as "other work" when judging whether the model made
# progress between two ``complete`` calls.
_NON_WORK_TOOLS = frozenset({"complete"})

_DURATION_RE = re.compile(r"(\d+(?:\.\d+)?)\s*([dhms])", re.IGNORECASE)
_UNIT_SECONDS = {"d": 86400, "h": 3600, "m": 60, "s": 1}


def parse_duration(value: str) -> timedelta:
    """Parse ``2h``, ``90m``, ``1h30m`` or ``45s``. A unit is required.

    Raises:
        ValueError: if the value is empty, has no unit, or is not positive.
    """
    text = value.strip()
    parts = _DURATION_RE.findall(text)
    if not parts or _DURATION_RE.sub("", text).strip():
        raise ValueError(
            f"invalid duration {value!r}: use units such as 90m, 2h or 1h30m"
        )
    seconds = sum(float(n) * _UNIT_SECONDS[u.lower()] for n, u in parts)
    if seconds <= 0:
        raise ValueError(f"duration must be positive: {value!r}")
    try:
        return timedelta(seconds=seconds)
    except OverflowError as e:
        raise ValueError(f"duration is too large: {value!r}") from e


def configured_budget() -> timedelta | None:
    """The persistence budget from ``GPTME_PERSIST``, or None when unset/invalid."""
    raw = os.environ.get(PERSIST_ENV)
    if not raw or not raw.strip():
        return None
    try:
        return parse_duration(raw)
    except ValueError:
        return None


def _max_pushbacks() -> int:
    try:
        return max(0, int(os.environ.get(MAX_PUSHBACKS_ENV, DEFAULT_MAX_PUSHBACKS)))
    except ValueError:
        return DEFAULT_MAX_PUSHBACKS


# The instruction's fixed wording, shared by the writer and the text matcher.
_INSTRUCTION_OPEN = "<system>Persistence budget:"
_INSTRUCTION_BODY = "re-read the original request"


def pushback_marker() -> Message:
    """A compact stand-in with ``persist_pushback`` metadata, for tests.

    Production persists the instruction from ``early_complete_pushback`` itself.
    Counting and the insist/cap rules key off the metadata, so this stub is
    enough when a test only needs "this complete was already pushed back".
    It stays provider-visible and carries the instruction prefix so it survives
    ``prepare_messages`` like the real instruction: a ``ui_only`` stub would be
    dropped, and merging with the complete ack keeps only the first message's
    metadata, so the text is what the yield guard can still see.
    """
    from ..message import Message

    return Message(
        "system",
        f"{_INSTRUCTION_OPEN} pushback recorded; {_INSTRUCTION_BODY}.</system>",
        metadata={"persist_pushback": True},
    )


def _is_pushback_marker(m: Message) -> bool:
    return m.role == "system" and bool((m.metadata or {}).get("persist_pushback"))


def _in_subagent() -> bool:
    """Whether this process or thread is a subagent, which never persists.

    ``GPTME_PERSIST`` is inherited through ``os.environ`` by thread-mode and
    subprocess children; a delegated quick task must be able to finish.
    """
    from ..tools.subagent.execution import get_thread_agent_id

    return get_thread_agent_id() is not None or bool(
        os.environ.get("GPTME_SUBAGENT_AGENT_ID")
    )


def count_pushbacks(episode: list[Message]) -> int:
    """How many ``complete`` calls in this episode were pushed back."""
    return sum(1 for m in episode if _is_pushback_marker(m))


def _did_other_work(messages: list[Message]) -> bool:
    """Whether the assistant ran any tool other than ``complete``."""
    # Imported here: tools.base imports hooks, which import this package.
    from ..tools.base import ToolUse

    return any(
        tu.tool not in _NON_WORK_TOOLS
        for m in messages
        if m.role == "assistant"
        for tu in ToolUse.iter_from_content(m.content)
    )


def _has_instruction_text(m: Message) -> bool:
    """Whether a prepared message carries the pushback instruction text.

    Tool results are also system messages, and Markdown tool results carry no
    ``call_id``. One that merely prints ``Persistence budget:`` is not a
    pushback, so match the instruction's own wrapper and wording, which plain
    tool output does not contain.
    """
    content = m.content or ""
    return (
        m.role == "system"
        and m.call_id is None
        and _INSTRUCTION_OPEN in content
        and _INSTRUCTION_BODY in content
    )


def already_pushed_back(episode: list[Message], *, prepared: bool = False) -> bool:
    """Whether the latest ``complete`` call already has its pushback.

    The hook runs again for the same call when a request is retried (for example
    after a context-window overflow compacts the log and generation restarts),
    so the marker sits after the last assistant message.

    ``prepared`` marks a snapshot built by ``prepare_messages``, which can merge
    the instruction system message with the complete ack and drop the metadata;
    only there is the instruction text a match. The saved history must use the
    metadata only: a tool result that happens to print the budget text is not a
    pushback, and treating it as one makes ``early_complete_pushback`` drop a
    marker that does not exist.
    """
    last_assistant = max(
        (i for i, m in enumerate(episode) if m.role == "assistant"), default=-1
    )
    return any(
        _is_pushback_marker(m) or (prepared and _has_instruction_text(m))
        for m in episode[last_assistant + 1 :]
        if m.role == "system"
    )


def early_complete_pushback(
    episode: list[Message],
    anchor: datetime,
    now: datetime | None = None,
) -> Message | None:
    """Return a pushback message if this ``complete`` should not end the session.

    Args:
        episode: messages of the current episode from the full history,
            including the current ``complete`` call and its result message.
        anchor: when the episode started (the budget clock's zero).
        now: injectable clock for tests.
    """
    budget = configured_budget()
    if budget is None or _in_subagent():
        return None
    now = now or clock.now()
    remaining = budget - (now - clock.to_local(anchor))
    if remaining <= timedelta(0):
        return None

    marker_idx = [i for i, m in enumerate(episode) if _is_pushback_marker(m)]
    if already_pushed_back(episode):
        # A retry of the call that was just pushed back: answer it the same way.
        # Its own marker is not an earlier attempt, so it cannot trigger the
        # insist rule or the cap. The marker can be absent when compaction
        # dropped it from the history.
        if marker_idx:
            marker_idx.pop()
    if len(marker_idx) >= _max_pushbacks():
        return None
    if marker_idx and not _did_other_work(episode[marker_idx[-1] + 1 :]):
        return None  # The model insisted: nothing left to do.

    from ..message import Message

    return Message(
        "system",
        f"{_INSTRUCTION_OPEN} "
        f"{clock.format_duration(remaining)} of {clock.format_duration(budget)} "
        "remains, so the session is not ending yet. "
        f"Before calling complete again, {_INSTRUCTION_BODY} and check "
        "each requirement against the actual state (run the tests, read the "
        "diff, look for untested edge cases). Use the remaining time to "
        "improve the result. If you have verified that nothing is left, say "
        "what you checked and call complete again.</system>",
        quiet=False,
        hide=True,
        metadata={"persist_pushback": True},
    )
