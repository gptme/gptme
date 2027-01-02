"""Before a headless run ends, show the agent what it actually ran.

Agents asked to rehearse or start a program often run a script that imports the
program's functions, then report the rehearsal as done (gptme/gptme#6491). The
request is not parsed to guess whether a program was meant to be started. The
first ``complete`` of a request that ran commands is answered with the list of
those commands and the question whether they cover what the user asked.

The notice is saved in the conversation log with ``ran_vs_asked`` metadata, so
it is given once per request and survives compaction and resume.
"""

from __future__ import annotations

import os
from contextvars import ContextVar
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ..message import Message

_NOTICE_OPEN = "<system>Before you finish, compare what ran with what was asked."
_RUN_TOOLS = frozenset({"shell", "ipython", "tmux"})
_LISTED_FIRST, _LISTED_LAST = 5, 10
_MAX_COMMAND_CHARS = 160

# Steps the running chat loop has counted towards GPTME_MAX_STEPS. A resumed
# request starts again at 0, so its saved replies don't tell. None: no such loop.
steps_taken: ContextVar[int | None] = ContextVar("steps_taken", default=None)


def _shorten(line: str) -> str:
    """Keep both ends of a long command: the program is started at the end."""
    if len(line) <= _MAX_COMMAND_CHARS:
        return line
    half = _MAX_COMMAND_CHARS // 2
    return f"{line[:half]} … {line[-half:]}"


def _commands(episode: list[Message]) -> list[str]:
    # Imported here: tools.base imports hooks, which import this package.
    from ..tools.base import ToolUse

    commands = []
    for i, m in enumerate(episode):
        if m.role != "assistant":
            continue
        # Indices (and sometimes call IDs) are reused in later assistant messages.
        denied_ids = set()
        denied_indices = set()
        result_indices = set()
        for result in episode[i + 1 :]:
            if result.role in {"assistant", "user"}:
                break
            metadata = result.metadata or {}
            if (own_index := metadata.get("tool_call")) is not None:
                result_indices.add(own_index)
            if metadata.get("tool_status") == "denied":
                if result.call_id is not None:
                    denied_ids.add(result.call_id)
                else:
                    denied_indices.add(metadata.get("tool_call"))
        # A resumed conversation may now use a different parser.
        tool_format = (m.metadata or {}).get("tool_format")
        for index, tu in enumerate(
            ToolUse.iter_from_content(m.content, tool_format_override=tool_format)
        ):
            if tu.call_id in denied_ids or index in denied_indices:
                continue
            if tu.tool not in _RUN_TOOLS:
                continue
            # A markdown or XML call that never started gets no result at all: the
            # tool was unavailable, or Ctrl-C ended an earlier call. Older logs
            # don't record which call a result belongs to.
            if (
                tu.call_id is None
                and index not in result_indices
                and (result_indices or not tu.is_runnable)
            ):
                continue
            # Native tool calls carry the command in kwargs, not in content.
            kwargs = tu.kwargs or {}
            text = tu.content or kwargs.get("command") or kwargs.get("code") or ""
            if line := " ".join(text.split()):
                commands.append(f"- {tu.tool}: {_shorten(line)}")
    return commands


def _is_notice(m: Message) -> bool:
    return m.role == "system" and bool((m.metadata or {}).get("ran_vs_asked"))


def count_notices(episode: list[Message]) -> int:
    """How many ``complete`` calls in this episode were answered with the notice."""
    return sum(1 for m in episode if _is_notice(m))


def _after_last_assistant(messages: list[Message]) -> list[Message]:
    last = max((i for i, m in enumerate(messages) if m.role == "assistant"), default=-1)
    return messages[last + 1 :]


def notice_for_last_complete(episode: list[Message]) -> Message | None:
    """The saved notice that already answers the latest ``complete``.

    The hook runs again for the same call when a request is retried.
    """
    return next((m for m in _after_last_assistant(episode) if _is_notice(m)), None)


def shows_notice(messages: list[Message]) -> bool:
    """Whether a snapshot from ``prepare_messages`` still shows that notice.

    Preparing can merge system messages and drop the metadata, so the text
    counts too. A tool result with a ``call_id`` never does, nor do the words in
    a code block, where a tool printed them.
    """
    from .unrun_results import has_own_line

    return any(
        _is_notice(m)
        or (
            m.role == "system"
            and m.call_id is None
            and has_own_line(m.content or "", _NOTICE_OPEN)
        )
        for m in _after_last_assistant(messages)
    )


def _reaches_step_limit(episode: list[Message]) -> bool:
    """Whether one more reply would end a finished run on ``GPTME_MAX_STEPS``."""
    try:
        limit = int(os.environ["GPTME_MAX_STEPS"])
    except (KeyError, ValueError):
        return False
    taken = steps_taken.get()
    if taken is None:
        taken = sum(m.role == "assistant" for m in episode)
    return taken + 1 >= limit


def ran_vs_asked_notice(episode: list[Message]) -> Message | None:
    """The notice for this request, or None if it was given or nothing ran."""
    if count_notices(episode) or _reaches_step_limit(episode):
        return None
    # A subagent's `complete` is read by its parent, not by a user.
    from .persist import _in_subagent

    if _in_subagent():
        return None
    commands = _commands(episode)
    if not commands:
        return None
    if (hidden := len(commands) - _LISTED_FIRST - _LISTED_LAST) > 0:
        commands[_LISTED_FIRST:-_LISTED_LAST] = [f"- ... {hidden} more, not shown"]

    from ..message import Message

    return Message(
        "system",
        f"{_NOTICE_OPEN} These are the shell, ipython and tmux commands of this "
        "request, including any that failed. Other tools are not listed:\n"
        + "\n".join(commands)
        + "\n\nCheck them against what the user asked you to run or do. A script "
        "that imports a program's functions, or a test of it, is not a run of "
        "that program. If something the user asked to be started or done has "
        "not happened, do it now (interactive programs: `tmux`, or Python's "
        "`pty`), or say plainly in your reply that it was not done. Do not "
        "repeat what you already did. Then give the user your full final answer "
        "again, because only the last reply may be read, and call complete.</system>",
        hide=True,
        metadata={"ran_vs_asked": True},
    )
