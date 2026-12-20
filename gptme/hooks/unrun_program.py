"""Ask the model to check that it really started the program it reports on.

Asked to rehearse an interactive program, models often call its functions from a
script and report the rehearsal as done (gptme/gptme#6491). Prompt guidance alone
did not stop this. When the user asked for a rehearsal or an interactive run, this
hook adds a notice after each script or test run until a tool call in the turn uses
a terminal driver. The notice reaches a single generation, so one given while the
model is still fixing a test is gone by the time it writes the report; hence the
repeat, up to ``_MAX_NOTICES`` per request.

It runs at GENERATION_PRE because that also covers ACP, and keeps no state: the
count is read from the turn itself, so concurrent server conversations cannot
affect each other and a retried generation gets the same notice.
"""

from __future__ import annotations

import logging
import re
from typing import TYPE_CHECKING, Any

from ..message import Message
from . import HookType, StopPropagation, register_hook

if TYPE_CHECKING:
    from collections.abc import Generator

logger = logging.getLogger(__name__)

# The user wants to see the program itself used, not just its logic checked.
# `--dry-run` flags and "non-interactive" are not such requests.
_REHEARSAL_REQUEST = re.compile(
    r"\brehears\w*"
    r"|\b(?:run|walk)[- ]?through\b"
    r"|(?<!-)\bdry[- ]run\b"
    r"|(?<!non-)(?<!non)\binteractive(?:ly)?\b"
    r"|\b(?:TUI|n?curses)\b"
    r"|\bkey ?(?:press|stroke)(?:es|s)?\b",
    re.IGNORECASE,
)

# A shell command that runs a script or a test suite.
_SCRIPT_RUN = re.compile(
    r"\bpy\.?test\b"
    r"|\bpython[\d.]*\s+(?:-\S+\s+)*(?:\S+\.py\b|-c\b|-\s*<<|<<)"
    r"|\b(?:node|ruby|bash|sh)\s+(?:-\S+\s+)*\S+\.(?:[cm]?js|rb|sh)\b"
    r"|\b(?:npm|pnpm|yarn|cargo|go|make)\s+(?:run|test)\b",
    re.IGNORECASE,
)

# Ways to give a program a real terminal.
_TERMINAL_DRIVER = re.compile(r"\b(?:tmux|pty|pexpect)\b|\bscript\s+-\w*[qc]")

_MAX_NOTICES = 5

NOTICE = (
    "Check before you report: compare what the user asked you to run with what you "
    "actually started. A script that imports a program's functions is not a run of "
    "that program. If the program itself was not started, start it now (interactive "
    "programs: `tmux`, or Python's `pty`), or say in the final reply that it was not "
    "run. Also mention anything you had to work around."
)


def _tool_calls(msg: Message) -> list[tuple[str, str]]:
    """(tool name, call text) for each tool call in an assistant message."""
    from ..context.compress import remove_reasoning
    from ..tools.base import ToolUse

    # "Let me use tmux" inside private reasoning is not a tool call.
    content = remove_reasoning(msg.content, drop_unclosed=True)
    return [
        (
            use.tool,
            "\n".join([use.content or "", *map(str, (use.kwargs or {}).values())]),
        )
        for use in ToolUse.iter_from_content(content)
    ]


def _runs_script(calls: list[tuple[str, str]]) -> bool:
    return any(tool == "shell" and _SCRIPT_RUN.search(text) for tool, text in calls)


def _uses_terminal(calls: list[tuple[str, str]]) -> bool:
    return any(tool == "tmux" or _TERMINAL_DRIVER.search(text) for tool, text in calls)


def needs_run_check(messages: list[Message]) -> bool:
    """Whether the next generation should get the notice."""
    request = None
    for idx in range(len(messages) - 1, -1, -1):
        meta = messages[idx].metadata or {}
        if messages[idx].role == "user" and not (
            meta.get("harness_nudge") or meta.get("context_only")
        ):
            request = idx
            break
    if request is None or not _REHEARSAL_REQUEST.search(messages[request].content):
        return False

    turn = messages[request + 1 :]
    # Only right after a tool step: its results follow the assistant message.
    if not turn or turn[-1].role != "system":
        return False
    steps = [m for m in turn if m.role == "assistant"]
    if not steps or not _runs_script(_tool_calls(steps[-1])):
        return False
    calls = [_tool_calls(m) for m in steps]
    # Each script run so far got one notice, unless a terminal was already used.
    return sum(map(_runs_script, calls)) <= _MAX_NOTICES and not any(
        map(_uses_terminal, calls)
    )


def unrun_program_hook(
    messages: list[Message], **kwargs: Any
) -> Generator[Message | StopPropagation, None, None]:
    """Inject the notice before the generation that follows a script run."""
    if needs_run_check(messages):
        logger.debug("Asking the model to check what it actually started")
        yield Message("system", NOTICE, hide=True)


def register() -> None:
    register_hook("unrun_program", HookType.GENERATION_PRE, unrun_program_hook)
