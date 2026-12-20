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
from ._policy_block import POLICY_BLOCK_MARKER, TOOL_DENIAL_PREFIX

if TYPE_CHECKING:
    from collections.abc import Generator

logger = logging.getLogger(__name__)

# The user asks to actually run or try the program, not just check its logic.
# A bare mention ("fix the bug in interactive mode", "add an --interactive flag",
# "make the plot interactive", "a dry run of the migration", "run through the test
# suite", `--dry-run`, "non-interactive") is not such a request, so the mode or UI
# word must follow a verb that uses the program.
_USE_VERB = r"\b(?:run|try|launch|start|play|test|drive|exercise|walk\s+through)\b"
_REHEARSAL_REQUEST = re.compile(
    "|".join(
        [
            r"\brehears\w*",
            (
                r"\b(?:run|walk)[- ]?through\s+(?:of\s+)?"
                r"(?:it|the\s+(?:program|app|tui|cli|game|tool|script)s?)\b"
            ),
            _USE_VERB + r"[^.\n]{0,40}\b(?:"
            r"(?<!-)(?<!non-)(?<!non)interactive(?:ly)?(?!\s+(?:flag|option|argument|param))"
            r"|TUI|n?curses|key ?(?:press|stroke)(?:es|s)?)\b",
        ]
    ),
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

# tmux subcommands that start a program or type into one. `tmux -V`,
# `list-sessions` and `kill-server` run nothing, so they do not count.
_TMUX_START = r"(?:new(?:-session)?|neww|new-window|split(?:-window)?|send(?:-keys)?|respawn-pane)\b"

# A shell command that gives a program a real terminal: tmux starting or driving a
# program (not `which tmux` or `tmux -V`), `script -qc`, or a pty/pexpect call.
# Installing a driver or saving a file that mentions one does not start anything.
_TERMINAL_DRIVER = re.compile(
    r"(?:^|[;&|(]|&&|\|\|)\s*(?:(?:\w+=\S*|sudo|nohup|exec|env|command)\s+)*"
    # Disjoint alternatives (`-L name` vs. any other flag): no backtracking blowup.
    r"tmux\s+(?:-[LSf]\s+\S+\s+|-(?![LSf]\s)\S+\s+)*"
    + _TMUX_START
    + r"|(?:^|[;&|(])\s*script\s+-\w*[qc]"
    r"|\bpty\.(?:spawn|fork)\b|\bopenpty\b|\bpexpect\.(?:spawn|run)\b",
    re.MULTILINE,
)

_MAX_NOTICES = 5

NOTICE = (
    "Check before you report: compare what the user asked you to run with what you "
    "actually started. A script that imports a program's functions is not a run of "
    "that program. If the program itself was not started, start it now (interactive "
    "programs: `tmux`, or Python's `pty`), or say in the final reply that it was not "
    "run. Also mention anything you had to work around."
)


# (tool name, call text, native call id or None)
_Call = tuple[str, str, str | None]


def _tool_calls(msg: Message) -> list[_Call]:
    """One entry per tool call in an assistant message."""
    from ..context.compress import remove_reasoning
    from ..tools.base import ToolUse
    from ..tools.tmux import get_tmux_operations

    def text(use: ToolUse) -> str:
        operations = get_tmux_operations(use)
        if operations is not None:
            # A batch runs every operation; keep each verb, split as execution does.
            return "\n".join(verb for verb, _ in operations)
        return "\n".join([use.content or "", *map(str, (use.kwargs or {}).values())])

    # "Let me use tmux" inside private reasoning is not a tool call.
    content = remove_reasoning(msg.content, drop_unclosed=True)
    return [
        (use.tool, text(use), use.call_id) for use in ToolUse.iter_from_content(content)
    ]


def _runs_script(calls: list[_Call]) -> bool:
    return any(tool == "shell" and _SCRIPT_RUN.search(text) for tool, text, _ in calls)


def _drives_terminal(call: _Call) -> bool:
    """A tmux call, or shell/Python code that starts a program on a terminal.

    ``save`` and ``read`` text never counts: it starts nothing.
    """
    tool, text, _ = call
    if tool == "tmux":
        # gptme's tmux tool: only new-session and send-keys run anything.
        return any(verb in ("new-session", "send-keys") for verb in text.split("\n"))
    return tool in ("shell", "ipython") and bool(_TERMINAL_DRIVER.search(text))


def _results_of(call: _Call, results: list[Message]) -> list[Message]:
    """The results of one call: matched by call id, else all the step's results."""
    call_id = call[2]
    if call_id is None:
        return results
    return [m for m in results if m.call_id == call_id]


def _started(results: list[Message]) -> bool:
    """False when a tool result says the call was denied or failed."""
    return not any(
        (m.metadata or {}).get("tool_status") == "denied"
        or m.content.startswith((TOOL_DENIAL_PREFIX, POLICY_BLOCK_MARKER))
        # shell exit status, an ipython cell that raised, a kernel that died
        or re.search(
            r"^(?:Return code: [1-9]|Exception during execution on line \d+:"
            r"|Process exited with code [1-9])",
            m.content,
            re.MULTILINE,
        )
        for m in results
    )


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
    # Each assistant step with the results that follow it.
    steps: list[tuple[list[_Call], list[Message]]] = []
    for m in turn:
        if m.role == "assistant":
            steps.append((_tool_calls(m), []))
        elif steps:
            steps[-1][1].append(m)
    if not steps or not _runs_script(steps[-1][0]):
        return False
    # Each script run so far got one notice, unless a terminal was already used.
    return sum(_runs_script(calls) for calls, _ in steps) <= _MAX_NOTICES and not any(
        _drives_terminal(call) and _started(_results_of(call, results))
        for calls, results in steps
        for call in calls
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
