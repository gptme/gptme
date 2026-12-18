"""Remind the model that a tool step failed before it writes a summary.

A rejected patch or a command that exited non-zero is already in the log, but
models still claim the change landed and quote files that were never written
(gptme/gptme#6490). This hook inspects the last tool step at GENERATION_PRE —
the messages actually sent, including ACP's in-memory step log — and injects a
short notice so the next reply cannot honestly ignore the failure.

A return code of 1 with no error-like text is left alone: grep's "no match" and
``test -f`` use that status without being a failed edit.
"""

from __future__ import annotations

import logging
import re
from typing import TYPE_CHECKING, Any

from ..hooks import HookType, StopPropagation, register_hook
from ..message import Message

if TYPE_CHECKING:
    from collections.abc import Generator

logger = logging.getLogger(__name__)

_SENTINEL = "The last action failed and did not take effect"
_MAX_FAILURES = 5
_MAX_LINE = 160

_RETURN_CODE_RE = re.compile(r"^Return code: (-?\d+)\s*$", re.MULTILINE)

# First-line / body hints that a non-zero exit is a real failure, not grep.
_ERROR_HINT_RE = re.compile(
    r"(?ims)"
    r"unknown option"
    r"|unrecognized (?:option|arguments?)"
    r"|command not found"
    r"|no such file"
    r"|invalid patch"
    r"|traceback \(most recent call"
    r"|error during execution"
    r"|error executing tool"
    r"|^(?:error|fatal|usage):"
    r"|modulenotfounderror"
    r"|syntaxerror"
    r"|=+\s+failures\s+=+"
    r"|^\s*failed\s+"
)

_STDERR_RE = re.compile(r"```stderr\n(.*?)```", re.DOTALL)
_STDOUT_RE = re.compile(r"```stdout\n(.*?)```", re.DOTALL)

_SKIP_CAUSE_PREFIXES = (
    "ran command",
    "ran allowlisted command",
    "return code:",
    "no output",
    "```",
)


def _is_tool_result(msg: Message) -> bool:
    """Whether *msg* is a tool's own result rather than a hook notice."""
    if msg.role != "system":
        return False
    meta = msg.metadata or {}
    if msg.call_id or "tool_call" in meta:
        return True
    if meta.get("tool_status") in ("failed", "denied"):
        return True
    content = msg.content or ""
    return content.startswith(
        ("Ran command", "Error during execution", "Error executing tool")
    )


def _last_step_results(messages: list[Message]) -> list[Message]:
    """Tool-result messages after the most recent assistant turn."""
    results: list[Message] = []
    for msg in reversed(messages):
        if msg.role == "assistant":
            break
        if _is_tool_result(msg):
            results.append(msg)
    results.reverse()
    return results


def _first_useful_line(text: str) -> str:
    for raw in text.splitlines():
        line = raw.strip()
        if not line:
            continue
        lowered = line.lower()
        if any(lowered.startswith(p) for p in _SKIP_CAUSE_PREFIXES):
            continue
        return line
    return ""


def _shell_cause(content: str) -> str:
    for pattern in (_STDERR_RE, _STDOUT_RE):
        match = pattern.search(content)
        if match:
            line = _first_useful_line(match.group(1))
            if line:
                return line
    return _first_useful_line(content)


def _clip(text: str) -> str:
    text = " ".join(text.split())
    if len(text) <= _MAX_LINE:
        return text
    return text[: _MAX_LINE - 1] + "…"


def _looks_like_error(content: str) -> bool:
    return bool(_ERROR_HINT_RE.search(content))


def failure_summaries(messages: list[Message]) -> list[str]:
    """Human-readable failure lines for the last tool step, if any."""
    summaries: list[str] = []
    for msg in _last_step_results(messages):
        content = msg.content or ""
        meta = msg.metadata or {}
        status = meta.get("tool_status")
        if status == "denied":
            cause = _first_useful_line(content) or content
            summaries.append(_clip(f"tool denied: {cause}"))
            continue
        if status == "failed" or content.startswith(
            ("Error during execution", "Error executing tool")
        ):
            summaries.append(_clip(_first_useful_line(content) or content))
            continue
        code_match = _RETURN_CODE_RE.search(content)
        if not code_match:
            continue
        code = int(code_match.group(1))
        if code == 0:
            continue
        if code == 1 and not _looks_like_error(content):
            continue
        cause = _shell_cause(content)
        if cause:
            summaries.append(_clip(f"command exited {code}: {cause}"))
        else:
            summaries.append(f"command exited {code}")
    return summaries[:_MAX_FAILURES]


def format_failure_reminder(summaries: list[str]) -> str:
    """Build the model-facing reminder body (no surrounding tags)."""
    lines = "\n".join(f"- {item}" for item in summaries)
    return (
        f"{_SENTINEL}:\n{lines}\n"
        "Do not claim the change landed or that a file was written. "
        "Repair the failure, or say that it did not succeed. "
        "Quote generated file contents only after reading the file back."
    )


def failure_reminder_hook(
    messages: list[Message],
    **kwargs: Any,
) -> Generator[Message | StopPropagation, None, None]:
    """Inject a reminder when the last tool step failed (gptme/gptme#6490)."""
    if not messages:
        return
    summaries = failure_summaries(messages)
    if not summaries:
        return
    body = format_failure_reminder(summaries)
    logger.debug("Injecting failure reminder: %s", summaries[0])
    yield Message(
        "system",
        f"<system_info>{body}</system_info>",
        hide=True,
        metadata={"failure_reminder": True},
    )


def register() -> None:
    """Register the GENERATION_PRE reminder.

    Low priority so the notice is the last GENERATION_PRE injection, sitting
    immediately before the model writes its next reply.
    """
    register_hook(
        "failure_reminder",
        HookType.GENERATION_PRE,
        failure_reminder_hook,
        priority=-50,
    )
