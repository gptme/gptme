"""Remind the model that a tool step failed before it writes a summary.

A rejected patch or a command that exited non-zero is already in the log, but
models still claim the change landed and quote files that were never written
(gptme/gptme#6490). This hook inspects the last tool step at GENERATION_PRE —
the messages actually sent, including ACP's in-memory step log — and injects a
short notice so the next reply cannot honestly ignore the failure.

A return code of 1 with no error-like text in the command's *output* is left
alone: grep's "no match" and ``test -f`` use that status without being a
failed edit. The echoed command line is not searched for those hints.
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

_SENTINEL = "The listed actions failed"
_MAX_FAILURES = 5
_MAX_LINE = 160

_RETURN_CODE_RE = re.compile(r"^Return code: (-?\d+)\s*$", re.MULTILINE)
_OPEN_FENCE_RE = re.compile(r"^(`{3,})([^`\r\n]*)$")
_CLOSE_FENCE_RE = re.compile(r"^(`{3,})[ \t]*$")
_SHELL_HEADER_RE = re.compile(
    r"(?:Ran (?:allowlisted )?command|Command (?:timed out|killed|interrupted))"
)
# Headers shell.py prints when the process did not exit on its own. These
# results carry no "Return code:" line, so the header itself is the failure.
_TERMINATED_RE = re.compile(r"^(Command (?:timed out|killed|interrupted)\b[^\n]*)")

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
    r"|atomic patch aborted"
    r"|^(?:error|fatal|usage):"
    r"|modulenotfounderror"
    r"|syntaxerror"
    r"|=+\s+failures\s+=+"
    r"|^\s*failed\s+"
)

_PATCH_FAIL_RE = re.compile(
    r"^(?:Error during execution:|Error executing tool|Atomic patch aborted:|"
    r"Invalid patch:|Tool execution denied:).*$",
    re.MULTILINE,
)

_SKIP_CAUSE_PREFIXES = (
    "ran command",
    "ran allowlisted command",
    "return code:",
    "no output",
    "```",
)


def _is_tool_result(msg: Message) -> bool:
    """Whether *msg* is a tool's own result rather than a hook notice.

    Adjacent markdown/XML results are merged before GENERATION_PRE, so identity
    may live in the concatenated body rather than in metadata.
    """
    if msg.role != "system":
        return False
    meta = msg.metadata or {}
    if msg.call_id or "tool_call" in meta:
        return True
    if meta.get("tool_status") in ("failed", "denied"):
        return True
    content = msg.content or ""
    return (
        "Ran command" in content
        or bool(_iter_shell_blocks(content))
        or "Error during execution" in content
        or "Error executing tool" in content
        or "Atomic patch aborted:" in content
        or "Invalid patch:" in content
        or "Tool execution denied:" in content
        or _RETURN_CODE_RE.search(_unfenced(content)) is not None
    )


def _last_step_results(messages: list[Message]) -> list[Message]:
    """Tool-result messages after the most recent assistant or user turn."""
    results: list[Message] = []
    for msg in reversed(messages):
        if msg.role in ("assistant", "user"):
            break
        if _is_tool_result(msg):
            results.append(msg)
    results.reverse()
    return results


def _unfenced(text: str) -> str:
    """Drop fenced code blocks (respecting fence length) so status lines inside output are ignored."""
    out: list[str] = []
    fence_len = 0
    for line in text.splitlines(keepends=True):
        stripped = line.rstrip("\r\n")
        if fence_len:
            close = _CLOSE_FENCE_RE.match(stripped)
            if close and len(close.group(1)) >= fence_len:
                fence_len = 0
            continue
        open_m = _OPEN_FENCE_RE.match(stripped)
        if open_m:
            fence_len = len(open_m.group(1))
            out.append("\n")
            continue
        out.append(line)
    return "".join(out)


def _extract_fence(text: str, lang: str) -> str | None:
    """Return the body of the first top-level fenced block with info string *lang*."""
    fence_len = 0
    capturing = False
    captured: list[str] = []
    for line in text.splitlines(keepends=True):
        stripped = line.rstrip("\r\n")
        if fence_len:
            close = _CLOSE_FENCE_RE.match(stripped)
            if close and len(close.group(1)) >= fence_len:
                if capturing:
                    return "".join(captured)
                fence_len = 0
                continue
            if capturing:
                captured.append(line)
            continue
        open_m = _OPEN_FENCE_RE.match(stripped)
        if open_m:
            fence_len = len(open_m.group(1))
            capturing = open_m.group(2).strip() == lang
            if capturing:
                captured = []
    if capturing:
        return "".join(captured)
    return None


def _command_output(block: str) -> str:
    """Command output only: drop the echoed ``Ran command`` header and first bash fence."""
    lines = block.splitlines(keepends=True)
    if lines and lines[0].startswith("Ran "):
        lines = lines[1:]
    out: list[str] = []
    fence_len = 0
    dropped_bash = False
    dropping = False
    for line in lines:
        stripped = line.rstrip("\r\n")
        if fence_len:
            close = _CLOSE_FENCE_RE.match(stripped)
            if close and len(close.group(1)) >= fence_len:
                fence_len = 0
                if dropping:
                    dropping = False
                    continue
            elif dropping:
                continue
            out.append(line)
            continue
        open_m = _OPEN_FENCE_RE.match(stripped)
        if open_m:
            fence_len = len(open_m.group(1))
            if not dropped_bash and open_m.group(2).strip() == "bash":
                dropped_bash = True
                dropping = True
                continue
        out.append(line)
    return "".join(out)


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


def _shell_cause(block: str) -> str:
    output = _command_output(block)
    for lang in ("stderr", "stdout"):
        body = _extract_fence(output, lang)
        if body is not None:
            line = _first_useful_line(body)
            if line:
                return line
    return _first_useful_line(output)


def _clip(text: str) -> str:
    # The reminder sits inside a <system_info> wrapper that hooks use for
    # trusted notices; command output must not be able to close it. Only "<" is
    # swapped: a tag needs it, and patch markers (">>>>>>> UPDATED") need ">".
    text = " ".join(text.replace("<", "‹").split())
    if len(text) <= _MAX_LINE:
        return text
    return text[: _MAX_LINE - 1] + "…"


def _looks_like_error(output: str) -> bool:
    return bool(_ERROR_HINT_RE.search(output))


def _shell_return_code(block: str) -> int | None:
    """The shell's own status line, not a ``Return code:`` printed inside output."""
    matches = list(_RETURN_CODE_RE.finditer(_unfenced(block)))
    if not matches:
        return None
    return int(matches[-1].group(1))


def _iter_shell_blocks(content: str) -> list[str]:
    """Split merged results at shell headers that sit outside a fenced block.

    A header-looking line inside a command's ``stdout`` fence is output (``cat``
    of a gptme log), not a new result, so it must not start a block.
    """
    parts: list[list[str]] = []
    fence_len = 0
    for line in content.splitlines(keepends=True):
        stripped = line.rstrip("\r\n")
        if fence_len:
            close = _CLOSE_FENCE_RE.match(stripped)
            if close and len(close.group(1)) >= fence_len:
                fence_len = 0
        else:
            open_m = _OPEN_FENCE_RE.match(stripped)
            if open_m:
                fence_len = len(open_m.group(1))
            elif _SHELL_HEADER_RE.match(stripped) or not parts:
                parts.append([])
        if parts:
            parts[-1].append(line)
    return [
        "".join(part)
        for part in parts
        if part
        and (
            part[0].lstrip().startswith("Ran ")
            or _TERMINATED_RE.match(part[0].lstrip())
        )
    ]


def _failures_in_message(msg: Message) -> list[str]:
    content = msg.content or ""
    meta = msg.metadata or {}
    summaries: list[str] = []

    # Search unfenced text so `cat` of a log that quotes "Invalid patch:" is
    # not treated as a rejected edit, while merged denials ("Tool execution
    # denied:") are still caught even when metadata only reflects the first call.
    summaries.extend(
        _clip(match.group(0)) for match in _PATCH_FAIL_RE.finditer(_unfenced(content))
    )

    if meta.get("tool_status") == "denied" and not summaries:
        cause = _first_useful_line(content) or content
        summaries.append(_clip(f"tool denied: {cause}"))

    if meta.get("tool_status") == "failed" and not summaries:
        summaries.append(_clip(_first_useful_line(content) or content))

    blocks = _iter_shell_blocks(content)
    if not blocks and _shell_return_code(content) is not None:
        blocks = [content]
    for block in blocks:
        terminated = _TERMINATED_RE.match(block.lstrip())
        if terminated:
            summaries.append(_clip(terminated.group(1)))
            continue
        code = _shell_return_code(block)
        if code is None or code == 0:
            continue
        output = _command_output(block)
        if code == 1 and not _looks_like_error(output):
            continue
        cause = _shell_cause(block)
        if cause:
            summaries.append(_clip(f"command exited {code}: {cause}"))
        else:
            summaries.append(f"command exited {code}")
    return summaries


def failure_summaries(messages: list[Message]) -> list[str]:
    """Human-readable failure lines for the last tool step, if any."""
    summaries: list[str] = []
    seen: set[str] = set()
    for msg in _last_step_results(messages):
        for item in _failures_in_message(msg):
            if item in seen:
                continue
            seen.add(item)
            summaries.append(item)
            if len(summaries) >= _MAX_FAILURES:
                return summaries
    return summaries


def format_failure_reminder(summaries: list[str]) -> str:
    """Build the model-facing reminder body (no surrounding tags)."""
    lines = "\n".join(f"- {item}" for item in summaries)
    return (
        f"{_SENTINEL}:\n{lines}\n"
        "Do not claim those actions succeeded. Repair the failure, or say that "
        "it did not succeed. Quote generated file contents only after reading "
        "the file back."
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
