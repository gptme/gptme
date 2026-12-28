"""Yield tool — a subagent records a durable checkpoint and ends its attempt.

A child that has done everything it can before an *external* condition is met
(CI, a review, a deploy) should not hold a worker slot while it waits, and
should not pretend it is done. ``yield`` writes an atomic checkpoint into the
conversation directory and stops the session; the parent reports the attempt
as ``blocked_external`` and may later resume the same conversation with
``subagent_continue()`` once it has verified the condition itself.

The checkpoint is data, never a command: core does not fetch, poll or evaluate
the wait condition. A checkpoint that fails to commit is reported back to the
child and the session keeps running, so a failed write can never surface as a
resumable yield.

Only enabled in subagent sessions (disabled_by_default=True).
"""

import html
import json
import logging
import math
import os
import re
import tempfile
import time
from collections.abc import Generator
from dataclasses import replace
from pathlib import Path
from typing import Any

from ..codeblock import Codeblock
from ..logmanager.durability import sync_directory
from ..message import Message
from .base import (
    Parameter,
    ToolFormat,
    ToolSpec,
    ToolUse,
    find_json_end,
)
from .complete import SessionCompleteException

logger = logging.getLogger(__name__)

CHECKPOINT_FILENAME = "subagent-checkpoint.json"
CHECKPOINT_SCHEMA_VERSION = 1
_COMMITTED_PREFIX = "Checkpoint committed:"
_NOT_COMMITTED_PREFIX = "Checkpoint NOT committed:"


def _markdown_blocks_with_ranges(
    content: str,
) -> Generator[tuple[Codeblock, int, int], None, None]:
    """Use the payload parser's own boundaries in original source coordinates."""
    for block in Codeblock.iter_from_markdown(content, preserve_positions=True):
        if block.source_start is not None and block.source_end is not None:
            yield block, block.source_start, block.source_end


def _reasoning_ranges(content: str) -> list[tuple[int, int]]:
    """Locate closed reasoning blocks in source coordinates."""
    from ..context.compress import _reasoning_segments

    ranges: list[tuple[int, int]] = []
    pos = 0
    for kind, text in _reasoning_segments(content):
        if kind == "reasoning":
            ranges.append((pos, pos + len(text)))
        pos += len(text)
    return ranges


def native_call_in_reasoning(content: str, call: ToolUse) -> bool:
    """True if a native call lies entirely inside a reasoning block.

    Only a whole call is an example: a real call's payload may hold the
    ``</think>`` that closes a tag mentioned before it.
    """
    start = call.start or 0
    end = find_json_end(content, content.index("{", start))
    return end is not None and any(
        left <= start and end <= right for left, right in _reasoning_ranges(content)
    )


def iter_xml_signal_calls(content: str) -> Generator[ToolUse, None, None]:
    """Parse unfenced XML call groups without modifying their payloads.

    Isolating each group also avoids the shared XML parser's first-occurrence
    offsets confusing an actual call with an identical preceding example.
    Fences inside a real call are answer content, not quoted call groups.
    """
    fences = [(start, end) for _, start, end in _markdown_blocks_with_ranges(content)]
    # Reasoning is not a call, with or without a fence around the example. The
    # Markdown parser drops it from ``fences``, so exclude its spans here.
    reasoning = _reasoning_ranges(content)
    tags = [
        tag
        for tag in re.finditer(r"<(/?)(tool-use|function_calls)>", content)
        if not any(start <= tag.start() < end for start, end in fences)
    ]
    group_start: int | None = None
    wrapper: str | None = None
    for i, tag in enumerate(tags):
        reasoning_end = next(
            (end for start, end in reasoning if start <= tag.start() < end), None
        )
        if group_start is None and reasoning_end is not None:
            # As for native calls, only a whole group is an example. One that
            # closes after the reasoning has a literal ``</think>`` in its
            # payload, unless another opener shows that this was a mention.
            following = next((t for t in tags[i + 1 :] if t[2] == tag[2]), None)
            if not following or not following[1] or following.start() < reasoning_end:
                continue
        if group_start is None:
            if not tag.group(1):
                group_start, wrapper = tag.start(), tag.group(2)
            continue
        if not tag.group(1) or tag.group(2) != wrapper:
            continue

        # Fenced answer text is opaque to XML, including closing wrapper tags.
        # Escape it for the shared parser, which decodes it back to literal text.
        group = content[group_start : tag.end()]
        shifts: list[tuple[int, int]] = []
        delta = 0
        for start, end in fences:
            if group_start <= start < end <= tag.end():
                relative_start, relative_end = start - group_start, end - group_start
                escaped = html.escape(content[start:end], quote=False)
                group = (
                    group[: relative_start + delta]
                    + escaped
                    + group[relative_end + delta :]
                )
                delta += len(escaped) - (end - start)
                shifts.append((relative_end + delta, delta))
        for call in ToolUse.iter_from_content(group, tool_format_override="xml"):
            offset = call.start or 0
            shift = next((d for end, d in reversed(shifts) if end <= offset), 0)
            yield replace(call, start=group_start + offset - shift)
        group_start, wrapper = None, None


def find_yield_block(content: str) -> str | None:
    """Return the last yield payload.

    Multiple yields overwrite the checkpoint in execution order: compare against
    the last call, not the first one.
    """
    payloads = find_signal_payloads(content, "yield", "checkpoint")
    return payloads[-1] if payloads else None


def find_signal_payloads(
    content: str, tool: str, parameter: str, *, skip_reasoning: bool = False
) -> list[str]:
    """Return the payloads of all ``tool`` calls across child formats, in order.

    ``parameter`` names the argument that carries it in a native call. Works
    with the tool unloaded. Use the shared parsers so fenced examples are not
    mistaken for calls. Parse markdown blocks directly because ToolUse filters
    those by loaded tools.

    A child using native calls also stops on one written in its reasoning, so
    those count by default. With ``skip_reasoning`` they don't, as in the other
    formats.
    """
    blocks = list(_markdown_blocks_with_ranges(content))
    calls: list[tuple[int, str]] = [
        (start, block.content)
        for block, start, _ in blocks
        if block.lang.split() == [tool]
    ]
    formats: tuple[ToolFormat, ...] = ("xml", "tool")
    for fmt in formats:
        parsed = (
            iter_xml_signal_calls(content)
            if fmt == "xml"
            else ToolUse.iter_from_content(content, tool_format_override=fmt)
        )
        for call in parsed:
            if call.tool != tool or (fmt == "tool" and call.kwargs is None):
                continue
            if fmt == "tool" and any(
                start <= (call.start or 0) < end for _, start, end in blocks
            ):
                continue
            if (
                fmt == "tool"
                and skip_reasoning
                and native_call_in_reasoning(content, call)
            ):
                continue
            payload = (
                call.kwargs.get(parameter, "")
                if call.kwargs is not None
                else call.content
            )
            if payload is None:
                payload = ""
            elif not isinstance(payload, str):
                payload = json.dumps(payload)
            calls.append((call.start or 0, payload))
    return [payload for _, payload in sorted(calls, key=lambda item: item[0])]


def _signal_call_ranges(content: str, tool: str) -> list[tuple[int, int]]:
    """Locate signal calls in each format, including cross-format quoted calls."""
    blocks = list(_markdown_blocks_with_ranges(content))
    fences = [(start, end) for _, start, end in blocks]
    ranges = [
        (start, end) for block, start, end in blocks if block.lang.split() == [tool]
    ]
    for call in ToolUse.iter_from_content(content, tool_format_override="tool"):
        if call.tool == tool and call.kwargs is not None:
            start = call.start or 0
            json_start = content.index("{", start)
            end = find_json_end(content, json_start)
            if end is not None:
                ranges.append((start, end))
    for call in iter_xml_signal_calls(content):
        if call.tool == tool:
            start = call.start or 0
            tag = re.match(r"<([\w-]+)\b", content[start:])
            if tag:
                closing = f"</{tag.group(1)}>"
                end = content.find(closing, start)
                # iter_xml_signal_calls treats fenced examples as opaque; the
                # source span must use the same closing tag as the payload parser.
                while end >= 0 and any(left <= end < right for left, right in fences):
                    end = content.find(closing, end + len(closing))
                if end >= 0:
                    ranges.append((start, end + len(closing)))
    return ranges


def without_signal_calls(content: str, tool: str) -> str:
    """Mask signal source spans, preserving identical text and enclosing reports.

    Quoted calls inside a question are opaque, but a separate real completion
    must survive. Conversely, a question quoted in a completion is report text.
    """
    calls = [
        (start, -end, signal)
        for signal in (tool, "complete")
        for start, end in _signal_call_ranges(content, signal)
    ]
    covered_until = 0
    for start, negative_end, signal in sorted(calls):
        end = -negative_end
        if start < covered_until:
            continue
        covered_until = end
        if signal == tool:
            # Keep source offsets, but end the mask at a line boundary: a
            # recovered opener can immediately follow its predecessor's closer.
            content = content[:start] + " " * (end - start - 1) + "\n" + content[end:]
    return content


def is_commit_receipt(message: Message) -> bool:
    """True for the system message execute_yield emits after a committed write."""
    return message.role == "system" and message.content.startswith(_COMMITTED_PREFIX)


def last_yield_committed(messages: list[Message]) -> bool | None:
    """Return the latest yield receipt's outcome, limited to this assistant turn."""
    for message in reversed(messages):
        if message.role != "system":
            break
        # The last yield result wins, matching checkpoint overwrite order. A
        # rejected later call must let the child repair and retry its payload.
        if message.content.startswith(_NOT_COMMITTED_PREFIX):
            return False
        if is_commit_receipt(message):
            return True
    return None


class CheckpointError(ValueError):
    """The yield payload is invalid or the checkpoint could not be written."""


def parse_checkpoint_payload(content: str | None) -> dict[str, Any]:
    """Validate a yield block's JSON payload and return its normalized fields."""
    try:
        data = json.loads(content or "")
    except json.JSONDecodeError as e:
        raise CheckpointError(f"payload is not valid JSON ({e.msg})") from None
    if not isinstance(data, dict):
        raise CheckpointError("payload must be a JSON object")
    return _validate_payload(data)


def _validate_payload(data: dict[str, Any]) -> dict[str, Any]:
    payload: dict[str, Any] = {}
    for key in ("wait_for", "next_action"):
        value = data.get(key)
        if not isinstance(value, str) or not value.strip():
            raise CheckpointError(f"'{key}' must be a non-empty string")
        payload[key] = value.strip()
    artifacts = data.get("artifacts", [])
    if not isinstance(artifacts, list) or not all(
        isinstance(item, str) and item.strip() for item in artifacts
    ):
        raise CheckpointError("'artifacts' must be a list of non-empty strings")
    payload["artifacts"] = [item.strip() for item in artifacts]
    return payload


def write_checkpoint(logdir: Path, payload: dict[str, Any]) -> Path:
    """Write and sync a checkpoint; failures before replace preserve the old record.

    A namespace-barrier failure after replace cannot roll back the new record,
    but is not acknowledged as a committed yield. Directory-sync portability
    follows the transcript durability policy (no portable Windows barrier).
    """
    record = {
        "schema": CHECKPOINT_SCHEMA_VERSION,
        "conversation": logdir.name,
        "created_at": time.time(),
        **payload,
    }
    path = logdir / CHECKPOINT_FILENAME
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{CHECKPOINT_FILENAME}.", suffix=".tmp", dir=logdir
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(record, f, indent=2)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_name, path)
        sync_directory(logdir)
    except BaseException:
        Path(tmp_name).unlink(missing_ok=True)
        raise
    return path


def load_checkpoint(logdir: Path) -> dict[str, Any] | None:
    """Return the committed checkpoint record, or None if absent or malformed."""
    try:
        record = json.loads((logdir / CHECKPOINT_FILENAME).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(record, dict) or record.get("schema") != (
        CHECKPOINT_SCHEMA_VERSION
    ):
        return None
    created_at = record.get("created_at")
    if (
        isinstance(created_at, bool)
        or not isinstance(created_at, int | float)
        or not math.isfinite(created_at)
    ):
        return None
    try:
        payload = _validate_payload(record)
    except CheckpointError:
        return None
    return {**record, **payload}


def _current_logdir() -> Path | None:
    from ..logmanager import LogManager

    manager = LogManager.get_current_log()
    return manager.logdir if manager and manager.logdir else None


def execute_yield(
    code: str | None,
    args: list[str] | None,
    kwargs: dict[str, str] | None,
) -> Message:
    """Commit the checkpoint; the session stops only if this succeeded."""
    # Markdown blocks deliver the payload as ``code``; native tool calls as kwargs.
    content = code if code is not None else (kwargs or {}).get("checkpoint")
    try:
        payload = parse_checkpoint_payload(content)
        logdir = _current_logdir()
        if logdir is None:
            raise CheckpointError("no conversation directory for this session")
        try:
            path = write_checkpoint(logdir, payload)
        except OSError as e:
            raise CheckpointError(f"write failed ({e})") from None
    except CheckpointError as e:
        return Message(
            "system",
            f"{_NOT_COMMITTED_PREFIX} {e}. The attempt has NOT yielded. Fix the "
            "payload and retry `yield`, or use `complete`/`clarify` instead.",
        )
    return Message(
        "system",
        f"{_COMMITTED_PREFIX} {path}. Yielding this attempt as blocked_external.",
    )


def yield_hook(
    messages: list[Message],
    **kwargs,
) -> Generator[Message, None, None]:
    """Stop the session after a committed yield, before the next generation."""
    if False:
        yield

    # Key on the commit receipt, not the block syntax, so markdown and native
    # tool calls behave alike. Only results of the latest assistant message
    # count: an earlier committed yield in a continued conversation must not
    # stop the new attempt.
    if last_yield_committed(messages):
        logger.info("Yield checkpoint committed — stopping subagent attempt")
        raise SessionCompleteException(
            "Session yielded: checkpoint committed, waiting on external condition"
        )


tool = ToolSpec(
    name="yield",
    desc="Checkpoint and end this attempt while an external condition is pending",
    disabled_by_default=True,
    instructions="""
Use this block when your remaining work depends on something outside your
control (CI, a review, a deploy) and nothing more can be done until it happens.
Write a JSON object with what you are waiting for, what to do once it is met,
and the artifacts you already produced (branch, commit, PR, file paths):

```yield
{"wait_for": "CI green on PR #123", "next_action": "merge PR #123 and update the changelog", "artifacts": ["PR #123", "branch feat/x"]}
```

The checkpoint is saved and this attempt ends as ``blocked_external``. The
parent checks the condition and continues this same conversation later, so do
not redo work recorded in ``artifacts``. If the checkpoint is not committed you
will be told why and must not assume you have yielded. Use ``complete`` when
done and ``clarify`` when you need an answer from the parent.
""".strip(),
    block_types=["yield"],
    parameters=[
        Parameter(
            name="checkpoint",
            type="string",
            description=(
                'JSON object: {"wait_for": str, "next_action": str, '
                '"artifacts": [str, ...]}'
            ),
            required=True,
        ),
    ],
    execute=execute_yield,
    available=True,
    hooks={
        "yield": (
            "generation.pre",  # HookType.GENERATION_PRE.value
            yield_hook,
            998,  # Below complete (1000) and clarify (999)
        )
    },
)
