"""
Master Context utilities for tracking byte offsets in conversation transcripts.

The master context is the branch transcript behind the working view.
Compacting the view preserves the original transcript for exact recovery.
"""

import json
import logging
import os
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import TextIO

from ..message import Message

logger = logging.getLogger(__name__)


def is_tool_result_message(messages: Sequence[Message], index: int) -> bool:
    """Return whether ``messages[index]`` is a persisted tool result.

    Native tool results have a ``call_id``. Markdown and XML tool formats do
    not, so their result is identified by the runnable assistant tool call
    immediately before it. This mirrors the compaction engine's pairing rule.
    """
    if index < 0 or index >= len(messages):
        return False
    message = messages[index]
    if message.role != "system":
        return False
    # ui_only messages are never tool results regardless of other flags.
    if message.ui_only:
        return False
    # Native tool results carry a call_id — check before display flags so that
    # hide=True (e.g. elicit secrets) or quiet=True outputs are still recallable.
    if message.call_id:
        return True
    # Hidden non-native messages may be injected context/notifications without
    # result provenance. Quiet only suppresses printing, not result identity.
    if message.hide:
        return False
    if index == 0:
        return False

    from .reduce import message_contains_tool_use

    # Markdown and XML tool calls can emit several provider-visible output
    # messages (e.g. a non-blocking warning before the final result). Look
    # back past system messages and flagged status messages to the nearest
    # provider-visible non-system message; every system output in that run
    # belongs to the call.
    lookback = index - 1
    while lookback >= 0 and (
        messages[lookback].role == "system" or _is_status_message(messages[lookback])
    ):
        lookback -= 1
    if lookback < 0:
        return False
    if message_contains_tool_use(messages[lookback]):
        return True
    # Fallback for disabled tools: markdown parsing checks only loaded tools.
    # Discover available block types without enabling tools or connecting MCP
    # servers, so old results remain recallable without treating arbitrary
    # example languages as executable calls.
    from ..codeblock import Codeblock
    from ..tools import get_available_tools

    tool_langs = {
        lang
        for tool in get_available_tools(include_mcp=False)
        for lang in tool.block_types
    }
    prev_msg = messages[lookback]
    if prev_msg.role == "assistant":
        for codeblock in Codeblock.iter_from_markdown(prev_msg.content):
            lang = codeblock.lang.split()[0] if codeblock.lang else ""
            if lang in tool_langs:
                return True
    return False


def _is_status_message(message: Message) -> bool:
    return bool(message.hide or message.quiet or message.ui_only)


@dataclass
class MessageByteRange:
    """Byte range of a message in the master log."""

    message_idx: int
    byte_start: int
    byte_end: int


def _iter_transcript_rows(file: TextIO) -> Iterator[tuple[int, int, str]]:
    """Yield original byte offsets and reader-compatible decoded text."""
    offset = 0
    for line in file:
        raw_line = line.encode("utf-8", errors="surrogateescape")
        end = offset + len(raw_line)
        yield offset, end, raw_line.decode("utf-8", errors="replace")
        offset = end


def build_master_context_index(logfile: Path) -> list[MessageByteRange]:
    """
    Build an index of byte offsets for each message in the master log.

    Args:
        logfile: Path to conversation.jsonl (master log)

    Returns:
        List of MessageByteRange objects mapping message indices to byte ranges
    """
    from ..logmanager.manager import _parse_jsonl_message

    index: list[MessageByteRange] = []

    try:
        # Recognize the same line endings as the log reader and preserve the
        # original bytes (including invalid UTF-8) when counting offsets.
        with logfile.open(encoding="utf-8", errors="surrogateescape", newline="") as f:
            file_mtime = datetime.fromtimestamp(
                os.fstat(f.fileno()).st_mtime, timezone.utc
            )
            for start, end, decoded in _iter_transcript_rows(f):
                if _parse_jsonl_message(decoded, logfile, file_mtime) is not None:
                    index.append(MessageByteRange(len(index), start, end))

    except FileNotFoundError:
        logger.warning(f"Master log not found: {logfile}")
        return []

    return index


def _message_fields(message: Message) -> tuple[str, str | None, str]:
    call_id = message.call_id if isinstance(message.call_id, str) else None
    return message.role, call_id or None, message.content


def _message_key(message: Message) -> tuple[datetime, str, str | None, str]:
    return message.timestamp, *_message_fields(message)


def _row_key(
    message: Message, has_timestamp: bool
) -> tuple[datetime | None, str, str | None, str]:
    """Identity used to pair a transcript row with a working-view message.

    Timestamped rows match on timestamp plus role/call_id/content. Rows with
    no persisted timestamp match on the other fields so a later append that
    changes the file mtime still recovers the original range. Duplicate rows
    that share a key are skipped, matching the timestamped path.
    """
    fields = _message_fields(message)
    if has_timestamp:
        return message.timestamp, *fields
    return None, *fields


def find_master_context_ranges(
    logfile: Path, messages: Sequence[Message]
) -> dict[int, MessageByteRange]:
    """Map input positions to matching transcript ranges, skipping ambiguous matches."""
    from ..logmanager.manager import _message_from_json_line

    timestamped_keys = [_message_key(message) for message in messages]
    untimestamped_keys = [(None, *_message_fields(message)) for message in messages]
    wanted = set(timestamped_keys) | set(untimestamped_keys)
    matches: dict[
        tuple[datetime | None, str, str | None, str], MessageByteRange | None
    ] = {}
    try:
        with logfile.open(
            encoding="utf-8", errors="surrogateescape", newline=""
        ) as file:
            mtime = datetime.fromtimestamp(
                os.fstat(file.fileno()).st_mtime, timezone.utc
            )
            for index, (start, end, line) in enumerate(_iter_transcript_rows(file)):
                decoded = line.strip()
                try:
                    raw = json.loads(decoded)
                    message = _message_from_json_line(decoded, logfile, mtime)
                except (ValueError, TypeError, AttributeError, KeyError):
                    continue
                key = _row_key(message, isinstance(raw, dict) and "timestamp" in raw)
                if key in wanted:
                    matches[key] = (
                        None if key in matches else MessageByteRange(index, start, end)
                    )
    except FileNotFoundError:
        return {}

    ranges: dict[int, MessageByteRange] = {}
    for index, timestamped_key in enumerate(timestamped_keys):
        if timestamped_key in matches:
            byte_range = matches[timestamped_key]
            if byte_range is not None:
                ranges[index] = byte_range
            continue
        byte_range = matches.get(untimestamped_keys[index])
        if byte_range is not None:
            ranges[index] = byte_range
    return ranges


def create_master_context_reference(
    logfile: Path,
    byte_range: MessageByteRange,
    original_tokens: int,
    preview: str | None = None,
) -> str:
    """
    Create a truncation reference pointing to the master context.

    Args:
        logfile: Path to conversation.jsonl
        byte_range: Byte range of the truncated message
        original_tokens: Number of tokens in original content
        preview: Optional short preview of content (first few lines)

    Returns:
        Reference string with byte range for recovery
    """
    parts = [
        f"[Content truncated - {original_tokens} tokens]",
        f"Master context: {logfile} (bytes {byte_range.byte_start}-{byte_range.byte_end})",
    ]

    if preview:
        # Limit preview to first 200 chars, add ellipsis only if truncated
        parts.append(f"Preview: {preview[:200]}{'...' if len(preview) > 200 else ''}")

    parts.append(
        "To recover: grep or read the master context file at the byte range above."
    )

    return "\n".join(parts)


def recover_from_master_context(logfile: Path, byte_range: MessageByteRange) -> str:
    """
    Recover truncated content from the master context.

    Args:
        logfile: Path to conversation.jsonl
        byte_range: Byte range to read

    Returns:
        Original content from master log

    Raises:
        FileNotFoundError: If master log doesn't exist
        ValueError: If byte range contains invalid JSON or missing content
    """
    try:
        with open(logfile, "rb") as f:
            f.seek(byte_range.byte_start)
            data = f.read(byte_range.byte_end - byte_range.byte_start)
    except FileNotFoundError as e:
        raise FileNotFoundError(f"Master log not found: {logfile}") from e

    # Parse the JSON line to get the message content
    # Use errors="replace" to handle invalid UTF-8 sequences gracefully
    try:
        json_data = json.loads(data.decode("utf-8", errors="replace"))
    except json.JSONDecodeError as e:
        raise ValueError(
            f"Invalid JSON at byte range {byte_range.byte_start}-{byte_range.byte_end}: {e}"
        ) from e

    if not isinstance(json_data, dict) or "content" not in json_data:
        raise ValueError(
            f"Message at byte range {byte_range.byte_start}-{byte_range.byte_end} "
            f"has no 'content' field"
        )
    content = json_data["content"]
    if not isinstance(content, str):
        raise ValueError(
            f"Message at byte range {byte_range.byte_start}-{byte_range.byte_end} "
            f"has non-string 'content' field"
        )
    return content
