"""Conversation metadata, querying, and management.

Provides read-only conversation discovery (get_conversations, list_conversations)
and mutation operations (rename, delete) that work on persisted conversation logs.
"""

import errno
import functools
import json
import logging
import os
import re
import shutil
import stat
import sys
import tempfile
from collections.abc import Generator
from contextlib import suppress
from dataclasses import dataclass, field
from datetime import datetime, timezone
from itertools import islice
from pathlib import Path, PurePath
from typing import Any, BinaryIO

import tomlkit

from ..config import ChatConfig, get_project_config
from ..config.chat import chat_config_lock
from ..config.user import _back_up_before_reencoding, _read_config_text
from ..dirs import get_logs_dir
from ..util.generate_name import display_name_from_id
from . import conv_index
from .metadata import METADATA_READ_ERRORS, ConversationMetadata, read_metadata

logger = logging.getLogger(__name__)


def _format_token_count(n: int) -> str:
    """Format token count with K/M suffix."""
    if n >= 1_000_000:
        return f"{n / 1_000_000:.1f}M"
    if n >= 1_000:
        return f"{n / 1_000:.1f}K"
    return str(n)


def _format_duration(seconds: float) -> str:
    """Format duration seconds into a compact human-readable string."""
    total_seconds = max(0, int(seconds))
    days, rem = divmod(total_seconds, 86_400)
    hours, rem = divmod(rem, 3_600)
    minutes, secs = divmod(rem, 60)

    if days:
        return f"{days}d {hours}h"
    if hours:
        return f"{hours}h {minutes}m"
    if minutes:
        return f"{minutes}m {secs}s"
    return f"{secs}s"


def _scan_conversation_files(
    *, include_test: bool = True, logs_dir: Path | None = None
) -> list[tuple[Path, os.stat_result]]:
    """Scan conversation directories with ``os.scandir`` (newest first, then by id).

    Avoids ``Path.glob("*/conversation.jsonl")``'s extra stats, skips test/eval
    directory names before statting, and returns each ``stat_result`` so
    metadata building does not stat the file again.
    """
    logsdir = get_logs_dir() if logs_dir is None else logs_dir
    entries: list[tuple[float, str, str, os.stat_result]] = []
    try:
        with os.scandir(logsdir) as it:
            for de in it:
                if not include_test and is_test_conversation_id(de.name):
                    continue
                try:
                    if not de.is_dir(follow_symlinks=True):
                        continue
                    conv_path = os.path.join(de.path, "conversation.jsonl")
                    st = os.stat(conv_path)
                except OSError:
                    continue
                if stat.S_ISREG(st.st_mode):
                    entries.append((st.st_mtime, de.name, conv_path, st))
    except OSError:
        return []
    entries.sort(key=lambda item: item[:2], reverse=True)
    return [(Path(conv_path), st) for _, _, conv_path, st in entries]


def _conversation_files() -> list[Path]:
    # NOTE: only returns the main conversation, not branches (to avoid duplicates)
    # returns the conversation files sorted by modified time (newest first),
    # then by id, so that the order is the one the server's cursors rely on
    return [conv_fn for conv_fn, _ in _scan_conversation_files(include_test=True)]


# Callers (and tests) may monkeypatch these; the cached scan is used only when
# they are the originals.
_default_conversation_files = _conversation_files


def is_test_conversation_id(conv_id: str) -> bool:
    """Return True when a conversation ID belongs to test/eval output."""
    return conv_id.startswith(("tmp", "test-")) or "gptme-evals-" in conv_id


@dataclass(frozen=True)
class ConversationMeta:
    """Metadata about a conversation."""

    id: str
    name: str
    path: str
    created: float
    modified: float
    messages: int
    branches: int
    workspace: str
    agent_name: str | None = None
    agent_path: str | None = None
    agent_avatar: str | None = None
    agent_urls: dict[str, str] | None = None
    model: str | None = None
    total_cost: float = 0.0
    total_input_tokens: int = 0
    total_output_tokens: int = 0
    total_cache_read_tokens: int = 0
    models_usage: dict[str, dict[str, Any]] = field(default_factory=dict)
    last_message_role: str | None = None
    last_message_preview: str | None = None
    # User-edited fields from the metadata.toml sidecar (see metadata.py)
    starred: bool = False
    description: str | None = None
    tags: list[str] = field(default_factory=list)
    pinned_order: int | None = None

    def format(self, metadata=False) -> str:
        """Format conversation metadata for display."""
        output = f"{self.name} (id: {self.id})"
        if metadata:
            output += f"\nMessages: {self.messages}"
            output += (
                f"\nCreated:  {datetime.fromtimestamp(self.created, tz=timezone.utc)}"
            )
            output += (
                f"\nModified: {datetime.fromtimestamp(self.modified, tz=timezone.utc)}"
            )
            output += f"\nDuration: {_format_duration(self.modified - self.created)}"
            if self.branches > 1:
                output += f"\n({self.branches} branches)"
            if self.model:
                output += f"\nModel:    {self.model}"
            total_tokens = self.total_input_tokens + self.total_output_tokens
            if total_tokens:
                output += (
                    "\nTokens:   "
                    f"{_format_token_count(total_tokens)} total "
                    f"({_format_token_count(self.total_input_tokens)} in / "
                    f"{_format_token_count(self.total_output_tokens)} out)"
                )
            if self.total_cost:
                cost_str = (
                    f"${self.total_cost:.2f}"
                    if self.total_cost >= 0.01
                    else f"${self.total_cost:.4f}"
                )
                output += f"\nCost:     {cost_str}"
            if self.last_message_preview:
                role = self.last_message_role or "last"
                output += f"\nLast:     {role}: {self.last_message_preview}"
        return output


_THINK_OPEN = re.compile(r"<think(?:ing)?>")
_THINK_CLOSE = re.compile(r"</think(?:ing)?>")


def _strip_think_blocks(content: str) -> str:
    """Drop <think>/<thinking> blocks; an unclosed opener drops the rest."""
    # Lazy regex per opener rescans to the end when no closer exists (quadratic
    # on large messages), so find each closer once and stop at the first miss.
    parts: list[str] = []
    pos = 0
    while opener := _THINK_OPEN.search(content, pos):
        parts.append(content[pos : opener.start()])
        closer = _THINK_CLOSE.search(content, opener.end())
        if closer is None:
            return "".join(parts)
        pos = closer.end()
    parts.append(content[pos:])
    return "".join(parts)


# Tools that run ``command``. The others run ``code``, and a call can carry both
# (the same list as ``_COMMAND_TOOLS`` in gptme/tui/app.py and the web UI's
# toolCallParser.ts).
_COMMAND_TOOLS = ("shell", "tmux", "gh", "mcp", "todo")


def _short_tool_calls(content: str) -> str:
    """Replace native tool calls (``@name(call_id): {...}``) with a short form.

    A preview reader cannot use ``← @save(call_3332767284901225715): {"path"...``;
    ``save: fib.py`` (the tool name and its first string argument) says the
    same thing. For a call that carries both ``code`` and ``command``, the
    argument the tool runs is shown. Text around the calls is kept.
    """
    if "@" not in content:
        return content
    from ..tools.base import _codeblock_char_ranges, find_json_end, toolcall_re

    # The helper knows backtick fences only. Rewriting ~ as ` (and blanking the real
    # backticks) keeps every offset and makes it find the tilde fences.
    fences = sorted(
        _codeblock_char_ranges(content)
        + _codeblock_char_ranges(content.replace("`", " ").replace("~", "`"))
    )
    parts: list[str] = []
    pos = 0
    while match := toolcall_re.search(content, pos):
        # A call inside a fenced block is an example, not a call: leave it alone.
        block_end = next((e for s, e in fences if s <= match.start() < e), None)
        if block_end is not None:
            parts.append(content[pos:block_end])
            pos = block_end
            continue
        parts.append(content[pos : match.start()])
        json_start = match.start(3)
        json_end = find_json_end(content, json_start)
        args: Any = None
        # Not just JSONDecodeError: deeply nested text raises RecursionError and a
        # 4300+ digit number raises a plain ValueError; neither may fail the listing.
        with suppress(ValueError, RecursionError):
            args = json.loads(content[json_start:json_end])
        short = match.group(1)
        if isinstance(args, dict):
            # Prefer what runs, but never fall back to the unused run argument:
            # ipython runs ``code`` even when the call also carries ``command``.
            run_key = "command" if short.lower() in _COMMAND_TOOLS else "code"
            values = [args.get(run_key)] + [
                v for k, v in args.items() if k not in ("code", "command")
            ]
            first = next((v for v in values if isinstance(v, str) and v.strip()), None)
            if first:
                short += ": " + first.strip().splitlines()[0]
        parts.append(f" {short} ")
        if json_end is None:  # unterminated call (interrupted reply): drop the rest
            pos = len(content)
            break
        pos = json_end
    parts.append(content[pos:])
    return "".join(parts)


def _parse_preview(last_msg_line: bytes) -> tuple[str | None, str | None]:
    """Parse a JSONL line into (role, preview) for display."""
    try:
        msg = json.loads(last_msg_line)
        role = msg.get("role")
        if role in ("user", "assistant"):
            content = msg.get("content", "")
            if content:
                content = _short_tool_calls(_strip_think_blocks(content)).strip()
            if content:
                # Collapse whitespace first, then truncate to 100 chars
                collapsed = " ".join(content.split())
                if len(collapsed) > 100:
                    return role, collapsed[:100] + "..."
                return role, collapsed
    except (json.JSONDecodeError, TypeError, AttributeError):
        pass
    return None, None


# Tail size for fast metadata extraction.
# 8KB covers ~20-40 chat messages, enough to find last user/assistant msg + model.
_TAIL_BYTES = 8192


# A listing scans every large log in order: if the cache cannot hold the working
# set, each pass evicts entries before reusing them. Keep room for thousands of
# conversations while bounding memory (only file keys and integer counts).
@functools.lru_cache(maxsize=8192)
def _count_messages(path: str, mtime_ns: int, size: int, inode: int) -> int:
    """Count non-empty lines in a conversation JSONL file.

    Cached by (path, mtime_ns, size, inode), so the key changes even when a
    write lands in the same filesystem timestamp tick as the previous one:
    appends grow the size, and rewrites (undo, edit, fork) replace the file
    through a temporary file, which gives it a new inode. The key components
    are not used in counting.

    Args:
        path: The conversation.jsonl file path.
        mtime_ns: File modification time (ns), part of the cache key.
        size: File size in bytes, part of the cache key.
        inode: File inode, part of the cache key.

    Returns:
        Number of non-empty JSONL lines.
    """
    count = 0
    with open(path, "rb") as f:
        for line in f:
            if line.strip():
                count += 1
    return count


def _is_candidate_line(line: bytes) -> bool:
    """Cheap pre-filter for a user/assistant message line (see _parse_preview)."""
    return bool(line.strip()) and (b'"user"' in line or b'"assistant"' in line)


def _read_tail_lines(f: BinaryIO, file_size: int) -> Generator[bytes, None, None]:
    """Yield tail lines newest first, reading each fixed-size chunk once.

    The caller stops once it has both a preview candidate and a model.
    Keep fragments of only the unfinished line, joining once when its start
    is reached. Completed tool/system lines can be consumed and discarded
    immediately instead of retaining and rereading an expanding tail window.
    """
    position = file_size
    fragments: list[bytes] = []
    while position > 0:
        size = min(position, _TAIL_BYTES)
        position -= size
        f.seek(position)
        parts = f.read(size).split(b"\n")
        # The rightmost part continues the line from the previous chunk.
        fragments.append(parts.pop())
        if parts:
            line = b"".join(reversed(fragments))
            fragments.clear()
            yield line
            # All interior lines are complete; the leftmost may be partial.
            for line in reversed(parts[1:]):
                yield line
            fragments.append(parts[0])
        if position == 0:
            yield b"".join(reversed(fragments))


def _row_metadata(line: bytes) -> dict[str, Any] | None:
    """Return a row's ``metadata`` object, or None when the row is unusable.

    Readers must skip a corrupt row instead of failing the whole scan, so a
    line that is not a JSON object — or whose ``metadata`` is not one — yields
    None rather than raising on the first ``.get``.
    """
    try:
        row = json.loads(line)
    except (json.JSONDecodeError, TypeError):
        return None
    if not isinstance(row, dict):
        return None
    metadata = row.get("metadata")
    return metadata if isinstance(metadata, dict) else None


def _fast_scan_tail(
    conv_fn: Path, file_size: int
) -> tuple[int, str | None, bytes | None]:
    """Read only the tail of a JSONL file to extract preview and model.

    For the message count, uses an LRU cache keyed by (path, mtime_ns, size,
    inode) to avoid re-scanning the full file when listing conversations. When
    the file changes (appended to or replaced), the cache auto-invalidates on
    the next miss. Small files (<= _TAIL_BYTES) skip the cache since the
    full scan is already cheap.

    Returns (message_count, model, last_user_or_assistant_line).
    """
    # Count messages — use LRU cache when file is large enough to benefit
    if file_size > _TAIL_BYTES:
        st = conv_fn.stat()
        len_msgs = _count_messages(str(conv_fn), st.st_mtime_ns, st.st_size, st.st_ino)
    else:
        len_msgs = 0
        with open(conv_fn, "rb") as f:
            for line in f:
                if line.strip():
                    len_msgs += 1

    # Read tail for preview + model
    last_msg_line: bytes | None = None
    conv_model: str | None = None
    with open(conv_fn, "rb") as f:
        for line in _read_tail_lines(f, file_size):
            line = line.strip()
            if not line:
                continue
            if last_msg_line is None and _is_candidate_line(line):
                last_msg_line = line
            if conv_model is None and b'"metadata"' in line:
                meta = _row_metadata(line)
                if meta and meta.get("model"):
                    conv_model = meta["model"]
            if last_msg_line is not None and conv_model is not None:
                break

    return len_msgs, conv_model, last_msg_line


def _full_scan(
    conv_fn: Path,
) -> tuple[
    int,
    str | None,
    float,
    int,
    int,
    int,
    dict[str, dict[str, Any]],
    bytes | None,
]:
    """Full JSONL scan: counts messages and accumulates cost/token metadata.

    Both scan modes return the most recently used model (last model wins),
    which is more useful for display than the first model used.

    Returns (len_msgs, model, cost, input_tokens, output_tokens,
             cache_read_tokens, models_usage, last_user_or_assistant_line).
    """
    len_msgs = 0
    conv_model: str | None = None
    conv_cost = 0.0
    conv_input_tokens = 0
    conv_output_tokens = 0
    conv_cache_read_tokens = 0
    models_usage: dict[str, dict[str, Any]] = {}
    last_msg_line: bytes | None = None
    with open(conv_fn, "rb") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            len_msgs += 1
            if b'"user"' in line or b'"assistant"' in line:
                last_msg_line = line
            if b'"metadata"' in line:
                try:
                    meta = _row_metadata(line)
                    if meta:
                        msg_model = meta.get("model")
                        if msg_model:
                            conv_model = msg_model
                        cost = meta.get("cost", 0) or 0
                        conv_cost += cost
                        # A malformed ``usage`` falls back to the metadata
                        # fields themselves, like an absent one.
                        usage = meta.get("usage")
                        src = usage if isinstance(usage, dict) and usage else meta
                        cache_read = src.get("cache_read_tokens", 0) or 0
                        in_tok = (
                            (src.get("input_tokens", 0) or 0)
                            + cache_read
                            + (src.get("cache_creation_tokens", 0) or 0)
                        )
                        out_tok = src.get("output_tokens", 0) or 0
                        conv_input_tokens += in_tok
                        conv_output_tokens += out_tok
                        conv_cache_read_tokens += cache_read

                        # Accumulate per-model nested usage dictionary. Rows can
                        # carry other metadata, such as the first system
                        # message's: those are no use of an unknown model.
                        if msg_model or cost or in_tok or out_tok:
                            target_model = msg_model or conv_model or "unknown"
                            if target_model not in models_usage:
                                models_usage[target_model] = {
                                    "cost": 0.0,
                                    "input_tokens": 0,
                                    "output_tokens": 0,
                                    "cache_read_tokens": 0,
                                }
                            mu = models_usage[target_model]
                            mu["cost"] += cost
                            mu["input_tokens"] += in_tok
                            mu["output_tokens"] += out_tok
                            mu["cache_read_tokens"] += cache_read
                except TypeError:
                    # Wrong-typed numbers in an otherwise valid row: skip its
                    # accounting rather than failing the scan.
                    pass
    return (
        len_msgs,
        conv_model,
        conv_cost,
        conv_input_tokens,
        conv_output_tokens,
        conv_cache_read_tokens,
        models_usage,
        last_msg_line,
    )


def _stat_key(path: Path) -> tuple[int, int, int, int] | None:
    """Return (mtime_ns, size, inode, mode) for cache invalidation, or None if absent."""
    try:
        st = path.stat()
    except OSError:
        return None
    return (st.st_mtime_ns, st.st_size, st.st_ino, st.st_mode)


def _workspace_link_key(conv_dir: Path) -> str | None:
    """Return the resolved target of a linked ``workspace``, or None if not a link.

    A manually linked ``<conv>/workspace`` is what ``@log`` resolves to, and
    retargeting it changes neither config.toml nor the conversation file, so the
    link target has to be part of the cache key.
    """
    link = conv_dir / "workspace"
    try:
        return os.path.realpath(link) if link.is_symlink() else None
    except (OSError, ValueError):
        return None


class _UncacheableMeta(Exception):
    """Carries a result built from a failed read so lru_cache does not store it."""

    def __init__(self, value: Any):
        super().__init__()
        self.value = value


# Cache detail=False metadata derived from a conversation's on-disk files
# (conversation.jsonl, config.toml, metadata.toml). Keyed on each file's
# (mtime_ns, size, inode, mode) so appends, atomic rewrites, and chmods
# invalidate even within a coarse filesystem mtime tick.
# Agent project config (gptme.toml) is resolved outside this cache via
# get_project_config's own stat-keyed cache.
@functools.lru_cache(maxsize=8192)
def _fast_meta_cached(
    conv_path: str,
    conv_key: tuple[int, int, int, int],
    cfg_key: tuple[int, int, int, int] | None,
    meta_key: tuple[int, int, int, int] | None,
    workspace_key: str | None,
) -> tuple[
    float | None,
    int,
    str,
    str,
    Path | None,
    str | None,
    float,
    int,
    int,
    int,
    tuple[tuple[str, tuple[tuple[str, Any], ...]], ...],
    str | None,
    str | None,
    bool,
    str | None,
    tuple[str, ...],
    int | None,
]:
    conv_fn = Path(conv_path)
    conv_dir = conv_fn.parent
    conv_id = conv_dir.name
    file_size = conv_key[1]
    from .manager import Log  # deferred: manager pulls message/tools/rich (~80 ms)

    log = Log.read_jsonl(conv_fn, limit=1)
    assert len(log) <= 1
    first_timestamp = log[0].timestamp.timestamp() if log else None

    if file_size <= _TAIL_BYTES:
        (
            len_msgs,
            conv_model,
            conv_cost,
            conv_input_tokens,
            conv_output_tokens,
            conv_cache_read_tokens,
            models_usage,
            last_msg_line,
        ) = _full_scan(conv_fn)
        models_usage_frozen = tuple(
            (k, tuple(v.items())) for k, v in models_usage.items()
        )
    else:
        len_msgs, conv_model, last_msg_line = _fast_scan_tail(conv_fn, file_size)
        conv_cost = 0.0
        conv_input_tokens = 0
        conv_output_tokens = 0
        conv_cache_read_tokens = 0
        models_usage_frozen = ()

    last_msg_role, last_msg_preview = (
        _parse_preview(last_msg_line) if last_msg_line else (None, None)
    )

    try:
        chat_config = ChatConfig.from_logdir(conv_dir, create_workspace=False)
    except ValueError as e:
        # One rejected config (e.g. a key from a newer gptme) must not hide
        # every other conversation from listings.
        logger.warning(f"Using default chat config for {conv_id}: {e}")
        chat_config = ChatConfig(workspace=conv_dir.resolve())
    display_name = chat_config.name or display_name_from_id(conv_id)
    # Both readers swallow read errors and return defaults. A transient failure
    # (e.g. a Windows sharing violation) must not be pinned under an unchanged
    # stat key, so such results are returned without being cached.
    # ChatConfig.from_logdir leaves _logdir unset when an existing config.toml
    # could not be loaded.
    read_failed = cfg_key is not None and chat_config._logdir is None
    try:
        user_meta = read_metadata(conv_dir, strict=True)
    except METADATA_READ_ERRORS:
        user_meta = ConversationMetadata()
        read_failed = True

    result = (
        first_timestamp,
        len_msgs,
        display_name,
        str(chat_config.workspace),
        chat_config.agent,
        conv_model,
        conv_cost,
        conv_input_tokens,
        conv_output_tokens,
        conv_cache_read_tokens,
        models_usage_frozen,
        last_msg_role,
        last_msg_preview,
        user_meta.starred,
        user_meta.description,
        tuple(user_meta.tags),
        user_meta.pinned_order,
    )
    if read_failed:
        raise _UncacheableMeta(result)
    return result


def _fast_meta(
    conv_path: str,
    conv_key: tuple[int, int, int, int],
    cfg_key: tuple[int, int, int, int] | None,
    meta_key: tuple[int, int, int, int] | None,
    workspace_key: str | None,
) -> Any:
    """Call _fast_meta_cached, returning uncacheable (failed-read) results uncached."""
    try:
        return _fast_meta_cached(conv_path, conv_key, cfg_key, meta_key, workspace_key)
    except _UncacheableMeta as e:
        return e.value


def _agent_fields(agent_path: Path | None) -> dict[str, Any]:
    """The ``ConversationMeta`` fields that come from the agent's own config."""
    config = get_project_config(agent_path, quiet=True) if agent_path else None
    agent = config.agent if config else None
    return {
        "agent_name": agent.name if agent else None,
        "agent_avatar": agent.avatar if agent else None,
        "agent_urls": agent.urls if agent else None,
    }


def _meta_from_file(
    conv_fn: Path, *, detail: bool = True, conv_stat: os.stat_result | None = None
) -> ConversationMeta:
    """Build ConversationMeta from a single conversation file path.

    Reads only that one file — no glob scan over other conversations.
    Used by get_conversations() and get_conversation_meta_direct().
    """
    conv_id = conv_fn.parent.name
    if conv_stat is None:
        conv_stat = conv_fn.stat()
    modified = conv_stat.st_mtime
    read_failed = False

    if not detail:
        conv_dir = conv_fn.parent
        conv_key = (
            conv_stat.st_mtime_ns,
            conv_stat.st_size,
            conv_stat.st_ino,
            conv_stat.st_mode,
        )
        try:
            fast_result = _fast_meta_cached(
                str(conv_fn),
                conv_key,
                _stat_key(conv_dir / "config.toml"),
                _stat_key(conv_dir / "metadata.toml"),
                _workspace_link_key(conv_dir),
            )
        except _UncacheableMeta as e:
            fast_result = e.value
            read_failed = True
        (
            first_timestamp_opt,
            len_msgs,
            display_name,
            workspace,
            agent_path,
            conv_model,
            conv_cost,
            conv_input_tokens,
            conv_output_tokens,
            conv_cache_read_tokens,
            models_usage_frozen,
            last_msg_role,
            last_msg_preview,
            starred,
            description,
            tags_tuple,
            pinned_order,
        ) = fast_result
        first_timestamp = (
            first_timestamp_opt if first_timestamp_opt is not None else modified
        )
        models_usage = {k: dict(v) for k, v in models_usage_frozen}
        tags = list(tags_tuple)
        n_branches = 1
    else:
        from .manager import Log  # deferred: manager pulls message/tools/rich (~80 ms)

        log = Log.read_jsonl(conv_fn, limit=1)
        (
            len_msgs,
            conv_model,
            conv_cost,
            conv_input_tokens,
            conv_output_tokens,
            conv_cache_read_tokens,
            models_usage,
            last_msg_line,
        ) = _full_scan(conv_fn)
        last_msg_role, last_msg_preview = (
            _parse_preview(last_msg_line) if last_msg_line else (None, None)
        )
        assert len(log) <= 1
        first_timestamp = log[0].timestamp.timestamp() if log else modified
        cfg_exists = _stat_key(conv_fn.parent / "config.toml") is not None
        # Try to get display name from ChatConfig, fallback to folder name
        try:
            chat_config = ChatConfig.from_logdir(conv_fn.parent, create_workspace=False)
        except ValueError as e:
            # One rejected config (e.g. a key from a newer gptme) must not hide
            # every other conversation from listings.
            logger.warning(f"Using default chat config for {conv_id}: {e}")
            chat_config = ChatConfig(workspace=conv_fn.parent.resolve())
            read_failed = True
        if cfg_exists and chat_config._logdir is None:
            read_failed = True
        display_name = chat_config.name or display_name_from_id(conv_id)
        workspace = str(chat_config.workspace)
        agent_path = chat_config.agent
        n_branches = 1 + len(list(conv_fn.parent.glob("branches/*.jsonl")))
        try:
            user_meta = read_metadata(conv_fn.parent, strict=True)
        except METADATA_READ_ERRORS:
            user_meta = ConversationMetadata()
            read_failed = True
        starred = user_meta.starred
        description = user_meta.description
        tags = user_meta.tags
        pinned_order = user_meta.pinned_order

    meta = ConversationMeta(
        id=conv_id,
        name=display_name,
        path=str(conv_fn),
        created=first_timestamp,
        modified=modified,
        messages=len_msgs,
        branches=n_branches,
        workspace=workspace,
        agent_path=str(agent_path) if agent_path else None,
        **_agent_fields(agent_path),
        model=conv_model,
        total_cost=conv_cost,
        total_input_tokens=conv_input_tokens,
        total_output_tokens=conv_output_tokens,
        total_cache_read_tokens=conv_cache_read_tokens,
        models_usage=models_usage,
        last_message_role=last_msg_role,
        last_message_preview=last_msg_preview,
        starred=starred,
        description=description,
        tags=tags,
        pinned_order=pinned_order,
    )
    if read_failed:
        # Signal to persistent-index callers not to pin a degraded fallback row.
        object.__setattr__(meta, "_uncacheable", True)
    return meta


def _conversation_dir(logs_dir: PurePath, conv_id: str) -> PurePath | None:
    """Return ``logs_dir / conv_id`` only if it is the direct child named ``conv_id``.

    Path-like ids ('x/', '../y') would resolve outside the single logs-dir
    child they claim to name, e.g. letting /delete remove arbitrary dirs.
    Joining also honours Windows drive prefixes ('D:x' replaces ``logs_dir``,
    'C:x' collapses to ``logs_dir / 'x'``), so the joined result is checked
    structurally as well.
    """
    from ..util.conversation_ids import is_valid_conversation_lookup

    # Lookup, not naming: an existing directory may legitimately contain '..'
    # in its name (e.g. 'draft..notes'), and the structural check below is what
    # keeps the join inside logs_dir.
    if not is_valid_conversation_lookup(conv_id):
        return None
    conv_dir = logs_dir / conv_id
    if conv_dir.parent != logs_dir or conv_dir.name != conv_id:
        return None
    return conv_dir


def get_conversation_meta_direct(
    conv_id: str,
    *,
    detail: bool = True,
    logs_dir: Path | None = None,
) -> ConversationMeta | None:
    """Get a single conversation's metadata by direct path lookup.

    Bypasses the full glob+stat scan used by get_conversations().  O(1) file
    access instead of O(N_conversations) — suitable for partial cache updates
    where only one conversation changed.

    Returns None when the conversation directory or JSONL file does not exist,
    or when ``conv_id`` is not a valid conversation id.
    """
    from ..util.conversation_ids import is_valid_conversation_lookup

    # Reject ids that cannot name a direct child before get_logs_dir(), which
    # may create directories (and raise) as a side effect; _conversation_dir()
    # still checks the join structurally. Naming rules are deliberately not
    # applied here: the TUI can create 'draft..notes', and a lookup must still
    # find the conversation it created.
    if not is_valid_conversation_lookup(conv_id):
        return None
    if logs_dir is None:
        logs_dir = get_logs_dir()
    conv_dir = _conversation_dir(logs_dir, conv_id)
    if conv_dir is None:
        return None
    conv_fn = Path(conv_dir) / "conversation.jsonl"
    if not conv_fn.exists():
        return None
    return _meta_from_file(conv_fn, detail=detail)


def iter_visible_rows_reversed(conv_id: str) -> Generator[dict[str, Any], None, None]:
    """Yield a conversation's visible log rows, newest first, from the log's end.

    System rows are included, unlike in ``ConversationMeta.last_message_role``.
    """
    conv_dir = _conversation_dir(get_logs_dir(), conv_id)
    if conv_dir is None:
        return
    path = Path(conv_dir) / "conversation.jsonl"
    if not path.is_file():
        return
    with open(path, "rb") as f:
        for line in _read_tail_lines(f, path.stat().st_size):
            try:
                row = json.loads(line)
            except ValueError:
                continue
            if isinstance(row, dict) and not row.get("hide"):
                yield row


def get_conversations(
    *, detail: bool = True, include_test: bool = True
) -> Generator[ConversationMeta, None, None]:
    """Returns all conversations.

    Args:
        detail: If True (default), performs a full JSONL scan to compute exact
            costs, token counts, and model info. If False, reads only the tail
            of each file for a faster scan — suitable for list/search endpoints
            where cost/token aggregates are not displayed.
        include_test: If True (default), includes test/eval conversations.
            If False, skips them before scanning any files or loading
            per-conversation config.
    """
    if _conversation_files is _default_conversation_files:
        logs_dir = get_logs_dir()
        scanned = _scan_conversation_files(include_test=include_test, logs_dir=logs_dir)
        yield from _iter_metas_with_cache(logs_dir, scanned, detail=detail)
        return

    for conv_fn in _conversation_files():
        if not include_test and is_test_conversation_id(conv_fn.parent.name):
            continue
        meta = _read_meta_or_skip(conv_fn, detail=detail)
        if meta is not None:
            yield meta


def _read_meta_or_skip(
    conv_fn: Path, *, detail: bool, conv_stat: os.stat_result | None = None
) -> ConversationMeta | None:
    try:
        return _meta_from_file(conv_fn, detail=detail, conv_stat=conv_stat)
    except FileNotFoundError:
        # Deleted by another process after the directory scan.
        return None
    except OSError as e:
        # One unreadable entry (mode 000, root-owned 0600, or a directory
        # named conversation.jsonl) must not take the whole listing down.
        logger.warning("Skipping unreadable conversation %s: %s", conv_fn, e)
        return None


def _iter_metas_with_cache(
    logs_dir: Path,
    scanned: list[tuple[Path, os.stat_result]],
    *,
    detail: bool,
) -> Generator[ConversationMeta, None, None]:
    """Yield ConversationMeta for ``scanned``, batching persistent-index reads.

    Lazy: a caller that stops early (``list_conversations``) only builds the
    metadata it consumed. Unreadable entries are skipped, never cut the page.
    """
    conv_index.clean_up_once(logs_dir)
    batch_size = 64
    pending: list[tuple[str, ConversationMeta]] = []
    try:
        idx = 0
        while idx < len(scanned):
            batch = scanned[idx : idx + batch_size]
            idx += len(batch)
            batch_size = 256
            cached = conv_index.get_cached_metas(logs_dir, batch, detail=detail)
            for conv_fn, st in batch:
                meta = cached.get(conv_fn.parent.name)
                if meta is None:
                    sig = conv_index.meta_signature(conv_fn.parent, st, detail=detail)
                    meta = _read_meta_or_skip(conv_fn, detail=detail, conv_stat=st)
                    if meta is None:
                        continue
                    if not getattr(meta, "_uncacheable", False):
                        pending.append((sig, meta))
                yield meta
            if len(pending) >= 256:
                conv_index.put_cached_metas(logs_dir, pending, detail=detail)
                pending = []
    finally:
        if pending:
            conv_index.put_cached_metas(logs_dir, pending, detail=detail)


_default_get_conversations = get_conversations


def get_user_conversations(
    *, detail: bool = True
) -> Generator[ConversationMeta, None, None]:
    """Returns all user conversations, excluding ones used for testing, evals, etc."""
    yield from get_conversations(detail=detail, include_test=False)


_default_get_user_conversations = get_user_conversations


def list_conversations(
    limit: int = 20,
    include_test: bool = False,
    *,
    detail: bool = True,
) -> list[ConversationMeta]:
    """
    List conversations with a limit.

    Args:
        limit: Maximum number of conversations to return
        include_test: Whether to include test conversations
        detail: If True, performs full JSONL scan for costs/tokens.
            If False, uses fast tail-only scan.
    """
    conversation_iter = get_conversations(detail=detail, include_test=include_test)
    # islice() raises ValueError when the stop value is negative OR greater than
    # sys.maxsize, so clamp into the valid [0, sys.maxsize] range. A negative
    # limit yields an empty result, and an over-large limit (e.g. ?limit=10**30
    # or `chats list --limit 999...`) returns everything instead of crashing.
    # The CLI rejects negatives earlier, but this also guards non-CLI callers
    # (webui/server) and over-large values that pass the CLI's IntRange(min=1).
    return list(islice(conversation_iter, min(max(limit, 0), sys.maxsize)))


def get_conversation_by_id(
    conv_id: str, *, detail: bool = True
) -> ConversationMeta | None:
    """Get a conversation by its ID.

    Uses direct path lookup (O(1) file access) rather than scanning all
    conversations.

    Args:
        conv_id: The conversation ID to find

    Returns:
        ConversationMeta if found, None otherwise
    """
    return get_conversation_meta_direct(conv_id, detail=detail)


def rename_conversation(conv_id: str, new_name: str) -> bool:
    """
    Rename a conversation by updating its display name in the chat config.

    Args:
        conv_id: The conversation ID to rename
        new_name: The new display name for the conversation

    Returns:
        True if renamed successfully, False if not found
    """
    conv = get_conversation_by_id(conv_id)
    if conv is None:
        return False

    conv_path = Path(conv.path)
    conv_dir = conv_path.parent
    config_path = conv_dir / "config.toml"

    # Share the auto-namer's lock so its compare-and-save cannot overwrite a
    # user rename. Update only the name field: ChatConfig.save() also manages
    # workspace symlinks, which is unwanted for legacy conversations.
    with chat_config_lock(conv_dir):
        if config_path.exists():
            # Same UTF-8-first reader as ChatConfig: the platform default codec
            # would misread the UTF-8 this function writes on a legacy locale.
            config_data = tomlkit.loads(_read_config_text(config_path))
        else:
            config_data = tomlkit.document()
            # Without a config the workspace is <logdir>/workspace. A config
            # lacking the key would fall back to the logdir itself (gptme#5993).
            config_data.add("chat", tomlkit.table())
            config_data["chat"]["workspace"] = "@log"

        if "chat" not in config_data:
            config_data.add("chat", tomlkit.table())
        chat_section = config_data["chat"]
        assert isinstance(chat_section, dict)
        chat_section["name"] = new_name

        # Keep the original bytes if the read above had to guess the codec.
        _back_up_before_reencoding(config_path)
        # Replace atomically (like ChatConfig.save): a failure mid-dump must
        # not truncate the workspace/model/agent settings already on disk.
        # Write through a symlink to its target, and keep ownership and mode
        # (mkstemp creates 0600).
        target = config_path.resolve()
        try:
            info: os.stat_result | None = target.stat()
        except FileNotFoundError:
            info = None
        fd, tmp_name = tempfile.mkstemp(
            dir=target.parent, prefix=".config.", suffix=".toml.tmp"
        )
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                if info is not None and os.name == "posix":
                    staged = os.fstat(f.fileno())
                    if (staged.st_uid, staged.st_gid) != (info.st_uid, info.st_gid):
                        # Fail before writing private contents if ownership
                        # cannot be retained on the replacement inode.
                        os.fchown(f.fileno(), info.st_uid, info.st_gid)
                tomlkit.dump(config_data, f)
                f.flush()
                os.fsync(f.fileno())
            if info is not None:
                # A new inode can inherit a directory's default ACL even though
                # the original config has no ACL. Do not activate those grants
                # when restoring its group mode. Propagate preservation errors
                # rather than publish a more permissive replacement.
                if sys.platform == "linux":
                    try:
                        acl = os.getxattr(target, "system.posix_acl_access")
                    except OSError as exc:
                        if exc.errno not in (errno.ENODATA, errno.ENOTSUP):
                            raise
                        acl = None
                    if acl is not None:
                        os.setxattr(tmp_name, "system.posix_acl_access", acl)
                    else:
                        try:
                            os.removexattr(tmp_name, "system.posix_acl_access")
                        except OSError as exc:
                            if exc.errno not in (errno.ENODATA, errno.ENOTSUP):
                                raise
                os.chmod(tmp_name, stat.S_IMODE(info.st_mode))
            os.replace(tmp_name, target)
        finally:
            with suppress(FileNotFoundError):
                os.unlink(tmp_name)

    return True


def remove_conversation_dir(conv_dir: Path) -> None:
    """Remove a conversation directory; a symlinked one loses only the link.

    ``shutil.rmtree`` refuses symlinks, and the link target may be shared
    storage that is not ours to delete. Older forks that link into the
    conversation's workspace get their own copy first.
    """
    # Listing conversations must not load gptme.message, which .fork needs.
    from .fork import detach_linked_forks

    detach_linked_forks(conv_dir)
    if conv_dir.is_symlink():
        conv_dir.unlink()
    else:
        shutil.rmtree(conv_dir)
    conv_index.forget_conversation(conv_dir)


def delete_conversation(conv_id: str) -> bool:
    """
    Delete a conversation by its ID.

    Args:
        conv_id: The conversation ID to delete

    Returns:
        True if deleted successfully, False if not found

    Raises:
        PermissionError: If the conversation directory cannot be deleted
    """
    conv = get_conversation_by_id(conv_id)
    if conv is None:
        return False

    # Get the conversation directory (parent of conversation.jsonl)
    conv_path = Path(conv.path)
    conv_dir = conv_path.parent

    from ..util.cost_tracker import CostTracker, session_id_for_logdir  # fmt: skip

    cost_session_id = session_id_for_logdir(conv_dir)
    # Delete the entire conversation directory
    remove_conversation_dir(conv_dir)
    CostTracker.end_session(cost_session_id)
    return True
