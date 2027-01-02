"""LLM-powered conversation summarization (resume generation).

Creates structured summaries of conversations using LLM, extracts
context files, and manages conversation resumption.
"""

import codecs
import errno
import logging
import os
import re
from collections import Counter
from collections.abc import Callable, Generator
from contextlib import AbstractContextManager, nullcontext
from pathlib import Path
from typing import TYPE_CHECKING, Any

from ... import llm
from ...credentials import get_credentials_dir
from ...dirs import get_config_dir
from ...guards.secret_path import GPTME_LOGIN_DIRS, GPTME_LOGIN_FILES
from ...llm.models import get_default_model
from ...logmanager import Log, prepare_messages
from ...logmanager.manager import _merge_consecutive_messages
from ...message import Message, MessageMetadata, len_tokens
from ...tools import ToolSpec, ToolUse, get_native_tools, get_tool_format, has_tool
from ...util.context import md_codeblock
from ...util.context_budget import get_context_budget
from ...util.context_measurement import measure_context_tokens
from ...util.interrupt import hold_thread_interrupt
from ...util.master_context import is_tool_result_message
from ...util.reduce import limit_log
from .decision import TRIM_TARGET_RATIO

if TYPE_CHECKING:
    from ...logmanager import LogManager

# Default keep_recent window — last N tokens of history kept verbatim after checkpoint
_DEFAULT_KEEP_RECENT_TOKENS = 20_000
_RESULT_STUBS_PREFIX = (
    "Tool results dropped from the active context remain in the lossless master log."
)

_RESULT_STUBS_RECALL = "Recall one by its stable ID:"
_RESULT_STUBS_NO_RECALL = (
    "The recall tool is not loaded. Ask the user to enable it with "
    "/tools load recall before requesting saved output."
)
_LEGACY_RESULT_STUBS_RE = re.compile(
    rf"{re.escape(_RESULT_STUBS_PREFIX)} "
    rf"(?:{re.escape(_RESULT_STUBS_RECALL)}|{re.escape(_RESULT_STUBS_NO_RECALL)})"
    r"(?:\n\[result #\d+, [\d,]+ tokens\](?: — recall_result\(\d+\))?)+\s*"
)

# Intro line of a compacted view. It precedes the checkpoint message, so a
# later re-compaction can recognise the earlier checkpoint in the log.
_CHECKPOINT_INTRO_PREFIX = "Previous conversation resumed from"
_CHECKPOINT_INTRO_RE = re.compile(
    rf"^{re.escape(_CHECKPOINT_INTRO_PREFIX)} .+:$", re.DOTALL
)
_CONTEXT_FILE_PREFIX = "Context file `"
# The fence length varies: md_codeblock grows it past any backtick run in the
# content, so match the closing fence by backreference.
_CONTEXT_FILE_RE = re.compile(
    rf"^{re.escape(_CONTEXT_FILE_PREFIX)}[^`\n]+`:\n(`{{3,}})[^\n]*\n.*\n\1$",
    re.DOTALL,
)
_COMPACTION_ARTIFACT_META = "compaction_artifact"
_COMPACTION_INTRO = "intro"
_COMPACTION_CONTEXT_FILE = "context_file"

logger = logging.getLogger(__name__)


def build_checkpoint_prompt(
    compact_instructions: str | None = None,
    *,
    tool_capable: bool = False,
) -> str:
    """Build the structured checkpoint request used by both compaction paths."""
    prompt = """Context budget has been reached — produce a structured checkpoint before history is compacted.

Write a concise checkpoint with these sections:

## Objective
One sentence: what is this conversation trying to accomplish?

## Key Decisions
Bullet list of important decisions or constraints already established.

## Current State
What has been completed; what is in progress; what blockers exist.

## Open Items
Numbered list of remaining work, in priority order.

## Context Files
Files that must be reloaded to continue effectively. Format:
- `path/to/file.py` — reason this file is needed
- `docs/spec.md` — contains the specification being implemented

Focus on files that are actively referenced or modified. Omit files that are
only mentioned in passing.
"""
    if tool_capable:
        prompt += """

Before writing the checkpoint, use your available tools now to persist any
important state that is not durable yet. Only claim a write happened if the
tool result confirms it. When the durable writes are complete, respond with
the structured checkpoint and no further tool calls.
"""
    if compact_instructions:
        prompt += f"\n\nAdditional instructions:\n{compact_instructions}"
    return prompt


def _checkpoint_fits(messages: list[Message], model: Any) -> bool:
    """Request fit is independent of the operator's compaction trigger budget.

    Must never accept more than ``get_request_input_limit`` allows, or
    ``limit_log`` would trim the history before the checkpoint sees it.
    """
    from ...config import get_config

    cfg = get_config()
    requested = cfg.chat.max_tokens if cfg.chat is not None else None
    output = llm._resolve_max_tokens(model.full, requested) or 8192
    return len_tokens(messages, model.model) + output + 1000 <= model.context


def _parse_context_files(content: str) -> list[str]:
    """
    Parse file paths from the LLM-generated resume.

    Looks for a "Context Files" or "Files to Include" section and extracts
    file paths that start with / or ./ or are relative paths.

    Args:
        content: The LLM-generated resume content

    Returns:
        List of file paths found in the response
    """
    file_paths: list[str] = []

    # Find the Context Files section (case-insensitive)
    # Look for patterns like "## Context Files" or "### Files to Include"
    context_section_pattern = r"(?:#{1,4}\s*(?:Context Files|Files to Include|Recommended Files|Key Files)[^\n]*\n)([\s\S]*?)(?=\n#{1,4}\s|\Z)"
    match = re.search(context_section_pattern, content, re.IGNORECASE)

    if match:
        section_content = match.group(1)
    else:
        # If no explicit section, scan the whole content
        section_content = content

    # Extract file paths from markdown list items
    # Matches: - `/path/to/file.py` or - `./relative/path.md` or - path/to/file.txt
    # Also matches: - `/path/to/file.py` - description
    path_patterns = [
        # Backtick-wrapped paths: - `path/to/file`
        r"[-*]\s*`([^`]+)`",
        # Paths starting with / or ./ or ~/
        r"[-*]\s*([/~.][\w./\-]+(?:\.\w+)?)",
        # Relative paths without leading dot (common patterns)
        r"[-*]\s*((?:src|docs|tests|config|scripts|tasks|journal|knowledge|lessons)/[\w./\-]+(?:\.\w+)?)",
    ]

    for pattern in path_patterns:
        matches = re.findall(pattern, section_content)
        for m in matches:
            path = m.strip()
            # Filter out common false positives
            if path and not path.startswith("http") and not path.startswith("#"):
                # Normalize path
                path = path.removeprefix("./")
                file_paths.append(path)

    # Remove duplicates while preserving order
    seen = set()
    unique_paths = []
    for p in file_paths:
        if p not in seen:
            seen.add(p)
            unique_paths.append(p)

    return unique_paths


_SECRET_DIR_PARTS = frozenset(
    {".ssh", ".gnupg", ".pgp", ".aws", ".azure", ".kube", ".docker"}
)
# Credential directories under ``.config``.
_SECRET_CONFIG_DIRS = frozenset({"secrets", "gh", "gcloud", "gptme"})
_SECRET_FILE_NAMES = frozenset(
    {
        ".envrc",
        ".netrc",
        ".git-credentials",
        ".pgpass",
        ".npmrc",
        ".pypirc",
        "id_rsa",
        "id_dsa",
        "id_ecdsa",
        "id_ed25519",
    }
)
_SECRET_SUFFIXES = (".pem", ".key", ".p12", ".pfx", ".pkcs12", ".keystore")
_ENV_TEMPLATE_SUFFIXES = (".example", ".sample", ".template", ".dist")


def _is_secret_bearing_path(path: Path) -> bool:
    """True for files that hold credentials (dotenv, rc and key files, key dirs).

    Resume re-injects context files verbatim into the next prompt, so a model
    that merely inspected ``secrets/posthog.env`` would otherwise ship every
    value in it to the provider and into the saved log.
    """
    parts = tuple(part.lower() for part in path.parts)
    if _SECRET_DIR_PARTS.intersection(parts) or any(
        a == ".config" and b in _SECRET_CONFIG_DIRS for a, b in zip(parts, parts[1:])
    ):
        return True
    name = path.name.lower()
    # Git's plaintext credential store can live under any XDG_CONFIG_HOME.
    # Keep ordinary git/config readable rather than excluding the whole dir.
    if parts[-2:] == ("git", "credentials"):
        return True
    if name in _SECRET_FILE_NAMES or name.endswith(_SECRET_SUFFIXES):
        return True
    if name.endswith(_ENV_TEMPLATE_SUFFIXES):
        return False
    return name == ".env" or ".env." in name or name.endswith(".env")


# Secret holders inside gptme's config dir: provider keys, ``[env]`` keys,
# subscription OAuth tokens and MCP OAuth tokens.
_CONFIG_SECRET_FILES = frozenset(GPTME_LOGIN_FILES)
_CONFIG_SECRET_DIRS = frozenset(GPTME_LOGIN_DIRS)


def _is_config_secret_name(filename: str) -> bool:
    """Known secret files and their backups, including editor tilde/swap files."""
    filename = filename.lower().removeprefix(".")
    return any(
        filename in (name, name + "~") or filename.startswith(name + ".")
        for name in _CONFIG_SECRET_FILES
    )


def _gptme_config_dirs() -> list[Path]:
    """gptme's resolved config/credential directories, wherever XDG puts them.

    Uses the credential writer's own path helper, plus its legacy location:
    older versions accepted empty/relative ``XDG_CONFIG_HOME`` values and
    could leave secrets in a cwd-relative store without a ``.config`` part.
    """
    legacy_dir = (
        Path(os.environ.get("XDG_CONFIG_HOME", Path.home() / ".config")) / "gptme"
    )
    dirs = []
    for d in (get_config_dir(), get_credentials_dir(), legacy_dir):
        try:
            dirs.append(d.resolve())
        except (OSError, RuntimeError):
            continue
    return dirs


def _is_config_secret(path: Path, config_dirs: list[Path]) -> bool:
    """Protect dedicated stores in full, and known secrets in cwd's source tree.

    Older credential writers used ``./gptme`` for empty XDG_CONFIG_HOME. Do not
    suppress that entire source tree, but include config backups and cloud auth
    alongside provider/OAuth credentials. Compare components case-insensitively
    (conservatively even on Linux), and protect secret symlinks' backing paths.
    """

    def parts(p: Path) -> tuple[str, ...]:
        return tuple(part.lower() for part in p.parts)

    def resolved_parts(p: Path) -> tuple[str, ...]:
        try:
            return parts(p.resolve())
        except RuntimeError:
            # Path.resolve raises RuntimeError for loops on Python < 3.13.
            return ()
        except OSError as e:
            if e.errno == errno.ELOOP:
                return ()
            raise

    path_parts = parts(path)
    for d in config_dirs:
        dir_parts = parts(d)
        if path_parts[: len(dir_parts)] == dir_parts:
            # Only consider the source-tree exception for a matching store.
            # This is deliberately process-relative, like the legacy writer,
            # not relative to the conversation's workspace.
            try:
                source_parts = parts((Path.cwd() / "gptme").resolve())
            except (OSError, RuntimeError):
                # No safe source-tree exception: protect the store in full.
                return True
            if dir_parts != source_parts:
                return True
            relative = path_parts[len(dir_parts) :]
            if relative and relative[0] in _CONFIG_SECRET_DIRS:
                return True
            if len(relative) == 1 and _is_config_secret_name(relative[0]):
                return True

        # A credential writer follows symlinks. Reject a direct suggestion of
        # the target too, even if it lives outside the config directory.
        try:
            secret_paths = [d / name for name in _CONFIG_SECRET_FILES]
            secret_paths.extend(
                p for p in d.glob("*") if _is_config_secret_name(p.name)
            )
            if any(path_parts == resolved_parts(p) for p in secret_paths):
                return True
            for name in _CONFIG_SECRET_DIRS:
                token_dir = d / name
                # rglob does not follow directory symlinks. Check each entry's
                # target too: individual OAuth files (and subdirectories) may
                # link outside the store even when token_dir itself does not.
                for entry in (token_dir, *token_dir.rglob("*")):
                    target_parts = resolved_parts(entry)
                    if target_parts and path_parts[: len(target_parts)] == target_parts:
                        return True
        except (OSError, RuntimeError):
            # An unreadable or looping store cannot be classified safely.
            return True
    return False


def _load_context_files(
    file_paths: list[str],
    workspace: Path | None = None,
    max_tokens_per_file: int = 2000,
) -> list[tuple[str, str]]:
    """
    Load contents of specified files that exist inside the workspace.

    Absolute and ``~/`` paths are resolved, then rejected unless they stay
    inside ``workspace``. This is load-bearing now that autocompact's
    LLM-powered summarize branch can run without an explicit tool allowlist:
    untrusted conversation content must not be able to name ``~/.ssh/id_rsa``
    and have its contents inserted into the compacted log.

    Args:
        file_paths: List of file paths to load
        workspace: Workspace directory for resolving relative paths
        max_tokens_per_file: Maximum tokens to include per file

    Returns:
        List of (path, content) tuples for files that exist and are readable
    """
    loaded_files: list[tuple[str, str]] = []
    workspace_path = (workspace or Path.cwd()).resolve()
    config_dirs = _gptme_config_dirs()

    for file_path in file_paths:
        # Resolve path. Absolute and ~/ suggestions are allowed only when the
        # resolved file stays inside the workspace — the summarizer output is
        # model-generated and must not become a local-file exfil path.
        if file_path.startswith("~"):
            candidate = Path(file_path).expanduser()
        elif file_path.startswith("/"):
            candidate = Path(file_path)
        else:
            candidate = workspace_path / file_path

        try:
            full_path = candidate.resolve()
        except (OSError, RuntimeError) as e:
            logger.warning(f"Could not resolve context file {file_path}: {e}")
            continue

        if not full_path.is_relative_to(workspace_path):
            logger.warning(
                "Skipping context file outside workspace: %s (resolved to %s)",
                file_path,
                full_path,
            )
            continue

        if (
            _is_secret_bearing_path(candidate)
            or _is_secret_bearing_path(full_path)
            or _is_config_secret(candidate, config_dirs)
            or _is_config_secret(full_path, config_dirs)
        ):
            logger.warning("Skipping credential-bearing context file: %s", file_path)
            continue

        try:
            if full_path.exists() and full_path.is_file():
                with full_path.open("rb") as f:
                    start = f.read(8192)
                encoding = "utf-8"
                # UTF-32 first: its little-endian mark starts with UTF-16's.
                if start.startswith((codecs.BOM_UTF32_LE, codecs.BOM_UTF32_BE)):
                    encoding = "utf-32"
                elif start.startswith((codecs.BOM_UTF16_LE, codecs.BOM_UTF16_BE)):
                    encoding = "utf-16"
                elif b"\0" in start:
                    logger.info("Skipping binary context file: %s", file_path)
                    continue
                content = full_path.read_text(encoding=encoding, errors="replace")

                # Truncate if too long
                tokens = len_tokens(content, "gpt-4")
                if tokens > max_tokens_per_file:
                    # Simple truncation with note
                    lines = content.split("\n")
                    truncated_lines = []
                    current_tokens = 0
                    for line in lines:
                        line_tokens = len_tokens(line, "gpt-4")
                        if current_tokens + line_tokens > max_tokens_per_file - 50:
                            if line_tokens > max_tokens_per_file - 50:
                                # No limit would fit this line whole (minified
                                # code, one-line JSON): keep its beginning.
                                line = _fit_prefix(
                                    line,
                                    max_tokens_per_file - 50 - current_tokens,
                                    "gpt-4",
                                )
                                truncated_lines.append(line)
                                current_tokens += len_tokens(line, "gpt-4")
                            truncated_lines.append(
                                f"\n... (truncated, {tokens - current_tokens} tokens remaining)"
                            )
                            break
                        truncated_lines.append(line)
                        current_tokens += line_tokens
                    content = "\n".join(truncated_lines)

                loaded_files.append((str(file_path), content))
                logger.info(
                    f"Loaded context file: {file_path} ({len_tokens(content, 'gpt-4')} tokens)"
                )
        except Exception as e:
            logger.warning(f"Could not load context file {file_path}: {e}")

    return loaded_files


def _logfile_snapshot(path: Path) -> tuple[int, int] | None:
    """Size + mtime of the conversation log, for detecting concurrent appends."""
    try:
        stat = path.stat()
    except OSError:
        return None
    return (stat.st_size, stat.st_mtime_ns)


SUMMARY_MAX_OUTPUT_TOKENS = 8192
"""Cap on the summary the model may write; a resume is a digest, not a transcript."""

SUMMARY_MAX_TOOL_OUTPUT_TOKENS = 2000
"""Per-message cap on tool-result (``system`` role) content sent to the summarizer."""

SUMMARY_MIN_CLIP_TOKENS = 200
"""Smallest partial message worth sending; below this a message is dropped whole."""

_SUMMARY_PROMPT_OVERHEAD_TOKENS = 4000
"""Reserved for provider-side framing around the summarizer request."""

_OMISSION_MARKER_RESERVE_TOKENS = 64
"""Reserved for the "[N older messages omitted]" note when messages are dropped."""

_OMITTED_SUMMARY_FRACTION = 4
"""On overflow, 1/N of the summarizer body budget holds a chunked summary of the
messages that do not fit, instead of dropping them unseen."""

_MAX_SUMMARY_CHUNKS = 8
"""Upper bound on fresh-context chunk requests per compaction (newest kept)."""

_CHUNK_SUMMARY_PROMPT = (
    "The messages above are an older part of a long conversation that no longer "
    "fits in a single summarization request. Summarize them for a later "
    "checkpoint: the user's requests and requirements, decisions made, files and "
    "commands touched, results, errors, and anything left unresolved. Be concise "
    "and factual; do not invent details."
)


def _clip_middle(content: str, max_tokens: int, model: str) -> str:
    """Keep the head and tail of ``content`` so the result fits ``max_tokens``.

    The first estimate slices by character count using the full message's token
    density, but density varies across the message and the omission marker has
    its own cost. The *assembled* string is recounted and shrunk until it fits.
    """
    if max_tokens <= 0:
        return content
    total = len_tokens(content, model)
    if total <= max_tokens:
        return content

    def assemble(keep: int) -> str:
        keep = min(keep, len(content))
        head_chars = keep * 2 // 3
        tail_chars = keep - head_chars
        omitted = max(len(content) - keep, 0)
        marker = f"\n[... {omitted} characters omitted ...]\n"
        return f"{content[:head_chars]}{marker}{content[-tail_chars:]}"

    keep = max(int(len(content) * max_tokens / total) - 32, 1)
    clipped = assemble(keep)
    for _ in range(8):
        used = len_tokens(clipped, model)
        if used <= max_tokens:
            return clipped
        if keep <= 1:
            break
        keep = max(min(int(keep * max_tokens / used), keep - 1), 1)
        clipped = assemble(keep)

    # Pathologically dense content can still exceed the cap (the marker itself
    # costs tokens). Fall back to a hard prefix, halving until it fits.
    if len_tokens(clipped, model) > max_tokens:
        cut = max(len(content) * max_tokens // max(total, 1), 1)
        while cut > 1 and len_tokens(content[:cut], model) > max_tokens:
            cut //= 2
        clipped = content[:cut]
    if len_tokens(clipped, model) > max_tokens:
        # A single character can still exceed a sub-token cap (emoji/dense
        # scripts cost >1 token per character). An empty string always fits;
        # never return content that breaks the documented cap contract.
        clipped = ""
    return clipped


def _clip_messages_to_budget(
    msgs: list[Message], budget: int, model: str
) -> list[Message]:
    """Clip messages so their combined content fits ``budget`` tokens.

    ``_clip_middle`` guarantees each result is within the cap it is given, but
    the caps have to be divided so their *sum* cannot exceed ``budget``. A pure
    proportional split can overrun by a token per message from integer rounding
    (and the ``max(..., 1)`` floor), which is enough to starve the conversation
    below when the whole window is already reserved for the system prompt. The
    running remainder below keeps the sum within ``budget``. When a message's
    share is smaller than its omission marker (a one-token cap still costs the
    marker's tokens), the content is dropped rather than overrun the budget.
    """
    if not msgs:
        return msgs
    total = len_tokens(msgs, model)
    if total <= budget:
        return msgs
    out: list[Message] = []
    remaining = budget
    for index, m in enumerate(msgs):
        tokens = len_tokens(m.content, model)
        if remaining <= 0:
            # No room left for this message; drop its content, not the message.
            out.append(m.replace(content=""))
            continue
        share = (
            remaining
            if index == len(msgs) - 1
            else min(max(int(budget * tokens / total), 1), remaining)
        )
        clipped = m.replace(content=_clip_middle(m.content, share, model))
        used = len_tokens(clipped.content, model)
        # Defensive: if the clip overshot its cap on pathological density,
        # halve the cap until the result fits the share.
        while used > share and share > 1:
            share //= 2
            clipped = m.replace(content=_clip_middle(m.content, share, model))
            used = len_tokens(clipped.content, model)
        if used > share:
            # _clip_middle cannot go below the cost of its omission marker, so a
            # one-token share still overshoots. Drop the content rather than
            # overrun the budget the caller relies on.
            clipped = m.replace(content="")
            used = 0
        out.append(clipped)
        remaining -= used
    return out


def _compaction_artifact_kind(msg: Message) -> str | None:
    if msg.role != "system":
        return None
    if msg.metadata:
        value = msg.metadata.get(_COMPACTION_ARTIFACT_META)
        if isinstance(value, str):
            return value
    # Compatibility for views written before compaction provenance was stored.
    if _CHECKPOINT_INTRO_RE.fullmatch(msg.content) is not None:
        return _COMPACTION_INTRO
    return None


def _is_result_stubs_message(msg: Message) -> bool:
    """True for system messages that are LLM result stubs catalogs."""
    if msg.role != "system":
        return False
    if msg.metadata and msg.metadata.get("result_stubs"):
        return True
    # Views written before catalogs were tagged. Match the whole generated
    # shape, not the first sentence: tool output can quote that sentence. A
    # message with a call_id is always a tool result, and dropping it would
    # orphan its call.
    return (
        not msg.call_id and _LEGACY_RESULT_STUBS_RE.fullmatch(msg.content) is not None
    )


def _is_compaction_artifact(msg: Message) -> bool:
    """True for system messages known to be emitted around a checkpoint."""
    return _compaction_artifact_kind(msg) is not None


def _find_previous_checkpoint_index(msgs: list[Message]) -> int | None:
    """Index of the most recent checkpoint left by an earlier compaction, if any."""
    for i in range(len(msgs) - 2, -1, -1):
        intro = msgs[i]
        checkpoint = msgs[i + 1]
        if (
            _compaction_artifact_kind(intro) == _COMPACTION_INTRO
            and checkpoint.role == "assistant"
            and (
                intro.metadata is not None
                and intro.metadata.get(_COMPACTION_ARTIFACT_META) == _COMPACTION_INTRO
                or re.search(r"(?m)^## Objective\s*$", checkpoint.content) is not None
            )
        ):
            return i + 1
    return None


def _bound_summarize_input(
    msgs: list[Message],
    model: str,
    context_window: int | None,
    keep_head: int = 0,
    extra_reserve_tokens: int = 0,
    pinned: Message | None = None,
    summarize_omitted: Callable[[list[Message], int], str | None] | None = None,
) -> list[Message]:
    """Bound the summarizer request so summarizing an oversized log cannot itself overflow.

    - The first ``keep_head`` messages (original system prompt) are kept
      verbatim when they fit the window; if the system prompt alone exceeds the
      window it is clipped to half the budget so the newest conversation
      messages still fit alongside it.
    - Tool-result messages (``system`` role after the head) are clipped to
      ``SUMMARY_MAX_TOOL_OUTPUT_TOKENS`` each, keeping head and tail. User and
      assistant messages keep their content: a long user request carries
      requirements the resume must not silently discard.
    - If the total still exceeds the window (minus the output cap, framing, and
      ``extra_reserve_tokens`` — the caller's summarizer prompt), the oldest
      messages are dropped and the oldest surviving message is clipped if it
      only partly fits, so the final request is guaranteed to be within budget.
    - ``pinned`` (a previous checkpoint, matched by content) is never dropped
      for budget: it is the oldest surviving message, so without the pin it
      would be the first thing a re-compaction loses. It is bounded separately
      so it cannot truncate the original system prefix, while retaining its
      chronological position among the other messages.
    - ``summarize_omitted(messages, max_tokens)`` is the chunked fallback for
      the overflow case. When the body does not fit, a fraction of the body
      budget is reserved and the messages that would be dropped are passed to
      it; its text replaces the bare omission marker. If it returns nothing,
      the bare marker is used, so a failed fallback only costs the reserve.
    """
    head = msgs[:keep_head]
    body_start = keep_head
    pin_at: int | None = None
    if pinned is not None and context_window:
        # Match by content: prepare_messages copies and merges messages.
        pin_at = next(
            (
                i
                for i, m in enumerate(msgs[keep_head:], keep_head)
                if m.role == pinned.role and m.content == pinned.content
            ),
            None,
        )
        if pin_at is None:
            # prepare_messages may have merged the checkpoint with the next
            # assistant message. Split that known prefix back out instead of
            # reinserting a duplicate copy of the checkpoint.
            merged_prefix = f"{pinned.content}\n\n"
            merged_at = next(
                (
                    i
                    for i, m in enumerate(msgs[keep_head:], keep_head)
                    if m.role == pinned.role and m.content.startswith(merged_prefix)
                ),
                None,
            )
            if merged_at is not None:
                remainder = msgs[merged_at].replace(
                    content=msgs[merged_at].content[len(merged_prefix) :]
                )
                msgs = msgs[:merged_at] + [pinned, remainder] + msgs[merged_at + 1 :]
                pin_at = merged_at
            else:
                # prepare_messages may already have dropped it (oversized log).
                msgs = msgs[:keep_head] + [pinned] + msgs[keep_head:]
                pin_at = keep_head
        assert pin_at is not None
    body = [
        m.replace(
            content=_clip_middle(m.content, SUMMARY_MAX_TOOL_OUTPUT_TOKENS, model)
        )
        if m.role == "system"
        and len_tokens(m.content, model) > SUMMARY_MAX_TOOL_OUTPUT_TOKENS
        else m
        for m in msgs[body_start:]
    ]
    if not context_window:
        return head + body

    pin_body_at = pin_at - body_start if pin_at is not None else None
    if pin_body_at is not None:
        body = body[:pin_body_at] + body[pin_body_at + 1 :]

    budget = (
        context_window
        - SUMMARY_MAX_OUTPUT_TOKENS
        - _SUMMARY_PROMPT_OVERHEAD_TOKENS
        - extra_reserve_tokens
    )
    head_tokens = len_tokens(head, model)
    if head_tokens > budget:
        # The system prompt alone exceeds the summarizer window. Clip it to
        # half the budget in place — keeping it verbatim would send a request
        # that cannot be summarized at all — and leave the other half for the
        # newest conversation messages. ``budget`` already excludes the output
        # cap, provider framing, and the caller's summarizer prompt, so the
        # clipped head plus that prompt still fits the window.
        head = _clip_messages_to_budget(head, max(budget // 2, 1), model)
        head_tokens = len_tokens(head, model)

    pinned_part: list[Message] = []
    pinned_msg = pinned

    def bound_pinned() -> list[Message]:
        if pinned_msg is None:
            return []
        # Reserve the original system prefix before the checkpoint. The pin is
        # essential state, but treating it as part of ``head`` would let an
        # oversized checkpoint proportionally truncate otherwise-fitting system
        # instructions. Bound only the checkpoint and charge it before the body.
        # When newer work exists, cap the old checkpoint at half the remaining
        # input budget: newer messages are authoritative on conflicts and need
        # enough room for the summarizer to see more than one clipped boundary.
        available = max(budget - head_tokens - _OMISSION_MARKER_RESERVE_TOKENS, 1)
        body_tokens = len_tokens(body, model)
        max_pin_tokens = max(
            available - body_tokens
            if body_tokens <= available // 2
            else available // 2,
            1,
        )
        if len_tokens(pinned_msg.content, model) > max_pin_tokens:
            return [
                pinned_msg.replace(
                    content=_clip_middle(pinned_msg.content, max_pin_tokens, model)
                )
            ]
        return [pinned_msg]

    pinned_part = bound_pinned()
    pinned_tokens = len_tokens(pinned_part, model)
    body_budget = budget - head_tokens - pinned_tokens - _OMISSION_MARKER_RESERVE_TOKENS
    if body_budget <= 0 and body:
        # The fixed prefix leaves no room for the conversation. Clip the system
        # head, then recompute the checkpoint allowance from the space that was
        # actually freed instead of retaining a one-token emergency clip.
        head = _clip_messages_to_budget(
            head,
            max(
                budget
                - pinned_tokens
                - _OMISSION_MARKER_RESERVE_TOKENS
                - SUMMARY_MIN_CLIP_TOKENS,
                1,
            ),
            model,
        )
        head_tokens = len_tokens(head, model)
        pinned_part = bound_pinned()
        pinned_tokens = len_tokens(pinned_part, model)
        body_budget = (
            budget - head_tokens - pinned_tokens - _OMISSION_MARKER_RESERVE_TOKENS
        )
    if body_budget <= 0:
        return head + pinned_part

    omitted_budget = 0
    if (
        summarize_omitted is not None
        and sum(len_tokens(m.content, model) for m in body) > body_budget
    ):
        omitted_budget = body_budget // _OMITTED_SUMMARY_FRACTION
        if omitted_budget >= SUMMARY_MIN_CLIP_TOKENS:
            body_budget -= omitted_budget
        else:
            omitted_budget = 0

    kept: list[Message] = []
    used = 0
    boundary_clipped = False
    for msg in reversed(body):
        remaining = body_budget - used
        tokens = len_tokens(msg.content, model)
        if tokens <= remaining:
            kept.append(msg)
            used += tokens
        elif remaining >= SUMMARY_MIN_CLIP_TOKENS or not kept:
            # Clip the boundary message; always keep at least the newest one.
            # Reuse the defensive single-message clipper so the result is
            # verified to fit ``remaining`` (it re-counts and drops content if
            # the omission marker alone cannot fit), keeping the assembled
            # request inside the summarizer budget.
            kept.append(_clip_messages_to_budget([msg], max(remaining, 1), model)[0])
            boundary_clipped = True
            break
        else:
            break
    dropped = len(body) - len(kept)
    kept.reverse()
    if dropped or boundary_clipped:
        logger.info("Summarizer input: dropped %d oldest messages to fit", dropped)
        boundary_note = " and a clipped boundary message" if boundary_clipped else ""
        marker = (
            f"[{dropped} older messages omitted{boundary_note} "
            "to fit the summarization window]"
        )
        if summarize_omitted is not None and omitted_budget:
            # The clipped boundary message lost its middle; let the chunk
            # summary see it whole.
            omitted = body[: dropped + 1] if boundary_clipped else body[:dropped]
            summary = summarize_omitted(omitted, omitted_budget)
            if summary and summary.strip():
                logger.info(
                    "Summarizer input: summarized %d omitted messages in chunks",
                    len(omitted),
                )
                marker = _clip_middle(
                    f"[Summary of {dropped} older messages{boundary_note} that did not fit the "
                    f"summarization window]\n\n{summary.strip()}",
                    omitted_budget,
                    model,
                )
        kept.insert(0, Message("system", marker))
    if pinned_part and pin_body_at is not None:
        pin_at_kept = max(pin_body_at - dropped, 0)
        if (dropped or boundary_clipped) and pin_at_kept:
            # The omission marker adds a slot before retained pre-checkpoint messages.
            pin_at_kept += 1
        kept[pin_at_kept:pin_at_kept] = pinned_part
    return head + kept


def _split_message_for_summary(
    msg: Message, budget: int, model: str
) -> Generator[Message, None, None]:
    """Split on character boundaries without dropping or corrupting content."""
    if len_tokens(msg.content, model) <= budget:
        yield msg
        return
    middle = len(msg.content) // 2
    if not middle:
        raise ValueError("A single character exceeds the chunk summary budget")
    yield from _split_message_for_summary(
        msg.replace(content=msg.content[:middle]), budget, model
    )
    yield from _split_message_for_summary(
        msg.replace(content=msg.content[middle:]), budget, model
    )


def _summarize_in_chunks(
    msgs: list[Message],
    model_full: str,
    model: str,
    context_window: int,
    max_tokens: int,
    compact_instructions: str | None = None,
) -> str | None:
    """Summarize ``msgs`` in fresh-context chunks that each fit the window.

    The overflow fallback for the summarizer request: messages that cannot fit
    beside the newest history are summarized separately instead of one shot at
    the window edge. Each chunk sees only original messages, never an earlier
    summary. Returns None on any failure or empty chunk so the caller keeps the
    plain omission marker.
    """
    prompt = _CHUNK_SUMMARY_PROMPT
    if compact_instructions:
        prompt += f"\n\nAdditional instructions:\n{compact_instructions}"
    request = Message("user", prompt)
    chunk_budget = (
        context_window
        - SUMMARY_MAX_OUTPUT_TOKENS
        - _SUMMARY_PROMPT_OVERHEAD_TOKENS
        - len_tokens(request, model)
    )
    if chunk_budget < SUMMARY_MIN_CLIP_TOKENS or not msgs:
        return None

    chunks: list[list[Message]] = []
    current: list[Message] = []
    used = 0
    for original in msgs:
        for msg in _split_message_for_summary(original, chunk_budget, model):
            tokens = len_tokens(msg.content, model)
            if current and used + tokens > chunk_budget:
                chunks.append(current)
                current, used = [], 0
            current.append(msg)
            used += tokens
    if current:
        chunks.append(current)

    skipped = max(len(chunks) - _MAX_SUMMARY_CHUNKS, 0)
    chunks = chunks[skipped:]
    per_chunk = max(min(SUMMARY_MAX_OUTPUT_TOKENS, max_tokens // len(chunks)), 1)
    parts = [f"({skipped} earliest parts not summarized)"] if skipped else []
    for i, chunk in enumerate(chunks, 1):
        try:
            reply = llm.reply(
                chunk + [request],
                model=model_full,
                tools=[],
                workspace=None,
                max_tokens=per_chunk,
            )
        except Exception as e:
            logger.warning("Chunked summary failed on part %d: %s", i, e)
            return None
        text = reply.content.strip()
        if not text:
            logger.warning("Chunked summary returned empty text for part %d", i)
            return None
        parts.append(f"Part {i}/{len(chunks)}:\n{text}")
    return "\n\n".join(parts)


def _split_recent_tail(
    msgs: list[Message],
    keep_tokens: int,
    *,
    model: str | None = None,
) -> tuple[list[Message], list[Message]]:
    """Split messages before recent whole assistant steps bounded by ``keep_tokens``.

    A step contains the input preceding an assistant message, that assistant
    message, and every following system/tool result up to the next user or
    assistant message. Selecting whole steps prevents a boundary from keeping
    one of several result messages while dropping the assistant tool call. The
    returned prefix is the exact input a provider-native compactor may summarize
    before the returned tail is appended unchanged.
    """
    if keep_tokens <= 0 or not msgs:
        return list(msgs), []

    steps: list[tuple[int, list[Message]]] = []
    pending: list[Message] = []
    pending_start = 0
    idx = 0
    while idx < len(msgs):
        msg = msgs[idx]
        if msg.role != "assistant":
            pending.append(msg)
            idx += 1
            continue

        step_start = pending_start if pending else idx
        step = pending + [msg]
        pending = []
        idx += 1
        while idx < len(msgs) and msgs[idx].role not in ("assistant", "user"):
            step.append(msgs[idx])
            idx += 1
        steps.append((step_start, step))
        pending_start = idx
    if pending:
        # A conversation can end on a user message during interruption. Keep
        # that pending input as its own newest boundary when it fits.
        steps.append((pending_start, pending))

    tail: list[Message] = []
    cut = len(msgs)
    total = 0
    model_str: str = model or "gpt-4"
    for step_start, step in reversed(steps):
        step_tokens = len_tokens(step, model=model_str)
        if total + step_tokens > keep_tokens:
            break
        tail[:0] = step
        cut = step_start
        total += step_tokens
    return msgs[:cut], tail


def _clean_tail(tail: list[Message]) -> list[Message]:
    """Drop dangling tool results and unmatched tool calls from a tail.

    Dangling tool results (no matching call in the tail) appear when the cut
    lands inside a step.  Unmatched tool calls (call with no following result)
    break strict providers.  This cleanup belongs on consumers that need clean
    context, not on the lossless splitter itself.
    """
    # Drop dangling tool-result at head (no matching tool-call).
    # Tool results can have role="tool" OR a non-tool role with call_id set
    # (e.g. system/user role in some provider formats).
    while tail and (tail[0].role == "tool" or tail[0].call_id):
        tail = tail[1:]

    # Drop an assistant tool-call whose result never follows it: either the
    # conversation ends mid-turn, or the user interrupted before the result
    # (the call is followed directly by a user message). An unmatched tool
    # call in the compacted view breaks strict providers.
    def _unmatched_call(i: int) -> bool:
        if tail[i].role != "assistant" or not any(
            tooluse.is_runnable or tooluse.call_id
            for tooluse in ToolUse.iter_from_content(tail[i].content)
        ):
            return False
        return i == len(tail) - 1 or tail[i + 1].role == "user"

    changed = True
    while changed:
        changed = False
        for i in range(len(tail) - 1, -1, -1):
            if _unmatched_call(i):
                tail = tail[:i] + tail[i + 1 :]
                changed = True
                break
    return tail


def _get_recent_tail(
    msgs: list[Message],
    keep_tokens: int,
    *,
    model: str | None = None,
) -> list[Message]:
    """Return the retained side of :func:`_split_recent_tail`, with dangling
    tool results and unmatched tool calls stripped."""
    _, tail = _split_recent_tail(msgs, keep_tokens, model=model)
    return _clean_tail(tail)


def _message_identity(message: Message) -> tuple[object, ...]:
    """Stable identity shared by master and deserialized view messages."""
    return (
        message.timestamp,
        message.role,
        message.call_id,
        message.content,
        tuple(str(path) for path in message.files),
    )


def _build_dropped_result_stubs(
    manager: "LogManager",
    retained: list[Message],
    model: str,
) -> Message | None:
    """Build references for tool results in this branch's lossless history.

    Result IDs are 1-based positions in the branch-owned full transcript.
    Compacted views are separate and later messages are dual-written there.
    """
    recall_available = has_tool("recall")
    master_messages = manager.full_log.messages
    retained_counts = Counter(_message_identity(message) for message in retained)
    lines: list[str] = []
    for index, message in enumerate(master_messages):
        identity = _message_identity(message)
        if retained_counts[identity] > 0:
            retained_counts[identity] -= 1
            continue
        if not is_tool_result_message(master_messages, index):
            continue
        result_id = index + 1
        tokens = len_tokens(message.content, model=model)
        line = f"[result #{result_id}, {tokens:,} tokens]"
        if recall_available:
            line += f" — recall_result({result_id})"
        lines.append(line)

    if not lines:
        return None
    instructions = _RESULT_STUBS_RECALL if recall_available else _RESULT_STUBS_NO_RECALL
    content = f"{_RESULT_STUBS_PREFIX} {instructions}\n" + "\n".join(lines)
    return Message("system", content, metadata=MessageMetadata(result_stubs=True))


_TRUNCATION_MARK = "\n\n[... middle truncated to fit context budget ...]\n\n"


def _fit_prefix(text: str, max_tokens: int, model_str: str) -> str:
    """Longest fitting prefix, cut at a line boundary when possible."""
    # Estimate then adjust (linear per-char is too slow for large checkpoints).
    ratio = max_tokens / max(1, len_tokens(text, model=model_str))
    candidate = text[: int(len(text) * ratio)]
    while candidate and len_tokens(candidate, model=model_str) > max_tokens:
        candidate = candidate[: int(len(candidate) * 0.9)]
    # Avoid cutting mid-line when possible
    last_nl = candidate.rfind("\n")
    if last_nl > 0:
        candidate = candidate[:last_nl]
    return candidate


def _fit_suffix(text: str, max_tokens: int, model_str: str) -> str:
    """Longest fitting suffix, cut at a line boundary when possible."""
    ratio = max_tokens / max(1, len_tokens(text, model=model_str))
    cut = len(text) - int(len(text) * ratio)
    candidate = text[cut:]
    while candidate and len_tokens(candidate, model=model_str) > max_tokens:
        candidate = candidate[max(1, int(len(candidate) * 0.1)) :]
    first_nl = candidate.find("\n")
    if 0 <= first_nl < len(candidate) - 1:
        candidate = candidate[first_nl + 1 :]
    return candidate


def _truncate_to_tokens(text: str, max_tokens: int, *, model: str | None = None) -> str:
    """Truncate text to approximately max_tokens, keeping head and tail.

    The tail (up to ~30% of the budget) is preserved so trailing checkpoint
    sections such as "Open Items" and "Context Files" survive truncation
    instead of being cut off when the beginning alone is kept.
    """
    if max_tokens <= 0:
        return ""
    model_str = model or "gpt-4"
    total = len_tokens(text, model=model_str)
    if total <= max_tokens:
        return text

    tail_budget = int(max_tokens * 0.3)
    # Only bother preserving a tail when the middle is meaningfully large;
    # a barely-over budget is fine with a plain prefix cut.
    if tail_budget <= 0 or total < max_tokens + 2 * tail_budget:
        return _fit_prefix(text, max_tokens, model_str)

    tail = _fit_suffix(text, tail_budget, model_str)
    tail_tokens = len_tokens(tail, model=model_str) if tail else 0
    head_budget = (
        max_tokens - tail_tokens - len_tokens(_TRUNCATION_MARK, model=model_str)
    )
    if head_budget <= 0:
        return tail
    head = _fit_prefix(text, head_budget, model_str)
    return head + _TRUNCATION_MARK + tail


def _compaction_target_tokens(
    msgs: list[Message], budget: int, model_full: str, model_str: str
) -> int:
    """Token target for a summarized view, in the view's estimate units.

    Aim at ``TRIM_TARGET_RATIO`` of the budget, as the trim path does: a view
    filled up to the budget itself re-triggers compaction on the next turn.
    The trigger measures provider-reported usage, which also counts tool
    schemas, chat-template overhead and tokenizer differences the stored-log
    estimate lacks; scale the target by that gap so the headroom is real.
    """
    target = int(budget * TRIM_TARGET_RATIO)
    estimated = len_tokens([m for m in msgs if not m.ui_only], model=model_str)
    measured = measure_context_tokens(msgs, model_full)
    if 0 < estimated < measured:
        target = target * estimated // measured
    return target


def _conversation_native_tools(msgs: list[Message]) -> list[ToolSpec] | None:
    """The tools this conversation's turns send natively, or None for text formats.

    The server keeps the format per conversation and doesn't set the context's
    own, so prefer what the latest reply was generated with.
    """
    for msg in reversed(msgs):
        fmt = (msg.metadata or {}).get("tool_format")
        if msg.role == "assistant" and fmt:
            break
    else:
        fmt = get_tool_format()
    return get_native_tools() if fmt == "tool" else None


class _CompactionAppliedInterrupt(KeyboardInterrupt):
    """Ctrl+C deferred until a compaction was installed and reported."""

    def __init__(self, method: str) -> None:
        super().__init__()
        self.method = method


def _apply_native_compaction(
    manager: "LogManager",
    prepared_msgs: list[Message],
    *,
    use_view_branch: bool,
    compact_instructions: str | None,
    keep_recent_tokens: int,
    keep_head: int,
    model_meta: Any,
    llm_unlocked: AbstractContextManager[object] | None,
) -> Generator[Message, None, bool]:
    """Attempt provider-native (Anthropic) compaction.

    Returns True iff the native view was applied; False means the caller must
    fall back to the generic LLM checkpoint (unsupported model, capability
    lookup failed, provider returned no signed block, or the conversation
    changed while the request was in flight).
    """
    from .native_anthropic import (
        COMPACT_MAX_TOKENS,
        anthropic_compaction_supported,
        anthropic_native_compact,
        compaction_block_of,
    )

    model_str = model_meta.model
    if not anthropic_compaction_supported(model_str):
        return False

    # Preserve the leading system block verbatim, mirroring the generic path.
    n_head = 0
    for msg in prepared_msgs:
        if msg.role != "system":
            break
        n_head += 1
    head_end = max(n_head, min(keep_head, len(prepared_msgs)))
    preserved_head = [
        msg
        for msg in prepared_msgs[:head_end]
        if not compaction_block_of(msg) and not _is_result_stubs_message(msg)
    ]
    # A previous signed checkpoint must be summarized, never retained alongside
    # its replacement — even when keep_head would protect its position. Pull only
    # the block(s) themselves into the body: messages inside the preserved head
    # must not also be summarized, or they appear twice (once verbatim in
    # preserved_head, once summarized in the replacement block).
    body = [
        msg
        for i, msg in enumerate(prepared_msgs)
        if (i < head_end and compaction_block_of(msg))
        or (i >= head_end and not _is_result_stubs_message(msg))
    ]
    system_head = [
        msg for msg in prepared_msgs[:n_head] if not _is_result_stubs_message(msg)
    ]
    budget = None
    context = model_meta.context
    if isinstance(context, int) and context > 0:
        budget = get_context_budget(
            context,
            max_output=model_meta.max_output,
            model_id=model_meta.full,
            model_context_budget=model_meta.context_budget,
        )
        # The context budget already reserves normal model output. Reserve only
        # the compact request's summary allowance here; the final block is still
        # budget-checked. Size the tail before the request so omitted messages
        # are summarized, never silently dropped after the response. Target
        # below the budget so the next turn does not re-trigger compaction.
        keep_recent_tokens = min(
            keep_recent_tokens,
            max(
                0,
                _compaction_target_tokens(
                    prepared_msgs, budget, model_meta.full, model_str
                )
                - len_tokens(preserved_head, model=model_str)
                - COMPACT_MAX_TOKENS,
            ),
        )

    # One canonical whole-assistant-step cut shared with the view builder:
    # the provider summarizes exactly the prefix and the tail is appended
    # unchanged, so the retained steps are never summarized twice.
    prefix, tail = _split_recent_tail(body, keep_recent_tokens, model=model_str)
    if any(compaction_block_of(msg) for msg in tail):
        # Very short views may put the old checkpoint in the recent window.
        # Summarize through its last occurrence instead of replaying it twice.
        cut = max(i for i, msg in enumerate(tail) if compaction_block_of(msg)) + 1
        prefix += tail[:cut]
        tail = tail[cut:]
    tail = _clean_tail(tail)
    if len(prefix) < 3:
        return False

    yield Message(
        "system",
        "🔄 Compacting via provider-native compaction (Anthropic)...",
        hide=use_view_branch,
        ui_only=True,
    )

    snapshot = None
    file_snapshot = None
    conv_snapshot = None
    if llm_unlocked is not None:
        snapshot = (
            manager.current_view,
            len(manager.log.messages),
            manager.log.messages[-1].content if manager.log.messages else None,
        )
        file_snapshot = _logfile_snapshot(manager.logfile)
        if manager.current_branch != "main" and manager.logdir:
            conv_snapshot = _logfile_snapshot(manager.logdir / "conversation.jsonl")
    with llm_unlocked or nullcontext():
        block_msg = anthropic_native_compact(
            system_head + prefix,
            model_str,
            instructions=compact_instructions,
            tools=_conversation_native_tools(prepared_msgs),
        )
    if block_msg is None:
        return False
    if snapshot is not None:
        current = (
            manager.current_view,
            len(manager.log.messages),
            manager.log.messages[-1].content if manager.log.messages else None,
        )
        conv_changed = conv_snapshot is not None and (
            _logfile_snapshot(manager.logdir / "conversation.jsonl") != conv_snapshot
        )
        if (
            current != snapshot
            or _logfile_snapshot(manager.logfile) != file_snapshot
            or conv_changed
        ):
            logger.info(
                "Discarding stale native compaction result; conversation "
                "changed during the provider request"
            )
            yield Message(
                "system",
                "Skipped stale native compaction: the conversation changed "
                "while the provider request was in flight.",
                hide=use_view_branch,
                ui_only=True,
            )
            return False

    new_log = preserved_head + [block_msg] + tail
    if budget is not None and len_tokens(new_log, model=model_str) > budget:
        # Signed blocks cannot be truncated. Fall back without changing history
        # rather than dropping a tail that the provider did not summarize.
        logger.info(
            "Native compacted view exceeds context budget; using generic checkpoint"
        )
        return False
    installed = False
    install_interrupt: KeyboardInterrupt | None = None
    try:
        with hold_thread_interrupt():
            if use_view_branch:
                view_name = manager.get_next_view_name()
                manager.create_view(view_name, new_log)
                manager.switch_view(view_name)
                preservation_note = (
                    "• Original conversation preserved losslessly on disk"
                )
            else:
                # Save the full original log as a backup view before replacing it.
                _idx = 1
                while f"pre-compact-{_idx:03d}" in getattr(manager, "_views", {}):
                    _idx += 1
                manager.preserve_lossless_log()
                manager.create_view(f"pre-compact-{_idx:03d}", manager.log)
                manager.log = Log(new_log)
                manager.write()
                preservation_note = "• Original conversation backed up to recovery view"
            installed = True
    except KeyboardInterrupt as exc:
        if not installed:
            raise
        # Report the committed change before propagating a deferred Ctrl+C.
        install_interrupt = exc

    yield Message(
        "system",
        f"✅ Native compaction completed:\n"
        f"• {len(prefix)} messages summarized by the provider into a signed block\n"
        f"• {len(tail)} recent messages kept verbatim\n"
        f"{preservation_note}",
        hide=use_view_branch,
    )
    if install_interrupt is not None:
        raise _CompactionAppliedInterrupt("native") from install_interrupt
    return True


def _summary_without_attachments(messages: list[Message]) -> list[Message]:
    """Project history to text without reading or encoding binary attachments.

    Compaction needs the observations already recorded in the transcript, not
    another vision pass over every screenshot. prepare_messages has already
    embedded readable text attachments in content; project the remaining files.
    Token budgets do not bound the base64 payload size. Keep paths explicit so
    the resumed agent can reopen an attachment if needed; never mutate the
    original or retained history.
    """
    return [
        msg.replace(
            content=msg.content
            + "\n\n[Attachments not included in compaction request; "
            "use recorded observations or reopen these files if needed:]\n"
            + "\n".join(f"- {path}" for path in msg.files),
            files=[],
            file_hashes={},
        )
        if msg.files
        else msg
        for msg in messages
    ]


def _resume_via_llm(
    manager: "LogManager",
    msgs: list[Message],
    use_view_branch: bool = False,
    llm_unlocked: AbstractContextManager[object] | None = None,
    compact_instructions: str | None = None,
    keep_recent_tokens: int = _DEFAULT_KEEP_RECENT_TOKENS,
    keep_head: int = 0,
    checkpoint_response: Message | None = None,
) -> Generator[Message, None, tuple[bool, str]]:
    """Core LLM-powered resume logic: summarize conversation and replace history.

    Returns (applied, method) where applied is True iff the compacted view/log
    was applied, and method is "summarize", "chunked", or "native". Early exits
    return (False, "summarize") so callers can skip cooldown and side effects
    that assume a successful compaction.

    Args:
        manager: LogManager that owns the conversation.
        msgs: Messages to summarize.
        use_view_branch: If True, create a view branch (for auto-triggered resume)
            and mark status messages as hidden. If False, replace the log directly
            (for user-invoked /compact resume).
        compact_instructions: Additional instructions to append to the checkpoint prompt
            (from project config or /compact <instructions>).
        keep_recent_tokens: Tokens of recent history to keep verbatim after the
            checkpoint (Phase 2 keep_recent window). Default 20k.
        keep_head: Number of leading messages to preserve verbatim in the new
            view, mirroring the trim path's positional protection. The leading
            system block is always kept; this only extends past it.
        checkpoint_response: A checkpoint produced by the normal tool-capable
            turn loop. When supplied, install it without making a second LLM call.
    """

    # Prepare messages for summarization. Skip the last-resort window cut:
    # _bound_summarize_input bounds the request itself and chunk-summarizes
    # what does not fit, whereas limit_log would silently drop the oldest
    # messages of a history larger than the window (#4309, #5247).
    prepared_msgs = prepare_messages(msgs, limit=False)

    if len(prepared_msgs) < 3:
        yield Message(
            "system",
            "Not enough conversation history to create a meaningful resume.",
            hide=use_view_branch,
            ui_only=True,
        )
        return (False, "summarize")

    if checkpoint_response is None:
        yield Message(
            "system",
            "🔄 Generating conversation resume with LLM...",
            hide=use_view_branch,
            ui_only=True,
        )

    previous_checkpoint_idx = _find_previous_checkpoint_index(msgs)
    previous_checkpoint = (
        msgs[previous_checkpoint_idx] if previous_checkpoint_idx is not None else None
    )

    m = get_default_model()
    if not m:
        yield Message(
            "system",
            "❌ Failed to generate resume: No default model configured. "
            "Set OPENAI_API_KEY or ANTHROPIC_API_KEY environment variable.",
            hide=use_view_branch,
            ui_only=True,
        )
        return (False, "summarize")
    # Provider-native compaction first: when the Anthropic model supports the
    # compaction capability, the old prefix is summarized server-side and the
    # signed block is replayed verbatim. Any failure here falls through to the
    # generic checkpoint below.
    if (
        checkpoint_response is None
        and m.full.startswith("anthropic/")
        and _checkpoint_fits(prepared_msgs, m)
    ):
        native_applied = yield from _apply_native_compaction(
            manager,
            # The provider sees the prefix in one request, so keep the
            # window-bounded view there (an over-window prefix cannot be sent).
            _merge_consecutive_messages(limit_log(prepared_msgs)),
            use_view_branch=use_view_branch,
            compact_instructions=compact_instructions,
            keep_recent_tokens=keep_recent_tokens,
            keep_head=keep_head,
            model_meta=m,
            llm_unlocked=llm_unlocked,
        )
        if native_applied:
            return (True, "native")

    _chunks_used: list[bool] = [False]

    if checkpoint_response is None:
        attachment_count = sum(len(msg.files) for msg in prepared_msgs)
        if attachment_count:
            prepared_msgs = _summary_without_attachments(prepared_msgs)
            yield Message(
                "system",
                f"Compaction summarizes text and references for {attachment_count} "
                "attachment(s); binary contents are not sent. "
                "Original attachments remain in the conversation on disk.",
                hide=use_view_branch,
                ui_only=True,
            )
        # Manual or overflow path: ask directly without tools. In-window
        # automatic compaction supplies a normal-turn checkpoint instead.
        legacy_prompt = build_checkpoint_prompt(compact_instructions)
        if previous_checkpoint is not None:
            legacy_prompt += (
                "\n\nThis conversation already contains a checkpoint from an earlier "
                "compaction. Carry its still-valid Objective, Key Decisions, Open Items "
                "and Context Files forward into the new checkpoint instead of "
                "summarizing it as ordinary conversation. Where newer messages "
                "conflict with it, the newer messages win; drop items they completed."
            )
        resume_request = Message("user", legacy_prompt)
        n_head = 0
        for msg in prepared_msgs:
            if msg.role != "system":
                break
            n_head += 1
        context_window = m.context if isinstance(m.context, int) else None
        summary_model = m

        def summarize_omitted(omitted: list[Message], max_tokens: int) -> str | None:
            if context_window is None:
                return None
            result = _summarize_in_chunks(
                omitted,
                summary_model.full,
                summary_model.model,
                context_window,
                max_tokens,
                compact_instructions,
            )
            if result is not None:
                _chunks_used[0] = True
            return result

        snapshot = None
        file_snapshot = None
        conv_snapshot = None
        if llm_unlocked is not None:
            # The conversation lock is released while the summary generates, so
            # other workers may append via their own LogManager instances. Those
            # writes update the file on disk but not this in-memory log, so the
            # in-memory comparison alone can never detect them.
            snapshot = (
                manager.current_view,
                len(manager.log.messages),
                manager.log.messages[-1].content if manager.log.messages else None,
            )
            file_snapshot = _logfile_snapshot(manager.logfile)
            if manager.current_branch != "main" and manager.logdir:
                # On non-main branches, logfile is branches/<branch>.jsonl but
                # concurrent view-path appends (dual-write) update conversation.jsonl
                # and views/<view>.jsonl, not the branch file. Snapshot both.
                conv_snapshot = _logfile_snapshot(manager.logdir / "conversation.jsonl")
        with llm_unlocked or nullcontext():
            # Bounding may call the model for chunk summaries; keep it unlocked
            # and inside the stale-result snapshot like the main summary call.
            llm_msgs = _bound_summarize_input(
                prepared_msgs,
                m.model,
                context_window,
                keep_head=n_head,
                extra_reserve_tokens=len_tokens(resume_request, m.model),
                pinned=previous_checkpoint,
                summarize_omitted=summarize_omitted,
            ) + [resume_request]
            resume_response = llm.reply(
                llm_msgs,
                model=m.full,
                tools=[],
                workspace=None,
                max_tokens=SUMMARY_MAX_OUTPUT_TOKENS,
            )
        if snapshot is not None:
            current = (
                manager.current_view,
                len(manager.log.messages),
                manager.log.messages[-1].content if manager.log.messages else None,
            )
            conv_changed = conv_snapshot is not None and (
                _logfile_snapshot(manager.logdir / "conversation.jsonl")
                != conv_snapshot
            )
            if (
                current != snapshot
                or _logfile_snapshot(manager.logfile) != file_snapshot
                or conv_changed
            ):
                logger.info(
                    "Discarding stale summarizer result; conversation changed "
                    "during llm.reply"
                )
                yield Message(
                    "system",
                    "Skipped stale auto-summarize: the conversation changed while "
                    "the summary was generating.",
                    hide=use_view_branch,
                    ui_only=True,
                )
                return (False, "summarize")
    else:
        resume_response = checkpoint_response
    resume_content = resume_response.content

    # An empty checkpoint would replace the whole history with nothing. Report
    # it as not applied so the hook latches to the trim path.
    if not resume_content or not resume_content.strip():
        logger.warning("Summarizer returned an empty checkpoint; keeping history")
        yield Message(
            "system",
            "Skipped auto-summarize: the model returned an empty checkpoint.",
            hide=use_view_branch,
            ui_only=True,
        )
        return (False, "summarize")

    # Save RESUME.md to logdir (not workspace) for reference/debugging
    resume_path: Path | None = None
    if manager.logdir:
        resume_path = manager.logdir / "RESUME.md"
        try:
            with open(resume_path, "w", encoding="utf-8") as f:
                f.write(resume_content)
            logger.info(f"Saved resume to {resume_path}")
        except Exception as e:
            logger.warning(f"Failed to save resume file: {e}")
            resume_path = None

    # Parse and load context files suggested by the LLM
    suggested_files = _parse_context_files(resume_content)
    workspace = manager.workspace
    loaded_files = _load_context_files(suggested_files, workspace=workspace)

    # Extract original system messages (before any user/assistant messages)
    # These contain essential context: core prompt, tool instructions, workspace info
    original_system_msgs = []
    leading_system_end = 0
    for msg in msgs:
        if msg.role == "system":
            leading_system_end += 1
            if not _is_result_stubs_message(msg):
                original_system_msgs.append(msg)
        elif msg.role in ("user", "assistant"):
            # Stop when we hit the first non-system message
            break

    # Phase 2 (1.5b): preserve the configured keep_head prefix verbatim in the
    # new view, mirroring the trim path's positional protection. The leading
    # system block is always kept, so this only extends past it.
    head_end = max(len(original_system_msgs), min(keep_head, len(msgs)))
    # A re-compaction's head still holds the previous compaction's intro and
    # context files. The new checkpoint supersedes them; keeping them would
    # leave one more orphaned intro (no checkpoint after it) per compaction.
    if previous_checkpoint_idx is not None:
        previous_intro_idx = previous_checkpoint_idx - 1
        # Provenance-marked context snapshots and the intro/checkpoint pair are
        # replaced by this compaction. Content-shaped original instructions are
        # deliberately preserved.
        original_system_msgs = [
            m
            for i, m in enumerate(original_system_msgs)
            if i != previous_intro_idx
            and _compaction_artifact_kind(m) != _COMPACTION_CONTEXT_FILE
        ]
        preserved_head = [
            m
            for i, m in enumerate(msgs[:head_end])
            if i not in (previous_intro_idx, previous_checkpoint_idx)
            and _compaction_artifact_kind(m) != _COMPACTION_CONTEXT_FILE
            and not _is_result_stubs_message(m)
        ]
    else:
        preserved_head = [m for m in msgs[:head_end] if not _is_result_stubs_message(m)]

    # Create file context messages for each loaded file
    file_context_msgs = []
    for file_path, file_content in loaded_files:
        file_msg = Message(
            "system",
            f"{_CONTEXT_FILE_PREFIX}{file_path}`:\n{md_codeblock('', file_content)}",
            metadata=MessageMetadata(compaction_artifact=_COMPACTION_CONTEXT_FILE),
        )
        file_context_msgs.append(file_msg)

    # Create the resume intro message
    files_note = ""
    if loaded_files:
        files_note = f" (with {len(loaded_files)} context files)"
    resume_source = str(resume_path) if resume_path else "LLM-generated summary"
    resume_intro_msg = Message(
        "system",
        f"{_CHECKPOINT_INTRO_PREFIX} {resume_source}{files_note}:",
        metadata=MessageMetadata(compaction_artifact=_COMPACTION_INTRO),
    )
    resume_msg = Message("assistant", resume_content)

    # Phase 2: keep_recent — include the last N tokens of actual conversation
    # verbatim after the checkpoint so the model has immediate context.
    # One model lookup for both the tail tokenization and the budget guard so
    # they always use the same tokenizer and context window.
    # The leading system messages are re-added verbatim in fixed_parts, so the
    # tail is derived from the conversation after them to avoid duplication.
    model_meta = get_default_model()
    # The previous checkpoint and its intro/context files are superseded by the
    # new checkpoint; left in the tail they would sit after it, and the next
    # re-compaction would pin that obsolete checkpoint instead of the new one.
    tail_source = msgs[head_end:]
    if previous_checkpoint_idx is not None:
        previous_intro_idx = previous_checkpoint_idx - 1
        tail_source = [
            m
            for i, m in enumerate(tail_source, head_end)
            if i not in (previous_intro_idx, previous_checkpoint_idx)
            and _compaction_artifact_kind(m) != _COMPACTION_CONTEXT_FILE
        ]
    tail_source = [m for m in tail_source if not _is_result_stubs_message(m)]
    recent_tail = _get_recent_tail(
        tail_source,
        keep_recent_tokens,
        model=model_meta.model if model_meta else None,
    )

    # Reserve for the worst-case result catalog before sizing the recent tail.
    # The catalog is rebuilt after tail selection so results that remain
    # verbatim are not redundantly stubbed. Using the larger catalog for the
    # budget pass guarantees the final, smaller fixed prefix still fits.
    model_str = model_meta.model if model_meta else "gpt-4"
    result_stubs_msg = _build_dropped_result_stubs(
        manager,
        retained=preserved_head,
        model=model_str,
    )

    def assemble_fixed_parts() -> list[Message]:
        # The result catalog goes AFTER the checkpoint, not between the
        # compaction intro and the checkpoint: _find_previous_checkpoint_index()
        # requires those two messages to be adjacent, and splitting them would
        # make the next re-compaction fail to recognize the saved checkpoint.
        result_parts = preserved_head + file_context_msgs + [resume_intro_msg]
        result_parts.append(resume_msg)
        if result_stubs_msg is not None:
            result_parts.append(result_stubs_msg)
        return result_parts

    # Budget guard: if fixed parts + recent_tail exceeds the model's context
    # budget, re-derive the tail within the remaining room so the compacted
    # view actually fits.
    fixed_parts = assemble_fixed_parts()
    if model_meta and isinstance(model_meta.context, int) and model_meta.context > 0:
        budget = get_context_budget(
            model_meta.context,
            max_output=model_meta.max_output,
            model_id=model_meta.full,
            model_context_budget=model_meta.context_budget,
        )

        # keep_head is positional, not budget-aware; if the extended prefix
        # alone would exceed the budget, fall back to the essential system
        # block so the view is never over budget by construction.
        if len_tokens(preserved_head, model=model_str) > budget:
            preserved_head = original_system_msgs
        fixed_parts = assemble_fixed_parts()
        if (
            result_stubs_msg is not None
            and len_tokens(fixed_parts, model=model_str) > budget
        ):
            result_stubs_msg = None
            fixed_parts = assemble_fixed_parts()
            logger.warning(
                "Result catalog exceeds remaining context budget; dropped the recall catalog."
            )

        # If the fixed content alone exceeds the budget, shrink it: drop
        # loaded context files (least essential) newest-last first. The
        # system messages and the checkpoint are kept.
        fixed_tokens = len_tokens(fixed_parts, model=model_str)
        if fixed_tokens > budget:
            essential = preserved_head + [resume_intro_msg]
            if result_stubs_msg is not None:
                essential.append(result_stubs_msg)
            essential.append(resume_msg)
            essential_tokens = len_tokens(essential, model=model_str)
            # Drop file context messages (least essential) until the whole
            # fixed set fits within the budget.
            while file_context_msgs and (
                essential_tokens
                + sum(len_tokens([m], model=model_str) for m in file_context_msgs)
                > budget
            ):
                file_context_msgs.pop()
            if essential_tokens > budget:
                # Even system messages + checkpoint alone are too large:
                # truncate the checkpoint content to fit, keeping a notice.
                TRUNCATION_NOTICE = "\n\n[checkpoint truncated to fit context budget]"
                overhead = len_tokens(
                    preserved_head + [resume_intro_msg], model=model_str
                ) + len_tokens(TRUNCATION_NOTICE, model=model_str)
                room = max(0, budget - overhead)
                resume_content_trunc = _truncate_to_tokens(
                    resume_content, room, model=model_str
                )
                resume_msg = Message(
                    "assistant",
                    resume_content_trunc + TRUNCATION_NOTICE,
                )
                logger.warning(
                    "Checkpoint + system messages exceed context budget "
                    f"({essential_tokens} > {budget}); checkpoint truncated."
                )
            else:
                dropped_count = len(loaded_files) - len(file_context_msgs)
                logger.warning(
                    "Context files exceed remaining budget; dropped "
                    f"{dropped_count} of the loaded context files to fit."
                )
            fixed_parts = assemble_fixed_parts()
            fixed_tokens = len_tokens(fixed_parts, model=model_str)

        # Size the recent tail toward a target below the budget, as the trim
        # path does. Filling the tail up to the budget itself leaves the view
        # a few percent below the trigger, so every following turn
        # re-summarizes (an extra checkpoint call and a cache bust per turn).
        target = _compaction_target_tokens(msgs, budget, model_meta.full, model_str)
        available = target - fixed_tokens
        if recent_tail and available < len_tokens(recent_tail, model=model_str):
            recent_tail = _get_recent_tail(
                tail_source, max(0, available), model=model_str
            )

    # Only results absent from the final view get stubs. This also carries
    # older stubs forward across re-compaction by rebuilding from master.
    result_stubs_msg = _build_dropped_result_stubs(
        manager,
        retained=preserved_head + recent_tail,
        model=model_str,
    )
    if (
        model_meta
        and isinstance(model_meta.context, int)
        and model_meta.context > 0
        and result_stubs_msg is not None
    ):
        # The rebuild can re-introduce a catalog the budget guard dropped
        # (or one that no longer fits after checkpoint truncation). Drop it
        # rather than violate the budget-by-construction guarantee.
        candidate = assemble_fixed_parts()
        if len_tokens(candidate + recent_tail, model=model_str) > budget:
            result_stubs_msg = None
            logger.warning(
                "Result catalog exceeds remaining context budget; "
                "dropped the recall catalog."
            )
    fixed_parts = assemble_fixed_parts()

    new_log = fixed_parts + recent_tail

    installed = False
    install_interrupt: KeyboardInterrupt | None = None
    try:
        with hold_thread_interrupt():
            if use_view_branch:
                view_name = manager.get_next_view_name()
                manager.create_view(view_name, new_log)
                manager.switch_view(view_name)
            else:
                # Preserve lossless snapshot first — must succeed before conversation.jsonl is touched.
                # If this raises (e.g. ENOSPC), conversation.jsonl is left unchanged.
                manager.preserve_lossless_log()
                # Replace the log directly (user-invoked /compact resume)
                manager.log = Log(new_log)
                manager.write()
            installed = True
    except KeyboardInterrupt as exc:
        if not installed:
            raise
        install_interrupt = exc

    # Build status message
    files_loaded_str = ""
    if loaded_files:
        files_loaded_str = f"• Context files loaded: {len(loaded_files)}\n"
        for fp, _ in loaded_files[:5]:  # Show first 5
            files_loaded_str += f"  - {fp}\n"
        if len(loaded_files) > 5:
            files_loaded_str += f"  ... and {len(loaded_files) - 5} more\n"
    elif suggested_files:
        files_loaded_str = f"• Suggested files not loaded (missing, binary or not allowed): {len(suggested_files)}\n"

    view_note = ""
    if use_view_branch:
        view_note = f"• View: {view_name} (master branch preserved with full history)\n"

    resume_note = ""
    if resume_path:
        resume_note = f"• Resume saved to: {resume_path.absolute()}\n"

    yield Message(
        "system",
        f"✅ LLM-powered resume completed:\n"
        f"• Original conversation ({len(prepared_msgs)} messages) compressed to resume\n"
        f"{resume_note}"
        f"{files_loaded_str}"
        f"{view_note}"
        f"• Conversation history replaced with resume",
        hide=use_view_branch,
        ui_only=True,
    )
    method = "chunked" if _chunks_used[0] else "summarize"
    if install_interrupt is not None:
        raise _CompactionAppliedInterrupt(method) from install_interrupt
    return (True, method)
