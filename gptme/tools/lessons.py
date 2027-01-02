"""
Lesson system tool for gptme.

Provides structured lessons with metadata that can be automatically included in context.
Similar to .cursorrules or "Claude Skills". Has keyword-based triggering.

Commands provided:

- ``/lesson list`` - View all available lessons
- ``/lesson search <query>`` - Find lessons matching query
- ``/lesson show <id>`` - Display a specific lesson
- ``/lesson refresh`` - Reload lessons from disk
"""

import functools
import hashlib
import json
import logging
import os
import re
import stat
import sys
import uuid
from collections.abc import Generator
from contextvars import ContextVar
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any

from ..commands import CommandContext
from ..config import get_config
from ..hooks import HookType, StopPropagation
from ..lessons import Lesson, LessonIndex, LessonMatcher, MatchContext
from ..lessons.commands import lesson
from ..lessons.index import active_matches
from ..lessons.selector import (
    _selector_env,
    configured_guards,
    is_protected_lesson,
    refine_matches,
)
from ..lessons.skill_commands import parse_skill_prompt
from ..message import Message
from ..util.workspace import current_workspace
from .base import (
    ToolSpec,
    ToolUse,
)

if TYPE_CHECKING:
    from ..lessons.matcher import MatchResult
    from ..logmanager import LogManager

logger = logging.getLogger(__name__)


def _parse_holdout_lessons(raw: str | None) -> set[str]:
    """Parse comma-separated lesson identifiers from HOLDOUT_LESSONS."""
    if not raw:
        return set()
    return {
        token.strip().lower().replace("\\", "/")
        for token in raw.split(",")
        if token.strip()
    }


def _is_holdout_lesson(lesson: "Lesson", holdout_lessons: set[str]) -> bool:
    """Return True if the lesson matches a configured holdout identifier."""
    if not holdout_lessons:
        return False

    path = lesson.path
    path_str = str(path).lower().replace("\\", "/")
    identifiers = {
        path_str,
        path.name.lower(),
        (path.parent.name if path.name.upper() == "SKILL.MD" else path.stem).lower(),
    }

    lesson_id = getattr(lesson.metadata, "id", None)
    if lesson_id:
        identifiers.add(str(lesson_id).strip().lower())

    for token in holdout_lessons:
        if token in identifiers:
            return True
        if "/" in token or token.endswith(".md"):
            normalized = token.lstrip("./")
            if path_str == normalized or path_str.endswith(f"/{normalized}"):
                return True

    return False


@functools.cache
def _get_hybrid_matcher() -> LessonMatcher:
    """Process-wide keyword + BM25 matcher, so its index is reused across steps.

    Embeddings stay off: that path only re-scores keyword matches and then drops
    most of them, so it finds fewer lessons than keyword matching alone.
    ``max_lessons`` is lifted because the hook applies its own session and
    per-turn limits after dropping lessons that are already in the log.
    """
    from ..lessons.hybrid_matcher import HybridConfig, HybridLessonMatcher

    return HybridLessonMatcher(
        HybridConfig(enable_semantic=False, max_lessons=sys.maxsize)
    )


# Context-local storage for lesson index
_lesson_index_var: ContextVar[LessonIndex | None] = ContextVar(
    "lesson_index", default=None
)
# Bumped by /lesson refresh. A context whose index predates the current
# generation rebuilds it, so a refresh reaches every session's auto-include,
# not just the context that ran the command (ContextVar.set does not propagate).
_lesson_index_generation = 0
_lesson_index_gen_var: ContextVar[int] = ContextVar("lesson_index_gen", default=-1)


@dataclass
class LessonSessionStats:
    """Statistics about lessons matched during a session."""

    total_matched: int = 0
    unique_lessons: set[str] = field(default_factory=set)
    lesson_titles: dict[str, str] = field(default_factory=dict)  # path -> title
    turn_prompt: Message | None = None
    turn_lessons: set[str] = field(default_factory=set)
    total_bytes: int = 0  # UTF-8 size of the lesson text included so far


# Context-local storage for session statistics
_session_stats_var: ContextVar[LessonSessionStats | None] = ContextVar(
    "lesson_session_stats", default=None
)


def _get_session_stats() -> LessonSessionStats:
    """Get context-local session stats, creating if needed."""
    stats = _session_stats_var.get()
    if stats is None:
        stats = LessonSessionStats()
        _session_stats_var.set(stats)
    return stats


def _reset_session_stats() -> None:
    """Reset session statistics for a new session."""
    _session_stats_var.set(LessonSessionStats())


_memory_lessons_var: ContextVar[
    tuple[Path, tuple[object, ...], list[Lesson]] | None
] = ContextVar("memory_lessons", default=None)


def _memory_signature(roots: list[Path]) -> tuple[object, ...]:
    """Cheap change detector for memory roots: (name, mtime, size) per entry file.

    One ``stat`` per file, no parsing, so the per-step cost stays small while
    entries added, edited (e.g. marked historical/superseded) or removed
    mid-conversation invalidate the cached candidates.
    """
    sig: list[object] = []
    for root in roots:
        try:
            files: tuple[object, ...] | None = tuple(
                sorted(
                    (p.name, st.st_mtime_ns, st.st_size)
                    for p in root.glob("*.md")
                    for st in (p.stat(),)
                )
            )
        except OSError:
            files = None
        sig.append((str(root), files))
    return tuple(sig)


def _get_memory_lessons(workspace: Path | None) -> list[Lesson]:
    """Keyworded memory entries as lesson candidates, cached per workspace.

    A memory with ``keywords`` is a triggered rule (gptme#3734), so lesson
    auto-inclusion matches it alongside lessons. Opt out with
    ``GPTME_LESSONS_INCLUDE_MEMORIES=false``. The cache is reused only while
    the memory files are unchanged; failed loads are retried on the next call.
    Failures never break lessons.
    """
    if not get_config().get_env_bool("GPTME_LESSONS_INCLUDE_MEMORIES", True):
        return []
    try:
        from ..memory import MemoryStore
        from ..memory.match import memory_lessons

        key = (workspace or current_workspace()).resolve()
        store = MemoryStore.from_workspace(key)
        signature = _memory_signature([r.path for r in store.roots])
        cached = _memory_lessons_var.get()
        if cached is not None and cached[:2] == (key, signature):
            return cached[2]
        lessons = memory_lessons(store)
    except Exception as e:
        logger.debug(f"Skipping memory lessons: {e}")
        return []
    _memory_lessons_var.set((key, signature, lessons))
    return lessons


def _get_lesson_index() -> LessonIndex:
    """Get context-local lesson index, creating it if needed or stale."""
    index = _lesson_index_var.get()
    # Capture before LessonIndex() scans disk. A concurrent /lesson refresh
    # can bump the global during that scan; stamping the post-scan value
    # would treat a pre-refresh index as current and skip the rebuild.
    generation = _lesson_index_generation
    if index is None or _lesson_index_gen_var.get() != generation:
        index = LessonIndex()
        _lesson_index_var.set(index)
        _lesson_index_gen_var.set(generation)
    return index


def replace_lesson_index(index: LessonIndex) -> None:
    """Install a refreshed index here and mark every other context's stale."""
    global _lesson_index_generation
    _lesson_index_generation += 1
    _lesson_index_var.set(index)
    _lesson_index_gen_var.set(_lesson_index_generation)


_LESSONS_HEADER = "# Relevant Lessons\n"
_LESSON_PATH_RE = re.compile(r"^\*Path:\s+(.+)\*$")


def _get_included_lessons_from_log(log: list[Message]) -> set[str]:
    """Extract lesson paths that have already been included in the conversation.

    Args:
        log: Conversation log

    Returns:
        Set of lesson paths (as strings) that have been included
    """
    included = set()

    for msg in log:
        if msg.role == "system" and "# Relevant Lessons" in msg.content:
            # Extract lesson paths from formatted lessons
            # Format: *Path: /some/path/lesson.md*
            for line in msg.content.split("\n"):
                m = _LESSON_PATH_RE.match(line)
                if m:
                    included.add(m.group(1))

    return included


def _included_lesson_bytes(log: list[Message]) -> int:
    """UTF-8 size of the lesson messages already in the conversation."""
    return sum(
        len(msg.content.encode("utf-8"))
        for msg in log
        if msg.role == "system" and msg.content.startswith(_LESSONS_HEADER)
    )


def _int_setting(name: str, default: int) -> int:
    """Integer setting, with ``default`` for unset, empty and invalid values."""
    try:
        return int(get_config().get_env(name) or default)
    except (ValueError, TypeError):
        return default


def _extract_recent_tools(log: list[Message], limit: int = 10) -> list[str]:
    """Extract tools used in recent messages.

    Args:
        log: Conversation log
        limit: Number of recent messages to check

    Returns:
        List of unique tool names used
    """
    tools = []

    # Check recent messages for tool use
    for msg in reversed(log[-limit:]):
        # Check for tool use in assistant messages
        if msg.role == "assistant":
            # Extract tool names from ToolUse/ToolResult patterns
            for block in msg.get_codeblocks():
                if block.lang and block.lang not in ("text", "markdown"):
                    # Extract just the tool name (first word) from lang
                    # e.g., "patch file.py" -> "patch"
                    tool_name = block.lang.split()[0]
                    tools.append(tool_name)
            # Tool-format (function-calling) calls are stored as
            # ``@tool(call_id): {...}`` lines, not code blocks; without this a
            # --tool-format tool session never matched a lesson's ``tools:``.
            content = getattr(msg, "content", None)
            if isinstance(content, str) and "@" in content:
                tools.extend(
                    call.tool
                    for call in ToolUse.iter_from_content(
                        content, tool_format_override="tool"
                    )
                    if call._format == "tool"
                )

    # Return unique tools, preserving order
    seen = set()
    unique_tools = []
    for tool in tools:
        if tool not in seen:
            seen.add(tool)
            unique_tools.append(tool)

    return unique_tools


def _matchable_content(msg: Message) -> str:
    """Message text for ambient matching, minus a skill command's own header."""
    parsed = parse_skill_prompt(msg)
    return parsed[1] if parsed else msg.content


def _invoked_skill_names(log: list[Message]) -> set[str]:
    """Names of skills whose full body a slash command already put in the log."""
    names = set()
    for msg in log:
        parsed = parse_skill_prompt(msg)
        if parsed:
            # Skill commands register case-sensitively, so compare exact names.
            names.add(parsed[0])
    return names


def _extract_message_content(log: list[Message], limit: int = 10) -> str:
    """Extract message content from recent user and assistant messages.

    Always includes the first user message (initial prompt) to ensure
    session-level topic keywords are available for lesson matching,
    even in long conversations where the initial context has scrolled
    past the recent-message window.

    Args:
        log: Conversation log
        limit: Number of recent messages to check

    Returns:
        Combined message content string
    """
    # Context-only hook messages are provider data, not conversation topic.
    log = [m for m in log if not (m.metadata or {}).get("context_only")]

    # Find the first user message (initial prompt sets the session topic)
    first_user_msg = None
    for msg in log:
        if msg.role == "user":
            first_user_msg = _matchable_content(msg)
            break

    # Get recent messages
    recent = log[-limit:]
    messages = [
        _matchable_content(msg) for msg in recent if msg.role in ("user", "assistant")
    ]

    # Prepend first user message if not already in the recent window
    if first_user_msg and first_user_msg not in messages:
        messages.insert(0, first_user_msg)

    combined = " ".join(messages)

    logger.debug(
        f"Extracted content from {len(messages)} messages "
        f"(content length: {len(combined)} chars)"
    )

    return combined


def _unanswered_user_prompt(log: list[Message]) -> str:
    """What the user just wrote, or "" once the agent has started on it.

    STEP_PRE repeats after every tool call. Matching one message again each time
    would add the lessons the step limit left out, until the session limit.
    """
    from .complete import _is_harness_user_message

    for msg in reversed(log):
        if msg.role == "assistant":
            return ""
        if msg.role == "user" and not _is_harness_user_message(msg):
            return _matchable_content(msg)
    return ""


def handle_lesson_command(ctx: CommandContext) -> Generator[Message, None, None]:
    """Handle /lesson command."""
    # Delegate to the command handler
    yield from lesson(ctx)


@dataclass
class _ItemEvidence:
    event_id: str
    intent: str | None = None
    items: list[dict[str, Any]] = field(default_factory=list)


def _record_lesson_items(manager: "LogManager", evidence: _ItemEvidence) -> None:
    """Opt-in private final-item evidence; failures leave exposure unknown.

    Consumers must join the same session/event's aggregate emission receipt and
    require an emitted outcome. Advisory classification also requires a known
    guard configuration; these records alone do not establish successful exposure.
    """
    raw_directory = _selector_env("GPTME_LESSONS_ITEM_RECEIPTS_DIR")
    if not raw_directory:
        return
    try:
        import fcntl

        directory = Path(raw_directory)
        if not directory.is_absolute():
            return
        directory.mkdir(mode=0o700, parents=True, exist_ok=True)
        directory_fd = os.open(directory, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
        try:
            info = os.fstat(directory_fd)
            if info.st_uid != os.getuid() or stat.S_IMODE(info.st_mode) != 0o700:
                return
            fd = os.open(
                "lesson-items.jsonl",
                os.O_WRONLY | os.O_APPEND | os.O_CREAT | os.O_NOFOLLOW | os.O_NONBLOCK,
                0o600,
                dir_fd=directory_fd,
            )
            with os.fdopen(fd, "a", encoding="utf-8") as stream:
                info = os.fstat(stream.fileno())
                if (
                    not stat.S_ISREG(info.st_mode)
                    or info.st_uid != os.getuid()
                    or stat.S_IMODE(info.st_mode) != 0o600
                    or info.st_nlink != 1
                ):
                    return
                intent = evidence.intent
                intent_bytes = intent.encode("utf-8") if intent is not None else b""
                record = {
                    "record_type": "final_item_receipt",
                    # v2 replaced the verbatim `intent` text with a digest and a
                    # byte count: the prompt is already durable in this session's
                    # conversation log, so the copy made every receipt ~21 KB.
                    "receipt_version": 2,
                    "session_id": str(manager.logdir.resolve()),
                    "event_id": evidence.event_id,
                    "intent_sha256": (
                        hashlib.sha256(intent_bytes).hexdigest()
                        if intent is not None
                        else None
                    ),
                    "intent_bytes": len(intent_bytes),
                    "guards_configured": bool(configured_guards()),
                    "items": evidence.items,
                }
                fcntl.flock(stream.fileno(), fcntl.LOCK_EX)
                stream.write(json.dumps(record) + "\n")
                stream.flush()
                os.fsync(stream.fileno())
            os.fsync(directory_fd)
        finally:
            os.close(directory_fd)
    except Exception:
        pass  # Missing private evidence must not break aggregate receipts or output.


def _record_lesson_emission(
    manager: "LogManager", outcome: str, context_bytes: int, event_id: str
) -> None:
    """Append aggregate emission evidence; never let telemetry break the hook."""
    try:
        logdir = manager.logdir.resolve()
        record = {
            "record_type": "emission_receipt",
            "receipt_version": 1,
            "event_id": event_id,
            "ts": datetime.now(timezone.utc).isoformat(),
            "runtime": "gptme",
            "session_id": str(logdir),
            "hook": "STEP_PRE",
            "outcome": outcome,
            "bytes": context_bytes,
        }
        with (logdir / "lesson-emissions.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(record) + "\n")
    except Exception:
        pass  # A missing receipt is unknown exposure, never a measured zero.


def auto_include_lessons_hook(
    manager: "LogManager",
) -> Generator[Message | StopPropagation, None, None]:
    """Include lessons and receipt each consumed invocation, including empty ones.

    Bytes measure final UTF-8 context handed to the caller, not provider delivery.
    Exhaustion or early close records once; an unstarted generator records nothing.
    Error outcomes must not be counted as successful empty invocations.
    """
    outcome = "empty"
    context_bytes = 0
    event_id = uuid.uuid4().hex
    evidence = (
        _ItemEvidence(event_id)
        if _selector_env("GPTME_LESSONS_ITEM_RECEIPTS_DIR")
        else None
    )
    try:
        if evidence is not None:
            evidence.intent = next(
                (
                    m.content
                    for m in reversed(manager.log.messages)
                    if m.role == "user" and not (m.metadata or {}).get("context_only")
                ),
                None,
            )
        for message in _auto_include_lessons(manager, evidence):
            if isinstance(message, Message):
                context_bytes += len(message.content.encode("utf-8"))
                outcome = "emitted"
            yield message
    except GeneratorExit:
        raise
    except Exception as e:
        outcome = "error"
        try:
            logger.warning(f"Error during lesson auto-inclusion: {e}")
        except Exception:
            pass  # Logging must not prevent the error receipt or fail-open return.
    except BaseException:
        outcome = "error"
        raise
    finally:
        _record_lesson_emission(manager, outcome, context_bytes, event_id)
        if evidence is not None:
            _record_lesson_items(manager, evidence)


def _auto_include_lessons(
    manager: "LogManager", evidence: _ItemEvidence | None = None
) -> Generator[Message | StopPropagation, None, None]:
    """Hook to automatically include relevant lessons in context.

    Extracts keywords from both user and assistant messages to trigger lessons.

    Args:
        manager: Conversation manager with log and workspace

    Returns:
        Generator of messages to prepend (lessons as system message)
    """
    # Get configuration
    config = get_config()
    auto_include = config.get_env_bool("GPTME_LESSONS_AUTO_INCLUDE", True)
    holdout_lessons = _parse_holdout_lessons(config.get_env("GPTME_LESSONS_HOLDOUT"))

    if not auto_include:
        logger.debug("Auto-inclusion disabled")
        return

    # Get hybrid matching configuration
    use_hybrid = config.get_env_bool("GPTME_LESSONS_USE_HYBRID", False)

    # Session-wide limit (higher default, applies across entire session)
    max_lessons = _int_setting("GPTME_LESSONS_MAX_SESSION", 20)

    # Optional per-turn limit. Unset keeps the old behavior, where a long first
    # prompt can match enough lessons to spend the whole session budget at once
    # and leave nothing for lessons matched later (e.g. by tool errors).
    max_per_turn = _int_setting("GPTME_LESSONS_MAX_PER_TURN", 0)

    # Optional size limits. Lesson count says little about context use: lessons
    # range from a few hundred bytes to over 10 KB, and each one is sent again
    # with every later request.
    max_step_bytes = _int_setting("GPTME_LESSONS_MAX_STEP_BYTES", 0)
    max_session_bytes = _int_setting("GPTME_LESSONS_MAX_SESSION_BYTES", 0)

    # Get session stats and check if we've hit the limit
    stats = _get_session_stats()

    # Get messages from log
    messages = manager.log.messages

    # Get lessons already included (also used to initialize stats on resume)
    included_lessons = _get_included_lessons_from_log(messages)

    # Initialize stats from log if empty (e.g., when resuming a conversation)
    if not stats.unique_lessons and included_lessons:
        stats.unique_lessons.update(included_lessons)
        stats.total_matched = len(included_lessons)
        stats.total_bytes = _included_lesson_bytes(messages)
        logger.debug(
            f"Initialized session stats from log: {len(included_lessons)} lessons"
        )

    if len(stats.unique_lessons) >= max_lessons:
        logger.debug(
            f"Session lesson limit reached ({len(stats.unique_lessons)}/{max_lessons})"
        )
        return

    # Stop before matching: the selector can cost a provider call.
    if 0 < max_session_bytes <= stats.total_bytes + len(_LESSONS_HEADER):
        logger.debug(f"Session lesson bytes used up ({stats.total_bytes} B)")
        return

    if max_per_turn > 0:
        # STEP_PRE repeats after tools; only a new user prompt starts a turn.
        # Harness nudges (e.g. "No tool call detected") are user-role but stay
        # inside the turn. Restore the turn's usage from the log on resume too.
        from .complete import _is_harness_user_message

        turn_start = next(
            (
                i
                for i in range(len(messages) - 1, -1, -1)
                if messages[i].role == "user"
                and not _is_harness_user_message(messages[i])
            ),
            None,
        )
        turn_prompt = messages[turn_start] if turn_start is not None else None
        if turn_prompt is not stats.turn_prompt:
            stats.turn_prompt = turn_prompt
            stats.turn_lessons = _get_included_lessons_from_log(messages[turn_start:])
        remaining_turn_budget = max_per_turn - len(stats.turn_lessons)
        if remaining_turn_budget <= 0:
            logger.debug("Per-turn lesson limit reached")
            return

    # By default the agent's own messages trigger lessons too, which also finds
    # lessons for what it ran into, but most of those matches are incidental.
    if config.get_env_bool("GPTME_LESSONS_MATCH_USER_ONLY", False):
        message_content = _unanswered_user_prompt(messages)
        tools = []
    else:
        message_content = _extract_message_content(messages)
        tools = _extract_recent_tools(messages)

    if not message_content and not tools:
        logger.debug("No message content or tools to match, skipping lesson inclusion")
        return

    # Create match context
    context = MatchContext(
        message=message_content,
        tools_used=tools,
    )

    # Get lesson index and find matching lessons
    index = _get_lesson_index()

    matcher = _get_hybrid_matcher() if use_hybrid else LessonMatcher()

    # Match lessons, plus keyworded memories, against context
    workspace = getattr(manager, "workspace", None)
    if not isinstance(workspace, Path):
        workspace = None
    candidates = index.lessons + _get_memory_lessons(workspace)
    match_results = matcher.match(candidates, context)

    # Holdouts remain ineligible even for explicitly protected guards.
    eligible_matches = [
        match
        for match in match_results
        if not _is_holdout_lesson(match.lesson, holdout_lessons)
    ]
    eligible_matches = refine_matches(eligible_matches, manager, _is_holdout_lesson)

    # Dedup after selection keeps the service's eligible catalog stable.
    # A skill invoked by slash command already has its full body in the log.
    invoked_skills = _invoked_skill_names(messages)
    new_matches = [
        match
        for match in eligible_matches
        if str(match.lesson.path) not in included_lessons
        and str(match.lesson.path) not in stats.unique_lessons
        and (match.lesson.metadata.name or "").strip() not in invoked_skills
    ]
    # Drop inactive manifest stubs before the budgets, so they take no slot.
    new_matches = active_matches(index, new_matches)

    # Take matches in rank order until a count limit is reached. A lesson that
    # does not fit the remaining bytes is skipped whole, never cut, so a smaller
    # one further down can still be included.
    max_new = max_lessons - len(stats.unique_lessons)
    if max_per_turn > 0:
        max_new = min(max_new, remaining_turn_budget)
    byte_limits = []
    if max_step_bytes > 0:
        byte_limits.append(max_step_bytes)
    if max_session_bytes > 0:
        byte_limits.append(max_session_bytes - stats.total_bytes)
    max_bytes = min(byte_limits, default=None)

    content_parts = [_LESSONS_HEADER]
    content_bytes = len(_LESSONS_HEADER)
    selected: list[MatchResult] = []
    rendered_items: list[dict[str, Any]] = []
    for match in new_matches:
        if len(selected) >= max_new:
            break
        lesson = match.lesson
        n_keywords = sum(not m.startswith("bm25:") for m in match.matched_by)
        reasons = [f"{n_keywords} keyword(s)"] if n_keywords else []
        if n_keywords < len(match.matched_by):
            reasons.append("title/description text")
        text = (
            f"\n## {lesson.title}\n"
            f"\n*Path: {lesson.path}*\n"
            f"\n*Category: {lesson.category}*\n"
            f"\n*Matched by: {' + '.join(reasons) or '0 keyword(s)'}*\n"
            f"\n{lesson.body}\n"
        )
        text_bytes = len(text.encode("utf-8"))
        if max_bytes is not None and content_bytes + text_bytes > max_bytes:
            logger.debug(f"Lesson over the byte limit: {lesson.path} ({text_bytes} B)")
            continue
        selected.append(match)
        content_parts.append(text)
        content_bytes += text_bytes
        if evidence is not None:
            rendered_items.append(
                {
                    "item_id": str(lesson.path),
                    "text": text,
                    "content_hash": hashlib.sha256(text.encode("utf-8")).hexdigest(),
                    "advisory": not is_protected_lesson(lesson, _is_holdout_lesson),
                }
            )

    if len(selected) < len(new_matches):
        logger.debug(f"Limits kept {len(selected)} of {len(new_matches)} lessons")
    new_matches = selected
    if not new_matches:
        logger.debug("No new lessons to include")
        return

    lesson_msg = Message(
        role="system",
        content="".join(content_parts),
        hide=True,  # Hide from user-facing output
    )

    # Update session statistics
    for match in new_matches:
        path_str = str(match.lesson.path)
        stats.unique_lessons.add(path_str)
        stats.turn_lessons.add(path_str)
        stats.lesson_titles[path_str] = match.lesson.title
    stats.total_matched += len(new_matches)
    stats.total_bytes += content_bytes

    titles = [str(match.lesson.title) for match in new_matches]
    titles_list = "\n".join(f"- {title}" for title in titles)
    # debug-level: session-end stats (session_end_lessons_hook) report this
    # in the right place; info-level spam here fires mid-reply at hook time.
    logger.debug(f"Auto-included {len(new_matches)} lessons:\n{titles_list}")

    if evidence is not None:
        evidence.items.extend(rendered_items)
    yield lesson_msg


def session_end_lessons_hook(
    manager: "LogManager", **kwargs
) -> Generator[Message | StopPropagation, None, None]:
    """Hook to print lesson statistics at end of session.

    Args:
        manager: Conversation manager with log and workspace
        **kwargs: Additional arguments (e.g., logdir)

    Yields:
        Nothing (just logs statistics)
    """
    from ..util import console

    stats = _session_stats_var.get()
    if stats is None or stats.total_matched == 0:
        return

    # Print summary to console (not in quiet/JSON sessions, e.g. thread-mode
    # subagents, whose stdout is shared with a possibly-capturing parent)
    from ..message import is_output_json, is_output_quiet

    if is_output_json() or is_output_quiet():
        _reset_session_stats()
        return
    console.print(
        f"[dim]Lessons: {len(stats.unique_lessons)} unique lessons included "
        f"({stats.total_matched} total matches)[/dim]"
    )

    # Reset stats for next session
    _reset_session_stats()

    # Don't yield any messages - just log
    yield from ()


# Tool specification (for /tools command)
tool = ToolSpec(
    name="lessons",
    desc="Lesson system for structured guidance",
    instructions="""
Lessons are auto-injected when keywords or tools match; follow the ones already
in context without re-reading them. Use `/lesson search <topic>`, `/lesson list`,
or `/lesson refresh` only when needed.
""".strip(),
    examples="",
    functions=[],
    hooks={
        "auto_include_lessons": (
            HookType.STEP_PRE.value,
            auto_include_lessons_hook,
            5,  # Medium priority
        ),
        "session_end_lessons": (
            HookType.SESSION_END.value,
            session_end_lessons_hook,
            5,  # Medium priority
        ),
    },
    commands={
        "lesson": handle_lesson_command,
    },
)
