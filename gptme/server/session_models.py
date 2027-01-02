"""Session data models — ToolStatus, ToolExecution, ConversationSession, SessionManager.

Extracted from api_v2_sessions.py to separate data definitions from
execution logic and Flask route handlers.
"""

import hashlib
import logging
import os
import sys
import threading
import uuid
from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from enum import Enum
from pathlib import Path
from typing import TYPE_CHECKING, Any

from ..hooks import HookType, trigger_hook
from ..lessons.skill_events import SkillPhase, record_skill_phase
from ..message import Message
from ..session import BaseSession
from ..tools import ToolUse
from ..util.interrupt import (
    clear_pending,
    kill_processes,
    raise_in_thread,
    start_tracking,
    stop_tracking,
)
from .api_v2_common import EventType, tool_edit_refusal

if TYPE_CHECKING:
    from ..config import ChatConfig
    from ..logmanager import LogManager
    from .acp_session_runtime import AcpSessionRuntime
    from .streamed_reply import StreamedReply

logger = logging.getLogger(__name__)


def _resolve_watch_wake_model(config_model: str | None) -> str | None:
    """Resolve a wake model independently of the notifying thread's context.

    Idle conversations often persist ``config.model is None`` and use the
    server default. ``get_default_model()`` is a ContextVar that is only
    propagated into Flask request threads, so completion monitors can see
    ``None`` even when the server has a usable default.
    """
    if config_model:
        return config_model
    try:
        from flask import current_app, has_app_context

        if has_app_context():
            stored = current_app.config.get("SERVER_DEFAULT_MODEL")
            if stored is not None:
                return stored.full if hasattr(stored, "full") else str(stored)
    except ImportError:
        pass
    if SessionManager._server_default_model_full:
        return SessionManager._server_default_model_full
    from ..llm.models import get_default_model

    default_model = get_default_model()
    if default_model is not None:
        return default_model.full
    return None


class ToolStatus(Enum):
    """Status of a tool execution."""

    PENDING = "pending"
    EXECUTING = "executing"
    COMPLETED = "completed"
    SKIPPED = "skipped"
    FAILED = "failed"
    DENIED = "denied"


# Shown on a restored approval. An idle session is evicted like a restart does.
RESTORED_NOTE = (
    "Not run: the server restarted or this chat went idle before you answered."
)


@dataclass
class ToolExecution:
    """Tracks a tool execution."""

    tool_id: str
    tooluse: ToolUse
    status: ToolStatus = ToolStatus.PENDING
    auto_confirm: bool = False
    started_at: float | None = None
    branch: str = "main"
    # Timestamp of the assistant message that requested this tool. Used to
    # rebind parser provenance and find the call's position for result metadata.
    assistant_msg_timestamp: datetime | None = None
    # Request-scoped response limit from the originating /step call. Forwarded
    # through confirm/edit/skip continuations so a later provider call still
    # honors the original override instead of falling back to ChatConfig.
    max_tokens: int | None = None
    temperature: float | None = None
    top_p: float | None = None
    stream: bool | None = None
    workspace: Path | None = None
    # Generation epoch this tool belongs to. The continuation election only
    # waits for outstanding tools from its own epoch: a tool queued before a
    # newer turn must not block that turn's reply, and a stale tool must not
    # start one.
    step_seq: int | None = None
    # Why this tool needs no manual confirmation: "turn" (request flag or
    # count grant), "session_policy" (the saved conversation policy, which
    # an explicit revocation withdraws while the tool has not started) or
    # "risk_class" (see risk_approval, rechecked before a queued tool runs).
    approval_source: str | None = None
    # Set with approval_source "risk_class", for clients to show.
    risk_class: str | None = None
    approval_reason: str | None = None
    # What the guardrail warns about, for clients to show before the approval.
    guardrail_warning: str | None = None
    # What a save changes in the existing file, for clients to show.
    save_diff: str | None = None
    # Which check wrote it (see ConversationSession.next_guardrail_check).
    guardrail_check: int = 0
    registered_at: datetime = field(
        default_factory=lambda: datetime.now(tz=timezone.utc)
    )
    # Left waiting by an earlier server run (see pending_approvals). It never
    # started, and only an explicit approval of this very call may start it.
    restored: bool = False

    def __post_init__(self) -> None:
        if self.tooluse.tool == "memory":
            from ..tools.memory import prepare_pending_memory

            self.tooluse = prepare_pending_memory(
                self.tooluse, workspace=self.workspace
            )
        elif self.tooluse.tool == "mcp":
            from ..tools.mcp import prepare_pending_mcp

            self.tooluse = prepare_pending_mcp(self.tooluse)

    def to_pending_dict(self) -> dict:
        """One approval payload for initial detection, rerun and reconnect."""
        tooluse = {
            "tool": self.tooluse.tool,
            "args": self.tooluse.args,
            "content": self.tooluse.content,
            "kwargs": self.tooluse.kwargs,
            # Lets clients hide Edit instead of offering a POST the server refuses.
            "editable": tool_edit_refusal(self.tooluse) is None,
        }
        header = self.tooluse.confirmation_header
        if self.restored:
            header = f"{RESTORED_NOTE}\n\n{header}" if header else RESTORED_NOTE
        if header is not None:
            tooluse["confirmation_header"] = header
        if self.guardrail_warning is not None:
            tooluse["guardrail_warning"] = self.guardrail_warning
        if self.save_diff is not None:
            tooluse["diff"] = self.save_diff
        return {
            "tool_id": self.tool_id,
            "tooluse": tooluse,
            "auto_confirm": self.auto_confirm,
            "approval_source": self.approval_source,
            "risk_class": self.risk_class,
            "approval_reason": self.approval_reason,
        }


@dataclass
class PendingToolContinuation:
    """Deferred per-branch tool continuation waiting for the conversation to go idle."""

    session: "ConversationSession"
    model: str
    workspace: Path
    branch: str
    step_seq: int
    max_tokens: int | None = None
    temperature: float | None = None
    top_p: float | None = None
    stream: bool | None = None


@dataclass
class ConversationSession(BaseSession):
    """Session for a conversation.

    Extends BaseSession with server-specific fields for event streaming,
    tool execution tracking, and client management.

    Inherited from BaseSession:
        id: str - Session identifier
        conversation_id: str | None - Conversation/log identifier
        active: bool - Whether session is active
        created_at: datetime - Session creation timestamp
        last_activity: datetime - Last activity timestamp

    Server-specific fields:
        generating: bool - Whether LLM is currently generating
        events: list - Event queue for SSE streaming
        pending_tools: dict - Tools awaiting confirmation
        auto_confirm_count: int - Auto-confirm counter
        clients: set - Connected client IDs
        event_flag: Event - Threading event for notifications
    """

    # Server-specific fields (all have defaults, required for dataclass inheritance)
    generating: bool = False
    # Branch of the current generation reservation; None until one is admitted.
    generating_branch: str | None = None
    # When a turn last began on request (step, rerun) or by background work.
    woken_at: float = 0.0
    # Plain serialized metadata from the generation worker, replaced atomically
    # under step_lock. Request threads must not introspect their own toolchain.
    tool_palette: dict[str, Any] | None = field(default=None, repr=False)
    generating_since: datetime | None = (
        None  # When generation started (for stuck detection)
    )
    # Set by an interrupt that actually revokes active work; cleared when a new
    # user-authorized generation chain is successfully dispatched. Tells tool
    # workers not to continue the agent loop after their current tool completes.
    interrupted: bool = False
    # Set on every session by a user stop, idle or not, and cleared on every
    # session when a new turn is reserved (step, rerun, tool confirm, A2A or
    # watch wake). Unlike ``interrupted``, step start does not reset it, so a
    # stop on an idle session still blocks a later background-shell completion
    # or peer wake from restarting the conversation (#5617).
    shell_wake_stopped: bool = False
    last_error: str | None = None
    # Text of the running generation, for a stop to save. Swap it under
    # step_lock; only the worker that set it adds chunks.
    streamed_reply: "StreamedReply | None" = field(default=None, repr=False)
    events: list[EventType] = field(default_factory=list)
    _events_offset: int = 0  # number of events trimmed from front of list
    pending_tools: dict[str, ToolExecution] = field(default_factory=dict)
    # Number of the newest check of the waiting calls' guardrail warnings.
    _guardrail_checks: int = 0
    # Saved reply whose calls are not registered yet (post-generation hooks and
    # auto-naming may block). Guard with step_lock, like reply commit/registration.
    _unregistered_tool_branch: str | None = None
    # Identity of the generated native-call reply on each branch. Hooks can add
    # their own assistant messages before registration, so log position is not
    # reply identity. Retain across failed cleanup retries; retire once the
    # current batch drains or cleanup succeeds.
    _tool_reply_timestamps: dict[str, datetime] = field(default_factory=dict)
    # Native calls (reply timestamp, call id) restored after a restart and then
    # passed over by a new turn. They are known not to have run.
    _unrun_calls: set[tuple[datetime, str]] = field(default_factory=set)
    # Failed interrupt cleanup outlives pending/finished workers. Retry via
    # interrupt before allowing another generation into the conversation.
    _failed_cleanup_branches: set[str] = field(default_factory=set)
    # Tools that have been popped from pending_tools but not yet written their
    # results. Used to prevent the continuation step from starting before all
    # concurrent tool threads have finished writing.
    _executing_tools: set[str] = field(default_factory=set)
    # Epoch each executing tool was queued under (see ToolExecution.step_seq).
    # Guard with conversation_lock, alongside _executing_tools.
    _executing_tool_epochs: dict[str, int] = field(default_factory=dict)
    # Log branch of each claimed tool, so an interrupt can answer its call.
    _executing_tool_branches: dict[str, str] = field(default_factory=dict)
    # Claimed tools revoked by an interrupt, which already answered their call.
    _revoked_tools: set[str] = field(default_factory=set)
    # Claimed tools that a user stop reached; they must not start any more.
    _stopped_tools: set[str] = field(default_factory=set)
    # Bounded, conversation-local approval receipts. Guard with conversation_lock;
    # duplicates must not schedule another worker or masquerade as missing tools.
    handled_tools: dict[str, None] = field(default_factory=dict)
    auto_confirm_count: int = 0
    clients: set[str] = field(default_factory=set)
    event_flag: threading.Event = field(default_factory=threading.Event)
    # Lock for atomic check-and-set of the generating flag in /step.
    # Prevents concurrent requests from both reading False before either writes True.
    step_lock: threading.Lock = field(default_factory=threading.Lock, repr=False)
    # Lock guarding append, trim and read of events list to prevent concurrent
    # modifications from losing events or giving inconsistent indices.
    _events_lock: threading.Lock = field(default_factory=threading.Lock, repr=False)
    # Condition over _events_lock. Pollers (/step startup, A2A SendMessage) wait
    # on it instead of clearing event_flag, which SSE streams share.
    _events_cond: threading.Condition = field(init=False, repr=False)
    # Monotonically increasing generation epoch. Interrupts revoke the current
    # epoch; successful user dispatches and tool continuations claim a new one.
    # Tool workers compare their captured epoch before releasing or continuing.
    step_seq: int = 0
    # A peer wake promotes an observer to a writer until session removal.
    # Protected by step_lock; worker pins defer release during session removal.
    writer_manager: "LogManager | None" = field(default=None, repr=False)

    _writer_workers: int = field(default=0, repr=False)
    _writer_closing: bool = field(default=False, repr=False)

    def next_guardrail_check(self) -> int:
        """Number a check of the waiting calls. Call under conversation_lock."""
        self._guardrail_checks += 1
        return self._guardrail_checks

    def retain_writer_worker(self) -> bool:
        """Pin session ownership before dispatch, including tool continuations."""
        with self.step_lock:
            if self.writer_manager is None:
                return False
            self._writer_workers += 1
            return True

    def release_writer_worker(self) -> None:
        """Drop a worker pin; the last worker finishes deferred session cleanup."""
        with self.step_lock:
            self._writer_workers -= 1
            self._release_writer_if_idle()

    def release_writer(self) -> None:
        """Close ownership after removal/failure, once dispatched work exits."""
        with self.step_lock:
            self._writer_closing = True
            self._release_writer_if_idle()

    def _release_writer_if_idle(self) -> None:
        """Called under step_lock; never unlock underneath a running worker."""
        if self._writer_closing and not self._writer_workers:
            manager, self.writer_manager = self.writer_manager, None
            if manager is not None:
                manager.__exit__(None, None, None)

    # Whether the task interrupted by a compaction checkpoint request still
    # owed a model response. Set when the request is injected (the request
    # message itself is excluded from the compacted view); consumed by the
    # step that completes the checkpoint turn to resume the task.
    checkpoint_needs_continuation: bool = False

    # Invocation ownership follows this session across generation/tool workers.
    # Access these fields only while holding step_lock.
    skill_invocation_ids: set[str] = field(default_factory=set)
    skill_logdir: Path | None = None
    skill_branch: str | None = None

    # ACP-backed subprocess session (opt-in via use_acp=True in step request)
    use_acp: bool = False
    acp_runtime: "AcpSessionRuntime | None" = field(default=None, repr=False)
    acp_send_history: bool = False
    # Index of the last user message processed through ACP mode.
    # Prevents duplicate /step calls from re-sending the same user message.
    acp_last_user_msg_index: int = -1

    # Maximum events to keep in memory per session before trimming.
    # Each LLM token generates one event, so a 10K-token response = 10K events.
    # At ~200 bytes/event, 10K events ≈ 2MB. We trim to keep_last when exceeded.
    _MAX_EVENTS = 10_000
    _KEEP_EVENTS = 1_000

    def remember_handled_tool(self, tool_id: str) -> None:
        """Retain recent approvals, including server-scheduled auto-confirm tools."""
        self.handled_tools[tool_id] = None
        if len(self.handled_tools) > 256:
            self.handled_tools.pop(next(iter(self.handled_tools)))

    def track_skill_turn(
        self, logdir: Path, branch: str, messages: list[Message]
    ) -> None:
        """Own only skill prompts in the latest user turn, never the whole ledger."""
        invocation_ids: set[str] = set()
        seen_user = False
        for msg in reversed(messages):
            if msg.role == "assistant" and seen_user:
                break
            if msg.role == "user":
                seen_user = True
                if msg.metadata and (
                    invocation_id := msg.metadata.get("skill_invocation_id")
                ):
                    invocation_ids.add(invocation_id)
        if self.skill_branch != branch or self.skill_invocation_ids != invocation_ids:
            self.finish_skill_turn("abandoned")
        self.skill_logdir = logdir
        self.skill_branch = branch
        self.skill_invocation_ids = invocation_ids

    def finish_skill_turn(
        self, phase: SkillPhase, *, error_type: str | None = None
    ) -> None:
        """Record evidence for this owner's invocations; caller holds step_lock."""
        if self.skill_logdir is not None:
            for invocation_id in self.skill_invocation_ids:
                record_skill_phase(
                    self.skill_logdir, invocation_id, phase, error_type=error_type
                )
        self.skill_invocation_ids.clear()

    def __post_init__(self) -> None:
        self._events_cond = threading.Condition(self._events_lock)

    @property
    def events_count(self) -> int:
        """Absolute event count (including trimmed events)."""
        with self._events_lock:
            return self._events_offset + len(self.events)

    def get_events_since(self, abs_index: int) -> list[EventType]:
        """Get events from an absolute index (accounting for trimmed events)."""
        rel_index = max(0, abs_index - self._events_offset)
        return self.events[rel_index:]

    def trim_events(self) -> None:
        """Trim old events when the list exceeds _MAX_EVENTS.

        Trims regardless of connected clients. Readers already address events
        by absolute index (_events_offset), so trimming the front does not break
        in-flight SSE streams.
        """
        with self._events_lock:
            if len(self.events) <= self._MAX_EVENTS:
                return
            trim_count = len(self.events) - self._KEEP_EVENTS
            self._events_offset += trim_count
            self.events = self.events[trim_count:]

    def read_events(self, abs_index: int) -> tuple[list[EventType], int]:
        """Read events from an absolute index atomically.

        Returns the batch of events and the index after them, guaranteeing
        that the caller can resume from that index without skipping or
        duplicating events even if trims happen concurrently.
        """
        with self._events_lock:
            rel_index = max(0, abs_index - self._events_offset)
            events = self.events[rel_index:]
            next_abs_index = self._events_offset + len(self.events)
            return events, next_abs_index

    def append_event(self, event: EventType) -> None:
        """Append an event and trim if needed."""
        with self._events_cond:
            self.events.append(event)
            # Call trim while holding the lock to ensure atomic append+trim
            if len(self.events) > self._MAX_EVENTS:
                trim_count = len(self.events) - self._KEEP_EVENTS
                self._events_offset += trim_count
                self.events = self.events[trim_count:]
            self._events_cond.notify_all()

    def wait_for_events(self, abs_index: int, timeout: float) -> bool:
        """Wait until the absolute event count exceeds ``abs_index``, or time out.

        Returns whether it did. Unlike ``event_flag.clear(); event_flag.wait()``,
        this leaves the flag alone, so it cannot swallow a wake-up meant for an
        SSE stream.
        """
        with self._events_cond:
            # The condition already holds _events_lock, so read the count
            # directly; events_count would try to take the lock again.
            return self._events_cond.wait_for(
                lambda: self._events_offset + len(self.events) > abs_index,
                timeout=timeout,
            )


_ConfigSig = tuple[int, int, int, int, str]
# Marks a wake that waits for another process to close the conversation. No
# config.toml has this signature, so the monitor retries on every poll.
_HELD_ELSEWHERE: _ConfigSig = (0, 0, 0, 0, "held")


def _config_toml_stat(logdir: Path) -> _ConfigSig | None:
    """Return a change signature for ``logdir/config.toml``, or None.

    Stat fields alone miss an in-place same-size rewrite that lands inside the
    filesystem's timestamp granularity, so the file's content digest is part of
    the signature. A conversation config is a few hundred bytes.
    """
    path = logdir / "config.toml"
    try:
        st = path.stat()
        digest = hashlib.blake2b(path.read_bytes(), digest_size=8).hexdigest()
    except OSError:
        return None
    return (st.st_mtime_ns, st.st_ctime_ns, st.st_size, st.st_ino, digest)


class SessionManager:
    """Manages conversation sessions.

    Thread-safe: all access to ``_sessions`` and ``_conversation_sessions``
    is serialized through ``_lock``.  Long-running side-effects (hook
    triggers, ACP runtime cleanup) run outside the lock to avoid blocking
    concurrent readers.
    """

    _sessions: dict[str, ConversationSession] = {}
    _conversation_sessions: dict[str, set[str]] = defaultdict(set)
    # Kept for the process lifetime. Conversation IDs are durable and their
    # per-ID locks are tiny; retaining them avoids replacing a lock while a
    # request still holds it after the final session is removed.
    _conversation_locks: dict[str, threading.RLock] = {}
    # Slash commands may perform slow LLM/tool work outside the conversation lock.
    # This reservation keeps generation and mutations from racing that work.
    _active_commands: set[str] = set()
    # Deferred per-branch tool continuations waiting for another active session,
    # tool, or command on the same conversation to finish. Keyed by
    # conversation_id -> branch so same-branch completions coalesce while
    # distinct branches keep their follow-up replies.
    _pending_continuations: dict[str, dict[str, PendingToolContinuation]] = defaultdict(
        dict
    )
    _lock = threading.Lock()
    # Captured at server startup / default-model persist so background
    # watch-wake threads can resolve a model without Flask request context
    # or the notifying thread's ContextVar.
    _server_default_model_full: str | None = None
    # The server's ``--tools`` allowlist (None = unrestricted), for step
    # threads that have no Flask app context.
    _server_tool_allowlist: list[str] | None = None
    # Conversations whose last event wake deferred because config.toml was
    # degraded/unreadable, mapped to that file's stat signature so the
    # background monitor retries once config.toml changes on disk. Also holds
    # _HELD_ELSEWHERE while a terminal has the conversation open.
    _degraded_event_wake_stats: dict[str, _ConfigSig | None] = {}
    # Post-repair retry polls spent per conversation. The marker outlives the
    # first retry for a few polls: the failing caller records it *before* it
    # queues its event, so a repair landing in that gap would otherwise find
    # an empty queue and drop the marker the late event needed.
    _repaired_wake_polls: dict[str, int] = {}
    _REPAIRED_WAKE_MAX_POLLS = 5
    # Serializes retry_deferred_watch_wakes per conversation: concurrent
    # callers (step end, config PATCH, the peer-wake monitor) would otherwise
    # interleave take/requeue and deliver subagent completions out of order.
    # Kept for the process lifetime like _conversation_locks: eviction must not
    # replace a lock a retry still holds, or two retries run side by side.
    _retry_wake_locks: dict[str, threading.RLock] = {}

    @classmethod
    def set_server_default_model(cls, model: str | None) -> None:
        """Record the process-wide server default model for watch-wake."""
        cls._server_default_model_full = model

    @classmethod
    def set_server_tool_allowlist(cls, allowlist: list[str] | None) -> None:
        """Record the process-wide ``--tools`` allowlist for step threads."""
        from ..config.core import allow_conversation_mcp_servers

        cls._server_tool_allowlist = None if allowlist is None else list(allowlist)
        allow_conversation_mcp_servers(allowlist is None)

    @classmethod
    def restricts_tools(cls) -> bool:
        """Whether the server runs with a ``--tools`` allowlist."""
        return cls._server_tool_allowlist is not None

    @classmethod
    def clamp_to_server_tools(cls, tools: list[str] | None) -> list[str] | None:
        """The tools a step may load: ``tools`` cut to the ``--tools`` allowlist.

        Every way a conversation is created (tasks, agents, transcripts, A2A,
        ...) ends in a step, so the bound is enforced here rather than at each
        creation path. ``None`` (all tools) means the allowlist itself.
        Presets, globs and hint patterns resolve to the concrete names they
        match, of which only the allowlisted ones are kept. Unrestricted servers
        get ``tools`` back unchanged.
        """
        allowlist = cls._server_tool_allowlist
        if allowlist is None:
            return tools
        from ..tools import get_toolchain
        from ..tools._allowlist import (
            TOOL_PRESETS,
            is_hint_pattern,
            tool_matches_allowlist,
        )

        allowed = {t.name for t in get_toolchain(allowlist, strict=False)}
        allowed.update(allowlist)
        clamped: list[str] = []
        for entry in allowlist if tools is None else tools:
            pattern = (
                entry in TOOL_PRESETS
                or is_hint_pattern(entry)
                or any(c in entry for c in "*?[")
            )
            # A saved name can belong to an MCP server of the conversation's own
            # workspace, which is not visible here: compare it with the patterns too.
            if not pattern and (
                entry in allowed or tool_matches_allowlist(entry, allowlist)
            ):
                names = [entry]
            else:
                found = [t.name for t in get_toolchain([entry], strict=False)]
                names = [n for n in found if n in allowed]
            clamped += [n for n in names if n not in clamped]
        return clamped

    @classmethod
    def release_shell_wake_hold(
        cls, conversation_id: str
    ) -> list[tuple["ConversationSession", bool]]:
        """Clear the idle-stop shell-wake hold on every session (#5617).

        A stop sets the hold conversation-wide and shell wakes are keyed on the
        job's origin session, so a resume from any tab must release it on all
        of them. Caller holds ``conversation_lock``. Returns the previous
        values so a failed dispatch can restore them.
        """
        previous = []
        for sess in cls.get_sessions_for_conversation(conversation_id):
            previous.append((sess, sess.shell_wake_stopped))
            sess.shell_wake_stopped = False
        return previous

    @classmethod
    def clear_interrupted(
        cls, conversation_id: str
    ) -> list[tuple["ConversationSession", bool]]:
        """Clear the stale interrupt marker on every session (#6179).

        ``/interrupt`` sets ``interrupted`` on the generating session, but a
        resume from any tab is a conversation-wide decision.  Leaving the
        sibling marker set makes a later peer wake refuse to dispatch when it
        happens to pick that session as the most recently active one.  Caller
        holds ``conversation_lock``.  Returns the previous values so a failed
        dispatch can restore them.
        """
        previous = []
        for sess in cls.get_sessions_for_conversation(conversation_id):
            previous.append((sess, sess.interrupted))
            sess.interrupted = False
        return previous

    @classmethod
    def conversation_lock(cls, conversation_id: str) -> threading.RLock:
        """Return the lock serializing generation-sensitive conversation work."""
        with cls._lock:
            lock = cls._conversation_locks.get(conversation_id)
            if lock is None:
                lock = threading.RLock()
                cls._conversation_locks[conversation_id] = lock
            return lock

    @classmethod
    def command_is_active(cls, conversation_id: str) -> bool:
        """Return whether a synchronous command owns the conversation."""
        with cls._lock:
            return conversation_id in cls._active_commands

    @classmethod
    def start_command(cls, conversation_id: str) -> None:
        """Reserve a conversation for synchronous command execution."""
        with cls._lock:
            cls._active_commands.add(conversation_id)

    @classmethod
    def finish_command(cls, conversation_id: str) -> None:
        """Release a synchronous command reservation."""
        with cls._lock:
            cls._active_commands.discard(conversation_id)
        # Evict after releasing _lock: _evict_idle_conversation_state takes the
        # same non-reentrant lock. A live session or a newly started command
        # makes this a no-op.
        cls._evict_idle_conversation_state(conversation_id, None)
        # Completions queued while the command owned the conversation are
        # retried only on reservation release. Without this, an idle chat
        # stays asleep until the next manual step. Never let a retry failure
        # surface through the command finally-block.
        try:
            from .session_step import _drain_pending_tool_continuations

            if not _drain_pending_tool_continuations(conversation_id):
                cls.retry_deferred_watch_wakes(conversation_id)
        except Exception:
            logger.warning(
                "Could not retry deferred watch wakes after command release for %s",
                conversation_id,
                exc_info=True,
            )

    @classmethod
    def create_session(cls, conversation_id: str) -> ConversationSession:
        """Create a new session for a conversation."""
        session_id = str(uuid.uuid4())
        session = ConversationSession(id=session_id, conversation_id=conversation_id)
        with cls._lock:
            cls._sessions[session_id] = session
            cls._conversation_sessions[conversation_id].add(session_id)
        return session

    @classmethod
    def attach_client(
        cls, session: ConversationSession, client_id: str
    ) -> ConversationSession:
        """Register an SSE client on ``session`` atomically with eviction.

        The client is added under ``_lock``, so ``clean_inactive_sessions``
        cannot evict the session between the events route looking it up and the
        stream registering its client. If the session was evicted before this
        call, a fresh session for the same conversation is created and returned
        instead, so the ``connected`` event never announces an ID the manager no
        longer holds.
        """
        conversation_id = session.conversation_id
        if conversation_id is None:
            raise ValueError("Server sessions must have conversation_id")
        with cls._lock:
            if cls._sessions.get(session.id) is not session:
                session = ConversationSession(
                    id=str(uuid.uuid4()), conversation_id=conversation_id
                )
                cls._sessions[session.id] = session
                cls._conversation_sessions[conversation_id].add(session.id)
            session.clients.add(client_id)
        return session

    @classmethod
    def get_session(cls, session_id: str) -> ConversationSession | None:
        """Get a session by ID."""
        with cls._lock:
            return cls._sessions.get(session_id)

    @classmethod
    def get_all_sessions(cls) -> list[tuple[str, ConversationSession]]:
        """Return a snapshot of all (session_id, session) pairs."""
        with cls._lock:
            return list(cls._sessions.items())

    @classmethod
    def get_sessions_for_conversation(
        cls,
        conversation_id: str,
    ) -> list[ConversationSession]:
        """Get all sessions for a conversation."""
        with cls._lock:
            return [
                cls._sessions[sid]
                for sid in list(cls._conversation_sessions.get(conversation_id, set()))
                if sid in cls._sessions
            ]

    @classmethod
    def active_conversation_ids(cls) -> list[str]:
        """Conversation IDs with at least one live session.

        Used by the peer wake poller so it only inspects conversations a
        server actually owns.
        """
        with cls._lock:
            return list(cls._conversation_sessions.keys())

    @classmethod
    def latest_step_session(cls, conversation_id: str) -> ConversationSession | None:
        """The running or most recently started step, rather than its viewers.

        Events touch every observer's last_activity. Turn admission's woken_at
        survives completion and identifies the session whose last_error applies.
        Before any turn, retain the most recently active session as a fallback.
        """
        return max(
            cls.get_sessions_for_conversation(conversation_id),
            key=lambda session: (
                session.generating,
                session.woken_at,
                session.last_activity,
            ),
            default=None,
        )

    @classmethod
    def conversation_generating(cls, conversation_id: str) -> bool:
        """Return whether any session for the conversation is generating.

        The ``generating`` flag is session-scoped, but generation writes to the
        conversation's shared log — so reservation checks must consider all
        sessions for the conversation, not just the requesting one.
        """
        return any(
            session.generating
            for session in cls.get_sessions_for_conversation(conversation_id)
        )

    @classmethod
    def conversation_executing_tools(cls, conversation_id: str) -> bool:
        """Return whether any session for the conversation is executing a tool."""
        return any(
            session._executing_tools
            for session in cls.get_sessions_for_conversation(conversation_id)
        )

    @classmethod
    def conversation_executing_tool_ids(cls, conversation_id: str) -> list[str]:
        """Return the IDs of every tool the conversation is actively executing.

        Spans all sessions: a reconnecting viewer sits on a different session
        than the one running the tool. Revoked tools are left out, because an
        interrupt already answered their call. Caller holds
        ``conversation_lock``; the result is sorted for a stable payload.
        """
        return sorted(
            tool_id
            for session in cls.get_sessions_for_conversation(conversation_id)
            for tool_id in list(session._executing_tools)
            if tool_id not in session._revoked_tools
        )

    @classmethod
    def conversation_executing_current_tools(cls, conversation_id: str) -> bool:
        """Return whether a tool that can still start a reply is executing.

        Reply reservations and new messages wait only on these. A tool from an
        older epoch was revoked by an interrupt: it never elects a reply and may
        be hung. Edits, deletes, forks and config updates use
        ``conversation_executing_tools``, which also waits for revoked tools. A tool without an epoch is not yet claimed by
        its worker and counts as current. Caller holds ``conversation_lock``.
        """
        return any(
            session._executing_tool_epochs.get(tool_id, session.step_seq)
            == session.step_seq
            for session in cls.get_sessions_for_conversation(conversation_id)
            for tool_id in list(session._executing_tools)
        )

    @classmethod
    def queue_tool_continuation(
        cls, conversation_id: str, continuation: PendingToolContinuation
    ) -> None:
        """Queue a deferred tool continuation for ``continuation.branch``."""
        with cls._lock:
            cls._pending_continuations[conversation_id][continuation.branch] = (
                continuation
            )

    @classmethod
    def clear_pending_continuations(
        cls, conversation_id: str, branch: str | None = None
    ) -> None:
        """Drop queued tool continuations for a conversation (or a single branch)."""
        with cls._lock:
            if branch is None:
                cls._pending_continuations.pop(conversation_id, None)
                return
            per_branch = cls._pending_continuations.get(conversation_id)
            if per_branch is not None:
                per_branch.pop(branch, None)
                if not per_branch:
                    cls._pending_continuations.pop(conversation_id, None)

    @classmethod
    def pop_pending_continuation(
        cls, conversation_id: str
    ) -> PendingToolContinuation | None:
        """Pop the oldest queued per-branch continuation for ``conversation_id``."""
        with cls._lock:
            per_branch = cls._pending_continuations.get(conversation_id)
            if not per_branch:
                return None
            branch, continuation = next(iter(per_branch.items()))
            del per_branch[branch]
            if not per_branch:
                cls._pending_continuations.pop(conversation_id, None)
            return continuation

    @classmethod
    def _drop_session_pending_continuations_locked(
        cls, conversation_id: str, session: ConversationSession
    ) -> None:
        """Drop queued continuations owned by ``session``; caller holds ``_lock``."""
        per_branch = cls._pending_continuations.get(conversation_id)
        if per_branch is None:
            return
        for br in [b for b, cont in per_branch.items() if cont.session is session]:
            del per_branch[br]
        if not per_branch:
            cls._pending_continuations.pop(conversation_id, None)

    @classmethod
    def add_event(cls, conversation_id: str, event: EventType) -> None:
        """Add an event to all sessions for a conversation."""
        sessions = cls.get_sessions_for_conversation(conversation_id)
        for session in sessions:
            session.append_event(event)
            session.touch()
            session.event_flag.set()
        if event.get("type") == "step_complete":
            from .a2a_peers import on_step_complete

            on_step_complete(conversation_id)

    @classmethod
    def conversation_pending_call_cleanup(cls, conversation_id: str) -> bool:
        """Whether saved native calls still need interruption results."""
        return any(
            item._unregistered_tool_branch is not None or item._failed_cleanup_branches
            for item in cls.get_sessions_for_conversation(conversation_id)
        )

    @classmethod
    def _conversation_busy(
        cls, conversation_id: str, sessions: list[ConversationSession]
    ) -> bool:
        """Whether generation, a command, or a tool owns the conversation.

        Shared by the watch and peer wake paths so the two cannot drift on
        what "idle enough to reserve a step" means.
        """
        return (
            cls.conversation_generating(conversation_id)
            or cls.command_is_active(conversation_id)
            or cls.conversation_pending_call_cleanup(conversation_id)
            or any(item.pending_tools or item._executing_tools for item in sessions)
        )

    @classmethod
    def _dispatch_reserved_step(
        cls,
        conversation_id: str,
        session: ConversationSession,
        model: str,
        config: "ChatConfig",
        *,
        branch: str,
        step_seq: int,
        source: str,
        writer_pinned: bool = False,
    ) -> bool:
        """Dispatch a step already reserved by a wake path.

        Shared by the watch and peer wakes so the dispatch block cannot
        drift. Returns True whenever the message was persisted, even if the
        dispatch failed: a False would let the caller drain-and-requeue the
        same event and duplicate it. On dispatch failure the reservation is
        released and clients receive an explicit error requiring a manual step;
        persisted inputs are not automatically replayed by the queue poller.
        A peer reservation pin bridges removal until the worker pins ownership.
        """
        from .session_step import _start_step_thread

        try:
            started = _start_step_thread(
                conversation_id,
                session,
                model,
                config.workspace,
                branch=branch,
                reserved=True,
                step_seq=step_seq,
                inherit_context=False,
            )
            if not started:
                logger.warning(
                    "%s wake persisted for %s but dispatch did not start",
                    source,
                    conversation_id,
                )
                with session.step_lock:
                    if session.step_seq == step_seq:
                        session.generating = False
                        session.generating_since = None
                if source == "Peer":
                    cls._peer_dispatch_failed(conversation_id, session)
            return True
        except Exception:
            logger.warning(
                "%s wake persisted for %s but dispatch failed",
                source,
                conversation_id,
                exc_info=True,
            )
            with session.step_lock:
                if session.step_seq == step_seq:
                    session.generating = False
                    session.generating_since = None
            if source == "Peer":
                cls._peer_dispatch_failed(conversation_id, session)
            return True
        finally:
            if writer_pinned:
                session.release_writer_worker()

    @classmethod
    def _peer_dispatch_failed(
        cls, conversation_id: str, session: ConversationSession
    ) -> None:
        """Make persisted-but-unanswered input visible, without replay duplicates."""
        error = (
            "Peer input was saved but its response could not start. "
            "Start a new step to respond to the saved input; automatic retry is unavailable."
        )
        session.last_error = error
        cls.add_event(conversation_id, {"type": "error", "error": error})
        session.release_writer()

    @classmethod
    def request_watch_wake(
        cls,
        conversation_id: str,
        message: Message,
        *,
        branch: str = "main",
    ) -> bool:
        """Persist a watch message and reserve one idle server step."""
        return cls._request_event_wake(conversation_id, message, branch=branch)

    @classmethod
    def request_shell_wake(
        cls,
        conversation_id: str,
        message: Message,
        *,
        branch: str,
        session_id: str,
    ) -> bool:
        """Persist a shell completion and wake only its originating session."""
        return cls._request_event_wake(
            conversation_id, message, branch=branch, shell_session_id=session_id
        )

    @classmethod
    def _request_event_wake(
        cls,
        conversation_id: str,
        message: Message,
        *,
        branch: str,
        shell_session_id: str | None = None,
    ) -> bool:
        from ..config import ChatConfig
        from ..dirs import get_logs_dir
        from ..logmanager.locking import held_by_another_process

        with cls.conversation_lock(conversation_id):
            sessions = cls.get_sessions_for_conversation(conversation_id)
            if not sessions:
                return False
            if shell_session_id is None:
                session = max(sessions, key=lambda item: item.last_activity)
            else:
                origin = next(
                    (item for item in sessions if item.id == shell_session_id), None
                )
                if origin is None:
                    return False
                session = origin
            with session.step_lock:
                if cls._conversation_busy(conversation_id, sessions):
                    return False
                # Same ACP ownership rule as peer wake: the wake dispatches an
                # in-process step, which must not answer a conversation whose
                # input cursor and runtime an ACP session owns. Ownership is
                # per conversation, so a newer plain observer does not release
                # it. Returning False leaves the event queued, not lost.
                if any(item.use_acp for item in sessions):
                    return False
                # An explicit stop suppresses shell wakes, without changing
                # the separate watch and subagent completion policy.
                if shell_session_id is not None and (
                    session.interrupted or session.shell_wake_stopped
                ):
                    return False
                conv_logdir = get_logs_dir() / conversation_id
                # A terminal that has the conversation open would get a second
                # reply written into its log. The event stays queued, and the
                # monitor delivers it once the terminal is closed.
                if held_by_another_process(conv_logdir):
                    with cls._lock:
                        cls._degraded_event_wake_stats[conversation_id] = (
                            _HELD_ELSEWHERE
                        )
                        cls._repaired_wake_polls.pop(conversation_id, None)
                    return False
                # Stat before loading: a repair that lands between the two
                # then differs from the recorded signature and is retried.
                config_stat = _config_toml_stat(conv_logdir)
                config = ChatConfig.load_or_create(conv_logdir)
                # Recovery defaults (degraded or unreadable config.toml) cannot
                # run a step; defer before draining queued progress or mutating
                # the log so events deliver once config.toml is repaired.
                if config._degraded is True or config._logdir is None:
                    with cls._lock:
                        cls._degraded_event_wake_stats[conversation_id] = config_stat
                        cls._repaired_wake_polls.pop(conversation_id, None)
                    return False
                with cls._lock:
                    cls._degraded_event_wake_stats.pop(conversation_id, None)
                    cls._repaired_wake_polls.pop(conversation_id, None)
                if config.watch_autowake is False:
                    return False
                model = _resolve_watch_wake_model(config.model)
                if model is None:
                    return False
                progress_items: list[tuple[str, str]] = []
                logdir = (get_logs_dir() / conversation_id).resolve()
                try:
                    from ..logmanager import LogManager
                    from ..tools.subagent.hooks import (
                        progress_message,
                        take_queued_progress,
                    )
                    from ..tools.subagent.types import _progress_queue

                    manager = LogManager.load(
                        conversation_id, branch=branch, lock=False
                    )
                    progress_items = take_queued_progress(logdir)
                    for agent_id, progress in progress_items:
                        manager.append(progress_message(agent_id, progress))
                    manager.append(message)
                    manager.write(sync=True)
                except (OSError, ValueError):
                    from ..tools.subagent.types import _progress_queue

                    for agent_id, progress in progress_items:
                        _progress_queue.put((logdir, agent_id, progress))
                    logger.warning(
                        "Could not persist %s event for conversation %s",
                        "shell completion" if shell_session_id is not None else "watch",
                        conversation_id,
                        exc_info=True,
                    )
                    return False
                session.step_seq += 1
                step_seq = session.step_seq
                session.generating = True
                session.generating_branch = branch
                session.generating_since = datetime.now(tz=timezone.utc)
                session.woken_at = session.generating_since.timestamp()
                if shell_session_id is None:
                    cls.clear_interrupted(conversation_id)
                else:
                    # Shell wakes are origin-scoped: a sibling's stop still
                    # suppresses that sibling's own job completions.
                    session.interrupted = False
                # A watch wake restarts the conversation, so jobs launched by
                # the resumed turn must be able to wake it again.
                cls.release_shell_wake_hold(conversation_id)
        return cls._dispatch_reserved_step(
            conversation_id,
            session,
            model,
            config,
            branch=branch,
            step_seq=step_seq,
            source="Shell" if shell_session_id is not None else "Watch",
        )

    @classmethod
    def retry_deferred_watch_wakes(cls, conversation_id: str) -> None:
        """Wake once if a completion or watch event arrived while busy."""
        with cls._lock:
            retry_lock = cls._retry_wake_locks.setdefault(
                conversation_id, threading.RLock()
            )
        with retry_lock:
            cls._retry_deferred_watch_wakes_locked(conversation_id)

    @classmethod
    def _retry_deferred_watch_wakes_locked(cls, conversation_id: str) -> None:
        from ..dirs import get_logs_dir
        from ..tools.subagent.hooks import (
            _completion_message,
            _play_completion_cue,
            take_queued_completions,
        )
        from ..tools.subagent.types import _completion_queue
        from ..tools.watch import (
            format_watch_event,
            requeue_watch_event,
            take_queued_watch_records,
        )

        logdir = (get_logs_dir() / conversation_id).resolve()
        # Watch events that fired while the conversation was generating or
        # executing a tool were queued for STEP_PRE; retry a live wake now
        # that it is idle, else they wait for a turn that may never start.
        #
        # Deliver the whole batch in a single wake: `request_watch_wake` sets
        # `generating=True` before returning, so a second call in the same
        # drain would see the conversation busy and requeue — delivering one
        # event per idle turn and stranding the rest until the next command.
        pending_watch = take_queued_watch_records(logdir)
        by_branch: dict[str, list[tuple[str, str, str]]] = defaultdict(list)
        for watch_id, text, branch, status, _ in pending_watch:
            by_branch[branch].append((watch_id, text, status))
        failed_branches = set()
        for branch, events in by_branch.items():
            body = "\n".join(
                format_watch_event(watch_id, text, status)
                for watch_id, text, status in events
            )
            if not cls.request_watch_wake(
                conversation_id, Message("system", body), branch=branch
            ):
                failed_branches.add(branch)
        # Restore failed events in original order, including their branch.
        for watch_id, text, branch, status, ongoing in reversed(pending_watch):
            if branch in failed_branches:
                requeue_watch_event(
                    logdir,
                    watch_id,
                    text,
                    branch=branch,
                    status=status,
                    ongoing=ongoing,
                )
        if len(failed_branches) < len(by_branch):
            return
        # Only one result can be accepted here. Requeued items stay silent.
        queued = take_queued_completions(logdir, play_cues=False)
        if not queued:
            # Background shell jobs that finished while busy stay queued for
            # STEP_PRE; retry their idle wake now. Subagent completions keep
            # priority: both share admission, which reserves a single step,
            # so waking for a shell completion first would
            # defer a subagent completion this retry used to deliver.
            if "gptme.tools.shell_background" in sys.modules:
                from ..tools.shell_background import wake_server_for_completed_jobs

                try:
                    wake_server_for_completed_jobs(conversation_id)
                except Exception:
                    logger.warning(
                        "Could not retry background job wakes for %s",
                        conversation_id,
                        exc_info=True,
                    )
            return
        first, *rest = queued
        # Put the rest back at the head, not the tail: a producer may have
        # queued a newer completion since the take. They must be back before
        # the wake so the dispatched step can drain them. Writing the deque
        # directly is deliberate: ``take_queued_completions`` already rebuilds
        # ``.queue`` under this mutex, nothing uses ``task_done``/``join``, and
        # ``_completion_queue`` is unbounded, so ``put``'s accounting is moot.
        if rest:
            with _completion_queue.mutex:
                _completion_queue.queue.extendleft(
                    (logdir, *item) for item in reversed(rest)
                )
                _completion_queue.not_empty.notify(len(rest))
        agent_id, status, summary, parent_branch = first
        delivered = False
        try:
            delivered = cls.request_watch_wake(
                conversation_id,
                _completion_message(agent_id, status, summary),
                branch=parent_branch,
            )
        finally:
            if delivered:
                _play_completion_cue(status)
            else:
                with _completion_queue.mutex:
                    _completion_queue.queue.appendleft((logdir, *first))
                    _completion_queue.not_empty.notify()

    @classmethod
    def retry_repaired_config_wakes(cls) -> None:
        """Retry event wakes deferred by a bad config.toml or another process."""
        from ..dirs import get_logs_dir

        with cls._lock:
            candidates = [
                (cid, stat)
                for cid, stat in cls._degraded_event_wake_stats.items()
                if cid in cls._conversation_sessions
            ]
        if not candidates:
            return
        logs_dir = get_logs_dir()
        for conversation_id, prev_stat in candidates:
            if _config_toml_stat(logs_dir / conversation_id) == prev_stat:
                continue
            try:
                cls.retry_deferred_watch_wakes(conversation_id)
            except Exception:
                logger.warning(
                    "Could not retry deferred wakes after config change for %s",
                    conversation_id,
                    exc_info=True,
                )
            with cls._lock:
                # A wake that got past the config check already cleared the
                # marker. Otherwise keep it for a few more polls, so an event
                # queued just after this retry (or one whose retry raised) is
                # still picked up, then drop it.
                if (
                    conversation_id not in cls._degraded_event_wake_stats
                    or cls._degraded_event_wake_stats[conversation_id] != prev_stat
                ):
                    cls._repaired_wake_polls.pop(conversation_id, None)
                    continue
                polls = cls._repaired_wake_polls.get(conversation_id, 0) + 1
                if polls >= cls._REPAIRED_WAKE_MAX_POLLS:
                    cls._degraded_event_wake_stats.pop(conversation_id, None)
                    cls._repaired_wake_polls.pop(conversation_id, None)
                else:
                    cls._repaired_wake_polls[conversation_id] = polls

    @classmethod
    def request_peer_wake(cls, conversation_id: str, *, branch: str = "main") -> bool:
        """Reserve one idle server step for durable peer messages.

        Peer messages arrive from other processes through the durable prompt
        queue. A busy session drains them at STEP_PRE; an idle one has no step
        to drain at, so this poller-driven wake reserves one. Only a server
        that owns a live session may wake it, and only while no generation,
        command, or tool owns the conversation - otherwise the messages stay
        queued on disk for the next idle poll or step end.

        Returns True when a step was reserved (or the message was already
        persisted), False when the conversation is unknown/busy or has no
        peer messages. Busy is not an error: the queue keeps the message.
        """
        from ..config import ChatConfig
        from ..dirs import get_logs_dir
        from ..logmanager import LogManager

        logdir = (get_logs_dir() / conversation_id).resolve()
        # Cheap pre-check so the common no-op poll never takes the lock: the
        # queue file only exists while something is pending.
        if not (logdir / "prompt-queue.jsonl").exists():
            return False

        with cls.conversation_lock(conversation_id):
            sessions = cls.get_sessions_for_conversation(conversation_id)
            if not sessions:
                return False
            session = max(sessions, key=lambda item: item.last_activity)
            with session.step_lock:
                if cls._conversation_busy(conversation_id, sessions):
                    return False
                # A conversation the user explicitly stopped must not be
                # restarted behind their back; leave the message queued.
                # ACP owns its own input cursor/runtime. Until peer wakes can
                # enter that runtime, leave mail untouched rather than answer
                # in-process and deliver the same input again on the next ACP step.
                # ACP ownership is per conversation: a newer plain observer
                # (e.g. a web UI tab) does not release it.
                # An idle stop sets only the shell-wake hold, so check it too.
                # The hold is conversation-wide (release clears every session),
                # so a tab opened after the stop must not lift it.
                if (
                    session.interrupted
                    or any(item.shell_wake_stopped for item in sessions)
                    or any(item.use_acp for item in sessions)
                ):
                    return False
                config = ChatConfig.load_or_create(logdir)
                # Recovery defaults (degraded or unreadable config.toml) cannot
                # run a step; defer before draining prompt-queue.jsonl so peer
                # inputs stay intact until config.toml is repaired.
                if config._degraded is True or config._logdir is None:
                    return False
                # Same autowake policy as watch wake and the TUI: an explicit
                # opt-out disables automatic peer wakes too.
                if config.watch_autowake is False:
                    return False
                model = _resolve_watch_wake_model(config.model)
                if model is None:
                    return False
                # A live SSE observer is not a writer. Acquire the lifetime
                # lock before draining and retain it for the session lifetime.
                try:
                    with LogManager.preserve_current():
                        manager = LogManager.load(
                            conversation_id, branch=branch, lock=True
                        )
                except (OSError, ValueError, RuntimeError):
                    return False
                reserved = False
                try:
                    if not cls._persist_peer_inputs(manager, logdir, branch):
                        return False
                    session.step_seq += 1
                    step_seq = session.step_seq
                    session.generating = True
                    session.generating_branch = branch
                    session.generating_since = datetime.now(tz=timezone.utc)
                    session.woken_at = session.generating_since.timestamp()
                    if session.writer_manager is None:
                        session.writer_manager = manager
                        session._writer_closing = False
                    else:
                        manager.__exit__(None, None, None)
                    # Pin atomically with reservation: session removal may run
                    # before dispatch, but cannot release the writer in that gap.
                    session._writer_workers += 1
                    reserved = True
                finally:
                    if not reserved:
                        manager.__exit__(None, None, None)
        return cls._dispatch_reserved_step(
            conversation_id,
            session,
            model,
            config,
            branch=branch,
            step_seq=step_seq,
            source="Peer",
            writer_pinned=True,
        )

    @classmethod
    def _persist_peer_inputs(
        cls, manager: "LogManager", logdir: Path, branch: str
    ) -> bool:
        """Drain under writer ownership and notify clients after durable save."""
        from ..prompt_queue import drain_peer_prompts, requeue_prompts
        from .api_v2_common import msg2dict

        messages = drain_peer_prompts(logdir, branch=branch)
        if not messages:
            return False
        try:
            for message in messages:
                manager.append(message)
            manager.write(sync=True)
        except Exception:
            try:
                requeue_prompts(logdir, messages, prepend=True)
            except Exception:
                logger.warning(
                    "Could not requeue peer inputs for %s", logdir, exc_info=True
                )
            logger.warning(
                "Could not persist peer inputs for %s", logdir, exc_info=True
            )
            return False
        for message in messages:
            cls.add_event(
                logdir.name,
                {
                    "type": "message_added",
                    "message": msg2dict(message, manager.workspace, manager.logdir),
                },
            )
        return True

    _STUCK_GENERATING_TIMEOUT_MINUTES = 10
    # How long a running background shell job keeps its idle conversation alive.
    _BACKGROUND_JOB_KEEPALIVE = timedelta(hours=24)

    @classmethod
    def clean_inactive_sessions(cls, max_age_minutes: int = 60) -> None:
        """Clean up inactive, client-less sessions.

        A session with connected SSE clients is never evicted, even if its
        ``last_activity`` is old: the stream keeps the session alive and
        evicting it would drop a live client. Sessions whose clients have all
        disconnected (``clients`` empty) are evicted once idle past the cutoff,
        including any tool still awaiting confirmation: its owned skill
        invocation is marked abandoned rather than pinning the session forever.
        While another client has the conversation open, a session with waiting
        tools stays, since that client shows their approval cards.
        Registered A2A peer workers awaiting approval are retained so the owner
        can approve them without orphaning their durable reservation.

        Sessions with an executing tool are retained until the worker exits,
        even past the generating timeout, so cleanup cannot kill a live kernel.
        A running background shell job keeps its conversation's idle sessions
        for ``_BACKGROUND_JOB_KEEPALIVE``: ending the last one kills the job,
        and the agent waiting for it would never be woken. The limit is there
        because a dev server left running never ends. A job that ended counts
        as activity until its result was delivered.

        Also detects sessions stuck in generating=True state: if a session has
        been generating for longer than _STUCK_GENERATING_TIMEOUT_MINUTES, its
        generating flag is forcibly reset. If no clients are connected, or the
        session runs on an ACP runtime, the session is also evicted (closing
        the subprocess); otherwise it is kept so the live stream can observe
        the cleared state.

        Removal is performed atomically under a single lock acquisition to
        prevent a TOCTOU race where a concurrent ``/step`` could start
        generating on a session between the staleness check and its removal.
        Side-effects (hook triggers, ACP cleanup) run after the lock is
        released.
        """
        from ..tools.shell_background import conversations_awaiting_jobs
        from .a2a_peers import awaiting_approval

        now = datetime.now(tz=timezone.utc)
        cutoff = now - timedelta(minutes=max_age_minutes)
        # Before taking _lock, so that the job lock is never nested inside it.
        # A job started after this belongs to a session that is active anyway.
        waiting_for_job = conversations_awaiting_jobs(
            started_after=(now - cls._BACKGROUND_JOB_KEEPALIVE).timestamp(),
            ended_after=cutoff.timestamp(),
        )
        stuck_cutoff = now - timedelta(minutes=cls._STUCK_GENERATING_TIMEOUT_MINUTES)

        # Collect post-lock cleanup work, including each session's skill ownership.
        deferred: list[
            tuple[str, bool, AcpSessionRuntime | None, ConversationSession]
        ] = []

        with cls._lock:
            to_remove: list[str] = []
            for session_id, session in list(cls._sessions.items()):
                # A tool worker can outlive both the idle and generating
                # timeouts. Keep its session (and interpreter) until it exits;
                # resetting generating here could also admit an overlapping step.
                if session._executing_tools or awaiting_approval(session):
                    continue
                # Failed interruption cleanup must remain retryable after the
                # last client and worker leave. Explicit deletion still owns
                # its separate teardown policy.
                if (
                    session._failed_cleanup_branches
                    or session._unregistered_tool_branch is not None
                ):
                    continue
                if (
                    session.last_activity < cutoff
                    and not session.generating
                    and not session.clients
                    and session.conversation_id not in waiting_for_job
                    # A reloaded page shows this session's approval cards from
                    # its own session. Keep them answerable while it is open.
                    and not (
                        session.pending_tools
                        and any(
                            sibling.clients
                            for sibling in cls._sessions.values()
                            if sibling.conversation_id == session.conversation_id
                        )
                    )
                ):
                    to_remove.append(session_id)
                elif (
                    session.generating
                    and session.generating_since is not None
                    and session.generating_since < stuck_cutoff
                ):
                    logger.warning(
                        "Force-cleaning stuck session %s (generating since %s, "
                        "exceeded %d min timeout)",
                        session_id,
                        session.generating_since.isoformat(),
                        cls._STUCK_GENERATING_TIMEOUT_MINUTES,
                    )
                    session.generating = False
                    # An ACP session is always evicted: removal closes the
                    # (possibly still-running) subprocess, and keeping it would
                    # let the next /step overlap the stuck prompt.
                    if not session.clients or session.acp_runtime is not None:
                        to_remove.append(session_id)

            # Remove all identified sessions while still holding the lock.
            for session_id in to_remove:
                session = cls._sessions[session_id]
                conversation_id = session.conversation_id
                if conversation_id is None:
                    raise ValueError("Server sessions must have conversation_id")

                is_last = (
                    conversation_id in cls._conversation_sessions
                    and len(cls._conversation_sessions[conversation_id]) == 1
                    and session_id in cls._conversation_sessions[conversation_id]
                )

                if conversation_id in cls._conversation_sessions:
                    cls._conversation_sessions[conversation_id].discard(session_id)
                    if not cls._conversation_sessions[conversation_id]:
                        del cls._conversation_sessions[conversation_id]

                acp_rt = session.acp_runtime
                cls._drop_session_pending_continuations_locked(conversation_id, session)
                del cls._sessions[session_id]
                deferred.append((conversation_id, is_last, acp_rt, session))

        # Phase 2: outside lock — long-running side-effects
        for conversation_id, is_last, acp_rt, session in deferred:
            with session.step_lock:
                session.finish_skill_turn("abandoned")
            session.release_writer()
            if is_last:
                logdir: Path | None = None
                try:
                    from ..logmanager import LogManager

                    with (
                        LogManager.preserve_current(),
                        LogManager.load(conversation_id, lock=True) as manager,
                    ):
                        logdir = manager.logdir
                        logger.debug(
                            "Last session for conversation %s, triggering SESSION_END hook",
                            conversation_id,
                        )
                        if session_end_msgs := trigger_hook(
                            HookType.SESSION_END,
                            manager=manager,
                            server_managed=True,
                            idle_cleanup=True,
                        ):
                            for msg in session_end_msgs:
                                manager.append(msg)
                except Exception as e:
                    logger.warning(f"Failed to trigger SESSION_END hook: {e}")
                cls._evict_idle_conversation_state(conversation_id, logdir)

            if acp_rt is not None:
                from .session_step import close_acp_runtime_bg

                close_acp_runtime_bg(acp_rt)

    @classmethod
    def remove_session(cls, session_id: str) -> None:
        """Remove a session.

        Dict mutations happen under ``_lock``; hook triggers and ACP cleanup
        run after the lock is released to avoid blocking other threads.
        """
        # Phase 1: under lock — gather info and remove from dicts
        with cls._lock:
            if session_id not in cls._sessions:
                return
            session = cls._sessions[session_id]
            conversation_id = session.conversation_id
            if conversation_id is None:
                raise ValueError("Server sessions must have conversation_id")

            is_last_session = (
                conversation_id in cls._conversation_sessions
                and len(cls._conversation_sessions[conversation_id]) == 1
                and session_id in cls._conversation_sessions[conversation_id]
            )

            if conversation_id in cls._conversation_sessions:
                cls._conversation_sessions[conversation_id].discard(session_id)
                if not cls._conversation_sessions[conversation_id]:
                    del cls._conversation_sessions[conversation_id]

            acp_rt = session.acp_runtime
            cls._drop_session_pending_continuations_locked(conversation_id, session)
            del cls._sessions[session_id]
        # An open stream ends when its session is gone; don't let it sleep first.
        session.event_flag.set()

        # Phase 2: outside lock — long-running side-effects
        with session.step_lock:
            session.finish_skill_turn("abandoned")
        session.release_writer()
        if is_last_session:
            logdir: Path | None = None
            try:
                from ..logmanager import LogManager

                with (
                    LogManager.preserve_current(),
                    LogManager.load(conversation_id, lock=True) as manager,
                ):
                    logdir = manager.logdir

                    logger.debug(
                        f"Last session for conversation {conversation_id}, triggering SESSION_END hook"
                    )
                    if session_end_msgs := trigger_hook(
                        HookType.SESSION_END,
                        manager=manager,
                        server_managed=True,
                    ):
                        for msg in session_end_msgs:
                            manager.append(msg)
            except Exception as e:
                logger.warning(f"Failed to trigger SESSION_END hook: {e}")
            cls._evict_idle_conversation_state(conversation_id, logdir)

        if acp_rt is not None:
            from .session_step import close_acp_runtime_bg

            close_acp_runtime_bg(acp_rt)

    @classmethod
    def _evict_idle_conversation_state(
        cls, conversation_id: str, logdir: Path | None
    ) -> None:
        """Drop conversation caches if no live sessions or commands remain.

        Re-checks under ``_lock`` so a session that connected after last-session
        teardown started, or a command still running outside the conversation
        lock, is not evicted.
        """
        from ..dirs import get_logs_dir
        from ..tools.python import (
            close_conversation_ipython,
            detach_conversation_ipython,
        )
        from ..tools.python_kernel import detach_backend
        from ..tools.todo import clear_conversation_todos
        from ..util.cost_tracker import CostTracker, session_id_for_logdir

        # Hold _lock across end_session so create_session cannot insert a
        # live session into a window we are about to drop. Lock order is
        # SessionManager._lock then CostTracker._sessions_lock.
        with cls._lock:
            if conversation_id in cls._conversation_sessions:
                return
            if conversation_id in cls._active_commands:
                return
            cls._pending_continuations.pop(conversation_id, None)
            cls._degraded_event_wake_stats.pop(conversation_id, None)
            cls._repaired_wake_polls.pop(conversation_id, None)
            from .session_cwd import clear_cwd

            clear_cwd(conversation_id)
            if logdir is None:
                logdir = get_logs_dir() / conversation_id
            CostTracker.end_session(session_id_for_logdir(logdir))
            # Like cost windows, todo stores belong to the conversation, not
            # the removed session. Serialize eviction with create/attach_client.
            clear_conversation_todos(logdir)
            # Detach while create/attach_client is excluded, but shut down the
            # process and bridge outside the manager's lock. A reconnect can
            # create a new backend without the old shutdown removing it.
            backend = detach_backend(conversation_id)
            shell = detach_conversation_ipython(conversation_id)

        # Closing IPython can join a history writer. Keep that outside _lock,
        # and close only the detached object, never a reconnect's replacement.
        if shell is not None:
            try:
                close_conversation_ipython(shell)
            except Exception:
                logger.warning(
                    "Failed to close in-process Python shell for %s",
                    conversation_id,
                    exc_info=True,
                )

        if backend is not None:
            try:
                backend.shutdown()
            except Exception:
                logger.warning(
                    "Failed to shut down Python kernel for %s",
                    conversation_id,
                    exc_info=True,
                )

    @classmethod
    def remove_all_sessions_for_conversation(cls, conversation_id: str) -> None:
        """Remove all sessions for a conversation."""
        for session in cls.get_sessions_for_conversation(conversation_id):
            cls.remove_session(session.id)


# Stopping tools that are already running when the user interrupts.
#
# Server tools run on worker threads, which no signal reaches. Like the TUI's
# Ctrl+C, a stop raises KeyboardInterrupt in the worker: the shell tool then
# kills its command and ipython stops the cell. Processes the tool started
# through ``subprocess`` are killed too (not on Windows), which unblocks a tool
# waiting for one. A tool blocked in a C call without a timeout only stops once
# that call returns.


class ToolStopped(Exception):
    """The user stopped a tool before it returned a result."""

    def __init__(self) -> None:
        # The stop can land after the work is done but before its result.
        super().__init__(
            "Stopped by the user before it returned a result. "
            "Its work may be partly or completely done."
        )


@dataclass(eq=False)
class _RunningTool:
    conversation_id: str
    thread_id: int
    processes: set[int]
    stopped: bool = False
    lock: threading.Lock = field(default_factory=threading.Lock)
    active: bool = True

    def stop(self) -> None:
        with self.lock:
            if not self.active or self.stopped:
                return
            self.stopped = True
            raise_in_thread(self.thread_id, KeyboardInterrupt)
        if os.name == "nt":  # kill_processes needs POSIX process groups
            return
        # Waits between SIGTERM and SIGKILL, and callers hold conversation_lock.
        threading.Thread(
            target=kill_processes, args=(set(self.processes),), daemon=True
        ).start()

    def leave(self) -> None:
        """End the window in which a stop raises into this (worker) thread.

        A raise can land while we wait for the lock or before the pending one
        is cleared; retry until the flag is down and nothing is pending.
        """
        while True:
            try:
                with self.lock:
                    self.active = False
                    clear_pending(self.thread_id)
                break
            except KeyboardInterrupt:
                continue


_running_tools: set[_RunningTool] = set()
_running_tools_lock = threading.Lock()


def stop_running_tools(conversation_id: str) -> None:
    """Stop every tool of a conversation that is running or about to run."""
    for session in SessionManager.get_sessions_for_conversation(conversation_id):
        with session.step_lock:
            session._stopped_tools.update(session._executing_tools)
    with _running_tools_lock:
        tools = [t for t in _running_tools if t.conversation_id == conversation_id]
    for tool in tools:
        tool.stop()


def run_stoppable(
    conversation_id: str,
    messages: Iterable[Message],
    stopped: set[str],
    tool_id: str,
) -> tuple[list[Message], bool]:
    """Collect a tool's messages, letting ``stop_running_tools`` end it early.

    Returns the messages and whether the tool was stopped. Raises ToolStopped
    if a stopped tool left no message. ``stopped`` is the session's live set of
    stopped tool IDs: a stop that came before the registration is found there.
    """
    outputs: list[Message] = []
    processes = start_tracking()
    tool = _RunningTool(conversation_id, threading.get_ident(), processes)
    try:
        try:
            with _running_tools_lock:
                _running_tools.add(tool)
            if tool_id in stopped:
                raise ToolStopped
            for message in messages:
                outputs.append(message)  # noqa: PERF402 - keep partial output
        finally:
            tool.leave()
    except KeyboardInterrupt:
        if not tool.stopped:
            raise
    finally:
        # Again, because the one raise can land just before the call above.
        tool.leave()
        with _running_tools_lock:
            _running_tools.discard(tool)
        stop_tracking(processes)
    if tool.stopped and not outputs:
        raise ToolStopped
    return outputs, tool.stopped
