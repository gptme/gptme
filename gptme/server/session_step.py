"""Session step execution — generation, tool execution, and ACP runtime management.

Extracted from api_v2_sessions.py to separate execution logic (how steps are
generated and tools are executed) from the data models and Flask route handlers.

Functions here are internal implementation details called by the API route
handlers in api_v2_sessions.py.
"""

import asyncio
import atexit
import contextlib
import contextvars
import hashlib
import json
import logging
import os
import re
import shlex
import threading
import time
import uuid
from collections import Counter
from collections.abc import Callable, Iterable, Iterator
from contextlib import AbstractContextManager, contextmanager
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any

from ..config import ChatConfig, require_workspace_exists
from ..constants import INTERRUPTED_SUFFIX
from ..dirs import get_logs_dir
from ..executor import prepare_execution_environment
from ..hooks import HookType, get_hooks, trigger_hook
from ..hooks.confirm import ConfirmationResult, confirmation_waived
from ..hooks.guardrails import guardrail_warning
from ..llm import EmptyStreamError, _chat_complete, _stream, mark_llm_reply_origin
from ..llm.credential_errors import describe_provider_failure, tag_provider
from ..llm.dsml import new_dsml_call_lines, normalize_dsml_tool_calls
from ..llm.empty_response import EmptyResponseError
from ..llm.recovery import (
    RetryNotice,
    describe_failed_attempt,
    empty_reply_ends_turn,
    generation_gate,
    recover_generation,
    recovery_notifications,
    recovery_scope,
)
from ..llm.retry_policy import is_out_of_credits
from ..logmanager import LogManager, prepare_messages
from ..logmanager.locking import held_by_another_process, hold_conversation
from ..message import Message, MessageMetadata
from ..prompt_queue import (
    append_steer_prompts,
    get_prompt_queue_path,
    has_stranded_steers,
)
from ..prompts import _loaded_agent_files_var
from ..telemetry import trace_function
from ..tools import ToolUse, get_native_tools, stamp_tool_result_timing
from ..tools._url_safety import set_session_allow_hosts
from ..tools.autocompact.recovery import overflow_advice, recover_reply
from ..tools.base import toolcall_re, unanswered_call_ids
from ..tools.shell_job_marker import forget_lost_job, has_marks, lost_jobs
from ..util.context_measurement import anchor_context_usage, input_log_digest
from ..util.cost_tracker import CostTracker, session_id_for_logdir
from ..util.reduce import ContextLimitError
from ..util.turn_state import has_pending_tooluse, mid_turn_hook_msg
from ..util.unrun_results import (
    REMOVED_MARKER,
    correction_after_step,
    cut_invented_result,
    cut_marker,
    cut_while_streaming,
)
from ..util.workspace import current_workspace, start_workspace_context
from .acp_session_runtime import (
    AcpPromptNotSent,
)
from .acp_session_runtime import (
    iter_text_from_acp_update as _iter_text_from_acp_update,
)
from .api_v2_common import (
    ConfigChangedEvent,
    ErrorEvent,
    _conversation_config_response,
    msg2dict,
)
from .approval_policy import (
    SOURCE_RISK_CLASS,
    SOURCE_SESSION_POLICY,
    SOURCE_TURN,
    session_policy_allows,
)
from .pending_approvals import forget_pending_approval, save_pending_approvals
from .risk_approval import assess_tool_risk, pending_save_diff
from .session_cwd import publish_cwd, published_cwd, start_cwd
from .session_models import (
    ConversationSession,
    PendingToolContinuation,
    SessionManager,
    ToolExecution,
    ToolStatus,
    run_stoppable,
)
from .streamed_reply import StreamedReply, save_broken_off_reply

if TYPE_CHECKING:
    from ..lessons.skill_events import SkillPhase
    from .acp_session_runtime import AcpSessionRuntime

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Session Health Monitor
# ---------------------------------------------------------------------------

_health_monitor_thread: threading.Thread | None = None
_health_monitor_stop = threading.Event()
_health_monitor_atexit_registered = False
_health_monitor_lock = threading.Lock()

# How often the health monitor runs (seconds)
# A saved reply older than this was run by a process that has since ended.
_PROCESS_STARTED = datetime.now(timezone.utc)

_HEALTH_CHECK_INTERVAL = 30
# Max idle time before a session is cleaned up (minutes)
_SESSION_MAX_AGE_MINUTES = 60


def start_session_health_monitor(interval: int = _HEALTH_CHECK_INTERVAL) -> None:
    """Start a background thread that periodically checks session health.

    Started unconditionally at app creation so every server deployment gets
    session hygiene, not only those that ever used ACP. The monitor:
    - Cleans up client-less sessions idle longer than ``_SESSION_MAX_AGE_MINUTES``
    - Detects dead ACP subprocesses and removes their sessions
    - Logs subprocess lifecycle events for observability
    """
    global _health_monitor_thread, _health_monitor_atexit_registered

    def _monitor() -> None:
        while not _health_monitor_stop.wait(interval):
            try:
                _run_health_check()
            except Exception:
                logger.exception("Error in session health monitor")

    with _health_monitor_lock:
        if _health_monitor_thread is not None:
            logger.debug(
                "Session health monitor already running (interval arg %ds ignored)",
                interval,
            )
            return  # Already running

        _health_monitor_stop.clear()
        # Idle teardown triggers SESSION_END hooks, whose registry (like config)
        # is context-local. Plain threads start with an empty context on 3.11–3.13.
        ctx = contextvars.copy_context()
        _health_monitor_thread = threading.Thread(
            target=ctx.run,
            args=(_monitor,),
            daemon=True,
            name="session-health-monitor",
        )
        _health_monitor_thread.start()
        # Register atexit handler only once — stop/start cycles re-enter this function
        # but must not accumulate duplicate registrations.
        if not _health_monitor_atexit_registered:
            atexit.register(stop_session_health_monitor)
            _health_monitor_atexit_registered = True
    logger.info("Session health monitor started (interval=%ds)", interval)


def stop_session_health_monitor() -> None:
    """Stop the health monitor and clean up all remaining ACP sessions."""
    global _health_monitor_thread
    with _health_monitor_lock:
        _health_monitor_stop.set()
        if _health_monitor_thread is not None:
            _health_monitor_thread.join(timeout=5)
            if _health_monitor_thread.is_alive():
                logger.warning(
                    "ACP health monitor thread did not exit within 5s — "
                    "thread may still be running"
                )
            _health_monitor_thread = None

    # Best-effort cleanup of all ACP sessions on shutdown
    _cleanup_all_acp_sessions()


# ---------------------------------------------------------------------------
# Peer Wake Monitor
# ---------------------------------------------------------------------------

# Peer messages arrive from other processes through the durable prompt queue.
# A busy session drains them at STEP_PRE; an idle one needs an explicit wake.
# Polling is intentionally cheap: most sessions have no queue file at all.
_PEER_WAKE_INTERVAL = 2.0
_peer_wake_thread: threading.Thread | None = None
_peer_wake_stop = threading.Event()
_peer_wake_lock = threading.Lock()
_peer_wake_atexit_registered = False


def _pending_peer_branches(logdir: Path) -> set[str]:
    """Target branches of queued peer messages (read-only, best effort).

    Branch discovery only; the authoritative drain is locked inside
    ``drain_peer_prompts``. A torn read at worst misses a branch until the
    next poll, never loses a message.
    """
    import json

    branches = {"main"}
    try:
        text = (logdir / "prompt-queue.jsonl").read_text(encoding="utf-8")
    except OSError:
        return branches
    lines = text.split("\n")
    for line in lines:
        line = line.strip()
        if not line:
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            continue
        if not isinstance(record, dict):
            continue
        if record.get("peer_sender") or record.get("peer_message_id"):
            branch = record.get("branch")
            if isinstance(branch, str) and branch.strip():
                branches.add(branch)
    return branches


def _run_peer_wake_check() -> None:
    """One poll iteration: wake active conversations with peer mail or repaired config."""
    from ..dirs import get_logs_dir
    from .session_models import SessionManager

    SessionManager.retry_repaired_config_wakes()
    logs_dir = get_logs_dir()
    for conversation_id in SessionManager.active_conversation_ids():
        logdir = logs_dir / conversation_id
        if not (logdir / "prompt-queue.jsonl").exists():
            continue
        try:
            branches = _pending_peer_branches(logdir)
        except Exception:
            logger.exception("Peer queue scan failed for %s", conversation_id)
            continue
        for branch in branches:
            try:
                SessionManager.request_peer_wake(conversation_id, branch=branch)
            except Exception:
                logger.exception(
                    "Peer wake failed for %s (branch %s)", conversation_id, branch
                )


def start_peer_wake_monitor(interval: float = _PEER_WAKE_INTERVAL) -> None:
    """Start a background poller that wakes idle sessions for peer messages.

    Iterates only conversations with a live session and reuses the watch-wake
    step reservation, so it never touches another writer's conversation and
    leaves messages queued while a session is busy.
    """
    global _peer_wake_thread, _peer_wake_atexit_registered

    def _monitor() -> None:
        while not _peer_wake_stop.wait(interval):
            try:
                _run_peer_wake_check()
            except Exception:
                logger.exception("Error in peer wake monitor")

    with _peer_wake_lock:
        if _peer_wake_thread is not None:
            logger.debug(
                "Peer wake monitor already running (interval arg %ss ignored)",
                interval,
            )
            return
        _peer_wake_stop.clear()
        # Plain threads start with an empty context on 3.11-3.13; copy the
        # registry/config context like the health monitor does.
        ctx = contextvars.copy_context()
        _peer_wake_thread = threading.Thread(
            target=ctx.run,
            args=(_monitor,),
            daemon=True,
            name="peer-wake-monitor",
        )
        _peer_wake_thread.start()
        if not _peer_wake_atexit_registered:
            atexit.register(stop_peer_wake_monitor)
            _peer_wake_atexit_registered = True
    logger.info("Peer wake monitor started (interval=%ss)", interval)


def stop_peer_wake_monitor() -> None:
    """Stop the peer wake poller."""
    global _peer_wake_thread
    with _peer_wake_lock:
        _peer_wake_stop.set()
        if _peer_wake_thread is not None:
            _peer_wake_thread.join(timeout=5)
            if _peer_wake_thread.is_alive():
                logger.warning(
                    "Peer wake monitor thread did not exit within 5s - "
                    "thread may still be running"
                )
            _peer_wake_thread = None


def _run_health_check() -> None:
    """Single health check iteration."""
    # 1. Clean inactive, client-less sessions. Applies to all sessions, not just
    # ACP ones — the monitor is server-wide session hygiene, started for every
    # deployment at app creation.
    SessionManager.clean_inactive_sessions(max_age_minutes=_SESSION_MAX_AGE_MINUTES)

    # 2. Check ACP subprocess health
    for session_id, session in SessionManager.get_all_sessions():
        # Snapshot to a local variable: a concurrent _cleanup_all_acp_sessions()
        # can set session.acp_runtime = None between reads, causing AttributeError.
        acp_runtime = session.acp_runtime
        if acp_runtime is None:
            continue
        if session.generating:
            continue  # Don't disturb active generation
        if not acp_runtime.is_subprocess_alive():
            # Re-check generating flag before removing to narrow the TOCTOU window:
            # a /step request arriving between the check above and remove_session()
            # could start a generation on a session we are about to delete.
            if session.generating:
                continue
            logger.warning(
                "ACP subprocess dead for session %s (conversation=%s, pid=%s), "
                "cleaning up",
                session_id,
                session.conversation_id,
                acp_runtime.process_pid,
            )
            # Null out acp_runtime before remove_session so it doesn't
            # spawn a close_acp_runtime_bg thread for an already-dead process,
            # but still release the runtime: its dedicated loop thread would
            # otherwise outlive the session.
            session.acp_runtime = None
            try:
                SessionManager.remove_session(session_id)
            finally:
                # Release only after removal, so no /step can reach the
                # session while the runtime is being shut down. A failed
                # removal must still release it: the runtime is already
                # detached, so no later check would find it.
                try:
                    acp_runtime.terminate_subprocess_sync(timeout=1.0)
                except Exception:
                    logger.debug(
                        "Failed to release dead ACP runtime for session %s",
                        session_id,
                        exc_info=True,
                    )


def _cleanup_all_acp_sessions() -> None:
    """Close all ACP runtimes (called during server shutdown).

    Uses synchronous process termination rather than ``asyncio.run()`` because
    this function is invoked from an atexit handler where the asyncio machinery
    may already be partially torn down.
    """
    acp_sessions = [
        (sid, s)
        for sid, s in SessionManager.get_all_sessions()
        if s.acp_runtime is not None
    ]
    if not acp_sessions:
        return

    logger.info("Shutting down %d ACP session(s)", len(acp_sessions))
    for session_id, session in acp_sessions:
        acp_runtime = session.acp_runtime
        try:
            if acp_runtime is None:
                continue
            acp_runtime.terminate_subprocess_sync()
            logger.debug("Closed ACP runtime for session %s", session_id)
        except Exception:
            logger.warning(
                "Failed to close ACP runtime for session %s",
                session_id,
                exc_info=True,
            )
        finally:
            # Null out acp_runtime before remove_session so it won't re-trigger
            # close_acp_runtime_bg for an already-terminated process.
            session.acp_runtime = None
            # Remove from SessionManager to avoid stale entries surviving shutdown.
            # This is safe in the atexit path and prevents zombie sessions on
            # non-atexit calls (e.g. tests, hypothetical reload scenarios).
            SessionManager.remove_session(session_id)


# ---------------------------------------------------------------------------
# Helper Functions for Generation
# ---------------------------------------------------------------------------


def _get_use_acp_default() -> bool:
    """Return the server-wide default for ACP mode.

    Checks the ``GPTME_USE_ACP_DEFAULT`` environment variable (or its bare
    form ``USE_ACP_DEFAULT``) directly from the process environment.  When set
    to a truthy value (``1``, ``true``, ``yes``, ``on``), new sessions that
    don't explicitly pass ``use_acp`` in the step request will use ACP mode by
    default.

    Reads ``os.environ`` directly rather than going through
    :meth:`Config.from_workspace` to avoid clearing the shared
    ``_get_project_config_cached`` LRU cache on every step request.
    """
    val = os.environ.get("GPTME_USE_ACP_DEFAULT") or os.environ.get("USE_ACP_DEFAULT")
    if val is None:
        return False
    return val.lower() in ("1", "true", "yes", "on")


@contextmanager
def _released(lock: threading.RLock):
    """Drop a reentrant lock around blocking I/O, then re-acquire it."""
    lock.release()
    try:
        yield
    finally:
        lock.acquire()


def _run_turn_post_on_stop(branch: str, session: ConversationSession) -> None:
    """Run TURN_POST when a hook ends the session.

    Server TURN_POST fires after generation and before tools, so the tool
    batch that produced the exhausting policy blocks has not been observed
    by autocommit/pre-commit. CLI already runs TURN_POST in this path.
    Failures here must not hide the original SessionCompleteException.
    """
    try:
        # Caller holds conversation_lock and has verified the generation epoch.
        # Reload under that lock instead of writing the pre-hook log snapshot.
        assert session.conversation_id is not None
        manager = LogManager.load(session.conversation_id, branch=branch, lock=False)
        if post_msgs := trigger_hook(
            HookType.TURN_POST,
            manager=manager,
            notification_branch=manager.current_branch,
        ):
            for hook_msg in post_msgs:
                _append_and_notify(manager, session, hook_msg)
            manager.write()
    except Exception:
        logger.exception("TURN_POST during session completion failed")


def _compact_after_tool_results(
    manager: LogManager,
    session: ConversationSession,
    conversation_id: str,
    llm_unlocked: AbstractContextManager[object] | None = None,
    *,
    step_seq: int | None = None,
) -> None:
    """Run always-on compaction after tool results are on the log.

    Server TURN_POST fires after the assistant message and before tools run.
    Removing request-time ``reduce_log`` from ``prepare_messages`` means a
    large tool result can otherwise ride the continuation request past the
    context budget until the next assistant TURN_POST.
    """
    from ..hooks import StopPropagation
    from ..tools.autocompact.hook import autocompact_hook

    with session.step_lock:
        if session.interrupted or (
            step_seq is not None and session.step_seq != step_seq
        ):
            return
    try:
        for hook_msg in autocompact_hook(manager, llm_unlocked=llm_unlocked):
            if isinstance(hook_msg, StopPropagation):
                continue
            # The hook may release the conversation lock for model work.
            # Recheck ownership before publishing its request or resume flag.
            with session.step_lock:
                if session.interrupted or (
                    step_seq is not None and session.step_seq != step_seq
                ):
                    return
                _append_and_notify(manager, session, hook_msg)
                if hook_msg.role == "user" and "compaction_checkpoint_view" in (
                    hook_msg.metadata or {}
                ):
                    session.checkpoint_needs_continuation = bool(
                        (hook_msg.metadata or {}).get(
                            "compaction_checkpoint_needs_continuation"
                        )
                    )
    except Exception:
        logger.exception(
            "Post-tool compaction failed for conversation %s", conversation_id
        )


def _append_and_notify(manager: LogManager, session: ConversationSession, msg: Message):
    """Append a message and notify clients."""
    msg = manager.append(msg)
    if session.conversation_id is None:
        raise ValueError("Server sessions must have conversation_id")
    SessionManager.add_event(
        session.conversation_id,
        {
            "type": "message_added",
            "message": msg2dict(msg, manager.workspace, manager.logdir),
        },
    )


def _fire_post_hook(
    kind: HookType,
    conversation_id: str,
    session: ConversationSession,
    seq: int,
    branch: str,
    manager: LogManager | None = None,
) -> None:
    """Run after a completed reply or the unique tool continuation election.

    For tools, seq is the newly reserved continuation epoch. Reload the
    originating branch to include every sibling's output, including skips.
    Never run plugin code under the conversation or step lock.
    """
    if not get_hooks(kind):
        return
    with SessionManager.conversation_lock(conversation_id), session.step_lock:
        if session.step_seq != seq or session.interrupted:
            return
        if manager is None:
            manager = LogManager.load(conversation_id, branch=branch, lock=False)
    if kind == HookType.STEP_POST:
        messages = trigger_hook(HookType.STEP_POST, manager=manager)
    elif kind == HookType.TURN_POST:
        messages = trigger_hook(
            HookType.TURN_POST, manager=manager, notification_branch=branch
        )
    else:
        raise ValueError(f"Unexpected post hook: {kind}")
    for msg in messages:
        with SessionManager.conversation_lock(conversation_id), session.step_lock:
            if session.step_seq != seq or session.interrupted:
                return
            # Another writer may have appended while the hook was running.
            # Keep the same manager so subsequent hooks see each new message.
            manager.log = LogManager.load(
                conversation_id, branch=branch, lock=False
            ).log
            if kind == HookType.STEP_POST:
                msg = mid_turn_hook_msg(msg)
            _append_and_notify(manager, session, msg)
            manager.write()


def _reply_step_stopped(
    conversation_id: str,
    session: ConversationSession,
    seq: int,
    branch: str,
    manager: LogManager,
) -> bool:
    """A stop after a reply must still reach TURN_POST and the sync barrier."""
    from ..tools.complete import SessionCompleteException

    try:
        _fire_post_hook(
            HookType.STEP_POST, conversation_id, session, seq, branch, manager
        )
    except SessionCompleteException:
        return True
    return False


def _append_steer_prompts(manager: LogManager, session: ConversationSession) -> None:
    """Move queued steering messages into the log, in the order they were sent."""
    append_steer_prompts(
        manager.logdir,
        lambda msg: _append_and_notify(manager, session, msg),
        branch=manager.current_branch,
    )


def _keep_steer_prompts(
    conversation_id: str, session: ConversationSession, branch: str
) -> bool:
    """Append waiting steers before a turn is released; True if there were any.

    Hold the conversation lock so this is atomic with ``/steer``. The log is
    reloaded so a stale manager can't overwrite later appends. Never raises:
    callers still have a reservation to release.
    """
    try:
        logdir = get_logs_dir() / conversation_id
        if not get_prompt_queue_path(logdir).exists() and not has_stranded_steers(
            logdir, branch
        ):
            return False
        manager = LogManager.load(conversation_id, branch=branch, lock=False)
        before = len(manager.log.messages)
        _append_steer_prompts(manager, session)
        return len(manager.log.messages) > before
    except Exception:
        logger.exception("Failed to deliver steering messages")
        return False


def _close_revoked_calls(
    conversation_id: str, session: ConversationSession, branch: str
) -> None:
    """Answer the native tool calls an interrupt revoked on ``branch``.

    Nothing may separate a call from its result, so it has to be answered
    before the next user turn. Caller holds ``conversation_lock``.
    """
    owners = SessionManager.get_sessions_for_conversation(conversation_id)
    timestamps = {
        timestamp
        for owner in owners
        if owner.interrupted or owner._unregistered_tool_branch == branch
        for timestamp in [owner._tool_reply_timestamps.get(branch)]
        if timestamp is not None
    }
    if timestamps:
        for timestamp in sorted(timestamps):
            _close_revoked_reply(conversation_id, session, branch, timestamp)
    else:
        _close_revoked_reply(conversation_id, session, branch, None)
    for owner in owners:
        owner._tool_reply_timestamps.pop(branch, None)


def _close_revoked_reply(
    conversation_id: str,
    session: ConversationSession,
    branch: str,
    timestamp: datetime | None,
) -> None:
    manager = LogManager.load(conversation_id, branch=branch, lock=False)
    # TURN_POST hooks can append user-role context before tools are registered.
    # The revoked reply still needs its results; unlike CLI resume, a trailing
    # user message here is not evidence that the tool turn has already ended.
    messages = list(
        manager.full_log.messages if timestamp is not None else manager.log.messages
    )
    assistant_index = next(
        (
            i
            for i in range(len(messages) - 1, -1, -1)
            if messages[i].role == "assistant"
            and (timestamp is None or messages[i].timestamp == timestamp)
            and any(
                t.call_id
                for t in ToolUse.iter_from_content(
                    messages[i].content,
                    (messages[i].metadata or {}).get("tool_format"),
                )
            )
        ),
        None,
    )
    if assistant_index is None:
        # An edit/truncate may have removed the pending reply altogether.
        # Its calls are gone too; never answer a different assistant in its place.
        return
    assistant = messages[assistant_index]
    ordered_ids = [
        t.call_id
        for t in ToolUse.iter_from_content(
            assistant.content, (assistant.metadata or {}).get("tool_format")
        )
        if t.call_id
    ]
    tool_turn = [assistant] + [
        m for m in messages[assistant_index + 1 :] if m.role == "system"
    ]
    call_ids = unanswered_call_ids(tool_turn)
    user_index = next(
        (
            i
            for i in range(assistant_index + 1, len(messages))
            if messages[i].call_id not in ordered_ids
        ),
        None,
    )
    interrupted_results = [
        Message(
            "system",
            "Tool call interrupted before it returned a result.",
            call_id=call_id,
        )
        for call_id in call_ids
    ]
    if user_index is None and timestamp is None:
        for result in interrupted_results:
            _append_and_notify(manager, session, result)
    else:
        # A failed cleanup may have let every worker finish after hook context.
        # Repair that ordering even when there are no missing results to add.
        def order_results(stored: list[Message]) -> list[Message]:
            # Message equality compares only role/content, not turn identity.
            index = next(
                (
                    i
                    for i in range(len(stored) - 1, -1, -1)
                    if stored[i].role == "assistant"
                    and stored[i].timestamp == assistant.timestamp
                    and stored[i].content == assistant.content
                ),
                None,
            )
            if index is None:
                return stored
            suffix = stored[index + 1 :]
            results = [
                m for m in suffix if m.call_id in ordered_ids
            ] + interrupted_results
            results.sort(key=lambda m: ordered_ids.index(m.call_id or ""))
            return (
                stored[: index + 1]
                + results
                + [m for m in suffix if m.call_id not in ordered_ids]
            )

        # Insert all missing results and move completed siblings in one rewrite,
        # before hook context, without equality-based intermediate anchors.
        manager.map_logs(order_results)
        # Recovery replays the branch, not its selected compacted view.
        from ..logmanager import eventlog

        manager._write_event_log(
            eventlog.EVENT_MESSAGE_EDIT,
            messages=manager._branches[branch].messages,
        )
        log_dict = manager.to_dict(branches=True)
        SessionManager.add_event(
            conversation_id,
            {
                "type": "conversation_edited",
                "index": user_index if user_index is not None else assistant_index + 1,
                "truncated": False,
                "log": log_dict.get("log", []),
                "branches": log_dict.get("branches", {}),
            },
        )


def _interrupted_text(reply: Message) -> str:
    """Say what is known about a call that no live state can answer.

    A reply older than this process was run by one that is gone. Without that
    fact the model tends to blame the user, or to run the call again. Why the
    call was left unanswered is not recorded, so claim no more than that.
    """
    # astimezone() reads a naive timestamp as local time.
    if reply.timestamp.astimezone() >= _PROCESS_STARTED:
        return "Tool call interrupted before it returned a result."
    return (
        "Tool call interrupted before it returned a result: the process that "
        "made it has ended (for example, the gptme server restarted), so the "
        "outcome is unknown. It may have partly run; check its effects before "
        "running it again. Background jobs started by that process are no "
        "longer tracked and may or may not still be running."
    )


def _settle_native_replies(
    messages: list[Message], interrupted: dict[tuple[datetime, str], Message]
) -> list[Message]:
    """Put each native call's result right after its reply, in call order.

    Unanswered calls are closed as interrupted. Unlike
    :func:`unanswered_call_ids`, a later user or hook message does not end a
    turn: on the server it can follow a saved call whose result was never
    written, or precede a late result. Providers reject any malformed turn in
    the history, so every reply is settled, not only the latest one.

    A result belongs to the nearest earlier reply that issued its call id, as
    some providers reuse ids across turns. ``interrupted`` holds the results
    made so far, so stored copies of a log share them. Returns ``messages``
    itself when there is nothing to settle.
    """
    call_ids: dict[int, list[str]] = {}
    results: dict[int, list[Message]] = {}
    issuer: dict[str, int] = {}
    unplaced: list[int] = []
    for i, message in enumerate(messages):
        # The regex skips the full parse for the many replies without calls.
        if message.role == "assistant" and toolcall_re.search(message.content):
            ids = [
                t.call_id
                for t in ToolUse.iter_from_content(
                    message.content, (message.metadata or {}).get("tool_format")
                )
                if t.call_id
            ]
            if ids:
                call_ids[i] = list(dict.fromkeys(ids))
                results[i] = []
                issuer.update(dict.fromkeys(ids, i))
        elif message.role == "system" and message.call_id in issuer:
            results[issuer[message.call_id]].append(message)
            continue
        unplaced.append(i)

    settled: list[Message] = []
    for i in unplaced:
        reply = messages[i]
        settled.append(reply)
        for call_id in call_ids.get(i, ()):
            settled += [m for m in results[i] if m.call_id == call_id] or [
                interrupted.setdefault(
                    (reply.timestamp, call_id),
                    Message("system", _interrupted_text(reply), call_id=call_id),
                )
            ]
    # Message equality compares only role/content, not identity.
    if len(settled) == len(messages) and all(
        new is old for new, old in zip(settled, messages)
    ):
        return messages
    return settled


def _has_dangling_calls(manager: LogManager) -> bool:
    """Check the active view and stored history, which compaction may hide."""
    return any(
        _settle_native_replies(messages, {}) is not messages
        for messages in (
            manager.log.messages,
            manager._branches[manager.current_branch].messages,
            manager.full_log.messages,
        )
    )


def _repair_dangling_calls(conversation_id: str, branch: str) -> bool:
    """Answer native calls that no live server state owns any more.

    Pending approvals, executing workers and failed interrupt cleanup own a
    saved call while this process holds them. A server restart, or deleting
    the owning session, discards that state and leaves the call without a
    result, which strict native-tool providers reject. Close such calls as
    interrupted, ordered right after their call, before a new provider request
    or transcript append uses the history.

    Returns whether the log was repaired. Raises if the repair cannot be
    written: the caller must then refuse to proceed rather than admit the
    malformed history. Caller holds ``conversation_lock``.
    """
    if SessionManager.conversation_pending_call_cleanup(conversation_id):
        return False
    sessions = SessionManager.get_sessions_for_conversation(conversation_id)
    if any(
        tool_branch == branch
        for owner in sessions
        for tool_id, tool_branch in owner._executing_tool_branches.items()
        if tool_id not in owner._revoked_tools
    ) or any(
        tool.branch == branch and tool.tooluse.call_id
        for owner in sessions
        for tool in owner.pending_tools.values()
    ):
        return False
    try:
        manager = LogManager.load(conversation_id, branch=branch, lock=False)
    except FileNotFoundError:
        return False
    if not _has_dangling_calls(manager):
        return False
    messages = manager.log.messages
    interrupted: dict[tuple[datetime, str], Message] = {
        key: Message(
            "system",
            "Not run: it was still waiting for approval when the user went on.",
            call_id=key[1],
        )
        for owner in sessions
        for key in owner._unrun_calls
    }
    settled = _settle_native_replies(messages, interrupted)
    logger.warning(
        "Repairing unanswered or displaced tool calls in %s (branch %s)",
        conversation_id,
        branch,
    )
    # The active view, the branch and its archive each hold a copy.
    manager.map_logs(lambda stored: _settle_native_replies(stored, interrupted))
    # Recovery replays the branch, not its selected compacted view.
    from ..logmanager import eventlog

    manager._write_event_log(
        eventlog.EVENT_MESSAGE_EDIT,
        messages=manager._branches[branch].messages,
    )
    for owner in sessions:
        owner._tool_reply_timestamps.pop(branch, None)
    log_dict = manager.to_dict(branches=True)
    SessionManager.add_event(
        conversation_id,
        {
            "type": "conversation_edited",
            # A stored-history-only repair leaves the active view unchanged.
            "index": next(
                (
                    i
                    for i, message in enumerate(settled)
                    if i >= len(messages) or message is not messages[i]
                ),
                0,
            ),
            "truncated": False,
            "log": log_dict.get("log", []),
            "branches": log_dict.get("branches", {}),
        },
    )
    return True


def _report_lost_jobs(conversation_id: str) -> None:
    """Say which background jobs had no report yet when their server ended.

    Their calls are answered ("reported automatically when it finishes"), so the
    log looks fine while the user waits for a report that cannot come.
    """
    for path, job in lost_jobs(get_logs_dir() / conversation_id):
        try:
            manager = LogManager.load(conversation_id, branch=job["branch"], lock=False)
        except FileNotFoundError:
            # The branch is gone, and with it the call that started the job.
            forget_lost_job(path)
            continue
        # The web UI keeps a message that starts like this visible (stepGrouping.ts).
        note = manager.append(
            Message(
                "system",
                "The gptme server restarted before it could report background shell "
                f"job #{job['id']}: `{job['command']}`\n\n"
                "Its result will not be reported.",
            )
        )
        forget_lost_job(path)
        SessionManager.add_event(
            conversation_id,
            {
                "type": "message_added",
                "message": msg2dict(note, manager.workspace, manager.logdir),
            },
        )


# Conversations looked at by close_calls_of_ended_process in this process.
_opened_conversations: set[str] = set()


def close_calls_of_ended_process(conversation_id: str) -> None:
    """Say in an opened conversation that a restart ended its running commands.

    :func:`_repair_dangling_calls` closes such a call when the next message is
    sent. Until then the conversation ends on a command that seems to run, and
    the user waits for a result that cannot come.

    Only a call of the last turn that an ended process made is closed here:
    opening an old conversation must not rewrite its history. Caller holds
    ``conversation_lock`` and has restored the approvals that still wait.
    """
    first_time = conversation_id not in _opened_conversations
    if (
        # Another server's job can be lost later, when that server ends.
        not (first_time or has_marks(get_logs_dir() / conversation_id))
        or SessionManager._conversation_busy(
            conversation_id,
            SessionManager.get_sessions_for_conversation(conversation_id),
        )
        # A terminal that has the conversation open may be running the call.
        or held_by_another_process(get_logs_dir() / conversation_id)
    ):
        return
    try:
        with hold_conversation(get_logs_dir() / conversation_id):
            if first_time:
                messages = LogManager.load(
                    conversation_id, branch="main", lock=False
                ).log.messages
                reply = next(
                    (m for m in reversed(messages) if m.role == "assistant"), None
                )
                if (
                    reply is not None
                    and reply.timestamp.astimezone() < _PROCESS_STARTED
                    and unanswered_call_ids(messages)
                ):
                    _repair_dangling_calls(conversation_id, "main")
            _report_lost_jobs(conversation_id)
            _opened_conversations.add(conversation_id)
    except Exception:
        # The next connection tries again. The event stream must open regardless.
        logger.warning(
            "Could not close the ended calls of %s", conversation_id, exc_info=True
        )


def _mark_if_revoked(session: ConversationSession, tool_id: str, msg: Message):
    """Turn a revoked or deleted worker's result into a plain note.

    A deleted session is no longer an owner visible to dangling-call repair.
    The conversation may have moved on since, and strict providers reject a
    tool result that does not follow its call. Caller holds ``conversation_lock``.
    """
    if msg.call_id is None or (
        tool_id not in session._revoked_tools
        and SessionManager.get_session(session.id) is session
    ):
        return msg
    return replace(
        msg,
        call_id=None,
        content=f"Late output from interrupted tool call {msg.call_id}:\n\n{msg.content}",
    )


# Provider refusals worth classifying in the durable system message. Mirrors the
# webui's `getApiErrorPresentation` (webui/src/utils/api.ts) for the transports
# that only carry text.
_PAYMENT_ERROR_HINTS = (
    "payment_required",
    "insufficient_credits",
    "insufficient credit",
    "insufficient credits",
    "no_subscription",
)
_AUTH_ERROR_HINTS = (
    "authentication_error",
    "invalid_api_key",
    "invalid api key",
)
_STATUS_LABEL_RE = re.compile(
    r"^(?:error:\s*)?(?:error code|http(?: status)?)\s*:?\s*(\d{3})\b",
    re.IGNORECASE,
)


# Provider refusals the caller can act on: out of credits (402) or rate limited
# (429). Any other early error, including a provider 401 (our own key is bad),
# is a server fault and stays a 500.
_CALLER_ACTIONABLE_STATUSES = frozenset({402, 429})
# A 429 carrying this code is the operator's own OpenAI account out of credits,
# which the caller cannot fix or wait out: a server fault, so callers must not
# back off and retry it as a rate limit. ``usage_limit_reached`` is not listed:
# it is a plan cap that resets, and per-user allowance limits may use it too.
_OPERATOR_QUOTA_CODE = "insufficient_quota"


def _early_error_status(error: object, code: object = None) -> int:
    """HTTP status for an error event the step endpoint sees while a step starts.

    The provider's status survives only as an ``Error code: 402 - ...`` label
    in the error text; a quota refusal returned as 500 reads as a server fault.
    *code* is the event's own ``code``: the text shown to people drops it.
    """
    text = str(error).strip()
    match = _STATUS_LABEL_RE.match(text)
    if match and int(match.group(1)) in _CALLER_ACTIONABLE_STATUSES:
        status = int(match.group(1))
        # Only a 429 is rewritten: a 402 stays the caller's own payment refusal.
        if status == 429 and (
            code == _OPERATOR_QUOTA_CODE or _OPERATOR_QUOTA_CODE in text
        ):
            return 500
        return status
    return 500


# The prose after a 402 label, as in ``Error code: 402 - Daily limit reached.``
# Braces, brackets and angle brackets mean a serialized payload or a raw HTML/XML
# body, which is a dump rather than a reason.
_PAYMENT_REASON_RE = re.compile(
    r"^(?:error:\s*)?(?:error code|http(?: status)?)\s*:?\s*402\s*[-:]\s*"
    r"([^\s{}\[\]<>][^{}\[\]<>\n]{0,399})$",
    re.IGNORECASE,
)


# Words of an HTTP status rendering. A reason made only of these
# (``HTTP 402 Payment Required``, ``Payment Required (402)``) restates the
# label. Strip an HTTP protocol version (``HTTP/1.1``, ``HTTP/2``) before
# tokenizing so arbitrary numbers (amounts, error codes, dates) are kept.
_PAYMENT_STATUS_WORDS = frozenset(
    {"http", "status", "error", "code", "402", "payment", "required"}
)
_HTTP_VERSION_RE = re.compile(r"\bhttp/\d+(?:\.\d+)?\b", re.IGNORECASE)


def _is_uninformative_payment_reason(reason: str) -> bool:
    """True for a status phrase, a bare machine code, or a null scalar."""
    text = reason.strip().rstrip(".").strip("'\"")
    normalized = _HTTP_VERSION_RE.sub("http", text)
    words = re.findall(r"[^\W_]+", normalized.lower())
    if words and all(word in _PAYMENT_STATUS_WORDS for word in words):
        return True
    return bool(
        re.fullmatch(
            r"[A-Za-z0-9]+(?:_[A-Za-z0-9]+)+|none|null|nil", text, re.IGNORECASE
        )
    )


def _has_provider_error_hint(error_message: str, hints: tuple[str, ...]) -> bool:
    """Match error labels, Responses stream codes, or quoted type/code fields."""
    labels = "|".join(re.escape(hint) for hint in hints)
    return bool(
        re.match(
            rf"^(?:(?:gateway )?error:\s*)?(?:{labels})(?=\s|:|$)",
            error_message,
        )
        # ResponsesStreamError renders the code before the provider's message.
        # Anchor to that slot, not a hint in the message or a workspace path.
        or re.match(
            rf"^responses stream (?:error|response\.failed): (?:{labels}): ",
            error_message,
        )
        or re.search(
            rf"['\"](?:type|code)['\"]\s*:\s*['\"](?:{labels})['\"]",
            error_message,
        )
    )


def classify_generation_error(error_message: str) -> str:
    """Return the user-facing line for a provider generation failure.

    The webui classifies transient SSE errors, but the system message written
    here outlives the toast and the in-memory inline error, so it must carry the
    same presentation instead of an unclassified provider dump. Only a leading
    status label or an explicit provider error code is inspected, so ordinary
    tool failures pass through unchanged.
    """
    lowered = error_message.strip().lower()
    status = _STATUS_LABEL_RE.match(lowered)
    status_code = status.group(1) if status else None

    if (
        status_code == "402"
        or re.match(r"^(?:error:\s*)?payment required\b", lowered)
        or _has_provider_error_hint(lowered, _PAYMENT_ERROR_HINTS)
    ):
        # The provider's own sentence can carry what the user needs next (when a
        # daily limit resets, where to add credits), so prefer it to a guess.
        reason = _PAYMENT_REASON_RE.match(error_message.strip())
        # A bare "Payment Required" (or "402 Payment Required") is the status
        # phrase, and a lone machine code (``insufficient_credits``) or null
        # scalar (``None``) says nothing a user can act on: repeating either
        # would drop the generic line's guidance.
        if reason and not _is_uninformative_payment_reason(reason.group(1)):
            return f"Payment required — {reason.group(1).strip()}"
        return (
            "Payment required — the model account has no credits left. "
            "Add credits or switch models, then retry."
        )
    # describe_rejected_credentials' text already says what to do: only label it
    if re.match(r"^\S+ rejected the (?:api key|sign-in) \(\d{3}:", lowered):
        return f"Authentication failed — {error_message}"
    if (
        status_code == "401"
        or re.match(r"^(?:error:\s*)?unauthori[sz]ed\b", lowered)
        or _has_provider_error_hint(lowered, _AUTH_ERROR_HINTS)
    ):
        return (
            "Authentication failed — the model provider rejected the request "
            "credentials. Check the API key or sign-in, then retry."
        )
    return error_message


# The web UI recognizes this text and offers to set up a provider.
NO_MODEL_ERROR = "No model specified and no default model set"


def _persist_generation_error(
    manager: LogManager,
    session: ConversationSession,
    error_message: str,
) -> None:
    """Persist a visible generation error message and notify SSE clients.

    For the user only: a model that reads an old refusal ("allowance used up")
    believes it still holds, and declines to go on with the task.
    """
    message = classify_generation_error(error_message)
    _append_and_notify(
        manager, session, Message("system", f"Error: {message}", ui_only=True)
    )
    manager.write()


def _persist_no_model_error(
    conversation_id: str, session: ConversationSession, branch: str
) -> None:
    """Keep the reason an unanswered message got no reply, also after a reload."""
    try:
        manager = LogManager.load(conversation_id, branch=branch, lock=False)
        # Once per message: a retry would only repeat it.
        if manager.log.messages and manager.log.messages[-1].role == "user":
            _persist_generation_error(manager, session, NO_MODEL_ERROR)
    except Exception:
        logger.warning("Could not save the error to the conversation", exc_info=True)


def _auto_name_and_notify(
    config: ChatConfig,
    messages: list[Message],
    model: str,
    conversation_id: str,
) -> None:
    """Name the conversation and notify SSE clients on success. Makes an LLM call."""
    from ..util.auto_naming import try_auto_name

    name = try_auto_name(
        config,
        messages,
        model,
        save_lock=SessionManager.conversation_lock(conversation_id),
    )
    if name:
        # The step's config may predate a settings change made while the name was
        # generated; clients replace their copy with what this event carries.
        if config._logdir is not None:
            config = ChatConfig.from_logdir(config._logdir, create_workspace=False)
        config_event: ConfigChangedEvent = {
            "type": "config_changed",
            "config": _conversation_config_response(config, conversation_id),
            "changed_fields": ["name"],
        }
        SessionManager.add_event(conversation_id, config_event)


_naming_conversations: set[str] = set()
_naming_lock = threading.Lock()


def _try_auto_name_and_notify(
    config: ChatConfig,
    messages: list[Message],
    model: str,
    conversation_id: str,
) -> None:
    """Name the conversation in the background, at most one attempt at a time.

    The name takes an LLM call. The step must not wait for it: the user would
    see tools ask for approval, or run, only once the title is there.
    """
    with _naming_lock:
        if conversation_id in _naming_conversations:
            return
        _naming_conversations.add(conversation_id)

    def _run() -> None:
        try:
            _auto_name_and_notify(config, messages, model, conversation_id)
        except Exception:
            logger.warning("Auto-naming failed", exc_info=True)
        finally:
            with _naming_lock:
                _naming_conversations.discard(conversation_id)

    # Request-scoped config and model live in ContextVars.
    thread = threading.Thread(
        target=contextvars.copy_context().run,
        args=(_run,),
        daemon=True,
        name="auto-naming",
    )
    try:
        thread.start()
    except Exception:
        with _naming_lock:
            _naming_conversations.discard(conversation_id)
        logger.warning("Could not start auto-naming", exc_info=True)


def close_acp_runtime_bg(acp_runtime: "AcpSessionRuntime") -> None:
    """Close an ACP runtime in a background thread (handles both sync and async callers)."""
    pid = acp_runtime.process_pid

    def _run() -> None:
        try:
            asyncio.run(acp_runtime.close())
            logger.debug("ACP runtime closed (pid=%s)", pid)
        except Exception:
            logger.warning("Failed to close ACP runtime (pid=%s)", pid, exc_info=True)

    t = threading.Thread(target=_run, daemon=True, name="acp-close")
    t.start()


def _is_voice_call_turn(m: Message) -> bool:
    return bool((m.metadata or {}).get("voice_call"))


def _is_acp_text_turn(m: Message) -> bool:
    return not m.ui_only and not _is_voice_call_turn(m)


def _acp_prompts(messages: list[Message]) -> list[Message]:
    """User messages ACP may prompt with.

    Voice-call transcripts are excluded: they were answered on the call, and
    their replies say nothing about the text prompts around them.
    """
    return [m for m in messages if m.role == "user" and _is_acp_text_turn(m)]


def _acp_prompt_with_history(messages: list[Message], prompt: Message) -> str:
    """Frame the visible prefix as context for the first new ACP turn."""
    history: list[dict[str, str]] = []
    for message in messages:
        if message is prompt:
            break
        if (
            message.role in ("user", "assistant")
            and not message.hide
            and not message.ui_only
            and not _is_voice_call_turn(message)
        ):
            history.append({"role": message.role, "content": message.content})
    else:
        return prompt.content
    if not history:
        return prompt.content

    recent = []
    remaining = 16_000
    for entry in reversed(history[-24:]):
        content = entry["content"]
        if not remaining:
            break
        recent.append({**entry, "content": content[-remaining:]})
        remaining -= min(len(content), remaining)
    return (
        "Previous conversation for reference only. Do not repeat old requests "
        "or actions. Respond to the current request below.\n"
        + json.dumps(list(reversed(recent)), ensure_ascii=False)
        + "\n\nCurrent request:\n"
        + prompt.content
    )


def _acp_prompt_key(m: Message) -> str:
    """Timestamp plus a digest of the content, the base of a prompt's ID.

    Timestamps alone collide (client-supplied on create, back-to-back
    ``datetime.now()``, second-resolution imports), so identical timestamps
    are told apart by content and, for byte-identical prompts, by ordinal.
    ``surrogatepass`` keeps a stored lone surrogate encodable: JSON accepts
    such a string, and the scan must not abort on one.
    """
    digest = hashlib.sha256(
        m.content.encode("utf-8", errors="surrogatepass")
    ).hexdigest()[:16]
    return f"{m.timestamp.isoformat()}#{digest}"


def _acp_reply_ids(messages: list[Message]) -> set[str]:
    """Prompt IDs that ACP replies in ``messages`` still reference."""
    return {
        tagged
        for m in messages
        if m.role == "assistant"
        and isinstance(tagged := (m.metadata or {}).get("acp_answered_user_id"), str)
    }


def _acp_reply_follows(messages: list[Message], index: int, prompt_id: str) -> bool:
    """True if a reply after ``messages[index]`` still references ``prompt_id``."""
    return any(
        m.role == "assistant"
        and (m.metadata or {}).get("acp_answered_user_id") == prompt_id
        for m in messages[index + 1 :]
    )


def _acp_prompt_ids(prompts: list[Message], taken: Iterable[str] = ()) -> list[str]:
    """Stable identity per prompt.

    The identity is persisted on the message (``metadata["acp_prompt_id"]``)
    before a reply is tagged with it, so editing the prompt text afterwards
    leaves the reply's tag resolvable. Prompts still lacking a stored ID get
    the same deterministic timestamp+content+ordinal value, which is then
    persisted by ``_assign_acp_prompt_ids``. Unlike a list position, the ID
    survives deleting an older prompt, including one with the same timestamp
    but different content.
    """
    # Reserve every stored identity first, including prompts later in the log:
    # deletion or insertion must not let an untagged prompt claim a survivor's ID.
    # ``taken`` adds IDs that replies still reference (see ``_acp_reply_ids``):
    # a deleted prompt's ID stays taken while a reply points at it, or a new
    # prompt with the same text and timestamp would inherit its answer.
    reserved = set(taken) | {
        stored
        for m in prompts
        if isinstance(stored := (m.metadata or {}).get("acp_prompt_id"), str) and stored
    }
    seen: dict[str, int] = {}
    ids = []
    for m in prompts:
        key = _acp_prompt_key(m)
        ordinal = seen.get(key, 0)
        seen[key] = ordinal + 1
        stored = (m.metadata or {}).get("acp_prompt_id")
        if isinstance(stored, str) and stored:
            ids.append(stored)
        else:
            while (prompt_id := f"{key}#{ordinal}") in reserved:
                ordinal += 1
            seen[key] = ordinal + 1
            reserved.add(prompt_id)
            ids.append(prompt_id)
    return ids


def _assign_acp_prompt_ids(
    messages: list[Message], taken: Iterable[str] = ()
) -> tuple[list[Message], bool]:
    """Return ``messages`` with every ACP prompt's identity persisted.

    Called under the conversation reservation before the answered cursor is
    derived, so the identity a reply will be tagged with is already durable
    and survives a later content edit. The second element reports whether any
    message changed. Changed prompts are replaced rather than mutated: the
    log's append detection compares message identity, so an in-place metadata
    edit would never be rewritten to the transcript.

    ``taken`` adds IDs that other stored copies' replies still reference, so a
    compacted view cannot assign (and then copy) an ID that full history
    already uses for a deleted prompt's reply.
    """
    prompts = _acp_prompts(messages)
    prompt_ids = {
        id(m): pid
        for m, pid in zip(
            prompts,
            _acp_prompt_ids(prompts, set(taken) | _acp_reply_ids(messages)),
        )
    }
    changed = False
    updated: list[Message] = []
    for m in messages:
        prompt_id = prompt_ids.get(id(m))
        if prompt_id is None or (m.metadata or {}).get("acp_prompt_id") == prompt_id:
            updated.append(m)
            continue
        updated.append(
            replace(m, metadata={**(m.metadata or {}), "acp_prompt_id": prompt_id})
        )
        changed = True
    return updated, changed


def _persist_acp_prompt_ids(manager: LogManager) -> None:
    """Assign ACP prompt IDs on the active log and store them in every copy.

    IDs are derived from the active log (possibly a compacted view). Writing
    them through ``manager.log`` would tag only the view: on full history the
    untagged prompt would then be re-derived to the next ordinal, because its
    reply already reserves the original ID, and read as unanswered. Prompts
    in the other copies are matched by timestamp and content, since each copy
    holds its own message objects. This runs even when no ID is new: logs
    saved before IDs were copied can hold a tagged view and an untagged branch.

    Reply IDs from every stored copy are reserved before assignment, so a view
    that summarised a reply away cannot reuse that reply's ID and copy it onto
    a replacement prompt in full history. A copied ID is skipped only when
    that copy's matching reply sits before the prompt: that is a leftover
    answer to a deleted prompt, not the older-log repair where the reply
    still follows the untagged original.
    """
    taken: set[str] = set()

    def collect_reply_ids(copy: list[Message]) -> list[Message]:
        taken.update(_acp_reply_ids(copy))
        return copy

    manager.map_logs(collect_reply_ids, write=False)
    messages, changed = _assign_acp_prompt_ids(manager.log.messages, taken)
    if changed:
        # The active log gets its IDs by position, as before.
        manager.log = manager.log.replace(messages=messages)
    keys = Counter((m.timestamp, m.content) for m in messages if m.role == "user")
    ids = {
        (m.timestamp, m.content): (m.metadata or {})["acp_prompt_id"]
        for m in messages
        if m.role == "user"
        and (m.metadata or {}).get("acp_prompt_id")
        and keys[(m.timestamp, m.content)] == 1
    }

    def tag(copy: list[Message]) -> list[Message]:
        # Identical prompts (same timestamp and content) are ambiguous within
        # a copy, even if the view kept only one of them: leave those to be
        # derived on that copy rather than give both one ID. A stored ID is
        # never replaced. Skip an ID only when this copy's reply already
        # references it *and* that reply sits before the prompt: a leftover
        # answer to a deleted prompt. If the reply follows the prompt, this
        # is the older-log repair (tagged view, untagged branch, reply kept).
        counts = Counter((m.timestamp, m.content) for m in copy if m.role == "user")
        reserved = _acp_reply_ids(copy)
        tagged = []
        for i, m in enumerate(copy):
            key = (m.timestamp, m.content)
            prompt_id = ids.get(key) if m.role == "user" and counts[key] == 1 else None
            if (
                prompt_id is None
                or (m.metadata or {}).get("acp_prompt_id")
                or (
                    prompt_id in reserved and not _acp_reply_follows(copy, i, prompt_id)
                )
            ):
                tagged.append(m)
            else:
                tagged.append(
                    replace(
                        m, metadata={**(m.metadata or {}), "acp_prompt_id": prompt_id}
                    )
                )
        return tagged

    if not manager.map_logs(tag) and changed:
        manager.write()


def _set_acp_prompt_sent(manager: LogManager, prompt_id: str, sent: bool) -> None:
    """Set or remove the ``acp_prompt_sent`` mark on one prompt (caller writes).

    Updates every stored copy of the branch, not only the active compacted
    view, so the mark survives a switch to full history. It does not write:
    clearing the mark must be saved together with the reply it gives way to,
    or a crash between the two writes leaves neither and the prompt runs again.

    A copy whose prompt has no ``acp_prompt_id`` is deliberately left
    unmarked. ``_persist_acp_prompt_ids`` leaves only ambiguous copies
    untagged: a ``(timestamp, content)`` key that repeats within the copy, or
    a reply that precedes its prompt. Live prompts get fresh microsecond
    timestamps, so repeated keys come only from imported history
    (client-supplied timestamps on conversation create) or legacy lines
    stamped with the file mtime. Guessing which copy was sent could make
    ``_acp_answered_indices`` skip a prompt the agent never saw. Not
    marking it costs at most one re-send after an interrupted step, which
    is the safe failure (gptme/gptme#5500).
    """

    def update(m: Message) -> Message:
        metadata = m.metadata or {}
        if m.role != "user" or metadata.get("acp_prompt_id") != prompt_id:
            return m
        if bool(metadata.get("acp_prompt_sent")) == sent:
            return m
        new = metadata.copy()
        if sent:
            new["acp_prompt_sent"] = True
        else:
            new.pop("acp_prompt_sent", None)
        return replace(m, metadata=new)

    manager.update_messages(update, write=False)


def _save_revoked_acp_reply(
    manager: LogManager,
    session: ConversationSession,
    prompt_id: str,
    msg: Message,
) -> None:
    """Save an interrupted step's reply next to the prompt it answers.

    The interrupted prompt can return after the user has moved on. Appending
    its reply at the end would place it after a newer prompt, where anything
    reading the log by position takes it as that prompt's answer. Insert it
    directly after its prompt instead, and drop it if the prompt was deleted.
    """
    if any(
        m.role == "user"
        and (m.metadata or {}).get("acp_prompt_id") == prompt_id
        and (m.metadata or {}).get("acp_prompt_deleted")
        for m in manager.full_log
    ):
        logger.info("Dropping reply to explicitly deleted ACP prompt %s", prompt_id)
        manager.write()
        return
    messages = list(manager.log.messages)
    prompt_index = next(
        (
            i
            for i, m in enumerate(messages)
            if m.role == "user" and (m.metadata or {}).get("acp_prompt_id") == prompt_id
        ),
        None,
    )
    if prompt_index is not None and not any(
        m.role == "user" for m in messages[prompt_index + 1 :]
    ):
        _append_and_notify(manager, session, msg)
        manager.write()
        return
    # A compaction can summarise the prompt out of the view while another
    # copy still holds it untagged. Its ID is ``<key>#<ordinal>``. The ordinal
    # is local to the view, so it cannot identify an occurrence in full history.
    prompt_key = (
        _acp_prompt_key(messages[prompt_index])
        if prompt_index is not None
        else prompt_id.rpartition("#")[0]
    )

    def inserted(copy: list[Message]) -> list[Message]:
        # Prefer persisted identity; fall back only to a unique key match in
        # this copy. Never guess between identical imported prompts or append
        # a reply to a view that no longer contains its question.
        tagged = [
            i
            for i, m in enumerate(copy)
            if m.role == "user" and (m.metadata or {}).get("acp_prompt_id") == prompt_id
        ]
        matches = tagged or [
            i for i, m in enumerate(copy) if _is_acp_prompt(m, prompt_id, prompt_key)
        ]
        if len(matches) != 1:
            return copy
        prompt_index = matches[0]
        prompt = copy[prompt_index]
        if not (prompt.metadata or {}).get("acp_prompt_id"):
            # Keep the reply resolvable when IDs are next assigned on full
            # history: otherwise its own tag reserves this prompt's old ID.
            copy[prompt_index] = replace(
                prompt, metadata={**(prompt.metadata or {}), "acp_prompt_id": prompt_id}
            )
        index = prompt_index + 1
        return copy[:index] + [msg] + copy[index:]

    if not manager.map_logs(inserted):
        logger.info("Dropping reply to missing or ambiguous ACP prompt %s", prompt_id)
        manager.write()
        return
    from ..logmanager import eventlog

    manager._write_event_log(
        eventlog.EVENT_MESSAGE_EDIT,
        messages=manager._branches[manager.current_branch].messages,
    )
    _emit_conversation_edited(
        manager,
        session,
        prompt_index + 1 if prompt_index is not None else len(messages),
    )


def _is_acp_prompt(m: Message, prompt_id: str, prompt_key: str) -> bool:
    """Whether ``m`` is the prompt ``prompt_id``, tagged or untagged by ``prompt_key``."""
    if m.role != "user":
        return False
    stored = (m.metadata or {}).get("acp_prompt_id")
    if stored:
        return stored == prompt_id
    return _acp_prompt_key(m) == prompt_key


def _emit_conversation_edited(
    manager: LogManager, session: ConversationSession, insert_at: int
) -> None:
    if session.conversation_id is None:
        raise ValueError("Server sessions must have conversation_id")
    log_dict = manager.to_dict(branches=True)
    SessionManager.add_event(
        session.conversation_id,
        {
            "type": "conversation_edited",
            "index": insert_at,
            "truncated": False,
            "log": log_dict.get("log", []),
            "branches": log_dict.get("branches", {}),
        },
    )


def _acp_answered_indices(messages: list[Message]) -> set[int]:
    """Prompt positions answered according to the log, including non-prefixes.

    ACP replies record the ID (see ``_acp_prompt_ids``) of the prompt they
    answer. An untagged assistant reply (a normal step, or an ACP reply from an
    older log) answers every prompt before it. Voice-call replies answer none.
    A prompt still marked ``acp_prompt_sent`` counts as done: the agent may
    already have executed it, so it is never sent twice. While its step runs,
    the mark clears when the reply is saved, even if the step was interrupted
    meanwhile. It survives without a reply only if ``prompt()`` failed after
    its step was interrupted, or the server stopped before the reply was saved.
    """
    position = {
        prompt_id: i
        for i, prompt_id in enumerate(
            _acp_prompt_ids(_acp_prompts(messages), _acp_reply_ids(messages))
        )
    }
    answered: set[int] = set()
    prompts_seen = 0
    for m in messages:
        if not _is_acp_text_turn(m):
            continue
        if m.role == "user":
            if (m.metadata or {}).get("acp_prompt_sent"):
                answered.add(prompts_seen)
            prompts_seen += 1
        elif m.role == "assistant":
            tagged = (m.metadata or {}).get("acp_answered_user_id")
            if isinstance(tagged, str):
                # A deleted prompt leaves nothing to mark answered.
                if tagged in position:
                    answered.add(position[tagged])
            else:
                answered.update(range(prompts_seen))
    return answered


def _acp_answered_cursor(messages: list[Message]) -> int:
    """Last consecutively answered prompt (-1 if the first is pending).

    This compatibility cursor is informational; pending selection uses the
    full set so a reply to a later prompt cannot hide an earlier gap.
    """
    answered = _acp_answered_indices(messages)
    cursor = -1
    while cursor + 1 in answered:
        cursor += 1
    return cursor


async def _acp_step(
    conversation_id: str,
    session: "ConversationSession",
    workspace: Path,
    step_seq: int | None = None,
    max_tokens: int | None = None,
    temperature: float | None = None,
    top_p: float | None = None,
) -> None:
    """Run one conversation step via the per-session ACP subprocess.

    Sends all *pending* user messages (since the ACP cursor) to the ACP
    runtime and emits SSE events for the final assistant response. Tool
    execution happens autonomously inside the subprocess so no tool-confirmation
    flow is needed here.

    Limitations (compared to the in-process ``step()``):
    - No per-token streaming (response arrives in one chunk)
    - Tool confirmations are auto-approved inside the subprocess

    Args:
        step_seq: The epoch this step owns, captured under step_lock by the
            caller. An interrupt bumps ``session.step_seq``, so a stale worker
            resuming after a replacement step has been reserved must not clear
            ``session.generating`` or emit ``step_complete`` for that epoch.
            If None, falls back to sampling ``session.step_seq`` at entry.
    """
    from ..hooks import (
        current_conversation_id,
        current_server_branch,
        current_session_id,
    )

    conversation_token = current_conversation_id.set(conversation_id)
    session_token = current_session_id.set(session.id)
    branch_token = current_server_branch.set("main")
    my_step_seq = step_seq if step_seq is not None else session.step_seq

    try:
        # Validate acp_runtime is set (use explicit check, not assert which python -O disables)
        if session.acp_runtime is None:
            logger.error(
                "_acp_step called without acp_runtime for session %s", conversation_id
            )
            SessionManager.add_event(
                conversation_id,
                {
                    "type": "error",
                    "error": "Internal error: ACP runtime not initialized",
                },
            )
            # Release the reservation and emit step_complete (matching the
            # in-process step() early-exit paths and the documented
            # contract) under step_lock so this can't race a new reservation.
            with session.step_lock:
                if session.step_seq == my_step_seq:
                    session.generating = False
                    session.generating_since = None
                    SessionManager.add_event(conversation_id, {"type": "step_complete"})
            return
        acp_runtime = session.acp_runtime  # snapshot to avoid TOCTOU races

        logdir = get_logs_dir() / conversation_id
        chat_config = ChatConfig.load_or_create(logdir)
        if chat_config._degraded is True or chat_config._logdir is None:
            _refuse_degraded_step(conversation_id, session, "main", my_step_seq)
            return
        effective_max_tokens = (
            max_tokens if max_tokens is not None else chat_config.max_tokens
        )
        prepare_execution_environment(
            workspace=workspace,
            tools=SessionManager.clamp_to_server_tools(chat_config.tools),
            chat_config=chat_config,
            server=True,
            saved_tools=chat_config._saved_tools,
        )

        # Enforce the session's URL-host allowlist on this step context.
        set_session_allow_hosts(chat_config.allow_hosts)

        manager = LogManager.load(conversation_id, lock=False)
        CostTracker.ensure_session(session_id_for_logdir(manager.logdir))

        # Keep server-side hook semantics aligned with the in-process step path.
        assistant_messages = [m for m in manager.log.messages if m.role == "assistant"]
        if len(assistant_messages) == 0:
            if session_start_msgs := trigger_hook(
                HookType.SESSION_START,
                logdir=logdir,
                workspace=workspace,
                initial_msgs=manager.log.messages,
            ):
                for hook_msg in session_start_msgs:
                    _append_and_notify(manager, session, hook_msg)
                manager.write()

        try:
            if pre_msgs := trigger_hook(
                HookType.STEP_PRE,
                manager=manager,
                notification_branch=manager.current_branch,
            ):
                for hook_msg in pre_msgs:
                    _append_and_notify(manager, session, hook_msg)
                manager.write()
        except Exception as e:
            # The STEP_PRE trigger sits outside the inner try/finally that
            # releases the generating reservation, so a session-completion
            # signal from a hook (e.g. the policy-block budget) would otherwise
            # escape _acp_step with the reservation still held and no
            # step_complete emitted — leaving the session stuck as
            # "generating". Release it with the same compare-and-clear contract
            # as the finally block before propagating (parity with step()).
            from ..tools.complete import SessionCompleteException  # fmt: skip

            if isinstance(e, SessionCompleteException):
                # ACP TURN_POST runs after the prompt loop, so a STEP_PRE
                # completion never reached it. Run post-turn hooks now so
                # autocommit/pre-commit observe the previous turn's tools
                # (parity with chat.py and step()).
                released = False
                # Serialize with interrupts, replacement reservations and log
                # mutations. Hooks may block, so do not hold step_lock across
                # them; conversation_lock prevents ownership changing here.
                with SessionManager.conversation_lock(conversation_id):
                    with session.step_lock:
                        owns_step = session.step_seq == my_step_seq
                    if owns_step:
                        try:
                            _run_turn_post_on_stop(manager.current_branch, session)
                        finally:
                            with session.step_lock:
                                session.generating = False
                                session.generating_since = None
                                SessionManager.add_event(
                                    conversation_id, {"type": "step_complete"}
                                )
                                released = True
                if released:
                    if not _drain_pending_tool_continuations(conversation_id):
                        SessionManager.retry_deferred_watch_wakes(conversation_id)
            raise

        user_messages = _acp_prompts(manager.log.messages)
        if not user_messages:
            error_event: ErrorEvent = {
                "type": "error",
                "error": "No user message to process",
            }
            SessionManager.add_event(conversation_id, error_event)
            manager.write()
            # Release the reservation and emit step_complete (matching the
            # in-process step() early-exit paths and the documented
            # contract) under step_lock so this can't race a new reservation.
            with session.step_lock:
                if session.step_seq == my_step_seq:
                    session.generating = False
                    session.generating_since = None
                    SessionManager.add_event(conversation_id, {"type": "step_complete"})
            return

        async def _on_acp_update(_session_id: str, update: Any) -> None:
            # Best-effort bridge: forward ACP session_update text chunks to SSE.
            # This callback is shared with a replacement step while an
            # interrupted prompt is still streaming, so it must not collect the
            # reply text: those chunks belong to the prompt that is finishing,
            # not to this step's answer. ``prompt()`` returns the text the
            # runtime attributed to the prompt it sent.
            for chunk in _iter_text_from_acp_update(update):
                if not chunk:
                    continue
                SessionManager.add_event(
                    conversation_id,
                    {"type": "generation_progress", "token": chunk},
                )

        # Everything from here on runs inside the cleanup boundary that
        # releases the generating reservation, so a failure while deriving the
        # cursor cannot leave the conversation stuck as "generating".
        try:
            # Replies live in the shared log, so the log is the authority on
            # which prompts are done. Persist each prompt's identity before any
            # reply is tagged with it, so a later text edit cannot orphan the
            # tag. Re-derive the cursor on every step: a fresh session
            # (reconnect, restart) or a stale tab must not re-prompt a turn
            # another session answered, and a positional in-session cursor goes
            # stale when an older message is deleted, so it must never outrank
            # the log.
            # Load and save under the conversation lock other writers use, so
            # a turn saved (e.g. a voice-call transcript) after this step's
            # earlier load is not dropped by the rewrite that persists IDs.
            with SessionManager.conversation_lock(conversation_id):
                with session.step_lock:
                    if session.step_seq != my_step_seq:
                        return
                    # Install the streaming callback only while this step owns
                    # the reservation; the runtime's callback is shared with any
                    # replacement step.
                    acp_runtime.set_on_update(_on_acp_update)
                manager = LogManager.load(conversation_id, lock=False)
                _persist_acp_prompt_ids(manager)
                user_messages = _acp_prompts(manager.log.messages)
                session.acp_last_user_msg_index = _acp_answered_cursor(
                    manager.log.messages
                )
                transcript = manager.log.messages
                answered_indices = _acp_answered_indices(transcript)
            pending_user_messages = [
                (i, m) for i, m in enumerate(user_messages) if i not in answered_indices
            ]
            if not pending_user_messages:
                duplicate_error_event: ErrorEvent = {
                    "type": "error",
                    "error": "No new user message to process",
                }
                SessionManager.add_event(conversation_id, duplicate_error_event)
                return

            SessionManager.add_event(conversation_id, {"type": "generation_started"})

            final_msg: Message | None = None
            prompt_ids = _acp_prompt_ids(user_messages)

            for absolute_index, user_msg in pending_user_messages:
                prompt_id = prompt_ids[absolute_index]
                with session.step_lock:
                    if session.step_seq != my_step_seq:
                        return

                def _mark_sent(prompt_id: str = prompt_id) -> bool:
                    # Mark the prompt as sent before the agent can act on it,
                    # but only once it is really being sent: the runtime runs
                    # this after the prompt lock, which an interrupted prompt
                    # can hold for its whole turn. A mark set while queued
                    # would outlive a restart or a second interrupt and the
                    # prompt would be skipped though the agent never saw it.
                    with (
                        SessionManager.conversation_lock(conversation_id),
                        session.step_lock,
                    ):
                        if session.step_seq != my_step_seq:
                            return False
                        manager = LogManager.load(conversation_id, lock=False)
                        _set_acp_prompt_sent(manager, prompt_id, True)
                        manager.write()
                        return True

                prompt = (
                    _acp_prompt_with_history(transcript, user_msg)
                    if session.acp_send_history
                    else user_msg.content
                )
                try:
                    text, _raw = await acp_runtime.prompt(
                        prompt, max_tokens=effective_max_tokens, on_send=_mark_sent
                    )
                except AcpPromptNotSent:
                    # Revoked while queued: nothing was sent or marked, so the
                    # owning step sends this prompt.
                    return
                except Exception:
                    # A prompt that failed on its own is retried by a later step;
                    # one whose step was interrupted keeps the mark.
                    with (
                        SessionManager.conversation_lock(conversation_id),
                        session.step_lock,
                    ):
                        if session.step_seq == my_step_seq:
                            manager = LogManager.load(conversation_id, lock=False)
                            _set_acp_prompt_sent(manager, prompt_id, False)
                            manager.write()
                    raise
                # Commit only while this epoch still owns the step. Interrupts
                # take these locks too, so revocation cannot slip between the
                # ownership check and the durable answered marker. Reload to
                # preserve other writers' turns saved while prompt() awaited.
                #
                # A revoked step still saves the reply it got. The agent has
                # already acted on the prompt, and the replacement step skips a
                # prompt marked sent, so dropping the reply would lose the turn
                # silently, and re-sending it would run its tools twice. The
                # revoked step starts nothing else and leaves the reservation
                # and completion events to the step that owns them.
                with (
                    SessionManager.conversation_lock(conversation_id),
                    session.step_lock,
                ):
                    revoked = session.step_seq != my_step_seq
                    manager = LogManager.load(conversation_id, lock=False)
                    # ``prompt()`` returns the text the runtime attributed to
                    # this prompt: the response text, or the buffer the runtime
                    # filled while streaming. Both survive the step callback
                    # being handed to a replacement, which is what makes this
                    # safe for a revoked step. The step's own callback cannot be
                    # used for the answer: a replacement installs its own
                    # callback, and the runtime stops forwarding to this one.
                    final_text = text
                    if revoked:
                        metadata: MessageMetadata = {
                            "acp_answered_user_id": prompt_id,
                            "acp_interrupted": True,
                        }
                    else:
                        metadata = {"acp_answered_user_id": prompt_id}
                    # The tagged reply now records that this prompt is done.
                    _set_acp_prompt_sent(manager, prompt_id, False)
                    msg = Message("assistant", final_text, metadata=metadata)
                    if revoked:
                        _save_revoked_acp_reply(manager, session, prompt_id, msg)
                        return
                    _append_and_notify(manager, session, msg)
                    manager.write()
                    session.acp_last_user_msg_index = _acp_answered_cursor(
                        manager.log.messages
                    )
                    session.acp_send_history = False
                    final_msg = msg

            stopped = _reply_step_stopped(
                conversation_id, session, my_step_seq, "main", manager
            )
            # Hooks can run long enough for an interrupt to replace this step.
            # Run them outside the locks, but still check ownership at each write.
            for hook_msg in trigger_hook(HookType.TURN_POST, manager=manager):
                with (
                    SessionManager.conversation_lock(conversation_id),
                    session.step_lock,
                ):
                    if session.step_seq != my_step_seq:
                        return
                    _append_and_notify(manager, session, hook_msg)

            with SessionManager.conversation_lock(conversation_id), session.step_lock:
                if session.step_seq != my_step_seq:
                    return
                manager.write(sync=True)

                if final_msg is None:
                    # Guard explicitly rather than relying on assert under python -O.
                    logger.warning(
                        "ACP step produced no final message for conversation %s",
                        conversation_id,
                    )
                    no_msg_event: ErrorEvent = {
                        "type": "error",
                        "error": "ACP step completed but produced no assistant message",
                    }
                    SessionManager.add_event(conversation_id, no_msg_event)
                else:
                    SessionManager.add_event(
                        conversation_id,
                        {
                            "type": "generation_complete",
                            "message": msg2dict(
                                final_msg, manager.workspace, manager.logdir
                            ),
                        },
                    )

                if stopped:
                    session.checkpoint_needs_continuation = False

            _try_auto_name_and_notify(
                chat_config,
                manager.log.messages,
                chat_config.model or "",
                conversation_id,
            )
        except Exception as e:
            logger.exception("Error during ACP step: %s", e)
            session.last_error = str(e)
            SessionManager.add_event(
                conversation_id, {"type": "error", "error": str(e)}
            )
        finally:
            # A replacement step (interrupt + /step) bumps session.step_seq
            # before this worker's finally runs; a stale worker must not clear
            # the new step's generating flag or emit a stale step_complete.
            # Compare-and-clear and the event are atomic under step_lock, so a
            # new reservation can't slip in between them.
            # The same holds for the shared streaming callback: once replaced,
            # it belongs to the new step and clearing it would cut off its reply.
            released = False
            with session.step_lock:
                acp_runtime.clear_on_update(_on_acp_update)
                if session.step_seq == my_step_seq:
                    session.generating = False
                    session.generating_since = None
                    SessionManager.add_event(conversation_id, {"type": "step_complete"})
                    released = True
            if released:
                if not _drain_pending_tool_continuations(conversation_id):
                    SessionManager.retry_deferred_watch_wakes(conversation_id)
    finally:
        current_conversation_id.reset(conversation_token)
        current_session_id.reset(session_token)
        current_server_branch.reset(branch_token)


def _start_acp_step_thread(
    conversation_id: str,
    session: "ConversationSession",
    workspace: Path,
    *,
    reserved: bool = False,
    step_seq: int | None = None,
    max_tokens: int | None = None,
    temperature: float | None = None,
    top_p: float | None = None,
) -> bool:
    """Start an ACP-backed step unless another operation has reserved it."""
    if not reserved:
        with SessionManager.conversation_lock(conversation_id), session.step_lock:
            if (
                SessionManager.conversation_generating(conversation_id)
                or SessionManager.command_is_active(conversation_id)
                or SessionManager.conversation_executing_current_tools(conversation_id)
                or SessionManager.conversation_pending_call_cleanup(conversation_id)
            ):
                return False
            session.generating = True
            session.generating_since = datetime.now(tz=timezone.utc)
            session.woken_at = session.generating_since.timestamp()
            if step_seq is None:
                # A stale in-process worker must not release this ACP step's
                # reservation after its own step() released and re-raised.
                session.step_seq += 1
                step_seq = session.step_seq
    session.last_error = None

    def _run() -> None:
        from ..hooks import current_conversation_id, current_session_id

        current_conversation_id.set(conversation_id)
        current_session_id.set(session.id)
        asyncio.run(
            _acp_step(
                conversation_id,
                session,
                workspace,
                step_seq=step_seq,
                max_tokens=max_tokens,
                temperature=temperature,
                top_p=top_p,
            )
        )

    # Propagate request-scoped ContextVars (model, config, tools) into the ACP
    # worker thread; hook/session vars are then set explicitly in that thread.
    ctx = contextvars.copy_context()
    release_writer: Callable[[], None] = lambda: None  # noqa: E731
    try:
        worker, release_writer = _pin_writer_worker(session, _run)
        t = threading.Thread(
            target=ctx.run, args=(_run_with_fresh_loaded_files, worker), daemon=True
        )
        t.start()
    except Exception:
        release_writer()
        with session.step_lock:
            if step_seq is None or session.step_seq == step_seq:
                session.generating = False
                session.generating_since = None
        raise
    return True


# ---------------------------------------------------------------------------
# In-Process Step Execution
# ---------------------------------------------------------------------------


def _refuse_degraded_step(
    conversation_id: str,
    session: ConversationSession,
    branch: str,
    my_step_seq: int,
) -> None:
    """Fail a step whose saved chat config could not be read faithfully."""
    message = (
        "Chat config is degraded or unreadable; repair config.toml before continuing"
    )
    # Publish nothing before ownership is confirmed: an interrupt bumps
    # step_seq without waiting for this worker, so a superseded worker must not
    # append an error to the new turn or leave last_error / an error event that
    # fails the replacement step.
    with SessionManager.conversation_lock(conversation_id), session.step_lock:
        if session.step_seq != my_step_seq:
            return
        try:
            manager = LogManager.load(conversation_id, branch=branch, lock=False)
            _persist_generation_error(manager, session, message)
        except Exception:
            logger.exception("Failed to persist degraded-config refusal")
        session.last_error = message
        SessionManager.add_event(conversation_id, {"type": "error", "error": message})
        _keep_steer_prompts(conversation_id, session, branch)
        session.finish_skill_turn("failed")
        session.generating = False
        session.generating_since = None
        # Emit while still holding step_lock — see step() finally.
        SessionManager.add_event(conversation_id, {"type": "step_complete"})


@trace_function("api_v2.step", attributes={"component": "api_v2"})
def step(
    conversation_id: str,
    session: ConversationSession,
    model: str,
    workspace: Path,
    branch: str = "main",
    auto_confirm: bool = False,
    stream: bool | None = None,
    step_seq: int | None = None,
    max_tokens: int | None = None,
    temperature: float | None = None,
    top_p: float | None = None,
) -> None:
    """
    Generate a response and detect tools.

    This function handles generating a response from the LLM and detecting tools
    in the response. When tools are detected, it creates a pending tool record
    and either waits for confirmation or auto-confirms based on settings.

    It's designed to be used both for initial generation and for continuing
    after tool execution is complete.

    Args:
        conversation_id: The conversation ID
        session: The current session
        model: Model to use
        workspace: Workspace to use
        branch: Branch to use (default: "main")
        auto_confirm: Whether to auto-confirm tools (default: False)
        stream: Whether to stream the response (default: the conversation's setting)
        step_seq: The epoch this step owns, captured under step_lock by the caller.
            Used in finally to detect whether the continuation has taken ownership.
            If None, falls back to sampling session.step_seq at entry (racy on delay).
        max_tokens: Optional request-scoped response limit. Falls back to the
            conversation config when omitted.
        temperature: Optional request-scoped sampling temperature. Falls back to
            the conversation config when omitted.
        top_p: Optional request-scoped nucleus sampling parameter. Falls back to
            the conversation config when omitted.
    """

    # Load chat config and prepare execution environment
    from .tool_palette import capture_tool_palette, config_revision

    logdir = get_logs_dir() / conversation_id
    chat_config = ChatConfig.load_or_create(logdir)
    # Recovery defaults (a degraded or logdir-less read) may serve metadata but
    # never run a step: dropped [mcp]/[chat] sections would widen tools, MCP
    # servers and host limits. The HTTP handlers refuse earlier; this covers the
    # wake and A2A paths, which reach step() without them.
    if chat_config._degraded is True or chat_config._logdir is None:
        _refuse_degraded_step(
            conversation_id,
            session,
            branch,
            step_seq if step_seq is not None else session.step_seq,
        )
        return
    palette_revision = config_revision(logdir)
    effective_max_tokens = (
        max_tokens if max_tokens is not None else chat_config.max_tokens
    )
    effective_temperature = (
        temperature if temperature is not None else chat_config.temperature
    )
    effective_top_p = top_p if top_p is not None else chat_config.top_p
    effective_stream = stream if stream is not None else chat_config.stream
    prepare_execution_environment(
        workspace=workspace,
        tools=SessionManager.clamp_to_server_tools(chat_config.tools),
        chat_config=chat_config,
        server=True,
        saved_tools=chat_config._saved_tools,
    )

    # Enforce the session's URL-host allowlist for tools executed directly
    # on this step thread (execute_tool_thread sets it again for its own
    # execution context).
    set_session_allow_hosts(chat_config.allow_hosts)

    # Load conversation
    manager = LogManager.load(
        conversation_id,
        branch=branch,
        lock=False,
    )
    CostTracker.ensure_session(session_id_for_logdir(manager.logdir))

    # Snapshot the step sequence at the earliest possible point — before any
    # early-exit path that might clear `generating`. All generating=False clears
    # below (workspace missing, no messages, and the main finally block) use
    # compare-and-clear against this value so that a descheduled thread waking
    # up in the setup phase cannot erase a newer step's reservation.
    # Use the epoch passed by the caller (captured under step_lock before thread
    # spawn) rather than sampling session.step_seq here. A thread delayed before
    # this line could see the epoch of a replacement step if interrupt + /step
    # ran while the thread was descheduled.
    my_step_seq = step_seq if step_seq is not None else session.step_seq
    # A call saved by an earlier server run, or by a deleted session, has no
    # in-memory owner left to answer it. Close it before hooks append to the
    # turn or any provider sees it; a failed repair fails the step instead.
    if _has_dangling_calls(manager):
        with SessionManager.conversation_lock(conversation_id), session.step_lock:
            if session.step_seq == my_step_seq and not session.interrupted:
                try:
                    repaired = _repair_dangling_calls(conversation_id, branch)
                except Exception as e:
                    raise RuntimeError(
                        "Could not close unanswered tool calls from an earlier "
                        f"run; refusing to send incomplete history: {e}"
                    ) from e
                if repaired:
                    manager = LogManager.load(
                        conversation_id, branch=branch, lock=False
                    )
    with session.step_lock:
        if session.step_seq != my_step_seq or session.interrupted:
            return
        session.track_skill_turn(manager.logdir, branch, manager.log.messages)

    # Fail cleanly if the configured workspace is missing (e.g. an external
    # symlinked workspace that was moved/deleted). step() runs in a daemon
    # thread, so an uncaught error here would silently leave the session stuck
    # in "generating"; emit a visible error event and stop instead of letting
    # later workspace-relative operations crash the thread.
    try:
        require_workspace_exists(workspace)
    except (FileNotFoundError, NotADirectoryError) as e:
        ws_error_event: ErrorEvent = {"type": "error", "error": str(e)}
        _persist_generation_error(manager, session, str(e))
        SessionManager.add_event(conversation_id, ws_error_event)
        session.last_error = str(e)
        with SessionManager.conversation_lock(conversation_id), session.step_lock:
            if session.step_seq == my_step_seq:
                _keep_steer_prompts(conversation_id, session, branch)
                session.finish_skill_turn("failed")
                session.generating = False
                session.generating_since = None
                # Emit while still holding step_lock — see step() finally
                # for why the release and the event must be atomic.
                SessionManager.add_event(conversation_id, {"type": "step_complete"})
        return

    # Set the model as default before triggering hooks
    # This ensures hooks like token_awareness can access the model
    from ..llm.models import get_model, set_default_model
    from ..model_attestation import record_runtime_selection

    # Resolve model metadata once per step: get_model() may hit a dynamic
    # model catalog (OpenRouter/gptme) whose failures aren't cached, so a
    # second lookup after generation could stall step completion.
    model_meta = get_model(model)
    set_default_model(model_meta)
    record_runtime_selection(model, "api_request")
    if "/" not in model:
        # `gptme -m claude-sonnet-5-5` or `-m openai-subscription` is saved in the
        # chat as typed, but everything below needs to know the provider.
        model = model_meta.full

    # Trigger SESSION_START hook for new conversations
    assistant_messages = [m for m in manager.log.messages if m.role == "assistant"]
    if len(assistant_messages) == 0:
        logger.debug("New conversation detected, triggering SESSION_START hook")
        if session_start_msgs := trigger_hook(
            HookType.SESSION_START,
            logdir=logdir,
            workspace=workspace,
            initial_msgs=manager.log.messages,
        ):
            for msg in session_start_msgs:
                _append_and_notify(manager, session, msg)
            # Write messages to disk to ensure they're persisted
            manager.write()
            logger.debug("Wrote SESSION_START hook messages to disk")

    # Set the workspace directory for the shell via thread-safe ContextVar.
    # This ensures each session's shell starts in the correct directory even
    # when multiple sessions are being served concurrently. File tools, Python,
    # and other workspace-aware code resolve through current_workspace() /
    # get_workspace_cwd() instead of a process-wide os.chdir (gptme/gptme#4951).
    start_cwd(conversation_id, branch, workspace)

    # Trigger TURN_PRE once per submitted user prompt before the step starts.
    # Guard against tool-continuation calls: step() is re-entered after every
    # tool execution, so TURN_PRE must only fire when this is a fresh user turn
    # (the last user message is newer than the last assistant message).
    log_msgs = manager.log.messages
    last_user_idx = max(
        (i for i, m in enumerate(log_msgs) if m.role == "user"), default=-1
    )
    last_asst_idx = max(
        (i for i, m in enumerate(log_msgs) if m.role == "assistant"), default=-1
    )
    if last_user_idx > last_asst_idx:
        if turn_pre_msgs := trigger_hook(
            HookType.TURN_PRE,
            manager=manager,
        ):
            for msg in turn_pre_msgs:
                _append_and_notify(manager, session, msg)
            manager.write()
            logger.debug("Wrote turn.pre hook messages to disk")

    # Trigger STEP_PRE hook BEFORE preparing messages
    # This ensures hook messages are included in the LLM input
    # The previous reply of this turn may need correcting before the next one.
    # Appended before STEP_PRE, so `complete` sees it and lets the turn go on.
    # Only after tools: a wake-up must not reopen an answer that ended its turn.
    if has_pending_tooluse(manager.log) and (
        correction := correction_after_step(manager.log.messages, workspace)
    ):
        with SessionManager.conversation_lock(conversation_id), session.step_lock:
            if session.step_seq == my_step_seq and not session.interrupted:
                _append_and_notify(manager, session, correction)
                manager.write()

    try:
        if pre_msgs := trigger_hook(
            HookType.STEP_PRE,
            manager=manager,
            notification_branch=manager.current_branch,
        ):
            for msg in pre_msgs:
                _append_and_notify(manager, session, msg)
            # Write messages to disk to ensure they're persisted
            manager.write()
            logger.debug("Wrote step.pre hook messages to disk")
    except Exception as e:
        # This trigger sits OUTSIDE the try/finally below, so a session-
        # completion signal from a hook (e.g. the policy-block budget) would
        # otherwise escape step() with the generating reservation still held
        # and no step_complete emitted — leaving the session stuck as
        # "generating". Release it with the same compare-and-clear contract
        # as the finally block before propagating.
        from ..tools.complete import SessionCompleteException  # fmt: skip

        if isinstance(e, SessionCompleteException):
            # Server TURN_POST fires after generation and before tools. The
            # policy blocks that exhausted the budget were appended during that
            # previous step's tool execution, so those file changes have not
            # been observed by post-turn hooks. Run TURN_POST now (CLI already
            # does this) before releasing the reservation.
            released = False
            # Same lock order as interrupt and replacement-step admission.
            # Reload only after ownership is checked: STEP_PRE may have yielded
            # while another request appended messages to the transcript.
            with SessionManager.conversation_lock(conversation_id):
                with session.step_lock:
                    owns_step = session.step_seq == my_step_seq
                if owns_step:
                    try:
                        _run_turn_post_on_stop(manager.current_branch, session)
                    finally:
                        _keep_steer_prompts(conversation_id, session, branch)
                        with session.step_lock:
                            session.finish_skill_turn("abandoned")
                            # A checkpoint injected before the budget stopped
                            # this step must not reserve a generation later: the
                            # next request is a fresh human prompt (its user
                            # message resets the block count), so a surviving
                            # continuation flag would answer the abandoned chain
                            # with an unsolicited extra response.
                            session.checkpoint_needs_continuation = False
                            session.generating = False
                            session.generating_since = None
                            # Keep reservation release and its event atomic.
                            SessionManager.add_event(
                                conversation_id, {"type": "step_complete"}
                            )
                            released = True
            if released:
                if not _drain_pending_tool_continuations(conversation_id):
                    SessionManager.retry_deferred_watch_wakes(conversation_id)
        raise

    # A new server session has no in-memory continuation flag. Recover it
    # from the live request before the checkpoint response removes that request
    # from the active view. Failed/superseded requests are excluded by the helper.
    from ..tools.autocompact.hook import _pending_checkpoint_turn

    pending_checkpoint = _pending_checkpoint_turn(
        manager.log.messages, manager.current_view or ""
    )
    if pending_checkpoint is not None and pending_checkpoint[1] is None:
        with session.step_lock:
            if session.step_seq != my_step_seq or session.interrupted:
                return
            session.checkpoint_needs_continuation = bool(
                (manager.log.messages[pending_checkpoint[0]].metadata or {}).get(
                    "compaction_checkpoint_needs_continuation"
                )
            )

    # Steering messages join the turn here: step() is re-entered after every
    # tool batch, so this is the next tool boundary. A pending compaction
    # checkpoint must be answered first.
    if pending_checkpoint is None or pending_checkpoint[1] is not None:
        with SessionManager.conversation_lock(conversation_id), session.step_lock:
            if session.step_seq == my_step_seq and not session.interrupted:
                _append_steer_prompts(manager, session)

    # Preparation can reject an oversized request before generation begins.
    # Publish that expected failure and release only this worker's epoch, even
    # if persisting the error fails.
    preparation_error = None
    try:
        msgs = prepare_messages(manager.log.messages, logdir=manager.logdir)
    except ContextLimitError as exc:
        msgs = []
        preparation_error = str(exc)
    if not msgs:
        error_message = preparation_error or "No messages to process"
        with SessionManager.conversation_lock(conversation_id), session.step_lock:
            if session.step_seq != my_step_seq or session.interrupted:
                return
            session.last_error = error_message
            try:
                _persist_generation_error(manager, session, error_message)
            except Exception:
                logger.exception("Failed to persist preparation error")
            finally:
                error_event: ErrorEvent = {"type": "error", "error": error_message}
                SessionManager.add_event(conversation_id, error_event)
                _keep_steer_prompts(conversation_id, session, branch)
                session.finish_skill_turn("failed")
                session.checkpoint_needs_continuation = False
                session.generating = False
                session.generating_since = None
                # Emit while still holding step_lock — see step() finally
                # for why the release and the event must be atomic.
                SessionManager.add_event(conversation_id, {"type": "step_complete"})
        return

    # Notify clients about generation status
    SessionManager.add_event(conversation_id, {"type": "generation_started"})

    tool_format = (
        chat_config.tool_format or model_meta.default_tool_format or "markdown"
    )
    tools = None
    if tool_format == "tool":
        tools = get_native_tools()

    skill_outcome: SkillPhase | None = None
    skill_error_type = None
    # Set when the reply has no tools, so there is no later tool boundary.
    turn_over = False
    try:
        output = ""
        tooluses: list[ToolUse] = []

        def retry_allowed() -> bool:
            return (
                session.generating
                and not session.interrupted
                and session.step_seq == my_step_seq
            )

        @contextmanager
        def overflow_guard(restoring: bool) -> Iterator[None]:
            # Serialize view activation with interrupt/replacement admission.
            # Interrupt and replacement both bump step_seq under step_lock, so
            # ownership of the view reduces to the epoch check; only retry
            # admission additionally needs a live, uninterrupted generation.
            with session.step_lock:
                if session.step_seq != my_step_seq or (
                    not restoring and not retry_allowed()
                ):
                    raise InterruptedError("Step no longer owns generation")
                yield

        def generate(messages: list[Message]) -> Message:
            nonlocal output, tooluses
            if not retry_allowed():
                raise InterruptedError("Step no longer owns generation")
            input_count = len(manager.log.messages)
            input_digest = input_log_digest(manager.log.messages)
            output = ""
            tooluses = []
            invented = False
            # Handle streaming vs non-streaming differently
            metadata = None

            # Batch settings for SSE events: accumulate chars and flush at a
            # batch boundary (~20 chars) or on newline, to dramatically reduce
            # SSE event volume (10K events → ~500 for a typical response).
            _SSE_BATCH_SIZE = 20
            sse_token_batch: list[str] = []
            streamed = StreamedReply(branch, model_meta.full, tool_format)

            def _flush_sse_batch() -> None:
                if not sse_token_batch:
                    return
                text = "".join(sse_token_batch)
                sse_token_batch.clear()
                # Under the lock, so that nothing follows a stop: the interrupt
                # saves what clients had received until then.
                with session.step_lock:
                    if not retry_allowed():
                        return
                    streamed.add(text)
                    SessionManager.add_event(
                        conversation_id, {"type": "generation_progress", "token": text}
                    )

            # Mirror `llm.reply()`: GENERATION_PRE hooks see the prepared
            # messages and may contribute context for this request only (the
            # persisted log is untouched). This runs before the provider try
            # block so a hook failure, including the session-stop signal from
            # complete/clarify/yield, is not tagged as an LLM reply error.
            generation_msgs = [
                *messages,
                *trigger_hook(
                    HookType.GENERATION_PRE,
                    messages,
                    workspace=workspace,
                    manager=None,
                    model=model,
                    server=True,
                ),
            ]
            # Hooks may block for confirmation or verification. Do not start a
            # paid request if interrupt/replacement revoked us while they ran.
            if not retry_allowed():
                raise InterruptedError("Step no longer owns generation")

            # Capture only worker-local, already-initialized tools. In particular,
            # never rediscover MCP servers from an HTTP introspection request.
            try:
                palette = capture_tool_palette(
                    model, tool_format, palette_revision, tools
                )
            except Exception as exc:
                # The last generation can proceed without an observation.
                logger.warning(
                    "Could not capture tool palette (%s)", type(exc).__name__
                )
                palette = {
                    "state": "unavailable",
                    "reason": "Could not observe tools for the last generation.",
                    "tools": [],
                    "observed_at": datetime.now(timezone.utc).isoformat(),
                    "model": None,
                    "tool_format": None,
                }
            with SessionManager.conversation_lock(conversation_id):
                with session.step_lock:
                    if not retry_allowed():
                        raise InterruptedError("Step no longer owns generation")
                    session.tool_palette = palette
                    session.streamed_reply = streamed
                # Supersede sibling observations on success and failure alike,
                # so no older palette reappears if this session is evicted.
                for sibling in SessionManager.get_sessions_for_conversation(
                    conversation_id
                ):
                    if sibling is not session:
                        with sibling.step_lock:
                            sibling.tool_palette = None

            stream_wrapper = None

            def request() -> None:
                nonlocal output, tooluses, invented, metadata, stream_wrapper
                # A replay starts over: the failed attempt's text is not kept.
                output, tooluses, invented = "", [], False
                sse_token_batch.clear()
                try:
                    if effective_stream:
                        stream_wrapper = _stream(
                            generation_msgs,
                            model,
                            tools,
                            max_tokens=effective_max_tokens,
                            temperature=effective_temperature,
                            top_p=effective_top_p,
                        )
                        chunks: Iterable[str] = stream_wrapper
                    else:
                        try:
                            response, metadata = _chat_complete(
                                generation_msgs,
                                model,
                                tools,
                                max_tokens=effective_max_tokens,
                                temperature=effective_temperature,
                                top_p=effective_top_p,
                            )
                        except EmptyResponseError as exc:
                            # Handled below, like a stream without output.
                            response, metadata = "", exc.metadata
                        chunks = [response]  # Wrap in list to iterate
                        stream_wrapper = None

                    for token in (char for chunk in chunks for char in chunk):
                        # check if interrupted
                        if (
                            not session.generating
                            or session.interrupted
                            or session.step_seq != my_step_seq
                        ):
                            output += INTERRUPTED_SUFFIX
                            break

                        output += token
                        sse_token_batch.append(token)

                        # The model may start writing a tool result itself: stop
                        # there (gptme/gptme#6520).
                        if token == "\n" and (
                            cut := cut_while_streaming(
                                output, generation_msgs, tool_format
                            )
                        ):
                            output, invented = cut, True
                            tooluses = list(
                                ToolUse.iter_from_content(
                                    output, tool_format_override=tool_format
                                )
                            )
                            sse_token_batch.clear()
                            break

                        # Flush batch: on newline (tool detection needs it) or at batch cap
                        if token == "\n" or len(sse_token_batch) >= _SSE_BATCH_SIZE:
                            _flush_sse_batch()

                        # Check for complete tool uses on \n.
                        # For native "tool" format, multiple calls arrive as separate
                        # lines in the same turn — skip the early break and let the
                        # stream finish so iter_from_content sees all of them.
                        if "\n" in token and tool_format != "tool":
                            if tooluses := list(
                                ToolUse.iter_from_content(
                                    output, tool_format_override=tool_format
                                )
                            ):
                                _flush_sse_batch()  # flush remaining before break
                                break
                    else:
                        tooluses = list(
                            ToolUse.iter_from_content(
                                output, tool_format_override=tool_format
                            )
                        )

                except Exception as error:
                    # The end that no client got yet: a stop before the retry saves it,
                    # unless that would replace text from an earlier attempt.
                    if sse_token_batch and not streamed.superseded:
                        with session.step_lock:
                            streamed.add("".join(sse_token_batch))
                    mark_llm_reply_origin(error, output_emitted=bool(output))
                    tag_provider(error, model_meta.full)
                    raise

            # A connection that drops halfway through is asked again, as in reply().
            recover_generation(request)

            # Flush any remaining buffered tokens before completion
            _flush_sse_batch()

            normalized = normalize_dsml_tool_calls(output, tool_format, model=model)
            if normalized != output:
                added = new_dsml_call_lines(output, normalized)
                output = normalized
                if added:
                    sse_token_batch.append(f"\n{added}\n")
                    _flush_sse_batch()
                tooluses = list(
                    ToolUse.iter_from_content(output, tool_format_override=tool_format)
                )

            if not invented and (
                cut := cut_invented_result(output, generation_msgs, tool_format)
            ):
                output, invented = cut, True
                tooluses = list(
                    ToolUse.iter_from_content(output, tool_format_override=tool_format)
                )

            # Capture metadata from stream after iteration completes
            if (
                stream_wrapper is not None
                and hasattr(stream_wrapper, "metadata")
                and stream_wrapper.metadata
            ):
                metadata = stream_wrapper.metadata

            if not output.strip():
                # Same contract as `_reply_stream`: a provider reply that ends
                # normally with nothing usable must take the provider-error
                # path, not be persisted as an empty assistant turn.
                # Interrupted output carries " [INTERRUPTED]" and is non-empty.
                err = EmptyStreamError(model, metadata, received_output=bool(output))
                mark_llm_reply_origin(err, output_emitted=bool(output))
                raise err

            # Persist the assistant message. Anchor the *resolved* model (e.g.
            # ``gptme/anthropic/claude-sonnet-4-6``), matching the identity
            # compaction compares against; the raw request name can differ.
            replay_metadata: MessageMetadata = {
                **(metadata or {}),
                "tool_format": tool_format,
            }
            if invented and cut_marker(output) == REMOVED_MARKER:
                replay_metadata["invented_result_removed"] = True
            msg = Message("assistant", output, metadata=replay_metadata)
            anchor_context_usage(msg, input_count, input_digest, model_meta.full)

            return msg

        def notify_retry(notice: RetryNotice) -> None:
            # Without this the client only sees a spinner while attempts fail.
            with session.step_lock:
                if not retry_allowed():
                    return
                # Clients blank the half reply now. A stop sends them its saved copy.
                if session.streamed_reply is not None:
                    session.streamed_reply.superseded = bool(
                        session.streamed_reply.chunks
                    )
                SessionManager.add_event(
                    conversation_id,
                    {
                        "type": "generation_retry",
                        "attempt": notice.attempt,
                        "max_attempts": notice.max_attempts,
                        "delay": notice.delay,
                        "reason": describe_failed_attempt(notice.error)
                        or (notice.partial_output and "The reply broke off")
                        or type(notice.error).__name__,
                    },
                )

        def stop_retrying() -> None:
            if not retry_allowed():
                raise InterruptedError("Step no longer owns generation")

        # The gate ends a retry backoff on Stop, before another paid request.
        ended_empty = False
        try:
            with (
                recovery_notifications(notify_retry, adapter_retries=True),
                generation_gate(stop_retrying),
                recovery_scope(),
                # An empty reply is reported at once: asking again rarely helps.
                empty_reply_ends_turn(),
            ):
                msg = recover_reply(
                    manager,
                    msgs,
                    model_meta.full,
                    generate,
                    lambda messages: prepare_messages(messages, logdir=manager.logdir),
                    retry_guard=overflow_guard,
                )
        except EmptyStreamError as exc:
            from ..chat import _empty_reply_ends_turn  # fmt: skip
            from ..tools.complete import empty_reply_marker  # fmt: skip

            if not (
                exc.empty_message
                and exc.normal_finish
                and _empty_reply_ends_turn(manager.log.messages, arrived=True)
            ):
                raise
            # The model's last message arrived and is empty: it has nothing to add
            # to what the tools did. The turn ends like after a text reply, but
            # only a hidden marker is kept, no empty reply (#4222).
            msg = empty_reply_marker(headless=False)
            ended_empty = True

        # A successful retry can race an interrupt or replacement step: the last
        # overflow_guard check finished before this point, so re-verify ownership
        # and commit the reply under the same lock hold; releasing in between
        # would let a replacement bump the epoch before the append lands. The
        # smaller view stays active on revocation on purpose: it is the one
        # proven to fit the provider, and the epoch owner (not this step) may
        # already have switched views, so restoring here could clobber it.
        #
        # Hold conversation_lock as well: this manager was loaded before a
        # long generation, so the append must serialize with resume/A2A writers
        # that may have appended meanwhile. The lock order matches the rest of
        # this module (conversation_lock outer, step_lock inner).
        with SessionManager.conversation_lock(conversation_id), session.step_lock:
            if session.step_seq != my_step_seq or session.interrupted:
                raise InterruptedError("Epoch replaced before reply commit")
            session.streamed_reply = None
            # Interrupt must find saved calls even before post-generation hooks
            # finish and pending_tools is populated below.
            if tooluses:
                session._unregistered_tool_branch = branch
            if any(tool.call_id for tool in tooluses):
                session._tool_reply_timestamps[branch] = msg.timestamp
            else:
                session._tool_reply_timestamps.pop(branch, None)
            _append_and_notify(manager, session, msg)

        # Trigger GENERATION_POST hooks (as the CLI loop does after `reply()`).
        # Like the CLI, yielded messages are only logged: the reply is already
        # committed, and hooks that need to act do so via side effects.
        if not ended_empty and (
            generation_post_msgs := trigger_hook(
                HookType.GENERATION_POST,
                message=msg,
                workspace=workspace,
            )
        ):
            for generation_post_msg in generation_post_msgs:
                logger.debug(f"Generation post hook yielded: {generation_post_msg!r}")

        stopped = not tooluses and _reply_step_stopped(
            conversation_id, session, my_step_seq, branch, manager
        )

        # Trigger TURN_POST hook (turn.post - after message processing completes).
        # trigger_hook is a generator: advance it outside conversation_lock so a
        # slow hook (e.g. pre-commit) does not block interrupt/A2A requests, and
        # lock only each append. Consuming it incrementally lets later hooks see
        # earlier hooks' output. An interrupt can replace this step while a hook
        # runs, so ownership is re-checked under the same hold as each write.
        checkpoint_requested = False
        # A tool-free reply that reports what no tool did gets one more step.
        # Judged before TURN_POST, whose hooks may add messages of their own.
        correction = None
        if not tooluses:
            correction = correction_after_step(manager.log.messages, workspace)
        for hook_msg in trigger_hook(HookType.TURN_POST, manager=manager):
            # Appends must serialize with resume/A2A writers like the reply above.
            with SessionManager.conversation_lock(conversation_id), session.step_lock:
                if session.step_seq != my_step_seq or session.interrupted:
                    return
                # Its tools have yet to run, so a reply with calls is not the last.
                if tooluses:
                    hook_msg = mid_turn_hook_msg(hook_msg)
                _append_and_notify(manager, session, hook_msg)
                if hook_msg.role == "user" and "compaction_checkpoint_view" in (
                    hook_msg.metadata or {}
                ):
                    checkpoint_requested = True
                    # Remember whether the interrupted task still owed a
                    # response. The request message is excluded from the
                    # compacted view, so the step that completes the
                    # checkpoint turn reads this flag to resume the task.
                    session.checkpoint_needs_continuation = bool(
                        (hook_msg.metadata or {}).get(
                            "compaction_checkpoint_needs_continuation"
                        )
                    )

        # Streamed tokens/message_added are provisional. Completion acknowledges
        # the transcript, including hook output, only after its barrier succeeds.
        # Hold conversation_lock so the durability barrier cannot interleave
        # with a resume/A2A append that arrived during generation.
        with SessionManager.conversation_lock(conversation_id), session.step_lock:
            if session.step_seq != my_step_seq or session.interrupted:
                return
            manager.write(sync=True)
            logger.debug("Generation complete")
            if not ended_empty:  # no reply to show: step_complete says it's over
                SessionManager.add_event(
                    conversation_id,
                    {
                        "type": "generation_complete",
                        "message": msg2dict(msg, manager.workspace, manager.logdir),
                    },
                )

            if stopped:
                session.checkpoint_needs_continuation = False
                skill_outcome = "completed"

        _try_auto_name_and_notify(
            chat_config, manager.log.messages, model, conversation_id
        )

        if stopped:
            return

        if len(tooluses) > 1:
            logger.debug(f"Processing {len(tooluses)} tool uses from single message")

        # Handle tool use — register all tools first, then start execution.
        # With break_on_tooluse=False, a single assistant message may contain
        # multiple tool uses that must execute serially.
        first_auto_id: str | None = None
        # Before the locks: the check for a tmux call asks tmux for the pane's directory.
        warnings = [guardrail_warning(tooluse) for tooluse in tooluses]
        # Only for the first call: one before it could still change the file.
        # refresh_guardrail_warnings fills it in for the others when their turn comes.
        save_diff = (
            pending_save_diff(tooluses[0], workspace, current_workspace())
            if tooluses
            else None
        )
        # An interrupt can land after the reply commits. It revokes this epoch
        # and clears pending_tools, so check and register under one lock hold:
        # approvals registered afterwards would block every later /step and
        # rerun. The approval-policy endpoint writes under conversation_lock, so
        # reading the policy and registering under it means a revocation either
        # precedes this read or sees these tools.
        with SessionManager.conversation_lock(conversation_id), session.step_lock:
            if session.step_seq != my_step_seq or session.interrupted:
                return
            policy_auto = bool(tooluses) and session_policy_allows(conversation_id)
            # Risk approval covers only a leading run of the batch: a later safe
            # call must not run ahead of one still waiting for the user.
            batch_auto = True
            for tooluse, warning in zip(tooluses, warnings, strict=True):
                # Create a tool execution record
                tool_id = str(uuid.uuid4())

                turn_auto = session.auto_confirm_count > 0 or auto_confirm
                risk = (
                    # ``start_cwd`` bound this step to the last completed
                    # directory, so an earlier reply's ``cd`` still applies.
                    assess_tool_risk(tooluse, workspace, cwd=current_workspace())
                    if batch_auto and not (turn_auto or policy_auto)
                    else None
                )
                batch_auto = batch_auto and (turn_auto or policy_auto or bool(risk))
                tool_exec = ToolExecution(
                    tool_id=tool_id,
                    tooluse=tooluse,
                    workspace=workspace,
                    auto_confirm=turn_auto or policy_auto or risk is not None,
                    approval_source=(
                        SOURCE_TURN
                        if turn_auto
                        else SOURCE_SESSION_POLICY
                        if policy_auto
                        else SOURCE_RISK_CLASS
                        if risk
                        else None
                    ),
                    risk_class=risk.risk_class if risk else None,
                    approval_reason=risk.reason if risk else None,
                    guardrail_warning=warning,
                    save_diff=save_diff if tooluse is tooluses[0] else None,
                    branch=branch,
                    assistant_msg_timestamp=msg.timestamp,
                    max_tokens=max_tokens,
                    temperature=temperature,
                    top_p=top_p,
                    stream=stream,
                    step_seq=my_step_seq,
                )
                session.pending_tools[tool_id] = tool_exec

                # Notify about pending tool
                SessionManager.add_event(
                    conversation_id,
                    {
                        "type": "tool_pending",
                        **tool_exec.to_pending_dict(),
                    },
                )

                # Track the first auto-confirm tool; only a turn grant is
                # consumed, the saved session policy is not a budget.
                if tool_exec.auto_confirm:
                    if (
                        tool_exec.approval_source == SOURCE_TURN
                        and session.auto_confirm_count > 0
                    ):
                        session.auto_confirm_count -= 1
                    if first_auto_id is None:
                        first_auto_id = tool_id

            session._unregistered_tool_branch = None
            if tooluses:
                save_pending_approvals(conversation_id)

        if checkpoint_requested or session.pending_tools:
            correction = None
        if correction:
            with SessionManager.conversation_lock(conversation_id), session.step_lock:
                if session.step_seq == my_step_seq and not session.interrupted:
                    _append_and_notify(manager, session, correction)
                    manager.write()
                else:
                    correction = None

        # A tool-free response ends the invocation only after prior tools have
        # drained. TURN_POST and generation_complete happen before this boundary.
        if (
            not tooluses
            and correction is None
            and not session.pending_tools
            and not any(
                session._executing_tool_epochs.get(tool_id, session.step_seq)
                == session.step_seq
                for tool_id in list(session._executing_tools)
            )
        ):
            skill_outcome = (
                "completed" if ended_empty or output.strip() else "abandoned"
            )
            turn_over = True

        # Start execution for only the first auto-confirm tool.
        # execute_tool_thread will chain remaining auto-confirm tools serially.
        if first_auto_id is not None:
            with SessionManager.conversation_lock(conversation_id):
                first = session.pending_tools.get(first_auto_id)
                if first is None or not first.auto_confirm:
                    # Revoked after registration: it now waits for a human.
                    first_auto_id = None
                else:
                    # Keep the approval check and synchronous preclaim atomic
                    # with revocation. The conversation lock is reentrant.
                    start_tool_execution(
                        conversation_id,
                        session,
                        first_auto_id,
                        None,  # no edit for auto-confirm
                        model,
                        chat_config,
                        branch=branch,
                        max_tokens=max_tokens,
                        temperature=temperature,
                        top_p=top_p,
                        stream=stream,
                        model_is_default=True,
                    )
        if first_auto_id is None and not session.pending_tools:
            # A checkpoint request is a real follow-up turn, not a status
            # message. Transfer this step's reservation to a continuation so
            # the normal server model/tool loop handles it immediately. The
            # same transfer resumes the interrupted task when this step just
            # completed the checkpoint turn and the original task still owed
            # a model response.
            continuation_seq: int | None = None
            with session.step_lock:
                if (
                    session.step_seq == my_step_seq
                    and not session.interrupted
                    and (
                        checkpoint_requested
                        or session.checkpoint_needs_continuation
                        or correction is not None
                    )
                ):
                    if not checkpoint_requested:
                        session.checkpoint_needs_continuation = False
                    session.step_seq += 1
                    continuation_seq = session.step_seq
                    session.generating = True
                    session.generating_since = datetime.now(tz=timezone.utc)
            if continuation_seq is not None:
                try:
                    _start_step_thread(
                        conversation_id,
                        session,
                        model,
                        chat_config.workspace,
                        branch=branch,
                        auto_confirm=auto_confirm,
                        stream=stream,
                        reserved=True,
                        step_seq=continuation_seq,
                        max_tokens=max_tokens,
                        temperature=temperature,
                        top_p=top_p,
                    )
                except Exception:
                    with session.step_lock:
                        if session.step_seq == continuation_seq:
                            # Dispatch never started, so hand ownership back to
                            # this step. Its normal exception/finally path will
                            # persist the error and emit step_complete.
                            session.step_seq = my_step_seq
                            session.generating = True
                    raise

    except Exception as e:
        # A revoked step must not publish its failure into a replacement epoch.
        if session.interrupted or session.step_seq != my_step_seq:
            return
        from ..tools.complete import SessionCompleteException  # fmt: skip

        if isinstance(e, SessionCompleteException):
            # A GENERATION_PRE hook (complete/clarify/yield) ended the session
            # before the next generation. That is a clean stop, not a failure:
            # no error is persisted, and the `finally` below releases the
            # reservation and emits step_complete. TURN_POST has not observed
            # the preceding tool batch, so run it now like the STEP_PRE path.
            logger.info(f"Session stopped before generation: {e}")
            skill_outcome = "completed"
            with SessionManager.conversation_lock(conversation_id):
                with session.step_lock:
                    owns_step = (
                        session.step_seq == my_step_seq and not session.interrupted
                    )
                    if owns_step:
                        session.checkpoint_needs_continuation = False
                if owns_step:
                    _run_turn_post_on_stop(manager.current_branch, session)
        else:
            skill_outcome = "failed"
            skill_error_type = type(e).__name__
            logger.exception(f"Error during step execution: {e}")
            error_message = describe_provider_failure(e) or "Generation failed"
            if advice := overflow_advice(e):
                # First, since the web UI shows only the first line at the prompt.
                error_message = f"{advice}\n\n{error_message}"
            session.last_error = error_message
            failure_event: ErrorEvent = {"type": "error", "error": error_message}
            try:
                # Same stale manager as the reply commit: serialize with
                # resume/A2A writers.
                with SessionManager.conversation_lock(conversation_id):
                    try:
                        if broken_off := save_broken_off_reply(
                            manager, session, my_step_seq, output, e
                        ):
                            failure_event["message"] = broken_off
                    except Exception:
                        # The error row below matters more than the text.
                        logger.exception("Failed to keep the broken-off reply")
                    _persist_generation_error(manager, session, error_message)
            except Exception:
                logger.exception("Failed to persist generation error message")
            if is_out_of_credits(e):
                failure_event["code"] = _OPERATOR_QUOTA_CODE
            SessionManager.add_event(conversation_id, failure_event)
    finally:
        # Only release generating if this step still owns the reservation.
        # A fast tool may finish, increment step_seq, set generating=True for
        # the continuation, and return BEFORE we reach here. If we clear
        # unconditionally we erase the continuation's reservation (Race 5).
        # The tool worker increments step_seq inside step_lock before handing
        # off, so the compare-and-clear below is atomic with respect to that
        # handoff.
        released = False
        steer_seq: int | None = None
        with SessionManager.conversation_lock(conversation_id), session.step_lock:
            if session.step_seq == my_step_seq:
                session.streamed_reply = None
                # A hook stop or post-generation failure can bypass tool
                # registration. Answer its saved calls before releasing the
                # reservation, and never clear a replacement step's marker.
                if session._unregistered_tool_branch is not None:
                    try:
                        _close_revoked_calls(
                            conversation_id, session, session._unregistered_tool_branch
                        )
                    except Exception:
                        logger.exception("Failed to close unregistered tool calls")
                    else:
                        session._unregistered_tool_branch = None
                if skill_outcome == "failed" or session.interrupted:
                    # A failed/revoked checkpoint chain must not resume after
                    # an unrelated user turn. Only its epoch owner can clear
                    # this state; a stale worker must leave a replacement alone.
                    session.checkpoint_needs_continuation = False
                if session.interrupted or not session.generating:
                    session.finish_skill_turn("abandoned")
                elif skill_outcome is not None:
                    session.finish_skill_turn(
                        skill_outcome, error_type=skill_error_type
                    )
                # A steering message can arrive after the last tool boundary.
                # Holding the conversation lock makes this atomic with /steer.
                if (
                    skill_outcome is not None
                    and not session.interrupted
                    and not session.pending_tools
                    # A tool from an older epoch was revoked by an interrupt and
                    # never continues the turn, so it can't deliver the steer.
                    and not any(
                        session._executing_tool_epochs.get(tool_id, session.step_seq)
                        == session.step_seq
                        for tool_id in list(session._executing_tools)
                    )
                ):
                    # Append now: the message_added event tells clients the turn
                    # goes on. A failed or ended turn keeps it unanswered.
                    if (
                        _keep_steer_prompts(conversation_id, session, branch)
                        and turn_over
                        and skill_outcome != "failed"
                    ):
                        session.step_seq += 1
                        session.generating_since = datetime.now(tz=timezone.utc)
                        steer_seq = session.step_seq
                if steer_seq is None:
                    session.generating = False
                    session.generating_since = None
                    # Emit step_complete while still holding step_lock so a
                    # concurrent /step or continuation can't acquire a new
                    # reservation (and start generating) in the gap between the
                    # release and the event — which would make this stale
                    # step_complete announce completion for the wrong epoch.
                    SessionManager.add_event(conversation_id, {"type": "step_complete"})
                    released = True
            else:
                logger.debug(
                    "step() finally: skipping generating=False — "
                    "reservation transferred to continuation (seq %d→%d)",
                    my_step_seq,
                    session.step_seq,
                )
        if steer_seq is not None:
            started = False
            try:
                started = _start_step_thread(
                    conversation_id,
                    session,
                    model,
                    chat_config.workspace,
                    branch=branch,
                    auto_confirm=auto_confirm,
                    stream=stream,
                    reserved=True,
                    step_seq=steer_seq,
                    max_tokens=max_tokens,
                    temperature=temperature,
                    top_p=top_p,
                )
            finally:
                if not started:
                    with session.step_lock:
                        if session.step_seq == steer_seq:
                            session.generating = False
                            session.generating_since = None
                            SessionManager.add_event(
                                conversation_id, {"type": "step_complete"}
                            )
        if released:
            if not _drain_pending_tool_continuations(conversation_id):
                SessionManager.retry_deferred_watch_wakes(conversation_id)


def _continue_after_tools(
    conversation_id: str,
    session: ConversationSession,
    seq: int,
    branch: str,
    *,
    queued: bool = False,
) -> bool:
    """An elected reply has no step() frame to handle a deliberate stop."""
    from ..tools.complete import SessionCompleteException

    try:
        _fire_post_hook(HookType.STEP_POST, conversation_id, session, seq, branch)
    except SessionCompleteException:
        try:
            _fire_post_hook(HookType.TURN_POST, conversation_id, session, seq, branch)
        except Exception:
            logger.exception("TURN_POST during tool completion failed")
        with SessionManager.conversation_lock(conversation_id):
            with session.step_lock:
                if session.step_seq != seq or session.interrupted:
                    return False
            _keep_steer_prompts(conversation_id, session, branch)
            with session.step_lock:
                if session.step_seq != seq or session.interrupted:
                    return False
                session.finish_skill_turn("completed")
                session.checkpoint_needs_continuation = False
                session.generating = False
                session.generating_since = None
                SessionManager.add_event(conversation_id, {"type": "step_complete"})
        # The queue consumer already loops over stopped branches.
        if not queued and not _drain_pending_tool_continuations(conversation_id):
            SessionManager.retry_deferred_watch_wakes(conversation_id)
        return False

    # Only the elected continuation compacts, after all sibling results
    # and STEP_POST output are visible, before the next provider call.
    try:
        conv_lock = SessionManager.conversation_lock(conversation_id)
        with conv_lock:
            manager = LogManager.load(conversation_id, branch=branch, lock=False)
            _compact_after_tool_results(
                manager,
                session,
                conversation_id,
                llm_unlocked=_released(conv_lock),
                step_seq=seq,
            )
    except Exception:
        logger.exception(
            "Failed to load conversation %s for post-tool compaction",
            conversation_id,
        )

    with session.step_lock:
        return session.step_seq == seq and not session.interrupted


def _drain_pending_tool_continuations(conversation_id: str) -> bool:
    """Keep looking if a queued branch completed in STEP_POST."""
    while (started := _dispatch_pending_tool_continuation(conversation_id)) is None:
        pass
    return started


def _dispatch_pending_tool_continuation(conversation_id: str) -> bool | None:
    """Start the next queued per-branch tool continuation if the conversation is idle."""
    selected: PendingToolContinuation | None = None
    continuation_seq: int | None = None
    with SessionManager.conversation_lock(conversation_id):
        if (
            SessionManager.conversation_generating(conversation_id)
            or SessionManager.command_is_active(conversation_id)
            or SessionManager.conversation_executing_current_tools(conversation_id)
            or SessionManager.conversation_pending_call_cleanup(conversation_id)
        ):
            return False
        while True:
            candidate = SessionManager.pop_pending_continuation(conversation_id)
            if candidate is None:
                return False
            target = candidate.session
            if SessionManager.get_session(target.id) is not target:
                continue
            with target.step_lock:
                # Same epoch rule the tool workers use to elect a reply: a
                # tool left over from an older epoch must not drop this one.
                own_pending = any(
                    tool.step_seq is None or tool.step_seq == candidate.step_seq
                    for tool in target.pending_tools.values()
                )
                if (
                    target.interrupted
                    or target.step_seq != candidate.step_seq
                    or own_pending
                ):
                    continue
                target.step_seq += 1
                continuation_seq = target.step_seq
                target.generating = True
                target.generating_branch = candidate.branch
                target.generating_since = datetime.now(tz=timezone.utc)
                selected = candidate
                break

    assert selected is not None and continuation_seq is not None
    try:
        if not _continue_after_tools(
            conversation_id,
            selected.session,
            continuation_seq,
            selected.branch,
            queued=True,
        ):
            return None
        started = _start_step_thread(
            conversation_id,
            selected.session,
            selected.model,
            selected.workspace,
            branch=selected.branch,
            reserved=True,
            step_seq=continuation_seq,
            max_tokens=selected.max_tokens,
            temperature=selected.temperature,
            top_p=selected.top_p,
            stream=selected.stream,
        )
    except Exception:
        with selected.session.step_lock:
            if selected.session.step_seq == continuation_seq:
                selected.session.generating = False
                selected.session.generating_since = None
        raise
    if not started:
        with selected.session.step_lock:
            if selected.session.step_seq == continuation_seq:
                selected.session.generating = False
                selected.session.generating_since = None
    return started


def refresh_guardrail_warnings(
    conversation_id: str, session: ConversationSession, branch: str
) -> None:
    """Work out again what the guardrail warns about for the calls that still wait,
    and what the next one changes if it is a ``save``.

    A call before them may have changed the directory their paths resolve against,
    or the file.
    That is the published directory, where the next call starts, not the one of the
    caller: a worker's own shell can be behind it (a sibling published a ``cd``
    meanwhile) or somewhere else (an interrupt revoked the worker).

    Takes the conversation lock only to read, write and publish: the check itself
    can ask tmux. So two checks can overlap, and the one with the higher number wins.
    The number is taken together with the directory, so it is never the older one.
    """
    with SessionManager.conversation_lock(conversation_id):
        published = published_cwd(conversation_id, branch)
        if published is None:
            return
        workspace, cwd = published
        check = session.next_guardrail_check()
        waiting = [
            tool
            for tool_id, tool in session.pending_tools.items()
            if tool.branch == branch
            and not tool.auto_confirm
            and tool_id not in session.handled_tools
        ]

    def check_waiting() -> list[tuple[str | None, str | None]]:
        start_workspace_context(workspace, cwd)
        return [
            (
                guardrail_warning(tool.tooluse),
                pending_save_diff(tool.tooluse, workspace, cwd)
                if tool is waiting[0]
                else None,
            )
            for tool in waiting
        ]

    # In a copy of the context: the caller keeps its own shell and directory.
    checks = contextvars.copy_context().run(check_waiting)
    with SessionManager.conversation_lock(conversation_id):
        changed = False
        for tool, (warning, save_diff) in zip(waiting, checks, strict=True):
            if check < tool.guardrail_check:
                continue
            tool.guardrail_check = check
            now = (tool.guardrail_warning, tool.save_diff)
            changed = changed or (warning, save_diff) != now
            tool.guardrail_warning = warning
            tool.save_diff = save_diff
        if changed:
            from .api_v2_sessions import _publish_tool_state

            # A session dropped during the check no longer owns the record, and
            # saving without it would delete the calls a restore still needs.
            owners = SessionManager.get_sessions_for_conversation(conversation_id)
            if any(owner is session for owner in owners):
                save_pending_approvals(conversation_id)
            # Not another tool_pending: clients ring and notify for each of those.
            _publish_tool_state(conversation_id)


def start_tool_execution(
    conversation_id: str,
    session: ConversationSession,
    tool_id: str,
    edited_tooluse: ToolUse | None,
    model: str,
    chat_config: ChatConfig,
    *,
    reserved: bool = False,
    branch: str = "main",
    max_tokens: int | None = None,
    temperature: float | None = None,
    top_p: float | None = None,
    stream: bool | None = None,
    model_is_default: bool = False,
) -> threading.Thread:
    """Execute a tool and handle its output.

    If ``reserved`` is True, the caller has already set ``session.generating``
    inside the conversation lock.  The generation reservation is transferred to
    ``_start_step_thread`` (via ``reserved=True``) when a continuation is
    started; if the thread exits without starting a continuation, it clears the
    reservation so subsequent requests are not permanently blocked.

    ``branch`` must match the branch used by the originating ``step()`` call so
    that tool execution reads from and writes to the correct branch, and so that
    the continuation step (started after all tools finish) also runs on the same
    branch.  Defaults to ``"main"`` to match the default in ``step()``.

    ``model_is_default`` says that the caller's context already has ``model`` as
    its default model, as in ``step()``, so it need not be looked up again.
    """

    # Capture the generation epoch at queue time, not thread-start time. If an
    # interrupt and a new step happen before this worker is scheduled, it must
    # still remain stale.
    my_seq = session.step_seq

    # Mark the tool as executing before spawning the worker so DELETE and other
    # mutation guards observe the conversation busy throughout the approval-to-
    # worker handoff window (before the worker loads the log and claims the
    # pending entry). Only pre-claim a tool that is still pending and not
    # already claimed by another worker.
    with SessionManager.conversation_lock(conversation_id):
        preclaimed = (
            tool_id in session.pending_tools and tool_id not in session._executing_tools
        )
        if preclaimed:
            session._executing_tools.add(tool_id)
        cwd_snapshot = start_cwd(
            conversation_id, branch, chat_config.workspace, bind=False
        )

    # This function would ideally run asynchronously to not block the request
    # For simplicity, we'll run it in a thread
    @trace_function("api_v2.execute_tool", attributes={"component": "api_v2"})
    def execute_tool_thread() -> None:
        # Set context vars for hook-based confirmation
        from ..hooks import (
            current_conversation_id,
            current_server_branch,
            current_session_id,
        )

        current_conversation_id.set(conversation_id)
        current_session_id.set(session.id)
        current_server_branch.set(branch)

        # Enforce the session's URL-host allowlist in this execution context.
        # Tools run on this thread, not the step thread, so the ContextVar
        # must be set here -- the saved allowlist in chat_config is otherwise
        # silently unenforced in server deployments.
        set_session_allow_hosts(chat_config.allow_hosts)

        # Relative file paths must resolve in this conversation's workspace, not
        # the process cwd another conversation may have changed. Only ``step``
        # sets this, and this worker runs in its own context.
        worker_cwd_snapshot = cwd_snapshot
        start_workspace_context(chat_config.workspace, worker_cwd_snapshot[2])

        preclaimed_tool_id: str | None = tool_id if preclaimed else None
        # Read by the failure handler below, which also runs when startup fails
        # before the election sets them.
        start_continuation = False
        continuation_seq: int | None = None
        try:
            # Prepare execution environment (config, tools, hooks, .env)
            # Unrestricted servers keep loading every tool here; a restricted
            # one never loads a tool outside its --tools allowlist.
            prepare_execution_environment(
                workspace=chat_config.workspace,
                tools=(
                    SessionManager.clamp_to_server_tools(chat_config.tools)
                    if SessionManager.restricts_tools()
                    else None
                ),
                chat_config=chat_config,
                server=True,
                saved_tools=chat_config._saved_tools,
            )

            # An approved tool starts from the HTTP request's context, where the
            # default is still the server's model. Hooks and compaction must use
            # the conversation's.
            if not model_is_default:
                from ..llm.models import ModelMeta, get_model, set_default_model

                try:
                    model_meta = get_model(model)
                except Exception:
                    # A failed catalog lookup must not stop an approved tool.
                    logger.warning(
                        "Could not look up model %s; assuming a 128k context",
                        model,
                        exc_info=True,
                    )
                    model_meta = ModelMeta(
                        provider="unknown", model=model, context=128_000
                    )
                set_default_model(model_meta)

            # Execute tools serially. When break_on_tooluse=False, a single
            # assistant message may contain multiple tool uses. After completing
            # each tool we chain to the next pending auto-confirm tool (if any)
            # to guarantee serial execution order.
            current_tool_id: str = tool_id
            current_edited_tooluse: ToolUse | None = edited_tooluse

            while True:
                # Reload the conversation to pick up outputs from prior tools.
                # Use the same branch as the originating step() call so we read
                # the correct message history, not always the "main" branch.
                manager = LogManager.load(conversation_id, branch=branch, lock=False)
                CostTracker.ensure_session(session_id_for_logdir(manager.logdir))

                # Atomically claim the tool with pop() and register it as
                # executing — both under conversation_lock so no sibling thread
                # can see pending_tools empty while this thread hasn't yet
                # added itself to _executing_tools.
                with SessionManager.conversation_lock(conversation_id):
                    if current_tool_id in session.pending_tools:
                        # Before the pop: if this fails, the call stays
                        # approvable instead of running unrecorded.
                        forget_pending_approval(conversation_id, current_tool_id)
                    tool_exec = session.pending_tools.pop(current_tool_id, None)
                    if tool_exec is not None:
                        session.remember_handled_tool(current_tool_id)
                        # Adopt a tool queued under an older epoch (e.g. one
                        # approved after an interrupt), but never steal one a
                        # newer generation owns: it must stay tagged with that
                        # epoch so the newer reply waits for its result.
                        if tool_exec.step_seq is None or tool_exec.step_seq <= my_seq:
                            tool_exec.step_seq = my_seq
                        session._executing_tools.add(current_tool_id)
                        session._executing_tool_epochs[current_tool_id] = (
                            tool_exec.step_seq
                        )
                        session._executing_tool_branches[current_tool_id] = branch
                        if (
                            tool_exec.tooluse.call_id
                            and tool_exec.assistant_msg_timestamp
                        ):
                            session._tool_reply_timestamps[branch] = (
                                tool_exec.assistant_msg_timestamp
                            )
                        if preclaimed_tool_id == current_tool_id:
                            preclaimed_tool_id = None
                    elif preclaimed_tool_id == current_tool_id:
                        # Another thread (e.g. /interrupt) cleared pending_tools
                        # before this worker could claim its pre-registered tool.
                        session._executing_tools.discard(current_tool_id)
                        preclaimed_tool_id = None
                if tool_exec is None:
                    logger.warning(
                        f"Tool {current_tool_id} not found in pending tools "
                        "(may have been handled by another thread)"
                    )
                    # Release only a reservation this worker still owns. A newer
                    # /step may have reused generating=True under a later epoch.
                    if reserved:
                        with session.step_lock:
                            if session.step_seq == my_seq:
                                session.generating = False
                                session.generating_since = None
                    _drain_pending_tool_continuations(conversation_id)
                    return  # another thread claimed this tool; don't trigger auto-step
                # The claim is registered above but the try/finally that releases
                # it only starts below, so anything that raises in between (most
                # plausibly add_event, which iterates sessions and trims their
                # event buffers) would strand current_tool_id in
                # _executing_tools for the lifetime of the session. Nothing else
                # ever clears that set, and the continuation gate requires it to
                # be empty — so a single failure here would silently stop every
                # later tool in this session from producing an assistant reply.
                try:
                    tool_exec.status = ToolStatus.EXECUTING

                    # use explicit tooluse if set (may be modified), else from pending
                    tooluse: ToolUse = current_edited_tooluse or tool_exec.tooluse
                    # Pending calls were parsed before this worker reloaded the
                    # log. Rebind provenance only to their persisted owner, not
                    # to an unrelated message with an identical command.
                    replay_log = (
                        manager.master_log
                        if manager.current_branch == "main"
                        else manager.log
                    )
                    call_index: int | None = None
                    for owner_msg in replay_log.messages:
                        if (
                            owner_msg.role == "assistant"
                            and owner_msg.timestamp == tool_exec.assistant_msg_timestamp
                            and owner_msg.content == tooluse._source_content
                        ):
                            call_index = next(
                                (
                                    index
                                    for index, call in enumerate(
                                        ToolUse.iter_from_content(
                                            owner_msg.content,
                                            (owner_msg.metadata or {}).get(
                                                "tool_format"
                                            ),
                                        )
                                    )
                                    if call == tool_exec.tooluse
                                ),
                                None,
                            )
                            tooluse = replace(
                                tooluse, _source_content=owner_msg.content
                            )
                            break

                    # Record start time and notify about tool execution
                    tool_exec.started_at = time.monotonic()
                    SessionManager.add_event(
                        conversation_id,
                        {"type": "tool_executing", "tool_id": current_tool_id},
                    )
                    logger.info(f"Tool {current_tool_id} executing")
                except BaseException:
                    with SessionManager.conversation_lock(conversation_id):
                        session._executing_tools.discard(current_tool_id)
                        session._executing_tool_epochs.pop(current_tool_id, None)
                        session._executing_tool_branches.pop(current_tool_id, None)
                        session._revoked_tools.discard(current_tool_id)
                        session._stopped_tools.discard(current_tool_id)
                    raise

                claimed_tool_id = current_tool_id
                approval_metadata: MessageMetadata = (
                    {
                        "approval_source": SOURCE_RISK_CLASS,
                        "risk_class": tool_exec.risk_class or "",
                        "approval_reason": tool_exec.approval_reason or "",
                    }
                    if tool_exec.approval_source == SOURCE_RISK_CLASS
                    else {}
                )
                try:
                    # Execute the tool
                    try:
                        logger.info(f"Executing tool: {tooluse.tool}")
                        stream_tool_id = current_tool_id

                        def stream_tool_output(
                            tool_output: Message,
                            tool_id: str = stream_tool_id,
                            execution: ToolExecution | None = tool_exec,
                        ) -> None:
                            assert execution is not None  # claimed before execution
                            # Only real results reach this callback; hook chatter
                            # must not determine the execution outcome.
                            tool_status = (tool_output.metadata or {}).get(
                                "tool_status"
                            )
                            if tool_status == "denied":
                                execution.status = ToolStatus.DENIED
                            elif tool_status == "failed":
                                execution.status = ToolStatus.FAILED
                            if (
                                tool_output.role == "system"
                                and not tool_output.hide
                                and not tool_output.quiet
                            ):
                                SessionManager.add_event(
                                    conversation_id,
                                    {
                                        "type": "tool_output",
                                        "tool_id": tool_id,
                                        "output": tool_output.content,
                                    },
                                )

                        execute_kwargs: dict[str, Any] = {
                            "log": manager.log,
                            "workspace": manager.workspace,
                            "on_result_message": stream_tool_output,
                        }
                        if call_index is not None:
                            execute_kwargs["call_index"] = call_index
                        # Subagents this call starts may run unasked only if the
                        # user waived approval for the whole session. A step's
                        # ``auto_confirm`` (True or N) covers its own calls, so
                        # check the active session policy even when turn approval
                        # took precedence on ``approval_source`` (#6729).
                        with confirmation_waived(
                            tool_exec.approval_source == SOURCE_SESSION_POLICY
                            or session_policy_allows(conversation_id)
                        ):
                            tool_outputs, stopped = run_stoppable(
                                conversation_id,
                                tooluse.execute(**execute_kwargs),
                                session._stopped_tools,
                                current_tool_id,
                            )
                        if stopped:
                            tool_exec.status = ToolStatus.FAILED
                        duration_ms = (time.monotonic() - tool_exec.started_at) * 1000
                        timing_stamped = False
                        for i in range(len(tool_outputs) - 1, -1, -1):
                            output = tool_outputs[i]
                            if (
                                output.call_id == tooluse.call_id
                                if tooluse.call_id is not None
                                else call_index is not None
                                and (output.metadata or {}).get("tool_call")
                                == call_index
                            ):
                                if not timing_stamped:
                                    tool_outputs[i] = stamp_tool_result_timing(
                                        output, duration_ms
                                    )
                                    timing_stamped = True
                                if (
                                    approval_metadata
                                    and (output.metadata or {}).get("tool_status")
                                    != "denied"
                                ):
                                    tool_outputs[i] = replace(
                                        tool_outputs[i],
                                        metadata={
                                            **(tool_outputs[i].metadata or {}),
                                            "tool": tooluse.tool,
                                            **approval_metadata,
                                        },
                                    )
                        if tool_exec.status not in (
                            ToolStatus.DENIED,
                            ToolStatus.FAILED,
                        ):
                            tool_exec.status = ToolStatus.COMPLETED
                        logger.info(
                            f"Tool execution complete, outputs: {len(tool_outputs)}"
                        )

                        # Store the tool outputs. call_id is already assigned in
                        # ToolUse.execute() for real results; hook messages intentionally
                        # have no call_id — don't re-stamp here or hook messages become
                        # duplicate function_call_output entries (Responses API 400).
                        #
                        # Reload under conversation_lock before appending: without this,
                        # a stale in-memory manager (loaded at the top of the loop) would
                        # rewrite the full JSONL, overwriting concurrent tool-result appends
                        # written by other confirmation threads.
                        with SessionManager.conversation_lock(conversation_id):
                            manager = LogManager.load(
                                conversation_id, branch=branch, lock=False
                            )
                            for tool_output in tool_outputs:
                                _append_and_notify(
                                    manager,
                                    session,
                                    _mark_if_revoked(
                                        session, current_tool_id, tool_output
                                    ),
                                )
                    except Exception as e:
                        logger.exception(f"Error executing tool {tooluse.tool}: {e}")
                        tool_exec.status = ToolStatus.FAILED
                        with session.step_lock:
                            if session.step_seq == my_seq:
                                session.finish_skill_turn(
                                    "failed", error_type=type(e).__name__
                                )

                        # Persisting the error can fail the same way the result
                        # did (e.g. a full disk).
                        try:
                            with SessionManager.conversation_lock(conversation_id):
                                manager = LogManager.load(
                                    conversation_id, branch=branch, lock=False
                                )
                                duration_ms = (
                                    time.monotonic() - tool_exec.started_at
                                ) * 1000
                                msg = stamp_tool_result_timing(
                                    Message(
                                        "system",
                                        f"Error: {e!s}",
                                        call_id=tooluse.call_id,
                                        metadata={
                                            "tool": tooluse.tool,
                                            "tool_status": "failed",
                                            **approval_metadata,
                                            **(
                                                {"tool_call": call_index}
                                                if call_index is not None
                                                else {}
                                            ),
                                        },
                                    ),
                                    duration_ms,
                                )
                                _append_and_notify(
                                    manager,
                                    session,
                                    _mark_if_revoked(session, current_tool_id, msg),
                                )
                        except Exception as persist_error:
                            # Keep the worker's failure path, but settle the call
                            # first: clients saw tool_executing for it.
                            SessionManager.add_event(
                                conversation_id,
                                {
                                    "type": "tool_complete",
                                    "tool_id": current_tool_id,
                                    "duration_ms": (
                                        time.monotonic() - tool_exec.started_at
                                    )
                                    * 1000,
                                    "success": False,
                                    "status": ToolStatus.FAILED.value,
                                },
                            )
                            # Report the failed turn before releasing its reservation.
                            # A stale worker must not overwrite a replacement's error
                            # or publish a turn-level error into the replacement.
                            with session.step_lock:
                                if session.step_seq == my_seq:
                                    error_message = (
                                        str(persist_error)
                                        or "Tool result persistence failed"
                                    )
                                    session.last_error = error_message
                                    SessionManager.add_event(
                                        conversation_id,
                                        {"type": "error", "error": error_message},
                                    )
                            raise

                    if tool_exec.status == ToolStatus.COMPLETED:
                        worker_cwd_snapshot = publish_cwd(
                            conversation_id,
                            branch,
                            session,
                            my_seq,
                            worker_cwd_snapshot,
                            current_tool_id,
                        )
                    elif tooluse.tool == "shell":
                        # Keep ordinary shell state when cwd recovery succeeds.
                        from ..tools.shell import _unregister_worker_shell
                        from ..util.workspace import _shell_var

                        if failed_shell := _shell_var.get():
                            try:
                                code, _, _ = failed_shell.run(
                                    "builtin cd -- "
                                    + shlex.quote(str(worker_cwd_snapshot[2])),
                                    output=False,
                                    timeout=5,
                                )
                                if code != 0:
                                    raise RuntimeError(
                                        f"Shell cwd restore exited {code}"
                                    )
                            except Exception:
                                logger.warning(
                                    "Could not restore shell cwd after tool %s",
                                    current_tool_id,
                                    exc_info=True,
                                )
                                # Prevent the next tool from using the failed
                                # shell's uncommitted directory or state.
                                start_workspace_context(
                                    chat_config.workspace, worker_cwd_snapshot[2]
                                )
                                try:
                                    failed_shell.close()
                                except Exception:
                                    logger.warning(
                                        "Could not close failed shell", exc_info=True
                                    )
                                finally:
                                    _unregister_worker_shell(failed_shell)

                    # The event and persisted result report the same execution duration.
                    if tool_exec.started_at is not None:
                        SessionManager.add_event(
                            conversation_id,
                            {
                                "type": "tool_complete",
                                "tool_id": current_tool_id,
                                "duration_ms": duration_ms,
                                "success": tool_exec.status == ToolStatus.COMPLETED,
                                "status": tool_exec.status.value,
                            },
                        )

                    # Chain to the next pending auto-confirm tool (serial
                    # execution). Only tools this worker's epoch may own: a
                    # newer generation's tool must not be pulled into an older
                    # chain, or that generation's reply would miss its result.
                    # Pre-claim it under conversation_lock before finally
                    # releases claimed_tool_id so there is no unguarded gap
                    # between chained auto-confirm tools. It stays in
                    # pending_tools until claimed, so its own epoch tag keeps
                    # blocking the reply meanwhile.
                    next_auto_id: str | None = None
                    # Re-read the saved policy before claiming the next tool:
                    # a revocation must stop queued policy approvals, and a
                    # grant made at a confirmation prompt covers the batch.
                    with SessionManager.conversation_lock(conversation_id):
                        # Under the lock the endpoint writes with, so a
                        # revocation cannot land between this read and claim.
                        policy_live = session_policy_allows(conversation_id)
                        # Never start a risk approval beside another worker's
                        # tool or ahead of one still waiting for the user.
                        risk_open = not session._executing_tools - {claimed_tool_id}
                        for tid, texec in list(session.pending_tools.items()):
                            if tid in session._executing_tools or (
                                texec.step_seq is not None and texec.step_seq > my_seq
                            ):
                                continue
                            if texec.restored:
                                risk_open = False
                                continue
                            if (
                                texec.approval_source == SOURCE_SESSION_POLICY
                                and not policy_live
                            ):
                                texec.auto_confirm = False
                                texec.approval_source = None
                                risk_open = False
                                continue
                            if (
                                not texec.auto_confirm
                                and policy_live
                                and tid not in session.handled_tools
                            ):
                                texec.auto_confirm = True
                                texec.approval_source = SOURCE_SESSION_POLICY
                            elif tid not in session.handled_tools and (
                                texec.approval_source == SOURCE_RISK_CLASS
                                or (not texec.auto_confirm and risk_open)
                            ):
                                # Assess against the shell's current directory,
                                # which earlier calls in this batch may have moved.
                                risk = (
                                    assess_tool_risk(
                                        texec.tooluse,
                                        chat_config.workspace,
                                        cwd=current_workspace(),
                                    )
                                    if risk_open
                                    else None
                                )
                                was_auto = texec.auto_confirm
                                texec.auto_confirm = risk is not None
                                texec.approval_source = (
                                    SOURCE_RISK_CLASS if risk else None
                                )
                                texec.risk_class = risk.risk_class if risk else None
                                texec.approval_reason = risk.reason if risk else None
                                if was_auto != texec.auto_confirm:
                                    # Keep clients in sync when approval is
                                    # either granted or withdrawn after a call.
                                    SessionManager.add_event(
                                        conversation_id,
                                        {
                                            "type": "tool_pending",
                                            **texec.to_pending_dict(),
                                        },
                                    )
                            if not texec.auto_confirm:
                                risk_open = False
                            if texec.auto_confirm:
                                next_auto_id = tid
                                session._executing_tools.add(next_auto_id)
                                preclaimed_tool_id = next_auto_id
                                break

                    if next_auto_id is not None:
                        current_tool_id = next_auto_id
                        current_edited_tooluse = None
                    else:
                        break
                finally:
                    # Keep the claim through completion events and result writes.
                    # Releasing it under the same lock used by the continuation
                    # election prevents a sibling from observing an incomplete
                    # bookkeeping state as quiescent.
                    with SessionManager.conversation_lock(conversation_id):
                        session._executing_tools.discard(claimed_tool_id)
                        session._executing_tool_epochs.pop(claimed_tool_id, None)
                        session._executing_tool_branches.pop(claimed_tool_id, None)
                        session._revoked_tools.discard(claimed_tool_id)
                        session._stopped_tools.discard(claimed_tool_id)
                        if (
                            session.step_seq == my_seq
                            and not session._executing_tools
                            and not session.pending_tools
                            and branch not in session._failed_cleanup_branches
                            and session._unregistered_tool_branch != branch
                        ):
                            session._tool_reply_timestamps.pop(branch, None)

            # Elect exactly one continuation while holding the same lock used to
            # add and remove execution claims. This makes quiescence observation
            # and generation reservation one atomic state transition.
            queued_continuation = False
            with SessionManager.conversation_lock(conversation_id), session.step_lock:
                # A worker only owns the current generation epoch while the
                # ``step_seq`` it captured at queue time is still current.
                # ``interrupted`` alone is not enough: an interrupt bumps
                # ``step_seq``, but a later turn (A2A ``SendMessage`` or /step)
                # clears ``interrupted``. Without the epoch check a tool queued
                # before that interrupt would then elect a continuation on top
                # of the newer turn, replaying an answer the client already saw
                # (or resurrecting a task that was reported completed).
                owns_epoch = (
                    session.step_seq == my_seq
                    and SessionManager.get_session(session.id) is session
                )
                # Only outstanding tools from *this* epoch block the reply.
                # A tool left over from an older epoch is already excluded by
                # ``owns_epoch`` when it finishes, so waiting on it here would
                # drop the current epoch's reply (e.g. a /rerun that finishes
                # while a manually approved tool from the previous turn still
                # runs).
                # An untagged tool predates epoch tracking; treat it as ours so
                # a legacy/out-of-band pending tool still blocks the reply
                # rather than being silently skipped.
                own_pending = any(
                    tool.step_seq is None or tool.step_seq == my_seq
                    for tool in session.pending_tools.values()
                )
                own_executing = any(
                    seq == my_seq for seq in session._executing_tool_epochs.values()
                )
                quiescent = not own_pending and not own_executing
                if session.interrupted or not owns_epoch:
                    logger.debug(
                        "Skipping tool continuation: interrupted=%s, seq %d→%d",
                        session.interrupted,
                        my_seq,
                        session.step_seq,
                    )
                elif quiescent:
                    if reserved or (
                        not SessionManager.conversation_generating(conversation_id)
                        and not SessionManager.command_is_active(conversation_id)
                        and not SessionManager.conversation_executing_current_tools(
                            conversation_id
                        )
                    ):
                        # Advance step_seq BEFORE setting generating=True (Race 5).
                        # The originating step() finally block snapshots
                        # my_step_seq at entry; incrementing here signals
                        # ownership transferred to the continuation so that
                        # finally skips the clear instead of erasing this
                        # reservation.
                        session.step_seq += 1
                        continuation_seq = session.step_seq
                        session.generating = True
                        session.generating_branch = branch
                        session.generating_since = datetime.now(tz=timezone.utc)
                        # Any queued continuation for this same branch is
                        # superseded by the continuation starting now.
                        SessionManager.clear_pending_continuations(
                            conversation_id, branch=branch
                        )
                        start_continuation = True
                    else:
                        # Another session/operation currently owns the
                        # conversation (e.g. a sibling tool on a different
                        # branch, an active generation, or a command). Queue
                        # this branch's follow-up so it runs once the
                        # conversation goes idle instead of being dropped.
                        SessionManager.queue_tool_continuation(
                            conversation_id,
                            PendingToolContinuation(
                                session=session,
                                model=model,
                                workspace=chat_config.workspace,
                                branch=branch,
                                step_seq=session.step_seq,
                                max_tokens=max_tokens,
                                temperature=temperature,
                                top_p=top_p,
                                stream=stream,
                            ),
                        )
                        queued_continuation = True
                elif reserved:
                    session.generating = False
                    session.generating_since = None

            if start_continuation:
                try:
                    assert continuation_seq is not None
                    if not _continue_after_tools(
                        conversation_id, session, continuation_seq, branch
                    ):
                        return
                    _start_step_thread(
                        conversation_id,
                        session,
                        model,
                        chat_config.workspace,
                        branch=branch,
                        reserved=True,
                        step_seq=continuation_seq,
                        max_tokens=max_tokens,
                        temperature=temperature,
                        top_p=top_p,
                        stream=stream,
                    )
                except Exception:
                    # Dispatch failed after ownership transfer. Release that new
                    # epoch unless another operation has already superseded it.
                    with session.step_lock:
                        if session.step_seq == continuation_seq:
                            session.generating = False
                            session.generating_since = None
                    raise
            elif not queued_continuation:
                # This worker exited without starting or queueing a continuation
                # (e.g. another pending tool remains on this session). If the
                # conversation is now idle, dispatch any sibling branch's queued
                # follow-up.
                _drain_pending_tool_continuations(conversation_id)
                refresh_guardrail_warnings(conversation_id, session, branch)
        except Exception as e:
            # An approval reserves dispatch before this worker starts. Startup
            # can fail before pop() claims the tool; then the still-pending call
            # must remain approvable (or skippable) after the problem is fixed.
            with SessionManager.conversation_lock(conversation_id):
                if preclaimed_tool_id is not None:
                    session._executing_tools.discard(preclaimed_tool_id)
                    preclaimed_tool_id = None
                if (
                    tool_id in session.pending_tools
                    and tool_id not in session._executing_tools
                ):
                    session.handled_tools.pop(tool_id, None)
                # This worker would have run the rest of its batch. Left queued,
                # those calls refuse every later /step, so ask for them instead.
                released = [
                    tool
                    for queued_id, tool in session.pending_tools.items()
                    if tool.auto_confirm
                    and queued_id not in session._executing_tools
                    and (tool.step_seq is None or tool.step_seq <= my_seq)
                ]
                for tool in released:
                    tool.auto_confirm = False
                    tool.approval_source = None
                    tool.risk_class = None
                    tool.approval_reason = None
                if released:
                    from .api_v2_sessions import _publish_tool_state  # fmt: skip

                    try:
                        _publish_tool_state(conversation_id)
                    except Exception:
                        logger.exception(
                            "Failed to publish the waiting calls of %s", conversation_id
                        )
            with session.step_lock:
                if session.step_seq == my_seq:
                    session.finish_skill_turn("failed", error_type=type(e).__name__)
            logger.exception(
                f"Unhandled error in tool execution thread for {conversation_id}"
            )
            if released:
                # Queued calls carry no diff, and their warnings predate the calls
                # before them. The cards are out already; this only completes them.
                try:
                    refresh_guardrail_warnings(conversation_id, session, branch)
                except Exception:
                    logger.exception(
                        "Failed to refresh the waiting calls of %s", conversation_id
                    )
            if reserved:
                with session.step_lock:
                    # If the election block advanced step_seq (setting
                    # continuation_seq) but an exception prevented
                    # start_continuation from being set to True, the
                    # reservation is at continuation_seq, not my_seq.
                    # Release whichever epoch we actually own.
                    release_seq = (
                        continuation_seq
                        if continuation_seq is not None and not start_continuation
                        else my_seq
                    )
                    if session.step_seq == release_seq:
                        session.generating = False
                        session.generating_since = None
            # This worker's claim made the conversation busy, so a sibling
            # branch may have queued its reply (or a watch wake was refused)
            # meanwhile. Nothing else runs on this exit, so start that work
            # here. Best-effort: never replace the worker's own exception.
            try:
                if not _drain_pending_tool_continuations(conversation_id):
                    SessionManager.retry_deferred_watch_wakes(conversation_id)
            except Exception:
                logger.exception(
                    "Failed to resume queued work after a tool worker failure in %s",
                    conversation_id,
                )
            raise
        finally:
            if preclaimed_tool_id is not None:
                with SessionManager.conversation_lock(conversation_id):
                    session._executing_tools.discard(preclaimed_tool_id)
                    preclaimed_tool_id = None

    # Propagate ContextVars from the request context into the execution thread.
    ctx = contextvars.copy_context()

    def execute_with_private_shell() -> None:
        from ..tools.shell import independent_shell_context

        with independent_shell_context():
            execute_tool_thread()

    release_writer: Callable[[], None] = lambda: None  # noqa: E731
    try:
        worker, release_writer = _pin_writer_worker(session, execute_with_private_shell)
        thread = threading.Thread(
            target=ctx.run, args=(_run_with_fresh_loaded_files, worker)
        )
        thread.daemon = True
        thread.start()
    except Exception:
        release_writer()
        if preclaimed:
            with SessionManager.conversation_lock(conversation_id):
                session._executing_tools.discard(tool_id)
        if reserved:
            with session.step_lock:
                if session.step_seq == my_seq:
                    session.generating = False
                    session.generating_since = None
        with SessionManager.conversation_lock(conversation_id):
            queued = session.pending_tools.get(tool_id)
            if queued and queued.auto_confirm:
                # No worker will run these, so take them back: left queued, they
                # would refuse every later /step and /rerun. Approvals they used
                # up are not given back: a step with auto_confirm=True marks its
                # tools the same way without using any.
                for queued_id, tool in list(session.pending_tools.items()):
                    if tool.auto_confirm and tool.step_seq == my_seq:
                        del session.pending_tools[queued_id]
                save_pending_approvals(conversation_id)
                from .api_v2_sessions import _publish_tool_state  # fmt: skip

                _publish_tool_state(conversation_id)
        raise
    return thread


def _run_with_fresh_loaded_files(worker: "Callable[[], None]") -> None:
    """Run a step with no inherited agent-file dedup set.

    ``copy_context()`` copies the ContextVar binding, not the set behind it, so
    a set bound earlier on a pooled request thread would be shared with this
    step. Starting from None makes the hooks derive the set from this
    conversation's own log.
    """
    _loaded_agent_files_var.set(None)
    worker()


def _pin_writer_worker(
    session: ConversationSession, target: "Callable[[], None]"
) -> tuple["Callable[[], None]", "Callable[[], None]"]:
    """Own the conversation for one worker, with an idempotent rollback.

    Pins a peer writer and holds the conversation lock before thread dispatch,
    so a terminal cannot open the conversation while the server works on it.
    """
    lock = contextlib.ExitStack()
    if session.conversation_id:
        try:
            lock.enter_context(
                hold_conversation(get_logs_dir() / session.conversation_id)
            )
        except (OSError, RuntimeError) as e:
            # A terminal opened the conversation between admission and now.
            # Working on without the lock would let both answer the same turn
            # and run its tools twice, so refuse; callers roll their
            # reservation back.
            raise RuntimeError(
                f"Conversation {session.conversation_id} was opened elsewhere"
            ) from e
    pinned = session.retain_writer_worker()

    def release() -> None:
        nonlocal pinned
        if pinned:
            pinned = False
            session.release_writer_worker()
        lock.close()

    def run() -> None:
        try:
            target()
        finally:
            release()

    return run, release


def _start_step_thread(
    conversation_id: str,
    session: ConversationSession,
    model: str,
    workspace: Path,
    branch: str = "main",
    auto_confirm: bool = False,
    stream: bool | None = None,
    *,
    reserved: bool = False,
    step_seq: int | None = None,
    inherit_context: bool = True,
    max_tokens: int | None = None,
    temperature: float | None = None,
    top_p: float | None = None,
    new_user_turn: bool = False,
) -> bool:
    """Start a step unless another operation has already reserved it.

    ``step_seq`` should be the epoch captured under ``step_lock`` by the caller
    (e.g. the value stored after incrementing ``session.step_seq`` in the /step
    route). It is passed into ``step()`` so the finally block's compare-and-clear
    uses the epoch sampled under the lock rather than inside the spawned thread
    (where a delay could cause it to see a later epoch).

    ``new_user_turn`` marks a fresh user request (A2A ``SendMessage``). Like the
    /step route, it clears a previous interrupt when it reserves; otherwise
    ``step()`` would see the stale flag, return before releasing, and leave the
    session stuck generating. It also drops unanswered manual approvals the
    new turn supersedes, so a late WebUI approval cannot start a second reply.
    Tool continuations leave it False so an interrupt still stops them.
    """

    # Direct callers (tool continuations and A2A) share /step's atomic
    # check-and-reserve protocol. The /step route reserves before setup and
    # identifies that reservation explicitly to avoid rejecting itself.
    claimed_seq: int | None = None
    if not reserved:
        with SessionManager.conversation_lock(conversation_id), session.step_lock:
            if (
                SessionManager.conversation_generating(conversation_id)
                or SessionManager.command_is_active(conversation_id)
                or SessionManager.conversation_executing_current_tools(conversation_id)
                or SessionManager.conversation_pending_call_cleanup(conversation_id)
            ):
                return False
            superseded = False
            if new_user_turn:
                # Lazy import: api_v2_sessions imports this module at load time.
                from .api_v2_sessions import (
                    _discard_pending_approvals,
                    _has_queued_execution,
                )

                # Same guarantee as /step and /rerun: the discard helper's
                # caller must have ruled out queued executions (auto-confirm
                # or approved-but-unclaimed tools). Refuse rather than drop
                # work already owed.
                if _has_queued_execution(conversation_id):
                    return False
                # Requires conversation_lock, which this block holds.
                superseded = _discard_pending_approvals(conversation_id)
            session.generating = True
            session.generating_branch = branch
            session.generating_since = datetime.now(tz=timezone.utc)
            SessionManager.clear_pending_continuations(conversation_id, branch=branch)
            # Claim a fresh epoch under the lock, like every other reservation
            # path. Reusing the previous epoch would let a worker that already
            # released it (e.g. step()'s release-then-re-raise paths) mistake
            # this reservation for its own and clear it.
            if new_user_turn:
                SessionManager.clear_interrupted(conversation_id)
                SessionManager.release_shell_wake_hold(conversation_id)
            # Capture the epoch under the lock so step() doesn't need to sample
            # session.step_seq inside the thread (where a delay could give it
            # a stale or replacement epoch).
            if step_seq is None:
                session.step_seq += 1
                step_seq = claimed_seq = session.step_seq
            if superseded:
                from .api_v2_sessions import _publish_tool_state

                _publish_tool_state(conversation_id)
    if new_user_turn or not session.woken_at:
        session.woken_at = time.time()
    session.last_error = None

    def step_thread() -> None:
        # Set conversation/session context vars so hooks triggered during
        # LLM generation (TURN_PRE, STEP_PRE, TURN_POST, etc.) can identify
        # which conversation they're operating on.
        from ..hooks import (
            current_conversation_id,
            current_server_branch,
            current_session_id,
        )

        current_conversation_id.set(conversation_id)
        current_session_id.set(session.id)
        current_server_branch.set(branch)
        try:
            step(
                conversation_id=conversation_id,
                session=session,
                model=model,
                workspace=workspace,
                branch=branch,
                auto_confirm=auto_confirm,
                stream=stream,
                step_seq=step_seq,
                max_tokens=max_tokens,
                temperature=temperature,
                top_p=top_p,
            )
        except Exception as e:
            released = False
            with SessionManager.conversation_lock(conversation_id), session.step_lock:
                if session.step_seq == step_seq:
                    session.finish_skill_turn("failed", error_type=type(e).__name__)
                    # step() raised before its own finally could release the
                    # reservation; otherwise the conversation stays wedged
                    # (409 on every write) until interrupt or the stale sweep.
                    # Mirror that finally: a failed checkpoint chain must not
                    # resume after an unrelated turn, and deferred wakes retry.
                    if session.generating:
                        session.checkpoint_needs_continuation = False
                        # Some exceptions stringify to "", which would make
                        # last_error falsy (task reports COMPLETED/SUBMITTED)
                        # and emit an empty webui error. Mirror step()'s own
                        # failure path so both always carry a message.
                        error_message = str(e) or "Generation failed"
                        session.last_error = error_message
                        # Publish the error before best-effort disk I/O: A2A
                        # must observe failure even if persistence stalls past
                        # its deadline. Keep the reservation until I/O finishes,
                        # so step_complete doesn't launch queued work into locks
                        # still held by this crash handler.
                        SessionManager.add_event(
                            conversation_id, {"type": "error", "error": error_message}
                        )
                        try:
                            manager = LogManager.load(
                                conversation_id, branch=branch, lock=False
                            )
                            _persist_generation_error(manager, session, error_message)
                        except Exception:
                            logger.exception("Failed to persist step thread error")
                        _keep_steer_prompts(conversation_id, session, branch)
                        session.generating = False
                        session.generating_since = None
                        # No blocking cleanup remains. Publish under step_lock
                        # so a replacement cannot reserve before this event.
                        SessionManager.add_event(
                            conversation_id, {"type": "step_complete"}
                        )
                        released = True
            if released:
                if not _drain_pending_tool_continuations(conversation_id):
                    SessionManager.retry_deferred_watch_wakes(conversation_id)
            raise

    # Propagate ContextVars (model, config) from the caller into the step thread.
    # Each thread gets its own copy so mutations stay isolated between sessions.
    # Watch-wake must NOT inherit: it is invoked from the completing subagent
    # thread, whose tools/hooks/config would otherwise leak into the parent step.
    ctx = contextvars.copy_context() if inherit_context else contextvars.Context()
    release_writer: Callable[[], None] = lambda: None  # noqa: E731
    try:
        worker, release_writer = _pin_writer_worker(session, step_thread)
        thread = threading.Thread(
            target=ctx.run, args=(_run_with_fresh_loaded_files, worker)
        )
        thread.daemon = True
        thread.start()
    except Exception:
        release_writer()
        # A reserved caller owns this slot; release it if dispatch itself fails.
        # Non-reserved callers reserved above and need the same rollback.
        # Compare-and-clear: only release if no newer step has taken ownership.
        # An interrupt + replacement /step increments step_seq under step_lock
        # before setting generating=True; if our epoch is stale we must not
        # clear the replacement's reservation.
        with session.step_lock:
            if step_seq is None or session.step_seq == step_seq:
                if claimed_seq is not None:
                    # Roll back the epoch this call claimed so idle workers of
                    # the previous epoch keep their ownership, as /step does.
                    session.step_seq -= 1
                session.generating = False
                session.generating_since = None
        raise
    return True


# ---------------------------------------------------------------------------
# Hook Resolution Helpers
# ---------------------------------------------------------------------------


def resolve_hook_confirmation(
    tool_id: str,
    action: str,
    edited_content: str | None = None,
) -> None:
    """Resolve a pending hook-based confirmation.

    This is called when the HTTP endpoint receives a tool confirmation response.
    It converts the HTTP action to a ConfirmationResult and signals any waiting hooks.

    Args:
        tool_id: The tool ID being confirmed
        action: The action (confirm, skip, edit, auto)
        edited_content: Content for edit action
    """
    try:
        from ..hooks.server_confirm import get_pending, resolve_pending
    except ImportError:
        return  # Hook module not available

    # The normal server flow confirms tools before the worker runs them, so no
    # hook-based confirmation is pending; that is expected, not a miss.
    if get_pending(tool_id) is None:
        return

    # Convert HTTP action to ConfirmationResult
    if action == "confirm" or action == "auto":
        result = ConfirmationResult.confirm()
    elif action == "skip":
        result = ConfirmationResult.skip("Skipped by user")
    elif action == "edit":
        if edited_content:
            result = ConfirmationResult.edit(edited_content)
        else:
            result = ConfirmationResult.confirm()
    else:
        return  # Unknown action

    # Try to resolve - this will signal any waiting hooks
    resolve_pending(tool_id, result)


def resolve_hook_elicitation(
    elicit_id: str,
    action: str,
    value: str | None = None,
    values: list[str] | None = None,
) -> None:
    """Resolve a pending hook-based elicitation.

    Called by the HTTP endpoint when the client responds to an elicitation request.

    Args:
        elicit_id: The elicitation ID to resolve
        action: The action (accept, decline, cancel)
        value: Response value for text/choice/secret/confirmation/form types
        values: Selected values for multi_choice type
    """
    try:
        from ..hooks.elicitation import ElicitationResponse
        from ..hooks.server_elicit import get_pending, resolve_pending
    except ImportError:
        return  # Hook module not available

    if action == "cancel":
        result = ElicitationResponse.cancel()
    elif action == "decline":
        result = ElicitationResponse(cancelled=False, value=None)
    elif action == "accept":
        # Look up the pending request to check if sensitive (e.g. secret-type)
        pending = get_pending(elicit_id)
        is_sensitive = pending.request.sensitive if pending else False
        if values is not None:
            result = ElicitationResponse.multi(values)
        elif value is not None:
            result = ElicitationResponse.text(value, sensitive=is_sensitive)
        else:
            result = ElicitationResponse.text("", sensitive=is_sensitive)
    else:
        return  # Unknown action

    resolve_pending(elicit_id, result)
