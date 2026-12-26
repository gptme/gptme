"""Opt-in identity and durable admission for an isolated, authenticated ingress.

This does not authenticate headers. Operators may enable it only when their
proxy overwrites peer headers and the server cannot be reached around that proxy.
"""

import json
import logging
import os
import re
import secrets
import sqlite3
from threading import Lock

from flask import has_request_context, request

from ..dirs import get_logs_dir
from .a2a_reservations import PeerTaskStore
from .session_models import ConversationSession, SessionManager

logger = logging.getLogger(__name__)
MARKER = "a2a_origin.json"
# Explicit identity for instance-owner requests when peer headers are trusted.
# A missing identity must never be treated as owner access.
OWNER_HEADER = "X-A2A-Owner"
OWNER_MARKER = "1"
OWNER_TOKEN_ENV = "GPTME_A2A_OWNER_TOKEN"
# Process-local provenance is deliberately not reconstructed from arbitrary UI
# sessions after restart. Durable active rows without a known worker stay held.
_workers: dict[str, ConversationSession] = {}
_completions: dict[str, int] = {}
_acquisitions: dict[str, int] = {}
_workers_lock = Lock()


def register_worker(task_id: str, session: ConversationSession) -> None:
    generation = PeerTaskStore(get_logs_dir()).generation(task_id)
    with _workers_lock:
        _workers[task_id] = session
        _acquisitions[task_id] = generation
        _completions.pop(task_id, None)


def known_worker(task_id: str) -> bool:
    with _workers_lock:
        worker = _workers.get(task_id)
    return worker is not None and any(
        worker is session
        for session in SessionManager.get_sessions_for_conversation(task_id)
    )


def awaiting_approval(session: ConversationSession) -> bool:
    """Keep a registered peer worker reachable for owner tool approval."""
    with _workers_lock:
        return (
            bool(session.pending_tools)
            and _workers.get(session.conversation_id or "") is session
        )


def request_peer() -> str | None:
    """Return verified peer identity, or None only for a marked owner request.

    Caller identity headers are ignored unless the ingress is explicitly trusted.
    When trust is enabled, an unmarked request is rejected rather than treated as
    the instance owner: a peer whose proxy fails to set its grant header must not
    fall back to owner access.
    """
    if not has_request_context() or os.environ.get(
        "GPTME_A2A_TRUST_PEER_HEADERS", ""
    ).lower() not in ("1", "true", "yes"):
        return None
    grant = request.headers.get("X-A2A-Peer-Grant-Id")
    owner = request.headers.get(OWNER_HEADER)
    if grant is not None and owner is not None:
        raise ValueError("Conflicting A2A peer and owner identities")
    if grant is not None:
        if not re.fullmatch(r"[A-Za-z0-9_-]{1,128}", grant):
            raise ValueError("Invalid verified peer grant ID")
        return grant
    if owner is None:
        raise ValueError("Missing verified A2A identity")
    token = os.environ.get(OWNER_TOKEN_ENV, "")
    expected = token or OWNER_MARKER
    if not secrets.compare_digest(owner.encode("utf-8"), expected.encode("utf-8")):
        raise ValueError("Invalid A2A owner marker")
    return None


def task_owner(task_id: str) -> str | None:
    """Return durable owner; a missing/contradictory ledger never grants access."""
    path = get_logs_dir() / task_id / MARKER
    marker = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(marker, dict) or marker.get("a2a_origin") is not True:
        raise ValueError("Invalid A2A origin marker")
    owner = marker.get("peer_grant_id")
    if owner is not None and not isinstance(owner, str):
        raise ValueError("Invalid peer task owner")
    if PeerTaskStore(get_logs_dir()).owner(task_id) != owner:
        raise ValueError("Peer task ownership is inconsistent")
    return owner


def reserve(task_id: str, owner: str, *, reuse_active: bool = False) -> bool:
    limit = int(os.environ.get("GPTME_A2A_MAX_ACTIVE_TASKS_PER_GRANT", "1"))
    store = PeerTaskStore(get_logs_dir())
    if store.reserve(task_id, owner, limit, reuse_active=reuse_active):
        return True
    # A completion may have lost a nonblocking lock attempt after HTTP timeout.
    # Retry recorded evidence on admission too, not only reads of the old task.
    # Unknown/restarted workers have no completion and are never released here.
    with _workers_lock:
        completed = list(_completions)
    for completed_id in completed:
        if store.owner(completed_id) == owner:
            reconcile_completion(completed_id)
    return store.reserve(task_id, owner, limit, reuse_active=reuse_active)


def task_active(task_id: str) -> bool:
    return PeerTaskStore(get_logs_dir()).is_active(task_id)


def release_failed_start(task_id: str, owner: str) -> None:
    """Only a demonstrably failed start can return its reserved capacity."""
    sessions = SessionManager.get_sessions_for_conversation(task_id)
    if not SessionManager._conversation_busy(
        task_id, sessions
    ) and not SessionManager._pending_continuations.get(task_id):
        with _workers_lock:
            generation = _acquisitions.get(task_id)
        PeerTaskStore(get_logs_dir()).release(task_id, owner, generation=generation)
        with _workers_lock:
            _workers.pop(task_id, None)
            _completions.pop(task_id, None)
            _acquisitions.pop(task_id, None)


def on_step_complete(task_id: str) -> None:
    """Release on observed terminal completion, not HTTP timeout or disconnect.

    Called synchronously by the session event publisher. Persistent active rows
    survive restart; absence of an in-memory worker is never proof of completion.
    Storage errors keep the reservation instead of silently admitting more work.
    """
    from ..hooks import current_session_id

    producer = current_session_id.get()
    with _workers_lock:
        worker = _workers.get(task_id)
        # Cleanup can clear flags without stopping execution. A completion
        # from a replacement viewer (or without provenance) proves nothing
        # about the retained worker, even when it now appears idle.
        if worker is None or producer != worker.id:
            return
        _completions[task_id] = worker.step_seq
    reconcile_completion(task_id)


def reconcile_completion(task_id: str) -> None:
    """Retry a recorded completion after lock contention, including on GetTask."""
    with _workers_lock:
        worker = _workers.get(task_id)
        epoch = _completions.get(task_id)
    if worker is None or epoch is None:
        return
    # Some producers publish while holding only step_lock. Never invert that
    # lock order against a request holding conversation_lock before step_lock.
    lock = SessionManager.conversation_lock(task_id)
    if not lock.acquire(blocking=False):
        return  # Keep capacity until a later completion/read can reconcile it.
    try:
        # A previous reconciler may already have consumed this completion, or
        # a later turn may have replaced it while we waited for the lock.
        with _workers_lock:
            if (
                _workers.get(task_id) is not worker
                or _completions.get(task_id) != epoch
            ):
                return
            generation = _acquisitions.get(task_id)
        if generation is None:
            return
        owner = task_owner(task_id)
        if owner is None:
            return
        sessions = SessionManager.get_sessions_for_conversation(task_id)
        # Idle cleanup may have evicted a completed worker after the first
        # reconciliation lost the conversation lock. Its recorded epoch and
        # acquisition remain authoritative; include it in the busy check even
        # if it is no longer registered with SessionManager.
        if not any(worker is session for session in sessions):
            sessions.append(worker)
        # Conversation-wide generation checks only see registered sessions.
        # An unrelated viewer's completion must not release a removed worker
        # that still owns generation or unfinished native-call cleanup.
        if (
            worker.step_seq != epoch
            or worker.generating
            or worker._unregistered_tool_branch is not None
            or worker._failed_cleanup_branches
            or SessionManager._conversation_busy(task_id, sessions)
        ):
            return
        # step_complete is the authoritative end of the worker, including its
        # finalizer. Pending tools/continuations retain the slot across steps.
        if SessionManager._pending_continuations.get(task_id):
            return
        PeerTaskStore(get_logs_dir()).release(task_id, owner, generation=generation)
        with _workers_lock:
            _completions.pop(task_id, None)
            _workers.pop(task_id, None)
            _acquisitions.pop(task_id, None)
    except (OSError, ValueError, RuntimeError, sqlite3.Error):
        logger.exception("Cannot reconcile peer task completion for %s", task_id)
    finally:
        lock.release()
