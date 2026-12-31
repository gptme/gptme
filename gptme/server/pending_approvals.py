"""Tool approvals that outlive the server process.

Tools awaiting confirmation live in ``ConversationSession.pending_tools``. A
restart (or an idle session's eviction) used to drop them without a word: the
reply still showed its command, but nothing offered to run it or said that it
had not run.

The log alone cannot bring them back. A reply without a result may never have
started, may have been killed halfway, or may belong to a CLI that is running
it now. So the server keeps a small record of the calls it registered and has
not started. A call leaves the record before it can run, so whatever is still
in it after a restart did not run.

A restored call always needs its own click. The saved session policy, risk
approval and a sibling's approval do not cover it, so a reconnect never starts
a command by itself.

Every function here expects the caller to hold ``conversation_lock``, except
``has_saved_approvals``.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import logging
import os
import tempfile
from datetime import datetime
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, TypeVar

from ..dirs import get_logs_dir, get_state_dir
from ..logmanager import LogManager
from ..logmanager.locking import held_by_another_process, hold_conversation
from ..tools import ToolUse
from .risk_approval import pending_save_diff
from .session_cwd import published_cwd
from .session_models import ConversationSession, SessionManager, ToolExecution

if TYPE_CHECKING:
    from collections.abc import Callable

    from ..message import Message

logger = logging.getLogger(__name__)

T = TypeVar("T")

# Saved verbatim. Parsing the reply again would need the conversation's tools,
# whose setup can wait on MCP discovery. Runtime-only fields (the memory and MCP
# previews) are left out: ToolExecution resolves them again for the new approval.
_TOOLUSE_FIELDS = (
    "tool",
    "args",
    "content",
    "kwargs",
    "call_id",
    "start",
    "_format",
    "_occurrence",
)


def _record_path(conversation_id: str) -> Path:
    """Server-owned record, outside the logs tree like the approval policy's."""
    logs_key = hashlib.sha256(
        str(get_logs_dir(create=False).resolve()).encode()
    ).hexdigest()[:16]
    return get_state_dir() / "server" / "pending-approvals" / logs_key / conversation_id


# While a call waits, the server owns the conversation, so a terminal is refused
# as it is on 0.40.0 and cannot answer the call behind the card. Keyed like the
# record: it exists exactly while the record lists a call. Callers hold
# ``conversation_lock``, so no second lock guards it.
_holds: dict[str, contextlib.ExitStack] = {}

# Conversations that a terminal had open while a call waited here. It may have
# answered the call, so the log decides whether the card still counts.
_opened_elsewhere: set[str] = set()


def _sync_hold(conversation_id: str, waiting: bool) -> None:
    held = _holds.get(conversation_id)
    if not waiting:
        _opened_elsewhere.discard(conversation_id)
        if held is not None:
            del _holds[conversation_id]
            held.close()
        return
    if held is not None:
        return
    stack = contextlib.ExitStack()
    try:
        stack.enter_context(hold_conversation(get_logs_dir() / conversation_id))
    except (OSError, RuntimeError):
        # A terminal got in first. Restore leaves the record to it, and an
        # answer given here is checked against the log.
        _opened_elsewhere.add(conversation_id)
        logger.warning("Could not hold %s while approvals wait", conversation_id)
        return
    _holds[conversation_id] = stack


def _content_key(content: str) -> str:
    return hashlib.sha256(content.encode("utf-8", "surrogatepass")).hexdigest()


def _to_record(tool: ToolExecution) -> dict | None:
    source = tool.tooluse._source_content
    if tool.assistant_msg_timestamp is None or source is None:
        return None  # nothing to tie the call to its reply after a restart
    return {
        "tool_id": tool.tool_id,
        "branch": tool.branch,
        "reply_timestamp": tool.assistant_msg_timestamp.isoformat(),
        "reply_sha256": _content_key(source),
        "registered_at": tool.registered_at.isoformat(),
        "workspace": str(tool.workspace) if tool.workspace else None,
        "max_tokens": tool.max_tokens,
        "temperature": tool.temperature,
        "top_p": tool.top_p,
        "stream": tool.stream,
        "guardrail_warning": tool.guardrail_warning,
        "tooluse": {name: getattr(tool.tooluse, name) for name in _TOOLUSE_FIELDS},
    }


def _write(conversation_id: str, *, without: str | None = None) -> None:
    calls = [
        record
        for owner in SessionManager.get_sessions_for_conversation(conversation_id)
        for tool in list(owner.pending_tools.values())
        if tool.tool_id != without and (record := _to_record(tool))
    ]
    path = _record_path(conversation_id)
    if calls:
        _sync_hold(conversation_id, True)
        try:
            path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
            fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=".tmp-")
            try:
                with os.fdopen(fd, "w", encoding="utf-8") as f:
                    json.dump({"calls": calls}, f)
                os.replace(tmp, path)
            except BaseException:
                Path(tmp).unlink(missing_ok=True)
                raise
            return
        except (OSError, TypeError, ValueError) as exc:
            if without is not None:
                # The old record still lists the call, and every sibling that
                # waits: keep it. The caller leaves the call pending.
                raise (
                    exc
                    if isinstance(exc, OSError)
                    else OSError(f"Could not save pending approvals: {exc}")
                ) from None
            logger.warning(
                "Could not save pending approvals for %s; a restart will drop them",
                conversation_id,
                exc_info=True,
            )
    # Also after a failed write: an old record may list a call that has started.
    path.unlink(missing_ok=True)
    # Last, since a record that can't be deleted leaves the call waiting.
    if not calls:
        _sync_hold(conversation_id, False)


def has_saved_approvals(conversation_id: str) -> bool:
    """Whether saved calls still wait, also when no client has restored them yet.

    A record can outlive its calls, e.g. when a terminal answered them, so the
    log decides as it does for a restore. This only looks and changes nothing.

    Needs no lock: the record is replaced in one piece, and the task list, which
    asks every few seconds, must not wait for a busy conversation. For the same
    reason a broken record is no warning here; the restore gives it once.
    """
    return _record_path(conversation_id).is_file() and bool(
        _read_record(conversation_id, _recorded_reply, log_level=logging.DEBUG)
    )


def save_pending_approvals(conversation_id: str) -> None:
    """Record the calls that are registered but have not started."""
    try:
        _write(conversation_id)
    except OSError:
        logger.exception("Could not update pending approvals of %s", conversation_id)


def forget_pending_approval(conversation_id: str, tool_id: str) -> None:
    """Drop one call from the record, before it starts.

    Raises ``OSError`` if the record still lists the call. The tool must not
    start then, or a crash while it runs would offer it again as "not run".
    """
    _write(conversation_id, without=tool_id)


def clear_pending_approvals(conversation_id: str) -> None:
    """Drop the record of a conversation that is deleted or (re)created."""
    _sync_hold(conversation_id, False)
    try:
        _record_path(conversation_id).unlink(missing_ok=True)
    except OSError:
        logger.warning("Could not clear pending approvals of %s", conversation_id)


def _waiting_reply(
    messages: list[Message],
    timestamp: datetime,
    content_key: str,
    call_id: str | None,
    registered_at: datetime,
) -> Message | None:
    """The reply that made the call, or None if the log has moved on from it."""
    index = next(
        (
            i
            for i, msg in enumerate(messages)
            if msg.role == "assistant"
            and msg.timestamp == timestamp
            and _content_key(msg.content) == content_key
        ),
        None,
    )
    if index is None:
        return None
    for msg in messages[index + 1 :]:
        # Hooks may add user messages to the reply before its calls are
        # registered; one that came later is a new turn. Log timestamps may be
        # naive local time, which astimezone() resolves.
        if msg.role == "assistant" or (
            msg.role == "user" and msg.timestamp.astimezone() > registered_at
        ):
            return None
        if call_id and msg.call_id == call_id:
            return None
    return messages[index]


def _recorded_reply(record: dict, messages: list[Message]) -> Message | None:
    """The reply of one recorded call, or None if it is no longer waiting."""
    return _waiting_reply(
        messages,
        datetime.fromisoformat(record["reply_timestamp"]),
        record["reply_sha256"],
        record["tooluse"]["call_id"],
        datetime.fromisoformat(record["registered_at"]),
    )


def _answered_in_log(tool: ToolExecution, messages: list[Message]) -> bool:
    source = tool.tooluse._source_content
    if tool.assistant_msg_timestamp is None or source is None:
        return False  # nothing to find the call by
    call_id = tool.tooluse.call_id
    reply = _waiting_reply(
        messages,
        tool.assistant_msg_timestamp,
        _content_key(source),
        call_id,
        tool.registered_at,
    )
    # A markdown call has no ID to find its result by: anything written after
    # the call was offered counts, since running it twice is worse than asking
    # the user to run it again.
    return reply is None or (
        not call_id
        and any(m.timestamp.astimezone() > tool.registered_at for m in messages)
    )


def refused_after_terminal(
    conversation_id: str, session: ConversationSession, tool: ToolExecution
) -> str | None:
    """Why a click must not answer a call that a terminal had open, if so.

    Only a terminal that got in before the server's hold can have answered it.
    Without this, a click after it closed would run the same command a second
    time. Drops every answered call of the session, since a batch runs together
    once one call is approved.
    """
    if conversation_id not in _opened_elsewhere:
        return None
    # Own the conversation before reading the log: a terminal that still has it
    # could write the result just after.
    _sync_hold(conversation_id, True)
    if conversation_id not in _holds:
        return "This conversation is open in another gptme process. Close it there and try again."
    messages = LogManager.load(
        conversation_id, branch=tool.branch, lock=False
    ).log.messages
    answered = [
        waiting.tool_id
        for waiting in session.pending_tools.values()
        if waiting.branch == tool.branch and _answered_in_log(waiting, messages)
    ]
    if answered:
        for tool_id in answered:
            del session.pending_tools[tool_id]
        save_pending_approvals(conversation_id)
        from .api_v2_sessions import _publish_tool_state  # fmt: skip

        _publish_tool_state(conversation_id)  # their cards go away in every viewer
    if tool.tool_id in answered:
        return "This call was already answered in another gptme process."
    return None


def _restore_call(
    record: dict, messages: list[Message], step_seq: int
) -> ToolExecution | None:
    """Rebuild one recorded call, or None if its reply is no longer waiting."""
    reply = _recorded_reply(record, messages)
    if reply is None:
        return None
    tooluse = ToolUse(**record["tooluse"], _source_content=reply.content)
    workspace = record["workspace"]
    return ToolExecution(
        tool_id=record["tool_id"],
        tooluse=tooluse,
        branch=record["branch"],
        assistant_msg_timestamp=reply.timestamp,
        registered_at=datetime.fromisoformat(record["registered_at"]),
        workspace=Path(workspace) if workspace else None,
        max_tokens=record["max_tokens"],
        temperature=record["temperature"],
        top_p=record["top_p"],
        stream=record.get("stream", True),
        guardrail_warning=record.get("guardrail_warning"),
        step_seq=step_seq,
        restored=True,
    )


def _read_record(
    conversation_id: str,
    read: Callable[[dict, list[Message]], T | None],
    *,
    log_level: int = logging.WARNING,
) -> list[T]:
    """What ``read`` makes of each recorded call and its log, without broken ones."""
    # Losing an approval is what happened before; losing the stream is worse.
    try:
        records = list(
            json.loads(_record_path(conversation_id).read_text(encoding="utf-8"))[
                "calls"
            ]
        )
    except Exception:
        logger.log(
            log_level,
            "Could not restore pending approvals of %s",
            conversation_id,
            exc_info=True,
        )
        records = []
    logs: dict[str, list[Message]] = {}
    found: list[T] = []
    for record in records:
        try:
            branch = record["branch"]
            if branch not in logs:
                logs[branch] = LogManager.load(
                    conversation_id, branch=branch, lock=False
                ).log.messages
            if (result := read(record, logs[branch])) is not None:
                found.append(result)
        except Exception:
            logger.log(
                log_level,
                "Could not restore a pending approval of %s",
                conversation_id,
                exc_info=True,
            )
    return found


def restore_pending_approvals(
    conversation_id: str, session: ConversationSession
) -> None:
    """Give ``session`` the approvals that an earlier server run left waiting."""
    path = _record_path(conversation_id)
    # A live approval owns the record, and a running turn will replace it.
    if not path.is_file() or SessionManager._conversation_busy(
        conversation_id, SessionManager.get_sessions_for_conversation(conversation_id)
    ):
        return
    # A terminal that has the conversation open may answer these calls. The
    # record stays; the next viewer after it closes checks the log.
    if held_by_another_process(get_logs_dir() / conversation_id):
        return
    restored = _read_record(
        conversation_id, partial(_restore_call, step_seq=session.step_seq)
    )
    if restored:
        # Not from the record: the file can have changed since. Paths resolve
        # where the call would start, see start_cwd.
        first = restored[0]
        published = published_cwd(conversation_id, first.branch)
        workspace, cwd = published or (first.workspace, first.workspace)
        if cwd is not None:
            first.save_diff = pending_save_diff(first.tooluse, workspace, cwd)
    session.pending_tools.update({tool.tool_id: tool for tool in restored})
    save_pending_approvals(conversation_id)


def _has_queued_execution(conversation_id: str) -> bool:
    """Whether a pending tool is still owed an execution.

    True for auto-confirmed tools and for approved calls their worker has not
    claimed yet. Caller holds ``conversation_lock``.
    """
    return any(
        tool.auto_confirm or tool_id in owner.handled_tools
        for owner in SessionManager.get_sessions_for_conversation(conversation_id)
        for tool_id, tool in list(owner.pending_tools.items())
    )


def _discard_pending_approvals(
    conversation_id: str, *, clear_reply_timestamps: bool = False
) -> bool:
    """Drop the unanswered approvals that a new user turn supersedes.

    The user sent a message or reran instead of answering, and A2A turns queue
    approvals that no client may ever answer, so rejecting the new turn would
    block the conversation. Dropping them all keeps a batch from being split
    across turns; a late approval gets the "already handled" receipt. Caller
    holds ``conversation_lock`` and has ruled out queued executions.

    History edits also remove the reply those approvals belonged to, so they
    pass ``clear_reply_timestamps`` to forget any pending native-call cleanup
    once the call is no longer in the log.
    """
    discarded = False
    for owner in SessionManager.get_sessions_for_conversation(conversation_id):
        for tool_id in list(owner.pending_tools):
            tool = owner.pending_tools.pop(tool_id, None)
            if clear_reply_timestamps and tool is not None:
                owner._tool_reply_timestamps.pop(tool.branch, None)
            elif tool and tool.restored and tool.tooluse.call_id:
                assert tool.assistant_msg_timestamp is not None
                owner._unrun_calls.add(
                    (tool.assistant_msg_timestamp, tool.tooluse.call_id)
                )
            owner.remember_handled_tool(tool_id)
            discarded = True
    # Unconditional: a turn can start before any viewer restored the record.
    save_pending_approvals(conversation_id)
    return discarded
