"""A2A JSON-RPC surface for gptme-server."""

import json
import logging
import math
import os
import sqlite3
import threading
import time
import uuid
from contextlib import nullcontext
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import flask
from flask import request

from gptme.__version__ import __version__

from ..config import ChatConfig, Config
from ..dirs import get_logs_dir
from ..llm.models import get_default_model
from ..logmanager import LogManager
from ..message import Message
from ..prompt_queue import PromptQueueError, queue_prompt
from ..prompts import get_prompt
from ..tools import get_toolchain
from ..util.clock import isoformat_with_offset
from ..util.content import is_message_command
from . import a2a_peers
from .a2a_proxy import endpoint_url
from .a2a_reservations import PeerTaskStore
from .api_v2_common import (
    _default_conversation_tools,
    _tools_unset,
    _validate_conversation_id,
    msg2dict,
)
from .auth import require_auth
from .openapi_docs import JsonRpcRequest, JsonRpcResponse, api_doc
from .session_models import ConversationSession, SessionManager
from .session_step import _start_step_thread

logger = logging.getLogger(__name__)

A2A_PROTOCOL_VERSION = "1.0"
A2A_RPC_PATH = "/api/a2a"
A2A_CONTENT_TYPE = "application/json"

JSONRPC_PARSE_ERROR = -32700
JSONRPC_INVALID_REQUEST = -32600
JSONRPC_METHOD_NOT_FOUND = -32601
JSONRPC_INVALID_PARAMS = -32602
JSONRPC_INTERNAL_ERROR = -32603

A2A_TASK_NOT_FOUND = -32001
A2A_CONTENT_TYPE_NOT_SUPPORTED = -32005
DEFAULT_A2A_BLOCKING_TIMEOUT = 120.0

# Sentinel file written to a task's logdir when its blocking run fails. It lets
# GetTask report TASK_STATE_FAILED even after the in-memory session is GC'd
# (the session holds last_error, which is lost once the session is collected).
A2A_FAILURE_SENTINEL = "a2a_failed.json"

# Marker file written to a task's logdir when the conversation is created via the
# A2A endpoint. Task IDs are namespace-fenced to A2A-created conversations: a
# missing marker means the conversation belongs to another surface (webui, CLI,
# …) and must not be reachable as an A2A task, so GetTask/resume report it as
# not found rather than leaking arbitrary user conversations.
A2A_ORIGIN_MARKER = "a2a_origin.json"


class A2AError(Exception):
    """JSON-RPC/A2A error with a protocol code."""

    def __init__(
        self,
        code: int,
        message: str,
        *,
        reason: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.reason = reason
        self.metadata = metadata or {}


a2a_api = flask.Blueprint("a2a_api", __name__)


def _json_response(payload: dict[str, Any], status: int = 200) -> flask.Response:
    response = flask.jsonify(payload)
    response.status_code = status
    response.content_type = A2A_CONTENT_TYPE
    return response


def _rpc_result(request_id: Any, result: dict[str, Any]) -> flask.Response:
    return _json_response({"jsonrpc": "2.0", "id": request_id, "result": result})


def _error_data(error: A2AError) -> list[dict[str, Any]] | None:
    if not error.reason:
        return None
    return [
        {
            "@type": "type.googleapis.com/google.rpc.ErrorInfo",
            "reason": error.reason,
            "domain": "a2a-protocol.org",
            "metadata": {
                **error.metadata,
                "timestamp": datetime.now(tz=timezone.utc).isoformat(),
            },
        }
    ]


def _rpc_error(request_id: Any, error: A2AError, status: int = 200) -> flask.Response:
    error_payload: dict[str, Any] = {
        "code": error.code,
        "message": error.message,
    }
    if data := _error_data(error):
        error_payload["data"] = data
    return _json_response(
        {"jsonrpc": "2.0", "id": request_id, "error": error_payload}, status=status
    )


def _a2a_endpoint_url() -> str:
    return endpoint_url()


def _agent_card() -> dict[str, Any]:
    return {
        "name": "gptme",
        "description": (
            "Local-first terminal AI agent exposed through the Agent2Agent protocol."
        ),
        "supportedInterfaces": [
            {
                "url": _a2a_endpoint_url(),
                "protocolBinding": "JSONRPC",
                "protocolVersion": A2A_PROTOCOL_VERSION,
            }
        ],
        "provider": {
            "organization": "gptme",
            "url": "https://gptme.org",
        },
        "version": __version__,
        "documentationUrl": "https://gptme.org/docs/server.html",
        "capabilities": {
            "streaming": False,
            "pushNotifications": False,
            "extendedAgentCard": False,
        },
        "securitySchemes": {
            "bearerAuth": {
                "httpAuthSecurityScheme": {
                    "scheme": "Bearer",
                    "bearerFormat": "gptme-server-token",
                    "description": "Use the gptme-server bearer token.",
                }
            }
        },
        "securityRequirements": [{"bearerAuth": []}],
        "defaultInputModes": ["text/plain"],
        "defaultOutputModes": ["text/plain"],
        "skills": [
            {
                "id": "gptme-terminal-agent",
                "name": "gptme Terminal Agent",
                "description": (
                    "Answer questions, inspect workspaces, and perform "
                    "software-development tasks through gptme."
                ),
                "tags": ["coding", "terminal", "software-development", "agent"],
                "examples": [
                    "Inspect this repository and summarize the failing tests.",
                    "Implement the smallest fix for this bug and explain the change.",
                ],
                "inputModes": ["text/plain"],
                "outputModes": ["text/plain"],
            }
        ],
    }


@a2a_api.route("/.well-known/agent-card.json")
@a2a_api.route("/.well-known/agent.json")
def agent_card() -> flask.Response:
    """Return the public A2A Agent Card.

    `agent-card.json` is the A2A 1.0 well-known URI. `agent.json` is kept as a
    cheap legacy alias because early A2A docs and local planning notes used it.
    """
    try:
        return _json_response(_agent_card())
    except ValueError:
        return _json_response(
            {"error": "Invalid A2A endpoint configuration"}, status=400
        )


def _request_jsonrpc() -> dict[str, Any] | A2AError:
    req_json = request.get_json(silent=True)
    if req_json is None:
        if request.get_data(cache=True):
            return A2AError(JSONRPC_PARSE_ERROR, "Invalid JSON payload")
        return A2AError(JSONRPC_INVALID_REQUEST, "Request payload validation error")
    if not isinstance(req_json, dict):
        return A2AError(JSONRPC_INVALID_REQUEST, "Request payload validation error")
    if req_json.get("jsonrpc") != "2.0":
        return A2AError(JSONRPC_INVALID_REQUEST, "Request payload validation error")
    if not isinstance(req_json.get("method"), str):
        return A2AError(JSONRPC_INVALID_REQUEST, "Request payload validation error")
    return req_json


def _params_object(req_json: dict[str, Any]) -> dict[str, Any]:
    params = req_json.get("params", {})
    if not isinstance(params, dict):
        raise A2AError(JSONRPC_INVALID_PARAMS, "Invalid parameters")
    return params


def _extract_message_text(message: dict[str, Any]) -> str:
    role = message.get("role")
    if role not in ("ROLE_USER", "user"):
        raise A2AError(JSONRPC_INVALID_PARAMS, "Invalid parameters")
    parts = message.get("parts")
    if not isinstance(parts, list) or not parts:
        raise A2AError(JSONRPC_INVALID_PARAMS, "Invalid parameters")

    texts: list[str] = []
    for part in parts:
        if not isinstance(part, dict):
            raise A2AError(JSONRPC_INVALID_PARAMS, "Invalid parameters")
        keys = [key for key in ("text", "raw", "url", "data") if key in part]
        if len(keys) != 1:
            raise A2AError(JSONRPC_INVALID_PARAMS, "Invalid parameters")
        if keys[0] != "text":
            raise A2AError(
                A2A_CONTENT_TYPE_NOT_SUPPORTED,
                "Content type not supported",
                reason="CONTENT_TYPE_NOT_SUPPORTED",
            )
        text = part["text"]
        if not isinstance(text, str):
            raise A2AError(JSONRPC_INVALID_PARAMS, "Invalid parameters")
        texts.append(text)

    content = "\n\n".join(texts).strip()
    if not content:
        raise A2AError(JSONRPC_INVALID_PARAMS, "Invalid parameters")
    return content


def _validate_task_id(task_id: str) -> None:
    if _validate_conversation_id(task_id):
        raise A2AError(JSONRPC_INVALID_PARAMS, "Invalid parameters")


def _new_task_id() -> str:
    return f"a2a-{uuid.uuid4().hex}"


def _request_chat_config(logdir: Path) -> ChatConfig:
    config_dict: dict[str, Any] = {
        "_logdir": logdir,
        "chat": {
            "workspace": "@log",
        },
    }
    return ChatConfig.from_dict(config_dict, create_workspace=False)


def _create_task_conversation(task_id: str, user_text: str) -> ConversationSession:
    logdir = get_logs_dir() / task_id
    request_config = _request_chat_config(logdir)
    logdir.mkdir(parents=True, exist_ok=False)
    _write_origin_marker(task_id)
    chat_config = ChatConfig.load_or_create(logdir, request_config)
    if _tools_unset(chat_config.tools):
        chat_config.tools = _default_conversation_tools()

    from .api_v2 import _effective_model, _resolve_prompt_tool_format

    msgs = get_prompt(
        tools=list(get_toolchain(chat_config.tools, strict=False)),
        interactive=chat_config.interactive,
        tool_format=_resolve_prompt_tool_format(chat_config),
        model=_effective_model(chat_config),
        prompt="full",
        workspace=chat_config.workspace,
        agent_path=chat_config.agent,
        initial_prompt=user_text,
    )
    msgs.append(Message("user", user_text))

    with LogManager.load(logdir=logdir, initial_msgs=msgs, create=True) as manager:
        manager.write()

    # Omit chat.mcp unless the request set it; do not copy global MCP secrets
    # into the per-task config.toml (#5467).
    chat_config.save()

    session = SessionManager.create_session(task_id)
    SessionManager.add_event(
        task_id,
        {
            "type": "message_added",
            "message": msg2dict(msgs[-1], manager.workspace, manager.logdir),
        },
    )
    return session


def _refuse_unrunnable_config(task_id: str) -> None:
    """Refuse a resume whose saved config step() would refuse.

    Checked before the message is appended and the failure sentinel cleared,
    so the refusal leaves no unanswered turn behind and a retry after the
    config is repaired does not send the message twice.
    """
    chat_config = ChatConfig.load_or_create(get_logs_dir() / task_id)
    if chat_config._degraded is True or chat_config._logdir is None:
        raise A2AError(
            JSONRPC_INTERNAL_ERROR,
            "Chat config is degraded or unreadable; repair config.toml before continuing",
            reason="CONFIG_INVALID",
            metadata={"taskId": task_id},
        )


def _append_task_message(task_id: str, user_text: str) -> ConversationSession:
    # Serialize with the server's step writers: a step holds a transcript
    # snapshot across generation, so this append and its write must not
    # interleave with the step's own reply commit.
    with SessionManager.conversation_lock(task_id):
        # Refuse, like the v2 POST endpoint, when a turn is in flight: the
        # step commits its reply after this row, so the follow-up would read
        # as already answered (gptme/gptme#6047). Follow-ups the running turn
        # can take were already queued as steers by _steer_running_turn.
        if (
            SessionManager.conversation_generating(task_id)
            or SessionManager.conversation_executing_current_tools(task_id)
            or SessionManager.command_is_active(task_id)
        ):
            raise A2AError(
                JSONRPC_INTERNAL_ERROR,
                "Cannot add a message while the task is generating",
                reason="TASK_BUSY",
            )
        manager = LogManager.load(task_id, lock=False)
        msg = Message("user", user_text)
        manager.append(msg)

    sessions = SessionManager.get_sessions_for_conversation(task_id)
    session = max(sessions, key=lambda item: item.last_activity, default=None)
    if session is None:
        session = SessionManager.create_session(task_id)
    SessionManager.add_event(
        task_id,
        {
            "type": "message_added",
            "message": msg2dict(msg, manager.workspace, manager.logdir),
        },
    )
    return session


def _steer_running_turn(task_id: str, user_text: str) -> bool:
    """Queue a follow-up for the turn generating on main; False if none is.

    A message appended to the log while a step generates is never answered:
    the step replies to its own snapshot and nothing starts another one
    (gptme/gptme#6183). The steer queue is drained by that step. ACP sessions
    run their own loop and never read it.
    """
    if is_message_command(user_text):
        return False
    with SessionManager.conversation_lock(task_id):
        sessions = SessionManager.get_sessions_for_conversation(task_id)
        if not any(
            s.generating and s.generating_branch == "main" and not s.use_acp
            for s in sessions
        ):
            return False
        try:
            queue_prompt(get_logs_dir() / task_id, user_text, steer=True)
        except PromptQueueError:
            logger.warning("A2A follow-up cannot be queued; appending it instead")
            return False
        return True


def _resolve_model(chat_config: ChatConfig) -> str:
    if chat_config.model:
        return chat_config.model
    if default_model := get_default_model():
        return default_model.full
    if model := Config.from_workspace(chat_config.workspace).get_env("MODEL"):
        return model
    raise A2AError(JSONRPC_INVALID_PARAMS, "No model specified")


def _request_peer() -> str | None:
    """Report malformed trusted identity as a request error, never owner access."""
    try:
        return a2a_peers.request_peer()
    except ValueError as exc:
        raise A2AError(
            JSONRPC_INVALID_PARAMS, "Invalid or missing verified A2A identity"
        ) from exc


def _origin_marker_path(task_id: str) -> Path:
    return get_logs_dir() / task_id / A2A_ORIGIN_MARKER


def _write_origin_marker(task_id: str) -> None:
    """Mark a conversation as A2A-created so its task ID is reachable via A2A."""
    path = _origin_marker_path(task_id)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(
                {
                    "a2a_origin": True,
                    "peer_grant_id": _request_peer(),
                    "ts": datetime.now(tz=timezone.utc).isoformat(),
                }
            ),
            encoding="utf-8",
        )
    except OSError:
        logger.exception("Failed to write A2A origin marker for %s", task_id)
        raise


def _require_a2a_origin(task_id: str) -> str | None:
    """Reject task IDs for conversations not created via the A2A endpoint.

    Without this fence any valid gptme conversation ID would be readable and
    resumable through ``/api/a2a``. A2A clients should only reach the tasks they
    created, so a missing marker surfaces as TASK_NOT_FOUND.
    """
    peer = _request_peer()
    try:
        owner = a2a_peers.task_owner(task_id)
    except sqlite3.OperationalError as exc:
        # Unavailable storage is not evidence that a task does not exist.
        # Still fail closed, but do not give clients a terminal not-found result.
        raise A2AError(JSONRPC_INTERNAL_ERROR, "Task storage unavailable") from exc
    except (OSError, ValueError, sqlite3.Error):
        owner = None
        allowed = False
    else:
        allowed = peer is None or peer == owner
    if not allowed:
        raise A2AError(
            A2A_TASK_NOT_FOUND,
            "Task not found",
            reason="TASK_NOT_FOUND",
            metadata={"taskId": task_id},
        )
    return owner


def _failure_sentinel_path(task_id: str) -> Path:
    return get_logs_dir() / task_id / A2A_FAILURE_SENTINEL


def _write_failure_sentinel(task_id: str, error: BaseException) -> None:
    """Persist a task failure so GetTask can report FAILED after session GC."""
    path = _failure_sentinel_path(task_id)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(
                {
                    "error": str(error),
                    "ts": datetime.now(tz=timezone.utc).isoformat(),
                }
            ),
            encoding="utf-8",
        )
    except OSError:
        logger.exception("Failed to write A2A failure sentinel for %s", task_id)


def _read_failure_sentinel(task_id: str) -> dict[str, Any] | None:
    path = _failure_sentinel_path(task_id)
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None
    except (OSError, json.JSONDecodeError):
        logger.warning("Ignoring invalid A2A failure sentinel for %s", task_id)
        return None
    return data if isinstance(data, dict) else None


def _clear_failure_sentinel(task_id: str) -> None:
    """Remove a stale failure sentinel, e.g. when a task is resumed for retry."""
    try:
        _failure_sentinel_path(task_id).unlink()
    except FileNotFoundError:
        pass
    except OSError:
        logger.exception("Failed to clear A2A failure sentinel for %s", task_id)


def _start_task(task_id: str, session: ConversationSession) -> int:
    """Start a turn while admission is still serialized; return its event cursor."""
    logdir = get_logs_dir() / task_id
    chat_config = ChatConfig.load_or_create(logdir)
    model = _resolve_model(chat_config)
    initial_event_count = session.events_count

    started = _start_step_thread(
        conversation_id=task_id,
        session=session,
        model=model,
        workspace=chat_config.workspace,
        branch="main",
        # MVP: tool execution is not auto-confirmed. Tasks that require tools
        # return TASK_STATE_WORKING; clients should poll with GetTask.
        # Full tool execution (auto_confirm=True + waiting for the agent loop)
        # is deferred to a subsequent A2A phase.
        auto_confirm=False,
        stream=False,
        new_user_turn=True,
    )
    # Compare to False, not truthiness: test doubles often return None after
    # simulating a completed step. A real refusal is bool False — queued
    # execution, a sibling generation, or an active command. Falling through
    # would see generating=False and report the previous assistant reply as
    # this request's TASK_STATE_COMPLETED.
    if started is False:
        raise A2AError(
            JSONRPC_INTERNAL_ERROR,
            "Cannot start a new turn while tools are waiting to run "
            "or generation is in progress",
            reason="TASK_BUSY",
            metadata={"taskId": task_id},
        )

    return initial_event_count


def _blocking_timeout() -> float:
    raw = os.environ.get("GPTME_A2A_BLOCKING_TIMEOUT")
    if raw is None:
        return DEFAULT_A2A_BLOCKING_TIMEOUT
    try:
        value = float(raw)
    except ValueError:
        logger.warning(
            "Invalid GPTME_A2A_BLOCKING_TIMEOUT=%r, falling back to %.0fs",
            raw,
            DEFAULT_A2A_BLOCKING_TIMEOUT,
        )
        return DEFAULT_A2A_BLOCKING_TIMEOUT
    if math.isnan(value) or value < 0:
        logger.warning(
            "Invalid GPTME_A2A_BLOCKING_TIMEOUT=%r, falling back to %.0fs",
            raw,
            DEFAULT_A2A_BLOCKING_TIMEOUT,
        )
        return DEFAULT_A2A_BLOCKING_TIMEOUT
    return value


def _run_task_blocking(
    task_id: str,
    session: ConversationSession,
    *,
    initial_event_count: int | None = None,
) -> None:
    if initial_event_count is None:
        initial_event_count = _start_task(task_id, session)
    timeout = _blocking_timeout()
    deadline = time.monotonic() + timeout
    event_index = initial_event_count

    def handle(events: list) -> bool:
        """Return True on step_complete; raise on an error event."""
        for event in events:
            event_type = event.get("type") if isinstance(event, dict) else None
            if event_type == "step_complete":
                # step_complete fires AFTER session.generating = False, so
                # _task_from_conversation sees the correct TASK_STATE_COMPLETED.
                return True
            if event_type == "generation_complete":
                # Legacy signal: fires BEFORE session.generating = False, so
                # finalizer work (TURN_POST hooks, auto-naming) may still be
                # running. Don't return here — keep scanning this batch (and
                # polling below) for the authoritative step_complete, or for
                # session.generating to clear directly on servers that don't
                # emit step_complete at all.
                continue
            if event_type == "error":
                raise A2AError(
                    JSONRPC_INTERNAL_ERROR,
                    str(event.get("error") or "Internal error"),
                    reason="TASK_FAILED",
                    metadata={"taskId": task_id},
                )
        return False

    try:
        while time.monotonic() < deadline:
            events, event_index = session.read_events(event_index)
            if handle(events):
                return
            if not session.generating:
                # A release clears generating and publishes its error and
                # step_complete events inside one step_lock section. Taking the
                # lock makes this final read see them, so a failure that lands
                # between the read above and this check is not missed. Another
                # holder (e.g. a deferred watch wake) may stall, so wait only
                # for the time left before the deadline. Cap the wait at
                # TIMEOUT_MAX so an unlimited (inf) timeout cannot overflow.
                remaining = min(
                    max(deadline - time.monotonic(), 0.0), threading.TIMEOUT_MAX
                )
                if not session.step_lock.acquire(timeout=remaining):
                    # read_events uses its own lock, so an error posted since
                    # the first read is still visible without step_lock.
                    events, event_index = session.read_events(event_index)
                    if handle(events):
                        return
                    break
                try:
                    events, event_index = session.read_events(event_index)
                finally:
                    session.step_lock.release()
                handle(events)
                return
            # Leave event_flag to the SSE streams that share it (gptme/gptme#5148).
            session.wait_for_events(event_index, timeout=0.1)
    except Exception as exc:
        # Persist the failure so a later GetTask (after the session is GC'd)
        # can still report TASK_STATE_FAILED instead of WORKING/COMPLETED.
        _write_failure_sentinel(task_id, exc)
        raise

    logger.info("A2A SendMessage timed out waiting for task %s", task_id)
    # Return task in WORKING state so the client knows to poll with GetTask.


def _a2a_message_from_log(
    msg: Message,
    task_id: str,
    context_id: str,
    index: int,
) -> dict[str, Any]:
    role = "ROLE_AGENT" if msg.role == "assistant" else "ROLE_USER"
    return {
        "messageId": f"{task_id}-{index}",
        "taskId": task_id,
        "contextId": context_id,
        "role": role,
        "parts": [{"text": msg.content, "mediaType": "text/plain"}],
    }


def _task_from_conversation(
    task_id: str,
    *,
    history_length: int | None = None,
) -> dict[str, Any]:
    owner = _require_a2a_origin(task_id)
    try:
        manager = LogManager.load(task_id, lock=False)
    except FileNotFoundError as exc:
        raise A2AError(
            A2A_TASK_NOT_FOUND,
            "Task not found",
            reason="TASK_NOT_FOUND",
            metadata={"taskId": task_id},
        ) from exc

    context_id = task_id
    messages = [
        message
        for message in manager.log.messages
        if message.role in ("user", "assistant")
    ]
    sessions = SessionManager.get_sessions_for_conversation(task_id)
    latest_session = SessionManager.latest_step_session(task_id)
    latest_assistant_index, latest_assistant = next(
        (
            (len(messages) - 1 - i, m)
            for i, m in enumerate(reversed(messages))
            if m.role == "assistant"
        ),
        (-1, None),
    )

    failure = _read_failure_sentinel(task_id)
    if owner is not None:
        a2a_peers.reconcile_completion(task_id)
    if owner is not None and a2a_peers.task_active(task_id):
        # Includes approval waits and unknown workers after server restart.
        state = "TASK_STATE_WORKING"
    elif (
        SessionManager.conversation_generating(task_id)
        or SessionManager.command_is_active(task_id)
        or SessionManager.conversation_pending_call_cleanup(task_id)
        or any(session.pending_tools for session in sessions)
        or SessionManager.conversation_executing_current_tools(task_id)
        or SessionManager._pending_continuations.get(task_id)
    ):
        state = "TASK_STATE_WORKING"
    elif latest_session and latest_session.last_error:
        state = "TASK_STATE_FAILED"
    elif failure is not None:
        # The session that ran this task has been GC'd, but a sentinel records
        # that it failed — surface FAILED instead of COMPLETED/SUBMITTED.
        state = "TASK_STATE_FAILED"
    elif latest_assistant:
        state = "TASK_STATE_COMPLETED"
    else:
        state = "TASK_STATE_SUBMITTED"

    timestamp_source = messages[-1] if messages else None
    timestamp = (
        timestamp_source.timestamp
        if timestamp_source is not None
        else datetime.now(tz=timezone.utc)
    )

    task: dict[str, Any] = {
        "id": task_id,
        "contextId": context_id,
        "status": {
            "state": state,
            "timestamp": isoformat_with_offset(timestamp),
        },
        "metadata": {
            "conversationId": task_id,
            "provider": "gptme",
        },
    }

    if latest_assistant is not None:
        response_message = _a2a_message_from_log(
            latest_assistant, task_id, context_id, latest_assistant_index
        )
        task["status"]["message"] = response_message
        task["artifacts"] = [
            {
                "artifactId": "assistant-response",
                "name": "Assistant response",
                "parts": [
                    {"text": latest_assistant.content, "mediaType": "text/plain"}
                ],
            }
        ]

    if state == "TASK_STATE_FAILED" and failure is not None:
        error_text = str(failure.get("error") or "Task failed")
        task.setdefault("artifacts", []).append(
            {
                "artifactId": "error",
                "name": "Task error",
                "parts": [{"text": error_text, "mediaType": "text/plain"}],
            }
        )

    if history_length is None:
        history_messages = messages
    elif history_length <= 0:
        history_messages = []
    else:
        history_messages = messages[-history_length:]
    if history_messages:
        start_index = len(messages) - len(history_messages)
        task["history"] = [
            _a2a_message_from_log(message, task_id, context_id, start_index + offset)
            for offset, message in enumerate(history_messages)
        ]

    return task


def _handle_send_message(params: dict[str, Any]) -> dict[str, Any]:
    message = params.get("message")
    if not isinstance(message, dict):
        raise A2AError(JSONRPC_INVALID_PARAMS, "Invalid parameters")

    user_text = _extract_message_text(message)
    task_id = message.get("taskId")
    context_id = message.get("contextId")
    if task_id is not None and not isinstance(task_id, str):
        raise A2AError(JSONRPC_INVALID_PARAMS, "Invalid parameters")
    if context_id is not None and not isinstance(context_id, str):
        raise A2AError(JSONRPC_INVALID_PARAMS, "Invalid parameters")
    if task_id and context_id and task_id != context_id:
        raise A2AError(JSONRPC_INVALID_PARAMS, "Invalid parameters")

    if context_id and not task_id:
        raise A2AError(
            JSONRPC_INVALID_PARAMS,
            "Context-only messages are not supported; provide taskId to resume a task",
        )
    resume = bool(task_id)
    if task_id:
        _validate_task_id(task_id)
    else:
        task_id = _new_task_id()
    # Serialize admission through thread start, not the HTTP wait. Completion
    # takes this same lock, so it cannot free a freshly reacquired reservation.
    if resume:
        owner = _require_a2a_origin(task_id)
    else:
        owner = _request_peer()
        if owner is None:
            # Owner tasks also consult the ownership ledger on reads. Check
            # storage before dispatch, not after starting potentially billable
            # work whose response would then fail on an already-broken ledger.
            PeerTaskStore(get_logs_dir()).owner(task_id)
    # New IDs have no concurrent callers yet. Reject at the durable grant cap
    # before allocating process-local conversation state for an unused UUID.
    if not resume and owner is not None and not a2a_peers.reserve(task_id, owner):
        raise A2AError(
            JSONRPC_INTERNAL_ERROR,
            "Peer active-task limit reached",
            reason="PEER_TASK_LIMIT",
        )
    admission_lock = (
        SessionManager.conversation_lock(task_id)
        if owner is not None
        else nullcontext()
    )
    with admission_lock:
        if owner is not None:
            a2a_peers.reconcile_completion(task_id)
        was_active = resume and owner is not None and a2a_peers.task_active(task_id)
        sessions = SessionManager.get_sessions_for_conversation(task_id)
        if was_active and (
            not a2a_peers.known_worker(task_id)
            or not SessionManager._conversation_busy(task_id, sessions)
            and not SessionManager._pending_continuations.get(task_id)
        ):
            raise A2AError(
                JSONRPC_INTERNAL_ERROR,
                "Task completion is unknown after restart",
                reason="TASK_BUSY",
            )
        if was_active and not any(s.generating for s in sessions):
            # Approval/continuation waits belong to the registered worker, not
            # whichever viewer _append_task_message would select most recently.
            raise A2AError(
                JSONRPC_INTERNAL_ERROR,
                "Task is awaiting owner approval or continuation",
                reason="TASK_BUSY",
            )
        if (
            owner is not None
            and not was_active
            and (
                SessionManager._conversation_busy(task_id, sessions)
                or SessionManager._pending_continuations.get(task_id)
            )
        ):
            # Never acquire a peer slot for unrelated owner-driven work: there
            # is no registered peer worker whose completion could release it.
            raise A2AError(
                JSONRPC_INTERNAL_ERROR,
                "Conversation is busy with another turn",
                reason="TASK_BUSY",
            )
        if (
            resume
            and owner is not None
            and not a2a_peers.reserve(task_id, owner, reuse_active=was_active)
        ):
            raise A2AError(
                JSONRPC_INTERNAL_ERROR,
                "Peer active-task limit reached",
                reason="PEER_TASK_LIMIT",
            )
        try:
            if resume and _steer_running_turn(task_id, user_text):
                # The running turn picks the follow-up up at its next tool
                # boundary, or starts a new step for it when the turn ends.
                _clear_failure_sentinel(task_id)
                return {"task": _task_from_conversation(task_id)}
            if resume:
                _refuse_unrunnable_config(task_id)
            session = (
                _append_task_message(task_id, user_text)
                if resume
                else _create_task_conversation(task_id, user_text)
            )
            if resume:
                _clear_failure_sentinel(task_id)
                sessions = SessionManager.get_sessions_for_conversation(task_id)
                if any(s.generating for s in sessions):
                    return {"task": _task_from_conversation(task_id)}
            if owner is not None:
                a2a_peers.register_worker(task_id, session)
            event_cursor = _start_task(task_id, session)
        except Exception:
            # Never free an existing task's retained approval/unknown slot just
            # because this new HTTP attempt was refused or failed.
            if owner is not None and not was_active:
                a2a_peers.release_failed_start(task_id, owner)
            raise

    _run_task_blocking(task_id, session, initial_event_count=event_cursor)
    # Only the actual step_complete publisher can establish terminal evidence.
    # Returning here can mean HTTP timeout while a worker is still running.
    return {"task": _task_from_conversation(task_id)}


def _handle_get_task(params: dict[str, Any]) -> dict[str, Any]:
    task_id = params.get("id")
    if not isinstance(task_id, str) or not task_id.strip():
        raise A2AError(JSONRPC_INVALID_PARAMS, "Invalid parameters")
    _validate_task_id(task_id)

    history_length = params.get("historyLength")
    if history_length is not None and type(history_length) is not int:
        raise A2AError(JSONRPC_INVALID_PARAMS, "Invalid parameters")
    return {"task": _task_from_conversation(task_id, history_length=history_length)}


@a2a_api.route(A2A_RPC_PATH, methods=["POST"])
@require_auth
@api_doc(
    summary="A2A JSON-RPC endpoint",
    description="Agent2Agent JSON-RPC 2.0 endpoint (SendMessage, GetTask, ...).",
    request_body=JsonRpcRequest,
    responses={200: JsonRpcResponse},
    tags=["a2a"],
)
def a2a_rpc() -> flask.Response:
    req_json = _request_jsonrpc()
    if isinstance(req_json, A2AError):
        return _rpc_error(None, req_json)

    request_id = req_json.get("id")
    method = req_json["method"]

    try:
        params = _params_object(req_json)
        if method == "SendMessage":
            result = _handle_send_message(params)
        elif method == "GetTask":
            result = _handle_get_task(params)
        else:
            raise A2AError(JSONRPC_METHOD_NOT_FOUND, "Method not found")
    except A2AError as exc:
        return _rpc_error(request_id, exc)
    except Exception:
        logger.exception("Unhandled A2A RPC error")
        return _rpc_error(
            request_id,
            A2AError(JSONRPC_INTERNAL_ERROR, "Internal error"),
        )

    return _rpc_result(request_id, result)
