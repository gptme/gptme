"""V2 API session route handlers.

Flask Blueprint with endpoints for real-time conversation interaction:
event streaming, step execution, tool confirmation, elicitation, and interrupt.

Data models live in session_models.py; execution logic in session_step.py.
"""

import dataclasses
import functools
import logging
import math
import re
import time
import uuid
from collections.abc import Generator
from datetime import datetime, timezone

import flask
from flask import request

from ..config import ChatConfig, Config, set_config
from ..dirs import get_logs_dir
from ..hooks.server_elicit import cancel_pending as cancel_pending_elicitations
from ..hooks.server_elicit import list_pending_events as list_pending_elicitations
from ..llm.models import get_default_model, get_model
from ..logmanager import LogManager
from ..message import Message
from .api_v2_common import (
    EventType,
    _conversation_config_response,
    _execution_config_error,
    _validate_branch,
    _validate_conversation_id,
    msg2dict,
)

# Log-safe rendering of client-controlled session ids: collapse anything
# outside printable ASCII (control bytes, DEL, non-ASCII) and cap length so a
# crafted id can't flood logs or forge multi-line log entries.
_LOG_UNSAFE_RE = re.compile(r"[^\x20-\x7e]")


def _safe_session_id_for_log(session_id: str, max_len: int = 80) -> str:
    return _LOG_UNSAFE_RE.sub("?", session_id)[:max_len]


from .approval_policy import (
    APPROVAL_POLICIES,
    POLICY_ASK,
    SOURCE_TURN,
    revoke_policy_approvals,
    save_approval_policy,
    session_policy_allows,
)
from .auth import require_auth
from .constants import DEFAULT_FALLBACK_MODEL
from .metrics import sse_connection_close, sse_connection_open
from .openapi_docs import (
    CONVERSATION_ID_PARAM,
    ApprovalPolicyRequest,
    ElicitRespondRequest,
    ErrorResponse,
    InterruptRequest,
    StatusResponse,
    StepRequest,
    ToolConfirmRequest,
    TranscriptRequest,
    TranscriptResponse,
    api_doc,
)

# Re-export public symbols so existing imports (e.g. ``from .api_v2_sessions
# import SessionManager``) continue to work without changes.
from .risk_approval import approval_fields, assess_tool_risk
from .session_cwd import start_cwd
from .session_models import (
    ConversationSession,
    SessionManager,
    ToolExecution,
    ToolStatus,
)
from .session_step import (  # noqa: F401
    _append_and_notify,
    _append_steer_prompts,
    _close_revoked_calls,
    _continue_after_tools,
    _get_use_acp_default,
    _repair_dangling_calls,
    _run_health_check,
    _start_acp_step_thread,
    _start_step_thread,
    close_acp_runtime_bg,
    resolve_hook_confirmation,
    resolve_hook_elicitation,
    start_session_health_monitor,
    start_tool_execution,
    stop_session_health_monitor,
)
from .voice_transcript import parse_voice_turn, with_tool_call

logger = logging.getLogger(__name__)


def _get_request_json_object() -> dict | tuple[flask.Response, int]:
    """Return request JSON as an object or a 400 error response.

    Session endpoints expect JSON objects. Arrays/strings/numbers would make
    later `.get()` access crash with AttributeError and return 500s. When the
    client sends a non-empty malformed JSON body, surface a structured 400 here
    instead of falling through to misleading "field is required" errors.
    """
    req_json = request.get_json(silent=True)
    if req_json is None:
        if request.get_data(cache=True):
            return flask.jsonify({"error": "Malformed JSON in request body"}), 400
        return {}
    if not isinstance(req_json, dict):
        return flask.jsonify({"error": "JSON body must be an object"}), 400
    return req_json


def _get_required_string_field(
    req_json: dict, field: str
) -> str | tuple[flask.Response, int]:
    """Return a required non-empty string field or a 400 response."""
    value = req_json.get(field)
    if value is None:
        return flask.jsonify({"error": f"{field} is required"}), 400
    if not isinstance(value, str):
        return flask.jsonify({"error": f"{field} must be a string"}), 400
    stripped = value.strip()
    if not stripped:
        return flask.jsonify({"error": f"{field} is required"}), 400
    return stripped


def _get_optional_string_field(
    req_json: dict, field: str
) -> str | None | tuple[flask.Response, int]:
    """Return an optional string field or a 400 response.

    Rejects whitespace-only values with a 400 error, matching the
    behavior of _get_required_string_field, to prevent misleading
    404 errors when whitespace-only strings pass truthiness checks.
    """
    value = req_json.get(field)
    if value is None:
        return None
    if not isinstance(value, str):
        return flask.jsonify({"error": f"{field} must be a string"}), 400
    stripped = value.strip()
    if not stripped:
        return flask.jsonify({"error": f"{field} must be a non-empty string"}), 400
    return stripped


def _parse_finite_float_in_range(value: object, lo: float, hi: float) -> float | None:
    """Parse a finite float in [lo, hi], or None if invalid.

    JSON integers larger than ``sys.float_info.max`` raise OverflowError
    from ``float()`` / ``math.isfinite``; treat those as invalid so the
    API returns 400 instead of an unhandled 500.
    """
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        return None
    try:
        parsed = float(value)
    except OverflowError:
        return None
    if not math.isfinite(parsed) or parsed < lo or parsed > hi:
        return None
    return parsed


# Re-export step-level symbols that other modules may import from here.
# This preserves backward compatibility after the split.
__all__ = [
    # Models
    "ToolStatus",
    "ToolExecution",
    "ConversationSession",
    "SessionManager",
    # Step execution
    "start_session_health_monitor",
    "stop_session_health_monitor",
    "close_acp_runtime_bg",
    "start_tool_execution",
    # Blueprint
    "sessions_api",
]


# API Endpoints
# ------------

sessions_api = flask.Blueprint("sessions_api", __name__)


@sessions_api.route("/api/v2/conversations/<string:conversation_id>/events")
@require_auth
@api_doc(
    summary="Subscribe to conversation events (V2)",
    description="Subscribe to real-time conversation events via Server-Sent Events stream",
    responses={200: None, 404: ErrorResponse},
    parameters=[
        {
            "name": "conversation_id",
            "in": "path",
            "required": True,
            "schema": {"type": "string"},
            "description": "Conversation ID",
        },
        {
            "name": "session_id",
            "in": "query",
            "required": False,
            "schema": {"type": "string"},
            "description": (
                "Session ID to resume. If omitted, unknown (e.g. after a server"
                " restart), or evicted, a fresh session is created and its ID is"
                " sent in the `connected` event. A known ID belonging to a"
                " different conversation returns 403."
            ),
        },
        {
            "name": "cursor",
            "in": "query",
            "required": False,
            "schema": {"type": "string"},
            "description": (
                "Last event_cursor received on this session. Retained events are"
                " replayed before the connected snapshot, which reports whether"
                " replay succeeded in resumed. Send an empty cursor on the first"
                " subscription to opt in to gap detection."
            ),
        },
    ],
    tags=["sessions"],
)
def api_conversation_events(conversation_id: str):
    """Subscribe to conversation events."""
    if error := _validate_conversation_id(conversation_id):
        return error
    # Validate conversation exists before creating a session
    try:
        LogManager.load(conversation_id, lock=False)
    except FileNotFoundError:
        return flask.jsonify(
            {"error": f"Conversation not found: {conversation_id}"}
        ), 404
    session_id = request.args.get("session_id")
    session_obj = SessionManager.get_session(session_id) if session_id else None
    if session_obj is None:
        # Create a new session if none was provided, or if the requested one is
        # gone (server restart, eviction). Sessions are in-memory, so a client
        # resuming after a restart always holds a stale ID; answering 404 made
        # every reconnect fail until the client gave up. The fresh session ID is
        # returned in the `connected` event, which the client adopts.
        if session_id:
            # session_id is client-controlled; bound it so oversized or
            # control-byte values can't flood logs or forge log entries.
            logger.info(
                "Session %s not found for conversation %s, creating a new one",
                _safe_session_id_for_log(session_id),
                conversation_id,
            )
        session = SessionManager.create_session(conversation_id)
    else:
        if session_obj.conversation_id != conversation_id:
            return flask.jsonify(
                {
                    "error": f"Session {session_id} does not belong to conversation {conversation_id}"
                }
            ), 403
        session = session_obj

    cursor = request.args.get("cursor")

    # Generate event stream
    def generate_events() -> Generator[str, None, None]:
        nonlocal session
        client_id = str(uuid.uuid4())
        sse_connection_open()
        try:
            # Add this client to the session atomically with idle eviction. If
            # the session was evicted since the lookup above, this swaps in a
            # fresh one, whose ID the `connected` event then announces.
            session = SessionManager.attach_client(session, client_id)

            # Snapshot the same conversation-wide state that live events expose.
            # Capture the cursor BEFORE yielding: execution can finish while the
            # client consumes connected/ping, and those events must not be lost.
            # Identify the latest saved prompt so reconnect cannot recover an
            # older owner when a peer submitted a newer prompt during an outage.
            with SessionManager.conversation_lock(conversation_id):
                last_event_index = session.events_count
                replay: list[EventType] = []
                resumed = False
                cursor_session, _, cursor_index = (cursor or "").partition(":")
                if (
                    cursor_session == session.id
                    and cursor_index.isascii()
                    and cursor_index.isdecimal()
                    and len(cursor_index) <= 20
                ):
                    requested_index = int(cursor_index)
                    retained, last_event_index = session.read_events(requested_index)
                    # The batch's actual start differs if the cursor was trimmed
                    # or points past the end. A suffix alone cannot fill that gap.
                    resumed = last_event_index - len(retained) == requested_index
                    if resumed:
                        replay = retained
                manager = LogManager.load(conversation_id, lock=False)
                latest_user = next(
                    (
                        msg
                        for msg in reversed(manager.log.messages)
                        if msg.role == "user"
                    ),
                    None,
                )
                connected_event = {
                    "type": "connected",
                    "session_id": session.id,
                    "event_cursor": f"{session.id}:{last_event_index}",
                    "resumed": resumed,
                    "generating": SessionManager.conversation_generating(
                        conversation_id
                    ),
                    "last_error": session.last_error,
                    "latest_user_timestamp": (
                        latest_user.timestamp.isoformat() if latest_user else None
                    ),
                    "pending_tools": [
                        te.to_pending_dict()
                        for owner in SessionManager.get_sessions_for_conversation(
                            conversation_id
                        )
                        for te in list(owner.pending_tools.values())
                        if te.status == ToolStatus.PENDING
                    ],
                    # Which tools are running right now, so a viewer can tell a
                    # completion it missed from a sibling that is still going.
                    "executing_tools": SessionManager.conversation_executing_tool_ids(
                        conversation_id
                    ),
                    # elicit_pending is emitted once; replay unanswered ones.
                    "pending_elicitations": list_pending_elicitations(conversation_id),
                }
            # Replay before the authoritative tool/generation snapshot so
            # older state transitions cannot overwrite the current state.
            for index, event in enumerate(replay, last_event_index - len(replay) + 1):
                yield _encode_stream_event(session.id, index, event)
            yield f"data: {flask.json.dumps(connected_event)}\n\n"

            # Send immediate ping to ensure connection is established right away
            yield f"data: {flask.json.dumps({'type': 'ping'})}\n\n"

            while True:
                # End the stream if the session was evicted (idle sweep or stuck
                # generation). Its events no longer arrive, so keeping the
                # stream open would strand the client on an ID `/step` rejects;
                # closing lets it reconnect and attach to a fresh session.
                if SessionManager.get_session(session.id) is not session:
                    break

                # Check if there are new events
                # Atomic read: batch and next index come from one lock hold, so a
                # concurrent trim can't desync them.
                new_events, next_event_index = session.read_events(last_event_index)
                batch_start = next_event_index - len(new_events)
                if cursor is not None and batch_start != last_event_index:
                    # A cursor-aware reader fell behind the buffer. Reconnect
                    # from the last delivered cursor to recover the snapshot.
                    break
                for index, event in enumerate(new_events, batch_start + 1):
                    yield _encode_stream_event(session.id, index, event)
                last_event_index = next_event_index

                # Wait a bit before checking again
                yield f"data: {flask.json.dumps({'type': 'ping'})}\n\n"

                # Clear before waiting to avoid race: if an event arrives between
                # wait() returning and clear(), the signal would be lost, delaying
                # delivery by up to one full timeout interval.
                session.event_flag.clear()

                # Re-check after clearing: events may have arrived between the
                # check above and the clear(), which would otherwise delay
                # delivery by up to the full wait timeout.
                if last_event_index < session.events_count:
                    continue

                session.event_flag.wait(timeout=15)

        except GeneratorExit:
            raise
        finally:
            sse_connection_close()
            if session:
                session.clients.discard(client_id)
                if not session.clients:
                    # If no clients are connected, mark the session for cleanup
                    session.active = False

    return flask.Response(
        generate_events(),
        mimetype="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",  # Disable buffering in nginx
        },
    )


def _encode_stream_event(session_id: str, index: int, event: EventType) -> str:
    data = {**event, "event_cursor": f"{session_id}:{index}"}
    return f"data: {flask.json.dumps(data)}\n\n"


def _publish_tool_state(conversation_id: str) -> None:
    """Publish the authoritative approval snapshot to every live viewer.

    A viewer that never made the request that changed the batch (another
    client's Skip, for example) has no HTTP response to reconcile from, so the
    snapshot has to reach the shared stream. Materializing the tool values
    matters: tool registration mutates ``pending_tools`` without this lock.
    """
    with SessionManager.conversation_lock(conversation_id):
        sessions = SessionManager.get_sessions_for_conversation(conversation_id)
        SessionManager.add_event(
            conversation_id,
            {
                "type": "tool_state",
                "generating": SessionManager._conversation_busy(
                    conversation_id, sessions
                ),
                "pending_tools": [
                    tool.to_pending_dict()
                    for owner in sessions
                    for tool in list(owner.pending_tools.values())
                    if tool.status == ToolStatus.PENDING
                    and not tool.auto_confirm
                    and tool.tool_id not in owner.handled_tools
                ],
                "executing_tools": SessionManager.conversation_executing_tool_ids(
                    conversation_id
                ),
            },
        )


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
            owner.remember_handled_tool(tool_id)
            discarded = True
    return discarded


@sessions_api.route(
    "/api/v2/conversations/<string:conversation_id>/events/refresh", methods=["POST"]
)
@require_auth
@api_doc(
    summary="Refresh approval state on the live stream (V2)",
    description="Queue a tool_state snapshot without replacing the event stream or its cursor.",
    responses={200: StatusResponse, 400: ErrorResponse, 404: ErrorResponse},
    parameters=[CONVERSATION_ID_PARAM],
    tags=["sessions"],
)
def api_conversation_refresh_events(conversation_id: str):
    """Queue an authoritative tool snapshot without interrupting live delivery."""
    if error := _validate_conversation_id(conversation_id):
        return error
    try:
        LogManager.load(conversation_id, lock=False)
    except FileNotFoundError:
        return flask.jsonify({"error": "Conversation not found"}), 404
    # Capture and publish under the same lock as tool claims and interrupts.
    # The existing stream delivers prior results, this snapshot, and subsequent
    # changes in order; a replacement stream would lose events in its gap.
    _publish_tool_state(conversation_id)
    return flask.jsonify({"status": "queued"})


@sessions_api.route(
    "/api/v2/conversations/<string:conversation_id>/step", methods=["POST"]
)
@require_auth
@api_doc(
    summary="Take conversation step (V2)",
    description="Take a step in the conversation - generate a response or continue after tool execution",
    request_body=StepRequest,
    responses={
        200: StatusResponse,
        400: ErrorResponse,
        404: ErrorResponse,
        409: ErrorResponse,
        500: ErrorResponse,
    },
    parameters=[
        {
            "name": "conversation_id",
            "in": "path",
            "required": True,
            "schema": {"type": "string"},
            "description": "Conversation ID",
        }
    ],
    tags=["sessions"],
)
def api_conversation_step(conversation_id: str):
    """Take a step in the conversation - generate a response or continue after tool execution."""
    if error := _validate_conversation_id(conversation_id):
        return error
    req_json = _get_request_json_object()
    if not isinstance(req_json, dict):
        return req_json
    session_id = _get_required_string_field(req_json, "session_id")
    if not isinstance(session_id, str):
        return session_id

    session = SessionManager.get_session(session_id)
    if session is None:
        return flask.jsonify({"error": f"Session not found: {session_id}"}), 404
    # Validate conversation exists before checking ownership: a nonexistent URL
    # conversation should return 404, not 403 (mismatch is ambiguous until we
    # know both sides exist).
    try:
        LogManager.load(conversation_id, lock=False)
    except FileNotFoundError:
        return flask.jsonify(
            {"error": f"Conversation not found: {conversation_id}"}
        ), 404
    if session.conversation_id != conversation_id:
        return flask.jsonify(
            {
                "error": f"Session {session_id} does not belong to conversation {conversation_id}"
            }
        ), 403

    logdir = get_logs_dir() / conversation_id

    model = req_json.get("model")
    if model is not None and not isinstance(model, str):
        return flask.jsonify({"error": "model must be a string"}), 400

    max_tokens = req_json.get("max_tokens")
    if max_tokens is not None and (
        not isinstance(max_tokens, int)
        or isinstance(max_tokens, bool)
        or max_tokens <= 0
    ):
        return flask.jsonify({"error": "max_tokens must be a positive integer"}), 400

    temperature = req_json.get("temperature")
    if temperature is not None:
        parsed_temperature = _parse_finite_float_in_range(temperature, 0.0, 2.0)
        if parsed_temperature is None:
            return flask.jsonify(
                {"error": "temperature must be a finite float in [0.0, 2.0]"}
            ), 400
        temperature = parsed_temperature

    top_p = req_json.get("top_p")
    if top_p is not None:
        parsed_top_p = _parse_finite_float_in_range(top_p, 0.0, 1.0)
        if parsed_top_p is None:
            return flask.jsonify(
                {"error": "top_p must be a finite float in [0.0, 1.0]"}
            ), 400
        top_p = parsed_top_p

    if "stream" in req_json:
        stream = req_json["stream"]
        if not isinstance(stream, bool):
            return (
                flask.jsonify(
                    {
                        "error": "Invalid 'stream' value",
                        "message": "'stream' must be a boolean",
                    }
                ),
                400,
            )
    else:
        stream = None

    # ACP opt-in: sticky once enabled for a session.
    # Default can be set server-wide via GPTME_USE_ACP_DEFAULT=true env var.
    # Validate type explicitly to avoid truthy string surprises (e.g. "false").
    _acp_default = _get_use_acp_default()
    use_acp = req_json.get("use_acp", _acp_default)
    if not isinstance(use_acp, bool):
        return (
            flask.jsonify(
                {
                    "error": "Invalid 'use_acp' value",
                    "message": "'use_acp' must be a boolean",
                }
            ),
            400,
        )

    # ACP runs the agent in a subprocess that doesn't see the server's --tools
    # allowlist, so it can't be offered on a restricted server.
    if flask.current_app.config.get("SERVER_TOOL_ALLOWLIST") is not None:
        if req_json.get("use_acp") is True:
            return (
                flask.jsonify(
                    {
                        "error": "use_acp is not available with a server --tools allowlist"
                    }
                ),
                403,
            )
        use_acp = False

    # Validate auto_confirm type explicitly (bool OR int).
    # Reject strings/floats/etc. to avoid accidental truthy coercion.
    auto_confirm = req_json.get("auto_confirm", False)
    if type(auto_confirm) not in (bool, int):
        return (
            flask.jsonify(
                {
                    "error": "Invalid 'auto_confirm' value",
                    "message": "'auto_confirm' must be a boolean or integer",
                }
            ),
            400,
        )

    branch = req_json.get("branch", "main")
    if error := _validate_branch(branch):
        return error

    # Reserve generation and capture config in the same critical section as
    # config PATCH. A PATCH completed before this acquisition must affect the
    # worker; one arriving afterward sees generating=True and returns 409.
    with SessionManager.conversation_lock(conversation_id), session.step_lock:
        if (
            SessionManager.conversation_generating(conversation_id)
            or SessionManager.command_is_active(conversation_id)
            or SessionManager.conversation_executing_current_tools(conversation_id)
        ):
            return flask.jsonify({"error": "Generation already in progress"}), 409
        if SessionManager.conversation_pending_call_cleanup(conversation_id):
            return flask.jsonify(
                {
                    "error": "Tool-call cleanup is pending; retry interrupt before stepping"
                }
            ), 409
        if _has_queued_execution(conversation_id):
            return flask.jsonify(
                {"error": "Cannot step while tools are waiting to run"}
            ), 409
        chat_config = ChatConfig.load_or_create(logdir)
        if error := _execution_config_error(chat_config):
            return error
        effort_provided = req_json.get("reasoning_effort") is not None
        if effort_provided:
            try:
                effort_config = ChatConfig.from_dict(
                    {"chat": {"reasoning_effort": req_json["reasoning_effort"]}}
                )
            except ValueError as exc:
                return flask.jsonify({"error": str(exc)}), 400
            chat_config.reasoning_effort = effort_config.reasoning_effort or ""
        model_changed = bool(model) and model != chat_config.model
        effort_reset = False
        if (use_acp or session.use_acp) and chat_config.reasoning_effort:
            # Only an explicit selection conflicts with the transport. An
            # inherited effort is left saved for clients on other transports
            # (validation below still clears it if the new model cannot carry it).
            if effort_provided:
                return flask.jsonify(
                    {
                        "error": "Reasoning effort selection is not supported by the ACP transport; select Default."
                    }
                ), 400
        effective_model = model or chat_config.model
        if not effective_model:
            default = get_default_model()
            effective_model = default.full if default else None
        if not effective_model:
            effective_model = Config.from_workspace(
                workspace=chat_config.workspace
            ).get_env("MODEL")
        if not effective_model and not (use_acp or session.use_acp):
            return flask.jsonify(
                {"error": "No model specified and no default model set"}
            ), 400
        if effective_model:
            from ..llm.models.effort import validate_reasoning_effort

            # Resolve the model first: an unresolvable model is a request error that
            # an effort reset cannot fix, so it must not be swallowed by the reset path.
            # Same check as config PATCH (gptme/gptme#5187): get_model accepts
            # unknown providers, so an unroutable model would be saved and fail
            # every later step (gptme/gptme#6193). Run it on the effective model,
            # not only a changed one, so an already-stored bad model gets a 400
            # too. Imported lazily: api_v2 imports this module.
            from .api_v2 import _validate_conversation_model

            # ACP sessions may inherit a server-default model the ACP subprocess
            # never uses, so only validate strictly when the step or conversation
            # pins a model, or the step is non-ACP (same gating as the effort reset).
            try:
                # get_model first: its error (e.g. a custom provider without a
                # default_model) is more specific than the validator's.
                resolved_model = get_model(effective_model)
                if not (use_acp or session.use_acp) or model or chat_config.model:
                    _validate_conversation_model(effective_model)
            except ValueError as exc:
                return flask.jsonify({"error": str(exc)}), 400
            try:
                validate_reasoning_effort(resolved_model, chat_config.reasoning_effort)
            except ValueError as exc:
                # An explicit selection is always validated strictly. An inherited
                # one is cleared when it is unrepresentable for the resolved model,
                # so clients that never set it are not stuck on a 400.
                if effort_provided:
                    return flask.jsonify({"error": str(exc)}), 400
                # ACP does not consume the conversation's reasoning effort: the
                # transport never receives chat_config.reasoning_effort. So an
                # inherited effort the server-default model cannot represent is
                # not a reason to clear the conversation-wide setting here.
                # Clear only when the step or the conversation pins a model (or
                # the step is non-ACP), where the saved effort would be invalid
                # for the model that actually runs.
                if not (use_acp or session.use_acp) or model or chat_config.model:
                    chat_config.reasoning_effort = ""
                    effort_reset = True
        changed_fields = []
        if model_changed:
            chat_config.model = model
            changed_fields.append("model")
        if effort_provided or effort_reset:
            changed_fields.append("reasoning_effort")
        if changed_fields:
            chat_config.save()
            SessionManager.add_event(
                conversation_id,
                {
                    "type": "config_changed",
                    "config": _conversation_config_response(
                        chat_config, conversation_id
                    ),
                    "changed_fields": changed_fields,
                },
            )
        if stream is None:
            stream = chat_config.stream
        # Check bool first: bool is a subclass of int.
        if type(auto_confirm) is bool:
            session.auto_confirm_count = 1 if auto_confirm else -1
        else:
            session.auto_confirm_count = auto_confirm
        auto_confirm_enabled = session.auto_confirm_count > 0
        if use_acp and not session.use_acp:
            from .acp_session_runtime import AcpSessionRuntime

            session.use_acp = True
            session.acp_runtime = AcpSessionRuntime(workspace=chat_config.workspace)
            session.acp_send_history = True
        # Only now that the request is valid: a rejected step keeps approvals.
        superseded = _discard_pending_approvals(conversation_id)
        session.generating = True
        session.generating_branch = branch
        session.generating_since = datetime.now(tz=timezone.utc)
        # Claim a new generation epoch before dispatch. If later setup fails,
        # finally rolls it back so an existing worker retains its ownership.
        previous_interrupts = SessionManager.clear_interrupted(conversation_id)
        previous_shell_wake_holds = SessionManager.release_shell_wake_hold(
            conversation_id
        )
        session.step_seq += 1
        step_seq = session.step_seq
        SessionManager.clear_pending_continuations(conversation_id, branch=branch)
        if superseded:
            _publish_tool_state(conversation_id)

    # Wrap setup in try/finally so any unexpected exception (get_default_model,
    # config I/O, etc.) resets the flag rather than leaving the session
    # permanently stuck in "generating" state.
    _step_dispatched = False
    try:
        default_model = get_default_model()

        # Explicit model/effort changes were saved together under the reservation lock.
        if not model:
            model = chat_config.model
        if not model and default_model:
            model = default_model.full
        if not model:
            # Try to get from environment/config as last resort
            config = Config.from_workspace(workspace=chat_config.workspace)
            model = config.get_env("MODEL")
        if not model and not session.use_acp:
            # In ACP mode the subprocess manages its own model; skip this check
            return flask.jsonify(
                {
                    "error": "No model specified and no default model set",
                    "message": (
                        "Please specify a model in one of the following ways:\n"
                        "1. Include 'model' in the request JSON\n"
                        "2. Set MODEL environment variable when starting the server\n"
                        "3. Use --model flag when starting the server (gptme-server serve --model <model>)\n"
                        "4. Configure model in workspace chat config"
                    ),
                    "example_models": [
                        DEFAULT_FALLBACK_MODEL,
                        "openai/gpt-4",
                        "openai/gpt-4o-mini",
                    ],
                }
            ), 400

        # Snapshot acp_runtime to avoid TOCTOU races: concurrent cleanup threads
        # (e.g. _cleanup_stale_acp_sessions) can set session.acp_runtime = None
        # between the check and the use.
        acp_runtime = session.acp_runtime if session.use_acp else None

        # If ACP mode is active, keep session runtime model aligned with the
        # resolved request/config/default model whenever available.
        if acp_runtime is not None and model:
            acp_runtime.model = model

        # Snapshot absolute event count before starting, so we can detect new events below
        initial_event_count = session.events_count

        # Route through ACP subprocess if the session has opted in
        if acp_runtime is not None:
            _start_acp_step_thread(
                conversation_id=conversation_id,
                session=session,
                workspace=chat_config.workspace,
                reserved=True,
                step_seq=step_seq,
                max_tokens=max_tokens,
                temperature=temperature,
                top_p=top_p,
            )
        else:
            # model should be non-None here: the `if not model and not session.use_acp`
            # check above returns 400 for non-ACP sessions with no model.
            # Use explicit check instead of assert (which python -O disables).
            if model is None:
                return flask.jsonify(
                    {"error": "Model is required for non-ACP sessions"}
                ), 400
            # Start step execution in a background thread
            # Model will be set in the worker thread by step()
            _start_step_thread(
                conversation_id=conversation_id,
                session=session,
                model=model,
                workspace=chat_config.workspace,
                branch=branch,
                auto_confirm=auto_confirm_enabled,
                stream=stream,
                reserved=True,
                step_seq=step_seq,
                max_tokens=max_tokens,
                temperature=temperature,
                top_p=top_p,
            )
        _step_dispatched = True
    finally:
        if not _step_dispatched:
            with SessionManager.conversation_lock(conversation_id), session.step_lock:
                if session.step_seq == step_seq:
                    session.step_seq -= 1
                    for held, was_interrupted in previous_interrupts:
                        held.interrupted = was_interrupted
                    for held, was_held in previous_shell_wake_holds:
                        held.shell_wake_stopped = was_held
                    session.generating = False
                    session.generating_since = None

    # Wait briefly for early errors (bad model, auth failure, empty messages, etc.)
    # so we can return them in the HTTP response instead of swallowing silently.
    # We poll the session events for up to 5 seconds, looking for either
    # a "generation_progress" event (success) or an "error" event (failure).
    _STARTUP_TIMEOUT = 5.0
    _POLL_INTERVAL = 0.1
    deadline = time.monotonic() + _STARTUP_TIMEOUT
    while time.monotonic() < deadline:
        # Check new events since we started
        new_events, next_event_index = session.read_events(initial_event_count)
        for event in new_events:
            event_type = event.get("type") if isinstance(event, dict) else None
            if event_type == "error":
                return flask.jsonify(
                    {
                        "status": "error",
                        "error": event.get("error", "Unknown error"),
                        "session_id": session_id,
                    }
                ), 500
            if event_type == "generation_progress":
                # First token received — LLM call succeeded
                return flask.jsonify(
                    {
                        "status": "ok",
                        "message": "Step started",
                        "session_id": session_id,
                    }
                )
        # Don't clear event_flag here: SSE streams share it, and clearing it
        # can delay their next event by up to 15 s (gptme/gptme#5148).
        session.wait_for_events(next_event_index, timeout=_POLL_INTERVAL)

    # Timeout without error or token — generation is slow but not failed
    return flask.jsonify(
        {"status": "ok", "message": "Step started", "session_id": session_id}
    )


@sessions_api.route(
    "/api/v2/conversations/<string:conversation_id>/approval-policy",
    methods=["PUT"],
)
@require_auth
@api_doc(
    summary="Set saved tool approval policy",
    description=(
        "Save the conversation's tool approval policy: `session` approves "
        "ordinary tool confirmations on every later turn, across reconnects "
        "and restarts, until revoked; `ask` revokes it. Allowed during "
        "generation: a revocation returns queued policy-approved tools that "
        "have not started to manual confirmation. A running tool is not "
        "cancelled. Per-request `auto_confirm` and tool `auto` counts remain "
        "ephemeral turn grants and never change this policy."
    ),
    request_body=ApprovalPolicyRequest,
    responses={200: StatusResponse, 400: ErrorResponse, 404: ErrorResponse},
    parameters=[CONVERSATION_ID_PARAM],
    tags=["sessions"],
)
def api_conversation_approval_policy(conversation_id: str):
    """Save or revoke the conversation's session-wide tool approval."""
    if error := _validate_conversation_id(conversation_id):
        return error
    req_json = request.get_json(silent=True)
    if not isinstance(req_json, dict):
        return flask.jsonify({"error": "JSON body must be an object"}), 400
    policy = req_json.get("policy")
    if not isinstance(policy, str) or policy not in APPROVAL_POLICIES:
        return (
            flask.jsonify(
                {"error": "policy must be one of: " + ", ".join(APPROVAL_POLICIES)}
            ),
            400,
        )

    logdir = get_logs_dir() / conversation_id
    # Reject missing conversations before allocating a persistent lock entry.
    if not (logdir / "conversation.jsonl").is_file():
        return (
            flask.jsonify({"error": f"Conversation not found: {conversation_id}"}),
            404,
        )
    with SessionManager.conversation_lock(conversation_id):
        # Check under the lock: a DELETE that wins it removes the folder.
        if not (logdir / "conversation.jsonl").is_file():
            return (
                flask.jsonify({"error": f"Conversation not found: {conversation_id}"}),
                404,
            )
        # The grant lives in a server-owned record, never in config.toml,
        # which a tool in the default @log workspace can write.
        save_approval_policy(conversation_id, policy)
        chat_config = ChatConfig.from_logdir(logdir, create_workspace=False)
        revoked = (
            revoke_policy_approvals(conversation_id) if policy == POLICY_ASK else []
        )
        SessionManager.add_event(
            conversation_id,
            {
                "type": "config_changed",
                "config": _conversation_config_response(chat_config, conversation_id),
                "changed_fields": ["approval_policy"],
            },
        )
    if revoked:
        # Revoked tools now need a human decision; show them to every viewer.
        _publish_tool_state(conversation_id)
    return flask.jsonify(
        {
            "status": "ok",
            "approval_policy": policy,
            "revoked_tools": [tool.tool_id for tool in revoked],
        }
    )


@sessions_api.route(
    "/api/v2/conversations/<string:conversation_id>/tool/confirm", methods=["POST"]
)
@require_auth
@api_doc(
    summary="Confirm tool execution (V2)",
    description="Confirm, edit, skip, or auto-confirm a pending tool execution. "
    "session_id is optional and validates the viewer's conversation; tools are resolved across that conversation.",
    request_body=ToolConfirmRequest,
    responses={
        200: StatusResponse,
        400: ErrorResponse,
        404: ErrorResponse,
        409: ErrorResponse,
    },
    parameters=[CONVERSATION_ID_PARAM],
    tags=["sessions"],
)
def api_conversation_tool_confirm(conversation_id: str):
    """Confirm or modify a tool execution.

    session_id identifies the viewing client, not necessarily the tool owner.
    Validate its conversation before resolving the tool across that conversation.
    Recent duplicate approvals are acknowledged without scheduling another worker.
    """
    if error := _validate_conversation_id(conversation_id):
        return error

    req_json = _get_request_json_object()
    if not isinstance(req_json, dict):
        return req_json
    session_id = _get_optional_string_field(req_json, "session_id")
    if isinstance(session_id, tuple):
        return session_id
    tool_id = _get_required_string_field(req_json, "tool_id")
    if not isinstance(tool_id, str):
        return tool_id
    action = _get_required_string_field(req_json, "action")
    if not isinstance(action, str):
        return action
    if action not in {"confirm", "edit", "skip", "auto"}:
        return flask.jsonify({"error": f"Unknown action: {action}"}), 400

    session: ConversationSession | None = None

    if session_id:
        # A viewer session must belong to this conversation, even when another
        # session owns the pending tool.
        session = SessionManager.get_session(session_id)
        if session is None:
            return flask.jsonify({"error": f"Session not found: {session_id}"}), 404
        # Validate conversation exists before checking ownership (same as step).
        try:
            LogManager.load(conversation_id, lock=False)
        except FileNotFoundError:
            return flask.jsonify(
                {"error": f"Conversation not found: {conversation_id}"}
            ), 404
        if session.conversation_id != conversation_id:
            return flask.jsonify(
                {
                    "error": f"Session {session_id} does not belong to conversation {conversation_id}"
                }
            ), 403

    with SessionManager.conversation_lock(conversation_id):
        session = None
        for candidate in SessionManager.get_sessions_for_conversation(conversation_id):
            if (
                tool_id in candidate.handled_tools
                or tool_id in candidate._executing_tools
            ):
                return flask.jsonify(
                    {"status": "ok", "message": "Tool already handled"}
                )
            if tool_id in candidate.pending_tools:
                session = candidate
        tool_exec = session.pending_tools.get(tool_id) if session else None
        if session is None or tool_exec is None:
            return flask.jsonify({"error": f"Tool not found: {tool_id}"}), 404

    # Native tool calls carry their arguments in kwargs, and tools read kwargs
    # before content: replacing content would report success and then run the
    # original, unedited call. Refuse before resolving any hook confirmation.
    if action == "edit" and tool_exec.tooluse.kwargs is not None:
        return flask.jsonify(
            {
                "error": "edit is not supported for native tool calls; skip the call instead"
            }
        ), 400

    logdir = get_logs_dir() / conversation_id

    # Validate before accepting the approval. Serialize manual approvals with
    # server auto-confirm's atomic pop; only the first request schedules work.
    if action == "edit":
        content = req_json.get("content")
        if not content or not isinstance(content, str):
            return flask.jsonify(
                {"error": "content must be a non-empty string for edit action"}
            ), 400
    if action == "auto":
        count = req_json.get("count", 1)
        if not isinstance(count, int) or isinstance(count, bool) or count <= 0:
            return flask.jsonify({"error": "count must be a positive integer"}), 400
    if action != "skip":
        with SessionManager.conversation_lock(conversation_id):
            if tool_id in session.handled_tools or tool_id in session._executing_tools:
                return flask.jsonify(
                    {"status": "ok", "message": "Tool already handled"}
                )
            if tool_id not in session.pending_tools:
                return flask.jsonify({"error": f"Tool not found: {tool_id}"}), 404
            chat_config = ChatConfig.load_or_create(logdir)
            if error := _execution_config_error(chat_config):
                return error
            default_model = get_default_model()
            model = chat_config.model or (
                default_model.full if default_model else "anthropic"
            )
            tooluse = dataclasses.replace(tool_exec.tooluse, _human_approved=True)
            if action == "edit":
                tooluse = dataclasses.replace(tooluse, content=req_json["content"])
            if action == "auto":
                session.auto_confirm_count = count
            session.remember_handled_tool(tool_id)
            try:
                resolve_hook_confirmation(tool_id, action, req_json.get("content"))
                start_tool_execution(
                    conversation_id,
                    session,
                    tool_id,
                    tooluse,
                    model,
                    chat_config,
                    branch=tool_exec.branch,
                    max_tokens=tool_exec.max_tokens,
                    temperature=tool_exec.temperature,
                    top_p=tool_exec.top_p,
                )
            except Exception:
                # Dispatch failed before the worker could claim the pending call.
                session.handled_tools.pop(tool_id, None)
                raise
        return flask.jsonify({"status": "ok", "message": f"Tool {action}ed"})

    if action == "skip":
        continuation_dispatched = False
        writer_pinned = False
        # Reserve the continuation before consuming any tool or hook state. A
        # concurrent /step may already own the reservation; then the pending tool
        # stays untouched so the client can retry.
        with SessionManager.conversation_lock(conversation_id), session.step_lock:
            if tool_id in session.handled_tools or tool_id in session._executing_tools:
                return flask.jsonify(
                    {"status": "ok", "message": "Tool already handled"}
                )
            current_tool = session.pending_tools.get(tool_id)
            if current_tool is None:
                return flask.jsonify({"error": f"Tool not found: {tool_id}"}), 404
            # Check all sessions for the conversation (not just this one) —
            # another client's session may be generating into the same log.
            if SessionManager.conversation_generating(conversation_id):
                return (
                    flask.jsonify({"error": "Generation already in progress"}),
                    409,
                )

            # Capture the continuation config only after the shared lock is held,
            # so a config PATCH that completed first cannot be silently ignored.
            chat_config = ChatConfig.load_or_create(logdir)
            if error := _execution_config_error(chat_config):
                return error
            default_model = get_default_model()
            model = chat_config.model or (
                default_model.full if default_model else "anthropic"
            )

            # Skipping a tool resolves one call of the current assistant turn;
            # it is not a new generation. The turn's tool phase is complete
            # only once no tool of this epoch is pending or executing, and the
            # continuation elected then is the turn's single reply. Advancing
            # ``step_seq`` here made a later-approved sibling start a second
            # reply for the same turn, and re-tagging the batch (an earlier
            # attempt) moved tools away from workers already dispatched for
            # them, so the last worker could never deliver its result.
            skip_step_seq: int | None = None
            current_tool.status = ToolStatus.SKIPPED
            session.finish_skill_turn("abandoned")
            session.pending_tools.pop(tool_id)
            session.remember_handled_tool(tool_id)

            # Persist the skip before the continuation can load the log.
            tool_name = current_tool.tooluse.tool
            msg = Message(
                "system",
                f"User chose not to execute this {tool_name} tool. "
                "Do not re-suggest the same action unless explicitly requested.",
            )
            manager = LogManager.load(
                conversation_id, branch=current_tool.branch, lock=False
            )
            _append_and_notify(manager, session, msg)
            manager.write()

            resolve_hook_confirmation(tool_id, action, req_json.get("content"))
            # Same epoch rules the tool workers use to elect a continuation:
            # a tool from an older epoch is already excluded there, so it must
            # not block this reply either.
            own_pending = any(
                tool.step_seq is None or tool.step_seq == session.step_seq
                for tool in session.pending_tools.values()
            )
            own_executing = any(
                seq == session.step_seq
                for seq in session._executing_tool_epochs.values()
            )
            if not own_pending and not own_executing:
                # The turn's tool phase is over, so this skip elects the
                # turn's reply. That *is* a generation boundary: advance the
                # epoch (as the pre-7e61bc skip always did) so a worker that
                # already released its claim and is between its release and
                # its own election cannot start a second reply for the same
                # turn. Siblings of this epoch no longer exist, which is what
                # makes the advance safe here but not before.
                session.step_seq += 1
                skip_step_seq = session.step_seq
                # This reply supersedes one still queued for the same branch.
                SessionManager.clear_pending_continuations(
                    conversation_id, branch=current_tool.branch
                )
                # The skip is a user decision to continue this turn, so it
                # clears a previous interrupt exactly like a new user turn
                # (/step, A2A, /rerun). Without this, step() returns at its
                # entry guard before the release finally and the session stays
                # generating until the stuck sweep.
                SessionManager.clear_interrupted(conversation_id)
                SessionManager.release_shell_wake_hold(conversation_id)
                session.generating = True
                session.generating_branch = current_tool.branch
                session.generating_since = datetime.now(tz=timezone.utc)
                # A peer wake may have promoted this session to the conversation
                # writer. Pin it before unlocking, as request_peer_wake does, so a
                # session removal in the dispatch gap cannot close the writer lock
                # before the continuation worker pins ownership.
                if session.writer_manager is not None:
                    session._writer_workers += 1
                    writer_pinned = True
            else:
                # Workers claim pending tools under this lock. Materialize the
                # response here so a claim cannot invalidate its dict iterator.
                pending_tools = [
                    tool.to_pending_dict()
                    for tool in session.pending_tools.values()
                    if tool.status == ToolStatus.PENDING
                    and not tool.auto_confirm
                    and tool.tool_id not in session.handled_tools
                ]

        if skip_step_seq is None:
            # A sibling of the same batch still owns the turn. Whoever finishes
            # or approves last elects the continuation, so the model sees both
            # that result and the skip notice exactly once.
            #
            # Report the remaining approvals and the fact that no reply started:
            # the client clears its approval card and marks the chat busy when
            # it sends the skip, so without this it waits on a generation that
            # starts only when another tool of the batch resolves.
            #
            # Publish the same snapshot to the conversation stream as well:
            # every other viewer of this conversation has no HTTP response to
            # reconcile from, and the skip's message_added does not touch their
            # approval card. Without it the remaining approvals stay hidden
            # there and the turn cannot continue from that viewer.
            _publish_tool_state(conversation_id)
            return flask.jsonify(
                {
                    "status": "ok",
                    "message": f"Tool {action}ed",
                    "continuation_started": False,
                    "pending_tools": pending_tools,
                }
            )

        # Worker pinning takes step_lock; never dispatch while holding it.
        try:
            assert skip_step_seq is not None
            continuation_dispatched = _continue_after_tools(
                conversation_id, session, skip_step_seq, current_tool.branch
            ) and _start_step_thread(
                conversation_id,
                session,
                model,
                chat_config.workspace,
                branch=current_tool.branch,
                reserved=True,
                step_seq=skip_step_seq,
                max_tokens=current_tool.max_tokens,
                temperature=current_tool.temperature,
                top_p=current_tool.top_p,
            )
        finally:
            if not continuation_dispatched:
                with session.step_lock:
                    if session.step_seq == skip_step_seq:
                        session.generating = False
                        session.generating_since = None
            if writer_pinned:
                session.release_writer_worker()

        # A skipped tool whose reply could not be dispatched leaves the turn
        # unowned; the page must stop waiting instead of holding the chat busy.
        return flask.jsonify(
            {
                "status": "ok",
                "message": f"Tool {action}ed",
                "continuation_started": continuation_dispatched,
            }
        )

    return flask.jsonify({"status": "ok", "message": f"Tool {action}ed"})


@sessions_api.route(
    "/api/v2/conversations/<string:conversation_id>/rerun",
    methods=["POST"],
)
@require_auth
@api_doc(
    summary="Re-run tools from an assistant message (V2)",
    description="Parse tool uses from an assistant message and set them as pending for execution. "
    "This re-creates the tool confirmation flow without calling the LLM.",
    responses={200: StatusResponse, 400: ErrorResponse, 404: ErrorResponse},
    parameters=[CONVERSATION_ID_PARAM],
    tags=["sessions"],
)
def api_conversation_rerun(conversation_id: str):
    """Re-run tools from the last assistant message.

    Parses tool uses from the last assistant message content and sets them
    as pending for confirmation/execution, without calling the LLM.
    """
    if error := _validate_conversation_id(conversation_id):
        return error
    from ..tools import ToolUse, init_tools

    req_json = _get_request_json_object()
    if not isinstance(req_json, dict):
        return req_json
    session_id = _get_required_string_field(req_json, "session_id")
    if not isinstance(session_id, str):
        return session_id

    session = SessionManager.get_session(session_id)
    if not session:
        return flask.jsonify({"error": f"Session not found: {session_id}"}), 404
    # Validate conversation exists before checking ownership (same as step).
    try:
        LogManager.load(conversation_id, lock=False)
    except FileNotFoundError:
        return flask.jsonify(
            {"error": f"Conversation not found: {conversation_id}"}
        ), 404
    if session.conversation_id != conversation_id:
        return flask.jsonify(
            {
                "error": f"Session {session_id} does not belong to conversation {conversation_id}"
            }
        ), 403

    # Capture chat config under the lock used by config updates. Save its
    # serialized form separately: nested config values may be mutable, and
    # serialization preserves explicit vs. inherited settings.
    logdir = get_logs_dir() / conversation_id
    with SessionManager.conversation_lock(conversation_id):
        chat_config = ChatConfig.load_or_create(logdir)
        if error := _execution_config_error(chat_config):
            return error
        chat_snapshot = chat_config.to_dict()

    # A fresh request thread needs its own tool registry to parse tool calls.
    # Initializing it can wait on MCP discovery, so neither lock is held here.
    config = Config.from_workspace(workspace=chat_config.workspace)
    config.chat = chat_config
    set_config(config)
    init_tools(chat_config.tools)

    # Hold the conversation lock from the guard through pending-tool
    # registration and execution scheduling, so a concurrent /step (or another
    # reservation site) cannot reserve generation between the check and the
    # rerun's shared-state work. The check is conversation-wide — another
    # client's session generating into the same log must also block a rerun
    # (same class of bug as the /step guard). All work inside the lock is fast
    # and local (log read, parsing, thread spawn) — no LLM or tool execution.
    with SessionManager.conversation_lock(conversation_id):
        with session.step_lock:
            if (
                SessionManager.conversation_generating(conversation_id)
                or SessionManager.command_is_active(conversation_id)
                or SessionManager.conversation_executing_current_tools(conversation_id)
            ):
                return flask.jsonify(
                    {"error": "Cannot rerun while generation is in progress"}
                ), 409

            if SessionManager.conversation_pending_call_cleanup(conversation_id):
                return flask.jsonify(
                    {
                        "error": "Tool-call cleanup is pending; retry interrupt before rerunning"
                    }
                ), 409
            if _has_queued_execution(conversation_id):
                return flask.jsonify(
                    {"error": "Cannot rerun while tools are waiting to run"}
                ), 409

            # Load conversation and find the last assistant message
            try:
                manager = LogManager.load(conversation_id, lock=False)
            except FileNotFoundError:
                return flask.jsonify(
                    {"error": f"Conversation not found: {conversation_id}"}
                ), 404

            current_chat = ChatConfig.load_or_create(logdir)
            if error := _execution_config_error(current_chat):
                return error
            if current_chat.to_dict() != chat_snapshot:
                return flask.jsonify(
                    {
                        "error": "Conversation config changed while preparing rerun; retry the request",
                        "retry": True,
                    }
                ), 409

            # Find the last assistant message
            last_assistant = None
            for msg in reversed(list(manager.log.messages)):
                if msg.role == "assistant":
                    last_assistant = msg
                    break

            if not last_assistant:
                return flask.jsonify({"error": "No assistant message found"}), 400

            # Parse tool uses from the message content
            # Parse with the conversation's tool format, not the process default,
            # so native ("tool") and xml calls are recognized.
            tooluses = list(
                ToolUse.iter_from_content(
                    last_assistant.content, tool_format_override=chat_config.tool_format
                )
            )
            if not tooluses:
                return flask.jsonify(
                    {"error": "No tool uses found in the last assistant message"}
                ), 400

            # Set them as pending (same flow as step() tool detection)
            first_auto_id: str | None = None
            default_model = get_default_model()
            model = chat_config.model or (
                default_model.full if default_model else "anthropic"
            )

            # A manual rerun authorizes a new turn too. Clear the stale interrupt
            # on every session and revoke old workers before tagging any new
            # approvals, even when no tool is auto-confirmed. Otherwise the last
            # manual worker refuses to continue after an earlier interrupt, and a
            # sibling's stale marker can refuse a later peer wake.
            superseded = _discard_pending_approvals(conversation_id)
            SessionManager.clear_interrupted(conversation_id)
            SessionManager.release_shell_wake_hold(conversation_id)
            session.step_seq += 1
            policy_auto = session_policy_allows(conversation_id)
            batch_auto = True
            _, _, cwd = start_cwd(conversation_id, "main", chat_config.workspace)
            for tooluse in tooluses:
                tool_id = str(uuid.uuid4())
                turn_auto = session.auto_confirm_count > 0
                risk = None
                if batch_auto and not (turn_auto or policy_auto):
                    risk = assess_tool_risk(tooluse, chat_config.workspace, cwd=cwd)
                batch_auto = batch_auto and (turn_auto or policy_auto or bool(risk))
                tool_exec = ToolExecution(
                    tool_id=tool_id,
                    tooluse=tooluse,
                    workspace=chat_config.workspace,
                    **approval_fields(turn_auto, policy_auto, risk),
                    assistant_msg_timestamp=last_assistant.timestamp,
                    step_seq=session.step_seq,
                )
                session.pending_tools[tool_id] = tool_exec

                SessionManager.add_event(
                    conversation_id,
                    {
                        "type": "tool_pending",
                        **tool_exec.to_pending_dict(),
                    },
                )

                if tool_exec.auto_confirm:
                    if tool_exec.approval_source == SOURCE_TURN:
                        session.auto_confirm_count -= 1
                    if first_auto_id is None:
                        first_auto_id = tool_id

        # Start execution for only the first auto-confirm tool.
        # execute_tool_thread will chain the remaining tools serially (same as step()).
        # Pre-reserve generation inside the lock so no concurrent /step can slip
        # in between the guard check above and the tool worker's own call to
        # _start_step_thread.  The worker transfers the reservation to
        # _start_step_thread (reserved=True) when it starts the continuation, or
        # releases it itself if the continuation is not needed.
        if first_auto_id is not None:
            with session.step_lock:
                session.generating_branch = "main"
                session.generating = True
                session.generating_since = datetime.now(tz=timezone.utc)
            # Outside step_lock: dispatch takes it again to pin the log writer.
            start_tool_execution(
                conversation_id,
                session,
                first_auto_id,
                session.pending_tools[first_auto_id].tooluse,
                model,
                chat_config,
                reserved=True,
            )
        # Other viewers may still show a card from the replaced batch.
        if superseded:
            _publish_tool_state(conversation_id)

        return flask.jsonify(
            {
                "status": "ok",
                "message": f"Re-running {len(tooluses)} tool(s)",
                "tool_ids": list(session.pending_tools),
            }
        )


@sessions_api.route(
    "/api/v2/conversations/<string:conversation_id>/elicit/respond",
    methods=["POST"],
)
@require_auth
@api_doc(
    summary="Respond to elicitation (V2)",
    description="Respond to an agent's elicitation request with user input. "
    "Accepts values for text, choice, secret, confirmation, multi_choice, and form types.",
    request_body=ElicitRespondRequest,
    responses={200: StatusResponse, 400: ErrorResponse},
    parameters=[CONVERSATION_ID_PARAM],
    tags=["sessions"],
)
def api_conversation_elicit_respond(conversation_id: str):
    """Respond to an elicitation request from the agent.

    The agent requested structured input via the elicit tool. The client
    displays an appropriate UI and sends the user's response here.

    Note: conversation_id is accepted for URL consistency but not validated
    against elicit_id. The elicitation registry uses globally unique UUIDs,
    so cross-conversation resolution is not a practical concern.
    """
    if error := _validate_conversation_id(conversation_id):
        return error
    req_json = _get_request_json_object()
    if not isinstance(req_json, dict):
        return req_json
    elicit_id = req_json.get("elicit_id")
    action = req_json.get("action")

    if elicit_id is None or not action:
        return (
            flask.jsonify({"error": "elicit_id and action are required"}),
            400,
        )
    if not isinstance(elicit_id, str):
        return flask.jsonify({"error": "elicit_id must be a string"}), 400
    stripped_elicit_id = elicit_id.strip()
    if not stripped_elicit_id:
        return (
            flask.jsonify({"error": "elicit_id must not be blank"}),
            400,
        )
    if stripped_elicit_id != elicit_id:
        return (
            flask.jsonify(
                {"error": "elicit_id must not contain leading or trailing whitespace"}
            ),
            400,
        )

    if action not in ("accept", "decline", "cancel"):
        return (
            flask.jsonify(
                {
                    "error": f"Unknown action: {action}. Must be accept, decline, or cancel"
                }
            ),
            400,
        )

    resolve_hook_elicitation(
        elicit_id, action, req_json.get("value"), req_json.get("values")
    )

    return flask.jsonify({"status": "ok", "message": f"Elicitation {action}ed"})


@sessions_api.route(
    "/api/v2/conversations/<string:conversation_id>/transcript", methods=["POST"]
)
@require_auth
@api_doc(
    summary="Append voice transcript turns to conversation (V2)",
    description="Add voice transcript turns as messages to a conversation, creating the conversation if it doesn't exist. Used by the voice server to promote call transcripts to the conversation log.",
    request_body=TranscriptRequest,
    responses={200: TranscriptResponse, 400: ErrorResponse, 401: ErrorResponse},
    parameters=[CONVERSATION_ID_PARAM],
    tags=["sessions"],
)
def api_conversation_transcript(conversation_id: str):
    """Append voice transcript turns to a conversation.

    This endpoint is called by the voice server after a call ends, promoting
    the transcript to the caller's conversation log so voice calls become
    searchable and persistent in the same interface as text chats.

    The conversation_id is the caller's E.164 phone number (e.g. +15551234567).
    """
    if error := _validate_conversation_id(conversation_id):
        return error

    req_json = _get_request_json_object()
    if not isinstance(req_json, dict):
        return req_json

    # Validate request matches our expected shape
    turns = req_json.get("turns")
    call_metadata = req_json.get("call_metadata")

    if not turns or not isinstance(turns, list):
        return flask.jsonify({"error": "turns (list) is required"}), 400
    for i, turn in enumerate(turns):
        if not isinstance(turn, dict):
            return flask.jsonify({"error": f"turns[{i}] must be an object"}), 400
        text = turn.get("text")
        if text is not None and not isinstance(text, str):
            return flask.jsonify({"error": f"turns[{i}].text must be a string"}), 400
    if not call_metadata or not isinstance(call_metadata, dict):
        return flask.jsonify({"error": "call_metadata (object) is required"}), 400

    call_sid = call_metadata.get("call_sid")
    if call_sid is None or call_sid == "":
        return flask.jsonify({"error": "call_metadata.call_sid is required"}), 400
    if not isinstance(call_sid, str):
        return flask.jsonify({"error": "call_metadata.call_sid must be a string"}), 400
    for i, turn in enumerate(turns):
        turn_id = turn.get("turn_id")
        if turn_id is not None and not isinstance(turn_id, str):
            return flask.jsonify({"error": f"turns[{i}].turn_id must be a string"}), 400
    per_turn = any(turn.get("turn_id") for turn in turns)
    # A batch is deduplicated per turn or per call, never both: a retried mixed
    # batch would skip the identified turns and append the others again.
    if per_turn and not all(turn.get("turn_id") for turn in turns):
        return (
            flask.jsonify(
                {"error": "either every turn has a non-empty turn_id, or none does"}
            ),
            400,
        )

    with SessionManager.conversation_lock(conversation_id):
        # A running step or command holds its own copy of the log. Pending,
        # executing or unclosed native calls must also keep their results next
        # to their assistant turn; the voice caller retries once it is closed.
        if (
            SessionManager.conversation_generating(conversation_id)
            or SessionManager.command_is_active(conversation_id)
            or SessionManager.conversation_executing_current_tools(conversation_id)
            or SessionManager.conversation_pending_call_cleanup(conversation_id)
            or any(
                tool.tooluse.call_id
                for owner in SessionManager.get_sessions_for_conversation(
                    conversation_id
                )
                for tool in owner.pending_tools.values()
            )
        ):
            return (
                flask.jsonify(
                    {"error": "generation in progress, retry later", "retry": True}
                ),
                409,
            )
        # No live state owns a call left unanswered by an earlier server run
        # (or a deleted session). Close it before the transcript follows it.
        try:
            _repair_dangling_calls(conversation_id, "main")
        except Exception:
            logger.exception(
                "Failed to close unanswered tool calls before transcript append"
            )
            return (
                flask.jsonify(
                    {
                        "error": "could not close unanswered tool calls, retry later",
                        "retry": True,
                    }
                ),
                503,
            )

        with LogManager.load(conversation_id, lock=True, create=True) as manager:
            # Idempotency: per turn when turns carry ids (live calls post turn
            # by turn), otherwise once per call (post-call promotion).
            # Full history, not the compacted view: a turn compacted out of
            # the view was still posted and must not be appended again.
            seen_turns: dict[str, tuple[str, str]] = {}  # turn_id -> (role, text)
            for msg in manager.history_log.messages:
                voice_call = (msg.metadata or {}).get("voice_call")
                if not voice_call or voice_call.get("call_sid") != call_sid:
                    continue
                if not per_turn:
                    return flask.jsonify(
                        {
                            "status": "already_acked",
                            "conversation_id": conversation_id,
                            "messages_added": 0,
                        }
                    )
                existing_turn_id = voice_call.get("turn_id")
                if isinstance(existing_turn_id, str) and existing_turn_id:
                    seen_turns[existing_turn_id] = (msg.role, msg.content)

            added: list[Message] = []
            # A provider can revise a turn after it was posted (e.g. a longer
            # final transcript for the same utterance): update it in place.
            revised: dict[str, str] = {}  # turn_id -> revised text
            revised_tool_calls: dict[str, dict] = {}
            appended: set[str] = set()
            for turn in turns:
                parsed = parse_voice_turn(turn)
                if parsed is None:  # empty, unknown role or raw system text
                    continue
                role, text, tool_call = parsed
                turn_id = turn.get("turn_id")
                if turn_id and turn_id in seen_turns:
                    # A revision keeps the role: a re-posted id may not turn a
                    # server-built tool call into free text, or the reverse.
                    seen_role, seen_text = seen_turns[turn_id]
                    same_role = role == seen_role
                    if turn_id not in appended and same_role and text != seen_text:
                        revised[turn_id] = text
                        if tool_call is not None:
                            revised_tool_calls[turn_id] = tool_call
                    continue

                metadata = dict(call_metadata)
                if tool_call is not None:
                    metadata["tool_call"] = tool_call
                if turn_id:
                    metadata["turn_id"] = turn_id
                    seen_turns[turn_id] = (role, text)
                    appended.add(turn_id)  # never revised twice per batch
                msg = Message(
                    role=role, content=text, metadata={"voice_call": metadata}
                )
                added.append(msg)

            def _is_turn(msg: Message, turn_id: str) -> bool:
                voice_call = (msg.metadata or {}).get("voice_call") or {}
                return (
                    voice_call.get("call_sid") == call_sid
                    and voice_call.get("turn_id") == turn_id
                )

            for turn_id, text in revised.items():
                tool_call = revised_tool_calls.get(turn_id)
                manager.revise(
                    functools.partial(_is_turn, turn_id=turn_id),
                    text,
                    metadata=(
                        functools.partial(with_tool_call, tool_call=tool_call)
                        if tool_call is not None
                        else None
                    ),
                )
            for msg in added:
                manager.append(msg)
                if not revised:
                    SessionManager.add_event(
                        conversation_id,
                        {
                            "type": "message_added",
                            "message": msg2dict(msg, manager.workspace, manager.logdir),
                        },
                    )
            if revised:
                # Revised text replaces earlier messages: resend the whole log.
                log_dict = manager.to_dict(branches=True)
                SessionManager.add_event(
                    conversation_id,
                    {
                        "type": "conversation_edited",
                        "index": next(
                            (
                                i
                                for i, msg in enumerate(manager.log.messages)
                                if any(_is_turn(msg, t) for t in revised)
                            ),
                            0,
                        ),
                        "truncated": False,
                        "log": log_dict.get("log", []),
                        "branches": log_dict.get("branches", {}),
                    },
                )

    if added or revised:
        from .api_v2 import _update_conversation_in_cache  # fmt: skip

        _update_conversation_in_cache(conversation_id)

    if per_turn and not added and not revised:
        status = "already_acked"
    else:
        status = "ok"
    return flask.jsonify(
        {
            "status": status,
            "conversation_id": conversation_id,
            "messages_added": len(added),
            "messages_revised": len(revised),
        }
    )


@sessions_api.route(
    "/api/v2/conversations/<string:conversation_id>/interrupt", methods=["POST"]
)
@require_auth
@api_doc(
    summary="Interrupt conversation (V2)",
    description="Interrupt the current generation or tool execution in a conversation",
    request_body=InterruptRequest,
    responses={200: StatusResponse, 400: ErrorResponse, 404: ErrorResponse},
    parameters=[CONVERSATION_ID_PARAM],
    tags=["sessions"],
)
def api_conversation_interrupt(conversation_id: str):
    """Interrupt the current generation or tool execution."""
    if error := _validate_conversation_id(conversation_id):
        return error
    req_json = _get_request_json_object()
    if not isinstance(req_json, dict):
        return req_json
    session_id = _get_required_string_field(req_json, "session_id")
    if not isinstance(session_id, str):
        return session_id

    session = SessionManager.get_session(session_id)
    if session is None:
        return flask.jsonify({"error": f"Session not found: {session_id}"}), 404
    # Validate conversation exists before checking ownership (same as step).
    try:
        LogManager.load(conversation_id, lock=False)
    except FileNotFoundError:
        return flask.jsonify(
            {"error": f"Conversation not found: {conversation_id}"}
        ), 404
    if session.conversation_id != conversation_id:
        return flask.jsonify(
            {
                "error": f"Session {session_id} does not belong to conversation {conversation_id}"
            }
        ), 403

    # Interrupt conversation-wide: generation may have been started by a
    # *different* session for the same conversation (e.g. another connected
    # client). Only clearing the requesting session's flag would leave that
    # sibling generation running and report "Already interrupted".
    # Hold the conversation lock so a concurrent reservation can't slip in
    # between clearing one session and the next.
    interrupted = False
    revoked_branches: set[str] = set()
    with SessionManager.conversation_lock(conversation_id):
        has_elicitation = bool(list_pending_elicitations(conversation_id))
        SessionManager.clear_pending_continuations(conversation_id)
        for sess in SessionManager.get_sessions_for_conversation(conversation_id):
            with sess.step_lock:
                # A stop holds shell wakes even when nothing is running (#5617).
                sess.shell_wake_stopped = True
                active = bool(
                    sess.generating
                    or sess.pending_tools
                    or sess._executing_tools
                    or sess._unregistered_tool_branch is not None
                    or sess._failed_cleanup_branches
                    or has_elicitation
                )
                if active:
                    interrupted = True
                    # Mark session as not generating and clear pending tools.
                    # Also set interrupted so execute_tool_thread won't start a
                    # continuation step after the currently-running tool finishes.
                    sess.generating = False
                    sess.generating_since = None
                    sess.interrupted = True
                    # A worker that has not claimed its tool yet now finds
                    # nothing to run, so drop its reservation: it has no epoch
                    # and would otherwise count as current.
                    sess._executing_tools.intersection_update(
                        sess._executing_tool_epochs
                    )
                    # Revoke every worker queued under the previous epoch, even
                    # when a later explicit /step clears the boolean marker.
                    sess.step_seq += 1
                    sess.finish_skill_turn("abandoned")
                    if sess._unregistered_tool_branch is not None:
                        revoked_branches.add(sess._unregistered_tool_branch)
                    revoked_branches.update(
                        t.branch for t in sess.pending_tools.values()
                    )
                    revoked_branches.update(sess._executing_tool_branches.values())
                    revoked_branches.update(sess._failed_cleanup_branches)
                    for tool in sess.pending_tools.values():
                        if tool.tooluse.call_id and tool.assistant_msg_timestamp:
                            sess._tool_reply_timestamps[tool.branch] = (
                                tool.assistant_msg_timestamp
                            )
                    sess.pending_tools.clear()
                    sess.checkpoint_needs_continuation = False
        for branch in revoked_branches:
            try:
                _close_revoked_calls(conversation_id, session, branch)
            except Exception:
                # Keep retry state even when pending tools were discarded and
                # the last executing worker exits before the next interrupt.
                with session.step_lock:
                    session._failed_cleanup_branches.add(branch)
                logger.exception(
                    "Failed to close revoked tool calls on branch %s", branch
                )
            else:
                for sess in SessionManager.get_sessions_for_conversation(
                    conversation_id
                ):
                    with sess.step_lock:
                        if sess._unregistered_tool_branch == branch:
                            sess._unregistered_tool_branch = None
                        sess._failed_cleanup_branches.discard(branch)
                        sess._revoked_tools.update(
                            tool_id
                            for tool_id, tool_branch in sess._executing_tool_branches.items()
                            if tool_branch == branch
                        )
        # Wake blocked hooks only after every session's continuation is revoked.
        # Do this even if the generation flag was already cleared while waiting.
        if cancel_pending_elicitations(conversation_id):
            interrupted = True

        if not interrupted:
            # Idempotent: if nothing is generating, treat as already interrupted
            return flask.jsonify(
                {"status": "ok", "message": "Already interrupted or not generating"}
            )

        # Publish and preserve before a replacement step can load its snapshot.
        SessionManager.add_event(conversation_id, {"type": "interrupted"})
        # Undelivered steering messages stay in the history, unanswered.
        if "main" not in session._failed_cleanup_branches:
            try:
                _append_steer_prompts(
                    LogManager.load(conversation_id, lock=False), session
                )
            except Exception:
                logger.exception("Failed to keep steering messages on interrupt")

    return flask.jsonify({"status": "ok", "message": "Interrupted"})
