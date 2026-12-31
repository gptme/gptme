"""
What gptme's file tools changed in each turn of a conversation, and the way back.

The records live in the conversation's own log directory
(see :mod:`gptme.util.file_history`), so these endpoints can only touch files
that this conversation has changed.
"""

import difflib
import logging
import re
from pathlib import Path
from typing import Literal

import flask
from pydantic import BaseModel, Field

from ..logmanager import LogManager
from ..logmanager.locking import hold_conversation
from ..logmanager.manager import ConversationLockedError
from ..util import file_history
from ..util.clock import isoformat_with_offset
from ..util.content import is_message_command
from .api_v2_common import _validate_conversation_id, server_error
from .auth import require_auth
from .openapi_docs import ErrorResponse, api_doc_simple
from .session_models import SessionManager

logger = logging.getLogger(__name__)

file_history_api = flask.Blueprint("file_history_api", __name__)

_TURN_ID = re.compile(r"\d{8}T\d{12}")
_MAX_DIFF_BYTES = 200_000
_MAX_DIFF_LINES = 400


class FileChange(BaseModel):
    """One file that gptme's file tools changed in a turn."""

    path: str = Field(..., description="Path, relative to the workspace if inside it")
    status: Literal["changed", "created", "not_kept", "taken_back"]
    changed_since: bool = Field(
        False, description="Changed again since this turn, by gptme or somebody else"
    )
    diff: str | None = Field(
        None,
        description="Unified diff from before the turn to the file as it is now, if asked for",
    )


class TurnFileChanges(BaseModel):
    turn: str = Field(..., description="Turn id")
    message_timestamp: str = Field(
        ..., description="Timestamp of the user message that started the turn"
    )
    files: list[FileChange]
    commands: list[str] = Field(
        ..., description="Commands that may have changed files and can't be undone"
    )


class FileChangesResponse(BaseModel):
    turns: list[TurnFileChanges]


class TakeBackRequest(BaseModel):
    force: bool = Field(False, description="Overwrite files changed since")


class TakeBackResponse(BaseModel):
    done: list[str]
    changed_since: list[str]
    failed: list[str]


def _display(path: Path, workspace: Path) -> str:
    try:
        return str(path.relative_to(workspace.resolve()))
    except ValueError:
        return str(path)


def _diff(logdir: Path, turn: str, path: Path) -> str | None:
    """Diff from the kept version to the file now; None if not text or not readable."""
    try:
        before = file_history.kept_bytes(logdir, turn, path)
        try:
            with file_history.open_regular(path) as f:
                after = f.read(_MAX_DIFF_BYTES + 1)
        except FileNotFoundError:
            after = b""
        if max(len(before), len(after)) > _MAX_DIFF_BYTES or b"\0" in before + after:
            return None
        lines = difflib.unified_diff(
            before.decode().splitlines(),
            after.decode().splitlines(),
            "before",
            "after",
            lineterm="",
        )
        return "\n".join(list(lines)[:_MAX_DIFF_LINES])
    except (OSError, KeyError, ValueError):  # one lost copy must not hide the others
        return None


def _turn_changes(
    manager: LogManager, turn: str, timestamp: str, with_diff: bool
) -> TurnFileChanges | None:
    logdir, workspace = manager.logdir, manager.workspace
    found = file_history.changes(logdir, turn)
    files: list[FileChange] = []
    if found:
        for path in found.paths:
            status: Literal["changed", "created", "not_kept"] = (
                "created"
                if path in found.created
                else "not_kept"
                if path in found.not_kept
                else "changed"
            )
            files.append(
                FileChange(
                    path=_display(path, workspace),
                    status=status,
                    changed_since=path in found.changed_since,
                    diff=_diff(logdir, turn, path)
                    if with_diff and status != "not_kept"
                    else None,
                )
            )
    files += [
        FileChange(
            path=_display(path, workspace),
            status="taken_back",
            changed_since=False,
            diff=None,
        )
        for path in file_history.taken_back(logdir, turn)
    ]
    if not files:
        return None
    return TurnFileChanges(
        turn=turn,
        message_timestamp=timestamp,
        files=files,
        commands=file_history.commands_in_turn(manager.history_log.messages, turn),
    )


def _load(conversation_id: str) -> LogManager | None:
    try:
        return LogManager.load(conversation_id, lock=False)
    except FileNotFoundError:
        return None


def _turns(manager: LogManager) -> list[tuple[str, str]]:
    return [
        (m.timestamp.strftime("%Y%m%dT%H%M%S%f"), isoformat_with_offset(m.timestamp))
        for m in manager.history_log.messages
        if m.role == "user" and not is_message_command(m.content)
    ]


@file_history_api.route("/api/v2/conversations/<string:conversation_id>/file-changes")
@require_auth
@api_doc_simple(
    responses={200: FileChangesResponse, 404: ErrorResponse, 500: ErrorResponse},
    tags=["file-changes"],
)
def list_file_changes(conversation_id: str):
    """List the files each turn changed. ``?diff=<turn>`` adds that turn's diffs."""
    if error := _validate_conversation_id(conversation_id):
        return error
    try:
        manager = _load(conversation_id)
        if manager is None:
            return flask.jsonify({"error": "Conversation not found"}), 404
        wanted = flask.request.args.get("diff")
        turns = [
            found
            for turn, timestamp in _turns(manager)
            if (found := _turn_changes(manager, turn, timestamp, turn == wanted))
        ]
        return flask.jsonify(FileChangesResponse(turns=turns).model_dump())
    except Exception as e:
        logger.exception("Error listing file changes")
        return server_error(e)


def _restore(conversation_id: str, turn: str, put_back: bool):
    if error := _validate_conversation_id(conversation_id):
        return error
    if not _TURN_ID.fullmatch(turn):
        return flask.jsonify({"error": "Invalid turn"}), 400
    body = flask.request.get_json(silent=True)
    if not isinstance(body, dict):
        return flask.jsonify({"error": "Expected a JSON object"}), 400
    try:
        manager = _load(conversation_id)
        if manager is None:
            return flask.jsonify({"error": "Conversation not found"}), 404
        restore = file_history.put_back if put_back else file_history.take_back
        # /step takes the same lock before it starts, so no tool can write a file
        # while it is being restored. It also keeps two restores apart.
        with SessionManager.conversation_lock(conversation_id):
            if (
                SessionManager.conversation_generating(conversation_id)
                or SessionManager.conversation_executing_tools(conversation_id)
                or SessionManager.command_is_active(conversation_id)
            ):
                return flask.jsonify(
                    {"error": "gptme is still working on this conversation"}
                ), 409
            if not (manager.logdir / file_history.HISTORY_DIR / turn).is_dir():
                return flask.jsonify({"error": "Nothing kept for this turn"}), 404
            try:
                # A terminal may have the same chat open: its tools write these
                # files too. Refused while another process owns the conversation.
                with hold_conversation(manager.logdir):
                    done = restore(
                        manager.logdir, turn, force=body.get("force") is True
                    )
            except ConversationLockedError:
                return flask.jsonify(
                    {"error": "This conversation is open in another gptme"}
                ), 409
        response = TakeBackResponse(
            done=[_display(p, manager.workspace) for p in done.changed + done.created],
            changed_since=[_display(p, manager.workspace) for p in done.changed_since],
            failed=[_display(p, manager.workspace) for p in done.failed],
        )
        return flask.jsonify(response.model_dump())
    except Exception as e:
        logger.exception("Error restoring files")
        return server_error(e)


@file_history_api.route(
    "/api/v2/conversations/<string:conversation_id>/file-changes/<string:turn>/take-back",
    methods=["POST"],
)
@require_auth
@api_doc_simple(
    responses={200: TakeBackResponse, 404: ErrorResponse, 409: ErrorResponse},
    request_body=TakeBackRequest,
    tags=["file-changes"],
)
def take_back(conversation_id: str, turn: str):
    """Take back what a turn changed in files."""
    return _restore(conversation_id, turn, put_back=False)


@file_history_api.route(
    "/api/v2/conversations/<string:conversation_id>/file-changes/<string:turn>/put-back",
    methods=["POST"],
)
@require_auth
@api_doc_simple(
    responses={200: TakeBackResponse, 404: ErrorResponse, 409: ErrorResponse},
    request_body=TakeBackRequest,
    tags=["file-changes"],
)
def put_back(conversation_id: str, turn: str):
    """Put back what taking back a turn replaced."""
    return _restore(conversation_id, turn, put_back=True)
