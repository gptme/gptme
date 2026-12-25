"""
Read-only API for the subagents a conversation spawned.

The webui derives finished runs from the conversation log, where completion
notices carry ``metadata.subagent_completion``. This endpoint adds what the log
cannot show: runs still in progress, their latest progress line, exact
durations, and results whose notice has not been delivered yet.
"""

import json
import logging
from datetime import datetime
from pathlib import Path

import flask
from pydantic import BaseModel, Field

from ..dirs import get_logs_dir
from .api_v2_common import _validate_conversation_id, server_error
from .auth import require_auth
from .openapi_docs import ErrorResponse, api_doc_simple

logger = logging.getLogger(__name__)

subagents_api = flask.Blueprint("subagents_api", __name__)

# Results are summaries by contract, but nothing enforces it. The full text
# stays in the child's own conversation.
MAX_RESULT_CHARS = 8000


class SubagentRun(BaseModel):
    """One subagent run known to the server."""

    agent_id: str = Field(..., description="Agent label; a later run may reuse it")
    status: str = Field(
        ...,
        description="running, a terminal status, or unknown when no outcome was recorded",
    )
    started_at: str = Field(
        ...,
        description="Start time (ISO format, in the same clock as message timestamps)",
    )
    elapsed_s: float | None = Field(
        None, description="Run time so far, or the recorded duration of a finished run"
    )
    execution_mode: str = Field(..., description="thread, subprocess or acp")
    prompt_preview: str = Field(..., description="Start of the task prompt")
    progress: str | None = Field(None, description="Latest progress update")
    result: str | None = Field(None, description="Recorded result of a finished run")
    result_truncated: bool = Field(False, description="Whether result was shortened")
    tool_uses: int | None = Field(None, description="Tool calls made by the run")
    conversation_id: str | None = Field(
        None, description="The run's own conversation, when it can be opened"
    )


class SubagentListResponse(BaseModel):
    """Subagent runs of a conversation, oldest first."""

    subagents: list[SubagentRun] = Field(..., description="Subagent runs")


def list_subagent_runs(logdir: Path, branch: str | None = None) -> list[SubagentRun]:
    """Describe the subagent runs spawned by the conversation in ``logdir``."""
    from ..tools.subagent import subagent_snapshots
    from ..tools.subagent.persistence import load_subagent_meta, load_subagent_outcome

    logs_dir = get_logs_dir().resolve()
    runs = []
    for snap in subagent_snapshots(logdir, parent_branch=branch):
        status = snap.status
        elapsed_s: float | None = None
        result: str | None = None
        tool_uses: int | None = None
        if status == "running":
            elapsed_s = snap.elapsed_s
        else:
            # The persisted outcome is keyed by attempt, so unlike the snapshot
            # it stays exact when the agent_id was reused.
            meta = load_subagent_meta(snap.logdir)
            outcome = (
                load_subagent_outcome(meta)
                if meta is not None and meta.started_at == snap.started_at
                else None
            )
            if outcome is not None:
                status = outcome.status
                elapsed_s = outcome.duration_s
                tool_uses = outcome.tool_uses
                if outcome.result is not None:
                    result = (
                        outcome.result
                        if isinstance(outcome.result, str)
                        else json.dumps(outcome.result, indent=2, default=str)
                    )
            elif status == "failure":
                # Inferred from a transcript without an ending. The run may still
                # be alive in another process, so don't report it as failed.
                status = "unknown"
        truncated = result is not None and len(result) > MAX_RESULT_CHARS
        openable = (
            snap.logdir.parent == logs_dir
            and (snap.logdir / "conversation.jsonl").exists()
        )
        runs.append(
            SubagentRun(
                agent_id=snap.agent_id,
                status=status,
                # Naive local time, like message timestamps.
                started_at=datetime.fromtimestamp(  # noqa: DTZ006
                    snap.started_at
                ).isoformat(),
                elapsed_s=elapsed_s,
                execution_mode=snap.execution_mode,
                prompt_preview=snap.prompt_preview,
                progress=snap.latest_progress,
                result=result[:MAX_RESULT_CHARS] if result is not None else None,
                result_truncated=truncated,
                tool_uses=tool_uses,
                conversation_id=snap.logdir.name if openable else None,
            )
        )
    return runs


@subagents_api.route("/api/v2/conversations/<string:conversation_id>/subagents")
@require_auth
@api_doc_simple(
    responses={
        200: SubagentListResponse,
        404: ErrorResponse,
        500: ErrorResponse,
    },
    tags=["subagents"],
)
def list_subagents(conversation_id: str):
    """List the subagent runs spawned by a conversation.

    Pass ``?branch=`` to keep only runs spawned from that branch. Reading never
    consumes the completion or progress notices meant for the parent agent.
    """
    if error := _validate_conversation_id(conversation_id):
        return error
    try:
        logdir = get_logs_dir() / conversation_id
        if not (logdir / "conversation.jsonl").exists():
            return flask.jsonify({"error": "Conversation not found"}), 404
        runs = list_subagent_runs(logdir, flask.request.args.get("branch") or None)
        return flask.jsonify({"subagents": [run.model_dump() for run in runs]})
    except Exception as e:
        logger.exception("Error listing subagents")
        return server_error(e)
