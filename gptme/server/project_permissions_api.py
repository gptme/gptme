"""What a project may do without asking: keep an answer, list them, remove one.

The rules themselves are in :mod:`gptme.hooks.project_permissions`; the terminal
and the server use the same ones.
"""

import flask
from pydantic import BaseModel, Field

from ..hooks import project_permissions as permissions
from .api_v2_common import _validate_conversation_id
from .auth import require_auth
from .openapi_docs import (
    CONVERSATION_ID_PARAM,
    ErrorResponse,
    StatusResponse,
    api_doc,
    api_doc_simple,
)
from .session_models import SessionManager

project_permissions_api = flask.Blueprint("project_permissions_api", __name__)


@project_permissions_api.errorhandler(OSError)
def _not_saved(e: OSError):
    return flask.jsonify({"error": f"Could not save the permissions: {e}"}), 500


class RememberRequest(BaseModel):
    """Don't ask again for what a waiting tool call does."""

    tool_id: str = Field(..., description="The waiting call")
    label: str = Field(
        ..., description="Its `remember` text, so only what was shown is kept"
    )


class PermissionEntry(BaseModel):
    rule: list[str] | None = Field(..., description="Null stands for file changes")
    label: str


class ProjectPermissions(BaseModel):
    project: str = Field(..., description="Folder of the project")
    entries: list[PermissionEntry]


class ProjectPermissionsResponse(BaseModel):
    projects: list[ProjectPermissions]


class ForgetRequest(BaseModel):
    project: str
    rule: list[str] | None = Field(None, description="Null stands for file changes")


@project_permissions_api.route(
    "/api/v2/conversations/<string:conversation_id>/project-permissions",
    methods=["POST"],
)
@require_auth
@api_doc(
    summary="Don't ask again for this in the project (V2)",
    description="Keeps the answer. It does not run the waiting call: confirm it next.",
    request_body=RememberRequest,
    responses={200: StatusResponse, 400: ErrorResponse, 404: ErrorResponse, 409: None},
    parameters=[CONVERSATION_ID_PARAM],
    tags=["sessions"],
)
def api_remember_permission(conversation_id: str):
    if error := _validate_conversation_id(conversation_id):
        return error
    body = flask.request.get_json(silent=True)
    if (
        not isinstance(body, dict)
        or not isinstance(body.get("tool_id"), str)
        or not isinstance(body.get("label"), str)
    ):
        return flask.jsonify({"error": "tool_id and label are required"}), 400
    with SessionManager.conversation_lock(conversation_id):
        call = next(
            (
                session.pending_tools[body["tool_id"]]
                for session in SessionManager.get_sessions_for_conversation(
                    conversation_id
                )
                if body["tool_id"] in session.pending_tools
            ),
            None,
        )
        if call is None or call.workspace is None:
            return flask.jsonify({"error": "This call is no longer waiting"}), 404
        offer = call.remember
        if offer is None or offer.label != body["label"]:
            return flask.jsonify({"error": "This can't be remembered any more"}), 409
        permissions.remember(call.workspace, offer)
    return flask.jsonify({"status": "ok"})


@project_permissions_api.route("/api/v2/project-permissions", methods=["GET"])
@require_auth
@api_doc_simple(responses={200: ProjectPermissionsResponse}, tags=["sessions"])
def api_list_permissions():
    """List what each project may do without asking."""
    return flask.jsonify(
        {
            "projects": [
                {
                    "project": str(root),
                    "entries": [
                        {"rule": list(rule) if rule else None, "label": label}
                        for rule, label in permissions.describe(allowed)
                    ],
                }
                for root, allowed in permissions.load_all()
            ]
        }
    )


@project_permissions_api.route("/api/v2/project-permissions", methods=["DELETE"])
@require_auth
@api_doc_simple(
    request_body=ForgetRequest,
    responses={200: StatusResponse, 400: ErrorResponse, 404: ErrorResponse},
    tags=["sessions"],
)
def api_forget_permission():
    """Ask again for one thing in a project."""
    body = flask.request.get_json(silent=True)
    if not isinstance(body, dict) or not isinstance(body.get("project"), str):
        return flask.jsonify({"error": "project is required"}), 400
    rule = body.get("rule")
    if "rule" not in body or not (
        rule is None
        or (isinstance(rule, list) and all(isinstance(word, str) for word in rule))
    ):
        return flask.jsonify({"error": "rule must be a list of words or null"}), 400
    entry = tuple(rule) if rule is not None else None
    for root, allowed in permissions.load_all():
        if str(root) == body["project"] and entry in dict(
            permissions.describe(allowed)
        ):
            permissions.forget(root, entry)
            return flask.jsonify({"status": "ok"})
    return flask.jsonify({"error": "This is not allowed in this project"}), 404
