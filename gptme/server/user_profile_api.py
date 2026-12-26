"""User profile and memory management API endpoints."""

from __future__ import annotations

import logging
from typing import Any

import flask
from pydantic import BaseModel, Field

from ..config import get_config, reload_config
from ..config.user import set_config_value
from ..memory import MemoryEntry, MemoryStore
from .auth import require_auth
from .openapi_docs import ErrorResponse, api_doc_simple

logger = logging.getLogger(__name__)

user_profile_api = flask.Blueprint("user_profile_api", __name__)


class UserProfileResponse(BaseModel):
    name: str = Field(..., description="User display name")
    about: str = Field(..., description="Short description of the user")
    response_preference: str = Field(
        ..., description="How the user prefers answers to be written"
    )


class MemoryItemOut(BaseModel):
    name: str = Field(..., description="Memory entry slug/name")
    description: str = Field(..., description="Short summary of the memory")
    body: str = Field("", description="Full body text of the memory")
    type: str = Field(..., description="Memory category/type")
    scope: str = Field(..., description="Memory storage scope")


class MemoryListResponse(BaseModel):
    memories: list[MemoryItemOut] = Field(..., description="Living memory entries")


class MemoryDeleteResponse(BaseModel):
    status: str = Field(..., description="Deletion status")
    name: str = Field(..., description="Deleted memory name")


def _serialize_profile() -> dict[str, str]:
    config = get_config()
    identity = config.user.user
    prompt = config.user.prompt
    return {
        "name": identity.name or "User",
        "about": identity.about or prompt.about_user or "",
        "response_preference": (
            identity.response_preference or prompt.response_preference or ""
        ),
    }


def _serialize_memory(entry: MemoryEntry) -> dict[str, Any]:
    return {
        "name": entry.name,
        "description": entry.description,
        "body": entry.body or "",
        "type": entry.type,
        "scope": entry.scope,
    }


def _memory_error_status(exc: ValueError) -> int:
    msg = str(exc)
    if msg.startswith("no memory entry"):
        return 404
    if "names " in msg and "memories" in msg:
        return 409
    return 400


@user_profile_api.route("/api/v2/user/profile", methods=["GET"])
@require_auth
@api_doc_simple(
    responses={200: UserProfileResponse, 500: ErrorResponse},
    tags=["user"],
)
def get_user_profile():
    """Return the user's profile fields (name, about, response_preference)."""
    return flask.jsonify(_serialize_profile())


@user_profile_api.route("/api/v2/user/profile", methods=["PUT"])
@require_auth
@api_doc_simple(
    responses={200: UserProfileResponse, 400: ErrorResponse, 500: ErrorResponse},
    tags=["user"],
)
def update_user_profile():
    """Update the user's profile fields in user config."""
    data = flask.request.get_json(silent=True)
    if not isinstance(data, dict):
        return flask.jsonify({"error": "JSON object body required"}), 400

    allowed = ("name", "about", "response_preference")
    updates: dict[str, str] = {}
    for field in allowed:
        if field in data:
            val = data[field]
            if not isinstance(val, str):
                return flask.jsonify({"error": f"'{field}' must be a string"}), 400
            updates[field] = val.strip()

    try:
        for field, value in updates.items():
            set_config_value(f"user.{field}", value, reload=False)
        if updates:
            reload_config()
    except (OSError, ValueError) as exc:
        logger.warning("Failed to update user profile: %s", exc)
        return flask.jsonify({"error": str(exc)}), 400

    return flask.jsonify(_serialize_profile())


@user_profile_api.route("/api/v2/user/memories", methods=["GET"])
@require_auth
@api_doc_simple(
    responses={200: MemoryListResponse, 500: ErrorResponse},
    tags=["user"],
)
def list_user_memories():
    """List living memories from the cross-harness memory store."""
    store = MemoryStore.from_workspace()
    entries = [e for e in store.entries() if e.is_living]
    return flask.jsonify({"memories": [_serialize_memory(e) for e in entries]})


@user_profile_api.route("/api/v2/user/memories/<string:name>", methods=["PUT"])
@require_auth
@api_doc_simple(
    responses={
        200: MemoryItemOut,
        400: ErrorResponse,
        404: ErrorResponse,
        409: ErrorResponse,
    },
    tags=["user"],
)
def update_user_memory(name: str):
    """Update an existing memory entry's description and/or body."""
    data = flask.request.get_json(silent=True)
    if not isinstance(data, dict):
        return flask.jsonify({"error": "JSON object body required"}), 400

    description = data.get("description")
    if not isinstance(description, str) or not description.strip():
        return flask.jsonify({"error": "'description' must be a non-empty string"}), 400

    body = data.get("body")
    if body is not None and not isinstance(body, str):
        return flask.jsonify({"error": "'body' must be a string"}), 400

    scope = data.get("scope")
    if scope is not None and not isinstance(scope, str):
        return flask.jsonify({"error": "'scope' must be a string"}), 400

    store = MemoryStore.from_workspace()
    try:
        entry = store.find_exact(name, scope=scope or None)
        store.save(
            entry.name,
            description=description.strip(),
            body=body if body is not None else entry.body,
            scope=entry.scope,
        )
        updated = store.find_exact(entry.name, scope=entry.scope)
    except ValueError as exc:
        return flask.jsonify({"error": str(exc)}), _memory_error_status(exc)
    except OSError as exc:
        logger.warning("Failed to update memory %s: %s", name, exc)
        return flask.jsonify({"error": str(exc)}), 500

    return flask.jsonify(_serialize_memory(updated))


@user_profile_api.route("/api/v2/user/memories/<string:name>", methods=["DELETE"])
@require_auth
@api_doc_simple(
    responses={
        200: MemoryDeleteResponse,
        400: ErrorResponse,
        404: ErrorResponse,
        409: ErrorResponse,
    },
    tags=["user"],
)
def delete_user_memory(name: str):
    """Forget (delete) a memory entry from the store."""
    scope = flask.request.args.get("scope") or None
    store = MemoryStore.from_workspace()
    try:
        entry = store.find_exact(name, scope=scope)
        store.delete(entry)
    except ValueError as exc:
        return flask.jsonify({"error": str(exc)}), _memory_error_status(exc)
    except OSError as exc:
        logger.warning("Failed to delete memory %s: %s", name, exc)
        return flask.jsonify({"error": str(exc)}), 500

    return flask.jsonify({"status": "deleted", "name": entry.name})
