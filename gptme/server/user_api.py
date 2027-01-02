"""What gptme knows about the user: who they say they are, and its memories."""

import logging
from pathlib import Path

import flask
import tomlkit
import tomlkit.exceptions
from pydantic import BaseModel, Field

from ..config import load_user_config, set_config_value
from ..config.user import get_user_config_paths
from ..logmanager import list_conversations
from ..memory import MemoryEntry, MemoryRoot, MemoryStore
from ..memory.schema import MemoryParseError
from .api_v2_common import server_error
from .auth import require_auth
from .openapi_docs import ErrorResponse, api_doc_simple

logger = logging.getLogger(__name__)

user_api = flask.Blueprint("user_api", __name__)

_DEFAULT_NAME = "User"
_MAX_LENGTH = {"name": 100, "about": 4000, "response_preference": 4000}
_MAX_MEMORY_LENGTH = 100_000
# A memory saved without a scope lives with the folder of its conversation.
_RECENT_CONVERSATIONS = 200


class UserProfile(BaseModel):
    name: str = Field("", description="What to call the user, empty when not set")
    about: str = Field("", description="Who the user is and what they do")
    response_preference: str = Field("", description="How the user likes answers")


class MemoryOut(BaseModel):
    path: str = Field(..., description="File of the memory; identifies it")
    text: str = Field(..., description="What gptme remembers")
    scope: str = Field(..., description="user (everywhere) or where it applies")
    folder: str | None = Field(None, description="Folder it applies to, if not all")


class MemoryListResponse(BaseModel):
    memories: list[MemoryOut] = Field(..., description="All memories, by name")


class MemoryChange(BaseModel):
    path: str = Field(..., description="Path of the memory, as listed")
    shown_text: str = Field(..., description="Text the user saw before the change")
    text: str | None = Field(
        None, description="The new text; omit it, or send null, to forget"
    )


class _BadRequest(ValueError):
    """Answered with status 400."""


def _json_strings(allowed: set[str], nullable: str | None = None) -> dict[str, str]:
    """The request's JSON object, with only the allowed keys and string values.

    ``nullable`` is the key where null means the same as leaving it out.
    """
    data = flask.request.get_json(silent=True)
    if not isinstance(data, dict):
        raise _BadRequest("JSON body must be an object")
    if nullable is not None and data.get(nullable) is None:
        data.pop(nullable, None)
    for key, value in data.items():
        if key not in allowed:
            raise _BadRequest(f"Unknown field: {key}")
        if not isinstance(value, str):
            raise _BadRequest(f"{key} must be a string")
    return data


def _profile() -> dict[str, str]:
    user = load_user_config().user
    return UserProfile(
        name="" if user.name == _DEFAULT_NAME else user.name,
        about=user.about or "",
        response_preference=user.response_preference or "",
    ).model_dump()


def _is_set_locally(key: str) -> bool:
    """Whether config.local.toml, which wins over config.toml, sets ``key``."""
    _, local_path = get_user_config_paths()
    try:
        user = tomlkit.loads(local_path.read_text(encoding="utf-8")).get("user")
    except (OSError, UnicodeDecodeError, tomlkit.exceptions.TOMLKitError):
        return False
    return isinstance(user, dict) and key in user


@user_api.route("/api/v2/user/profile", methods=["GET"])
@require_auth
@api_doc_simple(responses={200: UserProfile, 500: ErrorResponse}, tags=["user"])
def api_user_profile():
    """Get what the user said about themselves."""
    try:
        return flask.jsonify(_profile())
    except Exception as e:
        logger.exception("Could not read the user profile")
        return server_error(e)


@user_api.route("/api/v2/user/profile", methods=["PUT"])
@require_auth
@api_doc_simple(
    request_body=UserProfile,
    responses={200: UserProfile, 400: ErrorResponse, 500: ErrorResponse},
    tags=["user"],
)
def api_user_profile_save():
    """Save what the user says about themselves. New conversations use it."""
    try:
        data = {k: v.strip() for k, v in _json_strings(set(_MAX_LENGTH)).items()}
        for key, value in data.items():
            if len(value) > _MAX_LENGTH[key]:
                raise _BadRequest(f"{key} is longer than {_MAX_LENGTH[key]} characters")
        if not data.get("name", "").isprintable():
            raise _BadRequest("name must be one line of text")
        before = _profile()
        for key, value in data.items():
            if value != before[key]:
                set_config_value(
                    f"user.{key}",
                    value or (_DEFAULT_NAME if key == "name" else ""),
                    reload=False,
                    local=_is_set_locally(key),
                )
        return flask.jsonify(_profile())
    except ValueError as e:
        return flask.jsonify({"error": str(e)}), 400
    except Exception as e:
        logger.exception("Could not save the user profile")
        return server_error(e)


def _memories() -> list[tuple[MemoryRoot, Path, MemoryEntry]]:
    """Every memory a conversation can load: its root, its workspace, the entry.

    The user-wide memories, and those of the folders of recent conversations.
    """
    workspaces: dict[Path, None] = {}
    for conversation in list_conversations(_RECENT_CONVERSATIONS, detail=False):
        workspace = Path(conversation.workspace)
        if conversation.workspace and workspace.is_dir():
            workspaces[workspace.resolve()] = None
    found = []
    seen: set[Path] = set()
    # Without a conversation the user-wide memories are still there.
    for workspace in [*workspaces, Path.home()]:
        for root in MemoryStore.from_workspace(workspace).roots:
            if root.path.resolve() in seen:
                continue
            seen.add(root.path.resolve())
            found += [
                (root, workspace, entry)
                for entry in MemoryStore([root]).entries()
                if entry.path is not None
            ]
    return sorted(found, key=lambda m: (m[0].scope != "user", m[2].name))


@user_api.route("/api/v2/user/memories", methods=["GET"])
@require_auth
@api_doc_simple(responses={200: MemoryListResponse, 500: ErrorResponse}, tags=["user"])
def api_user_memories():
    """List what gptme remembers, for all conversations and per folder."""
    try:
        memories = [
            MemoryOut(
                path=str(entry.path),
                text=entry.text,
                scope=root.scope,
                folder=str(workspace) if root.scope in ("project", "cc") else None,
            )
            for root, workspace, entry in _memories()
        ]
        return flask.jsonify(MemoryListResponse(memories=memories).model_dump())
    except Exception as e:
        logger.exception("Could not list memories")
        return server_error(e)


@user_api.route("/api/v2/user/memories", methods=["POST"])
@require_auth
@api_doc_simple(
    request_body=MemoryChange,
    responses={
        200: MemoryListResponse,
        400: ErrorResponse,
        404: ErrorResponse,
        409: ErrorResponse,
        500: ErrorResponse,
    },
    tags=["user"],
)
def api_user_memory_change():
    """Change the text of one memory, or forget it when no text is given."""
    try:
        data = _json_strings({"path", "shown_text", "text"}, nullable="text")
        if "path" not in data or "shown_text" not in data:
            raise _BadRequest("path and shown_text are required")
        text = data["text"].strip() if "text" in data else None
        if text == "":
            raise _BadRequest("text is empty; forget the memory instead")
        if text and len(text) > _MAX_MEMORY_LENGTH:
            raise _BadRequest(f"text is longer than {_MAX_MEMORY_LENGTH} characters")
        # Only a listed file can be changed, never any path a request names.
        match = next((m for m in _memories() if str(m[2].path) == data["path"]), None)
        if match is None:
            return flask.jsonify({"error": "gptme no longer remembers this"}), 404
        root, _workspace, entry = match
        assert entry.path is not None
        if entry.text != data["shown_text"]:
            return flask.jsonify({"error": "This memory has changed since"}), 409
        store = MemoryStore([root])
        if text is None:
            store.delete(entry)
        else:
            name = entry.path.stem
            if store.destination(name, root.scope) != entry.path:
                raise _BadRequest(f"Edit this memory in its file: {entry.path}")
            first, _, rest = text.partition("\n")
            store.save(name, first, rest.strip() or first, scope=root.scope)
    except (ValueError, MemoryParseError) as e:
        return flask.jsonify({"error": str(e)}), 400
    except Exception as e:
        logger.exception("Could not change a memory")
        return server_error(e)
    return api_user_memories()
