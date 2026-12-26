"""Search conversations by what was said in them."""

from dataclasses import asdict
from typing import TYPE_CHECKING

import flask
from pydantic import BaseModel, Field

from ..logmanager import conversations as conversations_module
from ..logmanager.search import search_text
from . import api_v2
from .auth import require_auth
from .openapi_docs import ErrorResponse, api_doc_simple

if TYPE_CHECKING:
    from ..logmanager.conversations import ConversationMeta

search_api = flask.Blueprint("search_api", __name__)

# What a person waits for before "Search older ones too" is the better answer.
_TIMEOUT = 1.5
_MAX_LIMIT = 50


class TextHitOut(BaseModel):
    id: str = Field(..., description="Conversation ID")
    name: str = Field(..., description="Conversation name")
    modified: float = Field(..., description="Unix time of the last change")
    message_index: int = Field(..., description="0-based position in the log")
    role: str = Field(..., description="Who said it")
    before: str = Field(..., description="The line up to the match")
    match: str = Field(..., description="The match as written")
    after: str = Field(..., description="The rest of the line")


class TextSearchResponse(BaseModel):
    hits: list[TextHitOut] = Field(..., description="Newest conversation first")
    searched: int = Field(..., description="Conversations looked at in this request")
    next_cursor: str | None = Field(
        None, description="Pass as cursor to search older conversations; null when done"
    )


@search_api.route("/api/v2/search/messages")
@require_auth
@api_doc_simple(
    responses={200: TextSearchResponse, 400: ErrorResponse},
    tags=["conversations-v2"],
    parameters=[
        {
            "name": "q",
            "in": "query",
            "required": True,
            "schema": {"type": "string"},
            "description": "Text to find in user and assistant messages (any case)",
        },
        {
            "name": "limit",
            "in": "query",
            "schema": {"type": "integer", "default": 20},
            "description": f"Maximum number of conversations to return (up to {_MAX_LIMIT})",
        },
        {
            "name": "cursor",
            "in": "query",
            "schema": {"type": "string"},
            "description": "next_cursor of the previous response, to go on with older conversations",
        },
    ],
)
def api_search_messages():
    """Search what was said in conversations.

    Newest conversations first. Stops after a short time or at ``limit`` hits
    and then returns ``next_cursor``, with which the search goes on. A
    conversation that changed in between can be returned again.
    """
    query = flask.request.args.get("q", "").strip()
    if not query:
        return flask.jsonify({"error": "q is required"}), 400
    try:
        limit = int(flask.request.args.get("limit", 20))
        if limit <= 0:
            raise ValueError
    except ValueError:
        return flask.jsonify({"error": "limit must be a positive integer"}), 400

    # The cached list of the sidebar when it is warm, else a scan.
    conversations = sorted(
        api_v2._search_source(conversations_module.get_logs_dir(), detail=False),
        key=lambda conv: (conv.modified, conv.id),
        reverse=True,
    )
    position = ""
    changed: list[ConversationMeta] = []
    seen = conversations[0].modified if conversations else 0.0
    if raw_cursor := flask.request.args.get("cursor"):
        # A place in the list, then the newest change searched so far.
        position, _, seen_raw = raw_cursor.rpartition("|")
        try:
            modified, conv_id = api_v2._parse_conversation_cursor(position)
            seen = float(seen_raw)
        except ValueError:
            return flask.jsonify({"error": "invalid cursor"}), 400
        cursor = (modified, conv_id or "")
        # A new message moves a conversation to the top, maybe before its turn
        # came, so what changed since the last page is searched first. Oldest
        # change first: stopping among them moves on only the second part.
        changed = [c for c in reversed(conversations) if c.modified > seen]
        conversations = [c for c in conversations if (c.modified, c.id) < cursor]

    result = search_text(
        changed + conversations, query, limit=min(limit, _MAX_LIMIT), timeout=_TIMEOUT
    )
    hits = []
    for hit in result.hits:
        item = asdict(hit)
        conv = item.pop("conversation")
        hits.append(item | {key: conv[key] for key in ("id", "name", "modified")})
    next_cursor = None
    if stopped_at := result.stopped_at:
        if result.searched <= len(changed):
            seen = stopped_at.modified
        else:
            position = api_v2._encode_conversation_cursor(stopped_at)
            seen = changed[-1].modified if changed else seen
        next_cursor = f"{position}|{seen:.17g}"
    return flask.jsonify(
        {
            "hits": hits,
            "searched": result.searched,
            "next_cursor": next_cursor,
        }
    )
