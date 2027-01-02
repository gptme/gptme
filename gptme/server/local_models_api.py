"""Offer the model servers that run next to gptme (Ollama, LM Studio) in setup."""

import logging

import flask
from flask import request
from pydantic import BaseModel, Field

from ..config import get_config
from ..llm.local_discovery import (
    context_window_problem,
    running_local_servers,
    save_discovered_provider,
)
from .api_v2 import _persist_default_model
from .auth import require_auth
from .openapi_docs import ErrorResponse, UserDefaultModelSaveResponse, api_doc

logger = logging.getLogger(__name__)

local_models_api = flask.Blueprint("local_models_api", __name__)


class LocalModelServer(BaseModel):
    """A model server found on the computer gptme-server runs on."""

    name: str = Field(..., description="Provider name, e.g. ollama")
    display_name: str = Field(..., description="Name to show, e.g. Ollama")
    models: list[str] = Field(..., description="Models it offers")


class LocalModelServersResponse(BaseModel):
    """Running model servers that have at least one model."""

    servers: list[LocalModelServer]


class LocalModelSaveRequest(BaseModel):
    """Choice of a model on a local server."""

    provider: str = Field(..., description="Provider name from the list")
    model: str = Field(..., description="One of its models")
    allow_small_context: bool = Field(
        False, description="Save it although its context window is too small"
    )


@local_models_api.route("/api/v2/user/local-models", methods=["GET"])
@require_auth
@api_doc(
    summary="List local model servers",
    description="Look for Ollama and LM Studio on the server's own computer.",
    responses={200: LocalModelServersResponse},
    tags=["user"],
)
def api_local_models():
    """List the running local model servers and their models."""
    return flask.jsonify(
        {
            "servers": [
                {
                    "name": server.candidate.name,
                    "display_name": server.candidate.display_name,
                    "models": list(server.models),
                }
                for server in running_local_servers(get_config().user.providers)
            ]
        }
    )


@local_models_api.route("/api/v2/user/local-models", methods=["POST"])
@require_auth
@api_doc(
    summary="Use a local model",
    description=(
        "Save a running local model server as a provider and its model as the "
        "default, and apply both to the running server when possible."
    ),
    request_body=LocalModelSaveRequest,
    responses={
        200: UserDefaultModelSaveResponse,
        400: ErrorResponse,
        404: ErrorResponse,
        422: ErrorResponse,
    },
    tags=["user"],
)
def api_use_local_model():
    """Save a local model server and make its model the default."""
    body = request.get_json(silent=True)
    if not isinstance(body, dict):
        return flask.jsonify({"error": "JSON body must be an object"}), 400
    name, model = body.get("provider"), body.get("model")
    if not isinstance(name, str) or not isinstance(model, str):
        return flask.jsonify({"error": "provider and model must be strings"}), 400

    # The address comes from our own list, never from the request.
    servers = running_local_servers(get_config().user.providers)
    server = next((s for s in servers if s.candidate.name == name), None)
    if server is None or model not in server.models:
        return flask.jsonify({"error": f"{model} is not running here any more"}), 404

    # Loads the model, which can take a while.
    problem = (
        None
        if body.get("allow_small_context") is True
        else context_window_problem(server, model)
    )
    if problem:
        return flask.jsonify({"error": problem, "code": "context_too_small"}), 422

    full_model = save_discovered_provider(server, model)
    restart_required = _persist_default_model(full_model)
    logger.info("Saved local model %s", full_model)
    return flask.jsonify(
        {"status": "ok", "model": full_model, "restart_required": restart_required}
    )
