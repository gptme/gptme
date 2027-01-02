"""
OpenAPI documentation using pydantic dataclasses.

Simple decorator-based approach for existing function routes with automatic inference.
"""

import inspect
import logging
import re
from collections.abc import Callable
from typing import (
    Any,
    Union,
    get_args,
    get_origin,
    get_type_hints,
)

from flask import Blueprint, Response, current_app, jsonify
from pydantic import BaseModel, Field, SerializerFunctionWrapHandler, model_serializer

from gptme.__version__ import __version__

from ._macos_permissions import PermissionState
from .api_v2_common import _CONTENT_EDITABLE_TOOLS

# API versioning: the URL-prefix is the major version (/api/v2).
# Increment CONTRACT_REVISION for additive (backward-compatible) changes;
# increment API_VERSION and update the URL prefix for breaking changes.
API_VERSION = 2
# Revision 2 — BYOK warn-not-block: the /user/api-key endpoint now returns 200
# with an optional "warning" field for UNREACHABLE providers instead of 502.
# This is CONTRACT_REVISION (not API_VERSION) because:
#   - HTTP success/failure semantics are preserved: 200 = save accepted, 4xx = rejected.
#   - The "warning" field is optional and additive; existing clients that do not read
#     it continue to work (they just lose the UNREACHABLE notification).
#   - The 502 path was itself new in revision 1 (PR #3555) and had no stable consumers
#     outside the SetupWizard, which is updated in this PR to handle the new field.
# Revision 3 — conversation metadata: additive GET/PATCH
# /api/v2/conversations/<id>/metadata routes and the starred/description/tags/
# pinned_order list-item fields. Additive and backward compatible, so this is a
# CONTRACT_REVISION bump: clients can detect the capability instead of guessing
# whether starring returns 405 (gptme/gptme#5187).
# Revision 4 — optional macOS computer permission status.
# Revision 5 — transcript turns accept `role: system` with a structured
# `tool_call`. An older server silently skips the unknown role (HTTP 200,
# possibly `already_acked`), so a separately released voice sidecar needs the
# revision to tell whether tool-call turns are stored.
# Revision 6 — optional /api/v2 "default_workspace" (server --default-workspace),
# so clients can show where a new conversation will run before the first send.
CONTRACT_REVISION = 6

logger = logging.getLogger(__name__)

# Pydantic Models (auto-generate OpenAPI schemas)
# -----------------------------------------------


class ConversationListItem(BaseModel):
    """A conversation list item."""

    id: str = Field(..., description="Conversation ID")
    name: str = Field(..., description="Conversation name")
    path: str = Field(..., description="Conversation path")
    created: float = Field(..., description="Creation timestamp (Unix epoch)")
    modified: float = Field(..., description="Last-modified timestamp (Unix epoch)")
    last_updated: float = Field(
        ...,
        description="Alias for `modified` — last-updated timestamp (Unix epoch). Stable, webui-facing alias.",
    )
    messages: int = Field(..., description="Message count (legacy alias)")
    message_count: int = Field(
        ...,
        description="Message count — stable, webui-facing alias for `messages`.",
    )
    branches: int = Field(..., description="Branch count")
    workspace: str = Field(..., description="Workspace path")
    agent_name: str | None = Field(None, description="Agent name")
    agent_path: str | None = Field(None, description="Agent config path")
    agent_avatar: str | None = Field(None, description="Agent avatar filename")
    agent_urls: dict[str, str] | None = Field(
        None, description="Agent URLs (e.g. web, api)"
    )
    model: str | None = Field(None, description="Model name")
    total_cost: float = Field(0.0, description="Total cost")
    total_input_tokens: int = Field(0, description="Total input tokens")
    total_output_tokens: int = Field(0, description="Total output tokens")
    total_cache_read_tokens: int = Field(0, description="Total cache read tokens")
    last_message_role: str | None = Field(
        None, description="Last message role (user/assistant/system)"
    )
    last_message_preview: str | None = Field(
        None, description="Preview of the last message"
    )
    starred: bool = Field(False, description="Whether the conversation is starred")
    description: str | None = Field(None, description="Conversation description")
    tags: list[str] = Field(default_factory=list, description="Conversation tags")
    pinned_order: int | None = Field(None, description="Pinned sort order")


class Message(BaseModel):
    """A conversation message."""

    role: str = Field(..., description="Message role (user, assistant, system)")
    content: str = Field(..., description="Message content")
    timestamp: str = Field(..., description="Message timestamp")
    files: list[str] | None = Field(None, description="Associated files")
    call_id: str | None = Field(
        None, description="Tool call identifier for result messages"
    )


class Conversation(BaseModel):
    """A complete conversation."""

    name: str = Field(..., description="Conversation name")
    log: list[Message] = Field(..., description="Message history")
    workspace: str = Field(..., description="Workspace path")


class MessageCreateRequest(BaseModel):
    """Request to add a message."""

    role: str = Field(..., description="Message role")
    content: str = Field(..., description="Message content")
    files: list[str] | None = Field(None, description="Associated files")
    tools: list[str] | None = Field(
        None, description="Optional per-request tool allowlist"
    )
    branch: str = Field("main", description="Conversation branch")
    client_id: str | None = Field(
        None,
        description="Echoed in the message_added event (up to 100 characters). "
        "A message sent again with the same id is not saved twice.",
    )


class SteerRequest(BaseModel):
    """Request to steer a running turn."""

    content: str = Field(..., description="User message to add to the running turn")
    client_id: str | None = Field(
        None,
        description="Up to 100 characters. A message sent again with the same id "
        "is accepted but not queued twice, even if the turn has ended.",
    )


class GenerateRequest(BaseModel):
    """Request to generate a response."""

    model: str | None = Field(None, description="Model to use")
    stream: bool = Field(False, description="Enable streaming")
    branch: str = Field("main", description="Conversation branch")


class FileMetadata(BaseModel):
    """File metadata."""

    name: str = Field(..., description="File name")
    path: str = Field(..., description="File path")
    type: str = Field(..., description="File type: file or directory")
    size: int = Field(..., description="File size in bytes")
    modified: str = Field(..., description="Last modified timestamp")
    mime_type: str | None = Field(None, description="MIME type")


class ErrorResponse(BaseModel):
    """Error response."""

    error: str = Field(..., description="Error message")


class StatusResponse(BaseModel):
    """Generic status response."""

    status: str = Field(..., description="Operation status")


class ConversationResponse(BaseModel):
    """Response containing conversation data."""

    name: str = Field(..., description="Conversation name")
    log: list[dict] = Field(..., description="Message history as raw objects")
    logdir: str = Field(..., description="Conversation log directory path")
    workspace: str = Field(..., description="Workspace path")
    session: dict | None = Field(
        None,
        description="Most-recently-active session state (id, generating, last_error, running_job_since); omitted when no session exists",
    )


class ConversationListResponse(BaseModel):
    """Response containing a list of conversations."""

    conversations: list[ConversationListItem] = Field(
        ..., description="List of conversations"
    )


def _omit_schema_default(schema: dict[str, Any]) -> None:
    schema.pop("default", None)


class ConversationCreateRequest(BaseModel):
    """Request to create a new conversation."""

    config: dict = Field(default_factory=dict, description="Chat configuration")
    prompt: str = Field(
        default="full",
        description="Base system prompt selection; omit to inherit the workspace default",
        json_schema_extra=_omit_schema_default,
    )
    messages: list[dict] = Field(default_factory=list, description="Initial messages")

    @model_serializer(mode="wrap")
    def serialize_request(
        self, handler: SerializerFunctionWrapHandler
    ) -> dict[str, Any]:
        data = handler(self)
        # Preserve omission on the wire without accepting explicit null prompts.
        if "prompt" not in self.model_fields_set:
            data.pop("prompt", None)
        return data


class GenerateResponse(BaseModel):
    """Response from generation endpoint."""

    role: str = Field(..., description="Message role")
    content: str = Field(..., description="Generated content")
    stored: bool = Field(..., description="Whether message was stored")


# V2 API Models
# -------------


class ApiCapabilities(BaseModel):
    """Advertised server capabilities."""

    external_session_catalog: bool = Field(
        False,
        description="Whether read-only external session catalog listing is available",
    )
    external_session_transcript: bool = Field(
        False,
        description="Whether read-only external session transcript viewing is available",
    )


class DefaultWorkspaceInfo(BaseModel):
    """The deployment's default workspace for new conversations."""

    path: str = Field(..., description="Absolute workspace path")
    agent_name: str | None = Field(
        None, description="Agent name from the workspace's gptme.toml, if any"
    )


class ApiRootResponse(BaseModel):
    """Response from the V2 API root endpoint."""

    message: str = Field(..., description="API description")
    documentation: str = Field(..., description="Documentation URL")
    version: str = Field(..., description="gptme server version")
    api_version: int = Field(
        ..., description="API contract major version (URL-prefix axis)"
    )
    contract_revision: int = Field(
        ...,
        description="Additive contract revision; increments for backward-compatible changes",
    )
    capabilities: ApiCapabilities = Field(
        ..., description="Advertised optional server capabilities"
    )
    provider_configured: bool = Field(
        True,
        description="Whether an LLM provider is configured. False means the server started in degraded mode with no API keys or cloud auth. Clients should surface onboarding UI when false.",
    )
    default_workspace: DefaultWorkspaceInfo | None = Field(
        None,
        description="Workspace applied to new conversations that name none (server --default-workspace). Null means either they get an isolated per-conversation workspace (@log), or the caller is unauthenticated: the path is deployment detail, so it is only advertised to authenticated requests.",
    )


class ApiVersionResponse(BaseModel):
    """Response from the /api/v2/version endpoint."""

    api_version: int = Field(
        ..., description="API contract major version (URL-prefix axis)"
    )
    contract_revision: int = Field(
        ...,
        description="Additive contract revision; increments for backward-compatible changes",
    )


class UserApiKeySaveRequest(BaseModel):
    """Request to save a provider API key into user config."""

    provider: str = Field(..., description="Provider slug, e.g. anthropic or openai")
    api_key: str = Field(..., description="Provider API key to persist in [env]")
    model: str | None = Field(
        None,
        description="Optional fully qualified default model to persist in [env.MODEL]",
    )
    skip_validation: bool = Field(
        False,
        description="Skip live provider validation of the key (for testing or offline use)",
    )


class UserApiKeySaveResponse(BaseModel):
    """Response after persisting a provider API key."""

    status: str = Field(..., description="Operation status")
    provider: str = Field(..., description="Provider slug that was saved")
    env_var: str = Field(..., description="Env var written into user config")
    restart_required: bool = Field(
        True,
        description="Whether the running server must be restarted before the new key is guaranteed to take effect",
    )
    warning: str | None = Field(
        None,
        description="Non-blocking warning when the key was saved but could not be verified (e.g. provider unreachable)",
    )


class UserDefaultModelSaveRequest(BaseModel):
    """Request to save a default model into user config."""

    model: str = Field(
        ...,
        description="Fully qualified default model to persist in [env.MODEL]",
    )


class UserDefaultModelSaveResponse(BaseModel):
    """Response after persisting a default model."""

    status: str = Field(..., description="Operation status")
    model: str = Field(..., description="Fully qualified default model that was saved")
    restart_required: bool = Field(
        False,
        description="Whether the running server must be restarted before the new model is guaranteed to take effect",
    )


class UserFavoritesSaveRequest(BaseModel):
    """Request to save the user's favorite models."""

    favorites: list[str] = Field(
        ...,
        description="Fully-qualified model ids to store as favorites",
    )


class UserFavoritesSaveResponse(BaseModel):
    """Response after persisting favorite models."""

    status: str = Field(..., description="Operation status")
    favorites: list[str] = Field(..., description="Favorite model ids that were saved")


class UserConfigFileResponse(BaseModel):
    """Raw user config file contents plus path metadata."""

    content: str = Field(..., description="Raw TOML contents of config.toml")
    path: str = Field(..., description="Main config file path")
    write_target: str = Field(..., description="Config path writes are applied to")
    local_config_path: str = Field(..., description="Local override config path")
    local_config_exists: bool = Field(
        ..., description="Whether config.local.toml exists"
    )
    local_overrides_main: bool = Field(
        True, description="Whether local config values override main config values"
    )


class UserConfigFileSaveRequest(BaseModel):
    """Request to replace the raw user config file."""

    content: str = Field(..., description="Raw TOML contents to write to config.toml")


class UserConfigFileSaveResponse(UserConfigFileResponse):
    """Response after replacing the raw user config file."""

    status: str = Field(..., description="Operation status")


class McpServerConfigModel(BaseModel):
    """One ``[[mcp.servers]]`` entry. Secret env/header values read as ``***``."""

    name: str = Field(..., description="Unique server name")
    enabled: bool = Field(True, description="Whether the server is enabled")
    command: str = Field("", description="Command for stdio servers")
    args: list[str] = Field(default_factory=list, description="Command arguments")
    env: dict[str, str] = Field(
        default_factory=dict, description="Environment variables for the server"
    )
    url: str = Field("", description="URL for HTTP servers")
    headers: dict[str, str] = Field(
        default_factory=dict, description="HTTP headers for the server"
    )


class UserMcpConfigSaveRequest(BaseModel):
    """Structured ``[mcp]`` section of the user's main config.toml."""

    enabled: bool = Field(False, description="Whether MCP support is enabled")
    auto_start: bool = Field(False, description="Start MCP servers at startup")
    servers: list[McpServerConfigModel] = Field(
        default_factory=list, description="Configured MCP servers"
    )


class UserMcpConfigResponse(UserMcpConfigSaveRequest):
    """Structured ``[mcp]`` section plus the file it was read from."""

    path: str = Field(..., description="Main config file path")
    status: str | None = Field(None, description="Operation status (on save)")


class UserConfigFilePatchRequest(BaseModel):
    """Request to update one dotted key in the user config file."""

    key: str = Field(..., description="Dotted key path, for example env.MODEL")
    value: str | int | float | bool = Field(
        ...,
        description=(
            "JSON scalar value to persist at the key path. Strings remain "
            "strings; booleans and numbers keep their TOML type."
        ),
    )
    reload: bool = Field(
        True, description="Whether to reload gptme config after writing the value"
    )


class SubscriptionConnectRequest(BaseModel):
    """Request to start a subscription OAuth flow."""

    provider: str = Field(
        ...,
        description="Subscription provider: openai-subscription, grok-subscription, or openrouter",
    )


class SubscriptionConnectStartResponse(BaseModel):
    """Response when a subscription OAuth task is started."""

    task_id: str = Field(..., description="Opaque task ID to poll for status")
    status: str = Field("pending", description="Always 'pending' on creation")


class SubscriptionConnectStatusResponse(BaseModel):
    """Status of a running or completed subscription OAuth task."""

    task_id: str = Field(..., description="Opaque task ID")
    status: str = Field(
        ...,
        description="One of: pending, connected, error, cancelled",
    )
    provider: str = Field(..., description="Subscription provider slug")
    model: str | None = Field(
        None,
        description="Recommended default model after successful auth (provider/model)",
    )
    error: str | None = Field(None, description="Error message when status=error")
    oauth_url: str | None = Field(
        None,
        description=(
            "OAuth authorization URL. Set once the background thread starts the "
            "PKCE flow. On headless hosts the server skips opening a browser but "
            "keeps the PKCE callback alive so the client can display this URL "
            "for the user to finish authentication."
        ),
    )


class UserConfigFilePatchResponse(UserConfigFileResponse):
    """Response after updating one config value."""

    status: str = Field(..., description="Operation status")
    key: str = Field(..., description="Dotted key path that was updated")


class UserSettingsResponse(BaseModel):
    """Current user settings state (read-only snapshot)."""

    providers_configured: list[str] = Field(
        ...,
        description="Provider slugs that have an API key or OAuth token configured",
    )
    provider_sources: dict[str, dict[str, str | None]] = Field(
        default_factory=dict,
        description=(
            "Per-provider configuration metadata. Each entry includes "
            "`auth_source` (env var or `oauth`) and `effective_source` "
            "(`env`, `config.local.toml`, `config.toml`, or `oauth`)."
        ),
    )
    llm_proxy_configured: bool = Field(
        False,
        description=(
            "True when model calls go through a hosted LLM proxy "
            "(`LLM_PROXY_URL` and `LLM_PROXY_API_KEY` set), as on managed "
            "gptme.ai instances. Provider API keys are then platform-managed."
        ),
    )
    default_model: str | None = Field(
        None,
        description="Fully qualified default model from config, or null if unset",
    )
    default_model_source: str | None = Field(
        None,
        description=(
            "Where the current MODEL value comes from: `env`, `config.local.toml`, "
            "`config.toml`, or null if unset."
        ),
    )
    config_files: dict[str, str | bool] = Field(
        default_factory=dict,
        description=(
            "Paths and merge behavior for user config files, including the main "
            "config path, local override path, and the write target used by the UI."
        ),
    )


class AudioTranscriptionResponse(BaseModel):
    """Response from the speech-to-text transcription endpoint."""

    text: str = Field(..., description="Transcribed text")
    model: str = Field(
        ..., description="Fully qualified OpenRouter model used for transcription"
    )
    usage: dict[str, int | float] | None = Field(
        None,
        description=(
            "Optional usage/cost metadata returned by OpenRouter, such as "
            "seconds, tokens, and cost."
        ),
    )


class ExternalSessionListItem(BaseModel):
    """A read-only external session catalog item."""

    id: str = Field(..., description="Opaque external session identifier")
    session_id: str = Field(..., description="Underlying provider session identifier")
    harness: str = Field(..., description="Harness name")
    session_name: str | None = Field(None, description="Human-readable session name")
    project: str | None = Field(None, description="Associated project or workspace")
    model: str | None = Field(None, description="Model used by the session")
    started_at: str | None = Field(None, description="Session start timestamp")
    last_activity: str | None = Field(None, description="Last activity timestamp")
    capabilities: list[str] = Field(
        default_factory=list,
        description="Read-only capabilities available for this external session",
    )
    trajectory_path: str = Field(
        ...,
        description="Absolute path to the normalized transcript backing this catalog item",
    )


class ExternalSessionListResponse(BaseModel):
    """Response containing external session catalog items."""

    sessions: list[ExternalSessionListItem] = Field(
        ..., description="List of external sessions"
    )


class ExternalSessionErrorDetail(BaseModel):
    """Why the external session catalog could not be produced."""

    code: str = Field(
        ...,
        description=(
            "not_installed, import_failed, cli_broken, cli_outdated, "
            "provider_unavailable, or scan_failed"
        ),
    )
    message: str = Field(..., description="Human-readable error message")
    hint: str = Field(..., description="Actionable setup/retry guidance")
    diagnostics: list[str] = Field(
        default_factory=list,
        description="Safe provider-detection diagnostics (no environment values)",
    )


class ExternalSessionErrorResponse(BaseModel):
    """Error response for the external session catalog."""

    error: ExternalSessionErrorDetail


class ExternalSessionResponse(BaseModel):
    """Response containing a normalized external session transcript."""

    id: str = Field(..., description="Opaque external session identifier")
    transcript: dict = Field(
        ..., description="Normalized external session transcript payload"
    )


class ExternalSessionSteerErrorResponse(BaseModel):
    """Steering can fail during discovery or with a legacy string-valued error."""

    error: ExternalSessionErrorDetail | str


class ExternalSessionSteerResponse(BaseModel):
    """Response for a successful steer_inject operation."""

    status: str = Field(..., description="Always 'ok' on success")


class SessionResponse(BaseModel):
    """Session information response."""

    session_id: str = Field(..., description="Session ID")
    conversation_id: str = Field(..., description="Conversation ID")


class StepRequest(BaseModel):
    """Request to take a step in conversation."""

    reasoning_effort: str | None = Field(
        None,
        description="Conversation effort override; empty string restores inheritance. Omit or pass null to keep the saved setting.",
    )
    session_id: str = Field(..., description="Session ID")
    model: str | None = Field(None, description="Model to use")
    stream: bool = Field(True, description="Enable streaming")
    max_tokens: int | None = Field(
        None,
        description="Maximum response tokens for this step",
        ge=1,
    )
    temperature: float | None = Field(
        None,
        description="Sampling temperature override for this step (None = ChatConfig fallback). 0 = deterministic; max 1.0 for Anthropic, up to 2.0 for OpenAI.",
        ge=0.0,
        le=2.0,
    )
    top_p: float | None = Field(
        None,
        description="Top-p nucleus sampling override for this step (None = ChatConfig fallback).",
        ge=0.0,
        le=1.0,
    )
    branch: str = Field("main", description="Conversation branch")
    auto_confirm: bool | int = Field(False, description="Auto-confirm tools")
    use_acp: bool = Field(
        False,
        description=(
            "Route this session through an ACP subprocess for process-isolated execution. "
            "Sticky: once enabled for a session, all subsequent steps use ACP. "
            "The subprocess manages its own model; 'model' is ignored in ACP mode."
        ),
    )


class ToolConfirmRequest(BaseModel):
    """Request to confirm or modify tool execution."""

    session_id: str | None = Field(
        None,
        description="Session ID. Optional - if not provided, the tool will be found across all sessions for the conversation.",
    )
    tool_id: str = Field(..., description="Tool ID")
    action: str = Field(..., description="Action: confirm, edit, skip, auto")
    content: str | None = Field(
        None,
        description=(
            "Modified content (for edit action). Only supported for text-format "
            f"calls to {', '.join(sorted(_CONTENT_EDITABLE_TOOLS))}; edit is refused "
            "with 400 for native tool calls and all other tools — skip those calls instead."
        ),
    )
    count: int | None = Field(None, description="Auto-confirm count (for auto action)")


class ElicitRespondRequest(BaseModel):
    """Request to respond to an elicitation prompt from the agent."""

    elicit_id: str = Field(..., description="Elicitation request ID")
    action: str = Field(
        ...,
        description="Action: accept (provide value), decline, or cancel",
    )
    value: str | None = Field(
        None,
        description="Response value for text/choice/secret/confirmation/form types",
    )
    values: list[str] | None = Field(
        None,
        description="Selected values for multi_choice type",
    )


class InterruptRequest(BaseModel):
    """Request to interrupt generation."""

    session_id: str = Field(..., description="Session ID")


class TranscriptTurn(BaseModel):
    """A single transcript turn from a voice call."""

    role: str = Field(
        ...,
        description=(
            "Message role (user or assistant). system is accepted only for a "
            "turn with a turn_id and a tool_call; the server builds its text."
        ),
        pattern="^(user|assistant|system)$",
    )
    text: str = Field("", description="Transcript text content")
    tool_call: dict | None = Field(
        None,
        description=(
            "A realtime tool call made by the voice agent: name, status, "
            "duration_s, arguments (preview bounded to 200 chars) and at."
        ),
    )
    ended_at: float | None = Field(
        None, description="Unix timestamp when this turn ended"
    )
    turn_id: str | None = Field(
        None,
        description=(
            "Stable id of this turn within the call. When turns carry ids, "
            "deduplication is per turn, so a live call can post turns as they "
            "happen; without ids, the whole call is deduplicated by call_sid."
        ),
    )


class CallMetadata(BaseModel):
    """Metadata about a voice call."""

    call_sid: str = Field(
        ..., description="Twilio/voice provider call SID for idempotency"
    )
    source: str | None = Field(None, description="Call source (twilio, local, etc.)")
    duration_seconds: float | None = Field(None, description="Call duration in seconds")
    archive_path: str | None = Field(None, description="Path to archived call record")


class TranscriptRequest(BaseModel):
    """Request to append voice transcript turns to a conversation."""

    turns: list[TranscriptTurn] = Field(..., description="Transcript turns to append")
    call_metadata: CallMetadata = Field(
        ..., description="Call metadata for idempotency"
    )


class TranscriptResponse(BaseModel):
    """Response from appending voice transcript turns."""

    status: str = Field(..., description="Operation status (ok or already_acked)")
    conversation_id: str = Field(..., description="Conversation ID")
    messages_added: int = Field(..., description="Number of messages added")


class VoiceProviderStatus(BaseModel):
    """A realtime voice provider and whether it works on this server."""

    id: str = Field(..., description="Provider id (openai, grok)")
    label: str = Field(..., description="Display name")
    available: bool = Field(..., description="Whether calls can use it now")
    reason: str | None = Field(None, description="Why it is unavailable")


class VoiceStatusResponse(BaseModel):
    """Realtime voice availability, as configured on the server."""

    available: bool = Field(..., description="Whether any provider works")
    reason: str | None = Field(None, description="Why voice is unavailable")
    providers: list[VoiceProviderStatus] = Field(..., description="Providers")
    default_provider: str | None = Field(None, description="Provider used by default")


class VoiceSessionRequest(BaseModel):
    """Request a ticket for a voice call bound to a conversation."""

    provider: str | None = Field(
        None, description="Provider id; defaults to the server's default provider"
    )


class PreviewTicketResponse(BaseModel):
    """Ticket for showing one preview port in a sandboxed iframe."""

    ticket: str = Field(..., description="The ticket")
    path: str = Field(
        ..., description="Server path of the preview's root, with the ticket in it"
    )
    expires_in: float = Field(
        ..., description="Seconds without use after which the ticket ends"
    )


class VoiceSessionResponse(BaseModel):
    """Single-use ticket for opening the voice WebSocket.

    In gateway mode only ``mode``, ``provider`` and ``ticket_url`` are set.
    """

    provider: str = Field(..., description="Provider the call will use")
    ticket: str | None = Field(
        None, description="Single-use ticket for the WebSocket URL"
    )
    path: str | None = Field(
        None, description="WebSocket path; append ?ticket=<ticket>"
    )
    expires_in: float | None = Field(
        None, description="Seconds until the ticket expires"
    )
    mode: str | None = Field(
        None, description="'gateway' when a shared voice gateway takes the call"
    )
    ticket_url: str | None = Field(
        None, description="Gateway mode: endpoint that issues the call's ticket"
    )


class AgentCreateRequest(BaseModel):
    """Request to create a new agent."""

    name: str = Field(..., description="Agent name")
    template_repo: str = Field(..., description="Template repository URL")
    template_branch: str = Field(..., description="Template repository branch")
    fork_command: str | None = Field(
        None,
        description=(
            "Optional relative script under ./scripts/ in the cloned template "
            "(default: ./scripts/fork.sh). Arbitrary commands are rejected."
        ),
    )
    path: str = Field(..., description="Path where the agent will be created")
    project_config: dict | None = Field(
        None, description="Optional project configuration"
    )


class AgentCreateResponse(BaseModel):
    """Response from agent creation."""

    status: str = Field(..., description="Operation status")
    message: str = Field(..., description="Success message")
    initial_conversation_id: str = Field(..., description="Initial conversation ID")


class AgentInfoResponse(BaseModel):
    """Response containing agent information."""

    name: str = Field(..., description="Agent name")
    avatar: str | None = Field(None, description="Avatar path or URL")
    path: str | None = Field(None, description="Agent workspace path")


class ChatConfig(BaseModel):
    """Chat configuration."""

    name: str | None = Field(None, description="Conversation name")
    model: str | None = Field(None, description="Default model")
    reasoning_effort: str | None = Field(
        None,
        description="Conversation effort override; empty string restores inheritance",
    )
    tools: list[str] | None = Field(None, description="Enabled tools")
    workspace: str | None = Field(None, description="Workspace path")
    watch_autowake: bool = Field(
        True, description="Wake an idle conversation when model-armed work completes"
    )
    max_tokens: int | None = Field(
        None,
        description="Max tokens for the model's response (None = model default)",
        gt=0,
    )
    context_budget: float | int | None = Field(
        None,
        description=(
            "Compaction threshold as a window fraction (0<x≤1) or absolute tokens "
            "(integer >1; fractional values above 1 are rejected)"
        ),
        gt=0,
    )
    temperature: float | None = Field(
        None,
        description="Sampling temperature (None = env/constant default 0; 0 = deterministic; higher = more creative). Max 1.0 for Anthropic; up to 2.0 for OpenAI (values above 1.0 will fail for Anthropic).",
        ge=0.0,
        le=2.0,
    )
    top_p: float | None = Field(
        None,
        description="Top-p nucleus sampling (None = env/constant default 0.1)",
        ge=0.0,
        le=1.0,
    )
    tool_format: str | None = Field(None, description="Tool format (markdown/xml/tool)")
    stream: bool | None = Field(None, description="Stream model responses")
    interactive: bool | None = Field(None, description="Interactive mode")
    agent: str | None = Field(None, description="Agent path")
    system_prompt: str | None = Field(None, description="System prompt override")
    prompt: str | None = Field(
        None,
        description=(
            "Base prompt selection (full, short, none, or custom text). "
            "Changing a saved selection to null restores the workspace's [prompt] "
            "system default. Unchanged values, including null, preserve startup "
            "prompt choices."
        ),
    )
    approval_policy: str | None = Field(
        None,
        description=(
            "Saved tool approval policy: 'session' or 'ask' (unset means ask). "
            "Read-only here; ignored by config PATCH and conversation creation. "
            "Set it with PUT /api/v2/conversations/{id}/approval-policy."
        ),
    )


class ApprovalPolicyRequest(BaseModel):
    """Save or revoke a conversation's session-wide tool approval."""

    policy: str = Field(..., description="'session' to grant, 'ask' to revoke")


class ConversationConfigResponse(BaseModel):
    """A conversation's stored chat config (``[chat]``, ``[env]``, ``[mcp]``)."""

    chat: ChatConfig = Field(..., description="Chat settings")
    degraded: bool = Field(
        False,
        description="Recovered defaults are read-only until config.toml is repaired",
    )
    degraded_reason: str | None = Field(
        None, description="Recovery instructions for degraded config"
    )
    title: dict[str, Any] | None = Field(
        None,
        description=(
            "How `chat.name` was chosen: `origin` (auto, manual or unknown), "
            "`pinned` (automatic naming must not replace it) and `revision`, which "
            "changes with every title change"
        ),
    )
    env: dict[str, str] | None = Field(None, description="Environment overrides")
    mcp: dict[str, Any] | None = Field(None, description="MCP server configuration")
    inherited_mcp: dict[str, Any] | None = Field(
        None,
        description=(
            "Read-only user/project MCP state (switches and server names), set "
            "when the conversation has no `mcp` of its own"
        ),
    )
    workspace_path: str = Field(
        ...,
        description=(
            "Read-only absolute workspace path (`chat.workspace` may start with `~`)"
        ),
    )


class ConversationConfigPatchRequest(BaseModel):
    """Partial update of a conversation's chat config."""

    chat: ChatConfig | None = Field(None, description="Chat settings to update")
    title: dict[str, Any] | None = Field(
        None,
        description=(
            "Send `pinned` to protect the name or allow automatic naming again. "
            "An unchanged `pinned` sent with a new `chat.name` is not a choice: a "
            "rename pins, clearing the name unpins. "
            "With an outdated `revision`, `chat.name` and `pinned` are ignored and "
            "the newer title stays"
        ),
    )
    env: dict[str, str] | None = Field(None, description="Environment overrides")
    mcp: dict[str, Any] | None = Field(None, description="MCP server configuration")


class OkMessageResponse(BaseModel):
    """Simple success response."""

    ok: bool = Field(..., description="Whether the operation succeeded")
    message: str = Field(..., description="Human-readable result")


class SpeechRequest(BaseModel):
    """Text-to-speech request."""

    text: str = Field(..., description="Text to speak (max 1000 characters)")
    model: str | None = Field(None, description="OpenRouter speech model ID")
    voice: str | None = Field(None, description="Voice name for the model")


class JsonRpcRequest(BaseModel):
    """A2A JSON-RPC 2.0 request."""

    jsonrpc: str = Field("2.0", description="JSON-RPC version")
    id: str | int | None = Field(None, description="Request ID")
    method: str = Field(..., description="A2A method, e.g. SendMessage")
    params: dict[str, Any] | None = Field(None, description="Method parameters")


class JsonRpcResponse(BaseModel):
    """A2A JSON-RPC 2.0 response."""

    jsonrpc: str = Field("2.0", description="JSON-RPC version")
    id: str | int | None = Field(None, description="Request ID")
    result: dict[str, Any] | None = Field(None, description="Method result")
    error: dict[str, Any] | None = Field(None, description="Error object")


class ConversationMetadataResponse(BaseModel):
    """User-edited conversation metadata (metadata.toml sidecar)."""

    starred: bool = Field(False, description="Whether the conversation is starred")
    description: str | None = Field(None, description="Free-form description")
    tags: list[str] = Field(default_factory=list, description="Tags")
    pinned_order: int | None = Field(None, description="Sidebar pin position")


class ConversationMetadataPatchRequest(BaseModel):
    """Partial metadata update; ``null`` clears a field."""

    starred: bool | None = Field(None, description="Star or unstar")
    description: str | None = Field(None, description="Free-form description")
    tags: list[str] | None = Field(None, description="Tags")
    pinned_order: int | None = Field(None, description="Sidebar pin position")


class ConversationConfigUpdateResponse(BaseModel):
    """Result of a conversation config update."""

    status: str = Field(..., description="'ok' on success")
    message: str = Field(..., description="Human-readable result")
    config: ConversationConfigResponse = Field(..., description="Updated config")
    tools: list[str] = Field(..., description="Names of the tools now loaded")


class DeployStatusResponse(BaseModel):
    """Web UI staging deploy trigger configuration (never includes the token)."""

    enabled: bool = Field(..., description="Dev deploy trigger enabled")
    configured: bool = Field(..., description="Everything needed to trigger is set")
    repository: str = Field(..., description="GitHub owner/repo")
    workflow: str = Field(..., description="Workflow file name")
    ref: str = Field(..., description="Branch or tag to deploy")
    has_token: bool = Field(..., description="Whether a GitHub token is set")
    actions_url: str = Field(..., description="GitHub Actions URL")


class DeployTriggerResponse(BaseModel):
    """Staging deploy workflow queued."""

    status: str = Field(..., description="'queued'")
    message: str = Field(..., description="Human-readable result")
    repository: str = Field(..., description="GitHub owner/repo")
    workflow: str = Field(..., description="Workflow file name")
    ref: str = Field(..., description="Branch or tag deployed")
    actions_url: str = Field(..., description="GitHub Actions URL")


class MacOSComputerPermissions(BaseModel):
    """Preflight state in the gptme-server process."""

    screen_recording: PermissionState
    accessibility: PermissionState
    app: str | None = None


class ComputerStatusResponse(BaseModel):
    """Available computer-use backends."""

    screenshot_available: bool = Field(
        ...,
        description="A screenshot backend is present and Screen Recording is not known to be denied",
    )
    system: str = Field(..., description="Platform name (Linux / Darwin / Windows)")
    display: str | None = Field(None, description="$DISPLAY on Linux, null elsewhere")
    backends: dict[str, bool] = Field(..., description="Installed backend tools")
    macos_permissions: MacOSComputerPermissions | None = None
    screenshot_error: str | None = Field(
        None, description="Why the screenshot availability check failed, if it did"
    )


# Helper functions for automatic inference
# ----------------------------------------


def _parse_docstring(docstring: str | None) -> tuple[str, str]:
    """Parse docstring into summary and description."""
    if not docstring:
        return "", ""

    lines = [line.strip() for line in docstring.strip().split("\n") if line.strip()]
    if not lines:
        return "", ""

    summary = lines[0]
    description = "\n".join(lines[1:]) if len(lines) > 1 else ""

    return summary, description


def _infer_response_type(func: Callable) -> dict[int, type | None]:
    """Infer response types from function type annotations."""
    try:
        type_hints = get_type_hints(func)
        return_type = type_hints.get("return")

        if return_type is None:
            return {200: None}

        # Handle Union types (e.g., Union[SuccessResponse, ErrorResponse])
        if get_origin(return_type) is Union:
            # For now, just use the first non-None type as 200 response
            args = get_args(return_type)
            for arg in args:
                if (
                    arg is not type(None)
                    and isinstance(arg, type)
                    and issubclass(arg, BaseModel)
                ):
                    return {200: arg, 500: ErrorResponse}
            return {200: None}

        # Handle direct BaseModel subclasses
        if isinstance(return_type, type) and issubclass(return_type, BaseModel):
            return {200: return_type, 500: ErrorResponse}

        return {200: None}
    except Exception:
        logger.debug(
            "Failed to infer response type for %s", func.__name__, exc_info=True
        )
        return {200: None}


def _infer_request_body(func: Callable) -> type[BaseModel] | None:
    """Infer request body type from function parameters or annotations."""
    try:
        # First try to get from function annotations (for new style)
        type_hints = get_type_hints(func)

        # Look for parameters that are BaseModel subclasses (excluding path params)
        sig = inspect.signature(func)
        for param_name in sig.parameters:
            if param_name in ("logfile", "filename"):  # Skip path parameters
                continue

            param_type = type_hints.get(param_name)
            if (
                param_type
                and isinstance(param_type, type)
                and issubclass(param_type, BaseModel)
            ):
                return param_type

        return None
    except Exception:
        logger.debug(
            "Failed to infer request body for %s", func.__name__, exc_info=True
        )
        return None


def api_doc_simple(
    responses: dict[int, type | str | list[str] | None] | None = None,
    request_body: type[BaseModel] | None = None,
    parameters: list[dict[str, Any]] | None = None,
    tags: list[str] | None = None,
):
    """
    Simplified decorator that infers everything possible automatically.

    Use this for maximum automation - only specify what can't be inferred.
    """
    return api_doc(
        summary=None,  # Will be inferred from docstring
        description=None,  # Will be inferred from docstring
        responses=responses,
        request_body=request_body,
        parameters=parameters,  # Manual override for special cases
        tags=tags,
    )


def _convert_flask_path_to_openapi(flask_path: str) -> str:
    """Convert Flask route pattern to OpenAPI path pattern."""
    # Convert <type:param> or <param> to {param}
    # Handles string:, path:, int:, float:, etc.
    return re.sub(r"<(?:\w+:)?(\w+)>", r"{\1}", flask_path)


def _infer_parameters(func: Callable, rule_string: str) -> list[dict[str, Any]]:
    """Infer parameters from Flask route and function signature."""
    # Extract path parameters from route - handle all Flask parameter types
    path_params = re.findall(r"<(?:\w+:)?(\w+)>", rule_string)
    parameters = [
        {
            "name": param,
            "in": "path",
            "required": True,
            "schema": {"type": "string"},
            "description": f"{param.replace('_', ' ').title()} identifier",
        }
        for param in path_params
    ]

    # Try to infer query parameters from function signature
    try:
        sig = inspect.signature(func)
        for param_name, param in sig.parameters.items():
            if param_name in path_params or param_name in ("logfile", "filename"):
                continue

            # If parameter has a default value, it might be a query parameter
            if param.default is not inspect.Parameter.empty:
                param_type = "integer" if isinstance(param.default, int) else "string"
                parameters.append(
                    {
                        "name": param_name,
                        "in": "query",
                        "required": False,
                        "schema": {"type": param_type, "default": param.default},
                        "description": f"{param_name.replace('_', ' ').title()} parameter",
                    }
                )
    except Exception:
        logger.debug(
            "Failed to infer query parameters for %s", func.__name__, exc_info=True
        )

    return parameters


def _infer_tags(func: Callable) -> list[str]:
    """Infer tags from function module and name."""
    module_parts = func.__module__.split(".")
    if "api" in module_parts:
        # Extract meaningful parts after 'api'
        api_index = module_parts.index("api")
        if api_index + 1 < len(module_parts):
            return [module_parts[api_index + 1]]

    # Fallback to extracting from function name
    func_name = func.__name__
    if func_name.startswith("api_"):
        return [func_name[4:].split("_")[0]]

    return ["general"]


# Enhanced decorator for OpenAPI documentation
# --------------------------------------------

_endpoint_docs: dict[str, dict[str, Any]] = {}

# Common parameter objects for reuse across endpoints
CONVERSATION_ID_PARAM = {
    "name": "conversation_id",
    "in": "path",
    "required": True,
    "schema": {"type": "string"},
    "description": "Conversation ID",
}


def api_doc(
    summary: str | None = None,
    description: str | None = None,
    responses: dict[int, type | str | list[str] | None] | None = None,
    request_body: type | None = None,
    parameters: list[dict[str, Any]] | None = None,
    tags: list[str] | None = None,
):
    """
    Enhanced decorator to add OpenAPI documentation to endpoints.

    Automatically infers information from:
    - Function docstrings (summary/description)
    - Type annotations (response/request types)
    - Function signatures (parameters)
    - Module structure (tags)

    Manual parameters override automatic inference.
    """

    def decorator(func):
        endpoint = f"{func.__module__}.{func.__name__}"

        # Auto-infer from docstring if not provided
        if summary is None or description is None:
            auto_summary, auto_description = _parse_docstring(func.__doc__)
            final_summary = (
                summary or auto_summary or func.__name__.replace("_", " ").title()
            )
            final_description = description or auto_description
        else:
            final_summary = summary
            final_description = description

        # Auto-infer response types if not provided
        final_responses = responses or _infer_response_type(func)

        # Auto-infer request body if not provided
        final_request_body = request_body or _infer_request_body(func)

        # Auto-infer tags if not provided
        final_tags = tags or _infer_tags(func)

        _endpoint_docs[endpoint] = {
            "summary": final_summary,
            "description": final_description,
            "responses": final_responses,
            "request_body": final_request_body,
            "parameters": parameters,  # Will be inferred later when we have route info
            "tags": final_tags,
        }
        return func

    return decorator


def _create_base_spec() -> dict[str, Any]:
    """Create the base OpenAPI specification structure."""
    return {
        "openapi": "3.0.3",
        "info": {
            "title": "gptme API",
            "version": __version__,
            "description": "Personal AI assistant server API",
            "contact": {"name": "gptme", "url": "https://gptme.org"},
            "license": {
                "name": "MIT",
                "url": "https://github.com/gptme/gptme/blob/master/LICENSE",
            },
        },
        "servers": [{"url": "/", "description": "gptme server"}],
        "paths": {},
        "components": {"schemas": {}},
    }


def _collect_models_from_endpoints() -> set[type[BaseModel]]:
    """Collect all Pydantic models used in endpoint documentation."""
    model_classes_set: set[type[BaseModel]] = set()

    def collect_models_from_type(type_hint: Any) -> None:
        """Recursively collect BaseModel classes from type annotations."""
        if isinstance(type_hint, type) and issubclass(type_hint, BaseModel):
            model_classes_set.add(type_hint)
        elif hasattr(type_hint, "__origin__"):
            # Handle generic types like list[TaskResponse], dict[str, Model], etc.
            if hasattr(type_hint, "__args__"):
                for arg in type_hint.__args__:
                    collect_models_from_type(arg)

    # Collect models from all documented endpoints
    for doc in _endpoint_docs.values():
        # Collect from request body
        if doc.get("request_body"):
            collect_models_from_type(doc["request_body"])

        # Collect from responses
        for response_type in doc.get("responses", {}).values():
            if response_type:
                collect_models_from_type(response_type)

    return model_classes_set


def _generate_schemas(model_classes: set[type[BaseModel]]) -> dict[str, Any]:
    """Generate schemas for all collected models."""
    all_schemas: dict[str, Any] = {}

    # Sorted, so that the specification is the same on every run.
    for cls in sorted(model_classes, key=lambda cls: cls.__name__):
        try:
            # BaseModel has model_json_schema() method directly
            schema = cls.model_json_schema()

            # Add main schema
            all_schemas[cls.__name__] = schema

            # Extract any $defs and add them as top-level schemas
            if "$defs" in schema:
                for def_name, def_schema in schema["$defs"].items():
                    if def_name not in all_schemas:
                        all_schemas[def_name] = def_schema

                # Remove $defs from main schema since we've promoted them
                del schema["$defs"]

        except Exception:
            logger.warning(
                "Could not generate schema for %s", cls.__name__, exc_info=True
            )

    return all_schemas


def _update_schema_refs(all_schemas: dict[str, Any]) -> dict[str, Any]:
    """Update all references to point to components/schemas."""

    def update_refs(obj: Any) -> Any:
        if isinstance(obj, dict):
            if "$ref" in obj and obj["$ref"].startswith("#/$defs/"):
                # Convert $defs reference to components/schemas reference
                ref_name = obj["$ref"].split("/")[-1]
                obj["$ref"] = f"#/components/schemas/{ref_name}"
            return {k: update_refs(v) for k, v in obj.items()}
        if isinstance(obj, list):
            return [update_refs(item) for item in obj]
        return obj

    # Apply reference updates to all schemas
    updated_schemas = {}
    for schema_name, schema in all_schemas.items():
        updated_schemas[schema_name] = update_refs(schema)

    return updated_schemas


def _normalize_numeric_keywords(schema: dict) -> None:
    """Rewrite Pydantic numeric constraints into OpenAPI 3.0 (draft-04) form.

    Pydantic emits JSON-Schema 2020-12 keywords: numeric ``exclusiveMinimum`` /
    ``exclusiveMaximum`` and, for unions, the short ``gt``/``ge``/``lt``/``le``
    forms. OpenAPI 3.0's Schema Object uses draft-04 semantics instead, where
    ``minimum``/``maximum`` hold the bound and ``exclusiveMinimum`` /
    ``exclusiveMaximum`` are booleans.
    """
    if "ge" in schema:
        schema.setdefault("minimum", schema.pop("ge"))
    if "le" in schema:
        schema.setdefault("maximum", schema.pop("le"))

    lower = schema.pop("gt", schema.get("exclusiveMinimum"))
    if lower is not None and not isinstance(lower, bool):
        schema.pop("exclusiveMinimum", None)
        schema["minimum"] = lower
        schema["exclusiveMinimum"] = True

    upper = schema.pop("lt", schema.get("exclusiveMaximum"))
    if upper is not None and not isinstance(upper, bool):
        schema.pop("exclusiveMaximum", None)
        schema["maximum"] = upper
        schema["exclusiveMaximum"] = True


def _convert_to_openapi_nullable(schema: dict) -> dict:
    """Recursively convert Pydantic's anyOf nullable patterns to OpenAPI 3.0 format."""
    if isinstance(schema, dict):
        _normalize_numeric_keywords(schema)

        # Handle anyOf nullable patterns. Pydantic emits ``type: null`` members
        # inside anyOf for optional fields; OpenAPI 3.0 has no ``null`` type, so
        # strip the null member and mark the schema ``nullable`` instead. This
        # covers unions of any arity (e.g. ``str | int | None``), not just
        # two-member type+null patterns.
        if "anyOf" in schema:
            any_of_items = schema["anyOf"]
            if isinstance(any_of_items, list):
                non_null_items = [
                    item
                    for item in any_of_items
                    if not (isinstance(item, dict) and item.get("type") == "null")
                ]
                if len(non_null_items) < len(any_of_items) and non_null_items:
                    # Convert to OpenAPI 3.0 nullable format
                    new_schema = {k: v for k, v in schema.items() if k != "anyOf"}
                    if len(non_null_items) == 1:
                        new_schema.update(non_null_items[0])
                        new_schema["nullable"] = True
                    else:
                        # OpenAPI 3.0 only honours ``nullable`` next to a
                        # ``type``, so mark each typed member rather than
                        # the (typeless) anyOf wrapper.
                        new_schema["anyOf"] = [
                            {**item, "nullable": True}
                            if isinstance(item, dict) and "type" in item
                            else item
                            for item in non_null_items
                        ]

                    # If field has enum, add null to the allowed values
                    if "enum" in new_schema and None not in new_schema["enum"]:
                        new_schema["enum"] = new_schema["enum"] + [None]

                    # Recurse so merged/nested members (e.g. a union with its own
                    # numeric constraints) are normalized too. The null member is
                    # gone, so this terminates.
                    return _convert_to_openapi_nullable(new_schema)

        # Handle direct nullable patterns (type + default: null)
        elif (
            "type" in schema
            and "default" in schema
            and schema["default"] is None
            and "nullable" not in schema
            and schema["type"] != "null"
        ):
            # This is a field with default: null but not explicitly nullable
            new_schema = schema.copy()
            new_schema["nullable"] = True

            # If field has enum, add null to the allowed values
            if "enum" in new_schema and None not in new_schema["enum"]:
                new_schema["enum"] = new_schema["enum"] + [None]

            return new_schema

        # Recursively process all dictionary values
        return {k: _convert_to_openapi_nullable(v) for k, v in schema.items()}
    if isinstance(schema, list):
        return [_convert_to_openapi_nullable(item) for item in schema]
    return schema


def _process_route_parameters(
    view_func: Callable, rule_string: str, doc: dict[str, Any]
) -> list[dict[str, Any]]:
    """Process and merge route parameters from inference and manual specification."""
    # Always infer path parameters, then merge with manual parameters
    inferred_parameters = _infer_parameters(view_func, rule_string)
    manual_parameters = doc["parameters"] or []

    # Merge parameters, with manual parameters taking precedence
    final_parameters = []
    manual_param_names = {p["name"] for p in manual_parameters}

    # Add inferred path parameters that aren't manually overridden
    final_parameters = [
        param
        for param in inferred_parameters
        if param["name"] not in manual_param_names
    ]

    # Add manual parameters
    final_parameters.extend(manual_parameters)

    return final_parameters


def _create_method_spec(
    doc: dict[str, Any], method: str, final_parameters: list[dict[str, Any]]
) -> dict[str, Any]:
    """Create OpenAPI method specification for a single HTTP method."""
    method_spec: dict[str, Any] = {
        "summary": doc["summary"],
        "description": doc["description"],
        "tags": doc["tags"],
        "responses": {},
    }

    # Add responses with better descriptions
    for code, response_type in doc["responses"].items():
        if isinstance(response_type, (str, list)):
            # A MIME type string (or list of strings) documents a raw (non-JSON) body
            mime_types = (
                [response_type] if isinstance(response_type, str) else response_type
            )
            content = {}
            for mime in mime_types:
                if mime.startswith("text/"):
                    schema: dict[str, Any] = {"type": "string"}
                else:
                    schema = {"type": "string", "format": "binary"}
                content[mime] = {"schema": schema}
            description = ", ".join(mime_types) + " body"
            method_spec["responses"][str(code)] = {
                "description": description,
                "content": content,
            }
        elif response_type:
            # Get description from response model if available
            response_description = (
                getattr(response_type, "__doc__", None) or f"HTTP {code}"
            )
            method_spec["responses"][str(code)] = {
                "description": response_description,
                "content": {
                    "application/json": {
                        "schema": {
                            "$ref": f"#/components/schemas/{response_type.__name__}"
                        }
                    }
                },
            }
        else:
            # Handle non-JSON responses (like file downloads)
            if code == 200:
                method_spec["responses"][str(code)] = {
                    "description": "File download or binary content",
                    "content": {
                        "application/octet-stream": {
                            "schema": {"type": "string", "format": "binary"}
                        }
                    },
                }
            else:
                method_spec["responses"][str(code)] = {
                    "description": f"HTTP {code} response"
                }

    # Add request body with better validation
    if doc["request_body"] and method.lower() in ["post", "put", "patch"]:
        request_description = (
            getattr(doc["request_body"], "__doc__", None) or "Request body"
        )
        method_spec["requestBody"] = {
            "description": request_description,
            "required": True,
            "content": {
                "application/json": {
                    "schema": {
                        "$ref": f"#/components/schemas/{doc['request_body'].__name__}"
                    }
                }
            },
        }

    # Add parameters (inferred or manual)
    if final_parameters:
        method_spec["parameters"] = final_parameters

    return method_spec


def _add_flask_routes_to_spec(spec: dict[str, Any]) -> None:
    """Add Flask routes to the OpenAPI specification."""
    # Add documented endpoints
    for rule in current_app.url_map.iter_rules():
        if rule.endpoint.startswith("static") or rule.endpoint.startswith(
            "openapi_docs"
        ):
            continue

        # Get the actual view function to match decorator storage format
        try:
            view_func = current_app.view_functions[rule.endpoint]
            endpoint_key = f"{view_func.__module__}.{view_func.__name__}"
        except (KeyError, AttributeError):
            continue

        if endpoint_key not in _endpoint_docs:
            continue

        doc = _endpoint_docs[endpoint_key]
        path = _convert_flask_path_to_openapi(rule.rule)
        methods = (rule.methods or set()) - {"HEAD", "OPTIONS"}

        final_parameters = _process_route_parameters(view_func, rule.rule, doc)

        paths_dict = spec["paths"]
        if path not in paths_dict:
            paths_dict[path] = {}

        for method in sorted(methods):
            method_spec = _create_method_spec(doc, method, final_parameters)
            paths_dict[path][method.lower()] = method_spec


def generate_openapi_spec() -> dict[str, Any]:
    """Generate OpenAPI spec from documented endpoints and dataclasses."""
    # Create base specification
    spec = _create_base_spec()

    # Collect and process models
    model_classes_set = _collect_models_from_endpoints()
    all_schemas = _generate_schemas(model_classes_set)
    all_schemas = _update_schema_refs(all_schemas)

    # Apply nullable conversion to all schemas
    for schema_name in list(all_schemas.keys()):
        all_schemas[schema_name] = _convert_to_openapi_nullable(
            all_schemas[schema_name]
        )

    # Add all schemas to spec
    spec["components"]["schemas"].update(all_schemas)

    # Add Flask routes
    _add_flask_routes_to_spec(spec)

    # Apply conversion to parameter schemas in paths (after paths are populated)
    if "paths" in spec:
        spec["paths"] = _convert_to_openapi_nullable(spec["paths"])

    return spec


# Flask Blueprint
# ---------------

docs_api = Blueprint("openapi_docs", __name__, url_prefix="/api/docs")


@docs_api.route("/openapi.json")
def openapi_json():
    """Serve OpenAPI specification as JSON."""
    return jsonify(generate_openapi_spec())


# Swagger UI is loaded from unpkg on the same origin that owns the auth cookie,
# so every asset is pinned with Subresource Integrity and the page carries a CSP
# that only allows those pinned assets plus same-origin script (no inline JS).
# To bump the version, recompute each hash with:
#   curl -fsSL <url> | openssl dgst -sha384 -binary | openssl base64 -A
_SWAGGER_UI_BASE = "https://unpkg.com/swagger-ui-dist@5.9.0/"
_SWAGGER_UI_SRI = {
    "swagger-ui.css": "sha384-ZJ2d83jl4Lvr6GKYzXpvQUmu+8us6T5frIryNHoLuypLK61jUnnCWZWyyrnifLda",
    "swagger-ui-bundle.js": "sha384-yrdF3mlUytUBwQyEVFAdwuUKEC9Qqrf+IUCgFgho4O5O6irf77pMjv36FN4eTpQD",
    "swagger-ui-standalone-preset.js": "sha384-azzkurII4f+bjmZvm3hWhj7JezshyXtwobwneRyWCCIksK61Xi0Ry3xA2am9/TWp",
}
_SWAGGER_UI_CSP = "; ".join(
    [
        "default-src 'none'",
        f"script-src 'self' {_SWAGGER_UI_BASE}",
        # Swagger UI sets inline style attributes at runtime.
        f"style-src 'unsafe-inline' {_SWAGGER_UI_BASE}",
        "img-src 'self' data:",
        "font-src 'self' data:",
        "connect-src 'self'",
        "base-uri 'none'",
        "form-action 'none'",
        "frame-ancestors 'none'",
    ]
)


def _swagger_asset(name: str) -> str:
    return (
        f'src="{_SWAGGER_UI_BASE}{name}" integrity="{_SWAGGER_UI_SRI[name]}" '
        'crossorigin="anonymous"'
    )


@docs_api.route("/")
def swagger_ui():
    """Serve Swagger UI."""
    css = _SWAGGER_UI_BASE + "swagger-ui.css"
    html = f"""<!DOCTYPE html>
<html>
<head>
    <title>gptme API Documentation</title>
    <link rel="stylesheet" type="text/css" href="{css}" integrity="{_SWAGGER_UI_SRI["swagger-ui.css"]}" crossorigin="anonymous" />
</head>
<body>
    <div id="swagger-ui"></div>
    <script {_swagger_asset("swagger-ui-bundle.js")}></script>
    <script {_swagger_asset("swagger-ui-standalone-preset.js")}></script>
    <script src="/api/docs/swagger-init.js"></script>
</body>
</html>
"""
    response = Response(html, mimetype="text/html")
    response.headers["Content-Security-Policy"] = _SWAGGER_UI_CSP
    response.headers["X-Frame-Options"] = "DENY"
    return response


@docs_api.route("/swagger-init.js")
def swagger_init():
    """Bootstrap script for the Swagger UI page (kept out of line for the CSP)."""
    js = """window.onload = function () {
    SwaggerUIBundle({
        url: '/api/docs/openapi.json',
        dom_id: '#swagger-ui',
        deepLinking: true,
        validatorUrl: null,
        presets: [SwaggerUIBundle.presets.apis, SwaggerUIStandalonePreset],
        layout: 'StandaloneLayout'
    });
};
"""
    return Response(js, mimetype="text/javascript")
