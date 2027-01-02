"""
V2 API for gptme server with improved control flow and conversation management.

This module contains the main conversation CRUD endpoints for the V2 API.
Session management, tool execution, and agent creation are handled by separate modules.
"""

import contextlib
import hashlib
import hmac
import json
import logging
import os
import re
import shutil
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from base64 import b64encode
from collections import deque
from collections.abc import Callable, Iterable
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import wait as futures_wait
from dataclasses import asdict, fields, replace
from datetime import datetime, timezone
from itertools import islice
from pathlib import Path, PurePath
from typing import TYPE_CHECKING, Any, BinaryIO, Literal, NamedTuple, cast, get_args

import flask
import tomlkit
from dateutil.parser import isoparse
from flask import request

from gptme.__version__ import __version__
from gptme.config import (
    ChatConfig,
    Config,
    get_config,
    load_user_config,
    save_default_model,
    set_config,
    set_config_value,
)
from gptme.credentials import get_stored_api_key
from gptme.llm import (
    PROVIDER_API_KEYS,
    get_provider_from_model,
    list_available_providers,
    rebuild_client,
)
from gptme.llm.constants import OPENROUTER_APP_HEADERS
from gptme.llm.models import (
    PROVIDERS,
    RECOMMENDED_MODELS,
    Provider,
    _apply_model_filters,
    get_default_model,
    get_model,
    get_recommended_model,
    set_default_model,
)
from gptme.llm.models.listing import _fetch_models_parallel
from gptme.llm.models.types import CustomProvider, is_custom_provider
from gptme.llm.oauth_signin import raise_if_cancelled
from gptme.llm.provider_plugins import discover_provider_plugins
from gptme.llm.recovery import restore_provider_reason
from gptme.llm.validate import (
    ApiKeyValidationStatus,
    validate_api_key_status,
)
from gptme.prompts import _loaded_agent_files_var, get_prompt
from gptme.prompts.workspace import mark_no_workspace

from ..commands import handle_cmd
from ..commands.base import as_command_output
from ..commands.resume_prompt import saved_prompt_args, stamp_prompt_args
from ..config import get_project_config
from ..config.chat import chat_config_lock
from ..config.models import (
    MCPConfig,
    MCPServerConfig,
    _stringify_env,
    is_mcp_secret_key,
    mcp_server_destination,
    mcp_servers_by_name,
)
from ..config.user import (
    InvalidConfigError,
    _back_up_before_reencoding,
    _parse_mcp_config,
    _read_config_text,
    _write_config_text,
    get_default_model_source,
    get_user_config_env_source,
    get_user_config_paths,
    get_user_config_runtime_info,
)
from ..constants import color_to_hex, env_agent_color
from ..dirs import get_logs_dir
from ..logmanager import (
    ConversationMeta,
    Log,
    LogManager,
    get_conversation_meta_direct,
    get_user_conversations,
)
from ..logmanager import conversations as conversations_module
from ..logmanager.fork import copy_messages_for_fork as _copy_messages_for_fork
from ..logmanager.fork import (
    copy_workspace_for_fork,
    point_messages_at_workspace_copy,
)
from ..logmanager.manager import UnreadableConversationError
from ..logmanager.metadata import (
    MetadataUnreadableError,
    read_metadata,
    update_metadata,
    validate_metadata_patch,
)
from ..message import Message
from ..profiles import get_profile, is_read_only_profile
from ..prompt_queue import (
    PromptQueueError,
    append_steer_prompts,
    client_id_in_transcript,
    client_id_is_queued,
    discard_stranded_steers,
    drain_prompt_queue,
    queue_prompt,
    withdraw_queued_client_id,
)
from ..tools import (
    clear_tools,
    get_toolchain,
    get_tools,
    init_tools,
    restrict_tools_for_read_only,
    set_read_only_session,
    with_direct_function_calls,
)
from ..tools.base import ToolFormat
from ..util.content import is_message_command
from ..util.uri import URI, FilePath, is_uri, parse_file_reference
from .api_v2_agents import agents_api
from .api_v2_common import (
    _MCP_SECRET_KEY_RE,
    _REDACT_SENTINEL,
    ConfigChangedEvent,
    MessageAddedEvent,
    _abs_to_rel_workspace,
    _conversation_config_response,
    _default_conversation_tools,
    _init_request_tools,
    _load_execution_config,
    _redact_mcp_secret_values,
    _resolve_requested_tools,
    _tools_unset,
    _unknown_tool_error,
    _validate_branch,
    _validate_conversation_id,
    client_file_hashes,
    fold_multiline_strings,
    msg2dict,
    unfold_multiline_strings,
    uploaded_file_size,
)
from .api_v2_sessions import SessionManager, _publish_tool_state, sessions_api
from .approval_policy import clear_approval_policy
from .auth import is_authenticated, require_auth
from .command_output import capture_printed, printed_note
from .conversation_listing import ConversationListing
from .external_sessions import (
    CLIExternalSessionProvider,
    ExternalSessionProviderStatus,
    ExternalSessionScanError,
    SessionScan,
    get_external_session_provider,
    get_external_session_provider_status,
    reset_external_session_provider_cache,
)
from .metrics import record_cache_result, update_conversation_metrics
from .openapi_docs import (
    API_VERSION,
    CONTRACT_REVISION,
    CONVERSATION_ID_PARAM,
    ApiRootResponse,
    ApiVersionResponse,
    AudioTranscriptionResponse,
    ConversationConfigPatchRequest,
    ConversationConfigResponse,
    ConversationConfigUpdateResponse,
    ConversationCreateRequest,
    ConversationListResponse,
    ConversationMetadataPatchRequest,
    ConversationMetadataResponse,
    ConversationResponse,
    DeployStatusResponse,
    DeployTriggerResponse,
    ErrorResponse,
    ExternalSessionErrorResponse,
    ExternalSessionListResponse,
    ExternalSessionResponse,
    ExternalSessionSteerErrorResponse,
    ExternalSessionSteerResponse,
    MessageCreateRequest,
    SessionResponse,
    StatusResponse,
    SteerRequest,
    SubscriptionConnectRequest,
    SubscriptionConnectStartResponse,
    SubscriptionConnectStatusResponse,
    UserApiKeySaveRequest,
    UserApiKeySaveResponse,
    UserConfigFilePatchRequest,
    UserConfigFilePatchResponse,
    UserConfigFileResponse,
    UserConfigFileSaveRequest,
    UserConfigFileSaveResponse,
    UserDefaultModelSaveRequest,
    UserDefaultModelSaveResponse,
    UserFavoritesSaveRequest,
    UserFavoritesSaveResponse,
    UserMcpConfigResponse,
    UserMcpConfigSaveRequest,
    UserSettingsResponse,
    api_doc,
    api_doc_simple,
)
from .pending_approvals import (
    _discard_pending_approvals,
    _has_queued_execution,
    clear_pending_approvals,
    save_pending_approvals,
)
from .session_cwd import run_command_at_cwd
from .workspace_api import _open_beneath, _send_raw

if TYPE_CHECKING:
    from .session_catalog import ExternalScanCache, ExternalSessionInput, RuntimeState

logger = logging.getLogger(__name__)

# Commands that ask when given no argument, and take the answer as one.
_COMMANDS_TAKING_THE_ANSWER = {"/fork", "/impersonate", "/rename", "/replay"}

# Raster image extensions allowed for user avatars.
# SVG excluded: can embed <script> tags (XSS via crafted SVG).
_ALLOWED_AVATAR_EXTS = {".jpg", ".jpeg", ".png", ".gif", ".webp", ".ico"}

# Commands that must not run in server mode:
# - exit/restart: terminate or restart the server process
# - edit: launches an interactive $EDITOR subprocess, blocking the worker thread
# - delete/rm (without --force): calls input() waiting for stdin that never arrives
# - export: writes a local HTML file as a CLI operation, not a server download
_SERVER_BLOCKED_COMMANDS = {"exit", "restart", "edit", "delete", "rm", "export"}


def _parse_conversation_cursor(raw: str) -> tuple[float, str | None]:
    """Parse a conversation pagination cursor.

    Supports both the legacy numeric timestamp cursor and the opaque composite
    cursor returned by the paginated API: ``<modified>|<quoted-conversation-id>``.
    """
    if "|" not in raw:
        return float(raw), None

    modified_raw, quoted_conv_id = raw.split("|", 1)
    if not quoted_conv_id:
        raise ValueError("missing conversation id")
    return float(modified_raw), urllib.parse.unquote(quoted_conv_id)


def _encode_conversation_cursor(conv: ConversationMeta) -> str:
    """Encode a stable pagination cursor for a conversation."""
    return f"{conv.modified:.17g}|{urllib.parse.quote(conv.id, safe='')}"


_TRUTHY_ENV_VALUES = {"1", "true", "yes", "on"}
_DEFAULT_OPENROUTER_STT_MODEL = "openai/whisper-1"
_MAX_TRANSCRIPTION_AUDIO_BYTES = 25 * 1024 * 1024
# Attachment references per request, counted across every message in it.
_DEFAULT_MAX_ATTACHMENTS = 1000


def _max_attachments() -> int:
    raw = os.environ.get("GPTME_SERVER_MAX_ATTACHMENTS", "").strip()
    try:
        value = int(raw) if raw else _DEFAULT_MAX_ATTACHMENTS
    except ValueError:
        value = 0
    if value <= 0:
        logger.warning("Ignoring invalid GPTME_SERVER_MAX_ATTACHMENTS=%r", raw)
        return _DEFAULT_MAX_ATTACHMENTS
    return value


def _too_many_attachments(
    count: int, limit: int | None = None
) -> tuple[flask.Response, int] | None:
    """413 when a request references more files than allowed (duplicates count)."""
    if limit is None:
        limit = _max_attachments()
    if count <= limit:
        return None
    return flask.jsonify(
        {"error": f"Too many file attachments: {count} (limit {limit} per request)"}
    ), 413


_SUPPORTED_TRANSCRIPTION_FORMATS = {"wav", "mp3", "flac", "m4a", "ogg", "webm", "aac"}


def _env_truthy(name: str) -> bool:
    return os.environ.get(name, "").strip().lower() in _TRUTHY_ENV_VALUES


def _guess_audio_format(filename: str | None, mimetype: str | None) -> str | None:
    """Infer an OpenRouter STT audio format from filename or MIME type."""
    if mimetype:
        mime_key = mimetype.split(";", 1)[0].strip().lower()
        mime_map = {
            "audio/aac": "aac",
            "audio/flac": "flac",
            "audio/m4a": "m4a",
            "audio/mp3": "mp3",
            "audio/mp4": "m4a",
            "audio/mpeg": "mp3",
            "audio/ogg": "ogg",
            "audio/wav": "wav",
            "audio/webm": "webm",
            "audio/x-wav": "wav",
        }
        if mime_key in mime_map:
            return mime_map[mime_key]

    if filename:
        suffix = Path(filename).suffix.lower().lstrip(".")
        if suffix in _SUPPORTED_TRANSCRIPTION_FORMATS:
            return suffix
    return None


def _transcribe_audio_with_openrouter(
    audio_bytes: bytes, audio_format: str, model: str, language: str | None = None
) -> dict:
    """Call OpenRouter's STT endpoint and return the decoded JSON response."""
    config = get_config()
    api_key = config.get_env("OPENROUTER_API_KEY") or get_stored_api_key("openrouter")
    if not api_key:
        raise ValueError("OpenRouter is not configured on this server")

    payload: dict[str, object] = {
        "model": model,
        "input_audio": {
            "data": b64encode(audio_bytes).decode("ascii"),
            "format": audio_format,
        },
    }
    if language:
        payload["language"] = language

    req = urllib.request.Request(
        "https://openrouter.ai/api/v1/audio/transcriptions",
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            **OPENROUTER_APP_HEADERS,
        },
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=60) as response:
        return cast(dict, json.loads(response.read().decode("utf-8")))


def _get_webui_deploy_config() -> dict[str, object]:
    """Return web UI deploy trigger config without exposing the GitHub token."""
    repository = os.environ.get("GPTME_WEBUI_DEPLOY_REPOSITORY", "gptme/gptme").strip()
    workflow = os.environ.get("GPTME_WEBUI_DEPLOY_WORKFLOW", "").strip()
    ref = os.environ.get("GPTME_WEBUI_DEPLOY_REF", "master").strip()
    token = os.environ.get("GPTME_WEBUI_GITHUB_TOKEN") or os.environ.get("GITHUB_TOKEN")
    enabled = _env_truthy("GPTME_WEBUI_ENABLE_DEV_DEPLOY")

    actions_url = (
        f"https://github.com/{repository}/actions/workflows/{workflow}"
        if workflow
        else f"https://github.com/{repository}/actions"
    )

    return {
        "enabled": enabled,
        "configured": enabled
        and bool(token)
        and "/" in repository
        and bool(workflow)
        and bool(ref),
        "repository": repository,
        "workflow": workflow,
        "ref": ref,
        "has_token": bool(token),
        "actions_url": actions_url,
    }


def _get_webui_deploy_inputs() -> dict[str, object] | None:
    raw_inputs = os.environ.get("GPTME_WEBUI_DEPLOY_INPUTS_JSON")
    if not raw_inputs:
        return None

    try:
        inputs = json.loads(raw_inputs)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid GPTME_WEBUI_DEPLOY_INPUTS_JSON: {exc}") from exc

    if not isinstance(inputs, dict):
        raise ValueError("GPTME_WEBUI_DEPLOY_INPUTS_JSON must be a JSON object")

    return inputs


def _is_valid_image_content(path: "Path", fobj: "BinaryIO | None" = None) -> bool:
    """Validate file content is a recognised image format using Pillow.

    Extension checks can be bypassed by renaming a file; this validates the
    actual content via magic-byte / header parsing.  Pillow is already a hard
    runtime dependency (needed for vision support), so no extra install cost.

    Pass ``fobj`` to validate an already-open handle instead of reopening the
    path by name (which follows symlinks and blocks on a FIFO). The caller's
    handle is never closed here, and is rewound for the caller to serve.
    """
    try:
        from PIL import Image, UnidentifiedImageError

        img = Image.open(fobj if fobj is not None else path)
        try:
            _ = img.format  # triggers format detection from file content
        finally:
            if fobj is None:  # never close the caller's handle
                img.close()
        if fobj is not None:
            fobj.seek(0)
        return True
    except (UnidentifiedImageError, FileNotFoundError, IsADirectoryError, OSError):
        return False
    except Exception:
        logger.warning("Unexpected error validating image %s", path, exc_info=True)
        return False


def _validate_model_input(model: str, expected_provider: str | None = None) -> str:
    """Validate a fully qualified provider/model identifier."""
    trimmed_model = model.strip()
    if not trimmed_model:
        raise ValueError("model must not be empty")
    if "/" not in trimmed_model:
        raise ValueError("model must be fully qualified as provider/model")

    provider, model_name = trimmed_model.split("/", 1)
    get_provider_from_model(trimmed_model)  # custom and plugin providers count too
    if not model_name.strip():
        raise ValueError("model must include a model name after the provider prefix")
    if expected_provider and provider != expected_provider:
        raise ValueError(
            f"Model {trimmed_model} does not match provider {expected_provider}"
        )
    return trimmed_model


def _saved_model_and_effort(
    conversation_id: str,
) -> tuple[str | None, str | None, str | None]:
    """The stored model and reasoning effort, plus the model that effort
    resolves against (which may come from the server default or workspace)."""
    logdir = get_logs_dir() / conversation_id
    if not (logdir / "config.toml").is_file():
        return None, None, None
    try:
        saved = ChatConfig.from_logdir(logdir, create_workspace=False)
        effective = _effective_model_for_effort_validation(saved)
    except Exception:
        return None, None, None
    model = saved.model.strip() if isinstance(saved.model, str) else None
    return model, saved.reasoning_effort, effective


def _validate_conversation_model(model: str) -> None:
    """Reject a conversation model the next step could not run.

    A qualified ``provider/model`` must name a built-in, configured or plugin
    provider; that is the check that fails the step. A bare name must be a
    known model or a provider name, since it has no provider to route to
    otherwise. Unknown model names under a known provider stay allowed:
    providers ship models before gptme's metadata lists them, and those run
    with fallback metadata.
    """
    model = model.strip()
    if not model:
        return
    if "/" in model:
        get_provider_from_model(model)  # raises "Unknown provider: ..."
        if not model.split("/", 1)[1].strip():
            raise ValueError(
                "model must include a model name after the provider prefix"
            )
    else:
        # A bare provider name (e.g. a configured custom provider) selects that
        # provider's default model; check it before resolving the name as a
        # model, which a custom provider without default_model cannot do.
        try:
            get_provider_from_model(f"{model}/")
            return
        except ValueError:
            pass
        if get_model(model).provider == "unknown":
            raise ValueError(
                f"Unknown model: {model} (use a fully qualified provider/model)"
            )


def _effective_model(
    chat_config: ChatConfig, *, fresh_workspace: bool = False
) -> str | None:
    """The model that will answer: the conversation's own, the server default, or
    the workspace's MODEL. A step resolves it in the same order.

    The web UI leaves chat.model out until the user picks one, so code that needs
    to know the model must not read chat.model alone.

    ``fresh_workspace``: the conversation gets a new, empty workspace, so no
    project config applies whatever ``chat_config.workspace`` currently points at.
    """
    model = chat_config.model
    if not model:
        default = get_default_model()
        model = default.full if default else None
        if not model:
            model = (
                Config(user=load_user_config(), project=None)
                if fresh_workspace
                else Config.from_workspace(workspace=chat_config.workspace)
            ).get_env("MODEL")
    return model.strip() if isinstance(model, str) else None


def _effective_model_for_effort_validation(
    chat_config: ChatConfig, *, fresh_workspace: bool = False
) -> str | None:
    """Resolve the model effort validation should use.

    PUT and PATCH must use the model that will answer, so an unsupported effort is
    rejected before it is saved. An inherited effort needs no capability check.
    """
    if not chat_config.reasoning_effort:
        return None
    return _effective_model(chat_config, fresh_workspace=fresh_workspace)


def _append_conversation_system_prompt(
    messages: list[Message], system_prompt: str | None
) -> None:
    """Append a conversation-local system prompt override when configured."""
    if system_prompt:
        messages.append(Message("system", system_prompt))


# Finds the hint in conversations created with an earlier wording, too.
_WEBUI_HTML_HINT_START = "Output format: you are in a web interface."
_WEBUI_HTML_HINT = (
    f"{_WEBUI_HTML_HINT_START} It renders Markdown: write text, tables, plans "
    "and comparisons in Markdown, not HTML. A ```html block shows its source "
    "code first, with the live page behind a Preview tab, so use one only for "
    "something interactive or drawn that Markdown cannot show, and never to "
    "repeat a file you saved."
)


def _append_webui_html_hint(
    messages: list[Message], *, prompt: str = "full", preserve: bool = False
) -> None:
    """Append the web UI HTML hint when this conversation uses it.

    ``preserve=True`` skips the env-var check so an already-present hint is
    kept across config PATCHes even when ``GPTME_SERVE_HTML_HINT=false``.
    Record eligibility on the startup prompt so ``none`` can suppress the text
    without losing provenance or opting terminal conversations into the hint.
    """
    if (
        not preserve
        and os.environ.get("GPTME_SERVE_HTML_HINT", "true").lower() == "false"
    ):
        return
    if messages:
        messages[0] = replace(
            messages[0],
            metadata={**(messages[0].metadata or {}), "webui_html_hint": True},
        )
    if prompt == "none":
        return
    messages.append(Message("system", _WEBUI_HTML_HINT))


# Settings the startup prompt does not depend on. A field missing here costs a
# rebuild, never a stale prompt.
_PROMPT_NEUTRAL_CHAT_FIELDS = (
    "name",
    "reasoning_effort",
    "stream",
    "no_confirm",
    "watch_autowake",
    "approval_policy",
    "max_tokens",
    "context_budget",
    "temperature",
    "top_p",
)


def _startup_prompt_affected(before: ChatConfig, after: ChatConfig) -> bool:
    """Whether a config change can alter the startup prompt.

    Compares values: the web UI sends the whole config back on every save.
    """
    neutral = {name: getattr(before, name) for name in _PROMPT_NEUTRAL_CHAT_FIELDS}
    return replace(after, **neutral) != before


def _resolve_conversation_system_prompt(chat_config: ChatConfig) -> str | None:
    """Return the conversation prompt, falling back to the server default profile."""
    if chat_config.system_prompt:
        return chat_config.system_prompt

    server_default_profile = flask.current_app.config.get("SERVER_DEFAULT_PROFILE")
    if not server_default_profile:
        return None

    profile = get_profile(server_default_profile)
    if profile and profile.system_prompt:
        return profile.system_prompt
    return None


def _resolve_prompt_tool_format(chat_config: ChatConfig) -> ToolFormat:
    """Resolve the tool format used to build the system prompt.

    Precedence: explicit config > model default > markdown. The model default is
    deliberately *not* persisted into ``chat_config.tool_format`` — step
    execution resolves the same way in ``session_step.py`` via
    ``chat_config.tool_format or model_meta.default_tool_format``. Every prompt
    rebuild (conversation creation and config PATCH) must use this so the system
    prompt and the step parser agree on how tool calls are represented.
    """
    if chat_config.tool_format:
        return chat_config.tool_format

    if model := _effective_model(chat_config):
        try:
            model_default = get_model(model).default_tool_format
            if model_default:
                return model_default
        except (KeyError, ValueError, AttributeError):
            pass
    return "markdown"


def _generate_fork_conversation_id() -> str:
    """Generate a reasonably unique conversation id for forked copies."""
    timestamp = datetime.now(tz=timezone.utc).isoformat().replace(":", "-")
    return f"chat-{timestamp}-{time.time_ns() % 1_000_000_000:09d}"


def _get_optional_string_list_field(
    req_json: dict, field: str
) -> list[str] | None | tuple[flask.Response, int]:
    """Return an optional list[str] field or a 400 response."""
    value = req_json.get(field)
    if value is None:
        return None
    if not isinstance(value, list) or not all(isinstance(item, str) for item in value):
        return flask.jsonify({"error": f"{field} must be a list of strings"}), 400
    return value


_BAD_FILE_PATH_ERROR = "File paths must not contain NUL bytes or unencodable characters"


def _is_unresolvable_path_str(f_str: str) -> bool:
    """True if ``Path(f_str).resolve()`` would raise ``ValueError`` (not ``OSError``).

    A NUL byte raises "embedded null byte"; a lone surrogate (JSON ``"\\ud800"``)
    raises ``UnicodeEncodeError`` from ``os.lstat``. Both are a 500 unless screened.
    """
    if "\x00" in f_str:
        return True
    try:
        os.fsencode(f_str)
    except UnicodeEncodeError:
        return True
    return False


def _resolve_message_file_reference(
    f_str: str, workspace: Path | None
) -> FilePath | tuple[flask.Response, int]:
    """Resolve an attachment, or the 400 for a file:// URI, an absolute path, or
    a path escaping ``workspace``.

    The path is resolved once, so the checked path is the one returned.
    ``workspace=None`` stands for a workspace that doesn't exist yet: an "@log"
    one is created empty, so nothing in it can be a link and only a lexical
    ``..`` escapes it. The result is then the normalized relative path.
    """
    if is_uri(f_str):
        uri = parse_file_reference(f_str)
        assert isinstance(uri, URI)
        # file:// still points at local server paths and must not bypass workspace checks.
        if uri.scheme == "file":
            return (
                flask.jsonify(
                    {"error": "file:// URIs are not supported for message attachments"}
                ),
                400,
            )
        return uri

    f = Path(f_str)
    # ``anchor`` also catches the Windows drive-relative (``D:x``) and rooted (``\x``)
    # forms: not absolute, but a join with them discards the workspace.
    if f.is_absolute() or f.anchor:
        return (
            flask.jsonify({"error": f"Absolute file paths are not supported: {f}"}),
            400,
        )
    if workspace is None:
        full = Path(os.path.normpath(f))
        escapes = full.parts[:1] == ("..",)
    else:
        full = (workspace / f).resolve()
        escapes = not full.is_relative_to(workspace)
    if escapes:
        return flask.jsonify({"error": f"File path escapes workspace: {f}"}), 400
    return full


def _validate_message_file_references(
    files: list[str],
    workspace: Path,
    logdir: Path | None = None,
    keep: dict[str, FilePath] | None = None,
) -> list[FilePath] | tuple[flask.Response, int]:
    """Validate local message attachments stay within the conversation workspace.

    Uploads live in ``<logdir>/attachments/`` and the upload endpoint returns
    logdir-relative paths, so an existing ``attachments/...`` file under
    *logdir* resolves there (contained to that directory). Everything else
    resolves against *workspace*; the two are the same dir for ``@log``.

    *keep* maps the client-visible path of a file the message already has to
    its stored path. A resent entry keeps that exact file, so a round-trip edit
    never repoints it at a same-named file in the other directory.
    """
    file_paths: list[FilePath] = []
    for f_str in files:
        if keep and f_str in keep:
            file_paths.append(keep[f_str])
            continue
        if _is_unresolvable_path_str(f_str):
            return flask.jsonify({"error": _BAD_FILE_PATH_ERROR}), 400
        f = Path(f_str)
        if logdir is not None and not is_uri(f_str) and f.parts[:1] == ("attachments",):
            attachments_root = (logdir / "attachments").resolve()
            uploaded = (logdir / f).resolve()
            try:
                is_upload = (
                    uploaded.is_relative_to(attachments_root) and uploaded.is_file()
                )
            except OSError:
                # Python <3.14 Path.is_file() re-raises ENAMETOOLONG for an
                # over-long component; treat that as "not an upload".
                is_upload = False
            if is_upload:
                file_paths.append(uploaded)
                continue
        resolved = _resolve_message_file_reference(f_str, workspace)
        if isinstance(resolved, tuple):
            return resolved
        file_paths.append(resolved)
    return file_paths


def _persist_default_model(model: str) -> bool:
    """Persist the default model to [models].default and try to apply in-process.

    Returns True if a restart is still required to guarantee the change takes effect.
    """
    save_default_model(model, reload=False)
    return not _apply_default_model(model)


def _apply_default_model(model: str) -> bool:
    """Make model the default of the running server. Returns False if a restart is needed."""
    model_meta = get_model(model)
    try:
        from gptme.llm import init_llm

        init_llm(cast(Provider, model_meta.provider))
        set_default_model(model_meta)
        flask.current_app.config["SERVER_DEFAULT_MODEL"] = model_meta
        from .session_models import SessionManager

        SessionManager.set_server_default_model(model_meta.full)
        return True
    except Exception:
        logger.warning(
            "Could not apply default model %s in-process; restart required",
            model,
            exc_info=True,
        )
        return False


def _validate_api_key_input(api_key: str) -> str:
    """Apply lightweight sanity checks before persisting a user-supplied API key."""
    trimmed = api_key.strip()
    if not trimmed:
        raise ValueError("API key is empty")
    if len(trimmed) > 4096:
        raise ValueError("API key is too long")
    if any(ord(ch) < 32 or ord(ch) == 127 for ch in trimmed):
        raise ValueError("API key contains control characters")
    return trimmed


# Matches TOML section headers: [section] or [section.subsection]
_SECTION_HEADER_RE = re.compile(r"^\s*\[([^\]]+)\]")

# A key is secret when the keyword appears anywhere in it (``AWS_SECRET_ACCESS_KEY``,
# ``Authorization``), the same rule as ``MCP_SECRET_KEY_RE`` in gptme.config.models.
_SECRET_KEYWORD = r"(?:api[_-]?key|secret|password|token|auth)"
# Key sub-patterns: bare (`API_KEY`), double-quoted (`"API_KEY"`), or single-quoted (`'API_KEY'`).
_SECRET_KEY_BARE = rf"(?<![\w-])[\w-]*{_SECRET_KEYWORD}[\w-]*(?![\w-])"
_SECRET_KEY_DQUOTED = rf'"[^"\n]*{_SECRET_KEYWORD}[^"\n]*"'
_SECRET_KEY_SQUOTED = rf"'[^'\n]*{_SECRET_KEYWORD}[^'\n]*'"
_SECRET_KEY_ANY = rf"(?:{_SECRET_KEY_BARE}|{_SECRET_KEY_DQUOTED}|{_SECRET_KEY_SQUOTED})"

# One pattern per TOML string form, each confined to one line; multi-line strings
# are folded onto one first.
# Group 1: key + '= <opening quote>'  Group 2: value  Group 3: closing quote
_SECRET_KEY_TRIPLE_DOUBLE_RE = re.compile(
    rf'(?i)({_SECRET_KEY_ANY}\s*=\s*""")(.*?)(""")',
)
_SECRET_KEY_TRIPLE_SINGLE_RE = re.compile(
    rf"(?i)({_SECRET_KEY_ANY}\s*=\s*''')(.*?)(''')",
)
# Basic strings may contain backslash escapes, including an escaped quote.
_SECRET_KEY_DOUBLE_RE = re.compile(
    rf'(?i)({_SECRET_KEY_ANY}\s*=\s*"(?!""))((?:[^"\\\n]|\\.)*)(")',
)
_SECRET_KEY_SINGLE_RE = re.compile(
    rf"(?i)({_SECRET_KEY_ANY}\s*=\s*'(?!''))([^'\n]*)(')",
)
_SECRET_KEY_PATTERNS = [
    _SECRET_KEY_TRIPLE_DOUBLE_RE,
    _SECRET_KEY_TRIPLE_SINGLE_RE,
    _SECRET_KEY_DOUBLE_RE,
    _SECRET_KEY_SINGLE_RE,
]


def _redact_secrets(content: str) -> str:
    """Replace secret values in TOML config content with the redaction sentinel."""
    content = fold_multiline_strings(content)
    for pat in _SECRET_KEY_PATTERNS:
        content = pat.sub(rf"\g<1>{_REDACT_SENTINEL}\g<3>", content)
    return unfold_multiline_strings(content)


_NAME_LINE_RE = re.compile(r"""^\s*name\s*=\s*(["'])(.*?)\1""")
_INLINE_NAME_RE = re.compile(r"""\bname\s*=\s*(["'])(.*?)\1""")
# `env = {`: the key an inline table is assigned to; tells unnamed siblings apart.
_INLINE_OWNER_RE = re.compile(r"""([\w.-]+)\s*=\s*$""")
# `env.` in `env.X_TOKEN = ...`: the dotted prefix of a secret key.
_DOTTED_PREFIX_RE = re.compile(r"""((?:[\w-]+\.)+)$""")


def _inline_entries(line: str) -> tuple[list[tuple[int, int, str | None]], int]:
    """Return inline tables and the unquoted comment's start (or EOF).

    Each table is (start, end, identity), outermost first.

    An outermost table's identity is its own ``name``: the ``name = ...`` key
    directly inside it (not in a nested table), wherever it appears, since
    inline-table keys have no order. A nested table, and an unnamed outermost
    one, is identified by the key it is assigned to (``=env``), so ``env`` and
    ``headers`` inside one named entry stay apart.
    """
    depth_at: list[int] = []
    in_string: list[bool] = []  # a `name = ...` inside a string is not a key
    spans: list[list] = []  # [start, end, depth], in order of appearance
    open_spans: list[list] = []
    depth, quote = 0, ""
    escaped = False
    comment_start = len(line)
    for i, ch in enumerate(line):
        depth_at.append(depth)
        in_string.append(bool(quote))
        if quote:
            if escaped:
                escaped = False
            elif quote == '"' and ch == "\\":
                escaped = True
            elif ch == quote:
                quote = ""
        elif ch in "\"'":
            quote = ch
        elif ch == "#":
            comment_start = i
            break
        elif ch == "{":
            depth += 1
            spans.append([i, len(line), depth])
            open_spans.append(spans[-1])
        elif ch == "}" and depth:
            depth -= 1
            open_spans.pop()[1] = i
    entries: list[tuple[int, int, str | None]] = []
    for start, end, span_depth in spans:
        name = None
        if span_depth == 1:
            name = next(
                (
                    n.group(2)
                    for n in _INLINE_NAME_RE.finditer(
                        line, start, min(end, comment_start)
                    )
                    if depth_at[n.start()] == 1 and not in_string[n.start()]
                ),
                None,
            )
        if name is None and (owner := _INLINE_OWNER_RE.search(line[:start])):
            name = f"={owner.group(1)}"
        entries.append((start, end, name))
    return entries, comment_start


def _secret_slots(text: str) -> list[list[tuple[tuple, re.Match]]]:
    """For each line, the secret values on it with a stable identity ("slot").

    A slot is (table, inline entry name, key, occurrence). The table is its
    header path plus, for ``[[array]]`` entries and their sub-tables, the
    entry's ``name`` when it has one, so deleting or reordering named entries
    (e.g. ``[[providers]]``) does not shift secrets onto another entry.
    Unnamed entries fall back to their position. Every secret on a line gets
    its own slot, including several in one inline table.
    """
    lines = text.splitlines(keepends=True)
    # Pass 1: split into tables, and find each table's own `name = ...` line.
    tables: list[list] = [["", None]]
    table_of_line: list[int] = []
    for line in lines:
        sm = _SECTION_HEADER_RE.match(line)
        if sm:
            tables.append([sm.group(1).strip(), None])
        elif tables[-1][1] is None and (nm := _NAME_LINE_RE.match(line)):
            tables[-1][1] = nm.group(2)
        table_of_line.append(len(tables) - 1)
    # Pass 2: a stable identity per table.
    ids: list[tuple] = []
    seen: dict[tuple, int] = {}
    current_entry: dict[str, tuple] = {}  # [[path]] -> identity of its open entry
    for header, name in tables:
        is_aot = header.startswith("[")
        path = header.strip("[] ")
        parent = next(
            (
                current_entry[p]
                for p in sorted(current_entry, key=len, reverse=True)
                if path.startswith(p + ".")
            ),
            None,
        )
        base = (path, is_aot, parent, name if is_aot else None)
        ids.append((*base, seen.get(base, 0)))
        seen[base] = seen.get(base, 0) + 1
        if is_aot:
            current_entry[path] = ids[-1]
    # Pass 3: slots for every secret value on every non-header line.
    result: list[list[tuple[tuple, re.Match]]] = []
    occurrences: dict[tuple, int] = {}
    for i, line in enumerate(lines):
        slots: list[tuple[tuple, re.Match]] = []
        if not _SECTION_HEADER_RE.match(line):
            # Commented-out secrets get their own slots, so adding or deleting
            # a comment does not shift the occurrence of a live key.
            entries, comment_start = _inline_entries(line)
            matches = sorted(
                (m for pat in _SECRET_KEY_PATTERNS for m in pat.finditer(line)),
                key=lambda m: m.start(),
            )
            end = 0
            for m in matches:
                if m.start() < end:
                    # e.g. `token='x'` inside a double-quoted secret value
                    continue
                end = m.end()
                key = m.group(1).split("=")[0].strip().strip("\"'").lower()
                if prefix := _DOTTED_PREFIX_RE.search(line[: m.start()]):
                    key = prefix.group(1).lower() + key
                # The inline tables the secret sits in, outermost first, by
                # name or owner key (several entries can share a line, and
                # one entry can hold `env` and `headers`).
                entry = tuple(n for a, b, n in entries if a < m.start() < b)
                comment = m.start() >= comment_start
                where = (ids[table_of_line[i]], entry, "#" * comment + key)
                slots.append(((*where, occurrences.get(where, 0)), m))
                occurrences[where] = occurrences.get(where, 0) + 1
        result.append(slots)
    return result


def _restore_redacted_secrets(incoming: str, original: str) -> str:
    """Restore sentinel placeholders with the real values from the on-disk file.

    When the webui reads a redacted config and then submits it back via PUT,
    any field that still holds the sentinel should preserve the real on-disk
    value rather than writing the placeholder. Each sentinel is matched to the
    on-disk secret with the same slot (see ``_secret_slots``): same table
    (array entries by ``name``), same key, same position on its line.

    Raises ValueError for a sentinel with no saved secret in its slot (e.g. a
    renamed entry), rather than writing a literal ``***`` over the secret.
    """
    incoming = fold_multiline_strings(incoming)
    originals = {
        slot: m.group(2)
        for line_slots in _secret_slots(fold_multiline_strings(original))
        for slot, m in line_slots
    }
    incoming_slots = _secret_slots(incoming)
    # Live secrets still in the text; a live key the user commented out is not.
    kept = {slot for line_slots in incoming_slots for slot, _ in line_slots}
    lines = incoming.splitlines(keepends=True)
    result_lines: list[str] = []
    for line, line_slots in zip(lines, incoming_slots):
        out, pos = [], 0
        for slot, m in line_slots:
            if m.group(2) != _REDACT_SENTINEL:
                continue
            if slot not in originals and slot[2].startswith("#"):
                # A live key commented out in the editor: keep its value in
                # the comment so re-enabling it does not lose the secret.
                live = next(
                    (
                        s
                        for s in originals
                        if s[:3] == (*slot[:2], slot[2][1:]) and s not in kept
                    ),
                    None,
                )
                if live is None:
                    continue  # a stray comment: leave its `***` as written
                kept.add(live)
                slot = live
            if slot not in originals:
                table = slot[0][0] or "top level"
                raise ValueError(
                    f"[{table}] {slot[2]} is redacted but has no saved value "
                    "to keep; enter the real value"
                )
            out.append(line[pos : m.start(2)] + originals[slot])
            pos = m.end(2)
        result_lines.append("".join(out) + line[pos:])
    return unfold_multiline_strings("".join(result_lines))


def _get_user_config_file_response(content: str) -> dict[str, str | bool]:
    """Return raw config text with the same path metadata as user settings.

    Secret values (API keys etc.) are redacted with ``***`` before being
    included in the response as defense in depth.
    """
    runtime_info = get_user_config_runtime_info()
    return {
        "content": _redact_secrets(content),
        "path": runtime_info["config_path"],
        "write_target": runtime_info["write_target"],
        "local_config_path": runtime_info["local_config_path"],
        "local_config_exists": runtime_info["local_config_exists"],
        "local_overrides_main": runtime_info["local_overrides_main"],
        "runtime_config_path": runtime_info["runtime_config_path"],
        "runtime_config_exists": runtime_info["runtime_config_exists"],
        "runtime_is_defaults": runtime_info["runtime_is_defaults"],
    }


def _keep_user_config_if_loadable(config_file: Path, original: bytes | None) -> None:
    """Restore ``original`` and raise ValueError if the strict loader rejects
    the config just written; a rejected write must not stay on disk, where it
    would fail every later config load (gptme/gptme#6190)."""
    try:
        load_user_config()
    except (AttributeError, KeyError, TypeError, ValueError) as exc:
        if original is None:
            config_file.unlink(missing_ok=True)
        else:
            # Verbatim bytes: the original may not be valid UTF-8.
            config_file.write_bytes(original)
        raise ValueError(f"Invalid config: {exc}") from exc


def _read_user_config_file_text() -> str:
    """Read config.toml, creating the default file first if it is missing."""
    config_file, _local_path = get_user_config_paths()
    if not config_file.exists():
        load_user_config()
    return _read_config_text(config_file)


# Serialises atomic read-modify-write of the user config file.
_config_write_lock = threading.Lock()
# Opaque revisions must detect secret edits without exposing an offline
# password-guessing oracle. Restarting the server invalidates loaded revisions;
# clients recover by reloading settings, just as for a concurrent edit.
_mcp_revision_key = os.urandom(32)


def _mcp_patch_is_inherit_default(mcp: MCPConfig | None) -> bool:
    """Whether a PATCH mcp block leaves the user/project MCP config in effect.

    A conversation without a stored ``[mcp]`` inherits (#5467). A block that
    declares ``enabled`` is an explicit choice, so ``enabled=false`` disables
    inherited MCP (#5490). A block that declares nothing to override must not
    end that inheritance.
    """
    if mcp is None:
        return True
    return not mcp.enabled_declared and not mcp.auto_start and not mcp.servers


def _global_mcp_servers(workspace: Path | None) -> dict[str, MCPServerConfig]:
    """User/project MCP servers by name, tolerating an unreadable config.

    A broken workspace ``gptme.toml`` must not turn a settings save into a 500.
    The override check then simply sees no global server, so the save behaves as
    it did before the check existed.
    """
    try:
        project = get_project_config(workspace)
        return mcp_servers_by_name(
            project.mcp if project else None, load_user_config().mcp
        )
    except (OSError, ValueError) as error:
        logger.warning("Could not load global MCP config: %s", error)
        return {}


def _mcp_secret_override_error(
    request_mcp: MCPConfig | None,
    stored_mcp: MCPConfig | None,
    global_by_name: dict,
) -> str | None:
    """Reject a conversation-local secret on a server the global config owns.

    Conversation servers that match a user/project server by name and
    destination inherit its secret env/headers (#5467): values stored here are
    dropped on save and replaced at runtime, because a stored secret cannot be
    told apart from an inherited leftover. That used to happen silently, so a
    changed secret value is refused with guidance instead.

    Echoing the stored value (a ``***`` restore, or an unchanged save) is not
    an override, so only a *changed* value is refused.
    """
    if request_mcp is None:
        return None
    # Several saved servers may share a name (a pre-existing conversation, or a
    # PUT body). Comparing only the last one made an unchanged echo of the
    # first row look like an override and returned 400 on a plain settings save.
    stored_by_name: dict[str, list[MCPServerConfig]] = {}
    for stored_srv in stored_mcp.servers if stored_mcp else []:
        stored_by_name.setdefault(stored_srv.name, []).append(stored_srv)
    for srv in request_mcp.servers:
        source = global_by_name.get(srv.name)
        if source is None or mcp_server_destination(srv) != mcp_server_destination(
            source
        ):
            continue
        candidates = [
            stored_srv
            for stored_srv in stored_by_name.get(srv.name, [])
            if mcp_server_destination(stored_srv) == mcp_server_destination(srv)
        ]
        for field_name in ("env", "headers"):
            values = getattr(srv, field_name) or {}
            for key, value in values.items():
                if not is_mcp_secret_key(str(key)):
                    continue
                if any(
                    value == (getattr(stored_srv, field_name) or {}).get(key)
                    for stored_srv in candidates
                ):
                    continue
                return (
                    f"mcp server '{srv.name}': {field_name}.{key} would be "
                    "discarded, because secret env/headers of a server that "
                    "matches the user/project config are managed there. "
                    "Change it in the global config, or rename the server "
                    "to keep a conversation-only credential."
                )
    return None


def _mcp_config_response(mcp: MCPConfig) -> dict:
    """Serialize ``[mcp]`` for the API, redacting secret env/header values."""
    from ..credentials import get_stored_mcp_secrets

    _redact = _redact_mcp_secret_values
    stored_secrets = {srv.name: get_stored_mcp_secrets(srv.name) for srv in mcp.servers}
    revision_state = {
        "settings": _mcp_config_to_toml(mcp).unwrap(),
        "stored_secrets": stored_secrets,
    }

    return {
        "enabled": mcp.enabled,
        "auto_start": mcp.auto_start,
        "revision": hmac.new(
            _mcp_revision_key,
            json.dumps(revision_state, sort_keys=True).encode(),
            hashlib.sha256,
        ).hexdigest(),
        "servers": [
            {
                **asdict(srv),
                "env": _redact(srv.env),
                "headers": _redact(srv.headers),
                "has_stored_secrets": stored_secrets[srv.name] is not None,
            }
            for srv in mcp.servers
        ],
        "path": get_user_config_runtime_info()["config_path"],
    }


def _mcp_server_signature(server: dict | object) -> tuple:
    """Content identity of an MCP server, ignoring enabled and secret values.

    Secret key names are retained, but not their values. The enabled flag is
    mutable without changing the credential destination, so it must not select
    a different saved server. Otherwise-identical entries keep relative order.
    """

    def get(field_name: str, default):
        if isinstance(server, dict):
            return server.get(field_name, default)
        return getattr(server, field_name, default)

    def public_values(values) -> tuple:
        if not isinstance(values, dict):
            return ()
        return tuple(
            sorted(
                (
                    str(key),
                    _REDACT_SENTINEL
                    if _MCP_SECRET_KEY_RE.search(str(key))
                    else str(value),
                )
                for key, value in values.items()
            )
        )

    args = get("args", [])
    return (
        get("command", "") or "",
        tuple(args) if isinstance(args, list) else (),
        get("url", "") or "",
        get("transport", "") or "",
        public_values(get("env", {})),
        public_values(get("headers", {})),
    )


def _has_redacted_mcp_secret(server: dict) -> bool:
    """Whether a body server still relies on ``***`` values for secret keys."""

    for field_name in ("env", "headers"):
        values = server.get(field_name)
        if not isinstance(values, dict):
            continue
        for key, value in values.items():
            if value == _REDACT_SENTINEL and _MCP_SECRET_KEY_RE.search(str(key)):
                return True
    return False


def _match_saved_mcp_server(
    body_server: dict,
    matches: list,
    body_group: list[dict],
    masked_ids: set[int],
):
    """Pair duplicate-name entries one-to-one using their public settings.

    Only rows relying on ``***`` need a saved entry, and each public signature
    must have exactly as many of those rows as saved entries. Rows sharing a
    signature then keep their relative order, as in an unchanged redacted echo.
    Anything else is ambiguous and rejected rather than guessed, including an
    identical row that supplies its own secret: it may have rotated or replaced
    any of the saved entries.
    """
    if len(matches) <= 1:
        return matches[0] if matches else None
    signature = _mcp_server_signature(body_server)
    same = [srv for srv in matches if _mcp_server_signature(srv) == signature]
    peers = [
        srv
        for srv in body_group
        if id(srv) in masked_ids and _mcp_server_signature(srv) == signature
    ]
    if len(same) != len(peers):
        raise ValueError(
            f"{body_server.get('name', '')}: redacted secrets cannot be matched "
            "unambiguously after editing duplicate-name MCP servers; send the real value"
        )
    for peer, saved in zip(peers, same):
        if peer is body_server:
            return saved
    return None


def _changes_mcp_secret(body_server: dict, saved) -> bool:
    """Whether a body server sends a new value for any secret-looking key.

    ``_mcp_server_signature`` ignores these values, but a key such as
    ``AUTH_URL`` looks secret while configuring the destination.
    """
    for field_name in ("env", "headers"):
        values = body_server.get(field_name)
        if not isinstance(values, dict):
            continue
        original = getattr(saved, field_name) or {}
        for key, value in values.items():
            if _MCP_SECRET_KEY_RE.search(str(key)) and value not in (
                _REDACT_SENTINEL,
                original.get(key),
            ):
                return True
    return False


def _restore_conversation_mcp_secrets(
    body: dict, load_stored: Callable[[], MCPConfig | None]
) -> None:
    """Swap redacted ``***`` MCP secrets in a config PATCH body for stored values.

    Clients echo the redacted config back on save; writing the sentinel would
    replace the real secret. A body server matches the saved server with the
    same name; several saved servers sharing a name are paired as described in
    ``_match_saved_mcp_server``. A secret is only kept when command, args, url,
    transport, env/header keys and every other env/header value (secret-looking
    ones included) are unchanged, since any of them can configure the
    destination. Toggling enabled is allowed. ``load_stored`` is called at most
    once, and only when a redacted value needs restoring. Raises ValueError when
    a redacted secret has no unambiguous stored value to keep.
    """
    mcp = body.get("mcp")
    if not isinstance(mcp, dict) or not isinstance(mcp.get("servers"), list):
        return
    body_servers = [srv for srv in mcp["servers"] if isinstance(srv, dict)]
    # Saved servers hold every value as a string, so `true` or `3600` in the body
    # must become one too before comparing. MCPServerConfig rejects the rest.
    for srv in body_servers:
        for field_name in ("env", "headers"):
            values = srv.get(field_name)
            if isinstance(values, dict):
                for key, value in values.items():
                    if isinstance(value, (bool, int, float)):
                        values.update(_stringify_env({key: value}))
    # Snapshot before restoring, so already-restored rows still count as masked.
    masked_ids = {id(srv) for srv in body_servers if _has_redacted_mcp_secret(srv)}
    body_name_counts: dict[str, int] = {}
    for srv in body_servers:
        name = str(srv.get("name", ""))
        body_name_counts[name] = body_name_counts.get(name, 0) + 1
    stored_servers: list | None = None
    for srv in body_servers:
        name = str(srv.get("name", ""))
        for field_name in ("env", "headers"):
            values = srv.get(field_name)
            if not isinstance(values, dict):
                continue
            for key, value in values.items():
                if value != _REDACT_SENTINEL or not _MCP_SECRET_KEY_RE.search(str(key)):
                    continue
                if stored_servers is None:
                    stored = load_stored()
                    stored_servers = list(stored.servers) if stored else []
                matches = [s for s in stored_servers if s.name == name]
                if len(matches) > 1 and len(matches) != body_name_counts[name]:
                    raise ValueError(
                        f"{name}: {field_name}.{key} is redacted but several saved "
                        "MCP servers share this name and the request changes how "
                        "many there are; send the real value"
                    )
                args = srv.get("args", [])
                if not isinstance(args, list) or not all(
                    isinstance(a, str) for a in args
                ):
                    raise ValueError(f"{name}: args must be a list of strings")
                body_group = [s for s in body_servers if str(s.get("name", "")) == name]
                saved = _match_saved_mcp_server(srv, matches, body_group, masked_ids)
                original = getattr(saved, field_name, None) if saved else None
                if saved is None or not original or key not in original:
                    raise ValueError(
                        f"{name}: {field_name}.{key} is redacted but has no "
                        "saved value to keep; send the real value"
                    )
                # Env/header settings can redirect a stdio server just as
                # changing an HTTP URL can.
                if _mcp_server_signature(srv) != _mcp_server_signature(
                    saved
                ) or _changes_mcp_secret(srv, saved):
                    raise ValueError(
                        f"{name}: {field_name}.{key} is redacted but the server's "
                        "command, args, url, transport or env/headers (other "
                        "secrets included) changed; send every real value"
                    )
                values[key] = original[key]


def _parse_mcp_request(body: dict, current: MCPConfig) -> MCPConfig:
    """Validate a structured ``[mcp]`` body and restore redacted secrets.

    Raises ValueError with a client-facing message on invalid input.
    """
    data = dict(body)
    if isinstance(data.get("servers"), list):
        data["servers"] = [
            {k: v for k, v in srv.items() if k != "has_stored_secrets"}
            if isinstance(srv, dict)
            else srv
            for srv in data["servers"]
        ]
    mcp = MCPConfig.from_dict(data)
    on_disk = {srv.name: srv for srv in current.servers}
    seen: set[str] = set()
    for srv in mcp.servers:
        # MCPServerConfig has already checked each field's type.
        if not srv.name.strip():
            raise ValueError("every MCP server needs a non-empty name")
        if srv.name in seen:
            raise ValueError(f"duplicate MCP server name: {srv.name}")
        seen.add(srv.name)
        if not srv.command and not srv.url:
            raise ValueError(f"{srv.name}: set either command or url")
        for field_name in ("env", "headers"):
            values = getattr(srv, field_name)
            original = getattr(on_disk.get(srv.name), field_name, {})
            for key, value in values.items():
                if value != _REDACT_SENTINEL:
                    continue
                # *** is a keep-old marker only for secret-looking keys; for
                # other keys it is a literal value and passes through unchanged.
                if not _MCP_SECRET_KEY_RE.search(str(key)):
                    continue
                if key not in original:
                    raise ValueError(
                        f"{srv.name}: {field_name}.{key} is redacted but has no "
                        "saved value to keep; send the real value"
                    )
                values[key] = original[key]
    return mcp


def _mcp_config_to_toml(mcp: MCPConfig) -> "tomlkit.items.Table":
    """Build an ``[mcp]`` table, omitting empty optional server fields."""
    table = tomlkit.table()
    table["enabled"] = mcp.enabled
    table["auto_start"] = mcp.auto_start
    servers = tomlkit.aot()
    for srv in mcp.servers:
        entry = tomlkit.table()
        entry["name"] = srv.name
        entry["enabled"] = srv.enabled
        for key in (
            "command",
            "args",
            "url",
            "env",
            "headers",
            "transport",
            "oauth_client_id",
            "oauth_client_secret_env",
            "oauth_redirect_port",
        ):
            value = getattr(srv, key)
            if value:
                entry[key] = value
        servers.append(entry)
    table["servers"] = servers
    return table


def _read_user_mcp_config() -> tuple[tomlkit.TOMLDocument, MCPConfig]:
    doc = tomlkit.loads(_read_user_config_file_text())
    mcp = _parse_mcp_config(
        doc.get("mcp", {}).unwrap() if "mcp" in doc else {}, strict=False
    )
    return doc, mcp


def _validate_config_key_path(key: str) -> str:
    trimmed = key.strip()
    if not trimmed:
        raise ValueError("key must not be empty")
    if any(not segment.strip() for segment in trimmed.split(".")):
        raise ValueError("key must be a dotted path with non-empty segments")
    return trimmed


def _etag_conversations(conversations: "list[ConversationMeta]") -> str:
    """Compute a stable ETag from conversation IDs and modification times."""
    h = hashlib.md5()
    for c in conversations:
        # Metadata edits (star, tags, ...) do not touch the log's mtime.
        # JSON keeps a null description distinct from the text "None".
        h.update(
            json.dumps(
                [c.id, c.modified, c.starred, c.pinned_order, c.description, c.tags]
            ).encode()
            + b"\n"
        )
    return h.hexdigest()[:16]


def _running_job_since(conversation_id: str) -> str | None:
    """When the newest shell command still running in the background was started."""
    from ..tools.shell_background import running_job_since

    since = running_job_since(conversation_id)
    if since is None:
        return None
    return datetime.fromtimestamp(since, tz=timezone.utc).isoformat()


def _latest_session_state(conversation_id: str) -> dict | None:
    """State of the conversation's running or latest step, if any.

    Lets REST polling clients see generation status and the last step error
    without subscribing to SSE. Errors during /step propagate via SSE error
    events, but clients that only poll the conversation would otherwise see
    {"status": "ok"} from /step and never learn the LLM call failed.

    ``running_job_since`` says that a background command is alive, not that the
    agent waits for it: a dev server left running sets it too.
    """
    latest = SessionManager.latest_step_session(conversation_id)
    if latest is None:
        return None
    return {
        "id": latest.id,
        "generating": SessionManager.conversation_generating(conversation_id),
        "last_error": latest.last_error,
        "running_job_since": _running_job_since(conversation_id),
    }


def _etag_conversation(logdir: "Path", session_state: dict | None) -> str:
    """Compute ETag from the log file's mtime and size, config and session state.

    Including size prevents stale 304s on filesystems with 1-second mtime
    granularity where two writes within the same tick leave mtime unchanged.
    The config is hashed by content because the GET itself may re-save it.
    """
    logfile = logdir / "conversation.jsonl"
    try:
        stat = logfile.stat()
        mtime = stat.st_mtime
        size = stat.st_size
    except OSError:
        return ""
    h = hashlib.md5(f"{mtime}:{size}:{json.dumps(session_state)}\n".encode())
    try:
        h.update((logdir / "config.toml").read_bytes())
    except OSError:
        pass  # missing or unreadable: the GET serves defaults
    return h.hexdigest()[:16]


v2_api = flask.Blueprint("v2_api", __name__)

# Register sub-blueprints
v2_api.register_blueprint(sessions_api)
v2_api.register_blueprint(agents_api)


@v2_api.route("/api/v2/sessions")
@require_auth
@api_doc_simple(tags=["admin"])
def api_sessions_list():
    """List all active sessions.

    Returns a snapshot of all in-memory sessions with basic metadata useful
    for the admin panel (session ID, conversation ID, model, message count,
    generating status, elapsed time). ``running_job_since`` is the start of the
    newest shell command still running in the background, or null.
    """
    from ..dirs import get_logs_dir
    from .api_v2_sessions import SessionManager

    now = datetime.now(tz=timezone.utc)
    result = []
    for session_id, session in SessionManager.get_all_sessions():
        conversation_id = session.conversation_id

        # Count messages in the conversation log (best-effort; skip on error)
        message_count = 0
        model: str | None = None
        if conversation_id:
            try:
                manager = LogManager.load(conversation_id, lock=False)
                message_count = len(list(manager.log.messages))
                logdir = get_logs_dir() / conversation_id
                chat_config = ChatConfig.load_or_create(logdir)
                model = chat_config.model
            except Exception:
                pass

        elapsed_seconds: float | None = None
        if session.generating and session.generating_since:
            elapsed_seconds = (now - session.generating_since).total_seconds()

        result.append(
            {
                "id": session_id,
                "conversation_id": conversation_id,
                "model": model,
                "message_count": message_count,
                "generating": session.generating,
                "elapsed_seconds": elapsed_seconds,
                "created_at": session.created_at.isoformat(),
                "last_activity": session.last_activity.isoformat(),
                "running_job_since": (
                    _running_job_since(conversation_id) if conversation_id else None
                ),
            }
        )

    return flask.jsonify(result)


@v2_api.route("/api/v2/sessions/<string:session_id>", methods=["DELETE"])
@require_auth
@api_doc_simple(tags=["admin"])
def api_session_delete(session_id: str):
    """Delete (kill) a session by ID.

    Interrupts any in-progress generation and removes the session from memory.
    The conversation log is not deleted.
    """
    from .api_v2_sessions import SessionManager

    session = SessionManager.get_session(session_id)
    if session is None:
        return flask.jsonify({"error": f"Session not found: {session_id}"}), 404

    # Mark as not generating before removal so the step thread exits cleanly
    session.generating = False
    session.generating_since = None
    if session.conversation_id:
        # One lock hold: a reconnect in between would restore the approvals.
        with SessionManager.conversation_lock(session.conversation_id):
            session.pending_tools.clear()
            save_pending_approvals(session.conversation_id)

    # Notify SSE clients before removing so they can react (avoids zombie streams)
    if session.conversation_id:
        SessionManager.add_event(session.conversation_id, {"type": "interrupted"})

    SessionManager.remove_session(session_id)
    return flask.jsonify({"status": "ok", "message": f"Session {session_id} deleted"})


@v2_api.route("/api/v2/server/health")
@api_doc_simple(tags=["admin"])
def api_server_health():
    """Server connection health summary.

    Unauthenticated by design: liveness/readiness probes, load balancers, and
    monitoring tools cannot carry bearer tokens (gptme#3701). Returns only
    aggregate session counts and truncated slot IDs — no conversation content.
    Network exposure is the bind address. Host validation (``--allowed-hosts``)
    is skipped while bearer auth is enabled, so any client that can reach the
    listening socket can request this metadata.

    Returns a compact health snapshot: total session count, generating/idle
    breakdown, a per-slot strip, and a color-coded health indicator —
    without the per-session log-reading overhead of ``/api/v2/sessions``.

    Health levels:
    - ``green``  — no active generations or very light load
    - ``yellow`` — some sessions generating
    - ``red``    — all slots busy (every session is generating)
    """
    from .api_v2_sessions import SessionManager

    now = datetime.now(tz=timezone.utc)
    all_sessions = SessionManager.get_all_sessions()

    total = len(all_sessions)
    generating_count = 0
    slots = []

    for session_id, session in all_sessions:
        is_gen = bool(session.generating)
        if is_gen:
            generating_count += 1
        elapsed: float | None = None
        if is_gen and session.generating_since:
            elapsed = (now - session.generating_since).total_seconds()
        slots.append(
            {
                "id": session_id[:8],
                "generating": is_gen,
                "elapsed_seconds": elapsed,
            }
        )

    idle_count = total - generating_count

    if total == 0 or generating_count == 0:
        health = "green"
    elif generating_count < total:
        health = "yellow"
    else:
        health = "red"

    return flask.jsonify(
        {
            "session_count": total,
            "generating_count": generating_count,
            "idle_count": idle_count,
            "health": health,
            "slots": slots,
        }
    )


def _server_default_workspace_info() -> dict | None:
    """Describe the deployment's default workspace for new conversations, if set."""
    path = flask.current_app.config.get("SERVER_DEFAULT_WORKSPACE")
    if not path:
        return None
    agent_name = None
    try:
        project = get_project_config(Path(path), quiet=True)
    except (OSError, ValueError) as error:
        # A malformed or unreadable workspace gptme.toml must not take down
        # /api/v2: clients use it for version and capability detection, and a
        # 500 here reads as "server unreachable" and blocks the whole WebUI.
        # The advertised path stays useful; only the cosmetic name is lost.
        logger.warning("Could not read default workspace config: %s", error)
    else:
        if project is not None and project.agent is not None:
            agent_name = project.agent.name
    return {"path": path, "agent_name": agent_name}


@v2_api.route("/api/v2")
@api_doc_simple(responses={200: ApiRootResponse}, tags=["meta"])
def api_root():
    """V2 API root.

    Get information about the v2 API, including available endpoints and capabilities.
    """
    provider = get_external_session_provider()
    capabilities = {
        "external_session_catalog": False,
        "external_session_transcript": False,
    }
    if provider is not None:
        capabilities.update(provider.capabilities)

    provider_configured = get_default_model() is not None

    # /api/v2 stays reachable without a token so clients can probe a server
    # before they authenticate, but the default workspace's absolute path is
    # deployment detail: anonymous callers get None, authenticated ones (the
    # WebUI fetches this with credentials) get the advertised workspace.
    default_workspace = _server_default_workspace_info() if is_authenticated() else None

    body = {
        "message": "gptme v2 API",
        "documentation": "https://gptme.org/docs/server.html",
        "version": __version__,
        "api_version": API_VERSION,
        "contract_revision": CONTRACT_REVISION,
        "capabilities": capabilities,
        "provider_configured": provider_configured,
        "default_workspace": default_workspace,
    }
    response = flask.jsonify(body)
    response.headers["X-API-Version"] = str(API_VERSION)
    return response


@v2_api.route("/api/v2/version")
@api_doc_simple(responses={200: ApiVersionResponse}, tags=["meta"])
def api_version():
    """Get the current API version.

    Lightweight alternative to the full /api/v2 root for clients that only
    need to check version compatibility.
    """
    response = flask.jsonify(
        {"api_version": API_VERSION, "contract_revision": CONTRACT_REVISION}
    )
    response.headers["X-API-Version"] = str(API_VERSION)
    return response


@v2_api.route("/api/v2/config")
@api_doc()
def api_config():
    """Agent configuration endpoint.

    Returns workspace agent configuration including named URLs (dashboard, repo, etc.)
    configured in ``gptme.toml`` under ``[agent.urls]``.

    Clients can use the ``dashboard`` URL to link to or embed the agent's dashboard.

    Response schema::

        {
          "agent": {
            "name": "bob",               // agent name from gptme.toml [agent] name
            "urls": {                     // from [agent.urls] section (may be empty)
              "dashboard": "https://...", // static dashboard URL (gh-pages)
              "dashboard-api": "https://..." // live dashboard API URL (optional)
            }
          }
        }
    """
    config = get_config()
    agent = config.project.agent if config.project else None

    agent_info: dict = {}
    if agent:
        agent_info["name"] = agent.name
        if agent.urls:
            agent_info["urls"] = agent.urls

    return flask.jsonify({"agent": agent_info})


@v2_api.route("/api/v2/dev/deploy-staging", methods=["GET"])
@require_auth
@api_doc(
    summary="Get staging deploy status",
    description="Return whether the web UI staging deploy trigger is configured.",
    responses={200: DeployStatusResponse},
    tags=["dev"],
)
def api_dev_deploy_staging_status():
    """Return whether the web UI staging deploy trigger is configured."""
    return flask.jsonify(_get_webui_deploy_config())


@v2_api.route("/api/v2/dev/deploy-staging", methods=["POST"])
@require_auth
@api_doc(
    summary="Trigger staging deploy",
    description="Trigger the configured web UI staging deploy workflow.",
    responses={
        202: DeployTriggerResponse,
        403: ErrorResponse,
        500: ErrorResponse,
        502: ErrorResponse,
        503: ErrorResponse,
    },
    tags=["dev"],
)
def api_dev_deploy_staging_trigger():
    """Trigger the configured web UI staging deploy workflow."""
    config = _get_webui_deploy_config()

    if not config["enabled"]:
        return (
            flask.jsonify(
                {
                    "error": "Web UI deploy trigger is disabled",
                    "detail": "Set GPTME_WEBUI_ENABLE_DEV_DEPLOY=true on the gptme server.",
                }
            ),
            403,
        )

    token = os.environ.get("GPTME_WEBUI_GITHUB_TOKEN") or os.environ.get("GITHUB_TOKEN")
    if not token:
        return (
            flask.jsonify(
                {
                    "error": "Web UI deploy trigger is not configured",
                    "detail": "Set GPTME_WEBUI_GITHUB_TOKEN with Actions workflow permissions.",
                }
            ),
            503,
        )

    repository = str(config["repository"])
    workflow_name = str(config["workflow"])
    ref = str(config["ref"])
    if "/" not in repository:
        return (
            flask.jsonify(
                {
                    "error": "Invalid GPTME_WEBUI_DEPLOY_REPOSITORY",
                    "detail": "Expected owner/repo format.",
                }
            ),
            500,
        )
    if not workflow_name:
        return (
            flask.jsonify(
                {
                    "error": "GPTME_WEBUI_DEPLOY_WORKFLOW is required",
                    "detail": "Set it to a workflow file that supports workflow_dispatch.",
                }
            ),
            503,
        )
    if not ref:
        return (
            flask.jsonify(
                {
                    "error": "GPTME_WEBUI_DEPLOY_REF is required",
                    "detail": "Set it to the branch or tag to deploy.",
                }
            ),
            503,
        )

    try:
        payload: dict[str, object] = {"ref": ref}
        inputs = _get_webui_deploy_inputs()
        if inputs:
            payload["inputs"] = inputs
    except ValueError as exc:
        return flask.jsonify({"error": str(exc)}), 500

    owner, repo_name = repository.split("/", 1)
    encoded_repository = (
        f"{urllib.parse.quote(owner, safe='')}/{urllib.parse.quote(repo_name, safe='')}"
    )
    workflow = urllib.parse.quote(workflow_name, safe="")
    api_url = f"https://api.github.com/repos/{encoded_repository}/actions/workflows/{workflow}/dispatches"
    request = urllib.request.Request(
        api_url,
        data=json.dumps(payload).encode("utf-8"),
        method="POST",
        headers={
            "Accept": "application/vnd.github+json",
            "Authorization": f"Bearer {token}",
            "Content-Type": "application/json",
            "User-Agent": "gptme-webui-dev-deploy",
            "X-GitHub-Api-Version": "2022-11-28",
        },
    )

    try:
        with urllib.request.urlopen(request, timeout=20) as response:
            if response.status != 204:
                return (
                    flask.jsonify(
                        {
                            "error": "GitHub did not accept the deploy request",
                            "detail": f"Unexpected status {response.status}",
                        }
                    ),
                    502,
                )
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        return (
            flask.jsonify(
                {
                    "error": "GitHub rejected the deploy request",
                    "github_status": exc.code,
                    "detail": detail,
                }
            ),
            502,
        )
    except urllib.error.URLError as exc:
        return (
            flask.jsonify(
                {
                    "error": "Could not reach GitHub",
                    "detail": str(exc.reason),
                }
            ),
            502,
        )

    return (
        flask.jsonify(
            {
                "status": "queued",
                "message": "Staging deploy workflow queued",
                "repository": repository,
                "workflow": workflow_name,
                "ref": ref,
                "actions_url": config["actions_url"],
            }
        ),
        202,
    )


@v2_api.route("/api/v2/external-sessions")
@require_auth
@api_doc_simple(
    responses={
        200: ExternalSessionListResponse,
        500: ExternalSessionErrorResponse,
        503: ExternalSessionErrorResponse,
    },
    tags=["external-sessions"],
    parameters=[
        {
            "name": "refresh",
            "in": "query",
            "schema": {"type": "boolean", "default": False},
            "description": "Re-probe provider availability instead of reusing a cached failed detection",
        },
        {
            "name": "limit",
            "in": "query",
            "schema": {"type": "integer", "default": 100},
            "description": "Maximum number of external sessions to return",
        },
        {
            "name": "days",
            "in": "query",
            "schema": {"type": "integer", "default": 7},
            "description": "How many recent days of session history to scan",
        },
    ],
)
def api_external_sessions():
    """List read-only external sessions discovered by the server.

    An empty ``sessions`` list means discovery ran and found nothing. When no
    provider is available the endpoint returns HTTP 503 with an error ``code``
    (``not_installed``, ``import_failed``, ``cli_broken``, ``cli_outdated``),
    a setup ``hint`` and safe ``diagnostics``; when discovery itself fails it
    returns HTTP 500 with code ``scan_failed``. Pass ``refresh=1`` to re-probe
    provider availability instead of reusing a cached failed detection.
    """
    try:
        limit = int(request.args.get("limit", 100))
        days = int(request.args.get("days", 7))
    except (ValueError, TypeError):
        return flask.jsonify({"error": "limit and days must be integers"}), 400

    if limit <= 0:
        return flask.jsonify({"error": "limit must be a positive integer"}), 400
    limit = min(limit, 1000)
    if days <= 0:
        return flask.jsonify({"error": "days must be a positive integer"}), 400
    days = min(days, 365)

    if request.args.get("refresh", "").lower() in ("1", "true", "yes"):
        reset_external_session_provider_cache()

    provider = get_external_session_provider()
    if provider is None:
        status = get_external_session_provider_status()
        if status.provider is not None:
            # Detection succeeded in the meantime (or provider lookup is
            # patched); report a generic reason rather than a stale one.
            status = ExternalSessionProviderStatus(None)
        return flask.jsonify({"error": status.unavailable_error()}), 503

    try:
        items = provider.list_sessions(limit=limit, days=days)
    except ExternalSessionScanError as e:
        return _external_scan_failed_response(str(e))
    except Exception as e:
        logger.exception("External session discovery failed")
        return _external_scan_failed_response(
            f"External session discovery failed ({type(e).__name__})"
        )

    return flask.jsonify({"sessions": [item.to_dict() for item in items]})


def _adapter_live_states() -> "dict[str, RuntimeState]":
    """Runtime states of other harnesses' live sessions, from installed session
    adapters (``gptme.session_adapters``); empty when none are installed."""
    from ..session_adapters import external_peers

    states: dict[str, RuntimeState] = {}
    try:
        peers = external_peers([])
    except Exception:
        logger.warning("Session adapters failed to list live sessions", exc_info=True)
        return states
    for peer in peers:
        status = peer.get("status")
        states[str(peer.get("conversation_id"))] = (
            "running" if status == "busy" else "idle" if status == "idle" else "unknown"
        )
    return states


def _external_scan_failed_response(message: str):
    return flask.jsonify(
        {
            "error": {
                "code": "scan_failed",
                "message": message,
                "hint": "Check the server logs for gptme-sessions errors, then retry.",
            }
        }
    ), 500


_SESSION_CATALOG_EXTERNAL_CAP = 1000
_session_catalog_scan_cache: "ExternalScanCache[ExternalSessionInput] | None" = None
_session_catalog_scan_cache_lock = threading.Lock()


def _get_session_catalog_scan_cache() -> "ExternalScanCache[ExternalSessionInput]":
    """Process-wide external scan cache for the session catalog (lazy)."""
    global _session_catalog_scan_cache
    with _session_catalog_scan_cache_lock:
        if _session_catalog_scan_cache is None:
            from .session_catalog import ExternalScanCache as _Cache

            _session_catalog_scan_cache = _Cache()
        return _session_catalog_scan_cache


def _cached_conversations(
    missing: Callable[[list[ConversationMeta]], int], *, force_refresh: bool = False
) -> list[ConversationMeta]:
    """Non-detail conversations, newest first, as many as the caller needs.

    ``missing`` gets the list so far and returns how many more are needed (0:
    enough). Uses ``_conversations_cache`` if it holds all conversations, else
    reads on in ``_conversations_listing``, which becomes the cache once it has
    reached the end.
    """
    global \
        _conversations_cache, \
        _conversations_cache_logs_dir, \
        _conversations_cache_time, \
        _conversations_cache_complete, \
        _conversations_listing
    logs_dir = conversations_module.get_logs_dir()
    if not force_refresh:
        # Snapshot list and flag together: a list must never be paired with the
        # complete flag of another one.
        with _conversations_cache_lock:
            _cached = _conversations_cache
            _cached_complete = _conversations_cache_complete
            _cached_logs_dir = _conversations_cache_logs_dir
            _cached_time = _conversations_cache_time
        if (
            _cached is not None
            and _cached_complete
            and _cached_logs_dir == logs_dir
            and (time.monotonic() - _cached_time) < _CONVERSATIONS_CACHE_TTL
        ):
            record_cache_result(hit=True)
            return _cached

    with _conversations_cache_lock:
        listing = None if force_refresh else _live_listing(logs_dir)
        if listing is None:
            listing = _conversations_listing = ConversationListing(
                logs_dir, lambda: get_user_conversations(detail=False)
            )
            if force_refresh:
                _conversations_cache = None
                _conversations_cache_complete = False

    before, _ = listing.snapshot()
    began = time.monotonic()
    conversations, complete = listing.read(missing)
    record_cache_result(hit=conversations is before)
    if complete:
        with _conversations_cache_lock:
            # A save or invalidation that the list does not have drops the
            # listing, so only a current one gets here.
            published = _conversations_listing is listing
            if published:
                conversations, _ = listing.snapshot()
                _conversations_cache = conversations
                _conversations_cache_logs_dir = logs_dir
                # As old as the listing, not counting the time this read took:
                # else a slow one would be out of date as soon as it is done.
                _conversations_cache_time = listing.started + (time.monotonic() - began)
                _conversations_cache_complete = True
                _conversations_listing = None
        if published:
            n_msgs = sum(c.messages for c in conversations)
            update_conversation_metrics(len(conversations), n_msgs)
    return conversations


@v2_api.route("/api/v2/session-catalog")
@require_auth
@api_doc_simple(
    tags=["external-sessions"],
    parameters=[
        {"name": n, "in": "query", "schema": {"type": "string"}, "description": d}
        for n, d in [
            ("workspace", "Canonical workspace path, or 'unknown'"),
            ("agent", "Agent name or path, or 'unknown'"),
            ("harness", "Harness id (gptme, claude-code, codex, agy, ...)"),
            ("kind", "'native' or 'external'"),
        ]
    ]
    + [
        {"name": "limit", "in": "query", "schema": {"type": "integer", "default": 50}},
        {"name": "offset", "in": "query", "schema": {"type": "integer", "default": 0}},
        {"name": "days", "in": "query", "schema": {"type": "integer", "default": 30}},
        {
            "name": "background",
            "in": "query",
            "schema": {"type": "boolean", "default": False},
            "description": "Return partial results while discovering external sessions. "
            "Refetch from offset zero while providers[].scan.loading is true.",
        },
        {
            "name": "refresh",
            "in": "query",
            "schema": {"type": "boolean", "default": False},
            "description": "Re-probe external provider availability instead of "
            "reusing a cached failed detection.",
        },
    ],
)
def api_session_catalog() -> flask.Response | tuple[flask.Response, int]:
    """Unified catalog of native and external sessions.

    One row per session across harnesses, with independent agent and workspace
    attribution (each with provenance), server-side filters, pagination and
    inventory counts (``total``/``facets``) that do not depend on loaded pages.
    ``providers`` distinguishes an unavailable or failing external provider
    from a genuinely empty history; its ``scan`` object reports whether the
    external scan came from the server's cache and how old it is (stale scans
    are served while one background refresh runs). Contract:
    ``gptme/server/session_catalog.py``.
    """
    from .session_catalog import (
        AttributionConfig,
        CatalogFilters,
        ExternalSessionInput,
        NativeSessionInput,
        RuntimeState,
        build_catalog,
        query_catalog,
    )

    try:
        limit = int(request.args.get("limit", 50))
        offset = int(request.args.get("offset", 0))
        days = int(request.args.get("days", 30))
    except (ValueError, TypeError):
        return flask.jsonify({"error": "limit, offset and days must be integers"}), 400
    if limit <= 0 or offset < 0 or days <= 0:
        return flask.jsonify(
            {"error": "limit and days must be positive; offset non-negative"}
        ), 400
    limit = min(limit, 500)
    days = min(days, 365)
    cutoff = datetime.now(tz=timezone.utc).timestamp() - days * 86400

    force_refresh = request.args.get("refresh", "").lower() in ("1", "true", "yes")
    native: list[NativeSessionInput] = []

    # Newest first, so stop at the first conversation older than the window.
    def missing(convs: list[ConversationMeta]) -> int:
        return 0 if convs and convs[-1].modified < cutoff else limit

    for conv in _cached_conversations(missing, force_refresh=force_refresh):
        if conv.modified < cutoff:
            break
        native.append(
            NativeSessionInput(
                id=conv.id,
                name=conv.name,
                workspace=conv.workspace,
                agent_name=conv.agent_name,
                agent_path=conv.agent_path,
                model=conv.model,
                created=conv.created,
                modified=conv.modified,
            )
        )

    live_states: dict[str, RuntimeState] = {}
    for _sid, session in SessionManager.get_all_sessions():
        conv_id = session.conversation_id
        if not conv_id:
            continue
        if session.generating or session._executing_tools:
            live_states[conv_id] = "running"
        else:
            live_states.setdefault(conv_id, "idle")
    # Commands can reserve a stored conversation without a live session.
    for native_session in native:
        if SessionManager.command_is_active(native_session.id):
            live_states[native_session.id] = "running"

    external: list[ExternalSessionInput] = []
    if force_refresh:
        reset_external_session_provider_cache()
    provider = get_external_session_provider()
    if provider is None:
        provider_info = {
            **get_external_session_provider_status().to_dict(),
            "truncated": False,
            "scan": None,
        }
    else:
        mode = "cli" if isinstance(provider, CLIExternalSessionProvider) else "python"
        provider_info = {
            "name": "gptme-sessions",
            "status": "available",
            "mode": mode,
            "reason": None,
            "truncated": False,
            "scan": None,
        }
        cap = _SESSION_CATALOG_EXTERNAL_CAP

        def scan() -> list[ExternalSessionInput]:
            items = provider.list_sessions(limit=cap, days=days)
            result: SessionScan[ExternalSessionInput] = SessionScan()
            result.errors = list(getattr(items, "errors", []))
            result.truncated = getattr(items, "truncated", False)
            result.extend(
                ExternalSessionInput(
                    id=item.id,
                    session_id=item.session_id,
                    harness=item.harness,
                    session_name=item.session_name,
                    project=item.project,
                    model=item.model,
                    started_at=item.started_at,
                    last_activity=item.last_activity,
                )
                for item in items
            )
            return result

        try:
            # The scan is the slow part (minutes on busy hosts): serve it from
            # a single-flight stale-while-revalidate cache, and say how fresh.
            background = request.args.get("background", "").lower() in (
                "1",
                "true",
                "yes",
            )
            scanned, freshness = _get_session_catalog_scan_cache().get(
                provider, days, scan, background=background
            )
            external.extend(scanned)
            # A cached cold failure is still an unsuccessful foreground scan.
            # Keep the same response shape as the initial exception.
            if background or freshness["age_seconds"] is not None:
                provider_info["scan"] = freshness
            errors = list(freshness.get("errors", []))
            if freshness.get("refresh_error"):
                errors.append(freshness["refresh_error"])
            if errors:
                provider_info["status"] = "error"
                provider_info["reason"] = "; ".join(errors)
            # Either item or path budgets make counts lower bounds.
            provider_info["truncated"] = freshness["truncated"]
        except Exception as e:
            logger.warning("External session discovery failed", exc_info=True)
            provider_info = {
                **provider_info,
                "status": "error",
                "reason": type(e).__name__,
            }

    rows = build_catalog(
        native,
        external,
        attribution=AttributionConfig.from_config(),
        live_states=live_states,
        external_live_states=_adapter_live_states(),
    )
    filters = CatalogFilters(
        workspace=request.args.get("workspace") or None,
        agent=request.args.get("agent") or None,
        harness=request.args.get("harness") or None,
        kind=request.args.get("kind") or None,
    )
    result = query_catalog(rows, filters, offset=offset, limit=limit)
    result["providers"] = [provider_info]
    for row in result["sessions"]:
        if row["route"]["kind"] == "external":
            row["route"]["days"] = days
    return flask.jsonify(result)


@v2_api.route("/api/v2/external-sessions/<string:external_session_id>")
@require_auth
@api_doc_simple(
    responses={
        200: ExternalSessionResponse,
        404: ErrorResponse,
        500: ExternalSessionErrorResponse,
        503: ErrorResponse,
    },
    tags=["external-sessions"],
    parameters=[
        {
            "name": "external_session_id",
            "in": "path",
            "required": True,
            "schema": {"type": "string"},
            "description": "Opaque external session identifier",
        },
        {
            "name": "days",
            "in": "query",
            "schema": {"type": "integer", "default": 7},
            "description": "How many recent days of session history to scan",
        },
    ],
)
def api_external_session(external_session_id: str):
    """Get a normalized read-only external session transcript."""
    try:
        days = int(request.args.get("days", 7))
    except (ValueError, TypeError):
        return flask.jsonify({"error": "days must be an integer"}), 400
    if days <= 0:
        return flask.jsonify({"error": "days must be a positive integer"}), 400
    days = min(days, 365)

    provider = get_external_session_provider()
    if provider is None:
        return flask.jsonify({"error": "external session provider unavailable"}), 503

    try:
        session = provider.get_session(external_session_id, days=days)
    except ExternalSessionScanError as e:
        return _external_scan_failed_response(str(e))
    if session is None:
        return flask.jsonify(
            {"error": f"External session not found: {external_session_id}"}
        ), 404
    return flask.jsonify(session)


@v2_api.route(
    "/api/v2/external-sessions/<string:external_session_id>/steer", methods=["POST"]
)
@require_auth
@api_doc_simple(
    responses={
        200: ExternalSessionSteerResponse,
        400: ErrorResponse,
        403: ErrorResponse,
        404: ErrorResponse,
        413: ErrorResponse,
        422: ErrorResponse,
        500: ExternalSessionSteerErrorResponse,
        503: ErrorResponse,
    },
    tags=["external-sessions"],
    parameters=[
        {
            "name": "external_session_id",
            "in": "path",
            "required": True,
            "schema": {"type": "string"},
            "description": "Opaque external session identifier",
        },
        {
            "name": "days",
            "in": "query",
            "schema": {"type": "integer", "default": 7},
            "description": "How many recent days of session history to scan",
        },
    ],
)
def api_steer_external_session(external_session_id: str):
    """Queue a user message into a running external session (steer_inject).

    Works for live sessions owned by an installed session adapter
    (``gptme.session_adapters``); those advertise ``steer_inject``. Returns 422
    when no adapter has a live session for this transcript.
    """
    body = request.get_json(silent=True)
    if body is None:
        body = {}
    elif not isinstance(body, dict):
        return flask.jsonify({"error": "Request body must be a JSON object"}), 400
    raw_message = body.get("message")
    if raw_message is None:
        return flask.jsonify({"error": "message is required"}), 400
    if not isinstance(raw_message, str):
        return flask.jsonify({"error": "message must be a string"}), 400
    message = raw_message.strip()
    if not message:
        return flask.jsonify({"error": "message is required"}), 400

    try:
        days = int(request.args.get("days", 7))
    except (ValueError, TypeError):
        return flask.jsonify({"error": "days must be an integer"}), 400
    if days <= 0:
        return flask.jsonify({"error": "days must be a positive integer"}), 400
    days = min(days, 365)

    provider = get_external_session_provider()
    if provider is None:
        return flask.jsonify({"error": "external session provider unavailable"}), 503

    try:
        session = provider.get_session(external_session_id, days=days)
    except ExternalSessionScanError as e:
        return _external_scan_failed_response(str(e))
    if session is None:
        return flask.jsonify(
            {"error": f"External session not found: {external_session_id}"}
        ), 404

    trajectory_path = session.get("transcript", {}).get("trajectory_path")
    if not trajectory_path:  # no transcript, so no adapter can own it
        return flask.jsonify({"error": "session does not support steer_inject"}), 422

    # Steering goes through the installed session adapter that owns this
    # transcript (gptme.session_adapters): the same path as `chats send` and the
    # chats tool. The message is queued, not acted on.
    from ..session_adapters import peer_for_transcript

    peer = peer_for_transcript(str(trajectory_path))
    if peer is None:
        return flask.jsonify({"error": "session does not support steer_inject"}), 422
    # The same send path and checks as `chats send` and the chats tool
    # (read-only profile, empty, 16 KiB), with the same error messages.
    from ..peers import MAX_PEER_MESSAGE_BYTES, send_external_peer_message

    if len(raw_message.encode("utf-8")) > MAX_PEER_MESSAGE_BYTES:
        return flask.jsonify({"error": "Peer message exceeds 16 KiB UTF-8 limit"}), 413
    try:
        send_external_peer_message(peer, message)
    except PermissionError as exc:
        return flask.jsonify({"error": str(exc)}), 403
    except ValueError as exc:
        status = 413 if "exceeds" in str(exc) else 422
        return flask.jsonify({"error": str(exc)}), status
    except Exception as exc:
        logger.exception("steer_session failed for %s", external_session_id)
        return flask.jsonify({"error": f"steer_session error: {exc}"}), 500
    return flask.jsonify({"status": "ok"})


@v2_api.route("/api/v2/conversations")
@require_auth
@api_doc_simple(
    responses={200: ConversationListResponse, 500: ErrorResponse},
    tags=["conversations-v2"],
    parameters=[
        {
            "name": "limit",
            "in": "query",
            "schema": {"type": "integer", "default": 100},
            "description": "Maximum number of conversations to return",
        },
        {
            "name": "q",
            "in": "query",
            "schema": {"type": "string"},
            "description": "Filter conversations by name, id, or last message preview (case-insensitive substring match). Alias: search.",
        },
        {
            "name": "detail",
            "in": "query",
            "schema": {"type": "boolean", "default": False},
            "description": "If true, perform a full scan to populate cost and token stats. Slower but returns accurate total_cost, total_input_tokens, and total_output_tokens fields. Suitable for paginated views; avoid on large collections. When combined with search, every conversation is fully scanned before the limit is applied — avoid on large deployments.",
        },
        {
            "name": "cursor",
            "in": "query",
            "schema": {"type": "string"},
            "description": "Opaque pagination cursor returned by the previous paginated response. New clients should pass it through unchanged; legacy numeric Unix timestamp cursors are still accepted.",
        },
        {
            "name": "paginated",
            "in": "query",
            "schema": {"type": "boolean", "default": False},
            "description": "If true, return a paginated response object {conversations: [...], next_cursor: string|null} instead of a bare list. Use cursor param for page 2+.",
        },
    ],
)
def api_conversations():
    """List conversations (V2).

    Get a list of user conversations with metadata using the V2 API.
    Supports optional search filtering by conversation name, id, or last message preview.
    Pass ``detail=true`` to include cost/token stats (slower full scan).

    Each item exposes ``id``, ``name``, ``created``, ``modified``,
    ``message_count`` (alias of ``messages``), ``last_updated`` (alias of
    ``modified``), and a ``last_message_preview`` for the most recent
    user/assistant turn. ``message_count`` and ``last_updated`` are always
    populated (cheap fast-tail scan), so list-level UIs can render a stats
    badge without per-row detail fetches.

    Pass ``paginated=1`` to opt into cursor pagination: the response becomes
    ``{conversations: [...], next_cursor: string|null}``. Pass the returned
    cursor back unchanged on page 2+.
    """
    try:
        limit = int(request.args.get("limit", 100))
    except (ValueError, TypeError):
        return flask.jsonify({"error": "limit must be an integer"}), 400
    if limit <= 0:
        return flask.jsonify({"error": "limit must be a positive integer"}), 400
    limit = min(limit, 1000)
    # ?q= is the primary filter param; ?search= is accepted as a backward-compat alias
    # Use None-check so explicit ?q= (even empty) takes precedence over ?search=
    q = request.args.get("q")
    search = (q if q is not None else request.args.get("search", "")).strip().lower()
    detail_val = request.args.get("detail")
    detail = detail_val is not None and detail_val.lower() in ("", "1", "true", "yes")
    paginated_val = request.args.get("paginated")
    paginated = paginated_val is not None and paginated_val.lower() in (
        "",
        "1",
        "true",
        "yes",
    )
    cursor_raw = request.args.get("cursor")
    cursor_ts: float | None = None
    cursor_id: str | None = None
    if cursor_raw:
        try:
            cursor_ts, cursor_id = _parse_conversation_cursor(cursor_raw)
        except (ValueError, TypeError):
            return flask.jsonify(
                {
                    "error": "cursor must be a numeric Unix timestamp or opaque cursor token"
                }
            ), 400

    logs_dir = conversations_module.get_logs_dir()

    # Cursor pagination path — returns {conversations: [...], next_cursor: string|null}
    if paginated:
        # Cursor filter: composite cursors paginate on (modified, id),
        # legacy numeric cursors fall back to timestamp-only filtering.
        def after_cursor(convs: list[ConversationMeta]) -> list[ConversationMeta]:
            if cursor_ts is None:
                return convs
            if cursor_id is None:
                return [c for c in convs if c.modified < cursor_ts]
            return [c for c in convs if (c.modified, c.id) < (cursor_ts, cursor_id)]

        full_list: list[ConversationMeta]
        if not search and not detail:
            # Only as far as this page goes, plus one to know if another follows
            full_list = _cached_conversations(
                lambda convs: limit + 1 - len(after_cursor(convs))
            )
        elif search:
            full_list = [
                conv
                for conv in _search_source(logs_dir, detail=detail)
                if (
                    search in conv.name.lower()
                    or search in conv.id.lower()
                    or search in (conv.last_message_preview or "").lower()
                )
            ]
        else:
            full_list = list(get_user_conversations(detail=detail))

        # Keep pagination deterministic even when multiple conversations share
        # the same modified timestamp.
        full_list = sorted(
            full_list, key=lambda conv: (conv.modified, conv.id), reverse=True
        )

        paged = after_cursor(full_list)

        # Fetch limit+1 to detect whether a next page exists
        probe = paged[: limit + 1]
        has_more = len(probe) > limit
        page = probe[:limit]

        page_items = []
        for conv in page:
            item = asdict(conv)
            item["message_count"] = conv.messages
            item["last_updated"] = conv.modified
            page_items.append(item)

        next_cursor: str | None = (
            _encode_conversation_cursor(page[-1]) if has_more and page else None
        )

        return flask.jsonify({"conversations": page_items, "next_cursor": next_cursor})

    # Legacy path — returns bare list (backward compatible)
    # Use fast tail-only scan for list/search by default — reads last 8KB for
    # preview/model, skips json.loads() on every metadata line.
    # Pass detail=true to opt in to full cost/token stats (slower).
    if search:
        conversations = []
        for conv in _search_source(logs_dir, detail=detail):
            if (
                search in conv.name.lower()
                or search in conv.id.lower()
                or search in (conv.last_message_preview or "").lower()
            ):
                conversations.append(conv)
                if len(conversations) >= limit:
                    break
    elif detail:
        conversations = list(islice(get_user_conversations(detail=True), limit))
    else:
        conversations = _cached_conversations(lambda convs: limit - len(convs))[:limit]
    response_items = []
    for conv in conversations:
        item = asdict(conv)
        # `messages` is the message count (int), not message content — both
        # the fast tail-scan and full scan populate it, so it is safe to keep
        # in the response regardless of `detail`.
        # Add stable webui-facing aliases: `message_count` and `last_updated`.
        item["message_count"] = conv.messages
        item["last_updated"] = conv.modified
        response_items.append(item)

    if not search and not detail:
        etag = _etag_conversations(conversations)
        if request.if_none_match.contains_weak(etag):
            resp = flask.make_response("", 304)
            resp.set_etag(etag, weak=True)
            resp.cache_control.no_cache = True
            return resp
        resp = flask.make_response(flask.jsonify(response_items))
        resp.set_etag(etag, weak=True)
        resp.cache_control.no_cache = True
        return resp

    return flask.jsonify(response_items)


@v2_api.route("/api/v2/conversations/<string:conversation_id>")
@require_auth
@api_doc_simple(
    responses={200: ConversationResponse, 404: ErrorResponse}, tags=["conversations-v2"]
)
def api_conversation(conversation_id: str):
    """Get conversation (V2).

    Retrieve a conversation with all its messages and metadata using the V2 API.

    Supports optional message pagination:
    - ``limit=N`` returns only the last N messages (default: all messages).
    - ``before=<index>`` combined with ``limit`` returns the N messages ending at
      ``<index>`` (exclusive), enabling "load older" pagination.  When ``limit``
      is set, the response includes ``total_messages``, ``has_more``, and
      ``before`` (the cursor for the next older page when ``has_more`` is true).
    """
    # Validate conversation_id to prevent path traversal
    if error := _validate_conversation_id(conversation_id):
        return error

    # Parse pagination params early for fast-fail on bad input
    try:
        limit = int(request.args["limit"]) if "limit" in request.args else None
    except (ValueError, TypeError):
        return flask.jsonify({"error": "limit must be a positive integer"}), 400
    if limit is not None and limit <= 0:
        return flask.jsonify({"error": "limit must be a positive integer"}), 400
    if limit is not None:
        limit = min(limit, 10000)

    try:
        before = int(request.args["before"]) if "before" in request.args else None
    except (ValueError, TypeError):
        return flask.jsonify({"error": "before must be a non-negative integer"}), 400
    if before is not None and before < 0:
        return flask.jsonify({"error": "before must be a non-negative integer"}), 400
    if before is not None and limit is None:
        return flask.jsonify({"error": "before requires limit to be set"}), 400

    logdir = get_logs_dir() / conversation_id
    # One snapshot for both the ETag and the body: if a step started in between, a
    # "generating" body would be cached under the idle ETag and outlive the step.
    session_state = _latest_session_state(conversation_id)
    etag = _etag_conversation(logdir, session_state)
    # Pagination params change the response body, so incorporate them into the ETag.
    etag_paged = f"{etag}-{limit}-{before}" if (etag and limit is not None) else etag
    if etag_paged and request.if_none_match.contains_weak(etag_paged):
        resp = flask.make_response("", 304)
        resp.set_etag(etag_paged, weak=True)
        resp.cache_control.no_cache = True
        return resp

    try:
        manager = LogManager.load(conversation_id, lock=False)
    except FileNotFoundError:
        return flask.jsonify(
            {"error": f"Conversation not found: {conversation_id}"}
        ), 404

    # Serialize the read-modify-write with approval changes and auto-naming;
    # a polling GET must never save an older grant over a revocation.
    with SessionManager.conversation_lock(conversation_id):
        # DELETE may have won after the log load. Check before chat_config_lock,
        # which creates its parent directory, or save could resurrect the chat.
        if not (logdir / "conversation.jsonl").exists():
            return flask.jsonify(
                {"error": f"Conversation not found: {conversation_id}"}
            ), 404
        with chat_config_lock(logdir):
            # Keep GET-driven migrations (inherited MCP secret stripping and
            # legacy encoding), but never persist defaults from a degraded read.
            chat_config = ChatConfig.load_or_create(logdir)
            # An unreadable saved config comes back without a logdir so that
            # nothing overwrites it; there is nothing to persist, and the GET
            # must still succeed.
            if chat_config._logdir is not None and not chat_config._degraded:
                try:
                    chat_config = chat_config.save()
                except (OSError, ValueError) as e:
                    # e.g. a workspace path the filesystem cannot link, or one
                    # that would displace a non-empty ``@log`` directory: serve
                    # the read, keep the file as it is.
                    logger.warning(
                        "Could not re-save chat config for %s: %s", conversation_id, e
                    )
    log_dict = manager.to_dict(branches=True)
    log_dict["logdir"] = str(logdir)

    # make all paths relative to workspace or logdir (no "../" or absolute paths)
    for msg in log_dict["log"]:
        if files := msg.get("files"):
            msg["files"] = [
                _abs_to_rel_workspace(f, chat_config.workspace, manager.logdir)
                for f in files
            ]
        if hashes := msg.get("file_hashes"):
            msg["file_hashes"] = client_file_hashes(
                hashes, chat_config.workspace, manager.logdir
            )

    # Apply message pagination when limit is specified.
    # Only the active-branch log is paginated; branches dict is left intact
    # (used for branch switching, not message display).
    if limit is not None:
        all_messages = log_dict["log"]
        total = len(all_messages)
        end = min(before, total) if before is not None else total
        end = max(0, end)
        start = max(0, end - limit)
        log_dict["log"] = all_messages[start:end]
        log_dict["total_messages"] = total
        log_dict["has_more"] = start > 0
        if start > 0:
            log_dict["before"] = start  # cursor for the next older page

    # Include agent info if available. GPTME_AGENT_COLOR overrides the
    # conversation agent's project color, matching TUI/CLI display.
    agent_config = chat_config.agent_config
    assistant_color = color_to_hex(
        env_agent_color() or (agent_config.color if agent_config else None)
    )
    if agent_config:
        log_dict["agent"] = {
            "name": agent_config.name,
            "avatar": agent_config.avatar,
            "color": assistant_color,
            "urls": agent_config.urls or None,
        }
        if chat_config.agent:
            log_dict["agent"]["path"] = str(chat_config.agent)
    elif assistant_color:
        log_dict["agent"] = {"color": assistant_color}

    if session_state:
        log_dict["session"] = session_state

    resp = flask.make_response(flask.jsonify(log_dict))
    if etag_paged:
        resp.set_etag(etag_paged, weak=True)
        resp.cache_control.no_cache = True
    return resp


def _path_component_len(part: str) -> int:
    """Length of a path component in the unit the host's NAME_MAX limits.

    NTFS limits names to 255 UTF-16 code units; POSIX filesystems to 255 bytes.
    Count POSIX names with the filesystem codec, including surrogateescaped
    bytes. Other lone surrogates still reach the later 400 rather than raising.
    """
    if os.name == "nt":
        return len(part.encode("utf-16-le", errors="surrogatepass")) // 2
    try:
        return len(os.fsencode(part))
    except UnicodeEncodeError:
        return len(part.encode(errors="surrogatepass"))


def _validate_chat_config_types(chat: dict) -> str | None:
    """Reject wrongly typed config.chat fields that would otherwise 500.

    ChatConfig.from_dict also rejects wrong-typed model/tools, but checking
    here first returns a field-specific 400 naming the request field.
    """
    model = chat.get("model")
    if model is not None and not isinstance(model, str):
        return "'config.chat.model' must be a string"
    tools = chat.get("tools")
    if tools is not None and not (
        isinstance(tools, list) and all(isinstance(t, str) for t in tools)
    ):
        return "'config.chat.tools' must be a list of strings"
    return _validate_chat_workspace(chat.get("workspace"))


def _validate_chat_workspace(workspace: object) -> str | None:
    """Reject a workspace value that would break every later path operation."""
    if workspace is None:
        return None
    if (
        not isinstance(workspace, str)
        or "\x00" in workspace
        or len(workspace) > 4096
        # A component over NAME_MAX makes every later stat() raise ENAMETOOLONG,
        # which Path.exists() does not swallow, so prompt building 500s.
        or any(_path_component_len(part) > 255 for part in PurePath(workspace).parts)
    ):
        return "'config.chat.workspace' must be a path string (max 4096 chars, 255 bytes per component)"
    return None


@v2_api.route("/api/v2/conversations/<string:conversation_id>", methods=["PUT"])
@require_auth
@api_doc(
    summary="Create conversation (V2)",
    description="Create a new conversation with initial configuration and messages using the V2 API",
    request_body=ConversationCreateRequest,
    responses={200: SessionResponse, 409: ErrorResponse, 400: ErrorResponse},
    parameters=[
        {
            "name": "conversation_id",
            "in": "path",
            "required": True,
            "schema": {"type": "string"},
            "description": "Conversation ID",
        }
    ],
    tags=["conversations-v2"],
)
def api_conversation_put(conversation_id: str):
    """Create a new conversation."""
    # Validate conversation_id to prevent path traversal
    if error := _validate_conversation_id(conversation_id):
        return error

    # Reject a bad request before taking the lock: conversation_lock allocates
    # a persistent per-id entry, so an invalid PUT must not allocate one.
    parsed = _parse_conversation_create(conversation_id)
    if not isinstance(parsed, _ConversationCreate):
        return parsed

    # Create under the conversation lock, as DELETE removes under it. Otherwise
    # a PUT that recreates the id while a DELETE is between removing the
    # directory and evicting sessions gets a session the DELETE then removes.
    with SessionManager.conversation_lock(conversation_id):
        return _create_conversation(conversation_id, parsed)


class _ConversationCreate(NamedTuple):
    """A validated conversation-create request (no side effects yet)."""

    request_config: ChatConfig
    auto_confirm: bool | int
    messages: list[
        tuple[Literal["system", "user", "assistant"], str, datetime, list[str]]
    ]
    prompt: str | None
    # The request asked for the default "@log" workspace, which is resolved
    # under the conversation lock (see _create_conversation).
    workspace_is_log: bool = False
    # Tools for a request that names none, resolved here: an invalid
    # TOOL_ALLOWLIST is a 400 and must not allocate the lock either.
    default_tools: list[str] | None = None


def _parse_conversation_create(
    conversation_id: str,
) -> tuple[flask.Response, int] | _ConversationCreate:
    """Validate a conversation-create request; an error response, or the request."""
    logdir = get_logs_dir() / conversation_id

    req_json = request.get_json(silent=True)
    if req_json is None:
        if request.get_data(cache=True):
            return flask.jsonify({"error": "Malformed JSON in request body"}), 400
        req_json = {}
    if not isinstance(req_json, dict):
        return flask.jsonify({"error": "JSON body must be an object"}), 400

    # Validate auto_confirm type before any side effects (CWE-20: truthy coercion).
    # "false" (string) is truthy in Python — must reject non-bool/int values.
    # Same pattern as api_v2_sessions.py.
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

    # Validate all messages before creating any side effects (directories).
    # This prevents orphaned directories when validation fails: if logdir.mkdir()
    # runs before a 400 is returned, the same conversation_id gets a 409 on retry.
    messages_raw = req_json.get("messages", [])
    if not isinstance(messages_raw, list):
        return flask.jsonify({"error": "'messages' must be a list"}), 400
    _RoleType = Literal["system", "user", "assistant"]
    valid_roles = ("system", "user", "assistant")
    validated_msgs: list[tuple[_RoleType, str, datetime, list[str]]] = []
    for msg in messages_raw:
        if not isinstance(msg, dict):
            return flask.jsonify({"error": "Each message must be an object"}), 400
        if msg.get("role") not in valid_roles:
            return (
                flask.jsonify(
                    {
                        "error": f"Invalid role: {msg.get('role')}. Must be one of: {valid_roles}"
                    }
                ),
                400,
            )
        if "content" not in msg:
            return flask.jsonify(
                {"error": "Message missing required 'content' field"}
            ), 400
        if not isinstance(msg["content"], str):
            return flask.jsonify({"error": "Message 'content' must be a string"}), 400
        if "timestamp" in msg:
            try:
                ts: datetime = isoparse(msg["timestamp"])
            except (ValueError, OverflowError, TypeError):
                return flask.jsonify(
                    {"error": f"Invalid timestamp format: {msg['timestamp']}"}
                ), 400
        else:
            ts = datetime.now(tz=timezone.utc)
        files_raw = msg.get("files", [])
        if not isinstance(files_raw, list) or not all(
            isinstance(f, str) for f in files_raw
        ):
            return flask.jsonify(
                {"error": "Message 'files' must be a list of strings"}
            ), 400
        # Reject before the conversation lock, which allocates a per-id entry:
        # a NUL or lone surrogate makes path resolution raise: a 500 (#6844).
        if any(_is_unresolvable_path_str(f) for f in files_raw):
            return flask.jsonify({"error": _BAD_FILE_PATH_ERROR}), 400
        validated_msgs.append(
            (cast(_RoleType, msg["role"]), msg["content"], ts, files_raw)
        )
    if error := _too_many_attachments(sum(len(m[3]) for m in validated_msgs)):
        return error

    config_raw = req_json.get("config", {})
    if not isinstance(config_raw, dict):
        return flask.jsonify({"error": "'config' must be an object"}), 400
    prompt = req_json.get("prompt")
    if "prompt" in req_json and not isinstance(prompt, str):
        return flask.jsonify({"error": "'prompt' must be a string"}), 400

    # Load or create the chat config, overriding values from request config if provided
    config_dict = dict(config_raw)
    config_dict["_logdir"] = logdir  # Pass logdir for "@log" workspace resolution
    # Server sessions default to an isolated per-conversation workspace so they
    # don't inherit the server process's cwd.  Clients can override by passing an
    # explicit workspace in the request config (e.g. the webui workspace picker,
    # which sends "." or an absolute path for every new conversation).
    #
    # No containment check here: an authorized API client can already run
    # arbitrary shell commands through the agent, so restricting the workspace
    # at creation adds no security boundary — it only broke webui conversation
    # creation. Network binds require bearer auth and browsers can't send
    # cross-origin JSON PUTs without an explicit --cors-origin opt-in.
    # Workspace changes on *existing* conversations remain contained (see the
    # config PATCH handler).
    config_dict.setdefault("chat", {})
    if not isinstance(config_dict["chat"], dict):
        return flask.jsonify({"error": "'config.chat' must be an object"}), 400
    # A deployment default (--default-workspace) replaces @log only when the
    # client named no workspace; an explicit value, including "@log", wins.
    config_dict["chat"].setdefault(
        "workspace",
        flask.current_app.config.get("SERVER_DEFAULT_WORKSPACE") or "@log",
    )
    config_raw_workspace_is_log = config_dict["chat"]["workspace"] == "@log"
    if type_error := _validate_chat_config_types(config_dict["chat"]):
        return flask.jsonify({"error": type_error}), 400
    # A new conversation starts at Ask: session approval is granted per
    # conversation through the approval-policy endpoint, never copied in.
    config_dict["chat"].pop("approval_policy", None)
    try:
        request_config = ChatConfig.from_dict(config_dict, create_workspace=False)
        if isinstance(request_config.model, str):
            request_config.model = request_config.model.strip()
            _validate_conversation_model(request_config.model)
        # A requested "@log" workspace is created fresh under the lock, so project
        # config can't apply. Don't read it through a link a conversation being
        # deleted may still own at logdir/workspace.
        effective_model = _effective_model_for_effort_validation(
            request_config, fresh_workspace=config_raw_workspace_is_log
        )
        if effective_model:
            from ..llm.models.effort import validate_reasoning_effort

            validate_reasoning_effort(
                get_model(effective_model), request_config.reasoning_effort
            )
    except ValueError as exc:
        return flask.jsonify({"error": str(exc)}), 400

    # A secret supplied at creation for a server the user/project config owns
    # would be stripped on save (see _mcp_secret_override_error).
    if request_config.mcp is not None:
        mcp_override_error = _mcp_secret_override_error(
            request_config.mcp,
            None,
            _global_mcp_servers(
                None if config_raw_workspace_is_log else request_config.workspace
            ),
        )
        if mcp_override_error:
            return flask.jsonify({"error": mcp_override_error}), 400

    # A reused request thread still holds the read-only state of the conversation
    # it served last; this conversation's own profile decides, below.
    # Reset before any tool resolution, which filters by it.
    set_read_only_session(False)

    # Rejected here rather than after the conversation's directory is created,
    # so a request that can never succeed doesn't allocate its lock. This lets
    # the 403/400 precede the 409 for an existing id, as the checks above do.
    normalized_tools, forbidden = _resolve_requested_tools(request_config.tools)
    if forbidden:
        return (
            flask.jsonify(
                {
                    "error": "Tools not permitted by the server --tools allowlist: "
                    + ", ".join(forbidden)
                }
            ),
            403,
        )
    request_config.tools = normalized_tools
    # Same reason: an unknown tool name is a 400, so checking it after the lock
    # would leave a permanent entry for a request that never creates anything.
    if error := _unknown_tool_error(
        request_config, fresh_workspace=config_raw_workspace_is_log
    ):
        return error
    # The workspace-escape check runs again against the created workspace in
    # _create_conversation, which builds the attachment paths.
    for *_, files_raw in validated_msgs:
        for f_str in files_raw:
            checked = _resolve_message_file_reference(
                f_str, None if config_raw_workspace_is_log else request_config.workspace
            )
            if isinstance(checked, tuple):
                return checked

    default_tools = None
    if _tools_unset(request_config.tools):
        try:
            default_tools = _default_conversation_tools()
        except ValueError as exc:  # an invalid TOOL_ALLOWLIST
            return flask.jsonify({"error": str(exc)}), 400

    return _ConversationCreate(
        request_config,
        auto_confirm,
        validated_msgs,
        prompt,
        workspace_is_log=config_raw_workspace_is_log,
        default_tools=default_tools,
    )


def _create_conversation(
    conversation_id: str, req: _ConversationCreate
) -> flask.Response | tuple[flask.Response, int]:
    """Create a conversation; the caller holds its conversation lock."""
    logdir = get_logs_dir() / conversation_id
    request_config, auto_confirm, validated_msgs, prompt, workspace_is_log = req[:5]

    # Create the log directory atomically to avoid TOCTOU race
    try:
        logdir.mkdir(parents=True)
    except FileExistsError:
        return (
            flask.jsonify({"error": f"Conversation already exists: {conversation_id}"}),
            409,
        )
    try:  # A leftover logdir would turn every retry into 409 (#6171).
        if workspace_is_log:
            # Resolve "@log" now that the id is ours and its logdir is fresh. Parsing
            # ran before the lock, when a conversation being deleted could still own
            # logdir/workspace as a link to an external project.
            request_config.workspace = (logdir / "workspace").resolve()
        # A reused id (e.g. a logdir removed outside the server) starts at Ask.
        clear_approval_policy(conversation_id)
        clear_pending_approvals(conversation_id)
        discard_stranded_steers(logdir)

        # Unknown tool names were rejected before the lock, in _parse_conversation_create.
        try:
            chat_config = ChatConfig.load_or_create(logdir, request_config)
            if prompt is not None:
                chat_config.prompt = prompt
            elif chat_config.prompt is not None:
                prompt = chat_config.prompt
            else:
                project = get_project_config(chat_config.workspace)
                prompt = (project.system if project else None) or "full"
            # Default tools before building the prompt so it only advertises tools the
            # conversation will actually have.
            if _tools_unset(chat_config.tools):
                chat_config.tools = (
                    req.default_tools
                    if req.default_tools is not None
                    else _default_conversation_tools()
                )
        # InvalidConfigError from the workspace gptme.toml, or an invalid TOOL_ALLOWLIST
        except ValueError as exc:
            shutil.rmtree(logdir, ignore_errors=True)
            _invalidate_conversations_cache()
            return flask.jsonify({"error": str(exc)}), 400

        # Honor the TOOL_FORMAT env/config setting like the CLI does when the
        # request leaves it unset; persisted below so steps use the same format.
        if not chat_config.tool_format:
            env_tool_format = get_config().get_env("TOOL_FORMAT")
            if env_tool_format in get_args(ToolFormat):
                chat_config.tool_format = cast("ToolFormat", env_tool_format)
            elif env_tool_format:
                logger.warning("Ignoring invalid TOOL_FORMAT=%r", env_tool_format)

        # Effective tool format for prompt generation: explicit config > model default >
        # markdown. Model default is NOT persisted — session_step.py resolves it at
        # step time via `chat_config.tool_format or model_meta.default_tool_format`.
        # The config PATCH rebuild below must use the same resolution, so keep this
        # in the shared helper rather than inlining it here.
        _prompt_tool_format = _resolve_prompt_tool_format(chat_config)

        # A new conversation owns a new dedup set. Flask reuses request threads and
        # does not reset this ContextVar, so a set bound by an earlier conversation
        # would otherwise be mutated here and shared with this one (gptme#5982).
        _loaded_agent_files_var.set(set())
        prompt_tools = list(get_toolchain(chat_config.tools, strict=False))
        if is_read_only_profile(chat_config.agent_profile):
            # The steps will not load these tools, so do not describe them.
            # Without ipython, function-only tools are called directly, as in init_tools().
            prompt_tools = with_direct_function_calls(
                restrict_tools_for_read_only(prompt_tools)
            )
        msgs = list(
            get_prompt(
                tools=prompt_tools,
                interactive=chat_config.interactive,
                tool_format=_prompt_tool_format,
                model=_effective_model(chat_config),
                prompt=prompt,
                profile=(
                    get_profile(chat_config.agent_profile)
                    if chat_config.agent_profile
                    else None
                ),
                workspace=chat_config.workspace,
                agent_path=chat_config.agent,
                initial_prompt=next(
                    (
                        content
                        for role, content, _, _ in validated_msgs
                        if role == "user"
                    ),
                    None,
                ),
            )
        )

        # Inject output-format capability hint for webui mode
        # gptme-webui renders ```html code blocks in a sandboxed iframe with
        # Code/Preview tabs — inform the model so it can use HTML when it provides
        # a richer experience for the reader.
        # Set GPTME_SERVE_HTML_HINT=false to disable for non-webui API clients.
        _append_webui_html_hint(msgs, prompt=prompt)

        resolved_prompt = _resolve_conversation_system_prompt(chat_config)
        # Persist the resolved prompt back to chat_config so it survives server
        # restarts that don't pass --default-profile (fixes Greptile P1 durability gap).
        if resolved_prompt and not chat_config.system_prompt:
            chat_config.system_prompt = resolved_prompt
        _append_conversation_system_prompt(msgs, resolved_prompt)

        for role, content, timestamp, files_raw in validated_msgs:
            file_paths: list[FilePath] = []
            if files_raw:
                validated_files = _validate_message_file_references(
                    files_raw, chat_config.workspace, logdir
                )
                if isinstance(validated_files, tuple):
                    shutil.rmtree(logdir, ignore_errors=True)
                    return validated_files
                file_paths = validated_files
            msgs.append(Message(role, content, timestamp=timestamp, files=file_paths))

        # Do not snapshot user/project MCP into config.toml: it copied global
        # secrets onto disk (#5467); Config.mcp merges them at runtime.
        # The context manager releases the log's file lock when the block
        # exits: on Windows an open ``.lock`` makes the cleanup rmtree below
        # a silent no-op, and the leftover logdir turns every retry into 409.
        with LogManager.load(logdir=logdir, initial_msgs=msgs, create=True) as new_log:
            new_log.write()
        chat_config.save()
    except BaseException:
        shutil.rmtree(logdir, ignore_errors=True)
        # A concurrent list request can have cached the logdir between the
        # write above and this cleanup; drop it so the failed id does not
        # keep showing up as a conversation.
        _invalidate_conversations_cache()
        raise

    # Create a session for this conversation
    session = SessionManager.create_session(conversation_id)

    # Set auto_confirm_count from the already-validated auto_confirm value
    if type(auto_confirm) is bool:
        if auto_confirm:
            session.auto_confirm_count = 999
    elif auto_confirm > 0:
        session.auto_confirm_count = auto_confirm

    _invalidate_conversations_cache()
    return flask.jsonify(
        {"status": "ok", "conversation_id": conversation_id, "session_id": session.id}
    )


# The `client_id`s of the last messages saved, with the time each was saved at, so
# that one sent again because its answer got lost or came late isn't saved twice.
# Oldest first. A message since deleted or cut away no longer counts as saved. A
# command leaves no message in the log, so its id has no time and always counts. Once
# it has run, its answer is kept instead: it says whether the model has to reply.
_saved_client_ids: dict[tuple[str, str, str], datetime | dict | None] = {}
_saved_client_ids_lock = threading.Lock()


def _remember_client_id(
    conversation_id: str,
    client_id: str | None,
    branch: str,
    saved: datetime | dict | None,
) -> None:
    if client_id is None:
        return
    with _saved_client_ids_lock:
        _saved_client_ids[conversation_id, branch, client_id] = saved
        if len(_saved_client_ids) > 1000:
            del _saved_client_ids[next(iter(_saved_client_ids))]


def _answer_if_still_saved(
    logdir: Path, conversation_id: str, client_id: str, branch: str
) -> dict | None:
    """The answer for a message that is sent again; None if it isn't saved (any more)."""
    key = (conversation_id, branch, client_id)
    with _saved_client_ids_lock:
        if key not in _saved_client_ids:
            return None
        saved_at = _saved_client_ids[key]
    if isinstance(saved_at, dict):
        return saved_at
    if saved_at is None:
        # Its answer says whether a reply is due, so don't guess: a Retry gets it.
        return {"error": "This command is still running"}
    try:
        log = LogManager.load(logdir, branch=branch)
    except Exception:
        # Let the normal path report what is wrong with the conversation.
        return None
    # The full history: compaction hides a message without deleting it.
    if any(m.timestamp == saved_at for m in log.full_log.messages):
        return {"status": "ok"}
    with _saved_client_ids_lock:
        _saved_client_ids.pop(key, None)
    return None


def _answer_from_log(log: LogManager, client_id: str) -> dict | None:
    """The same from the ids in the log, once a restart or 1000 newer ids took ours."""
    for m in log.full_log.messages:
        if (m.metadata or {}).get("client_id") == client_id:
            if m.role == "user" and is_message_command(m.content):
                # Whether it ran to its end, and what it answered, is gone.
                return {
                    "error": "The server no longer knows how this command ended. To run it again, send it again as a new message."
                }
            return {"status": "ok"}
    return None


@v2_api.route("/api/v2/conversations/<string:conversation_id>", methods=["POST"])
@require_auth
@api_doc(
    summary="Add message to conversation (V2)",
    description="Add a new message to an existing conversation using the V2 API",
    request_body=MessageCreateRequest,
    responses={200: StatusResponse, 400: ErrorResponse, 404: ErrorResponse},
    parameters=[CONVERSATION_ID_PARAM],
    tags=["conversations-v2"],
)
def api_conversation_post(conversation_id: str):
    """Append a message to a conversation."""
    if error := _validate_conversation_id(conversation_id):
        return error

    req_json = request.get_json(silent=True)
    if req_json is None:
        return flask.jsonify({"error": "No JSON data provided"}), 400
    if not isinstance(req_json, dict):
        return flask.jsonify({"error": "JSON body must be an object"}), 400

    if "role" not in req_json or "content" not in req_json:
        return flask.jsonify({"error": "Missing required fields (role, content)"}), 400

    # Validate field types
    if not isinstance(req_json["content"], str):
        return flask.jsonify({"error": "content must be a string"}), 400

    # Validate role against allowed values
    valid_roles = ("system", "user", "assistant")
    if req_json["role"] not in valid_roles:
        return (
            flask.jsonify(
                {
                    "error": f"Invalid role: {req_json['role']}. Must be one of: {valid_roles}"
                }
            ),
            400,
        )

    branch = req_json.get("branch", "main")
    if error := _validate_branch(branch):
        return error
    tool_allowlist = _get_optional_string_list_field(req_json, "tools")
    if isinstance(tool_allowlist, tuple):
        return tool_allowlist

    # Count attachments before any side effect: LogManager.load and init_tools
    # mutate process-wide tool state, so an over-limit POST must be rejected
    # before them. Path resolution still needs the log's workspace and stays
    # below.
    files_result = _get_optional_string_list_field(req_json, "files")
    if isinstance(files_result, tuple):
        return files_result
    if files_result is not None and (error := _too_many_attachments(len(files_result))):
        return error

    client_id = req_json.get("client_id")
    if not isinstance(client_id, str) or not 0 < len(client_id) <= 100:
        client_id = None

    def message_added(msg: Message, log: LogManager) -> MessageAddedEvent:
        event: MessageAddedEvent = {
            "type": "message_added",
            "message": msg2dict(msg, log.workspace, log.logdir),
        }
        # Echoed, so a client recognizes its own message here even if the answer
        # to this request gets lost.
        if client_id is not None:
            event["client_id"] = client_id
        return event

    # Check conversation existence before branch to return accurate error messages.
    logdir = get_logs_dir() / conversation_id
    if not logdir.exists():
        return (
            flask.jsonify({"error": f"Conversation not found: {conversation_id}"}),
            404,
        )

    # Releases the log's lock on every return, or once a command has run. Kept
    # longer, it would shut a terminal out of an idle conversation.
    with (
        contextlib.ExitStack() as log_lock,
        SessionManager.conversation_lock(conversation_id),
    ):
        # Another serialized DELETE may have removed it while we waited.
        if not logdir.exists():
            return (
                flask.jsonify({"error": f"Conversation not found: {conversation_id}"}),
                404,
            )

        if client_id and (
            answer := _answer_if_still_saved(logdir, conversation_id, client_id, branch)
        ):
            return flask.jsonify(answer), 409 if "error" in answer else 200

        # Current-epoch tools only: the WebUI posts the next message before
        # /step, so a tool revoked by /interrupt must not block it.
        if (
            SessionManager.conversation_generating(conversation_id)
            or SessionManager.conversation_executing_current_tools(conversation_id)
            or SessionManager.command_is_active(conversation_id)
        ):
            # What is generated may be the reply to this very message.
            with contextlib.suppress(Exception):
                if client_id and (
                    answer := _answer_from_log(
                        LogManager.load(logdir, branch=branch, lock=False), client_id
                    )
                ):
                    return flask.jsonify(answer), 409 if "error" in answer else 200
            return (
                flask.jsonify(
                    {"error": "Cannot add message while generation is in progress"}
                ),
                409,
            )

        try:
            log = log_lock.enter_context(LogManager.load(logdir, branch=branch))
        except FileNotFoundError:
            return (
                flask.jsonify({"error": f"Branch not found: {branch}"}),
                404,
            )
        except UnreadableConversationError as exc:
            # The transcript has bytes but no readable rows. Appending would
            # replace it, so refuse and leave it untouched.
            return flask.jsonify({"error": str(exc)}), 409

        if client_id and (answer := _answer_from_log(log, client_id)):
            return flask.jsonify(answer), 409 if "error" in answer else 200

        # A reused request thread still holds the tools of the conversation it
        # served last; init_tools only appends, so start from an empty list.
        clear_tools()
        if tool_allowlist is not None:
            try:
                # A list sent with the request is never a saved one.
                init_tools(
                    SessionManager.clamp_to_server_tools(tool_allowlist), saved_tools=()
                )
            except ValueError as exc:
                return flask.jsonify({"error": str(exc)}), 400
            except Exception as exc:
                return flask.jsonify({"error": f"Failed to load tool: {exc}"}), 400

        # Validate and convert file paths from JSON strings to Path objects
        file_paths: list[FilePath] = []
        if files_result is not None:
            validated_files = _validate_message_file_references(
                files_result, log.workspace, log.logdir
            )
            if isinstance(validated_files, tuple):
                return validated_files
            file_paths = validated_files
        msg = Message(
            req_json["role"],
            req_json["content"],
            files=file_paths,
            # Tells the sender's message from the same words sent by another window.
            metadata={"client_id": client_id} if client_id else None,
        )

        # Check if the message is a slash command (e.g. /help, /model, /tools)
        if msg.role == "user" and is_message_command(msg.content):
            # Block commands that are unsafe in server context (see _SERVER_BLOCKED_COMMANDS)
            parts = msg.content.lstrip("/").split()
            cmd_name = parts[0] if parts else ""
            if cmd_name in _SERVER_BLOCKED_COMMANDS:
                return flask.jsonify(
                    {"error": f"Command /{cmd_name} is not available in server mode"}
                ), 400
            # Steps would not load it, but the prompt would offer it to the model.
            args = [part for part in parts[1:] if part != "--all"]
            if cmd_name == "tools" and args[:1] == ["load"]:
                _, forbidden = _resolve_requested_tools(args[1:2])
                if forbidden:
                    return flask.jsonify(
                        {
                            "error": "Tool not permitted by the server --tools allowlist: "
                            + forbidden[0]
                        }
                    ), 403

            # Reserve the conversation before releasing the lock. Command execution
            # may call an LLM or tools, so keeping the lock held would block rather
            # than promptly reject concurrent mutations and /step requests.
            SessionManager.start_command(conversation_id)
            command_log_lock = log_lock.pop_all()
        else:
            # A steering message the previous turn never reached was sent
            # before this one, so it goes into the log first.
            def _append_steered(steered: Message) -> None:
                steered = log.append(steered)
                SessionManager.add_event(
                    conversation_id,
                    {
                        "type": "message_added",
                        "message": msg2dict(steered, log.workspace, log.logdir),
                    },
                )

            append_steer_prompts(logdir, _append_steered, branch=log.current_branch)
            msg = log.append(msg)
            _remember_client_id(conversation_id, client_id, branch, msg.timestamp)

            # Notify all sessions that a new message was added
            SessionManager.add_event(
                conversation_id,
                message_added(msg, log),
            )

            # Partial cache update: only refresh this conversation's entry so the
            # conversations-list endpoint can keep serving from cache during streaming.
            _update_conversation_in_cache(conversation_id)
            return flask.jsonify({"status": "ok"})

    # Append and execute a command under its reservation, not the conversation lock.
    # The reservation is always cleared, including when handle_cmd raises.
    from ..lessons.skill_commands import is_skill_command  # fmt: skip
    from ..util.cost_tracker import CostTracker, session_id_for_logdir  # fmt: skip

    responses: list[Message] = []
    # What a Retry hears if this ends below without an answer: it may have run.
    answer = {
        "error": "This command failed on the server. To run it again, send it again as a new message."
    }
    running = False
    try:
        CostTracker.ensure_session(session_id_for_logdir(log.logdir))
        chat_config = _load_execution_config(logdir)
        if isinstance(chat_config, tuple):
            return chat_config
        # A plain message needs no tools, a command its conversation's own, as a
        # step does: this thread can still have the config (agent profile) and
        # tools of another conversation.
        if error := _init_request_tools(chat_config, tool_allowlist):
            return error
        shown = list(log.log.messages)  # what an open page shows
        msg = log.append(msg)
        _remember_client_id(conversation_id, client_id, branch, None)
        running = True
        _len_after_cmd_append = len(log.log.messages)

        def _emit(m: Message) -> None:
            m = log.append(m)
            responses.append(m)
            shown.append(m)
            SessionManager.add_event(
                conversation_id,
                {
                    "type": "message_added",
                    "message": msg2dict(m, log.workspace, log.logdir),
                },
            )

        # Determine whether the command is a skill command. Skill handlers call
        # undo(1) to remove the /skill:<name> message from the log and replace
        # it with the skill prompt, so we defer their message_added event until
        # after handle_cmd to avoid emitting a phantom message the client can
        # never reconcile. Regular commands yield responses, so the event must
        # arrive FIRST (user message → response is the expected SSE order).
        _cmd_name = msg.content.strip().split()[0].lstrip("/")
        _is_skill = is_skill_command(_cmd_name)
        if not _is_skill:
            shown.append(msg)
            SessionManager.add_event(
                conversation_id,
                message_added(msg, log),
            )

        def _run_command() -> None:
            for resp in handle_cmd(msg.content, log, from_user=True):
                _emit(resp)

        note: Message | None = None
        failed = False
        try:
            with capture_printed() as printed:
                run_command_at_cwd(
                    conversation_id, branch, chat_config.workspace, _run_command
                )
            # For skill commands: emit only when the handler did not undo the
            # message (log length stayed at or above the pre-responses baseline).
            if _is_skill and len(log.log.messages) >= _len_after_cmd_append:
                shown.append(msg)
                SessionManager.add_event(
                    conversation_id,
                    message_added(msg, log),
                )
            # Skill commands (and any other handler using queue_prompt) write
            # a follow-up user prompt to the durable queue instead of yielding.
            # The CLI drains that queue at the top of its chat loop; drain
            # here so the next /step sees the prompt as a normal user message.
            for queued in drain_prompt_queue(log.logdir, branch=log.current_branch):
                _emit(queued)
            # A command that answers with messages prints only its progress, or
            # the same text once more (`/shell`).
            if not responses:
                note = printed_note(_cmd_name, printed.getvalue())
        except Exception as e:
            logger.exception("Error executing command: %s", msg.content)
            # Discard any prompt queued by a handler that raised, so stale
            # prompts don't leak into the next command's conversation turn.
            # Scope to this branch so a named branch's queued intent survives.
            try:
                list(drain_prompt_queue(log.logdir, branch=log.current_branch))
            except Exception:
                pass
            text = f"Command error: {e}"
            if isinstance(e, EOFError) and str(e) in {"", "EOF when reading a line"}:
                # Only the name: the arguments may hold a secret, and the line
                # that held them is removed below.
                text = f"`/{_cmd_name}` asks a question, which can't be answered here. "
                if (line := msg.content.strip()) in _COMMANDS_TAKING_THE_ANSWER:
                    text += f"Put the answer after the command: `{line} <answer>`."
                else:
                    text += "Use it in the terminal."
            # As in the terminal, the model gets neither the failure to answer nor
            # the command's own line.
            if log.log.messages[-1:] == [msg]:
                log.undo(1, quiet=True)
            note = as_command_output(Message("system", text, ui_only=True))
            failed = True
        if note:
            responses.append(note)
        from ..chat import _should_prompt_for_input  # fmt: skip

        answer = {
            "status": "ok",
            "command": True,
            "responses": len(responses),
            # Clients call /step only if the command left something for the
            # model to answer. The terminal's decision is not enough alone:
            # /commit and /pre-commit remove their own line, so their work
            # may be in a log with no user message left.
            "awaiting_reply": not failed
            and (
                not _should_prompt_for_input(log.log)
                or bool(
                    responses
                    and responses[-1].role == "system"
                    and not (responses[-1].metadata or {}).get("command_output")
                )
            ),
        }
        if log.logdir != logdir:  # `/fork` went on in the copy
            log = LogManager.load(logdir, branch=branch, lock=False)
        # The page has shown the command's line, but most commands remove it, and
        # `/undo` removes more. Without this, the page would count its messages
        # differently from the server, and an edit could hit the wrong one.
        if shown != log.log.messages:
            log_dict = log.to_dict(branches=True)
            SessionManager.add_event(
                conversation_id,
                {
                    "type": "conversation_edited",
                    "index": len(log.log.messages),
                    "truncated": True,
                    "log": log_dict.get("log", []),
                    "branches": log_dict.get("branches", {}),
                },
            )
        if note:
            note = log.append(note)
            SessionManager.add_event(
                conversation_id,
                {
                    "type": "message_added",
                    "message": msg2dict(note, log.workspace, log.logdir),
                },
            )
        # Other open pages keep the old name until they hear of the new one.
        config_after = ChatConfig.from_logdir(logdir, create_workspace=False)
        if config_after.name != chat_config.name:
            changed_event: ConfigChangedEvent = {
                "type": "config_changed",
                "config": _conversation_config_response(config_after, conversation_id),
                "changed_fields": ["name"],
            }
            SessionManager.add_event(conversation_id, changed_event)
        return flask.jsonify(answer)
    finally:
        if running:
            # A command can also add (`/fork`) or remove conversations.
            _invalidate_conversations_cache()
            _remember_client_id(conversation_id, client_id, branch, answer)
        command_log_lock.close()
        SessionManager.finish_command(conversation_id)


@v2_api.route(
    "/api/v2/conversations/<string:conversation_id>/messages/<int:index>",
    methods=["PATCH"],
)
@require_auth
@api_doc(
    summary="Edit message in conversation (V2)",
    description="Edit a user message in a conversation. With ?truncate=1, removes all messages after the edited one.",
    responses={
        200: ConversationResponse,
        400: ErrorResponse,
        404: ErrorResponse,
        409: ErrorResponse,
    },
    parameters=[
        CONVERSATION_ID_PARAM,
        {
            "name": "index",
            "in": "path",
            "required": True,
            "schema": {"type": "integer"},
            "description": "Message index",
        },
        {
            "name": "truncate",
            "in": "query",
            "required": False,
            "schema": {"type": "string", "enum": ["0", "1"]},
            "description": "If '1', remove all messages after the edited one",
        },
    ],
    tags=["conversations-v2"],
)
def api_conversation_edit_message(conversation_id: str, index: int):
    """Edit a message in a conversation.

    Only user messages can be edited. Creates a backup branch before editing.
    With ?truncate=1, removes all messages after the edited one.
    """
    # Validate conversation_id to prevent path traversal
    if error := _validate_conversation_id(conversation_id):
        return error

    req_json = request.get_json(silent=True)
    if req_json is None:
        if request.get_data(cache=True):
            return flask.jsonify({"error": "Malformed JSON in request body"}), 400
        req_json = {}
    elif not isinstance(req_json, dict):
        return flask.jsonify({"error": "JSON body must be an object"}), 400

    content = req_json.get("content")
    files = req_json.get("files")  # Optional list of file paths
    truncate = request.args.get("truncate") == "1"

    if content is not None and not isinstance(content, str):
        return flask.jsonify({"error": "content must be a string"}), 400
    if files is not None and (
        not isinstance(files, list) or not all(isinstance(f, str) for f in files)
    ):
        return flask.jsonify({"error": "files must be a list of strings"}), 400

    # Content or files required for edits, but optional for pure truncation
    has_changes = content is not None or files is not None
    if not truncate and not has_changes:
        return flask.jsonify({"error": "content or files is required"}), 400

    # Reject missing conversations before allocating a persistent lock entry.
    try:
        manager = LogManager.load(conversation_id, lock=False)
    except FileNotFoundError:
        return (
            flask.jsonify({"error": f"Conversation not found: {conversation_id}"}),
            404,
        )

    # Keep the complete read-modify-write atomic with respect to /step.
    # /step takes the same lock before reserving generation. Reload inside the
    # lock so deletion between the existence check and lock acquisition is safe.
    with SessionManager.conversation_lock(conversation_id):
        if (
            SessionManager.conversation_generating(conversation_id)
            or SessionManager.conversation_executing_tools(conversation_id)
            or SessionManager.command_is_active(conversation_id)
        ):
            return (
                flask.jsonify({"error": "Cannot edit while generation is in progress"}),
                409,
            )

        try:
            manager = LogManager.load(conversation_id, lock=False)
        except FileNotFoundError:
            return (
                flask.jsonify({"error": f"Conversation not found: {conversation_id}"}),
                404,
            )

        msgs = list(manager.log.messages)
        if index < 0 or index >= len(msgs):
            return (
                flask.jsonify(
                    {"error": f"Message index {index} out of range (0-{len(msgs) - 1})"}
                ),
                404,
            )

        # Content/file changes are only allowed on user messages.
        # Truncation (without content change) is allowed on any message.
        content_changed = content is not None and content != msgs[index].content
        # Compare and re-resolve in the form GET serves (workspace/logdir
        # relative), not the stored absolute paths: a webui that resends the
        # list unchanged must neither count as a change nor repoint a file.
        existing_rel = [
            _abs_to_rel_workspace(f, manager.workspace, manager.logdir)
            for f in msgs[index].files
        ]
        existing_files = dict(zip(existing_rel, msgs[index].files))
        files_changed = files is not None and existing_rel != files
        # Bound the references this request asks the server to resolve. A
        # message written before the limit existed (or under a higher one)
        # keeps its allowance, so editing its text does not force the client to
        # strip attachments; only growth past that allowance is refused.
        if files is not None:
            allowance = max(_max_attachments(), len(msgs[index].files))
            if error := _too_many_attachments(len(files), limit=allowance):
                return error

        if (content_changed or files_changed) and msgs[index].role != "user":
            return flask.jsonify({"error": "Can only edit user messages"}), 400

        # Reject edits that would leave a message with neither text nor attachments.
        # Attachment-only edits (e.g. content="" with non-empty files) remain valid.
        if content is not None or files is not None:
            resulting_content = content if content is not None else msgs[index].content
            resulting_files = files if files is not None else msgs[index].files
            if not resulting_content.strip() and not resulting_files:
                return flask.jsonify({"error": "content must not be empty"}), 400

        if content_changed or files_changed:
            replacements: dict = {}
            if content_changed:
                replacements["content"] = content
            if files_changed and files is not None:
                validated_files = _validate_message_file_references(
                    files, manager.workspace, manager.logdir, keep=existing_files
                )
                if isinstance(validated_files, tuple):
                    return validated_files
                replacements["files"] = validated_files
            edited_msg = replace(msgs[index], **replacements)
            new_msgs = (
                msgs[:index] + [edited_msg] + ([] if truncate else msgs[index + 1 :])
            )
        elif truncate:
            new_msgs = msgs[: index + 1]
        else:
            return flask.jsonify({"error": "No changes requested"}), 400

        if _has_queued_execution(conversation_id):
            return (
                flask.jsonify({"error": "Cannot edit while tools are waiting to run"}),
                409,
            )

        manager.edit(Log(new_msgs))

        # The edited history supersedes any approval tied to the old messages.
        # Drop it under the lock and publish the empty batch so every viewer
        # clears its approval card, just as /step and /rerun do.
        superseded = _discard_pending_approvals(
            conversation_id, clear_reply_timestamps=True
        )

        # Build response with updated conversation
        log_dict = manager.to_dict(branches=True)

        # Emit SSE event
        SessionManager.add_event(
            conversation_id,
            {
                "type": "conversation_edited",
                "index": index,
                "truncated": truncate,
                "log": log_dict.get("log", []),
                "branches": log_dict.get("branches", {}),
            },
        )

        if superseded:
            _publish_tool_state(conversation_id)

        _invalidate_conversations_cache()
        return flask.jsonify(log_dict)


@v2_api.route(
    "/api/v2/conversations/<string:conversation_id>/messages/<int:index>",
    methods=["DELETE"],
)
@require_auth
@api_doc(
    summary="Delete message from conversation (V2)",
    description="Delete a message from a conversation. Creates a backup branch before deleting.",
    responses={
        200: ConversationResponse,
        400: ErrorResponse,
        404: ErrorResponse,
        409: ErrorResponse,
    },
    parameters=[
        CONVERSATION_ID_PARAM,
        {
            "name": "index",
            "in": "path",
            "required": True,
            "schema": {"type": "integer"},
            "description": "Message index",
        },
    ],
    tags=["conversations-v2"],
)
def api_conversation_delete_message(conversation_id: str, index: int):
    """Delete a message from a conversation.

    Removes the message at the given index and keeps all other messages intact.
    Creates a backup branch before deleting.
    """
    # Validate conversation_id to prevent path traversal
    if error := _validate_conversation_id(conversation_id):
        return error

    # Reject missing conversations before allocating a persistent lock entry.
    try:
        manager = LogManager.load(conversation_id, lock=False)
    except FileNotFoundError:
        return (
            flask.jsonify({"error": f"Conversation not found: {conversation_id}"}),
            404,
        )

    # Keep the complete read-modify-write atomic with respect to /step.
    # /step takes the same lock before reserving generation. Reload inside the
    # lock so deletion between the existence check and lock acquisition is safe.
    with SessionManager.conversation_lock(conversation_id):
        if (
            SessionManager.conversation_generating(conversation_id)
            or SessionManager.conversation_executing_tools(conversation_id)
            or SessionManager.command_is_active(conversation_id)
        ):
            return (
                flask.jsonify(
                    {"error": "Cannot delete while generation is in progress"}
                ),
                409,
            )

        try:
            manager = LogManager.load(conversation_id, lock=False)
        except FileNotFoundError:
            return (
                flask.jsonify({"error": f"Conversation not found: {conversation_id}"}),
                404,
            )

        msgs = list(manager.log.messages)
        if index < 0 or index >= len(msgs):
            return (
                flask.jsonify(
                    {"error": f"Message index {index} out of range (0-{len(msgs) - 1})"}
                ),
                404,
            )

        # Cannot delete system messages
        if msgs[index].role == "system":
            return flask.jsonify({"error": "Cannot delete system messages"}), 400

        new_msgs = msgs[:index] + msgs[index + 1 :]

        # Validate role sequence: consecutive same-role messages break LLM APIs.
        # Deleting a (non-system) message can only introduce a NEW adjacency at the
        # seam — between its nearest non-system neighbours on either side. Check only
        # that seam; scanning the whole conversation would reject valid deletions
        # whenever an unrelated pre-existing adjacency exists elsewhere in the log.
        prev_role = next(
            (m.role for m in reversed(msgs[:index]) if m.role != "system"), None
        )
        next_role = next(
            (m.role for m in msgs[index + 1 :] if m.role != "system"), None
        )
        if prev_role is not None and prev_role == next_role:
            return (
                flask.jsonify(
                    {
                        "error": f"Deleting this message would create consecutive {next_role!r} messages, which is not supported by LLM APIs"
                    }
                ),
                400,
            )

        if _has_queued_execution(conversation_id):
            return (
                flask.jsonify(
                    {"error": "Cannot delete while tools are waiting to run"}
                ),
                409,
            )

        manager.edit(Log(new_msgs))

        # The deleted history supersedes any approval tied to the old messages.
        # Drop it under the lock and publish the empty batch so every viewer
        # clears its approval card, just as /step and /rerun do.
        superseded = _discard_pending_approvals(
            conversation_id, clear_reply_timestamps=True
        )

        # Build response with updated conversation
        log_dict = manager.to_dict(branches=True)

        # Emit SSE event (reuse conversation_edited — client handles log replacement)
        SessionManager.add_event(
            conversation_id,
            {
                "type": "conversation_edited",
                "index": index,
                "truncated": False,
                "log": log_dict.get("log", []),
                "branches": log_dict.get("branches", {}),
            },
        )

        if superseded:
            _publish_tool_state(conversation_id)

        _invalidate_conversations_cache()
        return flask.jsonify(log_dict)


# The (conversation, `client_id`) of the last steering messages queued.
_accepted_steers: deque[tuple[str, str | None]] = deque(maxlen=1000)


@v2_api.route("/api/v2/conversations/<string:conversation_id>/steer", methods=["POST"])
@require_auth
@api_doc(
    summary="Steer a running turn (V2)",
    description=(
        "Queue a user message for the turn in progress. It joins the log at the "
        "next tool boundary, or is answered right after the current reply. "
        "Returns 409 when there is no turn to steer; send a normal message then."
    ),
    request_body=SteerRequest,
    responses={
        200: StatusResponse,
        400: ErrorResponse,
        404: ErrorResponse,
        409: ErrorResponse,
    },
    parameters=[CONVERSATION_ID_PARAM],
    tags=["conversations-v2"],
)
def api_conversation_steer(conversation_id: str):
    """Queue a steering message for the running turn."""
    if error := _validate_conversation_id(conversation_id):
        return error
    req_json = request.get_json(silent=True)
    if not isinstance(req_json, dict):
        return flask.jsonify({"error": "JSON body must be an object"}), 400
    content = req_json.get("content")
    if not isinstance(content, str) or not content.strip():
        return flask.jsonify({"error": "content must be a non-empty string"}), 400
    if is_message_command(content):
        return flask.jsonify({"error": "Commands cannot steer a running turn"}), 400
    client_id = req_json.get("client_id")
    # A blank id would not survive the queue-to-transcript conversion.
    if (
        not isinstance(client_id, str)
        or not 0 < len(client_id) <= 100
        or not client_id.strip()
    ):
        client_id = None

    logdir = get_logs_dir() / conversation_id
    with SessionManager.conversation_lock(conversation_id):
        if not logdir.exists():
            return (
                flask.jsonify({"error": f"Conversation not found: {conversation_id}"}),
                404,
            )
        sessions = SessionManager.get_sessions_for_conversation(conversation_id)
        # The WebUI steers main only. Conversation-wide busy state can belong
        # to a different branch, which will never drain main's steer queue.
        busy = any(
            (session.generating and session.generating_branch == "main")
            or any(tool.branch == "main" for tool in session.pending_tools.values())
            or any(
                session._executing_tool_branches.get(tool_id) == "main"
                and session._executing_tool_epochs.get(tool_id, session.step_seq)
                == session.step_seq
                for tool_id in session._executing_tools
            )
            for session in sessions
            # ACP sessions run their own loop, which never reads the queue.
            if not session.use_acp
        )
        # The client sends an id again when it never got the answer. The queue and
        # the log remember across a restart; the cache covers the time between.
        steer_key = (conversation_id, client_id)
        if not busy:
            # No turn will read a steer that still waits (the server restarted).
            # Take it back: on 409 the client sends it as a normal message.
            if client_id is not None and withdraw_queued_client_id(logdir, client_id):
                if steer_key in _accepted_steers:
                    _accepted_steers.remove(steer_key)
            elif client_id is not None and (
                steer_key in _accepted_steers
                or client_id_in_transcript(logdir, client_id)
            ):
                return flask.jsonify({"status": "ok"})
            return flask.jsonify({"error": "No turn that can be steered"}), 409
        if client_id is not None and (
            steer_key in _accepted_steers
            or client_id_is_queued(logdir, client_id)
            or client_id_in_transcript(logdir, client_id)
        ):
            return flask.jsonify({"status": "ok"})
        try:
            queue_prompt(logdir, content, steer=True, client_id=client_id)
        except PromptQueueError as error:
            return flask.jsonify({"error": str(error)}), 400
        if client_id is not None:
            _accepted_steers.append(steer_key)
    return flask.jsonify({"status": "ok"})


@v2_api.route("/api/v2/conversations/<string:conversation_id>/fork", methods=["POST"])
@require_auth
@api_doc_simple(
    responses={
        200: SessionResponse,
        400: ErrorResponse,
        404: ErrorResponse,
        409: ErrorResponse,
    },
    tags=["conversations-v2"],
)
def api_conversation_fork(conversation_id: str):
    """Create a forked copy of a conversation from a specific message index."""
    if error := _validate_conversation_id(conversation_id):
        return error

    after_message_raw = request.args.get("after_message")
    if after_message_raw is None:
        return flask.jsonify(
            {"error": "after_message query parameter is required"}
        ), 400
    try:
        after_message = int(after_message_raw)
    except ValueError:
        return flask.jsonify({"error": "after_message must be an integer"}), 400

    branch = request.args.get("branch", "main")
    if error := _validate_branch(branch):
        return error

    # Reject missing conversations or branches before allocating a persistent lock.
    try:
        manager = LogManager.load(conversation_id, branch=branch, lock=False)
    except FileNotFoundError:
        if branch == "main":
            return (
                flask.jsonify({"error": f"Conversation not found: {conversation_id}"}),
                404,
            )
        return (
            flask.jsonify({"error": f"Branch not found: {branch}"}),
            404,
        )

    # Keep the source snapshot stable through copying its log, attachments, and
    # config. /step takes the same lock before reserving generation. Reload inside
    # the lock so deletion between the existence check and lock acquisition is safe.
    with SessionManager.conversation_lock(conversation_id):
        if (
            SessionManager.conversation_generating(conversation_id)
            or SessionManager.conversation_executing_tools(conversation_id)
            or SessionManager.command_is_active(conversation_id)
        ):
            return (
                flask.jsonify({"error": "Cannot fork while generation is in progress"}),
                409,
            )

        try:
            manager = LogManager.load(conversation_id, branch=branch, lock=False)
        except FileNotFoundError:
            if branch == "main":
                return (
                    flask.jsonify(
                        {"error": f"Conversation not found: {conversation_id}"}
                    ),
                    404,
                )
            return (
                flask.jsonify({"error": f"Branch not found: {branch}"}),
                404,
            )

        source_messages = list(manager.log.messages)
        if after_message < 0 or after_message >= len(source_messages):
            return (
                flask.jsonify(
                    {
                        "error": f"Message index {after_message} out of range (0-{len(source_messages) - 1})"
                    }
                ),
                400,
            )

        # Validate before copying: a recovered config's defaults must not fork.
        source_config = ChatConfig.from_logdir(manager.logdir, create_workspace=False)
        if source_config._degraded or source_config._logdir is None:
            return flask.jsonify(
                {"error": "Cannot fork: repair config.toml before forking"}
            ), 409

        new_conversation_id = _generate_fork_conversation_id()
        new_logdir = get_logs_dir() / new_conversation_id
        try:  # A failure after creation must not leave a listed, config-less fork.
            msgs = source_messages[: after_message + 1]
            forked = _copy_messages_for_fork(msgs, manager.logdir, new_logdir)
            workspace = copy_workspace_for_fork(
                source_config.workspace, manager.logdir, new_logdir
            )
            forked = point_messages_at_workspace_copy(
                forked, source_config.workspace, workspace
            )
            LogManager.load(
                logdir=new_logdir, initial_msgs=forked, create=True, lock=False
            ).write()
            # A fork is a new conversation: it asks again until granted there.
            fork_name = f"Fork of {manager.name} @ msg {after_message + 1}"
            replace(
                source_config,
                _logdir=new_logdir,
                name=fork_name,
                approval_policy=None,
                workspace=workspace,
            ).save()
        except BaseException:
            shutil.rmtree(new_logdir, ignore_errors=True)
            # lstat, not exists(): from Python 3.14 exists() hides stat errors.
            try:
                new_logdir.lstat()
            except FileNotFoundError:
                pass
            except OSError:
                logger.warning(
                    "Could not verify cleanup of partial fork directory %s",
                    new_logdir,
                    exc_info=True,
                )
            else:
                logger.warning(
                    "Failed to clean up partial fork directory %s", new_logdir
                )
            # A cold-cache listing may have scanned the half-made fork; drop
            # it so that it cannot publish a phantom entry.
            _invalidate_conversations_cache()
            raise

        session = SessionManager.create_session(new_conversation_id)
        _invalidate_conversations_cache()
        return flask.jsonify(
            {
                "status": "ok",
                "conversation_id": new_conversation_id,
                "session_id": session.id,
            }
        )


def _leave_dir_before_delete(path: Path) -> None:
    """Move the process out of ``path`` before it is removed.

    In-process Python cells, CLI ``chat()``, and thread-mode subagents may
    still ``os.chdir`` the process. Deleting a conversation whose directory is
    the cwd used to leave the process with a vanished cwd, so every later
    ``Path.cwd()`` — e.g. the ``ChatConfig`` default workspace on
    ``PUT /api/v2/conversations`` — raised ``FileNotFoundError`` and returned
    500 until the server restarted.
    """
    try:
        cwd = Path.cwd().resolve()
    except FileNotFoundError:
        cwd = None
    target = path.resolve()
    if cwd is None or cwd == target or target in cwd.parents:
        os.chdir(get_logs_dir())


@v2_api.route("/api/v2/conversations/<string:conversation_id>", methods=["DELETE"])
@require_auth
@api_doc(
    summary="Delete conversation (V2)",
    description="Delete a conversation and all its data using the V2 API",
    responses={
        200: StatusResponse,
        400: ErrorResponse,
        404: ErrorResponse,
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
    tags=["conversations-v2"],
)
def api_conversation_delete(conversation_id: str):
    """Delete a conversation."""

    # Validate conversation_id to prevent path traversal
    if error := _validate_conversation_id(conversation_id):
        return error

    logdir = get_logs_dir() / conversation_id
    # Defense-in-depth: verify path is within logs directory
    # (cannot use assert as it can be disabled with python -O)
    if logdir.parent != get_logs_dir():
        logger.warning(f"Path traversal attempt blocked: {conversation_id}")
        return flask.jsonify({"error": "Invalid conversation_id"}), 400

    # Reject missing conversations before acquiring the lock.
    if not logdir.exists():
        return (
            flask.jsonify({"error": f"Conversation not found: {conversation_id}"}),
            404,
        )

    with SessionManager.conversation_lock(conversation_id):
        # Another serialized DELETE may have removed it while we waited.
        if not logdir.exists():
            return (
                flask.jsonify({"error": f"Conversation not found: {conversation_id}"}),
                404,
            )

        if (
            SessionManager.conversation_generating(conversation_id)
            or SessionManager.conversation_executing_tools(conversation_id)
            or SessionManager.command_is_active(conversation_id)
        ):
            return (
                flask.jsonify(
                    {"error": "Cannot delete while generation is in progress"}
                ),
                409,
            )

        from ..util.cost_tracker import CostTracker, session_id_for_logdir  # fmt: skip

        cost_session_id = session_id_for_logdir(logdir)
        _leave_dir_before_delete(logdir)
        try:
            conversations_module.remove_conversation_dir(logdir)
        except OSError as e:
            logger.error(f"Error deleting conversation {conversation_id}: {e}")
            return flask.jsonify({"error": f"Could not delete conversation: {e}"}), 500
        clear_approval_policy(conversation_id)
        clear_pending_approvals(conversation_id)
        discard_stranded_steers(logdir)

        # Evict before releasing the lock. If this runs after the lock
        # drops, a recreate of the same id can bind a new window that this
        # delayed end_session then deletes. Session removal looks sessions up
        # by id at call time, so it would also take the recreated session.
        # Lock order is conversation_lock then step_lock, as elsewhere.
        SessionManager.clear_pending_continuations(conversation_id)
        CostTracker.end_session(cost_session_id)
        SessionManager.remove_all_sessions_for_conversation(conversation_id)

    _invalidate_conversations_cache()
    return flask.jsonify({"status": "ok"})


@v2_api.route("/api/v2/models")
@require_auth
@api_doc_simple(
    responses={200: StatusResponse, 500: ErrorResponse},
    tags=["models"],
)
def api_models():
    """Get available models.

    Returns available models based on current configuration.
    If proxy is configured, only returns proxy-supported models.
    """

    from ..llm.models.effort import reasoning_effort_levels

    config = Config()

    # Check if proxy is configured
    proxy_url = config.get_env("LLM_PROXY_URL")
    proxy_key = config.get_env("LLM_PROXY_API_KEY")
    is_proxy = bool(proxy_url and proxy_key)

    # Get default model
    default_model = get_default_model()

    # Get available models
    models_data: list[dict] = []

    # If proxy is configured (like gptme.ai), show supported providers
    # The proxy now supports both OpenAI and Anthropic models
    providers_to_check: list[Provider]
    if is_proxy:
        providers_to_check = cast(list[Provider], ["openai", "anthropic", "openrouter"])
    else:
        # Then [[providers]] from the config and installed provider plugins
        added = [custom.name for custom in config.user.providers]
        added += [plugin.name for plugin in discover_provider_plugins()]
        providers_to_check = [
            *cast(list[Provider], PROVIDERS),
            *(
                CustomProvider(name)
                for name in dict.fromkeys(added)
                if name not in PROVIDERS
            ),
        ]
    # In parallel, so that one server that is down doesn't hold up the others.
    for provider, provider_models in zip(
        providers_to_check,
        _fetch_models_parallel(providers_to_check, dynamic_fetch=True),
        strict=True,
    ):
        models = _apply_model_filters(provider_models, include_deprecated=False)
        if provider == "openrouter":
            # Curate discovery without dropping explicit saved MiniMax choices.
            saved_ids = set(config.user.models.favorites)
            if default_model:
                saved_ids.add(default_model.full)
            listed_ids = {model.full for model in models}
            models.extend(
                model
                for model in provider_models
                if model.model.startswith("minimax/")
                and model.full in saved_ids
                and model.full not in listed_ids
            )
        models_data.extend(
            {
                "id": model.full,
                # A custom provider's model has its name in the model field.
                "provider": model.provider_key,
                "model": model.full.removeprefix(f"{model.provider_key}/"),
                "context": model.context,
                "max_output": model.max_output,
                "context_budget": model.context_budget,
                "supports_streaming": model.supports_streaming,
                "supports_vision": model.supports_vision,
                "supports_reasoning": model.supports_reasoning,
                "reasoning_effort_levels": reasoning_effort_levels(model),
                "price_input": model.price_input,
                "price_output": model.price_output,
                "deprecated": model.deprecated,
            }
            for model in models
        )

    # Build recommended models list from core definitions
    recommended: list[str] = []
    for provider in providers_to_check:
        try:
            rec = get_recommended_model(provider)
            full_id = f"{provider}/{rec}"
            if any(m["id"] == full_id for m in models_data):
                recommended.append(full_id)
        except ValueError:
            pass

    # User-curated favorites (only those still available in the model list)
    available_ids = {m["id"] for m in models_data}
    favorites = [m for m in config.user.models.favorites if m in available_ids]

    return flask.jsonify(
        {
            "models": models_data,
            "default": default_model.full if default_model else None,
            "recommended": recommended,
            "favorites": favorites,
        }
    )


# Cache for provider health results
_provider_health_cache: dict[str, object] = {}
_provider_health_cache_time: float = 0.0
_provider_health_condition = threading.Condition()
_provider_health_refreshing = False
_PROVIDER_HEALTH_TTL = 60.0  # seconds
_PROVIDER_HEALTH_TIMEOUT = 5.0  # seconds per provider


def _probe_provider(provider_name: str) -> dict:
    """Probe a single provider and return {status, latency_ms, error}."""
    start = time.monotonic()

    def elapsed_ms() -> int:
        return round((time.monotonic() - start) * 1000)

    try:
        provider = cast(Provider, provider_name)

        if provider_name in ("openrouter", "local", "gptme") or is_custom_provider(
            provider
        ):
            # These support dynamic model listing via an HTTP call
            from ..llm import get_available_models  # fmt: skip

            models = get_available_models(provider)
            if not models:
                raise RuntimeError(f"No models returned from {provider_name}")
            # OpenRouter lists its models without a key. A proxy has its own key.
            if provider_name == "openrouter" and not get_config().get_env(
                "LLM_PROXY_URL"
            ):
                from ..llm.llm_openai import _get_provider_api_key  # fmt: skip

                key = _get_provider_api_key(
                    get_config(), provider, PROVIDER_API_KEYS[provider_name]
                )
                time_left = _PROVIDER_HEALTH_TIMEOUT - (time.monotonic() - start)
                key_status, message = validate_api_key_status(
                    key, provider_name, timeout=max(1, int(time_left))
                )
                if key_status is ApiKeyValidationStatus.INVALID:
                    raise RuntimeError(message)
                if key_status is not ApiKeyValidationStatus.VALID:  # not checked
                    return {
                        "status": "configured",
                        "latency_ms": elapsed_ms(),
                        "error": message,
                    }

        elif provider_name == "anthropic":
            from ..llm.llm_anthropic import (
                get_client as get_anthropic_client,  # fmt: skip
            )
            from ..llm.llm_anthropic import init as init_anthropic  # fmt: skip

            anthropic_client = get_anthropic_client()
            if anthropic_client is None:
                init_anthropic(get_config())
                anthropic_client = get_anthropic_client()
            if anthropic_client is None:
                return {
                    "status": "error",
                    "latency_ms": elapsed_ms(),
                    "error": "Client not initialized",
                }
            # Lightweight list call to verify connectivity and auth
            anthropic_health_client = anthropic_client.with_options(
                timeout=_PROVIDER_HEALTH_TIMEOUT
            )
            next(iter(anthropic_health_client.models.list(limit=1)), None)

        elif provider_name in (
            "openai",
            "azure",
            "gemini",
            "xai",
            "groq",
            "deepseek",
            "moonshot",
            "opencode-go",
            "requesty",
        ):
            from ..llm.llm_openai import get_client as get_openai_client  # fmt: skip
            from ..llm.llm_openai import has_client  # fmt: skip
            from ..llm.llm_openai import init as init_openai  # fmt: skip

            if not has_client(provider):
                init_openai(provider, get_config())
            openai_client = get_openai_client(provider)
            openai_health_client = openai_client.with_options(
                timeout=_PROVIDER_HEALTH_TIMEOUT
            )
            next(iter(openai_health_client.models.list()), None)

        elif provider_name == "openai-subscription":
            from ..llm.llm_openai_subscription import (
                get_auth as get_subscription_auth,
            )

            get_subscription_auth(timeout=_PROVIDER_HEALTH_TIMEOUT)

        elif provider_name == "grok-subscription":
            from ..llm.llm_grok_subscription import get_auth as get_grok_auth

            get_grok_auth(timeout=_PROVIDER_HEALTH_TIMEOUT)

        else:
            # Plugin or unknown provider — key is configured but no live check.
            # NVIDIA too: it lists its models without looking at the key.
            return {"status": "configured", "latency_ms": elapsed_ms(), "error": None}

        return {"status": "ok", "latency_ms": elapsed_ms(), "error": None}

    except Exception as e:
        restore_provider_reason(e)  # xAI's would be a bare "Error code: 400"
        return {"status": "error", "latency_ms": elapsed_ms(), "error": str(e)}


def _timeout_health_result() -> dict[str, object]:
    return {
        "status": "error",
        "latency_ms": round(_PROVIDER_HEALTH_TIMEOUT * 1000),
        "error": "Timeout",
    }


def _collect_provider_health(provider_names: list[str]) -> dict[str, dict]:
    if not provider_names:
        return {}

    executor = ThreadPoolExecutor(max_workers=len(provider_names))
    future_to_name = {
        executor.submit(_probe_provider, name): name for name in provider_names
    }

    try:
        done, not_done = futures_wait(future_to_name, timeout=_PROVIDER_HEALTH_TIMEOUT)
        results: dict[str, dict] = {}

        for future in done:
            name = future_to_name[future]
            try:
                results[name] = future.result()
            except Exception as e:
                results[name] = {
                    "status": "error",
                    "latency_ms": None,
                    "error": str(e),
                }

        for future in not_done:
            name = future_to_name[future]
            future.cancel()
            results[name] = _timeout_health_result()

        return results
    finally:
        # Avoid blocking the request thread on providers that ignore client-side timeouts.
        executor.shutdown(wait=False, cancel_futures=True)


@v2_api.route("/api/v2/providers/health")
@require_auth
@api_doc_simple(tags=["models"])
def api_providers_health():
    """Check health of all configured providers.

    Probes each configured provider with a lightweight API call (model listing)
    and returns status, latency, and any error message. Results are cached for
    60 seconds. Pass ``?force=1`` to bypass the cache.
    """
    force = request.args.get("force", "").lower() in ("1", "true", "yes")
    return flask.jsonify(_get_provider_health_response(force))


def _get_provider_health_response(force: bool) -> dict[str, object]:
    global _provider_health_cache, _provider_health_cache_time
    global _provider_health_refreshing

    with _provider_health_condition:
        while True:
            now = time.monotonic()
            cache_fresh = (now - _provider_health_cache_time) < _PROVIDER_HEALTH_TTL
            if not force and cache_fresh:
                return _provider_health_cache
            if not _provider_health_refreshing:
                _provider_health_refreshing = True
                break
            _provider_health_condition.wait()
            force = False

    try:
        if force:
            from ..llm.llm_openai import forget_catalog_failure  # fmt: skip

            forget_catalog_failure()  # the user asked to try again now
        available = list_available_providers()
        provider_names = [str(p) for p, _ in available]
        response: dict[str, object] = {
            "providers": _collect_provider_health(provider_names)
        }
    finally:
        with _provider_health_condition:
            if "response" in locals():
                _provider_health_cache = response
                _provider_health_cache_time = time.monotonic()
            _provider_health_refreshing = False
            _provider_health_condition.notify_all()

    return response


@v2_api.route("/api/v2/commands")
@require_auth
@api_doc_simple(
    responses={200: StatusResponse},
    tags=["commands"],
)
def api_commands():
    """Get available slash commands.

    Returns the list of registered commands that can be used via /command syntax.
    """
    from ..commands import get_user_commands

    commands = [
        command
        for command in get_user_commands()
        if command.lstrip("/") not in _SERVER_BLOCKED_COMMANDS
    ]
    return flask.jsonify({"commands": commands})


@v2_api.route(
    "/api/v2/conversations/<string:conversation_id>/metadata", methods=["GET"]
)
@require_auth
@api_doc(
    summary="Get conversation metadata",
    description="Starred state, description, tags and pin order of a conversation.",
    responses={
        200: ConversationMetadataResponse,
        400: ErrorResponse,
        404: ErrorResponse,
    },
    tags=["conversations"],
)
def api_conversation_metadata_get(conversation_id: str):
    """Get the user-edited metadata of a conversation."""
    if error := _validate_conversation_id(conversation_id):
        return error
    logdir = get_logs_dir() / conversation_id
    if not (logdir / "conversation.jsonl").is_file():
        return _conversation_not_found(conversation_id)
    return flask.jsonify(read_metadata(logdir).to_dict())


@v2_api.route(
    "/api/v2/conversations/<string:conversation_id>/metadata", methods=["PATCH"]
)
@require_auth
@api_doc(
    summary="Update conversation metadata",
    description=(
        "Partially update starred/description/tags/pinned_order. Stored in a "
        "metadata.toml sidecar, separate from the chat config. null clears a field."
    ),
    request_body=ConversationMetadataPatchRequest,
    responses={
        200: ConversationMetadataResponse,
        400: ErrorResponse,
        404: ErrorResponse,
        409: ErrorResponse,
    },
    tags=["conversations"],
)
def api_conversation_metadata_patch(conversation_id: str):
    """Update the user-edited metadata of a conversation."""
    if error := _validate_conversation_id(conversation_id):
        return error
    req_json = request.get_json(silent=True)
    if not isinstance(req_json, dict):
        return flask.jsonify({"error": "JSON body must be an object"}), 400
    if error_msg := validate_metadata_patch(req_json):
        return flask.jsonify({"error": error_msg}), 400
    logdir = get_logs_dir() / conversation_id
    # Reject missing conversations before allocating a persistent lock entry.
    if not (logdir / "conversation.jsonl").is_file():
        return _conversation_not_found(conversation_id)
    # Check under the lock: a DELETE that wins the lock removes the folder.
    with SessionManager.conversation_lock(conversation_id):
        if not (logdir / "conversation.jsonl").is_file():
            return _conversation_not_found(conversation_id)
        try:
            meta = update_metadata(logdir, req_json)
        except MetadataUnreadableError:
            # The sidecar exists but cannot be read: refuse to overwrite it and
            # tell the client why, instead of escaping as an opaque 500.
            logger.exception("Conversation metadata is unreadable: %s", conversation_id)
            return (
                flask.jsonify(
                    {
                        "error": (
                            "Conversation metadata is unreadable; "
                            "fix or remove metadata.toml before editing"
                        )
                    }
                ),
                409,
            )
    _invalidate_conversations_cache()
    return flask.jsonify(meta.to_dict())


def _conversation_not_found(conversation_id: str):
    return (
        flask.jsonify({"error": f"Conversation not found: {conversation_id}"}),
        404,
    )


@v2_api.route("/api/v2/conversations/<string:conversation_id>/config", methods=["GET"])
@require_auth
@api_doc(
    summary="Get conversation config",
    description=(
        "Return the stored chat config for a conversation. Secret-looking MCP "
        "env/header values are redacted as `***`; sending `***` back in a PATCH "
        "keeps the stored value. `inherited_mcp` is the read-only user/project "
        "state in effect when the conversation has no `mcp` of its own."
    ),
    responses={200: ConversationConfigResponse, 404: ErrorResponse},
    tags=["conversations"],
)
def api_conversation_config(conversation_id: str):
    """Get the chat config for a conversation."""
    # Validate conversation_id to prevent path traversal
    if error := _validate_conversation_id(conversation_id):
        return error

    logdir = get_logs_dir() / conversation_id
    chat_config_path = logdir / "config.toml"
    if chat_config_path.exists():
        chat_config = ChatConfig.from_logdir(logdir)
        return flask.jsonify(
            _conversation_config_response(chat_config, conversation_id)
        )
    return (
        flask.jsonify({"error": f"Chat config not found: {conversation_id}"}),
        404,
    )


# Chat fields a config PATCH applies whenever the key is present, including an
# explicit null or the default value.
_PATCH_RESETTABLE_CHAT_FIELDS = frozenset(
    {
        "temperature",
        "top_p",
        "max_tokens",
        "tool_format",
        "stream",
        "interactive",
        "watch_autowake",
        "prompt",
    }
)


@v2_api.route(
    "/api/v2/conversations/<string:conversation_id>/config", methods=["PATCH"]
)
@require_auth
@api_doc(
    summary="Update conversation config",
    description=(
        "Partially update a conversation's chat config (model, tools, workspace, ...). "
        "Omit `mcp` to keep following the user/project MCP config; send "
        "`mcp.enabled=false` to disable MCP for this conversation. "
        "Rejected with 409 while a generation is in progress."
    ),
    request_body=ConversationConfigPatchRequest,
    responses={
        200: ConversationConfigUpdateResponse,
        400: ErrorResponse,
        404: ErrorResponse,
        409: ErrorResponse,
    },
    tags=["conversations"],
)
def api_conversation_config_patch(conversation_id: str):
    """Update the chat config for a conversation."""
    # Validate conversation_id to prevent path traversal
    if error := _validate_conversation_id(conversation_id):
        return error

    req_json = request.get_json(silent=True)
    if req_json is None:
        return flask.jsonify({"error": "No JSON data provided"}), 400
    if not isinstance(req_json, dict):
        return flask.jsonify({"error": "JSON body must be an object"}), 400

    # Extract and type-check fields early (no side effects).
    # init_tools validation is deferred to after the 404/409 guards because it
    # mutates process-wide state (loaded_tools, _tools_init_lock).
    tool_allowlist: list[str] | None = None
    patch_model: str | None = None
    chat_patch = req_json.get("chat")
    if isinstance(chat_patch, dict):
        # Approval policy has its own endpoint, usable during generation. A
        # settings form echoing a stale value must not re-grant or revoke it.
        chat_patch.pop("approval_policy", None)
        if "tools" in chat_patch:
            raw_allowlist = _get_optional_string_list_field(chat_patch, "tools")
            if isinstance(raw_allowlist, tuple):
                return raw_allowlist  # 400: bad type, no side effects
            tool_allowlist = raw_allowlist  # narrowed to list[str] | None
        if "model" in chat_patch and not isinstance(
            chat_patch["model"], str | type(None)
        ):
            return flask.jsonify(
                {"error": "model must be a string (e.g. 'gpt-4', 'claude-sonnet-5-5')"}
            ), 400
        if isinstance(chat_patch.get("model"), str):
            # Save the same trimmed value that is validated under the lock.
            chat_patch["model"] = patch_model = chat_patch["model"].strip()
        # The workspace guard must run before any side effects: containment
        # alone passes for an over-long component nested inside the logdir,
        # and persisting one breaks prompt building on every later request.
        if chat_patch.get("workspace") is not None and not isinstance(
            chat_patch["workspace"], str
        ):
            return flask.jsonify({"error": "chat.workspace must be a string path"}), 400
        if (
            workspace_error := _validate_chat_workspace(chat_patch.get("workspace"))
        ) is not None:
            return flask.jsonify({"error": workspace_error}), 400

    title_patch = req_json.pop("title", None)
    if title_patch is not None and not (
        isinstance(title_patch, dict)
        and isinstance(title_patch.get("pinned"), bool | None)
        and isinstance(title_patch.get("revision"), str | None)
    ):
        return flask.jsonify(
            {"error": "title must be an object with a boolean pinned and a revision"}
        ), 400

    # A reused request thread still holds the read-only state of the conversation
    # it served last. Reset before resolving patterns: get_toolchain drops
    # writers while that flag is set, so ``sh*`` would 403 on an ordinary chat.
    set_read_only_session(False)

    normalized_tools, forbidden = _resolve_requested_tools(tool_allowlist)
    if forbidden:
        return (
            flask.jsonify(
                {
                    "error": "Tools not permitted by the server --tools allowlist: "
                    + ", ".join(forbidden)
                }
            ),
            403,
        )
    if isinstance(chat_patch, dict) and "tools" in chat_patch:
        # Save the resolved concrete names, not the client's patterns, so the
        # stored selection cannot widen when a new matching tool appears later.
        tool_allowlist = normalized_tools
        chat_patch["tools"] = normalized_tools

    logdir = get_logs_dir() / conversation_id

    # Guard: check conversation exists before any side-effecting operations.
    # ChatConfig.save() creates the logdir on disk and set_config/init_tools mutate
    # process-wide state, so the 404 check must come first.
    if not logdir.exists():
        return (
            flask.jsonify({"error": f"Conversation not found: {conversation_id}"}),
            404,
        )

    # Keep all config, process-global tool state, and log mutations atomic
    # with respect to /step, which takes the same lock before generation.
    with SessionManager.conversation_lock(conversation_id):
        # Load under the lock. Loading before acquisition can leave a stale
        # snapshot that overwrites messages generated while PATCH waited.
        try:
            # This route will write. Reject unreadable transcripts before saving
            # config or changing process-global model/tool state.
            manager = LogManager.load(conversation_id, lock=False, initial_msgs=[])
        except FileNotFoundError:
            return (
                flask.jsonify({"error": f"Conversation not found: {conversation_id}"}),
                404,
            )
        except UnreadableConversationError as exc:
            return flask.jsonify({"error": str(exc)}), 409

        if (
            SessionManager.conversation_generating(conversation_id)
            or SessionManager.conversation_executing_tools(conversation_id)
            or SessionManager.command_is_active(conversation_id)
        ):
            return (
                flask.jsonify(
                    {"error": "Cannot update config while generation is in progress"}
                ),
                409,
            )

        # Recovery is read-only: even an explicit replacement of one bad field
        # cannot safely persist defaults for other dropped or unreadable values.
        existing_config = ChatConfig.from_logdir(logdir, create_workspace=False)
        if existing_config._degraded or existing_config._logdir is None:
            return flask.jsonify(
                {
                    "error": "Cannot save degraded chat config; repair config.toml "
                    "before changing settings"
                }
            ), 400

        # Read the saved model and effort under the lock that writes them, so
        # a save that landed while this request waited is what we compare to.
        saved_model, saved_effort, saved_effective = _saved_model_and_effort(
            conversation_id
        )
        # Clients echo the whole config back with any settings change, so a name
        # sent with an outdated title revision is not a rename: keep the newer one.
        pin_patch: bool | None = None
        if title_patch is not None:
            pin_patch = title_patch.get("pinned")
            revision = title_patch.get("revision")
            if revision not in (None, existing_config.title.revision):
                pin_patch = None
                if isinstance(chat_patch, dict):
                    chat_patch.pop("name", None)

        # Saving an unroutable model makes every later step fail; reject it
        # here like /step does (gptme/gptme#5187). Only a change is checked: a
        # settings save that echoes the stored model must not 400 because that
        # model is no longer known.
        if patch_model is not None and patch_model != saved_model:
            try:
                _validate_conversation_model(patch_model)
            except ValueError as exc:
                return flask.jsonify({"error": str(exc)}), 400

        # Validate tool allowlist now that 404/409 guards have passed.
        # init_tools mutates process-wide state; must run AFTER guards, not before.
        if tool_allowlist is not None:
            try:
                # A settings form echoes the saved list back.
                init_tools(
                    SessionManager.clamp_to_server_tools(tool_allowlist),
                    saved_tools=existing_config._saved_tools,
                )
            except ValueError as exc:
                return flask.jsonify({"error": str(exc)}), 400
            except Exception as exc:
                return flask.jsonify({"error": f"Failed to load tool: {exc}"}), 400

        # Determine if workspace was explicitly provided in the request body.
        # This check must happen BEFORE ChatConfig.from_dict, which mutates the
        # chat_patch dict by inferring workspace from the existing logdir/workspace
        # path when workspace is absent (adding it as a side effect via the
        # `elif _logdir and (_logdir / "workspace").exists()` branch).
        changed_fields = sorted(chat_patch) if isinstance(chat_patch, dict) else []
        workspace_in_patch = "workspace" in changed_fields
        agent_in_patch = isinstance(chat_patch, dict) and "agent" in chat_patch
        # load_or_create treats None or a default value as "not supplied", so a
        # settings form clearing a field (null = model default) or re-enabling
        # streaming would be dropped with a 200 (gptme/gptme#6173). Fields
        # whose null has its own meaning (tools, reasoning_effort) stay out.
        reset_fields = (
            _PATCH_RESETTABLE_CHAT_FIELDS & chat_patch.keys()
            if isinstance(chat_patch, dict)
            else set()
        )
        env_in_patch = "env" in req_json

        try:
            _restore_conversation_mcp_secrets(
                req_json,
                lambda: ChatConfig.from_logdir(logdir, create_workspace=False).mcp,
            )
        except ValueError as exc:
            return flask.jsonify({"error": str(exc)}), 400

        # Read-only in responses; a client may echo them back with the config.
        req_json.pop("inherited_mcp", None)
        req_json.pop("workspace_path", None)

        # Create and set config
        req_json["_logdir"] = logdir  # Pass logdir for "@log" workspace resolution
        try:
            request_config = ChatConfig.from_dict(req_json)
        except ValueError as exc:
            return flask.jsonify({"error": str(exc)}), 400

        if not workspace_in_patch:
            # from_dict infers a missing workspace from logdir/workspace, and
            # falls back to the logdir when that link is absent (e.g. Windows
            # without symlinks). load_or_create would apply that guess over the
            # saved workspace.
            request_config.workspace = existing_config.workspace

        stored_mcp = existing_config.mcp
        if _mcp_patch_is_inherit_default(request_config.mcp) and stored_mcp is None:
            request_config.mcp = None

        if request_config.mcp is not None:
            mcp_override_error = _mcp_secret_override_error(
                request_config.mcp,
                stored_mcp,
                _global_mcp_servers(request_config.workspace),
            )
            if mcp_override_error:
                return flask.jsonify({"error": mcp_override_error}), 400

        # Enforce workspace containment: a PATCH must not *redirect* the agent of
        # an existing conversation outside the conversation's logdir.
        # Only enforce when workspace was explicitly provided — when absent, from_dict
        # infers it from the existing logdir/workspace symlink (which may legitimately
        # point outside logdir for CLI-created conversations).
        # A round-trip of the already-persisted workspace is also allowed: the webui
        # settings dialog echoes the full config (including workspace) on every
        # save, and conversations legitimately have external workspaces (created
        # via the CLI, or via PUT with an explicit workspace).
        if workspace_in_patch:
            existing_workspace = existing_config.workspace
            if request_config.workspace != existing_workspace:
                if not request_config.workspace.is_relative_to(logdir.resolve()):
                    return flask.jsonify(
                        {"error": "workspace escapes conversation logdir"}
                    ), 400

        try:
            chat_config = ChatConfig.load_or_create(logdir, request_config)
            if reset_fields:
                # Null means the default. Resolve it here: the saved file does so
                # on reload, but the prompt and response below use this object.
                resets: dict[str, Any] = {}
                for f in fields(ChatConfig):
                    if f.name in reset_fields:
                        value = getattr(request_config, f.name)
                        resets[f.name] = f.default if value is None else value
                chat_config = replace(chat_config, **resets)
            if env_in_patch:
                chat_config = replace(chat_config, env=request_config.env)
            old_title = existing_config.title
            # The web UI sends the title it read along with a rename, so an
            # unchanged pin is not a choice.
            if pin_patch == old_title.pinned:
                pin_patch = None
            name = (
                chat_patch.get("name", chat_config.name)
                if isinstance(chat_patch, dict)
                else chat_config.name
            ) or None
            if name != old_title.name:
                chat_config.set_title(
                    name,
                    origin="manual",
                    pinned=bool(name) if pin_patch is None else pin_patch,
                )
            elif pin_patch is not None:
                chat_config.set_title(
                    chat_config.name, origin=old_title.origin, pinned=pin_patch
                )
            effective_model = _effective_model_for_effort_validation(chat_config)
            # Keep a saved model/effort pair as is when neither changes: its
            # model may no longer be known, and that must not block other edits.
            # The resolved model counts too: a workspace change can swap the
            # inherited MODEL without touching the saved fields.
            # The saved model is compared stripped: older PATCHes stored it
            # untrimmed, and an omitted model keeps that padded value here.
            current_model = (
                chat_config.model.strip()
                if isinstance(chat_config.model, str)
                else chat_config.model
            )
            pair_changed = (
                current_model,
                chat_config.reasoning_effort,
                effective_model,
            ) != (saved_model, saved_effort, saved_effective)
            if effective_model and pair_changed:
                from ..llm.models.effort import validate_reasoning_effort

                validate_reasoning_effort(
                    get_model(effective_model), chat_config.reasoning_effort
                )
        except ValueError as exc:
            return flask.jsonify({"error": str(exc)}), 400
        try:
            config = Config.from_workspace(workspace=chat_config.workspace)
        except ValueError as exc:
            return flask.jsonify({"error": str(exc)}), 400
        config.chat = chat_config
        set_config(config)

        # Initialize tools in this thread before saving: a saved tool that
        # cannot load (the patch left `tools` alone) refuses the request
        # without changing it. Sending valid `tools` repairs the conversation.
        clear_tools()
        try:
            if SessionManager.restricts_tools():
                init_tools(
                    SessionManager.clamp_to_server_tools(chat_config.tools),
                    saved_tools=chat_config._saved_tools,
                )
            else:
                init_tools(chat_config.tools)
        except ValueError as exc:
            return flask.jsonify({"error": str(exc)}), 400
        except Exception as exc:
            return flask.jsonify({"error": f"Failed to load tool: {exc}"}), 400

        tools = get_tools()

        prompt_changed = chat_config.prompt != existing_config.prompt
        if (
            manager.log.messages
            and manager.log.messages[0].role == "system"
            and (
                not changed_fields  # an empty patch asks for a fresh prompt
                or _startup_prompt_affected(existing_config, chat_config)
            )
        ) or prompt_changed:
            # A changed selection also initializes empty/user-only logs; an
            # unchanged value in a settings echo leaves their transcript alone.
            # Remove leading system messages and replace with new ones
            # Use immutable Log interface instead of mutating the frozen dataclass's list
            first_non_system = 0
            for m in manager.log.messages:
                if m.role != "system":
                    break
                first_non_system += 1
            existing_system_msgs = manager.log.messages[:first_non_system]
            # PATCH replaces the startup prompt in place. Drop appended runtime
            # prompt generations too, or provider context and instruction dedup
            # would still select their later markers over this replacement.
            remaining_msgs = [
                m
                for m in manager.log.messages[first_non_system:]
                if not (
                    m.role == "system"
                    and m.metadata
                    and "prompt_generation" in m.metadata
                )
            ]
            had_webui_html_hint = any(
                m.content.startswith(_WEBUI_HTML_HINT_START)
                for m in existing_system_msgs
            )

            selected_checkout_paths = tuple(
                new
                for supplied, requested, old, new in (
                    (
                        workspace_in_patch,
                        request_config.workspace,
                        existing_config.workspace,
                        chat_config.workspace,
                    ),
                    (
                        agent_in_patch,
                        request_config.agent,
                        existing_config.agent,
                        chat_config.agent,
                    ),
                )
                if supplied and new is not None and new == requested and new != old
            )
            # The thread may still carry another conversation's dedup set, and
            # get_prompt reuses a bound one. Start from None so it allocates
            # this conversation's own.
            _loaded_agent_files_var.set(None)
            # --system, --no-workspace and --context-include are not in the chat
            # config; without them the rebuild falls back to the default prompt.
            prompt_args = saved_prompt_args(
                manager.log.messages, chat_system_prompt=existing_config.system_prompt
            )
            if prompt_changed:
                # Only a changed selection supersedes a saved CLI --system.
                # Null resets a non-null choice; an already-null echo keeps it.
                prompt_args = replace(prompt_args, system_prompt=None)
            prompt = prompt_args.system_prompt
            if prompt is None:
                prompt = (
                    chat_config.prompt
                    if chat_config.prompt is not None
                    else (config.project.system if config.project else None) or "full"
                )
            new_system_msgs = list(
                get_prompt(
                    prompt=prompt,
                    tools=tools,
                    context_mode=prompt_args.context_mode,
                    context_include=prompt_args.context_include,
                    profile=(
                        get_profile(chat_config.agent_profile)
                        if chat_config.agent_profile
                        else None
                    ),
                    tool_format=_resolve_prompt_tool_format(chat_config),
                    interactive=chat_config.interactive,
                    model=_effective_model(chat_config),
                    workspace=chat_config.workspace,
                    agent_path=chat_config.agent,
                    previous_messages=manager.log.messages,
                    selected_checkout_paths=selected_checkout_paths,
                )
            )
            if had_webui_html_hint or any(
                (m.metadata or {}).get("webui_html_hint") is True
                for m in existing_system_msgs
            ):
                _append_webui_html_hint(
                    new_system_msgs, prompt=prompt, preserve=had_webui_html_hint
                )
                # Retain provenance even if the server currently disables hints.
                # A prompt PATCH alone must not opt terminal conversations in.
                if new_system_msgs:
                    new_system_msgs[0] = replace(
                        new_system_msgs[0],
                        metadata={
                            **(new_system_msgs[0].metadata or {}),
                            "webui_html_hint": True,
                        },
                    )
            _append_conversation_system_prompt(
                new_system_msgs, _resolve_conversation_system_prompt(chat_config)
            )
            if (
                prompt_args.context_mode == "selective"
                and prompt_args.context_include == []
            ):
                new_system_msgs = mark_no_workspace(new_system_msgs)
            new_system_msgs = stamp_prompt_args(new_system_msgs, prompt_args)
            manager.log = Log(
                manager.snapshot_message_files(new_system_msgs) + remaining_msgs
            )
        # If the rebuild or the log write fails, a retry must still see the change.
        try:
            chat_config.save()
        except ValueError as exc:
            return flask.jsonify({"error": str(exc)}), 400
        try:
            manager.write()
        except Exception:
            existing_config.save()
            raise

        _invalidate_conversations_cache()
        config_response = _conversation_config_response(chat_config, conversation_id)
        response_payload = {
            "status": "ok",
            "message": "Chat config updated",
            "config": config_response,
            "tools": [t.name for t in tools],
        }
        # Other tabs and devices with this conversation open keep the old name
        # and settings until they hear about the change.
        changed_event: ConfigChangedEvent = {
            "type": "config_changed",
            "config": config_response,
            "changed_fields": changed_fields,
        }
        SessionManager.add_event(conversation_id, changed_event)

    # Re-enabling watch_autowake or setting a model on an idle conversation
    # should deliver events that were deferred under the previous config.
    if chat_config.watch_autowake is not False:
        try:
            SessionManager.retry_deferred_watch_wakes(conversation_id)
        except Exception:
            logger.warning(
                "Could not retry deferred watch wakes after config update for %s",
                conversation_id,
                exc_info=True,
            )

    return flask.jsonify(response_payload)


@v2_api.route(
    "/api/v2/conversations/<string:conversation_id>/agent/avatar", methods=["GET"]
)
@require_auth
@api_doc(
    summary="Get agent avatar",
    description="Serve the agent's avatar image for a conversation",
    responses={200: None, 404: ErrorResponse},
    parameters=[
        {
            "name": "conversation_id",
            "in": "path",
            "required": True,
            "schema": {"type": "string"},
            "description": "Conversation ID",
        }
    ],
    tags=["conversations-v2"],
)
def api_conversation_agent_avatar(conversation_id: str):
    """Serve the agent's avatar image."""
    # Validate conversation_id to prevent path traversal
    if error := _validate_conversation_id(conversation_id):
        return error

    logdir = get_logs_dir() / conversation_id
    if not logdir.exists():
        return (
            flask.jsonify({"error": f"Conversation not found: {conversation_id}"}),
            404,
        )

    try:
        LogManager.load(logdir, lock=False)
    except FileNotFoundError:
        return (
            flask.jsonify({"error": f"Conversation not found: {conversation_id}"}),
            404,
        )

    chat_config = ChatConfig.load_or_create(logdir)

    agent_config = chat_config.agent_config
    if not agent_config or not agent_config.avatar:
        return flask.jsonify({"error": "No avatar configured"}), 404

    avatar_path = agent_config.avatar

    # If it's a URL, redirect to it
    if avatar_path.startswith(("http://", "https://")):
        return flask.redirect(avatar_path)

    # Otherwise, serve the file from agent workspace
    if not chat_config.agent:
        return flask.jsonify({"error": "No agent path configured"}), 404

    full_path = chat_config.agent / avatar_path

    # Validate the path is within agent workspace (security) - do this BEFORE existence check
    try:
        resolved = full_path.resolve()
        resolved.relative_to(chat_config.agent.resolve())
    except ValueError:
        return flask.jsonify({"error": "Invalid avatar path"}), 400

    if full_path.suffix.lower() not in _ALLOWED_AVATAR_EXTS:
        return flask.jsonify({"error": "Avatar must be an image file"}), 400

    if not full_path.exists():
        return flask.jsonify({"error": "Avatar file not found"}), 404

    # Open once without following symlinks, then validate that handle: the
    # agent can swap the file after the containment check, and Pillow opening
    # the path by name would follow the new symlink (and block on a FIFO).
    try:
        fobj = _open_beneath(chat_config.agent, resolved)
        if fobj is None:  # platform without dir_fd/O_NOFOLLOW
            fobj = open(full_path, "rb")
    except FileNotFoundError:  # swapped or removed since the checks above
        return flask.jsonify({"error": "Avatar file not found"}), 404
    except OSError:  # e.g. EACCES on the avatar or its parent directory
        logger.warning("Could not open avatar %s", full_path, exc_info=True)
        return flask.jsonify({"error": "Avatar must be a valid image file"}), 400
    if not _is_valid_image_content(full_path, fobj):
        fobj.close()
        return flask.jsonify({"error": "Avatar must be a valid image file"}), 400
    fobj.seek(0)

    # Serve the handle that was validated, not a fresh open by name: a rename
    # between validation and the reopen could swap in a non-image file. Name
    # the response from the requested path so the MIME type matches the
    # extension that passed the allow-list, not the symlink target's name.
    return _send_raw(resolved, fobj=fobj, download_name=full_path.name)


def _serve_agent_avatar(agent_path_str: str):
    """Shared helper to serve an agent's avatar by its workspace path."""
    from pathlib import Path

    agent_path = Path(agent_path_str)
    try:
        project_config = get_project_config(agent_path, quiet=True)
    except InvalidConfigError as exc:
        logger.warning("No avatar for %s: %s", agent_path, exc)
        project_config = None
    if not project_config or not project_config.agent:
        return flask.jsonify({"error": "Agent not found"}), 404

    avatar = project_config.agent.avatar
    if not avatar:
        return flask.jsonify({"error": "No avatar configured"}), 404

    # If it's a URL, redirect to it
    if avatar.startswith(("http://", "https://")):
        return flask.redirect(avatar)

    # Otherwise, serve the file from agent workspace
    full_path = agent_path / avatar
    try:
        resolved = full_path.resolve()
        resolved.relative_to(agent_path.resolve())
    except ValueError:
        return flask.jsonify({"error": "Invalid avatar path"}), 400

    if full_path.suffix.lower() not in _ALLOWED_AVATAR_EXTS:
        return flask.jsonify({"error": "Avatar must be an image file"}), 400

    if not full_path.exists():
        return flask.jsonify({"error": "Avatar file not found"}), 404

    # Validate the handle we will serve, not a fresh open by name.
    try:
        fobj = _open_beneath(agent_path, resolved)
        if fobj is None:  # platform without dir_fd/O_NOFOLLOW
            fobj = open(full_path, "rb")
    except FileNotFoundError:  # swapped or removed since the checks above
        return flask.jsonify({"error": "Avatar file not found"}), 404
    except OSError:  # e.g. EACCES on the avatar or its parent directory
        logger.warning("Could not open avatar %s", full_path, exc_info=True)
        return flask.jsonify({"error": "Avatar must be a valid image file"}), 400
    if not _is_valid_image_content(full_path, fobj):
        fobj.close()
        return flask.jsonify({"error": "Avatar must be a valid image file"}), 400
    fobj.seek(0)

    # Serve the validated handle (see api_conversation_agent_avatar).
    return _send_raw(resolved, fobj=fobj, download_name=full_path.name)


@v2_api.route("/api/v2/agents", methods=["GET"])
@require_auth
@api_doc(
    summary="List agents",
    description="List agents discovered from conversation history",
    responses={200: None},
    tags=["agents"],
)
def api_agents():
    """List agents extracted from conversations."""
    agent_map: dict[str, dict] = {}
    for conv in get_user_conversations(detail=False):
        if not conv.agent_path:
            continue
        path = conv.agent_path
        if path not in agent_map:
            agent_map[path] = {
                "name": conv.agent_name or Path(path).name,
                "path": path,
                "has_avatar": conv.agent_avatar is not None,
                "urls": conv.agent_urls,
                "conversation_count": 0,
                "last_used": conv.modified,
            }
        entry = agent_map[path]
        entry["conversation_count"] += 1
        if conv.modified > entry["last_used"]:
            entry["last_used"] = conv.modified
            if conv.agent_urls:
                entry["urls"] = conv.agent_urls
            if conv.agent_avatar is not None:
                entry["has_avatar"] = True
    return flask.jsonify(list(agent_map.values()))


@v2_api.route("/api/v2/agents/avatar", methods=["GET"])
@require_auth
@api_doc(
    summary="Get agent avatar by path",
    description="Serve an agent's avatar image by its workspace path",
    responses={200: None, 404: ErrorResponse},
    parameters=[
        {
            "name": "path",
            "in": "query",
            "required": True,
            "schema": {"type": "string"},
            "description": "Agent workspace path",
        }
    ],
    tags=["agents"],
)
def api_agent_avatar():
    """Serve an agent's avatar by workspace path."""
    agent_path = request.args.get("path")
    if not agent_path:
        return flask.jsonify({"error": "path parameter required"}), 400
    if "\x00" in agent_path:
        return flask.jsonify({"error": "Invalid path parameter"}), 400
    return _serve_agent_avatar(agent_path)


@v2_api.route("/api/v2/user", methods=["GET"])
@require_auth
@api_doc(
    summary="Get user identity",
    description="Get user identity info (name, avatar, color) from global config",
    responses={200: None},
    tags=["user"],
)
def api_user():
    """Get user identity info."""
    user_config = load_user_config()
    return flask.jsonify(
        {
            "name": user_config.user.name,
            "avatar": user_config.user.avatar,
            "color": color_to_hex(user_config.user.color),
        }
    )


@v2_api.route("/api/v2/user/api-key", methods=["POST"])
@require_auth
@api_doc(
    summary="Save provider API key",
    description=(
        "Persist a provider API key into the user's global gptme config. "
        "The key is checked against the provider before it is written, so an "
        "invalid key is rejected with 422 rather than saved; "
        "provider connectivity failures save the key with a 200 and a warning field. "
        "The key, and the model if one is given, apply to the running server; "
        "restart_required says when that did not work."
    ),
    request_body=UserApiKeySaveRequest,
    responses={
        200: UserApiKeySaveResponse,
        400: ErrorResponse,
        422: ErrorResponse,
        502: ErrorResponse,
    },
    tags=["user"],
)
def api_user_api_key():
    """Persist a provider API key into user config."""
    req_json = request.get_json(silent=True)
    if req_json is None:
        return flask.jsonify({"error": "No JSON data provided"}), 400
    if not isinstance(req_json, dict):
        return flask.jsonify({"error": "JSON body must be an object"}), 400

    provider = req_json.get("provider")
    api_key = req_json.get("api_key")
    model = req_json.get("model")
    skip_validation = req_json.get("skip_validation", False)
    if not isinstance(provider, str):
        return flask.jsonify({"error": "provider must be a string"}), 400
    if not isinstance(api_key, str):
        return flask.jsonify({"error": "api_key must be a string"}), 400
    if model is not None and not isinstance(model, str):
        return flask.jsonify(
            {"error": "model must be a string (e.g. 'gpt-4', 'claude-sonnet-5-5')"}
        ), 400
    if not isinstance(skip_validation, bool):
        return flask.jsonify({"error": "skip_validation must be a boolean"}), 400
    if provider not in PROVIDER_API_KEYS:
        return flask.jsonify({"error": f"Unknown provider: {provider}"}), 400

    try:
        trimmed_api_key = _validate_api_key_input(api_key)
        trimmed_model = (
            _validate_model_input(model, expected_provider=provider)
            if model is not None
            else None
        )
    except ValueError as exc:
        return flask.jsonify({"error": str(exc)}), 400

    # Check the key with the provider before writing it. `/account setup` has always
    # done this (gptme/commands/account.py); this endpoint did not, so onboarding
    # accepted a bad key, reported "status": "ok", and the user only found out when
    # the first generation came back with a raw provider auth error. Same validator,
    # so both onboarding paths agree on what "valid" means: a rate-limited or
    # quota-exhausted key is valid, and providers without a check are skipped.
    #
    # We use the tri-state status rather than the boolean so an unreachable
    # provider is a warning, not a hard block: a transient network blip must not
    # lock a first-run user out of saving a key they know is good.
    # skip_validation=True is for offline/test use where live network calls aren't available.
    key_warning: str | None = None
    if not skip_validation:
        try:
            validation_status, validation_msg = validate_api_key_status(
                trimmed_api_key, provider
            )
        except Exception:
            logger.exception("Unexpected error validating %s API key", provider)
            return flask.jsonify({"error": "Provider validation failed"}), 502
        if validation_status is ApiKeyValidationStatus.INVALID:
            return flask.jsonify({"error": validation_msg}), 422
        if validation_msg:
            key_warning = validation_msg

    env_var = PROVIDER_API_KEYS[provider]
    set_config_value(f"env.{env_var}", trimmed_api_key, reload=False, local=True)
    if trimmed_model is not None:
        set_config_value("env.MODEL", trimmed_model, reload=False, local=True)

    # Apply the new key immediately so the running server picks it up without restart.
    # os.environ takes priority over the config file in Config.get_env(), so the next
    # LLM call will use the new key.
    os.environ[env_var] = trimmed_api_key
    if os.environ.get(f"GPTME_{env_var}"):  # wins over the bare name
        os.environ[f"GPTME_{env_var}"] = trimmed_api_key
    if trimmed_model is not None:
        os.environ["MODEL"] = trimmed_model

    try:
        rebuild_client(cast(Provider, provider))
        applied = True
    except Exception:
        logger.warning("Could not apply the new %s key", provider, exc_info=True)
        applied = False

    # The default model is captured at startup, and a server started without a key
    # has none: it would keep answering provider_configured=false until a restart.
    # Persist it as [models].default, which outranks [env].MODEL: otherwise an older
    # default there would come back with the next start.
    if trimmed_model is not None:
        applied = not _persist_default_model(trimmed_model) and applied
    elif get_default_model() is None:
        configured = get_config().user.models.default
        if configured and configured.startswith(f"{provider}/"):
            applied = _apply_default_model(configured) and applied
        elif recommended := RECOMMENDED_MODELS.get(cast(Provider, provider)):
            model = f"{provider}/{recommended}"
            applied = not _persist_default_model(model) and applied

    response: dict = {
        "status": "ok",
        "provider": provider,
        "env_var": env_var,
        "restart_required": not applied,
    }
    if key_warning:
        response["warning"] = key_warning

    logger.info(
        "Saved %s to user config via /api/v2/user/api-key (%s)",
        env_var,
        "applied live" if applied else "restart required",
    )
    return flask.jsonify(response)


@v2_api.route("/api/v2/user/default-model", methods=["POST"])
@require_auth
@api_doc(
    summary="Save default model",
    description=(
        "Persist the default model into the user's global gptme config and apply "
        "it to the running server when possible."
    ),
    request_body=UserDefaultModelSaveRequest,
    responses={200: UserDefaultModelSaveResponse, 400: ErrorResponse},
    tags=["user"],
)
def api_user_default_model():
    """Persist the default model into user config."""
    req_json = request.get_json(silent=True)
    if req_json is None:
        return flask.jsonify({"error": "No JSON data provided"}), 400
    if not isinstance(req_json, dict):
        return flask.jsonify({"error": "JSON body must be an object"}), 400

    model = req_json.get("model")
    if not isinstance(model, str):
        return flask.jsonify(
            {"error": "model must be a string (e.g. 'gpt-4', 'claude-sonnet-5-5')"}
        ), 400

    try:
        trimmed_model = _validate_model_input(model)
    except ValueError as exc:
        return flask.jsonify({"error": str(exc)}), 400

    restart_required = _persist_default_model(trimmed_model)
    logger.info("Saved MODEL=%s via /api/v2/user/default-model", trimmed_model)
    return flask.jsonify(
        {
            "status": "ok",
            "model": trimmed_model,
            "restart_required": restart_required,
        }
    )


# In-memory task store for subscription OAuth flows (task_id -> state dict).
# Tasks are transient: they live only for the current server process.
# Flask's threaded server (and gunicorn gthread) share this process, so a lock
# is required around prune/lookup/insert/worker updates. gevent or
# multiprocessing would still need a proper shared store; gptme-server doesn't
# use those.
_subscription_tasks: dict[str, dict] = {}
_subscription_tasks_lock = threading.Lock()
_SUBSCRIPTION_TASK_TTL_S = 15 * 60
# Keep the OAuth wait shorter than task retention so a timeout/error result
# remains pollable. Terminal states also refresh created_at, covering the
# case where the 30s floor still consumes the remaining TTL.
_OAUTH_RESULT_GRACE_S = 60.0
_OAUTH_TIMEOUT_FLOOR_S = 30.0

# Subscription provider slugs that use OAuth/PKCE instead of an API key.
SUBSCRIPTION_PROVIDERS = frozenset(
    {"openai-subscription", "grok-subscription", "openrouter"}
)

# Default model string persisted after connecting each subscription provider.
# Derived from RECOMMENDED_MODELS so it cannot drift to a model the
# subscription no longer serves (the hardcoded gpt-5.2 did).
_SUBSCRIPTION_DEFAULT_MODELS: dict[str, str] = {
    "openai-subscription": f"openai-subscription/{get_recommended_model('openai-subscription')}",
    "grok-subscription": f"grok-subscription/{get_recommended_model('grok-subscription')}",
    "openrouter": "openrouter/openrouter/auto",
}

_SUBSCRIPTION_PUBLIC_KEYS = (
    "task_id",
    "status",
    "provider",
    "model",
    "error",
    "oauth_url",
)


def _public_subscription_task(task: dict) -> dict:
    return {key: task.get(key) for key in _SUBSCRIPTION_PUBLIC_KEYS}


def _prune_subscription_tasks(now: float | None = None) -> None:
    """Drop tasks older than the TTL. Caller must hold `_subscription_tasks_lock`."""
    cutoff = (now if now is not None else time.monotonic()) - _SUBSCRIPTION_TASK_TTL_S
    stale = [
        task_id
        for task_id, task in _subscription_tasks.items()
        if float(task.get("created_at", 0)) < cutoff
    ]
    for task_id in stale:
        _subscription_tasks.pop(task_id, None)


def _pending_subscription_task(provider: str) -> dict | None:
    """Return the in-flight task for provider, if any. Caller must hold the lock."""
    for task in _subscription_tasks.values():
        if task.get("provider") == provider and task.get("status") == "pending":
            return task
    return None


# How long a cancel waits for credentials that are being stored.
_SUBSCRIPTION_COMMIT_WAIT_S = 10.0


def _new_subscription_task(task_id: str, provider: str) -> dict:
    return {
        "task_id": task_id,
        "status": "pending",
        "provider": provider,
        "model": None,
        "error": None,
        "oauth_url": None,
        "created_at": time.monotonic(),
        "cancel": threading.Event(),  # set by DELETE
        "finished": threading.Event(),  # set when the worker is gone
        "committing": False,  # credentials are being stored: too late to cancel
    }


def _reuse_or_create_subscription_task(provider: str) -> tuple[str, bool]:
    """Return `(task_id, created)` for one in-flight flow per provider.

    Prune, lookup, and insert are atomic under `_subscription_tasks_lock` so
    concurrent POSTs cannot start two OAuth threads for the same provider.
    """
    import secrets as _secrets

    with _subscription_tasks_lock:
        _prune_subscription_tasks()
        existing = _pending_subscription_task(provider)
        if existing is not None:
            return str(existing["task_id"]), False
        task_id = _secrets.token_urlsafe(16)
        _subscription_tasks[task_id] = _new_subscription_task(task_id, provider)
        return task_id, True


def _current_flask_app() -> flask.Flask:
    """Unwrap Flask's LocalProxy so a background thread can push an app context.

    Typeshed types `current_app` as `Flask`, which has no `_get_current_object`.
    """
    get_current = getattr(flask.current_app, "_get_current_object", None)
    app = get_current() if callable(get_current) else flask.current_app
    return cast(flask.Flask, app)


def _persist_subscription_default_model(provider: str, app: flask.Flask) -> str | None:
    """Persist the provider's default model so a fresh install can start a session."""
    model = _SUBSCRIPTION_DEFAULT_MODELS.get(provider)
    if not model:
        return None
    try:
        with app.app_context():
            _persist_default_model(model)
    except Exception:
        logger.warning(
            "Could not apply subscription default model %s in-process; writing config only",
            model,
            exc_info=True,
        )
        try:
            save_default_model(model, reload=False)
            os.environ["MODEL"] = model
        except Exception:
            logger.warning(
                "Failed to persist subscription default model %s", model, exc_info=True
            )
            return None
    return model


def _is_headless_server() -> bool:
    """Return True if no interactive browser is available on the server host."""
    from ..util.headless import is_headless

    return is_headless()


def _wait_for_cancelled_flows(
    provider: str, cancel: threading.Event, deadline: float
) -> None:
    """Wait until cancelled sign-ins of this provider have released the callback port."""
    with _subscription_tasks_lock:
        leaving = [
            other["finished"]
            for other in _subscription_tasks.values()
            if other["provider"] == provider
            and other["status"] == "cancelled"
            and "finished" in other
        ]
    for finished in leaving:
        while not finished.wait(0.1):
            if cancel.is_set() or time.monotonic() >= deadline:
                return


def _run_subscription_oauth(task_id: str, provider: str, app: flask.Flask) -> None:
    """Background thread: run OAuth flow, update task state on completion.

    The providers hand over how to store the credentials instead of storing
    them, so that this thread and a cancel can agree on who came first:
    ``committing`` is set, or the task is cancelled, under the same lock.
    """
    with _subscription_tasks_lock:
        task = _subscription_tasks.setdefault(
            task_id, _new_subscription_task(task_id, provider)
        )
        created_at = float(task["created_at"])
        cancel: threading.Event = task.setdefault("cancel", threading.Event())
        finished: threading.Event = task.setdefault("finished", threading.Event())

    def _on_url_ready(url: str) -> bool:
        """Store the OAuth URL; return False to skip opening a local browser.

        Headless hosts must keep the PKCE flow alive: the client shows
        ``oauth_url`` so the user can finish auth against the callback
        listener. Raising here would drop the verifier and the listener.
        """
        with _subscription_tasks_lock:
            raise_if_cancelled(cancel)
            task["oauth_url"] = url
        if _is_headless_server():
            logger.info(
                "Headless server: skipping browser open; OAuth URL stored for client"
            )
            return False
        return True

    # Cap the OAuth wait so the thread stops before the task would be pruned.
    remaining = created_at + _SUBSCRIPTION_TASK_TTL_S - time.monotonic()
    oauth_timeout = max(_OAUTH_TIMEOUT_FLOOR_S, remaining - _OAUTH_RESULT_GRACE_S)
    saves: list[Callable[[], object]] = []
    try:
        # A token exchange that is under way ends after 30 seconds at the latest.
        _wait_for_cancelled_flows(provider, cancel, time.monotonic() + 35)
        raise_if_cancelled(cancel)
        if provider == "openai-subscription":
            from ..llm.llm_openai_subscription import oauth_authenticate

            oauth_authenticate(
                timeout=oauth_timeout,
                on_url_ready=_on_url_ready,
                cancel=cancel,
                defer_save=saves.append,
            )
        elif provider == "grok-subscription":
            from ..llm.llm_grok_subscription import (
                oauth_authenticate as grok_oauth_authenticate,
            )

            grok_oauth_authenticate(
                timeout=oauth_timeout,
                on_url_ready=_on_url_ready,
                cancel=cancel,
                defer_save=saves.append,
            )
        elif provider == "openrouter":
            from ..llm.llm_openrouter_subscription import oauth_get_api_key

            api_key = oauth_get_api_key(
                timeout=oauth_timeout, on_url_ready=_on_url_ready, cancel=cancel
            )

            def _save_openrouter_key() -> None:
                # Persist and apply immediately so the running server picks it up.
                env_var = "OPENROUTER_API_KEY"
                set_config_value(f"env.{env_var}", api_key, reload=False, local=True)
                os.environ[env_var] = api_key

            saves.append(_save_openrouter_key)
        else:
            raise ValueError(f"Unknown subscription provider: {provider}")

        with _subscription_tasks_lock:
            raise_if_cancelled(cancel)
            task["committing"] = True
        for save in saves:
            save()
        _persist_subscription_default_model(provider, app)
        result: dict[str, object] = {
            "status": "connected",
            "model": _SUBSCRIPTION_DEFAULT_MODELS.get(provider),
            "oauth_url": None,
        }
        logger.info("Subscription OAuth completed for provider %s", provider)
    except Exception as exc:
        if cancel.is_set():
            logger.info("Subscription OAuth cancelled for provider %s", provider)
        else:
            logger.warning("Subscription OAuth failed for %s: %s", provider, exc)
        # Storing may be what failed, so this is no longer a sign-in going through.
        result = {"status": "error", "error": str(exc), "committing": False}

    try:
        with _subscription_tasks_lock:
            if not cancel.is_set():
                # Fresh TTL so the client can retrieve the result after a long wait.
                task.update(result, created_at=time.monotonic())
                _subscription_tasks[task_id] = task
    finally:
        # After the result is stored: a cancel that waited for the storing to end
        # must find the outcome, not a task that is still ``committing``.
        finished.set()


@v2_api.route("/api/v2/user/subscription-connect", methods=["POST"])
@require_auth
@api_doc(
    summary="Start subscription provider OAuth flow",
    description=(
        "Starts a background OAuth/PKCE flow for a subscription provider "
        "(openai-subscription, grok-subscription, or openrouter). "
        "Opens the system browser on the server host and waits for the local "
        "OAuth callback. Returns a task_id that the client polls via "
        "GET /api/v2/user/subscription-connect/{task_id}. "
        "Only one flow per provider can run at a time (port binding constraint)."
    ),
    request_body=SubscriptionConnectRequest,
    responses={
        202: SubscriptionConnectStartResponse,
        400: ErrorResponse,
    },
    tags=["user"],
)
def api_subscription_connect():
    """Start a subscription OAuth flow in a background thread."""
    req_json = request.get_json(silent=True)
    if req_json is None:
        return flask.jsonify({"error": "No JSON data provided"}), 400
    if not isinstance(req_json, dict):
        return flask.jsonify({"error": "JSON body must be an object"}), 400

    provider = req_json.get("provider")
    if not isinstance(provider, str) or provider not in SUBSCRIPTION_PROVIDERS:
        return flask.jsonify(
            {
                "error": f"provider must be one of: {', '.join(sorted(SUBSCRIPTION_PROVIDERS))}"
            }
        ), 400

    task_id, created = _reuse_or_create_subscription_task(provider)
    if not created:
        logger.info(
            "Reusing pending subscription OAuth task %s for provider %s",
            task_id,
            provider,
        )
        return flask.jsonify({"task_id": task_id, "status": "pending"}), 202

    app = _current_flask_app()
    threading.Thread(
        target=_run_subscription_oauth, args=(task_id, provider, app), daemon=True
    ).start()
    logger.info("Started subscription OAuth task %s for provider %s", task_id, provider)
    return flask.jsonify({"task_id": task_id, "status": "pending"}), 202


@v2_api.route("/api/v2/user/subscription-connect/<task_id>", methods=["GET"])
@require_auth
@api_doc(
    summary="Poll subscription OAuth task status",
    description=(
        "Returns the current status of a subscription OAuth task started via "
        "POST /api/v2/user/subscription-connect. "
        "Poll until status is 'connected', 'error' or 'cancelled'."
    ),
    responses={
        200: SubscriptionConnectStatusResponse,
        404: ErrorResponse,
    },
    tags=["user"],
)
def api_subscription_connect_status(task_id: str):
    """Return the status of a subscription OAuth task."""
    with _subscription_tasks_lock:
        _prune_subscription_tasks()
        task = _subscription_tasks.get(task_id)
        payload = None if task is None else _public_subscription_task(task)
    if payload is None:
        return flask.jsonify({"error": "Unknown task ID"}), 404
    return flask.jsonify(payload)


@v2_api.route("/api/v2/user/subscription-connect/<task_id>", methods=["DELETE"])
@require_auth
@api_doc(
    summary="Cancel a subscription OAuth task",
    description=(
        "Stops a pending sign-in. After a 200 with status 'cancelled' no "
        "credentials and no default model are stored, even if the user finishes "
        "the sign-in in the browser. Returns 409 when the sign-in has already "
        "gone through. Cancelling twice is fine."
    ),
    responses={
        200: SubscriptionConnectStatusResponse,
        404: ErrorResponse,
        409: ErrorResponse,
        503: ErrorResponse,
    },
    tags=["user"],
)
def api_subscription_connect_cancel(task_id: str):
    """Cancel a pending subscription OAuth task."""
    deadline = time.monotonic() + _SUBSCRIPTION_COMMIT_WAIT_S
    while True:
        with _subscription_tasks_lock:
            _prune_subscription_tasks()
            task = _subscription_tasks.get(task_id)
            if task is None:
                return flask.jsonify({"error": "Unknown task ID"}), 404
            if task["status"] == "connected":
                return flask.jsonify(
                    {"error": "The sign-in has already gone through"}
                ), 409
            if not (task["status"] == "pending" and task.get("committing")):
                # The decision is made under the lock that ``committing`` is set under.
                if task["status"] == "pending":
                    task.update(
                        status="cancelled", oauth_url=None, created_at=time.monotonic()
                    )
                    task["cancel"].set()
                return flask.jsonify(_public_subscription_task(task))
            finished = task["finished"]
            # Read under the lock: a worker that is gone without storing a result
            # must not spin this loop, one that stores it from here on is asked again.
            gone = finished.is_set()
        # Storing can still fail: answer once it is known whether it went through.
        if gone or not finished.wait(max(0.0, deadline - time.monotonic())):
            return flask.jsonify(
                {"error": "The credentials are still being stored, try again"}
            ), 503


@v2_api.route("/api/v2/user/favorites", methods=["POST"])
@require_auth
@api_doc(
    summary="Save favorite models",
    description="Persist the user's favorite models into the global gptme config.",
    request_body=UserFavoritesSaveRequest,
    responses={200: UserFavoritesSaveResponse, 400: ErrorResponse},
    tags=["user"],
)
def api_user_favorites():
    """Persist favorite models into user config."""
    req_json = request.get_json(silent=True)
    if req_json is None:
        return flask.jsonify({"error": "No JSON data provided"}), 400
    if not isinstance(req_json, dict):
        return flask.jsonify({"error": "JSON body must be an object"}), 400

    favorites = req_json.get("favorites")
    if not isinstance(favorites, list) or not all(
        isinstance(m, str) for m in favorites
    ):
        return flask.jsonify({"error": "favorites must be a list of strings"}), 400

    # Validate, de-duplicate (preserving order), and drop malformed entries so
    # junk doesn't accumulate in config.toml. Favorites may reference custom
    # providers, so we don't require a known built-in provider — just a
    # plausible "provider/model" shape within a sane length.
    seen: set[str] = set()
    cleaned: list[str] = []
    for m in favorites:
        trimmed = m.strip()
        if not trimmed or trimmed in seen:
            continue
        if "/" not in trimmed or len(trimmed) > 256:
            logger.warning("Dropping invalid favorite model id: %r", m)
            continue
        if any(ord(ch) < 32 or ord(ch) == 127 for ch in trimmed):
            logger.warning("Dropping favorite model id with control chars: %r", m)
            continue
        seen.add(trimmed)
        cleaned.append(trimmed)

    set_config_value("models.favorites", cleaned, reload=True)
    logger.info("Saved %d favorite model(s) via /api/v2/user/favorites", len(cleaned))
    return flask.jsonify({"status": "ok", "favorites": cleaned})


@v2_api.route("/api/v2/user/avatar", methods=["GET"])
@require_auth
@api_doc(
    summary="Get user avatar",
    description="Serve the user's avatar image from global config",
    responses={200: None, 404: ErrorResponse},
    tags=["user"],
)
def api_user_avatar():
    """Serve the user's avatar image."""
    user_config = load_user_config()
    avatar_path = user_config.user.avatar
    if not avatar_path:
        return flask.jsonify({"error": "No avatar configured"}), 404

    # If it's a URL, redirect to it
    if avatar_path.startswith(("http://", "https://")):
        return flask.redirect(avatar_path)

    # Resolve the path (supports ~ expansion)
    from pathlib import Path

    full_path = Path(avatar_path).expanduser().resolve()

    # Security: validate path points to a raster image file to prevent serving
    # sensitive files (e.g. ~/.ssh/id_rsa) via a malicious config value.
    # SVG is excluded: it can embed <script> tags and execute JS in the
    # server's origin when navigated to directly (XSS via crafted SVG).
    if full_path.suffix.lower() not in _ALLOWED_AVATAR_EXTS:
        return flask.jsonify({"error": "Avatar must be an image file"}), 400

    if not full_path.exists():
        return flask.jsonify({"error": "Avatar file not found"}), 404

    if not _is_valid_image_content(full_path):
        return flask.jsonify({"error": "Avatar must be a valid image file"}), 400

    return flask.send_file(full_path)


@v2_api.route("/api/v2/user/config-file", methods=["GET"])
@require_auth
@api_doc(
    summary="Get raw user config file",
    description="Return the raw TOML contents of the user's main config.toml file.",
    responses={200: UserConfigFileResponse},
    tags=["user"],
)
def api_user_config_file_get():
    """Return raw config.toml contents for the settings UI."""
    with _config_write_lock:  # don't read a half-written file
        content = _read_user_config_file_text()
    return flask.jsonify(_get_user_config_file_response(content))


@v2_api.route("/api/v2/user/config-file", methods=["PUT"])
@require_auth
@api_doc(
    summary="Replace raw user config file",
    description=(
        "Validate and replace the user's main config.toml file. "
        "Malformed TOML is rejected before anything is written."
    ),
    request_body=UserConfigFileSaveRequest,
    responses={200: UserConfigFileSaveResponse, 400: ErrorResponse},
    tags=["user"],
)
def api_user_config_file_put():
    """Replace config.toml with validated TOML text."""
    req_json = request.get_json(silent=True)
    if req_json is None:
        return flask.jsonify({"error": "No JSON data provided"}), 400
    if not isinstance(req_json, dict):
        return flask.jsonify({"error": "JSON body must be an object"}), 400

    content = req_json.get("content")
    if not isinstance(content, str):
        return flask.jsonify({"error": "content must be a string"}), 400

    try:
        tomlkit.loads(content)
    except Exception as exc:
        return flask.jsonify({"error": f"Invalid TOML: {exc}"}), 400

    from ..config import user as user_config

    with (
        _config_write_lock,
        user_config._config_write_lock(user_config.config_path),
    ):
        config_file, _local_path = get_user_config_paths()
        config_file.parent.mkdir(parents=True, exist_ok=True)

        # If the submitted content contains redaction sentinels, restore the real
        # values from the on-disk file so the webui round-trip doesn't wipe secrets.
        original = _read_config_text(config_file) if config_file.exists() else ""
        try:
            write_content = _restore_redacted_secrets(content, original)
        except ValueError as exc:
            return flask.jsonify({"error": str(exc)}), 400

        original_bytes = config_file.read_bytes() if config_file.exists() else None
        # _read_config_text above may have guessed a legacy codec for these bytes.
        if config_file.exists():
            _back_up_before_reencoding(config_file)
        _write_config_text(config_file, write_content)
        try:
            _keep_user_config_if_loadable(config_file, original_bytes)
        except ValueError as exc:
            return flask.jsonify({"error": str(exc)}), 400
        from gptme.config.core import reload_config

        reload_config()

    response = _get_user_config_file_response(write_content)
    response["status"] = "ok"
    return flask.jsonify(response)


@v2_api.route("/api/v2/user/config-file", methods=["PATCH"])
@require_auth
@api_doc(
    summary="Update one user config value",
    description=(
        "Update a single dotted key path in the user's main config.toml file. "
        "JSON scalar values preserve their TOML type on write: strings stay "
        "strings, booleans stay booleans, and numbers stay numbers."
    ),
    request_body=UserConfigFilePatchRequest,
    responses={200: UserConfigFilePatchResponse, 400: ErrorResponse},
    tags=["user"],
)
def api_user_config_file_patch():
    """Persist one dotted key path into config.toml."""
    req_json = request.get_json(silent=True)
    if req_json is None:
        return flask.jsonify({"error": "No JSON data provided"}), 400
    if not isinstance(req_json, dict):
        return flask.jsonify({"error": "JSON body must be an object"}), 400

    key = req_json.get("key")
    value = req_json.get("value")
    reload_config = req_json.get("reload", True)
    if not isinstance(key, str):
        return flask.jsonify({"error": "key must be a string"}), 400
    if not isinstance(value, str | int | float | bool):
        return flask.jsonify(
            {"error": "value must be a JSON scalar (string, number, or boolean)"}
        ), 400
    if not isinstance(reload_config, bool):
        return flask.jsonify({"error": "reload must be a boolean"}), 400

    try:
        key = _validate_config_key_path(key)
    except ValueError as exc:
        return flask.jsonify({"error": str(exc)}), 400

    from ..config import user as user_config

    try:
        with (
            _config_write_lock,
            user_config._config_write_lock(user_config.config_path),
        ):
            config_file, _local_path = get_user_config_paths()
            original_bytes = config_file.read_bytes() if config_file.exists() else None
            set_config_value(key, value, reload=False)
            _keep_user_config_if_loadable(config_file, original_bytes)
            if reload_config:
                from gptme.config.core import reload_config as _reload

                _reload()
    except ValueError as exc:
        return flask.jsonify({"error": str(exc)}), 400
    content = _read_user_config_file_text()
    response = _get_user_config_file_response(content)
    response["status"] = "ok"
    response["key"] = key
    return flask.jsonify(response)


@v2_api.route("/api/v2/user/config/mcp", methods=["GET"])
@require_auth
@api_doc(
    summary="Get structured MCP config",
    description=(
        "Return the `[mcp]` section of the user's main config.toml as structured "
        "JSON. Secret-looking env/header values are redacted as `***`."
    ),
    responses={200: UserMcpConfigResponse},
    tags=["user"],
)
def api_user_mcp_config_get():
    """Return the global MCP config for the settings UI."""
    with _config_write_lock:  # don't read a half-written file
        _doc, mcp = _read_user_mcp_config()
    return flask.jsonify(_mcp_config_response(mcp))


@v2_api.route("/api/v2/user/config/mcp", methods=["PUT"])
@require_auth
@api_doc(
    summary="Replace structured MCP config",
    description=(
        "Validate and replace the `[mcp]` section of the user's main config.toml, "
        "leaving the rest of the file untouched. A `***` env/header value keeps "
        "the saved secret for that server and key."
    ),
    request_body=UserMcpConfigSaveRequest,
    responses={200: UserMcpConfigResponse, 400: ErrorResponse},
    tags=["user"],
)
def api_user_mcp_config_put():
    """Replace the global ``[mcp]`` section with validated structured config."""
    req_json = request.get_json(silent=True)
    if not isinstance(req_json, dict):
        return flask.jsonify({"error": "JSON body must be an object"}), 400

    from ..config import user as user_config

    with (
        _config_write_lock,
        user_config._config_write_lock(user_config.config_path),
    ):
        doc, current = _read_user_mcp_config()
        if (
            "revision" in req_json
            and req_json["revision"] != _mcp_config_response(current)["revision"]
        ):
            return flask.jsonify(
                {"error": "MCP settings changed on the server; reload before saving."}
            ), 409

        # Refuse to overwrite entries the non-strict parser could not represent.
        if "mcp" in doc:
            raw_mcp = (
                doc["mcp"].unwrap() if hasattr(doc["mcp"], "unwrap") else doc["mcp"]
            )
            if not isinstance(raw_mcp, dict):
                return flask.jsonify(
                    {
                        "error": (
                            "The existing [mcp] section is not a table; "
                            "fix or remove it in config.toml before using this endpoint"
                        )
                    }
                ), 409
            raw_servers = raw_mcp.get("servers", [])
            raw_count = len(raw_servers) if isinstance(raw_servers, list) else 0
            if raw_count != len(current.servers):
                skipped = raw_count - len(current.servers)
                return flask.jsonify(
                    {
                        "error": (
                            f"{skipped} entry(ies) in the existing [mcp] section "
                            "cannot be represented by the structured editor; fix or "
                            "remove them in config.toml before using this endpoint"
                        )
                    }
                ), 409

        try:
            mcp = _parse_mcp_request(req_json, current)
        except ValueError as exc:
            return flask.jsonify({"error": str(exc)}), 400

        dropped = {srv.name: srv for srv in current.servers}
        for srv in mcp.servers:
            dropped.pop(srv.name, None)
        from ..credentials import get_stored_mcp_secrets

        for old in dropped.values():
            if get_stored_mcp_secrets(old.name) and any(
                srv.name not in {s.name for s in current.servers}
                and _mcp_server_signature(srv) == _mcp_server_signature(old)
                for srv in mcp.servers
            ):
                return flask.jsonify(
                    {
                        "error": "Rename servers with stored secrets by removing and re-adding them with their credentials."
                    }
                ), 400
        table = _mcp_config_to_toml(mcp)
        # Keep [mcp] keys this version does not model (e.g. written by a newer
        # gptme); the structured editor only replaces the keys it owns.
        if "mcp" in doc:
            for key, value in doc["mcp"].items():
                if key not in ("enabled", "auto_start", "servers"):
                    table[key] = value
        doc["mcp"] = table
        config_file, _local_path = get_user_config_paths()
        config_file.parent.mkdir(parents=True, exist_ok=True)
        # _read_user_mcp_config above read through _read_config_text, which may
        # have guessed a legacy codec for these bytes. Keep the original before
        # re-encoding the document as UTF-8.
        if config_file.exists():
            _back_up_before_reencoding(config_file)
        _write_config_text(config_file, tomlkit.dumps(doc))
        from gptme.config.core import reload_config

        reload_config()
        # A server dropped here must not leave its typed secrets behind.
        for name, srv in dropped.items():
            _forget_mcp_server(name, srv)

    response = _mcp_config_response(mcp)
    response["status"] = "ok"
    return flask.jsonify(response)


def _forget_mcp_server(name: str, server: MCPServerConfig | None) -> bool:
    """Delete the stored secrets and OAuth token of a server no longer configured.

    Kept when another user config layer (config.local.toml) still defines it.
    """
    from ..credentials import delete_stored_mcp_secrets
    from ..mcp.oauth import token_storage_path

    user_mcp = load_user_config().mcp
    if user_mcp and any(s.name == name for s in user_mcp.servers):
        return False
    forgot = delete_stored_mcp_secrets(name)
    if server is not None and server.url:
        token_storage_path(name, server.url).unlink(missing_ok=True)
    return forgot


def _mcp_plan_response(filled, name: str) -> dict:
    """Describe what adding a server will run or contact, and what it asks."""
    from ..config import Config
    from ..mcp.connectors import enable_needs_confirmation
    from ..mcp.display import display_target

    config = Config(user=load_user_config())
    enable, needs_confirmation = enable_needs_confirmation(config)
    response: dict = {
        "status": "preview",
        "name": name,
        "inputs": [
            {
                "key": prompt.label,
                "label": prompt.label,
                "description": prompt.description,
                "secret": prompt.secret,
                "required": prompt.required,
            }
            for prompt in filled.prompts
        ],
        "missing": filled.missing,
        "mcp_enabled": not enable,
        "enable_needs_confirmation": needs_confirmation,
        "plan": None,
        "preview_id": None,
        "warnings": [],
    }
    plan = filled.plan
    if plan is not None:
        # Bind confirmation to the entire plan, including input templates and
        # prompts, not just its display target. Typed secret answers are not in
        # the plan and never returned. URL variables change the plan and need a
        # fresh preview before confirmation.
        response["preview_id"] = hashlib.sha256(
            json.dumps(asdict(plan), sort_keys=True).encode()
        ).hexdigest()
        server = MCPServerConfig(**plan.config_entry())
        response["plan"] = {
            "kind": "url" if server.is_http else "command",
            "target": display_target(server),
            "transport": plan.transport,
            "headers": plan.headers,
            "env": plan.env,
        }
        if server.is_http and plan.url.split("#")[0].partition("?")[2]:
            response["warnings"].append(
                "The URL's query string is saved in config.toml as written."
            )
        if plan.url.startswith("http://") and plan.inputs:
            response["warnings"].append("Plain http: headers are sent unencrypted.")
    return response


@v2_api.route("/api/v2/user/config/mcp/servers", methods=["POST"])
@require_auth
@api_doc_simple(tags=["user"])
def api_user_mcp_server_add():
    """Add an MCP server from the registry or by URL, without editing TOML.

    The same flow as ``gptme-util mcp add``. Body: ``registry_id`` (exact
    registry ID) or ``url`` (any HTTP server, with optional ``headers``: a list
    of ``NAME`` to be asked for, or ``NAME=VALUE``), optional ``name``, and
    ``values`` answering the listed inputs by ``key``.

    Without ``confirm: true`` nothing is written: the response (status
    ``preview``) shows the command or URL that would run and lists the inputs
    to ask for. With it the server is added to the user config.toml, and typed
    values go to credentials.toml, never to config.toml. MCP is enabled when
    nothing else would start with it; otherwise only with ``enable: true``
    (see ``enable_needs_confirmation`` in the preview). Use the ``test``
    endpoint afterwards to connect.
    """
    from ..config import Config
    from ..config import user as user_config
    from ..config.user import add_mcp_server
    from ..credentials import delete_stored_mcp_secrets, set_stored_mcp_secrets
    from ..mcp.connectors import (
        SERVER_NAME_RE,
        ConnectorError,
        default_server_name,
        enable_needs_confirmation,
        fill_plan,
        name_from_url,
        secret_destination,
    )

    body = request.get_json(silent=True)
    if not isinstance(body, dict):
        return flask.jsonify({"error": "JSON body must be an object"}), 400
    registry_id = body.get("registry_id") or None
    url = body.get("url") or None
    headers = body.get("headers") or []
    values = body.get("values") or {}
    name = body.get("name") or None
    if not all(isinstance(v, str | None) for v in (registry_id, url, name)):
        return flask.jsonify(
            {"error": "registry_id, url and name must be strings"}
        ), 400
    if not isinstance(headers, list) or not all(isinstance(h, str) for h in headers):
        return flask.jsonify({"error": "headers must be a list of strings"}), 400
    if not isinstance(values, dict) or not all(
        isinstance(k, str) and isinstance(v, str) for k, v in values.items()
    ):
        return flask.jsonify({"error": "values must map strings to strings"}), 400
    if bool(registry_id) == bool(url):
        return flask.jsonify({"error": "Give either registry_id or url"}), 400
    name = name or (
        default_server_name(registry_id) if registry_id else name_from_url(url or "")
    )
    if not SERVER_NAME_RE.fullmatch(name):
        return flask.jsonify(
            {"error": "name may only contain letters, digits, '-' and '_'"}
        ), 400

    def exists_error():
        return flask.jsonify(
            {
                "error": (
                    f"A server named {name!r} already exists; choose another "
                    "name or remove it first"
                )
            }
        ), 409

    user_mcp = load_user_config().mcp
    if user_mcp and any(s.name == name for s in user_mcp.servers):
        return exists_error()
    try:
        filled = fill_plan(
            registry_id=registry_id,
            url=url,
            headers=tuple(headers),
            name=name,
            values=values,
        )
    except ConnectorError as exc:
        return flask.jsonify({"error": str(exc)}), 400

    preview = _mcp_plan_response(filled, name)
    if body.get("confirm") is not True:
        return flask.jsonify(preview)
    if filled.plan is not None and body.get("preview_id") != preview["preview_id"]:
        preview["error"] = (
            "The plan changed or was not previewed; review it and confirm again"
        )
        return flask.jsonify(preview), 409
    if filled.plan is None or filled.missing:
        preview["error"] = "Some required values are missing"
        return flask.jsonify(preview), 400

    entry = filled.plan.config_entry()
    secrets = filled.secrets
    with (
        _config_write_lock,
        user_config._config_write_lock(user_config.config_path),
    ):
        current = load_user_config().mcp
        if current and any(s.name == name for s in current.servers):
            return exists_error()
        enable, needs_confirmation = enable_needs_confirmation(
            Config(user=load_user_config())
        )
        if needs_confirmation and body.get("enable") is not True:
            enable = False
        # also clears anything left over from an earlier server of this name
        delete_stored_mcp_secrets(name)
        stored = any(secrets.values())
        if stored:
            set_stored_mcp_secrets(
                name, secret_destination(entry), secrets["headers"], secrets["env"]
            )
        try:
            written = add_mcp_server(entry, enable=enable)
        except ValueError as exc:
            delete_stored_mcp_secrets(name)
            return flask.jsonify({"error": str(exc)}), 409
        except BaseException:
            delete_stored_mcp_secrets(name)
            raise

    final_mcp = load_user_config().mcp
    mcp_enabled = bool(final_mcp and final_mcp.enabled)
    return flask.jsonify(
        {
            "status": "added",
            "name": name,
            "path": str(written),
            "secrets_stored": stored,
            "mcp_enabled": mcp_enabled,
        }
    ), 201


@v2_api.route("/api/v2/user/config/mcp/servers/<string:name>", methods=["DELETE"])
@require_auth
@api_doc_simple(tags=["user"])
def api_user_mcp_server_remove(name: str):
    """Remove an MCP server from the user config, with its stored secrets.

    The same as ``gptme-util mcp remove``: also deletes the server's typed
    values in credentials.toml and its OAuth token.
    """
    from ..config import user as user_config
    from ..config.user import remove_mcp_server

    with (
        _config_write_lock,
        user_config._config_write_lock(user_config.config_path),
    ):
        user_mcp = load_user_config().mcp
        server = next(
            (s for s in (user_mcp.servers if user_mcp else []) if s.name == name),
            None,
        )
        changed = remove_mcp_server(name)
        forgot = _forget_mcp_server(name, server if changed else None)
        remaining = load_user_config().mcp
        if remaining and any(s.name == name for s in remaining.servers):
            return flask.jsonify(
                {
                    "error": f"{name!r} is still defined in another user config layer; remove it there"
                }
            ), 409
    if not changed and not forgot:
        return flask.jsonify(
            {"error": f"No server named {name!r} in your user config"}
        ), 404
    return flask.jsonify(
        {
            "status": "removed",
            "name": name,
            "paths": [str(p) for p in changed],
            "secrets_deleted": forgot,
        }
    )


@v2_api.route("/api/v2/user/config/mcp/servers/<string:name>/test", methods=["POST"])
@require_auth
@api_doc_simple(tags=["user"])
def api_user_mcp_server_test(name: str):
    """Connect to a server from the user config and list its tools.

    Only the user's own config is used, never a project's gptme.toml, so this
    cannot start a server a repository defines.
    """
    from ..config import Config
    from ..mcp.client import MCPClient
    from ..mcp.imports import scrub_error

    config = Config(user=load_user_config())
    server = next((s for s in config.mcp.servers if s.name == name), None)
    if server is None:
        return flask.jsonify(
            {"error": f"No server named {name!r} in your user config"}
        ), 404
    if not config.mcp.enabled:
        return flask.jsonify({"ok": False, "error": "MCP is disabled"}), 409
    if not server.enabled:
        return flask.jsonify({"ok": False, "error": f"{name!r} is disabled"}), 409
    client: MCPClient | None = None
    try:
        client = MCPClient(config)
        tools, _session = client.connect(name)
        return flask.jsonify(
            {
                "ok": True,
                "tools": [
                    {"name": t.name, "description": t.description or ""}
                    for t in tools.tools
                ],
            }
        )
    except Exception as exc:
        return flask.jsonify({"ok": False, "error": scrub_error(exc, name)})
    finally:
        if client is not None:
            client.close()


@v2_api.route("/api/v2/audio/transcriptions", methods=["POST"])
@require_auth
@api_doc(
    summary="Transcribe uploaded audio with OpenRouter STT",
    description=(
        "Accept a short audio recording as multipart/form-data, forward it to "
        "OpenRouter's `/api/v1/audio/transcriptions` endpoint, and return the "
        "transcribed text."
    ),
    responses={
        200: AudioTranscriptionResponse,
        400: ErrorResponse,
        413: ErrorResponse,
        502: ErrorResponse,
        503: ErrorResponse,
    },
    tags=["audio"],
)
def api_audio_transcriptions():
    """Transcribe uploaded audio via OpenRouter."""
    audio_file = request.files.get("file")
    if audio_file is None or not audio_file.filename:
        return flask.jsonify({"error": "No audio file provided"}), 400

    # Check the size on the spooled stream before reading: an oversize part
    # must be rejected without loading it (the request cap is 256 MiB).
    audio_size = uploaded_file_size(audio_file)
    if not audio_size:
        return flask.jsonify({"error": "Audio file is empty"}), 400
    if audio_size > _MAX_TRANSCRIPTION_AUDIO_BYTES:
        size_mb = audio_size / 1024 / 1024
        return (
            flask.jsonify(
                {"error": (f"Audio file exceeds 25MB limit ({size_mb:.1f}MB)")}
            ),
            413,
        )

    audio_bytes = audio_file.read()

    requested_format = request.form.get("format")
    audio_format = (requested_format or "").strip().lower() or _guess_audio_format(
        audio_file.filename, audio_file.mimetype
    )
    if audio_format not in _SUPPORTED_TRANSCRIPTION_FORMATS:
        supported_formats = ", ".join(sorted(_SUPPORTED_TRANSCRIPTION_FORMATS))
        return (
            flask.jsonify(
                {
                    "error": (
                        "Unsupported audio format. "
                        f"Supported formats: {supported_formats}"
                    )
                }
            ),
            400,
        )

    requested_model = request.form.get("model")
    model = (requested_model or "").strip() or _DEFAULT_OPENROUTER_STT_MODEL

    language = (request.form.get("language") or "").strip().lower() or None
    if language and len(language) > 8:
        return flask.jsonify({"error": "language must be a short ISO code"}), 400

    try:
        result = _transcribe_audio_with_openrouter(
            audio_bytes=audio_bytes,
            audio_format=audio_format,
            model=model,
            language=language,
        )
    except ValueError as exc:
        return flask.jsonify({"error": str(exc)}), 503
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        logger.warning("OpenRouter STT request failed: %s %s", exc.code, detail)
        return (
            flask.jsonify(
                {
                    "error": (
                        f"OpenRouter STT request failed ({exc.code}): "
                        f"{detail or exc.reason}"
                    )
                }
            ),
            502,
        )
    except urllib.error.URLError as exc:
        logger.warning("OpenRouter STT network failure: %s", exc)
        return flask.jsonify(
            {"error": f"OpenRouter STT request failed: {exc.reason}"}
        ), 502

    text = result.get("text")
    if not isinstance(text, str):
        return flask.jsonify({"error": "OpenRouter STT response missing text"}), 502

    usage = result.get("usage")
    return flask.jsonify(
        {
            "text": text,
            "model": model,
            "usage": usage if isinstance(usage, dict) else None,
        }
    )


@v2_api.route("/api/v2/user/settings", methods=["GET"])
@require_auth
@api_doc(
    summary="Get current user settings",
    description=(
        "Return a read-only snapshot of the current user settings: which providers "
        "have API keys or OAuth tokens configured, and the active default model. "
        "Useful for settings UI and onboarding flows that need to reflect server-side "
        "state without keeping a local copy."
    ),
    responses={200: UserSettingsResponse},
    tags=["user"],
)
def api_user_settings():
    """Return the current user settings state."""
    available = list_available_providers()
    providers = [str(provider) for provider, _ in available]
    provider_sources = {
        str(provider): {
            "auth_source": auth_source,
            "effective_source": (
                "oauth"
                if auth_source == "oauth"
                else get_user_config_env_source(auth_source)
            ),
        }
        for provider, auth_source in available
    }
    default_model = get_default_model()
    config = Config()
    llm_proxy_configured = bool(
        config.get_env("LLM_PROXY_URL") and config.get_env("LLM_PROXY_API_KEY")
    )
    return flask.jsonify(
        {
            "providers_configured": providers,
            "provider_sources": provider_sources,
            "llm_proxy_configured": llm_proxy_configured,
            "default_model": default_model.full if default_model else None,
            "default_model_source": get_default_model_source(),
            "config_files": get_user_config_runtime_info(),
        }
    )


# In-memory conversations list cache.
# Caches the full list (no search, no detail) for _CONVERSATIONS_CACHE_TTL seconds.
# Invalidated on conversation create/update/delete via _invalidate_conversations_cache().
_CONVERSATIONS_CACHE_TTL = (
    30.0  # seconds — covers page navigation refresh within a session
)
_conversations_cache: list[ConversationMeta] | None = None
_conversations_cache_logs_dir: Path | None = None
_conversations_cache_time: float = 0.0
# False when there is no cached list, or not of all conversations.
_conversations_cache_complete: bool = False
# Guards the cache fields above so readers never see a torn (list, flag) pair
# and in-place updates never write back over a newer fill.
_conversations_cache_lock = threading.Lock()
# The list while it is only partly read, for requests that need its newest part.
# Replaced by ``_conversations_cache`` once complete. Guarded by the same lock.
# An invalidation drops it, and so does a save it has no entry for: only the
# current listing is published, so a scan older than a save never is.
_conversations_listing: ConversationListing | None = None


def _live_listing(logs_dir: Path) -> ConversationListing | None:
    """The partly read list if it can still be used. Call with the lock held."""
    listing = _conversations_listing
    if (
        listing is not None
        and listing.logs_dir == logs_dir
        and (time.monotonic() - listing.started) < _CONVERSATIONS_CACHE_TTL
    ):
        return listing
    return None


def _all_missing(_: list[ConversationMeta]) -> int:
    """For ``_cached_conversations``: read the list to its end."""
    return sys.maxsize


def _finish_listing_for_metrics() -> None:
    """Read a partly read list to its end in the background.

    The gauges count all conversations and messages, which no page request
    needs. Reading them is left to those who look at the metrics.
    """
    # One that is out of date counts too: it is then listed again. Scrapes may
    # be further apart than a listing lives.
    listing = _conversations_listing
    if listing is None or not listing.claim_finish():
        return

    def finish() -> None:
        try:
            _cached_conversations(_all_missing)
        except Exception:
            logger.warning("Could not count conversations for metrics", exc_info=True)
        finally:
            listing.release_finish()  # the next scrape tries again

    threading.Thread(target=finish, daemon=True).start()


def _search_source(logs_dir: Path, *, detail: bool) -> Iterable[ConversationMeta]:
    """Conversations for a list search: the cached list when it can serve it.

    A search with detail=false matches on name, id and last_message_preview,
    which the cached fast-scan entries already hold (in-place updates refresh
    them on every save). The web UI searches as the user types, so a warm cache
    saves one full rescan per query. A detail search, or a cache that is
    missing, stale, capped or for another logs dir, scans the logs as before.
    """
    if not detail:
        with _conversations_cache_lock:
            cached = _conversations_cache
            complete = _conversations_cache_complete
            cached_logs_dir = _conversations_cache_logs_dir
            cached_time = _conversations_cache_time
        if (
            cached is not None
            and complete
            and cached_logs_dir == logs_dir
            and (time.monotonic() - cached_time) < _CONVERSATIONS_CACHE_TTL
        ):
            return cached
        with _conversations_cache_lock:
            listing = _live_listing(logs_dir)
        if listing is not None:
            # A page of the list was read before: read the rest once, so that
            # the next letters of the search are answered from the cache.
            return _cached_conversations(_all_missing)
    return get_user_conversations(detail=detail)


def _invalidate_conversations_cache() -> None:
    """Invalidate the conversations list cache."""
    global \
        _conversations_cache, \
        _conversations_cache_logs_dir, \
        _conversations_cache_time, \
        _conversations_cache_complete, \
        _conversations_listing
    with _conversations_cache_lock:
        _conversations_listing = None
        _conversations_cache = None
        _conversations_cache_complete = False
        _conversations_cache_logs_dir = None
        _conversations_cache_time = 0.0


def _update_conversation_in_cache(conv_id: str) -> None:
    """Refresh one conversation in the list cache without a full rescan.

    When a message is appended to an existing conversation, we only need to
    update that conversation's entry (last_message_preview, messages count,
    modified time). This avoids the O(N_conversations) filesystem scan that a
    full cache invalidation would trigger on the next conversations-list GET.

    Falls back to full invalidation if:
    - The cache is already stale (TTL expired) — next GET will rebuild anyway.
    - The conversation no longer exists on disk (e.g., concurrent deletion).
    """
    global _conversations_cache, _conversations_listing
    # A fill that scanned before this save must not publish its list.
    with _conversations_cache_lock:
        listing = _conversations_listing
    if listing is not None:
        old = next((c for c in listing.snapshot()[0] if c.id == conv_id), None)
        new = old and get_conversation_meta_direct(
            conv_id, detail=False, logs_dir=listing.logs_dir
        )
        # Not read yet, or gone: the files have to be listed again.
        # Under the lock that publishes a complete listing: it is published with
        # the new entry, or before this, and then the cache is updated below.
        with _conversations_cache_lock:
            replaced = bool(old and new and listing.replace(old, new))
            if not replaced and _conversations_listing is listing:
                _conversations_listing = None
    # Snapshot once to avoid TOCTOU: a concurrent _invalidate_conversations_cache()
    # can set the global to None between our is-None guard and the any()/comprehension
    # reads, which would raise TypeError on iteration.
    cache = _conversations_cache
    if cache is None:
        return
    if (time.monotonic() - _conversations_cache_time) >= _CONVERSATIONS_CACHE_TTL:
        return  # already stale; next GET will trigger a full rebuild
    logs_dir = _conversations_cache_logs_dir
    updated = get_conversation_meta_direct(conv_id, detail=False, logs_dir=logs_dir)
    if updated is None:
        # Conversation not found — fall back to full invalidation so the
        # stale entry is removed on the next list request.
        _invalidate_conversations_cache()
        return
    stale_entry = next((c for c in cache if c.id == conv_id), None)
    if stale_entry is None:
        # Entry not in cached list (e.g., concurrent external filesystem write).
        # Fall back to full invalidation so the list gets rebuilt correctly.
        _invalidate_conversations_cache()
        return
    with _conversations_cache_lock:
        # Apply the update only where the entry it replaces is still cached.
        # Another conversation's in-place update may have swapped the list but
        # keeps this entry by identity, so the refresh still lands there. A
        # fill that landed meanwhile holds fresh entries: it began its scan
        # after its listing was dealt with above, so it already has this save and
        # its complete flag wins. An invalidation leaves no list to update.
        current = _conversations_cache
        if current is not None and any(c is stale_entry for c in current):
            _conversations_cache = sorted(
                (updated if c is stale_entry else c for c in current),
                key=lambda c: (c.modified, c.id),
                reverse=True,
            )
