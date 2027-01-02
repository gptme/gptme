"""
Common types and utilities for the gptme server API.
"""

import json
import logging
import os
import re
from collections.abc import Iterator
from copy import copy
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Literal, TypedDict

import flask
from typing_extensions import NotRequired
from werkzeug.datastructures import FileStorage

from .. import dirs
from ..config import (
    ChatConfig,
    Config,
    get_config,
    get_project_config,
    load_user_config,
    set_config,
)
from ..config.chat import require_workspace_exists
from ..config.models import MCP_SECRET_KEY_RE
from ..config.user import InvalidConfigError
from ..dirs import get_logs_dir
from ..logmanager import LogManager
from ..logmanager.locking import held_by_another_process
from ..message import Message
from ..util.clock import isoformat_with_offset
from ..util.conversation_ids import conversation_id_error
from ..util.uri import URI, is_uri

if TYPE_CHECKING:
    from ..tools import ToolUse

logger = logging.getLogger(__name__)

_MAX_ID_LENGTH = 255  # Linux NAME_MAX: 255 UTF-8 bytes for a single path component
_BRANCH_SUFFIX_LEN = len(
    ".jsonl"
)  # branches/{name}.jsonl on disk — suffix counts against NAME_MAX


# Sentinel substituted for secret values in config API responses.
_REDACT_SENTINEL = "***"

# env/header keys whose values are secrets in MCP server configs.
_MCP_SECRET_KEY_RE = MCP_SECRET_KEY_RE

# Line breaks inside a multi-line TOML string, while secrets are matched line by
# line. TOML allows neither of these two control characters in a file.
_FOLDED_BREAKS = {ord("\n"): "\x00", ord("\r"): "\x01"}
_TOML_STRING_OR_COMMENT_RE = re.compile(
    r'''"""(?:[^\\]|\\.)*?"""|\'{3}.*?\'{3}|"(?:[^"\\\n]|\\.)*"|'[^'\n]*'|#[^\n]*''',
    re.DOTALL,
)


def fold_multiline_strings(content: str) -> str:
    """Put every multi-line string of a TOML text on one line."""
    return _TOML_STRING_OR_COMMENT_RE.sub(
        lambda m: (
            m[0].translate(_FOLDED_BREAKS) if m[0].startswith(('"""', "'''")) else m[0]
        ),
        content,
    )


def unfold_multiline_strings(content: str) -> str:
    """Undo :func:`fold_multiline_strings`."""
    return content.replace("\x00", "\n").replace("\x01", "\r")


def _redact_mcp_secret_values(values: dict) -> dict:
    """Replace secret-looking env/header values with the redaction sentinel."""
    return {
        k: _REDACT_SENTINEL if _MCP_SECRET_KEY_RE.search(str(k)) else v
        for k, v in values.items()
    }


def _redact_conversation_config(config: dict) -> dict:
    """Redact secret MCP env/header values in a ``ChatConfig.to_dict()`` result.

    Conversation config may still hold an explicit or leftover ``[mcp]``
    block. Without this, the conversation config endpoints and
    ``config_changed`` events would return secrets that
    ``GET /api/v2/user/config/mcp`` masks.
    """
    mcp = config.get("mcp")
    if isinstance(mcp, dict):
        for srv in mcp.get("servers") or []:
            if not isinstance(srv, dict):
                continue
            for field_name in ("env", "headers"):
                if isinstance(srv.get(field_name), dict):
                    srv[field_name] = _redact_mcp_secret_values(srv[field_name])
    return config


def _inherited_mcp(workspace: Path | None) -> dict | None:
    """Effective user/project MCP state for a conversation without its own.

    Only names and switches are returned: clients show this read-only, so no
    command, env or header value needs to leave the server. ``None`` means the
    config could not be read; that must not fail a conversation config request.
    """
    try:
        mcp = Config(user=load_user_config(), project=get_project_config(workspace)).mcp
    except (OSError, ValueError) as error:
        logger.warning("Could not load inherited MCP config: %s", error)
        return None
    return {
        "enabled": mcp.enabled,
        "auto_start": mcp.auto_start,
        "servers": [{"name": srv.name, "enabled": srv.enabled} for srv in mcp.servers],
    }


def _execution_refused(
    chat_config: ChatConfig,
) -> tuple[flask.Response, int] | None:
    """Why this conversation must not generate or run tools now, if so.

    Recovery defaults may serve metadata, never generation or tool execution.
    Steps and tools load the log without its lock, so a conversation that a
    terminal has open would get two answers to one turn and could run the same
    tool call twice.
    """
    if chat_config._degraded or chat_config._logdir is None:
        return flask.jsonify(
            {
                "error": "Chat config is degraded or unreadable; repair config.toml before continuing"
            }
        ), 400
    if held_by_another_process(chat_config._logdir):
        return flask.jsonify(
            {
                "error": "This conversation is open in another gptme process, "
                "for example in a terminal. Close it there and try again."
            }
        ), 409
    return None


def _load_execution_config(logdir: Path) -> ChatConfig | tuple[flask.Response, int]:
    """Load saved config for execution, or say why it must not run now."""
    try:
        chat_config = ChatConfig.load_or_create(logdir)
    except InvalidConfigError as exc:
        return flask.jsonify({"error": str(exc)}), 400
    if error := _execution_refused(chat_config):
        return error
    return chat_config


def _step_config_error(chat_config: ChatConfig) -> tuple[flask.Response, int] | None:
    """Validate saved workspace, project config, and tools before spawning a step.

    Runs without MCP discovery so it is fast and safe to call under the
    conversation lock before reserving generation or discarding approvals.
    """
    try:
        require_workspace_exists(chat_config.workspace)
    except (FileNotFoundError, NotADirectoryError) as exc:
        return flask.jsonify({"error": str(exc)}), 400
    try:
        config = Config.from_workspace(workspace=chat_config.workspace)
    except InvalidConfigError as exc:
        return flask.jsonify({"error": str(exc)}), 400
    # The worker sets the conversation's config before importing tools, so a
    # custom tool reading get_config().chat or its saved [env] at import time
    # must see it here too.
    config.chat = chat_config
    previous = get_config()
    set_config(config)
    try:
        from ..tools import resolve_tool_allowlist_spec
        from ..tools._allowlist import (
            excludes_complete,
            is_tool_file_path,
            relative_spec_additions,
            relative_tool_selector,
        )
        from ..tools.base import load_from_file

        try:
            if spec := relative_tool_selector(chat_config.tools):
                # Check what init_tools() makes of a saved +x/-x selection. The
                # conversation's own config keeps the selection.
                chat_config = copy(chat_config)
                chat_config.tools, _ = resolve_tool_allowlist_spec(
                    spec,
                    interactive=chat_config.interactive,
                    include_mcp=False,
                    strict=False,
                )
                if (
                    not chat_config.interactive
                    and not excludes_complete(spec)
                    and "complete" not in chat_config.tools
                ):
                    chat_config.tools.append("complete")
                # init_tools() skips a tool the selector adds that cannot run
                # here by the names after the sign, not the raw "+x" entry.
                chat_config._saved_tools = relative_spec_additions(spec)
        except ValueError as exc:
            return flask.jsonify({"error": str(exc)}), 400
        if error := _unknown_tool_error(chat_config):
            return error

        for entry in chat_config.tools or []:
            if not is_tool_file_path(entry):
                continue
            try:
                load_from_file(Path(entry).expanduser())
            except ValueError as exc:
                return flask.jsonify({"error": str(exc)}), 400
            except Exception as exc:
                return flask.jsonify({"error": f"Failed to load tool: {exc}"}), 400
    finally:
        set_config(previous)
    return None


def _load_step_config(logdir: Path) -> ChatConfig | tuple[flask.Response, int]:
    """Load and pre-validate saved config for POST /step before reserving."""
    chat_config = _load_execution_config(logdir)
    if isinstance(chat_config, tuple):
        return chat_config
    if step_error := _step_config_error(chat_config):
        return step_error
    return chat_config


# Tools that, in text formats, run everything a confirm "edit" replaces from the
# content. Others read their command from args (```gh repo delete x``` keeps the
# whole command on the first line), so an edited content would be ignored. New
# tools stay off this list until someone has checked what they read.
_CONTENT_EDITABLE_TOOLS = frozenset(
    {"shell", "ipython", "tmux", "save", "append", "patch"}
)


def tool_edit_refusal(tooluse: "ToolUse") -> str | None:
    """Why a confirm "edit" cannot be applied to this call, or ``None`` if it can.

    An edit replaces only ``content``. Native tool calls keep their arguments in
    kwargs, and tools read kwargs before content; tools outside
    ``_CONTENT_EDITABLE_TOOLS`` may read args instead.
    """
    if tooluse.kwargs is not None:
        kind = "native tool calls"
    elif tooluse.tool not in _CONTENT_EDITABLE_TOOLS:
        kind = f"{tooluse.tool} calls"
    else:
        return None
    return f"edit is not supported for {kind}; skip the call instead"


def _tool_edit_error(tooluse: "ToolUse") -> tuple[flask.Response, int] | None:
    """Refuse an edit that would report success and then run the original call."""
    if (error := tool_edit_refusal(tooluse)) is None:
        return None
    return flask.jsonify({"error": error}), 400


def _init_request_tools(
    chat_config: ChatConfig, requested: list[str] | None = None
) -> tuple[flask.Response, int] | None:
    """Set this request thread's config and initialize its tool registry.

    ``requested`` is a tool list sent with the request, used instead of the
    conversation's own.

    A saved ``chat.tools`` entry naming an unknown tool is a client config
    error, reported as a 400 like the message route, not a 500.
    """
    from ..tools import clear_tools, init_tools
    from .session_models import SessionManager

    try:
        config = Config.from_workspace(workspace=chat_config.workspace)
    except InvalidConfigError as exc:
        return flask.jsonify({"error": str(exc)}), 400
    config.chat = chat_config
    set_config(config)
    clear_tools()
    try:
        if requested is not None:
            # A list sent with the request is never a saved one.
            init_tools(SessionManager.clamp_to_server_tools(requested), saved_tools=())
        elif SessionManager.restricts_tools():
            # Cut to --tools, the list no longer equals the saved one: name that.
            init_tools(
                SessionManager.clamp_to_server_tools(chat_config.tools),
                saved_tools=chat_config._saved_tools,
            )
        else:
            init_tools(chat_config.tools)
    except ValueError as exc:
        return flask.jsonify({"error": str(exc)}), 400
    except Exception as exc:
        # A saved file-path tool that fails to load (missing file, import
        # error) is also a client config error; PATCH reports it the same way.
        return flask.jsonify({"error": f"Failed to load tool: {exc}"}), 400
    return None


def _conversation_config_response(
    chat_config: ChatConfig, conversation_id: str | None = None
) -> dict:
    """Serialize a conversation config for API responses and events.

    Secrets are redacted. A conversation without a stored ``[mcp]`` follows the
    user/project config, so ``inherited_mcp`` reports what that resolves to.
    ``chat.workspace`` abbreviates the home directory as ``~``, so
    ``workspace_path`` carries the absolute path.
    """
    config = _redact_conversation_config(chat_config.to_dict())
    config["workspace_path"] = str(chat_config.workspace)
    config["title"] = {
        k: v for k, v in chat_config.title.to_dict().items() if k != "name"
    }
    if chat_config._degraded or chat_config._logdir is None:
        config["degraded"] = True
        config["degraded_reason"] = (
            "Saved chat config is read-only; repair config.toml before resuming "
            "or changing settings"
        )
    if conversation_id is None and chat_config._logdir is not None:
        conversation_id = Path(chat_config._logdir).name
    if conversation_id is not None and isinstance(config.get("chat"), dict):
        # Recovery configs deliberately lack _logdir to prevent destructive
        # saves. The grant must still be visible, including the Ask again UI.
        from .approval_policy import saved_approval_policy  # fmt: skip

        config["chat"]["approval_policy"] = saved_approval_policy(conversation_id)
    if chat_config.mcp is None:
        inherited = _inherited_mcp(chat_config.workspace)
        if inherited is not None:
            config["inherited_mcp"] = inherited
    return config


def _validate_conversation_id(
    conversation_id: str,
) -> tuple[flask.Response, int] | None:
    """Validate conversation_id to prevent path traversal attacks and OS errors.

    Returns None if valid, or (error_response, status_code) if invalid.

    The shared validator owns the exact filesystem-safety rules. This wrapper
    keeps the server API's historical response strings stable.
    """
    if error := conversation_id_error(conversation_id):
        if "too long" in error:
            return flask.jsonify({"error": "conversation_id too long"}), 400
        return flask.jsonify({"error": "Invalid conversation_id"}), 400
    return None


def _conversation_exists(conversation_id: str) -> bool:
    """Check whether a conversation's main transcript exists on disk."""
    return (dirs.get_logs_dir() / conversation_id / "conversation.jsonl").is_file()


def _latest_user_timestamp(conversation_id: str) -> str | None:
    """Return the ISO timestamp of the latest valid user message, or None.

    Scans ``conversation.jsonl`` backwards from the tail so SSE connects do not
    parse the entire transcript and all branches just to extract one timestamp.
    Falls back to ``LogManager.load`` only when an active compacted view marker
    is present.
    """
    logdir = dirs.get_logs_dir() / conversation_id
    if (logdir / "views" / ".current").is_file():
        from ..logmanager import LogManager

        manager = LogManager.load(conversation_id, lock=False)
        latest_user = next(
            (msg for msg in reversed(manager.log.messages) if msg.role == "user"),
            None,
        )
        return isoformat_with_offset(latest_user.timestamp) if latest_user else None

    from ..logmanager.conversations import _read_tail_lines
    from ..logmanager.manager import _parse_jsonl_message

    logfile = logdir / "conversation.jsonl"
    with open(logfile, "rb") as f:
        info = os.fstat(f.fileno())
        if info.st_size == 0:
            return None
        file_mtime = datetime.fromtimestamp(info.st_mtime, tz=timezone.utc)
        for raw_line in _read_tail_lines(f, info.st_size):
            # Fast byte pre-filter before UTF-8 decode and JSON parsing.
            if b'"user"' not in raw_line and b"\\u" not in raw_line:
                continue
            line = raw_line.decode("utf-8", errors="replace")
            msg = _parse_jsonl_message(line, logfile, file_mtime)
            if msg is not None and msg.role == "user":
                return isoformat_with_offset(msg.timestamp)
    return None


def _is_tool_file_entry(item: str) -> bool:
    """Mirror init_tools(): allowlist items that are file paths, not tool names."""
    return item.endswith(".py") or "/" in item or "\\" in item


def _is_glob(item: str) -> bool:
    return any(char in item for char in "*?[")


def _unknown_tool_error(
    chat_config: ChatConfig, *, fresh_workspace: bool = False
) -> tuple[flask.Response, int] | None:
    """Reject saved tools naming a tool that init_tools() cannot load.

    Checks the names init_tools() would, against the conversation's workspace
    config (project plugins), without registering tools, so create cannot save
    a conversation that every later /step and /rerun refuses. File paths are
    loaded at init time. MCP names (``server.tool``) and globs matching no
    built-in (``discord*``) need live discovery and are not checked here.

    ``fresh_workspace``: the conversation gets a new, empty workspace, so no
    project config applies whatever ``chat_config.workspace`` currently points at.
    """
    from ..tools import (
        UnknownToolError,
        get_available_tools,
        get_toolchain,
        unavailable_tools,
    )
    from ..tools._allowlist import (
        is_hint_pattern,
        is_tool_file_path,
        matching_allowlist_tools,
    )

    candidates = [t for t in chat_config.tools or [] if not is_tool_file_path(t)]
    if not candidates:
        return None
    previous = get_config()
    try:
        config = (
            Config(user=load_user_config(), project=None)
            if fresh_workspace
            else Config.from_workspace(workspace=chat_config.workspace)
        )
    except InvalidConfigError as exc:
        return flask.jsonify({"error": str(exc)}), 400
    config.chat = chat_config
    set_config(config)
    try:
        # Keep globs that match a built-in so dependency checks see the list
        # init_tools() passes (["hashline_edit", "read*"] must resolve "read");
        # drop only globs matching no built-in, which may match MCP tools.
        builtin = get_available_tools(include_mcp=False)
        # init_tools() skips saved tools that cannot run on this machine.
        skipped = unavailable_tools(chat_config._saved_tools, include_mcp=False)
        names = [
            t
            for t in candidates
            if t not in skipped
            and (
                is_hint_pattern(t)
                or not _is_glob(t)
                or matching_allowlist_tools(t, builtin)
            )
        ]
        if all(is_hint_pattern(t) for t in names):
            return None
        get_toolchain(names, include_mcp=False)
    except UnknownToolError as exc:
        return flask.jsonify({"error": str(exc)}), 400
    finally:
        set_config(previous)
    return None


def _server_tool_allowlist() -> list[str] | None:
    """The server's ``--tools`` allowlist, or None when unrestricted."""
    return flask.current_app.config.get("SERVER_TOOL_ALLOWLIST")


def _tools_unset(tools: list[str] | None) -> bool:
    """Whether a conversation's tools still need a default.

    On a restricted server only ``None`` means "omitted", so an explicit ``[]``
    stays "no tools"; unrestricted servers keep treating ``[]`` as omitted.
    """
    if _server_tool_allowlist() is None:
        return not tools
    return tools is None


def _configured_default_tools() -> list[str] | None:
    """The operator's ``TOOL_ALLOWLIST`` as a tool list, or None when it is unset.

    Takes the same syntax as the CLI (``a,b``, ``+a``, ``-a``, ``none``). Unlike
    the server's ``--tools`` this is only a default: a client may still pick any
    tool. Read from the environment and the user config, not from a project's:
    request threads are reused, so the current config can hold another
    conversation's project, and an entry may name a tool file to load.
    """
    from ..config.cli_setup import tools_from_setting
    from ..tools import get_toolchain

    config = Config(user=load_user_config(), project=None)
    value = config.get_env("TOOL_ALLOWLIST")
    if not value:
        return None
    # MCP tools join a new conversation only when they are named.
    return tools_from_setting(
        value, lambda: [t for t in get_toolchain(None, strict=False) if not t.is_mcp]
    )


def _default_conversation_tools() -> list[str]:
    """Tool names a new conversation gets when the client doesn't pick any.

    Honors the server's ``--tools`` selection, else the ``TOOL_ALLOWLIST``
    setting, including MCP tools named individually (not through
    presets/globs/hints); without either, every available non-MCP tool.
    File-path entries are kept verbatim (get_toolchain() skips them).
    """
    from ..tools import get_toolchain

    allowlist = _server_tool_allowlist()
    if allowlist is None:
        allowlist = _configured_default_tools()
    names = [
        t.name
        for t in get_toolchain(allowlist, strict=False)
        if not t.is_mcp or (allowlist is not None and t.name in allowlist)
    ]
    if allowlist:
        names += [a for a in allowlist if _is_tool_file_entry(a) and a not in names]
    return names


def _is_tool_pattern(entry: str) -> bool:
    """Whether an entry is a preset, glob, or hint pattern rather than a plain name."""
    from ..tools._allowlist import TOOL_PRESETS, is_hint_pattern

    return (
        entry in TOOL_PRESETS
        or is_hint_pattern(entry)
        or any(c in entry for c in "*?[")
    )


def _resolve_requested_tools(
    requested: list[str] | None,
) -> tuple[list[str] | None, list[str]]:
    """Resolve a requested tool selection against the server's ``--tools`` allowlist.

    Returns ``(normalized, forbidden)``:

    * ``normalized`` — the concrete tool list to save. Presets, globs, and hint
      patterns (``read-only``, ``read*``, ``hint:read-only``) are resolved to the
      tool names they currently match, so a saved selection can never widen later
      when a new matching tool becomes available. File-path entries and plain
      names that appear in the allowlist are kept verbatim. Entry order is
      preserved; duplicates are dropped.
    * ``forbidden`` — entries that grant a tool outside the allowlist, or that
      resolve to no tool at all (unknown/unavailable names, non-allowlisted file
      paths). Callers reject the request when this is non-empty.

    An unrestricted server (no allowlist) returns ``requested`` unchanged.
    """
    from ..tools import get_toolchain

    allowlist = _server_tool_allowlist()
    if allowlist is None or not requested:
        return requested, []

    allowed = {t.name for t in get_toolchain(allowlist, strict=False)}
    allowed.update(allowlist)

    normalized: list[str] = []
    forbidden: list[str] = []
    for entry in requested:
        if not _is_tool_pattern(entry) and entry in allowed:
            resolved = [entry]
        else:
            resolved = [t.name for t in get_toolchain([entry], strict=False)]
        if not resolved or not set(resolved) <= allowed:
            forbidden.append(entry)
            continue
        for name in resolved:
            if name not in normalized:
                normalized.append(name)
    return normalized, forbidden


def _validate_branch(branch: object) -> tuple[flask.Response, int] | None:
    """Validate branch name to prevent path traversal attacks and OS errors.

    Branch names are used to construct file paths like ``branches/{branch}.jsonl``,
    so they must not contain path separators or traversal sequences.

    The effective byte limit is ``NAME_MAX - len(".jsonl")`` because the on-disk
    filename is ``{branch}.jsonl``; a branch name filling all 255 bytes would
    produce a 261-byte filename, still triggering ``OSError: [Errno 36]``.

    Returns None if valid, or (error_response, status_code) if invalid.
    """
    if not isinstance(branch, str):
        return flask.jsonify({"error": "Invalid branch name"}), 400
    try:
        encoded = branch.encode()
    except UnicodeEncodeError:
        return flask.jsonify({"error": "Invalid branch name"}), 400
    if len(encoded) > _MAX_ID_LENGTH - _BRANCH_SUFFIX_LEN:
        return flask.jsonify({"error": "branch name too long"}), 400
    if "/" in branch or ".." in branch or "\\" in branch or "\x00" in branch:
        return flask.jsonify({"error": "Invalid branch name"}), 400
    return None


def _request_branch(req_json: dict) -> str | tuple[flask.Response, int]:
    """Return the request's ``branch``, defaulting to ``main``."""
    branch = req_json.get("branch", "main")
    if error := _validate_branch(branch):
        return error
    assert isinstance(branch, str)
    return branch


def _load_conversation(
    conversation_id: str, branch: str = "main"
) -> LogManager | tuple[flask.Response, int]:
    """Load a conversation log, or a 404 if the conversation or branch is missing."""
    try:
        return LogManager.load(conversation_id, branch=branch, lock=False)
    except FileNotFoundError:
        if branch != "main":
            return flask.jsonify({"error": f"Branch not found: {branch}"}), 404
        return flask.jsonify(
            {"error": f"Conversation not found: {conversation_id}"}
        ), 404


def _is_debug_errors_enabled() -> bool:
    """Check if detailed error messages should be shown.

    When GPTME_DEBUG_ERRORS is set to '1', 'true', or 'yes' (case-insensitive),
    detailed error messages with exception information will be returned to clients.
    This is useful for development, testing, CI, and staging environments.

    In production, this should be disabled (default) to prevent information leakage.
    """
    return os.environ.get("GPTME_DEBUG_ERRORS", "").lower() in ("1", "true", "yes")


def uploaded_file_size(file: FileStorage) -> int:
    """Size in bytes of an uploaded multipart part, without reading it.

    werkzeug spools parts over 500 kB to a temp file; ``file.read()`` would load
    the whole part into memory before any size limit could reject it.
    """
    stream = file.stream
    stream.seek(0, os.SEEK_END)
    size = stream.tell()
    stream.seek(0)
    return size


def server_error(error: Exception) -> tuple[flask.Response, int]:
    """Build a 500 response; callers log the traceback before returning it."""
    message = str(error) if _is_debug_errors_enabled() else "Internal server error"
    return flask.jsonify({"error": message}), 500


def _abs_to_rel_workspace(
    path: str | Path | URI, workspace: Path, logdir: Path | None = None
) -> str:
    """Convert an absolute path to a relative path.

    URIs are returned as-is since they are not workspace-relative.
    Files under workspace are returned relative to workspace.
    Files under logdir (e.g. attachments/) are returned relative to logdir.
    """
    # URIs should be returned as-is (they're not workspace-relative)
    if isinstance(path, URI) or (isinstance(path, str) and is_uri(path)):
        return str(path)

    path = Path(path).resolve()
    if path.is_relative_to(workspace):
        return str(path.relative_to(workspace))
    # For files outside workspace (e.g. logdir/attachments/), normalize against logdir
    if logdir is not None and path.is_relative_to(logdir):
        return str(path.relative_to(logdir))
    return str(path)


class MessageDict(TypedDict):
    """Message dictionary type."""

    role: str
    content: str
    timestamp: str
    files: NotRequired[list[str] | None]
    #: Content hash of each file as attached, keyed by its ``files`` entry. The
    #: bytes are served at ``files/<hash><suffix>`` under the conversation.
    file_hashes: NotRequired[dict[str, str]]
    hide: NotRequired[bool]
    call_id: NotRequired[str]
    metadata: NotRequired[dict]


class ToolUseDict(TypedDict):
    """Tool use dictionary type."""

    tool: str
    args: list[str] | None
    content: str | None
    kwargs: NotRequired[dict[str, str] | None]
    confirmation_header: NotRequired[str | None]
    # False when POST /tool/confirm would refuse action "edit" for this call.
    editable: NotRequired[bool]
    guardrail_warning: NotRequired[str | None]
    # What a save changes in the file that is there now, as a diff.
    diff: NotRequired[str]


# Event Type Definitions
# ---------------------


class BaseEvent(TypedDict):
    """Base event type with common fields."""

    type: Literal[
        "connected",
        "tool_state",
        "ping",
        "message_added",
        "generation_started",
        "generation_progress",
        "generation_retry",
        "generation_complete",
        "step_complete",
        "tool_pending",
        "tool_executing",
        "tool_output",
        "tool_complete",
        "elicit_pending",
        "interrupted",
        "error",
        "config_changed",
        "conversation_edited",
        "conversation_deleted",
        "watch_event",
    ]


class ConnectedEvent(BaseEvent):
    """Sent when a client connects to the event stream."""

    session_id: str
    generating: NotRequired[bool]
    latest_user_timestamp: NotRequired[str | None]
    pending_tools: NotRequired[list]
    executing_tools: NotRequired[list[str]]
    pending_elicitations: NotRequired[list["ElicitPendingEvent"]]


class ToolStateEvent(BaseEvent):
    """Authoritative approval snapshot delivered on the existing event stream."""

    generating: bool
    pending_tools: list
    executing_tools: NotRequired[list[str]]


class PingEvent(BaseEvent):
    """Periodic ping to keep connection alive."""


class MessageAddedEvent(BaseEvent):
    """
    Sent when a new message is added to the conversation, such as when a tool has output to display.

    Not used for streaming generated messages.
    """

    message: MessageDict
    #: The `client_id` the message was posted with, only for a posted message.
    client_id: NotRequired[str]


class GenerationStartedEvent(BaseEvent):
    """Sent when generation starts."""


class GenerationProgressEvent(BaseEvent):
    """Sent for each token during generation."""

    token: str


class GenerationRetryEvent(BaseEvent):
    """Sent when a model request failed and will be attempted again.

    Any text streamed by the failed attempt is discarded.
    """

    attempt: int
    max_attempts: int
    delay: float
    reason: str


class GenerationCompleteEvent(BaseEvent):
    """Sent when generation is complete."""

    message: MessageDict


class StepCompleteEvent(BaseEvent):
    """Sent after session.generating is set to False.

    Unlike generation_complete (which fires before finalizer work), this event
    fires only after the server's generating reservation has been fully released.
    Clients should gate queued-message flushes on this event rather than
    inferring state from generation_complete.
    """


class WatchEvent(BaseEvent):
    """Sent when watched asynchronous work has an update for a conversation."""

    kind: str
    status: str
    ref: str
    message: str


class ToolPendingEvent(BaseEvent):
    """Sent when a tool is detected and waiting for confirmation."""

    tool_id: str
    tooluse: ToolUseDict
    auto_confirm: bool


class ToolExecutingEvent(BaseEvent):
    """Sent when a tool is being executed."""

    tool_id: str


class ToolOutputEvent(BaseEvent):
    """Sent when a tool produces partial output during execution."""

    tool_id: str
    output: str


class ToolCompleteEvent(BaseEvent):
    """Sent when a tool has finished executing or was denied by policy."""

    tool_id: str
    duration_ms: float
    success: bool
    status: NotRequired[
        str
    ]  # completed, failed or denied; success stays backward-compatible


class FormFieldDict(TypedDict):
    """Form field dictionary type for elicitation."""

    name: str
    prompt: str
    type: str
    options: NotRequired[list[str] | None]
    required: NotRequired[bool]
    default: NotRequired[str | bool | int | float | None]


class ElicitPendingEvent(BaseEvent):
    """Sent when the agent requests structured user input (elicitation).

    Clients should display an appropriate input UI based on ``elicit_type``:
    - ``text``: Free-form text input
    - ``choice``: Single selection from ``options``
    - ``multi_choice``: Multiple selection from ``options``
    - ``secret``: Hidden input (password field)
    - ``confirmation``: Yes/no question
    - ``form``: Multiple fields (described in ``fields``)
    """

    elicit_id: str
    elicit_type: str
    prompt: str
    options: NotRequired[list[str]]
    fields: NotRequired[list[FormFieldDict]]
    default: NotRequired[str | bool | int | float]
    description: NotRequired[str]


class InterruptedEvent(BaseEvent):
    """Sent when generation is interrupted."""

    # The text the stopped reply had so far, as saved in the conversation.
    message: NotRequired[MessageDict]


class ErrorEvent(BaseEvent):
    """Sent when an error occurs.

    ``code`` is ``insufficient_quota`` when the provider account is out of
    credits; ``error`` is text for people and doesn't always say so.
    """

    error: str
    code: NotRequired[str]
    # The text the reply had before it broke off, as saved in the conversation.
    message: NotRequired[MessageDict]


class ConfigChangedEvent(BaseEvent):
    """Sent when the conversation config is updated."""

    config: dict
    changed_fields: list[str]


class ConversationEditedEvent(BaseEvent):
    """Sent when a message is edited (and optionally truncated)."""

    index: int
    truncated: bool
    log: list
    branches: dict


class ConversationDeletedEvent(BaseEvent):
    """Last event of a stream whose conversation was deleted."""


# Union type for all possible events
EventType = (
    ConnectedEvent
    | ToolStateEvent
    | PingEvent
    | MessageAddedEvent
    | GenerationStartedEvent
    | GenerationProgressEvent
    | GenerationRetryEvent
    | GenerationCompleteEvent
    | StepCompleteEvent
    | WatchEvent
    | ToolPendingEvent
    | ToolExecutingEvent
    | ToolOutputEvent
    | ToolCompleteEvent
    | ElicitPendingEvent
    | InterruptedEvent
    | ErrorEvent
    | ConfigChangedEvent
    | ConversationEditedEvent
    | ConversationDeletedEvent
)


def _deleted_notice(conversation_id: str) -> Iterator[str]:
    """Tell a stream that lost its session if the conversation was deleted.

    Deleting removes the sessions, so the news cannot travel as a session event.
    Without it the client reconnects to a 404 and never learns why.
    """
    if not (get_logs_dir() / conversation_id).exists():
        event: ConversationDeletedEvent = {"type": "conversation_deleted"}
        yield f"data: {json.dumps(event)}\n\n"


def client_file_hashes(
    file_hashes: dict[str, str], workspace: Path, logdir: Path | None = None
) -> dict[str, str]:
    """Re-key persisted (absolute path) attachment hashes like client ``files``."""
    return {
        _abs_to_rel_workspace(path, workspace, logdir): digest
        for path, digest in file_hashes.items()
    }


def msg2dict(msg: Message, workspace: Path, logdir: Path | None = None) -> MessageDict:
    """Convert a Message object to a dictionary."""
    result: MessageDict = {
        "role": msg.role,
        "content": msg.content,
        "timestamp": isoformat_with_offset(msg.timestamp),
    }
    if msg.files:
        result["files"] = [
            _abs_to_rel_workspace(f, workspace, logdir) for f in msg.files
        ]
    if msg.file_hashes:
        result["file_hashes"] = client_file_hashes(msg.file_hashes, workspace, logdir)
    if msg.hide:
        result["hide"] = True
    if msg.call_id:
        result["call_id"] = msg.call_id
    if msg.metadata:
        result["metadata"] = dict(msg.metadata)
    return result
