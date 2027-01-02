"""ACP Agent implementation for gptme.

This module implements the Agent Client Protocol, allowing gptme to be used
as a coding agent from any ACP-compatible editor (Zed, JetBrains, etc.).
"""

from __future__ import annotations

import asyncio
import contextvars
import logging
import os
import re
import threading
import time
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from functools import partial
from itertools import islice
from pathlib import Path
from typing import TYPE_CHECKING, Any
from weakref import WeakValueDictionary

from ..config import ChatConfig, MCPServerConfig, get_config, get_project_config
from ..config.chat import declared_run_kind
from ..config.env_table import env_table_get
from ..constants import INTERRUPT_CONTENT, MAX_STEPS_STOP_PREFIX
from ..dirs import get_logs_dir
from ..hooks import HookType, register_hook
from ..hooks.cli_confirm import _get_lang_for_tool
from ..hooks.confirm import ConfirmationResult
from ..hooks.guardrails import (
    _FILE_PATH_TOOLS,
    _file_tool_paths,
    guardrail_warning,
)
from ..hooks.registry import HookRegistry, get_registry, set_registry
from ..hooks.types import emit_turn_blocked
from ..init import init, with_context_length
from ..llm.models import get_default_model, get_model, set_default_model
from ..logmanager import LogManager, get_conversations
from ..model_attestation import record_runtime_selection
from ..profiles import is_read_only_profile
from ..prompts import get_prompt, prompt_tools
from ..session import SessionRegistry
from ..tools import (
    ToolUse,
    get_tools,
    restrict_tools_for_read_only,
    set_read_only_session,
    set_tools,
    with_direct_function_calls,
)
from ..tools.base import ToolFormat, ToolSpec, set_tool_format
from ..tools.mcp_adapter import create_mcp_tools
from ..util.auto_naming import generate_conversation_id
from ..util.context import md_codeblock
from ..util.install import get_extras_install_command
from ..util.interrupt import ToolInterrupt
from ..util.terminal import show_terminal_controls
from ..util.turn_state import mid_turn_hook_msg
from ..util.unrun_results import correction_after_step
from . import reopen
from .adapter import (
    acp_content_to_gptme_message,
    gptme_message_to_acp_content,
    text_block,
    update_agent_message,
    update_available_commands,
)
from .tool_format import (
    NativeCallText,
    call_body,
    prompted_tool_format,
    resolve_tool_format,
    visible_text,
    with_host_tools,
)
from .types import (
    PermissionKind,
    PermissionOption,
    ToolCall,
    ToolCallStatus,
    ToolKind,
    gptme_tool_to_acp_kind,
)

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Coroutine, Iterable

    from ..message import Message

logger = logging.getLogger(__name__)

# How long a tool waits for the client to answer a permission request.
_PERMISSION_TIMEOUT_S = 60.0


@dataclass
class _AcpTurn:
    """What the TOOL_CONFIRM hook needs to ask the client about a call."""

    agent: GptmeAgent
    session_id: str
    loop: asyncio.AbstractEventLoop
    # Calls reported for the current step: (parsed ToolUse, ACP tool call id).
    calls: list[tuple[ToolUse, str]] = field(default_factory=list)
    # Set by session/cancel; the worker thread checks it at every token, tool
    # call, confirmation and step boundary.
    cancelled: threading.Event = field(default_factory=threading.Event)
    # Resolved on the event loop by session/cancel, so prompt() can answer
    # without waiting for the worker to reach its next checkpoint.
    cancel_waiter: asyncio.Future[None] | None = None
    # Messages yielded so far, republished (never mutated) by the worker after
    # each message, so cancellation between tools preserves their results.
    completed: list[Message] = field(default_factory=list)
    # Open while the worker runs a tool, so that Stop ends the tool as well.
    tool: ToolInterrupt = field(default_factory=ToolInterrupt)
    # While hooks run that write to the log themselves. Nobody else may write then.
    hooks_write_log: bool = False

    def cancel(self) -> None:
        self.cancelled.set()
        self.tool.interrupt()
        if self.cancel_waiter is not None and not self.cancel_waiter.done():
            self.cancel_waiter.set_result(None)

    def raise_if_cancelled(self) -> None:
        """Worker-thread checkpoint: abort the turn once Stop has arrived."""
        if self.cancelled.is_set():
            raise _TurnCancelled

    async def send_unless_cancelled(self, send: Callable[[], Awaitable[Any]]) -> Any:
        """Start a queued client send, unless Stop arrived first.

        cancel() runs on the event loop, so only a check made there, right
        before the send starts, cannot race it. Returns None if not sent.
        """
        if self.cancelled.is_set():
            return None
        return await send()


class _TurnCancelled(BaseException):
    """Raised in the worker thread to abort a cancelled ACP prompt turn.

    A BaseException so provider retry/recovery wrappers that catch Exception
    cannot swallow it and keep generating.
    """


# How long prompt() waits, after session/cancel, for the worker to stop at a
# checkpoint and hand back its partial output before answering "cancelled".
_CANCEL_GRACE_S = 1.0
_REPLAY_SEND_TIMEOUT_S = 5.0

# Seconds between two sends of streamed text.
_FLUSH_INTERVAL_S = 0.1

# How long an update still being written when Stop arrives keeps its session
# from being reopened. A client that stopped reading may never finish the write.
_CANCELLED_SEND_DRAIN_S = 5.0


# Set for the duration of an ACP prompt turn; the hook registry is
# process-global, so this is how a confirmation finds its session.
_acp_turn: contextvars.ContextVar[_AcpTurn | None] = contextvars.ContextVar(
    "acp_turn", default=None
)


def _acp_confirm_hook(
    tool_use: ToolUse,
    preview: str | None = None,
    workspace: Path | None = None,
) -> ConfirmationResult | None:
    """TOOL_CONFIRM hook: ask the ACP client before a tool runs."""
    turn = _acp_turn.get()
    if turn is None:
        return None  # Not an ACP turn: leave it to other hooks or the default.
    return turn.agent._confirm_tool_use(turn, tool_use, preview)


def _permission_policy_key(tool_call: ToolCall) -> str:
    """What an "always" answer to this call is remembered for.

    Tools of one kind share the answer. OTHER is not a kind of its own: it holds
    every tool that fits nowhere else, MCP tools included, so there the answer
    counts for the tool that was asked about.
    """
    if tool_call.kind is not ToolKind.OTHER:
        return tool_call.kind.value
    tool = (tool_call.raw_input or {}).get("tool") or tool_call.title
    return f"{ToolKind.OTHER.value}:{tool}"


def _permission_content(
    tool_use: ToolUse, preview: str | None, warning: str | None
) -> list[dict[str, Any]]:
    """What the client should show with the question: what will run, then the warning.

    Editors don't have to show ``rawInput``: Zed leaves it out for commands and
    edits, and then only the title ("Executing shell") says what is approved.
    """
    parts = []
    if tool_use.confirmation_question:
        parts.append(tool_use.confirmation_question)
    # The model chooses the paths, so none of them may pass for text around the call.
    details = []
    if tool_use.tool in _FILE_PATH_TOOLS:
        details = [path.replace("\n", "\\n") for path in _file_tool_paths(tool_use)]
    if tool_use.confirmation_header:
        details.append(tool_use.confirmation_header)
    if details:
        text = show_terminal_controls("\n".join(details))
        parts.append(md_codeblock("text", text))
    if body := preview or tool_use.preview_content:
        lang = _get_lang_for_tool(tool_use.tool, body)
        parts.append(md_codeblock(lang, show_terminal_controls(body)))
    # Last: an editor scrolls to the buttons, past the start of a long command.
    if warning:
        # It quotes paths: as Markdown, or on a line of their own, those could
        # speak in gptme's name.
        text = show_terminal_controls(warning).replace("\n", "\\n")
        text = re.sub(r"([\\`*_\[\]<>!#|~])", r"\\\1", text)
        parts.append(f"Warning: {text}")
    return [
        {"type": "content", "content": {"type": "text", "text": part}} for part in parts
    ]


def _host_tool_prompt(
    tools: list[ToolSpec], tool_format: ToolFormat, model: str | None
) -> list[Message]:
    """Describe tools the client supplied to a chat whose prompt predates them."""
    return [
        msg.replace(hide=True)
        for msg in prompt_tools(tools=tools, tool_format=tool_format, model=model)
    ]


def _call_code(tool_use: ToolUse) -> str:
    """The code a reported call runs, whether in its body or a native kwarg."""
    code = tool_use.content
    if code is None:
        kwargs = tool_use.kwargs or {}
        code = kwargs.get("code") or kwargs.get("command") or ""
    return code.strip()


# Bound for closing one host-supplied MCP client during cancel/shutdown.
# MCPClient.close() also interrupts in-flight calls; this is the ACP-side cap
# so a stuck close cannot block session cancellation indefinitely.
_MCP_CLIENT_CLOSE_TIMEOUT_S = 5.0

# Lazy imports to avoid dependency issues when acp is not installed
Agent: type | None = None
AuthMethodAgent: type | None = None
Implementation: type | None = None
InitializeResponse: type | None = None
NewSessionResponse: type | None = None
PromptResponse: type | None = None
Client: type | None = None


def _command_output(captured: Any, response_msgs: list[Message]) -> str:
    """What a slash command printed and yielded, as one text for the editor.

    Hidden messages are for the model: /model yields a whole new system prompt.
    """
    parts: list[str] = []
    stdout_output = captured.getvalue()
    if stdout_output:
        # Wrap multi-line stdout in a code block to preserve formatting
        # (e.g. /help, /tools output rendered as Markdown in ACP panels)
        text = stdout_output.rstrip()
        if "\n" in text:
            text = md_codeblock("", text)
        parts.append(text)
    parts.extend(m.content for m in response_msgs if m.content and not m.hide)
    return "\n".join(parts)


def _check_acp_import(cls: type | None, name: str) -> type:
    """Verify a lazy-imported ACP class is available.

    Uses explicit check instead of assert, which can be disabled with python -O.
    See also: server/api_v2.py for the same pattern.
    """
    if cls is None:
        raise RuntimeError(
            f"ACP class {name} not imported; is the 'acp' package installed?"
        )
    return cls


def _import_acp() -> bool:
    """Import ACP modules lazily."""
    global \
        Agent, \
        AuthMethodAgent, \
        Implementation, \
        InitializeResponse, \
        NewSessionResponse, \
        PromptResponse, \
        Client
    try:
        from acp import (
            Agent as _Agent,
        )
        from acp import (
            InitializeResponse as _InitializeResponse,
        )
        from acp import (
            NewSessionResponse as _NewSessionResponse,
        )
        from acp import (
            PromptResponse as _PromptResponse,
        )
        from acp.interfaces import Client as _Client
        from acp.schema import (
            Implementation as _Implementation,
        )

        Agent = _Agent
        Implementation = _Implementation
        InitializeResponse = _InitializeResponse
        NewSessionResponse = _NewSessionResponse
        PromptResponse = _PromptResponse
        Client = _Client

        # AuthMethodAgent was added in a later release; degrade gracefully if absent
        try:
            from acp.schema import AuthMethodAgent as _AuthMethodAgent

            AuthMethodAgent = _AuthMethodAgent
        except ImportError:
            pass

        return True
    except ImportError:
        return False


def _agent_info() -> Any:
    """Build the agentInfo for InitializeResponse."""
    _Impl = _check_acp_import(Implementation, "Implementation")
    try:
        from importlib.metadata import version

        gptme_version = version("gptme")
    except Exception:
        gptme_version = "unknown"
    return _Impl(name="gptme", title="gptme ACP Agent", version=gptme_version)


def _agent_capabilities() -> Any:
    """Build the agentCapabilities for InitializeResponse.

    ``load_session`` tells clients they may resume a conversation with
    ``session/load``, and ``session_capabilities.list`` that ``session/list``
    finds the conversations to resume; clients call neither unless advertised.
    """
    from acp.schema import AgentCapabilities

    try:
        from acp.schema import SessionCapabilities, SessionListCapabilities
    except ImportError:
        # Older SDKs predate session capabilities; loadSession still works.
        return AgentCapabilities(load_session=True)
    return AgentCapabilities(
        load_session=True,
        session_capabilities=SessionCapabilities(list=SessionListCapabilities()),
    )


def _auth_methods() -> list:
    """Build the authMethods for InitializeResponse.

    gptme uses API keys (ANTHROPIC_API_KEY, OPENAI_API_KEY, etc.) configured
    as environment variables or in ~/.config/gptme/config.local.toml before launch.
    Returns an empty list on ACP releases that pre-date the AuthMethodAgent schema.
    """
    if AuthMethodAgent is None:
        return []
    return [
        AuthMethodAgent(
            id="api-key",
            name="API Key",
            description=(
                "Set your LLM provider API key as an environment variable "
                "(e.g. ANTHROPIC_API_KEY or OPENAI_API_KEY) before running gptme, "
                "or add it to ~/.config/gptme/config.local.toml (not config.toml, "
                "which may be version-controlled)."
            ),
        )
    ]


def _descriptor_value(descriptor: Any, name: str) -> Any:
    """Read one ACP descriptor field from a Pydantic model or mapping."""
    if isinstance(descriptor, dict):
        return descriptor.get(name)
    return getattr(descriptor, name, None)


def _name_value_pairs(values: Any, field: str) -> dict[str, str]:
    """Convert ACP environment/header entries into gptme's mapping shape."""
    if values is None:
        return {}
    if not isinstance(values, list):
        raise ValueError(f"ACP MCP server {field} must be a list")
    result: dict[str, str] = {}
    for item in values:
        name = _descriptor_value(item, "name")
        value = _descriptor_value(item, "value")
        if not isinstance(name, str) or not name or not isinstance(value, str):
            raise ValueError(
                f"ACP MCP server {field} entries require string name/value"
            )
        if name in result:
            raise ValueError(f"Duplicate ACP MCP server {field} name: {name!r}")
        result[name] = value
    return result


def _mcp_server_configs(descriptors: list[Any]) -> list[MCPServerConfig]:
    """Convert supported ACP MCP descriptors into gptme server configs."""
    configs: list[MCPServerConfig] = []
    names: set[str] = set()
    for descriptor in descriptors:
        name = _descriptor_value(descriptor, "name")
        if not isinstance(name, str) or not name:
            raise ValueError("Malformed ACP MCP server descriptor: missing name")
        if name in names:
            raise ValueError(f"Duplicate ACP MCP server name: {name!r}")
        names.add(name)

        transport = _descriptor_value(descriptor, "type")
        command = _descriptor_value(descriptor, "command")
        url = _descriptor_value(descriptor, "url")
        if transport == "sse":
            raise ValueError(f"ACP MCP server {name!r} uses unsupported SSE transport")
        if transport == "acp":
            raise ValueError(f"ACP MCP server {name!r} uses unsupported ACP transport")
        if transport == "http":
            if not isinstance(url, str) or not url.startswith(("http://", "https://")):
                raise ValueError(
                    f"Malformed ACP MCP server descriptor for {name!r}: invalid URL"
                )
            configs.append(
                MCPServerConfig(
                    name=name,
                    url=url,
                    headers=_name_value_pairs(
                        _descriptor_value(descriptor, "headers"), "headers"
                    ),
                )
            )
            continue
        if transport is not None:
            raise ValueError(
                f"ACP MCP server {name!r} uses unsupported {transport!r} transport"
            )
        if not isinstance(command, str) or not Path(command).is_absolute():
            raise ValueError(
                f"Malformed ACP MCP server descriptor for {name!r}: "
                "stdio command must be absolute"
            )
        args = _descriptor_value(descriptor, "args")
        if not isinstance(args, list) or not all(isinstance(arg, str) for arg in args):
            raise ValueError(
                f"Malformed ACP MCP server descriptor for {name!r}: args must be strings"
            )
        configs.append(
            MCPServerConfig(
                name=name,
                command=command,
                args=list(args),
                env=_name_value_pairs(_descriptor_value(descriptor, "env"), "env"),
            )
        )
    return configs


class GptmeAgent:
    """ACP-compatible agent wrapping gptme functionality.

    This agent responds to prompts from ACP-compatible clients (like Zed)
    and executes them using gptme's chat infrastructure.
    """

    def __init__(self) -> None:
        """Initialize the gptme agent."""
        self._conn: Any = None
        self._registry = SessionRegistry()
        self._initialized = False
        self._init_error: str | None = None
        self._model: str | None = None
        self._tools: list[Any] | None = None
        # Per-session model overrides (populated from per-project gptme.toml)
        self._session_models: dict[str, str | None] = {}
        self._last_chunk_role: dict[str, str] = {}
        # ACP host-supplied tools and their owned MCP clients. Host definitions
        # never enter persistent config or the process-global MCP registries.
        self._session_tools: dict[str, list[Any]] = {}
        # Loaded conversations whose saved agent profile is read-only.
        self._read_only_sessions: set[str] = set()
        self._session_tool_prompts: dict[str, list[Message]] = {}
        self._active_commands: set[str] = set()
        self._session_mcp_clients: dict[str, dict[str, Any]] = {}
        # Serialize disk restore and replay for overlapping loads of the same id.
        # Holders and waiters retain their lock; idle session IDs need no entry.
        self._session_load_locks: WeakValueDictionary[str, asyncio.Lock] = (
            WeakValueDictionary()
        )
        # Per-session mode (default: "default", can be "auto" for no-confirm)
        self._session_modes: dict[str, str] = {}
        # Phase 2: Track active tool calls per session
        self._tool_calls: dict[str, dict[str, ToolCall]] = {}
        # The hook registry is a ContextVar and every ACP request runs in its
        # own task, so hooks registered in initialize() would otherwise be
        # invisible to prompt turns. Captured there, installed per turn.
        self._hook_registry: HookRegistry | None = None
        # Phase 2: Permission policies per session (allow_always, reject_always)
        self._permission_policies: dict[str, dict[str, str]] = {}
        # Track sessions where AvailableCommandsUpdate was successfully sent.
        # Used to deduplicate sends between _send_session_open_notifications()
        # and the prompt() fallback (in case the deferred notification races
        # with an early first prompt).
        self._session_commands_advertised: set[str] = set()
        # Background tasks that must be kept alive until completion.
        # Without storing references, asyncio.create_task() returns tasks that
        # can be garbage-collected and silently cancelled before finishing.
        self._background_tasks: set[asyncio.Task[None]] = set()
        # The in-flight prompt turn per session, so session/cancel can stop it.
        self._active_turns: dict[str, _AcpTurn] = {}
        # A cancelled prompt can answer before its worker or MCP cleanup ends.
        # Do not reload another LogManager/session until both owners finish.
        self._draining_sessions: set[str] = set()
        self._closing_sessions: set[str] = set()
        # The client's MCP servers per session, and what stopped sessions need
        # to continue with the next prompt (see reopen.py).
        self._session_mcp_servers: dict[str, list[Any] | None] = {}
        self._stopped_sessions: dict[str, reopen.StoppedSession] = {}

    def _use_model(self, model: str) -> None:
        """Make ``model`` the default of this task, as each request runs in its own."""
        set_default_model(with_context_length(get_model(model)))

    def _session_is_finishing(self, session_id: str) -> bool:
        """Whether a cancelled conversation still has a writer or cleanup owner."""
        turn = self._active_turns.get(session_id)
        return (
            (turn is not None and turn.cancelled.is_set())
            or session_id in self._draining_sessions
            or session_id in self._closing_sessions
        )

    def on_connect(self, conn: Any) -> None:
        """Called when a client connects.

        Args:
            conn: The client connection for sending notifications.
        """
        self._conn = conn

    def _create_background_task(
        self, coro: Coroutine[Any, Any, None]
    ) -> asyncio.Task[None]:
        """Create a background task with a stored reference to prevent GC cancellation."""
        task = asyncio.create_task(coro)
        self._background_tasks.add(task)
        task.add_done_callback(self._background_tasks.discard)
        return task

    # Phase 2: Tool call methods

    async def _report_tool_call(
        self,
        session_id: str,
        tool_call: ToolCall,
    ) -> None:
        """Report a tool call to the client via session/update.

        Args:
            session_id: The session ID
            tool_call: The tool call to report
        """
        if not self._conn:
            logger.warning("No connection to report tool call")
            return

        # Store tool call
        if session_id not in self._tool_calls:
            self._tool_calls[session_id] = {}
        self._tool_calls[session_id][tool_call.tool_call_id] = tool_call

        await self._conn.session_update(
            session_id=session_id,
            update=tool_call.to_dict(),
            source="gptme",
        )

    async def _update_tool_call(
        self,
        session_id: str,
        tool_call_id: str,
        status: ToolCallStatus,
        content: list[dict[str, Any]] | None = None,
    ) -> None:
        """Update a tool call status via session/update.

        Args:
            session_id: The session ID
            tool_call_id: The tool call ID to update
            status: New status
            content: Optional content to add
        """
        if not self._conn:
            return

        # Capture the owning session map before awaiting transport. A cancelled
        # send can finish after a replacement session has reused this id.
        calls = self._tool_calls.get(session_id, {})
        tc = calls.get(tool_call_id)
        if tc is not None:
            tc.status = status
            if content:
                tc.content = content

        update: dict[str, Any] = {
            "sessionUpdate": "tool_call_update",
            "toolCallId": tool_call_id,
            "status": status.value,
        }
        if content:
            update["content"] = content

        await self._conn.session_update(
            session_id=session_id,
            update=update,
            source="gptme",
        )
        # Terminal entries are retained until delivery succeeds. A failed send
        # leaves the intended outcome available for the end-of-turn retry.
        if status in (ToolCallStatus.COMPLETED, ToolCallStatus.FAILED):
            if tc is not None and calls.get(tool_call_id) is tc:
                calls.pop(tool_call_id)

    async def _request_tool_permission(
        self,
        session_id: str,
        tool_call: ToolCall,
    ) -> bool:
        """Request permission to execute a tool call.

        Args:
            session_id: The session ID
            tool_call: The tool call requiring permission

        Returns:
            True if permission granted, False otherwise
        """
        if not self._conn:
            # No connection - auto-allow for backward compatibility
            return True

        # In "auto" mode, skip permission prompts (like --no-confirm)
        if self._session_modes.get(session_id) == "auto":
            logger.debug(
                f"Auto-approving {tool_call.kind.value} in auto mode "
                f"(session={session_id})"
            )
            return True

        # Check cached permission policies
        policy_key = _permission_policy_key(tool_call)
        if policy := self._permission_policies.get(session_id, {}).get(policy_key):
            return policy == "allow"

        # Capture the turn before awaiting: cancel() may remove its registry
        # entry while a ready permission answer is still queued on the loop.
        turn = self._active_turns.get(session_id)

        # Only now do we know the client will actually be asked: auto mode and
        # cached policies returned above without prompting. Notify out-of-band
        # sinks that the agent is about to block on the human.
        tool_name = (
            tool_call.raw_input.get("tool") if tool_call.raw_input else None
        ) or tool_call.kind.value
        emit_turn_blocked(
            "confirmation",
            f"Approve {tool_name} execution",
            tool=str(tool_name),
        )

        # Request permission from client
        try:
            options = [
                PermissionOption(
                    option_id="allow-once",
                    name="Allow once",
                    kind=PermissionKind.ALLOW_ONCE,
                ),
                PermissionOption(
                    option_id="allow-always",
                    name="Allow always",
                    kind=PermissionKind.ALLOW_ALWAYS,
                ),
                PermissionOption(
                    option_id="reject-once",
                    name="Reject",
                    kind=PermissionKind.REJECT_ONCE,
                ),
                PermissionOption(
                    option_id="reject-always",
                    name="Reject always",
                    kind=PermissionKind.REJECT_ALWAYS,
                ),
            ]

            result = await self._conn.request_permission(
                session_id=session_id,
                tool_call={
                    "toolCallId": tool_call.tool_call_id,
                    "title": tool_call.title,
                    "rawInput": tool_call.raw_input,
                    **({"content": tool_call.content} if tool_call.content else {}),
                },
                options=[opt.to_dict() for opt in options],
            )

            if turn is not None and turn.cancelled.is_set():
                return False
            outcome = result.outcome
            if outcome.outcome == "cancelled":
                return False

            option_id = outcome.option_id

            # Cache always policies
            if option_id in ("allow-always", "reject-always"):
                policies = self._permission_policies.setdefault(session_id, {})
                policies[policy_key] = (
                    "allow" if option_id == "allow-always" else "reject"
                )
                return option_id == "allow-always"
            return option_id == "allow-once"

        except Exception as e:
            logger.warning("Permission request failed: %s, denying for safety", e)
            return False

    def _confirm_tool_use(
        self, turn: _AcpTurn, tool_use: ToolUse, preview: str | None = None
    ) -> ConfirmationResult:
        """Ask the client whether a call may run (called from the executor thread).

        Reuses the tool call already reported for this step, so the client sees
        one call that is either allowed or ends FAILED.
        """
        if turn.cancelled.is_set():
            return ConfirmationResult.skip("Cancelled by the ACP client")
        session_id = turn.session_id
        tool_call_id = next(
            (call_id for parsed, call_id in turn.calls if parsed == tool_use), None
        )
        if tool_call_id is None and tool_use.content:
            # A registered helper call asks under its owning tool (e.g. ipython
            # running ``view_image(...)`` confirms as ``vision``); the code is the
            # same, so tie the confirmation to the call that is running it. Each
            # call is reported right before it runs, so the latest match is the
            # running one: an earlier call with the same code has already run.
            # Compare the code the tool executes: execute_python strips it, and
            # native tool calls carry it in kwargs with no content.
            code = tool_use.content.strip()
            tool_call_id = next(
                (
                    call_id
                    for parsed, call_id in reversed(turn.calls)
                    if _call_code(parsed) == code
                ),
                None,
            )
        tool_call = (
            self._tool_calls.get(session_id, {}).get(tool_call_id)
            if tool_call_id
            else None
        )

        async def send_until_cancelled(start: Callable[[], Awaitable[Any]]) -> Any:
            request = asyncio.create_task(turn.send_unless_cancelled(start))
            try:
                if turn.cancelled.is_set():
                    return False
                if turn.cancel_waiter is None:
                    return await request
                await asyncio.wait(
                    {request, turn.cancel_waiter},
                    return_when=asyncio.FIRST_COMPLETED,
                )
                if turn.cancelled.is_set():
                    return False
                return request.result()
            finally:
                # Cancel only this request, never the turn's shared waiter.
                # This also prevents a late allow-always from caching a policy.
                request.cancel()
                await asyncio.gather(request, return_exceptions=True)

        def send(start: Callable[[], Awaitable[Any]], timeout: float) -> Any:
            future = asyncio.run_coroutine_threadsafe(
                send_until_cancelled(start), turn.loop
            )
            try:
                return future.result(timeout=timeout)
            finally:
                # A late client answer must not act after we decided.
                future.cancel()

        if tool_call is None:
            # Not reported by this step (e.g. a confirmation from a nested
            # call): report it now so the permission request has a call to name.
            tool_call = ToolCall(
                tool_call_id=ToolCall.generate_id(),
                title=f"Executing {tool_use.tool}",
                kind=gptme_tool_to_acp_kind(tool_use.tool),
                status=ToolCallStatus.IN_PROGRESS,
                raw_input={
                    "tool": tool_use.tool,
                    "preview": (tool_use.content or "")[:100],
                },
            )
            try:
                send(partial(self._report_tool_call, session_id, tool_call), 5.0)
            except Exception:
                logger.debug("Failed to report tool call", exc_info=True)

        # A progress preview can omit the target and truncate the command.
        # Show the actual operation being confirmed, including nested calls.
        warning = guardrail_warning(tool_use)
        tool_call = replace(
            tool_call,
            # Clients can merge permission requests into the original card.
            # Keep its title stable and include the question with the inputs.
            raw_input={
                # First, for clients that show the inputs from the top.
                **({"warning": warning} if warning else {}),
                "tool": tool_use.tool,
                "question": tool_use.confirmation_question,
                "args": tool_use.args,
                "kwargs": tool_use.kwargs,
                "content": tool_use.content,
                "header": tool_use.confirmation_header,
            },
            content=_permission_content(tool_use, preview, warning),
        )
        try:
            allowed = send(
                partial(self._request_tool_permission, session_id, tool_call),
                _PERMISSION_TIMEOUT_S,
            )
            reason = "Permission denied by the ACP client"
        except Exception as e:
            logger.warning("Tool permission check failed: %r, denying for safety", e)
            allowed = False
            reason = "Permission request to the ACP client failed or timed out"

        if turn.cancelled.is_set():
            # The turn was cancelled while the client was asked: a late
            # "allow" must not run the call.
            return ConfirmationResult.skip("Cancelled by the ACP client")
        if allowed:
            return ConfirmationResult.confirm()
        try:
            send(
                partial(
                    self._update_tool_call,
                    session_id,
                    tool_call.tool_call_id,
                    ToolCallStatus.FAILED,
                    content=[
                        {"type": "content", "content": {"type": "text", "text": reason}}
                    ],
                ),
                5.0,
            )
        except Exception:
            logger.debug("Failed to report denied tool call", exc_info=True)
        return ConfirmationResult.skip(reason)

    def _create_confirm_with_tools(
        self,
        session_id: str,
        loop: asyncio.AbstractEventLoop,
    ) -> Any:
        """Create a confirm callback that reports tool calls.

        Args:
            session_id: The session ID
            loop: The event loop for async operations

        Returns:
            A confirm callback function
        """

        def confirm_callback(msg: str) -> bool:
            """Confirm callback that reports tool calls to ACP client."""
            # Parse tool name from confirmation message patterns
            # gptme tools use various formats, so we pattern-match common ones
            tool_name = "unknown"
            content_preview = msg[:100]

            # Map confirmation message patterns to tool names
            msg_lower = msg.lower()
            if "run command" in msg_lower:
                tool_name = "shell"
            elif "execute this code" in msg_lower:
                tool_name = "python"
            elif "execute commands" in msg_lower:
                tool_name = "tmux"
            elif "apply patch" in msg_lower:
                tool_name = "patch"
            elif "save to" in msg_lower or "overwrite" in msg_lower:
                tool_name = "save"
            elif "append to" in msg_lower:
                tool_name = "append"
            elif "create" in msg_lower and (
                "file" in msg_lower or "folder" in msg_lower
            ):
                tool_name = "save"
            elif "load mcp server" in msg_lower:
                tool_name = "mcp"
            elif "unload mcp server" in msg_lower:
                tool_name = "mcp"
            elif "restart gptme" in msg_lower:
                tool_name = "restart"

            # Create tool call
            tool_call = ToolCall(
                tool_call_id=ToolCall.generate_id(),
                title=f"Executing {tool_name}",
                kind=gptme_tool_to_acp_kind(tool_name),
                status=ToolCallStatus.PENDING,
                raw_input={"tool": tool_name, "preview": content_preview},
            )

            # Report tool call and request permission (run in event loop)
            async def report_and_request() -> bool:
                await self._report_tool_call(session_id, tool_call)
                allowed = await self._request_tool_permission(session_id, tool_call)

                if allowed:
                    await self._update_tool_call(
                        session_id,
                        tool_call.tool_call_id,
                        ToolCallStatus.IN_PROGRESS,
                    )
                else:
                    await self._update_tool_call(
                        session_id,
                        tool_call.tool_call_id,
                        ToolCallStatus.FAILED,
                        content=[
                            {
                                "type": "content",
                                "content": {
                                    "type": "text",
                                    "text": "Permission denied",
                                },
                            }
                        ],
                    )
                return allowed

            # Run async code in event loop
            # Use configurable timeout for permission requests (default 60s)
            # Longer timeout allows users time to review complex operations
            permission_timeout = 60.0
            future = asyncio.run_coroutine_threadsafe(report_and_request(), loop)

            def _deny_tool_call(reason: str) -> None:
                """Report the denial so the client never sees a call that did not run as completed."""
                # A late client answer must not move the denied call to in_progress.
                future.cancel()
                update = self._update_tool_call(
                    session_id,
                    tool_call.tool_call_id,
                    ToolCallStatus.FAILED,
                    content=[
                        {
                            "type": "content",
                            "content": {"type": "text", "text": reason},
                        }
                    ],
                )
                try:
                    asyncio.run_coroutine_threadsafe(update, loop).result(timeout=5.0)
                except Exception as exc:
                    logger.debug("Failed to report denied tool call: %s", exc)

            try:
                return future.result(timeout=permission_timeout)
            except TimeoutError:
                logger.warning(
                    f"Tool permission request timed out after {permission_timeout}s, denying for safety"
                )
                _deny_tool_call("Permission request timed out")
                return False
            except Exception as e:
                logger.warning(
                    "Tool permission check failed: %s, denying for safety", e
                )
                _deny_tool_call("Permission check failed")
                return False

        return confirm_callback

    async def _complete_pending_tool_calls(
        self,
        session_id: str,
        success: bool = True,
        turn: _AcpTurn | None = None,
    ) -> None:
        """Settle open calls and retry undelivered terminal updates.

        Args:
            session_id: The session ID
            success: Whether execution succeeded
        """
        if session_id not in self._tool_calls:
            return

        for tool_call_id, tool_call in list(self._tool_calls[session_id].items()):
            if turn is not None and turn.cancelled.is_set():
                break
            # A stored terminal status is an undelivered outcome, not a call
            # whose result can be inferred from the turn's overall success.
            # A PENDING call never got permission to run, so it cannot have
            # completed; only IN_PROGRESS calls take the turn's outcome.
            status = tool_call.status
            if status == ToolCallStatus.PENDING:
                status = ToolCallStatus.FAILED
            elif status == ToolCallStatus.IN_PROGRESS:
                status = ToolCallStatus.COMPLETED if success else ToolCallStatus.FAILED
            await self._update_tool_call(
                session_id,
                tool_call_id,
                status,
                content=tool_call.content,
            )

    async def initialize(
        self,
        protocol_version: int,
        client_capabilities: Any | None = None,
        client_info: Any | None = None,
        **kwargs: Any,
    ) -> Any:
        """Handle initialize request from client.

        Args:
            protocol_version: ACP protocol version from client
            client_capabilities: Client's capabilities
            client_info: Client implementation info

        Returns:
            InitializeResponse with negotiated protocol version
        """
        if not _import_acp():
            # Can't construct ACP error response without the package
            raise RuntimeError(
                "agent-client-protocol package not installed. "
                "Install with: " + get_extras_install_command("acp")
            )

        # Initialize gptme on first connection
        if not self._initialized and not self._init_error:
            try:
                init(
                    model=self._model,
                    interactive=False,
                    tool_allowlist=None,
                    tool_format=resolve_tool_format(self._model),
                )
            except Exception as e:
                # Store the error instead of raising — raising would kill the
                # ACP connection and leave the editor showing "Loading..." with
                # no explanation. The error is surfaced in prompt() instead.
                self._init_error = (
                    f"gptme initialization failed: {e}. "
                    "Ensure API keys are set in environment or config.toml, "
                    "then restart the agent."
                )
                logger.error(self._init_error)
                return _check_acp_import(InitializeResponse, "InitializeResponse")(
                    protocol_version=protocol_version,
                    agent_capabilities=_agent_capabilities(),
                    agent_info=_agent_info(),
                    auth_methods=_auth_methods(),
                )

            self._initialized = True
            # init(interactive=False) registers no confirmation hook, so without
            # this every tool runs unasked even in "default" mode.
            register_hook(
                "acp_permission",
                HookType.TOOL_CONFIRM,
                _acp_confirm_hook,
                priority=100,
            )
            self._hook_registry = get_registry()
            # Capture the resolved model (from config/env/auto-detect)
            # so subsequent handlers use the same model
            resolved = get_default_model()
            if resolved:
                # `.full`, not "provider/model": custom providers resolve to
                # provider="unknown" with the qualified name in `model`.
                self._model = resolved.full
            # Store tools for re-setting in other handler contexts
            self._tools = get_tools()

        logger.info("ACP Initialize: protocol_version=%s", protocol_version)
        _InitializeResponse = _check_acp_import(
            InitializeResponse, "InitializeResponse"
        )
        return _InitializeResponse(
            protocol_version=protocol_version,
            agent_capabilities=_agent_capabilities(),
            agent_info=_agent_info(),
            auth_methods=_auth_methods(),
        )

    async def _create_session_mcp_tools(
        self, mcp_servers: list[Any] | None
    ) -> tuple[list[Any], dict[str, Any]]:
        """Connect the host-supplied MCP servers for one session.

        Returns the injected tools and the clients the session owns.
        """
        server_configs = _mcp_server_configs(mcp_servers or [])
        session_clients: dict[str, Any] = {}
        if not server_configs:
            return [], session_clients
        loop = asyncio.get_running_loop()
        config = get_config()
        connecting = loop.run_in_executor(
            None,
            lambda: create_mcp_tools(
                config,
                servers=server_configs,
                clients=session_clients,
                strict=True,
            ),
        )
        try:
            injected_tools = await asyncio.shield(connecting)
        except asyncio.CancelledError:
            # Cancelling an RPC cannot stop its executor thread. Keep an owner
            # alive until startup finishes, then close even partially made clients.
            async def close_late_clients() -> None:
                try:
                    await connecting
                except Exception:
                    logger.debug("Cancelled MCP startup failed", exc_info=True)
                finally:
                    await self._close_mcp_clients(list(session_clients.values()))
                    session_clients.clear()

            self._create_background_task(close_late_clients())
            raise
        except Exception:
            # Defense in depth: create_mcp_tools(strict=True) already closes
            # clients it owned, but if anything is still in the registry
            # (or a future caller stores before raising), do not leak them.
            await self._close_mcp_clients(list(session_clients.values()))
            session_clients.clear()
            raise
        return injected_tools, session_clients

    def _workspace_model(self, cwd: str | None) -> str | None:
        """Resolve the same trusted project override for new and restored sessions."""
        project = get_project_config(Path(cwd)) if cwd else None
        return (env_table_get(project.env, "MODEL") if project else None) or self._model

    async def new_session(
        self,
        cwd: str,
        mcp_servers: list[Any],
        **kwargs: Any,
    ) -> Any:
        """Create a fresh gptme session for the given workspace.

        Every call gets a new conversation ID, even for a workspace that
        already has sessions: clients may run several chats in one workspace,
        and each must start with its own history. Resuming an existing
        conversation goes through ``session/load``.

        Args:
            cwd: Working directory for the session
            mcp_servers: MCP servers to connect to

        Returns:
            NewSessionResponse with session ID
        """
        if not _import_acp():
            raise RuntimeError(
                "agent-client-protocol package not installed. "
                "Install with: " + get_extras_install_command("acp")
            )

        if cwd and not os.path.isdir(cwd):
            # Tools would silently run in the folder the agent was started in.
            from acp import RequestError

            raise RequestError(-32602, f"The folder {cwd} does not exist")

        # Re-set ContextVars that may be missing in this task's context.
        # ACP framework may dispatch each RPC method in a separate asyncio task,
        # so ContextVars set during initialize() aren't visible here.
        if self._model:
            self._use_model(self._model)
        if self._tools is not None:
            set_tools(self._tools)

        session_model = self._workspace_model(cwd)
        base_tools = list(self._tools or get_tools())
        injected_tools, session_clients = await self._create_session_mcp_tools(
            mcp_servers
        )
        requested_session_tools = [*base_tools, *injected_tools]

        logs_dir = get_logs_dir()
        session_id = generate_conversation_id(name=None, logs_dir=logs_dir)
        logdir = logs_dir / session_id
        self._session_tools[session_id] = requested_session_tools
        self._session_mcp_clients[session_id] = session_clients
        self._session_mcp_servers[session_id] = mcp_servers
        self._session_models[session_id] = session_model

        # Apply session model to context for this task
        if session_model and session_model != self._model:
            self._use_model(session_model)

        project = get_project_config(Path(cwd)) if cwd else None
        initial_msgs = get_prompt(
            tools=requested_session_tools,
            tool_format=resolve_tool_format(session_model, Path(cwd) if cwd else None),
            prompt=(project.system if project else None) or "full",
            interactive=False,
            model=session_model,
            workspace=Path(cwd) if cwd else None,
        )
        log = LogManager.load(
            logdir=logdir,
            initial_msgs=initial_msgs,
            create=True,
            lock=False,
        )

        # Persist workspace metadata so list_sessions/list_conversations can
        # find this session by CWD, and so resumed sessions resolve workspace.
        if cwd:
            chat_cfg = ChatConfig(
                _logdir=logdir,
                workspace=Path(cwd).resolve(),
                run_kind=declared_run_kind(),  # the log already exists
            )
            try:
                chat_cfg.save()
            except Exception as e:
                logger.debug("Failed to save ChatConfig for %s: %s", session_id, e)

        self._registry.create(
            session_id, log=log, cwd=str(Path(cwd).resolve()) if cwd else None
        )

        logger.info(f"ACP NewSession: session_id={session_id}, cwd={cwd}")

        # Schedule session-open notifications to run AFTER NewSessionResponse is
        # returned. Sending session/update notifications synchronously during
        # new_session() causes Zed to reject them with "Failed to get session"
        # because Zed only registers the session after it processes the response.
        # By deferring with asyncio.sleep(0) we let the event loop flush the
        # response to the socket before sending notifications.
        if self._conn:
            self._create_background_task(
                self._send_session_open_notifications(
                    session_id, session_model, cwd, resumed=False
                )
            )

        _NewSessionResponse = _check_acp_import(
            NewSessionResponse, "NewSessionResponse"
        )

        # Build modes and models state for the session response.
        # Note: models field was removed from NewSessionResponse in ACP 0.11.0.
        modes = self._build_modes_state(session_id)
        models = self._build_models_state(session_model)

        # Build response dict, conditionally including models for older ACP versions
        response_kwargs = {
            "session_id": session_id,
            "modes": modes,
        }
        if models is not None:
            response_kwargs["models"] = models

        return _NewSessionResponse(**response_kwargs)

    def _build_modes_state(self, session_id: str) -> Any:
        """Build SessionModeState for the session response.

        gptme supports two modes:
        - default: Interactive mode (tools require confirmation)
        - auto: Autonomous mode (tools run without confirmation, like --no-confirm)
        """
        try:
            from acp.schema import (
                SessionMode,
                SessionModeState,
            )
        except ImportError:
            return None

        current_mode = self._session_modes.get(session_id, "default")
        return SessionModeState(
            available_modes=[
                SessionMode(
                    id="default",
                    name="Default",
                    description="Interactive mode — tools require confirmation before executing",
                ),
                SessionMode(
                    id="auto",
                    name="Auto",
                    description="Autonomous mode — tools run without confirmation",
                ),
            ],
            current_mode_id=current_mode,
        )

    def _build_models_state(self, session_model: str | None) -> Any:
        """Build SessionModelState from gptme's model registry."""
        try:
            from acp.schema import (  # type: ignore[attr-defined]
                ModelInfo,
                SessionModelState,
            )
        except ImportError:
            return None

        from ..llm.models import MODELS

        available: list[Any] = []
        for provider, models_dict in MODELS.items():
            for model_name, meta in models_dict.items():
                if meta.get("deprecated", False):
                    continue
                model_id = f"{provider}/{model_name}"
                available.append(
                    ModelInfo(
                        model_id=model_id,
                        name=model_name,
                        description=f"{provider} — context: {meta['context']:,} tokens",
                    )
                )

        current = session_model or (self._model or "default")
        return SessionModelState(
            available_models=available,
            current_model_id=current,
        )

    async def _send_session_open_notifications(
        self,
        session_id: str,
        session_model: str | None,
        cwd: str,
        *,
        resumed: bool = False,
    ) -> None:
        """Send session-open notifications after NewSessionResponse is returned.

        Must run as an asyncio.create_task() so it executes after the current
        coroutine (new_session) returns. This gives Zed time to process
        NewSessionResponse and register the session before we send notifications
        that reference the session_id.
        """
        # Yield to the event loop so new_session() can return and the response
        # can be flushed to the socket before we send notifications.
        await asyncio.sleep(0)

        if not self._conn:
            return

        try:
            import acp.schema  # noqa: F401
        except ImportError:
            logger.debug("acp not installed, skipping session-open notifications")
            await self._send_available_commands(session_id)
            return

        # Surface model and workspace info immediately in the ACP panel.
        model_info = session_model or "default"
        workspace_info = str(cwd) if cwd else "none"
        status = "Resumed session" if resumed else "New session"
        info_text = (
            f"ℹ️ {status}\nUsing model: {model_info}\nUsing workspace: {workspace_info}"
        )
        # Clients concatenate chunks: keep the banner off a preceding agent chunk,
        # be it the replayed answer or the banner of an overlapping load. Read
        # and updated with no await in between, so deferred tasks see each other.
        if resumed and self._last_chunk_role.get(session_id) == "assistant":
            info_text = f"\n\n{info_text}"
        # The next agent chunk (first answer, or the error below) is glued on by
        # clients: without a paragraph break it reads "Using workspace: /path391".
        info_text += "\n\n"
        self._last_chunk_role[session_id] = "assistant"
        info_chunk = update_agent_message(text_block(info_text))
        try:
            await self._conn.session_update(
                session_id=session_id,
                update=info_chunk,
                source="gptme",
                gptme_session_open="resumed" if resumed else "new",
            )
        except Exception as e:
            logger.debug("Failed to send session info notification: %s", e)

        # Surface initialization errors immediately so the user sees them
        # without having to send a prompt.
        if self._init_error:
            # Ends in a paragraph break like the banner: the error of a later
            # prompt() is the next chunk, and clients may concatenate them.
            error_chunk = update_agent_message(text_block(f"⚠️ {self._init_error}\n\n"))
            try:
                await self._conn.session_update(
                    session_id=session_id,
                    update=error_chunk,
                    source="gptme",
                )
            except Exception as e:
                logger.debug("Failed to send init error notification: %s", e)
            # Keep _init_error set so prompt() can still surface it for retries

        # Advertise slash commands for client-side autocomplete.
        await self._send_available_commands(session_id)

    async def _send_available_commands(self, session_id: str) -> None:
        """Send AvailableCommandsUpdate notification to advertise slash commands.

        Called from _send_session_open_notifications() (deferred, after session
        registration) and as a fallback at the start of the first prompt() call.
        """
        if not self._conn or session_id in self._session_commands_advertised:
            return
        try:
            from acp.schema import (
                AvailableCommand,
            )

            from ..commands import get_commands_with_descriptions

            acp_commands = [
                AvailableCommand(name=name, description=desc)
                for name, desc in get_commands_with_descriptions()
            ]
            await self._conn.session_update(
                session_id=session_id,
                update=update_available_commands(acp_commands),
                source="gptme",
            )
            self._session_commands_advertised.add(session_id)
            logger.info(
                f"ACP AvailableCommandsUpdate: sent {len(acp_commands)} commands"
                f" for session {session_id[:16]}"
            )
        except Exception as e:
            # Non-fatal: clients still work without autocomplete
            logger.warning("Failed to send available commands: %s", e, exc_info=True)

    async def _handle_slash_command(
        self,
        msg: Message,
        log: LogManager,
        session_id: str,
        text_block: Any,
        update_agent_message: Any,
    ) -> Any:
        """Execute a slash command and stream the output back to the ACP client.

        Some commands are unsafe in an ACP context (e.g. /exit would kill the server,
        /restart would restart the process). These are blocked and a helpful message is
        returned instead.

        Args:
            msg: The user message containing the slash command
            log: The session's LogManager
            session_id: The ACP session ID
            text_block: ACP text_block factory
            update_agent_message: ACP update_agent_message factory

        Returns:
            PromptResponse with appropriate stop_reason
        """
        import contextlib
        import io

        from ..commands import handle_cmd

        parts = msg.content.lstrip("/").split()
        cmd_name = parts[0] if parts else ""

        # Block commands that are unsafe in server/ACP context
        acp_blocked_commands = {"exit", "restart"}
        if cmd_name in acp_blocked_commands:
            output = f"The /{cmd_name} command is not available in ACP mode."
            error_chunk = update_agent_message(text_block(output))
            if self._conn:
                await self._conn.session_update(
                    session_id=session_id,
                    update=error_chunk,
                    source="gptme",
                )
            _PromptResponse = _check_acp_import(PromptResponse, "PromptResponse")
            return _PromptResponse(stop_reason="end_turn")

        # Capture stdout from commands that use print() (e.g. /help, /tools)
        captured = io.StringIO()
        response_msgs: list[Message] = []
        model_before = get_default_model()
        try:
            with contextlib.redirect_stdout(captured):
                for resp in handle_cmd(msg.content, log, from_user=True):
                    log.append(resp)
                    response_msgs.append(resp)
        except Exception as e:
            # What input() raises: the command asked a question on the terminal,
            # and an editor chat has none. Truncated files raise EOFError too.
            asked = isinstance(e, EOFError) and str(e) == "EOF when reading a line"
            if asked:
                error_text = (
                    f"/{cmd_name} asks for more input, which an editor chat can't "
                    "give. Add it after the command, or see /help."
                )
                # What it printed or yielded before asking is already in the log,
                # so show it: it is what tells the user what to add.
                shown = _command_output(captured, response_msgs)
                if shown:
                    error_text = f"{shown}\n\n{error_text}"
            else:
                logger.exception("Error executing slash command %r: %s", msg.content, e)
                error_text = f"Error executing command: {e}"
            error_chunk = update_agent_message(text_block(error_text))
            if self._conn:
                await self._conn.session_update(
                    session_id=session_id,
                    update=error_chunk,
                    source="gptme",
                )
            _PromptResponse = _check_acp_import(PromptResponse, "PromptResponse")
            return _PromptResponse(stop_reason="end_turn" if asked else "cancelled")

        # /model sets the default of this task's context only; the next prompt
        # reads the session's model.
        model_after = get_default_model()
        if model_after and model_after != model_before:
            self._session_models[session_id] = model_after.full

        # Combine captured stdout with any yielded system messages. Hidden ones
        # are for the model: /model yields a whole new system prompt.
        output_parts = _command_output(captured, response_msgs)
        output = output_parts or f"/{cmd_name}: done"

        chunk = update_agent_message(text_block(output))
        if self._conn:
            await self._conn.session_update(
                session_id=session_id,
                update=chunk,
                source="gptme",
            )

        _PromptResponse = _check_acp_import(PromptResponse, "PromptResponse")
        return _PromptResponse(stop_reason="end_turn")

    def _bind_session_tools(self, session_id: str) -> None:
        """Use the session's tools, and its profile's read-only mark, in this task."""
        if session_id in self._session_tools:
            set_tools(self._session_tools[session_id])
        elif self._tools is not None:
            set_tools(self._tools)
        # Also refuses write tools that /tools load would add during the chat.
        set_read_only_session(session_id in self._read_only_sessions)

    def _follow_tool_format(
        self,
        session_id: str,
        log: LogManager,
        model: str,
        workspace: Path | None = None,
    ) -> None:
        """Give the chat a new system prompt if its model needs another tool format.

        The client may have switched the model, or the chat was started with one
        that uses another format. The newest prompt is the one that is sent.
        """
        wanted = resolve_tool_format(model, workspace)
        if prompted_tool_format(log.log) in (None, wanted):
            return
        from ..commands.llm import _replacement_prompt  # fmt: skip

        # Host tools of a reopened chat are described for this session only, so
        # they must not get into the saved prompt.
        session_tools = get_tools()
        own_tools = self._tools or session_tools
        if session_id in self._read_only_sessions:
            own_tools = with_direct_function_calls(
                restrict_tools_for_read_only(own_tools)
            )
        reopened = session_id in self._session_tool_prompts
        try:
            if reopened:
                set_tools(own_tools)
            messages = _replacement_prompt(
                ChatConfig.from_logdir(log.logdir),
                model=model,
                tool_format=wanted,
                previous_messages=log.log,
            )
        finally:
            set_tools(session_tools)
        if reopened:
            host_prompt = _host_tool_prompt(
                [tool for tool in session_tools if tool not in own_tools],
                wanted,
                model,
            )
        # Last, so that an error before it leaves the chat in the format it had.
        # append() can fail to write a message that is in the chat by then. The
        # rest must follow it: half a prompt would be worse than an unsaved one,
        # and the next write saves what is missing.
        failed: Exception | None = None
        for msg in messages:
            try:
                log.append(msg)
            except Exception as e:
                failed = e
        # The host tools are described in the format that the chat has now.
        if reopened and prompted_tool_format(log.log) == wanted:
            self._session_tool_prompts[session_id] = host_prompt
        if failed:
            raise failed

    async def prompt(
        self,
        prompt: list[Any],
        session_id: str,
        **kwargs: Any,
    ) -> Any:
        """Handle a prompt from the client.

        This is the main interaction method. It:
        1. Converts ACP prompt to gptme messages
        2. Runs through gptme's chat loop
        3. Streams responses back via session/update

        Args:
            prompt: List of ACP content blocks
            session_id: Session ID from new_session

        Returns:
            PromptResponse with stop reason
        """
        if not _import_acp():
            raise RuntimeError(
                "agent-client-protocol package not installed. "
                "Install with: " + get_extras_install_command("acp")
            )

        load_lock = self._session_load_locks.get(session_id)
        # cancel() holds the lock while it closes a stopped session's MCP
        # servers: reopen() below waits for that.
        if (
            load_lock is not None
            and load_lock.locked()
            and session_id not in self._stopped_sessions
        ):
            _PromptResponse = _check_acp_import(PromptResponse, "PromptResponse")
            return _PromptResponse(stop_reason="cancelled")

        # Surface initialization errors as visible agent messages
        if self._init_error:
            # Kept, not cleared: initialization is not retried, so a later prompt
            # would run with no model and fail with a traceback instead of this.
            error_chunk = update_agent_message(text_block(f"⚠️ {self._init_error}\n\n"))
            if self._conn:
                await self._conn.session_update(
                    session_id=session_id,
                    update=error_chunk,
                    source="gptme",
                )
            _PromptResponse = _check_acp_import(PromptResponse, "PromptResponse")
            return _PromptResponse(stop_reason="cancelled")

        if session_id in self._stopped_sessions and not await reopen.reopen(
            self, session_id
        ):
            _PromptResponse = _check_acp_import(PromptResponse, "PromptResponse")
            return _PromptResponse(stop_reason="cancelled")

        # Re-set ContextVars that may be missing in this task's context.
        # ACP framework may dispatch each RPC method in a separate asyncio task,
        # so ContextVars set during initialize() aren't visible here.
        # Use per-session model if available (set from per-project gptme.toml in new_session).
        effective_model = self._session_models.get(session_id, self._model)
        if effective_model:
            self._use_model(effective_model)
            record_runtime_selection(effective_model, "acp_runtime")
        self._bind_session_tools(session_id)

        # Resend AvailableCommandsUpdate if not yet sent for this session.
        # Handles the case where the deferred task from new_session() hasn't run yet
        # (e.g., early first prompt arriving before asyncio.sleep(0) yields).
        await self._send_available_commands(session_id)
        # Advertisement yields before the turn is registered. A load can have
        # started meanwhile; do not append input or emit live chunks into replay.
        load_lock = self._session_load_locks.get(session_id)
        if load_lock is not None and load_lock.locked():
            _PromptResponse = _check_acp_import(PromptResponse, "PromptResponse")
            return _PromptResponse(stop_reason="cancelled")

        session = self._registry.get(session_id)
        if not session:
            logger.error("Unknown session: %s", session_id)
            _PromptResponse = _check_acp_import(PromptResponse, "PromptResponse")
            return _PromptResponse(stop_reason="cancelled")
        # Update last_activity timestamp for cleanup tracking
        session.touch()
        log = session.log
        if log is None:
            raise RuntimeError("ACP sessions must have a log")
        # MCP import discovery (/mcp list, the imported-server advert) reads the
        # session's workspace, not this process's launch cwd. Always rebind, so
        # a previous prompt's session can't leak into this one. A session that
        # load_session() registered first has no cwd, so fall back to the
        # workspace its log was created with.
        from ..mcp.imports import set_discovery_workspace  # fmt: skip

        workspace = Path(session.cwd) if session.cwd else log.workspace
        # os.path.isdir, not Path.is_dir: an unreadable parent (EACCES) raises
        # PermissionError from Path.is_dir on Python 3.11-3.13, which would
        # fail the whole prompt over a discovery-only lookup.
        set_discovery_workspace(
            Path(workspace) if workspace and os.path.isdir(workspace) else None
        )

        # Convert ACP prompt to gptme message
        from ..util.content import is_message_command  # fmt: skip

        msg = acp_content_to_gptme_message(prompt, "user")
        is_command = is_message_command(msg.content)
        if effective_model and not is_command:
            try:
                self._follow_tool_format(session_id, log, effective_model, workspace)
            except Exception:
                # The chat goes on in the format it has; the next prompt tries again.
                logger.exception("Could not write a system prompt for another format")
        # Parse and send calls the way this chat's system prompt explains them.
        tool_format = prompted_tool_format(log.log) or "markdown"
        set_tool_format(tool_format)
        log.append(msg)

        gptme_meta = kwargs.get("gptme")
        raw_max_tokens = (
            gptme_meta.get("max_tokens") if isinstance(gptme_meta, dict) else None
        )
        if raw_max_tokens is None:
            raw_max_tokens = kwargs.get("max_tokens")
        prompt_max_tokens: int | None = (
            raw_max_tokens
            if isinstance(raw_max_tokens, int)
            and not isinstance(raw_max_tokens, bool)
            and raw_max_tokens > 0
            else None
        )

        content_preview = msg.content[:100] if msg.content else ""
        logger.info(
            f"ACP Prompt: session={session_id[:16]}, content={content_preview}..."
        )

        # Handle slash commands before passing to the LLM.
        # Commands like /help, /model, /tools are handled locally and their output
        # is streamed back to the ACP client as a system message.
        if is_command:
            # Slash commands emit live chunks without registering a model turn.
            self._active_commands.add(session_id)
            try:
                return await self._handle_slash_command(
                    msg, log, session_id, text_block, update_agent_message
                )
            finally:
                self._active_commands.discard(session_id)

        # Keep buffering state outside the try-block so it's always in scope in
        # the exception handler (including early import/setup failures).
        batch_buffer: list[str] = []
        # The turn registered for session/cancel; it stays registered until
        # prompt() answers, so a cancel during the final sends still applies.
        active_turn: _AcpTurn | None = None
        try:
            # Import chat step and lifecycle-hook helpers
            from ..chat import _should_prompt_for_input
            from ..chat import step as chat_step
            from ..hooks.registry import HookType, trigger_hook
            from ..llm.partial_reply import partial_reply
            from ..llm.recovery import generation_gate, recovery_disabled
            from ..message import Message as _RuntimeMessage
            from ..step_follow_up import StepFollowUp
            from ..tools.complete import SessionCompleteException

            # Run gptme chat step in executor to not block event loop
            loop = asyncio.get_running_loop()

            # Build a batching on_token callback that sends incremental session_update
            # calls during generation, enabling per-token streaming to the client.
            FLUSH_SIZE = 50  # characters (measured across buffer items)

            last_flush: list[float] = [
                time.monotonic()
            ]  # mutable for nonlocal in nested fn; tracks last *successful* flush
            last_attempt: list[float] = [
                time.monotonic()
            ]  # tracks last flush *attempt*; prevents retry cascade under event loop pressure

            def _flush_batch() -> None:
                """Flush accumulated tokens as a session_update (called from executor thread)."""
                if not batch_buffer or not self._conn or turn.cancelled.is_set():
                    return
                batch_text = "".join(batch_buffer)
                chunk = update_agent_message(text_block(batch_text))
                send_chunk = partial(
                    self._conn.session_update,
                    session_id=session_id,
                    update=chunk,
                    source="gptme-stream",
                )
                future = asyncio.run_coroutine_threadsafe(
                    turn.send_unless_cancelled(send_chunk), loop
                )
                try:
                    # Timeout matches flush interval to bound worst-case stall per attempt
                    future.result(timeout=_FLUSH_INTERVAL_S)
                    batch_buffer.clear()  # Only clear after confirmed successful send
                    last_flush[0] = time.monotonic()  # Only advance timer on success
                    last_attempt[0] = last_flush[
                        0
                    ]  # Sync attempt to flush time on success
                except Exception:
                    # Check if the coroutine completed just after the timeout deadline.
                    # future.cancel() is a no-op on an already-completed task, so if the
                    # send succeeded we clear the buffer to avoid duplicate delivery on retry.
                    already_sent = (
                        future.done()
                        and not future.cancelled()
                        and future.exception() is None
                    )
                    future.cancel()
                    last_attempt[0] = (
                        time.monotonic()
                    )  # Throttle retry: enforce _FLUSH_INTERVAL_S between attempts
                    if already_sent:
                        # Coroutine completed despite our timeout — safe to clear, no retry needed
                        batch_buffer.clear()
                        last_flush[0] = last_attempt[0]
                    else:
                        # Tokens weren't delivered — preserve buffer so final flush can retry
                        # last_flush[0] is NOT updated, so time-based retry fires when event loop recovers
                        logger.debug(
                            "Failed to send streaming token batch", exc_info=True
                        )

            def on_token(token: str) -> None:
                """Accumulate a token; flush if size/time threshold is reached."""
                if turn.cancelled.is_set():
                    # Abort the generation stream: session/cancel arrived.
                    raise _TurnCancelled
                written = token
                if tool_format == "tool":
                    unshown.append(token)
                    token = native_calls.feed(token)
                    if token:
                        held = native_calls.held()
                        written = "".join(unshown).removesuffix(held)
                        unshown[:] = [held]
                if token:
                    batch_buffer.append(token)
                    streamed.append(written)
                # Also when this token is held back: a long call would otherwise
                # delay the text before it until the call is complete.
                now = time.monotonic()
                # last_flush[0] is intentionally not updated on failure, so the
                # time-based trigger stays open after a failed flush.
                # last_attempt[0] alone throttles retry cadence to _FLUSH_INTERVAL_S.
                if (
                    sum(len(t) for t in batch_buffer) >= FLUSH_SIZE
                    or (now - last_flush[0]) >= _FLUSH_INTERVAL_S
                ) and (now - last_attempt[0]) >= _FLUSH_INTERVAL_S:
                    _flush_batch()

            def _send_from_worker(send: Callable[[], Awaitable[None]]) -> None:
                """Send an ACP update from the executor thread, bounded so a stalled client cannot hang the turn."""
                future = asyncio.run_coroutine_threadsafe(
                    turn.send_unless_cancelled(send), loop
                )
                try:
                    future.result(timeout=5.0)
                except Exception:
                    future.cancel()
                    logger.debug("Failed to send tool call update", exc_info=True)

            # Tool calls of the current step, keyed by their position among the
            # calls of the assistant message (execute_msg's call_index).
            step_tool_calls: dict[int, str] = {}
            # Calls whose report never started (a stalled client). Their output
            # has no call to belong to, so it goes out as chat text.
            unreported: set[str] = set()
            # Messages yielded so far by the current step.
            step_msgs: list[Message] = []
            # The reply being generated, until step() yields it: as the model wrote
            # it, one item for each one that went into batch_buffer.
            streamed: list[str] = []
            unshown: list[str] = []  # what native_calls holds back
            native_calls = NativeCallText()
            turn = _AcpTurn(
                agent=self,
                session_id=session_id,
                loop=loop,
                cancel_waiter=loop.create_future(),
            )

            def on_tool_execution(index: int, tool_use: ToolUse) -> None:
                turn.tool.end()  # the previous call, if it had no output
                report_tool_execution(index, tool_use)
                turn.tool.start()
                # Stop before start() did not interrupt anything.
                turn.raise_if_cancelled()

            def report_tool_execution(index: int, tool_use: ToolUse) -> None:
                """Report a call at execute_msg's per-call execution boundary."""
                if turn.cancelled.is_set():
                    # Do not start another tool after session/cancel.
                    raise _TurnCancelled
                if not self._conn:
                    return
                # Text generated before the call must reach the client first.
                _flush_batch()
                # execute_msg has yielded every result of the previous call by
                # now: deliver it before this call starts, not after the reply's
                # last call (#6520).
                settle_step_tool_calls()
                tool_call = ToolCall(
                    tool_call_id=ToolCall.generate_id(),
                    title=f"Executing {tool_use.tool}",
                    kind=gptme_tool_to_acp_kind(tool_use.tool),
                    status=ToolCallStatus.IN_PROGRESS,
                    raw_input={
                        "tool": tool_use.tool,
                        "preview": (
                            tool_use.content or call_body(dict(tool_use.kwargs or {}))
                        )[:100],
                    },
                )
                step_tool_calls[index] = tool_call.tool_call_id
                turn.calls.append((tool_use, tool_call.tool_call_id))
                _send_from_worker(
                    partial(self._report_tool_call, session_id, tool_call)
                )
                if tool_call.tool_call_id not in self._tool_calls.get(session_id, {}):
                    unreported.add(tool_call.tool_call_id)
                # The flush and report can each wait seconds on a slow client;
                # a cancel arriving meanwhile must still keep the tool from
                # starting (tools without confirmation have no other check).
                if turn.cancelled.is_set():
                    raise _TurnCancelled

            # Tool-result messages already delivered as tool-call content; the
            # post-turn forwarding below must not repeat them as agent text.
            delivered_as_content: set[int] = set()

            def settle_step_tool_calls() -> None:
                """Give each call that ran since the last settle its own outcome and output."""
                failed = {
                    item.metadata.get("tool_call")
                    for item in step_msgs
                    if item.metadata
                    and item.metadata.get("tool_status") in ("failed", "denied")
                }
                outputs: dict[int, list[Message]] = {}
                for item in step_msgs:
                    index = item.metadata.get("tool_call") if item.metadata else None
                    if item.role != "assistant" and index in step_tool_calls:
                        outputs.setdefault(index, []).append(item)
                reported = self._tool_calls.get(session_id, {})
                for index, tool_call_id in step_tool_calls.items():
                    stored = reported.get(tool_call_id)
                    # The call's update carries these: not again as chat text.
                    if tool_call_id not in unreported:
                        delivered_as_content.update(
                            id(m) for m in outputs.get(index, [])
                        )
                    # Gone means a terminal update was already delivered; a
                    # stored FAILED awaits the end-of-turn retry. Either way it
                    # was settled already, e.g. by a permission denial.
                    if stored is None or stored.status == ToolCallStatus.FAILED:
                        continue
                    status = (
                        ToolCallStatus.FAILED
                        if index in failed
                        else ToolCallStatus.COMPLETED
                    )
                    content = [
                        {"type": "content", "content": block}
                        for item in outputs.get(index, [])
                        for block in gptme_message_to_acp_content(item)
                    ]
                    # A failed send is retried at end of turn with the same
                    # stored content (_update_tool_call keeps it on the call).
                    _send_from_worker(
                        partial(
                            self._update_tool_call,
                            session_id,
                            tool_call_id,
                            status,
                            content or None,
                        )
                    )
                step_tool_calls.clear()
                turn.calls.clear()

            max_steps: int | None = None
            max_steps_str = os.environ.get("GPTME_MAX_STEPS")
            if max_steps_str:
                try:
                    max_steps = int(max_steps_str)
                except ValueError:
                    logger.warning(
                        "Invalid GPTME_MAX_STEPS value %r, ignoring",
                        max_steps_str,
                    )
            step_count = 0
            follow_up = StepFollowUp()
            # Messages of this turn that go to the client when it ends.
            unsent: list[Message] = []

            def in_turn(
                work: Callable[[list[Message]], str | None],
            ) -> tuple[list[Message], str | None]:
                """Run a part of the turn in the worker thread.

                ``work`` adds its messages to the list it gets, and returns the
                stop reason, or None if the turn goes on. The caller saves the
                messages before the next part, so hooks see them in the log.
                """
                _acp_turn.set(turn)
                response_msgs: list[Message] = []
                turn.completed = []
                try:
                    # Bind Stop around the whole part, including the hooks
                    # (context scout, compaction), which may call a model.
                    with generation_gate(turn.raise_if_cancelled):
                        turn.raise_if_cancelled()
                        return response_msgs, work(response_msgs)
                except SessionCompleteException:
                    return response_msgs, "complete"  # the complete tool
                except (_TurnCancelled, KeyboardInterrupt):
                    # Keep every yielded message, including results of tools
                    # that completed before a later tool boundary cancelled, and
                    # the text of a cut-off reply that the client received.
                    # The buffer may still hold an earlier reply's unsent tokens,
                    # ahead of this one's: then none of this reply was sent.
                    sent = max(0, len(streamed) - len(batch_buffer))
                    if partial_msg := partial_reply(
                        "".join(streamed[:sent]), tool_format
                    ):
                        response_msgs.append(partial_msg)
                    logger.info("ACP prompt turn cancelled: session=%s", session_id)
                    return response_msgs, "cancelled"
                finally:
                    turn.tool.end()

            def add(response_msgs: list[Message], msgs: Iterable[Message]) -> None:
                for item in msgs:
                    response_msgs.append(item)
                    turn.completed = list(response_msgs)

            def run_step(response_msgs: list[Message]) -> str | None:
                """Run the hooks before a step, then one generation and its tools."""
                if step_count == 0:
                    # Same boundary as the CLI chat loop: TURN_PRE after the
                    # user prompt is in the log, before the first generation.
                    add(response_msgs, trigger_hook(HookType.TURN_PRE, manager=log))
                follow_up.before_step(log)
                # Fire STEP_PRE hooks so hook-managed state (working
                # directory, injected context) is current before each LLM
                # generation.  Matches the behaviour of gptme's interactive
                # chat loop in gptme/chat.py.
                add(response_msgs, trigger_hook(HookType.STEP_PRE, manager=log))
                # Stop may have arrived while a slow hook ran: do not
                # start a generation after it.
                turn.raise_if_cancelled()
                # Host tools belong to this live session, never its saved history.
                step_log = with_host_tools(
                    log.log, self._session_tool_prompts.get(session_id, [])
                )
                step_log.extend(response_msgs)

                # ACP has no preview-reset protocol: replay would concatenate
                # failed output with the replacement response. Bind in this
                # worker and cover iterator consumption, not just creation.
                # The gate re-checks for Stop after reply()'s own
                # GENERATION_PRE hooks, right before the provider request.
                with (
                    recovery_disabled(),
                    generation_gate(turn.raise_if_cancelled),
                ):
                    step_msgs.clear()
                    streamed.clear()
                    unshown.clear()
                    native_calls.finish()  # a broken-off reply leaves its state
                    for step_msg in chat_step(
                        log=step_log,
                        stream=True,
                        tool_format=tool_format,
                        workspace=workspace,
                        model=effective_model,
                        on_token=on_token,
                        on_tool_execution=on_tool_execution,
                        stream_tool_outputs=True,
                        logdir=log.logdir,
                        max_tokens=prompt_max_tokens,
                    ):
                        turn.tool.end()  # its results arrive once it is done
                        if step_msg.role == "assistant":
                            if held := native_calls.finish():
                                batch_buffer.append(held)
                            streamed.clear()
                            unshown.clear()
                        step_msgs.append(step_msg)
                        add(response_msgs, [step_msg])
                turn.tool.end()
                settle_step_tool_calls()
                return None

            saved_here: list[Message] = []  # what the loop itself saved in this part

            def run_hooks(
                run: Callable[[], str | None],
            ) -> Callable[[list[Message]], str | None]:
                """Let hooks that write to the log themselves run as a part of the turn."""

                def work(_: list[Message]) -> str | None:
                    view, before = log.current_view, len(log.log)
                    saved_here.clear()
                    # Stop ends checks and compaction too, not just tools.
                    turn.tool.start()
                    try:
                        stop_reason = run()
                    finally:
                        turn.tool.end()
                    turn.raise_if_cancelled()
                    # In order with the replies before and after them. After a
                    # compaction switched the log, only what this loop saved
                    # itself (step notes, the step cap) can be shown.
                    shown = log.log[before:] if log.current_view == view else saved_here
                    batch_buffer.extend(map(hook_text, shown))
                    return stop_reason

                return work

            def hook_text(msg: Message) -> str:
                """What the client shows for a message that a hook added to the log."""
                if "compaction_checkpoint_view" in (msg.metadata or {}):
                    # The request is for the model. Its answer is a long summary.
                    return "\n\nSummarizing the conversation to make room.\n\n"
                # Even a hidden one comes between two replies.
                return "\n" if msg.hide else f"\n\n{msg.content.strip()}\n\n"

            def save_hook_msg(msg: Message) -> None:
                turn.raise_if_cancelled()
                # Stop must not cut a write to the log in two: it may only land
                # before the write, or once the window is open again.
                turn.tool.end()
                try:
                    log.append(msg)
                    saved_here.append(msg)
                finally:
                    turn.tool.start()
                turn.raise_if_cancelled()

            def after_step() -> str | None:
                """Run the hooks after a step, compact, and decide whether to go on."""
                for msg in trigger_hook(HookType.STEP_POST, manager=log):
                    save_hook_msg(mid_turn_hook_msg(msg))
                turn.raise_if_cancelled()
                follow_up.after_step(log)
                turn.raise_if_cancelled()
                if max_steps is not None and step_count >= max_steps:
                    logger.warning(
                        "ACP prompt reached GPTME_MAX_STEPS=%d; ending turn",
                        max_steps,
                    )
                    # Record the cap in the conversation so ACP clients and
                    # log consumers can distinguish a capped, incomplete turn
                    # from a normal completion (mirrors gptme/chat.py behaviour).
                    save_hook_msg(
                        _RuntimeMessage(
                            "system",
                            f"{MAX_STEPS_STOP_PREFIX} ({max_steps})",
                            metadata={"max_steps_stop": True},
                        )
                    )
                    # Use "max_turn_requests" — the ACP protocol's stop reason
                    # for a turn cut short by a per-turn request/step cap.
                    # "max_steps" is not a valid ACP PromptResponse stop_reason;
                    # passing it triggers a Pydantic ValidationError caught by the
                    # exception handler, which then returns stop_reason="cancelled".
                    return "max_turn_requests"
                goes_on = follow_up.goes_on(log)
                # A reply that reports what no tool did gets one more step.
                if not follow_up.compacting and (
                    correction := correction_after_step(list(log.log), workspace)
                ):
                    save_hook_msg(correction)
                    goes_on = True
                return None if goes_on else "end_turn"

            def after_turn() -> str | None:
                """Run the end-of-turn hooks: checks, autocommit, compaction."""
                before = (log.current_view, len(log.log))
                for msg in trigger_hook(HookType.TURN_POST, manager=log):
                    save_hook_msg(msg)
                # E.g. failed checks, for the model to fix.
                goes_on = (log.current_view, len(log.log)) != before and (
                    not _should_prompt_for_input(log.log, log)
                )
                return None if goes_on else "end_turn"

            async def run_part(
                work: Callable[[list[Message]], str | None], *, hooks: bool = False
            ) -> str | None:
                """Run a part of the turn in the worker thread, then save its messages."""
                turn.hooks_write_log = hooks
                # The last part's messages are saved; a Stop while this one is
                # still queued must not hand them back.
                turn.completed = []
                worker = loop.run_in_executor(None, ctx.run, in_turn, work)
                response_msgs, reason = await self._await_turn(turn, worker, log)
                if worker.done():
                    turn.hooks_write_log = False
                for response_msg in response_msgs:
                    log.append(response_msg)
                # Assistant text and tool output have been sent already, and hidden
                # hook context belongs in the transcript, not ACP UI.
                unsent.extend(
                    msg
                    for msg in response_msgs
                    if msg.role != "assistant"
                    and not msg.hide
                    and id(msg) not in delivered_as_content
                )
                return reason

            async def send_rest() -> None:
                """Send what the worker did not. Stop does not wait for it."""
                texts: list[tuple[str, str]] = []
                if batch_buffer:
                    texts.append(("".join(batch_buffer), "gptme-stream"))
                for msg in unsent:
                    texts.extend(
                        (block.get("text", ""), "gptme")
                        for block in gptme_message_to_acp_content(msg)
                    )
                for text, source in texts:
                    if text and self._conn and not turn.cancelled.is_set():
                        await self._send_until_cancelled(
                            turn,
                            partial(
                                self._conn.session_update,
                                session_id=session_id,
                                update=update_agent_message(text_block(text)),
                                source=source,
                            ),
                        )
                    if source == "gptme-stream":
                        batch_buffer.clear()  # Only clear after a successful send
                unsent.clear()

            # Copy context to propagate ContextVars (model, config, tools, etc.)
            # to the executor thread — run_in_executor doesn't do this by default
            if self._hook_registry is not None:
                set_registry(self._hook_registry)
            ctx = contextvars.copy_context()
            self._active_turns[session_id] = active_turn = turn
            stop_reason: str | None = None
            while stop_reason is None:
                stop_reason = await run_part(run_step)
                step_count += 1
                if stop_reason is None:
                    if all(msg.role == "assistant" for msg in step_msgs):
                        # The last reply, most likely. Compaction can take long.
                        await send_rest()
                    stop_reason = await run_part(run_hooks(after_step), hooks=True)
                if stop_reason in ("end_turn", "complete", "max_turn_requests"):
                    await send_rest()  # the checks below can take long
                    after = await run_part(run_hooks(after_turn), hooks=True)
                    if after == "cancelled" or stop_reason == "end_turn":
                        stop_reason = after

            if stop_reason == "complete":
                stop_reason = "end_turn"
            if stop_reason != "cancelled":
                await send_rest()
                # Settle any call whose outcome no step observed.
                await self._send_until_cancelled(
                    turn,
                    partial(self._complete_pending_tool_calls, session_id, turn=turn),
                )
            if turn.cancelled.is_set():
                stop_reason = "cancelled"
            # After a hook that outlives Stop, _await_turn adds it when that ends.
            if stop_reason == "cancelled" and not turn.hooks_write_log:
                log.append(_RuntimeMessage("system", INTERRUPT_CONTENT))
            _PromptResponse = _check_acp_import(PromptResponse, "PromptResponse")
            return _PromptResponse(stop_reason=stop_reason)

        except Exception as e:
            logger.exception("Error processing prompt: %s", e)
            # Best-effort flush of any buffered tokens before error message,
            # so the client sees partial output before the error notification.
            if batch_buffer and self._conn:
                try:
                    batch_text = "".join(batch_buffer)
                    await self._send_until_cancelled(
                        active_turn,
                        partial(
                            self._conn.session_update,
                            session_id=session_id,
                            update=update_agent_message(text_block(batch_text)),
                            source="gptme-stream",
                        ),
                    )
                    batch_buffer.clear()  # Only clear after confirmed successful send
                except Exception:
                    logger.debug("Failed to flush token buffer on error", exc_info=True)
            # Phase 2: Mark tool calls as failed on error
            await self._send_until_cancelled(
                active_turn,
                partial(
                    self._complete_pending_tool_calls,
                    session_id,
                    success=False,
                    turn=active_turn,
                ),
            )
            # Send error message
            error_chunk = update_agent_message(text_block(f"\n\nError: {e}\n\n"))
            if self._conn:
                await self._send_until_cancelled(
                    active_turn,
                    partial(
                        self._conn.session_update,
                        session_id=session_id,
                        update=error_chunk,
                        source="gptme",
                    ),
                )
            _PromptResponse = _check_acp_import(PromptResponse, "PromptResponse")
            return _PromptResponse(stop_reason="cancelled")
        finally:
            if (
                active_turn is not None
                and self._active_turns.get(session_id) is active_turn
            ):
                del self._active_turns[session_id]

    async def _send_until_cancelled(
        self, turn: _AcpTurn | None, send: Callable[[], Awaitable[None]]
    ) -> None:
        """Await one update from prompt() itself, releasing it on session/cancel.

        Nothing new is sent for a cancelled turn. A write already started is
        not cancelled mid-message: it is left to finish in the background, and
        its failure no longer matters. It keeps the session from being reopened
        for at most ``_CANCELLED_SEND_DRAIN_S``. Without a turn there is nothing
        to stop.
        """
        if turn is None or turn.cancel_waiter is None:
            await send()
            return
        if turn.cancelled.is_set():
            return
        # Stop can still run before the task takes its first step.
        task = self._create_background_task(turn.send_unless_cancelled(send))
        await asyncio.wait(
            {task, turn.cancel_waiter}, return_when=asyncio.FIRST_COMPLETED
        )

        def log_failure(done: asyncio.Task[None]) -> None:
            if not done.cancelled() and done.exception() is not None:
                logger.debug("ACP update failed after cancel: %r", done.exception())

        if task.done():
            if turn.cancelled.is_set():
                log_failure(task)
            else:
                task.result()
            return
        # A terminal tool update may still mutate per-session state. Keep
        # replacement sessions out until that send finishes, within a bound.
        self._draining_sessions.add(turn.session_id)
        held = True

        def release() -> None:
            # Once only: a write finishing after the bound must not release a
            # drain that a later turn of this session holds.
            nonlocal held
            if held:
                held = False
                self._draining_sessions.discard(turn.session_id)

        expiry = turn.loop.call_later(_CANCELLED_SEND_DRAIN_S, release)

        def sent(done: asyncio.Task[None]) -> None:
            expiry.cancel()
            release()
            log_failure(done)

        task.add_done_callback(sent)

    async def _await_turn(
        self,
        turn: _AcpTurn,
        worker: asyncio.Future[tuple[list[Message], str | None]],
        log: LogManager,
    ) -> tuple[list[Message], str | None]:
        """Wait for a prompt turn's worker, answering promptly on session/cancel.

        After a cancel the worker gets a short grace period to stop at a
        checkpoint and return its completed steps. A worker still blocked
        past it (e.g. in a tool that ignores the interrupt) is left to stop at its next
        checkpoint; the turn is reported cancelled with the steps completed
        so far, and any step the worker completes afterwards is appended to
        ``log`` when it stops, so no executed step goes unrecorded.
        """
        assert turn.cancel_waiter is not None
        waiters: set[asyncio.Future[Any]] = {worker, turn.cancel_waiter}
        await asyncio.wait(waiters, return_when=asyncio.FIRST_COMPLETED)
        if worker.done() and not turn.cancelled.is_set():
            try:
                return worker.result()
            except Exception:
                # The caller still reports the error, but completed hook/tool
                # output must survive it. This runs on the event loop, never
                # concurrently with another log writer in the worker thread.
                for message in turn.completed:
                    log.append(message)
                raise
        try:
            response_msgs, _ = await asyncio.wait_for(
                asyncio.shield(worker), timeout=_CANCEL_GRACE_S
            )
            return response_msgs, "cancelled"
        except Exception:
            # Timed out, or the worker failed while being cancelled: the turn
            # is cancelled either way. Answer with the steps completed so far.
            completed = list(turn.completed)
        if worker.done():
            if not worker.cancelled() and worker.exception() is None:
                # Completion can race the grace timeout. Prefer the full
                # result (including terminal messages) over an older snapshot.
                response_msgs, _ = worker.result()
                return response_msgs, "cancelled"
            # The worker failed: nothing beyond the snapshot will arrive.
            logger.info("ACP worker failed after cancel: session=%s", turn.session_id)
            return completed, "cancelled"

        def persist_late_steps(
            done: asyncio.Future[tuple[list[Message], str | None]],
        ) -> None:
            try:
                # A failure can follow already-executed tools; retain their
                # yielded messages even if the worker cannot return normally.
                late_msgs = turn.completed
                if not done.cancelled() and done.exception() is None:
                    late_msgs, _ = done.result()
                pending = late_msgs[len(completed) :]
                for late_msg in pending:
                    log.append(late_msg)
                if pending or turn.hooks_write_log:
                    # A late assistant message can supersede the marker saved
                    # by prompt(). Keep CLI resume at the input prompt too.
                    from ..message import Message

                    log.append(Message("system", INTERRUPT_CONTENT))
            finally:
                self._draining_sessions.discard(turn.session_id)

        self._draining_sessions.add(turn.session_id)
        worker.add_done_callback(persist_late_steps)
        logger.info(
            "ACP worker did not stop within %.1fs of cancel: session=%s",
            _CANCEL_GRACE_S,
            turn.session_id,
        )
        return completed, "cancelled"

    async def load_session(
        self,
        session_id: str,
        cwd: str | None = None,
        mcp_servers: list[Any] | None = None,
        **kwargs: Any,
    ) -> Any:
        """Resume an existing conversation (ACP ``session/load``).

        Looks up the session by conversation ID, in memory first and then in
        the gptme logs directory. Per the ACP spec, the conversation is replayed
        to the client as ``session/update`` notifications before responding.
        Returns None if the session doesn't exist on disk, letting the client
        gracefully fall back to creating a new session via new_session().

        Args:
            session_id: Conversation ID (e.g. "2025-08-30-jumping-orange-walrus")
            cwd: Working directory the client opened the session in
            mcp_servers: MCP servers to connect to, as in new_session(). Only
                used when the conversation is loaded from disk; a session
                already in memory keeps the tools it was created with.

        Returns:
            LoadSessionResponse if session found, None otherwise
        """
        if not _import_acp():
            return None

        # Do not wait behind cancellation cleanup: callers must get the same
        # immediate refusal as loads racing a still-finishing prompt worker.
        if (
            self._session_is_finishing(session_id)
            or session_id in self._active_turns
            or session_id in self._active_commands
        ):
            # A recovering client must distinguish a draining worker from a
            # missing log. Preserve the normal null response for other clients.
            meta = kwargs.get("gptme")
            if isinstance(meta, dict) and meta.get("report_busy") is True:
                from acp.schema import LoadSessionResponse

                return LoadSessionResponse(field_meta={"gptme_session_busy": True})
            return None
        lock = self._session_load_locks.setdefault(session_id, asyncio.Lock())
        async with lock:
            if session_id in self._active_turns or session_id in self._active_commands:
                return None
            return await self._load_locked(session_id, cwd, mcp_servers)

    async def _load_locked(
        self,
        session_id: str,
        cwd: str | None,
        mcp_servers: list[Any] | None,
        replay: bool = True,
    ) -> Any:
        """Run _load_session() and clean up after a failure. Needs the load lock."""
        already_loaded = self._registry.get(session_id) is not None
        try:
            return await self._load_session(session_id, cwd, mcp_servers, replay)
        except (Exception, asyncio.CancelledError):
            # A failed disk restore never opened a usable session. Roll
            # back its state and clients, but preserve an existing session
            # when only its replay failed so the client can retry it.
            if not already_loaded:
                self._closing_sessions.add(session_id)
            raise
        finally:
            # cancel() must not wait for an executor still connecting a
            # server. This load keeps ownership and closes late clients.
            if session_id in self._closing_sessions:
                clients = list(self._session_mcp_clients.get(session_id, {}).values())
                try:
                    await self._close_mcp_clients(clients)
                finally:
                    self._cleanup_session(session_id)
                    self._closing_sessions.discard(session_id)

    async def _load_session(
        self,
        session_id: str,
        cwd: str | None,
        mcp_servers: list[Any] | None,
        replay: bool = True,
    ) -> Any:
        """Restore and replay a session while holding its load lock."""
        if self._session_is_finishing(session_id):
            logger.info("load_session: %s still finishing its turn", session_id[:16])
            return None

        # Check if already loaded in-memory
        if session := self._registry.get(session_id):
            logger.info("load_session: %s already in registry", session_id[:16])
            if session.log is not None:
                await self._replay_history(session_id, session.log)
            if session_id in self._closing_sessions:
                return None
            if cwd:
                session.cwd = str(Path(cwd).resolve())
            return self._build_load_session_response(session_id)

        # Try to load from persistent storage
        logs_dir = get_logs_dir()
        logdir = logs_dir / session_id
        logfile = logdir / "conversation.jsonl"

        if not logfile.exists():
            logger.info("load_session: %s not found on disk", session_id[:16])
            return None

        try:
            log = LogManager.load(
                logdir=logdir,
                create=False,
                lock=False,
            )
        except Exception as e:
            logger.warning("load_session: failed to load %s: %s", session_id[:16], e)
            return None

        read_only = False
        chat_config = None
        try:
            chat_config = ChatConfig.from_logdir(logdir, create_workspace=False)
            if not cwd and chat_config.workspace:
                cwd = str(chat_config.workspace)
            if chat_config._degraded or chat_config._logdir is None:
                # from_logdir does not raise for an unreadable or partly invalid
                # config.toml: it returns defaults, with no profile. The server
                # refuses to step such a conversation; here it may have named a
                # read-only profile, so fail closed.
                logger.warning(
                    "load_session: saved config for %s is degraded, loading read-only",
                    session_id[:16],
                )
                read_only = True
        except Exception as e:
            # Fail closed for the same reason. A conversation with no config.toml
            # does not raise.
            logger.warning(
                "load_session: cannot read config for %s, loading read-only: %s",
                session_id[:16],
                e,
            )
            read_only = True
        if chat_config is not None:
            try:
                read_only = read_only or is_read_only_profile(chat_config.agent_profile)
            except Exception as e:
                # Fail closed: a profile we cannot read may be read-only.
                logger.warning(
                    "load_session: cannot read profile %r for %s, loading read-only: %s",
                    chat_config.agent_profile,
                    session_id[:16],
                    e,
                )
                read_only = True

        # Cancellation clears the model along with the session. Reapply the
        # workspace override before preparing tools or sending the open banner.
        self._session_models.setdefault(session_id, self._workspace_model(cwd))

        # Raises like new_session() does: a host MCP server that cannot start
        # is a client configuration error, not a missing conversation.
        injected_tools, session_clients = await self._create_session_mcp_tools(
            mcp_servers
        )
        if session_id in self._closing_sessions:
            await self._close_mcp_clients(list(session_clients.values()))
            return None
        if injected_tools or session_clients or read_only:
            session_tools = [*(self._tools or get_tools()), *injected_tools]
            if read_only:
                self._read_only_sessions.add(session_id)
                session_tools = with_direct_function_calls(
                    restrict_tools_for_read_only(session_tools)
                )
                injected_tools = [t for t in injected_tools if t in session_tools]
            self._session_tools[session_id] = session_tools
            self._session_mcp_clients[session_id] = session_clients
        if injected_tools:
            # The saved prompt predates these tools. Add their descriptions to
            # model input only: persisting them would advertise unavailable tools
            # when a later process resumes with a different host configuration.
            self._session_tool_prompts[session_id] = _host_tool_prompt(
                injected_tools,
                prompted_tool_format(log.log) or "markdown",
                self._session_models.get(session_id, self._model),
            )

        self._registry.create(
            session_id, log=log, cwd=str(Path(cwd).resolve()) if cwd else None
        )
        self._session_mcp_servers[session_id] = mcp_servers
        self._stopped_sessions.pop(session_id, None)
        logger.info(
            f"load_session: restored {session_id[:16]} ({len(log.log)} messages)"
        )
        if not replay:  # the client still shows the conversation
            return None
        await self._replay_history(session_id, log)
        if session_id in self._closing_sessions:
            return None
        return self._build_load_session_response(session_id)

    async def _replay_history(self, session_id: str, log: LogManager) -> None:
        """Stream the visible conversation to the client, oldest first.

        User messages become ``user_message_chunk`` and assistant messages
        ``agent_message_chunk``. System messages (the system prompt, tool
        output) and hidden messages are not part of the visible thread.
        """
        self._last_chunk_role.pop(session_id, None)
        if not self._conn:
            return
        from acp.schema import UserMessageChunk

        for msg in log.log:
            if session_id in self._closing_sessions:
                return
            if msg.hide or not msg.content or msg.role not in ("user", "assistant"):
                continue
            shown = visible_text(msg)
            if not shown:
                continue
            # ACP concatenates adjacent same-role chunks. Preserve a paragraph
            # boundary even when skipped tool output separated the log entries,
            # or when an earlier load's banner was sent in the middle of this replay.
            previous_role = self._last_chunk_role.get(session_id)
            content = ("\n\n" if msg.role == previous_role else "") + shown
            self._last_chunk_role[session_id] = msg.role
            if msg.role == "user":
                update: Any = UserMessageChunk(
                    session_update="user_message_chunk",
                    content=text_block(content),
                )
            else:
                update = update_agent_message(text_block(content))
            try:
                await asyncio.wait_for(
                    self._conn.session_update(
                        session_id=session_id, update=update, source="gptme"
                    ),
                    timeout=_REPLAY_SEND_TIMEOUT_S,
                )
            except Exception as e:
                if session_id in self._closing_sessions:
                    # Match cancellation between sends; load_session owns cleanup.
                    return
                logger.warning("load_session: replay of %s stopped: %s", session_id, e)
                # Do not acknowledge restoration of a truncated visible history.
                # The registered log remains available for a full replay on retry.
                raise

    def _build_load_session_response(self, session_id: str) -> Any:
        """Build a LoadSessionResponse for a loaded session with modes and models.

        Ensures loaded sessions get the same modes/models state as new sessions,
        and schedules deferred notifications (available commands, model info).
        """
        from acp.schema import LoadSessionResponse

        # Initialize per-session model if not already set
        session_model = self._session_models.setdefault(session_id, self._model)

        # Build modes and models state (same as new_session)
        # Note: models field was removed from NewSessionResponse in ACP 0.11.0.
        modes = self._build_modes_state(session_id)
        models = self._build_models_state(session_model)

        # Schedule deferred notifications (commands, model info)
        session = self._registry.get(session_id)
        cwd = (session.cwd or "") if session else ""
        if self._conn:
            self._create_background_task(
                self._send_session_open_notifications(
                    session_id,
                    session_model,
                    cwd,
                    resumed=True,
                )
            )

        # LoadSessionResponse carries no session_id: the client named it.
        response_kwargs: dict[str, Any] = {"modes": modes}
        if models is not None:
            response_kwargs["models"] = models

        return LoadSessionResponse(**response_kwargs)

    def _cleanup_session(self, session_id: str) -> list[Any]:
        """Remove per-session state and return MCP clients that need closing.

        Cleans up _session_models, _session_modes, _tool_calls, and
        _permission_policies to prevent unbounded memory growth from
        accumulated sessions.
        """
        self._session_models.pop(session_id, None)
        self._last_chunk_role.pop(session_id, None)
        self._session_tools.pop(session_id, None)
        self._read_only_sessions.discard(session_id)
        self._session_tool_prompts.pop(session_id, None)
        self._session_mcp_servers.pop(session_id, None)
        clients = list(self._session_mcp_clients.pop(session_id, {}).values())
        self._session_modes.pop(session_id, None)
        self._tool_calls.pop(session_id, None)
        self._permission_policies.pop(session_id, None)
        self._session_commands_advertised.discard(session_id)
        self._registry.remove(session_id)
        return clients

    async def _close_mcp_clients(self, clients: list[Any]) -> None:
        """Close owned MCP clients without blocking the ACP event loop."""
        loop = asyncio.get_running_loop()
        for client in clients:
            try:
                await asyncio.wait_for(
                    loop.run_in_executor(None, client.close),
                    timeout=_MCP_CLIENT_CLOSE_TIMEOUT_S,
                )
            except TimeoutError:
                logger.warning("Timed out closing session MCP client")
            except Exception:
                logger.warning("Failed to close session MCP client", exc_info=True)

    async def shutdown(self) -> None:
        """Close host-supplied MCP clients for every active ACP session."""
        clients = [
            client
            for session_clients in self._session_mcp_clients.values()
            for client in session_clients.values()
        ]
        self._session_mcp_clients.clear()
        await self._close_mcp_clients(clients)

    async def cancel(
        self,
        session_id: str,
        **kwargs: Any,
    ) -> None:
        """Cancel an ongoing operation and clean up session state.

        The next prompt opens the conversation again (see reopen.py).

        Args:
            session_id: Session to cancel
        """
        logger.info("Cancelling session %s", session_id)
        reopen.remember(self, session_id)
        if session_id in self._closing_sessions:
            return
        self._closing_sessions.add(session_id)
        # Make the session unavailable before waking the cancelled prompt: a
        # client that sends the next prompt as soon as it sees "cancelled"
        # must not start a turn on MCP clients being closed below, only for
        # _cleanup_session to remove the session mid-turn. Its MCP clients
        # stay registered until closed, so shutdown() can still find them.
        self._registry.remove(session_id)
        # Stop the in-flight prompt turn: its worker stops at the next token,
        # tool call or step, and session/prompt answers "cancelled".
        if turn := self._active_turns.get(session_id):
            turn.cancel()
        # Close owned clients before dropping session state. close() interrupts
        # in-flight call_tool() and is itself time-bounded; if this await is
        # interrupted, shutdown can still find the clients in the session registry.
        lock = self._session_load_locks.setdefault(session_id, asyncio.Lock())
        if lock.locked():
            # The load's finally block owns eventual cleanup. Keep the closing
            # marker so neither another load nor prompt can reuse this session.
            return
        try:
            async with lock:
                clients = list(self._session_mcp_clients.get(session_id, {}).values())
                await self._close_mcp_clients(clients)
        finally:
            self._cleanup_session(session_id)
            self._closing_sessions.discard(session_id)

    async def list_sessions(
        self,
        cursor: str | None = None,
        cwd: str | None = None,
        **kwargs: Any,
    ) -> Any:
        """List available sessions from persistent storage.

        Returns sessions from disk (gptme logs directory), merged with any
        active in-memory sessions. Sessions are sorted by modification time
        (most recent first).
        """
        if not _import_acp():
            raise RuntimeError("agent-client-protocol package not installed")
        from acp.client.connection import (
            ListSessionsResponse,
        )
        from acp.schema import SessionInfo

        # Filter the complete metadata stream: a global limit before the cwd
        # filter hides older workspaces. Listing doesn't need token/cost scans.
        conversations = get_conversations(detail=False, include_test=False)
        workspace_filter = Path(cwd).resolve() if cwd else None
        # Preserve the unfiltered listing's existing disk-conversation bound.
        listed_conversations = (
            conversations if workspace_filter else islice(conversations, 50)
        )

        # Build session list, merging disk metadata with in-memory state
        active_ids = set(self._registry.list_sessions())
        sessions: list[Any] = []

        for conv in listed_conversations:
            # Prefer in-memory cwd (set at session creation) over disk workspace
            in_memory = self._registry.get(conv.id)
            session_cwd = (
                (in_memory.cwd or "")
                if in_memory and in_memory.cwd
                else (conv.workspace if conv.workspace != "." else "")
            )

            # Compare canonical paths, including legacy in-memory cwd values.
            if workspace_filter and (
                not session_cwd or Path(session_cwd).resolve() != workspace_filter
            ):
                active_ids.discard(conv.id)
                continue

            sessions.append(
                SessionInfo(
                    session_id=conv.id,
                    cwd=session_cwd,
                    title=conv.name if conv.name != conv.id else None,
                    updated_at=datetime.fromtimestamp(
                        conv.modified, tz=timezone.utc
                    ).isoformat(),
                )
            )
            active_ids.discard(conv.id)

        # Add any in-memory sessions not yet on disk
        for sid in active_ids:
            in_memory = self._registry.get(sid)
            session_cwd = (in_memory.cwd or "") if in_memory else ""
            if workspace_filter and (
                not session_cwd or Path(session_cwd).resolve() != workspace_filter
            ):
                continue
            sessions.append(
                SessionInfo(
                    session_id=sid,
                    cwd=session_cwd,
                    updated_at=(
                        in_memory.last_activity.isoformat() if in_memory else None
                    ),
                )
            )

        return ListSessionsResponse(sessions=sessions)

    async def authenticate(
        self,
        method_id: str,
        **kwargs: Any,
    ) -> None:
        """Handle authentication request (not supported)."""
        logger.warning("authenticate not implemented: %s", method_id)
        return

    async def set_session_model(
        self,
        model_id: str,
        session_id: str,
        **kwargs: Any,
    ) -> None:
        """Set the model for a specific session."""
        logger.info("set_session_model: session=%s, model=%s", session_id, model_id)
        self._session_models[session_id] = model_id
        if stopped := self._stopped_sessions.get(session_id):
            stopped.model = model_id
        return

    async def set_session_mode(
        self,
        mode_id: str,
        session_id: str,
        **kwargs: Any,
    ) -> None:
        """Set the mode for a session.

        Supported modes:
        - default: Interactive mode (tools require confirmation)
        - auto: Autonomous mode (tools run without confirmation)
        """
        valid_modes = {"default", "auto"}
        if mode_id not in valid_modes:
            logger.warning(
                f"set_session_mode: unknown mode {mode_id!r}, ignoring. "
                f"Valid modes: {valid_modes}"
            )
            return
        logger.info("set_session_mode: session=%s, mode=%s", session_id, mode_id)
        self._session_modes[session_id] = mode_id
        if stopped := self._stopped_sessions.get(session_id):
            stopped.mode = mode_id

    async def ext_method(
        self,
        method: str,
        params: dict[str, Any],
    ) -> dict[str, Any]:
        """Handle extension method calls."""
        logger.warning("ext_method not implemented: %s", method)
        return {}

    async def ext_notification(
        self,
        method: str,
        params: dict[str, Any],
    ) -> None:
        """Handle extension notifications."""
        logger.debug("ext_notification: %s", method)


def create_agent() -> GptmeAgent:
    """Create a new GptmeAgent instance.

    Returns:
        Configured GptmeAgent
    """
    return GptmeAgent()
