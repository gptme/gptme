"""Tool confirmation hook system.

This module provides the hook infrastructure for tool confirmations,
allowing different confirmation implementations (CLI, Server, Auto) to be
plugged in via the hook system.

Usage:
    - CLI: Register cli_confirm_hook for terminal-based confirmation
    - Server: Register server_confirm_hook for SSE event-based confirmation
    - Autonomous: No hook registered (or auto_confirm_hook for explicit auto-confirm)
"""

import logging
import os
import threading
from collections.abc import Generator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, replace
from enum import Enum
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol, cast

if TYPE_CHECKING:
    from ..message import Message
    from ..tools.base import ToolUse

logger = logging.getLogger(__name__)


# ============================================================================
# Centralized Auto-Confirm State (Thread-Safe via ContextVars)
# ============================================================================
# Using ContextVars for thread safety in server mode where multiple
# requests may be processed concurrently. Each thread/context gets
# its own auto-confirm state.

_auto_override: ContextVar[bool] = ContextVar("auto_override", default=False)
_auto_count: ContextVar[int] = ContextVar("auto_count", default=0)
# Identity of a ToolUse already confirmed by a direct executor (MCP). Nested
# get_confirmation() calls from tool.execute() must not re-dispatch hooks.
_preconfirmed_tool_use: ContextVar["ToolUse | None"] = ContextVar(
    "preconfirmed_tool_use", default=None
)


@contextmanager
def preconfirmed(tool_use: "ToolUse") -> Generator[None, None, None]:
    """Mark *tool_use* as already confirmed for nested get_confirmation() calls.

    Direct executors (the MCP server) confirm once at the boundary, then call
    ``tool.execute()`` which may confirm again internally. Wrap the execute so
    TOOL_CONFIRM hooks fire exactly once per operation.
    """
    token = _preconfirmed_tool_use.set(tool_use)
    try:
        yield
    finally:
        _preconfirmed_tool_use.reset(token)


def set_auto_confirm(count: int | None = None) -> None:
    """Set auto-confirm mode.

    Args:
        count: Number of operations to auto-confirm, or None for infinite
    """
    if count is None:
        _auto_override.set(True)
    else:
        _auto_count.set(count)


def reset_auto_confirm() -> None:
    """Reset auto-confirm state to defaults."""
    _auto_override.set(False)
    _auto_count.set(0)


def check_auto_confirm() -> tuple[bool, str | None]:
    """Check if auto-confirm is active and decrement counter if needed.

    Returns:
        Tuple of (should_auto_confirm, message_or_none)
    """
    if _auto_override.get():
        return True, None
    count = _auto_count.get()
    if count > 0:
        _auto_count.set(count - 1)
        return True, f"Auto-confirmed, {count - 1} left"
    return False, None


def is_auto_confirm_active() -> bool:
    """Check if auto-confirm mode is active (without decrementing)."""
    return _auto_override.get() or _auto_count.get() > 0


class ConfirmAction(str, Enum):
    """Actions that can be taken on a tool confirmation request."""

    CONFIRM = "confirm"  # Execute the tool
    SKIP = "skip"  # Skip execution
    EDIT = "edit"  # Edit content and execute


@dataclass
class ConfirmationResult:
    """Result of a tool confirmation request.

    Attributes:
        action: The action to take (confirm, skip, edit)
        edited_content: If action is EDIT, the edited content
        message: Optional message to include (e.g., "skipped by user")
        human: Whether a person answered this very request. Opt-in and False by
            default: a hook sets it only on the branch that read a person's
            answer, never on auto-confirm, read-only or no-hook paths.
        ends_turn: Whether a skip hands control back, as a person's "no" does.
            False lets the model read the reason and go on.
    """

    action: ConfirmAction
    edited_content: str | None = None
    message: str | None = None
    human: bool = False
    ends_turn: bool = True

    @classmethod
    def confirm(cls, *, human: bool = False) -> "ConfirmationResult":
        """Create a confirmation result that confirms execution."""
        return cls(action=ConfirmAction.CONFIRM, human=human)

    @classmethod
    def skip(cls, message: str | None = None) -> "ConfirmationResult":
        """Create a confirmation result that skips execution."""
        return cls(action=ConfirmAction.SKIP, message=message or "Operation skipped")

    @classmethod
    def edit(cls, edited_content: str) -> "ConfirmationResult":
        """Create a confirmation result with edited content."""
        return cls(action=ConfirmAction.EDIT, edited_content=edited_content)


class ToolConfirmHook(Protocol):
    """Protocol for tool confirmation hooks.

    Tool confirmation hooks are different from other hooks:
    - They RETURN a ConfirmationResult instead of yielding Messages
    - They are blocking (wait for user/client decision)
    - Multiple hooks can be registered with different priorities
    - Hooks are tried in priority order (highest first)
    - Returning None falls through to the next hook
    - First non-None result is used

    This enables tool-specific auto-approve hooks (high priority) to
    confirm allowlisted operations before falling through to CLI/server
    hooks for user confirmation.

    Args:
        tool_use: The tool execution to confirm
        preview: Optional preview of what will be executed
        workspace: Workspace directory (optional)

    Returns:
        ConfirmationResult to handle the confirmation, or None to fall through
        to the next hook in priority order.
    """

    def __call__(
        self,
        tool_use: "ToolUse",
        preview: str | None = None,
        workspace: Path | None = None,
    ) -> ConfirmationResult | None: ...


def confirm(msg: str, default: bool = True) -> bool:
    """Simple confirmation helper for tools.

    This is a convenience wrapper around get_confirmation() for tools that
    need to ask yes/no questions during execution. The current ToolUse is
    obtained from context.

    Args:
        msg: The confirmation message to show
        default: Default action if no hooks registered (True=confirm)

    Returns:
        True if confirmed, False otherwise
    """
    result = get_confirmation(preview=msg, default_confirm=default)
    return result.action == ConfirmAction.CONFIRM


def approved_by_human(result: ConfirmationResult) -> bool:
    """Whether a person, not an auto-confirm path, approved the current call.

    Either they answered this confirmation, or they approved the running ToolUse
    before it started (typed it as a command, or confirmed it in a server client).
    """
    from ..tools.base import get_current_tool_use

    if result.action != ConfirmAction.CONFIRM:
        return False
    tool_use = get_current_tool_use()
    return result.human or (tool_use is not None and tool_use._human_approved)


_GENERIC_SKIP_MESSAGES = frozenset({"Operation skipped", "Declined by user"})


def skip_reason(result: ConfirmationResult) -> str | None:
    """Return a skip's custom explanation, or None for a generic decline.

    ConfirmationResult.skip() fills an omitted message with "Operation
    skipped", and get_confirmation() maps a boolean False hook return to
    "Declined by user". Those, and DECLINED_CONTENT itself, say nothing beyond
    the decline, so callers that already report the decline should not repeat
    them.
    """
    from ..constants import DECLINED_CONTENT

    message = (result.message or "").strip()
    if not message or message in _GENERIC_SKIP_MESSAGES or message == DECLINED_CONTENT:
        return None
    return message


def declined_message(result: ConfirmationResult) -> "Message":
    """Return the one result message for a call or follow-up question refused.

    A plain "no" reports DECLINED_CONTENT, on which the chat loop and the TUI
    stop the turn. A hook's own reason is for the model to read, so it goes on.
    """
    from ..constants import DECLINED_CONTENT
    from ..message import Message

    return Message(
        "system",
        skip_reason(result) or DECLINED_CONTENT,
        metadata={"tool_status": "denied"},
    )


def decline_messages(result: ConfirmationResult) -> "Generator[Message, None, None]":
    """Yield what a tool reports for a call that was not confirmed.

    A hook's own reason comes first (#6729). DECLINED_CONTENT, which the chat
    loop and the TUI match exactly to stop the turn, follows unless the skip
    lets the model go on.
    """
    from ..constants import DECLINED_CONTENT
    from ..message import Message

    reason = skip_reason(result)
    if reason:
        yield Message("system", reason, metadata={"tool_status": "denied"})
    if result.ends_turn or not reason:
        yield Message("system", DECLINED_CONTENT, metadata={"tool_status": "denied"})


def get_confirmation(
    tool_use: "ToolUse | None" = None,
    preview: str | None = None,
    workspace: Path | None = None,
    default_confirm: bool = True,
    preview_header: str | None = None,
) -> ConfirmationResult:
    """Get confirmation for a tool execution via hooks.

    This function triggers the TOOL_CONFIRM hook and handles the result.
    If no hook is registered, returns auto-confirm (for autonomous mode).

    Args:
        tool_use: The tool to confirm. If None, uses current ToolUse from context.
        preview: Optional preview content
        workspace: Workspace directory
        default_confirm: Whether to auto-confirm if no hook is registered
        preview_header: Non-editable metadata displayed separately from preview

    Returns:
        ConfirmationResult indicating the action to take
    """
    from ..tools.base import get_current_tool_use
    from . import HookType, get_hooks

    # Get tool_use from context if not provided
    if tool_use is None:
        tool_use = get_current_tool_use()
        if tool_use is None:
            # No tool context available - auto-confirm or skip based on default
            if default_confirm:
                logger.debug("No tool_use in context, auto-confirming")
                return ConfirmationResult.confirm()
            logger.debug("No tool_use in context, auto-skipping")
            return ConfirmationResult.skip("No tool context available")

    if _preconfirmed_tool_use.get() is tool_use:
        logger.debug("ToolUse already confirmed, skipping TOOL_CONFIRM re-dispatch")
        return ConfirmationResult.confirm()

    # Preserve the original ToolUse identity for preconfirmed checks above and
    # keep hook signatures unchanged: carry display metadata on a local copy.
    if preview_header is not None:
        from ..config.trust import sanitize_for_prompt

        # Headers interpolate model-chosen names and paths; control characters
        # could redraw the prompt and hide what is being confirmed.
        tool_use = replace(
            tool_use,
            confirmation_header=sanitize_for_prompt(
                preview_header, allow_newlines=True
            ),
        )

    # Get registered TOOL_CONFIRM hooks
    hooks = get_hooks(HookType.TOOL_CONFIRM)
    enabled_hooks = [h for h in hooks if h.enabled]

    if not enabled_hooks:
        # No confirmation hook registered - autonomous mode
        # Auto-confirm or auto-skip based on default
        if default_confirm:
            logger.debug("No confirmation hook registered, auto-confirming")
            return ConfirmationResult.confirm()
        logger.debug("No confirmation hook registered, auto-skipping")
        return ConfirmationResult.skip("No confirmation hook registered")

    # Try hooks in priority order, falling through if a hook returns None
    for hook in enabled_hooks:
        try:
            logger.debug(f"Calling confirmation hook '{hook.name}'")
            # Cast to ToolConfirmHook - we know it's this type because we only
            # get hooks registered for TOOL_CONFIRM
            confirm_func = cast(ToolConfirmHook, hook.func)
            result = confirm_func(tool_use, preview, workspace)

            if result is None:
                # Hook declined to handle this confirmation, try next hook
                logger.debug(f"Hook '{hook.name}' returned None, trying next hook")
                continue

            if isinstance(result, ConfirmationResult):
                return result
            if isinstance(result, bool):
                # Backward compatibility: simple boolean return
                return (
                    ConfirmationResult.confirm()
                    if result
                    else ConfirmationResult.skip("Declined by user")
                )
            logger.warning(
                f"Confirmation hook '{hook.name}' returned unexpected type: {type(result)}"
            )
            # Treat unexpected types as "pass through"
            continue

        except Exception as e:
            logger.exception(f"Error in confirmation hook '{hook.name}'")
            # On error, skip to be safe
            return ConfirmationResult.skip(f"Error: {e}")

    # No hook handled the confirmation - apply default behavior
    if default_confirm:
        logger.debug("No hook handled confirmation, auto-confirming")
        return ConfirmationResult.confirm()
    logger.debug("No hook handled confirmation, auto-skipping")
    return ConfirmationResult.skip("No confirmation hook handled the request")


# ============================================================================
# Session Confirmation Mode Propagation to Subagents (#6729)
# ============================================================================
# Subagents run non-interactively (thread children call chat(interactive=False,
# no_confirm=True); subprocess children are started with -n). When the parent
# session asks the user before running tools, its subagents must not silently
# auto-confirm what the user was never asked about. The mode is recorded per
# execution context, so concurrent top-level sessions in one process (server
# conversations, programmatic chat() calls in threads) do not overwrite each
# other. A process-wide value is kept as the fallback for contexts that never
# recorded a mode (e.g. server worker threads that do not inherit the startup
# context), and it is only ever raised to True by a confirming session. The
# spawning session captures its mode before starting launcher threads and
# passes it to the child; subprocess children receive it through
# SUBAGENT_REQUIRE_CONFIRMATION_ENV.

SUBAGENT_REQUIRE_CONFIRMATION_ENV = "GPTME_SUBAGENT_REQUIRE_CONFIRMATION"
_SUBAGENT_AGENT_ID_ENV = "GPTME_SUBAGENT_AGENT_ID"
SUBAGENT_FAIL_CLOSED_HOOK = "subagent.fail_closed_confirm"
SUBAGENT_SERVER_READ_HOOK = "subagent.server_read_check"

_confirmation_mode_lock = threading.Lock()
_session_requires_confirmation = False
_session_is_server = False
_context_requires_confirmation: ContextVar[bool | None] = ContextVar(
    "gptme_session_requires_confirmation", default=None
)
_context_is_server: ContextVar[bool | None] = ContextVar(
    "gptme_session_is_server", default=None
)
# True while running a tool of a session whose user waived confirmation for
# everything by other means than _auto_override (server policy or client).
_confirmation_waived: ContextVar[bool] = ContextVar(
    "gptme_confirmation_waived", default=False
)
_subagent_thread = threading.local()


def set_session_requires_confirmation(required: bool, *, server: bool = False) -> None:
    """Record whether the top-level session requires interactive confirmation.

    Records the mode in the current execution context and in the process-wide
    fallback. Explicitly setting False also clears the fallback.
    """
    global _session_requires_confirmation, _session_is_server
    effective_server = server and required
    _context_requires_confirmation.set(required)
    _context_is_server.set(effective_server)
    with _confirmation_mode_lock:
        _session_requires_confirmation = required
        _session_is_server = effective_server


def _record_session_requires_confirmation(
    required: bool, *, server: bool = False
) -> None:
    """Record a session's mode from init(): context-local, fallback only raised."""
    global _session_requires_confirmation, _session_is_server
    effective_server = server and required
    _context_requires_confirmation.set(required)
    _context_is_server.set(effective_server)
    if required:
        with _confirmation_mode_lock:
            _session_requires_confirmation = True
            if effective_server:
                _session_is_server = True


def set_confirmation_waived(waived: bool) -> None:
    """Record whether this context's user waived confirmation for every call.

    Only an unlimited approval counts. An approval of this one call or of the
    next N calls must not extend to everything a subagent then runs.
    """
    _confirmation_waived.set(waived)


@contextmanager
def confirmation_waived(waived: bool) -> Generator[None, None, None]:
    """Scope ``_confirmation_waived`` to a single tool execution."""
    token = _confirmation_waived.set(waived)
    try:
        yield
    finally:
        _confirmation_waived.reset(token)


def inherit_confirmation_mode(required: bool, *, server: bool = False) -> None:
    """Record the spawning session's mode in a thread subagent's own context.

    Nested subagents read it there. Leaves the process-wide fallback alone.
    """
    _context_requires_confirmation.set(required)
    _context_is_server.set(server and required)


def session_requires_confirmation() -> bool:
    """Whether the current session requires interactive confirmation.

    False once the user approved everything ("always" in the CLI and TUI, or
    the server equivalents): the session no longer asks, so neither must its
    subagents refuse. Otherwise uses the mode recorded in the current execution
    context, falling back to the process-wide value when this context never
    recorded one.
    """
    if _auto_override.get() or _confirmation_waived.get():
        return False
    value = _context_requires_confirmation.get()
    if value is not None:
        return value
    with _confirmation_mode_lock:
        return _session_requires_confirmation


def session_uses_server_read_checks() -> bool:
    """Whether subagents must also apply server ``read`` risk checks."""
    if not session_requires_confirmation():
        return False
    value = _context_is_server.get()
    if value is not None:
        return value
    with _confirmation_mode_lock:
        return _session_is_server


def record_chat_confirmation_mode(
    *, interactive: bool, no_confirm: bool, server: bool = False
) -> None:
    """Record the confirmation mode of a session for its subagents.

    Called at the start of every ``init()``, which both the CLI ``chat()`` and
    the TUI (``init()`` then ``step()``) and the server go
    through. Subagent sessions never overwrite
    the mode: thread children are marked with ``subagent_thread()`` and run
    ``chat(interactive=False, no_confirm=True)``; a managed subprocess child is
    identified by ``GPTME_SUBAGENT_AGENT_ID`` and takes the mode its parent
    propagated through the environment, because ``-n`` forces it
    non-interactive (which implies ``--no-confirm``).
    """
    if getattr(_subagent_thread, "active", False):
        return
    if os.environ.get(_SUBAGENT_AGENT_ID_ENV):
        env_val = os.environ.get(SUBAGENT_REQUIRE_CONFIRMATION_ENV)
        _record_session_requires_confirmation(
            env_val in ("1", "server"),
            server=env_val == "server",
        )
        return
    # Server/WebUI sessions confirm through server_confirm, registered by
    # init_hooks() when server and not no_confirm.
    _record_session_requires_confirmation(
        (interactive or server) and not no_confirm,
        server=server and not no_confirm,
    )


@contextmanager
def subagent_thread() -> Generator[None, None, None]:
    """Mark the current thread as running a thread-mode subagent."""
    previous = getattr(_subagent_thread, "active", False)
    _subagent_thread.active = True
    try:
        yield
    finally:
        _subagent_thread.active = previous


def subagent_fail_closed_confirm(
    tool_use: "ToolUse",
    preview: str | None = None,
    workspace: Path | None = None,
) -> ConfirmationResult:
    """Skip tool calls that would need the user's confirmation (#6729).

    Registered in subagents whose parent session confirms interactively, in
    place of the parent's prompt (a subagent cannot prompt). Higher-priority
    hooks still decide first: guardrails can block, and the shell allowlist can
    approve. Read-only builtin tools are auto-confirmed exactly as the CLI
    prompt does.
    """
    from ..tools import get_tool

    tool = get_tool(tool_use.tool)
    if tool and tool.read_only and not tool.is_mcp:
        return ConfirmationResult.confirm()
    result = ConfirmationResult.skip(
        f"Skipped {tool_use.tool}: this call requires confirmation, and the "
        "parent session asks the user before running tools. Subagents cannot "
        "prompt, so unconfirmed calls are not run. Run it in the main session, "
        "allowlist it, or start gptme with --no-confirm."
    )
    # Nobody is there to take over: let the subagent read why and report back.
    result.ends_turn = False
    return result


def subagent_server_read_pre_hook(data: Any) -> Generator[Any, None, None]:
    """TOOL_EXECUTE_PRE hook: apply server read-path checks to server subagents (#6729).

    ``read`` never calls ``TOOL_CONFIRM``, so a subagent spawned by a confirming
    server session would otherwise read files outside the workspace without the
    parent's approval check. A shell command is checked as well: the CLI
    allowlist (priority 10) approves ``cat ../secret.txt`` before the
    fail-closed hook is consulted, while the web UI would ask (#7359).
    """
    tool_use = getattr(data, "tool_use", None)
    if tool_use is None or tool_use.tool not in ("read", "shell"):
        return
    name = tool_use.tool

    # The hook runner logs an exception and goes on, which would let the read
    # through unchecked: a check that fails must deny it here.
    try:
        from ..server.risk_approval import assess_tool_risk
        from ..util.workspace import current_workspace, get_session_workspace

        # Relative paths open in the session's live directory, which the child's
        # shell may have moved out of the workspace.
        cwd = current_workspace()
        # The session's fixed root first: ``data.workspace`` comes from the child's
        # log folder, which is not the directory the parent gave it to work in.
        workspace = get_session_workspace() or getattr(data, "workspace", None) or cwd
        allowed = assess_tool_risk(tool_use, workspace, cwd=cwd) is not None
    except Exception:
        logger.exception("Could not check a subagent's %s; denying it", name)
        data.deny(
            f"Skipped {name}: the check whether this {name} requires "
            "confirmation failed, and subagents cannot prompt. Run it in the "
            "main session."
        )
        return
    if allowed:
        return
    if name == "shell":
        # Most refused commands never leave the workspace (``make test``), so
        # don't send the subagent looking for a path problem.
        data.deny(
            "Skipped shell: this command requires confirmation, and the parent "
            "server session asks the user before running it. Without asking, "
            "only allowlisted commands that stay inside the workspace run. "
            "Subagents cannot prompt, so unconfirmed commands are not run. Run "
            "it in the main session, or start gptme with --no-confirm."
        )
    else:
        data.deny(
            "Skipped read: this read requires confirmation, and the parent "
            "server session asks the user before reading outside the "
            "workspace. Subagents cannot prompt, so unconfirmed reads are "
            "not run."
        )
    return
    yield  # make generator (hook protocol shape)


def register_subagent_fail_closed_confirm(*, server_read_checks: bool = False) -> None:
    """Register the fail-closed confirmation hook in the current context."""
    from . import HookType, register_hook

    register_hook(
        name=SUBAGENT_FAIL_CLOSED_HOOK,
        hook_type=HookType.TOOL_CONFIRM,
        func=subagent_fail_closed_confirm,
        # Below cli_confirm (0) and the shell allowlist (10), so every hook
        # that can approve or block a call is consulted first.
        priority=-100,
        enabled=True,
    )
    if server_read_checks:
        register_hook(
            name=SUBAGENT_SERVER_READ_HOOK,
            hook_type=HookType.TOOL_EXECUTE_PRE,
            func=subagent_server_read_pre_hook,
            # Below guardrails (200) so secret-path denials still fire first.
            priority=100,
            enabled=True,
        )
