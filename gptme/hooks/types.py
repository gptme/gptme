"""Type definitions for the hook system.

Contains Protocol classes, enums, dataclasses, and type aliases used
throughout the hook infrastructure.
"""

import contextvars
import logging
import threading
from collections.abc import Generator
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import (
    TYPE_CHECKING,
    Any,
    Literal,
    Protocol,
)

from ..message import Message
from .confirm import ToolConfirmHook
from .elicitation import ElicitationHook

logger = logging.getLogger(__name__)

if TYPE_CHECKING:
    from ..logmanager import Log, LogManager  # fmt: skip
    from ..tools.base import ToolUse  # fmt: skip


@dataclass
class ToolExecuteData:
    """Base data for tool execution hooks.

    Shared fields between TOOL_EXECUTE_PRE and TOOL_EXECUTE_POST.
    """

    log: "Log | None" = None
    workspace: Path | None = None
    tool_use: "ToolUse | None" = None


@dataclass
class ToolExecutePreData(ToolExecuteData):
    """Data passed to TOOL_EXECUTE_PRE hooks.

    A hook that decides a call must not run calls :meth:`deny`. This is the
    central policy seam: it fires for every tool, before any tool-specific
    confirmation, so a hook does not have to become the confirmer (and consume
    the user's decision) to block a call.
    """

    denials: list[str] = field(default_factory=list)

    def deny(self, reason: str) -> None:
        """Prevent execution, using a fallback explanation for blank reasons."""
        reason = reason.strip() or "Denied by policy"
        if reason not in self.denials:
            self.denials.append(reason)

    @property
    def denied(self) -> bool:
        return bool(self.denials)


@dataclass
class ToolExecutePostData(ToolExecuteData):
    """Data passed to TOOL_EXECUTE_POST hooks.

    Extends the base with tool result messages so post-hooks can inspect
    what the tool actually returned.
    """

    result_msgs: tuple["Message", ...] | None = None


@dataclass
class TurnBlockedData:
    """Data passed to TURN_BLOCKED observation hooks.

    Fired when the agent is about to block on human input, before the
    blocking call. This is a non-terminal observation event: hooks must not
    answer the prompt (that would act on the human's behalf). Use it to
    notify an out-of-band channel that attention is needed.
    """

    kind: Literal["confirmation", "elicitation"]
    summary: str
    tool: str | None = None


class StopPropagation:
    """Sentinel class that hooks can yield to stop execution of lower-priority hooks.

    Usage::

        def my_hook():
            if some_condition_failed:
                yield Message("system", "Error occurred")
                yield StopPropagation()  # Stop remaining hooks
    """


class HookType(str, Enum):
    """Types of hooks that can be registered.

    Hook names follow OpenCode-style dot-notation for namespacing:
    - <category>.<event> or <category>.<action>.<event>

    Terminology (see docs/glossary.md for details):
    - Turn: Complete user-assistant exchange (may contain multiple steps)
    - Step: Single LLM generation + tool execution cycle

    Naming conventions:
    - PRE/POST: Used consistently for timing around events
    - START/END: Reserved for session lifecycle only

    Examples:
    - step.pre: Before each step in a turn
    - step.post: After each step (before next step)
    - turn.pre: Before turn begins (once per turn)
    - turn.post: After all steps complete (once per turn)
    - tool.execute.pre: Before executing any tool
    - session.start: At session start
    """

    # Step/Turn lifecycle (formerly MESSAGE_* hooks)
    # Step: Single LLM generation + tool execution cycle within a turn
    STEP_PRE = "step.pre"  # Before each step in a turn
    STEP_POST = "step.post"  # After each step (before next step)
    # Turn: Complete user-assistant exchange
    TURN_PRE = "turn.pre"  # Before turn begins (once per turn)
    TURN_POST = "turn.post"  # After all steps complete (once per turn)
    # Transform: Modify message content before storage/display
    # Applied after assistant response, allows hook to rewrite content.
    # The transform persists (modifies the stored message).
    MESSAGE_TRANSFORM = "message.transform"

    # Tool lifecycle
    TOOL_EXECUTE_PRE = "tool.execute.pre"  # Before executing any tool
    TOOL_EXECUTE_POST = "tool.execute.post"  # After executing any tool
    # Transform: Modify tool execution (input/output)
    TOOL_TRANSFORM = "tool.transform"

    # File operations
    FILE_SAVE_PRE = "file.save.pre"  # Before saving a file
    FILE_SAVE_POST = "file.save.post"  # After saving a file
    FILE_PATCH_PRE = "file.patch.pre"  # Before patching a file
    FILE_PATCH_POST = "file.patch.post"  # After patching a file

    # Session lifecycle (START/END for long-duration events)
    SESSION_START = "session.start"  # At session start
    SESSION_END = "session.end"  # At session end

    # Generation
    GENERATION_PRE = "generation.pre"  # Before generating response
    GENERATION_POST = "generation.post"  # After generating response
    GENERATION_CHUNK = "generation.chunk"  # On each streamed response line
    GENERATION_INTERRUPT = "generation.interrupt"  # Interrupt generation

    # Loop control
    LOOP_CONTINUE = "loop.continue"  # Decide whether/how to continue the chat loop

    # Directory tracking
    CWD_CHANGED = "cwd.changed"  # Working directory changed during tool execution

    # Cache events
    CACHE_INVALIDATED = "cache.invalidated"  # Prompt cache was invalidated

    # Tool confirmation (different from other hooks - returns data, not yields Messages)
    TOOL_CONFIRM = "tool.confirm"  # Confirm tool execution before running

    # Elicitation (agent requests structured input from user)
    ELICIT = "elicit"  # Agent requests user input (text, choice, secret, form, etc.)

    # Non-terminal observation: the agent is about to block waiting for human
    # input (tool confirmation or elicitation). Fires just before the blocking
    # call, so an out-of-band sink (e.g. phone notification) can raise
    # attention. Hooks must NOT answer the prompt — that would act on the
    # human's behalf.
    TURN_BLOCKED = "turn.blocked"


# Hook types that gptme declares but never triggers. Registering one of these
# logs a warning instead of silently doing nothing (gptme/gptme#5091). Wiring a
# hook type means adding its trigger and removing it from this mapping; a
# static test (tests/test_hook_fire_sites.py) keeps the two in sync.
UNFIRED_HOOK_TYPES: dict[HookType, str] = {
    HookType.STEP_POST: (
        "not wired in any loop yet; use TOOL_EXECUTE_POST (after each tool) "
        "or TURN_POST (after the turn) instead"
    ),
    HookType.MESSAGE_TRANSFORM: (
        "deprecated, never implemented: it has no defined signature or call "
        "site and will be removed"
    ),
    HookType.TOOL_TRANSFORM: (
        "deprecated, never implemented: use TOOL_EXECUTE_PRE to inspect or "
        "deny a call; it will be removed"
    ),
    HookType.GENERATION_INTERRUPT: (
        "deprecated, never implemented: it has no defined signature or call "
        "site and will be removed"
    ),
}


# Protocol classes for different hook signatures
class SessionStartHook(Protocol):
    """Hook called at session start with logdir, workspace, and initial messages."""

    def __call__(
        self,
        logdir: Path,
        workspace: Path | None,
        initial_msgs: list[Message],
    ) -> Generator[Message | StopPropagation, None, None]: ...


class SessionEndHook(Protocol):
    """Hook called at session end with logdir and manager."""

    def __call__(
        self, manager: "LogManager"
    ) -> Generator[Message | StopPropagation, None, None]: ...


class ToolExecutePreHook(Protocol):
    """Hook called before tool execution.

    Receives a single ToolExecutePreData object instead of positional args,
    so adding new fields never breaks existing hook signatures.

    Args:
        data: Pre-execution context (log, workspace, tool_use).
    """

    def __call__(
        self,
        data: ToolExecutePreData,
    ) -> Generator[Message | StopPropagation, None, None]: ...


class ToolExecutePostHook(Protocol):
    """Hook called after tool execution.

    Receives a single ToolExecutePostData object that includes the tool's
    result messages in addition to the execution context.

    Args:
        data: Post-execution context (log, workspace, tool_use, result_msgs).
    """

    def __call__(
        self,
        data: ToolExecutePostData,
    ) -> Generator[Message | StopPropagation, None, None]: ...


# ToolExecuteHook kept as union alias for backward compat in HookFunc
ToolExecuteHook = ToolExecutePreHook | ToolExecutePostHook


class MessageProcessHook(Protocol):
    """Hook called before/after message processing.

    Args:
        manager: Conversation manager with log and workspace
    """

    def __call__(
        self, manager: "LogManager"
    ) -> Generator[Message | StopPropagation, None, None]: ...


class LoopContinueHook(Protocol):
    """Hook called to decide whether to continue the chat loop.

    Args:
        manager: Conversation manager with log and workspace
        interactive: Whether in interactive mode
        prompt_queue: Queue of pending prompts
        no_confirm: Whether tool confirmations are skipped (--no-confirm / -y mode)
    """

    def __call__(
        self,
        manager: "LogManager",
        interactive: bool,
        prompt_queue: Any,
        no_confirm: bool = False,
    ) -> Generator[Message | StopPropagation, None, None]: ...


class GenerationPreHook(Protocol):
    """Hook called before generating response.

    Args:
        messages: List of conversation messages
        workspace: Workspace directory path (optional)
        manager: Conversation manager (optional, currently always None)
        model: Fully-qualified model name used for this generation (optional)
    """

    def __call__(
        self,
        messages: list[Message],
        **kwargs: Any,
    ) -> Generator[Message | StopPropagation, None, None]: ...


class GenerationPostHook(Protocol):
    """Hook called after generating response.

    Args:
        message: The generated message
        workspace: Workspace directory path (optional)
    """

    def __call__(
        self,
        message: Message,
        **kwargs: Any,
    ) -> Generator[Message | StopPropagation, None, None]: ...


class GenerationChunkHook(Protocol):
    """Hook called for each line of a streaming response, as it streams.

    Fires only during streamed generation, once per response line (thinking
    content is already filtered out). Lets plugins react incrementally, e.g.
    speaking sentences as they arrive instead of waiting for generation.post.

    Args:
        chunk: The streamed text chunk (typically one line, may include a
            trailing newline).
        workspace: Workspace directory path (optional).
    """

    def __call__(
        self,
        chunk: str,
        **kwargs: Any,
    ) -> Generator[Message | StopPropagation, None, None]: ...


class CacheInvalidatedHook(Protocol):
    """Hook called when prompt cache is invalidated.

    This is triggered after operations that invalidate the prompt cache,
    such as auto-compaction. Plugins can use this hook to update their
    state (e.g., re-evaluate attention tiers) at the optimal time.

    Args:
        manager: Conversation manager with log and workspace
        reason: Reason for cache invalidation (e.g., "compact", "edit")
        tokens_before: Token count before the operation (optional)
        tokens_after: Token count after the operation (optional)
    """

    def __call__(
        self,
        manager: "LogManager",
        reason: str,
        tokens_before: int | None = None,
        tokens_after: int | None = None,
    ) -> Generator[Message | StopPropagation, None, None]: ...


class CwdChangedHook(Protocol):
    """Hook called when the working directory changes during tool execution.

    Args:
        log: The conversation log
        workspace: Workspace directory path
        old_cwd: Previous working directory
        new_cwd: New working directory (current os.getcwd())
        tool_use: The tool that caused the change
    """

    def __call__(
        self,
        log: "Log",
        workspace: Path | None,
        old_cwd: str,
        new_cwd: str,
        tool_use: "ToolUse",
    ) -> Generator[Message | StopPropagation, None, None]: ...


class TurnBlockedHook(Protocol):
    """Observation hook fired before the agent blocks on human input.

    This is a non-terminal event: it fires just before a tool confirmation or
    elicitation waits for the user. The hook returns ``None`` and must not
    answer the prompt. Register with ``async_mode=True`` so a slow
    notification sink never delays the human prompt.
    """

    def __call__(self, data: TurnBlockedData) -> None: ...


class FilePreSaveHook(Protocol):
    """Hook called before saving a file.

    Args:
        log: Conversation log (optional, may be None)
        workspace: Workspace directory path (optional, may be None)
        path: Path to file being saved
        content: Content to be saved
    """

    def __call__(
        self,
        log: "Log | None",
        workspace: Path | None,
        path: Path,
        content: str,
    ) -> Generator[Message | StopPropagation, None, None]: ...


class FilePostSaveHook(Protocol):
    """Hook called after saving a file.

    Args:
        log: Conversation log (optional, may be None)
        workspace: Workspace directory path (optional, may be None)
        path: Path to file that was saved
        content: Content that was saved
        created: Whether file was newly created (vs overwritten)
    """

    def __call__(
        self,
        log: "Log | None",
        workspace: Path | None,
        path: Path,
        content: str,
        created: bool,
    ) -> Generator[Message | StopPropagation, None, None]: ...


# Union of all hook types
HookFunc = (
    SessionStartHook
    | SessionEndHook
    | ToolExecutePreHook
    | ToolExecutePostHook
    | CwdChangedHook
    | MessageProcessHook
    | LoopContinueHook
    | GenerationPreHook
    | GenerationPostHook
    | GenerationChunkHook
    | FilePreSaveHook
    | FilePostSaveHook
    | CacheInvalidatedHook
    | ToolConfirmHook
    | ElicitationHook
    | TurnBlockedHook
)


def emit_turn_blocked(
    kind: Literal["confirmation", "elicitation"],
    summary: str,
    tool: str | None = None,
) -> None:
    """Fire TURN_BLOCKED observation hooks just before the agent blocks.

    Observation-only and never blocking: the emission runs in a daemon thread
    under a copied context, regardless of each hook's ``async_mode``. A slow
    sink must not delay the human prompt, and the ACP handler emits from the
    event loop — a synchronous hook there would stall every session until the
    permission timeout. Exceptions are logged and swallowed. Hooks that yield
    messages are ignored — this is an observation event, not a message source.
    """
    from .registry import get_hooks, trigger_hook

    # Nothing is listening: don't create a thread at all. This is the common
    # case, and it keeps a thread-creation failure off the confirmation path.
    if not any(hook.enabled for hook in get_hooks(HookType.TURN_BLOCKED)):
        return

    data = TurnBlockedData(kind=kind, summary=summary, tool=tool)
    ctx = contextvars.copy_context()

    def _run() -> None:
        try:
            for _ in trigger_hook(HookType.TURN_BLOCKED, data):
                pass
        except Exception:
            logger.exception("Error emitting TURN_BLOCKED hooks")

    try:
        threading.Thread(
            target=ctx.run,
            args=(_run,),
            daemon=True,
            name=f"turn-blocked-{kind}",
        ).start()
    except Exception:
        # Thread creation can fail (e.g. resource exhaustion). Emission is
        # observation-only, so the prompt must still happen: callers treat an
        # exception here as a failed confirmation and would skip the tool.
        logger.exception("Failed to start TURN_BLOCKED emission thread")


@dataclass
class Hook:
    """A registered hook."""

    name: str
    hook_type: HookType
    func: HookFunc
    priority: int = 0  # Higher priority runs first
    enabled: bool = True
    async_mode: bool = False  # If True, run in background thread without blocking

    def __lt__(self, other: "Hook") -> bool:
        """Sort by priority (higher first), then name."""
        return (self.priority, self.name) > (other.priority, other.name)
