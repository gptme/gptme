"""Hook registry and execution infrastructure.

Contains the HookRegistry class, context-local registry management,
and module-level API functions (register_hook, trigger_hook, etc.).
"""

import contextvars
import functools
import inspect
import logging
import threading
from collections.abc import Generator
from contextvars import ContextVar
from time import time
from typing import (
    Any,
    Literal,
    overload,
)

from ..message import Message
from .confirm import ToolConfirmHook
from .elicitation import ElicitationHook
from .types import (
    CacheInvalidatedHook,
    CwdChangedHook,
    FilePostSaveHook,
    FilePreSaveHook,
    GenerationChunkHook,
    GenerationPostHook,
    GenerationPreHook,
    Hook,
    HookFunc,
    HookType,
    LoopContinueHook,
    MessageProcessHook,
    SessionEndHook,
    SessionStartHook,
    StopPropagation,
    ToolExecutePostHook,
    ToolExecutePreHook,
    TurnBlockedHook,
)

logger = logging.getLogger(__name__)

_REMOVED_HOOK_NAMES = ("message.transform", "tool.transform", "generation.interrupt")


def registration_hook_type(value: str | HookType) -> HookType:
    """Give plugins a migration path for the three retired hook names."""
    try:
        return HookType(value)
    except ValueError:
        if value in _REMOVED_HOOK_NAMES:
            raise ValueError(
                f"hook type {value!r} was removed. See "
                "https://gptme.org/docs/hooks.html#unfired-hook-types"
            ) from None
        raise ValueError(f"unknown hook type {value!r}") from None


def _filter_kwargs_for_hook(hook: Hook, kwargs: dict[str, Any]) -> dict[str, Any]:
    """Return kwargs accepted by a hook, preserving **kwargs-compatible hooks."""
    if not kwargs:
        return kwargs

    try:
        parameters = inspect.signature(hook.func).parameters
    except (TypeError, ValueError):
        return kwargs

    if any(
        param.kind == inspect.Parameter.VAR_KEYWORD for param in parameters.values()
    ):
        return kwargs

    accepted_kwargs = {
        name
        for name, param in parameters.items()
        if param.kind
        in (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY)
    }
    filtered = {
        name: value for name, value in kwargs.items() if name in accepted_kwargs
    }
    dropped = set(kwargs) - set(filtered)
    if dropped:
        logger.debug(
            "Dropping unsupported hook kwargs for legacy hook '%s': %s",
            hook.name,
            ", ".join(sorted(dropped)),
        )
    return filtered


def _record_sync_hook_call(
    hook: Hook,
    duration: float,
    *,
    success: bool,
    error: Exception | None = None,
    start_time_ns: int | None = None,
) -> None:
    """Record hook telemetry without letting tracing failures break hook execution."""
    try:
        from ..telemetry import record_hook_call

        record_hook_call(
            hook_name=hook.name,
            hook_type=hook.hook_type.value,
            async_mode=hook.async_mode,
            duration=duration,
            success=success,
            error_type=type(error).__name__ if error else None,
            error_message=str(error) if error else None,
            start_time_ns=start_time_ns,
        )
    except Exception:
        logger.debug(
            "Failed to record telemetry for hook '%s'", hook.name, exc_info=True
        )


class HookRegistry:
    """Registry for managing hooks."""

    def __init__(self) -> None:
        self.hooks: dict[HookType, list[Hook]] = {}
        self._lock = threading.Lock()

    def register(
        self,
        name: str,
        hook_type: HookType,
        func: HookFunc,
        priority: int = 0,
        enabled: bool = True,
        async_mode: bool = False,
    ) -> None:
        """Register a hook.

        Args:
            name: Unique name for the hook
            hook_type: Type of hook (when it should be triggered)
            func: The hook function to call
            priority: Higher priority runs first (default 0)
            enabled: Whether the hook is enabled (default True)
            async_mode: If True, run the synchronous hook in a background thread
                without blocking (default False). Hooks cannot be defined with async def.
        """
        # Untyped plugins may bypass ToolSpec and pass string values directly.
        try:
            hook_type = registration_hook_type(hook_type)
        except ValueError as exc:
            logger.warning("Skipping hook '%s': %s", name, exc)
            return
        if inspect.iscoroutinefunction(func) or inspect.isasyncgenfunction(func):
            raise TypeError(
                f"Hook {name!r} must be a synchronous function; async def hooks "
                "are not supported. async_mode runs synchronous hooks in a background thread."
            )
        with self._lock:
            if hook_type not in self.hooks:
                self.hooks[hook_type] = []

            hook = Hook(
                name=name,
                hook_type=hook_type,
                func=func,
                priority=priority,
                enabled=enabled,
                async_mode=async_mode,
            )

            # Check if hook with same name already exists
            current = self.hooks[hook_type]
            others = [h for h in current if h.name != name]
            if len(others) != len(current):
                logger.debug(f"Replacing existing hook '{name}' for {hook_type}")

            # Publish a new sorted list instead of mutating the shared one:
            # readers in other threads (server, MCP server) iterate it without
            # the lock, and a list reads as empty for the whole of an in-place
            # sort, so get_confirmation() would briefly auto-confirm.
            self.hooks[hook_type] = sorted([*others, hook])  # Sort by priority

            logger.debug(
                f"Registered hook '{name}' for {hook_type} (priority={priority})"
            )

    def unregister(self, name: str, hook_type: HookType | None = None) -> None:
        """Unregister a hook by name, optionally filtering by type."""
        with self._lock:
            if hook_type:
                if hook_type in self.hooks:
                    self.hooks[hook_type] = [
                        h for h in self.hooks[hook_type] if h.name != name
                    ]
                    logger.debug(f"Unregistered hook '{name}' from {hook_type}")
            else:
                # Remove from all types
                for ht in self.hooks:
                    self.hooks[ht] = [h for h in self.hooks[ht] if h.name != name]
                logger.debug(f"Unregistered hook '{name}' from all types")

    def trigger(
        self, hook_type: HookType, *args: Any, **kwargs: Any
    ) -> Generator[Message, None, None]:
        """Trigger all hooks of a given type.

        Args:
            hook_type: The type of hook to trigger
            *args: Variable positional arguments to pass to hook functions
            **kwargs: Variable keyword arguments to pass to hook functions

        Yields:
            Messages from sync hooks (async hooks run in background and don't yield)
        """
        if hook_type not in self.hooks:
            return

        hooks = [h for h in self.hooks[hook_type] if h.enabled]
        if not hooks:
            return

        # Separate sync and async hooks
        sync_hooks = [h for h in hooks if not h.async_mode]
        async_hooks = [h for h in hooks if h.async_mode]

        logger.debug(
            f"Triggering {len(hooks)} hooks for {hook_type}: "
            f"{len(sync_hooks)} sync, {len(async_hooks)} async"
        )

        # Start async hooks in background threads (fire-and-forget)
        # Note: daemon=True is intentional - async hooks are for non-blocking
        # side effects (logging, telemetry) where completion on exit is not required
        # Each hook gets its own copy_context() so it inherits the triggering
        # thread's ContextVars (conversation ID, config, tools) but mutations
        # inside one hook thread don't affect other hook threads.
        for hook in async_hooks:
            ctx = contextvars.copy_context()
            thread = threading.Thread(
                target=ctx.run,
                args=(self._run_async_hook, hook, args, kwargs),
                daemon=True,
                name=f"async-hook-{hook.name}",
            )
            thread.start()
            logger.debug(f"Started async hook '{hook.name}' in background thread")

        # Process sync hooks as before (yielding messages)
        for hook in sync_hooks:
            t_start = time()
            start_time_ns = int(t_start * 1_000_000_000)
            t_delta = 0.0
            try:
                result = hook.func(*args, **_filter_kwargs_for_hook(hook, kwargs))
                t_delta = time() - t_start

                # If hook returns a generator, yield from it
                # Note: ToolConfirmHooks may return None (fall-through) or ConfirmationResult
                if (
                    result is not None
                    and hasattr(result, "__iter__")
                    and not isinstance(result, str | bytes)
                ):
                    # Only iter() is guarded here: wrapping the iteration loop
                    # too would swallow TypeErrors raised inside the hook body
                    # (e.g. `None + 1`), turning a real bug into a silent no-op.
                    # Errors from next() reach the except Exception below, which
                    # logs them and records the hook call as failed.
                    try:
                        iterator = iter(result)
                    except TypeError:
                        # Not actually iterable, continue
                        pass
                    else:
                        while True:
                            t_next_start = time()
                            try:
                                msg = next(iterator)
                            except StopIteration:
                                t_delta += time() - t_next_start
                                break
                            except Exception:
                                t_delta += time() - t_next_start
                                raise

                            t_delta += time() - t_next_start
                            if isinstance(msg, StopPropagation):
                                logger.debug(f"Hook '{hook.name}' stopped propagation")
                                logger.debug(f"Hook '{hook.name}' took {t_delta:.4f}s")
                                if t_delta > 5.0:
                                    logger.warning(
                                        f"Hook '{hook.name}' is taking a long time ({t_delta:.4f}s)"
                                    )
                                _record_sync_hook_call(
                                    hook,
                                    t_delta,
                                    success=True,
                                    start_time_ns=start_time_ns,
                                )
                                return  # Stop processing remaining hooks
                            elif isinstance(msg, Message):
                                yield msg
                # If hook returns a Message, yield it
                elif isinstance(result, Message):
                    yield result
                # If hook returns StopPropagation, stop
                elif isinstance(result, StopPropagation):
                    logger.debug(f"Hook '{hook.name}' stopped propagation")
                    logger.debug(f"Hook '{hook.name}' took {t_delta:.4f}s")
                    if t_delta > 5.0:
                        logger.warning(
                            f"Hook '{hook.name}' is taking a long time ({t_delta:.4f}s)"
                        )
                    _record_sync_hook_call(
                        hook,
                        t_delta,
                        success=True,
                        start_time_ns=start_time_ns,
                    )
                    return

                logger.debug(f"Hook '{hook.name}' took {t_delta:.4f}s")
                if t_delta > 5.0:
                    logger.warning(
                        f"Hook '{hook.name}' is taking a long time ({t_delta:.4f}s)"
                    )
                _record_sync_hook_call(
                    hook,
                    t_delta,
                    success=True,
                    start_time_ns=start_time_ns,
                )

            except Exception as e:
                if t_delta == 0.0:
                    t_delta = time() - t_start
                _record_sync_hook_call(
                    hook,
                    t_delta,
                    success=False,
                    error=e,
                    start_time_ns=start_time_ns,
                )
                # Special handling for session termination
                if e.__class__.__name__ == "SessionCompleteException":
                    logger.info(f"Hook '{hook.name}' signaled session completion")
                    raise  # Propagate session complete signal

                # Log other exceptions with full traceback for debugging
                logger.exception(f"Error executing hook '{hook.name}'")
                continue  # Skip this hook but continue with others

    def _run_async_hook(self, hook: Hook, args: tuple, kwargs: dict) -> None:
        """Run an async hook in the background.

        Async hooks run without blocking and their results (messages) are logged
        but not returned to the main execution flow. They're ideal for:
        - Logging and telemetry
        - Notifications
        - External service calls
        - Any non-blocking side effects
        """
        try:
            t_start = time()
            result = hook.func(*args, **_filter_kwargs_for_hook(hook, kwargs))
            t_end = time()
            t_delta = t_end - t_start

            # Process the result (log messages instead of yielding)
            if (
                result is not None
                and hasattr(result, "__iter__")
                and not isinstance(result, str | bytes)
            ):
                # Only iter() is guarded here: wrapping the iteration loop too
                # would swallow TypeErrors raised inside an async generator hook
                # body instead of letting the outer except block log them.
                try:
                    iterator = iter(result)
                except TypeError:
                    pass
                else:
                    for msg in iterator:
                        if isinstance(msg, Message):
                            content = str(msg.content) if msg.content else ""
                            preview = (
                                content[:100] + "..." if len(content) > 100 else content
                            )
                            logger.debug(
                                f"Async hook '{hook.name}' produced message: {preview}"
                            )
                        elif isinstance(msg, StopPropagation):
                            logger.debug(
                                f"Async hook '{hook.name}' signaled StopPropagation "
                                "(ignored in async mode)"
                            )
            elif isinstance(result, Message):
                content = str(result.content) if result.content else ""
                preview = content[:100] + "..." if len(content) > 100 else content
                logger.debug(f"Async hook '{hook.name}' produced message: {preview}")

            logger.debug(f"Async hook '{hook.name}' completed in {t_delta:.4f}s")

        except Exception as e:
            # Special handling for session termination
            if e.__class__.__name__ == "SessionCompleteException":
                logger.info(
                    f"Async hook '{hook.name}' signaled session completion "
                    "(note: cannot propagate in async mode)"
                )
                return
            logger.exception(f"Error in async hook '{hook.name}'")

    def get_hooks(self, hook_type: HookType | None = None) -> list[Hook]:
        """Get all registered hooks, optionally filtered by type."""
        if hook_type:
            return self.hooks.get(hook_type, [])
        return [hook for hooks in self.hooks.values() for hook in hooks]

    def enable_hook(self, name: str, hook_type: HookType | None = None) -> None:
        """Enable a hook by name."""
        with self._lock:
            hooks_to_enable = (
                self.get_hooks(hook_type) if hook_type else self.get_hooks()
            )
            for hook in hooks_to_enable:
                if hook.name == name:
                    hook.enabled = True
                    logger.debug(f"Enabled hook '{name}'")

    def disable_hook(self, name: str, hook_type: HookType | None = None) -> None:
        """Disable a hook by name."""
        with self._lock:
            hooks_to_disable = (
                self.get_hooks(hook_type) if hook_type else self.get_hooks()
            )
            for hook in hooks_to_disable:
                if hook.name == name:
                    hook.enabled = False
                    logger.debug(f"Disabled hook '{name}'")


# Context-local registry (each thread/context has its own)
_registry_var: ContextVar[HookRegistry | None] = ContextVar(
    "hook_registry", default=None
)

# Global lock for thread-safe hook initialization
_hooks_init_lock = threading.Lock()


def _thread_safe_init(func):
    """Decorator for thread-safe initialization."""

    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        with _hooks_init_lock:
            return func(*args, **kwargs)

    return wrapper


def get_registry() -> HookRegistry:
    """Get the current hook registry, creating one if needed."""
    registry = _registry_var.get()
    if registry is None:
        registry = HookRegistry()
        _registry_var.set(registry)
    return registry


def set_registry(registry: HookRegistry) -> None:
    """Set the hook registry for this context."""
    _registry_var.set(registry)


# Type-safe overloads for register_hook
@overload
def register_hook(
    name: str,
    hook_type: Literal[HookType.SESSION_START],
    func: SessionStartHook,
    priority: int = 0,
    enabled: bool = True,
    async_mode: bool = False,
) -> None: ...


@overload
def register_hook(
    name: str,
    hook_type: Literal[HookType.SESSION_END],
    func: SessionEndHook,
    priority: int = 0,
    enabled: bool = True,
    async_mode: bool = False,
) -> None: ...


@overload
def register_hook(
    name: str,
    hook_type: Literal[HookType.TOOL_EXECUTE_PRE],
    func: ToolExecutePreHook,
    priority: int = 0,
    enabled: bool = True,
    async_mode: bool = False,
) -> None: ...


@overload
def register_hook(
    name: str,
    hook_type: Literal[HookType.TOOL_EXECUTE_POST],
    func: ToolExecutePostHook,
    priority: int = 0,
    enabled: bool = True,
    async_mode: bool = False,
) -> None: ...


@overload
def register_hook(
    name: str,
    hook_type: Literal[HookType.CWD_CHANGED],
    func: CwdChangedHook,
    priority: int = 0,
    enabled: bool = True,
    async_mode: bool = False,
) -> None: ...


@overload
def register_hook(
    name: str,
    hook_type: Literal[HookType.FILE_SAVE_PRE, HookType.FILE_PATCH_PRE],
    func: FilePreSaveHook,
    priority: int = 0,
    enabled: bool = True,
    async_mode: bool = False,
) -> None: ...


@overload
def register_hook(
    name: str,
    hook_type: Literal[HookType.FILE_SAVE_POST, HookType.FILE_PATCH_POST],
    func: FilePostSaveHook,
    priority: int = 0,
    enabled: bool = True,
    async_mode: bool = False,
) -> None: ...


@overload
def register_hook(
    name: str,
    hook_type: Literal[HookType.LOOP_CONTINUE],
    func: LoopContinueHook,
    priority: int = 0,
    enabled: bool = True,
    async_mode: bool = False,
) -> None: ...


@overload
def register_hook(
    name: str,
    hook_type: Literal[HookType.GENERATION_PRE],
    func: GenerationPreHook,
    priority: int = 0,
    enabled: bool = True,
    async_mode: bool = False,
) -> None: ...


@overload
def register_hook(
    name: str,
    hook_type: Literal[HookType.GENERATION_POST],
    func: GenerationPostHook,
    priority: int = 0,
    enabled: bool = True,
    async_mode: bool = False,
) -> None: ...


@overload
def register_hook(
    name: str,
    hook_type: Literal[HookType.GENERATION_CHUNK],
    func: GenerationChunkHook,
    priority: int = 0,
    enabled: bool = True,
    async_mode: bool = False,
) -> None: ...


@overload
def register_hook(
    name: str,
    hook_type: Literal[
        HookType.STEP_PRE,
        HookType.STEP_POST,
        HookType.TURN_POST,
    ],
    func: MessageProcessHook,
    priority: int = 0,
    enabled: bool = True,
    async_mode: bool = False,
) -> None: ...


@overload
def register_hook(
    name: str,
    hook_type: Literal[HookType.CACHE_INVALIDATED],
    func: CacheInvalidatedHook,
    priority: int = 0,
    enabled: bool = True,
    async_mode: bool = False,
) -> None: ...


@overload
def register_hook(
    name: str,
    hook_type: Literal[HookType.TOOL_CONFIRM],
    func: ToolConfirmHook,
    priority: int = 0,
    enabled: bool = True,
) -> None: ...


@overload
def register_hook(
    name: str,
    hook_type: Literal[HookType.ELICIT],
    func: ElicitationHook,
    priority: int = 0,
    enabled: bool = True,
) -> None: ...


@overload
def register_hook(
    name: str,
    hook_type: Literal[HookType.TURN_BLOCKED],
    func: TurnBlockedHook,
    priority: int = 0,
    enabled: bool = True,
    async_mode: bool = False,
) -> None: ...


# Implementation (catches all other cases)
# Fallback overload for dynamic registration (when hook_type is not a Literal)
@overload
def register_hook(
    name: str,
    hook_type: HookType,  # Non-Literal type
    func: HookFunc,
    priority: int = 0,
    enabled: bool = True,
    async_mode: bool = False,
) -> None: ...


def register_hook(
    name: str,
    hook_type: HookType,
    func: HookFunc,
    priority: int = 0,
    enabled: bool = True,
    async_mode: bool = False,
) -> None:
    """Register a hook with the global registry.

    Type-safe overloads ensure that registered hooks match their expected Protocol signatures.
    Direct calls with Literal hook types get strict type checking.
    Dynamic calls (non-Literal types) use the generic HookFunc fallback.

    Args:
        name: Unique name for the hook
        hook_type: Type of hook (when it should be triggered)
        func: The hook function to call
        priority: Higher priority runs first (default 0)
        enabled: Whether the hook is enabled (default True)
        async_mode: If True, run the synchronous hook in a background thread
            without blocking (default False). Hooks cannot be defined with async def.
            Background hooks are ideal for logging, notifications, and external service calls.
    """
    get_registry().register(name, hook_type, func, priority, enabled, async_mode)


def unregister_hook(name: str, hook_type: HookType | None = None) -> None:
    """Unregister a hook from the registry."""
    get_registry().unregister(name, hook_type)


def trigger_hook(
    hook_type: HookType, *args: Any, **kwargs: Any
) -> Generator[Message, None, None]:
    """Trigger hooks of a given type."""
    try:
        yield from get_registry().trigger(hook_type, *args, **kwargs)
    except KeyboardInterrupt:
        logger.debug(f"Hook trigger {hook_type} interrupted by user")
        return


def get_hooks(hook_type: HookType | None = None) -> list[Hook]:
    """Get all registered hooks."""
    return get_registry().get_hooks(hook_type)


def enable_hook(name: str, hook_type: HookType | None = None) -> None:
    """Enable a hook."""
    get_registry().enable_hook(name, hook_type)


def disable_hook(name: str, hook_type: HookType | None = None) -> None:
    """Disable a hook."""
    get_registry().disable_hook(name, hook_type)


def clear_hooks(hook_type: HookType | None = None) -> None:
    """Clear all hooks, optionally filtered by type."""
    registry = get_registry()
    if hook_type:
        registry.hooks[hook_type] = []
    else:
        registry.hooks.clear()
