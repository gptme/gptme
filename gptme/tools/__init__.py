from __future__ import annotations

import dataclasses
import importlib
import logging
import pkgutil
import re
import threading
import time
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path
from typing import TYPE_CHECKING, Literal, overload

from ..constants import INTERRUPT_CONTENT
from ..message import Message
from ..plugins import get_plugin_tool_modules
from ..telemetry import trace_function
from ..util.install import missing_module_help
from ..util.interrupt import (
    clear_interruptible,
    enter_tool_window,
    raise_if_worker_stopped,
)
from ..util.terminal import terminal_state_title
from ._allowlist import (
    TOOL_PRESETS,
    allowlist_contains_glob,
    excludes_complete,
    expand_tool_allowlist_presets,
    is_hint_pattern,
    is_mcp_allowlist_entry,
    is_tool_file_path,
    matching_allowlist_tools,
    reject_excluded_presets,
    relative_spec_additions,
    relative_spec_exclusions,
    relative_tool_selector,
    tool_matches_allowlist,
)
from .base import (
    Parameter,
    ToolFormat,
    ToolFunction,
    ToolSpec,
    ToolUse,
    _iter_tool_specs,
    get_tool_format,
    set_tool_format,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Collection, Generator
    from types import ModuleType

    from ..logmanager import Log

logger = logging.getLogger(__name__)


__all__ = [
    # types
    "ToolSpec",
    "ToolUse",
    "ToolFormat",
    "ToolFunction",
    "Parameter",
    # functions
    "get_tool_format",
    "set_tool_format",
    # context-local storage (for testing tool isolation)
    "_loaded_tools_var",
]

# Context-local storage for tools
# Each context (thread/async task) gets its own independent copy of tool state
_loaded_tools_var: ContextVar[list[ToolSpec] | None] = ContextVar(
    "loaded_tools", default=None
)
_tools_initialized_var: ContextVar[bool] = ContextVar(
    "tools_initialized", default=False
)
_available_tools_var: ContextVar[list[ToolSpec] | None] = ContextVar(
    "available_tools", default=None
)
# Effective operator allowlist from the last init_tools() in this context.
# None means unrestricted (default session); a list is a hard cap for model
# enablement via request_tool_change. Explicit user actions such as /tools load
# may intentionally widen the active set without mutating this boundary.
_session_allowlist_var: ContextVar[list[str] | None] = ContextVar(
    "session_allowlist", default=None
)
# Whether this context runs under a read-only agent profile. Reinitialization
# and mid-conversation loads must preserve it until clear_tools() starts afresh.
_read_only_session_var: ContextVar[bool] = ContextVar(
    "read_only_session", default=False
)

# Functions that write caller-selected files or steer other agents must not
# be reachable from a read-only profile. A peer message reaches a live agent
# that may hold every tool, so a read-only subagent could steer it.
_READ_ONLY_DENIED_FUNCTIONS: dict[str, frozenset[str]] = {
    "chats": frozenset({"send_peer_message"}),
    "browser": frozenset({"save_browser_state", "screenshot_url", "pdf_to_images"}),
    "rag": frozenset({"rag_index", "rag_index_conversations"}),
}

# Tools that write files, execute code, or delegate unrestricted capabilities.
# Read-only profiles retain observation tools (including bounded screenshot
# output), not a general OS sandbox against arbitrary custom/plugin code.
# ``shell`` and ``ipython`` can write any file the user can (including a parent
# session's ``prompt-queue.jsonl``), which defeats
# the profile's stated contract even when the profile's own allowlist names
# them. Per-function denials for otherwise-safe tools live above.
_READ_ONLY_DENIED_TOOLS: frozenset[str] = frozenset(
    {
        "save",
        "patch",
        "append",
        "shell",
        "ipython",
        "computer",
        "tmux",
        "hashline_edit",
        "morph",
        "patch_many",
        "convert",
        "memory",
        "watch",
        "subagent",
        "gh",
        "mcp",
    }
)

# Note: Tools must be initialized in each context that needs them.
# This is particularly important for server environments where request handling
# happens in different contexts than where tools were initially loaded.


def _get_loaded_tools() -> list[ToolSpec]:
    tools = _loaded_tools_var.get()
    if tools is None:
        tools = []
        _loaded_tools_var.set(tools)
    return tools


@contextmanager
def tools_loaded_as(tools: list[ToolSpec]) -> Generator[None, None, None]:
    """Treat ``tools`` as the loaded tools in this context, without initializing them."""
    loaded = _loaded_tools_var.set(list(tools))
    initialized = _tools_initialized_var.set(True)
    try:
        yield
    finally:
        _tools_initialized_var.reset(initialized)
        _loaded_tools_var.reset(loaded)


def _get_available_tools_cache() -> list[ToolSpec] | None:
    return _available_tools_var.get()


def _set_available_tools_cache(tools: list[ToolSpec] | None) -> None:
    _available_tools_var.set(tools)


def _missing_module_help(tool_module: str, error: ModuleNotFoundError) -> str:
    """What to do about it, but not for gptme's own tools: their packages are extras."""
    return "" if tool_module.startswith("gptme.") else missing_module_help(error)


def _collect_tool_modules(
    module_name: str,
    module: ModuleType,
) -> list[ModuleType]:
    """Recursively collect a package/module and its public descendants."""
    modules = [module]
    if not hasattr(module, "__path__"):
        return modules

    for _, submodule_name, _ in pkgutil.iter_modules(module.__path__):
        if submodule_name.startswith("_"):
            continue
        full_submodule_name = f"{module_name}.{submodule_name}"
        try:
            submodule = importlib.import_module(full_submodule_name)
        except ModuleNotFoundError as e:
            logger.warning(
                "Missing dependency '%s' for module %s%s",
                e.name,
                full_submodule_name,
                _missing_module_help(full_submodule_name, e),
            )
            continue
        except Exception:
            # A plugin built against another gptme version (ImportError on a
            # renamed symbol) or a module that raises at import must not take
            # down tool discovery and startup; other plugin failures are
            # logged and tolerated the same way.
            logger.exception("Failed to import tool module %s", full_submodule_name)
            continue
        modules.extend(_collect_tool_modules(full_submodule_name, submodule))

    return modules


def _discover_tools(module_names: list[str]) -> list[ToolSpec]:
    """Discover tools in a package or module, given the module/package name as a string."""
    tools = []
    seen_specs: set[int] = set()
    for module_name in module_names:
        try:
            # Dynamically import the package or module
            module = importlib.import_module(module_name)
        except ModuleNotFoundError as err:
            if f"{module_name}.".startswith(f"{err.name}."):
                logger.warning("Module or package %s not found", module_name)
            else:  # it is there, but something it imports isn't
                logger.warning(
                    "Could not load tool module %s: %s%s",
                    module_name,
                    err,
                    _missing_module_help(module_name, err),
                )
            continue
        except Exception:
            logger.exception("Failed to import tool module %s", module_name)
            continue

        modules = _collect_tool_modules(module_name, module)

        # Find instances of ToolSpec in the modules
        for module in modules:
            for obj in _iter_tool_specs(module):
                spec_id = id(obj)
                if spec_id in seen_specs:
                    continue
                seen_specs.add(spec_id)
                tools.append(obj)

    return tools


# Global lock for thread-safe tool initialization
_tools_init_lock = threading.Lock()
_warned_mcp_allowlists: set[tuple[str, ...]] = set()
_warned_mcp_allowlists_lock = threading.Lock()
# Tool through which function-only tools (``ToolSpec.is_function_only``) are called.
FUNCTION_CALL_TOOL = "ipython"


def _denied_for_read_only(tool: ToolSpec) -> bool:
    # MCP capabilities are server-defined; no local read-only contract is enforced.
    return tool.name in _READ_ONLY_DENIED_TOOLS or tool.is_mcp


def restrict_tools_for_read_only(tools: list[ToolSpec]) -> list[ToolSpec]:
    """Drop tools and functions a read-only agent profile must not reach.

    Write-capable tools are dropped whole (``_READ_ONLY_DENIED_TOOLS``); tools
    that are safe apart from a few functions keep the rest
    (``_READ_ONLY_DENIED_FUNCTIONS``).

    Apply before ``with_direct_function_calls``: the direct-call handler
    captures the tool's function list when it is built.
    """
    restricted: list[ToolSpec] = []
    for tool in tools:
        if _denied_for_read_only(tool):
            continue
        denied = _READ_ONLY_DENIED_FUNCTIONS.get(tool.name)
        if denied and tool.functions:
            tool = dataclasses.replace(
                tool,
                functions=[f for f in tool.functions if f.fn.__name__ not in denied],
            )
            if tool.execute:
                # Reinitialization may receive an already-adapted function tool.
                # Its execute closure still captures the old function list.
                from ._direct_call import make_direct_call_tool

                tool = make_direct_call_tool(dataclasses.replace(tool, execute=None))
        restricted.append(tool)
    return restricted


def is_read_only_session() -> bool:
    """Whether the tools in this context run under a read-only agent profile."""
    return _read_only_session_var.get()


def set_read_only_session(read_only: bool) -> None:
    """Mark this context's tools as running under a read-only agent profile."""
    _read_only_session_var.set(read_only)


def with_direct_function_calls(tools: list[ToolSpec]) -> list[ToolSpec]:
    """Make function-only tools callable when ``ipython`` is not among *tools*.

    Function-only tools (e.g. ``browser``, ``chats``, ``subagent``) expose their
    capability as Python functions in the IPython REPL. Without ``ipython`` the
    model would have no way to call them (#4953, #4964). Instead of silently
    granting ``ipython`` — an explicit allowlist must never gain an unlisted
    capability (see _add_required_tools), and ``ipython`` is arbitrary code
    execution — each such tool gets a direct-call handler that only accepts one
    call to its own functions with literal arguments (see ``_direct_call``).

    Returns *tools* unchanged when ``ipython`` is present.
    """
    from ._direct_call import with_direct_calls  # fmt: skip

    return with_direct_calls(tools, FUNCTION_CALL_TOOL)


def _unregister_tool_hooks(tool: ToolSpec) -> None:
    """Best-effort unregister of a tool's session-local hooks.

    Safe if some or none of the hooks were actually registered. Used by
    ``unload_tool`` and by the file-plugin dependency cascade (a tool that
    initialized successfully, then lost a required companion).
    """
    from ..hooks import unregister_hook

    for hook_name in tool.hooks:
        try:
            unregister_hook(f"{tool.name}.{hook_name}")
        except Exception:
            logger.exception(
                "Failed to unregister hook '%s.%s'",
                tool.name,
                hook_name,
            )


def _unregister_tool_commands(tool: ToolSpec) -> None:
    """Best-effort unregister of a tool's slash commands.

    Used by the file-plugin dependency cascade so a tool that initialized
    successfully, then lost a required companion, cannot leave commands
    registered after it is removed from the session.
    """
    from ..commands.base import unregister_command

    for cmd_name in tool.commands:
        try:
            unregister_command(cmd_name)
        except Exception:
            logger.exception("Failed to unregister command '%s'", cmd_name)


def _copy_hook_registry() -> dict:
    """Return a shallow copy of the current hook registry contents."""
    from ..hooks.registry import get_registry

    registry = get_registry()
    return {hook_type: list(hooks) for hook_type, hooks in registry.hooks.items()}


def _restore_hook_registry(snapshot: dict) -> None:
    """Replace the hook registry contents with a previous snapshot."""
    from ..hooks.registry import get_registry

    registry = get_registry()
    with registry._lock:
        registry.hooks.clear()
        registry.hooks.update(
            {hook_type: list(hooks) for hook_type, hooks in snapshot.items()}
        )


def _copy_command_registry() -> tuple[dict, dict, dict, dict]:
    """Return copies of the command registries."""
    from ..commands.base import (
        _command_completers,
        _command_owners,
        _command_plugin_owners,
        _command_registry,
    )

    return (
        dict(_command_registry),
        dict(_command_completers),
        dict(_command_owners),
        dict(_command_plugin_owners),
    )


def _restore_command_registry(snapshot: tuple[dict, dict, dict, dict]) -> None:
    """Replace command registries with a previous snapshot."""
    from ..commands.base import (
        _command_completers,
        _command_owners,
        _command_plugin_owners,
        _command_registry,
    )

    registry, completers, owners, plugin_owners = snapshot
    _command_plugin_owners.clear()
    _command_plugin_owners.update(plugin_owners)
    _command_registry.clear()
    _command_registry.update(registry)
    _command_completers.clear()
    _command_completers.update(completers)
    _command_owners.clear()
    _command_owners.update(owners)


def _plugin_tool_ids() -> set[int]:
    """Identify plugin specs, including module exports, without name collisions."""
    from ..config import get_config
    from ..plugins.registry import get_active_plugins

    plugins = get_active_plugins(get_config())
    modules = [module for plugin in plugins for module in plugin.tool_modules]
    paths, enabled = get_config().get_plugin_config()
    if paths:
        modules.extend(get_plugin_tool_modules(paths, enabled_plugins=enabled))
    specs = [spec for plugin in plugins for spec in plugin.tools]
    specs.extend(_discover_tools(modules))
    return {id(spec) for spec in specs}


@overload
def _init_single_tool(
    tool: ToolSpec, *, on_error: Literal["raise"] = ...
) -> ToolSpec: ...


@overload
def _init_single_tool(
    tool: ToolSpec, *, on_error: Literal["skip"]
) -> ToolSpec | None: ...


def _init_single_tool(
    tool: ToolSpec, *, on_error: Literal["raise", "skip"] = "raise"
) -> ToolSpec | None:
    """Initialize a single tool: run its init(), register hooks and commands.

    Caller is responsible for acquiring _tools_init_lock if needed.

    on_error="raise": re-raise any exception from init() (default, for built-ins)
    on_error="skip": log a warning and return None on failure (for plugins)
    """
    active = tool
    hook_snapshot = None
    command_snapshot = None
    try:
        if tool.init:
            initialized = tool.init()
            if not isinstance(initialized, ToolSpec):
                raise ValueError(
                    f"Tool {tool.name!r} init() returned {type(initialized).__name__}; "
                    "it must return a ToolSpec"
                )
            if tool.source_path is not None:
                initialized = dataclasses.replace(
                    initialized, source_path=tool.source_path
                )
            tool = initialized
            active = tool
        # Snapshot after init() so a failure there cannot delete pre-existing
        # hooks/commands that share this tool's names. Restore on any later
        # failure so a partial register_hooks() neither leaks new entries nor
        # drops replacements of hooks this tool overwrote.
        hook_snapshot = _copy_hook_registry()
        command_snapshot = _copy_command_registry()
        tool.register_hooks()
        tool.register_commands()
        return tool
    except Exception:
        if on_error == "raise":
            raise
        if hook_snapshot is not None:
            _restore_hook_registry(hook_snapshot)
        if command_snapshot is not None:
            _restore_command_registry(command_snapshot)
        logger.warning(
            "Skipping plugin tool %r: init() failed", active.name, exc_info=True
        )
        return None


def _in_pending_cycle(tool: ToolSpec, pending_by_name: dict[str, ToolSpec]) -> bool:
    """True if ``tool`` can reach itself through pending requires (a real cycle)."""
    pending_names = set(pending_by_name)
    seen: set[str] = set()
    stack = [req for req in tool.requires_tools if req in pending_names]
    while stack:
        name = stack.pop()
        if name == tool.name:
            return True
        if name in seen or name not in pending_by_name:
            continue
        seen.add(name)
        stack.extend(
            req for req in pending_by_name[name].requires_tools if req in pending_names
        )
    return False


def _init_file_plugin_tools(
    file_tools: list[ToolSpec],
    loaded_tools: list[ToolSpec],
    *,
    strict_ids: set[int] | None = None,
) -> None:
    """Initialize tools in dependency order, isolating plugin failures.

    ``strict_ids`` identifies ordinary specs whose initializer failures must
    still raise when this scheduler is used for a mixed named-tool selection.

    File plugins initialize in dependency order so a skipped companion cannot
    leave a dependent loaded. Mutually-required companions have no valid order:
    try each cycle member until one initializes, then the rest follow. A
    member whose ``init()`` needs its companion stays pending so it can retry
    after a sibling loads. Afterward, any file plugin whose required tools
    still failed to load is unregistered. Must not call ``unload_tool`` — the
    caller holds ``_tools_init_lock``.
    """
    pending: list[ToolSpec] = []
    seen: set[str] = set()
    for tool in file_tools:
        if tool.name in seen or has_tool(tool.name):
            continue
        seen.add(tool.name)
        pending.append(tool)

    loaded_names = {t.name for t in loaded_tools}
    added_names: set[str] = set()

    def _try_init(tool: ToolSpec) -> bool:
        on_error: Literal["raise", "skip"] = (
            "raise" if strict_ids is not None and id(tool) in strict_ids else "skip"
        )
        initialized = _init_single_tool(tool, on_error=on_error)
        if initialized is None:
            return False
        loaded_tools.append(initialized)
        loaded_names.add(initialized.name)
        added_names.add(initialized.name)
        return True

    while pending:
        ready = [
            t for t in pending if all(req in loaded_names for req in t.requires_tools)
        ]
        if ready:
            for tool in ready:
                pending.remove(tool)
                _try_init(tool)
            continue

        pending_by_name = {t.name: t for t in pending}
        pending_names = set(pending_by_name)
        # Only break a real cycle. A dependent that merely requires a
        # cycle member is cycle-ready (its unmet reqs are pending) but
        # must wait until those members load.
        cycle_ready = [
            t
            for t in pending
            if all(
                req in loaded_names or req in pending_names for req in t.requires_tools
            )
            and _in_pending_cycle(t, pending_by_name)
        ]
        if not cycle_ready:
            break
        # Try each cycle member until one initializes. Leave failures
        # pending so a later sibling can satisfy init()-time has_tool()
        # checks. If every member fails, stop — retrying would loop.
        initialized_any = False
        for tool in cycle_ready:
            if _try_init(tool):
                pending.remove(tool)
                initialized_any = True
                break
        if not initialized_any:
            break

    for tool in pending:
        missing = [req for req in tool.requires_tools if req not in loaded_names]
        logger.warning(
            "Skipping plugin tool %r: required tool(s) %s failed to load",
            tool.name,
            ", ".join(missing),
        )

    # A cycle member may have initialized before its companion failed.
    changed = True
    while changed:
        changed = False
        for tool in list(loaded_tools):
            if tool.name not in added_names:
                continue
            missing = [req for req in tool.requires_tools if req not in loaded_names]
            if not missing:
                continue
            loaded_tools.remove(tool)
            loaded_names.discard(tool.name)
            added_names.discard(tool.name)
            _unregister_tool_hooks(tool)
            _unregister_tool_commands(tool)
            logger.warning(
                "Skipping plugin tool %r: required tool(s) %s failed to load",
                tool.name,
                ", ".join(missing),
            )
            changed = True


def interactive_default_tools(
    toolset: Collection[str], *, include_mcp: bool = True
) -> list[str]:
    """Opt-in tools that an interactive session adds to the default ``toolset``.

    ``watch`` needs someone to stay around for its events, which a
    non-interactive run does not. It runs shell commands, so it only comes
    along when ``shell`` is in the set. Explicit allowlists never get it.
    It is skipped when discovery did not find it (e.g. a narrow
    ``TOOL_MODULES``): nobody asked for it, so that must not fail startup.
    """
    if "shell" not in toolset or "watch" in toolset:
        return []
    available = get_available_tools(include_mcp=include_mcp)
    return (
        ["watch"]
        if any(t.name == "watch" and t.is_available for t in available)
        else []
    )


def resolve_tool_allowlist_spec(
    spec: str,
    *,
    interactive: bool,
    include_mcp: bool = True,
    strict: bool = True,
    default_tools: list[str] | None = None,
) -> tuple[list[str], bool]:
    """Expand a ``--tools`` / saved relative spec into concrete names.

    ``strict=False`` skips a default tool whose companion cannot load, like
    ``get_toolchain(None, strict=False)``; ``init_tools`` uses it.

    ``default_tools`` supplies defaults already discovered by a caller; otherwise
    they come from the current toolchain.

    Returns ``(names, implicit_watch)``. ``implicit_watch`` is True only when
    this run added ``watch`` as an interactive default, not when the spec
    named it. Callers persist ``+``/``-`` specs verbatim and keep this
    expansion in memory.
    """
    implicit_watch = False
    if spec.startswith("-"):
        reject_excluded_presets(list(relative_spec_exclusions(spec)))
    if spec.startswith(("+", "-")) and default_tools is None:
        default_tools = [
            tool.name
            for tool in get_toolchain(None, strict=strict, include_mcp=include_mcp)
        ]
    if spec.startswith("+"):
        additional_tools = [
            tool.strip() for tool in spec[1:].split(",") if tool.strip()
        ]
        assert default_tools is not None
        resolved = default_tools.copy()
        for tool in additional_tools:
            if tool not in resolved:
                resolved.append(tool)
        if interactive:
            extra = interactive_default_tools(resolved, include_mcp=include_mcp)
            # A glob or hint can explicitly select watch without spelling its
            # name. Such a match must survive later non-interactive resumes.
            explicit_watch = any(
                tool.name == "watch"
                and tool_matches_allowlist(tool.name, additional_tools, tool.hints)
                for tool in get_available_tools(include_mcp=include_mcp)
            )
            implicit_watch = "watch" in extra and not explicit_watch
            resolved += extra
        return resolved, implicit_watch
    if spec.startswith("-"):
        excluded_tools = list(relative_spec_exclusions(spec))
        assert default_tools is not None
        interactive_tools = interactive_default_tools(
            default_tools, include_mcp=include_mcp
        )
        # ``complete`` is no default tool, but it is excludable in every mode:
        # an autonomous run would append it after resolving, and a saved
        # ``-complete`` re-resolves on each resume, so warning here would
        # repeat a valid choice on every interactive resume.
        non_default = [
            t
            for t in excluded_tools
            if t not in default_tools + interactive_tools
            and t not in TOOL_PRESETS
            and t != "complete"
            and not is_mcp_allowlist_entry(t)
        ]
        # An absent MCP-qualified name can belong to an offline server. Local
        # typos still warn, even when MCP discovery was deliberately skipped.
        if non_default:
            logger.warning(
                "Tool(s) %s are not in the default toolset and cannot be excluded",
                ", ".join(non_default),
            )
        resolved = [tool for tool in default_tools if tool not in excluded_tools]
        # A saved ``-a,+b`` also adds ``b``, as ``+b`` does to the defaults.
        additional_tools = list(relative_spec_additions(spec))
        resolved += [tool for tool in additional_tools if tool not in resolved]
        if interactive:
            extra = [
                tool
                for tool in interactive_default_tools(resolved, include_mcp=include_mcp)
                if tool not in excluded_tools
            ]
            # As in the ``+`` branch: a glob or hint added next to the
            # exclusions can select watch without spelling its name.
            explicit_watch = any(
                tool.name == "watch"
                and tool_matches_allowlist(tool.name, additional_tools, tool.hints)
                for tool in get_available_tools(include_mcp=include_mcp)
            )
            implicit_watch = "watch" in extra and not explicit_watch
            resolved += extra
        return resolved, implicit_watch
    if spec == "":
        return [], False
    return [tool.strip() for tool in spec.split(",") if tool.strip()], False


def init_tools(
    allowlist: list[str] | None = None,
    *,
    include_mcp: bool = True,
    read_only: bool = False,
    interactive: bool | None = None,
    saved_tools: tuple[str, ...] | None = None,
) -> list[ToolSpec]:
    """Initialize tools in a thread-safe manner.

    This function is thread-safe and can be called from multiple threads.
    Each thread will get its own copy of the tools.

    If allowlist is not provided, it will be loaded from the environment variable
    TOOL_ALLOWLIST or the chat config (if set).

    Items in allowlist can be tool names (e.g. "shell") or paths to .py files
    containing ToolSpec definitions (e.g. "path/to/mytool.py").

    ``include_mcp`` (default True) is passed through to discovery. Set False to
    skip connecting configured MCP servers — used by snapshot/export paths that
    must not mutate the environment as a side effect of listing tools.

    ``read_only`` (set for a read-only agent profile) removes functions that
    act outside the workspace, such as peer messaging; see
    ``restrict_tools_for_read_only``. The profile saved in the current chat
    config is always applied, so that every frontend (server, TUI) keeps it.
    Once enabled, the restriction persists across reinitialization until
    ``clear_tools()`` starts a fresh session.

    ``interactive`` is the current frontend's mode when it is known. ``None``
    falls back to the chat config, which is persisted and may describe the run
    that created the conversation rather than the one resuming it.

    ``saved_tools`` is the list a conversation already had on disk. Its entries
    that cannot run on this machine are skipped with a warning instead of
    raising. By default it applies only when the list being loaded is the
    current chat config's own, so any other explicit list stays strict.
    """
    from ..config import get_config  # fmt: skip
    from ..profiles import is_read_only_profile  # fmt: skip

    with _tools_init_lock:
        loaded_tools = _get_loaded_tools()
        config = get_config()

        # `complete` ends a turn, so it belongs to autonomous sessions only. The
        # current frontend's mode is authoritative: a resumed conversation can
        # carry a stale `interactive=False` from the run that created it (e.g.
        # resuming an autonomous chat in the TUI), which must not enable it.
        frontend_interactive = interactive
        if frontend_interactive is None:
            frontend_interactive = (
                config.chat.interactive if config.chat is not None else True
            )

        if allowlist is None:
            env_allowlist = config.get_env("TOOL_ALLOWLIST")
            if env_allowlist:
                from ..config.cli_setup import tools_from_setting  # fmt: skip

                allowlist = tools_from_setting(
                    env_allowlist,
                    lambda: get_toolchain(None, strict=False, include_mcp=include_mcp),
                    keep_relative=True,
                )
            elif config.chat and config.chat.tools is not None:
                allowlist = config.chat.tools

        if (
            saved_tools is None
            and config.chat is not None
            and allowlist == config.chat.tools
        ):
            saved_tools = config.chat._saved_tools

        # Disk and callers may pass a persisted ``+x``/``-x`` selector. Expand
        # it before partitioning so ``+./tool.py`` is defaults plus the path.
        if spec := relative_tool_selector(allowlist):
            allowlist, _ = resolve_tool_allowlist_spec(
                spec,
                # Without a chat the defaults get neither watch nor complete,
                # unless the caller named the mode.
                interactive=(
                    interactive
                    if interactive is not None
                    else frontend_interactive and config.chat is not None
                ),
                include_mcp=include_mcp,
                strict=False,
            )
            # "Defaults plus or minus X" keeps what plain defaults get below:
            # without `complete` an autonomous session cannot end its turn.
            # `-complete` asks for exactly that, so it stays out.
            if (
                config.chat is not None
                and not frontend_interactive
                and "complete" not in allowlist
                and not excludes_complete(spec)
            ):
                allowlist.append("complete")
            # A saved selector skips a tool it adds that cannot run here, like
            # a saved plain name does. Its entries are the names after the sign.
            if saved_tools and relative_tool_selector(list(saved_tools)) == spec:
                saved_tools = relative_spec_additions(spec)

        allowlist = expand_tool_allowlist_presets(allowlist)
        # Startup initializes the same list twice; report skipped tools once.
        repeated = tools_initialized() and get_session_allowlist() == allowlist
        # The permission boundary keeps skipped names: a tool that becomes
        # available during the conversation may still be enabled.
        set_session_allowlist(allowlist)
        if read_only or (
            config.chat is not None and is_read_only_profile(config.chat.agent_profile)
        ):
            _read_only_session_var.set(True)

        if allowlist and saved_tools:
            unavailable = unavailable_tools(saved_tools, include_mcp=include_mcp)
            for name in allowlist:
                if name in unavailable and not repeated:
                    logger.warning("%s Skipping.", unavailable[name])
            allowlist = [name for name in allowlist if name not in unavailable]

        # Partition allowlist into file paths and tool names
        file_paths: list[str] = []
        tool_names: list[str] = []
        for item in allowlist or []:
            if is_tool_file_path(item):
                file_paths.append(item)
            else:
                tool_names.append(item)

        # Load tools from file paths first. All specs exported by explicitly
        # named files are permitted; named built-ins may satisfy dependencies.
        file_tools: list[ToolSpec] = []
        if file_paths:
            from .base import load_from_file

            for file_path in file_paths:
                try:
                    path = Path(file_path).expanduser()
                    file_tools.extend(load_from_file(path))
                except (RuntimeError, ValueError) as e:
                    raise UnknownToolError(str(e)) from e
            available = [*file_tools, *get_available_tools(include_mcp=include_mcp)]
            permitted = [*(tool.name for tool in file_tools), *tool_names]
            file_tools = _add_required_tools(file_tools, available, allowlist=permitted)
            # ``_add_required_tools`` appends companions after dependants, and
            # file order is arbitrary — init in dependency order (with cycle
            # breaking) so a skipped companion cannot leave a dependent loaded.
            _init_file_plugin_tools(file_tools, loaded_tools)

        # Load built-in tools by name
        # When file paths are present, only load explicitly named built-in tools
        # (file_paths + no names = only file tools; file_paths + names = both)
        name_allowlist = tool_names if (tool_names or file_paths) else allowlist
        default_completion = (
            allowlist is None and config.chat is not None and not frontend_interactive
        )
        selected_tools = get_toolchain(name_allowlist, include_mcp=include_mcp)
        if allowlist is None and config.chat is not None and frontend_interactive:
            if extra := interactive_default_tools(
                [t.name for t in selected_tools], include_mcp=include_mcp
            ):
                selected_tools.extend(
                    get_toolchain(
                        extra, include_mcp=include_mcp, warn_skipped_mcp=False
                    )
                )
        if default_completion:
            # The lookup above already reported skipped MCP tools. Repeating the
            # warning for this internal `complete` probe would claim the operator
            # excluded tools they never named.
            selected_tools.extend(
                get_toolchain(
                    ["complete"], include_mcp=include_mcp, warn_skipped_mcp=False
                )
            )
        plugin_tool_ids = _plugin_tool_ids()
        pending_tools = [
            tool
            for tool in selected_tools
            if not (is_read_only_session() and _denied_for_read_only(tool))
        ]
        # One scheduler for both groups: a module-exported tool's init() can
        # require a direct plugin spec (and vice versa). Ordinary init failures
        # remain fatal; plugin failures and their dependents are skipped.
        _init_file_plugin_tools(
            pending_tools,
            loaded_tools,
            strict_ids={id(t) for t in pending_tools} - plugin_tool_ids,
        )
        skipped_plugins = {t.name for t in pending_tools} - {
            t.name for t in loaded_tools
        }

        if is_read_only_session():
            loaded_tools[:] = restrict_tools_for_read_only(loaded_tools)
        loaded_tools[:] = with_direct_function_calls(loaded_tools)

        available_tools = get_available_tools(include_mcp=include_mcp)
        for tool_name in tool_names:
            if is_hint_pattern(tool_name):
                continue  # hint patterns match 0+ tools by hint, no name validation
            if not include_mcp and is_mcp_allowlist_entry(tool_name):
                continue  # MCP names are not discoverable when include_mcp=False
            if matching_allowlist_tools(tool_name, loaded_tools):
                continue
            matched_available = matching_allowlist_tools(tool_name, available_tools)
            if matched_available:
                if is_read_only_session() and all(
                    _denied_for_read_only(tool) for tool in matched_available
                ):
                    # Deliberately dropped by restrict_tools_for_read_only, e.g. a
                    # resumed conversation whose stored tools name ``append``.
                    logger.info(
                        "Tool '%s' is not loaded in a read-only session.", tool_name
                    )
                    continue
                if all(tool.name in skipped_plugins for tool in matched_available):
                    continue  # Failed plugin initializers/companions were logged above.
                if any(tool.is_available for tool in matched_available):
                    raise ValueError(
                        f"Tool '{tool_name}' matched available tools that should "
                        "have been loaded but were not found in loaded_tools"
                    )
                logger.warning(
                    "%s Skipping.", _unavailable_message(tool_name, matched_available)
                )
                continue
            raise ValueError(f"Tool '{tool_name}' not found")

        _tools_initialized_var.set(True)
        return loaded_tools


def _unavailable_message(tool_name: str, matched_tools: list[ToolSpec]) -> str:
    """Build an accurate 'unavailable' message, preferring a tool-provided hint."""
    hint = next((t.available_hint for t in matched_tools if t.available_hint), None)
    base = f"Tool '{tool_name}' is unavailable"
    if hint:
        hint = hint.rstrip()
        if hint[-1:] not in ".!?":
            hint += "."
        return f"{base}: {hint}"
    return (
        f"{base} — it was discovered but its availability check failed "
        "(a required service may not be running, or optional "
        "dependencies/credentials are missing)."
    )


class UnknownToolError(ValueError):
    """A tool allowlist entry names a tool that cannot be provided.

    Covers a name that matches nothing, a tool file that is missing or cannot be
    loaded, a discovered-but-unavailable tool, and a companion tool that is
    missing or not permitted by the allowlist. Subclasses ValueError so existing
    handlers keep working; CLI entry points catch it to report a one-line error
    instead of a traceback.
    """


class ToolSettingError(UnknownToolError):
    """``TOOL_ALLOWLIST`` holds a value that cannot be parsed.

    Reported like an unknown name in it. Falling back to the default tools would
    turn on what the setting was meant to leave out.
    """


_PLAIN_TOOL_NAME = re.compile(r"[A-Za-z0-9_]+")


def unavailable_tools(
    names: tuple[str, ...], *, include_mcp: bool = True
) -> dict[str, str]:
    """Map each name of a known tool that cannot run here to the reason.

    A plain name that no tool has here (``todoread``, which 0.31 renamed to
    ``todo``, or a plugin tool whose plugin is not installed) is included too: it
    is as little use to the conversation as an unavailable one. So are a tool file
    that was deleted and, once MCP servers were asked, an MCP tool that none of them
    has. So is a glob that matches no available tool (``gone*``). Presets and hint
    patterns are left out.
    """
    available = get_available_tools(include_mcp=include_mcp)
    by_name = {tool.name: tool for tool in available}
    matches: dict[str, list[ToolSpec]] = {}
    unavailable: dict[str, str] = {}
    for name in names:
        if is_tool_file_path(name):
            if not Path(name).expanduser().exists():
                unavailable[name] = f"Tool file '{name}' does not exist anymore."
            continue
        if is_hint_pattern(name):
            continue
        matched = matching_allowlist_tools(name, available)
        if matched:
            matches[name] = matched
        elif _PLAIN_TOOL_NAME.fullmatch(name):
            unavailable[name] = f"Tool '{name}' is not known here."
        elif any(c in name for c in "*?["):
            # A glob that matches nothing (``github.*`` with the server down)
            # would make the strict lookup raise. An MCP-form glob stays when
            # MCP servers were not asked: they may still provide a match.
            if include_mcp or "." not in name:
                unavailable[name] = f"No tool here matches '{name}'."
        elif include_mcp and "." in name:
            unavailable[name] = f"No MCP server here has the tool '{name}'."

    skipped: set[str] = set()
    for name, matched in matches.items():
        if not any(tool.is_available for tool in matched):
            unavailable[name] = _unavailable_message(name, matched)
            skipped.update(tool.name for tool in matched)

    def blocked_by(tool: ToolSpec) -> str | None:
        """The first companion this tool needs that cannot be loaded here."""
        for req in tool.requires_tools:
            dep = by_name.get(req)
            if req in skipped or dep is None or not dep.is_available:
                return req
        return None

    # A tool that needs a skipped or missing companion cannot run either, and
    # dropping it can block another tool in turn.
    changed = True
    while changed:
        changed = False
        for name, matched in matches.items():
            if name in unavailable:
                continue
            runnable = [t for t in matched if t.is_available and not blocked_by(t)]
            if runnable:
                continue
            tool = next(t for t in matched if t.is_available)
            unavailable[name] = (
                f"Tool '{tool.name}' requires '{blocked_by(tool)}', "
                "which is not available."
            )
            skipped.update(t.name for t in matched)
            changed = True
    return unavailable


def get_toolchain(
    allowlist: list[str] | None,
    *,
    strict: bool = True,
    include_mcp: bool = True,
    warn_skipped_mcp: bool = True,
) -> list[ToolSpec]:
    allowlist = expand_tool_allowlist_presets(allowlist)

    # Validate allowlist if provided
    # When strict=False, warn about missing/unavailable tools instead of raising.
    # Server contexts use strict=False since conversations may reference tools
    # that are no longer available.
    if allowlist is not None:
        available_tools = get_available_tools(include_mcp=include_mcp)
        available_tool_names = [tool.name for tool in available_tools]

        for tool_name in allowlist:
            if is_hint_pattern(tool_name):
                continue  # hint patterns match by tool hints, not by name
            matched_tools = matching_allowlist_tools(tool_name, available_tools)
            if not matched_tools:
                if not include_mcp and is_mcp_allowlist_entry(tool_name):
                    continue  # MCP names are not discoverable when include_mcp=False
                if strict:
                    raise UnknownToolError(
                        f"Tool '{tool_name}' not found. Available tools: {', '.join(sorted(available_tool_names))}"
                    )
                logger.warning("Tool '%s' in allowlist not found, skipping", tool_name)
                continue

            if is_read_only_session() and all(
                _denied_for_read_only(tool) for tool in matched_tools
            ):
                continue
            if not any(tool.is_available for tool in matched_tools):
                msg = _unavailable_message(tool_name, matched_tools)
                if strict:
                    raise UnknownToolError(msg)
                logger.warning("%s Skipping.", msg)
                continue

    tools = []
    warn_on_skipped_mcp = False
    if allowlist:
        warn_on_skipped_mcp = not allowlist_contains_glob(allowlist)
    skipped_mcp_tools = []
    for tool in get_available_tools(include_mcp=include_mcp):
        explicitly_allowed = allowlist is not None and tool_matches_allowlist(
            tool.name, allowlist, tool.hints
        )
        if allowlist is not None and not explicitly_allowed:
            if warn_on_skipped_mcp and tool.is_mcp and tool.is_available:
                skipped_mcp_tools.append(tool.name)
            continue
        if is_read_only_session() and _denied_for_read_only(tool):
            continue
        if not tool.is_available:
            continue
        if tool.disabled_by_default:
            if not explicitly_allowed:
                continue
        tools.append(tool)
    available_tools = get_available_tools(include_mcp=include_mcp)
    if strict:
        tools = _add_required_tools(
            tools,
            available_tools,
            allowlist=allowlist,
        )
    else:
        tools = _resolve_available_tool_requirements(
            tools,
            available_tools,
            allowlist=allowlist,
        )
    if skipped_mcp_tools and warn_skipped_mcp:
        allowlist_key = tuple(allowlist or [])
        with _warned_mcp_allowlists_lock:
            should_warn = allowlist_key not in _warned_mcp_allowlists
            if should_warn:
                _warned_mcp_allowlists.add(allowlist_key)
        if should_warn:
            logger.warning(
                "Tool allowlist excluded MCP tools: %s. Add glob patterns like "
                "'<server>.*' to include grouped MCP tools.",
                ", ".join(sorted(skipped_mcp_tools)),
            )
    return tools


def _resolve_available_tool_requirements(
    tools: list[ToolSpec],
    available: list[ToolSpec],
    *,
    allowlist: list[str] | None,
) -> list[ToolSpec]:
    """Resolve each selected tool independently, skipping broken closures."""
    resolved: list[ToolSpec] = []
    for tool in tools:
        try:
            candidate = _add_required_tools(
                [tool],
                available,
                allowlist=allowlist,
            )
        except ValueError as error:
            logger.warning(
                "%s Skipping tool '%s' with unsatisfied companion requirements.",
                error,
                tool.name,
            )
            continue
        known = {item.name for item in resolved}
        resolved.extend(item for item in candidate if item.name not in known)
    return resolved


def _add_required_tools(
    tools: list[ToolSpec],
    available: list[ToolSpec],
    *,
    allowlist: list[str] | None = None,
    already_loaded: set[str] | None = None,
) -> list[ToolSpec]:
    """Append available companions while preserving the capability boundary.

    ``None`` means unrestricted. With an explicit allowlist, every companion
    must match it; requiring a tool never silently grants an unlisted capability.
    Runs to a fixpoint so dependency chains resolve.
    """
    by_name = {t.name: t for t in available}
    loaded = {t.name for t in tools} | (already_loaded or set())
    queue = [t for t in tools if t.requires_tools]
    traversed: set[str] = set()
    while queue:
        tool = queue.pop()
        if tool.name in traversed:
            continue
        traversed.add(tool.name)
        for name in tool.requires_tools:
            dep = by_name.get(name)
            if is_read_only_session() and (
                name in _READ_ONLY_DENIED_TOOLS
                or (dep is not None and _denied_for_read_only(dep))
            ):
                raise ValueError(
                    f"Tool '{name}' is not allowed in a read-only session "
                    f"(required by '{tool.name}')"
                )
            if name in loaded:
                if dep is not None and dep.requires_tools:
                    queue.append(dep)
                continue
            if dep is None or not dep.is_available:
                raise UnknownToolError(
                    f"Tool '{tool.name}' requires '{name}', which is not available"
                )
            if allowlist is not None and not tool_matches_allowlist(
                dep.name, allowlist, dep.hints
            ):
                raise UnknownToolError(
                    f"Tool '{tool.name}' requires '{name}', which is not permitted "
                    "by the tool allowlist"
                )
            logger.info("Loading '%s' because '%s' requires it", name, tool.name)
            tools.append(dep)
            loaded.add(name)
            if dep.requires_tools:
                queue.append(dep)
    return tools


def _enable_hint_for_disabled_tool(tool_name: str) -> str:
    """Hint how to enable a disabled-by-default tool, if we already know it.

    Reads the available-tools cache only. Must not rediscover: this runs on
    the unpaired-tool error path, which has to keep the tool_use/tool_result
    pairing valid even when discovery would be slow or fail.
    """
    cached = _get_available_tools_cache() or []
    tool = next((t for t in cached if t.name == tool_name), None)
    if tool is None:
        return ""
    if tool.is_function_only:
        # With ipython loaded, function-only tools keep no call path of their
        # own (#4953): their functions are reachable through ipython.
        if has_tool(FUNCTION_CALL_TOOL):
            assert tool.functions  # is_function_only guarantees a nonempty list
            # IPython registers the callable's __name__, not the tool/metadata name.
            function_name = tool.functions[0].fn.__name__
            return (
                f" Its functions are called from Python code through the "
                f"'{FUNCTION_CALL_TOOL}' tool, e.g. {function_name}(...)."
            )
        # Without ipython, a loaded function-only tool is directly callable
        # (with_direct_function_calls); one that is still uncallable was
        # installed bypassing that path. An unloaded one only needs to be
        # allowlisted, so never steer toward granting ipython (#4964).
        if has_tool(tool_name):
            return (
                " It is loaded without a direct call path; unload and reload "
                f"'{tool_name}' to call its functions directly."
            )
    if tool.disabled_by_default and not _is_session_allowlisted(tool):
        return f" Add --tools +{tool_name} to enable it."
    return ""


def _is_session_allowlisted(tool: ToolSpec) -> bool:
    allowlist = get_session_allowlist()
    return allowlist is not None and tool_matches_allowlist(
        tool.name, allowlist, tool.hints
    )


@trace_function(name="tools.execute_msg", attributes={"component": "tools"})
def execute_msg(
    msg: Message,
    log: Log | None = None,
    workspace: Path | None = None,
    tool_timings: dict[str, float] | None = None,
    on_tool_execution: Callable[[int, ToolUse], None] | None = None,
) -> Generator[Message, None, None]:
    """Uses any tools called in a message and returns the response.

    Args:
        msg: The assistant message whose tool uses should be executed.
        log: Optional conversation log (passed through to tool execution).
        workspace: Optional workspace path (passed through to tool execution).
        tool_timings: Optional dict to accumulate per-tool wall-clock durations
            in milliseconds.  If provided, each executed tool's name is used as
            the key and its duration (ms) is *added* to any existing value so
            repeated calls to the same tool accumulate correctly.  Pass an empty
            dict ``{}`` from the caller and read it back after the generator is
            exhausted to obtain ``tool_ms_by_name`` for timing metadata.
        on_tool_execution: Called with the call index and tool use immediately
            before a runnable call executes, after the availability check.
    """
    assert msg.role == "assistant", "Only assistant messages can be executed"

    # Materialize every parsed tool_use first so each structured call still gets
    # exactly one result. Evaluate runnability once per call, immediately before
    # the branch, so an earlier request_tool_change in this response can enable
    # or disable a sibling without a concurrent load/unload skipping both the
    # execute and pairing paths (Anthropic 400, #554).
    classified = list(ToolUse.iter_from_content(msg.content))

    if not classified:
        return

    remaining = iter(enumerate(classified))
    for index, tooluse in remaining:
        runnable = tooluse.is_runnable
        if runnable:
            if on_tool_execution is not None:
                on_tool_execution(index, tooluse)
            with terminal_state_title(f"🛠️ running {tooluse.tool}"):
                t0 = time.monotonic()
                outputs: list[Message] = []
                elapsed_ms: float | None = None
                try:
                    window = enter_tool_window()
                    try:
                        raise_if_worker_stopped()
                        for output in tooluse.execute(
                            log=log, workspace=workspace, call_index=index
                        ):
                            # Preserve partial output if execution is interrupted.
                            outputs.append(output)  # noqa: PERF402
                    finally:
                        if window is not None:
                            window.end()
                    elapsed_ms = (time.monotonic() - t0) * 1000
                    # Only the final own result gets the duration. Progress and
                    # hook messages must not multiply the measured call time.
                    for i in range(len(outputs) - 1, -1, -1):
                        output = outputs[i]
                        if (
                            output.call_id == tooluse.call_id
                            if tooluse.call_id is not None
                            else (output.metadata or {}).get("tool_call") == index
                        ):
                            outputs[i] = stamp_tool_result_timing(output, elapsed_ms)
                            break
                except KeyboardInterrupt:
                    elapsed_ms = (time.monotonic() - t0) * 1000
                    clear_interruptible()
                    completed_index = next(
                        (
                            i
                            for i in range(len(outputs) - 1, -1, -1)
                            if tooluse.call_id is not None
                            and outputs[i].call_id == tooluse.call_id
                        ),
                        None,
                    )
                    if completed_index is not None:
                        outputs[completed_index] = stamp_tool_result_timing(
                            outputs[completed_index], elapsed_ms
                        )
                    yield from outputs
                    if completed_index is None:
                        yield stamp_tool_result_timing(
                            _stamp_call(
                                Message(
                                    "system",
                                    INTERRUPT_CONTENT,
                                    call_id=tooluse.call_id,
                                ),
                                index,
                            ),
                            elapsed_ms,
                        )
                    # Drain the rest: any structured tool_use that's left in the
                    # message still needs a paired tool_result or the next API
                    # request will 400 with a dangling tool_use.
                    for rem_index, rem_tu in remaining:
                        if rem_tu.call_id is not None:
                            yield _stamp_call(
                                Message(
                                    "system",
                                    f"Tool '{rem_tu.tool}' was not executed (interrupted).",
                                    call_id=rem_tu.call_id,
                                    metadata={"tool_status": "denied"},
                                ),
                                rem_index,
                            )
                    # Control flow is separate from native results: a call-ID
                    # result cannot also be the return-to-prompt marker.
                    yield Message(
                        "system", INTERRUPT_CONTENT, metadata={"interrupt_marker": True}
                    )
                    return
                else:
                    yield from outputs
                finally:
                    if tool_timings is not None:
                        if elapsed_ms is None:
                            elapsed_ms = (time.monotonic() - t0) * 1000
                        tool_timings[tooluse.tool] = (
                            tool_timings.get(tooluse.tool, 0.0) + elapsed_ms
                        )
        elif tooluse.call_id is not None:
            # A structured (tool-format) tool_use that isn't runnable still needs
            # a paired tool_result, or the next API request dangles it and 400s.
            # Markdown code blocks (call_id is None) are not API tool_uses, so
            # they're intentionally left unpaired.
            logger.warning(
                "Tool '%s' is not runnable; emitting an error tool_result to keep "
                "the tool_use/tool_result pairing valid.",
                tooluse.tool,
            )
            error_msg = (
                f"Tool '{tooluse.tool}' is not available for execution."
                + _enable_hint_for_disabled_tool(tooluse.tool)
            )
            yield _stamp_call(
                Message(
                    "system",
                    error_msg,
                    call_id=tooluse.call_id,
                    metadata={"tool_status": "denied"},
                ),
                index,
            )


def stamp_tool_result_timing(msg: Message, elapsed_ms: float) -> Message:
    """Attach a call's duration before its result is first persisted.

    Native results retain their call_id; markdown/XML results use tool_call.
    Callers must select the final own result, not progress or hook messages.
    """
    from ..message import MessageMetadata

    metadata: MessageMetadata = {**(msg.metadata or {})}
    metadata["timings"] = {
        **metadata.get("timings", {}),
        "tool_ms": round(elapsed_ms, 1),
    }
    return msg.replace(metadata=metadata)


def _stamp_call(msg: Message, index: int) -> Message:
    """Record which tool call produced a message: its position among the tool
    calls of the assistant message (``ToolUse.iter_from_content`` order).

    Lets UIs show results under the call that caused them, also for markdown
    and XML calls, which have no ``call_id``. In metadata, which isn't sent
    to models (``call_id`` is: providers pair it with an API tool_use).
    ToolUse.execute does this for the tool's own output (not hook messages);
    this covers the results execute_msg itself emits.
    """
    return msg.replace(metadata={**(msg.metadata or {}), "tool_call": index})


def get_tool_for_langtag(lang: str) -> ToolSpec | None:
    """Get the tool that handles a given language tag.

    Called often when checking streaming output for executable blocks.
    Not cached since tools are thread-local and caching would be complex/brittle.
    """
    block_type = lang.split(" ")[0]
    for tool in _get_loaded_tools():
        if block_type in tool.block_types:
            return tool
    return None


def is_supported_langtag(lang: str) -> bool:
    return bool(get_tool_for_langtag(lang))


def get_available_tools(include_mcp: bool = True) -> list[ToolSpec]:
    from ..config import get_config  # fmt: skip
    from .mcp_adapter import create_mcp_tools  # fmt: skip

    # Only use cache if we want MCP tools (cache always includes MCP)
    available_tools = _get_available_tools_cache() if include_mcp else None

    if available_tools is None:
        # We need to load tools first
        config = get_config()

        tool_modules: list[str] = []
        env_tool_modules = config.get_env("TOOL_MODULES", "gptme.tools")

        if env_tool_modules:
            tool_modules = env_tool_modules.split(",")

        # Add plugin tool modules (user + project [plugins], layered)
        plugin_paths, enabled_plugins = config.get_plugin_config()
        if plugin_paths:
            plugin_tool_modules = get_plugin_tool_modules(
                plugin_paths,
                enabled_plugins=enabled_plugins,
            )
            tool_modules.extend(plugin_tool_modules)

        # Add tool modules from active plugins (scoped to current config)
        from ..plugins.registry import get_active_plugins

        all_plugins = get_active_plugins(config)
        for plugin in all_plugins:
            for mod in plugin.tool_modules:
                if mod not in tool_modules:
                    tool_modules.append(mod)

        available_tools = list(_discover_tools(tool_modules))

        # Add direct ToolSpec instances from unified plugins, then sort everything together
        for plugin in all_plugins:
            available_tools.extend(plugin.tools)

        available_tools.sort()

        if include_mcp:
            available_tools.extend(create_mcp_tools(config))
            # Only cache if we included MCP tools
            _set_available_tools_cache(available_tools)
        else:
            # Don't cache partial results
            return available_tools

    return available_tools


def extend_tools_cache(new_specs: list[ToolSpec]) -> None:
    """Extend the cached available-tools list with newly-loaded ToolSpecs.

    Called by mcp_adapter.load_mcp_server() so dynamically-loaded server tools
    are immediately invocable without discarding and rebuilding the whole cache.
    Does nothing when the cache is cold (None) — the next get_available_tools()
    call will pick up the new server via create_mcp_tools() instead.
    """
    cached = _get_available_tools_cache()
    if cached is not None:
        _set_available_tools_cache([*cached, *new_specs])


def remove_from_tools_cache(spec_names: list[str]) -> None:
    """Remove a server's ToolSpecs from the cache when it is unloaded.

    Called by mcp_adapter.unload_mcp_server(). Matches exact tool names (a
    server owns ``server.<tool>`` specs it registered at load time), so
    unloading ``foo`` never touches a distinct ``foo.bar`` server's tools.
    """
    names = set(spec_names)
    cached = _get_available_tools_cache()
    if cached is not None:
        _set_available_tools_cache([s for s in cached if s.name not in names])


def load_dynamic_tool_specs(specs: list[ToolSpec]) -> None:
    """Make dynamically-loaded ToolSpecs active in the current context.

    Called by mcp_adapter.load_mcp_server() after the available-tools cache is
    extended: initializes each spec (hooks, etc.) and appends it to the
    context-local loaded tool set so get_tools()/get_tool() can select and
    execute it immediately. Tools already loaded are skipped.
    """
    with _tools_init_lock:
        if is_read_only_session():
            specs = restrict_tools_for_read_only(specs)
        for spec in specs:
            if has_tool(spec.name):
                continue
            initialized = _init_single_tool(spec, on_error="skip")
            if initialized is None:
                continue
            active = [initialized]
            if is_read_only_session():
                active = with_direct_function_calls(
                    restrict_tools_for_read_only(active)
                )
            _loaded_tools_var.set([*_get_loaded_tools(), *active])
            logger.info("Loaded dynamic tool '%s'", initialized.name)


def unload_dynamic_tool_specs(spec_names: list[str]) -> None:
    """Remove dynamically-loaded ToolSpecs from the current context on unload.

    Complement of load_dynamic_tool_specs(): matches exact names and
    best-effort unregisters session-local hooks.
    """
    names = set(spec_names)
    # Compute and mutate under the lock: reading outside it could snapshot a
    # tool a concurrent load just added, unregistering hooks for the old object
    # while the list replacement removes the new one (stale-hook race).
    with _tools_init_lock:
        removed = [t for t in _get_loaded_tools() if t.name in names]
        if not removed:
            return
        for tool in removed:
            _unregister_tool_hooks(tool)
        _loaded_tools_var.set([t for t in _get_loaded_tools() if t.name not in names])
        for tool in removed:
            logger.info("Unloaded dynamic tool '%s'", tool.name)


def clear_tools():
    """Clear all context-local tool state.

    Resets the ContextVar-bound tool list so the current context has a
    fresh empty list, fully decoupled from any other context (parent
    thread, sibling thread, etc.).

    Does NOT clear module-global state like _warned_mcp_allowlists, which
    is shared across all contexts for log-deduplication. Only the
    context-local tool list and its cache are reset.
    """
    _set_available_tools_cache(None)
    _loaded_tools_var.set([])
    _tools_initialized_var.set(False)
    _session_allowlist_var.set(None)
    _read_only_session_var.set(False)


def get_tools() -> list[ToolSpec]:
    """Returns all loaded tools"""
    return _get_loaded_tools()


def get_native_tools() -> list[ToolSpec]:
    """Return the loaded tools to offer the provider as native tool calls.

    Order matters: the schema is part of the provider's prompt-cache prefix.
    """
    return [t for t in get_tools() if t.is_native]


def tools_initialized() -> bool:
    """Return whether init_tools() ran in the current context."""
    return _tools_initialized_var.get()


def set_tools(tools: list[ToolSpec]) -> None:
    """Set the loaded tools for the current context.

    Useful for restoring tools in a new asyncio task context where
    ContextVars from the parent context aren't visible.
    """
    _loaded_tools_var.set(tools)
    _tools_initialized_var.set(True)


def get_session_allowlist() -> list[str] | None:
    """Return the operator tool allowlist captured by the last init_tools()."""
    return _session_allowlist_var.get()


def set_session_allowlist(allowlist: list[str] | None) -> None:
    """Override the session tool allowlist for this context.

    ``None`` means unrestricted. An explicit list is the hard cap that
    ``request_tool_change`` enablement must honor.
    """
    # Pin operator-approved files in the parent's workspace before a child
    # changes cwd. Re-resolving a relative path there can import another file.
    # Use is_tool_file_path(): a slash is not enough, because MCP names may
    # embed a server path (e.g. docs/team.echo_text).
    _session_allowlist_var.set(
        [
            str(Path(item).expanduser().resolve()) if is_tool_file_path(item) else item
            for item in allowlist
        ]
        if allowlist is not None
        else None
    )


def unload_tool(tool_name: str) -> ToolSpec:
    """Unload one tool and best-effort unregister its session-local hooks.

    Commands are *not* unregistered. The slash-command registry is
    process-global (``gptme.commands.base._command_registry``), shared by every
    session in this process. Dropping a command here would remove that slash
    command from sibling conversations on gptme-server even though their
    context-local tool sets still contain the tool. Hooks are ContextVar-backed,
    so unregistering them is session-scoped and safe.

    Session isolation for commands is enforced at dispatch: ``handle_cmd``
    refuses to run a tool-owned command when that tool is not in this
    session's loaded set.
    """
    with _tools_init_lock:
        tool = get_tool(tool_name)
        if tool is None:
            raise ValueError(f"Tool '{tool_name}' is not loaded")

        # Filter by identity: get_tool() matches name *or* block_types, so a
        # block-type argument would miss a name-only filter and leave a zombie
        # tool loaded after its hooks were unregistered.
        set_tools([loaded for loaded in get_tools() if loaded is not tool])
        _unregister_tool_hooks(tool)

        logger.info("Unloaded tool '%s' mid-conversation", tool_name)
        return tool


def get_tool(tool_name: str) -> ToolSpec | None:
    """Returns a loaded tool by name or block type."""
    loaded_tools = _get_loaded_tools()
    # check tool names
    for tool in loaded_tools:
        if tool.name == tool_name:
            return tool
    # check block types
    for tool in loaded_tools:
        if tool_name in tool.block_types:
            return tool
    return None


def has_tool(tool_name: str) -> bool:
    """Returns True if a tool is loaded."""
    return any(tool.name == tool_name for tool in _get_loaded_tools())


def notify_file_read(path: str, content: str) -> str | None:
    """Store a hashline snapshot unconditionally; return the tag only when hashline_edit is active.

    Always stores a snapshot so hashline_edit can edit files that were read before
    the tool was activated (e.g., via load_tool mid-session). Returns the tag only
    when hashline_edit is loaded so read.py can gate the [path#tag] header.

    This decouples read.py from the hashline_snapshot module: read.py calls this
    function without importing _hashline_snapshot directly.
    """
    from ._hashline_snapshot import store_snapshot

    tag = store_snapshot(path, content)
    return tag if has_tool("hashline_edit") else None


def load_tool(tool_name: str, *, allow_required: bool = False) -> ToolSpec:
    """Load a tool and its required companions mid-conversation.

    Finds the tool in available tools, resolves its companion closure, initializes
    each tool, registers hooks/commands, and adds them to the loaded tools list.
    Required tools must remain inside the session allowlist unless ``allow_required``
    is set by an explicit user action such as ``/tools load``.

    Thread-safe: uses _tools_init_lock to match init_tools() behavior.

    Raises:
        ValueError: If tool not found, already loaded, or denied by read-only policy.
    """
    with _tools_init_lock:
        if is_read_only_session() and tool_name in _READ_ONLY_DENIED_TOOLS:
            raise ValueError(
                f"Tool '{tool_name}' is not allowed in a read-only session"
            )
        if has_tool(tool_name):
            raise ValueError(f"Tool '{tool_name}' is already loaded")

        available = {t.name: t for t in get_available_tools()}
        if tool_name not in available:
            raise ValueError(
                f"Tool '{tool_name}' not found. Available: {', '.join(sorted(available.keys()))}"
            )

        requested_spec = available[tool_name]
        if is_read_only_session() and _denied_for_read_only(requested_spec):
            raise ValueError(
                f"Tool '{tool_name}' is not allowed in a read-only session"
            )
        if not requested_spec.is_available:
            raise ValueError(_unavailable_message(tool_name, [requested_spec]))

        return _load_with_companions(
            [requested_spec],
            list(available.values()),
            allowlist=None if allow_required else get_session_allowlist(),
        )[0]


def load_tools_from_file(path: Path) -> list[ToolSpec]:
    """Load every tool a Python file defines mid-conversation.

    For an explicit user action, ``/tools load path/to/tool.py``: it runs the file.

    Raises:
        ValueError: If the file can't be loaded, or one of its tools can't.
    """
    from .base import load_from_file

    with _tools_init_lock:
        if is_read_only_session():  # reading the file already runs its code
            raise ValueError("A tool file can't be loaded in a read-only session")
        hooks, commands = _copy_hook_registry(), _copy_command_registry()
        try:
            # `alias = tool` in the file gives the same tool twice.
            specs = list({spec.name: spec for spec in load_from_file(path)}.values())
            if not specs:
                raise ValueError(f"No tools found in {path}")
            for spec in specs:
                if has_tool(spec.name):
                    raise ValueError(f"Tool '{spec.name}' is already loaded")
                if not spec.is_available:
                    raise ValueError(_unavailable_message(spec.name, [spec]))
            # A file's own companion wins over one of ours with the same name.
            own = {spec.name for spec in specs}
            others = [t for t in get_available_tools() if t.name not in own]
            return _load_with_companions(specs, [*specs, *others], allowlist=None)
        except (Exception, SystemExit) as err:  # a file may call sys.exit()
            # Both module execution and init() can register hooks and commands.
            _restore_hook_registry(hooks)
            _restore_command_registry(commands)
            if isinstance(err, ValueError):
                raise
            raise ValueError(
                f"Could not load tool file {path}: {type(err).__name__}: {err}"
            ) from err


def _load_with_companions(
    requested: list[ToolSpec],
    available: list[ToolSpec],
    *,
    allowlist: list[str] | None,
) -> list[ToolSpec]:
    """Add tools and what they require to the loaded ones; return the requested.

    The caller holds ``_tools_init_lock``.
    """
    to_load = _add_required_tools(
        list(requested),
        available,
        allowlist=allowlist,
        already_loaded={spec.name for spec in get_tools()},
    )
    if is_read_only_session():
        for spec in to_load:
            if _denied_for_read_only(spec):
                raise ValueError(
                    f"Tool '{spec.name}' is not allowed in a read-only session"
                )
    # Initialize the full closure before publishing any of it to the active
    # toolset.  A companion failure must not leave the requested tool loaded
    # without its dependency (or make a retry fail as "already loaded").
    initialized: list[ToolSpec] = []
    names: dict[int, str] = {}
    # Companions initialize before the tools that require them. In a cycle there
    # is no such order: take the last one, as _add_required_tools appends them.
    pending = [spec for spec in reversed(to_load) if not has_tool(spec.name)]
    loaded = _get_loaded_tools()
    published = len(loaded)
    try:
        while pending:
            waiting = {spec.name for spec in pending}
            index = next(
                (
                    i
                    for i, s in enumerate(pending)
                    if waiting.isdisjoint(s.requires_tools)
                ),
                0,
            )
            spec = pending.pop(index)
            initialized.append(_init_single_tool(spec))
            names[id(spec)] = initialized[-1].name
            # Visible to the tools initialized after it, as at startup.
            loaded.append(initialized[-1])
    finally:
        del loaded[published:]

    if _read_only_session_var.get():
        initialized = restrict_tools_for_read_only(initialized)
    if not has_tool(FUNCTION_CALL_TOOL):
        initialized = with_direct_function_calls(initialized)

    _get_loaded_tools().extend(initialized)
    for spec in initialized:
        logger.info("Loaded tool '%s' mid-conversation", spec.name)

    by_name = {spec.name: spec for spec in initialized}
    return [by_name[names[id(spec)]] for spec in requested]
