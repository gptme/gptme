"""Subagent execution backends — thread, subprocess, and process monitoring.

Extracted from the main subagent module to separate execution logic (how
subagents are spawned and monitored) from the public API and tool registration.

Functions here are internal implementation details called by the main
subagent() function in api.py.
"""

import contextlib
import functools
import logging
import os
import random
import signal
import string
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from collections import Counter
from collections.abc import Iterator
from contextvars import copy_context
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, BinaryIO, Literal

from ...llm.request_cancel import (
    RequestAborted,
    bind_thread_request_cancel,
    register_thread_request_cancel,
    release_thread_request_cancel,
)
from ...llm.retry_abort import bind_thread_generation, release_thread
from ...message import Message
from ...prompt_queue import drain_steer_prompts
from ...util.env_flag import env_flag
from ...util.interrupt import stoppable_worker
from ...util.workspace import current_workspace
from .. import (
    clear_tools,
    get_available_tools,
    get_native_tools,
    get_session_allowlist,
    get_tools,
    load_tool,
    restrict_tools_for_read_only,
    set_read_only_session,
    set_tools,
    with_direct_function_calls,
)
from .._allowlist import (
    allowlist_contains_glob,
    is_hint_pattern,
    is_tool_file_path,
    matching_allowlist_tools,
    tool_matches_allowlist,
)
from ..base import (
    ToolFormat,
    ToolSpec,
    get_tool_format,
)
from ..shell_process import _proc_start_ticks, _process_start_marker
from .concurrency import get_slot_sem
from .hooks import _remember_progress, notify_completion, notify_progress
from .persistence import load_subagent_meta, persist_subagent_meta
from .types import (
    ForkToolSchema,
    ReturnType,
    _subagents,
    _subagents_lock,
    ended_now,
    preserved_notice,
    set_subagent_result_if_absent,
    update_subagent_result_with_branch,
)

if TYPE_CHECKING:
    from collections.abc import Callable

    from .types import Status, Subagent, SubtaskDef

logger = logging.getLogger(__name__)


def _declared_child_tool_format(model: str | None) -> ToolFormat | None:
    """Return the dialect the child's model metadata *declares*, if any.

    Distinguishing "metadata declares a format" from "we defaulted to
    markdown" matters for subprocess children: forcing ``--tool-format
    markdown`` on a custom provider whose metadata carries no format would
    clobber a workspace ``TOOL_FORMAT`` setting (the CLI flag wins over env).
    """
    from ...llm.models import get_default_model, get_model

    meta = get_model(model) if model else get_default_model()
    return meta.default_tool_format if meta else None


def _child_tool_format(model: str | None) -> ToolFormat:
    """Resolve the child's dialect without inheriting the parent's tool format."""
    return _declared_child_tool_format(model) or "markdown"


def _effective_child_tool_format(model: str | None) -> ToolFormat | None:
    """Dialect the parent can *assert* for the subprocess child, if any.

    Only a declared model metadata format is knowable here: it is the value the
    parent passes explicitly as ``--tool-format``. When the child model declares
    none, the child CLI resolves the dialect itself (env, workspace config,
    saved conversation), so the parent must not guess — returning ``None`` keeps
    dialect-specific examples out of the prompt instead of risking a mismatch.
    """
    return _declared_child_tool_format(model)


def _capture_parent_allow_hosts() -> list[str] | None:
    """Snapshot the parent session's host allowlist for a child thread.

    Thread-mode subagents start with a fresh contextvars context, so
    ``_get_allow_hosts()`` would otherwise default to None (unrestricted)
    and ``--allow-hosts`` would not be enforced (#6730). Prefer the live
    ContextVar (what URL checks enforce). Fall back to
    ``chat_config.allow_hosts`` when the ContextVar is still at its default.
    """
    from ...config import get_config
    from .._url_safety import _get_allow_hosts

    hosts = _get_allow_hosts()
    if hosts is not None:
        return list(hosts)
    chat = get_config().chat
    if chat is not None and chat.allow_hosts is not None:
        return list(chat.allow_hosts)
    return None


def _allow_hosts_cli_args(hosts: list[str] | None) -> list[str]:
    """Return argv fragments for the child's ``--allow-hosts`` flag.

    The CLI takes one comma-separated value (see ``gptme.cli.main`` and
    ``parse_allow_hosts``), not repeated flags. ``None`` (unrestricted) omits
    the flag. An empty list is a deliberate block-all allowlist and is
    forwarded as ``--allow-hosts=`` so ``parse_allow_hosts('')`` yields ``[]``.
    """
    if hosts is None:
        return []
    return [f"--allow-hosts={','.join(hosts)}"]


def _apply_parent_allow_hosts(parent_allow_hosts: list[str] | None) -> None:
    """Install the captured host allowlist in this (child) context.

    Both the ContextVar and ChatConfig must carry the value: ``chat()``
    re-applies ``chat_config.allow_hosts`` at startup, which would otherwise
    clobber a ContextVar-only copy when a ChatConfig is present.
    """
    from ...config import get_config
    from .._url_safety import set_session_allow_hosts

    hosts = list(parent_allow_hosts) if parent_allow_hosts is not None else None
    config = get_config()
    if config.chat is not None:
        config.chat.allow_hosts = hosts
    set_session_allow_hosts(hosts)


def _capture_subprocess_tools(
    profile: str | None, parent_tool_allowlist: list[str] | None
) -> str:
    """Resolve patterns in the caller's project/chat config, before threading."""
    from ...profiles import get_profile

    profile_obj = get_profile(profile) if profile else None
    return _subprocess_tools_arg(
        list(profile_obj.tools)
        if profile_obj and profile_obj.tools is not None
        else None,
        parent_tool_allowlist,
    )


def _same_grants(saved: list[str], current: list[str]) -> bool:
    """Compare two allowlists as grants, ignoring named-entry order only.

    Reordering named entries grants nothing new, so a resumed child stays
    continuable. File entries keep their order: load order is part of the
    boundary the operator declared.
    """
    return [item for item in saved if is_tool_file_path(item)] == [
        item for item in current if is_tool_file_path(item)
    ] and {item for item in saved if not is_tool_file_path(item)} == {
        item for item in current if not is_tool_file_path(item)
    }


def _intersect_tool_allowlists(
    saved: list[str] | None, current: list[str] | None
) -> list[str] | None:
    """Freeze both operator boundaries in the caller's tool/config context.

    None means unrestricted, including on legacy records. Differing file-bearing
    boundaries require inert export metadata; reject them without importing code
    to discover whether the intersection would permit the file.
    """
    if saved is None:
        return list(current) if current is not None else None
    if current is None or _same_grants(saved, current):
        return list(saved)

    # A file's exports cannot be established by importing it: its startup code
    # would run before the tightened boundary has authorized that execution.
    # Legacy records have no inert export manifest. Fail closed rather than
    # guessing whether a name/hint grant covers all exports (or their aliases).
    if any(is_tool_file_path(item) for item in [*saved, *current]):
        raise ValueError(
            "Cannot intersect a changed tool-file boundary without saved export "
            "metadata; start a new child with the current tool permissions."
        )

    candidates = {tool.name: tool for tool in get_available_tools()}
    for item in [*saved, *current]:
        if not is_tool_file_path(item) and not allowlist_contains_glob([item]):
            candidates.setdefault(item, ToolSpec(name=item, desc=""))

    def permits(tool: ToolSpec, boundary: list[str]) -> bool:
        return tool_matches_allowlist(tool.name, boundary, tool.hints)

    allowed = {
        name
        for name, tool in candidates.items()
        if permits(tool, saved) and permits(tool, current)
    }
    return sorted(allowed)


_SUBAGENT_SIGNAL_TOOLS = ("complete", "clarify", "progress", "yield")
_SHELL_PGIDS_FILENAME = "shell-pgids"
_SUBPROCESS_STDERR_FILENAME = "stderr.log"
_SUBPROCESS_STDERR_TAIL_BYTES = 16 * 1024
_SUBPROCESS_STDERR_TAIL_LINES = 20
# Held exclusively by the subprocess child for its entire lifetime.
# A surviving child after parent crash keeps the kernel flock until it exits.
# subagent.is_running() uses LOCK_NB to detect a live child cross-restart.
WRITER_LOCK_FILENAME = "subagent-writer.lock"
# Serializes lease acquisition against liveness probes. Both take this gate
# (blocking, but only around a nonblocking flock, so the wait is microseconds)
# so a status probe is never mistaken for a competing writer by a launcher.
WRITER_GATE_FILENAME = "subagent-writer.gate"

# Thread-local storage for subagent context
# Used by the progress tool to know which agent_id it's running as
_thread_local = threading.local()


def get_thread_agent_id() -> str | None:
    """Return the agent_id of the thread-mode subagent running on this thread.

    Only thread-mode subagents (set via _create_subagent_thread) own an
    in-process parent: their updates may use the shared in-memory queues.
    Subprocess-mode identity is deliberately excluded — a child process's
    queues are private to it and never reach the parent.
    """
    return getattr(_thread_local, "agent_id", None)


def get_current_agent_id() -> str | None:
    """Return the agent_id of the currently running subagent, or None.

    Thread-mode subagents: set via _create_subagent_thread (thread-local).
    Subprocess-mode subagents: set via GPTME_SUBAGENT_AGENT_ID env var.

    This answers "am I a subagent?", not "how do I reach my parent?". Callers
    delivering to the parent must use ``get_thread_agent_id()`` to pick the
    in-process queue and the subprocess file channel otherwise.
    """
    return get_thread_agent_id() or os.environ.get("GPTME_SUBAGENT_AGENT_ID")


def _ensure_subagent_signal_tools_loaded() -> None:
    """Load disabled-by-default signal tools needed by every subagent."""
    loaded_names = {tool.name for tool in get_tools()}
    for tool_name in _SUBAGENT_SIGNAL_TOOLS:
        if tool_name not in loaded_names:
            load_tool(tool_name)
            loaded_names.add(tool_name)


def _capture_fork_tool_schema(model: str | None) -> ForkToolSchema | None:
    """Capture the calling session's schema, before the child thread starts.

    ``None`` when the fork runs another model: no cache to share, and that
    model may not support the parent's tool format.
    """
    from ...llm.models import get_default_model, get_model

    parent_model = get_default_model()
    if not model or not parent_model or get_model(model).full != parent_model.full:
        return None
    return ForkToolSchema(get_tool_format(), [t.name for t in get_native_tools()])


def _match_fork_tool_schema(native_tools: list[str]) -> list[ToolSpec]:
    """Return the child's tools arranged to send exactly ``native_tools``.

    Tools the parent does not send (the signal tools) become text-only: their
    hooks and fenced blocks keep working. Tools the parent loaded mid-session
    are loaded here too, unless the session allowlist excludes them.
    """
    allowlist = get_session_allowlist()
    loaded = {tool.name for tool in get_tools()}
    for tool in get_available_tools():
        if tool.name not in native_tools or tool.name in loaded:
            continue
        if allowlist is not None and not tool_matches_allowlist(
            tool.name, allowlist, tool.hints
        ):
            continue
        try:
            load_tool(tool.name)
        except ValueError as e:
            logger.debug("Fork cannot load parent tool '%s': %s", tool.name, e)

    by_name = {tool.name: tool for tool in get_tools()}
    if missing := [name for name in native_tools if name not in by_name]:
        logger.info(
            "Fork lacks parent tools %s; its first request will miss the prompt cache",
            ", ".join(missing),
        )
    matched = [by_name.pop(name) for name in native_tools if name in by_name]
    return matched + [replace(tool, text_only=True) for tool in by_name.values()]


def _subprocess_tools_arg(
    profile_tools: list[str] | None,
    parent_tool_allowlist: list[str] | None,
) -> str:
    """Build the child's ``--tools`` value for subprocess mode.

    The parent's operator allowlist stays authoritative: a profile can restrict
    the child further but never grant a tool the parent session excluded
    (#3974, #5192). With no parent restriction the profile (or the default
    toolset) applies as before.
    """
    if parent_tool_allowlist is None:
        if profile_tools is None:
            return ",".join(f"+{name}" for name in _SUBAGENT_SIGNAL_TOOLS)
        tools = list(profile_tools)
    elif profile_tools is None and not allowlist_contains_glob(parent_tool_allowlist):
        tools = list(parent_tool_allowlist)
    else:
        # Expand patterns to concrete names: the CLI's --tools only accepts
        # names and tool-file paths, not globs or hint: patterns.
        tools = (
            []
            if profile_tools is not None
            else [item for item in parent_tool_allowlist if is_tool_file_path(item)]
        )
        if profile_tools is not None:
            from ..base import load_from_file

            for item in parent_tool_allowlist:
                if not is_tool_file_path(item):
                    continue
                exported = load_from_file(Path(item))
                permitted = [
                    tool
                    for tool in exported
                    if tool_matches_allowlist(tool.name, profile_tools, tool.hints)
                ]
                if permitted and len(permitted) != len(exported):
                    raise ValueError(
                        f"Profile permits only part of tool file {item}; "
                        "use thread mode for per-tool file filtering."
                    )
                if permitted:
                    tools.append(item)
        for tool in get_available_tools():
            if not tool_matches_allowlist(tool.name, parent_tool_allowlist, tool.hints):
                continue
            if profile_tools is not None and not tool_matches_allowlist(
                tool.name, profile_tools, tool.hints
            ):
                continue
            # Availability is decided by the child, which may have
            # dependencies or credentials the parent's workspace lacks (#5379).
            if tool.name not in tools:
                tools.append(tool.name)
    for tool_name in _SUBAGENT_SIGNAL_TOOLS:
        if tool_name not in tools:
            tools.append(tool_name)
    return ",".join(tools)


def _resolve_profile_tools(
    tool_allowlist: list[str], profile_name: str | None, read_only: bool = False
) -> list[ToolSpec]:
    """Resolve the final toolset for a profile-restricted subagent.

    A profile allowlist restricts the toolset, but it may also name tools that
    are disabled by default (e.g. ``read``). Load those tools before filtering:
    without this, a disabled-by-default tool named by the profile is absent
    from ``get_tools()``, so it is reported as "unknown" and dropped from the
    allowed set — silently stripping file reads from the built-in
    explorer/verifier/researcher profiles.

    Matching mirrors ``get_toolchain`` so name globs and ``hint:`` patterns
    work too (e.g. ``hint:read-only`` or ``*.read``). The operator's session
    allowlist stays authoritative: a profile can restrict further, never grant
    a capability the operator excluded (pinned by
    ``test_thread_child_profile_cannot_escape_parent_allowlist``).
    """
    session_allowlist = get_session_allowlist()
    # Tools already loaded were vetted against the session allowlist by
    # init_tools() — including tools exported by operator-allowed .py tool
    # files, whose names never appear verbatim in the allowlist (it stores
    # the file path). Only newly loaded tools need the session check.
    session_vetted_names = {tool.name for tool in get_tools()}
    loaded_names = set(session_vetted_names)
    for tool in get_available_tools():
        if not tool.disabled_by_default or tool.name in loaded_names:
            continue
        if not tool_matches_allowlist(tool.name, tool_allowlist, tool.hints):
            continue
        if session_allowlist is not None and not tool_matches_allowlist(
            tool.name, session_allowlist, tool.hints
        ):
            # Profile would re-grant a tool the operator's allowlist excluded.
            continue
        try:
            load_tool(tool.name)
        except ValueError:
            # Already loaded or otherwise unavailable — the filter below decides.
            pass

    loaded_tools = get_tools()
    loaded_names = {tool.name for tool in loaded_tools}
    # Warn about unknown tool names in profile (typos, missing extras).
    # Skip hint: patterns — they're always valid (match by capability tag, not name).
    unknown = {
        pattern
        for pattern in tool_allowlist
        if not is_hint_pattern(pattern)
        and not matching_allowlist_tools(pattern, loaded_tools)
    }
    # A real tool the session allowlist excluded is not "unknown"; say so, since
    # the typo/missing-extra hint sends debugging the wrong way.
    # Only when a session allowlist actually denied the tool: a tool missing for
    # another reason (missing extra, failed availability check) stays "unknown".
    excluded = {
        pattern
        for pattern in unknown
        if session_allowlist is not None
        and any(
            tool_matches_allowlist(t.name, [pattern], t.hints)
            and not tool_matches_allowlist(t.name, session_allowlist, t.hints)
            for t in get_available_tools()
        )
    }
    unknown -= excluded
    if excluded:
        logger.warning(
            "Profile '%s' tools excluded by the session tool allowlist: %s "
            "(add them to the session's tools to give the subagent access)",
            profile_name or "?",
            ", ".join(sorted(excluded)),
        )
    if unknown:
        logger.warning(
            "Profile '%s' references unknown tools: %s (available: %s)",
            profile_name or "?",
            ", ".join(sorted(unknown)),
            ", ".join(sorted(loaded_names)),
        )
    available_tools = [
        tool
        for tool in loaded_tools
        if tool_matches_allowlist(tool.name, tool_allowlist, tool.hints)
        and (
            session_allowlist is None
            or tool.name in session_vetted_names
            or tool_matches_allowlist(tool.name, session_allowlist, tool.hints)
        )
    ]
    # Always include completion/clarification signal tools so restricted
    # subagents can still end cleanly or ask the parent for more context.
    for tool in loaded_tools:
        if tool.name in _SUBAGENT_SIGNAL_TOOLS and tool not in available_tools:
            available_tools.append(tool)
    if read_only:
        # Must run before with_direct_function_calls, which captures the
        # function list: a read-only profile must not message (and steer) peers.
        available_tools = restrict_tools_for_read_only(available_tools)
    # Read-only profiles (researcher, explorer) list function-only tools such as
    # browser and chats without ipython: give those a direct call path (#4964).
    return with_direct_function_calls(available_tools)


def _load_agent_memory(profile_name: str | None) -> tuple[str | None, Path | None]:
    """Load persistent memory for an agent profile.

    Memory is currently scoped per-profile (global to all projects using that profile).

    # TODO: Evaluate project-specific memory scoping
    # Current: profile-global (all projects share one MEMORY.md per profile)
    # Alternative: per-project scoping (e.g. hash of workspace path, like Claude Code)
    # Concern: path-hashing is brittle in worktrees / when workspace moves.
    # Keeping profile-global for now; revisit if users need project isolation.

    Args:
        profile_name: Name of the agent profile

    Returns:
        Tuple of (memory_content, memory_dir) or (None, None) if no profile
    """
    if not profile_name:
        return None, None

    from ...dirs import get_profile_memory_dir

    memory_dir = get_profile_memory_dir(profile_name)
    memory_file = memory_dir / "MEMORY.md"

    if memory_file.exists():
        try:
            content = memory_file.read_text(encoding="utf-8").strip()
            if content:
                return content, memory_dir
        except Exception as e:
            logger.warning(f"Failed to read profile memory for '{profile_name}': {e}")

    return None, memory_dir


def _build_memory_system_message(
    memory_content: str | None, memory_dir: Path
) -> Message:
    """Build a system message with memory context for a subagent.

    Args:
        memory_content: Existing memory content (or None if empty)
        memory_dir: Path to the memory directory
    """
    parts = [
        f"# Agent Memory\n\nYour persistent memory directory is at `{memory_dir}/`."
    ]

    if memory_content:
        parts.append(f"## Current Memory\n\nContents of MEMORY.md:\n\n{memory_content}")
    else:
        parts.append("Your memory is currently empty.")

    parts.append(
        "## Saving Memories\n\n"
        "You can save learnings that persist across sessions by writing to "
        f"`{memory_dir}/MEMORY.md`. Use this to remember:\n"
        "- Patterns and conventions discovered in this project\n"
        "- Key file paths and architecture decisions\n"
        "- Solutions to recurring problems\n\n"
        "Keep MEMORY.md concise (under 200 lines). "
        "Create separate files in the memory directory for detailed notes."
    )

    return Message("system", "\n\n".join(parts))


def _build_parent_context_message(parent_messages: list[Message]) -> Message:
    """Format parent conversation messages into a system context message for the subagent."""
    lines = ["# Parent Conversation Context\n"]
    for msg in parent_messages:
        role_label = msg.role.capitalize()
        lines.append(f"**{role_label}:**\n\n{msg.content}\n")
    lines.append(
        "\n_This context is provided so you can understand what the parent agent has been doing. "
        "Focus on your own task — don't re-execute work the parent has already completed._"
    )
    return Message("system", "\n".join(lines))


# Thread-mode subagents run chat(), which does a process-wide
# os.chdir(workspace). Several can run at once, so the parent's cwd is
# captured when the first one starts and restored only after the last one
# finishes; restoring earlier would pull a still-running sibling out of its
# workspace, and capturing per subagent could "restore" a sibling's workspace.
_cwd_lock = threading.Lock()
_parent_cwd: str | None = None
# Workspaces of running thread subagents (a workspace may be shared).
_active_workspaces: Counter[Path] = Counter()
# Workspaces of finished subagents that left the process cwd in them while a
# sibling was still running; the last one to finish undoes that too.
_left_behind_workspaces: set[Path] = set()


def _enter_subagent_cwd(workspace: Path) -> None:
    """Register a starting thread-mode subagent before its chat() chdirs."""
    global _parent_cwd
    with _cwd_lock:
        if not _active_workspaces:
            try:
                _parent_cwd = os.getcwd()
            except FileNotFoundError:
                _parent_cwd = None
            _left_behind_workspaces.clear()
        _active_workspaces[workspace.resolve()] += 1


def _current_cwd() -> Path | None:
    try:
        return Path.cwd().resolve()
    except FileNotFoundError:  # e.g. the worktree was already removed
        return None


def _exit_subagent_cwd(workspace: Path) -> None:
    """Undo subagents' process-wide chdir once the last one has finished.

    Only restores when the cwd is still a subagent's workspace, so a cwd
    change made by the parent in the meantime is not clobbered.
    """
    global _parent_cwd
    ws = workspace.resolve()
    with _cwd_lock:
        _active_workspaces[ws] -= 1
        if _active_workspaces[ws] <= 0:
            del _active_workspaces[ws]
        current = _current_cwd()
        if _active_workspaces:
            # A sibling is still running; don't move the cwd under it. Remember
            # if this subagent left the cwd in its workspace, so the last one
            # to finish restores it. Otherwise forget this workspace: a later
            # move into it is the parent's own.
            if current == ws:
                _left_behind_workspaces.add(ws)
            return
        parent_cwd, _parent_cwd = _parent_cwd, None
        left_behind = set(_left_behind_workspaces)
        _left_behind_workspaces.clear()
        if parent_cwd is None:
            return
        if current is not None and (
            current not in left_behind | {ws} or current == Path(parent_cwd).resolve()
        ):
            return
        try:
            os.chdir(parent_cwd)
        except OSError as e:
            logger.warning(
                "Could not restore cwd to %s after subagent: %s", parent_cwd, e
            )


def _record_checkout_trust(messages: list[Message], workspace: Path) -> list[Message]:
    """Make the startup snapshot of checkout trust cover ``workspace``.

    ``get_prompt`` records it for the full context. The minimal (context_window=0)
    and selective modes skip ``get_prompt``, and a fork carries the parent's
    snapshot, keyed by the parent's workspace. Without an entry for the child's
    workspace, mid-session instruction hooks treat its checkout as untrusted.
    """
    from ...prompts.workspace import _capture_checkout_trust, _recorded_checkout_trust

    recorded = _recorded_checkout_trust(messages) or {}
    if str(workspace.absolute()) in recorded:
        return messages
    trust = {**_capture_checkout_trust(workspace), **recorded}
    if trust == recorded:
        return messages
    # The snapshot is read from the leading system messages: update the one
    # that holds it, else the first.
    prefix = next(
        (i for i, m in enumerate(messages) if m.role != "system"), len(messages)
    )
    if prefix == 0:
        return messages
    index = next(
        (i for i in range(prefix) if "checkout_trust" in (messages[i].metadata or {})),
        0,
    )
    msg = messages[index]
    messages = list(messages)
    messages[index] = msg.replace(
        metadata={**(msg.metadata or {}), "checkout_trust": trust}
    )
    return messages


def _in_subagent_thread(fn):
    """Mark the thread running a thread-mode subagent (see confirm.subagent_thread).

    While marked, the subagent's own chat(interactive=False, no_confirm=True)
    does not overwrite the recorded confirmation mode of its parent session.
    """

    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        from ...hooks.confirm import subagent_thread  # fmt: skip

        with subagent_thread():
            return fn(*args, **kwargs)

    return wrapper


@_in_subagent_thread
def _create_subagent_thread(
    prompt: str,
    logdir: Path,
    model: str | None,
    context_mode: Literal["full", "selective", "fork"],
    context_include: list[str] | None,
    workspace: Path,
    target: str = "parent",
    output_schema: "type | dict | None" = None,
    profile_name: str | None = None,
    agent_id: str | None = None,
    redact_secrets: bool = True,
    context_window: int | None = None,
    parent_messages: list[Message] | None = None,
    fork_messages: list[Message] | None = None,
    reasoning_effort: str | None = None,
    prompt_queue_closed: threading.Event | None = None,
    max_time: float | None = None,
    started_at: float | None = None,
    *,
    resume: bool = False,
    parent_tool_allowlist: list[str] | None = None,
    parent_allow_hosts: list[str] | None,
    fork_tool_schema: ForkToolSchema | None = None,
    require_confirmation: bool | None = None,
    server_read_checks: bool | None = None,
) -> None:
    """Shared function for running subagent threads.

    Args:
        prompt: Task prompt for the subagent
        logdir: Directory for conversation logs
        model: Model to use for the subagent
        context_mode: Controls what context is shared
        context_include: For selective mode, list of context components
        workspace: Workspace directory
        target: Who will review the results ("parent" or "planner")
        profile_name: Optional agent profile to apply (system prompt + hard tool enforcement)
        agent_id: Identifier stored in thread-local so the progress tool can self-identify
        fork_messages: Full copy of the parent's conversation log, used when
            context_mode="fork". Falls back to normal "full" context building
            when None (e.g. planner mode, or no active LogManager at spawn time).
        reasoning_effort: Per-call reasoning effort override, scoped to this
            subagent's own thread via a thread-local config context. Never
            touches the parent's or any sibling's effort level.
        context_window: Limit workspace context messages. None = no limit; 0 = minimal
            context (just agent identity + tools, no workspace files); N > 0 = at most
            N workspace context messages included.
        parent_messages: Recent messages from the parent's conversation to inject as context.
            Formatted as a system message so the subagent understands what the parent has
            been doing without confusing the subagent's own conversation flow.
        prompt_queue_closed: Optional event to set immediately when chat() returns.
            Passed by run_subagent() so the event fires before the caller acquires
            _subagents_lock to find sa — closing the lock+lookup window.
        resume: Continue the conversation already stored in ``logdir``. When true,
            skip rebuilding startup context because the existing log owns it.
        parent_tool_allowlist: The parent session's operator tool allowlist,
            captured in the parent's context (``get_session_allowlist()``)
            before the thread starts. The child thread starts with an empty
            context, so without this it would load the full default toolset
            and a profile could re-grant tools the operator excluded.
        parent_allow_hosts: The parent session's ``--allow-hosts`` list,
            captured in the parent's context (``_capture_parent_allow_hosts()``)
            before the thread starts. Required keyword-only; None means
            unrestricted. Omitting it raises TypeError so a missed argument
            cannot fail open.
        fork_tool_schema: The parent's tool format and native tools, for a fork
            that should reuse the parent's prompt cache. Ignored when a profile
            restricts the tools: enforcing the restriction comes first.
    """
    # Store agent_id in thread-local so the progress tool can identify this subagent
    if agent_id is not None:
        _thread_local.agent_id = agent_id

    # Start this subagent thread with a known-empty tool list.
    #
    # NOTE: in standard GIL-enabled Python builds (3.10–3.13 default) a plain
    # threading.Thread does NOT copy the parent's context — a new thread begins
    # with a fresh, empty contextvars context, so _loaded_tools_var here already
    # reads its default (None), independent of the parent's list.
    # Exception: Python 3.13 free-threaded builds (python3.13t, PEP 703) DO
    # copy the parent's context at thread-creation time, so in that build the
    # child would initially share the parent's _loaded_tools_var list object.
    # clear_tools() below handles both cases: it rebinds _loaded_tools_var to a
    # fresh list in the current context, so the parent's list is never mutated
    # regardless of whether the context was copied or not.
    # (Other copy paths: contextvars.copy_context() / asyncio tasks / thread
    # pools that explicitly run under a copied context.)
    # So on the common GIL-enabled path this clear_tools() is a defensive no-op;
    # on free-threaded 3.13t it is the load-bearing isolation step.
    #
    # It is kept as belt-and-suspenders in case this function is ever invoked
    # under a *copied* parent context (e.g. a future spawn path, or the server's
    # copy_context() step threads): clear_tools() rebinds _loaded_tools_var to a
    # fresh list in the current context, so the parent's list is never mutated.
    #
    # This does NOT explain the historical #554 "transient non-runnable" symptom:
    # the loaded-tools list is only ever appended to in place or replaced via
    # .set() (a context-local rebind) — never cleared/removed in place — so an
    # already-loaded parent tool cannot be made non-runnable by any concurrent
    # context. The crash is handled mechanism-agnostically in execute_msg (#3072).
    clear_tools()

    # noreorder
    from gptme.chat import chat  # fmt: skip
    from gptme.executor import prepare_execution_environment  # fmt: skip
    from gptme.llm.models import set_default_model  # fmt: skip

    from ...profiles import get_profile  # fmt: skip
    from ...prompts import get_prompt  # fmt: skip
    from .hooks import (
        _FORK_TASK_INSTRUCTION,  # fmt: skip
        _get_complete_instruction,  # fmt: skip
        _subagent_control_hook,  # fmt: skip
    )

    # Resolve profile if specified
    profile = get_profile(profile_name) if profile_name else None
    if profile_name and not profile:
        logger.warning(f"Unknown profile '{profile_name}', ignoring")

    # Initialize model and tools for this thread
    if model:
        set_default_model(model)
    tool_format = _child_tool_format(model)

    # Apply profile tool restrictions if specified
    tool_allowlist = None
    if profile and profile.tools is not None:
        tool_allowlist = profile.tools
        fork_tool_schema = None
    if fork_tool_schema is not None:
        tool_format = fork_tool_schema.tool_format

    prepare_execution_environment(
        workspace=workspace,
        tools=list(parent_tool_allowlist)
        if parent_tool_allowlist is not None
        else None,
    )
    # Child threads start with a fresh ContextVar context (default None =
    # unrestricted). Re-apply the parent's host allowlist so web tools cannot
    # widen --allow-hosts. Callers must pass the list captured in the parent.
    _apply_parent_allow_hosts(parent_allow_hosts)
    _ensure_subagent_signal_tools_loaded()
    # Child threads have their own ContextVar context, so this does not leak
    # into the parent; it guards calls the toolset filter below cannot see.
    set_read_only_session(bool(profile and profile.behavior.read_only))

    # Register the control hook in this child thread's ContextVar context.
    # Hook registrations use a ContextVar — child threads start with an empty
    # registry and do not inherit the parent's registrations, so registering
    # at module level is not sufficient: the child never sees those hooks.
    from ...hooks import HookType, register_hook  # fmt: skip

    register_hook("subagent-control", HookType.STEP_PRE, _subagent_control_hook, 0)

    # The parent session asks the user before running tools: this child cannot
    # prompt, so calls no higher-priority hook approves are skipped instead of
    # auto-confirmed (#6729). prepare_execution_environment() above registered
    # this thread's default hooks (guardrails, shell allowlist).
    from ...hooks.confirm import (  # fmt: skip
        inherit_confirmation_mode,
        register_subagent_fail_closed_confirm,
        session_requires_confirmation,
        session_uses_server_read_checks,
    )

    # Prefer the mode captured by the spawning session at spawn time; a child
    # thread does not inherit the parent's ContextVars (#6729).
    if require_confirmation is None:
        require_confirmation = session_requires_confirmation()
    if server_read_checks is None:
        server_read_checks = session_uses_server_read_checks()
    inherit_confirmation_mode(require_confirmation, server=server_read_checks)
    if require_confirmation:
        register_subagent_fail_closed_confirm(server_read_checks=server_read_checks)

    # Get tools, filtered by profile if applicable
    if tool_allowlist is not None:
        # Hard enforcement: replace loaded tools so execute_msg() only sees
        # allowed tools (plus the signal tools needed to end/ask cleanly).
        available_tools = _resolve_profile_tools(
            tool_allowlist,
            profile.name if profile else None,
            read_only=bool(profile and profile.behavior.read_only),
        )
        set_tools(available_tools)
    elif fork_tool_schema is not None and tool_format == "tool":
        available_tools = _match_fork_tool_schema(fork_tool_schema.native_tools)
        set_tools(available_tools)
    else:
        available_tools = get_tools()

    prompt_msgs = [Message("user", prompt)]

    # Build initial messages based on context_mode and context_window. Existing
    # conversations already contain their startup context.
    if resume:
        initial_msgs = []
    elif context_window == 0 and context_mode != "fork":
        # Minimal context: just agent identity and tools, no workspace files.
        # This is the context isolation mode requested by the --isolate flag.
        # Note: if context_mode="selective" is also set, context_window=0 takes
        # precedence and the context_include list is ignored — agent+tools only.
        # Note: context_mode="fork" is excluded from this branch — fork requires
        # the parent history, so context_window=0 is ignored and the fork branch
        # below handles it (with a warning).
        from ...prompts import prompt_gptme, prompt_tools
        from ...prompts.workspace import mark_no_workspace

        if (
            context_mode == "selective"
            and context_include
            and set(context_include)
            - {
                "agent",
                "tools",
            }
        ):
            logger.warning(
                "context_window=0 overrides context_include=%r; "
                "only agent identity and tools will be included",
                context_include,
            )
        include_examples = not env_flag("GPTME_NO_EXAMPLES")
        initial_msgs = list(
            prompt_gptme(False, None, agent_name=None, tools=available_tools)
        ) + list(
            prompt_tools(
                tools=available_tools,
                tool_format=tool_format,
                examples=include_examples,
            )
        )
        # Also keeps session-start hooks from adding workspace content.
        initial_msgs = mark_no_workspace(initial_msgs)
    elif context_mode == "fork":
        # Independent copy of the parent's full log (identity, tools, every
        # turn so far). The copy is a plain list of the same Message objects —
        # mutating it (e.g. appending the child's own turns below) never
        # touches the parent's log, since LogManager holds its own list.
        if context_window == 0:
            logger.warning(
                "context_mode='fork' and context_window=0 are incompatible; "
                "fork requires parent history — ignoring context_window=0"
            )
        if fork_messages is not None:
            initial_msgs = list(fork_messages)
        else:
            # No parent history available (planner mode doesn't forward it;
            # or no active LogManager at spawn time) — fall back to a normal
            # fresh "full" context rather than spawning with zero identity.
            logger.warning(
                "context_mode='fork' but no parent messages were provided; "
                "falling back to a fresh 'full' context"
            )
            include_examples = not env_flag("GPTME_NO_EXAMPLES")
            initial_msgs = get_prompt(
                available_tools,
                interactive=False,
                workspace=workspace,
                include_examples=include_examples,
            )
    elif context_mode == "selective":
        # Selective context — build from specified components.
        # context_window > 0 is not applied in selective mode; the caller
        # controls the context set explicitly via context_include instead.
        from ...prompts import prompt_gptme, prompt_tools

        include_examples = not env_flag("GPTME_NO_EXAMPLES")
        initial_msgs = []

        # Type narrowing: context_include validated as not None by caller
        assert context_include is not None

        # Add components based on context_include
        if "agent" in context_include:
            initial_msgs.extend(
                list(prompt_gptme(False, None, agent_name=None, tools=available_tools))
            )
        if "tools" in context_include:
            initial_msgs.extend(
                list(
                    prompt_tools(
                        tools=available_tools,
                        tool_format=tool_format,
                        examples=include_examples,
                    )
                )
            )
    else:  # "full" mode (default)
        # Full context (using profile-filtered tools)
        include_examples = not env_flag("GPTME_NO_EXAMPLES")
        initial_msgs = get_prompt(
            available_tools,
            tool_format=tool_format,
            interactive=False,
            workspace=workspace,
            include_examples=include_examples,
        )
        # Truncate workspace context if a positive window is specified.
        # Base messages (agent identity + tools) do NOT count against the
        # window — only the workspace context messages after them do.
        #
        # get_prompt() merges core sections into a single combined message
        # (via _join_messages()). In the typical subagent case (no active
        # chat history, no context_cmd) n_base=1. Dynamic sections such as
        # SYSTEM_PROMPT_CACHE_BOUNDARY, chat_history, or context_cmd output
        # may add more — the measurement below handles all cases correctly.
        if context_window is not None and context_window > 0:
            n_base = len(
                get_prompt(
                    available_tools,
                    tool_format=tool_format,
                    interactive=False,
                    workspace=None,
                )
            )
            initial_msgs = initial_msgs[: n_base + context_window]

    # Apply secret redaction to workspace context messages if requested.
    # This redacts values from lines where the variable name matches common
    # secret patterns (API_KEY, TOKEN, PASSWORD, etc.) in system messages.
    # Only redacts the context messages, not the task prompt itself.
    if redact_secrets:
        from .context import redact_secrets_from_messages

        initial_msgs = redact_secrets_from_messages(initial_msgs)

    if not resume:
        # Append profile system prompt if specified
        if profile and profile.system_prompt:
            profile_msg = Message(
                "system",
                f"# Agent Profile: {profile.name}\n\n{profile.system_prompt}",
            )
            initial_msgs.append(profile_msg)

        # Load and inject persistent memory for this profile
        memory_content, memory_dir = _load_agent_memory(profile_name)
        if memory_dir is not None:
            memory_msg = _build_memory_system_message(memory_content, memory_dir)
            initial_msgs.append(memory_msg)

        # Inject parent conversation context if provided
        # Redact secrets from parent messages to prevent leaking API keys/tokens
        # that may appear in parent conversation output (e.g., shell output, env reads).
        if parent_messages:
            if redact_secrets:
                from .context import redact_secrets_from_messages

                parent_messages = redact_secrets_from_messages(parent_messages)
            initial_msgs.append(_build_parent_context_message(parent_messages))

        # Add completion instruction as a system message.
        # When output_schema is set, the instruction is extended with the expected
        # JSON schema so the subagent knows the format to use in its complete block.
        # output_schema is intentionally NOT passed to chat() here — the LLM-level
        # response_format (structured JSON output) conflicts with markdown tool_format
        # because the model can't write markdown code blocks while also being forced to
        # output raw JSON. Schema contract is enforced at the complete-block layer in
        # Subagent._read_log() instead.
        instruction = _get_complete_instruction(
            target,
            output_schema=output_schema,
            tool_format=tool_format,
            text_signals=fork_tool_schema is not None and tool_format == "tool",
        )
        if context_mode == "fork" and fork_messages is not None:
            instruction = f"{_FORK_TASK_INSTRUCTION}\n\n{instruction}"
        initial_msgs.append(Message("system", instruction))
        initial_msgs = _record_checkout_trust(initial_msgs, workspace)

    # Note: workspace parameter is always passed to chat() (required parameter)
    # Workspace context in messages is controlled by initial_msgs
    #
    # Suppress terminal output for thread-mode subagents via output_format="quiet":
    # each thread has its own ContextVar copy (Python's threading semantics), so
    # this only affects this thread and never bleeds into the parent's output
    # stream. Passing it through chat()'s own save/restore machinery (rather than
    # calling set_output_format() before the call) is required — chat() itself
    # calls set_output_format(output_format) at its start, which would otherwise
    # immediately override quiet mode back to the default "text".
    # chat() calls os.chdir(workspace), which is process-wide. Register so the
    # parent's cwd is restored when the subagent ran elsewhere (e.g.
    # isolation="worktree" or an explicit workdir).
    _enter_subagent_cwd(workspace)

    # Scope the reasoning-effort override to this subagent's own thread.
    # We do NOT mutate the Config that get_config() returns: we replace it with
    # a *copy* carrying the override and rebind _config_var via set_config().
    # That makes the isolation explicit and independent of any prior side
    # effect — even on Python 3.13 free-threaded builds (PEP 703), where the
    # thread *copies* the parent's context at creation time (see the
    # clear_tools() note above) and get_config() would otherwise return the
    # parent's Config object.  The parent's Config is never mutated.
    if reasoning_effort:
        from ...config.core import get_config, set_config  # fmt: skip

        current = get_config()
        set_config(
            replace(
                current,
                env_overrides={
                    **current.env_overrides,
                    "THINKING_EFFORT": reasoning_effort,
                },
            )
        )

    # Store an absolute deadline so every in-process provider request and retry can
    # recompute its shrinking budget. Clear it below to avoid thread-local leaks.
    if max_time is not None and started_at is not None:
        from ...llm.subagent_deadline import set_subagent_request_deadline  # fmt: skip

        set_subagent_request_deadline(started_at + max_time)

    # Bind the child tools to the child conversation, even when this entry
    # point runs under a copied parent context (e.g. free-threaded Python).
    # Keep the model/tools/hooks prepared above, but never borrow its shell or
    # pending shell-promotion state. The copy also restores the caller on error.
    from ...hooks import current_conversation_id, current_session_id
    from .. import shell
    from ..shell_background import reset_background_jobs

    chat_context = copy_context()
    chat_context.run(current_conversation_id.set, logdir.name)
    chat_context.run(current_session_id.set, None)
    chat_context.run(shell.set_workspace_cwd, str(workspace))
    chat_context.run(shell._shell_var.set, None)
    chat_context.run(shell._promoted_next_cwd.set, None)
    chat_context.run(shell._promoted_next_state.set, None)

    try:
        with stoppable_worker():
            chat_context.run(
                chat,
                prompt_msgs,
                initial_msgs,
                logdir=logdir,
                workspace=workspace,
                model=model,
                stream=False,
                no_confirm=True,
                interactive=False,
                show_hidden=False,
                tool_format=tool_format,
                output_format="quiet",
                # A schema needs the structured ``complete`` block.
                stop_on_answer=output_schema is None,
            )
    finally:
        # Clear the deadline so it does not leak to a later call on this thread.
        if max_time is not None and started_at is not None:
            set_subagent_request_deadline(None)
        # Signal immediately when chat() returns — before any caller cleanup.
        # This closes the window between "chat() last drain" and the caller
        # acquiring _subagents_lock to find `sa`. Any concurrent subagent_steer()
        # that slips between this set and chat()'s actual last drain is a
        # sub-microsecond race that requires modifying chat() itself to close.
        if prompt_queue_closed is not None:
            prompt_queue_closed.set()
        _exit_subagent_cwd(workspace)
        # SESSION_END handles normal completion; failures need the same cleanup.
        shell.close_conversation_shell(logdir.name)
        reset_background_jobs(logdir.name, all_conversations=False)
        # Thread children do not pass through server session eviction, so reclaim
        # their Python kernel and bridge explicitly, never the caller's backend.
        from ..python_kernel import detach_backend

        backend = detach_backend(logdir.name)
        if backend is not None:
            try:
                backend.shutdown()
            except Exception:
                logger.warning(
                    "Failed to shut down Python kernel for %s",
                    logdir.name,
                    exc_info=True,
                )
        # Drain any steer messages that arrived after the last STEP_PRE fired but
        # before chat() returned. These were not deliverable mid-turn; warn so
        # the orchestrator knows the guidance was not seen.
        try:
            stranded = drain_steer_prompts(logdir)
            if stranded:
                logger.warning(
                    "Subagent exited with %d stranded steer message(s) never "
                    "delivered (arrived after final STEP_PRE checkpoint): %s",
                    len(stranded),
                    [m.content[:60] for m in stranded],
                )
        except Exception:
            pass


def _import_fcntl() -> Any:
    """Return the fcntl module, or None where it is unavailable (Windows)."""
    import importlib

    try:
        return importlib.import_module("fcntl")
    except ImportError:
        return None


@contextlib.contextmanager
def _writer_gate(logdir: Path) -> Iterator[None]:
    """Serialize lease acquisition with liveness probes for one conversation."""
    fcntl = _import_fcntl()
    if fcntl is None:
        yield
        return
    with (logdir / WRITER_GATE_FILENAME).open("a+b") as gate:
        fcntl.flock(gate, fcntl.LOCK_EX)
        yield


def acquire_writer_lease(logdir: Path) -> BinaryIO | None:
    """Take the exclusive writer lease for a subprocess conversation.

    Returns an open file holding the flock, or None where flock is unavailable.
    Raises ``BlockingIOError`` immediately when a writer already holds it.
    Callers hand the file to the child (``pass_fds``) and close their own copy;
    the kernel then releases the lease when the child exits.
    """
    fcntl = _import_fcntl()
    if fcntl is None:
        return None
    with _writer_gate(logdir):
        lease = (logdir / WRITER_LOCK_FILENAME).open("a+b")
        try:
            fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BaseException:
            lease.close()
            raise
    return lease


def writer_lease_held(logdir: Path) -> bool:
    """Whether a live writer (e.g. a child that survived a parent restart) holds the lease."""
    lock_path = logdir / WRITER_LOCK_FILENAME
    fcntl = _import_fcntl()
    if fcntl is None or not lock_path.exists():
        return False
    try:
        with _writer_gate(logdir), lock_path.open("r+b") as f:
            try:
                fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                return True
            fcntl.flock(f, fcntl.LOCK_UN)
            return False
    except OSError:
        return False


def _run_subagent_subprocess(
    prompt: str,
    logdir: Path,
    model: str | None,
    workspace: Path,
    context_mode: Literal["full", "selective", "fork"] | None = None,
    context_include: list[str] | None = None,
    output_schema: str | None = None,
    output_schema_dict: dict | None = None,
    profile: str | None = None,
    reasoning_effort: str | None = None,
    context_window: int | None = None,
    *,
    resume: bool = False,
    stop_on_answer: bool = True,
    writer_lease: BinaryIO | None = None,
    parent_tool_allowlist: list[str] | None = None,
    parent_allow_hosts: list[str] | None,
    tools_arg: str | None = None,
    require_confirmation: bool | None = None,
    server_read_checks: bool | None = None,
) -> subprocess.Popen:
    """Run a subagent in a subprocess for output isolation.

    This provides better isolation than threads - subprocess stdout/stderr
    doesn't mix with the parent's output.

    Args:
        prompt: Task prompt for the subagent
        logdir: Directory for conversation logs
        model: Model to use (or None for default)
        workspace: Workspace directory
        context_mode: Context mode (full or selective)
        context_include: Context components to include for selective mode.
            "workspace" maps to the CLI's "files" context. Legacy values like
            "files", "cmd", and "all" are still accepted in subprocess mode.
            "agent" and "tools" are ignored here because the CLI already
            includes them.
        output_schema: ``module:ClassName`` reference for structured output (Pydantic models).
            Passed directly to the CLI's ``--output-schema`` flag.
        output_schema_dict: Pre-parsed JSON Schema dict (from plain-dict callers).
            Injected into the prompt via ``_get_complete_instruction`` rather than
            the CLI flag, because the CLI only accepts ``module:ClassName`` format.
        profile: Agent profile name to apply via --agent-profile flag
        reasoning_effort: Per-call reasoning effort override, forwarded to the
            child process as the ``GPTME_THINKING_EFFORT`` environment variable.
            Scoped to this subprocess's own environment copy — never touches
            the parent process's or any sibling's environment.
        context_window: Workspace context budget. ``0`` maps to the CLI's
            ``--no-workspace`` (agent identity and tools only — no prompt files
            or context_cmd output). ``N > 0`` is not supported in subprocess
            mode and is ignored with a warning. ``None`` keeps the CLI default.
        resume: Continue the conversation already stored in ``logdir``.
        stop_on_answer: End the child at a plain-text answer. Turn it off for a
            run with an output schema, which needs a ``complete`` call.
        writer_lease: Pre-acquired writer lease (see ``acquire_writer_lease``).
            Ownership transfers here: it is handed to the child and closed in
            this process. When None, the lease is acquired here.
        parent_allow_hosts: The parent session's ``--allow-hosts`` list,
            captured in the parent's context before this worker thread starts.
            Required keyword-only. Forwarded as ``--allow-hosts=<list>``.
            None means unrestricted (flag omitted). Omitting it raises
            TypeError so a missed argument cannot fail open.

    Returns:
        The subprocess.Popen object for monitoring
    """
    from ...hooks.confirm import (  # fmt: skip
        SUBAGENT_REQUIRE_CONFIRMATION_ENV,
        session_requires_confirmation,
    )
    from .hooks import _get_complete_instruction

    # Children always run non-interactively (-n): their stdin is the prompt
    # pipe, so they could never prompt. --no-confirm is only passed when the
    # parent session does not require confirmation; otherwise the child is told
    # through the environment to fail closed on calls that need confirmation,
    # instead of auto-confirming them (#6729).
    # Prefer the mode captured by the spawning session at spawn time; this may
    # run in a launcher thread after waiting for a concurrency slot (#6729).
    if require_confirmation is None:
        require_confirmation = session_requires_confirmation()
    if server_read_checks is None:
        from ...hooks.confirm import session_uses_server_read_checks  # fmt: skip

        server_read_checks = session_uses_server_read_checks()
    cmd = [
        sys.executable,
        "-P",  # Never import from the directory it starts in.
        "-m",
        "gptme",
        "-n",  # Non-interactive
    ]
    if not require_confirmation:
        cmd.append("--no-confirm")
    cmd.append(f"--name={logdir.name}")  # Just the folder name, not full path
    cmd.extend(_allow_hosts_cli_args(parent_allow_hosts))

    if resume:
        cmd.append("--resume")

    if model:
        cmd.extend(["--model", model])
        # Only override when the child model actually declares a dialect; that
        # prevents parent/workspace settings from winning over the child model,
        # while a custom provider without metadata still resolves TOOL_FORMAT
        # through the CLI instead of being forced to markdown.
        if declared_format := _declared_child_tool_format(model):
            cmd.extend(["--tool-format", declared_format])

    profile_tools: list[str] | None = None
    if profile:
        cmd.extend(["--agent-profile", profile])
        from ...profiles import get_profile

        profile_obj = get_profile(profile)
        if profile_obj and profile_obj.tools is not None:
            profile_tools = list(profile_obj.tools)
    cmd.extend(
        [
            "--tools",
            tools_arg
            if tools_arg is not None
            else _subprocess_tools_arg(profile_tools, parent_tool_allowlist),
        ]
    )

    # Map context_window/context_mode/context_include to CLI flags.
    if context_window == 0:
        # Thread mode's "agent + tools only" budget. The CLI expresses the same
        # thing as --no-workspace, which is mutually exclusive with --context.
        if (
            context_mode == "selective"
            and context_include
            and (set(context_include) - {"agent", "tools"})
        ):
            logger.warning(
                "context_window=0 overrides context_include=%r; only agent "
                "identity and tools will be included",
                context_include,
            )
        cmd.append("--no-workspace")
    else:
        if context_window is not None and context_window > 0:
            logger.warning(
                "context_window=%d is not supported in subprocess mode; "
                "parameter is ignored (use context_window=0 to skip workspace "
                "context, or context_mode='selective' with context_include)",
                context_window,
            )
        if context_mode == "selective" and context_include:
            # Map internal component names to CLI --context values
            # Thread mode handles "agent"/"tools" internally; for subprocess mode,
            # map to CLI-compatible values ("files", "cmd").
            cli_values = []
            for component in context_include:
                if component in ("files", "cmd", "all"):
                    cli_values.append(component)
                elif component == "workspace":
                    cli_values.append("files")
                elif component in ("agent", "tools"):
                    # "agent" and "tools" are always included by the CLI,
                    # no need to pass them explicitly
                    pass
                else:
                    logger.warning(f"Unknown context_include component: {component}")
            if cli_values:
                for val in cli_values:
                    cmd.extend(["--context", val])

    if output_schema:
        cmd.extend(["--output-schema", output_schema])
    if stop_on_answer:
        cmd.append("--stop-on-answer")

    # The initial run snapshots memory and completion instructions into its log.
    # Do not duplicate them on every continuation.
    if not resume:
        memory_content, memory_dir = _load_agent_memory(profile)
        if memory_dir is not None:
            memory_section = f"\n\n[Agent Memory - stored at {memory_dir}/MEMORY.md]\n"
            if memory_content:
                memory_section += f"{memory_content}\n"
            else:
                memory_section += "No memories saved yet.\n"
            memory_section += (
                "You can save learnings to your memory by writing to "
                f"{memory_dir}/MEMORY.md\n"
            )
            prompt = prompt + memory_section

    # Progress file for subprocess-mode progress delivery.
    # The subprocess writes JSON lines here; _monitor_subprocess polls and
    # delivers them to the parent via notify_progress().
    progress_file = logdir / "progress.jsonl"

    # Add completion instruction to the prompt for subprocess mode.
    # (In thread mode, this is added as a system message.)
    # Subprocess mode supports progress via the file channel, so enable it.
    # Pass output_schema_dict (plain-dict callers) so the schema hint is
    # injected here — the CLI --output-schema flag only accepts module:ClassName.
    if not resume:
        complete_section = (
            "\n\n[Completion Instructions]\n"
            f"{_get_complete_instruction('orchestrator', supports_progress=True, output_schema=output_schema_dict, tool_format=_effective_child_tool_format(model))}\n"
        )
        prompt = prompt + complete_section

    # Pass prompt via stdin (piped from a temp file) instead of as a CLI argument.
    # This avoids ARG_MAX limits for large prompts and keeps argv clean.
    # gptme reads stdin when it's not a TTY and uses the content as the prompt.
    # Write UTF-8, not the locale codec: the child decodes stdin bytes as UTF-8
    # (cli.piped_input.read_stdin), and a legacy code page cannot encode most prompts.
    with tempfile.NamedTemporaryFile(
        mode="w",
        suffix=".txt",
        delete=False,
        prefix="gptme-prompt-",
        encoding="utf-8",
    ) as tmpf:
        tmpf.write(prompt)
        tmpfile_path = Path(tmpf.name)

    # Environment for the subprocess: convey agent identity and progress channel.
    env = os.environ.copy()
    env["GPTME_SUBAGENT_AGENT_ID"] = logdir.name.removeprefix("subagent-")
    if require_confirmation:
        env[SUBAGENT_REQUIRE_CONFIRMATION_ENV] = "server" if server_read_checks else "1"
    else:
        # Never inherit a stale marker from this process's own environment.
        env.pop(SUBAGENT_REQUIRE_CONFIRMATION_ENV, None)
    # The child decides which of the parent-sent tool names it can run (#5379).
    # Consumed once by the child and not inherited by anything it launches.
    env["GPTME_SUBAGENT_TOOL_DEFERRAL"] = "1"
    env["GPTME_PROGRESS_FILE"] = str(progress_file)
    env["GPTME_SHELL_PGID_FILE"] = str(logdir / _SHELL_PGIDS_FILENAME)
    if reasoning_effort:
        env["GPTME_THINKING_EFFORT"] = reasoning_effort
    stderr_path = logdir / _SUBPROCESS_STDERR_FILENAME

    # The writer lease is taken on behalf of the child (see acquire_writer_lease).
    # flock belongs to the open file description, so when the parent closes its
    # copy the child becomes the sole holder and the kernel releases the lease
    # when the child exits. A caller that must own the lease before publishing a
    # new attempt (subagent_continue) passes it in; otherwise acquire it here.
    lock_fd = writer_lease
    pass_fds: tuple[int, ...] = ()
    try:
        if lock_fd is None:
            # A racing parent must fail, not queue another writer that could
            # start long after its cancellation or timeout.
            lock_fd = acquire_writer_lease(logdir)
        if lock_fd is not None:
            pass_fds = (lock_fd.fileno(),)

        with (
            open(tmpfile_path, encoding="utf-8") as stdin_file,
            open(stderr_path, "w", encoding="utf-8") as stderr_file,
        ):
            process = subprocess.Popen(
                cmd,
                stdin=stdin_file,
                stdout=subprocess.DEVNULL,
                stderr=stderr_file,
                cwd=workspace,
                env=env,
                text=True,
                pass_fds=pass_fds,
            )
    finally:
        tmpfile_path.unlink(missing_ok=True)
        if lock_fd is not None:
            # Parent releases its copy. Child now holds the sole lock via its
            # inherited file description; the kernel keeps the flock alive.
            lock_fd.close()

    return process


def _summarize_result(result: "ReturnType", max_chars: int = 200) -> str:
    """Create a token-efficient summary of a subagent result.

    Args:
        result: The subagent's ReturnType
        max_chars: Maximum characters in the summary

    Returns:
        A brief summary suitable for notification messages
    """
    if result.result is None:
        return f"Status: {result.status}"

    text = str(result.result)

    # If it's short enough, return as-is
    if len(text) <= max_chars:
        return text

    # Truncate with ellipsis
    return text[: max_chars - 3] + "..."


def _cleanup_isolation(
    subagent: "Subagent", *, save_uncommitted: bool = True
) -> str | None:
    """Clean up worktree or temp directory after subagent completes.

    For ``isolation_mode="worktree"`` subagents, uses smart cleanup:
    - No local changes → remove directory AND branch (full cleanup).
    - Local changes → preserve branch, remove directory only.

    When ``subagent.retain_worktree=True`` the caller has requested the
    workspace to stay alive for explicit continuation and release.  Auto-cleanup
    is skipped; ``subagent_release()`` must be called to GC the worktree later.

    Uncommitted files are committed to the worktree's branch first. Where that
    isn't possible the directory stays. ``save_uncommitted=False`` drops them.

    Returns:
        The preserved branch name, or the path of a directory that had to stay,
        when changes exist and smart cleanup is active; ``None`` otherwise.
    """
    if not subagent.isolated or not subagent.worktree_path:
        return None

    if getattr(subagent, "retain_worktree", False):
        logger.debug(
            f"Subagent {subagent.agent_id!r}: worktree retained at "
            f"{subagent.worktree_path} (retain_worktree=True)"
        )
        return None

    worktree_path = subagent.worktree_path

    # A non-git isolation directory (the ``tempfile.mkdtemp`` fallback used when
    # the workspace is not a repo or ``create_worktree`` failed) has no branch to
    # preserve, so ``cleanup_worktree`` would delete it outright — including
    # whatever the child wrote there. Keep it and report the path instead.
    if subagent.repo_path is None:
        try:
            has_content = any(worktree_path.iterdir())
        except OSError:
            has_content = True
        if has_content:
            logger.warning(
                f"Subagent {subagent.agent_id!r}: preserving non-empty isolated "
                f"workspace at {worktree_path} (no git branch to hold the work)"
            )
            return str(worktree_path)

    from ...util.git_worktree import (
        cleanup_worktree,
        commit_leftovers,
        has_uncommitted_changes,
        unfinished_operation,
    )

    try:
        if (
            save_uncommitted
            and subagent.repo_path is not None
            and worktree_path.exists()
            and (
                has_uncommitted_changes(worktree_path)
                or unfinished_operation(worktree_path) is not None
            )
            and not commit_leftovers(worktree_path)
        ):
            logger.warning(
                f"Subagent {subagent.agent_id!r}: keeping {worktree_path}, as it "
                "has unfinished work that no branch holds"
            )
            return str(worktree_path)

        # Smart cleanup: preserve the branch whenever this IS a git worktree so
        # the orchestrator can merge committed work.  Previously only fired for
        # isolation_mode == "worktree"; an isolated=True subagent without an
        # explicit isolation param has isolation_mode=None but still uses a git
        # worktree, and the old check silently dropped its commits on force GC.
        keep_if_changed = subagent.repo_path is not None
        preserved_branch = cleanup_worktree(
            subagent.worktree_path,
            subagent.repo_path,
            keep_branch_if_changed=keep_if_changed,
        )
        if preserved_branch:
            logger.info(
                f"Subagent {subagent.agent_id!r}: changes preserved on branch "
                f"{preserved_branch!r} — merge with: git merge {preserved_branch}"
            )
        return preserved_branch
    except Exception as e:
        logger.warning(f"Failed to cleanup isolation for {subagent.agent_id}: {e}")
        return None


def _cleanup_isolation_forced(subagent: "Subagent") -> str | None:
    """Like ``_cleanup_isolation`` but bypasses the retain_worktree guard.

    Used by ``subagent_release()`` after the caller has verified the workspace
    is safe to delete (or passed force=True).  Returns the preserved branch
    name on smart cleanup, or ``None``.
    """
    # For non-git temp dirs (repo_path is None), _cleanup_isolation preserves
    # the directory even when retain_worktree=False.  Force-remove it here
    # so that subagent_release and reply-respawn don't leak temp workspaces.
    if (
        subagent.worktree_path
        and subagent.worktree_path.exists()
        and subagent.repo_path is None
    ):
        import shutil

        try:
            shutil.rmtree(subagent.worktree_path)
            logger.debug(
                f"Subagent {subagent.agent_id!r}: force-removed temp dir "
                f"{subagent.worktree_path}"
            )
        except OSError as exc:
            logger.warning(
                f"Subagent {subagent.agent_id!r}: failed to remove temp dir "
                f"{subagent.worktree_path}: {exc}"
            )
        return None

    # Temporarily shadow retain_worktree by cloning with a modified copy.
    # Subagent is frozen, so we use object.__setattr__ on a fresh instance.
    import copy

    sa_copy = copy.copy(subagent)
    object.__setattr__(sa_copy, "retain_worktree", False)
    return _cleanup_isolation(sa_copy, save_uncommitted=False)


def _drain_progress_file(
    progress_file: "Path",
    file_pos: int,
    default_agent_id: str,
    notify_fn: "Callable[[str, str], None]",
) -> int:
    """Read new progress entries from progress_file and deliver them via notify_fn.

    Reads from ``file_pos`` forward, advancing only past complete
    newline-terminated lines. Stops (without advancing) on any incomplete line
    at EOF so the partial write can be retried on the next poll.

    Args:
        progress_file: Path to the ``progress.jsonl`` file written by the child.
        file_pos: Byte offset to start reading from.
        default_agent_id: Used when an entry omits ``agent_id``.
        notify_fn: Callable with signature ``(agent_id: str, message: str)``.

    Returns:
        Updated file_pos (advanced past every complete line that was processed).
    """
    import json

    if not progress_file.exists():
        return file_pos
    try:
        with open(progress_file, encoding="utf-8") as f:
            f.seek(file_pos)
            while True:
                raw_line = f.readline()
                if not raw_line:
                    break  # EOF — no new content
                if not raw_line.endswith("\n"):
                    # Incomplete line at EOF: partial write in progress.
                    # Don't advance file_pos; retry next poll when the write completes.
                    break
                stripped = raw_line.strip()
                if not stripped:
                    file_pos = f.tell()
                    continue
                try:
                    entry = json.loads(stripped)
                    agent_id = entry.get("agent_id", default_agent_id)
                    message = entry.get("message", "")
                    if message:
                        notify_fn(agent_id, message)
                        logger.debug(
                            f"Delivered subprocess progress for '{agent_id}': {message[:80]}"
                        )
                except json.JSONDecodeError:
                    logger.debug(
                        f"Skipping unparseable progress line: {stripped[:80]!r}"
                    )
                # Advance past this complete line (parsed or corrupt) so
                # we don't re-process it on the next poll.
                file_pos = f.tell()
    except OSError:
        pass  # file not yet created or already removed
    return file_pos


def _poll_subprocess_progress(
    subagent: "Subagent", stop_event: threading.Event
) -> None:
    """Poll the progress file for a subprocess-mode subagent and deliver updates.

    Runs in a background thread alongside _monitor_subprocess. Reads JSON lines
    from ``logdir/progress.jsonl`` (written by the subprocess via the progress
    tool's file channel) and calls ``notify_progress`` so the parent receives
    ⏳ system messages via the LOOP_CONTINUE hook.

    Args:
        subagent: The subagent being monitored.
        stop_event: Set by _monitor_subprocess after the process exits. The poll
            loop runs one final drain pass after the event is set to catch any
            progress updates written in the last moments before exit.
    """
    progress_file = subagent.logdir / "progress.jsonl"
    file_pos = 0
    POLL_INTERVAL = 0.5

    def _notify(agent_id: str, message: str) -> None:
        # The poller owns the exact run, including its final drain after exit.
        # Wire IDs derive from the logdir and can include a generated suffix;
        # attribute snapshots by this run's registry ID, preserving delivery IDs.
        _remember_progress(
            subagent.agent_id,
            message,
            subagent.parent_logdir,
            subagent.parent_branch,
            run=subagent,
        )
        notify_progress(
            agent_id,
            message,
            parent_logdir=subagent.parent_logdir,
            parent_branch=subagent.parent_branch,
        )

    def _drain() -> None:
        nonlocal file_pos
        file_pos = _drain_progress_file(
            progress_file, file_pos, subagent.agent_id, _notify
        )

    while not stop_event.is_set():
        _drain()
        time.sleep(POLL_INTERVAL)
    # Final drain after the process exits to catch last-moment writes.
    _drain()


def _stderr_failure_tail(stderr_path: Path | None) -> str:
    """Return a byte- and line-bounded diagnostic tail from subprocess stderr."""
    if stderr_path is None:
        return ""
    try:
        with stderr_path.open("rb") as stderr_file:
            stderr_file.seek(0, os.SEEK_END)
            size = stderr_file.tell()
            stderr_file.seek(max(0, size - _SUBPROCESS_STDERR_TAIL_BYTES))
            chunk = stderr_file.read(_SUBPROCESS_STDERR_TAIL_BYTES)
    except OSError:
        return ""
    if not chunk:
        return ""
    tail = chunk.decode(errors="replace").splitlines()[-_SUBPROCESS_STDERR_TAIL_LINES:]
    return "\nChild stderr tail:\n" + "\n".join(tail)


def _killable_group(pgid: int) -> bool:
    """True if ``pgid`` is a live group we may safely SIGKILL.

    A recorded shell's pgid equals its own session id while its leader is
    alive. Once the leader exits, the pid lookup fails but the group can still
    hold processes the shell started, so fall back to probing the group
    itself. A reused pid shows up as a session that no longer matches, and is
    skipped rather than signalled.
    """
    try:
        return os.getsid(pgid) == pgid
    except ProcessLookupError:
        pass
    try:
        os.killpg(pgid, 0)  # signal 0 probes existence without sending
    except (ProcessLookupError, PermissionError):
        return False
    return True


def _group_started_after(pgid: int, after_ticks: int | None) -> bool:
    """True if every live member of ``pgid`` verifiably started after ``after_ticks``.

    A group the child's shell created can only contain processes started after
    the CLI itself, so this rejects a stale entry that now names an unrelated
    group which predates the subagent. When procfs (or the CLI's start time) is
    unavailable, membership cannot be verified, so this fails closed: the entry
    is left alone rather than risking a signal to an unrelated group that
    reused a dead shell's pid. A live macOS shell is instead matched exactly by
    ``_process_start_marker``; only a leaderless group reaches this path there.
    """
    if after_ticks is None:
        return False
    try:
        entries = os.listdir("/proc")
    except OSError:
        return False
    for entry in entries:
        if not entry.isdigit():
            continue
        try:
            rest = (
                Path(f"/proc/{entry}/stat")
                .read_text(encoding="utf-8", errors="replace")
                .rsplit(")", 1)[1]
                .split()
            )
            member_pgrp = int(rest[2])  # field 5
            member_start = int(rest[19])  # field 22
        except (OSError, IndexError, ValueError):
            continue
        if member_pgrp == pgid and member_start < after_ticks:
            return False
    return True


def _kill_recorded_shell_groups(
    pgid_file: Path, after_ticks: int | None = None
) -> None:
    """SIGKILL the persistent-shell process groups a child CLI recorded.

    Each persistent shell is its own session leader, so its pgid equals its
    sid. Groups that are no longer recognisable, that predate the subagent, or
    that are the killing process's own group/session, are skipped. When the
    entry carries a start marker and the pid is still live, both must match —
    a recycled pid is rejected exactly, on Linux and macOS alike.
    """
    if sys.platform == "win32":
        return
    try:
        lines = pgid_file.read_text(encoding="utf-8").splitlines()
    except OSError:
        return
    own_pgid = os.getpgid(0)
    own_sid = os.getsid(0)
    for line in lines:
        line = line.strip()
        if not line:
            continue
        # The start marker may contain spaces (ps lstart on macOS), so only the
        # pid is split off; the rest of the line is the marker.
        pid_field, _, marker = line.partition(" ")
        try:
            pgid = int(pid_field)
        except ValueError:
            continue
        if pgid <= 1 or pgid in (own_pgid, own_sid):
            continue
        recorded_start = marker.strip() or None
        live_start = _process_start_marker(pgid) if recorded_start is not None else None
        if recorded_start is not None and live_start is not None:
            # A recycled pid always has a different start marker, so equality
            # proves this is still the shell that recorded the entry.
            if live_start != recorded_start:
                continue
        elif not _group_started_after(pgid, after_ticks):
            # Entry without a start marker (older child), or the leader already
            # exited: reject groups that predate the subagent.
            continue
        if not _killable_group(pgid):
            continue
        try:
            os.killpg(pgid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            continue


def _terminate_subprocess(
    process: subprocess.Popen,
    shell_pgid_file: Path | None = None,
    *,
    final_wait_timeout: float | None = None,
) -> None:
    """Give CLI cleanup a grace period before forcing termination, then reap.

    Persistent shells run in their own sessions, so they survive both a
    SIGTERM-ignoring CLI and one that exits while leaving them behind; the
    groups it recorded are therefore killed once the CLI is down either way.
    """
    pid = getattr(process, "pid", None)
    cli_start = _proc_start_ticks(pid) if isinstance(pid, int) else None
    process.terminate()
    try:
        process.wait(timeout=5)
    except subprocess.TimeoutExpired:
        process.kill()
        if final_wait_timeout is None:
            process.wait()
        else:
            process.wait(timeout=final_wait_timeout)
    if shell_pgid_file is not None:
        _kill_recorded_shell_groups(shell_pgid_file, after_ticks=cli_start)


def _wait_while_alive(thread: threading.Thread) -> None:
    """Wait for ``thread``, leaving a Ctrl+C free to interrupt the wait.

    Not Thread.join(): before Python 3.13 an interrupt landing there marks the
    *waited-for* thread as finished while it still runs, so a stop skips it.
    """
    while thread.is_alive():
        time.sleep(0.05)


def _reap_pipeline_subprocess(sa: "Subagent", process: subprocess.Popen) -> None:
    try:
        _terminate_pipeline_subprocess(sa, process)
    finally:
        sa._pipeline_reap_done.set()


def _terminate_pipeline_subprocess(sa: "Subagent", process: subprocess.Popen) -> None:
    """Reap the captured CLI without passing a reusable log directory to it."""
    from .control import append_control_op

    def owns_logdir() -> bool:
        current = load_subagent_meta(sa.logdir)
        return current is not None and current.started_at == sa.started_at

    # A live CLI already holds the writer lease. The gate prevents a new
    # writer from acquiring the lease between the liveness check and enqueue.
    # Where no cross-process gate exists, the registry fences local continuations.
    try:
        registry_guard = (
            _subagents_lock if _import_fcntl() is None else contextlib.nullcontext()
        )
        with registry_guard, _writer_gate(sa.logdir):
            if process.poll() is None and owns_logdir():
                append_control_op(sa.logdir, "cancel", agent_id=sa.agent_id)
    except OSError:
        logger.debug("Could not queue cancel for '%s'", sa.agent_id)

    # Wait for the exact handle without holding either shared lock. The
    # persistent shells need separate cleanup because they have their own sid.
    cli_start = _proc_start_ticks(process.pid)
    try:
        _terminate_subprocess(process, final_wait_timeout=1)
    except subprocess.TimeoutExpired:
        logger.warning(
            "Could not reap pipeline subprocess '%s' after SIGKILL", sa.agent_id
        )

    # Reclaim the sidecar only while holding the writer lease and only if its
    # generation still matches. A continuation can replace the file after reap.
    try:
        lease = acquire_writer_lease(sa.logdir)
    except OSError:
        return
    if lease is not None:
        with lease:
            if owns_logdir():
                _kill_recorded_shell_groups(
                    sa.logdir / _SHELL_PGIDS_FILENAME, after_ticks=cli_start
                )


def _checkpoint_notice(logdir: Path, started_at: float) -> str:
    """Describe the latest committed yield checkpoint for a timed-out attempt.

    Only a checkpoint already on disk is reported; expiry never writes one.
    The checkpoint says which attempt committed it: one from an earlier attempt
    of the same conversation is what a continuation would resume from, not
    evidence that this attempt reached a yield.
    """
    from ..yield_checkpoint import CHECKPOINT_FILENAME, load_checkpoint

    record = load_checkpoint(logdir)
    if record is None:
        return ""
    origin = (
        "this attempt" if record["created_at"] >= started_at else "an earlier attempt"
    )
    lines = [
        f"\nLatest committed checkpoint (from {origin}):",
        f"Waiting for: {record['wait_for']}",
        f"Next action: {record['next_action']}",
    ]
    if record["artifacts"]:
        lines.append("Artifacts: " + ", ".join(record["artifacts"]))
    lines.append(f"Checkpoint: {logdir / CHECKPOINT_FILENAME}")
    return "\n".join(lines)


def _monitor_subprocess(
    subagent: "Subagent",
) -> None:
    """Monitor a subprocess and invoke callbacks when it completes.

    Runs in a background thread to enable non-blocking operation. Subprocess
    stdout is discarded; stderr is written to the child's log directory so a
    bounded diagnostic tail can be surfaced when the child fails.

    Also starts a progress-polling thread that reads ``logdir/progress.jsonl``
    written by the subprocess-mode ``progress`` tool and delivers intermediate
    updates to the parent via ``notify_progress``.
    """
    if not subagent.process:
        return

    # Start progress polling in a background thread so the parent receives
    # ⏳ updates while the subprocess is still running.
    progress_stop = threading.Event()
    progress_thread = threading.Thread(
        target=_poll_subprocess_progress,
        args=(subagent, progress_stop),
        daemon=True,
        name=f"progress-poll-{subagent.agent_id}",
    )
    progress_thread.start()

    # Track our timeout independently of the child's cleanup exit code.
    _timed_out = False

    # Wait for process to complete with timeout to prevent indefinite blocking
    try:
        subagent.process.wait(timeout=subagent.timeout)
    except subprocess.TimeoutExpired:
        logger.warning(
            f"Subagent {subagent.agent_id} timed out after {subagent.timeout}s, terminating"
        )
        _timed_out = True
        _terminate_subprocess(subagent.process, subagent.logdir / _SHELL_PGIDS_FILENAME)

    # Stop the progress-poll thread and let it do a final drain.
    progress_stop.set()
    progress_thread.join(timeout=2.0)

    input_tokens: int | None = None
    tool_uses: int | None = None
    duration_s: float | None = None
    output_tokens: int | None = None
    cache_read_tokens: int | None = None
    cache_creation_tokens: int | None = None
    result: str | dict[str, object] | None

    # Determine status based on return code
    if _timed_out:
        # A wall-clock deadline is a timeout, not a failure. The max_time
        # watchdog and the batch deadline both already report "timeout"; this
        # path used to disagree, reporting expiry as a generic failure (and so
        # rendering "❌ failed" instead of "⏱️ timed out" to the parent).
        status: Status = "timeout"
        result = f"Process killed after {subagent.timeout}s timeout"
        result += _checkpoint_notice(subagent.logdir, subagent.started_at)
        result += _stderr_failure_tail(subagent.logdir / _SUBPROCESS_STDERR_FILENAME)
        # A timeout is a terminal result: report wall-clock seconds since spawn
        # so usage reporting is not silently incomplete on this path.
        duration_s = time.time() - subagent.started_at
    elif subagent.process.returncode == 0:
        status = "success"
        # Get result from conversation log (primary source for subprocess mode)
        try:
            log_status = subagent.status()
            if log_status.status in (
                "clarification_needed",
                "blocked_external",
                "failure",
            ):
                status = log_status.status
            result = log_status.result
            input_tokens = log_status.input_tokens
            output_tokens = log_status.output_tokens
            cache_read_tokens = log_status.cache_read_tokens
            cache_creation_tokens = log_status.cache_creation_tokens
            tool_uses = log_status.tool_uses
            duration_s = log_status.duration_s
        except Exception:
            result = "Task completed (check log for details)"
    else:
        status = "failure"
        result = f"Process exited with code {subagent.process.returncode}"
        result += _stderr_failure_tail(subagent.logdir / _SUBPROCESS_STDERR_FILENAME)
        duration_s = time.time() - subagent.started_at

    # Clean up worktree isolation; capture preserved branch so it can be
    # included in the result that callers receive via subagent_wait() / subagent_parallel().
    preserved_branch = _cleanup_isolation(subagent)
    # Skip appending human-readable branch text when output_schema is set —
    # the result string is JSON that callers parse, and appending text after
    # it would break that parse.
    if preserved_branch and isinstance(result, str) and not subagent.output_schema:
        result = f"{result}{preserved_notice(preserved_branch)}"

    # Cache the result in module-level dict (Subagent is frozen)
    final_result = ReturnType(
        status,
        result,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        cache_read_tokens=cache_read_tokens,
        cache_creation_tokens=cache_creation_tokens,
        tool_uses=tool_uses,
        duration_s=duration_s,
    )
    if not set_subagent_result_if_absent(
        subagent.agent_id, final_result, attempt=subagent
    ):
        # Timeout/cancel won the cache race (or a continuation superseded this
        # attempt). Patch the stored result with branch info (mirrors the
        # thread-mode fallback in api.py) so callers can still find preserved
        # work, unless the cached result now belongs to a resumed attempt.
        if preserved_branch:
            update_subagent_result_with_branch(
                subagent.agent_id,
                preserved_branch,
                has_output_schema=bool(subagent.output_schema),
                attempt=subagent,
            )
        return

    # Notify via hook system (fire-and-forget-then-get-alerted pattern)
    try:
        summary = _summarize_result(final_result, max_chars=2000)
        notify_completion(
            subagent.agent_id,
            status,
            summary,
            parent_logdir=subagent.parent_logdir,
            parent_branch=subagent.parent_branch,
            run=subagent,
        )
    except Exception as e:
        logger.warning(f"Failed to notify subagent completion: {e}")


def _finish_planner_thread(run: "Subagent", preserved_branch: str | None) -> None:
    """Save and announce how a planner's thread-mode executor ended."""
    try:
        # Not status(): this thread is still alive, so it would say "running".
        result = run._read_log()
    except Exception:
        logger.warning(f"Can't read the log of {run.agent_id}", exc_info=True)
        result = ended_now(
            "success", "Task completed (check log for details)", run.started_at
        )
    if preserved_branch and isinstance(result.result, str):
        result = replace(
            result, result=f"{result.result}{preserved_notice(preserved_branch)}"
        )
    if not set_subagent_result_if_absent(run.agent_id, result, attempt=run):
        # A timeout or cancel came first and has been announced.
        if preserved_branch:
            update_subagent_result_with_branch(
                run.agent_id, preserved_branch, attempt=run
            )
        return
    notify_completion(
        run.agent_id,
        result.status,
        _summarize_result(result, max_chars=2000),
        parent_logdir=run.parent_logdir,
        parent_branch=run.parent_branch,
        run=run,
    )


def _lean_context_window(
    profile: str | None, context_window: int | None, context_mode: str
) -> int | None:
    """Default ``context_window`` to 0 for ``lean_context`` profiles.

    One-line children otherwise pay the full workspace prompt (~63k tokens
    measured, gptme/gptme#6483). A caller-chosen ``context_window`` or a
    non-"full" ``context_mode`` is left untouched.
    """
    if context_window is not None or context_mode != "full" or profile is None:
        return context_window
    from ...profiles import get_profile  # fmt: skip

    resolved = get_profile(profile)
    if resolved is not None and resolved.lean_context:
        logger.info(f"Profile '{profile}' is lean_context: defaulting context_window=0")
        return 0
    return context_window


def _run_planner(
    agent_id: str,
    prompt: str,
    subtasks: "list[SubtaskDef]",
    execution_mode: Literal["parallel", "sequential"] = "parallel",
    context_mode: Literal["full", "selective", "fork"] = "full",
    context_include: list[str] | None = None,
    model: str | None = None,
    profile_name: str | None = None,
    redact_secrets: bool = True,
    context_window: int | None = None,
    workdir: Path | None = None,
    parent_logdir: Path | None = None,
    parent_branch: str | None = None,
    reasoning_effort: str | None = None,
    children: "list[Subagent] | None" = None,
    planner: "Subagent | None" = None,
    isolated: bool | None = None,
    isolation: Literal["worktree"] | None = None,
    retain_worktree: bool = False,
    retention_deadline: float | None = None,
    use_subprocess: bool | None = None,
    timeout: int = 1800,
) -> None:
    """Run a planner, recording its exact executor runs as they launch.

    Args:
        agent_id: Identifier for the planner
        prompt: Context prompt shared with all executors
        subtasks: List of subtask definitions to execute
        execution_mode: "parallel" (all at once) or "sequential" (one by one)
        context_mode: Controls what context is shared with executors (see subagent() docs)
        context_include: For selective mode, list of context components to include
        profile_name: Agent profile to apply to executor subagents (per-subtask role
            always overrides this when set — subtask role is more specific)
        redact_secrets: If True, scrub secret patterns from workspace context before
            thread-mode executors see it. Has no effect on subprocess-mode executors
            (which manage their own context); a debug message is logged in that case.
        context_window: Limit workspace context messages passed to executor subagents.
            None = no limit; 0 = minimal context (no workspace files); N > 0 = at most N.
        workdir: Pre-resolved working directory for all executor subagents. When
            None, each executor falls back to current_workspace() at spawn time.
        children: Optional shared list that retains launched runs even if a later
            dispatch fails.
        planner: Owning aggregate run; stop dispatching if its outcome is terminal.
        isolated: Explicit executor isolation, overriding per-subtask role defaults.
        isolation: String isolation mode to retain on isolated executors.
        retain_worktree: Keep executor worktrees until explicitly released.
        retention_deadline: Unix timestamp after which retained executors cannot resume.
        use_subprocess: Explicit executor backend, overriding per-subtask role
            defaults. None keeps each role's default (subprocess for verify only).
        timeout: Seconds before the monitor kills a subprocess executor.
    """
    # Executors run in threads that start with an empty tool context; capture
    # the operator allowlist here so they cannot widen it (#3974, #5192).
    parent_tool_allowlist = get_session_allowlist()
    # Same for the web host allowlist: child threads and subprocess launchers
    # start with a fresh context where it reads as None (unrestricted).
    parent_allow_hosts = _capture_parent_allow_hosts()
    # Captured here, in the spawning session's context: executors are started
    # by plain launcher threads that do not inherit ContextVars.
    from ...hooks.confirm import (  # fmt: skip
        session_requires_confirmation,
        session_uses_server_read_checks,
    )

    require_confirmation = session_requires_confirmation()
    server_read_checks = session_uses_server_read_checks()
    from gptme.cli.main import get_logdir

    from .types import (
        Subagent,
        _subagent_results,
        _subagent_results_lock,
        _subagents_lock,
        resolve_role_defaults,
    )

    logger.info(
        f"Starting planner {agent_id} with {len(subtasks)} subtasks "
        f"in {execution_mode} mode"
    )

    def random_string(n):
        s = string.ascii_lowercase + string.digits
        return "".join(random.choice(s) for _ in range(n))

    if children is None:
        children = []
    # Validate every child's tool selection before registering or launching any
    # executor: a later refusal must not leave earlier children running.
    prepared = []
    for subtask in subtasks:
        if planner is not None and planner.status(_exact=True).status != "running":
            break
        # Resolve role-based defaults per subtask if role is set.
        # Per-subtask role is more specific than the planner-level profile, so it
        # always wins — even when the planner itself carries a profile.
        # Role also controls execution mode: role="verify" enables subprocess+isolated
        # for sandboxed validation; role="explore"/"implement" use thread mode (default).
        subtask_role = subtask.get("role")
        resolved_profile = profile_name
        resolved_use_subprocess = bool(use_subprocess)
        explicit_isolated = True if isolation == "worktree" else isolated
        resolved_isolated = bool(explicit_isolated)
        if subtask_role:
            role_use_sub, role_isolated, role_profile = resolve_role_defaults(
                subtask_role, use_subprocess, explicit_isolated
            )
            if role_profile is not None:
                resolved_profile = role_profile
            resolved_use_subprocess = role_use_sub
            resolved_isolated = role_isolated
            logger.info(
                f"Subtask '{subtask['id']}' resolved from role='{subtask_role}': "
                f"profile={resolved_profile!r}, "
                f"use_subprocess={resolved_use_subprocess}, "
                f"isolated={resolved_isolated}"
            )

        tools_arg = (
            _capture_subprocess_tools(resolved_profile, parent_tool_allowlist)
            if resolved_use_subprocess
            else None
        )
        prepared.append(
            (
                subtask,
                resolved_profile,
                resolved_use_subprocess,
                resolved_isolated,
                tools_arg,
            )
        )

    for (
        subtask,
        resolved_profile,
        resolved_use_subprocess,
        resolved_isolated,
        tools_arg,
    ) in prepared:
        if planner is not None and planner.status(_exact=True).status != "running":
            break
        executor_id = f"{agent_id}-{subtask['id']}"
        executor_prompt = f"Context: {prompt}\n\nSubtask: {subtask['description']}"
        subtask_role = subtask.get("role")
        name = f"subagent-{executor_id}"
        logdir = get_logdir(name + "-" + random_string(4))

        # Lean default follows the subtask's own resolved profile, not the planner's.
        executor_context_window = _lean_context_window(
            resolved_profile, context_window, context_mode
        )

        # Explicit workdir > session workspace. Capture before spawning
        # to avoid FileNotFoundError if cwd is deleted (e.g., tmpdir cleanup in tests)
        if workdir is not None:
            workspace = workdir
        else:
            try:
                workspace = current_workspace()
            except FileNotFoundError:
                workspace = logdir.parent

        # Keep the requested workspace separate from the disposable isolated
        # workspace so clarification replies can recreate isolation after cleanup.
        base_workdir = workspace

        # Set up worktree isolation from the role or inherited planner default.
        worktree_path: Path | None = None
        repo_path: Path | None = None
        if resolved_isolated:
            from ...util.git_worktree import create_worktree, get_git_root

            git_root = get_git_root(workspace)
            if git_root:
                try:
                    branch_name = f"subagent-{executor_id}-{uuid.uuid4().hex[:8]}"
                    worktree_path = create_worktree(git_root, branch_name=branch_name)
                    workspace = worktree_path
                    repo_path = git_root
                    logger.info(
                        f"Executor {executor_id} isolated in worktree: {worktree_path}"
                    )
                except Exception as e:
                    logger.warning(
                        f"Failed to create worktree for {executor_id}, "
                        f"falling back to temp dir: {e}"
                    )
                    worktree_path = Path(
                        tempfile.mkdtemp(prefix=f"subagent-{executor_id}-")
                    )
                    workspace = worktree_path
            else:
                worktree_path = Path(
                    tempfile.mkdtemp(prefix=f"subagent-{executor_id}-")
                )
                workspace = worktree_path
                logger.info(
                    f"Not in a git repo, using temp dir for {executor_id}: {worktree_path}"
                )

        if resolved_use_subprocess:
            if redact_secrets:
                logger.debug(
                    f"Planner executor {executor_id}: 'redact_secrets=True' has no effect "
                    "in subprocess mode (only thread-mode subagents inherit workspace context)"
                )
            sa = Subagent(
                executor_id,
                executor_prompt,
                None,
                logdir,
                model,
                parent_tool_allowlist=parent_tool_allowlist,
                parent_allow_hosts=parent_allow_hosts,
                context_mode=context_mode,
                context_include=context_include,
                profile=resolved_profile,
                process=None,
                execution_mode="subprocess",
                timeout=timeout,
                workdir=workspace,
                base_workdir=base_workdir,
                isolated=resolved_isolated,
                isolation_mode=isolation if resolved_isolated else None,
                worktree_path=worktree_path,
                repo_path=repo_path,
                role=subtask_role,
                reasoning_effort=reasoning_effort,
                context_window=executor_context_window,
                parent_logdir=parent_logdir,
                parent_branch=parent_branch,
                retain_worktree=retain_worktree,
                retention_deadline=retention_deadline,
            )

            # Subprocess mode: a combined thread acquires the concurrency slot before
            # Popen, monitors to completion, and releases in finally — same pattern as
            # api.py _launch_subprocess. Captures all loop vars via default args.
            def _run_executor_subprocess(
                _sa: "Subagent" = sa,
                _workspace=workspace,
                _profile=resolved_profile,
                _tools_arg=tools_arg,
                _context_window=executor_context_window,
            ):
                # Bind retry generation at thread birth so test-teardown
                # interrupts abort backoffs even post-teardown (see retry_abort).
                bind_thread_generation()
                _sem = get_slot_sem()
                _sem.acquire()
                try:
                    with _subagent_results_lock:
                        if _sa.agent_id in _subagent_results:
                            logger.info(
                                "Skipping cancelled queued planner subprocess "
                                f"executor {_sa.agent_id}"
                            )
                            _cleanup_isolation(_sa)
                            return
                    # Same handshake as api._launch_subprocess: a Stop that catches
                    # this run before its process exists waits for it to be ended.
                    launch_ready = threading.Event()
                    with _sa._cancel_lock:
                        cancelled_early = _sa.cancel_event.is_set()
                        if not cancelled_early:
                            object.__setattr__(_sa, "_launch_ready", launch_ready)
                    if cancelled_early:
                        _cleanup_isolation(_sa)
                        return
                    try:
                        process = _run_subagent_subprocess(
                            require_confirmation=require_confirmation,
                            server_read_checks=server_read_checks,
                            tools_arg=_tools_arg,
                            parent_tool_allowlist=parent_tool_allowlist,
                            parent_allow_hosts=parent_allow_hosts,
                            prompt=_sa.prompt,
                            logdir=_sa.logdir,
                            model=_sa.model,
                            workspace=_workspace,
                            context_mode=context_mode,
                            context_include=context_include,
                            profile=_profile,
                            reasoning_effort=reasoning_effort,
                            context_window=_context_window,
                        )
                    except BaseException as e:
                        # No handle will be published: release a waiting Stop.
                        _sa._pipeline_reap_done.set()
                        launch_ready.set()
                        if not isinstance(e, Exception):
                            raise
                        logger.error(
                            f"Executor {_sa.agent_id} subprocess failed: {e}",
                            exc_info=True,
                        )
                        from .hooks import notify_completion

                        if set_subagent_result_if_absent(
                            _sa.agent_id,
                            ended_now("failure", str(e), _sa.started_at),
                            attempt=_sa,
                        ):
                            notify_completion(
                                _sa.agent_id,
                                "failure",
                                f"Executor subprocess failed: {e}",
                                parent_logdir=_sa.parent_logdir,
                                parent_branch=_sa.parent_branch,
                                run=_sa,
                            )
                        _cleanup_isolation(_sa)
                        return
                    from .api import _publish_process  # api imports this module

                    _publish_process(_sa, process, launch_ready)
                    _monitor_subprocess(_sa)
                finally:
                    release_thread()
                    _sem.release()

            monitor_t = threading.Thread(target=_run_executor_subprocess, daemon=True)
            object.__setattr__(sa, "thread", monitor_t)
            with _subagents_lock:
                _subagents.append(sa)
                # Publish the new attempt and discard its predecessor's outcome together.
                with _subagent_results_lock:
                    _subagent_results.pop(executor_id, None)
            persist_subagent_meta(sa)
            children.append(sa)
            monitor_t.start()

            # Sequential mode: wait for this executor before starting the next
            if execution_mode == "sequential":
                logger.info(
                    f"Waiting for {executor_id} subprocess to complete (sequential mode)"
                )
                _wait_while_alive(monitor_t)
                logger.info(f"Executor {executor_id} subprocess completed")
        else:
            # Thread mode: original behavior for explore/implement roles
            cleanup_sa = Subagent(
                executor_id,
                executor_prompt,
                None,
                logdir,
                model,
                retain_worktree=retain_worktree,
                retention_deadline=retention_deadline,
                workdir=workspace,
                base_workdir=base_workdir,
                isolated=resolved_isolated,
                isolation_mode=isolation if resolved_isolated else None,
                worktree_path=worktree_path,
                repo_path=repo_path,
                role=subtask_role,
                parent_logdir=parent_logdir,
                parent_branch=parent_branch,
            )
            # The registered run, filled in before the thread starts: a failure
            # must be saved on this run, not on another one holding the same ID.
            own_run: list[Subagent] = []

            def run_executor(
                executor_agent_id=executor_id,
                prompt=executor_prompt,
                log_dir=logdir,
                ws=workspace,
                subtask_profile=resolved_profile,
                cleanup_subagent=cleanup_sa,
                subtask_context_window=executor_context_window,
                own_run=own_run,
            ):
                # Bind retry generation at thread birth so test-teardown
                # interrupts abort backoffs even post-teardown (see retry_abort).
                bind_thread_generation()
                bind_thread_request_cancel()
                _sem = get_slot_sem()
                _sem.acquire()
                returned = False
                try:
                    with _subagent_results_lock:
                        if executor_agent_id in _subagent_results:
                            logger.info(
                                "Skipping cancelled queued planner thread "
                                f"executor {executor_agent_id}"
                            )
                            return
                    try:
                        _create_subagent_thread(
                            require_confirmation=require_confirmation,
                            server_read_checks=server_read_checks,
                            parent_tool_allowlist=parent_tool_allowlist,
                            parent_allow_hosts=parent_allow_hosts,
                            prompt=prompt,
                            logdir=log_dir,
                            model=model,
                            context_mode=context_mode,
                            context_include=context_include,
                            workspace=ws,
                            target="planner",
                            profile_name=subtask_profile,
                            agent_id=executor_agent_id,
                            redact_secrets=redact_secrets,
                            context_window=subtask_context_window,
                            reasoning_effort=reasoning_effort,
                        )
                        returned = True
                    except RequestAborted:
                        return
                except Exception as e:
                    # Without a saved result a restarted parent shows the time
                    # since the start as the run's duration, still growing.
                    from ...llm import is_provider_error
                    from ...llm.credential_errors import error_text

                    reason = error_text(e)
                    logger.error(
                        f"Executor {executor_agent_id} thread failed: {reason}",
                        # The traceback of a provider's error can hold the key.
                        exc_info=not is_provider_error(e),
                    )
                    if set_subagent_result_if_absent(
                        executor_agent_id,
                        ended_now("failure", reason, cleanup_subagent.started_at),
                        attempt=own_run[0],
                    ):
                        notify_completion(
                            executor_agent_id,
                            "failure",
                            f"Executor thread failed: {reason}",
                            parent_logdir=cleanup_subagent.parent_logdir,
                            parent_branch=cleanup_subagent.parent_branch,
                            run=own_run[0],
                        )
                finally:
                    release_thread_request_cancel()
                    release_thread()
                    preserved_branch = None
                    try:
                        preserved_branch = _cleanup_isolation(cleanup_subagent)
                    except Exception:
                        logger.exception(
                            "Failed to clean up isolated planner thread executor "
                            f"{executor_agent_id}"
                        )
                    try:
                        if returned:
                            _finish_planner_thread(own_run[0], preserved_branch)
                        elif preserved_branch:
                            run = own_run[0]
                            try:
                                set_subagent_result_if_absent(
                                    executor_agent_id, run._read_log(), attempt=run
                                )
                            finally:
                                # A saved failure/cancel still needs its branch
                                # even when the interrupted log cannot be read.
                                update_subagent_result_with_branch(
                                    executor_agent_id, preserved_branch, attempt=run
                                )
                    except Exception:
                        logger.exception(
                            f"Failed to announce planner executor {executor_agent_id}"
                        )
                    finally:
                        _sem.release()

            t = threading.Thread(target=run_executor, daemon=True)
            sa = Subagent(
                executor_id,
                executor_prompt,
                t,
                logdir,
                model,
                parent_tool_allowlist=parent_tool_allowlist,
                parent_allow_hosts=parent_allow_hosts,
                context_mode=context_mode,
                context_include=context_include,
                profile=resolved_profile,
                workdir=workspace,
                base_workdir=base_workdir,
                isolated=resolved_isolated,
                isolation_mode=isolation if resolved_isolated else None,
                worktree_path=worktree_path,
                repo_path=repo_path,
                role=subtask_role,
                reasoning_effort=reasoning_effort,
                parent_logdir=parent_logdir,
                parent_branch=parent_branch,
                retain_worktree=retain_worktree,
                retention_deadline=retention_deadline,
            )
            # Register subagent BEFORE starting thread to avoid race condition
            # (matches pattern in api.py — thread closure may look up _subagents)
            own_run.append(sa)
            register_thread_request_cancel(t)
            with _subagents_lock:
                _subagents.append(sa)
                # Clear before starting: run_executor treats a cached result as terminal.
                with _subagent_results_lock:
                    _subagent_results.pop(executor_id, None)
            persist_subagent_meta(sa)
            children.append(sa)
            t.start()

            # Sequential mode: wait for each task to complete before starting next
            if execution_mode == "sequential":
                logger.info(f"Waiting for {executor_id} to complete (sequential mode)")
                _wait_while_alive(t)
                logger.info(f"Executor {executor_id} completed")

    # Parallel mode: all executors (threads/subprocesses) already started
    if execution_mode == "parallel":
        logger.info(f"Planner {agent_id} spawned {len(subtasks)} executor subagents")
    else:
        logger.info(
            f"Planner {agent_id} completed {len(subtasks)} subtasks sequentially"
        )
