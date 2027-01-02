"""Subagent public API — create, monitor, and manage subagents.

Contains the main subagent() function and supporting status/wait/read_log
functions that form the public interface of the subagent tool.
"""

import functools
import logging
import random
import string
import subprocess
import threading
import time
import uuid
from collections.abc import Callable
from contextvars import ContextVar
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, ParamSpec, TypeVar

from ...llm.request_cancel import (
    RequestAborted,
    abort_thread,
    bind_thread_request_cancel,
    register_thread_request_cancel,
    release_thread_request_cancel,
)
from ...llm.retry_abort import bind_thread_generation, release_thread

_F = TypeVar("_F", bound=Callable[..., Any])
_P = ParamSpec("_P")


def _without_inprocess_cwd_pin(fn: _F) -> _F:
    """Drop the parent in-process Python cwd lock while this wait blocks.

    A server cell that calls subagent_wait/parallel holds ``_inprocess_cwd_lock``
    for the cell. Child conversations need that lock to run Python. Releasing
    it here is the wait-side half of gptme/gptme#4951 option 2.
    """

    @functools.wraps(fn)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        from gptme.tools.python import suspend_inprocess_session_cwd

        with suspend_inprocess_session_cwd():
            return fn(*args, **kwargs)

    return wrapper  # type: ignore[return-value]


from ...util.interrupt import stop_worker_tool
from ...util.workspace import current_workspace, resolve_in_workspace
from .. import get_session_allowlist, set_session_allowlist
from .._url_safety import (
    _get_allow_hosts,
    _intersect_allow_hosts,
    set_session_allow_hosts,
)
from . import execution as _exec
from .concurrency import get_slot_sem
from .control import append_control_op, discard_control_ops
from .hooks import mark_result_delivered, notify_completion
from .persistence import (
    load_subagent_by_id,
    persist_subagent_meta,
    remove_subagent_meta,
    scan_rehydrate_subagents,
)
from .stop import stop_subagents_of
from .types import (
    ReturnType,
    Role,
    Subagent,
    SubtaskDef,
    _shadowed_subagents,
    _subagent_results,
    _subagent_results_lock,
    _subagents,
    _subagents_lock,
    clarification_result_from_content,
    ended_now,
    preserved_notice,
    resolve_role_defaults,
    set_subagent_result_if_absent,
    update_subagent_result_with_branch,
)

if TYPE_CHECKING:
    from ...message import Message

logger = logging.getLogger(__name__)

# An ACP subagent's prompt is written by a model but arrives like a user's, so a
# "/mcp load" in it would pass for a person starting an imported MCP server.
_ACP_SUBAGENT_ENV = {"GPTME_MCP_IMPORT": "0"}


_CALLER = object()

# A pipeline must own the exact subprocess attempt before the launcher can
# create a child, even if this spawn call has not yet returned to its worker.
_pipeline_subprocess_registration: ContextVar[Callable[[Subagent], None] | None] = (
    ContextVar("pipeline_subprocess_registration", default=None)
)


def _caller_owner() -> Path | None:
    """Return the logdir of the conversation calling an ID-based API, if any.

    ``LogManager.get_current_log()`` reads a ContextVar set by the chat loop, so
    this is the parent conversation when a tool call runs ``subagent_status()``
    and friends. Callers outside a conversation (scripts, tests) get ``None``.
    """
    from ...logmanager import LogManager  # fmt: skip

    log = LogManager.get_current_log()
    logdir = getattr(log, "logdir", None) if log is not None else None
    return Path(logdir).resolve() if logdir is not None else None


def _without_in_flight_step(msgs: list["Message"]) -> list["Message"]:
    """Drop the parent step that is running this ``subagent()`` call.

    Chat loops persist a reply before running its tools (#4956), so the parent
    log ends with the reply carrying this very call (and, on the server path,
    results of earlier calls from the same reply) but not this call's result.
    Forwarding it would hand the child an unanswered tool call: native-tool
    providers reject the request (``tool_use`` without ``tool_result``), and in
    any format the child would see an instruction to spawn itself.
    """
    from ...tools import ToolUse  # fmt: skip

    for i in range(len(msgs) - 1, -1, -1):
        # A newer user turn is never part of the launching step. Buffered
        # step() consumers and direct callers may not have logged that step.
        if msgs[i].role == "user":
            break
        if msgs[i].role != "assistant":
            continue
        results = msgs[i + 1 :]
        result_ids = {msg.call_id for msg in results if msg.call_id}
        result_indices = {(msg.metadata or {}).get("tool_call") for msg in results}
        for index, tooluse in enumerate(
            ToolUse.iter_from_content(
                msgs[i].content,
                # step() records the parser the reply was executed with.
                (msgs[i].metadata or {}).get("tool_format"),
            )
        ):
            if tooluse.call_id:
                completed = tooluse.call_id in result_ids
            else:
                completed = index in result_indices
            if (tooluse.is_runnable or tooluse.call_id) and not completed:
                return msgs[:i]
        break
    return msgs


def _find_subagent(
    agent_id: str,
    *,
    newest: bool = True,
    owner: Path | None | object = _CALLER,
    control: bool = False,
) -> Subagent | None:
    """Return a live or persisted subagent, registering disk hits into memory.

    Prefers the newest in-memory entry so a live spawn after list-rehydration
    wins over a stale disk copy of the same agent_id.

    Agent IDs are only unique within one conversation (gptme/gptme#4981), so
    the lookup is owner-scoped: ``owner`` defaults to the calling conversation,
    and if that conversation has its own run under ``agent_id`` (a child, or
    the conversation itself) it wins over any other conversation's run. When
    another conversation's run holds the ID in the registry and the result
    cache, the caller's run is made the holder (see ``_take_over_agent_id``) so
    every agent_id-keyed path that follows (result cache, cancel, steer,
    continue, reply, release) acts on the caller's run. A caller with no run
    under the ID falls back to the process-wide lookup.

    If the other conversation's run is still running, its cache slot cannot be
    taken. A read returns the caller's shadowed run, which reports only its own
    outcome; ``control=True`` raises instead of steering the wrong run.

    ``owner=None`` (no conversation context) uses the process-wide lookup.
    """
    if owner is _CALLER:
        owner = _caller_owner()
    if owner is None:
        return _find_global_subagent(agent_id, newest=newest, control=control)
    assert isinstance(owner, Path)
    owner = owner.resolve()

    for _ in range(2):
        with _subagents_lock:
            holder, candidate = _owned_candidate(agent_id, owner, newest=newest)
            if holder is not None and _addressable(holder, owner):
                return holder
        if candidate is not None:
            return _take_over_agent_id(candidate, owner, control=control)
        # Nothing in memory for this conversation: load its own run from disk.
        loaded = load_subagent_by_id(agent_id, owner=owner)
        if loaded is None or not _owned(loaded, owner):
            break
        _register_scanned_subagent(loaded)
    # The caller has no run under this ID: keep the process-wide lookup, so a
    # call whose current log is not the run's parent still resolves as before.
    return _find_global_subagent(agent_id, newest=newest, control=control)


def _find_global_subagent(
    agent_id: str, *, newest: bool = True, control: bool = False
) -> Subagent | None:
    """Process-wide lookup by agent_id alone, for callers outside a conversation.

    An owner-scoped call may have demoted a newer run of another conversation to
    ``_shadowed_subagents``; the newest run still wins here, taking the ID back.
    """
    with _subagents_lock:
        seq = list(reversed(_subagents)) if newest else list(_subagents)
        sa = next((s for s in seq if s.agent_id == agent_id), None)
        if newest:
            newer = max(
                (
                    s
                    for s in _shadowed_subagents
                    if s.agent_id == agent_id
                    and (sa is None or s.started_at > sa.started_at)
                ),
                key=lambda s: s.started_at,
                default=None,
            )
        else:
            newer = None
    if newer is not None:
        return _take_over_agent_id(
            newer, newer.parent_logdir or newer.logdir, control=control
        )
    if sa is not None:
        return sa
    loaded = load_subagent_by_id(agent_id)
    if loaded is None:
        return None
    return _register_rehydrated_subagent(loaded, newest=newest)


def _owned(sa: Subagent, owner: Path) -> bool:
    """Whether ``sa`` belongs to conversation ``owner`` (its child, or itself)."""
    return sa.parent_logdir == owner or sa.logdir == owner


def _addressable(sa: Subagent, owner: Path) -> bool:
    """Owned runs, plus legacy runs that never recorded a parent conversation."""
    return sa.parent_logdir is None or _owned(sa, owner)


def _owned_candidate(
    agent_id: str, owner: Path, *, newest: bool = True
) -> tuple[Subagent | None, Subagent | None]:
    """Return ``(registry holder, owner's own run)`` for ``agent_id``.

    Caller must hold ``_subagents_lock``. The holder is the entry agent_id-keyed
    lookups resolve to. With ``newest``, the owner's run is its newest run across
    the registry and ``_shadowed_subagents``: a superseded registry entry must not
    outrank a newer run that was demoted while another conversation held the ID.
    Otherwise it is the owner's oldest registry entry, else its shadowed run.
    """
    seq = list(reversed(_subagents)) if newest else list(_subagents)
    same_id = [s for s in seq if s.agent_id == agent_id]
    holder = same_id[0] if same_id else None
    candidate = next((s for s in same_id if _owned(s, owner)), None)
    if newest:
        newer_shadowed = max(
            (
                s
                for s in _shadowed_subagents
                if s.agent_id == agent_id
                and _owned(s, owner)
                and (candidate is None or s.started_at > candidate.started_at)
            ),
            key=lambda s: s.started_at,
            default=None,
        )
        if newer_shadowed is not None:
            candidate = newer_shadowed
    if candidate is None:
        candidate = next(
            (
                s
                for s in reversed(_shadowed_subagents)
                if s.agent_id == agent_id and _owned(s, owner)
            ),
            None,
        )
    return holder, candidate


def _listable_shadowed(registered: list[Subagent]) -> list[Subagent]:
    """Shadowed runs that listings show beside ``registered``.

    Caller must hold ``_subagents_lock``. A shadowed run is hidden only by a
    newer run of the same conversation and ID, registered or shadowed. An older
    registry run must not hide it: a relaunch demoted while another conversation
    holds the ID is that conversation's current run (gptme/gptme#4990).
    """
    newest: dict[tuple[Path | None, str], float] = {}
    for s in [*registered, *_shadowed_subagents]:
        key = (s.parent_logdir, s.agent_id)
        newest[key] = max(newest.get(key, s.started_at), s.started_at)
    newest_registered: dict[tuple[Path | None, str], float] = {}
    for s in registered:
        key = (s.parent_logdir, s.agent_id)
        newest_registered[key] = max(
            newest_registered.get(key, s.started_at), s.started_at
        )
    return [
        s
        for s in _shadowed_subagents
        if s.started_at == newest[(s.parent_logdir, s.agent_id)]
        and s.started_at
        > newest_registered.get((s.parent_logdir, s.agent_id), float("-inf"))
    ]


def _take_over_agent_id(
    candidate: Subagent, owner: Path, *, control: bool
) -> Subagent | None:
    """Make ``candidate`` the agent_id holder, demoting other conversations' runs.

    The registry and ``_subagent_results`` address one run per agent_id. A
    finished run of another conversation that holds the ID moves to
    ``_shadowed_subagents`` together with its cached result, and the caller's
    run takes the registry slot together with its own outcome. Ownership flips
    back the same way when the other conversation addresses its run again.
    """
    from .persistence import load_subagent_outcome

    agent_id = candidate.agent_id
    while True:
        # Disk I/O outside the registry lock, as in _register_rehydrated_subagent.
        own_outcome = (
            candidate._cached_result()
            if candidate.shadowed
            else load_subagent_outcome(candidate)
        )
        with _subagents_lock:
            holder, current = _owned_candidate(agent_id, owner)
            if holder is not None and _addressable(holder, owner):
                return holder  # Already addressable (a concurrent call won).
            if current is None:
                return None
            if current is candidate:
                if candidate.shadowed and candidate.shadowed_outcome is not None:
                    # A late monitor may have stored its outcome since the read
                    # above; it does so under this lock, so re-read it here.
                    own_outcome = candidate.shadowed_outcome
                return _take_over_locked(
                    candidate, holder, own_outcome, owner, control=control
                )
        # The registry changed while we read disk; retry with the current run.
        candidate = current


def _take_over_locked(
    candidate: Subagent,
    holder: Subagent | None,
    own_outcome: ReturnType | None,
    owner: Path,
    *,
    control: bool,
) -> Subagent | None:
    """Body of _take_over_agent_id; caller holds ``_subagents_lock``."""
    agent_id = candidate.agent_id
    others = [s for s in _subagents if s.agent_id == agent_id and not _owned(s, owner)]
    if any(s.is_running() for s in others):
        if control:
            raise ValueError(
                f"Subagent ID {agent_id!r} is in use by a running subagent of "
                "another conversation; this conversation's run cannot be "
                "controlled by ID until that run finishes."
            )
        if not candidate.shadowed and not candidate.is_running():
            # Not the holder, so it must not read the holder's cache slot.
            _subagents.remove(candidate)
            object.__setattr__(candidate, "shadowed", True)
            object.__setattr__(candidate, "shadowed_outcome", own_outcome)
            _shadowed_subagents.append(candidate)
        # Reads stay safe for a shadowed run: it reports only its own outcome.
        # (Two conversations running the same ID at once still share one slot.)
        return candidate
    with _subagent_results_lock:
        holder_result = _subagent_results.pop(agent_id, None)
        for s in others:
            _subagents.remove(s)
            object.__setattr__(s, "shadowed", True)
            object.__setattr__(
                s, "shadowed_outcome", holder_result if s is holder else None
            )
            _shadowed_subagents.append(s)
        if candidate.shadowed:
            _shadowed_subagents.remove(candidate)
            object.__setattr__(candidate, "shadowed", False)
            object.__setattr__(candidate, "shadowed_outcome", None)
        else:
            _subagents.remove(candidate)
        _subagents.append(candidate)
        if own_outcome is not None:
            _subagent_results[agent_id] = own_outcome
    logger.info(
        "Subagent ID %r now addresses the run of conversation %s", agent_id, owner
    )
    return candidate


def _register_rehydrated_subagent(loaded: Subagent, *, newest: bool = True) -> Subagent:
    """Publish a disk entry and its outcome together, without locking disk I/O."""
    from .persistence import load_subagent_outcome

    outcome = load_subagent_outcome(loaded)
    with _subagents_lock:
        seq = reversed(_subagents) if newest else iter(_subagents)
        current = next((s for s in seq if s.agent_id == loaded.agent_id), None)
        if current is not None:
            # A concurrent lookup, spawn or continuation won while we read disk.
            return current
        with _subagent_results_lock:
            if outcome is not None:
                _subagent_results.setdefault(loaded.agent_id, outcome)
            _subagents.append(loaded)
    return loaded


def _register_scanned_subagent(loaded: Subagent) -> None:
    """Publish one registry-scan hit without hiding same-named children.

    Agent IDs are only unique within a conversation, so the scan deduplicates by
    ``(parent_logdir, agent_id)``. The first run seen for an agent_id (the scan
    is newest-first) becomes the addressable registry entry and seeds the
    agent_id-keyed result cache, as before. A run whose ID is already held by
    another conversation's run goes to ``_shadowed_subagents`` with its own
    persisted outcome, so owner-scoped listings still show it. An ID-based call
    from its own conversation makes it the holder (``_find_subagent``).
    """
    from .persistence import load_subagent_outcome

    outcome = load_subagent_outcome(loaded)
    with _subagents_lock:
        same_id = [s for s in _subagents if s.agent_id == loaded.agent_id]
        if not same_id:
            with _subagent_results_lock:
                if outcome is not None:
                    _subagent_results.setdefault(loaded.agent_id, outcome)
                _subagents.append(loaded)
            return
        # A newer run of this conversation (or this very run) is already known.
        known = same_id + [
            s for s in _shadowed_subagents if s.agent_id == loaded.agent_id
        ]
        if any(
            s.parent_logdir == loaded.parent_logdir or s.logdir == loaded.logdir
            for s in known
        ):
            return
        object.__setattr__(loaded, "shadowed", True)
        object.__setattr__(loaded, "shadowed_outcome", outcome)
        _shadowed_subagents.append(loaded)


def _maybe_rehydrate_registry() -> None:
    """One-shot scan of the logs directory to rebuild _subagents after a restart.

    Used by ``subagent_list``. ID-based APIs load a single meta file instead.
    A failed directory listing does not mark the scan complete, so a later
    call can retry after a transient filesystem error.
    """
    from . import types as _types

    if _types._registry_rehydrated:
        return
    with _types._registry_rehydrate_lock:
        if _types._registry_rehydrated:
            return
        try:
            rehydrated = scan_rehydrate_subagents()
        except OSError:
            # Transient listing failure: keep the one-shot flag unset so the
            # next subagent_list() can retry instead of hiding persisted children.
            return
        if rehydrated:
            rehydrated.sort(key=lambda sa: sa.started_at, reverse=True)
            logger.info(
                "Rehydrated %d subagent(s) from disk: %s",
                len(rehydrated),
                ", ".join(sa.agent_id for sa in rehydrated),
            )
            for sa in rehydrated:
                _register_scanned_subagent(sa)
        _types._registry_rehydrated = True


def _write_cancel_op(logdir: Path, agent_id: str) -> None:
    """Append a cancel op to logdir/control.jsonl for the cooperative checkpoint.

    Uses the same JSONL/flock conventions as prompt_queue.py.
    The subagent's STEP_PRE checkpoint hook reads this file each step and exits
    cleanly when it sees a cancel op, releasing its concurrency slot.
    """
    import importlib
    import json
    from datetime import datetime, timezone

    try:
        fcntl = importlib.import_module("fcntl")
    except ImportError:  # Windows / environments without fcntl
        fcntl = None

    control_file = logdir / "control.jsonl"
    record = json.dumps(
        {
            "op": "cancel",
            "agent_id": agent_id,
            "ts": datetime.now(timezone.utc).isoformat(),
        }
    )

    lock_file = logdir / ".control.lock"
    lock_file.parent.mkdir(parents=True, exist_ok=True)
    lock_file.touch(exist_ok=True)

    with lock_file.open("r+", encoding="utf-8") as lock_fd:
        if fcntl is not None:
            fcntl.flock(lock_fd, fcntl.LOCK_EX)
        try:
            with control_file.open("a", encoding="utf-8") as f:
                f.write(record + "\n")
        finally:
            if fcntl is not None:
                fcntl.flock(lock_fd, fcntl.LOCK_UN)


def _wait_for_cached_subagent_result(
    sa: Subagent,
    timeout: float = 0.5,
    poll_interval: float = 0.005,
    *,
    exact: bool = False,
) -> ReturnType | None:
    """Briefly wait for a concurrent watchdog/cancel result to hit the cache.

    Reads through ``sa`` so a run never picks up the result of another
    conversation's concurrent run with the same agent_id (gptme/gptme#4990).
    """
    deadline = time.monotonic() + timeout
    while True:
        cached_result = sa._cached_result(exact=True) if exact else sa._cached_result()
        if cached_result is not None:
            return cached_result

        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return None
        time.sleep(min(poll_interval, remaining))


def _spawn_subagent(
    agent_id: str,
    prompt: str,
    mode: Literal["executor", "planner"] = "executor",
    subtasks: list[SubtaskDef] | None = None,
    execution_mode: Literal["parallel", "sequential"] = "parallel",
    context_mode: Literal["full", "selective", "fork"] = "full",
    context_include: list[str] | None = None,
    output_schema: "type | dict | None" = None,
    use_subprocess: bool | None = None,
    use_acp: bool = False,
    acp_command: str = "gptme-acp",
    profile: str | None = None,
    model: str | None = None,
    isolated: bool | None = None,
    isolation: Literal["worktree"] | None = None,
    timeout: int = 1800,
    role: Role | None = None,
    redact_secrets: bool = True,
    context_window: int | None = None,
    max_time: float | None = None,
    context_turns: int | None = None,
    workdir: str | Path | None = None,
    reasoning_effort: str | None = None,
    retain_worktree: bool = False,
    retention_deadline: float | None = None,
):
    """Starts an asynchronous subagent. Returns None immediately.

    Subagent completions are delivered via the LOOP_CONTINUE hook, enabling
    a "fire-and-forget-then-get-alerted" pattern where the orchestrator can
    continue working and get notified when subagents finish.

    Profile auto-detection: If ``agent_id`` matches a known profile name
    (e.g. "explorer", "researcher", "developer", "verifier") or a common role alias
    ("explore"→"explorer", "research"→"researcher", "impl"/"dev"→"developer", "verify"→"verifier"),
    the profile is applied automatically — no need to pass ``profile`` separately.

    Role-based defaults (``role`` parameter):

    - ``"explore"``: Defaults profile to ``explorer`` (read-only analysis)
    - ``"implement"``: Defaults profile to ``developer`` (full capability)
    - ``"verify"``: Defaults profile to ``verifier`` plus ``use_subprocess=True`` and ``isolated=True`` (read-only validation in isolation)

    Explicit arguments override role defaults.

    Args:
        agent_id: Unique identifier for the subagent. If it matches a known
            profile name (or a common alias like ``impl``/``dev``), that
            profile is auto-applied (unless ``profile`` is explicitly set
            to something else).
        prompt: Task prompt for the subagent (used as context for planner mode)
        mode: "executor" for single task, "planner" for delegating to multiple executors
        subtasks: List of subtask definitions for planner mode (required when mode="planner")
        execution_mode: "parallel" (default) runs all subtasks concurrently,
                       "sequential" runs subtasks one after another.
                       Only applies to planner mode.
        context_mode: Controls what context is shared with the subagent:

            - "full" (default): Share complete context (agent identity, tools, workspace)
            - "selective": Share only specified context components (requires context_include)
            - "fork": Start the subagent from an independent *copy* of the parent's
              full conversation log — not a reference to the same log file, so the
              child's own turns never appear in the parent's log and vice versa.
              Matches Claude Code's "fork" subagent type, thread mode only (ignored
              with a warning in subprocess/ACP/planner mode), and is mutually
              exclusive with context_turns (fork already includes the full history).
              On the parent's model and without a tool-restricting profile, the
              child also sends the parent's exact native tools, so its first
              request can reuse the parent's prompt cache.
        context_include: For selective mode, list of context components to include:
            - Thread mode supports "agent" and "tools"
            - Subprocess mode also supports "workspace", which maps to the CLI's "files" context
            Legacy subprocess values like "files", "cmd", and "all" are still accepted.
        use_subprocess: If True, run subagent in subprocess for output isolation.
            Subprocess mode captures stdout/stderr separately from the parent.
            In planner mode an explicit True/False applies to every subtask and
            overrides its role default; None keeps each role's default.
        use_acp: If True, run subagent via ACP (Agent Client Protocol).
            This enables multi-harness support — the subagent can be any
            ACP-compatible agent (gptme, Claude Code, Cursor, etc.).
            Background subagents decline ACP permission requests. The agent
            can still perform operations its own policy allows without asking.
            Requires the ``acp`` package: pip install 'gptme[acp]'.
        acp_command: ACP agent command to invoke (default: "gptme-acp").
            Only used when use_acp=True. Can be any ACP-compatible CLI.
        profile: Agent profile name to apply. Profiles provide:
            - System prompt customization (behavioral hints)
            - Tool access restrictions (which tools the subagent can use)
            - Behavior rules (read-only, no-network, etc.)
            Use 'gptme-util profile list' to see available profiles.
            Built-in profiles: default, explorer, researcher, developer, verifier, isolated, computer-use, browser-use.
            If not set, auto-detected from agent_id when it matches a profile name.
        model: Model to use for the subagent. Overrides parent's model.
            Useful for routing cheap tasks to faster/cheaper models.
        isolated: If True, run the subagent in a git worktree for filesystem
            isolation. The subagent gets its own copy of the repository and
            can modify files without affecting the parent. The worktree is
            automatically cleaned up after the subagent completes.
            Falls back to a temporary directory if not in a git repo.
            Prefer ``isolation="worktree"`` for new code — it is the string-based
            API equivalent and enables smarter cleanup behaviour.
        isolation: String-based isolation mode. Use ``"worktree"`` to create a
            temporary git worktree for the subagent, giving it an isolated copy
            of the repository to work in. On completion:

            - **No local changes**: worktree directory *and* branch are removed
              automatically (zero cleanup needed).
            - **Local changes exist**: the branch is preserved and its name is
              reported in the result so the orchestrator can inspect or merge it.
              The working-tree directory is still removed.

            Falls back to a temporary directory when not in a git repository.
            Equivalent to ``isolated=True`` but adds smart cleanup behaviour.
        timeout: Maximum seconds before the subprocess monitor kills the
            subagent (default 1800 = 30 min). Only applies to subprocess mode;
            in planner mode, to each subprocess executor.
        redact_secrets: If True (default), scrub common secret patterns from
            workspace context messages before they are passed to the subagent.
            Redacts values from lines where the variable name matches patterns
            like API_KEY, TOKEN, PASSWORD, PRIVATE_KEY, etc.

            Note: subagents do NOT inherit the parent's conversation history —
            they always start with a fresh context containing only the task
            prompt and workspace context (files from gptme.toml [prompt] files,
            and context_cmd output when context_mode="full"). This option
            sanitizes that inherited workspace context.

            Only applies to thread-mode subagents (subprocess and ACP modes
            run as a separate gptme process and handle their own context).
            Set to False to disable redaction if legitimate config values are
            being incorrectly redacted.
        context_window: Limit workspace context messages passed to the subagent.
            Controls how much of the workspace context (files from gptme.toml
            [prompt] files, context_cmd output) is shared with the subagent.

            - ``None`` (default): no limit — full workspace context is shared,
              except for lean-context profiles (``explorer``, ``researcher``,
              ``verifier``), which default to ``0``. Pass ``N > 0`` to give
              such a profile workspace context back (thread mode).
            - ``0``: minimal context — only agent identity and tools; no workspace
              files or context_cmd output. Equivalent to
              ``context_mode="selective", context_include=["agent", "tools"]``.
            - ``N > 0``: at most N workspace context messages are passed.

            Use ``context_window=0`` when the subagent does not need the parent
            workspace configuration (e.g. a verification task that should only
            see what the orchestrator explicitly tells it).

            Supported in thread mode and in subprocess mode (where ``0`` is
            forwarded as the CLI's ``--no-workspace``). ``N > 0`` is ignored
            with a warning in subprocess mode, and ACP mode (a separate harness
            that owns its own context) ignores the parameter entirely.
        max_time: Wall-clock time limit in seconds. When set, a watchdog timer
            marks the subagent result as ``"timeout"`` after ``max_time`` seconds
            and delivers a timeout status notification via the LOOP_CONTINUE hook.
            In subprocess mode the child process is terminated. In thread mode
            the command or provider read in progress is stopped, and the child
            ends at its next step boundary. Defaults to ``None`` (no limit).

            Use this for defensive orchestration (prevent a stuck subagent from
            blocking the parent) or hard time budgets in autonomous sessions.
            ``max_time=None`` is fully backwards-compatible — no change in behavior.
        context_turns: Number of recent parent conversation turns to forward to
            the subagent as context. A "turn" starts at a user message and
            includes all subsequent assistant and tool-result (system) messages
            until the next user message, so the total message count per turn
            varies with the number of tool calls. The messages are injected as
            a system message so the subagent understands what the parent has
            been doing without confusing its own conversation flow.

            - ``None`` (default): no parent context forwarded (current behavior).
            - ``N > 0``: forward the last N turns from the parent's active log.

            The parent log is fetched automatically from the currently active
            ``LogManager`` (set by the chat loop via ``ContextVar``). This works
            when ``subagent()`` is called from within the ``ipython`` tool during
            a running chat session.

            Use this when the subagent needs awareness of what the parent has
            already done (e.g. "the parent tried A and B, now try C") or when
            the task prompt alone doesn't provide enough context.

            Only applies to thread-mode subagents; has no effect in subprocess
            or ACP modes.
        workdir: Working directory for the subagent. Defaults to the
            conversation's workspace when ``None``; a relative path is
            resolved against that workspace.

            Use this when you want the subagent to operate in a specific
            directory — for example, when a ``cd`` into a project with a
            ``gptme.toml`` triggers workspace detection and you want the
            subagent to load that workspace's config:

            .. code-block:: python

                subagent("impl", "Add feature X", workdir="/path/to/project",
                         use_subprocess=True)

            In subprocess mode the subagent process starts with this as its
            ``cwd``, so it picks up the ``gptme.toml`` from that directory.
            In thread mode the workspace context (files, ``context_cmd``) is
            loaded relative to this path.
        reasoning_effort: Per-call reasoning effort override for this subagent's
            model calls (e.g. ``"low"``, ``"medium"``, ``"high"`` — the valid
            set depends on the provider; see ``GPTME_THINKING_EFFORT``).
            ``None`` (default) means the subagent inherits the parent process's
            setting unchanged.

            Thread mode scopes the override to the subagent's own thread only
            (via a thread-local config context — never touches the parent's or
            any sibling's effort level). Subprocess mode forwards it as the
            ``GPTME_THINKING_EFFORT`` environment variable to the child process.
            Not supported in ACP mode (ignored with a warning).

            Use this to route a cheap, high-volume subagent to low effort while
            the parent (or a verification subagent) stays at high effort.
        retain_worktree: When True and ``isolated=True``, skip the automatic
            worktree cleanup after the subagent finishes.  The workspace stays
            alive so the subagent can be continued later (via
            ``subagent_continue()``).  Call ``subagent_release()`` explicitly
            to GC the worktree when done.  Ignored when ``isolated=False``.
        retention_deadline: Unix timestamp (``time.time()`` epoch) after which
            continuation eligibility is revoked.  ``subagent_continue()`` will
            refuse after this time and the worktree becomes GC-eligible.
            ``None`` (default) means no deadline.  Only meaningful when
            ``retain_worktree=True``.

    Returns:
        None: Starts asynchronous execution.
            In executor mode, starts a single task execution.
            In planner mode, starts execution of all subtasks using the specified execution_mode.

            Executors use the `complete` tool to signal completion with a summary.
            The full conversation log is available at the logdir path.
    """
    if context_window is not None and context_window < 0:
        raise ValueError(
            f"context_window must be None, 0, or a positive integer, got {context_window!r}"
        )
    if context_turns is not None and context_turns <= 0:
        raise ValueError(
            f"context_turns must be None or a positive integer, got {context_turns!r}"
        )
    if context_mode == "fork" and context_turns is not None:
        raise ValueError(
            "context_turns is not compatible with context_mode='fork' "
            "(fork already copies the full parent conversation)"
        )
    if isolation is not None and isolation != "worktree":
        raise ValueError(
            f"Unknown isolation mode: {isolation!r}. Supported values: 'worktree'."
        )
    # isolation="worktree" is the string-based API equivalent of isolated=True.
    # When isolation is set, it overrides isolated (but both can still coexist).
    if isolation == "worktree":
        isolated = True

    if retain_worktree and not isolated:
        raise ValueError(
            "retain_worktree=True requires isolated=True or isolation='worktree'."
        )

    # Capture the parent session's logdir unconditionally — used by SESSION_END
    # cleanup to scope cancellation to this conversation only (multi-session safety).
    # LogManager.get_current_log() reads a ContextVar set by the chat loop, so
    # this works when subagent() is called from within an ipython tool execution.
    from ...logmanager import LogManager  # fmt: skip
    from ...util.sound import play_tool_sound  # fmt: skip

    parent_log = LogManager.get_current_log()
    parent_logdir = (
        getattr(parent_log, "logdir", None) if parent_log is not None else None
    )
    parent_branch = (
        getattr(parent_log, "current_branch", None) if parent_log is not None else None
    )

    parent_messages = None
    if context_turns is not None:
        if parent_log is not None:
            msgs = _without_in_flight_step(list(parent_log.log))
            # Slice from the N-th-from-last user message so tool-result system
            # messages within a turn are included and the count is exact.
            # Fallback to user_indices[0] (not 0) so leading system bootstrap
            # messages (identity, workspace context) are never forwarded when
            # context_turns exceeds available turns.
            user_indices = [i for i, m in enumerate(msgs) if m.role == "user"]
            if user_indices:
                start = (
                    user_indices[-context_turns]
                    if len(user_indices) >= context_turns
                    else user_indices[0]
                )
                parent_messages = list(msgs[start:])
            else:
                parent_messages = list(msgs)
        else:
            logger.warning(
                "context_turns=%d set but no active LogManager found; "
                "parent context will not be forwarded",
                context_turns,
            )

    # Fork mode: copy the parent's full log (independent list, not a reference)
    # so the subagent inherits complete history without sharing mutable state.
    fork_messages = None
    if context_mode == "fork":
        if parent_log is not None:
            fork_messages = _without_in_flight_step(list(parent_log.log))
        else:
            logger.warning(
                "context_mode='fork' set but no active LogManager found; "
                "subagent will start with no inherited context"
            )

    # noreorder
    from gptme.cli.main import get_logdir  # fmt: skip
    from gptme.llm.models import get_default_model  # fmt: skip

    from ...profiles import get_profile as _get_profile  # fmt: skip

    # Track whether profile was set explicitly by the caller (before any auto-detection).
    # This lets role= override agent_id auto-detection without overriding explicit profile=.
    explicit_profile = profile is not None

    # Auto-detect profile from agent_id when no explicit profile is set
    if profile is None:
        if _get_profile(agent_id) is not None:
            profile = agent_id
            logger.info(f"Auto-detected profile '{profile}' from agent_id")
        else:
            # Common role aliases to reduce agent_id/profile duplication.
            # Example: subagent("impl", "...") maps to profile="developer".
            profile_aliases = {
                "explore": "explorer",
                "research": "researcher",
                "impl": "developer",
                "dev": "developer",
                "verify": "verifier",
                "check": "verifier",
            }
            aliased_profile = profile_aliases.get(agent_id)
            if aliased_profile and _get_profile(aliased_profile) is not None:
                profile = aliased_profile
                logger.info(
                    f"Auto-detected profile '{profile}' from agent_id alias '{agent_id}'"
                )

    # Planner children resolve their own roles, not the planner's role defaults.
    planner_isolated = isolated
    planner_use_subprocess = use_subprocess
    # Role-based defaults: explicit caller args > role defaults > agent_id auto-detection
    if role is not None:
        use_sub, use_iso, role_profile = resolve_role_defaults(
            role,
            use_subprocess,  # None = not set; True/False = explicit override
            isolated,
        )
        # Role-derived profile overrides agent_id auto-detection but NOT an explicit profile=
        if not explicit_profile and role_profile is not None:
            profile = role_profile
            logger.info(f"Set profile '{profile}' from role='{role}'")
        use_subprocess = use_sub
        isolated = use_iso
        logger.info(
            f"Role '{role}' resolved: profile={profile}, use_subprocess={use_subprocess}, isolated={isolated}"
        )

    # Normalize to bool after role resolution (None = "not set" → False default)
    use_subprocess = bool(use_subprocess)
    isolated = bool(isolated)

    # Determine model: explicit parameter > parent's model
    model_name: str | None
    if model:
        model_name = model
    else:
        current_model = get_default_model()
        model_name = current_model.full if current_model else None

    # Lean-context profiles (explorer/researcher/verifier) default to
    # context_window=0 (gptme/gptme#6483); see _exec._lean_context_window. Planner
    # mode applies it per subtask in _run_planner, after each role resolves its own
    # profile, so the planner's own profile must not decide for its subtasks.
    if mode != "planner" and not use_acp:
        context_window = _exec._lean_context_window(
            profile, context_window, context_mode
        )

    # Resolve explicit workdir once, shared by the planner and executor paths.
    # A relative workdir is anchored at the session workspace, not the process
    # cwd (a server runs several conversations in one process). When workdir is
    # None each path falls back to current_workspace() at spawn time.
    workdir_path: Path | None = None
    if workdir is not None:
        workdir_path = resolve_in_workspace(Path(workdir))
        if not workdir_path.exists():
            raise ValueError(f"workdir does not exist: {workdir_path}")
        if not workdir_path.is_dir():
            raise ValueError(f"workdir is not a directory: {workdir_path}")

    # Each path below drops the ID's cached result when it registers the new run, so
    # that a reused ID doesn't return the old one. A refused call must keep it.
    if mode == "planner":
        if context_turns is not None:
            logger.warning(
                "context_turns=%d set but planner mode does not forward parent context; "
                "parameter is ignored",
                context_turns,
            )
        if context_mode == "fork":
            logger.warning(
                "context_mode='fork' set but planner mode does not forward parent "
                "context; parameter is ignored"
            )
        if output_schema is not None:
            logger.warning(
                "output_schema set but planner mode does not check subtask or "
                "planner results against it; parameter is ignored"
            )
        if not subtasks:
            raise ValueError("Planner mode requires subtasks parameter")

        # Dispatch stays in the parent's context. A monitor tracks the exact
        # executor runs so the planner ID remains waitable until they finish.
        from .planner import finish_planner, monitor_planner
        from .stop import STOPPED_BY_USER

        dispatched = threading.Event()
        children: list[Subagent] = []
        monitor = threading.Thread(
            target=lambda: monitor_planner(sa, dispatched, children, _timer),
            daemon=True,
        )
        # Agent IDs are only unique within a conversation, so the ID alone would
        # let two conversations overwrite each other's saved planner.
        logdir = get_logdir(f"subagent-{agent_id}-{uuid.uuid4().hex[:4]}")
        sa = Subagent(
            agent_id=agent_id,
            prompt=prompt,
            thread=monitor,
            logdir=logdir,
            model=model_name,
            context_mode=context_mode,
            context_include=context_include,
            profile=profile,
            isolated=isolated,
            isolation_mode=isolation,
            redact_secrets=redact_secrets,
            context_window=context_window,
            max_time=max_time,
            reasoning_effort=reasoning_effort,
            parent_logdir=parent_logdir,
            parent_branch=parent_branch,
        )
        # A planner has no chat loop to consume steering messages.
        sa.prompt_queue_closed.set()

        _timer = None
        if max_time is not None:
            _timer = threading.Timer(
                max_time, _timeout_subagent, args=(agent_id, max_time, sa)
            )
            _timer.daemon = True

        try:
            with _subagents_lock:
                _subagents.append(sa)
                with _subagent_results_lock:
                    _subagent_results.pop(agent_id, None)
                # Readers cannot observe a registered planner without a live monitor.
                monitor.start()
            persist_subagent_meta(sa)
            if _timer is not None:
                _timer.start()
            play_tool_sound("dispatch")
            _exec._run_planner(
                agent_id,
                prompt,
                subtasks,
                execution_mode,
                context_mode,
                context_include,
                model_name,
                profile_name=profile,
                redact_secrets=redact_secrets,
                context_window=context_window,
                workdir=workdir_path,
                parent_logdir=parent_logdir,
                parent_branch=parent_branch,
                reasoning_effort=reasoning_effort,
                children=children,
                planner=sa,
                isolated=planner_isolated,
                use_subprocess=planner_use_subprocess,
                timeout=timeout,
                isolation=isolation,
                retain_worktree=retain_worktree,
                retention_deadline=retention_deadline,
            )
            return None
        except KeyboardInterrupt:
            _cancel_run(sa, reason=STOPPED_BY_USER)
            raise
        except Exception as error:
            finish_planner(sa, "failure", str(error))
            raise
        finally:
            dispatched.set()
            if execution_mode == "sequential":
                try:
                    _exec._wait_while_alive(monitor)
                except KeyboardInterrupt:
                    _cancel_run(sa, reason=STOPPED_BY_USER)
                    raise

    # Validate context_mode parameters
    if context_mode == "selective" and not context_include:
        raise ValueError(
            "context_include parameter required when context_mode='selective'"
        )

    def random_string(n):
        s = string.ascii_lowercase + string.digits
        return "".join(random.choice(s) for _ in range(n))

    name = f"subagent-{agent_id}"
    logdir = get_logdir(name + "-" + random_string(4))

    # Resolve workspace: explicit workdir (validated above) > session workspace
    if workdir_path is not None:
        workspace = workdir_path
    else:
        # Get workspace, handling case where cwd was deleted (e.g., in tests)
        try:
            workspace = current_workspace()
        except FileNotFoundError:
            # Fallback to logdir's parent if cwd doesn't exist
            workspace = logdir.parent

    # Validate backend restrictions and tool selection before isolation allocation.
    parent_tool_allowlist = get_session_allowlist()
    # Capture before the child thread starts: a fresh context defaults
    # ``_get_allow_hosts()`` to None (unrestricted). See #6730.
    parent_allow_hosts = _exec._capture_parent_allow_hosts()
    # Captured in the spawning session's context: the launcher/child thread is a
    # plain thread that does not inherit ContextVars (#6729).
    from ...hooks.confirm import (  # fmt: skip
        session_requires_confirmation,
        session_uses_server_read_checks,
    )

    require_confirmation = session_requires_confirmation()
    server_read_checks = session_uses_server_read_checks()
    if use_acp and parent_tool_allowlist is not None:
        raise ValueError(
            "ACP cannot enforce the parent tool allowlist; use thread or subprocess mode."
        )
    if use_acp and parent_allow_hosts is not None:
        raise ValueError(
            "ACP cannot enforce the parent host allowlist; use thread or subprocess mode."
        )
    tools_arg = (
        _exec._capture_subprocess_tools(profile, parent_tool_allowlist)
        if use_subprocess and not use_acp
        else None
    )

    # Preserve the pre-isolation workspace so clarification replies can recreate
    # isolation even when the original workspace was not a Git repository.
    base_workdir = workspace

    # Set up worktree isolation if requested
    worktree_path: Path | None = None
    repo_path: Path | None = None
    if isolated:
        from ...util.git_worktree import create_worktree, get_git_root

        repo_path = get_git_root(workspace)
        if repo_path:
            try:
                worktree_path = create_worktree(
                    repo_path,
                    branch_name=f"subagent-{agent_id}-{uuid.uuid4().hex[:8]}",
                )
                workspace = worktree_path
                logger.info(
                    f"Subagent {agent_id} isolated in worktree: {worktree_path}"
                )
            except Exception as e:
                logger.warning(
                    f"Failed to create worktree for {agent_id}, "
                    f"falling back to temp dir: {e}"
                )
                import tempfile

                worktree_path = Path(tempfile.mkdtemp(prefix=f"subagent-{agent_id}-"))
                workspace = worktree_path
                repo_path = None  # The fallback is not a Git worktree.
        else:
            import tempfile

            worktree_path = Path(tempfile.mkdtemp(prefix=f"subagent-{agent_id}-"))
            workspace = worktree_path
            logger.info(
                f"Not in a git repo, using temp dir for {agent_id}: {worktree_path}"
            )

    if redact_secrets and (use_acp or use_subprocess):
        exec_mode = "ACP" if use_acp else "subprocess"
        logger.debug(
            f"Subagent {agent_id}: 'redact_secrets=True' has no effect in {exec_mode} mode "
            "(only thread-mode subagents inherit workspace context from the parent process)"
        )

    if use_acp:
        # ACP mode: multi-harness support via Agent Client Protocol
        if use_subprocess:
            logger.warning(
                f"Subagent {agent_id}: both 'use_acp' and 'use_subprocess' are set; "
                "'use_subprocess' is ignored (ACP mode takes precedence)"
            )
        logger.info(f"Starting subagent {agent_id} in ACP mode (command={acp_command})")
        if profile:
            logger.info(f"  with profile: {profile}")
        # Warn about parameters not forwarded to ACP agent
        if model:
            logger.warning(
                f"Subagent {agent_id}: 'model' is not forwarded to ACP agent (ignored)"
            )
        if output_schema is not None:
            logger.warning(
                f"Subagent {agent_id}: 'output_schema' is not supported in ACP mode (ignored)"
            )
        if context_mode != "full":
            logger.warning(
                f"Subagent {agent_id}: 'context_mode={context_mode!r}' is not supported in ACP mode (ignored)"
            )
        if context_include:
            logger.warning(
                f"Subagent {agent_id}: 'context_include' is not supported in ACP mode (ignored)"
            )
        if context_turns is not None:
            logger.warning(
                "context_turns=%d set but ACP mode does not forward parent context; "
                "parameter is ignored",
                context_turns,
            )
        if context_window is not None:
            logger.warning(
                f"Subagent {agent_id}: 'context_window={context_window}' is not "
                "supported in ACP mode (ignored)"
            )
        if reasoning_effort is not None:
            logger.warning(
                f"Subagent {agent_id}: 'reasoning_effort' is not supported in ACP mode (ignored)"
            )

        # The run this thread executes. Agent IDs are only unique within one
        # conversation, so a lookup by agent_id can find another conversation's
        # concurrent run (gptme/gptme#4990).
        _own_acp_run: list[Subagent] = []

        def run_acp_subagent():
            # Bind retry generation at thread birth so test-teardown interrupts
            # abort backoffs even for LLM calls that start after teardown.
            bind_thread_generation()
            _sem = get_slot_sem()
            _sem.acquire()
            try:
                own_run = _own_acp_run[0]
                if (
                    own_run.cancel_event.is_set()
                    or own_run._cached_result() is not None
                ):
                    logger.info(f"Skipping cancelled queued ACP subagent {agent_id}")
                    _exec._cleanup_isolation(own_run)
                    return

                import asyncio

                try:
                    turn = asyncio.run(_run_acp_turn(own_run, workspace, prompt))
                    result = ReturnType(
                        turn.status, turn.result, **own_run._read_usage()
                    )
                    if not set_subagent_result_if_absent(
                        agent_id, result, attempt=own_run
                    ):
                        return
                    notify_completion(
                        agent_id,
                        result.status,
                        _exec._summarize_result(result, max_chars=2000),
                        parent_logdir=parent_logdir,
                        parent_branch=parent_branch,
                        run=own_run,
                    )
                except Exception as e:
                    logger.error(f"ACP subagent {agent_id} failed: {e}", exc_info=True)
                    if not set_subagent_result_if_absent(
                        agent_id,
                        ended_now("failure", str(e), own_run.started_at),
                        attempt=own_run,
                    ):
                        return
                    notify_completion(
                        agent_id,
                        "failure",
                        f"ACP error: {e}",
                        parent_logdir=parent_logdir,
                        parent_branch=parent_branch,
                        run=own_run,
                    )
                finally:
                    # ACP always caches a result above before reaching this
                    # cleanup, so patch the already-stored result with any
                    # preserved branch (mirrors the thread-mode fallback).
                    preserved_branch = _exec._cleanup_isolation(own_run)
                    if preserved_branch:
                        update_subagent_result_with_branch(
                            agent_id,
                            preserved_branch,
                            has_output_schema=bool(own_run.output_schema),
                            attempt=own_run,
                        )
            finally:
                release_thread()
                _sem.release()

        t = threading.Thread(target=run_acp_subagent, daemon=True)

        sa = Subagent(
            agent_id=agent_id,
            prompt=prompt,
            thread=t,
            logdir=logdir,
            model=model_name,
            context_mode=context_mode,
            context_include=context_include,
            profile=profile,
            output_schema=output_schema,
            use_acp=True,
            process=None,
            execution_mode="acp",
            acp_command=acp_command,
            workdir=workspace,
            base_workdir=base_workdir,
            isolated=bool(isolated),
            isolation_mode=isolation,
            worktree_path=worktree_path,
            repo_path=repo_path,
            retain_worktree=retain_worktree,
            retention_deadline=retention_deadline,
            role=role,
            max_time=max_time,
            context_turns=context_turns,
            parent_logdir=parent_logdir,
            parent_branch=parent_branch,
        )
        _own_acp_run.append(sa)
        # Append sa before starting the thread so listings see it immediately.
        with _subagents_lock:
            _subagents.append(sa)
            with _subagent_results_lock:
                _subagent_results.pop(agent_id, None)
        persist_subagent_meta(sa)
        t.start()

    elif use_subprocess:
        # Subprocess mode: better output isolation, gated by the concurrency semaphore.
        # A launcher thread acquires the slot before starting the OS process so that
        # excess agents queue (rather than all starting at once).
        logger.info(f"Starting subagent {agent_id} in subprocess mode")
        if context_turns is not None:
            logger.warning(
                "context_turns=%d set but subprocess mode does not forward parent context; "
                "parameter is ignored",
                context_turns,
            )
        if context_mode == "fork":
            logger.warning(
                "context_mode='fork' set but subprocess mode does not forward parent "
                "context; parameter is ignored"
            )
        if profile:
            logger.info(f"  with profile: {profile}")
        # Convert output_schema for the subprocess launcher.
        # The CLI --output-schema flag only accepts "module:ClassName" format,
        # so all schemas (Pydantic, plain-dict, annotated) are passed via
        # output_schema_dict and injected into the prompt instead.
        output_schema_str = None
        output_schema_dict = None
        if output_schema is not None:
            if hasattr(output_schema, "model_json_schema"):
                # Pydantic model: extract JSON Schema and inject via prompt,
                # not via --output-schema (which expects module:ClassName).
                output_schema_dict = output_schema.model_json_schema()
            elif isinstance(output_schema, dict):
                from .hooks import _dict_to_jsonschema

                output_schema_dict = _dict_to_jsonschema(output_schema)
            elif hasattr(output_schema, "__annotations__"):
                output_schema_dict = {"type": "object"}

        # Tool selection was captured before allocating isolation above.
        def _launch_subprocess():
            _sem = get_slot_sem()
            _sem.acquire()
            try:
                skip_launch = (
                    sa.cancel_event.is_set() or sa._cached_result() is not None
                )
                launch_ready = threading.Event()
                with sa._cancel_lock:
                    skip_launch = skip_launch or sa.cancel_event.is_set()
                    if not skip_launch:
                        object.__setattr__(sa, "_launch_ready", launch_ready)
                if skip_launch:
                    logger.info(
                        f"Skipping cancelled queued subprocess subagent {agent_id}"
                    )
                    _exec._cleanup_isolation(sa)
                    return
                try:
                    process = _exec._run_subagent_subprocess(
                        require_confirmation=require_confirmation,
                        server_read_checks=server_read_checks,
                        tools_arg=tools_arg,
                        parent_tool_allowlist=parent_tool_allowlist,
                        parent_allow_hosts=parent_allow_hosts,
                        prompt=prompt,
                        logdir=logdir,
                        model=model_name,
                        workspace=workspace,
                        context_mode=context_mode,
                        context_include=context_include,
                        output_schema=output_schema_str,
                        output_schema_dict=output_schema_dict,
                        # A schema needs a `complete` call, not a text answer.
                        stop_on_answer=output_schema is None,
                        profile=profile,
                        reasoning_effort=reasoning_effort,
                        context_window=context_window,
                    )
                except BaseException:
                    # No handle will be published. Do not keep shutdown waiting
                    # on result persistence or isolation cleanup.
                    sa._pipeline_reap_done.set()
                    launch_ready.set()
                    raise
                # Subagent is a frozen dataclass; install the live process on the
                # pre-registered object so queued agents become inspectable once
                # they leave the semaphore.
                _publish_process(sa, process, launch_ready)
                # Monitor blocks until the process finishes (slot stays acquired)
                _exec._monitor_subprocess(sa)
            except Exception as e:
                logger.error(
                    f"Subagent {agent_id} subprocess failed: {e}", exc_info=True
                )
                # attempt=sa: another conversation may hold this ID by now
                # (gptme/gptme#4990); the failure must stay on this run.
                if set_subagent_result_if_absent(
                    agent_id, ended_now("failure", str(e), sa.started_at), attempt=sa
                ):
                    notify_completion(
                        agent_id,
                        "failure",
                        f"Subprocess failed: {e}",
                        parent_logdir=sa.parent_logdir,
                        parent_branch=sa.parent_branch,
                        run=sa,
                    )
                _exec._cleanup_isolation(sa)
            finally:
                # Mark the prompt queue as closed: the subprocess has exited (or
                # never started). Any steer attempt after this point would write
                # to a queue that no process will drain. Set before _sem.release()
                # so subagent_steer() can detect this via prompt_queue_closed
                # even during the narrow window between process exit and result
                # caching.
                sa.prompt_queue_closed.set()
                # Drain any steer messages that arrived after the last STEP_PRE fired
                # but before the subprocess exited. They were not deliverable mid-turn;
                # warn so the orchestrator knows the guidance was not seen.
                try:
                    from ...prompt_queue import drain_steer_prompts  # fmt: skip

                    stranded = drain_steer_prompts(sa.logdir)
                    if stranded:
                        logger.warning(
                            "Subagent '%s' exited with %d stranded steer message(s) "
                            "never delivered (arrived after final STEP_PRE checkpoint): %s",
                            agent_id,
                            len(stranded),
                            [m.content[:60] for m in stranded],
                        )
                except Exception:
                    pass
                _sem.release()

        launcher = threading.Thread(target=_launch_subprocess, daemon=True)

        # Pre-register with launcher thread so status/wait/cancel work while queued.
        # process=None here; is_running() falls through to thread.is_alive().
        sa = Subagent(
            agent_id=agent_id,
            prompt=prompt,
            thread=launcher,
            logdir=logdir,
            model=model_name,
            context_mode=context_mode,
            context_include=context_include,
            profile=profile,
            output_schema=output_schema,
            process=None,
            execution_mode="subprocess",
            parent_tool_allowlist=parent_tool_allowlist,
            parent_allow_hosts=parent_allow_hosts,
            workdir=workspace,
            base_workdir=base_workdir,
            isolated=bool(isolated),
            isolation_mode=isolation,
            worktree_path=worktree_path,
            repo_path=repo_path,
            retain_worktree=retain_worktree,
            retention_deadline=retention_deadline,
            timeout=timeout,
            role=role,
            max_time=max_time,
            context_window=context_window,
            context_turns=context_turns,
            reasoning_effort=reasoning_effort,
            parent_logdir=parent_logdir,
            parent_branch=parent_branch,
        )
        with _subagents_lock:
            _subagents.append(sa)
            with _subagent_results_lock:
                _subagent_results.pop(agent_id, None)
        persist_subagent_meta(sa)
        if register := _pipeline_subprocess_registration.get():
            register(sa)
        launcher.start()
    else:
        # Thread mode: original behavior, gated by the concurrency semaphore.
        # The semaphore is acquired before starting LLM work and released in
        # finally so excess agents queue until a slot opens.
        #
        # Pre-create the event so run_subagent captures it directly (no lock+lookup
        # window between _create_subagent_thread returning and finding sa to set it).
        _pqc = threading.Event()
        # Capture launch time for deadline-aware LLM timeout (≈ sa.started_at,
        # set within the same millisecond just before sa = Subagent() is created).
        _subagent_launch_time = time.time()

        # The run this thread executes. Agent IDs are only unique within one
        # conversation, so a lookup by agent_id can find another conversation's
        # concurrent run (gptme/gptme#4990).
        _own_run: list[Subagent] = []

        fork_tool_schema = (
            _exec._capture_fork_tool_schema(model_name) if fork_messages else None
        )

        # The operator boundary was captured before allocating isolation above.
        def run_subagent():
            # Bind retry generation at thread birth so test-teardown interrupts
            # abort backoffs even for LLM calls that start after teardown.
            bind_thread_generation()
            bind_thread_request_cancel()
            _sem = get_slot_sem()
            _sem.acquire()
            try:
                own_run = _own_run[0]
                if (
                    own_run.cancel_event.is_set()
                    or own_run._cached_result() is not None
                ):
                    logger.info(f"Skipping cancelled queued thread subagent {agent_id}")
                    sa = _own_run[0] if _own_run else None
                    if sa:
                        _exec._cleanup_isolation(sa)
                    return
                try:
                    _exec._create_subagent_thread(
                        require_confirmation=require_confirmation,
                        server_read_checks=server_read_checks,
                        parent_tool_allowlist=parent_tool_allowlist,
                        parent_allow_hosts=parent_allow_hosts,
                        prompt=prompt,
                        logdir=logdir,
                        model=model_name,
                        context_mode=context_mode,
                        context_include=context_include,
                        workspace=workspace,
                        target="parent",
                        output_schema=output_schema,
                        profile_name=profile,
                        agent_id=agent_id,
                        redact_secrets=redact_secrets,
                        context_window=context_window,
                        parent_messages=parent_messages,
                        fork_messages=fork_messages,
                        fork_tool_schema=fork_tool_schema,
                        reasoning_effort=reasoning_effort,
                        prompt_queue_closed=_pqc,
                        max_time=max_time,
                        started_at=_subagent_launch_time,
                    )
                except RequestAborted:
                    return
                except Exception as e:
                    from ...llm.credential_errors import error_text

                    # If subagent creation fails, notify with error status
                    logger.error(
                        f"Subagent {agent_id} failed during execution: {error_text(e)}"
                    )
                    cached = set_subagent_result_if_absent(
                        agent_id,
                        ended_now("failure", error_text(e), _subagent_launch_time),
                        attempt=_own_run[0] if _own_run else None,
                    )
                    # Preserve the location even when timeout/cancel won the cache
                    # race. Cleanup must run before notifying callers of failure.
                    sa = _own_run[0] if _own_run else None
                    preserved = _exec._cleanup_isolation(sa) if sa else None
                    if preserved and sa:
                        update_subagent_result_with_branch(
                            agent_id,
                            preserved,
                            has_output_schema=bool(sa.output_schema),
                            attempt=sa,
                        )
                    if not cached:
                        return
                    try:
                        notice = preserved_notice(preserved) if preserved else ""
                        notify_completion(
                            agent_id,
                            "failure",
                            f"Execution failed: {error_text(e)}{notice}",
                            parent_logdir=parent_logdir,
                            parent_branch=parent_branch,
                            run=sa,
                        )
                    except Exception as notify_err:
                        logger.warning(f"Failed to notify subagent error: {notify_err}")
                    return

                # Notify via hook system when complete (only if successful)
                sa = _own_run[0] if _own_run else None
                if sa:
                    # prompt_queue_closed is already set inside _create_subagent_thread
                    # (right after chat() returns, before this thread gets the lock).
                    # Use _read_log() instead of status(): the thread is still alive here,
                    # so status() would return "running" and poison the result cache.
                    result = sa._read_log()
                    # Clean up isolation first so preserved branch name can be
                    # included in the result returned to callers.
                    preserved_branch = _exec._cleanup_isolation(sa)
                    # Skip appending human-readable branch text when output_schema
                    # is set — the result string is JSON that callers parse, and
                    # appending text after it would break that parse.
                    if (
                        preserved_branch
                        and isinstance(result.result, str)
                        and not sa.output_schema
                    ):
                        result = replace(
                            result,
                            result=f"{result.result}{preserved_notice(preserved_branch)}",
                        )
                    if not set_subagent_result_if_absent(agent_id, result, attempt=sa):
                        # Timeout/cancel won the cache race. Cleanup already ran above.
                        # Patch the stored result with branch info so callers can find it.
                        if preserved_branch:
                            update_subagent_result_with_branch(
                                agent_id,
                                preserved_branch,
                                has_output_schema=bool(sa.output_schema),
                                attempt=sa,
                            )
                        return
                    try:
                        summary = _exec._summarize_result(result, max_chars=2000)
                        notify_completion(
                            agent_id,
                            result.status,
                            summary,
                            parent_logdir=sa.parent_logdir,
                            parent_branch=sa.parent_branch,
                            run=sa,
                        )
                    except Exception as e:
                        logger.warning(f"Failed to notify subagent completion: {e}")
            finally:
                release_thread_request_cancel()
                release_thread()
                _sem.release()

        # Create thread (don't start yet)
        t = threading.Thread(
            target=run_subagent,
            daemon=True,
        )

        # Register Subagent BEFORE starting thread to avoid race condition:
        # run_subagent closure looks up agent_id in _subagents, which would
        # return None if the thread runs before _subagents.append(sa).
        # Pass the pre-created _pqc event so sa.prompt_queue_closed and the event
        # captured by run_subagent are the same object.
        sa = Subagent(
            agent_id=agent_id,
            prompt=prompt,
            thread=t,
            logdir=logdir,
            model=model_name,
            context_mode=context_mode,
            context_include=context_include,
            profile=profile,
            output_schema=output_schema,
            process=None,
            execution_mode="thread",
            parent_tool_allowlist=parent_tool_allowlist,
            parent_allow_hosts=parent_allow_hosts,
            workdir=workspace,
            base_workdir=base_workdir,
            isolated=bool(isolated),
            isolation_mode=isolation,
            worktree_path=worktree_path,
            repo_path=repo_path,
            retain_worktree=retain_worktree,
            retention_deadline=retention_deadline,
            role=role,
            redact_secrets=redact_secrets,
            context_window=context_window,
            max_time=max_time,
            context_turns=context_turns,
            reasoning_effort=reasoning_effort,
            parent_logdir=parent_logdir,
            parent_branch=parent_branch,
            prompt_queue_closed=_pqc,
            fork_message_count=len(fork_messages) if fork_messages is not None else 0,
            fork_tool_schema=fork_tool_schema,
        )
        _own_run.append(sa)
        register_thread_request_cancel(t)
        with _subagents_lock:
            _subagents.append(sa)
            with _subagent_results_lock:
                _subagent_results.pop(agent_id, None)
        persist_subagent_meta(sa)
        t.start()

    # Launch max_time watchdog after all execution paths have registered the subagent.
    # The watchdog fires _timeout_subagent() after max_time seconds, which marks
    # a timeout result and delivers a notification via the LOOP_CONTINUE hook.
    if max_time is not None:
        _timer = threading.Timer(
            max_time, _timeout_subagent, args=(agent_id, max_time, sa)
        )
        _timer.daemon = True
        _timer.start()

    play_tool_sound("dispatch")
    return sa


def _public_subagent(fn: Callable[_P, Subagent | None]) -> Callable[_P, None]:
    """Preserve the typed parameters without exposing the attempt handle."""

    # Both inspect.signature and __annotations__ are used by tool registration
    # and prompt formatting. Keep the public name rather than "_spawn_subagent".
    @functools.wraps(fn, assigned=("__module__", "__doc__", "__annotations__"))
    def subagent(*args: _P.args, **kwargs: _P.kwargs) -> None:
        fn(*args, **kwargs)

    subagent.__qualname__ = subagent.__name__
    return subagent


subagent = _public_subagent(_spawn_subagent)


def _publish_process(
    sa: Subagent, process: subprocess.Popen, ready: threading.Event | None = None
) -> None:
    """Make a launched process visible, or end it if ``sa`` was cancelled meanwhile."""
    with sa._cancel_lock:
        object.__setattr__(sa, "process", process)
        cancelled = sa.cancel_event.is_set()
        if cancelled:
            object.__setattr__(sa, "_reap_started", True)
        if ready is not None:
            ready.set()
    if cancelled:
        _exec._reap_pipeline_subprocess(sa, process)


def _timeout_subagent(
    agent_id: str, max_time: float, expected_run: Subagent | None = None
) -> None:
    """Internal: auto-cancel a subagent that exceeded its max_time wall-clock budget.

    Called by the watchdog timer launched in subagent(). Uses set_subagent_result_if_absent
    so a subagent that already completed normally is not affected (the race is handled
    atomically). ``expected_run`` prevents a stale timer from timing out a later run that
    reused the same agent ID.
    """
    with _subagents_lock:
        if expected_run is not None:
            # Not a lookup by agent_id: another conversation may run the same
            # ID concurrently (gptme/gptme#4990).
            registered = any(s is expected_run for s in _subagents)
            sa = expected_run if registered else None
        else:
            sa = next((s for s in _subagents if s.agent_id == agent_id), None)

    if sa is None:
        return  # Agent ID now belongs to another run
    if not sa.is_running():
        return  # Already finished normally before the timer fired

    timeout_result = ReturnType(
        "timeout",
        f"Auto-cancelled after {max_time}s (max_time exceeded)",
        duration_s=max(0.0, time.time() - sa.started_at),
    )
    if not set_subagent_result_if_absent(agent_id, timeout_result, attempt=sa):
        return  # Another result was set concurrently (subagent finished at the same time)

    process = None
    if sa.execution_mode == "subprocess":
        # Same handshake as a cancel: without a process yet, the launcher sees the
        # event and doesn't start one, or ends the one it is starting.
        with sa._cancel_lock:
            process = sa.process
            if process is None:
                sa.cancel_event.set()
    if process is not None:
        _exec._terminate_subprocess(process, sa.logdir / _exec._SHELL_PGIDS_FILENAME)
        logger.info(
            f"Subagent '{agent_id}' subprocess killed after {max_time}s (max_time)."
        )
    elif sa.execution_mode == "thread":
        if sa.thread is not None:
            stop_worker_tool(sa.thread)
            abort_thread(sa.thread)
        logger.info(
            "Subagent '%s' timed out after %ss; stopping its tool or provider read.",
            agent_id,
            max_time,
        )

    notify_completion(
        agent_id,
        "timeout",
        f"Timed out after {max_time}s",
        parent_logdir=sa.parent_logdir,
        parent_branch=sa.parent_branch,
        run=sa,
    )
    if sa.execution_mode == "thread":
        stop_subagents_of(sa, "Its parent sub-agent timed out")


def subagent_cancel(agent_id: str) -> str:
    """Cancel a running subagent.

    For subprocess-mode subagents, writes a cancel op to ``logdir/control.jsonl``
    so the agent's cooperative checkpoint can exit cleanly before SIGTERM arrives,
    then sends SIGTERM (and SIGKILL after 5s) as escalation.

    For thread-mode subagents, writes the cancel op and marks the result cache.
    The tool it is running is stopped, as Ctrl+C does, along with the command it
    started. A non-streaming read on that worker's private HTTP client is
    aborted once its socket is registered, so a call blocked before response
    headers can raise and the worker can exit. The shared provider client is
    not closed. A call that has not reached the provider
    stops at the cancel flag or its next STEP_PRE checkpoint. A user-supplied
    transport is not replaced, and a connect that has not exposed a socket yet
    is not aborted.

    ACP-mode subagents keep today's cache-mark-only behavior (no control file).

    Args:
        agent_id: The subagent to cancel

    Returns:
        A human-readable status message
    """
    from ..base import get_current_tool_use

    # Session teardown also calls this function. Only an explicit tool call
    # should play the cancellation cue.
    return _cancel_subagent(agent_id, _play_cue=get_current_tool_use() is not None)


def _cancel_pipeline_attempt(sa: Subagent) -> str:
    """Stop the owned run even if its ID now names a different attempt."""
    if not sa.cancel_event.is_set() and not sa.is_running():
        return f"Subagent '{sa.agent_id}' is not running (already finished)."

    # The launcher may already own the reap if it published after the request.
    # Claim the handle under the same (attempt-local) lock as publication.
    with sa._cancel_lock:
        sa.cancel_event.set()
        process = None if sa._reap_started else sa.process
        if process is not None:
            object.__setattr__(sa, "_reap_started", True)

    # The shared slot is best effort: a replacement owns it after handoff.
    # A persistence failure must not prevent shutdown of the captured child.
    try:
        cancelled = set_subagent_result_if_absent(
            sa.agent_id,
            ended_now("cancelled", "Cancelled by orchestrator", sa.started_at),
            attempt=sa,
        )
    finally:
        if sa.execution_mode == "subprocess" and process is not None:
            _exec._reap_pipeline_subprocess(sa, process)
    if sa.execution_mode == "thread" and cancelled:
        if sa.thread is not None:
            stop_worker_tool(sa.thread)
        with _subagents_lock:
            current = next(
                (s for s in reversed(_subagents) if s.agent_id == sa.agent_id), None
            )
            if current is sa:
                try:
                    append_control_op(sa.logdir, "cancel", agent_id=sa.agent_id)
                except OSError:
                    # The attempt's checkpoint already observes cancel_event.
                    logger.debug("Could not queue cancel for '%s'", sa.agent_id)
        stop_subagents_of(sa, "Cancelled by orchestrator")
    return f"Subagent '{sa.agent_id}' marked cancelled."


def _cancel_subagent(
    agent_id: str, *, _attempt: Subagent | None = None, _play_cue: bool = False
) -> str:
    if _attempt is not None:
        if _attempt.agent_id != agent_id:
            raise ValueError(f"Subagent with ID {agent_id} not found.")
        return _cancel_pipeline_attempt(_attempt)
    sa = _find_subagent(agent_id, control=True)

    if sa is None:
        raise ValueError(f"Subagent with ID {agent_id} not found.")
    return _cancel_run(sa, _play_cue=_play_cue)


def _cancel_run(
    sa: Subagent, *, reason: str = "Cancelled by orchestrator", _play_cue: bool = False
) -> str:
    """Cancel this run, which the caller has looked up."""
    from ...util.sound import play_tool_sound

    agent_id = sa.agent_id
    if not sa.is_running():
        return f"Subagent '{agent_id}' is not running (already finished)."

    cancelled_result = ended_now("cancelled", reason, sa.started_at)

    process = None
    launching = False
    cached: bool | None = None
    if sa.execution_mode == "subprocess":
        # Cache the result before the event is visible: a launcher that sees the
        # event ends the process at once, and its monitor must not cache first.
        cached = set_subagent_result_if_absent(agent_id, cancelled_result, attempt=sa)
        # _publish_process() sets the process and reads the event under this lock:
        # either we get the process here, or the launcher ends it.
        with sa._cancel_lock:
            process = sa.process
            if process is None:
                sa.cancel_event.set()
                # Set under this lock once the launcher has begun, so a run still
                # in the queue (skipped by its launcher) is not waited for.
                launching = sa._launch_ready is not None
    if process is not None:
        # Mark result BEFORE writing the control file so the cooperative checkpoint
        # can never observe the cancel op without a "cancelled" result already in
        # the cache — preventing a race where the hook's set_subagent_result_if_absent
        # would win with the wrong status.
        if not cached:
            if sa._reap_started:
                # A pipeline cancel is still ending the process; a caller that
                # waits for it to be gone (a headless Stop) must wait too.
                sa._pipeline_reap_done.wait(10)
            return f"Subagent '{agent_id}' already finished before cancellation."
        with _subagents_lock:
            current = next(
                (s for s in reversed(_subagents) if s.logdir == sa.logdir), None
            )
            if current is not sa:
                return f"Subagent '{agent_id}' changed before cancellation."
            try:
                append_control_op(sa.logdir, "cancel", agent_id=agent_id)
            except OSError as e:
                logger.warning(
                    "Failed to write cancel control op for '%s': %s", agent_id, e
                )
        # Reap outside the registry lock so independent children stop in parallel.
        # This reaper fences shared shell PGIDs with the writer lease and attempt
        # metadata, so a continuation's shell groups cannot be killed by this run.
        # A pipeline cancel may have claimed the same handle: one of us reaps it,
        # and the other waits, as a caller relies on the process being gone.
        with sa._cancel_lock:
            claimed = not sa._reap_started
            object.__setattr__(sa, "_reap_started", True)
        if claimed:
            _exec._reap_pipeline_subprocess(sa, process)
        else:
            sa._pipeline_reap_done.wait(10)
        logger.info(f"Subagent '{agent_id}' subprocess terminated.")
        if _play_cue:
            play_tool_sound("cancel")
        return f"Subagent '{agent_id}' cancelled."
    if sa.execution_mode == "thread":
        # Thread mode: mark result BEFORE writing the control file (same race fix).
        # Then stop its running tool, or abort a registered non-streaming read,
        # so the worker can exit. A call that has not reached the provider still
        # stops at STEP_PRE. This does not close the shared client.
        if not set_subagent_result_if_absent(agent_id, cancelled_result, attempt=sa):
            return f"Subagent '{agent_id}' already finished before cancellation."
        # Serialize the enqueue with continuation's queue cleanup/publication.
        # Result persistence above can yield after the old child has stopped.
        with _subagents_lock:
            current = next(
                (s for s in reversed(_subagents) if s.logdir == sa.logdir), None
            )
            if current is not sa:
                return f"Subagent '{agent_id}' changed before cancellation."
            try:
                append_control_op(sa.logdir, "cancel", agent_id=agent_id)
            except OSError as e:
                logger.warning(
                    "Failed to write cancel control op for '%s': %s — "
                    "falling back to in-memory cancel_event",
                    agent_id,
                    e,
                )
                # Control file is unavailable; signal the thread in-memory so the
                # STEP_PRE checkpoint hook can still stop it at its next step.
                sa.cancel_event.set()
        if sa.thread is not None:
            stop_worker_tool(sa.thread)
            abort_thread(sa.thread)
        stop_subagents_of(sa, reason)
        logger.info(
            "Subagent '%s' marked cancelled; stopping its tool or provider read.",
            agent_id,
        )
        if _play_cue:
            play_tool_sound("cancel")
        return (
            f"Subagent '{agent_id}' marked as cancelled. "
            "Its running command or non-streaming provider read is stopped."
        )
    # ACP mode: threads cannot be stopped; keep cache-mark-only behavior.
    # A subprocess that has not started yet is ended by its launcher.
    if cached is None:
        cached = set_subagent_result_if_absent(agent_id, cancelled_result, attempt=sa)
    if launching:
        # The launcher ends the process it is starting once it has published it.
        # A caller that waits for the process to be gone (a headless Stop) needs
        # that done before it returns, whoever cached the result.
        sa._pipeline_reap_done.wait(10)
    if not cached:
        return f"Subagent '{agent_id}' already finished before cancellation."
    logger.info(
        f"Subagent '{agent_id}' (ACP) marked cancelled (no cooperative checkpoint)."
    )
    if _play_cue:
        play_tool_sound("cancel")
    return (
        f"Subagent '{agent_id}' marked as cancelled. "
        "The background thread will stop at its next step boundary."
    )


def subagent_release(agent_id: str, *, force: bool = False) -> dict:
    """Explicitly release and GC a retained isolated workspace.

    Only valid for subagents launched with ``retain_worktree=True``.  After
    the subagent finishes, its worktree stays alive until this function is
    called (or the retention_deadline expires and the caller GCs manually).

    Safety rules (enforced unless ``force=True``): the writer must have
    stopped (``is_running()`` is False), and the worktree must not contain
    uncommitted or unpublished changes.  When changes are present the
    worktree is left untouched and the caller receives a
    ``"cleanup_required"`` result so it can publish or discard first.

    Args:
        agent_id: The subagent whose workspace to release.
        force: Skip the dirty-check and delete unconditionally.
            Use with care — this may discard unpublished work.

    Returns:
        A dict with ``status`` (``"released"`` or ``"cleanup_required"``),
        plus ``path`` and ``owner`` when cleanup_required.  When a dirty
        worktree is force-released with a preserved branch, the dict also
        contains ``preserved`` with the branch name.

    Raises:
        ValueError: If the subagent is not found, still running, or was not
            launched with ``retain_worktree=True``.
    """
    sa = _find_subagent(agent_id, control=True)
    if sa is None:
        raise ValueError(f"Subagent {agent_id!r} not found.")
    if not sa.retain_worktree:
        raise ValueError(
            f"Subagent '{agent_id}' was not launched with retain_worktree=True."
        )

    # Hold the registry lock while re-checking liveness so we don't race with
    # a concurrent subagent_continue() in this process that could start a new
    # writer between the is_running() check and the directory removal.
    with _subagents_lock:
        current = next(
            (s for s in reversed(_subagents) if s.agent_id == agent_id), None
        )
        if current is not sa:
            raise ValueError(
                f"Subagent '{agent_id}' changed while release was starting "
                "(a continuation may have restarted it)."
            )
        if sa.is_running():
            raise ValueError(
                f"Subagent '{agent_id}' is still running. Wait for it to finish first."
            )

    # Another parent process may be resuming (or still running) this
    # conversation: in-process liveness cannot see it. Take the same
    # cross-process writer lease subagent_continue() uses and hold it until the
    # workspace is gone, so a concurrent continuation is refused instead of
    # running inside a directory that is being deleted.
    writer_lease = None
    if sa.execution_mode == "subprocess":
        try:
            writer_lease = _exec.acquire_writer_lease(sa.logdir)
        except BlockingIOError:
            raise ValueError(
                f"Subagent '{agent_id}' is still running (writer lease held). "
                "Wait for it to finish first."
            ) from None
    try:
        return _release_retained_workspace(sa, force=force)
    finally:
        if writer_lease is not None:
            writer_lease.close()


def _release_retained_workspace(sa: Subagent, *, force: bool) -> dict:
    """Delete (or refuse to delete) a retained workspace. Caller holds the writer lease."""
    agent_id = sa.agent_id
    worktree_path = sa.worktree_path
    if worktree_path is None or not worktree_path.exists():
        # Already gone — idempotent success.
        return {"status": "released", "path": None}

    discarded_uncommitted = False
    if not force:
        # Non-git temp dirs have no branch; git status returns non-zero inside
        # them, making worktree_is_clean always return False.  Use a direct
        # filesystem emptiness check for those: an empty dir is clean, any
        # file means the caller should inspect before deleting.
        if sa.repo_path is None:
            try:
                is_clean = not any(worktree_path.iterdir())
            except OSError:
                is_clean = False
        else:
            from ...util.git_worktree import worktree_is_clean

            try:
                is_clean = worktree_is_clean(worktree_path)
            except Exception:
                is_clean = False

        if not is_clean:
            return {
                "status": "cleanup_required",
                "path": str(worktree_path),
                "owner": agent_id,
                "reason": (
                    "worktree has uncommitted changes or an unpushed branch. "
                    "Publish or discard the work, then call subagent_release() "
                    "again, or pass force=True to delete unconditionally."
                ),
            }
    elif sa.repo_path is None:
        try:
            discarded_uncommitted = any(worktree_path.iterdir())
        except OSError:
            discarded_uncommitted = True
    else:
        from ...util.git_worktree import has_uncommitted_changes

        discarded_uncommitted = has_uncommitted_changes(worktree_path)

    path_str = str(worktree_path)
    preserved = _exec._cleanup_isolation_forced(sa)
    logger.info(f"Subagent {agent_id!r}: retained workspace released at {path_str}")
    result: dict = {"status": "released", "path": path_str}
    if preserved:
        result["preserved"] = preserved
    if discarded_uncommitted:
        # A preserved branch only holds committed work; say so rather than let
        # the caller believe everything survived a forced release.
        result["discarded_uncommitted"] = True
    return result


def subagent_steer(
    agent_id: str, message: str, *, expected_run: tuple[Path, float] | None = None
) -> str:
    """Inject a steering message into a running subagent's conversation.

    The message is queued via the subagent's logdir prompt-queue with a
    steer flag.  The subagent's STEP_PRE checkpoint hook drains steer-flagged
    messages at each step boundary so the very next LLM call in the same
    agentic turn sees the guidance immediately — no need to wait for the
    current tool chain to finish.  Works for thread-mode and subprocess-mode
    subagents.

    This is distinct from ``subagent_reply()``, which re-spawns a subagent that
    has *already stopped* with a ``clarification_needed`` status. Use this
    function to steer a subagent that is still actively running.

    Args:
        agent_id: The running subagent to steer.
        expected_run: Optional (resolved logdir, started_at) identity guard for
            UI selection. Rejected rather than redirected when an ID is reused.
        message: The guidance to inject. This will appear as a user turn in the
            subagent's conversation on its next loop iteration.

    Returns:
        A human-readable confirmation message.

    Raises:
        ValueError: If no subagent with ``agent_id`` is found, or if the
            subagent has already finished (use ``subagent_reply()`` for
            clarification-needed subagents).
        NotImplementedError: If the subagent is running in ACP mode, which
            does not expose a logdir channel for steering.

    Note:
        Delivery is **guaranteed for both thread-mode and subprocess-mode**
        subagents:

        - **Thread mode**: ``prompt_queue_closed`` is a Python event set inside
          the subagent thread immediately when ``chat()`` returns.
        - **Subprocess mode**: ``chat()`` writes a ``"prompt-queue-closed"``
          sentinel file to the logdir in its ``finally`` block — before the
          process exits — giving a child-side signal that closes the drain
          boundary precisely.  The parent-side ``prompt_queue_closed`` event
          (set after ``_monitor_subprocess`` returns) is a second-level catch.

        Any steer attempted after the sentinel/event is set raises
        ``ValueError``.

    Example::

        subagent("researcher", "Research Python async frameworks")
        # ... the researcher is going off-track ...
        subagent_steer("researcher", "Focus only on frameworks with >5k GitHub stars")
    """
    from ...prompt_queue import queue_prompt  # fmt: skip

    sa = _find_subagent(agent_id, control=True)

    if sa is None:
        raise ValueError(f"Subagent with ID {agent_id!r} not found.")

    if expected_run is not None and (sa.logdir, sa.started_at) != expected_run:
        raise ValueError("Selected subagent run changed; reopen the work overview.")

    if sa.execution_mode == "acp":
        raise NotImplementedError(
            f"Subagent '{agent_id}' is in ACP mode. Steering is not supported "
            "for ACP subagents — they run in a separate harness with no shared logdir channel."
        )

    def _queue_is_closed() -> bool:
        """Return True if the subagent's chat loop has finished draining.

        Both modes: chat.py writes a "prompt-queue-closed" sentinel file to
        the logdir at the actual drain boundary — right before the ``break``
        in ``_run_chat_loop`` (non-interactive exit) and right before raising
        ``SessionCompleteException`` — and again in ``chat()``'s ``finally``
        block as a safety net.  Checking this file for both thread and
        subprocess mode closes the race window between ``chat()``'s last
        drain and ``prompt_queue_closed.set()`` being called.

        Thread mode: the sentinel file is the primary, early signal.
        ``prompt_queue_closed`` is a Python event set immediately *after*
        ``chat()`` returns — slightly later than the file, so it is a
        second-level catch.

        Subprocess mode: the sentinel file is written by the child inside
        ``chat()``, before the process exits.  ``prompt_queue_closed`` is
        set by the parent launcher after the process exits — a second-level
        catch here too.

        Stale-sentinel guard: a resumed run reuses its logdir.  A sentinel
        written by a *previous* run persists on disk.  We ignore it by requiring
        the file's mtime to be no earlier than ``sa.started_at`` (seconds since
        epoch, set when the Subagent object is created at spawn time).
        """
        sentinel = sa.logdir / "prompt-queue-closed"
        sentinel_is_current = (
            sentinel.exists() and sentinel.stat().st_mtime >= sa.started_at
        )
        return sa.prompt_queue_closed.is_set() or sentinel_is_current

    # Check closed state first: sentinel file is written at the actual drain
    # boundary for both thread and subprocess modes (see _queue_is_closed).
    if _queue_is_closed():
        raise ValueError(
            f"Subagent '{agent_id}' has closed its prompt queue — "
            "its chat loop has finished and will not accept new steering messages."
        )

    pre_status = sa.status().status
    if pre_status != "running":
        raise ValueError(
            f"Subagent '{agent_id}' is not running (status: {pre_status}). "
            "Only active subagents can be steered. "
            "For clarification_needed subagents, use subagent_reply() to re-spawn them."
        )

    if expected_run is None:
        queue_prompt(sa.logdir, message, steer=True)
    else:
        # Keep selection validation and publication atomic against ID reuse.
        with _subagents_lock:
            current = next(
                (s for s in reversed(_subagents) if s.agent_id == agent_id), None
            )
            if current is not sa:
                raise ValueError(
                    "Subagent run changed before steering could be queued."
                )
            queue_prompt(sa.logdir, message, steer=True)

    # Re-check after queuing: catches the race where the subagent exits between
    # the initial check and the queue write.
    if _queue_is_closed():
        raise ValueError(
            f"Subagent '{agent_id}' closed its prompt queue while the steering message "
            "was being queued. The message will not be processed."
        )
    post_status = sa.status().status
    if post_status != "running":
        raise ValueError(
            f"Subagent '{agent_id}' exited after steering message was queued. "
            f"The message may not be processed. Status: {post_status}"
        )

    logger.info(f"Steering message queued for subagent '{agent_id}': {message[:80]!r}")
    return (
        f"Steering message queued for subagent '{agent_id}'. "
        "It will be injected at the subagent's next STEP_PRE checkpoint "
        "(before the next LLM call in the current agentic turn)."
    )


class _AcpSubagentHandler:
    """Background ACP client with no human approver or host file callbacks."""

    def __init__(self) -> None:
        self.active_session: str | None = None
        self.chunks: list[str] = []
        self.denied = False
        self._message_ended = False

    async def session_update(self, session_id: str, update: Any, **kwargs: Any) -> None:
        # gptme schedules the banner independently of the session response.
        if session_id != self.active_session or kwargs.get("gptme_session_open"):
            return
        if update.session_update == "tool_call":
            # What the agent writes after a tool call is its next message.
            self._message_ended = True
        elif (
            update.session_update == "agent_message_chunk"
            and update.content.type == "text"
        ):
            # gptme streams a reply in pieces ("gptme-stream") and sends any
            # other message, such as the step-limit notice, whole ("gptme").
            # Glued to a closing fence, the next message would break the block.
            whole = kwargs.get("source") == "gptme"
            if (
                (whole or self._message_ended)
                and self.chunks
                and not self.chunks[-1].endswith("\n")
            ):
                self.chunks.append("\n")
            self._message_ended = whole
            self.chunks.append(update.content.text)

    async def request_permission(
        self, session_id: str, options: list[Any], tool_call: Any, **kwargs: Any
    ) -> Any:
        from acp.schema import AllowedOutcome, DeniedOutcome, RequestPermissionResponse

        if session_id == self.active_session:
            self.denied = True
            # A one-time rejection lets the agent continue without this tool.
            # Never persist policy or select an ID shared with an allow option.
            ids = [option.option_id for option in options]
            for option in options:
                if option.kind == "reject_once" and ids.count(option.option_id) == 1:
                    return RequestPermissionResponse(
                        outcome=AllowedOutcome(
                            outcome="selected", option_id=option.option_id
                        )
                    )
        return RequestPermissionResponse(outcome=DeniedOutcome(outcome="cancelled"))


async def _run_acp_turn(sa: Subagent, workspace: Path, message: str) -> ReturnType:
    """Collect just this prompt's reply, excluding session banners and replay."""
    from ...acp.client import GptmeAcpClient

    handler = _AcpSubagentHandler()
    async with GptmeAcpClient(
        workspace=workspace,
        command=sa.acp_command or "gptme-acp",
        auto_confirm=False,
        env=_ACP_SUBAGENT_ENV,
        client_factory=lambda: handler,
    ) as client:
        session_id = sa.acp_session_id
        if session_id is None:
            session_id = await client.new_session(cwd=workspace)
            # Retain this attempt's session even if the prompt or teardown fails.
            object.__setattr__(sa, "acp_session_id", session_id)
            persist_subagent_meta(sa)
        else:
            await client.load_session(session_id, cwd=workspace)

        handler.active_session = session_id
        response = await client.prompt(session_id, message)

    text = "".join(handler.chunks)
    result = clarification_result_from_content(text) or ReturnType(
        "success" if response.stop_reason == "end_turn" else "failure",
        text or f"ACP stop_reason={response.stop_reason}",
    )
    if handler.denied:
        notice = (
            "ACP permission denied. Background subagents cannot approve tool requests."
        )
        # A recovered turn may return JSON for subagent_wait or a batch.
        # Keep the payload intact so the parent can still parse it.
        if result.status == "success" and text:
            logger.warning("Subagent %s: %s", sa.agent_id, notice)
        else:
            return replace(result, result=f"{notice}\n{result.result}")
    return result


def subagent_continue(
    agent_id: str,
    message: str,
    *,
    allow_cancelled: bool = False,
    expected_run: tuple[Path, float] | None = None,
) -> None:
    """Continue a finished subagent in its existing conversation.

    Thread and subprocess children append the follow-up to their original gptme
    conversation log. ACP children reload their durable ACP session before the
    prompt. Isolated children cannot be continued.

    Args:
        agent_id: The completed subagent to continue.
        message: Follow-up instruction for the child.
        expected_run: Optional (resolved logdir, started_at) identity guard.
            Continuation also checks registry identity atomically before launch.
        allow_cancelled: When True, allows continuing a subagent whose persisted
            outcome is ``cancelled``. Defaults to False so cancellation is final
            unless the caller explicitly opts in.
    """
    sa = _find_subagent(agent_id, control=True)

    if sa is None:
        raise ValueError(f"Subagent with ID {agent_id!r} not found.")
    if expected_run is not None and (sa.logdir, sa.started_at) != expected_run:
        raise ValueError("Selected subagent run changed; reopen the work overview.")
    # Cached timeout/cancel results can coexist with a thread that is still
    # unwinding. Check the execution primitive directly before allowing a second
    # writer into the same conversation.
    if sa.is_running():
        raise ValueError(
            f"Subagent '{agent_id}' is still running. Use subagent_steer() instead."
        )
    if (
        blocker := sa.continuation_blocker(allow_cancelled=allow_cancelled)
    ) is not None:
        raise ValueError(blocker)
    try:
        workspace = sa.workdir or current_workspace()
    except FileNotFoundError:
        workspace = sa.logdir.parent

    parent_tool_allowlist = _exec._intersect_tool_allowlists(
        sa.parent_tool_allowlist, get_session_allowlist()
    )
    parent_allow_hosts = _intersect_allow_hosts(
        sa.parent_allow_hosts, _exec._capture_parent_allow_hosts()
    )
    # Captured in the continuing session's context before the thread starts.
    from ...hooks.confirm import (  # fmt: skip
        session_requires_confirmation,
        session_uses_server_read_checks,
    )

    require_confirmation = session_requires_confirmation()
    server_read_checks = session_uses_server_read_checks()
    if sa.use_acp and parent_tool_allowlist is not None:
        raise ValueError(
            "ACP cannot enforce the parent tool allowlist; use thread or subprocess mode."
        )
    if sa.use_acp and parent_allow_hosts is not None:
        raise ValueError(
            "ACP cannot enforce the parent host allowlist; use thread or subprocess mode."
        )
    # Tool selection may raise; do it before taking ownership of the writer lease.
    tools_arg = (
        _exec._capture_subprocess_tools(sa.profile, parent_tool_allowlist)
        if sa.execution_mode == "subprocess"
        else None
    )

    # Take the cross-process writer lease BEFORE publishing the new attempt, so a
    # rejected parent never overwrites the active writer's durable metadata or
    # outcome. The worker owns it from here and hands it to the child.
    writer_lease = None
    if sa.execution_mode == "subprocess":
        try:
            writer_lease = _exec.acquire_writer_lease(sa.logdir)
        except BlockingIOError:
            raise ValueError(
                f"Subagent '{agent_id}' is still running (writer lease held). "
                "Use subagent_steer() instead."
            ) from None
        # The eligibility check above ran without the lease, so a concurrent
        # subagent_release() may have deleted the retained workspace since.
        # Re-check now that no release can start.
        if (
            blocker := sa.continuation_blocker(allow_cancelled=allow_cancelled)
        ) is not None:
            if writer_lease is not None:
                writer_lease.close()
            raise ValueError(blocker)

    prompt_queue_closed = threading.Event()
    start_gate = threading.Event()
    continuation_started_at = time.time()
    # Populated with `continued` after it is created; run_continuation reads it
    # after start_gate fires so the reference is always present by then.
    _continued_ref: list[Subagent] = []

    def run_continuation() -> None:
        bind_thread_generation()
        bind_thread_request_cancel()
        # The registry entry is published before cached terminal state is cleared.
        # Wait until that handoff is complete before producing a new result.
        start_gate.wait()
        sem = get_slot_sem()
        sem.acquire()
        result: ReturnType
        completion_notified = False
        try:
            try:
                if sa.execution_mode == "thread":
                    _exec._create_subagent_thread(
                        require_confirmation=require_confirmation,
                        server_read_checks=server_read_checks,
                        parent_tool_allowlist=parent_tool_allowlist,
                        parent_allow_hosts=parent_allow_hosts,
                        prompt=message,
                        logdir=sa.logdir,
                        model=sa.model,
                        context_mode=sa.context_mode,
                        context_include=sa.context_include,
                        workspace=workspace,
                        target="parent",
                        output_schema=sa.output_schema,
                        profile_name=sa.profile,
                        agent_id=agent_id,
                        redact_secrets=sa.redact_secrets,
                        context_window=sa.context_window,
                        reasoning_effort=sa.reasoning_effort,
                        prompt_queue_closed=prompt_queue_closed,
                        max_time=sa.max_time,
                        started_at=continuation_started_at,
                        resume=True,
                        fork_tool_schema=sa.fork_tool_schema,
                    )
                elif sa.execution_mode == "subprocess":
                    # Same handshake as the first launch: a Stop that catches
                    # this run before its process exists waits for it to be ended.
                    launch_ready = threading.Event()
                    this_run = _continued_ref[0]
                    with this_run._cancel_lock:
                        if this_run.cancel_event.is_set():
                            # Stopped while queued for a slot: do not start it.
                            this_run._pipeline_reap_done.set()
                            raise RequestAborted
                        object.__setattr__(this_run, "_launch_ready", launch_ready)
                    try:
                        process = _exec._run_subagent_subprocess(
                            require_confirmation=require_confirmation,
                            server_read_checks=server_read_checks,
                            tools_arg=tools_arg,
                            parent_tool_allowlist=parent_tool_allowlist,
                            parent_allow_hosts=parent_allow_hosts,
                            prompt=message,
                            logdir=sa.logdir,
                            model=sa.model,
                            workspace=workspace,
                            context_mode=sa.context_mode,
                            context_include=sa.context_include,
                            profile=sa.profile,
                            reasoning_effort=sa.reasoning_effort,
                            context_window=sa.context_window,
                            resume=True,
                            stop_on_answer=sa.output_schema is None,
                            writer_lease=writer_lease,
                        )
                    except BaseException:
                        # No handle will be published: release a waiting Stop.
                        this_run._pipeline_reap_done.set()
                        launch_ready.set()
                        raise
                    with _subagents_lock:
                        current = next(
                            (s for s in _subagents if s.agent_id == agent_id), None
                        )
                    if current is None:
                        raise RuntimeError(
                            f"Subagent '{agent_id}' disappeared during continuation."
                        )
                    # The handshake, the cancel event and the Stop that may be
                    # waiting all belong to this run, not to whichever entry the
                    # lookup above found first.
                    _publish_process(this_run, process, launch_ready)
                    _exec._monitor_subprocess(this_run)
                    completion_notified = True
                elif sa.execution_mode == "acp":
                    import asyncio

                    assert sa.acp_session_id is not None
                    result = asyncio.run(_run_acp_turn(sa, workspace, message))
                    if result.status == "failure" and result.duration_s is None:
                        result = replace(
                            result,
                            duration_s=max(0.0, time.time() - continuation_started_at),
                        )
                else:
                    raise ValueError(
                        f"Unsupported subagent execution mode: {sa.execution_mode!r}"
                    )
            except RequestAborted:
                return
            except Exception as e:
                from ...llm.credential_errors import error_text

                logger.error(
                    f"Subagent {agent_id} continuation failed: {error_text(e)}"
                )
                result = ended_now("failure", error_text(e), continuation_started_at)
            else:
                if sa.execution_mode == "thread":
                    with _subagents_lock:
                        current = next(
                            (s for s in _subagents if s.agent_id == agent_id), None
                        )
                    # This callback is still running on the continuation thread, so
                    # status() would report "running". Read the completed log directly.
                    result = (current or sa)._read_log()
                elif sa.execution_mode == "subprocess":
                    with _subagent_results_lock:
                        result = _subagent_results.get(
                            agent_id,
                            ended_now(
                                "failure",
                                "Subprocess continuation exited without a result.",
                                continuation_started_at,
                            ),
                        )

            set_subagent_result_if_absent(
                agent_id, result, attempt=_continued_ref[0] if _continued_ref else None
            )
            # Cancellation or timeout may have won while execution unwound.
            # Notify the same terminal result that status and disk expose.
            with _subagent_results_lock:
                result = _subagent_results.get(agent_id, result)
            if not completion_notified:
                notify_completion(
                    agent_id,
                    result.status,
                    _exec._summarize_result(result, max_chars=2000),
                    parent_logdir=sa.parent_logdir,
                    parent_branch=sa.parent_branch,
                    run=_continued_ref[0] if _continued_ref else None,
                )
        finally:
            if writer_lease is not None:
                writer_lease.close()  # no-op if the launcher already closed it
            prompt_queue_closed.set()
            release_thread_request_cancel()
            release_thread()
            sem.release()

    thread = threading.Thread(target=run_continuation, daemon=True)
    continued = Subagent(
        agent_id=sa.agent_id,
        prompt=sa.prompt,
        thread=thread,
        logdir=sa.logdir,
        model=sa.model,
        context_mode=sa.context_mode,
        context_include=sa.context_include,
        profile=sa.profile,
        output_schema=sa.output_schema,
        use_acp=sa.use_acp,
        acp_command=sa.acp_command,
        acp_session_id=sa.acp_session_id,
        workdir=sa.workdir,
        base_workdir=sa.base_workdir,
        execution_mode=sa.execution_mode,
        parent_tool_allowlist=parent_tool_allowlist,
        parent_allow_hosts=parent_allow_hosts,
        isolated=sa.isolated,
        isolation_mode=sa.isolation_mode,
        worktree_path=sa.worktree_path,
        repo_path=sa.repo_path,
        retain_worktree=sa.retain_worktree,
        retention_deadline=sa.retention_deadline,
        timeout=sa.timeout,
        role=sa.role,
        redact_secrets=sa.redact_secrets,
        context_window=sa.context_window,
        max_time=sa.max_time,
        started_at=continuation_started_at,
        context_turns=sa.context_turns,
        reasoning_effort=sa.reasoning_effort,
        fork_message_count=sa.fork_message_count,
        fork_tool_schema=sa.fork_tool_schema,
        parent_logdir=sa.parent_logdir,
        parent_branch=sa.parent_branch,
        prompt_queue_closed=prompt_queue_closed,
    )
    try:
        # Re-check while replacing the registry entry: two callers can otherwise
        # both observe the same terminal child and launch concurrent writers against
        # one conversation log.
        with _subagents_lock:
            current = next(
                (s for s in reversed(_subagents) if s.agent_id == agent_id), None
            )
            if current is not sa:
                raise ValueError(
                    f"Subagent '{agent_id}' changed while continuation was starting."
                )
            # The previous attempt has stopped (and, for subprocesses, we hold its
            # writer lease), so any cancel still queued in control.jsonl was
            # addressed to it and never drained. Fence it off before the new
            # attempt becomes visible: subagent_cancel() can only target the new
            # attempt after publication below, so this cannot drop a fresh cancel.
            try:
                if stale := discard_control_ops(sa.logdir, "cancel"):
                    logger.info(
                        "Discarded %d stale cancel op(s) for '%s' before continuation",
                        stale,
                        agent_id,
                    )
            except OSError as e:
                raise ValueError(
                    f"Subagent '{agent_id}' has an unreadable control file; "
                    f"cannot clear stale cancellation before continuing: {e}"
                ) from e
            _subagents[:] = [s for s in _subagents if s.agent_id != agent_id]
            if continued.execution_mode == "thread":
                register_thread_request_cancel(thread)
            _subagents.append(continued)
            persist_subagent_meta(continued)
            # Start while holding the registry lock. A concurrent caller will then
            # observe a live thread instead of the not-yet-started handoff object.
            thread.start()
            # Restoration checks registry identity under this same lock, so it
            # cannot insert the previous attempt's result after this handoff.
            with _subagent_results_lock:
                _subagent_results.pop(agent_id, None)
    except BaseException:
        # The worker never took ownership of the lease; do not strand it.
        if writer_lease is not None:
            writer_lease.close()
        raise
    _continued_ref.append(continued)
    start_gate.set()
    if sa.max_time is not None:
        timer = threading.Timer(
            sa.max_time,
            _timeout_subagent,
            args=(agent_id, sa.max_time, continued),
        )
        timer.daemon = True
        timer.start()

    from ...util.sound import play_tool_sound

    play_tool_sound("dispatch")


def subagent_reply(agent_id: str, reply: str) -> None:
    """Re-spawn a subagent that requested clarification.

    When a subagent ends with a ``clarify`` block, it stops and asks the
    parent a question. Call this function with your answer to re-start the
    subagent. The new run receives the original prompt plus an appended
    Q&A block so it has full context.

    Args:
        agent_id: The subagent that raised the clarification request.
        reply: Your answer to the subagent's question.
    """
    sa = _find_subagent(agent_id, control=True)

    if sa is None:
        raise ValueError(f"Subagent with ID {agent_id!r} not found.")

    result = sa.status()
    if result.status == "running":
        raise ValueError(
            f"Subagent '{agent_id}' is still running. Wait for it to finish first."
        )
    if result.status != "clarification_needed":
        raise ValueError(
            f"Subagent '{agent_id}' has status '{result.status}', not 'clarification_needed'. "
            "Only subagents that ended with a `clarify` block can be resumed."
        )

    # Guard against unbounded clarification loops
    _MAX_CLARIFICATIONS = 5
    clarification_count = sa.prompt.count("[Clarification from previous attempt]")
    if clarification_count >= _MAX_CLARIFICATIONS:
        raise ValueError(
            f"Subagent '{agent_id}' has requested clarification {clarification_count} times "
            f"(limit is {_MAX_CLARIFICATIONS}). "
            "Resolve the ambiguity in the task prompt instead of relying on further clarification."
        )

    question = result.result or "(no question)"
    augmented_prompt = (
        f"{sa.prompt}\n\n"
        f"[Clarification from previous attempt]\n"
        f"Q: {question}\n"
        f"A: {reply}"
    )

    # Atomically clear old state: save first so we can restore on failure.
    with _subagent_results_lock:
        old_result = _subagent_results.pop(agent_id, None)

    with _subagents_lock:
        _subagents[:] = [
            existing for existing in _subagents if existing.agent_id != agent_id
        ]
    remove_subagent_meta(sa.logdir)

    # Isolation cleanup removes the child workspace. Re-create fresh isolation
    # from the original workspace instead of passing the deleted child path.
    reply_workdir = sa.base_workdir if sa.isolated else sa.workdir

    # Re-spawn with the same parameters, augmented prompt.
    # On failure, restore the old state so the caller can retry.
    caller_allowlist = get_session_allowlist()
    caller_allow_hosts = _get_allow_hosts()
    try:
        set_session_allowlist(
            _exec._intersect_tool_allowlists(sa.parent_tool_allowlist, caller_allowlist)
        )
        set_session_allow_hosts(
            _intersect_allow_hosts(sa.parent_allow_hosts, caller_allow_hosts)
        )
        subagent(
            agent_id=agent_id,
            prompt=augmented_prompt,
            model=sa.model,
            context_mode=sa.context_mode,
            context_include=list(sa.context_include) if sa.context_include else None,
            output_schema=sa.output_schema,
            use_subprocess=sa.execution_mode == "subprocess",
            use_acp=sa.use_acp,
            acp_command=sa.acp_command or "gptme-acp",
            profile=sa.profile,
            workdir=reply_workdir,
            isolated=sa.isolated,
            isolation=sa.isolation_mode,
            retain_worktree=sa.retain_worktree,
            retention_deadline=sa.retention_deadline,
            timeout=sa.timeout,
            role=sa.role,
            redact_secrets=sa.redact_secrets,
            context_window=sa.context_window,
            max_time=sa.max_time,
            context_turns=sa.context_turns,
            reasoning_effort=sa.reasoning_effort,
        )
    except Exception:
        with _subagents_lock:
            _subagents.append(sa)
        # The meta file was removed above; without it a parent restart cannot
        # rehydrate the restored attempt even though its log and outcome remain.
        persist_subagent_meta(sa)
        if old_result is not None:
            with _subagent_results_lock:
                _subagent_results[agent_id] = old_result
        raise

    finally:
        set_session_allowlist(caller_allowlist)
        set_session_allow_hosts(caller_allow_hosts)

    # Respawn succeeded: GC the retained worktree now that the new agent is live
    # (the respawn starts from a fresh isolation, so the old one is superseded).
    # Only delete it when nothing would be lost: a retained workspace with
    # uncommitted files stays put and is surfaced for subagent_release().
    if sa.retain_worktree and sa.worktree_path and sa.worktree_path.exists():
        try:
            release = _release_retained_workspace(sa, force=False)
        except Exception as exc:
            logger.warning(
                f"subagent_reply: {agent_id!r} retained worktree release failed: {exc}"
            )
        else:
            if release["status"] == "cleanup_required":
                logger.warning(
                    f"subagent_reply: {agent_id!r} retained worktree at "
                    f"{release['path']} has unpublished work and was left in place. "
                    "The replacement run uses a fresh workspace under the same "
                    "agent_id, so subagent_release() can no longer reach this one: "
                    "publish the work, then remove it with 'git worktree remove'."
                )


def subagent_list() -> list[dict]:
    """Returns a list of all subagents with their current status.

    Each entry contains:
    - agent_id: The subagent identifier
    - status: running/success/failure/clarification_needed
    - model: The model used (or None)
    - execution_mode: thread/subprocess/acp
    - elapsed_s: Seconds since the subagent started (from started_at timestamp)
    - prompt_preview: First 100 characters of the prompt

    Useful for:
    - Interactive sessions: "what's running right now?"
    - Orchestrators deciding whether to spawn more agents
    - Debugging runaway subagent fans

    Inside a conversation, only that conversation's subagents are listed (as
    in ``subagent_snapshots``): the registry is rehydrated from every logdir on
    the machine, so an unscoped list would show other conversations' runs.
    Without a current conversation the whole registry is listed.
    """
    import time

    from ...logmanager import LogManager  # fmt: skip

    current_log = LogManager.get_current_log()
    current_logdir = getattr(current_log, "logdir", None) if current_log else None
    owner = Path(current_logdir).resolve() if current_logdir is not None else None

    _maybe_rehydrate_registry()
    now = time.time()
    with _subagents_lock:
        # copy under lock, then iterate outside
        agents = list(_subagents)
        agents += _listable_shadowed(agents)

    result: list[dict[str, Any]] = []
    for sa in agents:
        if owner is not None and sa.parent_logdir != owner:
            continue
        status = sa.status().status

        # Estimate elapsed time from start time
        elapsed_s = int(now - sa.started_at)

        # Truncate prompt for preview
        prompt = sa.prompt[:97] + "..." if len(sa.prompt) > 100 else sa.prompt

        result.append(
            {
                "agent_id": sa.agent_id,
                "status": status,
                "model": sa.model,
                "execution_mode": sa.execution_mode,
                "elapsed_s": max(elapsed_s, 0),
                "prompt_preview": prompt,
            }
        )

    # Sort newest first (smallest elapsed_s = most recently started)
    result.sort(key=lambda x: x["elapsed_s"])
    return result


@dataclass(frozen=True)
class SubagentSnapshot:
    """Immutable, non-destructive view of one subagent run for UI rendering.

    ``run_id`` (the child logdir) identifies the run; ``agent_id`` is a label
    that may be reused by a later run.
    """

    run_id: str
    agent_id: str
    status: str  # running | success | failure | cancelled | timeout | clarification_needed | unknown
    started_at: float
    elapsed_s: int
    execution_mode: str
    prompt_preview: str
    logdir: Path
    latest_progress: str | None = None


def subagent_snapshots(
    parent_logdir: Path, *, parent_branch: str | None = None
) -> list[SubagentSnapshot]:
    """Return snapshots of the subagents spawned by one conversation.

    Unlike ``subagent_list()``, which enumerates the process-wide registry,
    this is owner-scoped: only runs whose ``parent_logdir`` matches are
    returned, optionally narrowed to the originating ``parent_branch``.
    Reading never drains the completion or progress queues, so the parent's
    model notifications are unaffected.

    Results are cached per ``agent_id``, so a finished run whose ID was later
    reused cannot be told apart from its successor; it reports ``unknown``
    rather than borrowing the newer run's outcome or duration. A completed
    newest run freezes ``elapsed_s`` at its recorded result duration when the
    cache has one, instead of continuing to grow in the UI.
    """
    _maybe_rehydrate_registry()
    owner = Path(parent_logdir).resolve()
    with _subagents_lock:
        agents = list(_subagents)
        # Runs whose agent_id another conversation holds (see _shadowed_subagents).
        shadowed = [s for s in _listable_shadowed(agents) if s.parent_logdir == owner]
    newest: dict[str, Subagent] = {}
    for sa in agents:
        newest[sa.agent_id] = sa  # append-only: last entry is the newest run
    now = time.time()
    snapshots = []
    for sa in agents + shadowed:
        if sa.parent_logdir != owner:
            continue
        if parent_branch is not None and (sa.parent_branch or "main") != parent_branch:
            continue
        status: str
        duration_s: float | None = None
        if newest.get(sa.agent_id) is sa:
            # status() honors cached cancellation/timeout before worker liveness.
            with _subagent_results_lock:
                cached_outcome = _subagent_results.get(sa.agent_id)
            if cached_outcome is not None:
                outcome = cached_outcome
            elif sa.is_running():
                # A poll between registration and thread.start() can observe a
                # missing log. Liveness invalidates that fallback observation,
                # but never overrides an authoritative cancellation/timeout.
                object.__setattr__(sa, "snapshot_outcome", None)
                object.__setattr__(sa, "frozen_duration_s", None)
                outcome = sa.status()
            else:
                outcome = sa.snapshot_outcome or sa.status()
            status = outcome.status
            # status() can read logs while another attempt reuses this ID. Do
            # not attach that attempt's outcome or duration to the old run.
            with _subagents_lock:
                still_newest = (
                    next(
                        (s for s in reversed(_subagents) if s.agent_id == sa.agent_id),
                        None,
                    )
                    is sa
                )
            if not still_newest:
                status = "running" if sa.is_running() else "unknown"
            if status not in ("running", "unknown"):
                object.__setattr__(sa, "snapshot_outcome", outcome)
                with _subagent_results_lock:
                    cached = _subagent_results.get(sa.agent_id)
                if cached is outcome and outcome.duration_s is not None:
                    # Use the same outcome observation, never a newer ID cache.
                    duration_s = outcome.duration_s
                    object.__setattr__(sa, "frozen_duration_s", duration_s)
                else:
                    # _read_log() derives duration from the current clock; older
                    # cached outcomes may omit it. Freeze the first observation.
                    if sa.frozen_duration_s is None:
                        object.__setattr__(
                            sa,
                            "frozen_duration_s",
                            outcome.duration_s
                            if outcome.duration_s is not None
                            else max(now - sa.started_at, 0),
                        )
                    duration_s = sa.frozen_duration_s
        elif sa.shadowed:
            # A shadowed run never reads the agent_id-keyed cache, so its
            # status() is its own persisted outcome or transcript.
            outcome = sa.snapshot_outcome or sa.status()
            status = outcome.status
            if status not in ("running", "unknown"):
                object.__setattr__(sa, "snapshot_outcome", outcome)
                if sa.frozen_duration_s is None:
                    object.__setattr__(
                        sa,
                        "frozen_duration_s",
                        outcome.duration_s
                        if outcome.duration_s is not None
                        else max(now - sa.started_at, 0),
                    )
                duration_s = sa.frozen_duration_s
        elif sa.is_running():
            status = "running"
        else:
            status = "unknown"
        if duration_s is not None:
            elapsed_s = max(int(duration_s), 0)
        else:
            elapsed_s = max(int(now - sa.started_at), 0)
        prompt = sa.prompt[:97] + "..." if len(sa.prompt) > 100 else sa.prompt
        snapshots.append(
            SubagentSnapshot(
                run_id=str(sa.logdir),
                agent_id=sa.agent_id,
                status=status,
                started_at=sa.started_at,
                elapsed_s=elapsed_s,
                execution_mode=sa.execution_mode,
                prompt_preview=prompt,
                logdir=sa.logdir,
                latest_progress=sa.latest_progress,
            )
        )
    return sorted(snapshots, key=lambda snap: snap.started_at)


def subagent_status(agent_id: str) -> dict:
    """Returns the status of a subagent."""
    sa = _find_subagent(agent_id)
    if sa is None:
        raise ValueError(f"Subagent with ID {agent_id} not found.")
    status = sa.status()
    if status.status != "running":
        mark_result_delivered(sa)
    return asdict(status)


def _join(thread: threading.Thread, timeout: float) -> None:
    """Wait for ``thread``, stopping at once on Ctrl+C.

    Not Thread.join(): before Python 3.13 an interrupt that lands there marks
    the *waited-for* thread as finished, and a running sub-agent reads as failed.
    """
    deadline = time.monotonic() + timeout
    while thread.is_alive() and (left := deadline - time.monotonic()) > 0:
        time.sleep(min(left, 0.05))


def _wait_for_subprocess_outcome(
    sa: Subagent, launcher: threading.Thread, timeout: float, *, exact: bool = False
) -> ReturnType:
    """Wait for publication of the outcome, independently of launcher cleanup."""
    deadline = time.monotonic() + timeout
    while True:
        if not launcher.is_alive():
            return sa.status(_exact=True) if exact else sa.status()
        cached = sa._cached_result(exact=True) if exact else sa._cached_result()
        if cached is not None:
            return cached
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return ReturnType("running")
        time.sleep(min(remaining, 0.05))


def subagent_wait(
    agent_id: str, timeout: int = 60, max_result_chars: int = 2000
) -> dict:
    """Waits for a subagent to finish.

    Args:
        agent_id: The subagent to wait for
        timeout: Maximum seconds to wait (default 60)
        max_result_chars: Truncate result text to this many characters (default 2000).
            Long subagent outputs are truncated to keep the parent's context clean.
            Call subagent_read_log(agent_id) to read the full logged messages,
            or set max_result_chars=0 to return the full result here.

    Returns:
        Status dict with 'status' and 'result' keys
    """
    return _wait_subagent(agent_id, timeout, max_result_chars, _deliver=True)


@_without_inprocess_cwd_pin
def _wait_subagent(
    agent_id: str,
    timeout: int = 60,
    max_result_chars: int = 2000,
    *,
    _attempt: Subagent | None = None,
    _deliver: bool = False,
) -> dict:
    # ``_deliver``: the result goes straight to the parent. Batch workers leave it
    # off, since nobody may read what they return; the batch marks it instead.
    # Public waits resolve the newest attempt. The pipeline can supply its
    # original handle instead, including when an ID is reused mid-wait.
    sa = _attempt if _attempt is not None else _find_subagent(agent_id, newest=True)
    exact = _attempt is not None

    if sa is None or sa.agent_id != agent_id:
        raise ValueError(f"Subagent with ID {agent_id} not found.")

    logger.info(f"Waiting for subagent {agent_id} to finish...")

    status = None
    if sa.execution_mode == "subprocess" and sa.thread:
        status = (
            _wait_for_subprocess_outcome(sa, sa.thread, timeout, exact=True)
            if exact
            else _wait_for_subprocess_outcome(sa, sa.thread, timeout)
        )
    elif sa.execution_mode == "subprocess" and sa.process:
        try:
            sa.process.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            logger.info(
                "Subagent %s is still running after %ss wait; leaving it running",
                agent_id,
                timeout,
            )
    elif sa.execution_mode == "acp" and sa.thread:
        # ACP mode: wait for the wrapper thread
        _join(sa.thread, timeout)
        if sa.thread.is_alive():
            logger.warning(
                f"Subagent {agent_id} ACP thread still running after {timeout}s timeout"
                " — cannot cancel daemon thread, it will continue in background"
            )
    elif sa.thread:
        # Thread mode: join thread
        _join(sa.thread, timeout)

    if status is None:
        # Shadowed runs report their own outcome via sa.status() instead of
        # polling the agent_id-keyed cache.
        if sa.is_running() and not sa.shadowed:
            status = (
                _wait_for_cached_subagent_result(sa, exact=True)
                if exact
                else _wait_for_cached_subagent_result(sa)
            )
        if status is None:
            status = sa.status(_exact=True) if exact else sa.status()
    if _deliver and status.status != "running":
        mark_result_delivered(sa)
    result_dict = asdict(status)

    # Apply output_schema parsing before truncation — the parsed object may be
    # larger or smaller than the raw JSON string, so we measure truncation against
    # the final result text, not the pre-parse raw.
    if sa.output_schema is not None and result_dict.get("status") == "success":
        from .batch import (
            _parse_result,  # late import avoids circular (batch imports api)
        )

        result_dict = _parse_result(result_dict, sa.output_schema)

    # Compact result: truncate long outputs so they don't flood the parent's context.
    # The complete block is meant to be a brief summary; if it's longer than
    # max_result_chars the parent can repeat the wait with no truncation. This
    # also works for planners, which have a saved result but no conversation log.
    result_text = result_dict.get("result")
    if (
        isinstance(result_text, str)
        and max_result_chars > 0
        and len(result_text) > max_result_chars
    ):
        result_dict["result"] = (
            result_text[:max_result_chars]
            + f"\n... [truncated — call subagent_wait('{agent_id}', max_result_chars=0) for full output]"
        )

    return result_dict


def subagent_wait_any(
    agent_ids: list[str],
    timeout: int = 300,
) -> tuple[str, dict]:
    """Wait for the first of the given subagents to complete.

    Useful for speculative/hedging patterns: spawn N subagents and take
    whichever finishes first, then cancel the rest with ``subagent_cancel()``.

    Args:
        agent_ids: List of agent IDs to wait on.
        timeout: Maximum seconds to wait for any agent to complete.

    Returns:
        Tuple of ``(agent_id, result_dict)`` for the first agent that
        completes. ``result_dict`` has ``"status"`` (``"success"`` /
        ``"failure"`` / ``"clarification_needed"``) and ``"result"`` keys.

    Raises:
        ValueError: If ``agent_ids`` is empty or contains an unknown ID.
        TimeoutError: If no agent completes within ``timeout`` seconds.

    Example::

        # Race pattern: take whichever approach finishes first
        subagent("fast", "Quick attempt at task X")
        subagent("thorough", "Thorough attempt at task X")
        first_id, result = subagent_wait_any(["fast", "thorough"], timeout=120)
        print(f"{first_id} won the race: {result['status']}")
        # Cancel the slower agent
        for aid in ("fast", "thorough"):
            if aid != first_id:
                subagent_cancel(aid)
    """
    if not agent_ids:
        raise ValueError("agent_ids must not be empty")

    # Waiting is a read: BatchJob's workers inherit this conversation's context,
    # so each ID resolves to this conversation's run (or its shadowed copy).
    for aid in agent_ids:
        if _find_subagent(aid, newest=True) is None:
            raise ValueError(f"Subagent with ID {aid} not found.")
    from .batch import BatchJob

    job = BatchJob(agent_ids=list(agent_ids))
    return job.wait_any(timeout=timeout)


def subagent_read_log(
    agent_id: str,
    max_messages: int = 50,
    include_system: bool = False,
    message_filter: str | None = None,
) -> str:
    """Read the conversation log of a subagent.

    Args:
        agent_id: The subagent to read logs from
        max_messages: Maximum number of messages to return
        include_system: Whether to include system messages
        message_filter: Filter messages by role (user/assistant/system) or None for all

    Returns:
        Formatted log output with full content for each selected message.
        Use max_messages and message_filter to limit the returned transcript.
    """
    # Use the most recently spawned entry — _subagents is append-only, so
    # reversed() finds the newest match when the same agent_id is reused.
    sa = _find_subagent(agent_id, newest=True)

    if sa is None:
        raise ValueError(f"Subagent with ID {agent_id} not found.")

    try:
        log_manager = sa.get_log()
        messages = log_manager.log.messages

        # Filter messages
        if not include_system:
            messages = [m for m in messages if m.role != "system"]
        if message_filter:
            messages = [m for m in messages if m.role == message_filter]

        # Limit number of messages
        if len(messages) > max_messages:
            messages = messages[-max_messages:]

        # Format output
        output = f"=== Subagent Log: {agent_id} ===\n"
        output += f"Total messages: {len(messages)}\n"
        output += f"Logdir: {sa.logdir}\n\n"

        for msg in messages:
            timestamp = msg.timestamp.strftime("%H:%M:%S") if msg.timestamp else "N/A"
            output += f"[{timestamp}] {msg.role}:\n{msg.content}\n\n"

        return output
    except Exception as e:
        return f"Error reading log: {e}\nLogdir: {sa.logdir}"
