"""Subagent types, data classes, and module-level state.

Contains the core type definitions used across the subagent package:
- SubtaskDef: Planner mode subtask definition
- ReturnType: Result container for subagent execution
- Subagent: Running/completed subagent representation
- Module-level registries and locks
"""

import json
import logging
import queue
import re
import subprocess
import sys
import threading
import time
from contextvars import copy_context
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import TYPE_CHECKING, Literal, NamedTuple, TypedDict, get_args

if sys.version_info >= (3, 11):
    from typing import NotRequired
else:
    from typing_extensions import NotRequired


from ..base import ToolFormat, ToolUse

if TYPE_CHECKING:
    from ...logmanager import LogManager  # fmt: skip
    from ...message import Message  # fmt: skip

logger = logging.getLogger(__name__)

Status = Literal[
    "running",
    "success",
    "failure",
    "clarification_needed",
    "timeout",
    "budget_exceeded",
    "cancelled",
    "blocked_external",
    "cleanup_required",
]

# Statuses that terminate an attempt. Derived from ``Status`` so the persistence
# allowlist cannot drift when a new terminal status is added: a hardcoded copy
# once omitted ``blocked_external``, so a yielded attempt's persisted outcome was
# discarded on load (and a spurious warning logged on every continuation).
TERMINAL_STATUSES: frozenset[str] = frozenset(get_args(Status)) - {"running"}

Role = Literal["general", "explore", "implement", "verify"]

# Role → profile name mapping
_ROLE_PROFILES: dict[Role, str] = {
    "general": "default",
    "explore": "explorer",
    "implement": "developer",
    "verify": "verifier",
}


def resolve_role_defaults(
    role: Role | None,
    explicit_use_subprocess: bool | None = None,
    explicit_isolated: bool | None = None,
) -> tuple[bool, bool, str | None]:
    """Resolve profile and defaults from a role.

    Args:
        role: The role to resolve, or None.
        explicit_use_subprocess: Caller's use_subprocess setting.
            None means "not set — use role default or False".
            True/False means "explicitly set — override role default".
        explicit_isolated: Caller's isolated setting.
            None means "not set — use role default or False".
            True/False means "explicitly set — override role default".

    Returns:
        Tuple of (effective_use_subprocess, effective_isolated, effective_profile).

    Precedence: explicit args > role defaults > base defaults.
    """
    if role is None:
        return bool(explicit_use_subprocess), bool(explicit_isolated), None

    profile = _ROLE_PROFILES.get(role)

    # Role defaults
    subprocess_default = False
    isolated_default = False
    if role == "verify":
        subprocess_default = True
        isolated_default = True

    # Explicit True/False overrides role defaults; None falls through to role default.
    use_sub = (
        explicit_use_subprocess
        if explicit_use_subprocess is not None
        else subprocess_default
    )
    use_iso = explicit_isolated if explicit_isolated is not None else isolated_default

    return use_sub, use_iso, profile


class SubtaskDef(TypedDict):
    """Definition of a subtask for planner mode."""

    id: str
    description: str
    # role sets both the executor profile AND execution mode defaults:
    # - "verify" → verifier profile + subprocess + isolated (sandboxed validation)
    # - "explore" → explorer profile + thread mode (read-only analysis)
    # - "implement" → developer profile + thread mode (full capability)
    role: NotRequired[Role]


# ---------------------------------------------------------------------------
# Module-level registries (shared mutable state)
# ---------------------------------------------------------------------------

_subagents: list["Subagent"] = []
_subagents_lock = threading.Lock()

# Runs whose ``agent_id`` is held in ``_subagents`` by another conversation's
# run (agent IDs are only unique within one conversation): found that way by
# registry rehydration, or demoted when the other conversation took the ID over.
# They are kept out of ``_subagents`` and the result cache, so agent_id-keyed
# paths never resolve to them; owner-scoped listings still show them, and an
# ID-based call from their own conversation swaps them back in
# (``api._find_subagent``). Guarded by ``_subagents_lock``.
_shadowed_subagents: list["Subagent"] = []

# Cache for subprocess results (keyed by agent_id)
# This allows Subagent to remain frozen while storing mutable result state
_subagent_results: dict[str, "ReturnType"] = {}
_subagent_results_lock = threading.Lock()

# Thread-safe queues for notifications. Entries carry their owning parent logdir
# and the originating run's captured parent branch so one conversation cannot
# consume another conversation's events, and a reused agent_id cannot recover
# a later run's branch. ``None`` preserves direct-library calls with no parent.
_completion_queue: queue.Queue[tuple[Path | None, str, Status, str, str | None]] = (
    queue.Queue()
)
_progress_queue: queue.Queue[
    tuple[Path | None, str, str] | tuple[Path | None, str, str, str]
] = queue.Queue()

# Guard for one-shot registry rehydration on first access after process restart
_registry_rehydrated = False
_registry_rehydrate_lock = threading.Lock()


# Serializes outcome writes so the file always ends at the latest cached value.
_outcome_persist_lock = threading.Lock()


def _persist_cached_outcome(agent_id: str) -> None:
    """Mirror the cached terminal result to the owning subagent's logdir.

    Status reads after a parent restart reload it instead of re-deriving the
    outcome from the conversation log, which cannot recover a timeout or
    cancellation cause. The value is re-read under the persist lock, so a slow
    first write cannot overwrite a later amendment (e.g. a preserved branch).
    """
    from .persistence import persist_subagent_outcome

    with _outcome_persist_lock:
        # Snapshot the attempt and result together with continuation's lock order.
        # Otherwise a handoff between these reads can stamp an old result with
        # the new attempt's generation, making it valid after a restart.
        with _subagents_lock:
            sa = next((s for s in reversed(_subagents) if s.agent_id == agent_id), None)
            with _subagent_results_lock:
                result = _subagent_results.get(agent_id)
        if sa is None or result is None:
            return
        persist_subagent_outcome(sa, result)


def set_subagent_result_if_absent(
    agent_id: str, result: "ReturnType", *, attempt: "Subagent | None" = None
) -> bool:
    """Cache a subagent result unless another terminal result already exists.

    The winning result is also persisted, so it survives a parent restart.

    Pass ``attempt`` from a monitor that owns one specific generation. A
    continuation replaces the registry entry, so a late monitor from the previous
    generation (its child exited before the continuation was accepted) would
    otherwise cache the OLD outcome for the resumed attempt. The identity check
    shares continuation's lock order (registry, then results). An unregistered
    attempt is not superseded and publishes normally.

    A shadowed attempt (another conversation took the agent_id over after this
    run exited but before its monitor got here) does not own the shared slot:
    its outcome is kept on the run itself and persisted to its own logdir.
    """
    if attempt is not None and attempt.shadowed:
        from .persistence import load_subagent_outcome, persist_subagent_outcome

        # Same lock order as _persist_cached_outcome (persist, then registry).
        # Holding the persist lock across the write orders it before any write
        # by a later attempt: if the owner reclaims and continues this run, the
        # continuation's outcome cannot land first and be overwritten by ours.
        with _outcome_persist_lock:
            # A new concurrent launch clears the shared ID slot. An earlier
            # timeout/cancel may therefore survive only in this run's outcome
            # file when its late finalizer is demoted. Restore that winner
            # before accepting a second terminal result for the same attempt.
            persisted = load_subagent_outcome(attempt)
            with _subagents_lock:
                if attempt.shadowed:
                    if attempt.shadowed_outcome is None and persisted is not None:
                        object.__setattr__(attempt, "shadowed_outcome", persisted)
                    if attempt.shadowed_outcome is not None:
                        return False
                    object.__setattr__(attempt, "shadowed_outcome", result)
                    shadowed = True
                else:
                    shadowed = False  # Reclaimed meanwhile: publish as holder.
            if shadowed:
                persist_subagent_outcome(attempt, result)
                return True
    with _subagents_lock:
        demoted = False
        if attempt is not None:
            current = next(
                (s for s in reversed(_subagents) if s.agent_id == agent_id), None
            )
            if current is not None and current is not attempt:
                registered = any(s is attempt for s in _subagents)
                if (
                    not registered
                    or current.parent_logdir == attempt.parent_logdir
                    or _newer_own_run_exists(attempt)
                ):
                    # Superseded by a newer run of this conversation (a
                    # continuation, or a relaunch under the same ID that a third
                    # conversation's run now hides from the holder check).
                    return False
                # Another conversation's run holds the agent_id slot because both
                # ran at once (gptme/gptme#4990). This attempt is not superseded:
                # keep its outcome on the run, like any other non-holder.
                _subagents.remove(attempt)
                object.__setattr__(attempt, "shadowed", True)
                object.__setattr__(attempt, "shadowed_outcome", None)
                _shadowed_subagents.append(attempt)
                demoted = True
        if not demoted:
            with _subagent_results_lock:
                if agent_id in _subagent_results:
                    return False
                _subagent_results[agent_id] = result
    if demoted:
        # Publish through the shadowed branch above, outside the registry lock
        # so it keeps the persist-then-registry lock order.
        return set_subagent_result_if_absent(agent_id, result, attempt=attempt)
    _persist_cached_outcome(agent_id)
    return True


def _newer_own_run_exists(attempt: "Subagent") -> bool:
    """Whether the same conversation launched ``attempt``'s ID again after it.

    Caller must hold ``_subagents_lock``. Registration appends, so a registry
    entry after ``attempt`` is newer; a demoted run is newer by ``started_at``.
    """
    idx = next(i for i, s in enumerate(_subagents) if s is attempt)
    later = _subagents[idx + 1 :]
    return any(
        s.agent_id == attempt.agent_id and s.parent_logdir == attempt.parent_logdir
        for s in later
    ) or any(
        s.agent_id == attempt.agent_id
        and s.parent_logdir == attempt.parent_logdir
        and s.started_at > attempt.started_at
        for s in _shadowed_subagents
    )


def preserved_notice(preserved: str) -> str:
    """Render the caller-facing notice for preserved isolated work.

    ``preserved`` is either a git branch name (worktree isolation) or the
    absolute path of a preserved non-git isolation directory.
    """
    if Path(preserved).is_absolute():
        from ...util.git_worktree import describe_kept_worktree

        state = describe_kept_worktree(Path(preserved))
        return f"\n\nWork preserved in isolated workspace {preserved!r}" + (
            f"\n{state}" if state else ""
        )
    return (
        f"\n\nChanges preserved on branch {preserved!r}"
        f" — merge with: git merge {preserved}"
    )


def update_subagent_result_with_branch(
    agent_id: str,
    branch: str,
    has_output_schema: bool = False,
    *,
    attempt: "Subagent | None" = None,
) -> None:
    """Amend a cached result to include a preserved branch name.

    Called when the normal-completion thread loses the set_subagent_result_if_absent
    race to a timeout/cancel watchdog. Cleanup already ran and found a preserved
    branch; without this patch the caller's stored result would have no branch name.

    When ``has_output_schema`` is True, the cached result string is JSON that
    callers parse — appending human-readable text would break that parse, so
    the branch is logged only (via ``_cleanup_isolation``) and not patched in.

    A shadowed ``attempt`` does not own the shared slot (another conversation's
    run does, gptme/gptme#4990): its own outcome is amended instead.
    """
    if has_output_schema:
        return
    suffix = preserved_notice(branch)

    def amend(existing: "ReturnType | None") -> "ReturnType | None":
        if existing is None:
            return None
        if isinstance(existing.result, str):
            return replace(existing, result=existing.result + suffix)
        if existing.result is None:
            return replace(existing, result=suffix.lstrip("\n"))
        return None  # structured (dict) result — cannot amend inline

    if attempt is not None:
        from .persistence import persist_subagent_outcome

        # Decide holder vs shadowed and amend under takeover's lock order
        # (persist, registry, results), so a concurrent takeover can neither
        # drop the notice nor redirect it to another conversation's result.
        with _outcome_persist_lock:
            with _subagents_lock:
                if attempt.shadowed:
                    own = amend(attempt.shadowed_outcome)
                    if own is None:
                        return
                    object.__setattr__(attempt, "shadowed_outcome", own)
                    target: Subagent | None = attempt
                else:
                    target = next(
                        (s for s in reversed(_subagents) if s.agent_id == agent_id),
                        None,
                    )
                    if target is not None and target is not attempt:
                        # The slot belongs to another run: a newer run of this
                        # conversation (as set_subagent_result_if_absent refuses
                        # it) or another conversation's run. Neither gets this
                        # attempt's preserved-work notice.
                        return
                    with _subagent_results_lock:
                        own = amend(_subagent_results.get(agent_id))
                        if own is None:
                            return
                        _subagent_results[agent_id] = own
            # Persist before releasing the persist lock: a takeover that lands
            # after the amendment would otherwise leave it in memory only, and
            # a restart would lose the preserved-work notice.
            if target is not None:
                persist_subagent_outcome(target, own)
        return
    with _subagent_results_lock:
        amended = amend(_subagent_results.get(agent_id))
        if amended is None:
            return
        _subagent_results[agent_id] = amended
    _persist_cached_outcome(agent_id)


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ReturnType:
    status: Status
    result: str | dict[str, object] | None = None
    # Token budget tracking: LLM token counts for the subagent's run.
    # None means unavailable (e.g. cached terminal result, pre-budget-tracking log).
    input_tokens: int | None = None
    output_tokens: int | None = None
    # Usage reporting (parity with Claude Code's Agent tool notification):
    # total ToolUse invocations across the subagent's assistant messages, and
    # wall-clock seconds from spawn to terminal result. None means unavailable
    # (e.g. no conversation log was read, or spawn time wasn't tracked).
    tool_uses: int | None = None
    duration_s: float | None = None
    # Cache-aware breakdown of ``input_tokens``, which counts every prompt
    # token the provider processed: uncached input plus cache reads and cache
    # writes. Kept as a total for compatibility; the parts below let a parent
    # judge delegation cost (cache reads are billed far below fresh input).
    # None means the log carried no cache metadata for this run.
    cache_read_tokens: int | None = None
    cache_creation_tokens: int | None = None
    # Derived: input_tokens minus cache reads and writes. Not an init arg.
    uncached_input_tokens: int | None = field(default=None, init=False)

    def __post_init__(self) -> None:
        if self.input_tokens is None:
            return
        cached = (self.cache_read_tokens or 0) + (self.cache_creation_tokens or 0)
        object.__setattr__(
            self, "uncached_input_tokens", max(self.input_tokens - cached, 0)
        )


def ended_now(status: Status, result: str, started_at: float) -> ReturnType:
    """A result for a run that ends here without a log to time it from.

    Without a saved duration, a restarted parent shows the time from the start
    until now.
    """
    return ReturnType(status, result, duration_s=max(0.0, time.time() - started_at))


@dataclass
class SubagentBudget:
    """Fleet-wide output-token budget tracker. Thread-safe.

    Pass a shared instance to ``subagent_parallel()`` or ``subagent_pipeline()``
    to gate new agent spawns when the budget is exhausted. Agents that are already
    running when the budget hits zero are allowed to complete normally — only new
    spawns are blocked.

    Tracks output tokens only (the expensive marginal cost), matching the
    Claude Code Workflow ``budget.spent()`` semantics.

    Example::

        from gptme.tools.subagent import subagent_parallel, SubagentBudget

        budget = SubagentBudget(total=200_000)   # 200k output tokens
        results = subagent_parallel(tasks, budget=budget)
        # Items spawned after the budget was exhausted have status="budget_exceeded"

    Dynamic loop pattern (accumulate until budget runs out)::

        budget = SubagentBudget(total=500_000)
        findings = []
        while not budget.exhausted():
            batch_results = subagent_parallel(next_batch, budget=budget)
            findings.extend(r["result"] for r in batch_results if r["status"] == "success")
    """

    total: int | None = None  # None = unlimited
    _spent: int = field(default=0, init=False, repr=False)
    _lock: threading.Lock = field(
        default_factory=threading.Lock, init=False, repr=False
    )

    def record(self, output_tokens: int) -> None:
        """Add output_tokens to the spent counter."""
        with self._lock:
            self._spent += output_tokens

    def spent(self) -> int:
        """Return total output tokens spent so far."""
        with self._lock:
            return self._spent

    def remaining(self) -> float:
        """Return remaining token budget, or ``float('inf')`` when total is None."""
        if self.total is None:
            return float("inf")
        return max(0, self.total - self.spent())

    def exhausted(self) -> bool:
        """Return True when a finite budget has been fully consumed."""
        return self.total is not None and self.remaining() <= 0


def clarification_result_from_content(content: str) -> ReturnType | None:
    """Return a clarification result if content calls ``clarify`` in any format."""
    from ..yield_checkpoint import find_signal_payloads, without_signal_calls

    # A native child also stops on a call it only wrote in its reasoning, so such
    # a call counts, but never ahead of a real one.
    real = find_signal_payloads(content, "clarify", "question", skip_reasoning=True)
    questions = real or find_signal_payloads(content, "clarify", "question")
    if not questions:
        return None
    # ``complete`` ends the child's session before ``clarify`` does (see the hook
    # priorities), so it wins, unless it is only quoted in the question. Mask
    # the question calls by source span, never by globally replacing their text.
    rest = without_signal_calls(content, "clarify")
    if find_signal_payloads(rest, "complete", "result", skip_reasoning=bool(real)):
        return None
    return ReturnType(
        "clarification_needed",
        str(questions[0]).strip()
        or "Subagent needs clarification (no question provided)",
    )


class ForkToolSchema(NamedTuple):
    """What a fork must send to share its parent's prompt-cache prefix.

    Providers cache tools ahead of the messages, so one extra or reordered tool
    makes the fork's first request pay full price for the copied history.
    """

    tool_format: ToolFormat
    native_tools: list[str]


@dataclass(frozen=True)
class Subagent:
    """Represents a running or completed subagent.

    Supports both thread-based (default) and subprocess-based execution modes.
    Subprocess mode provides better output isolation.

    Communication Model:
        - Parent sends prompt, child executes independently
        - Results retrieved after completion via status()/subagent_wait()
        - Subagents can use the ``clarify`` code block to signal ambiguity;
          the parent receives a hook notification and can call subagent_reply()
          to re-spawn with the question answered.
    """

    agent_id: str
    prompt: str
    thread: threading.Thread | None
    logdir: Path
    model: str | None
    context_mode: Literal["full", "selective", "fork"] = "full"
    context_include: list[str] | None = None
    profile: str | None = None
    # Captured operator boundary; persist it so continuation in another context
    # cannot turn a restricted child into an unrestricted one.
    parent_tool_allowlist: list[str] | None = None
    output_schema: "type | dict | None" = None
    use_acp: bool = False
    # Per-call reasoning effort override (e.g. "low"/"medium"/"high"), forwarded
    # to the model for this subagent only. None = inherit the parent's setting.
    reasoning_effort: str | None = None
    # Subprocess mode fields
    process: subprocess.Popen | None = None
    execution_mode: Literal["thread", "subprocess", "acp"] = "thread"
    # ACP mode fields
    acp_command: str | None = None
    # Durable ACP session identifier, used to reload a child in a fresh process.
    acp_session_id: str | None = None
    # Effective working directory used by the child at spawn time.
    workdir: Path | None = None
    # Original workspace requested before isolation replaced it with a temporary
    # directory/worktree. Needed to recreate cleaned isolation for replies.
    base_workdir: Path | None = None
    # Worktree isolation fields
    isolated: bool = False
    worktree_path: Path | None = None
    repo_path: Path | None = None
    # String isolation mode ("worktree" or None). When set, cleanup uses smart
    # behaviour: auto-remove if unchanged, preserve branch if changes exist.
    isolation_mode: Literal["worktree"] | None = None
    # Retention: when True, the isolated worktree is NOT auto-cleaned after the
    # subagent finishes.  An explicit subagent_release() call is required.  Only
    # meaningful when isolated=True.
    retain_worktree: bool = False
    # Unix timestamp after which continuation eligibility is revoked and the
    # retained worktree may be GC'd.  None = no deadline.
    retention_deadline: float | None = None
    # Maximum time (seconds) the subprocess monitor will wait before killing
    timeout: int = 1800  # 30 minutes
    role: Role | None = None
    # Secret redaction: when True, common secret patterns (API keys, tokens, passwords)
    # are redacted from workspace context messages before they are seen by the subagent.
    redact_secrets: bool = True
    # Context window: None = no limit; 0 = minimal (no workspace files); N = at most N msgs
    context_window: int | None = None
    # Number of parent conversation turns to forward as context (P1: persist for re-spawn)
    context_turns: int | None = None
    # Number of messages prepended from the parent's log when context_mode="fork".
    # _read_log() skips these when counting tool_uses so the count reflects only
    # the subagent's own tool invocations, not the inherited parent history.
    fork_message_count: int = 0
    # Schema this fork was launched with, kept so a continuation sends the same
    # tools its log's completion instruction describes. None: not matched.
    fork_tool_schema: ForkToolSchema | None = None
    # Timestamp (seconds since epoch) when this subagent was created
    started_at: float = field(default_factory=time.time)
    # Wall-clock limit in seconds; when set, a watchdog auto-cancels after this time
    max_time: float | None = None
    # Logdir of the parent session that spawned this subagent.
    # Used by SESSION_END cleanup to scope cancellation to the correct session and
    # prevent cross-conversation interference in multi-session server deployments.
    parent_logdir: Path | None = field(default=None)
    # Conversation branch the parent was on at spawn. Watch-wake must append to
    # this branch instead of always writing to main.
    parent_branch: str | None = field(default=None)
    # Latest progress update observed for this specific run. notify_progress()
    # updates it in place because progress snapshots must survive delivery-queue
    # drains. It is runtime-only: a rehydrated entry starts without it.
    latest_progress: str | None = field(
        default=None, init=False, compare=False, repr=False
    )
    # First completed duration observed for a run whose outcome was derived from
    # _read_log() rather than a cached result. _read_log() recomputes
    # ``time.time() - started_at`` on every call, so snapshots must freeze it
    # instead of letting the displayed elapsed time keep growing.
    frozen_duration_s: float | None = field(
        default=None, init=False, compare=False, repr=False
    )
    # UI-only terminal observation; avoids reloading completed child transcripts.
    snapshot_outcome: ReturnType | None = field(
        default=None, init=False, compare=False, repr=False
    )
    # Set on a rehydrated run held in ``_shadowed_subagents``. The agent_id-keyed
    # result cache belongs to another conversation's run, so a shadowed run
    # reports only its own persisted outcome (``shadowed_outcome``) or its log.
    shadowed: bool = field(default=False, init=False, compare=False, repr=False)
    shadowed_outcome: ReturnType | None = field(
        default=None, init=False, compare=False, repr=False
    )
    # The parent already has this run's result, from subagent_wait() and friends,
    # so its completion notice would only repeat it. Guarded by _delivery_lock,
    # like the notice waiting in ``_completion_queue`` (None if never queued).
    result_delivered: bool = field(default=False, init=False, compare=False, repr=False)
    queued_notice: tuple | None = field(
        default=None, init=False, compare=False, repr=False
    )
    # Taken before the server's conversation lock and ``_completion_queue.mutex``.
    _delivery_lock: threading.Lock = field(
        default_factory=threading.Lock, init=False, compare=False, repr=False
    )
    # In-memory request used by exact pipeline cancellation and by the fallback
    # when the public cancel API cannot write the thread's control file.
    cancel_event: threading.Event = field(
        default_factory=threading.Event, init=False, repr=False
    )
    # Serialize process publication and the right to reap a cancelled attempt.
    _cancel_lock: threading.Lock = field(
        default_factory=threading.Lock, init=False, compare=False, repr=False
    )
    _reap_started: bool = field(default=False, init=False, compare=False, repr=False)
    # Only launched subprocesses install a publication event. Queued attempts
    # have no child to keep the interpreter alive for.
    _launch_ready: threading.Event | None = field(
        default=None, init=False, compare=False, repr=False
    )
    _pipeline_reap_done: threading.Event = field(
        default_factory=threading.Event, init=False, compare=False, repr=False
    )
    # Set when chat() has returned and the prompt queue will no longer be drained.
    # Provides an earlier, more reliable signal than _subagent_results caching
    # (which requires a disk read via _read_log() before the result is stored).
    # subagent_steer() checks this flag to catch the cleanup window where
    # thread.is_alive() is True but the chat loop has already stopped.
    prompt_queue_closed: threading.Event = field(default_factory=threading.Event)
    # Captured web host allowlist (--allow-hosts); None = unrestricted. Kept last
    # so positional construction of the fields above is unchanged.
    parent_allow_hosts: list[str] | None = None

    def __post_init__(self) -> None:
        # Identify subagents by resolved path. ``LogManager.logdir`` is resolved,
        # but spawn sites build logdirs from ``get_logs_dir()``, which is not —
        # so any symlink in the logs path (a symlinked data dir, macOS
        # ``/tmp`` -> ``/private/tmp``) would make ``s.logdir == manager.logdir``
        # silently false and drop the hooks that depend on that lookup.
        for attribute in ("logdir", "parent_logdir"):
            value = getattr(self, attribute)
            if value is not None:
                object.__setattr__(self, attribute, Path(value).resolve())

    def _normalize_json_result(self, result: str) -> str:
        """Normalize a complete-block result as canonical JSON.

        When output_schema is set, the complete block content must be valid JSON.
        If it parses as valid JSON, the result is returned as a canonical JSON string
        (re-serialized for consistency). If it fails to parse, the original string
        is returned unchanged so the caller still gets a result (parsing failure is
        logged as a warning, not treated as a hard failure).

        Note: this validates JSON *syntax*, not Pydantic schema conformance —
        callers that need full schema validation should call
        ``output_schema.model_validate(parsed)`` separately.

        Args:
            result: The raw text from the complete block.

        Returns:
            Canonical JSON string when output_schema is set and the result is valid
            JSON; otherwise the original result string unchanged.
        """
        if self.output_schema is None:
            return result
        import json

        try:
            parsed = json.loads(result)
            return json.dumps(parsed)
        except json.JSONDecodeError as e:
            logger.warning(
                "Subagent '%s' output_schema set but complete block is not valid JSON: %s. "
                "Returning raw result. Snippet: %.200r",
                self.agent_id,
                e,
                result,
            )
            return result

    def get_log(self) -> "LogManager":
        # noreorder
        from ...logmanager import LogManager  # fmt: skip

        # Read-only: the parent never writes the child's log. A locking load
        # stays held until interpreter exit (atexit keeps the manager alive),
        # so a resumed subprocess child would see the parent's live PID and
        # refuse to start.
        # Loading publishes a current manager for tools. Inspect the child in
        # a copied context so neither success nor failure replaces the parent's.
        return copy_context().run(LogManager.load, self.logdir, lock=False)

    def _read_token_stats(self) -> tuple[int | None, int | None]:
        """Return (input_tokens, output_tokens); see :meth:`_read_usage`."""
        usage = self._read_usage()
        return usage["input_tokens"], usage["output_tokens"]

    def _read_usage(self) -> dict[str, int | None]:
        """Return token usage summed from the subagent's conversation log.

        Keys match the ``ReturnType`` usage fields: ``input_tokens`` (uncached
        input plus cache reads and writes), ``output_tokens``,
        ``cache_read_tokens`` and ``cache_creation_tokens``. Reads the JSONL log
        directly, the same approach as logmanager/conversations.py _full_scan().
        All values are None on any error, so missing stats never block the
        caller; the cache fields are also None when no message reported them.
        """
        import json

        empty: dict[str, int | None] = {
            "input_tokens": None,
            "output_tokens": None,
            "cache_read_tokens": None,
            "cache_creation_tokens": None,
        }
        try:
            # Manual compaction rewrites conversation.jsonl, but keeps every
            # original record (and subsequent replies) in lossless.jsonl.
            conv_fn = self.logdir / "lossless.jsonl"
            if not conv_fn.exists():
                conv_fn = self.logdir / "conversation.jsonl"
            if not conv_fn.exists():
                # Some log layouts use the directory name as the file
                candidates = list(self.logdir.glob("*.jsonl"))
                if not candidates:
                    return empty
                conv_fn = candidates[0]

            input_tokens = 0
            output_tokens = 0
            cache_read_total = 0
            cache_creation_total = 0
            saw_usage = False
            saw_cache = False
            # A fork-mode log starts with fork_message_count messages copied
            # from the parent (one JSONL record each). Their usage was the
            # parent's, so skip them as _read_log does.
            skip = self.fork_message_count
            with open(conv_fn, "rb") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    if skip > 0:
                        skip -= 1
                        continue
                    if b'"metadata"' not in line:
                        continue
                    try:
                        msg = json.loads(line)
                        meta = msg.get("metadata")
                        if not meta:
                            continue
                        usage = meta.get("usage")
                        src = usage if isinstance(usage, dict) else meta
                        token_keys = (
                            "input_tokens",
                            "output_tokens",
                            "cache_read_tokens",
                            "cache_creation_tokens",
                        )
                        if not any(k in src for k in token_keys):
                            continue
                        saw_usage = True
                        if "cache_read_tokens" in src or "cache_creation_tokens" in src:
                            saw_cache = True
                        cache_read = src.get("cache_read_tokens", 0) or 0
                        cache_creation = src.get("cache_creation_tokens", 0) or 0
                        cache_read_total += cache_read
                        cache_creation_total += cache_creation
                        input_tokens += (
                            (src.get("input_tokens", 0) or 0)
                            + cache_read
                            + cache_creation
                        )
                        output_tokens += src.get("output_tokens", 0) or 0
                    except (json.JSONDecodeError, TypeError):
                        continue
            if not saw_usage:
                return empty
            return {
                "input_tokens": input_tokens,
                "output_tokens": output_tokens,
                "cache_read_tokens": cache_read_total if saw_cache else None,
                "cache_creation_tokens": cache_creation_total if saw_cache else None,
            }
        except Exception as e:
            logger.debug("Could not read token stats for %s: %s", self.agent_id, e)
            return empty

    def continuation_blocker(self, *, allow_cancelled: bool = False) -> str | None:
        """Why a finished run cannot resume in its conversation, or None if it can.

        Shared by ``subagent_continue()`` and the timeout completion notice so
        the parent is only told to continue a child that would be accepted.
        Liveness is checked separately: a notice is emitted from inside a run
        that is still unwinding.

        Args:
            allow_cancelled: When False (default), a persisted ``cancelled``
                outcome blocks continuation. Set to True to override and resume
                a cancelled attempt anyway.
        """
        if self.execution_mode == "acp":
            if self.acp_session_id is None:
                return f"ACP subagent '{self.agent_id}' has no session ID to continue."
        elif not (self.logdir / "conversation.jsonl").exists():
            return f"Subagent '{self.agent_id}' has no conversation log to continue."
        if self.isolated:
            if self.retain_worktree:
                # Retained worktrees support continuation until the deadline expires.
                if (
                    self.retention_deadline is not None
                    and time.time() > self.retention_deadline
                ):
                    return (
                        f"Subagent '{self.agent_id}' retained workspace has expired "
                        "(retention_deadline passed). Call subagent_release() to GC it."
                    )
                # Worktree must still exist to continue.
                if self.worktree_path is not None and not self.worktree_path.exists():
                    return (
                        f"Subagent '{self.agent_id}' retained workspace no longer exists "
                        f"at {self.worktree_path}. It may have been released already."
                    )
            else:
                return (
                    f"Subagent '{self.agent_id}' ran in an isolated workspace and "
                    "cannot be continued; any preserved work is reported in its result."
                )
        if not allow_cancelled:
            # Check in-memory cache first so a failed persist does not let the
            # same-process caller bypass the cancellation guard.
            cached = self._cached_result()
            if cached is not None and cached.status == "cancelled":
                return (
                    f"Subagent '{self.agent_id}' was cancelled and cannot be "
                    "continued. Pass allow_cancelled=True to override."
                )
            # Fall back to the persisted outcome for cross-restart durability.
            # Lazy import avoids a circular dependency: persistence imports from types.
            from .persistence import load_subagent_outcome

            outcome = load_subagent_outcome(self)
            if outcome is not None and outcome.status == "cancelled":
                return (
                    f"Subagent '{self.agent_id}' was cancelled and cannot be "
                    "continued. Pass allow_cancelled=True to override."
                )
        return None

    def is_running(self) -> bool:
        """Check if the subagent is still running."""
        if self.execution_mode == "subprocess":
            if self.process:
                return self.process.poll() is None
            if self.thread and self.thread.is_alive():
                # Queued launchers have no process or writer lease yet.
                return True
            # Cross-restart check: the child holds the writer lease for its entire
            # lifetime. This path activates when we rehydrated from disk (no
            # process ref). The probe is serialized with lease acquisition so it
            # can never be mistaken for a competing writer.
            from .execution import writer_lease_held

            return writer_lease_held(self.logdir)
        if self.execution_mode == "acp" and self.thread:
            # ACP mode uses a thread wrapping the async client
            return self.thread.is_alive()
        if self.thread:
            return self.thread.is_alive()
        return False

    def _cached_result(self, *, exact: bool = False) -> ReturnType | None:
        """Return this run's cached terminal result, never another run's.

        Takes ``_subagents_lock`` (a plain Lock): never call it, or anything
        that reads through it (``status``, ``_read_log``,
        ``continuation_blocker``), while holding that lock.
        """
        with _subagents_lock:
            shadowed = self.shadowed
            if not shadowed:
                holder = next(
                    (s for s in reversed(_subagents) if s.agent_id == self.agent_id),
                    None,
                )
                if not (
                    holder is not None
                    and holder is not self
                    and (exact or holder.parent_logdir != self.parent_logdir)
                ):
                    with _subagent_results_lock:
                        return _subagent_results.get(self.agent_id)
        if not shadowed:
            # A different attempt holds the agent_id slot, and its launch
            # cleared whatever this run had published there. Only this run's
            # own persisted outcome (keyed by generation) is its result.
            # An earlier timeout or cancel must stay visible even while a
            # stuck thread delays the demotion.
            from .persistence import load_subagent_outcome

            return load_subagent_outcome(self)
        # Shadowed: disk I/O outside the registry lock.
        if self.shadowed_outcome is None:
            # A surviving subprocess may publish its outcome after the scan.
            from .persistence import load_subagent_outcome

            loaded = load_subagent_outcome(self)
            with _subagents_lock:
                # Publishers set shadowed_outcome under this lock; never
                # overwrite one that landed while we read disk.
                if self.shadowed_outcome is None and loaded is not None:
                    object.__setattr__(self, "shadowed_outcome", loaded)
        return self.shadowed_outcome

    def _logdir_reused(self) -> bool:
        """Whether another generation can write this attempt's transcript."""
        with _subagents_lock:
            if any(
                other.logdir == self.logdir and other.started_at != self.started_at
                for registry in (_subagents, _shadowed_subagents)
                for other in registry
            ):
                return True
        # Another ID handoff may have removed the continuation from memory.
        from .persistence import load_subagent_meta

        current = load_subagent_meta(self.logdir)
        return current is not None and current.started_at != self.started_at

    def status(self, *, _exact: bool = False) -> ReturnType:
        cached_result = (
            self._cached_result(exact=True) if _exact else self._cached_result()
        )
        if cached_result is not None:
            return cached_result
        if self.is_running():
            return ReturnType("running")
        if not _exact:
            return self._read_log()
        if self._logdir_reused():
            return ReturnType(
                "failure", "The subagent log is shared with a continuation"
            )
        result = self._read_log(exact=True)
        if self._logdir_reused():
            # Continuation publishes its new generation before writing. Don't
            # use a result read from the transcript during that handoff.
            return ReturnType(
                "failure", "The subagent log is shared with a continuation"
            )
        return result

    def _accepted_answer(
        self, terminal_msg: "Message", trailing: "list[Message]"
    ) -> str | None:
        """Return the final plain-text answer, or None if none was accepted."""
        if terminal_msg.role != "assistant" or not any(
            (msg.metadata or {}).get("session_stop_outcome") == "completed"
            for msg in trailing
        ):
            return None
        from ...context.compress import remove_reasoning

        return remove_reasoning(terminal_msg.content, drop_unclosed=True).strip()

    def _yield_result(
        self, terminal_msg: "Message", trailing: "list[Message]"
    ) -> ReturnType | None:
        """Return the outcome of a terminal yield, or None if the attempt did not yield.

        ``trailing`` holds the system messages after ``terminal_msg``: a native
        tool call leaves no ``yield`` block, only the commit receipt.
        """
        from ..yield_checkpoint import (
            CHECKPOINT_FILENAME,
            CheckpointError,
            find_yield_block,
            last_yield_committed,
            load_checkpoint,
            parse_checkpoint_payload,
        )

        block = find_yield_block(terminal_msg.content)
        committed = last_yield_committed(trailing)
        if block is None and committed is None:
            return None
        payload: dict | None = {}
        if block is not None:
            try:
                payload = parse_checkpoint_payload(block)
            except CheckpointError:
                payload = None
        record = load_checkpoint(self.logdir)
        if (
            payload is None
            or record is None
            or not committed
            or any(record[key] != value for key, value in payload.items())
            or record["created_at"] < terminal_msg.timestamp.timestamp()
        ):
            return ReturnType(
                "failure",
                "Subagent ended on a yield whose checkpoint was not committed. "
                f"Full log: {self.logdir}",
            )
        return ReturnType(
            "blocked_external",
            f"Waiting for: {record['wait_for']}\n"
            f"Next action: {record['next_action']}\n"
            + (
                "Artifacts: " + ", ".join(record["artifacts"]) + "\n"
                if record["artifacts"]
                else ""
            )
            + f"Checkpoint: {self.logdir / CHECKPOINT_FILENAME}",
        )

    def _read_log(self, *, exact: bool = False) -> ReturnType:
        """Read result from cache or conversation log, bypassing thread-liveness check.

        Safe to call from within a completion handler (e.g. the run_subagent thread),
        where status() would incorrectly return "running" because the thread is alive.
        """
        # Return cached result if available (set by cancel or subprocess completion)
        cached_result = (
            self._cached_result(exact=True) if exact else self._cached_result()
        )
        if cached_result is not None:
            return cached_result

        # Read token stats once; attach to every terminal ReturnType we return.
        usage = self._read_usage()
        duration_s = time.time() - self.started_at

        # Check if executor used the complete tool
        try:
            log = self.get_log().log
        except FileNotFoundError:
            return ReturnType(
                "failure",
                f"Subagent exited before creating a conversation log: {self.logdir}",
                **usage,
                duration_s=duration_s,
            )
        if not log:
            return ReturnType(
                "failure",
                "No messages in log",
                **usage,
                duration_s=duration_s,
            )

        # Total ToolUse invocations across the subagent's own assistant messages.
        # When context_mode="fork", the log starts with fork_message_count messages
        # copied from the parent; skip them so the count reflects only this
        # subagent's tool calls, not the parent's inherited history.
        own_msgs = log[self.fork_message_count :]
        # Read the child's dialect, not the parent's current context. Native
        # parsing includes markdown, but XML needs its own parser.
        from ...config.chat import ChatConfig

        try:
            child_format = ChatConfig.from_logdir(
                self.logdir, create_workspace=False
            ).tool_format
        except (ValueError, OSError):
            # Old/future configs must not hide an otherwise readable result.
            child_format = None

        def _count_format_for(message) -> Literal["markdown", "xml", "tool"]:
            recorded = (message.metadata or {}).get("tool_format")
            if recorded in ("markdown", "xml", "tool"):
                return recorded
            return "xml" if child_format == "xml" else "tool"

        n_tool_uses = sum(
            len(
                list(
                    ToolUse.iter_from_content(
                        message.content,
                        tool_format_override=_count_format_for(message),
                    )
                )
            )
            for message in own_msgs
            if message.role == "assistant"
        )

        # Completion hooks may append bookkeeping messages after the terminal
        # assistant signal (for example, "Task complete" and a token warning).
        # Inspect the last non-system message so those postamble records cannot
        # mask a useful complete/clarify result.
        terminal_msg = log[-1]
        terminal_index = len(log) - 1
        task_completed = False
        for index in range(len(log) - 1, self.fork_message_count - 1, -1):
            message = log[index]
            if message.role != "system":
                terminal_msg = message
                terminal_index = index
                break
            if "Task complete" in message.content:
                task_completed = True

        # Check for a clarify call — subagent is asking the parent for more info.
        # Must be checked before the complete block so a "clarify" isn't misread as failure.
        clarification_result = clarification_result_from_content(terminal_msg.content)
        if clarification_result:
            # Attach token stats to clarification result too
            return ReturnType(
                clarification_result.status,
                clarification_result.result,
                **usage,
                tool_uses=n_tool_uses,
                duration_s=duration_s,
            )

        # Ignore quoted calls in questions when reading the finished report too.
        from ..yield_checkpoint import (
            _markdown_blocks_with_ranges,
            iter_xml_signal_calls,
            native_call_in_reasoning,
            without_signal_calls,
        )

        completion_content = without_signal_calls(terminal_msg.content, "clarify")
        # Parse markdown independently of the parent's loaded tools, just as
        # clarification detection does. Every format participates in source order.
        blocks = list(_markdown_blocks_with_ranges(completion_content))
        tool_uses = [
            ToolUse("complete", [], block.content, start=start)
            for block, start, _ in blocks
            if block.lang.split() == ["complete"]
        ]
        # A child's native tool format need not match the parent's current format.
        native_tools = [
            call
            for call in ToolUse.iter_from_content(
                completion_content, tool_format_override="tool"
            )
            if call.kwargs is not None
            and not any(start <= (call.start or 0) < end for _, start, end in blocks)
        ]
        # Markdown tool blocks remain prose-recovery boundaries too. The child's
        # toolset may differ from the parent's loaded one, so any tool gptme can
        # discover counts, not only the parent's.
        from .. import get_available_tools

        known_block_types = {
            block_type
            for spec in get_available_tools(include_mcp=False)
            for block_type in spec.block_types
        } - {"complete", "clarify"}
        for block, start, _ in blocks:
            if (call := ToolUse._from_codeblock(block)) is not None:
                native_tools.append(replace(call, start=start))
            elif block.lang.split(" ")[0] in known_block_types:
                native_tools.append(
                    ToolUse(block.lang.split(" ")[0], [], block.content, start=start)
                )
        # Skip XML groups quoted in fences, but preserve fences inside real
        # completion answers. Yield recognition shares the same boundary rule.
        xml_tools = list(iter_xml_signal_calls(completion_content))
        # A call written in the reasoning is a draft if a real completion exists.
        real_tools = [
            tu
            for tu in native_tools
            if tu.kwargs is None or not native_call_in_reasoning(completion_content, tu)
        ]
        if any(tu.tool == "complete" for tu in tool_uses + real_tools + xml_tools):
            native_tools = real_tools
        complete_tool = min(
            (
                tu
                for tu in tool_uses + native_tools + xml_tools
                if tu.tool == "complete"
            ),
            key=lambda tu: tu.start or 0,
            default=None,
        )

        if complete_tool:
            # Extract content from complete tool
            # Don't silently fall back - make it clear when no summary was provided
            answer = complete_tool.content
            if not answer and complete_tool.kwargs:
                answer = complete_tool.kwargs.get("result")
                if answer is not None and not isinstance(answer, str):
                    # A child with an output schema may pass the object itself.
                    answer = json.dumps(answer)
            if answer and answer.strip():
                result = answer.strip()
                result = self._normalize_json_result(result)
            else:
                result = "Task completed (no summary provided)"
                # A native call may leave `result` out and answer in prose instead.
                # Providers persist prose either before the call in this message
                # or as a separate message.
                # Only recover adjacent, tool-free prose from this child's history:
                # never cross a user turn (harness nudges excepted), tool
                # invocation, or fork boundary.
                if complete_tool.kwargs is not None:
                    from ...context import strip_reasoning
                    from ...message import _strip_think_sig

                    # Prose precedes the message's first call; ``complete`` may
                    # share the message with other calls (e.g. [save, complete]).
                    first_call_start = min(
                        (t.start for t in native_tools if t.start is not None),
                        default=complete_tool.start,
                    )
                    # Reasoning and provider signatures are not a report. Strip
                    # them before deciding whether to recover preceding prose.
                    summary, _ = strip_reasoning(
                        _strip_think_sig(completion_content[:first_call_start])
                    )
                    # Masking an XML signal leaves its now-empty call envelope.
                    # That envelope is syntax, not substantive report prose.
                    summary = re.sub(
                        r"<(tool-use|function_calls)>\s*</\1>", "", summary
                    ).strip()
                    if summary:
                        # A real prose report may quote a clarification example.
                        # Keep it intact, but a question alone is not a report.
                        summary, _ = strip_reasoning(
                            _strip_think_sig(terminal_msg.content[:first_call_start])
                        )
                    # Only walk back to earlier messages when ``complete`` was
                    # the message's sole call: other calls in this message are
                    # work done after any earlier prose. A masked question is
                    # one of those calls.
                    if (
                        not summary
                        and len(native_tools) == 1
                        and completion_content == terminal_msg.content
                    ):
                        for previous in reversed(
                            log[self.fork_message_count : terminal_index]
                        ):
                            if previous.role == "system":
                                if previous.call_id or (previous.metadata or {}).get(
                                    "tool"
                                ):
                                    break
                                continue
                            # The harness's own "did you mean to finish?" nudge is
                            # a user-role message but not a new task. Trust only
                            # its recorded provenance: a user message that quotes
                            # the nudge text is still a boundary.
                            if previous.role == "user" and (
                                previous.metadata or {}
                            ).get("harness_nudge"):
                                continue
                            if (
                                previous.role == "assistant"
                                and "```complete" not in previous.content
                                and "```clarify" not in previous.content
                                and not any(ToolUse.iter_from_content(previous.content))
                                and not any(
                                    ToolUse.iter_from_content(
                                        previous.content, tool_format_override="tool"
                                    )
                                )
                            ):
                                summary, _ = strip_reasoning(
                                    _strip_think_sig(previous.content)
                                )
                            break
                    if summary:
                        result = self._normalize_json_result(summary)
            return ReturnType(
                "success",
                result + f"\n\nFull log: {self.logdir}",
                **usage,
                tool_uses=n_tool_uses,
                duration_s=duration_s,
            )

        # Check if session ended with system completion message
        if task_completed:
            return ReturnType(
                "success",
                f"Task completed successfully. Full log: {self.logdir}",
                **usage,
                tool_uses=n_tool_uses,
                duration_s=duration_s,
            )

        # Completion takes precedence over yield, matching the generation hook
        # priorities. A yield ends the attempt only through a committed checkpoint.
        # Trust the durable record, not the block: it must carry the same payload
        # and postdate the yielding message, so a failed write, or a record left
        # by an earlier attempt, can never read back as a resumable yield.
        yield_result = self._yield_result(terminal_msg, log[terminal_index + 1 :])
        if yield_result is not None:
            return ReturnType(
                yield_result.status,
                yield_result.result,
                **usage,
                tool_uses=n_tool_uses,
                duration_s=duration_s,
            )

        # A plain-text answer that the chat loop accepted as final
        # (``stop_on_answer``). Without its receipt the run just broke off.
        answer = self._accepted_answer(terminal_msg, log[terminal_index + 1 :])
        if answer:
            return ReturnType(
                "success",
                f"{answer}\n\nFull log: {self.logdir}",
                **usage,
                tool_uses=n_tool_uses,
                duration_s=duration_s,
            )

        # Task didn't complete properly
        return ReturnType(
            "failure",
            f"Task did not complete properly. Check log: {self.logdir}",
            **usage,
            tool_uses=n_tool_uses,
            duration_s=duration_s,
        )
