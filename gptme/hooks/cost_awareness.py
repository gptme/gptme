"""Cost awareness hook for tracking and reporting LLM costs.

Integrates with the CostTracker to:
- Initialize cost tracking at session start
- Emit cost warnings at configurable thresholds
- Warn when Anthropic prompt cache is likely cold
- Provide cost data for eval framework integration

See Issue #935 for design context, #2320 for cache-cold warning.
"""

import logging
import math
import os
import time
from collections.abc import Generator
from contextvars import ContextVar
from pathlib import Path
from typing import TYPE_CHECKING, Any

from ..hooks import HookType, StopPropagation, register_hook
from ..message import Message
from ..util.cost_tracker import (
    CostEntry,
    CostTracker,
    SessionCosts,
    session_id_for_logdir,
)

if TYPE_CHECKING:
    from ..logmanager import LogManager

logger = logging.getLogger(__name__)

# Thread-safe storage for pending warning to inject on next user message
_pending_warning_var: ContextVar[str | None] = ContextVar(
    "pending_warning", default=None
)
_turn_start_entry_count_var: ContextVar[int | None] = ContextVar(
    "turn_start_entry_count", default=None
)

# Anthropic prompt cache TTL (5 minutes)
ANTHROPIC_CACHE_TTL_SECS = 5 * 60

# Default cost warning thresholds (in USD)
# Warns when total session cost crosses these values
# Includes $10 increments after the first $10 for extended sessions
COST_WARNING_THRESHOLDS = [
    0.10,
    0.50,
    1.00,
    5.00,  # Early warnings
    10.00,
    20.00,
    30.00,
    40.00,
    50.00,
    60.00,
    70.00,
    80.00,
    90.00,
    100.00,  # $10 increments up to $100
    200.00,
    500.00,
    1000.00,  # Large session warnings
]

DEFAULT_BUDGET_WARN_PCT = 80.0


def _is_direct_anthropic_model(model: str | None) -> bool:
    """Return True for direct Anthropic model IDs recorded by gptme."""
    return bool(model and model.startswith(("anthropic/", "claude-")))


def _positive_float_from_env(name: str) -> float | None:
    value = os.environ.get(name)
    if value is None or not value.strip():
        return None
    try:
        parsed = float(value)
    except ValueError:
        logger.warning("Ignoring invalid %s=%r; expected positive number", name, value)
        return None
    if not math.isfinite(parsed) or parsed <= 0:
        logger.warning("Ignoring invalid %s=%r; expected positive number", name, value)
        return None
    return parsed


def _positive_int_from_env(name: str) -> int | None:
    value = os.environ.get(name)
    if value is None or not value.strip():
        return None
    try:
        parsed = int(value)
    except ValueError:
        logger.warning("Ignoring invalid %s=%r; expected positive integer", name, value)
        return None
    if parsed <= 0:
        logger.warning("Ignoring invalid %s=%r; expected positive integer", name, value)
        return None
    return parsed


def _budget_warn_pct() -> float:
    pct = _positive_float_from_env("GPTME_BUDGET_WARN_PCT")
    if pct is None:
        return DEFAULT_BUDGET_WARN_PCT
    if pct > 100:
        logger.warning(
            "Ignoring invalid GPTME_BUDGET_WARN_PCT=%r; expected 0-100",
            os.environ.get("GPTME_BUDGET_WARN_PCT"),
        )
        return DEFAULT_BUDGET_WARN_PCT
    return pct


def _total_tokens(costs: SessionCosts) -> int:
    return (
        costs.total_input_tokens
        + costs.total_output_tokens
        + costs.total_cache_read_tokens
        + costs.total_cache_creation_tokens
    )


def _budget_warning(
    costs: SessionCosts, turn_entries: list[CostEntry]
) -> tuple[str, str] | None:
    warn_pct = _budget_warn_pct()
    warn_fraction = warn_pct / 100
    turn_cost = sum(entry.cost for entry in turn_entries)
    turn_tokens = sum(
        entry.input_tokens
        + entry.output_tokens
        + entry.cache_read_tokens
        + entry.cache_creation_tokens
        for entry in turn_entries
    )
    warning_parts: list[str] = []
    log_parts: list[str] = []

    cost_budget = _positive_float_from_env("GPTME_SESSION_BUDGET_USD")
    if cost_budget is not None:
        total_cost = costs.total_cost
        prev_cost = total_cost - turn_cost
        warn_at = cost_budget * warn_fraction
        if prev_cost < warn_at <= total_cost:
            cache_hit_pct = costs.cache_hit_rate * 100
            warning_parts.append(
                f"Session cost reached ${total_cost:.2f} "
                f"({warn_pct:.0f}% of ${cost_budget:.2f} budget; "
                f"tokens: {costs.total_input_tokens:,}/{costs.total_output_tokens:,} in/out, "
                f"cache hit: {cache_hit_pct:.1f}%)"
            )
            log_parts.append(
                f"Session cost reached ${total_cost:.2f} "
                f"({warn_pct:.0f}% of ${cost_budget:.2f} budget)"
            )

    token_budget = _positive_int_from_env("GPTME_SESSION_BUDGET_TOKENS")
    if token_budget is not None:
        total_tokens = _total_tokens(costs)
        prev_tokens = total_tokens - turn_tokens
        warn_at_tokens = token_budget * warn_fraction
        if prev_tokens < warn_at_tokens <= total_tokens:
            warning_parts.append(
                f"Session token usage reached {total_tokens:,} "
                f"({warn_pct:.0f}% of {token_budget:,} token budget)"
            )
            log_parts.append(warning_parts[-1])

    if not warning_parts:
        return None
    return (
        f"<system_warning>{' '.join(warning_parts)}</system_warning>",
        " ".join(log_parts),
    )


def anthropic_cache_cold_warning(
    costs: SessionCosts | None,
    model: str | None,
    now: float | None = None,
) -> str | None:
    """Return a warning when the next Anthropic turn is likely cache-cold."""
    if not _is_direct_anthropic_model(model) or not costs:
        return None

    anthropic_entries = [
        entry for entry in costs.entries if _is_direct_anthropic_model(entry.model)
    ]
    if not anthropic_entries:
        return None

    # Only warn when cache was actually written; uncached requests have nothing cold
    if not any(entry.cache_creation_tokens > 0 for entry in anthropic_entries):
        return None

    last_timestamp = max(entry.timestamp for entry in anthropic_entries)
    age_seconds = (time.time() if now is None else now) - last_timestamp
    if age_seconds <= ANTHROPIC_CACHE_TTL_SECS:
        return None

    age_minutes = age_seconds / 60
    ttl_minutes = ANTHROPIC_CACHE_TTL_SECS // 60
    return (
        "Anthropic prompt cache likely cold "
        f"({age_minutes:.1f} min since last Anthropic turn; TTL {ttl_minutes} min)"
    )


def cache_cold_warning_hook(
    messages: list[Message],
    **kwargs: Any,
) -> Generator[Message | StopPropagation, None, None]:
    """Emit warning when Anthropic prompt cache is likely cold.

    Anthropic's prompt cache has a 5-minute TTL. After 5 minutes of inactivity,
    the next turn pays a full cache-miss cost. This hook detects the gap and
    warns the user before the cold-start turn is generated.

    Only warns if:
    - There has been at least one prior Anthropic turn (cache had a chance to warm)
    - The gap since the last Anthropic turn exceeds the 5-minute TTL

    Yields:
        Nothing — warning is stored for later injection via inject_pending_warning
    """
    costs = CostTracker.get_session_costs()
    if not costs or not costs.entries:
        return

    # Filter for Anthropic entries
    anthropic_entries = [
        e for e in costs.entries if _is_direct_anthropic_model(e.model)
    ]
    if not anthropic_entries:
        return  # No Anthropic turns yet — nothing to warm up

    # Only warn when cache was actually written; uncached requests have nothing cold
    if not any(e.cache_creation_tokens > 0 for e in anthropic_entries):
        return

    last_ts = max(e.timestamp for e in anthropic_entries)
    age = time.time() - last_ts

    if age > ANTHROPIC_CACHE_TTL_SECS:
        warning_text = (
            f"<system_warning>Anthropic prompt cache likely cold "
            f"({age / 60:.0f} min since last turn, TTL=5 min) — "
            f"next turn may incur higher cost</system_warning>"
        )
        _pending_warning_var.set(warning_text)
        logger.info(
            f"Anthropic cache cold warning: {age / 60:.0f} min since last turn "
            f"(TTL=5 min)"
        )

    yield from ()


def session_start_cost_tracking(
    logdir: Path, workspace: Path | None, initial_msgs: list[Message]
) -> Generator[Message | StopPropagation, None, None]:
    """Initialize cost tracking at session start.

    Args:
        logdir: Log directory path (used as session ID)
        workspace: Workspace directory path
        initial_msgs: Initial messages in the conversation

    Yields:
        Nothing - just initializes tracking
    """
    session_id = session_id_for_logdir(logdir)
    costs = CostTracker.ensure_session(session_id)
    logger.debug(f"Cost tracking started for session: {costs.session_id}")
    yield from ()


def record_turn_start_costs(
    manager: "LogManager",
) -> Generator[Message | StopPropagation, None, None]:
    """Remember how many cost entries existed before the current turn."""
    costs = CostTracker.get_session_costs()
    _turn_start_entry_count_var.set(len(costs.entries) if costs else 0)
    yield from ()


def cost_warning_hook(
    manager: "LogManager",
) -> Generator[Message | StopPropagation, None, None]:
    """Emit cost warnings when session cost crosses thresholds.

    Called after each message is processed. Checks if total session cost
    has crossed any warning thresholds and prints it to the user. The warning
    will be injected as a system message on the next user input.

    Args:
        manager: The LogManager for the current session

    Yields:
        Nothing - warning is stored for later injection
    """

    costs = CostTracker.get_session_costs()
    if not costs or not costs.entries:
        return

    total = costs.total_cost
    turn_start = _turn_start_entry_count_var.get()
    if turn_start is None:
        turn_start = len(costs.entries) - 1
    turn_start = min(turn_start, len(costs.entries))
    turn_entries = costs.entries[turn_start:]
    if not turn_entries:
        return

    # Find whether the completed turn crossed any threshold. A turn may contain
    # multiple LLM requests when the assistant uses tools.
    turn_cost = sum(entry.cost for entry in turn_entries)
    prev_cost = total - turn_cost

    if budget_warning := _budget_warning(costs, turn_entries):
        warning_text, log_text = budget_warning
        _pending_warning_var.set(warning_text)
        logger.info(log_text)
        yield from ()
        return

    for threshold in COST_WARNING_THRESHOLDS:
        if prev_cost < threshold <= total:
            # Crossed this threshold
            cache_hit_pct = costs.cache_hit_rate * 100
            warning_text = (
                f"<system_warning>Session cost reached ${total:.2f} "
                f"(tokens: {costs.total_input_tokens:,}/{costs.total_output_tokens:,} in/out, "
                f"cache hit: {cache_hit_pct:.1f}%)</system_warning>"
            )

            # Store warning to inject on next user message
            _pending_warning_var.set(warning_text)

            # Log the warning with full details
            logger.info(
                f"Session cost reached ${total:.2f} "
                f"(tokens: {costs.total_input_tokens:,} in / {costs.total_output_tokens:,} out, "
                f"cache: {costs.total_cache_read_tokens:,} read / {costs.total_cache_creation_tokens:,} created, "
                f"hit rate: {cache_hit_pct:.1f}%) "
                f"[threshold: ${threshold:.2f}]"
            )
            # Only emit one warning per request
            break

    yield from ()


def inject_pending_warning(
    messages: list[Message],
    **kwargs: Any,
) -> Generator[Message | StopPropagation, None, None]:
    """Inject pending cost warning before generating response.

    If a cost warning was triggered on the previous assistant response,
    inject it as a system message before generating the next response.
    This way the assistant sees the warning in context with the user's message.

    Args:
        messages: List of conversation messages
        **kwargs: Additional keyword arguments (workspace, manager, etc.)

    Yields:
        System message with pending warning if one exists
    """
    pending_warning = _pending_warning_var.get()
    should_inject = bool(messages and messages[-1].role == "user")

    if should_inject:
        cache_warning = anthropic_cache_cold_warning(
            CostTracker.get_session_costs(),
            kwargs.get("model"),
        )
        if cache_warning:
            from ..util import console

            console.log(f"[yellow]Warning: {cache_warning}[/yellow]")
            yield Message(
                "system",
                f"<system_warning>{cache_warning}</system_warning>",
                hide=True,
            )

    # Only inject if there's a pending warning and the last message is from user
    if pending_warning and should_inject:
        yield Message(
            "system",
            pending_warning,
            hide=True,
        )
        _pending_warning_var.set(None)  # Clear after injecting

    yield from ()


def session_end_cost_summary(
    manager: "LogManager", **kwargs
) -> Generator[Message | StopPropagation, None, None]:
    """Display brief cost summary at session end.

    Eviction of the process-wide cost window is *not* done here. SESSION_END
    can fire while another session still owns the conversation; the server
    drops the window from last-session teardown in SessionManager after
    re-checking that no sessions remain.

    Args:
        manager: The LogManager for the session
        **kwargs: Additional arguments (e.g., logdir)

    Yields:
        Nothing - just prints to console
    """
    from ..message import is_output_json, is_output_quiet
    from ..util import console

    # Quiet/JSON sessions (e.g. thread-mode subagents) must not write to the
    # shared process stdout, which the parent may be capturing.
    if is_output_json() or is_output_quiet():
        return

    costs = CostTracker.get_session_costs()
    if not costs or not costs.entries:
        return

    total = costs.total_cost
    if total == 0:
        return

    # Count turns (assistant responses)
    turns = len(costs.entries)

    # Final context size from last request (input + cache tokens)
    last = costs.entries[-1]
    final_context = (
        last.input_tokens + last.cache_read_tokens + last.cache_creation_tokens
    )

    # Format context size (use k suffix for readability)
    if final_context >= 1000:
        context_str = f"{final_context / 1000:.0f}k"
    else:
        context_str = str(final_context)

    # Brief summary on exit
    cache_pct = costs.cache_hit_rate * 100
    console.log(
        f"[dim]Session: ${total:.2f} | {turns} turns | "
        f"{context_str} context | {cache_pct:.0f}% cached[/dim]"
    )

    yield from ()


def register() -> None:
    """Register the cost awareness hooks with the hook system."""
    register_hook(
        "cost_awareness.session_start",
        HookType.SESSION_START,
        session_start_cost_tracking,
        priority=10,  # High priority to initialize early
    )
    register_hook(
        "cost_awareness.cache_cold_warning",
        HookType.GENERATION_PRE,
        cache_cold_warning_hook,
        priority=7,  # Must run before inject_pending_warning (priority=5) so warning is set before injection
    )
    register_hook(
        "cost_awareness.turn_start",
        HookType.TURN_PRE,
        record_turn_start_costs,
        priority=0,
    )
    register_hook(
        "cost_awareness.cost_warning",
        HookType.TURN_POST,
        cost_warning_hook,
        priority=0,  # Normal priority
    )
    register_hook(
        "cost_awareness.inject_warning",
        HookType.GENERATION_PRE,
        inject_pending_warning,
        priority=5,  # Runs after cache_cold_warning (priority=7) to inject any pending warning
    )
    register_hook(
        "cost_awareness.session_end",
        HookType.SESSION_END,
        session_end_cost_summary,
        priority=-10,  # Low priority to run last
    )
    logger.debug("Registered cost awareness hooks")
