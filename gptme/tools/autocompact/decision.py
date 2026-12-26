"""Compaction decision logic — decides when and how to compact.

Provides estimation of potential savings and decision functions
for triggering auto-compaction.
"""

import logging
from typing import Literal

from ...llm.models import ModelMeta, get_default_model, get_model
from ...message import Message, len_tokens
from ...util.context_budget import get_context_budget, get_request_input_limit
from ...util.context_measurement import (
    measure_context_tokens,
    measure_provider_overhead,
)
from ...util.reduce import _utf8_bound, message_contains_tool_use
from .engine import _has_reasoning_block, _is_tool_output, _previous_visible_message

logger = logging.getLogger(__name__)

# Minimum savings threshold - don't compact unless we can achieve meaningful savings
# This prevents triggering compaction that only saves a few percent (not worth cache invalidation)
MIN_SAVINGS_RATIO = 0.10  # Require at least 10% savings to justify compaction

# Hysteresis: after a budget-triggered compaction, trim toward this fraction of
# the budget rather than the trigger itself. Without headroom a trim that lands
# just below the budget re-triggers on the very next step, busting the cache
# again for a few percent of savings. Direct callers of the engine keep the
# previous behaviour unless they opt in (``target_ratio=1.0`` default).
TRIM_TARGET_RATIO = 0.7

# Leave room for the normal tool loop to save durable state before compaction.
REMINDER_RATIO = 0.9

# Compact at this share of the ``limit_log`` cut-off, so that the next message
# does not cross it before compaction has run.
_REQUEST_LIMIT_RATIO = 0.95

CompactAction = Literal["none", "rule_based", "summarize"]


def estimate_compaction_savings(
    log: list[Message],
    limit: int | None = None,
    max_tool_result_tokens: int = 2000,
    reasoning_strip_age_threshold: int = 5,
    assistant_compression_age_threshold: int = 3,
    assistant_compression_min_tokens: int = 1000,
    keep_head: int = 0,
) -> tuple[int, int, int]:
    """
    Estimate potential savings from auto-compaction without actually compacting.

    Args:
        log: The conversation log to estimate savings for
        limit: Token limit (defaults to 90% of model context)
        max_tool_result_tokens: Threshold for "massive" tool results
        reasoning_strip_age_threshold: Distance from end before stripping reasoning
        assistant_compression_age_threshold: Distance from end before compressing assistant messages
        assistant_compression_min_tokens: Minimum tokens for assistant message compression

    Returns:
        Tuple of (total_tokens, estimated_savings, savings_from_reasoning)

    This allows us to decide if compaction is worth the cost (cache invalidation)
    before actually triggering it.

    Note: Estimation matches actual compaction logic:
    - Phase 0: Stale tool-output stubbing (only when over/close to limit)
    - Phase 1: Reasoning stripping (always applied to old messages)
    - Phase 2: Tool result removal (only when over/close to limit)
    - Phase 3: Assistant message compression (only when over/close to limit)
    """

    model = get_default_model() or get_model("gpt-4")
    total_tokens = len_tokens(log, model.model)

    if limit is None:
        limit = get_context_budget(
            model.context,
            max_output=model.max_output or 8192,
            model_id=model.full,
            model_context_budget=model.context_budget,
        )

    # Convert the request-token budget into stored-text units by subtracting
    # non-reclaimable provider overhead (tool schemas, chat template, etc.),
    # so this gate uses the same units as should_auto_compact's provider-anchored
    # trigger.
    has_ui_only = any(m.ui_only for m in log)
    visible_tokens = (
        len_tokens([m for m in log if not m.ui_only], model.model)
        if has_ui_only
        else total_tokens
    )
    provider_overhead = measure_provider_overhead(log, model.full, model.model)
    effective_limit = limit - provider_overhead

    # The configured budget is the sole compaction trigger.
    would_remove_tool_results = visible_tokens >= effective_limit

    # Phase 0 runs first in auto_compact_log; estimate it on the original log
    # and run later-phase estimates on the stubbed log so we don't double-count
    # a 200–2000 token stale output as both a Phase 0 stub and a Phase 2 cut.
    # Do not pass logdir: estimation must not write tool-output files.
    # for_estimate=True uses the recovery-path template with a placeholder
    # so savings match the persisted form (short stubs overestimate).
    estimated_phase0_savings = 0
    work_log = log
    if would_remove_tool_results:
        from .engine import prune_stale_tool_outputs

        work_log, estimated_phase0_savings = prune_stale_tool_outputs(
            log, model.model, keep_head=keep_head, for_estimate=True
        )
        # Engine rechecks the budget after Phase 0 and skips Phase 2/3 when
        # stubbing already brought the log under limit. Match that here so we
        # don't count Phase 2 savings the engine would never take.
        work_visible_tokens = (
            len_tokens([m for m in work_log if not m.ui_only], model.model)
            if has_ui_only
            else len_tokens(work_log, model.model)
        )
        would_remove_tool_results = work_visible_tokens >= effective_limit

    log_length = len(work_log)
    estimated_tool_result_savings = 0
    # Age-based reasoning stripping is no longer part of the default compaction
    # path (it edits the provider-visible prefix before retained signed reasoning
    # blocks), so it contributes nothing to the estimate. The third return value
    # is kept at zero for API compatibility.
    estimated_reasoning_savings = 0
    estimated_compression_savings = 0

    for idx, msg in enumerate(work_log):
        # Match the engine: the protected ``keep_head`` prefix is never trimmed
        # (see ``auto_compact_log``), so savings from messages inside it must not
        # be counted here. Otherwise the estimate can select ``rule_based`` for
        # savings the engine cannot realize, and the post-hoc savings gate then
        # rejects the view — leaving the log over budget until provider overflow.
        if msg.pinned or msg.ui_only or idx < keep_head:
            continue

        msg_tokens = len_tokens(msg.content, model.model)
        distance_from_end = log_length - idx - 1

        # Phase 2: Estimate massive tool result removal savings
        # CRITICAL: Only count if we would actually remove tool results
        if (
            would_remove_tool_results
            and _is_tool_output(msg, _previous_visible_message(work_log, idx))
            and msg_tokens > max_tool_result_tokens
        ):
            # Tool results get reduced to summary (~200 tokens)
            estimated_tool_result_savings += msg_tokens - 200

        # Phase 3: Estimate assistant message compression savings
        # Only for older messages (distance >= threshold) with enough tokens.
        # The engine skips tool-call and reasoning-bearing messages (rewriting
        # them breaks tool-call pairs or provider signatures), so they must
        # not count here either.
        if (
            would_remove_tool_results
            and distance_from_end >= assistant_compression_age_threshold
            and msg.role == "assistant"
            and not message_contains_tool_use(msg)
            and not _has_reasoning_block(msg.content)
            and msg_tokens > assistant_compression_min_tokens
        ):
            # Compression targets 70% of original, so saves ~30%
            estimated_compression_savings += int(msg_tokens * 0.3)

    total_estimated_savings = (
        estimated_phase0_savings
        + estimated_tool_result_savings
        + estimated_reasoning_savings
        + estimated_compression_savings
    )
    return total_tokens, total_estimated_savings, estimated_reasoning_savings


def _near_request_limit(log: list[Message], model: ModelMeta) -> bool:
    """Whether ``limit_log`` is about to drop messages from this log."""
    threshold = int(_REQUEST_LIMIT_RATIO * get_request_input_limit(model))
    visible = [m for m in log if not m.ui_only]
    # The byte bound is cheap and avoids tokenizing logs that surely fit.
    return (
        _utf8_bound(visible) >= threshold
        and len_tokens(visible, model.model) >= threshold
    )


def should_auto_compact(
    log: list[Message],
    limit: int | None = None,
    keep_head: int = 0,
    measured_tokens: int | None = None,
) -> CompactAction:
    """
    Check if a log should be auto-compacted.

    Returns:
        "rule_based" if the log would benefit from rule-based auto-compacting,
        "summarize" if the conversation is over-limit but rule-based savings are too low
            (LLM-powered summarization should be used instead),
        "none" if no compaction is needed.

    Auto-compacting is triggered when the conversation reaches the resolved budget.
    Rule-based compaction is selected only when estimated savings exceed
    ``MIN_SAVINGS_RATIO``; otherwise the LLM summarizer handles the same trigger.
    """

    model = get_default_model() or get_model("gpt-4")
    if limit is None:
        limit = get_context_budget(
            model.context,
            max_output=model.max_output or 8192,
            model_id=model.full,
            model_context_budget=model.context_budget,
        )

    total_tokens = (
        measured_tokens
        if measured_tokens is not None
        else measure_context_tokens(log, model.full)
    )

    # One budget means one trigger: no separate provider-window fraction.
    would_trigger = total_tokens >= limit

    # ``limit_log`` cuts by the local estimate. When the provider counts fewer
    # tokens than that (common for non-English text), it starts dropping the
    # oldest messages first, which also keeps the provider count under the
    # budget for good. Compact before that happens.
    if not would_trigger:
        would_trigger = _near_request_limit(log, model)

    if not would_trigger:
        return "none"

    # Second check: estimate if savings would be worth it
    total, estimated_savings, reasoning_savings = estimate_compaction_savings(
        log, limit, keep_head=keep_head
    )
    # Compare trim savings against the stored-text total the engine will
    # actually shrink, not the larger provider-reported count: a trim saving
    # >10% of stored text must not fail the gate just because provider overhead
    # (tool schemas, etc.) inflated the denominator.
    savings_ratio = estimated_savings / total if total > 0 else 0

    if savings_ratio < MIN_SAVINGS_RATIO:
        logger.info(
            f"Skipping rule-based auto-compact: estimated savings {savings_ratio:.1%} "
            f"({estimated_savings} tokens) below threshold {MIN_SAVINGS_RATIO:.0%}. "
            f"Will use LLM-powered summarization instead."
        )
        return "summarize"

    # Non-reclaimable provider overhead (tool schemas, chat template, etc.) is
    # untouched by rule-based trimming. When provider overhead is present and
    # even all estimated trim savings still leave the provider-measured context
    # at or above budget, fall back to LLM summarization instead of picking a
    # trim that cannot satisfy the budget.
    provider_overhead = measure_provider_overhead(log, model.full, model.model)
    if provider_overhead > 0 and total_tokens - estimated_savings >= limit:
        logger.info(
            f"Skipping rule-based auto-compact: estimated savings ({estimated_savings} tokens) "
            f"leave provider-measured context at {total_tokens - estimated_savings} tokens "
            f"(>= budget {limit}). Will use LLM-powered summarization instead."
        )
        return "summarize"

    logger.debug(
        f"Auto-compact viable: estimated {savings_ratio:.1%} savings "
        f"({estimated_savings} tokens, {reasoning_savings} from reasoning)"
    )
    return "rule_based"
