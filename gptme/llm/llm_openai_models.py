from datetime import datetime, timezone
from typing import TYPE_CHECKING

from .llm_openai_models_deprecated import OPENAI_MODELS_DEPRECATED

if TYPE_CHECKING:
    from .models import _ModelDictMeta  # fmt: skip

# Active models only. Deprecated models are in llm_openai_models_deprecated.py
# and merged in below. They still work when explicitly requested via --model.

_OPENAI_MODELS_ACTIVE: dict[str, "_ModelDictMeta"] = {
    # GPT-6 Astra — flagship released 2026-09-03; 1.05M context.
    # $10/$50 per 1M (cache read $1); ``flex`` tier is half price, ``fast`` 2x.
    # https://openrouter.ai/openai/gpt-6-astra (pricing verified 2026-09-09)
    "gpt-6-astra": {
        "context": 1_050_000,
        "max_output": 128_000,
        "price_input": 10,
        "price_output": 50,
        "supports_vision": True,
        "supports_reasoning": True,
        "supports_responses_api": True,
        "supports_parallel_tool_calls": True,
        "supports_strict_tools": True,
        "preferred_edit_format": "diff",
    },
    # GPT-6.3 / 6.2 Astra — successors to GPT-6 Astra (prices verified 2026-12-26)
    # https://developers.openai.com/api/docs/models/gpt-6.3-astra
    "gpt-6.3-astra": {
        "context": 1_050_000,
        "max_output": 128_000,
        "price_input": 8,
        "price_output": 40,
        "price_cache_read": 0.4,
        "supports_vision": True,
        "supports_reasoning": True,
        "supports_responses_api": True,
        "supports_parallel_tool_calls": True,
        "supports_strict_tools": True,
        "preferred_edit_format": "diff",
        "knowledge_cutoff": datetime(2026, 5, 18, tzinfo=timezone.utc),
    },
    "gpt-6.2-astra": {
        "context": 1_050_000,
        "max_output": 128_000,
        "price_input": 8,
        "price_output": 40,
        "price_cache_read": 0.4,
        "supports_vision": True,
        "supports_reasoning": True,
        "supports_responses_api": True,
        "supports_parallel_tool_calls": True,
        "supports_strict_tools": True,
        "preferred_edit_format": "diff",
        "knowledge_cutoff": datetime(2026, 5, 18, tzinfo=timezone.utc),
    },
    # GPT-6.1 Terra — replaces GPT-5.6 Terra (prices verified 2026-12-26)
    # https://developers.openai.com/api/docs/models/gpt-6.1-terra
    "gpt-6.1-terra": {
        "context": 1_050_000,
        "max_output": 128_000,
        "price_input": 1,
        "price_output": 5,
        "price_cache_read": 0.05,
        "supports_vision": True,
        "supports_reasoning": True,
        "supports_responses_api": True,
        "supports_parallel_tool_calls": True,
        "supports_strict_tools": True,
        "preferred_edit_format": "diff",
        "knowledge_cutoff": datetime(2026, 6, 1, tzinfo=timezone.utc),
    },
    # GPT-6.2 Sol — successor to GPT-6.1 Sol at the same list price. 1.05M context.
    # $2/$10 per 1M (cache read $0.10).
    # https://openrouter.ai/openai/gpt-6.2-sol (pricing verified 2026-11-26)
    "gpt-6.2-sol": {
        "context": 1_050_000,
        "max_output": 128_000,
        "price_input": 2,
        "price_output": 10,
        "price_cache_read": 0.10,
        "supports_vision": True,
        "supports_reasoning": True,
        "supports_responses_api": True,
        "supports_parallel_tool_calls": True,
        "supports_strict_tools": True,
        "preferred_edit_format": "diff",
    },
    # GPT-6.1 Sol — current workhorse tier, near-Astra performance at a fraction
    # of the price; succeeds GPT-6 Sol / GPT-5.6 Sol. 1.05M context.
    # $2/$10 per 1M (cache read $0.10).
    # https://openrouter.ai/openai/gpt-6.1-sol (pricing verified 2026-10-02)
    "gpt-6.1-sol": {
        "context": 1_050_000,
        "max_output": 128_000,
        "price_input": 2,
        "price_output": 10,
        "price_cache_read": 0.10,
        "supports_vision": True,
        "supports_reasoning": True,
        "supports_responses_api": True,
        "supports_parallel_tool_calls": True,
        "supports_strict_tools": True,
        "preferred_edit_format": "diff",
    },
    # GPT-6 Sol — cost-efficient high-end tier, below flagship Astra, above Luna.
    # 1.05M context. $2/$10 per 1M (cache read $0.20).
    # https://openrouter.ai/openai/gpt-6-sol (pricing verified 2026-09-23)
    "gpt-6-sol": {
        "context": 1_050_000,
        "max_output": 128_000,
        "price_input": 2,
        "price_output": 10,
        "supports_vision": True,
        "supports_reasoning": True,
        "supports_responses_api": True,
        "supports_parallel_tool_calls": True,
        "supports_strict_tools": True,
        "preferred_edit_format": "diff",
    },
    # GPT-6 Luna — fast, cost-efficient tier for high-volume/latency-sensitive work.
    # 1.05M context. $0.10/$0.50 per 1M (cache read $0.01).
    # https://openrouter.ai/openai/gpt-6-luna (pricing verified 2026-09-23)
    "gpt-6-luna": {
        "context": 1_050_000,
        "max_output": 128_000,
        "price_input": 0.1,
        "price_output": 0.5,
        "supports_vision": True,
        "supports_reasoning": True,
        "supports_responses_api": True,
        "supports_parallel_tool_calls": True,
        "supports_strict_tools": True,
        "preferred_edit_format": "diff",
    },
    # GPT-5.6 — three-tier family released July 2026, 1M context, 128K max output
    # https://developers.openai.com/api/docs/changelog
    # Sol=flagship, Terra=balanced, Luna=fastest/cheapest. Alias gpt-5.6 -> sol.
    "gpt-5.6-sol": {
        "context": 1_000_000,
        "max_output": 128_000,
        "price_input": 5,
        "price_output": 30,
        "supports_vision": True,
        "supports_reasoning": True,
        "supports_responses_api": True,
        "supports_parallel_tool_calls": True,
        "supports_strict_tools": True,
        "preferred_edit_format": "diff",
        "knowledge_cutoff": datetime(2026, 2, 16, tzinfo=timezone.utc),
    },
    "gpt-5.6-terra": {
        "context": 1_000_000,
        "max_output": 128_000,
        # 20% price cut effective 2026-07-30
        # https://developers.openai.com/api/docs/models/gpt-5.6-terra
        "price_input": 2,
        "price_output": 12,
        "supports_vision": True,
        "supports_reasoning": True,
        "supports_responses_api": True,
        "supports_parallel_tool_calls": True,
        "supports_strict_tools": True,
        "preferred_edit_format": "diff",
        "knowledge_cutoff": datetime(2026, 2, 16, tzinfo=timezone.utc),
    },
    "gpt-5.6-luna": {
        "context": 1_000_000,
        "max_output": 128_000,
        "price_input": 0.2,
        "price_output": 1.2,
        "supports_vision": True,
        "supports_reasoning": True,
        "supports_responses_api": True,
        "supports_parallel_tool_calls": True,
        "supports_strict_tools": True,
        "preferred_edit_format": "diff",
        "knowledge_cutoff": datetime(2026, 2, 16, tzinfo=timezone.utc),
    },
    # GPT-5.5 — flagship released April 2026, 1M context
    # https://developers.openai.com/api/docs/changelog
    "gpt-5.5": {
        "context": 1_000_000,
        "max_output": 128_000,
        "price_input": 5,
        "price_output": 30,
        "supports_vision": True,
        "supports_reasoning": True,
        "supports_responses_api": True,
        "supports_parallel_tool_calls": True,
        "supports_strict_tools": True,
        "preferred_edit_format": "diff",
    },
    # GPT-5
    "gpt-5": {
        "context": 400_000,
        "max_output": 128_000,
        "price_input": 1.25,  # $0.13 for cached inputs
        "price_output": 10,
        "supports_vision": True,
        "supports_reasoning": True,
        "supports_responses_api": True,
        "supports_parallel_tool_calls": True,
        "supports_strict_tools": True,
        "preferred_edit_format": "diff",
        "knowledge_cutoff": datetime(2024, 9, 30, tzinfo=timezone.utc),
    },
    "gpt-5-nano": {
        "context": 400_000,
        "max_output": 128_000,
        "price_input": 0.05,  # $0.005 for cached inputs
        "price_output": 0.4,
        "supports_vision": True,
        "supports_reasoning": True,
        "supports_responses_api": True,
        "supports_parallel_tool_calls": True,
        "supports_strict_tools": True,
        "preferred_edit_format": "whole",
        "knowledge_cutoff": datetime(2024, 5, 31, tzinfo=timezone.utc),
    },
    # GPT-4.1
    "gpt-4.1": {
        "context": 1_047_576,
        "max_output": 32_768,
        "price_input": 2,
        "price_output": 8,
        "supports_vision": True,
        "supports_parallel_tool_calls": True,
        "supports_strict_tools": True,
        "preferred_edit_format": "diff",
        "knowledge_cutoff": datetime(2024, 6, 1, tzinfo=timezone.utc),
    },
    "gpt-4.1-mini": {
        "context": 1_047_576,
        "max_output": 32_768,
        "price_input": 0.4,
        "price_output": 1.6,
        "supports_vision": True,
        "supports_parallel_tool_calls": True,
        "supports_strict_tools": True,
        # "diff" despite "mini" in name — GPT-4.1-mini (Apr 2025) is a newer, more capable
        # generation than gpt-4o-mini, with substantially better instruction-following.
        "preferred_edit_format": "diff",
        "knowledge_cutoff": datetime(2024, 6, 1, tzinfo=timezone.utc),
    },
    "gpt-4.1-nano": {
        "context": 1_047_576,
        "max_output": 32_768,
        "price_input": 0.1,
        "price_output": 0.4,
        "supports_vision": True,
        "supports_parallel_tool_calls": True,
        "supports_strict_tools": True,
        "preferred_edit_format": "whole",
        "knowledge_cutoff": datetime(2024, 6, 1, tzinfo=timezone.utc),
    },
    # GPT-4o (alias -> gpt-4o-2024-08-06)
    # https://platform.openai.com/docs/models/gpt-4o (verified 2026-11-24):
    # $2.50/$10 per 1M tokens, 16,384 max output. The $5/$15 that used to sit
    # here was the 2024-05-13 snapshot price, so estimates read ~2x high.
    "gpt-4o": {
        "context": 128_000,
        "max_output": 16_384,
        "price_input": 2.5,
        "price_output": 10,
        "supports_vision": True,
        "supports_parallel_tool_calls": True,
        "supports_strict_tools": True,
        "preferred_edit_format": "diff",
        # October 2023
        "knowledge_cutoff": datetime(2023, 10, 1, tzinfo=timezone.utc),
    },
    # GPT-4o mini
    "gpt-4o-mini": {
        "context": 128_000,
        "price_input": 0.15,
        "price_output": 0.6,
        "supports_vision": True,
        "supports_strict_tools": True,
        "preferred_edit_format": "whole",
        "knowledge_cutoff": datetime(2023, 10, 1, tzinfo=timezone.utc),
    },
    # OpenAI o4-mini
    "o4-mini": {
        "context": 200_000,
        "max_output": 100_000,
        "price_input": 1.1,
        "price_output": 4.4,
        "supports_vision": True,
        "supports_reasoning": True,
        "supports_strict_tools": True,
        "preferred_edit_format": "diff",
    },
    # OpenAI o3
    "o3": {
        "context": 200_000,
        "max_output": 100_000,
        "price_input": 2,
        "price_output": 8,
        "supports_vision": True,
        "supports_reasoning": True,
        "supports_strict_tools": True,
        "preferred_edit_format": "diff",
    },
    "o3-mini": {
        "context": 200_000,
        "max_output": 100_000,
        "price_input": 1.1,
        "price_output": 4.4,
        "supports_reasoning": True,
        "supports_strict_tools": True,
        "preferred_edit_format": "diff",
    },
    # OpenAI o1
    "o1": {
        "context": 200_000,
        "max_output": 100_000,
        "price_input": 15,
        "price_output": 60,
        "supports_reasoning": True,
        "supports_strict_tools": True,
        "preferred_edit_format": "diff",
    },
}

# Merge active + deprecated into the public dict
OPENAI_MODELS: dict[str, "_ModelDictMeta"] = {
    **_OPENAI_MODELS_ACTIVE,
    **OPENAI_MODELS_DEPRECATED,
}

# OpenAI Codex / Responses API models.
# These models use the Responses API (not Chat Completions), and are accessed
# via the ChatGPT subscription (openai-subscription provider). Prices reflect
# API-equivalent cost for comparison. models.py adds default_tool_format="tool".
# Reasoning level suffix (e.g., :high) is stripped at lookup time in get_model().
OPENAI_SUBSCRIPTION_MODELS: dict[str, "_ModelDictMeta"] = {
    # GPT-6.3 / 6.2 Astra — successors to GPT-6 Astra. Not in every ChatGPT plan.
    # https://developers.openai.com/api/docs/models/gpt-6.3-astra
    "gpt-6.3-astra": {
        "context": 1_050_000,
        "max_output": 128_000,
        "price_input": 8,
        "price_output": 40,
        "price_cache_read": 0.4,
        "supports_vision": True,
        "supports_reasoning": True,
        "supports_parallel_tool_calls": True,
        "preferred_edit_format": "diff",
        "knowledge_cutoff": datetime(2026, 5, 18, tzinfo=timezone.utc),
    },
    "gpt-6.2-astra": {
        "context": 1_050_000,
        "max_output": 128_000,
        "price_input": 8,
        "price_output": 40,
        "price_cache_read": 0.4,
        "supports_vision": True,
        "supports_reasoning": True,
        "supports_parallel_tool_calls": True,
        "preferred_edit_format": "diff",
        "knowledge_cutoff": datetime(2026, 5, 18, tzinfo=timezone.utc),
    },
    # GPT-6 Astra — flagship (released 2026-09-03), served on ChatGPT Plus/Pro
    # via Codex OAuth (needs a current token; older tokens report the model
    # as requiring a newer client). $10/$50 API-equivalent, flat-rate here.
    "gpt-6-astra": {
        "context": 1_050_000,
        "max_output": 128_000,
        "price_input": 10,
        "price_output": 50,
        "supports_vision": True,
        "supports_reasoning": True,
        "supports_parallel_tool_calls": True,
        "preferred_edit_format": "diff",
    },
    # GPT-6.2 Sol — served on ChatGPT Plus/Pro via Codex OAuth.
    # $2/$10 API-equivalent, flat-rate here.
    "gpt-6.2-sol": {
        "context": 1_050_000,
        "max_output": 128_000,
        "price_input": 2,
        "price_output": 10,
        "price_cache_read": 0.10,
        "supports_vision": True,
        "supports_reasoning": True,
        "supports_parallel_tool_calls": True,
        "preferred_edit_format": "diff",
    },
    # GPT-6.1 Sol — current workhorse tier, served on ChatGPT Plus/Pro via
    # Codex OAuth. $2/$10 API-equivalent, flat-rate here.
    "gpt-6.1-sol": {
        "context": 1_050_000,
        "max_output": 128_000,
        "price_input": 2,
        "price_output": 10,
        "price_cache_read": 0.10,
        "supports_vision": True,
        "supports_reasoning": True,
        "supports_parallel_tool_calls": True,
        "preferred_edit_format": "diff",
    },
    # GPT-6.1 Terra — replaces GPT-5.6 Terra
    # https://developers.openai.com/api/docs/models/gpt-6.1-terra
    "gpt-6.1-terra": {
        "context": 1_050_000,
        "max_output": 128_000,
        "price_input": 1,
        "price_output": 5,
        "price_cache_read": 0.05,
        "supports_vision": True,
        "supports_reasoning": True,
        "supports_parallel_tool_calls": True,
        "preferred_edit_format": "diff",
        "knowledge_cutoff": datetime(2026, 6, 1, tzinfo=timezone.utc),
    },
    # GPT-6 Sol and Luna. Luna is the one OpenAI names for the Free and Go plans.
    # https://learn.chatgpt.com/docs/models
    "gpt-6-sol": {
        "context": 1_050_000,
        "max_output": 128_000,
        "price_input": 2,
        "price_output": 10,
        "price_cache_read": 0.2,
        "supports_vision": True,
        "supports_reasoning": True,
        "supports_parallel_tool_calls": True,
        "preferred_edit_format": "diff",
        "knowledge_cutoff": datetime(2026, 4, 20, tzinfo=timezone.utc),
    },
    "gpt-6-luna": {
        "context": 1_050_000,
        "max_output": 128_000,
        "price_input": 0.1,
        "price_output": 0.5,
        "price_cache_read": 0.01,
        "supports_vision": True,
        "supports_reasoning": True,
        "supports_parallel_tool_calls": True,
        "preferred_edit_format": "diff",
        "knowledge_cutoff": datetime(2026, 5, 18, tzinfo=timezone.utc),
    },
    # GPT-5.6 Sol — flagship tier of the Sol/Terra/Luna family (GA: 2026-07-09)
    # https://openai.com/index/previewing-gpt-5-6-sol/
    # Sol: $5/$30 per 1M; +5.8 pts above GPT-5.5 on Agents' Last Exam (52.7%)
    # ChatGPT-account (Plus/Pro) auth rejects the bare "gpt-5.6" alias with a
    # 400; the bare name is aliased to this entry via MODEL_ALIASES.
    "gpt-5.6-sol": {
        "context": 1_000_000,
        "max_output": 128_000,
        "price_input": 5,
        "price_output": 30,
        "supports_vision": True,
        "supports_reasoning": True,
        "supports_parallel_tool_calls": True,
        "preferred_edit_format": "diff",
        "knowledge_cutoff": datetime(2026, 2, 16, tzinfo=timezone.utc),
    },
    # GPT-5.6 Terra — balanced tier; matches GPT-5.5 quality at ~half the price
    "gpt-5.6-terra": {
        "context": 1_000_000,
        "max_output": 128_000,
        # 20% price cut effective 2026-07-30
        # https://developers.openai.com/api/docs/models/gpt-5.6-terra
        "price_input": 2,
        "price_output": 12,
        "supports_vision": True,
        "supports_reasoning": True,
        "supports_parallel_tool_calls": True,
        "preferred_edit_format": "diff",
        "knowledge_cutoff": datetime(2026, 2, 16, tzinfo=timezone.utc),
    },
    # GPT-5.6 Luna — fast/cheap tier; positioned above GPT-5.4 in capability
    "gpt-5.6-luna": {
        "context": 1_000_000,
        "max_output": 128_000,
        "price_input": 0.2,
        "price_output": 1.2,
        "supports_vision": True,
        "supports_reasoning": True,
        "supports_parallel_tool_calls": True,
        "preferred_edit_format": "diff",
        "knowledge_cutoff": datetime(2026, 2, 16, tzinfo=timezone.utc),
    },
    # Everything below is refused with a ChatGPT login ("not supported when using
    # Codex with a ChatGPT account"). OpenAI's dates: 5.5 on 2026-10-14, 5.3 Codex
    # Spark on 2026-09-14, 5.4 on 2026-08-31, 5.2 and 5.3 Codex before that; the
    # others were tried on 2026-12-26. https://learn.chatgpt.com/docs/models
    # Most still work with an API key.
    # GPT-5.5 Pro — Responses API only, "more compute to think harder"
    # https://developers.openai.com/api/docs/changelog
    "gpt-5.5-pro": {
        "deprecated": True,
        "context": 1_000_000,
        "max_output": 128_000,
        "price_input": 30,
        "price_output": 180,
        "supports_vision": True,
        "supports_reasoning": True,
        "supports_parallel_tool_calls": True,
        "preferred_edit_format": "diff",
    },
    # GPT-5.5 — flagship released April 2026, 1M context
    # https://developers.openai.com/api/docs/changelog
    "gpt-5.5": {
        "deprecated": True,
        "context": 1_000_000,
        "max_output": 128_000,
        "price_input": 5,
        "price_output": 30,
        "supports_vision": True,
        "supports_reasoning": True,
        "supports_parallel_tool_calls": True,
        "preferred_edit_format": "diff",
    },
    # GPT-5.4 — 1M context
    "gpt-5.4": {
        "deprecated": True,
        "context": 1_050_000,
        "max_output": 128_000,
        "price_input": 2.5,
        "price_output": 15,
        "supports_vision": True,
        "supports_reasoning": True,
        "preferred_edit_format": "diff",
        "knowledge_cutoff": datetime(2025, 8, 31, tzinfo=timezone.utc),
    },
    # GPT-5.3 Codex — top-tier agentic coding model
    "gpt-5.3-codex": {
        "deprecated": True,
        "context": 400_000,
        "max_output": 128_000,
        "price_input": 1.75,
        "price_output": 14,
        "supports_vision": True,
        "supports_reasoning": True,
        "preferred_edit_format": "diff",
        "knowledge_cutoff": datetime(2025, 8, 31, tzinfo=timezone.utc),
    },
    # GPT-5.3 Codex Spark — fast text-only coding (1000+ tok/s)
    "gpt-5.3-codex-spark": {
        "deprecated": True,
        "context": 128_000,
        "max_output": 128_000,
        "supports_reasoning": True,
        "preferred_edit_format": "whole",
        "knowledge_cutoff": datetime(2025, 8, 31, tzinfo=timezone.utc),
    },
    # GPT-5.2
    "gpt-5.2": {
        "deprecated": True,
        "context": 400_000,
        "max_output": 128_000,
        "price_input": 1.75,
        "price_output": 14,
        "supports_vision": True,
        "supports_reasoning": True,
        "preferred_edit_format": "diff",
        "knowledge_cutoff": datetime(2025, 8, 31, tzinfo=timezone.utc),
    },
    # GPT-5.2 Codex — agentic coding variant of 5.2
    "gpt-5.2-codex": {
        "deprecated": True,
        "context": 400_000,
        "max_output": 128_000,
        "price_input": 1.75,
        "price_output": 14,
        "supports_vision": True,
        "supports_reasoning": True,
        "preferred_edit_format": "diff",
        "knowledge_cutoff": datetime(2025, 8, 31, tzinfo=timezone.utc),
    },
    # GPT-5.1 Codex Max — multi-context-window compaction
    "gpt-5.1-codex-max": {
        "deprecated": True,
        "context": 400_000,
        "max_output": 128_000,
        "price_input": 1.25,
        "price_output": 10,
        "supports_vision": True,
        "supports_reasoning": True,
        "preferred_edit_format": "diff",
        "knowledge_cutoff": datetime(2024, 9, 30, tzinfo=timezone.utc),
    },
    # GPT-5.1 Codex — agentic coding variant of 5.1
    "gpt-5.1-codex": {
        "deprecated": True,
        "context": 400_000,
        "max_output": 128_000,
        "price_input": 1.25,
        "price_output": 10,
        "supports_vision": True,
        "supports_reasoning": True,
        "preferred_edit_format": "diff",
        "knowledge_cutoff": datetime(2024, 9, 30, tzinfo=timezone.utc),
    },
    # GPT-5.1 Codex Mini — smaller/cheaper coding variant
    "gpt-5.1-codex-mini": {
        "deprecated": True,
        "context": 400_000,
        "max_output": 128_000,
        "price_input": 0.25,
        "price_output": 2,
        "supports_vision": True,
        "supports_reasoning": True,
        "preferred_edit_format": "diff",
        "knowledge_cutoff": datetime(2024, 9, 30, tzinfo=timezone.utc),
    },
    # GPT-5.1
    "gpt-5.1": {
        "deprecated": True,
        "context": 400_000,
        "max_output": 128_000,
        "price_input": 1.25,
        "price_output": 10,
        "supports_vision": True,
        "supports_reasoning": True,
        "preferred_edit_format": "diff",
        "knowledge_cutoff": datetime(2024, 9, 30, tzinfo=timezone.utc),
    },
}
