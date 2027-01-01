from datetime import datetime, timezone
from typing import Literal

from ..llm_anthropic_models_deprecated import ANTHROPIC_MODELS_DEPRECATED
from ..llm_openai_models import OPENAI_MODELS, OPENAI_SUBSCRIPTION_MODELS
from .types import PROVIDERS, PriceTier, Provider, _ModelDictMeta


def _mark_subscription(models: dict[str, _ModelDictMeta]) -> dict[str, _ModelDictMeta]:
    """Mark all models in a dict as subscription-priced (zero marginal USD cost)."""
    return {
        name: {**props, "pricing_type": "subscription"}
        for name, props in models.items()
    }


def _set_tool_format(
    models: dict[str, _ModelDictMeta], tool_format: Literal["markdown", "xml", "tool"]
) -> dict[str, _ModelDictMeta]:
    """Stamp a default_tool_format on all models that don't already have one."""
    return {
        name: props
        if props.get("default_tool_format")
        else {**props, "default_tool_format": tool_format}
        for name, props in models.items()
    }


def _mark_parallel(
    models: dict[str, _ModelDictMeta],
    exceptions: frozenset[str] = frozenset(),
) -> dict[str, _ModelDictMeta]:
    """Stamp supports_parallel_tool_calls=True unless the model already sets it
    or its name is in the exceptions set.

    An explicit per-model value still wins, so a later model that does *not*
    support parallel can opt out by setting the key to False.
    The exceptions set lets a provider-wide stamp skip models that are not
    individually verified (e.g. older or lite variants).
    """
    return {
        name: props
        if "supports_parallel_tool_calls" in props or name in exceptions
        else {**props, "supports_parallel_tool_calls": True}
        for name, props in models.items()
    }


# Models within PARALLEL_TOOL_PROVIDERS that are NOT individually verified to
# support parallel tool calls. Provider-wide stamping is skipped for these.
# Keys match the model name as it appears in _MODELS_RAW (no provider prefix).
# Docs audited 2026-08:
#   gemini lite/experimental: not listed at
#     https://ai.google.dev/gemini-api/docs/function-calling#parallel_function_calling
#   grok-2-vision-1212: older vision model predating xAI's parallel tool-call support
PARALLEL_TOOL_CALL_EXCEPTIONS: frozenset[str] = frozenset(
    {
        # Gemini — older / lite / experimental variants not individually verified
        "gemini-1.5-flash-latest",
        "gemini-2.0-flash-lite",
        "gemini-2.0-flash-thinking-exp-01-21",
        "gemini-2.5-flash-lite",
        "gemini-3.5-flash-lite",
        # xAI — grok-2 vision is an older model predating parallel tool-call docs
        "grok-2-vision-1212",
    }
)

# Providers that route through the OpenAI-compatible function-calling API — stamp
# default_tool_format="tool" on every model that doesn't already have one set.
# Anthropic and mock are excluded: anthropic uses the Anthropic SDK (not OpenAI-compat),
# and mock models are test-only stubs that don't need a tool format preference.
# Exported (no leading underscore) so resolution.py can apply it to dynamic fallbacks.
OPENAI_COMPAT_PROVIDERS: frozenset[str] = frozenset(
    {
        "openai",
        "openai-subscription",
        "gemini",
        "deepseek",
        "groq",
        "xai",
        "grok-subscription",
        "moonshot",
        "requesty",
        "opencode-go",
        "openrouter",
        "nvidia",
        "azure",
        "local",
        # gptme.ai proxies to various backends, but the client itself talks to it
        # via the OpenAI-compatible API (see llm_openai.py) — same fallback applies
        # when dynamic fetch fails/misses and no static registry entry exists.
        "gptme",
    }
)

# Providers whose official docs state that current models can emit multiple
# tool calls in one response. Applied at MODELS construction so it cannot
# drift from the static dicts. Mixed providers (openrouter, groq) are stamped
# per-model instead: Groq's own table is model-specific (llama-3.3 Yes,
# gpt-oss No), and OpenRouter aliases a mix of backends.
# Docs:
#   gemini: https://ai.google.dev/gemini-api/docs/function-calling#parallel_function_calling
#   xai / grok-subscription: https://docs.x.ai/developers/tools/function-calling#parallel-function-calling
#   deepseek: https://api-docs.deepseek.com/news/news0725/
PARALLEL_TOOL_PROVIDERS: frozenset[str] = frozenset(
    {
        "gemini",
        "deepseek",
        "xai",
        "grok-subscription",
    }
)

# Shared with the retired names that xAI answers with this model.
_GROK_4_3: _ModelDictMeta = {
    "context": 1_000_000,
    "max_output": 30_000,
    "price_input": 1.25,
    "price_output": 2.5,
    "price_cache_read": 0.2,
    "price_tiers": (
        PriceTier(
            min_prompt_tokens=200_000,
            price_input=2.5,
            price_output=5,
            price_cache_read=0.4,
        ),
    ),
    "supports_vision": True,
    "supports_reasoning": True,
    "preferred_edit_format": "diff",
}

# TODO: can we get this from the API?
_MODELS_RAW: dict[Provider, dict[str, _ModelDictMeta]] = {
    "openai": OPENAI_MODELS,
    # OpenAI Subscription (ChatGPT Plus/Pro via Codex backend)
    # Uses the Responses API (not Chat Completions). Per-model specs from
    # llm_openai_models.py; prices reflect API-equivalent cost for comparison.
    # Reasoning level suffix (e.g., :high) is stripped at lookup time in get_model()
    "openai-subscription": _mark_subscription(
        {
            model: {**props, "default_tool_format": "tool"}
            for model, props in OPENAI_SUBSCRIPTION_MODELS.items()
        }
    ),
    # https://docs.anthropic.com/en/docs/about-claude/models
    # Active models here; deprecated models in llm_anthropic_models_deprecated.py
    "anthropic": {
        # Claude 5.6 (2026-12-21), verified 2026-12-23 against the models overview
        "claude-opus-5-6": {
            "context": 1_000_000,
            "max_output": 128_000,
            "price_input": 4,
            "price_output": 20,
            "price_cache_read": 0.2,
            "supports_vision": True,
            "supports_reasoning": True,
            "supports_parallel_tool_calls": True,
            "preferred_edit_format": "diff",
            "knowledge_cutoff": datetime(2026, 10, 1, tzinfo=timezone.utc),
        },
        "claude-sonnet-5-6": {
            "context": 1_000_000,
            "max_output": 128_000,
            "price_input": 2,
            "price_output": 10,
            "price_cache_read": 0.1,
            "supports_vision": True,
            "supports_reasoning": True,
            "supports_parallel_tool_calls": True,
            "preferred_edit_format": "diff",
            "knowledge_cutoff": datetime(2026, 10, 1, tzinfo=timezone.utc),
        },
        # Specs verified 2026-10-02 against https://platform.claude.com/docs/en/models/overview
        "claude-sonnet-5-5": {
            "context": 1_000_000,
            "max_output": 128_000,
            "price_input": 2,
            "price_output": 10,
            "price_cache_read": 0.10,
            "supports_vision": True,
            "supports_reasoning": True,
            "supports_parallel_tool_calls": True,
            "preferred_edit_format": "diff",
            "knowledge_cutoff": datetime(2026, 6, 1, tzinfo=timezone.utc),
        },
        "claude-haiku-5-5": {
            "context": 1_000_000,
            "max_output": 128_000,
            # Direct API limits and prices (not the OpenRouter routing cap):
            # https://platform.claude.com/docs/en/models/haiku-5-5/overview
            "price_input": 0.1,
            "price_output": 0.5,
            "price_cache_read": 0.01,
            "price_tiers": (
                PriceTier(
                    min_prompt_tokens=100_000,
                    price_input=0.5,
                    price_output=2.5,
                    price_cache_read=0.05,
                ),
            ),
            "supports_vision": True,
            "supports_reasoning": True,
            "supports_parallel_tool_calls": True,
            "preferred_edit_format": "diff",
        },
        "claude-opus-5-5": {
            "context": 1_000_000,
            "max_output": 128_000,
            "price_input": 4,
            "price_output": 20,
            "price_cache_read": 0.20,
            "supports_vision": True,
            "supports_reasoning": True,
            "supports_parallel_tool_calls": True,
            "preferred_edit_format": "diff",
            "knowledge_cutoff": datetime(2026, 6, 1, tzinfo=timezone.utc),
        },
        # https://platform.claude.com/docs/en/models/opus-5/overview
        "claude-opus-5": {
            "context": 1_000_000,
            "max_output": 128_000,
            "price_input": 5,
            "price_output": 25,
            "price_cache_read": 0.5,
            "supports_vision": True,
            "supports_reasoning": True,
            "supports_parallel_tool_calls": True,
            "preferred_edit_format": "diff",
            "knowledge_cutoff": datetime(2026, 5, 1, tzinfo=timezone.utc),
        },
        # https://platform.claude.com/docs/en/models/sonnet-5/overview
        "claude-sonnet-5": {
            "context": 1_000_000,
            "max_output": 128_000,
            "price_input": 2,
            "price_output": 10,
            "price_cache_read": 0.2,
            "supports_vision": True,
            "supports_reasoning": True,
            "supports_parallel_tool_calls": True,
            "preferred_edit_format": "diff",
            "knowledge_cutoff": datetime(2026, 1, 1, tzinfo=timezone.utc),
        },
        "claude-fable-5-2": {
            "context": 1_000_000,
            "max_output": 128_000,
            "price_input": 8,
            "price_output": 40,
            "price_cache_read": 0.20,
            "supports_vision": True,
            "supports_reasoning": True,
            "supports_parallel_tool_calls": True,
            "preferred_edit_format": "diff",
            "knowledge_cutoff": datetime(2026, 6, 1, tzinfo=timezone.utc),
        },
        "claude-fable-5-1": {
            "context": 1_000_000,
            "max_output": 128_000,
            "price_input": 10,
            "price_output": 50,
            "price_cache_read": 0.25,
            "supports_vision": True,
            "supports_reasoning": True,
            "supports_parallel_tool_calls": True,
            "preferred_edit_format": "diff",
            "knowledge_cutoff": datetime(2026, 6, 1, tzinfo=timezone.utc),
        },
        # Legacy, still active: https://platform.claude.com/docs/en/models/fable-5/overview
        "claude-fable-5": {
            "context": 1_000_000,
            "max_output": 128_000,
            "price_input": 10,
            "price_output": 50,
            "supports_vision": True,
            "supports_reasoning": True,
            "supports_parallel_tool_calls": True,
            "preferred_edit_format": "diff",
            "knowledge_cutoff": datetime(2026, 1, 1, tzinfo=timezone.utc),
        },
        "claude-opus-4-8": {
            "context": 1_000_000,
            "max_output": 128_000,
            "context_budget": 0.9,
            # NOTE: at >200k context price is 2x for input and 1.5x for output
            "price_input": 5,
            "price_output": 25,
            "supports_vision": True,
            "supports_reasoning": True,
            "supports_parallel_tool_calls": True,
            "preferred_edit_format": "diff",
            "knowledge_cutoff": datetime(
                2026, 1, 1, tzinfo=timezone.utc
            ),  # training cutoff Jan 2026
        },
        "claude-opus-4-7": {
            "context": 1_000_000,
            "max_output": 128_000,
            "context_budget": 0.9,
            # NOTE: at >200k context price is 2x for input and 1.5x for output
            "price_input": 5,
            "price_output": 25,
            "supports_vision": True,
            "supports_reasoning": True,
            "supports_parallel_tool_calls": True,
            "preferred_edit_format": "diff",
            "knowledge_cutoff": datetime(
                2025, 8, 1, tzinfo=timezone.utc
            ),  # training cutoff Aug 2025
        },
        "claude-opus-4-6": {
            "context": 1_000_000,
            "max_output": 128_000,
            "context_budget": 0.9,
            # NOTE: at >200k context price is 2x for input and 1.5x for output
            "price_input": 5,
            "price_output": 25,
            "supports_vision": True,
            "supports_reasoning": True,
            "supports_parallel_tool_calls": True,
            "preferred_edit_format": "diff",
            "knowledge_cutoff": datetime(
                2025, 8, 1, tzinfo=timezone.utc
            ),  # training cutoff Aug 2025, reliable May 2025
        },
        "claude-sonnet-4-6": {
            "context": 1_000_000,
            "max_output": 128_000,  # https://platform.claude.com/docs/en/models/sonnet-4-6/overview
            "context_budget": 0.9,
            # NOTE: at >200k context price is 2x for input and 1.5x for output
            "price_input": 3,
            "price_output": 15,
            "supports_vision": True,
            "supports_reasoning": True,
            "supports_parallel_tool_calls": True,  # verified: emits multiple tool calls per response
            "preferred_edit_format": "diff",
            "knowledge_cutoff": datetime(
                2026, 1, 1, tzinfo=timezone.utc
            ),  # training cutoff Jan 2026, reliable Aug 2025
        },
        "claude-opus-4-5-20251101": {
            "context": 200_000,
            "max_output": 64_000,
            "price_input": 5,
            "price_output": 25,
            "supports_vision": True,
            "supports_reasoning": True,
            "supports_parallel_tool_calls": True,
            "preferred_edit_format": "diff",
            "knowledge_cutoff": datetime(
                2025, 8, 1, tzinfo=timezone.utc
            ),  # training cutoff Aug 2025, reliable May 2025
        },
        "claude-haiku-4-5-20251001": {
            "context": 200_000,
            "max_output": 64_000,
            "price_input": 1,
            "price_output": 5,
            "supports_vision": True,
            "supports_reasoning": True,
            # supports_parallel_tool_calls intentionally absent (defaults to False):
            # unlike Sonnet/Opus 4.5, Haiku 4.5 does not emit multiple tool calls per response
            "preferred_edit_format": "diff",
            "knowledge_cutoff": datetime(
                2025, 7, 1, tzinfo=timezone.utc
            ),  # "reliable cutoff" is Feb 2025
        },
        # Deprecated models merged from separate file
        **ANTHROPIC_MODELS_DEPRECATED,
    },
    # https://ai.google.dev/gemini-api/docs/models
    # https://ai.google.dev/gemini-api/docs/pricing
    "gemini": {
        # Pricing and limits from the model/pricing pages, 2027-01-01; cutoff from
        # the model card. Output beyond 64K needs background long decode.
        "gemini-4-carbon": {
            "context": 1_048_576,
            "max_output": 65_536,
            "price_input": 4,
            "price_output": 20,
            "price_cache_read": 0.20,
            "supports_vision": True,
            "supports_reasoning": True,
            "preferred_edit_format": "diff",
            "knowledge_cutoff": datetime(2026, 3, 1, tzinfo=timezone.utc),
        },
        # Released 2026-11-18; pricing and limits from the model/pricing pages,
        # cutoff from the model card. Output beyond 64K needs background long decode.
        "gemini-4-neon": {
            "context": 1_048_576,
            "max_output": 65_536,
            "price_input": 3,
            "price_output": 15,
            "price_cache_read": 0.15,
            "supports_vision": True,
            "supports_reasoning": True,
            "preferred_edit_format": "diff",
            "knowledge_cutoff": datetime(2026, 3, 1, tzinfo=timezone.utc),
        },
        # Released 2026-11-12; pricing and limits from the model/pricing pages,
        # cutoff from the model card. Output beyond 64K needs background long decode.
        "gemini-4-hydrogen": {
            "context": 1_048_576,
            "max_output": 65_536,
            "price_input": 1.50,
            "price_output": 7.50,
            "price_cache_read": 0.075,
            "supports_vision": True,
            "supports_reasoning": True,
            "preferred_edit_format": "diff",
            "knowledge_cutoff": datetime(2026, 3, 1, tzinfo=timezone.utc),
        },
        # Summary-model default; docs/pricing verified 2026-11-02.
        "gemini-3.8-flash": {
            "context": 1_048_576,
            "max_output": 65_536,
            # Standard rates since 2027-01-01; the introductory $0.75/$3.75/$0.075
            # ended 2026-12-31. https://ai.google.dev/gemini-api/docs/pricing#gemini-3.8-flash
            "price_input": 1.50,
            "price_output": 7.50,
            "price_cache_read": 0.15,
            "supports_vision": True,
            "supports_reasoning": True,
            "preferred_edit_format": "diff",
        },
        # Pricing and limits from the pricing and model pages, 2026-12-24.
        "gemini-3.5-flash-lite": {
            "context": 1_048_576,
            "max_output": 65_536,
            "price_input": 0.30,
            "price_output": 2.50,
            "price_cache_read": 0.03,
            "supports_vision": True,
            "supports_reasoning": True,
            "preferred_edit_format": "diff",
        },
        "gemini-3.1-pro-preview": {
            "context": 1_000_000,
            "max_output": 64_000,
            # NOTE: at >200k context price is 2x for input and 1.5x for output
            "price_input": 2,
            "price_output": 12,
            "supports_vision": True,
            "supports_reasoning": True,
            "preferred_edit_format": "diff",
        },
        # Shut down on 2026-03-09: https://ai.google.dev/gemini-api/docs/deprecations
        "gemini-3-pro-preview": {
            "deprecated": True,
            "context": 1_000_000,
            "max_output": 64_000,
            "price_input": 2,
            "price_output": 12,
            "supports_vision": True,
            "supports_reasoning": True,
            "preferred_edit_format": "diff",
        },
        "gemini-3-flash-preview": {
            "context": 1_000_000,
            "max_output": 64_000,
            "price_input": 0.5,
            "price_output": 3,
            "supports_vision": True,
            "supports_reasoning": True,
            "preferred_edit_format": "diff",
        },
        # Shut down on 2026-06-01: https://ai.google.dev/gemini-api/docs/deprecations#gemini-2.0-models
        "gemini-2.0-flash": {
            "deprecated": True,
            "context": 1_048_576,
            "max_output": 8192,
            "price_input": 0.10,
            "price_output": 0.40,
            "supports_vision": True,
            "preferred_edit_format": "whole",
        },
        # No longer on Google's lists of models and shutdowns (2026-12-26).
        "gemini-1.5-flash-latest": {
            "deprecated": True,
            "context": 1_048_576,
            "max_output": 8192,
            "price_input": 0.15,
            "price_output": 0.60,
            "supports_vision": True,
            "preferred_edit_format": "whole",
        },
        # No longer on Google's lists of models and shutdowns (2026-12-26).
        "gemini-2.0-flash-thinking-exp-01-21": {
            "deprecated": True,
            "context": 1_048_576,
            "max_output": 8192,
            "price_input": 0.15,
            "price_output": 0.60,
            "supports_vision": True,
            "supports_reasoning": True,
            "preferred_edit_format": "diff",
        },
        # Shut down on 2026-06-01, see gemini-2.0-flash.
        "gemini-2.0-flash-lite": {
            "deprecated": True,
            "context": 1_048_576,
            "max_output": 8192,
            "price_input": 0.075,
            "price_output": 0.30,
            "supports_vision": True,
            "preferred_edit_format": "whole",
        },
        # No longer on Google's lists of models and shutdowns (2026-12-26).
        "gemini-2.5-flash-preview-04-17": {
            "deprecated": True,
            "context": 1_048_576,
            "max_output": 8192,
            "price_input": 0.15,
            # NOTE: $3.5/Mtok for thinking tokens
            "price_output": 0.60,
            "supports_vision": True,
            "supports_reasoning": True,
            "preferred_edit_format": "diff",
        },
        # Shut down on 2025-12-02: https://ai.google.dev/gemini-api/docs/deprecations
        "gemini-2.5-pro-preview-05-06": {
            "deprecated": True,
            "context": 1_048_576,
            "max_output": 65_536,
            # NOTE: at >200k context price is 2x for input and 1.5x for output
            "price_input": 1.25,
            "price_output": 10,
            "supports_vision": True,
            "supports_reasoning": True,
            "preferred_edit_format": "diff",
        },
        # Returns HTTP 404 to new users (observed 2026-10-22); kept for explicit use.
        "gemini-2.5-flash-lite": {
            "context": 1_000_000,
            "max_output": 64_000,
            "price_input": 0.1,
            "price_output": 0.4,
            "supports_vision": True,
            "preferred_edit_format": "whole",
            "deprecated": True,
        },
        # Unavailable to new users (HTTP 404); retain explicit configurations.
        "gemini-2.5-flash": {
            "deprecated": True,
            "context": 1_048_576,
            "max_output": 65_536,
            "price_input": 0.3,
            "price_output": 2.5,
            "supports_vision": True,
            "supports_reasoning": True,
            "preferred_edit_format": "diff",
        },
        # Since 2026-12-01 Google routes this ID to gemini-3.8-flash at Flash rates:
        # https://ai.google.dev/gemini-api/docs/deprecations#gemini-2.5-pro-models
        # Billing is the Flash table, so it takes the same 2027-01-01 standard
        # rates. Keep the prices in step with gemini-3.8-flash above.
        "gemini-2.5-pro": {
            "context": 1_048_576,
            "max_output": 65_536,
            "price_input": 1.50,
            "price_output": 7.50,
            "price_cache_read": 0.15,
            "supports_vision": True,
            "supports_reasoning": True,
            "preferred_edit_format": "diff",
        },
    },
    # https://opencode.ai/docs/go/#endpoints — Go uses distinct model IDs.
    # Allowance accounting is not $0 inference: optional Extra Usage draws
    # from PAYG credit. Peak rates are conservative (off-peak rates are half).
    "opencode-go": {
        "deepseek-v4.1-flash": {
            "context": 1_000_000,
            "max_output": 384_000,
            "price_input": 0.30,
            "price_output": 1.20,
            "price_cache_read": 0.006,
            "supports_reasoning": True,
            "supports_parallel_tool_calls": True,
            "preferred_edit_format": "diff",
        },
        "deepseek-v4-pro": {
            "context": 1_000_000,
            "max_output": 384_000,
            "price_input": 1.32,
            "price_output": 3.96,
            "price_cache_read": 0.044,
            "supports_reasoning": True,
            "supports_parallel_tool_calls": True,
            "preferred_edit_format": "diff",
        },
    },
    # https://api-docs.deepseek.com/quick_start/pricing
    # Parallel: stamped via PARALLEL_TOOL_PROVIDERS.
    # `strict` mode exists but requires base_url=.../beta, which gptme does not
    # use — leave supports_strict_tools unset rather than send a flag the
    # production endpoint may reject.
    # https://api-docs.deepseek.com/guides/tool_calls/#strict-mode-beta
    # https://api-docs.deepseek.com/quick_start/pricing (verified 2026-09-10)
    # ``deepseek-flash`` is the current Flash id (DeepSeek-V4.1-Flash). The
    # legacy ids ``deepseek-v4-flash`` / ``deepseek-v4-flash-vision-exp`` are
    # still accepted but their models are retired: requests are served by
    # V4.1 Flash and billed at the Flash price. ``deepseek-v4-pro`` ->
    # V4-Pro-0813 until 2026-09-14 12:00 Beijing, after which it is also
    # routed to V4.1 Flash (until V4.1 Pro ships). Prices are off-peak
    # cache-miss; cache hits are ~50x cheaper ($0.003 / $0.022) and peak
    # hours (01-04 and 06-10 UTC, Mon-Fri) are 2x.
    "deepseek": {
        # DeepSeek V4.1 Flash (2026-09-10). 552B total / 8B active prefill /
        # 16B active decode, MIT, 1M context, thinking on by default, vision.
        # https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash
        "deepseek-flash": {
            "context": 1_000_000,
            "max_output": 384_000,
            "price_input": 0.15,
            "price_output": 0.6,
            "supports_vision": True,
            "supports_reasoning": True,
            "supports_parallel_tool_calls": True,
            "preferred_edit_format": "diff",
        },
        # Legacy alias, now served and billed as V4.1 Flash (see above).
        "deepseek-v4-flash": {
            "context": 1_000_000,
            "max_output": 384_000,
            "price_input": 0.15,
            "price_output": 0.6,
            "supports_vision": True,
            "supports_reasoning": True,
            "supports_parallel_tool_calls": True,
            "preferred_edit_format": "diff",
        },
        "deepseek-v4-pro": {
            "context": 1_000_000,
            "max_output": 384_000,
            "price_input": 0.66,
            "price_output": 1.98,
            "supports_reasoning": True,
            "supports_parallel_tool_calls": True,
            "preferred_edit_format": "diff",
        },
        # Legacy experimental vision alias, now served and billed as V4.1
        # Flash.
        "deepseek-v4-flash-vision-exp": {
            "context": 1_000_000,
            "max_output": 384_000,
            "price_input": 0.15,
            "price_output": 0.6,
            "supports_vision": True,
            "supports_reasoning": True,
            "supports_parallel_tool_calls": True,
            "preferred_edit_format": "diff",
        },
        # Legacy V3-era ids, retired by DeepSeek on 2026-07-24 (they briefly
        # aliased V4 Flash non-thinking/thinking modes before that).
        "deepseek-chat": {
            "context": 128_000,
            "max_output": 8192,
            "price_input": 0.14,
            "price_output": 1.1,
            "preferred_edit_format": "diff",
            "deprecated": True,
        },
        "deepseek-reasoner": {
            "context": 128_000,
            "max_output": 8192,
            "price_input": 0.55,
            "price_output": 2.19,
            "preferred_edit_format": "diff",
            "supports_reasoning": True,
            "deprecated": True,
        },
    },
    # https://groq.com/pricing/
    # Parallel tool use is model-specific on Groq (llama-3.3-70b-versatile Yes,
    # openai/gpt-oss-* No). Stamp per-model, not via PARALLEL_TOOL_PROVIDERS.
    # https://console.groq.com/docs/tool-use/overview#supported-models
    "groq": {
        # https://console.groq.com/docs/model/openai/gpt-oss-120b
        "openai/gpt-oss-120b": {
            "context": 131_072,
            "max_output": 65_536,
            "price_input": 0.33,
            "price_output": 0.71,
            "supports_reasoning": True,
        },
        "openai/gpt-oss-20b": {
            "context": 131_072,
            "max_output": 65_536,
            "price_input": 0.17,
            "price_output": 0.36,
            "supports_reasoning": True,
        },
        "qwen/qwen3.8-27b": {
            "context": 131_072,
            "max_output": 16_384,
            "price_input": 0.80,
            "price_output": 4.00,
            "supports_reasoning": True,
            "supports_parallel_tool_calls": True,
        },
        # The Llama models were shut down on 2026-08-16 except for enterprise
        # contracts: https://console.groq.com/docs/deprecations
        # Prices are the last public ones; Groq now quotes them on request.
        "llama-3.1-8b-instant": {
            "context": 131_072,
            "max_output": 131_072,
            "price_input": 0.05,
            "price_output": 0.08,
            "deprecated": True,
        },
        "llama-3.3-70b-versatile": {
            "context": 128_000,
            "max_output": 32_768,
            "price_input": 0.59,
            "price_output": 0.79,
            "preferred_edit_format": "diff",
            "supports_parallel_tool_calls": True,
            "deprecated": True,
        },
    },
    # https://docs.x.ai/docs/models
    # SuperGrok/SuperGrok-Heavy subscription (grok.com) via xAI API.
    # Uses OAuth tokens from the grok CLI (~/.grok/auth.json) — $0 marginal.
    # Prices reflect xAI API-equivalent cost for comparison purposes.
    # Auth: run `grok login` or `gptme auth grok-subscription`.
    # Parallel: stamped via PARALLEL_TOOL_PROVIDERS (xAI default).
    # Tool-arg schemas are implicitly strict; gptme's supports_strict_tools flag
    # sends OpenAI `strict=True`, which xAI does not document as an accepted
    # request field, so that flag stays unset.
    "grok-subscription": _mark_subscription(
        {
            # grok-4.6 — current frontier model on SuperGrok subscription and
            # the grok CLI default (grok CLI 0.2.117, 2026-08).
            # https://docs.x.ai/developers/models/grok-4.6 — 500K context,
            # text+image input, reasoning, function calling, structured outputs.
            # $2/$6 per 1M below 200K prompt tokens ($4/$12 above; $0.50 cached).
            "grok-4.6": {
                "context": 500_000,
                "max_output": 128_000,
                "price_input": 2,
                "price_output": 6,
                "supports_vision": True,
                "supports_reasoning": True,
                "preferred_edit_format": "diff",
            },
            # grok-4.5 — previous frontier model available on SuperGrok subscription
            # https://x.ai/blog/grok-4-5 (500K context, reasoning support)
            "grok-4.5": {
                "context": 500_000,
                "max_output": 128_000,
                "price_input": 2,
                "price_output": 6,
                "supports_vision": True,
                "supports_reasoning": True,
                "preferred_edit_format": "diff",
            },
        }
    ),
    "xai": {
        # https://docs.x.ai/developers/models/grok-4.6 — 500K context, vision,
        # reasoning; $2/$6 per 1M below 200K prompt tokens ($0.50 cached).
        "grok-4.6": {
            "context": 500_000,
            "max_output": 128_000,
            "price_input": 2,
            "price_output": 6,
            "supports_vision": True,
            "supports_reasoning": True,
            "preferred_edit_format": "diff",
        },
        # https://docs.x.ai/developers/models/grok-4.3 — the cheapest listed one.
        "grok-4.3": _GROK_4_3,
        # No longer on xAI's list of models. Since 2026-05-15 xAI answers these
        # names with grok-4.3 and bills them at its price:
        # https://docs.x.ai/developers/migration/may-15-retirement
        "grok-4-1-fast": {**_GROK_4_3, "deprecated": True},
        "grok-4-fast": {**_GROK_4_3, "deprecated": True},
        "grok-4": {**_GROK_4_3, "deprecated": True},
        "grok-3": {**_GROK_4_3, "deprecated": True},
        # The page names grok-build-0.1 as the target of this one, so it keeps its
        # own, smaller limits. The price is grok-4.3's: the page gives that one for
        # all redirected names, and xAI lists none for grok-build-0.1.
        "grok-code-fast-1": {
            **_GROK_4_3,
            "context": 256_000,
            "max_output": 10_000,
            "supports_vision": False,
            "deprecated": True,
        },
        # Not mentioned there; these are their last known limits and prices.
        "grok-3-mini": {
            "context": 131_072,
            "max_output": 131_072,
            "price_input": 0.3,
            "price_output": 0.5,
            "supports_reasoning": True,
            "preferred_edit_format": "diff",
            "deprecated": True,
        },
        "grok-2-vision-1212": {
            "context": 32_768,
            "max_output": 32_768,
            "price_input": 2,
            "price_output": 10,
            "supports_vision": True,
            "preferred_edit_format": "whole",
            "deprecated": True,
        },
    },
    "openrouter": {
        # Mistral Large 4 (2026-10-06). OpenRouter enables reasoning at high
        # effort by default; callers can disable it for routine tool work with
        # ``GPTME_THINKING_EFFORT=none``.
        # https://openrouter.ai/mistralai/mistral-large-4-0
        "mistralai/mistral-large-4-0": {
            "context": 524_288,
            "max_output": 262_144,
            "price_input": 0.68,
            "price_output": 2.09,
            "price_cache_read": 0.07,
            "supports_vision": True,
            "supports_reasoning": True,
            "preferred_edit_format": "diff",
        },
        # OpenRouter catalog 2026-12-23: 1M context, 128k max completion, reasoning.
        "anthropic/claude-opus-5.6": {
            "context": 1_000_000,
            "max_output": 128_000,
            "price_input": 4,
            "price_output": 20,
            "price_cache_read": 0.2,
            "supports_vision": True,
            "supports_reasoning": True,
            "supports_parallel_tool_calls": True,
            "preferred_edit_format": "diff",
        },
        "anthropic/claude-sonnet-5.6": {
            "context": 1_000_000,
            "max_output": 128_000,
            "price_input": 2,
            "price_output": 10,
            "price_cache_read": 0.1,
            "supports_vision": True,
            "supports_reasoning": True,
            "supports_parallel_tool_calls": True,
            "preferred_edit_format": "diff",
        },
        "anthropic/claude-opus-5.5": {
            "context": 1_000_000,
            "max_output": 128_000,
            "price_input": 4,
            "price_output": 20,
            "supports_vision": True,
            "supports_reasoning": True,
            "supports_parallel_tool_calls": True,
            "preferred_edit_format": "diff",
        },
        "anthropic/claude-sonnet-5.5": {
            "context": 1_000_000,
            "max_output": 128_000,
            "price_input": 2,
            "price_output": 10,
            "supports_vision": True,
            "supports_reasoning": True,
            "supports_parallel_tool_calls": True,
            "preferred_edit_format": "diff",
        },
        "anthropic/claude-haiku-5.5": {
            "context": 1_000_000,
            # OpenRouter catalog 2026-12-12: max_completion_tokens 128k and
            # `reasoning` supported, matching native claude-haiku-5-5.
            "max_output": 128_000,
            # OpenRouter catalog 2026-11-12: $0.10/$0.50 below 100k prompt
            # tokens, $0.50/$2.50 at that threshold. Static metadata wins in
            # get_model(), so these must match the catalog rather than Haiku 4.5.
            "price_input": 0.1,
            "price_output": 0.5,
            "price_cache_read": 0.01,
            "price_tiers": (
                PriceTier(
                    min_prompt_tokens=100_000,
                    price_input=0.5,
                    price_output=2.5,
                    price_cache_read=0.05,
                ),
            ),
            "supports_vision": True,
            "supports_reasoning": True,
            "preferred_edit_format": "diff",
        },
        "meta-llama/llama-3.3-70b-instruct": {
            "context": 128_000,
            "max_output": 32_768,
            "price_input": 0.12,
            "price_output": 0.3,
            "preferred_edit_format": "diff",
        },
        "google/gemini-3.5-flash": {
            "context": 1_048_576,
            "max_output": 65_536,
            # Pricing via OpenRouter (2026-05-20 launch)
            "price_input": 1.5,
            "price_output": 9,
            "supports_vision": True,
            "supports_reasoning": True,
            "supports_parallel_tool_calls": True,  # Gemini parallel function calling
            "preferred_edit_format": "diff",
        },
        # https://openrouter.ai/deepseek/deepseek-v4-pro (pricing verified 2026-05-30)
        # MIT-licensed open-weight model, ~80.6% SWE-bench Verified
        "deepseek/deepseek-v4-pro": {
            "context": 1_000_000,
            "max_output": 32_768,
            "price_input": 0.435,
            "price_output": 0.87,
            "supports_reasoning": True,
            "supports_parallel_tool_calls": True,  # DeepSeek API supports parallel tool calls
            "preferred_edit_format": "diff",
        },
        "deepseek/deepseek-v4-flash": {
            "context": 1_048_576,
            "max_output": 384_000,
            "price_input": 0.0983,
            "price_output": 0.1966,
            "supports_reasoning": True,
            "supports_parallel_tool_calls": True,  # DeepSeek API supports parallel tool calls
            "preferred_edit_format": "diff",
        },
        # DeepSeek V4.1 Flash (2026-09-10). Prices are the official DeepSeek
        # endpoint on OpenRouter (``@deepseek``, the only host at launch,
        # verified 2026-09-10): $0.30/$1.20 per 1M list (peak), cache read
        # $0.006 (~98% discount); OpenRouter applies DeepSeek's off-peak
        # overrides (half price outside 01-04 / 06-10 UTC Mon-Fri).
        # Reasoning on by default (``reasoning`` param). MIT, 552B total /
        # 8B active prefill / 16B active decode, 1M context.
        # As of 2026-09-17 (rechecked 2026-09-28) 29 third-party hosts serve
        # this id; all report ``data_collection: null``, which satisfies
        # gptme's default ``OPENROUTER_DATA_COLLECTION=deny`` request
        # preference (deny filters out hosts that explicitly allow
        # collection). The official ``@deepseek`` endpoint still trains on
        # prompts and is excluded under deny. Unpinned, this is the
        # OpenRouter default.
        # Vision: native DeepSeek docs (``deepseek-flash`` accepts images,
        # https://api-docs.deepseek.com/guides/vision) and OpenRouter's
        # model architecture (``text+image->text``, rechecked 2026-12-20).
        # Per-host endpoints still omit modality; the model-level flag is
        # what gptme uses to attach screenshots instead of a warning.
        # https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash
        "deepseek/deepseek-v4.1-flash": {
            "context": 1_048_576,
            "max_output": 384_000,
            "price_input": 0.3,
            "price_output": 1.2,
            "price_cache_read": 0.006,  # OpenRouter catalog, 2026-10-03
            "supports_vision": True,  # OpenRouter input: text+image, 2026-12-20
            "supports_reasoning": True,
            "supports_parallel_tool_calls": True,  # DeepSeek API supports parallel tool calls
            "preferred_edit_format": "diff",
        },
        # DeepSeek V4 Flash 0731 (2026-07-31 refresh). Prices are the last
        # quote from the official DeepSeek endpoint on OpenRouter (verified
        # 2026-09-09): $0.22/$0.66 per 1M, cache read $0.007 (~97% discount).
        # OpenRouter dropped the official ``@deepseek`` endpoint for this id on
        # 2026-09-10 (DeepSeek retired V4 Flash in favour of V4.1 Flash); 28
        # third-party hosts remain (all deny-compatible), which list lower
        # miss prices but 2-7x higher cache-read prices. Superseded as the
        # unpinned OpenRouter default by v4.1-flash; pin a host allowlist
        # for consistency (see docs/providers-supported.rst).
        "deepseek/deepseek-v4-flash-0731": {
            "context": 1_000_000,
            "max_output": 384_000,
            "price_input": 0.22,
            "price_output": 0.66,
            "supports_reasoning": True,
            "supports_parallel_tool_calls": True,  # DeepSeek API supports parallel tool calls
            "preferred_edit_format": "diff",
        },
        # DeepSeek V4 Pro 0813 (2026-08-13 refresh), official endpoint prices
        # (``@deepseek``, verified 2026-09-09): $0.66/$1.98, cache read $0.022.
        "deepseek/deepseek-v4-pro-0813": {
            "context": 1_000_000,
            "max_output": 384_000,
            "price_input": 0.66,
            "price_output": 1.98,
            "supports_reasoning": True,
            "supports_parallel_tool_calls": True,  # DeepSeek API supports parallel tool calls
            "preferred_edit_format": "diff",
        },
        # GLM 5.3 Flash (Z.AI). List price on the official Z.AI endpoint
        # (``@z-ai``, https://docs.z.ai/guides/overview/pricing): $0.15/$0.50
        # per 1M, cache read $0.03 (a 50% launch promo ran until 2026-09-09).
        # Reasoning is mandatory on the Z.AI endpoint; set
        # GPTME_THINKING_EFFORT=low to cap the thinking budget.
        "z-ai/glm-5.3-flash": {
            "context": 1_000_000,
            "max_output": 131_072,
            "price_input": 0.15,
            "price_output": 0.5,
            "price_cache_read": 0.03,  # OpenRouter catalog, 2026-10-03
            "supports_reasoning": True,
            "supports_vision": True,  # OpenRouter input: text+image+video, 2026-11-29
            "supports_parallel_tool_calls": True,
            "preferred_edit_format": "diff",
        },
        # https://openrouter.ai/x-ai/grok-4.6 (verified 2026-09-09)
        "x-ai/grok-4.6": {
            "context": 500_000,
            "max_output": 128_000,
            "price_input": 2,
            "price_output": 6,
            "supports_vision": True,
            "supports_reasoning": True,
            "supports_parallel_tool_calls": True,
            "preferred_edit_format": "diff",
        },
    },
    "moonshot": {
        # https://platform.kimi.ai/docs/models
        # https://platform.kimi.ai/docs/api/chat
        # Kimi docs list 256K context for k2.6/k2.5. max_completion_tokens
        # is constrained by input + output fitting within that context; the
        # 32K K2.5 guide value is a default, not a documented hard output cap.
        "kimi-k3.1-pro": {
            "context": 1_048_576,
            "max_output": 1_048_576,
            "price_input": 2.00,
            "price_output": 10.00,
            "price_cache_read": 0.20,
            "supports_reasoning": True,
            "supports_vision": True,
            "supports_parallel_tool_calls": True,
            "supports_strict_tools": True,
            "preferred_edit_format": "diff",
        },
        "kimi-k3.1-pro-highspeed": {
            "context": 1_048_576,
            "max_output": 1_048_576,
            "price_input": 4.00,
            "price_output": 20.00,
            # Not doubled: cached input costs the same as without highspeed.
            # https://platform.kimi.ai/docs/pricing/chat
            "price_cache_read": 0.20,
            "supports_reasoning": True,
            "supports_vision": True,
            "supports_parallel_tool_calls": True,
            "supports_strict_tools": True,
            "preferred_edit_format": "diff",
        },
        "kimi-k3": {
            "context": 1_048_576,
            "max_output": 1_048_576,
            "price_input": 3.00,
            "price_output": 15.00,
            "price_cache_read": 0.30,
            "supports_reasoning": True,
            "supports_vision": True,
            "supports_parallel_tool_calls": True,
            "supports_strict_tools": True,
            "preferred_edit_format": "diff",
        },
        # The K2 models are closed to accounts registered since 2026-11-01, and
        # retired at the end of December 2026:
        # https://platform.kimi.ai/docs/models
        "kimi-k2.7-code": {
            "context": 262_144,
            "max_output": 262_144,
            "price_input": 0.95,
            "price_output": 4.00,
            "price_cache_read": 0.19,
            "supports_vision": True,
            "preferred_edit_format": "diff",
            "deprecated": True,
        },
        "kimi-k2.7-code-highspeed": {
            "context": 262_144,
            "max_output": 262_144,
            "price_input": 1.90,
            "price_output": 8.00,
            "price_cache_read": 0.38,
            "supports_vision": True,
            "preferred_edit_format": "diff",
            "deprecated": True,
        },
        "kimi-k2.6": {
            "context": 262_144,
            "max_output": 262_144,
            "price_input": 0.60,
            "price_output": 2.40,
            "supports_vision": True,
            "preferred_edit_format": "diff",
            "deprecated": True,
        },
        # Text-only: 0905-era K2 snapshot (OpenRouter delisted it 2026-12-07)
        # (vision arrived with kimi-k2.5). Moonshot-pinned OpenRouter image request
        # rejected 2026-12-02: "No endpoints found that support image input".
        "kimi-k2": {
            "context": 262_144,
            "max_output": 262_144,
            "price_input": 0.38,
            "price_output": 1.52,
            "preferred_edit_format": "diff",
            "deprecated": True,
        },
    },
    "nvidia": {},
    "azure": {},
    # Requesty — OpenAI-compatible LLM gateway, provider/model naming.
    # Model keys use the full sub-provider/model path (everything after "requesty/").
    "requesty": {
        # https://router.requesty.ai/v1/models (verified 2026-12-25)
        "anthropic/claude-haiku-5-5": {
            "context": 1_000_000,
            "max_output": 128_000,
            "price_input": 0.1,
            "price_output": 0.5,
            "price_cache_read": 0.01,
            "price_tiers": (
                PriceTier(
                    min_prompt_tokens=100_000,
                    price_input=0.5,
                    price_output=2.5,
                    price_cache_read=0.05,
                ),
            ),
            "supports_vision": True,
            "supports_reasoning": True,
            "supports_parallel_tool_calls": True,
            "preferred_edit_format": "diff",
        },
        # OpenAI shuts it down 2027-01-14
        "openai/gpt-4o-mini": {
            "context": 128_000,
            "price_input": 0.15,
            "price_output": 0.6,
            "supports_vision": True,
            "preferred_edit_format": "whole",
            "deprecated": True,
        },
    },
    # gptme managed service — proxies to multiple providers
    # Models are pass-through: gptme/claude-sonnet-4-6 → proxied to backend
    # Empty dict = models fetched dynamically or specified by user
    "gptme": {},
    "local": {},
    # Built-in offline mock provider — no auth, deterministic canned responses.
    # For tests, demos, and offline development. See gptme/llm/llm_mock.py.
    "mock": {
        # Echoes the last user message back (round-trip / plumbing tests).
        "echo": {
            "context": 128_000,
            "max_output": 4096,
            "price_input": 0,
            "price_output": 0,
        },
        # Returns a fixed canned string (deterministic output tests).
        "static": {
            "context": 128_000,
            "max_output": 4096,
            "price_input": 0,
            "price_output": 0,
        },
    },
}

# check that all providers have a _MODELS_RAW entry
assert set(PROVIDERS) == set(_MODELS_RAW.keys())


def _stamp_provider(
    provider: str, models: dict[str, _ModelDictMeta]
) -> dict[str, _ModelDictMeta]:
    """Apply construction-time stamps so static dicts and MODELS stay consistent."""
    if provider in PARALLEL_TOOL_PROVIDERS:
        models = _mark_parallel(models, exceptions=PARALLEL_TOOL_CALL_EXCEPTIONS)
    if provider in OPENAI_COMPAT_PROVIDERS:
        models = _set_tool_format(models, "tool")
    return models


# Stamp default_tool_format="tool" on all OpenAI-compatible providers, and
# supports_parallel_tool_calls on PARALLEL_TOOL_PROVIDERS, at construction
# time. Building MODELS in one step (rather than reassigning it) ensures that any
# code reading the intermediate dicts (OPENAI_MODELS, etc.) and any code reading
# MODELS see a consistent value with no ordering hazard.
MODELS = {
    provider: _stamp_provider(provider, models)
    for provider, models in _MODELS_RAW.items()
}
