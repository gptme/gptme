"""Deprecated OpenAI models.

These models are no longer recommended but are kept for historical reference.
They are hidden from listings by default but still work when explicitly requested
via --model. Use `--include-deprecated` to include them in model listings.

Separated from llm_openai_models.py to keep the active model list clean.
"""

from datetime import datetime, timezone
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .models import _ModelDictMeta  # fmt: skip

OPENAI_MODELS_DEPRECATED: dict[str, "_ModelDictMeta"] = {
    # Shut down 2027-04-01: https://developers.openai.com/api/docs/deprecations
    "gpt-5.1": {
        "context": 400_000,
        "max_output": 128_000,
        "price_input": 1.25,
        "price_output": 10,
        "price_cache_read": 0.125,
        "supports_vision": True,
        "supports_reasoning": True,
        "supports_responses_api": True,
        "supports_parallel_tool_calls": True,
        "supports_strict_tools": True,
        "preferred_edit_format": "diff",
        "knowledge_cutoff": datetime(2024, 9, 30, tzinfo=timezone.utc),
        "deprecated": True,
    },
    "gpt-5.3-codex": {
        "context": 400_000,
        "max_output": 128_000,
        "price_input": 1.75,
        "price_output": 14,
        "price_cache_read": 0.175,
        "supports_vision": True,
        "supports_reasoning": True,
        "supports_responses_api": True,
        "supports_parallel_tool_calls": True,
        "supports_strict_tools": True,
        "preferred_edit_format": "diff",
        "knowledge_cutoff": datetime(2025, 8, 31, tzinfo=timezone.utc),
        "deprecated": True,
    },
    "gpt-5.4-nano": {
        "context": 400_000,
        "max_output": 128_000,
        "price_input": 0.2,
        "price_output": 1.25,
        "price_cache_read": 0.02,
        "supports_vision": True,
        "supports_reasoning": True,
        "supports_responses_api": True,
        "supports_parallel_tool_calls": True,
        "supports_strict_tools": True,
        "preferred_edit_format": "diff",
        "knowledge_cutoff": datetime(2025, 8, 31, tzinfo=timezone.utc),
        "deprecated": True,
    },
    # Shut down 2026-10-23: https://developers.openai.com/api/docs/deprecations
    "o4-mini": {
        "context": 200_000,
        "max_output": 100_000,
        "price_input": 1.1,
        "price_output": 4.4,
        "supports_vision": True,
        "supports_reasoning": True,
        "supports_strict_tools": True,
        "preferred_edit_format": "diff",
        "deprecated": True,
    },
    "o3-mini": {
        "context": 200_000,
        "max_output": 100_000,
        "price_input": 1.1,
        "price_output": 4.4,
        "supports_reasoning": True,
        "supports_strict_tools": True,
        "preferred_edit_format": "diff",
        "deprecated": True,
    },
    "o1": {
        "context": 200_000,
        "max_output": 100_000,
        "price_input": 15,
        "price_output": 60,
        "supports_reasoning": True,
        "supports_strict_tools": True,
        "preferred_edit_format": "diff",
        "deprecated": True,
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
        "deprecated": True,
    },
    # Shut down 2027-01-14: https://developers.openai.com/api/docs/deprecations
    # (gpt-4o, gpt-4o-mini, gpt-4.1, gpt-4.1-mini; replacement gpt-6-luna)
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
        "deprecated": True,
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
        "deprecated": True,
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
        "deprecated": True,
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
        "deprecated": True,
    },
    # Shut down 2026-12-11: https://developers.openai.com/api/docs/deprecations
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
        "deprecated": True,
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
        "deprecated": True,
    },
    "o3": {
        "context": 200_000,
        "max_output": 100_000,
        "price_input": 2,
        "price_output": 8,
        "supports_vision": True,
        "supports_reasoning": True,
        "supports_strict_tools": True,
        "preferred_edit_format": "diff",
        "deprecated": True,
    },
    "gpt-5-mini": {
        "context": 400_000,
        "max_output": 128_000,
        "price_input": 0.25,  # $0.025 for cached inputs
        "price_output": 2,
        "supports_vision": True,
        "supports_reasoning": True,
        "supports_responses_api": True,
        "supports_parallel_tool_calls": True,
        "supports_strict_tools": True,
        "preferred_edit_format": "diff",
        "knowledge_cutoff": datetime(2024, 5, 31, tzinfo=timezone.utc),
        "deprecated": True,
    },
    # GPT-4o (dated versions, superseded by gpt-4o latest)
    # strict mode introduced in gpt-4o-2024-08-06; the 05-13 snapshot predates it
    "gpt-4o-2024-08-06": {
        "context": 128_000,
        "price_input": 2.5,
        "price_output": 10,
        "supports_vision": True,
        "supports_strict_tools": True,
        "knowledge_cutoff": datetime(2023, 10, 1, tzinfo=timezone.utc),
        "deprecated": True,
    },
    "gpt-4o-2024-05-13": {
        "context": 128_000,
        "price_input": 5,
        "price_output": 15,
        "supports_vision": True,
        "knowledge_cutoff": datetime(2023, 10, 1, tzinfo=timezone.utc),
        "deprecated": True,
    },
    # GPT-4o mini (dated version)
    "gpt-4o-mini-2024-07-18": {
        "context": 128_000,
        "price_input": 0.15,
        "price_output": 0.6,
        "supports_vision": True,
        "supports_strict_tools": True,
        "knowledge_cutoff": datetime(2023, 10, 1, tzinfo=timezone.utc),
        "deprecated": True,
    },
    # OpenAI o1 (superseded by o3)
    "o1-preview": {
        "context": 128_000,
        "price_input": 15,
        "price_output": 60,
        "supports_reasoning": True,
        "supports_strict_tools": True,
        "deprecated": True,
    },
    "o1-preview-2024-09-12": {
        "context": 128_000,
        "price_input": 15,
        "price_output": 60,
        "supports_reasoning": True,
        "supports_strict_tools": True,
        "deprecated": True,
    },
    "o1-mini": {
        "context": 128_000,
        "price_input": 3,
        "price_output": 12,
        "supports_reasoning": True,
        "supports_strict_tools": True,
        "deprecated": True,
    },
    "o1-mini-2024-09-12": {
        "context": 128_000,
        "price_input": 3,
        "price_output": 12,
        "supports_reasoning": True,
        "supports_strict_tools": True,
        "deprecated": True,
    },
    # GPT-4 Turbo (superseded by GPT-4o and GPT-4.1)
    "gpt-4-turbo": {
        "context": 128_000,
        "price_input": 10,
        "price_output": 30,
        "deprecated": True,
    },
    "gpt-4-turbo-2024-04-09": {
        "context": 128_000,
        "price_input": 10,
        "price_output": 30,
        "deprecated": True,
    },
    "gpt-4-0125-preview": {
        "context": 128_000,
        "price_input": 10,
        "price_output": 30,
        "deprecated": True,
    },
    "gpt-4-1106-preview": {
        "context": 128_000,
        "price_input": 10,
        "price_output": 30,
        "deprecated": True,
    },
    "gpt-4-vision-preview": {
        "context": 128_000,
        "price_input": 10,
        "price_output": 30,
        "deprecated": True,
    },
    # GPT-4 (superseded by GPT-4 Turbo, GPT-4o)
    "gpt-4": {
        "context": 8192,
        "price_input": 30,
        "price_output": 60,
        "deprecated": True,
    },
    "gpt-4-32k": {
        "context": 32768,
        "price_input": 60,
        "price_output": 120,
        "deprecated": True,
    },
    # GPT-3.5 Turbo (superseded by GPT-4o-mini)
    "gpt-3.5-turbo-0125": {
        "context": 16385,
        "price_input": 0.5,
        "price_output": 1.5,
        "deprecated": True,
    },
    "gpt-3.5-turbo": {
        "context": 16385,
        "price_input": 0.5,
        "price_output": 1.5,
        "deprecated": True,
    },
    "gpt-3.5-turbo-instruct": {
        "context": 4096,
        "price_input": 1.5,
        "price_output": 2,
        "deprecated": True,
    },
    "gpt-3.5-turbo-1106": {
        "context": 16385,
        "price_input": 1,
        "price_output": 2,
        "deprecated": True,
    },
    "gpt-3.5-turbo-0613": {
        "context": 4096,
        "price_input": 1.5,
        "price_output": 2,
        "deprecated": True,
    },
    "gpt-3.5-turbo-16k-0613": {
        "context": 16385,
        "price_input": 3,
        "price_output": 4,
        "deprecated": True,
    },
    "gpt-3.5-turbo-0301": {
        "context": 4096,
        "price_input": 1.5,
        "price_output": 2,
        "deprecated": True,
    },
    # Legacy completion models
    "davinci-002": {
        "context": 4096,
        "price_input": 2,
        "price_output": 2,
        "deprecated": True,
    },
    "babbage-002": {
        "context": 4096,
        "price_input": 0.4,
        "price_output": 0.4,
        "deprecated": True,
    },
}
