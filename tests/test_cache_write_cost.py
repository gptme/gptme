"""Tokens written to the prompt cache count at what the provider charges."""

from datetime import datetime, timezone

import pytest

from gptme import telemetry
from gptme.llm.llm_openai import _record_usage
from gptme.llm.models import get_model

M = 1_000_000


@pytest.fixture
def today(monkeypatch):
    """Set the day on which the request is made."""

    def set_day(year: int, month: int, day: int) -> None:
        class Clock(datetime):
            @classmethod
            def now(cls, tz=None):
                return datetime(year, month, day, tzinfo=timezone.utc)

        monkeypatch.setattr(telemetry, "datetime", Clock)

    return set_day


def _cost(model: str, usage: dict) -> float:
    metadata = _record_usage(usage, model)
    assert metadata is not None
    return metadata["cost"]


@pytest.mark.parametrize(
    "usage",
    [
        {
            "input_tokens": 15_000,
            "input_tokens_details": {
                "cached_tokens": 10_000,
                "cache_write_tokens": 3_000,
            },
            "output_tokens": 0,
            "total_tokens": 15_000,
        },
        {
            "prompt_tokens": 15_000,
            "prompt_tokens_details": {
                "cached_tokens": 10_000,
                "cache_write_tokens": 3_000,
            },
            "completion_tokens": 0,
            "total_tokens": 15_000,
        },
    ],
    ids=["responses", "chat-completions"],
)
def test_openai_cache_writes_cost_a_quarter_more(usage):
    price = get_model("openai/gpt-6.1-terra")
    assert price.price_cache_read is not None
    expected = (
        2_000 * price.price_input
        + 3_000 * price.price_input * 1.25
        + 10_000 * price.price_cache_read
    ) / M
    assert _cost("openai/gpt-6.1-terra", usage) == pytest.approx(expected)


@pytest.mark.parametrize(
    ("model", "rate"),
    [
        ("openai/gpt-4o", 1),
        ("openai/gpt-5", 1),
        ("openai/gpt-5.5", 1),
        ("openai/gpt-5.6-sol", 1.25),
        ("openai/gpt-6-luna", 1.25),
        ("openrouter/openai/gpt-5.5", 1),
        ("openrouter/openai/gpt-6.1-terra", 1.25),
        ("openrouter/anthropic/claude-haiku-4-5", 1.25),
        ("openrouter/z-ai/glm-5.3-flash", 1),
        # Azure deployment names, often without the dot
        ("azure/gpt-35-turbo", 1),
        ("azure/gpt-41-mini", 1),
        ("azure/gpt-52", 1),
        ("azure/gpt-56-sol", 1.25),
        ("azure/gpt-61-terra", 1.25),
    ],
)
def test_only_some_models_charge_more_for_cache_writes(model, rate):
    meta = get_model(model)
    assert telemetry._cache_write_rate(meta) == rate


def _gemini_usage(prompt: int, cached: int) -> dict:
    return {
        "prompt_tokens": prompt,
        "prompt_tokens_details": {"cached_tokens": cached},
        "completion_tokens": 0,
        "total_tokens": prompt,
    }


@pytest.mark.parametrize(
    ("day", "model", "prompt", "write_rate"),
    [
        ((2027, 1, 11), "gemini-4-hydrogen", 10_000, 1),
        ((2027, 1, 12), "gemini-4-hydrogen", 10_000, 1.25),
        ((2027, 1, 12), "gemini-4-neon", 10_000, 1.25),
        ((2027, 1, 12), "gemini-4-hydrogen", 4_000, 1),  # too short to be cached
        ((2027, 1, 12), "gemini-3.8-flash", 10_000, 1),  # only Gemini 4 changes
    ],
)
def test_gemini_4_cache_writes_are_billed_from_12_january(
    today, day, model, prompt, write_rate
):
    today(*day)
    price = get_model(f"gemini/{model}")
    assert price.price_cache_read is not None
    cached = 1_000
    expected = (
        (prompt - cached) * price.price_input * write_rate
        + cached * price.price_cache_read
    ) / M
    assert _cost(f"gemini/{model}", _gemini_usage(prompt, cached)) == pytest.approx(
        expected
    )


@pytest.mark.parametrize(("day", "write_rate"), [(11, 1), (12, 1.25)])
def test_gemini_4_cache_writes_that_openrouter_reports(today, day, write_rate):
    today(2027, 1, day)
    meta = get_model("openrouter/google/gemini-4-hydrogen")
    assert telemetry._cache_write_rate(meta) == write_rate
