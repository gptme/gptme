"""Regression tests for overflow handling in ``gptme.util.persist.parse_duration``."""

from datetime import timedelta

import pytest

from gptme.util.persist import configured_budget, parse_duration


def test_parse_duration_rejects_overflow():
    for bad in ("9999999999d", f"1{'0' * 400}s"):
        with pytest.raises(ValueError, match="duration"):
            parse_duration(bad)


def test_configured_budget_ignores_overflow(monkeypatch):
    monkeypatch.setenv("GPTME_PERSIST", "9999999999d")
    assert configured_budget() is None
    monkeypatch.setenv("GPTME_PERSIST", "2h")
    assert configured_budget() == timedelta(hours=2)
