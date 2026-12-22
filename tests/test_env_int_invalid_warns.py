"""Invalid numeric env overrides must warn, not silently fall back (bare-except-config)."""

import logging

import pytest

from gptme.hooks import anomaly_watchdog
from gptme.util import persist


@pytest.fixture(autouse=True)
def _fresh_warn_once(monkeypatch):
    """log_warn_once dedups per process; give each test its own seen-set."""
    monkeypatch.setattr("gptme.llm.models.resolution._logged_warnings", set())


@pytest.mark.parametrize(
    ("env", "value", "fn", "default"),
    [
        ("GPTME_ANOMALY_WRITE_LIMIT", "5O", anomaly_watchdog._write_limit, 20),
        ("GPTME_ANOMALY_WRITE_WINDOW", "30s", anomaly_watchdog._write_window, 60.0),
        (
            persist.MAX_PUSHBACKS_ENV,
            "two",
            persist._max_pushbacks,
            persist.DEFAULT_MAX_PUSHBACKS,
        ),
    ],
)
def test_invalid_env_int_warns(monkeypatch, caplog, env, value, fn, default):
    monkeypatch.setenv(env, value)
    with caplog.at_level(logging.WARNING):
        assert fn() == default
    assert any(
        env in r.getMessage() and repr(value) in r.getMessage() for r in caplog.records
    )


def test_valid_env_int_no_warning(monkeypatch, caplog):
    monkeypatch.setenv("GPTME_ANOMALY_WRITE_LIMIT", "7")
    with caplog.at_level(logging.WARNING):
        assert anomaly_watchdog._write_limit() == 7
    assert not any(
        "GPTME_ANOMALY_WRITE_LIMIT" in r.getMessage() for r in caplog.records
    )


def test_invalid_env_warns_once_across_hot_path_calls(monkeypatch, caplog):
    """_write_window()/_write_limit() run on every write-tool call; a bad value
    must log one warning per variable, not one per call."""
    monkeypatch.setenv("GPTME_ANOMALY_WRITE_WINDOW", "30s")
    monkeypatch.setenv("GPTME_ANOMALY_WRITE_LIMIT", "5O")
    with caplog.at_level(logging.WARNING):
        for _ in range(50):
            assert anomaly_watchdog._write_window() == 60.0
            assert anomaly_watchdog._write_limit() == 20
    messages = [r.getMessage() for r in caplog.records]
    assert sum("GPTME_ANOMALY_WRITE_WINDOW" in m for m in messages) == 1
    assert sum("GPTME_ANOMALY_WRITE_LIMIT" in m for m in messages) == 1
