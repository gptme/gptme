"""Invalid numeric env overrides must warn, not silently fall back (bare-except-config)."""

import logging

import pytest

from gptme.hooks import anomaly_watchdog
from gptme.util import persist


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
    assert not caplog.records
