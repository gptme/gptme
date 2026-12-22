"""Boolean env flags must not treat '0'/'false' as enabled (plain string truthiness did)."""

import pytest

from gptme.util.env_flag import env_flag
from gptme.util.headless import is_headless


@pytest.mark.parametrize("val", ["1", "true", "TRUE", "yes", "on", " On "])
def test_true_values(monkeypatch, val):
    monkeypatch.setenv("GPTME_X", val)
    assert env_flag("GPTME_X") is True


@pytest.mark.parametrize("val", ["", "0", "false", "False", "no", "off", "nope"])
def test_false_values(monkeypatch, val):
    monkeypatch.setenv("GPTME_X", val)
    assert env_flag("GPTME_X") is False


def test_unset(monkeypatch):
    monkeypatch.delenv("GPTME_X", raising=False)
    assert env_flag("GPTME_X") is False


def _desktop(monkeypatch):
    for v in ("BROWSER", "CI", "SSH_CONNECTION", "SSH_CLIENT", "GPTME_HEADLESS"):
        monkeypatch.delenv(v, raising=False)
    monkeypatch.setenv("DISPLAY", ":0")
    monkeypatch.setattr("sys.platform", "linux")


@pytest.mark.parametrize("val", ["0", "false", "no"])
def test_gptme_headless_off_values_do_not_force_headless(monkeypatch, val):
    _desktop(monkeypatch)
    monkeypatch.setenv("GPTME_HEADLESS", val)
    assert is_headless() is False


def test_gptme_headless_on(monkeypatch):
    _desktop(monkeypatch)
    monkeypatch.setenv("GPTME_HEADLESS", "1")
    assert is_headless() is True
