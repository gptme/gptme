"""WIDTH/HEIGHT env handling in the computer tool's API resolution."""

from unittest import mock

import pytest

from gptme.tools.computer import _get_api_resolution, computer


@mock.patch("gptme.tools.computer._get_display_resolution", return_value=(1920, 1080))
@pytest.mark.parametrize("value", ["", "wide", "-5", "0", "1e3"])
def test_api_resolution_ignores_invalid_width_height_env(_mock_display, value):
    """WIDTH/HEIGHT are generic env names; unusable values fall back to defaults."""
    with mock.patch.dict("os.environ", {"WIDTH": value, "HEIGHT": value}):
        assert _get_api_resolution() == (1366, 768)
    with mock.patch.dict("os.environ", {"WIDTH": "800", "HEIGHT": "600"}):
        assert _get_api_resolution() == (800, 600)


@mock.patch("gptme.tools.computer.get_transport", return_value=None)
@mock.patch("gptme.tools.computer._get_display_resolution", return_value=(1920, 1080))
@mock.patch("gptme.tools.computer._run_xdotool")
def test_computer_action_ignores_invalid_width_height_env(
    _mock_xdotool, _mock_display, _mock_transport
):
    """The default (non-transport) computer() path must not crash on a bad WIDTH.

    Regression: the fallback in _get_api_resolution() did not cover computer()
    itself, which parsed WIDTH/HEIGHT with a bare int().
    """
    with mock.patch.dict("os.environ", {"WIDTH": "", "HEIGHT": "wide"}):
        assert computer("mouse_move", coordinate=(10, 10)) is None


@mock.patch("gptme.tools.computer._get_display_resolution", return_value=(1920, 1080))
def test_api_resolution_uses_defaults_when_env_unset(_mock_display, monkeypatch):
    """Unset WIDTH/HEIGHT fall back to the display-ratio default."""
    monkeypatch.delenv("WIDTH", raising=False)
    monkeypatch.delenv("HEIGHT", raising=False)
    assert _get_api_resolution() == (1366, 768)
