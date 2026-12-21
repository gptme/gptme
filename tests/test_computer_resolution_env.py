"""WIDTH/HEIGHT env handling in the computer tool's API resolution."""

from unittest import mock

import pytest

from gptme.tools.computer import _get_api_resolution


@mock.patch("gptme.tools.computer._get_display_resolution", return_value=(1920, 1080))
@pytest.mark.parametrize("value", ["", "wide", "-5", "0", "1e3"])
def test_api_resolution_ignores_invalid_width_height_env(_mock_display, value):
    """WIDTH/HEIGHT are generic env names; unusable values fall back to defaults."""
    with mock.patch.dict("os.environ", {"WIDTH": value, "HEIGHT": value}):
        assert _get_api_resolution() == (1366, 768)
    with mock.patch.dict("os.environ", {"WIDTH": "800", "HEIGHT": "600"}):
        assert _get_api_resolution() == (800, 600)
