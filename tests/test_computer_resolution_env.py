"""WIDTH/HEIGHT env handling in the computer tool's API resolution."""

import logging
import os
import subprocess
from unittest import mock

import pytest

from gptme.tools import computer as computer_mod
from gptme.tools.computer import (
    _get_api_resolution,
    _get_display_resolution,
    computer,
)


@pytest.fixture(autouse=True)
def _clear_env_warnings():
    warned = computer_mod._WARNED_ENV_VALUES
    warned.clear()
    yield
    warned.clear()


@mock.patch("gptme.tools.computer._get_display_resolution", return_value=(1920, 1080))
@pytest.mark.parametrize("value", ["", "wide", "-5", "0", "1e3"])
def test_api_resolution_ignores_invalid_width_height_env(_mock_display, value):
    """WIDTH/HEIGHT are generic env names; unusable values fall back to defaults."""
    with mock.patch.dict("os.environ", {"WIDTH": value, "HEIGHT": value}):
        assert _get_api_resolution() == (1366, 768)
    with mock.patch.dict("os.environ", {"WIDTH": "800", "HEIGHT": "600"}):
        assert _get_api_resolution() == (800, 600)


@mock.patch("gptme.tools.computer._get_display_resolution", return_value=(1920, 1080))
@pytest.mark.parametrize(
    "env",
    [
        {"WIDTH": "800", "HEIGHT": ""},
        {"WIDTH": "800", "HEIGHT": "wide"},
        {"WIDTH": "", "HEIGHT": "600"},
    ],
)
def test_api_resolution_falls_back_both_dimensions(_mock_display, env):
    """One unusable dimension resets both: 800x768 would distort the aspect ratio."""
    with mock.patch.dict("os.environ", env):
        assert _get_api_resolution() == (1366, 768)


@mock.patch("gptme.tools.computer._get_display_resolution", return_value=(1920, 1080))
@pytest.mark.parametrize(
    ("env", "expected"),
    [
        ({"WIDTH": "800"}, (800, 768)),
        ({"HEIGHT": "600"}, (1366, 600)),
    ],
)
def test_api_resolution_honours_one_explicit_dimension(
    _mock_display, monkeypatch, env, expected
):
    """Only an *invalid* value resets the pair; an unset one keeps its default."""
    monkeypatch.delenv("WIDTH", raising=False)
    monkeypatch.delenv("HEIGHT", raising=False)
    with mock.patch.dict("os.environ", env):
        assert _get_api_resolution() == expected


@mock.patch("gptme.tools.computer._get_display_resolution", return_value=(1920, 1080))
def test_invalid_env_warns_once(_mock_display, caplog):
    """Repeated polls must not log the same invalid value on every frame."""
    with (
        mock.patch.dict("os.environ", {"WIDTH": "", "HEIGHT": "wide"}),
        caplog.at_level(logging.WARNING, logger=computer_mod.logger.name),
    ):
        assert _get_api_resolution() == (1366, 768)
        first = [r for r in caplog.records if "Ignoring invalid" in r.getMessage()]
        assert _get_api_resolution() == (1366, 768)
        second = [r for r in caplog.records if "Ignoring invalid" in r.getMessage()]
    # One warning per invalid variable, and none repeated on the second poll.
    assert len(first) == 2
    assert len(second) == len(first)


@mock.patch("gptme.tools.computer.get_transport", return_value=None)
@mock.patch("gptme.tools.computer._get_display_resolution", return_value=(1920, 1080))
@mock.patch("gptme.tools.computer.IS_MACOS", False)
@mock.patch("gptme.tools.computer._run_xdotool")
def test_computer_action_ignores_invalid_width_height_env(
    _mock_xdotool, _mock_display, _mock_transport
):
    """The default (non-transport) computer() path must not crash on a bad WIDTH.

    Regression: the fallback in _get_api_resolution() did not cover computer()
    itself, which parsed WIDTH/HEIGHT with a bare int(). IS_MACOS is patched off
    so the test exercises the mocked xdotool branch instead of moving the real
    pointer via cliclick on macOS.
    """
    with mock.patch.dict("os.environ", {"WIDTH": "", "HEIGHT": "wide"}):
        assert computer("mouse_move", coordinate=(10, 10)) is None
    # 10,10 in the default 1366x768 API space maps to 14,14 on the 1920x1080
    # display; a wrong (e.g. 800x800) fallback would produce 24,14.
    _mock_xdotool.assert_called_once()
    assert "mousemove --sync 14 14" in _mock_xdotool.call_args.args[0]


@mock.patch("gptme.tools.computer._get_display_resolution", return_value=(1920, 1080))
def test_api_resolution_uses_defaults_when_env_unset(_mock_display, monkeypatch):
    """Unset WIDTH/HEIGHT fall back to the display-ratio default."""
    monkeypatch.delenv("WIDTH", raising=False)
    monkeypatch.delenv("HEIGHT", raising=False)
    assert _get_api_resolution() == (1366, 768)


@mock.patch("gptme.tools.computer.IS_MACOS", False)
def test_get_display_resolution_uses_default_display_when_unset():
    """xrandr asks the same display as xdotool and scrot: $DISPLAY, else :1."""
    xrandr_output = "   1280x800     60.00*+\n"
    env = {k: v for k, v in os.environ.items() if k != "DISPLAY"}
    with (
        mock.patch.dict("os.environ", env, clear=True),
        mock.patch("subprocess.check_output", return_value=xrandr_output) as check,
    ):
        assert _get_display_resolution() == (1280, 800)
        assert check.call_args.kwargs["env"]["DISPLAY"] == ":1"
        assert _get_display_resolution(":7") == (1280, 800)
        assert check.call_args.kwargs["env"]["DISPLAY"] == ":7"


@mock.patch("gptme.tools.computer.IS_MACOS", False)
def test_get_display_resolution_failure_names_display():
    with (
        mock.patch.dict("os.environ", {"DISPLAY": ":5"}),
        mock.patch(
            "subprocess.check_output",
            side_effect=subprocess.CalledProcessError(1, "xrandr"),
        ),
        pytest.raises(RuntimeError, match=r"DISPLAY=:5 .*xvfb-run"),
    ):
        _get_display_resolution()


@mock.patch("gptme.tools.computer.IS_MACOS", False)
def test_get_display_resolution_parse_error_has_no_display_hint():
    """xrandr ran fine; unexpected output must not send the user to xvfb-run."""
    with (
        mock.patch("subprocess.check_output", return_value="   weird*\n"),
        pytest.raises(RuntimeError) as exc,
    ):
        _get_display_resolution(":1")
    assert "xvfb-run" not in str(exc.value)


@pytest.mark.parametrize(("display", "used"), [("", ":1"), (":7", ":7")])
@mock.patch("gptme.tools.computer.IS_MACOS", False)
def test_xdotool_uses_the_same_display_as_xrandr(display, used):
    """An empty $DISPLAY counts as unset for both."""
    with (
        mock.patch.dict(
            "os.environ",
            {"DISPLAY": display, "GPTME_COMPUTER_CONFIRM_SENSITIVE": "0"},
        ),
        mock.patch("gptme.tools.computer.get_transport", return_value=None),
        mock.patch("gptme.tools.computer._get_display_resolution", return_value=(8, 8)),
        mock.patch("gptme.tools.computer._run_xdotool", return_value="") as xdotool,
    ):
        computer("key", text="Return")
    assert used in (*xdotool.call_args.args, *xdotool.call_args.kwargs.values())
