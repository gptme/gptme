"""Clicks of the computer tool go to the coordinate they are given."""

from unittest import mock

import pytest

from gptme.tools.computer import computer


@pytest.fixture(autouse=True)
def _default_settings(monkeypatch):
    for name in ("WIDTH", "HEIGHT", "GPTME_COMPUTER_TRANSPORT"):
        monkeypatch.delenv(name, raising=False)


@pytest.mark.parametrize(
    ("action", "click"),
    [
        ("left_click", "click 1"),
        ("right_click", "click 3"),
        ("middle_click", "click 2"),
        ("double_click", "click --repeat 2 --delay 100 1"),
    ],
)
@mock.patch("gptme.tools.computer.IS_MACOS", False)
@mock.patch("gptme.tools.computer._get_display_resolution", return_value=(2048, 1536))
@mock.patch("gptme.tools.computer._run_xdotool")
def test_click_goes_to_its_coordinate_linux(mock_xdotool, mock_res, action, click):
    """The pointer moves to the coordinate, in screen pixels, before the click."""
    computer(action, coordinate=(400, 300))
    mock_xdotool.assert_called_once()
    assert mock_xdotool.call_args[0][0] == f"mousemove 800 600 {click}"


@pytest.mark.parametrize(
    ("action", "click"),
    [
        ("left_click", "c"),
        ("right_click", "rc"),
        ("double_click", "dc"),
    ],
)
@mock.patch("gptme.tools.computer.IS_MACOS", True)
@mock.patch("gptme.tools.computer._get_display_resolution", return_value=(1024, 768))
@mock.patch("gptme.tools.computer._get_macos_display_scale", return_value=1.0)
@mock.patch("gptme.tools.computer._ensure_cliclick")
def test_click_goes_to_its_coordinate_macos(
    mock_ensure, mock_scale, mock_res, action, click
):
    """cliclick clicks at the pointer, so the pointer has to move first."""
    pointer = "10,20"
    clicked = []

    def cliclick(cmd, **kwargs):
        nonlocal pointer
        verb, _, position = cmd[1].partition(":")
        if verb == "m":
            pointer = position
        elif verb != "p":
            clicked.append((verb, position))
        return mock.Mock(stdout=pointer)

    with mock.patch("gptme.tools.computer.subprocess.run", side_effect=cliclick):
        computer(action, coordinate=(400, 300))
    assert clicked == [(click, "400,300")]


@mock.patch("gptme.tools.computer.IS_MACOS", True)
@mock.patch("gptme.tools.computer._get_display_resolution", return_value=(1024, 768))
@mock.patch("gptme.tools.computer._ensure_cliclick")
def test_middle_click_on_macos_says_that_it_cannot(mock_ensure, mock_res, capsys):
    """cliclick has no middle click; its ``m:`` command only moves the pointer."""
    with (
        mock.patch("gptme.tools.computer.subprocess.run") as run,
        pytest.raises(RuntimeError, match="not supported on macOS"),
    ):
        computer("middle_click")
    run.assert_not_called()
    assert "Performed" not in capsys.readouterr().out
