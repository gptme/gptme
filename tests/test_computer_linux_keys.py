"""Linux key sequence commands sent to xdotool."""

from unittest import mock

import pytest


@mock.patch("gptme.tools.computer.IS_MACOS", False)
@mock.patch("gptme.tools.computer._run_xdotool")
@mock.patch("gptme.tools.computer._linux_type")
def test_linux_key_sequence_text_op(
    mock_type: mock.Mock, mock_xdotool: mock.Mock
) -> None:
    """Test that t:text in key sequence delegates to _linux_type."""
    from gptme.tools.computer import _linux_handle_key_sequence

    _linux_handle_key_sequence("t:hello", ":1")
    mock_type.assert_called_once_with("hello", ":1")
    mock_xdotool.assert_not_called()


@mock.patch("gptme.tools.computer.IS_MACOS", False)
@mock.patch("gptme.tools.computer._run_xdotool")
def test_linux_key_sequence_single_key(mock_xdotool: mock.Mock) -> None:
    """Test single key maps correctly for xdotool."""
    from gptme.tools.computer import _linux_handle_key_sequence

    _linux_handle_key_sequence("return", ":1")
    call_args = mock_xdotool.call_args[0][0]
    assert "key" in call_args
    assert "Return" in call_args  # xdotool uses "Return" not "return"


@mock.patch("gptme.tools.computer.IS_MACOS", False)
@mock.patch("gptme.tools.computer._run_xdotool")
@pytest.mark.parametrize(
    ("sequence", "expected"),
    [
        ("ctrl+c", "ctrl+c"),
        ("ctrl+shift+t", "ctrl+shift+t"),
        ("alt+tab", "alt+Tab"),
        ("command+space", "super+space"),
    ],
)
def test_linux_key_sequence_combo(
    mock_xdotool: mock.Mock, sequence: str, expected: str
) -> None:
    """Modifiers and the main key must be sent as one xdotool chord."""
    from gptme.tools.computer import _linux_handle_key_sequence

    _linux_handle_key_sequence(sequence, ":1")
    mock_xdotool.assert_called_once_with(f"key {expected}", ":1")


@mock.patch("gptme.tools.computer.IS_MACOS", False)
@mock.patch("gptme.tools.computer._run_xdotool")
def test_linux_key_sequence_chained_chords(mock_xdotool: mock.Mock) -> None:
    """Semicolons keep separate chords and ordinary key presses in order."""
    from gptme.tools.computer import _linux_handle_key_sequence

    _linux_handle_key_sequence("ctrl+a;ctrl+c;return", ":1")
    assert mock_xdotool.call_args_list == [
        mock.call("key ctrl+a", ":1"),
        mock.call("key ctrl+c", ":1"),
        mock.call("key Return", ":1"),
    ]
