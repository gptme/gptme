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
        ("ctrl+C", "ctrl+c"),
        ("ctrl+L", "ctrl+l"),
        ("ctrl+T", "ctrl+t"),
        ("ctrl+shift+T", "ctrl+shift+t"),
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


@mock.patch("gptme.tools.computer.IS_MACOS", False)
@mock.patch("gptme.tools.computer._run_xdotool")
@pytest.mark.parametrize(
    ("sequence", "expected"),
    [
        ("backspace", "BackSpace"),
        ("delete", "Delete"),
        ("left", "Left"),
        ("down", "Down"),
        ("pagedown", "Page_Down"),
        ("page_down", "Page_Down"),
        ("f5", "F5"),
        ("alt+f4", "alt+F4"),
        ("Page_Up", "Page_Up"),
        ("Control_L+c", "Control_L+c"),
        ("ctrl+Shift_R+t", "ctrl+Shift_R+t"),
        ("Shift_R", "Shift_R"),
        ("shift_r", "Shift_R"),
        ("Alt_R", "Alt_R"),
        ("Super_R", "Super_R"),
        ("kp:Control_R", "Control_R"),
        ("Hyper_L+c", "Hyper_L+c"),
        ("Meta_L+x", "Meta_L+x"),
        ("ISO_Level3_Shift+e", "ISO_Level3_Shift+e"),
        ("ctrl+Hyper_L+t", "ctrl+Hyper_L+t"),
        ("C", "C"),
        ("ctrl++", "ctrl+U002B"),
        ("+", "U002B"),
        ("ctrl+/", "ctrl+U002F"),
        ("return;", "Return"),
    ],
)
def test_linux_key_names_reach_xdotool_as_keysyms(
    mock_xdotool: mock.Mock, sequence: str, expected: str
) -> None:
    """xdotool's names are case-sensitive, and it skips the ones it doesn't know."""
    from gptme.tools.computer import _linux_handle_key_sequence

    _linux_handle_key_sequence(sequence, ":1")
    mock_xdotool.assert_called_once_with(f"key {expected}", ":1")


@pytest.mark.parametrize("sequence", ["hyper+c", "Hyper_L+c", "a+b", "ctrl+", "++"])
def test_combination_that_would_lose_a_key_is_refused(sequence: str) -> None:
    from gptme.tools.computer import _parse_key_sequence

    with pytest.raises(ValueError, match="Invalid key combination"):
        _parse_key_sequence(sequence)


@mock.patch("gptme.tools.computer.IS_MACOS", False)
@mock.patch("gptme.tools.computer._run_xdotool")
def test_repeated_plus_keys_use_semicolons(mock_xdotool: mock.Mock) -> None:
    from gptme.tools.computer import _linux_handle_key_sequence

    _linux_handle_key_sequence("+;+", ":1")
    assert mock_xdotool.call_args_list == [
        mock.call("key U002B", ":1"),
        mock.call("key U002B", ":1"),
    ]


@mock.patch("gptme.tools.computer.IS_MACOS", False)
@mock.patch("gptme.tools.computer.subprocess.run")
def test_key_name_unknown_to_xdotool_is_an_error(mock_run: mock.Mock) -> None:
    """xdotool only prints a note about it and exits with 0."""
    from gptme.tools.computer import _linux_handle_key_sequence

    mock_run.return_value = mock.Mock(
        stdout="", stderr="(symbol) No such key name 'nokey'. Ignoring it.\n"
    )
    with pytest.raises(RuntimeError, match="Unknown key name: 'nokey'"):
        _linux_handle_key_sequence("nokey", ":1")
