"""Tests for util/terminal.py - terminal title manipulation and conversation state."""

import sys
from io import StringIO
from unittest.mock import patch

import pytest

from gptme.util.terminal import (
    _make_title,
    flush_stdin,
    get_current_conv_name,
    reset_terminal_title,
    set_current_conv_name,
    set_terminal_state,
    set_terminal_title,
    terminal_state_title,
)


@pytest.fixture(autouse=True)
def reset_conv_name():
    """Reset global conversation name state before each test."""
    set_current_conv_name(None)
    yield
    set_current_conv_name(None)


class TestMakeTitle:
    """Tests for _make_title() internal function."""

    def test_default_title(self):
        """Default title without state or conversation name is 'gptme'."""
        set_current_conv_name(None)
        assert _make_title() == "gptme"

    def test_title_with_state(self):
        """Title includes state when provided."""
        set_current_conv_name(None)
        result = _make_title(state="🤔 thinking")
        assert result == "gptme - 🤔 thinking"

    def test_title_with_conv_name(self):
        """Title includes conversation name when set."""
        set_current_conv_name("my-conversation")
        result = _make_title()
        assert result == "gptme - my-conversation"

    def test_title_with_state_and_conv_name(self):
        """Title includes both state and conversation name."""
        set_current_conv_name("my-conv")
        result = _make_title(state="✅ done")
        assert result == "gptme - ✅ done - my-conv"

    def test_title_with_none_state(self):
        """None state is treated as no state."""
        set_current_conv_name(None)
        result = _make_title(state=None)
        assert result == "gptme"

    def test_title_starts_with_gptme(self):
        """Title always starts with 'gptme'."""
        for state in (None, "thinking", "done"):
            result = _make_title(state=state)
            assert result.startswith("gptme")

    def test_title_conv_name_cleared(self):
        """Clearing conv name removes it from title."""
        set_current_conv_name("old-conv")
        assert "old-conv" in _make_title()
        set_current_conv_name(None)
        assert "old-conv" not in _make_title()


class TestConvNameManagement:
    """Tests for get/set_current_conv_name."""

    def test_default_conv_name_is_none(self):
        """Default conversation name is None."""
        set_current_conv_name(None)
        assert get_current_conv_name() is None

    def test_set_conv_name(self):
        """Can set conversation name."""
        set_current_conv_name("test-conversation")
        assert get_current_conv_name() == "test-conversation"

    def test_clear_conv_name(self):
        """Can clear conversation name by setting None."""
        set_current_conv_name("test")
        set_current_conv_name(None)
        assert get_current_conv_name() is None

    def test_update_conv_name(self):
        """Can update conversation name."""
        set_current_conv_name("first")
        set_current_conv_name("second")
        assert get_current_conv_name() == "second"

    def test_set_is_callable(self):
        """set_current_conv_name is callable without error."""
        set_current_conv_name("test")  # Should not raise

    def test_get_returns_string_or_none(self):
        """get_current_conv_name returns str or None."""
        assert get_current_conv_name() is None
        set_current_conv_name("hello")
        assert isinstance(get_current_conv_name(), str)


class TestSetRawTitle:
    """Tests for terminal title setting (no-ops when not a TTY)."""

    def test_set_terminal_title_no_output_when_not_tty(self):
        """set_terminal_title does nothing when stdout is not a TTY."""
        fake_stdout = StringIO()
        with patch.object(sys, "stdout", fake_stdout):
            set_terminal_title("Test Title")
        # No output written (not a TTY)
        assert fake_stdout.getvalue() == ""

    def test_set_terminal_state_no_output_when_not_tty(self):
        """set_terminal_state does nothing when stdout is not a TTY."""
        fake_stdout = StringIO()
        with patch.object(sys, "stdout", fake_stdout):
            set_terminal_state("🤔 thinking")
        assert fake_stdout.getvalue() == ""

    def test_reset_terminal_title_no_output_when_not_tty(self):
        """reset_terminal_title does nothing when stdout is not a TTY."""
        fake_stdout = StringIO()
        with patch.object(sys, "stdout", fake_stdout):
            reset_terminal_title()
        assert fake_stdout.getvalue() == ""

    def test_set_raw_title_writes_ansi_when_tty(self):
        """_set_raw_title writes ANSI escape when stdout is a TTY."""
        from gptme.util.terminal import _set_raw_title

        fake_stdout = StringIO()
        fake_stdout.isatty = lambda: True  # type: ignore[method-assign]
        with patch.object(sys, "stdout", fake_stdout):
            _set_raw_title("Test Title")
        output = fake_stdout.getvalue()
        assert "Test Title" in output
        assert "\033]0;" in output
        assert "\007" in output

    def test_set_terminal_title_writes_ansi_when_tty(self):
        """set_terminal_title writes ANSI escape when stdout is a TTY."""
        fake_stdout = StringIO()
        fake_stdout.isatty = lambda: True  # type: ignore[method-assign]
        with patch.object(sys, "stdout", fake_stdout):
            set_terminal_title("Custom Title")
        output = fake_stdout.getvalue()
        assert "Custom Title" in output

    def test_set_terminal_state_uses_make_title_format(self):
        """set_terminal_state writes title in expected format."""
        fake_stdout = StringIO()
        fake_stdout.isatty = lambda: True  # type: ignore[method-assign]
        set_current_conv_name("my-conv")
        with patch.object(sys, "stdout", fake_stdout):
            set_terminal_state("✅ done")
        output = fake_stdout.getvalue()
        assert "gptme" in output
        assert "✅ done" in output
        assert "my-conv" in output


class TestTerminalStateContextManager:
    """Tests for terminal_state_title context manager."""

    def test_context_manager_calls_reset_on_exit(self):
        """Context manager resets terminal title on exit."""
        reset_calls = []
        set_calls = []

        def mock_set_state(state=None):
            set_calls.append(state)

        def mock_reset():
            reset_calls.append(True)

        with (
            patch("gptme.util.terminal.set_terminal_state", mock_set_state),
            patch("gptme.util.terminal.reset_terminal_title", mock_reset),
            terminal_state_title("🤔 thinking"),
        ):
            pass

        assert len(set_calls) == 1
        assert set_calls[0] == "🤔 thinking"
        assert len(reset_calls) == 1

    def test_context_manager_resets_on_exception(self):
        """Context manager resets title even when exception occurs."""
        reset_calls = []

        def mock_reset():
            reset_calls.append(True)

        with (
            pytest.raises(ValueError, match="test error"),
            patch("gptme.util.terminal.set_terminal_state", lambda state=None: None),
            patch("gptme.util.terminal.reset_terminal_title", mock_reset),
            terminal_state_title("running"),
        ):
            raise ValueError("test error")

        assert len(reset_calls) == 1

    def test_context_manager_yields_none(self):
        """Context manager yields None (no value)."""
        with (
            patch("gptme.util.terminal.set_terminal_state", lambda state=None: None),
            patch("gptme.util.terminal.reset_terminal_title", lambda: None),
            terminal_state_title("state") as value,
        ):
            assert value is None

    def test_context_manager_no_state(self):
        """Context manager works with no state argument."""
        reset_calls = []

        def mock_reset():
            reset_calls.append(True)

        with (
            patch("gptme.util.terminal.set_terminal_state", lambda state=None: None),
            patch("gptme.util.terminal.reset_terminal_title", mock_reset),
            terminal_state_title(),
        ):
            pass

        assert len(reset_calls) == 1


class TestFlushStdin:
    """Tests for flush_stdin()."""

    def test_flush_stdin_no_error_when_not_tty(self):
        """flush_stdin doesn't raise when stdin is not a TTY."""
        fake_stdin = StringIO()
        with patch.object(sys, "stdin", fake_stdin):
            flush_stdin()  # Should not raise

    def test_flush_stdin_is_callable(self):
        """flush_stdin is callable."""
        assert callable(flush_stdin)

    def test_flush_stdin_no_exception(self):
        """flush_stdin completes without exception."""
        flush_stdin()  # Should not raise


def _bar(n: int) -> str:
    return "".join(f"\r{i}%|{'#' * i}| {i}/{n} [512.3it/s]" for i in range(n + 1))


def test_collapse_progress_keeps_the_last_repaint():
    from gptme.util.terminal import collapse_progress

    assert collapse_progress(f"start\n{_bar(9)}\ndone\n") == (
        "start\n[9 progress updates omitted] 9%|#########| 9/9 [512.3it/s]\ndone\n"
    )


def test_collapse_progress_keeps_a_message_between_repaints():
    from gptme.util.terminal import collapse_progress

    out = collapse_progress(_bar(9) + "\rerror: disk full" + _bar(9))
    assert "error: disk full" in out
    assert out.count("it/s") == 2


@pytest.mark.parametrize(
    "text",
    [
        "a\r\nb\r\nc\r\nd\r\ne\r\nf\r\n",  # CRLF file
        "one\rtwo\rthree\rfour\rfive\rsix\rseven\n",  # CR-only file
        "x,y\r" + "".join(f"{i},{i * 2}\r" for i in range(50)),  # its number rows
        "Rebasing (1/2)\rRebasing (2/2)\rdone\n",  # a few repaints
        "a,b\r" + "".join(f"{i},{i}%\r" for i in range(10)),  # percent column
        "".join(f"12:00:{i:02} 12:01:{i:02}\r" for i in range(10)),  # two stamps
        "".join(f"[12:00:{i:02}, 7] ok\r" for i in range(10)),  # stamped rows
        "".join(f"[12:00:{i:02}, 200 GET /health]\r" for i in range(10)),
        "".join(f"{i} bytes copied\r" for i in range(10)),
        "\rone\rtwo\rthree\rfour\rfive\n",  # leading CR
        "a\r\r \r\r\rb",  # empty and blank rows
        "",
    ],
)
def test_collapse_progress_leaves_other_carriage_returns(text):
    from gptme.util.terminal import collapse_progress

    assert collapse_progress(text) == text


@pytest.mark.parametrize(
    "frame",
    [
        "{i:3}% [=====>      ] {i}K",  # wget
        "{i}%[=====>      ]",  # wget, narrow
        "Receiving objects: {i:3}% ({i}/100)",  # git --progress
        "[=====>      ] {i}%",
        "Working... ━━╸ {i}% 0:00:12",  # rich
        "#####            {i}.0%",  # curl -#
        "{i}it [00:0{i}, 326.80it/s]",  # tqdm without a total
        "Loading: {i} files [1:02:0{i},  1.50s/ files]",
        "{i}.1MB [00:0{i}, 4.00MB/s, loss=0.{i}]",
        "    167,510,01{i}  55%   39.09MB/s    0:00:0{i}  ",  # rsync
        "54215783219{i} bytes (542 GB, 505 GiB) copied, {i} s, 136 GB/s",  # dd
        "frame= 338{i} fps=338 q=-0.0 size=N/A time=00:01:52.8{i} bitrate=N/A speed= 113x    ",
        "size=    25{i}kB time=00:00:1{i}.05 bitrate= 128.{i}kbits/s dup=0 drop=0 speed=20.1x",
    ],
)
def test_collapse_progress_reads_common_bars(frame):
    from gptme.util.terminal import collapse_progress

    out = collapse_progress("".join(f"\r{frame.format(i=i)}" for i in range(10)))
    assert out.startswith("[9 progress updates omitted]")


def test_collapse_progress_reads_a_rate_that_changes_its_unit():
    from gptme.util.terminal import collapse_progress

    rates = ["998.12kB/s", "1.02MB/s", "0.00B/s"] * 3
    text = "".join(f"\r  {i},510 {i}%  {r}  0:00:0{i}" for i, r in enumerate(rates))
    assert collapse_progress(text).startswith("[8 progress updates omitted]")


def test_collapse_progress_reads_the_curl_meter():
    from gptme.util.terminal import collapse_progress

    frames = "".join(
        f"\r {i} 1666k   {i}  {i * 16}k    0     0  40953      0  "
        f"0:00:41  0:00:{i:02} {'--:--:--' if i < 2 else ' 0:00:33'} 40955"
        for i in range(20)
    )
    out = collapse_progress(f"  % Total    % Received{frames}\n")
    assert out.startswith("  % Total    % Received\r")
    assert out.count("1666k") == 1
    assert "0:00:19" in out


@pytest.mark.parametrize(
    ("os_name", "env", "expected"),
    [
        ("posix", {}, "export OPENAI_API_KEY='sk-...'"),
        # Native Windows terminals open PowerShell, which has no `export`.
        ("nt", {}, "$env:OPENAI_API_KEY = 'sk-...'"),
        (
            "nt",
            {"SHELL": r"C:\Program Files\PowerShell\7\pwsh.exe"},
            "$env:OPENAI_API_KEY = 'sk-...'",
        ),
        # Git Bash / MSYS2 on Windows uses POSIX `export`.
        ("nt", {"MSYSTEM": "MINGW64"}, "export OPENAI_API_KEY='sk-...'"),
        ("nt", {"SHELL": "/usr/bin/bash"}, "export OPENAI_API_KEY='sk-...'"),
        (
            "nt",
            {"SHELL": r"C:\Program Files\Git\usr\bin\bash.exe"},
            "export OPENAI_API_KEY='sk-...'",
        ),
        ("nt", {"SHELL": "/bin/zsh"}, "export OPENAI_API_KEY='sk-...'"),
    ],
)
def test_set_env_hint_matches_the_shell(monkeypatch, os_name, env, expected):
    from gptme.util import terminal

    monkeypatch.setattr(terminal.os, "name", os_name)
    monkeypatch.delenv("MSYSTEM", raising=False)
    monkeypatch.delenv("SHELL", raising=False)
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    assert terminal.set_env_hint("OPENAI_API_KEY", "sk-...") == expected
