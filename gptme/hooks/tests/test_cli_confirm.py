"""Tests for cli_confirm hook."""

from unittest.mock import patch

import pytest

from gptme.hooks.cli_confirm import (
    _get_ext_for_tool,
    _get_lang_for_tool,
    _handle_response,
    cli_confirm_hook,
    register,
    reset_auto_confirm,
    set_auto_confirm,
)
from gptme.hooks.confirm import (
    ConfirmAction,
    ConfirmationResult,
)
from gptme.hooks.confirm import (
    reset_auto_confirm as _reset,
)
from gptme.tools.base import ToolUse


def _decide(*args) -> ConfirmationResult:
    """_handle_response for answers that decide something."""
    result = _handle_response(*args)
    assert result is not None
    return result


@pytest.fixture(autouse=True)
def reset_state():
    """Reset auto-confirm state before each test."""
    _reset()
    yield
    _reset()


class TestGetLangForTool:
    """Tests for _get_lang_for_tool helper."""

    def test_python_tool(self):
        assert _get_lang_for_tool("python") == "python"

    def test_ipython_tool(self):
        assert _get_lang_for_tool("ipython") == "python"

    def test_shell_tool(self):
        assert _get_lang_for_tool("shell") == "bash"

    def test_save_tool(self):
        assert _get_lang_for_tool("save") == "text"

    def test_append_tool(self):
        assert _get_lang_for_tool("append") == "text"

    def test_patch_tool(self):
        assert _get_lang_for_tool("patch") == "diff"

    def test_unknown_tool_defaults_to_text(self):
        assert _get_lang_for_tool("browser") == "text"
        assert _get_lang_for_tool("unknown") == "text"


class TestGetExtForTool:
    """Tests for _get_ext_for_tool helper."""

    def test_save_with_python_file(self):
        tool = ToolUse(tool="save", args=["test.py"], content="print('hi')")
        assert _get_ext_for_tool(tool) == "py"

    def test_save_with_js_file(self):
        tool = ToolUse(tool="save", args=["app.js"], content="console.log()")
        assert _get_ext_for_tool(tool) == "js"

    def test_append_with_md_file(self):
        tool = ToolUse(tool="append", args=["README.md"], content="# Title")
        assert _get_ext_for_tool(tool) == "md"

    def test_patch_with_file(self):
        tool = ToolUse(tool="patch", args=["file.rs"], content="diff content")
        assert _get_ext_for_tool(tool) == "rs"

    def test_save_no_extension(self):
        tool = ToolUse(tool="save", args=["Makefile"], content="all:")
        assert _get_ext_for_tool(tool) is None

    def test_save_no_args(self):
        tool = ToolUse(tool="save", args=None, content="content")
        assert _get_ext_for_tool(tool) is None

    def test_python_tool(self):
        tool = ToolUse(tool="python", args=None, content="print('hi')")
        assert _get_ext_for_tool(tool) == "py"

    def test_ipython_tool(self):
        tool = ToolUse(tool="ipython", args=None, content="print('hi')")
        assert _get_ext_for_tool(tool) == "py"

    def test_shell_tool(self):
        tool = ToolUse(tool="shell", args=None, content="ls -la")
        assert _get_ext_for_tool(tool) == "sh"

    def test_unknown_tool(self):
        tool = ToolUse(tool="browser", args=None, content="url")
        assert _get_ext_for_tool(tool) is None


class TestHandleResponse:
    """Tests for _handle_response function."""

    def _make_tool(self, tool="shell", content="ls -la"):
        return ToolUse(tool=tool, args=None, content=content)

    def test_yes_response(self):
        result = _decide("y", "content", True, True, self._make_tool())
        assert result.action == ConfirmAction.CONFIRM

    def test_yes_full_word(self):
        result = _decide("yes", "content", True, True, self._make_tool())
        assert result.action == ConfirmAction.CONFIRM

    def test_empty_response_confirms(self):
        result = _decide("", "content", True, True, self._make_tool())
        assert result.action == ConfirmAction.CONFIRM

    def test_no_response(self):
        result = _decide("n", "content", True, True, self._make_tool())
        assert result.action == ConfirmAction.SKIP
        assert "Declined" in (result.message or "")

    def test_no_full_word(self):
        result = _decide("no", "content", True, True, self._make_tool())
        assert result.action == ConfirmAction.SKIP

    def test_unknown_response_skips(self):
        result = _decide("xyz", "content", True, True, self._make_tool())
        assert result.action == ConfirmAction.SKIP
        assert "Unknown" in (result.message or "")

    @patch("gptme.hooks.cli_confirm.copy", return_value=True)
    def test_copy_response(self, mock_copy):
        result = _decide("c", "content", True, True, self._make_tool())
        assert result.action == ConfirmAction.SKIP
        assert "clipboard" in (result.message or "").lower()
        mock_copy.assert_called_once()

    @patch("gptme.hooks.cli_confirm.copy", return_value=False)
    def test_failed_copy_decides_nothing(self, mock_copy):
        """No clipboard tool installed: don't skip or claim the code was copied."""
        result = _handle_response("c", "content", True, True, self._make_tool())
        assert result is None

    def test_copy_when_not_copiable(self):
        # When not copiable, 'c' should be treated as unknown
        result = _decide("c", "content", True, False, self._make_tool())
        assert result.action == ConfirmAction.SKIP
        assert "Unknown" in (result.message or "")

    @patch("gptme.hooks.cli_confirm.edit_text_with_editor", return_value="edited")
    def test_edit_response_with_changes(self, mock_edit):
        result = _decide("e", "original", True, True, self._make_tool())
        assert result.action == ConfirmAction.EDIT
        assert result.edited_content == "edited"

    @patch("gptme.hooks.cli_confirm.edit_text_with_editor", return_value="same content")
    def test_edit_response_no_changes(self, mock_edit):
        result = _decide("e", "same content", True, True, self._make_tool())
        assert result.action == ConfirmAction.SKIP
        assert "No changes" in (result.message or "")

    def test_edit_when_not_editable(self):
        # When not editable, 'e' should be treated as unknown
        result = _decide("e", "content", False, True, self._make_tool())
        assert result.action == ConfirmAction.SKIP
        assert "Unknown" in (result.message or "")

    def test_auto_confirm_infinite(self):
        result = _decide("a", "content", True, True, self._make_tool())
        assert result.action == ConfirmAction.CONFIRM
        # Verify auto-confirm is now set
        from gptme.hooks.confirm import is_auto_confirm_active

        assert is_auto_confirm_active()

    def test_auto_confirm_with_count(self):
        result = _decide("a 5", "content", True, True, self._make_tool())
        assert result.action == ConfirmAction.CONFIRM
        from gptme.hooks.confirm import is_auto_confirm_active

        assert is_auto_confirm_active()

    def test_auto_full_word(self):
        result = _decide("auto", "content", True, True, self._make_tool())
        assert result.action == ConfirmAction.CONFIRM

    def test_auto_with_number(self):
        result = _decide("auto 10", "content", True, True, self._make_tool())
        assert result.action == ConfirmAction.CONFIRM


class TestCliConfirmHook:
    """Tests for the main cli_confirm_hook function."""

    @pytest.mark.parametrize("help_answer", ["?", "h", "help"])
    def test_help_asks_again_for_the_same_tool(self, help_answer):
        """Asking for help must not skip the tool."""
        tool = ToolUse(tool="shell", args=None, content="ls")
        with (
            patch("gptme.hooks.cli_confirm.print_preview"),
            patch("gptme.hooks.cli_confirm.print_bell"),
            patch("gptme.hooks.cli_confirm.flush_stdin"),
            patch("gptme.hooks.cli_confirm.print_confirmation_help") as show_help,
            patch(
                "gptme.hooks.cli_confirm.prompt_alert",
                side_effect=[help_answer, "y"],
            ) as ask,
        ):
            result = cli_confirm_hook(tool)
        assert result.action == ConfirmAction.CONFIRM
        show_help.assert_called_once()
        assert ask.call_count == 2
        assert ask.call_args_list[0] == ask.call_args_list[1]

    def test_auto_confirm_mode(self):
        """When auto-confirm is active, hook confirms without prompting."""
        set_auto_confirm(None)  # Infinite auto-confirm
        tool = ToolUse(tool="shell", args=None, content="ls")
        with patch("gptme.hooks.cli_confirm.print_preview"):
            result = cli_confirm_hook(tool)
        assert result.action == ConfirmAction.CONFIRM

    def test_auto_confirm_with_count(self):
        """Auto-confirm with count decrements and eventually stops."""
        set_auto_confirm(2)
        tool = ToolUse(tool="shell", args=None, content="ls")

        with patch("gptme.hooks.cli_confirm.print_preview"):
            result1 = cli_confirm_hook(tool)
            result2 = cli_confirm_hook(tool)

        assert result1.action == ConfirmAction.CONFIRM
        assert result2.action == ConfirmAction.CONFIRM

        # Third call should prompt (count exhausted)
        # We'd need to mock prompt_alert for this

    def test_preview_shown_even_in_auto_confirm(self):
        """Preview is always shown, even in auto-confirm mode."""
        set_auto_confirm(None)
        tool = ToolUse(tool="shell", args=None, content="echo hello")
        with patch("gptme.hooks.cli_confirm.print_preview") as mock_preview:
            cli_confirm_hook(tool)
        mock_preview.assert_called_once_with("echo hello", "bash", copy=True)

    def test_no_content_skips_preview(self):
        """No preview when tool has no content."""
        set_auto_confirm(None)
        tool = ToolUse(tool="shell", args=None, content=None)
        with patch("gptme.hooks.cli_confirm.print_preview") as mock_preview:
            result = cli_confirm_hook(tool)
        mock_preview.assert_not_called()
        assert result.action == ConfirmAction.CONFIRM

    @patch("gptme.util.terminal.termios", None)
    @patch("gptme.hooks.cli_confirm.prompt_alert", return_value="y")
    @patch("gptme.hooks.cli_confirm.print_preview")
    @patch("gptme.hooks.cli_confirm.print_bell")
    def test_interactive_confirm(self, mock_bell, mock_preview, mock_prompt):
        """Interactive confirmation with user saying yes."""
        tool = ToolUse(tool="shell", args=None, content="rm -rf /tmp/test")
        result = cli_confirm_hook(tool)
        assert result.action == ConfirmAction.CONFIRM
        mock_bell.assert_called_once()

    @patch("gptme.util.terminal.termios", None)
    @patch("gptme.hooks.cli_confirm.prompt_alert", return_value="n")
    @patch("gptme.hooks.cli_confirm.print_preview")
    @patch("gptme.hooks.cli_confirm.print_bell")
    def test_interactive_decline(self, mock_bell, mock_preview, mock_prompt):
        """Interactive confirmation with user saying no."""
        tool = ToolUse(tool="shell", args=None, content="dangerous command")
        result = cli_confirm_hook(tool)
        assert result.action == ConfirmAction.SKIP

    def test_custom_preview(self):
        """Custom preview overrides tool content."""
        set_auto_confirm(None)
        tool = ToolUse(tool="patch", args=None, content="raw patch")
        with patch("gptme.hooks.cli_confirm.print_preview") as mock_preview:
            cli_confirm_hook(tool, preview="formatted diff")
        mock_preview.assert_called_once_with("formatted diff", "diff", copy=True)


class TestRegister:
    """Tests for hook registration."""

    def test_register_adds_hook(self):
        """register() adds cli_confirm to the hook registry."""
        from gptme.hooks import HookType, get_hooks

        register()

        hooks = get_hooks(HookType.TOOL_CONFIRM)
        hook_names = [h.name for h in hooks]
        assert "cli_confirm" in hook_names


class TestAutoConfirmWrappers:
    """Tests for the re-exported auto-confirm functions."""

    def test_set_and_reset(self):
        """set_auto_confirm and reset_auto_confirm work correctly."""
        from gptme.hooks.confirm import is_auto_confirm_active

        assert not is_auto_confirm_active()

        set_auto_confirm(None)
        assert is_auto_confirm_active()

        reset_auto_confirm()
        assert not is_auto_confirm_active()

    def test_set_with_count(self):
        """set_auto_confirm with count works."""
        from gptme.hooks.confirm import is_auto_confirm_active

        set_auto_confirm(3)
        assert is_auto_confirm_active()

        reset_auto_confirm()
        assert not is_auto_confirm_active()


class TestPrintConfirmationHelp:
    """Help text must only advertise choices the hook will honour (#5571)."""

    def test_default_yes_advertises_auto_confirm(self, capsys):
        from gptme.util.ask_execute import print_confirmation_help

        print_confirmation_help(copiable=True, editable=True, default=True)
        out = capsys.readouterr().out
        assert " y - execute the code" in out
        assert " n - do not execute the code" in out
        assert " c - copy the code to the clipboard" in out
        assert " e - edit the code before executing" in out
        assert " a - stop asking for the rest of the session" in out
        assert " a N - auto-confirm next N operations" in out
        assert "Default is 'y' if answer is empty." in out
        assert "explicit decision" not in out

    def test_default_no_hides_auto_confirm(self, capsys):
        from gptme.util.ask_execute import print_confirmation_help

        print_confirmation_help(copiable=True, editable=False, default=False)
        out = capsys.readouterr().out
        assert " y - execute the code" in out
        assert " n - do not execute the code" in out
        assert " c - copy the code to the clipboard" in out
        assert " e - edit" not in out
        assert " a - " not in out
        assert " a N " not in out
        assert "explicit decision: 'y' approves, 'n' declines." in out
        assert "Auto-confirm is not available here." in out
        assert "Default is 'n' if answer is empty." in out

    def test_help_response_for_ordinary_confirmation_lists_auto(self, capsys):
        """Unpatched `?` on a default-Yes tool still shows the auto choices."""
        tool = ToolUse(tool="shell", args=None, content="ls")
        with (
            patch("gptme.hooks.cli_confirm.print_preview"),
            patch("gptme.hooks.cli_confirm.print_bell"),
            patch("gptme.hooks.cli_confirm.flush_stdin"),
            patch("gptme.hooks.cli_confirm.prompt_alert", side_effect=["?", "n"]),
        ):
            result = cli_confirm_hook(tool)
        assert result.message == "Declined by user"
        out = capsys.readouterr().out
        assert " a - stop asking for the rest of the session" in out
        assert "Default is 'y' if answer is empty." in out
