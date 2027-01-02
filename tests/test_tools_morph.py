"""Tests for the morph tool — AI-powered fast file editing.

Tests cover:
- preview_morph: diff generation for previews
- execute_morph_impl: file writing with concurrent modification detection
- execute_morph: end-to-end with API mocking
- is_openrouter_available: provider detection
- examples: output format
- tool spec: registration and parameters
"""

import os
import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

# File permission tests are meaningless when running as root (root bypasses chmod)
# or on Windows (where chmod cannot revoke read permissions).
skip_if_root = pytest.mark.skipif(
    sys.platform == "win32"
    or (getattr(os, "getuid", None) is not None and os.getuid() == 0),
    reason="File permission tests are not meaningful on Windows or when running as root",
)

from gptme.hooks.confirm import ConfirmationResult
from gptme.message import Message
from gptme.tools.morph import (
    execute_morph,
    execute_morph_impl,
    is_openrouter_available,
    preview_morph,
    tool,
)
from gptme.util.ask_execute import execute_with_confirmation

# ── preview_morph ──────────────────────────────────────────────────────


class TestPreviewMorph:
    """Tests for preview_morph — generates diff previews."""

    def test_returns_diff_for_changed_content(self, tmp_path: Path):
        """Preview shows unified diff when content differs from file."""
        f = tmp_path / "hello.py"
        f.write_text("print('hello')\n")
        result = preview_morph("print('world')\n", f)
        assert result is not None
        assert "---" in result
        assert "+++" in result
        assert "-print('hello')" in result
        assert "+print('world')" in result

    def test_returns_no_changes_for_identical_content(self, tmp_path: Path):
        """Preview says 'No changes' when content matches file."""
        f = tmp_path / "same.py"
        f.write_text("unchanged\n")
        result = preview_morph("unchanged\n", f)
        assert result == "No changes would be made"

    def test_returns_error_for_missing_file(self, tmp_path: Path):
        """Preview returns error when file doesn't exist."""
        result = preview_morph("content", tmp_path / "nope.py")
        assert result == "File does not exist"

    def test_returns_error_for_none_path(self):
        """Preview returns error when path is None."""
        result = preview_morph("content", None)
        assert result == "File does not exist"

    def test_multiline_diff(self, tmp_path: Path):
        """Preview correctly shows multi-line diffs."""
        f = tmp_path / "multi.py"
        f.write_text("line1\nline2\nline3\n")
        result = preview_morph("line1\nchanged\nline3\n", f)
        assert result is not None
        assert "-line2" in result
        assert "+changed" in result

    def test_addition_diff(self, tmp_path: Path):
        """Preview shows added lines."""
        f = tmp_path / "add.py"
        f.write_text("line1\nline2\n")
        result = preview_morph("line1\nline2\nline3\n", f)
        assert result is not None
        assert "+line3" in result

    def test_deletion_diff(self, tmp_path: Path):
        """Preview shows removed lines."""
        f = tmp_path / "del.py"
        f.write_text("line1\nline2\nline3\n")
        result = preview_morph("line1\nline3\n", f)
        assert result is not None
        assert "-line2" in result

    @skip_if_root
    def test_exception_during_read(self, tmp_path: Path):
        """Preview handles read errors gracefully."""
        f = tmp_path / "unreadable.py"
        f.write_text("content")
        f.chmod(0o000)
        try:
            result = preview_morph("new content", f)
            assert result is not None
            assert "Preview failed:" in result
        finally:
            f.chmod(0o644)


# ── execute_morph_impl ─────────────────────────────────────────────────


class TestExecuteMorphImpl:
    """Tests for execute_morph_impl — writes edits with safety checks."""

    def test_successful_edit(self, tmp_path: Path):
        """Writes new content and returns diff message."""
        f = tmp_path / "target.py"
        original = "def foo():\n    pass\n"
        f.write_text(original)

        msgs = list(execute_morph_impl("def foo():\n    return 42\n", f, original))
        assert len(msgs) == 1
        assert "Edit successfully applied" in msgs[0].content
        assert "-    pass" in msgs[0].content
        assert "+    return 42" in msgs[0].content
        assert f.read_text() == "def foo():\n    return 42\n"

    def test_successful_edit_preserves_crlf(self, tmp_path: Path):
        """A CRLF file keeps CRLF line endings after an edit."""
        f = tmp_path / "crlf.py"
        f.write_bytes(b"def foo():\r\n    pass\r\n")
        original = "def foo():\n    pass\n"  # as read in universal-newline mode

        list(execute_morph_impl("def foo():\n    return 42\n", f, original))
        assert f.read_bytes() == b"def foo():\r\n    return 42\r\n"

    def test_crlf_in_morph_output_normalized_for_lf_file(self, tmp_path: Path):
        """CRLF in morph output is normalized for an LF file (no mixed endings)."""
        f = tmp_path / "lf.py"
        f.write_bytes(b"def foo():\n    pass\n")
        original = "def foo():\n    pass\n"

        list(execute_morph_impl("def foo():\r\n    return 42\r\n", f, original))
        assert f.read_bytes() == b"def foo():\n    return 42\n"

    def test_concurrent_modification_detected(self, tmp_path: Path):
        """Refuses edit when file was modified since patch generation."""
        f = tmp_path / "race.py"
        f.write_text("original content")

        # Pass stale expected content — simulates another process editing
        msgs = list(execute_morph_impl("new content", f, "stale expected content"))
        assert len(msgs) == 1
        assert "has been modified since" in msgs[0].content
        # File should NOT have been overwritten
        assert f.read_text() == "original content"

    def test_no_change_edit(self, tmp_path: Path):
        """Warns when edit results in identical content."""
        f = tmp_path / "nochange.py"
        content = "same content\n"
        f.write_text(content)

        msgs = list(execute_morph_impl(content, f, content))
        assert len(msgs) == 1
        assert "no changes" in msgs[0].content.lower()
        assert f.read_text() == content

    def test_no_path_raises(self):
        """Raises ValueError when path is None."""
        with pytest.raises(ValueError, match="No file path"):
            list(execute_morph_impl("content", None, "original"))

    def test_file_not_found_raises(self, tmp_path: Path):
        """Raises ValueError for missing file."""
        with pytest.raises(ValueError, match="No such file"):
            list(execute_morph_impl("content", tmp_path / "missing.py", "original"))

    @skip_if_root
    def test_permission_denied_raises(self, tmp_path: Path):
        """Raises ValueError when file is not writable."""
        f = tmp_path / "readonly.py"
        f.write_text("original")
        f.chmod(0o444)
        try:
            with pytest.raises(ValueError, match="Permission denied"):
                list(execute_morph_impl("new content", f, "original"))
        finally:
            f.chmod(0o644)

    def test_large_edit(self, tmp_path: Path):
        """Handles large file edits correctly."""
        f = tmp_path / "large.py"
        original = "\n".join(f"line{i}" for i in range(1000)) + "\n"
        f.write_text(original)
        edited = original.replace("line500", "CHANGED_LINE")

        msgs = list(execute_morph_impl(edited, f, original))
        assert len(msgs) == 1
        assert "Edit successfully applied" in msgs[0].content
        assert "CHANGED_LINE" in f.read_text()

    def test_empty_file_edit(self, tmp_path: Path):
        """Handles editing an empty file."""
        f = tmp_path / "empty.py"
        f.write_text("")
        msgs = list(execute_morph_impl("new content\n", f, ""))
        assert len(msgs) == 1
        assert "Edit successfully applied" in msgs[0].content
        assert f.read_text() == "new content\n"

    def test_edit_to_empty(self, tmp_path: Path):
        """Handles editing file to empty content."""
        f = tmp_path / "clear.py"
        original = "some content\n"
        f.write_text(original)
        msgs = list(execute_morph_impl("", f, original))
        assert len(msgs) == 1
        assert "Edit successfully applied" in msgs[0].content
        assert f.read_text() == ""


# ── execute_morph (end-to-end with mocks) ──────────────────────────────


class TestExecuteMorph:
    """Tests for execute_morph — full pipeline with API mocking."""

    def test_no_code_returns_error(self):
        """Returns error when no edit instructions provided."""
        msgs = list(execute_morph(None, ["file.py"], None))
        assert len(msgs) == 1
        assert "No edit instructions" in msgs[0].content

    def test_empty_code_returns_error(self):
        """Returns error when code is empty string."""
        msgs = list(execute_morph("", ["file.py"], None))
        assert len(msgs) == 1
        assert "No edit instructions" in msgs[0].content

    def test_no_file_path_raises(self):
        """Raises ValueError when no file path can be determined."""
        # get_path raises ValueError("No filename provided") with None args
        with pytest.raises(ValueError, match="No filename"):
            list(execute_morph("some edit", None, None))

    def test_file_not_found_returns_error(self, tmp_path: Path):
        """Returns error when target file doesn't exist."""
        missing = tmp_path / "doesnt_exist.py"
        msgs = list(execute_morph("edit", [str(missing)], None))
        assert len(msgs) == 1
        assert "File not found" in msgs[0].content

    def test_path_traversal_raises(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ):
        """Rejects paths that escape current directory."""
        target = tmp_path / "legit.py"
        target.write_text("content")
        # Set cwd to a subdirectory so the file path escapes it
        sub = tmp_path / "subdir"
        sub.mkdir()
        monkeypatch.chdir(sub)
        with pytest.raises(ValueError, match="Path traversal"):
            list(execute_morph("edit", ["../legit.py"], None))

    @patch("gptme.tools.morph._chat_complete")
    def test_api_failure_returns_error(self, mock_chat: MagicMock, tmp_path: Path):
        """Returns error when Morph API call fails."""
        f = tmp_path / "api_fail.py"
        f.write_text("original content")
        mock_chat.side_effect = RuntimeError("API connection failed")

        msgs = list(execute_morph("edit instructions", [str(f)], None))
        assert len(msgs) == 1
        assert "failed Morph API call" in msgs[0].content

    @patch("gptme.tools.morph._chat_complete")
    def test_empty_api_response_returns_error(
        self, mock_chat: MagicMock, tmp_path: Path
    ):
        """Returns error when Morph API returns empty content."""
        f = tmp_path / "empty_resp.py"
        f.write_text("original content")
        mock_chat.return_value = ("", {})

        msgs = list(execute_morph("edit instructions", [str(f)], None))
        assert len(msgs) == 1
        assert "empty content" in msgs[0].content

    @patch("gptme.tools.morph._chat_complete")
    def test_whitespace_only_api_response_returns_error(
        self, mock_chat: MagicMock, tmp_path: Path
    ):
        """Returns error when Morph API returns only whitespace."""
        f = tmp_path / "ws_resp.py"
        f.write_text("original content")
        mock_chat.return_value = ("   \n  ", {})

        msgs = list(execute_morph("edit instructions", [str(f)], None))
        assert len(msgs) == 1
        assert "empty content" in msgs[0].content

    @patch("gptme.tools.morph.execute_with_confirmation")
    @patch("gptme.tools.morph._chat_complete")
    def test_successful_api_call_passes_to_confirmation(
        self,
        mock_chat: MagicMock,
        mock_confirm: MagicMock,
        tmp_path: Path,
    ):
        """Successful API call forwards edited content to confirmation flow."""
        f = tmp_path / "success.py"
        f.write_text("original content")
        mock_chat.return_value = ("edited content", {})
        mock_confirm.return_value = iter([Message("system", "Applied")])

        list(execute_morph("edit instructions", [str(f)], None))
        assert mock_confirm.called
        call_kwargs = mock_confirm.call_args
        # First positional arg should be the edited content
        assert call_kwargs[0][0] == "edited content"

    @pytest.mark.parametrize("file_newline", ["\n", "\r\n"])
    @pytest.mark.parametrize(
        "response",
        ["    new = 2\n\n", "\tnew = 2  \n", "\n    new = 2", "    new = 2\r\n\r\n"],
    )
    def test_preserves_response_whitespace(
        self, tmp_path: Path, file_newline: str, response: str
    ):
        """Keep response boundaries; only the writer normalizes file line endings."""
        f = tmp_path / "indented.py"
        f.write_bytes(f"    old = 1{file_newline}".encode())
        with (
            patch("gptme.tools.morph._chat_complete", return_value=(response, {})),
            patch(
                "gptme.tools.morph.execute_with_confirmation",
                wraps=execute_with_confirmation,
            ) as confirmation,
            patch(
                "gptme.hooks.get_confirmation",
                return_value=ConfirmationResult.confirm(),
            ) as confirm,
        ):
            msgs = list(execute_morph(None, None, {"path": str(f), "edit": "Update"}))

        assert confirmation.call_args.args[0] == response
        assert confirmation.call_args.kwargs["allow_edit"] is False
        confirm.assert_called_once()
        assert "new = 2" in confirm.call_args.kwargs["preview"]
        expected = response.replace("\r\n", "\n").replace("\n", file_newline)
        assert f.read_bytes() == expected.encode()
        assert any("Edit successfully applied" in msg.content for msg in msgs)

    @pytest.mark.parametrize("response", ["", " \t\r\n  "])
    def test_empty_response_does_not_confirm_or_write(
        self, tmp_path: Path, response: str
    ):
        f = tmp_path / "unchanged.py"
        original = b"    old = 1\r\n"
        f.write_bytes(original)
        with (
            patch("gptme.tools.morph._chat_complete", return_value=(response, {})),
            patch("gptme.hooks.get_confirmation") as confirm,
        ):
            msgs = list(execute_morph("Update", [str(f)], None))

        confirm.assert_not_called()
        assert f.read_bytes() == original
        assert len(msgs) == 1
        assert "Morph returned empty content" in msgs[0].content

    @pytest.mark.parametrize("concurrent_edit", [False, True])
    def test_confirmation_protects_original(
        self, tmp_path: Path, concurrent_edit: bool
    ):
        f = tmp_path / "protected.py"
        original = b"    old = 1\n"
        concurrent = b"    someone_else = 3\n\n"
        f.write_bytes(original)

        def confirm(**kwargs) -> ConfirmationResult:
            if concurrent_edit:
                f.write_bytes(concurrent)
                return ConfirmationResult.confirm()
            return ConfirmationResult.skip()

        with (
            patch(
                "gptme.tools.morph._chat_complete",
                return_value=("    new = 2\n\n", {}),
            ),
            patch("gptme.hooks.get_confirmation", side_effect=confirm),
        ):
            msgs = list(execute_morph("Update", [str(f)], None))

        assert f.read_bytes() == (concurrent if concurrent_edit else original)
        expected_message = (
            "has been modified" if concurrent_edit else "declined by user"
        )
        assert any(expected_message in msg.content for msg in msgs)

    @patch("gptme.tools.morph._chat_complete")
    def test_api_receives_correct_prompt_format(
        self, mock_chat: MagicMock, tmp_path: Path
    ):
        """Verifies the prompt sent to Morph uses <code>...<update> format."""
        f = tmp_path / "prompt_fmt.py"
        f.write_text("file content here")
        mock_chat.return_value = ("result", {})

        # Need to also mock confirmation to avoid interactive prompt
        with patch("gptme.tools.morph.execute_with_confirmation") as mock_confirm:
            mock_confirm.return_value = iter([])
            list(execute_morph("my edit", [str(f)], None))

        # Check the messages sent to API
        call_args = mock_chat.call_args
        messages = call_args[0][0]
        assert len(messages) == 1
        assert "<code>file content here</code>" in messages[0].content
        assert "<update>my edit</update>" in messages[0].content

    @patch("gptme.tools.morph._chat_complete")
    def test_api_uses_morph_model(self, mock_chat: MagicMock, tmp_path: Path):
        """Verifies the correct Morph model is used."""
        f = tmp_path / "model.py"
        f.write_text("content")
        mock_chat.return_value = ("result", {})

        with patch("gptme.tools.morph.execute_with_confirmation") as mock_confirm:
            mock_confirm.return_value = iter([])
            list(execute_morph("edit", [str(f)], None))

        call_args = mock_chat.call_args
        assert call_args[0][1] == "openrouter/morph/morph-v3-fast"

    def test_code_from_kwargs(self, tmp_path: Path):
        """Extracts edit content from kwargs when code is None."""
        f = tmp_path / "kwargs.py"
        f.write_text("content")

        with patch("gptme.tools.morph._chat_complete") as mock_chat:
            mock_chat.return_value = ("result", {})
            with patch("gptme.tools.morph.execute_with_confirmation") as mock_confirm:
                mock_confirm.return_value = iter([])
                list(execute_morph(None, [str(f)], {"edit": "from kwargs"}))

        messages = mock_chat.call_args[0][0]
        assert "<update>from kwargs</update>" in messages[0].content

    @skip_if_root
    def test_permission_denied_returns_error(self, tmp_path: Path):
        """Returns error when file can't be read."""
        f = tmp_path / "noperm.py"
        f.write_text("content")
        f.chmod(0o000)
        try:
            msgs = list(execute_morph("edit", [str(f)], None))
            assert len(msgs) == 1
            assert "Permission denied" in msgs[0].content
        finally:
            f.chmod(0o644)

    def test_absolute_path_allowed(self, tmp_path: Path):
        """Absolute paths are accepted without path traversal check."""
        f = tmp_path / "absolute.py"
        f.write_text("content")

        with patch("gptme.tools.morph._chat_complete") as mock_chat:
            mock_chat.return_value = ("result", {})
            with patch("gptme.tools.morph.execute_with_confirmation") as mock_confirm:
                mock_confirm.return_value = iter([])
                # Should not raise — absolute paths skip traversal check
                list(execute_morph("edit", [str(f)], None))
        assert mock_chat.called


# ── is_openrouter_available ────────────────────────────────────────────


class TestIsOpenrouterAvailable:
    """Tests for provider availability check."""

    @patch("gptme.tools.morph.list_available_providers")
    def test_available_when_openrouter_present(self, mock_providers: MagicMock):
        """Returns True when OpenRouter is in the provider list."""
        mock_providers.return_value = [("anthropic", "key"), ("openrouter", "key")]
        assert is_openrouter_available() is True

    @patch("gptme.tools.morph.list_available_providers")
    def test_unavailable_when_openrouter_absent(self, mock_providers: MagicMock):
        """Returns False when OpenRouter is not in the provider list."""
        mock_providers.return_value = [("anthropic", "key"), ("openai", "key")]
        assert is_openrouter_available() is False

    @patch("gptme.tools.morph.list_available_providers")
    def test_unavailable_with_empty_providers(self, mock_providers: MagicMock):
        """Returns False when no providers are available."""
        mock_providers.return_value = []
        assert is_openrouter_available() is False


# ── examples ───────────────────────────────────────────────────────────


class TestExamples:
    """Tests for example output generation."""

    def test_examples_markdown_format(self):
        """Examples generate valid output for markdown format."""
        from gptme.tools.morph import examples

        result = examples("markdown")
        assert "morph" in result
        assert "existing code" in result
        assert "example.py" in result

    def test_examples_xml_format(self):
        """Examples generate valid output for XML format."""
        from gptme.tools.morph import examples

        result = examples("xml")
        assert "morph" in result
        assert "existing code" in result


# ── tool spec ──────────────────────────────────────────────────────────


class TestToolSpec:
    """Tests for morph tool registration."""

    def test_tool_name(self):
        assert tool.name == "morph"

    def test_tool_has_parameters(self):
        assert tool.parameters is not None
        assert len(tool.parameters) == 2
        names = [p.name for p in tool.parameters]
        assert "path" in names
        assert "edit" in names

    def test_path_parameter_required(self):
        path_param = next(p for p in tool.parameters if p.name == "path")
        assert path_param.required is True

    def test_edit_parameter_required(self):
        edit_param = next(p for p in tool.parameters if p.name == "edit")
        assert edit_param.required is True

    def test_tool_has_execute(self):
        assert tool.execute is not None

    def test_tool_block_types(self):
        assert "morph" in tool.block_types

    def test_tool_has_instructions(self):
        assert tool.instructions is not None
        assert "existing code" in tool.instructions

    def test_tool_has_description(self):
        assert tool.desc is not None
        assert "Morph" in tool.desc


def test_morph_encode_error_leaves_file_intact(tmp_path: Path):
    """An unencodable result must not truncate the target (gptme#5126)."""
    f = tmp_path / "target.py"
    original = "def foo():\n    pass\n"
    f.write_text(original)

    with pytest.raises(ValueError, match="encode"):
        list(execute_morph_impl("def foo():\n    return '\ud800'\n", f, original))

    assert f.read_text() == original


def test_morph_keeps_lone_carriage_return(tmp_path: Path):
    """A lone CR inside a line is content, not a line break."""
    f = tmp_path / "target.py"
    f.write_bytes(b'bar = "a\rb"\ntwo\n')
    original = 'bar = "a\rb"\ntwo\n'

    list(execute_morph_impl('bar = "a\rb"\nTWO\n', f, original))

    assert f.read_bytes() == b'bar = "a\rb"\nTWO\n'


@pytest.mark.parametrize("platform", ["darwin", "win32"])
def test_morph_writes_existing_file_on_acl_platforms(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, platform: str
):
    """On macOS/Windows morph rewrites the existing file in place.

    The shared writer keeps ACLs and the Windows security descriptor by updating
    the inode instead of replacing it, so an edit succeeds rather than refusing
    (#5208).
    """
    f = tmp_path / "target.py"
    original = "def foo():\n    pass\n"
    f.write_text(original)
    monkeypatch.setattr(sys, "platform", platform)
    # Pin both platform signals so each case exercises the intended check: on a
    # Windows runner the darwin case would otherwise hit the `os.name == "nt"`
    # branch first and pass for the wrong reason.
    monkeypatch.setattr(os, "name", "nt" if platform == "win32" else "posix")

    list(execute_morph_impl("def foo():\n    return 1\n", f, original))

    assert f.read_text() == "def foo():\n    return 1\n"
    # Nothing is staged beside the target on the in-place path.
    assert sorted(p.name for p in tmp_path.iterdir()) == ["target.py"]


@pytest.mark.parametrize(
    "response",
    ["first\r\nnew\n", "first\r\r\nnew\r\n", "first\nnew\n"],
    ids=["normalized", "crlf", "omitted-cr"],
)
def test_execute_morph_preserves_trailing_content_cr(
    tmp_path: Path, response: str
) -> None:
    target = tmp_path / "target.txt"
    target.write_bytes(b"first\r\r\nold\r\n")
    with (
        patch("gptme.tools.morph._chat_complete", return_value=(response, {})),
        patch(
            "gptme.hooks.get_confirmation", return_value=ConfirmationResult.confirm()
        ),
    ):
        messages = list(
            execute_morph(None, None, {"path": str(target), "edit": "Update"})
        )

    assert "Edit successfully applied" in messages[0].content
    assert target.read_bytes() == b"first\r\r\nnew\r\n"


@pytest.mark.parametrize("mark", ["", "\ufeff"], ids=["left-out", "sent-back"])
def test_execute_morph_keeps_the_byte_order_mark(tmp_path: Path, mark: str) -> None:
    target = tmp_path / "a.ps1"
    target.write_bytes("\ufefffirst\r\nold\r\n".encode())
    with (
        patch(
            "gptme.tools.morph._chat_complete",
            return_value=(f"{mark}first\nnew\n", {}),
        ),
        patch(
            "gptme.hooks.get_confirmation", return_value=ConfirmationResult.confirm()
        ) as confirm,
    ):
        list(execute_morph(None, None, {"path": str(target), "edit": "Update"}))

    assert target.read_bytes() == "\ufefffirst\r\nnew\r\n".encode()
    # The preview shows the first line as unchanged.
    preview = confirm.call_args.kwargs["preview"]
    assert "+new" in preview
    assert "-\ufefffirst" not in preview


@pytest.mark.parametrize(
    ("source", "response", "expected"),
    [
        ("old\nlast\r\n", "new\nlast", "new\nlast\r"),
        ("first\r\nold\n", "first\r\nnew\r\nextra\n", "first\r\nnew\nextra\n"),
    ],
)
def test_normalize_response_preserves_content_not_separators(
    source: str, response: str, expected: str
) -> None:
    from gptme.tools.morph import _normalize_response

    assert _normalize_response(response, source) == expected


def test_cut_off_morph_response_is_not_applied(tmp_path: Path):
    """A length-capped reply must not replace the file with a truncated tail."""
    f = tmp_path / "cutoff.py"
    original = "original content\n"
    f.write_text(original)

    with (
        patch(
            "gptme.tools.morph._chat_complete",
            return_value=("partial content", {"incomplete": True}),
        ),
        patch("gptme.tools.morph.execute_with_confirmation") as confirm,
    ):
        msgs = list(execute_morph("edit", [str(f)], None))

    confirm.assert_not_called()
    assert f.read_text() == original
    assert len(msgs) == 1
    assert "cut off" in msgs[0].content


@pytest.mark.parametrize(
    ("original", "response", "expected"),
    [
        (b"start\nx\nx\r\nend\n", "START\nx\nEND\n", None),
        (b"a\r\nb\nc\r\nd", "A\nb\nc\nD", b"A\r\nb\nc\r\nD"),
        (b"a\r\n\nc\r\n", "a\nb\nc\n", b"a\r\nb\nc\r\n"),
        (b"a\r\nb\nc\r\n", "a\n\nc\n", b"a\r\n\nc\r\n"),
        (b"a\r\n\nc", "a\nb\nc", b"a\r\nb\nc"),
        (b"a\r\n\nb\r\n\n", "a\nb\n\n\n", None),
        (b'id,name\r\n1,"a\nb"\r\n2,c\n', 'id,name\n1,"ab"\n2,c\n', None),
        (b"id,name\r\n1,a\n2,c\r\n", 'id,name\n1,"a\nb"\n2,c\n', None),
        (b"a\nb\r\r\nc\n", "A\nnew\nb\r\nC\n", None),
        (b"a\r\nb\nc\r\n", "b\nc\nd\n", None),
        (b"a\r\nb\n", "A\nb\nextra", None),
        (b"a\r\nb\nc", "A\nb\n", None),
    ],
)
def test_morph_mixed_endings(
    tmp_path: Path, original: bytes, response: str, expected: bytes | None
):
    path = tmp_path / "data.csv"
    path.write_bytes(original)
    with (
        patch("gptme.tools.morph._chat_complete", return_value=(response, {})),
        patch(
            "gptme.hooks.get_confirmation", return_value=ConfirmationResult.confirm()
        ),
    ):
        messages = list(
            execute_morph(None, None, {"path": str(path), "edit": "Update"})
        )
    if expected is None:
        assert "ambiguous" in messages[-1].content.lower()
        assert path.read_bytes() == original
    else:
        assert "successfully applied" in messages[-1].content
        assert path.read_bytes() == expected
