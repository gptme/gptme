"""Tests for CLI confirmation preview language detection."""

import pytest

from gptme.hooks.cli_confirm import (
    _get_lang_for_tool,
    _looks_like_diff,
    cli_confirm_hook,
    confirmation_question,
    reset_auto_confirm,
)
from gptme.tools import ToolUse


def test_looks_like_diff_for_patch_minimal_body() -> None:
    """Patch.diff_minimal()-style body (no @@ headers) should be detected."""
    content = """ line1
-old
+new
 line3
"""
    assert _looks_like_diff(content) is True


def test_looks_like_diff_plus_minus_only() -> None:
    """Mixed +/- lines without context should still be detected as diff."""
    content = """-old
+new
"""
    assert _looks_like_diff(content) is True


def test_looks_like_diff_rejects_markdown_list() -> None:
    """Plain markdown bullet lists should not be treated as diffs."""
    content = """# Shopping

- Apples
- Bananas
- Oranges
"""
    assert _looks_like_diff(content) is False


def test_looks_like_diff_rejects_plus_list() -> None:
    """Plain + prefixed text should not be treated as diff."""
    content = "+ one\n+ two\n+ three\n"
    assert _looks_like_diff(content) is False


def test_get_lang_for_save_uses_diff_when_preview_is_diff() -> None:
    content = " line1\n-old\n+new\n"
    assert _get_lang_for_tool("save", content) == "diff"


def test_get_lang_for_save_plain_text_fallback() -> None:
    content = "# Notes\n\n- Apples\n- Bananas\n"
    assert _get_lang_for_tool("save", content) == "text"


def test_looks_like_diff_plus_only_append() -> None:
    """Plus-only diffs (append to empty file) should be detected."""
    content = "+line1\n+line2\n+line3\n"
    assert _looks_like_diff(content) is True


def test_looks_like_diff_plus_only_code_append() -> None:
    """Plus-only code diffs from Patch.diff_minimal() should be detected."""
    content = '+def hello():\n+    print("world")'
    assert _looks_like_diff(content) is True


def test_get_lang_for_append_uses_diff_when_preview_is_diff() -> None:
    """Append tool should detect diff content the same as save."""
    content = " existing\n+new line\n"
    assert _get_lang_for_tool("append", content) == "diff"


def test_get_lang_for_append_plain_text_fallback() -> None:
    """Append tool should fall back to text for non-diff content."""
    content = "Just some plain text to append.\n"
    assert _get_lang_for_tool("append", content) == "text"


def test_get_lang_for_append_plus_only_diff() -> None:
    """Append to empty file produces plus-only diff — should detect as diff."""
    content = "+line1\n+line2\n+line3"
    assert _get_lang_for_tool("append", content) == "diff"


def test_ctrl_d_at_the_question_declines(monkeypatch) -> None:
    """gptme/gptme#7675: Ctrl-D was logged as a tool error without a reason."""
    from gptme.hooks import cli_confirm
    from gptme.hooks.confirm import ConfirmAction
    from gptme.tools import ToolUse

    def ctrl_d(_prompt: str) -> str:
        raise EOFError

    monkeypatch.setattr(cli_confirm, "prompt_alert", ctrl_d)
    monkeypatch.setattr(cli_confirm, "flush_stdin", lambda: None)
    cli_confirm.reset_auto_confirm()

    result = cli_confirm.cli_confirm_hook(ToolUse("shell", [], "echo hi"))

    assert result.action == ConfirmAction.SKIP
    assert result.message == "Declined by user"


@pytest.mark.parametrize(
    ("tool_use", "question"),
    [
        (ToolUse("save", ["notes/a b.txt"], "x"), "Execute save on notes/a b.txt?"),
        (
            ToolUse("save", None, None, kwargs={"path": "/tmp/a.py", "content": "x"}),
            "Execute save on /tmp/a.py?",
        ),
        (
            ToolUse("patch", ["a.py"], "x", kwargs={"path": "a.py", "patch": "x"}),
            "Execute patch on a.py?",
        ),
        (
            ToolUse(
                "convert",
                None,
                None,
                kwargs={"input_path": "a.docx", "output_path": "a.md"},
            ),
            "Execute convert on a.docx, a.md?",
        ),
        (ToolUse("shell", [], "cat a.py"), "Execute shell?"),
        (
            ToolUse("save", ["a.py"], "x", confirmation_question="Really?"),
            "Really?",
        ),
        (
            ToolUse("save", ["a\n\x1b[2Jb\u202e"], "x"),
            "Execute save on a\\n\\x1b[2Jb\\u202e?",
        ),
    ],
)
def test_question_names_the_file(tool_use: ToolUse, question: str) -> None:
    assert confirmation_question(tool_use) == question


def test_question_shortens_a_very_long_path() -> None:
    path = "start/" + "x" * 5000 + "/end.py"
    question = confirmation_question(ToolUse("save", [path], "x"))
    assert len(question) < 250
    assert "start/" in question
    assert question.endswith("/end.py?")


def test_terminal_asks_with_the_file_name(monkeypatch) -> None:
    prompts: list[str] = []

    def answer(prompt: str) -> str:
        prompts.append(prompt)
        return "n"

    monkeypatch.setattr("gptme.hooks.cli_confirm.prompt_alert", answer)
    monkeypatch.setattr("gptme.hooks.cli_confirm.flush_stdin", lambda: None)
    reset_auto_confirm()
    cli_confirm_hook(ToolUse("save", ["album.py"], "print()\n" * 80))
    assert prompts == ["Execute save on album.py? [Y/n/c/e/a/?]"]
