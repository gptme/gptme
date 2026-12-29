"""Tests for CLI confirmation preview language detection."""

from gptme.hooks.cli_confirm import _get_lang_for_tool, _looks_like_diff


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


def test_ctrl_d_at_shell_command_question_makes_no_model_call(
    monkeypatch, tmp_path
) -> None:
    """gptme/gptme#7675: Ctrl-D at /shell's Execute shell? must not call the model."""
    import sys
    from unittest.mock import patch

    from gptme.chat import _run_chat_loop, _should_prompt_for_input
    from gptme.hooks import cli_confirm
    from gptme.logmanager import LogManager
    from gptme.message import Message
    from gptme.tools import init_tools

    chat = sys.modules["gptme.chat"]
    monkeypatch.chdir(tmp_path)
    init_tools(["shell"])
    cli_confirm.reset_auto_confirm()
    cli_confirm.register()

    asked: list[str] = []

    def ctrl_d(prompt: str) -> str:
        asked.append(prompt)
        raise EOFError

    monkeypatch.setattr(cli_confirm, "prompt_alert", ctrl_d)
    monkeypatch.setattr(cli_confirm, "flush_stdin", lambda: None)
    monkeypatch.setattr(cli_confirm, "print_bell", lambda: None)
    monkeypatch.setattr(cli_confirm, "print_preview", lambda *a, **kw: None)

    manager = LogManager(
        [Message("user", "hello"), Message("assistant", "hi")],
        logdir=tmp_path / "conversation",
        lock=False,
    )
    calls = 0

    def process(mgr, *args, **kwargs):
        nonlocal calls
        calls += 1
        mgr.append(Message("assistant", "unrequested reply"))

    prompts = iter(["/shell touch declined.txt"])

    def fake_prompt_user():
        try:
            return next(prompts)
        except StopIteration as exc:
            raise EOFError from exc

    with (
        patch.object(chat, "_process_message_conversation", side_effect=process),
        patch.object(chat, "prompt_user", side_effect=fake_prompt_user),
        patch.object(chat, "trigger_hook", return_value=[]),
    ):
        _run_chat_loop(manager, [], stream=False)

    assert asked and "Execute shell?" in asked[0]
    assert not (tmp_path / "declined.txt").exists()
    assert not any("Error:" in m.content for m in manager.log)
    assert calls == 0
    assert _should_prompt_for_input(manager.log, manager)


def test_post_edit_generic_skip_yields_declined_content(monkeypatch) -> None:
    """Declining after editing content yields DECLINED_CONTENT with denied status."""
    from collections.abc import Generator
    from pathlib import Path

    from gptme.constants import DECLINED_CONTENT
    from gptme.hooks.confirm import ConfirmationResult
    from gptme.message import Message
    from gptme.util.ask_execute import execute_with_confirmation

    results = iter(
        [
            ConfirmationResult.edit("echo edited"),
            ConfirmationResult.skip("Declined by user"),
        ]
    )
    executed: list[str] = []

    def execute_fn(content: str, _path: Path | None) -> Generator[Message, None, None]:
        executed.append(content)
        yield from ()

    monkeypatch.setattr("gptme.hooks.get_confirmation", lambda **_kw: next(results))

    messages = list(
        execute_with_confirmation(
            "echo original",
            args=[],
            kwargs={},
            execute_fn=execute_fn,
            get_path_fn=lambda _code, _args, _kwargs: None,
        )
    )

    assert executed == []
    assert [m.content for m in messages] == [DECLINED_CONTENT]
    assert [m.metadata for m in messages] == [{"tool_status": "denied"}]
