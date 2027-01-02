from pathlib import Path

import pytest

pytest.importorskip("textual")
from textual.widgets import Static

from gptme.llm.dsml import normalize_dsml_tool_calls
from gptme.logmanager import LogManager
from gptme.tui.app import GptmeApp, _display_reply

DRAFT = '<｜DSML｜ calls><｜DSML｜ invoke name="shell"><｜DSML｜ parameter name="command">echo draft</｜DSML｜ parameter></｜DSML｜ invoke></｜DSML｜ calls>'


def test_draft_display() -> None:
    for i in range(len(DRAFT) + 1):
        view = _display_reply("<think>plan " + DRAFT[:i], streaming=True)
        assert "｜" not in view and "echo" not in view
    raw = "<think>plan " + DRAFT + "</think>answer"
    assert _display_reply(raw) == "<think>plan [tool draft]</think>answer"
    assert "@shell" not in normalize_dsml_tool_calls(raw, "tool")
    assert _display_reply("answer " + DRAFT) == "answer [tool draft]"
    assert _display_reply("<｜DSML｜ calls>\n\nanswer").endswith("answer")
    fenced = DRAFT.replace("echo draft", "\n```python\npass\n```\n")
    assert _display_reply(fenced) == "[tool draft]"
    for literal in (
        "```\n" + DRAFT + "\n```",
        '@save(id): {"content":"<｜DSML｜ calls>"}',
        '@save(id): {"content":"<｜DS',
    ):
        assert _display_reply(literal) == literal


@pytest.mark.asyncio
async def test_stable_stream_labels(tmp_path: Path) -> None:
    manager = LogManager([], logdir=tmp_path / "test-conversation", lock=False)
    app = GptmeApp(manager, workspace=tmp_path)
    async with app.run_test() as pilot:
        app._begin_stream()
        await app.wait_rendered()
        await pilot.pause()
        stream = app._stream_widget
        assert stream is not None
        stream.append_token("<think>plan")
        await pilot.pause()
        row = stream.query_one(".thinking-stub", Static)
        original = row.content
        stream.append_token(" more")
        assert row.content is original
        stream.append_token("\nnext")
        assert row.content is not original
        stream.show_thinking = True
        stream.append_token(DRAFT)
        assert "DSML" not in str(stream._body.content)
        assert stream._buffer.endswith(DRAFT)
        stream.append_token('</think>\n@save(id): {"content":"text')
        await pilot.pause()
        tool = stream.query_one(".tool-stub", Static)
        original = tool.content
        stream.append_token(" more")
        assert tool.content is original
        assert "DSML" not in str(row.content)


def test_draft_does_not_consume_answer_or_native_arguments() -> None:
    native = '\n@save(id): {"content":"</｜DSML｜ calls>"}'
    for prefix in ("<｜DSML｜ calls>", "<｜DSML｜ unknown", "<｜DSML｜"):
        assert _display_reply(prefix + native).endswith(native)
        answer = "</think>answer" + native
        assert _display_reply("<think>" + prefix + answer).endswith(answer)


def test_interrupted_stream_and_inline_tool() -> None:
    from rich.panel import Panel
    from rich.syntax import Syntax

    from gptme.message import Message
    from gptme.tools import init_tools
    from gptme.tui.app import _preview_segments, renderables_for_message

    assert _display_reply("literal <｜DS") == "literal <｜DS"

    for tag in ("calls", "invoke", "parameter"):
        assert _display_reply(f"<｜DSML｜ {tag}>\n\nanswer", streaming=True).endswith(
            "answer"
        )
    init_tools(["shell"])
    msg = Message(
        "assistant", DRAFT.replace("echo draft", "\n```shell\necho visible\n```\n")
    )
    assert any(
        isinstance(item, Panel)
        and isinstance(item.renderable, Syntax)
        and "echo visible" in item.renderable.code
        for item in renderables_for_message(msg)
    )
    assert any(
        kind == "tool_call" and "echo visible" in text
        for kind, text in _preview_segments(msg.content)
    )


def test_multiline_draft_is_one_stable_label() -> None:
    draft = DRAFT.replace("echo draft", "first\n\nsecond").replace("><", ">\n<")
    for i in range(len("<｜DSML｜ calls>"), len(draft) + 1):
        view = _display_reply(draft[:i], streaming=True)
        assert view.count("[tool draft]") == 1
        assert "name=" not in view
        assert "first" not in view and "second" not in view
    assert "answer" in _display_reply("<｜DSML｜ calls>\n\nanswer\n" + draft)


def test_draft_after_reasoning_literal_or_stray_close() -> None:
    for prefix in ("<think>\n```python\nx\n</think>\n", "</｜DSML｜ calls>\n"):
        view = _display_reply(prefix + DRAFT, streaming=True)
        assert view.endswith("[tool draft]") and "DSML" not in view


def test_truncated_parameter_stays_folded_when_thinking_closes() -> None:
    from gptme.tui.app import _preview_segments

    draft = 'plan <｜DSML｜ parameter name="command">first\n\nsecond'
    for suffix in ("", "</think>"):
        assert _preview_segments("<think>" + draft + suffix) == [
            ("thinking", "plan [tool draft]")
        ]
    assert _display_reply(draft, reasoning=True) == "plan [tool draft]"
    assert _display_reply(draft).endswith("first\n\nsecond")
