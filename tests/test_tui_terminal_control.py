"""Messages in the text interface cannot send control sequences to the terminal."""

import io
import re
from pathlib import Path

import pytest

pytest.importorskip("textual")

from rich.console import Console

from gptme.logmanager import LogManager
from gptme.message import Message
from gptme.tools.base import ToolUse
from gptme.tui.app import ConfirmScreen, GptmeApp, renderables_for_message
from gptme.util.rich_text import WithoutControls

CONTENT = "AAA\x1b]52;c;Zm9v\x07BBB\x1b[2JCCC\x9d52;c;Zm9v\x9cDDD"
RAW_CONTROL = re.compile(r"[\x00-\x08\x0b-\x1f\x7f-\x9f]")
ROLES = ["system", "user", "assistant"]


def _drawn(app: GptmeApp) -> str:
    """The text on the screen as it is sent to the terminal, without styles."""
    return "\n".join(
        "".join(segment.text for segment in strip if not segment.control)
        for strip in app.screen._compositor.render_strips()
    )


@pytest.mark.asyncio
async def test_full_screen_draws_no_controls(tmp_path: Path) -> None:
    messages = [Message(role, f"{role} {CONTENT}") for role in ROLES]  # type: ignore[arg-type]
    manager = LogManager(messages, logdir=tmp_path / "conversation", lock=False)
    app = GptmeApp(manager, workspace=tmp_path)

    async with app.run_test(size=(100, 40)) as pilot:
        await app.wait_rendered()
        await pilot.pause()
        drawn = _drawn(app)
        await app.push_screen(ConfirmScreen(ToolUse("shell", [], CONTENT), CONTENT))
        await pilot.pause()
        approval = _drawn(app)

    for role in ROLES:
        assert f"{role} AAA" in drawn
    assert not RAW_CONTROL.search(drawn)
    # Hiding controls would hide a part of what is approved.
    assert r"AAA\x1b]52;c;Zm9v\x07BBB\x1b[2JCCC\x9d52" in approval
    assert not RAW_CONTROL.search(approval)


@pytest.mark.parametrize("role", ROLES)
def test_scrollback_has_no_controls(role) -> None:
    out = io.StringIO()
    console = Console(file=out, width=100)
    for renderable in renderables_for_message(Message(role, CONTENT)):
        console.print(WithoutControls(renderable))
    assert "AAA" in out.getvalue()
    assert not RAW_CONTROL.search(out.getvalue())
