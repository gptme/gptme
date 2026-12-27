"""Non-editable destination metadata in the native Textual approval surface."""

import pytest

pytest.importorskip("textual")

from textual.widgets import Static

from gptme.logmanager import LogManager
from gptme.tools.base import ToolUse
from gptme.tui.app import ConfirmScreen, GptmeApp


@pytest.mark.asyncio
async def test_tui_confirmation_header_is_literal_and_separate(tmp_path) -> None:
    header = "Scope: user\nDestination: /memory/[red]literal[/bold].md"
    content = "Preference body"
    screen = ConfirmScreen(
        ToolUse("memory", [], content, confirmation_header=header), content
    )
    manager = LogManager([], logdir=tmp_path / "conv", lock=False)
    app = GptmeApp(manager, workspace=tmp_path)
    async with app.run_test() as pilot:
        await app.push_screen(screen)
        displayed = screen.query_one("#confirm-header", Static)
        assert str(displayed.render()) == header
        assert screen.preview_content == content
        preview = screen.query_one("#confirm-preview")
        for _ in range(500):  # until both have their place
            if displayed.region.height and preview.region.height:
                break
            await pilot.pause(0.02)
        assert displayed.region.height == 2
        assert preview.region.height > 0
        assert displayed.region.bottom <= preview.region.y
