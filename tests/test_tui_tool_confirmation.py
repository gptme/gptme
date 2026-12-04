"""Tool confirmation policy must survive the real Textual key bindings."""

import pytest

pytest.importorskip("textual")

from textual.app import App
from textual.widgets import Static

from gptme.hooks import ConfirmationResult
from gptme.tools import ToolUse
from gptme.tui.app import ConfirmScreen


class ConfirmationApp(App[None]):
    auto_confirm = False


@pytest.mark.asyncio
@pytest.mark.parametrize("default", [False, True])
@pytest.mark.parametrize("key", ["enter", "a", "y", "n", "escape"])
async def test_confirmation_keys_honor_tool_policy(default: bool, key: str):
    question = "Trust this repository definition for future loads and start it now?"
    tool = ToolUse(
        "mcp",
        [],
        "load inert",
        confirmation_question=question,
        confirmation_default=default,
    )
    results: list[ConfirmationResult | None] = []
    app = ConfirmationApp()
    async with app.run_test() as pilot:
        screen = ConfirmScreen(tool, "Inert repository definition")
        app.push_screen(screen, results.append)
        await pilot.pause()
        assert question in str(screen.query_one("#confirm-title", Static).render())
        await pilot.press(key)
        await pilot.pause()
        if key == "a" and not default:
            assert not results
            assert not app.auto_confirm
            await pilot.press("n")
        else:
            confirmed = key == "y" or (default and key in ("enter", "a"))
            assert results == [
                ConfirmationResult.confirm(human=True)
                if confirmed
                else ConfirmationResult.skip("Declined by user")
            ]
            assert app.auto_confirm is (default and key == "a")
