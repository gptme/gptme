"""Tool confirmation policy must survive the real Textual key bindings."""

import asyncio
from pathlib import Path

import pytest

pytest.importorskip("textual")

from textual.app import App
from textual.widgets import Static

from gptme.hooks import ConfirmationResult
from gptme.logmanager import LogManager
from gptme.tools import ToolUse
from gptme.tui.app import ConfirmScreen, GptmeApp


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


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("mode", "tool", "expected"),
    [
        ("shadow", ToolUse("shell", [], "cat ~/.ssh/id_rsa"), "Secret path access"),
        ("shadow", ToolUse("shell", [], "env | head -1"), "Credential output"),
        ("shadow", ToolUse("save", [".env"], "A=1"), "'.env'"),
        ("shadow", ToolUse("shell", [], "touch notes.txt"), None),
        ("off", ToolUse("shell", [], "cat ~/.ssh/id_rsa"), None),
    ],
)
async def test_risky_call_is_marked_before_it_is_approved(
    mode: str,
    tool: ToolUse,
    expected: str | None,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setenv("GPTME_GUARDRAILS", mode)
    monkeypatch.setenv("HOOK_ALLOWLIST", "")
    app = GptmeApp(
        LogManager([], logdir=tmp_path / "chat", lock=False), workspace=tmp_path
    )
    async with app.run_test() as pilot:
        answer = asyncio.create_task(asyncio.to_thread(app._tui_confirm_hook, tool))
        async with asyncio.timeout(10):
            # The dialog is the current screen before its contents are mounted.
            while not (
                isinstance(app.screen, ConfirmScreen)
                and app.screen.query("#confirm-preview > Static")
            ):
                await pilot.pause(0.01)
        shown = [
            str(w.render())
            for w in app.screen.query("#confirm-warning").results(Static)
        ]
        await pilot.press("escape")
        assert not (await answer).action.value == "confirm"
    if expected is None:
        assert shown == []
    else:
        [warning] = shown
        assert warning.startswith("Warning: ")
        assert expected in warning
        # it has not been blocked, and the rule's name helps nobody here
        assert "blocked" not in warning.lower()
        assert "[rule:" not in warning
