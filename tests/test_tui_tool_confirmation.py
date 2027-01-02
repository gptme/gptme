"""Tool confirmation policy must survive the real Textual key bindings."""

import asyncio
from pathlib import Path

import pytest

pytest.importorskip("textual")

from textual.app import App
from textual.widgets import Static

from gptme.hooks import ConfirmationResult
from gptme.hooks.confirm import get_confirmation
from gptme.logmanager import LogManager
from gptme.tools import ToolUse, init_tools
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


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("tool", "command", "asks"),
    [
        ("shell", "ls -la", False),
        ("shell", "cat README.md", False),
        ("watch", "run cat README.md", False),
        ("shell", "touch notes.txt", True),
        ("shell", "ls && touch notes.txt", True),
        # The allowlist refuses what would print a secret, so its warning stays.
        ("shell", "cat .env", True),
        ("shell", "grep -rn API_KEY .", True),
        ("shell", "cat config/*", True),
        ("save", "hello", True),
    ],
)
async def test_only_calls_the_allowlist_leaves_open_are_asked(
    tool: str, command: str, asks: bool, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """The dialog used to outrank the allowlist, so every ``ls`` was asked."""
    monkeypatch.setenv("GPTME_GUARDRAILS", "shadow")
    monkeypatch.setenv("HOOK_ALLOWLIST", "")
    monkeypatch.chdir(tmp_path)
    Path(".env").write_text("API_KEY=sk-abcdef1234567890\n", encoding="utf-8")
    Path("config").mkdir()
    Path("config/server.pem").write_text("key\n", encoding="utf-8")
    init_tools(["shell", "watch", "save"])
    use = ToolUse(tool, ["notes.txt"] if tool == "save" else [], command)
    app = GptmeApp(
        LogManager([], logdir=tmp_path / "chat", lock=False), workspace=tmp_path
    )
    async with app.run_test() as pilot:
        answer = asyncio.create_task(
            asyncio.to_thread(get_confirmation, use, workspace=tmp_path)
        )
        asked = False
        async with asyncio.timeout(10):
            while not answer.done():
                if isinstance(app.screen, ConfirmScreen) and not asked:
                    asked = True
                    await pilot.press("n")
                await pilot.pause(0.01)
        assert asked is asks
        assert ((await answer).action.value == "confirm") is not asks


@pytest.mark.asyncio
async def test_confirmation_title_names_the_file():
    app = ConfirmationApp()
    async with app.run_test() as pilot:
        screen = ConfirmScreen(ToolUse("save", ["album.py"], "print()"), None)
        app.push_screen(screen)
        await pilot.pause()
        title = str(screen.query_one("#confirm-title", Static).render())
        assert title == "Execute save on album.py?"
