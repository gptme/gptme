"""A message begun while a dialog is open doesn't answer it with its first letter.

"also add tests", typed into the empty input line, used to approve the tool call
and every later one.
"""

import asyncio
from unittest.mock import Mock

import pytest

pytest.importorskip("textual")

from textual.widgets import Static

from gptme.hooks.elicitation import ElicitationRequest
from gptme.logmanager import LogManager
from gptme.tools.base import ToolUse
from gptme.tui.app import (
    ChatInput,
    ConfirmScreen,
    DialogScreen,
    ElicitScreen,
    GptmeApp,
    UrlConfirmScreen,
)


@pytest.fixture
def app(tmp_path) -> GptmeApp:
    return GptmeApp(
        LogManager([], logdir=tmp_path / "chat", lock=False), workspace=tmp_path
    )


@pytest.fixture(autouse=True)
def delay(letters_answer_at_once, monkeypatch):
    """Longer than any test takes: a letter answers only if a test shortens it."""

    def set_delay(seconds: float) -> None:
        monkeypatch.setattr(DialogScreen, "ANSWER_DELAY", seconds)

    set_delay(60)
    return set_delay


def _question(kind: str, **kwargs) -> ElicitScreen:
    return ElicitScreen(ElicitationRequest(type=kind, prompt="Which?", **kwargs))


OPTIONS = ["one", "two", "three"]
DIALOGS = {
    "tool": lambda: ConfirmScreen(None, "rm notes.txt"),
    "url": lambda: UrlConfirmScreen(["https://example.com"]),
    "question": lambda: _question("confirmation"),
    "choice": lambda: _question("choice", options=OPTIONS),
    "multi_choice": lambda: _question("multi_choice", options=OPTIONS),
}


def _help(app: GptmeApp) -> str:
    return str(app.screen.query_one("#confirm-help", Static).render())


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", DIALOGS)
@pytest.mark.parametrize(
    "sentence", ["please add 2 any", "also any", "no, only 2", "yes but", "a test"]
)
async def test_a_sentence_answers_nothing_and_arrives_whole(app, kind, sentence):
    async with app.run_test(size=(110, 30)) as pilot:
        await pilot.pause()
        app.generating = True  # submissions queue
        composer = app.query_one("#input", ChatInput)
        answered = Mock()
        dialog = DIALOGS[kind]()
        app.push_screen(dialog, answered)
        await pilot.pause()

        await pilot.press(*("space" if c == " " else c for c in sentence))
        await pilot.pause()
        assert composer.text == sentence
        assert "[esc] answer" in _help(app)
        await pilot.press("enter")
        await pilot.pause()
        assert app.prompt_queue == [sentence]
        assert app.screen is dialog
        answered.assert_not_called()
        assert app.auto_confirm is False


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["tool", "url", "question"])
@pytest.mark.parametrize("key", ["y", "n"])
async def test_a_letter_alone_answers_after_a_moment(app, delay, kind, key):
    delay(0.2)
    async with app.run_test(size=(110, 30)) as pilot:
        await pilot.pause()
        answered = Mock()
        app.push_screen(DIALOGS[kind](), answered)
        await pilot.pause()
        await pilot.press(key)
        for _ in range(100):
            if answered.called:
                break
            await asyncio.sleep(0.05)
        answered.assert_called_once()
        result = answered.call_args.args[0]
        said_yes = {
            "tool": lambda: result.action.value == "confirm",
            "url": lambda: bool(result),
            "question": lambda: result.value == "yes",
        }[kind]()
        assert said_yes is (key == "y")
        assert app.query_one("#input", ChatInput).text == ""


@pytest.mark.asyncio
@pytest.mark.parametrize("second", ["enter", "same letter"])
@pytest.mark.parametrize("key", ["y", "n", "a"])
async def test_enter_or_the_same_letter_answers_at_once(app, key, second):
    async with app.run_test(size=(110, 30)) as pilot:
        await pilot.pause()
        answered = Mock()
        app.push_screen(ConfirmScreen(None, "rm notes.txt"), answered)
        await pilot.pause()
        await pilot.press(key)
        await pilot.pause()
        answered.assert_not_called()
        assert f"[{key}] in a moment" in _help(app)
        await pilot.press("enter" if second == "enter" else key)
        await pilot.pause()
        answered.assert_called_once()
        action = answered.call_args.args[0].action.value
        assert action == ("skip" if key == "n" else "confirm")
        assert app.auto_confirm is (key == "a")
        assert app.query_one("#input", ChatInput).text == ""


@pytest.mark.asyncio
async def test_a_letter_can_be_taken_back(app, delay):
    delay(0.5)
    async with app.run_test(size=(110, 30)) as pilot:
        await pilot.pause()
        answered = Mock()
        app.push_screen(ConfirmScreen(None, "rm notes.txt"), answered)
        await pilot.pause()
        await pilot.press("a", "backspace")
        await asyncio.sleep(0.8)
        answered.assert_not_called()
        assert "[y/enter]" in _help(app)

        await pilot.press("a", "escape")  # Esc skips, as always
        await asyncio.sleep(0.8)
        answered.assert_called_once()
        assert answered.call_args.args[0].action.value == "skip"
        assert app.auto_confirm is False


@pytest.mark.asyncio
async def test_a_is_no_answer_where_auto_confirm_is_not_offered(app):
    tool = ToolUse("shell", [], "rm notes.txt")
    async with app.run_test(size=(110, 30)) as pilot:
        await pilot.pause()
        dialog = ConfirmScreen(tool, "rm notes.txt")
        dialog.confirmation_default = False
        app.push_screen(dialog)
        await pilot.pause()
        await pilot.press("a")
        await pilot.pause()
        assert app.query_one("#input", ChatInput).text == "a"
        assert app.screen is dialog


@pytest.mark.asyncio
async def test_after_esc_a_letter_answers_at_once(app):
    async with app.run_test(size=(110, 30)) as pilot:
        await pilot.pause()
        answered = Mock()
        app.push_screen(ConfirmScreen(None, "rm notes.txt"), answered)
        await pilot.pause()
        await pilot.press("o", "k", "escape", "y")
        await pilot.pause()
        answered.assert_called_once()
        assert answered.call_args.args[0].action.value == "confirm"
        assert app.query_one("#input", ChatInput).text == "ok"


@pytest.mark.asyncio
async def test_no_message_is_begun_in_a_form_with_a_secret(app):
    """A login typed in one go must not end up readable in the input line."""
    async with app.run_test(size=(110, 30)) as pilot:
        await pilot.pause()
        request = ElicitationRequest(type="choice", prompt="Where?", options=OPTIONS)
        dialog = ElicitScreen(request, secret_form=True)
        app.push_screen(dialog)
        await pilot.pause()
        await pilot.press("h", "u", "n", "t")
        await pilot.pause()
        assert app.query_one("#input", ChatInput).text == ""
        assert app.screen is dialog
