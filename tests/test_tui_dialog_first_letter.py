"""A message begun while a dialog is open doesn't answer it with its first letter.

"also add tests", typed into the empty input line, used to approve the tool call
and every later one.
"""

import asyncio
import threading
import time
from unittest.mock import Mock

import pytest

pytest.importorskip("textual")

from textual import events
from textual.widgets import Input, Static

from gptme.hooks.elicitation import ElicitationRequest, ElicitationType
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


def _question(kind: ElicitationType, **kwargs) -> ElicitScreen:
    return ElicitScreen(ElicitationRequest(type=kind, prompt="Which?", **kwargs))


OPTIONS = ["one", "two", "three"]
DIALOGS = {
    "tool": lambda: ConfirmScreen(None, "rm notes.txt"),
    "url": lambda: UrlConfirmScreen(["https://example.com"]),
    "pasted url": lambda: UrlConfirmScreen(["https://example.com"], False),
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
@pytest.mark.parametrize("kind", ["tool", "url", "pasted url", "question"])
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
            "pasted url": lambda: bool(result),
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


@pytest.mark.asyncio
@pytest.mark.parametrize("typed", ["", "a"])
@pytest.mark.parametrize("kind", ["tool", "choice"])
async def test_a_paste_begins_or_continues_the_message(app, kind, typed):
    async with app.run_test(size=(110, 30)) as pilot:
        await pilot.pause()
        answered = Mock()
        app.push_screen(DIALOGS[kind](), answered)
        await pilot.pause()
        await pilot.press(*typed)
        app.post_message(events.Paste("dd tests"))
        await pilot.pause()
        await pilot.press("y")
        await pilot.pause()
        assert app.query_one("#input", ChatInput).text == f"{typed}dd testsy"
        answered.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize("key", ["ctrl+u", "ctrl+w", "delete", "left", "tab"])
async def test_an_editing_key_takes_the_letter_back(app, delay, key):
    delay(0.3)
    async with app.run_test(size=(110, 30)) as pilot:
        await pilot.pause()
        answered = Mock()
        app.push_screen(ConfirmScreen(None, "rm notes.txt"), answered)
        await pilot.pause()
        await pilot.press("a", key)
        await asyncio.sleep(0.6)
        answered.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["tool", "question"])
async def test_letters_typed_while_the_screen_is_busy_count(app, delay, kind):
    """The wait can end while the next letters are typed but not handled yet."""
    delay(0.2)
    async with app.run_test(size=(110, 30)) as pilot:
        await pilot.pause()
        answered = Mock()
        app.push_screen(DIALOGS[kind](), answered)
        await pilot.pause()
        letter = "y" if kind == "question" else "a"
        await pilot.press(letter)

        loop = asyncio.get_running_loop()

        def type_on() -> None:  # as the terminal's input thread does
            for char in "bc":
                time.sleep(0.1)
                key = events.Key(char, char)
                asyncio.run_coroutine_threadsafe(app._post_message(key), loop)

        typist = threading.Thread(target=type_on)
        typist.start()
        time.sleep(0.5)  # blocks the event loop
        typist.join()
        await asyncio.sleep(0.3)
        answered.assert_not_called()
        assert app.query_one("#input", ChatInput).text == f"{letter}bc"


@pytest.mark.asyncio
@pytest.mark.parametrize("again", ["enter", "y"])
async def test_a_late_second_press_does_not_answer_the_next_dialog(app, delay, again):
    delay(1.5)
    async with app.run_test(size=(110, 30)) as pilot:
        await pilot.pause()
        second = Mock()
        first = Mock(
            side_effect=lambda _: app.push_screen(
                ConfirmScreen(None, "rm second.txt"), second
            )
        )
        app.push_screen(ConfirmScreen(None, "rm notes.txt"), first)
        await pilot.pause()
        await pilot.press("y")
        for _ in range(500):
            if first.called:
                break
            await asyncio.sleep(0.01)
        first.assert_called_once()
        await pilot.press(again)
        await asyncio.sleep(1.8)
        second.assert_not_called()

        await pilot.press("enter")  # a while later it answers
        await pilot.pause()
        second.assert_called_once()


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["choice", "multi_choice"])
async def test_a_message_begun_as_the_question_opens(app, kind):
    async with app.run_test(size=(110, 30)) as pilot:
        await pilot.pause()
        app.generating = True  # submissions queue
        answered = Mock()
        app.push_screen(DIALOGS[kind](), answered)
        app.post_message(events.Key("o", "o"))
        await pilot.pause()
        await pilot.press("k", "enter")
        await pilot.pause()
        assert app.prompt_queue == ["ok"]
        answered.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["multi_choice", "text"])
async def test_a_late_enter_does_not_answer_the_next_question(app, delay, kind):
    options = OPTIONS if kind == "multi_choice" else None
    default = "prod" if kind == "text" else None
    delay(1.5)
    async with app.run_test(size=(110, 30)) as pilot:
        await pilot.pause()
        second = Mock()
        app.push_screen(
            ConfirmScreen(None, "rm notes.txt"),
            lambda _: app.push_screen(
                _question(kind, options=options, default=default), second
            ),
        )
        await pilot.pause()
        await pilot.press("y", "y", "enter")
        await pilot.pause()
        second.assert_not_called()
        await asyncio.sleep(1.8)
        await pilot.press("enter")
        await pilot.pause()
        second.assert_called_once()


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["tool", "text", "multi_choice"])
async def test_a_late_enter_on_a_busy_screen_answers_nothing(app, delay, kind):
    """What counts is when it was pressed, not when the screen gets to it."""
    delay(1.5)
    async with app.run_test(size=(110, 30)) as pilot:
        await pilot.pause()
        second = Mock()
        dialog = (
            _question("text", default="prod") if kind == "text" else DIALOGS[kind]()
        )
        app.push_screen(
            ConfirmScreen(None, "rm notes.txt"),
            lambda _: app.push_screen(dialog, second),
        )
        await pilot.pause()
        await pilot.press("y", "y")
        await pilot.pause()
        enter = events.Key("enter", None)
        assert enter.time < app.answered_with[1]
        time.sleep(1.7)  # blocks the event loop
        assert time.monotonic() > app.answered_with[1]
        app.post_message(enter)
        await pilot.pause()
        second.assert_not_called()


@pytest.mark.asyncio
async def test_a_key_after_a_late_enter_does_not_make_it_count(app, delay, monkeypatch):
    """The app may handle the next key before the question hears of the Enter."""
    delay(1.5)
    async with app.run_test(size=(110, 30)) as pilot:
        await pilot.pause()
        second = Mock()
        app.push_screen(
            ConfirmScreen(None, "rm notes.txt"),
            lambda _: app.push_screen(_question("text", default="prod"), second),
        )
        await pilot.pause()
        await pilot.press("y", "y")
        await pilot.pause()
        enter = events.Key("enter", None)
        assert enter.time < app.answered_with[1]
        time.sleep(1.7)  # blocks the event loop
        field = app.screen.query_one("#elicit-input", Input)
        post = field.post_message
        submitted = []

        def post_with_next_key(message):
            if isinstance(message, Input.Submitted):
                submitted.append(message)
                app.post_message(events.Key("p", "p"))
            return post(message)

        monkeypatch.setattr(field, "post_message", post_with_next_key)
        app.post_message(enter)
        await pilot.pause()
        await pilot.pause()
        assert submitted
        assert app.pressed_at > app.answered_with[1]  # the "p" was handled
        second.assert_not_called()


@pytest.mark.asyncio
async def test_the_next_dialog_can_be_answered_soon(app, delay):
    """Only the impatient press is ignored, not every one after it."""
    delay(5)
    async with app.run_test(size=(110, 30)) as pilot:
        await pilot.pause()
        second = Mock()
        app.push_screen(
            ConfirmScreen(None, "rm notes.txt"),
            lambda _: app.push_screen(ConfirmScreen(None, "rm second.txt"), second),
        )
        await pilot.pause()
        await pilot.press("y", "y")
        until = app.answered_with[1]
        await pilot.press("y")  # ignored
        await pilot.pause()
        second.assert_not_called()
        assert app.answered_with == ("y", until)  # and the wait is no longer for it
        app.answered_with = ("y", 0.0)  # it is over
        await pilot.press("y", "y")
        await pilot.pause()
        second.assert_called_once()


@pytest.mark.asyncio
async def test_a_key_held_down_does_not_answer_the_next_dialog(app):
    """It repeats for longer than a second press is ignored."""
    async with app.run_test(size=(110, 30)) as pilot:
        await pilot.pause()
        second = Mock()
        app.push_screen(
            ConfirmScreen(None, "rm notes.txt"),
            lambda _: app.push_screen(ConfirmScreen(None, "rm second.txt"), second),
        )
        await pilot.pause()
        await pilot.press("y", "y")
        await pilot.pause()
        until = app.answered_with[1]
        for i in range(20):
            key = events.Key("y", "y")
            key.time = until - 0.1 + i * 0.05  # when it was pressed
            app.post_message(key)
        await pilot.pause()
        second.assert_not_called()
        assert app.screen._held is None  # nor does one wait to answer it


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["tool", "url", "question", "choice", "multi_choice"])
@pytest.mark.parametrize("sentence", ["yes but skip tests", "y a test"])
async def test_a_message_begun_with_the_letter_that_just_answered(
    app, delay, kind, sentence
):
    """The next dialog opens at once; the message for it keeps its first letter."""
    delay(5)
    async with app.run_test(size=(110, 30)) as pilot:
        await pilot.pause()
        second = Mock()
        app.push_screen(
            ConfirmScreen(None, "rm notes.txt"),
            lambda _: app.push_screen(DIALOGS[kind](), second),
        )
        await pilot.pause()
        await pilot.press("y", "y")
        await pilot.pause()
        await pilot.press(*("space" if c == " " else c for c in sentence))
        await pilot.pause()
        assert app.query_one("#input", ChatInput).text == sentence
        second.assert_not_called()


@pytest.mark.asyncio
async def test_an_ignored_press_does_not_begin_a_later_message(app, delay):
    async with app.run_test(size=(110, 30)) as pilot:
        await pilot.pause()
        app.push_screen(
            ConfirmScreen(None, "rm notes.txt"),
            lambda _: app.push_screen(DIALOGS["choice"]()),
        )
        await pilot.pause()
        # The third is ignored, however late a busy computer presses it.
        await pilot.press("y", "y", "y")
        delay(0.2)
        await asyncio.sleep(0.4)
        await pilot.press("o", "k")
        await pilot.pause()
        assert app.query_one("#input", ChatInput).text == "ok"


@pytest.mark.asyncio
async def test_an_empty_paste_leaves_the_question_alone(app):
    async with app.run_test(size=(110, 30)) as pilot:
        await pilot.pause()
        answered = Mock()
        app.push_screen(DIALOGS["choice"](), answered)
        await pilot.pause()
        app.post_message(events.Paste(""))
        await pilot.pause()
        await pilot.press("down", "enter")
        await pilot.pause()
        assert answered.call_args.args[0].value == "two"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("then", "expected"), [("enter", ["https://example.com"]), ("backspace", None)]
)
async def test_y_opens_pasted_links_only_after_the_wait_or_enter(app, then, expected):
    """Enter alone skips them, but after a `y` it confirms the `y`."""
    async with app.run_test(size=(110, 30)) as pilot:
        await pilot.pause()
        answered = Mock()
        app.push_screen(DIALOGS["pasted url"](), answered)
        await pilot.pause()
        await pilot.press("y")
        await pilot.pause()
        answered.assert_not_called()
        assert "[y] in a moment" in _help(app)
        await pilot.press(then)
        await pilot.pause()
        if expected is None:
            answered.assert_not_called()
            assert "[n/enter/esc] skip" in _help(app)
        else:
            answered.assert_called_once_with(expected)


@pytest.mark.asyncio
@pytest.mark.parametrize("default", [True, False])
async def test_lines_that_arrive_with_the_message_do_not_answer(
    app, monkeypatch, default
):
    """A terminal that doesn't mark a paste sends it as typed lines."""
    monkeypatch.setattr("gptme.util.url_confirm.READ_DELAY", 60)
    async with app.run_test(size=(110, 30)) as pilot:
        await pilot.pause()
        app.generating = True  # submissions queue
        answered = Mock()
        app.push_screen(UrlConfirmScreen(["https://example.com"], default), answered)
        await pilot.pause()
        await pilot.press("enter", *"Marta", "enter")
        await pilot.pause()
        answered.assert_not_called()
        assert app.prompt_queue == ["Marta"]


@pytest.mark.asyncio
@pytest.mark.parametrize("line", ["y", "n", "yy"])
async def test_a_line_that_is_an_answer_does_not_answer_at_once(
    app, monkeypatch, delay, line
):
    """Such as a "y" in a pasted email, with or without a line break after it."""
    monkeypatch.setattr("gptme.util.url_confirm.READ_DELAY", 60)
    delay(0.05)
    async with app.run_test(size=(110, 30)) as pilot:
        await pilot.pause()
        app.generating = True  # submissions queue
        answered = Mock()
        app.push_screen(UrlConfirmScreen(["https://example.com"], False), answered)
        await pilot.pause()
        await pilot.press(*line)
        await pilot.pause(0.2)
        answered.assert_not_called()
        assert app.query_one("#input", ChatInput).text == line
        await pilot.press("enter")
        await pilot.pause()
        answered.assert_not_called()
        assert app.prompt_queue == [line]


@pytest.mark.asyncio
async def test_brackets_in_an_address_are_shown(app):
    async with app.run_test(size=(110, 30)) as pilot:
        await pilot.pause()
        app.push_screen(UrlConfirmScreen(["https://example.com/[bold]a[/b]"]))
        await pilot.pause()
        shown = app.screen.query_one("#confirm-preview Static", Static).render()
        assert str(shown) == "https://example.com/[bold]a[/b]"


@pytest.mark.asyncio
@pytest.mark.parametrize("copied_here", [False, True])
async def test_enter_skips_the_link_of_a_text_pasted_as_one_paragraph(
    app, monkeypatch, copied_here
):
    monkeypatch.setattr("gptme.util.url_confirm._pasted_texts", [])
    async with app.run_test(size=(110, 30)) as pilot:
        await pilot.pause()
        composer = app.query_one("#input", ChatInput)
        text = "To cancel: https://example.com/a"
        if copied_here:  # selected and copied in the conversation
            app.copy_to_clipboard(text)
            await pilot.press("ctrl+v")
        else:
            app.post_message(events.Paste(text))
        await pilot.pause()
        assert composer.text == text
        await pilot.press("enter")
        await pilot.pause()
        assert isinstance(app.screen, UrlConfirmScreen)
        assert app.screen.confirmation_default is False
