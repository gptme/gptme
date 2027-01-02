"""A dialog that opens while the user writes a message leaves the keys to it.

"please also add tests" used to approve a tool call, and everything after it,
when the dialog opened just before the "a" of "also".
"""

import asyncio
import threading
from unittest.mock import Mock

import pytest

pytest.importorskip("textual")

from textual import events
from textual.widgets import Static

from gptme.hooks.elicitation import (
    ElicitationRequest,
    ElicitationResponse,
    FormField,
)
from gptme.logmanager import LogManager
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


DIALOGS = {
    "tool": lambda: ConfirmScreen(None, "rm notes.txt"),
    "url": lambda: UrlConfirmScreen(["https://example.com"]),
    "question": lambda: ElicitScreen(
        ElicitationRequest(type="confirmation", prompt="Load this server?")
    ),
}


def _help(app: GptmeApp) -> str:
    return str(app.screen.query_one("#confirm-help", Static).render())


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", DIALOGS)
@pytest.mark.parametrize("answer", ["y", "escape"])
async def test_sentence_goes_on_and_answers_nothing(app, kind, answer):
    async with app.run_test(size=(110, 30)) as pilot:
        await pilot.pause()
        composer = app.query_one("#input", ChatInput)
        await pilot.press(*"please ")
        answered = Mock()
        dialog = DIALOGS[kind]()
        app.push_screen(dialog, answered)
        await pilot.pause()
        assert "[esc] answer" in _help(app)
        assert "[y" not in _help(app)

        await pilot.press("a", "n", "y", "x", "backspace", "space", "1", "ctrl+j", "a")
        await pilot.pause()
        assert composer.text == "please any 1\na"
        assert app.screen is dialog
        answered.assert_not_called()
        assert app.auto_confirm is False

        await pilot.press("escape")  # to the dialog; answers nothing itself
        await pilot.pause()
        assert app.screen is dialog
        answered.assert_not_called()
        assert "[y" in _help(app)

        await pilot.press(answer)
        await pilot.pause()
        answered.assert_called_once()
        result = answered.call_args.args[0]
        yes = answer == "y"
        if kind == "tool":
            assert (result.action.value == "confirm") is yes
        elif kind == "url":
            assert bool(result) is yes
        else:
            assert (result.value == "yes") is yes
        # the message is still there, and the keyboard is back with it
        await pilot.press("b")
        assert composer.text == "please any 1\nab"


QUESTIONS = {
    # type: (keys that answer it once it has the keyboard, the answer)
    "choice": (["2"], "two"),
    "multi_choice": (["space", "enter"], ["one"]),
    "text": (["h", "i", "enter"], "hi"),
    "secret": (["h", "i", "enter"], "hi"),
}


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", QUESTIONS)
async def test_question_gets_the_keyboard_only_when_asked(app, kind):
    """ "please add 2 files" used to pick option 2, or to end up in the field."""
    options = ["one", "two", "three"] if "choice" in kind else None
    keys, expected = QUESTIONS[kind]
    async with app.run_test(size=(110, 30)) as pilot:
        await pilot.pause()
        app.generating = True  # submissions queue
        composer = app.query_one("#input", ChatInput)
        await pilot.press(*"add ")
        answered = Mock()
        dialog = ElicitScreen(
            ElicitationRequest(type=kind, prompt="Which?", options=options)
        )
        app.push_screen(dialog, answered)
        await pilot.pause()
        assert "[esc] answer" in _help(app)

        await pilot.press("2", "space", "x", "enter", "b")
        await pilot.pause()
        if kind == "secret":  # a paste would answer it, see below
            await pilot.press("c")
        else:
            app.post_message(events.Paste("c"))
        await pilot.pause()
        # while a secret is asked for, Enter doesn't send, see below
        queued, left = ([], "add 2 xbc") if kind == "secret" else (["add 2 x"], "bc")
        assert app.prompt_queue == queued
        assert composer.text == left
        assert app.screen is dialog
        answered.assert_not_called()

        await pilot.press("escape")
        await pilot.pause()
        assert app.screen is dialog
        assert "you are writing" not in _help(app)
        await pilot.press(*keys)
        await pilot.pause()
        answered.assert_called_once()
        result = answered.call_args.args[0]
        assert (result.values if kind == "multi_choice" else result.value) == expected
        assert composer.text == left
        app.generating = False


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", [*DIALOGS, *QUESTIONS])
async def test_editing_keys_stay_with_the_message(app, kind):
    """Redo approved the command, and Tab moved the keyboard to the answer."""
    options = ["one", "two", "three"] if "choice" in kind else None
    async with app.run_test(size=(110, 30)) as pilot:
        await pilot.pause()
        composer = app.query_one("#input", ChatInput)
        await pilot.press(*"/mode")
        answered = Mock()
        dialog = (
            DIALOGS[kind]()
            if kind in DIALOGS
            else ElicitScreen(
                ElicitationRequest(type=kind, prompt="Which?", options=options)
            )
        )
        app.push_screen(dialog, answered)
        await pilot.pause()

        await pilot.press("ctrl+z")
        assert composer.text != "/mode"
        await pilot.press("ctrl+y")
        assert composer.text == "/mode"
        await pilot.press("shift+tab", "tab")
        await pilot.pause()
        completed = composer.text
        assert completed.startswith("/model")
        await pilot.press("x", "ctrl+y")
        await pilot.pause()
        assert composer.text == completed + "x"
        assert app.screen is dialog
        assert "[esc] answer" in _help(app)
        answered.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", [*DIALOGS, *QUESTIONS])
async def test_a_typo_is_mended_where_it_is(app, kind):
    """Left scrolled the preview, so the correction landed at the end."""
    options = ["one", "two", "three"] if "choice" in kind else None
    async with app.run_test(size=(110, 30)) as pilot:
        await pilot.pause()
        composer = app.query_one("#input", ChatInput)
        composer._history = []
        await pilot.press(*"ad tests")
        answered = Mock()
        dialog = (
            DIALOGS[kind]()
            if kind in DIALOGS
            else ElicitScreen(
                ElicitationRequest(type=kind, prompt="Which?", options=options)
            )
        )
        app.push_screen(dialog, answered)
        await pilot.pause()

        await pilot.press("ctrl+left", "left", "d")
        assert composer.text == "add tests"
        await pilot.press("home", "delete", "A", "end", "!")
        assert composer.text == "Add tests!"
        await pilot.press(
            "ctrl+j", "x", "up", "home", "ctrl+d", "a", "down", "end", "y"
        )
        assert composer.text == "add tests!\nxy"
        await pilot.press("shift+home", "z", "ctrl+a", "ctrl+k")
        await pilot.pause()
        assert composer.text == "add tests!\n"
        assert app.screen is dialog
        assert "[esc] answer" in _help(app)
        answered.assert_not_called()

        # Ctrl+D quits on an empty input, but not from under a question
        await pilot.press("ctrl+u", "backspace", "ctrl+u", "ctrl+d", "n")
        await pilot.pause()
        assert composer.text == "n"
        assert app.screen is dialog
        answered.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", QUESTIONS)
async def test_question_has_the_keyboard_when_no_message_is_written(app, kind):
    options = ["one", "two", "three"] if "choice" in kind else None
    keys, expected = QUESTIONS[kind]
    async with app.run_test(size=(110, 30)) as pilot:
        await pilot.pause()
        answered = Mock()
        app.push_screen(
            ElicitScreen(
                ElicitationRequest(type=kind, prompt="Which?", options=options)
            ),
            answered,
        )
        await pilot.pause()
        await pilot.press(*keys)
        await pilot.pause()
        result = answered.call_args.args[0]
        assert (result.values if kind == "multi_choice" else result.value) == expected


@pytest.mark.asyncio
async def test_enter_queues_the_message_and_letters_still_answer_nothing(app):
    async with app.run_test(size=(110, 30)) as pilot:
        await pilot.pause()
        app.generating = True  # submissions queue
        await pilot.press(*"add a tes")
        answered = Mock()
        app.push_screen(ConfirmScreen(None, "rm notes.txt"), answered)
        await pilot.pause()
        await pilot.press("t", "enter")
        await pilot.pause()
        assert app.prompt_queue == ["add a test"]
        await pilot.press(*"and")  # the next message, typed without a pause
        await pilot.pause()
        assert app.query_one("#input", ChatInput).text == "and"
        answered.assert_not_called()
        app.generating = False


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", DIALOGS)
async def test_ctrl_c_just_before_a_dialog_opens_closes_it(app, kind):
    """It was closed before it was built, which ended the whole app."""
    async with app.run_test(size=(110, 30)) as pilot:
        await pilot.pause()
        await pilot.press(*"please ")
        app.generating = True
        answered = Mock()
        app.post_message(events.Key("ctrl+c", None))
        app.push_screen(DIALOGS[kind](), answered)
        await pilot.pause()
        answered.assert_called_once()
        assert not isinstance(app.screen, DialogScreen)
        assert app.query_one("#input", ChatInput).text == "please "
        app.generating = False


@pytest.mark.asyncio
async def test_enter_opens_no_second_dialog(app):
    async with app.run_test(size=(110, 30)) as pilot:
        await pilot.pause()
        app.generating = True
        await pilot.press(*"see https://example.com")
        dialog = ConfirmScreen(None, "rm notes.txt")
        app.push_screen(dialog)
        await pilot.pause()
        await pilot.press("enter", "a", "n", "d", "enter")
        await pilot.pause()
        assert app.screen is dialog
        assert app.prompt_queue == ["see https://example.com", "and"]
        app.generating = False


@pytest.mark.asyncio
@pytest.mark.parametrize("text", ["one more thing", "/undo", " "])
async def test_enter_starts_nothing_under_the_url_dialog(app, monkeypatch, text):
    """That dialog opens before a turn, when a message would be sent at once."""
    started = Mock()
    monkeypatch.setattr(app, "_start_generation", started)
    monkeypatch.setattr(app, "_can_resume", lambda: True)
    async with app.run_test(size=(110, 30)) as pilot:
        await pilot.pause()
        await pilot.press(*text)
        dialog = UrlConfirmScreen(["https://example.com"])
        app.push_screen(dialog)
        await pilot.pause()
        await pilot.press("enter")
        await pilot.pause()
        assert app.screen is dialog
        started.assert_not_called()
        assert app.prompt_queue == [text] * bool(text.strip())
        assert app.generating is False


@pytest.mark.asyncio
async def test_letters_answer_when_no_message_is_being_written(app):
    async with app.run_test(size=(110, 30)) as pilot:
        await pilot.pause()
        for key, action in (("y", "confirm"), ("enter", "confirm"), ("n", "skip")):
            answered = Mock()
            app.push_screen(ConfirmScreen(None, "rm notes.txt"), answered)
            await pilot.pause()
            assert "[y/enter]" in _help(app)
            await pilot.press(key)
            await pilot.pause()
            assert answered.call_args.args[0].action.value == action
        assert app.query_one("#input", ChatInput).text == ""


@pytest.mark.asyncio
async def test_paste_joins_the_message(app):
    async with app.run_test(size=(110, 30)) as pilot:
        await pilot.pause()
        await pilot.press(*"see ")
        answered = Mock()
        app.push_screen(ConfirmScreen(None, "rm notes.txt"), answered)
        await pilot.pause()
        app.post_message(events.Paste("notes.txt"))
        await pilot.pause()
        composer = app.query_one("#input", ChatInput)
        assert composer.text == "see notes.txt"
        app.post_message(events.Paste("1\n2\n3"))
        await pilot.pause()
        assert composer.text == "see notes.txt[Pasted text #1 +3 lines]"
        composer.select_all()
        app.post_message(events.Paste("instead"))
        await pilot.pause()
        await pilot.press("!")  # used to replace what was just pasted
        assert composer.text == "instead!"
        answered.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize("default", [None, "old-key"])
async def test_pasted_secret_never_joins_the_message(app, default):
    """The key landed in the message, and Enter sent it to the model."""
    async with app.run_test(size=(110, 30)) as pilot:
        await pilot.pause()
        app.generating = True  # submissions queue
        composer = app.query_one("#input", ChatInput)
        history = list(composer._history)
        await pilot.press(*"check this")
        answered = Mock()
        app.push_screen(
            ElicitScreen(
                ElicitationRequest(type="secret", prompt="API key?", default=default)
            ),
            answered,
        )
        await pilot.pause()
        app.post_message(events.Paste("sk-12"))
        await pilot.pause()
        assert composer.text == "check this"
        assert "you are writing" not in _help(app)
        answered.assert_not_called()

        await pilot.press("3")
        app.post_message(events.Paste("4"))
        await pilot.pause()
        await pilot.press("enter")
        await pilot.pause()
        result = answered.call_args.args[0]
        assert result.value == "sk-1234"
        assert result.sensitive
        assert composer.text == "check this"
        assert app.prompt_queue == []
        assert composer._history == history
        app.generating = False


@pytest.mark.asyncio
async def test_copied_secret_never_joins_the_message(app):
    """Ctrl+V pastes what was copied inside the app, without a paste event."""
    async with app.run_test(size=(110, 30)) as pilot:
        await pilot.pause()
        await pilot.press(*"check this")
        app.copy_to_clipboard("sk-1")
        answered = Mock()
        app.push_screen(
            ElicitScreen(ElicitationRequest(type="secret", prompt="API key?")), answered
        )
        await pilot.pause()
        await pilot.press("ctrl+v", "enter")
        await pilot.pause()
        assert answered.call_args.args[0].value == "sk-1"
        assert app.query_one("#input", ChatInput).text == "check this"


@pytest.mark.asyncio
async def test_typed_secret_is_never_sent(app):
    """A password manager types the password and Enter, whatever has the keyboard."""
    async with app.run_test(size=(110, 30)) as pilot:
        await pilot.pause()
        app.generating = True  # submissions queue
        composer = app.query_one("#input", ChatInput)
        history = list(composer._history)
        await pilot.press(*"check ")
        answered = Mock()
        app.push_screen(
            ElicitScreen(ElicitationRequest(type="secret", prompt="Password?")),
            answered,
        )
        await pilot.pause()
        assert "[enter] doesn't send" in _help(app)
        await pilot.press(*"hunter2", "enter")
        await pilot.pause()
        assert app.prompt_queue == []
        assert composer._history == history
        assert composer.text == "check hunter2"  # in sight, to be removed
        answered.assert_not_called()

        await pilot.press("ctrl+w", "escape", *"hunter2", "enter")
        await pilot.pause()
        assert answered.call_args.args[0].value == "hunter2"
        assert "hunter2" not in composer.text
        app.generating = False


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", DIALOGS)
async def test_next_dialog_has_to_be_read_first(app, kind):
    """Esc, "y" for one command must not leave the next one open to "also"."""
    async with app.run_test(size=(110, 30)) as pilot:
        await pilot.pause()
        composer = app.query_one("#input", ChatInput)
        await pilot.press(*"please ")
        first, second = Mock(), Mock()
        app.push_screen(ConfirmScreen(None, "ls"), first)
        await pilot.pause()
        await pilot.press("escape", "y")
        await pilot.pause()
        first.assert_called_once()
        app.push_screen(DIALOGS[kind](), second)
        await pilot.pause()
        assert "you are writing" in _help(app)
        await pilot.press(*"any")
        assert composer.text == "please any"
        second.assert_not_called()
        assert not app.auto_confirm


@pytest.mark.asyncio
async def test_login_typed_in_one_go_is_never_sent(app):
    """The user name comes first; Enter there sent the message, then the password."""
    async with app.run_test(size=(110, 30)) as pilot:
        await pilot.pause()
        app.generating = True  # submissions queue
        composer = app.query_one("#input", ChatInput)
        history = list(composer._history)
        await pilot.press(*"check ")
        form = ElicitationRequest(
            type="form",
            prompt="Login",
            fields=[
                FormField(name="user", prompt="User?"),
                FormField(name="password", prompt="Password?", type="secret"),
            ],
        )
        worker = asyncio.create_task(asyncio.to_thread(app._tui_elicit_hook, form))
        while not isinstance(app.screen, ElicitScreen):
            await pilot.pause(0.01)
        await pilot.press(*"al", "enter", *"hunter2", "enter")
        await pilot.pause()
        assert app.prompt_queue == []
        assert composer._history == history
        assert composer.text == "check alhunter2"
        app.screen.dismiss(ElicitationResponse.cancel())
        assert (await worker).cancelled
        app.generating = False


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["text", "secret"])
@pytest.mark.parametrize("burst", ["typed", "pasted", "pasted, then typed"])
async def test_nothing_is_lost_right_after_esc(app, kind, burst):
    """Keys that arrive before the field has the focus were dropped."""
    async with app.run_test(size=(110, 30)) as pilot:
        await pilot.pause()
        await pilot.press(*"check ")
        answered = Mock()
        app.push_screen(
            ElicitScreen(ElicitationRequest(type=kind, prompt="?", default="old")),
            answered,
        )
        await pilot.pause()

        def key(name):
            app.post_message(events.Key(name, name if len(name) == 1 else None))

        key("escape")
        pasted = {"typed": "", "pasted": "hunter2"}.get(burst, "hunt")
        if pasted:
            app.post_message(events.Paste(pasted))
        for char in "hunter2"[len(pasted) :]:
            key(char)
        await pilot.pause()
        await pilot.press("enter")
        await pilot.pause()
        assert answered.call_args.args[0].value == "hunter2"
        assert app.query_one("#input", ChatInput).text == "check "


@pytest.mark.asyncio
@pytest.mark.parametrize("draft", ["check ", ""])
async def test_password_typed_between_two_questions_is_never_sent(
    app, monkeypatch, draft
):
    """No dialog is open from the answer to one question until the next one."""
    async with app.run_test(size=(110, 30)) as pilot:
        await pilot.pause()
        app.generating = True  # submissions queue
        composer = app.query_one("#input", ChatInput)
        history = list(composer._history)
        await pilot.press(*draft)
        form = ElicitationRequest(
            type="form",
            prompt="Login",
            fields=[
                FormField(name="user", prompt="User?"),
                FormField(name="password", prompt="Password?", type="secret"),
            ],
        )
        between, go_on = asyncio.Event(), threading.Event()
        ask = app._ask_elicit

        def ask_and_wait(request, *args):
            if request.prompt == "Other?":
                return ElicitationResponse.cancel()
            answer = ask(request, *args)
            if request.type != "secret":
                app.call_from_thread(between.set)
                go_on.wait(10)
            return answer

        monkeypatch.setattr(app, "_ask_elicit", ask_and_wait)
        worker = asyncio.create_task(asyncio.to_thread(app._tui_elicit_hook, form))
        try:
            while not isinstance(app.screen, ElicitScreen):
                await pilot.pause(0.01)
            await pilot.press(*(["escape"] if draft else []), *"al", "enter")
            await asyncio.wait_for(between.wait(), 10)
            assert not isinstance(app.screen, ElicitScreen)
            # a form without a secret comes and goes on another thread
            other = ElicitationRequest(
                type="form", prompt="", fields=[FormField(name="x", prompt="Other?")]
            )
            await asyncio.to_thread(app._tui_elicit_hook, other)
            await pilot.press(*"hunter2", "enter")
            await pilot.pause()
        finally:
            go_on.set()
        assert app.prompt_queue == []
        assert composer._history == history
        assert composer.text == draft + "hunter2"  # in sight, to be removed

        while not isinstance(app.screen, ElicitScreen):
            await pilot.pause(0.01)
        app.screen.dismiss(ElicitationResponse.cancel())
        assert (await worker).cancelled

        # the form is over: Enter sends again
        await pilot.press("ctrl+u", "o", "k", "enter")
        await pilot.pause()
        assert app.prompt_queue == ["ok"]
        app.generating = False


def test_only_later_questions_of_a_form_follow_up(app, monkeypatch):
    asked = []

    def ask(request, follow_up=False, secret_form=False):
        asked.append((request.prompt, follow_up))
        return ElicitationResponse.text("x")

    monkeypatch.setattr(app, "_ask_elicit", ask)
    monkeypatch.setattr(app, "_elicit_notice", lambda message: None)
    form = ElicitationRequest(
        type="form",
        prompt="Login",
        fields=[
            FormField(name="user", prompt="User?"),
            FormField(name="password", prompt="Password?"),
        ],
    )
    for _ in range(2):
        app._tui_elicit_hook(form)
    assert [follow_up for _, follow_up in asked] == [False, True, False, True]


@pytest.mark.asyncio
async def test_next_question_of_a_form_keeps_the_keyboard(app):
    """The password for the second question was sent as a message."""
    async with app.run_test(size=(110, 30)) as pilot:
        await pilot.pause()
        app.generating = True  # submissions queue
        composer = app.query_one("#input", ChatInput)
        await pilot.press(*"draft ")
        answers = []

        def ask(kind, then, follow_up=False):
            app.push_screen(
                ElicitScreen(ElicitationRequest(type=kind, prompt="?"), follow_up), then
            )

        def first(result):
            answers.append(result.value)
            ask("secret", lambda r: answers.append(r.value), follow_up=True)

        ask("text", first)
        await pilot.pause()
        await pilot.press("escape", *"al", "enter")
        await pilot.pause()
        assert "you are writing" not in _help(app)
        await pilot.press(*"hunter2", "enter")
        await pilot.pause()
        assert answers == ["al", "hunter2"]
        assert app.prompt_queue == []
        assert composer.text == "draft "

        # back at the message, even without changing it: it has the keyboard again
        await pilot.press("x", "backspace")
        assert composer.text == "draft "
        answered = Mock()
        app.push_screen(ConfirmScreen(None, "rm notes.txt"), answered)
        await pilot.pause()
        await pilot.press("a")
        assert composer.text == "draft a"
        answered.assert_not_called()
        app.generating = False


@pytest.mark.asyncio
async def test_inline_dialog_shows_the_message_it_covers(app):
    app.inline = True
    async with app.run_test(size=(110, 30)) as pilot:
        await pilot.pause()
        await pilot.press(*"please ")
        app.push_screen(ConfirmScreen(None, "rm notes.txt"))
        await pilot.pause()
        assert "> please" in _help(app)
        await pilot.press("a", "d", "d")
        app.post_message(events.Paste(" [b]tests"))
        await pilot.pause()
        assert "> please add [b]tests" in _help(app)
        await pilot.press("escape")
        assert "please" not in _help(app)
