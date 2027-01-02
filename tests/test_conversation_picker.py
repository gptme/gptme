"""The menu a bare ``gptme`` shows before the first prompt."""

import os
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from gptme.cli.conversation_picker import (
    _apply_keys,
    _TypedQuestion,
    pick_log,
    pick_log_or_question,
)


def make_convs(logs: Path, count: int) -> None:
    for i in range(count):
        conv = logs / f"conv-{i:03d}"
        conv.mkdir(parents=True)
        (conv / "conversation.jsonl").write_text(
            '{"role": "user", "content": "hi", "timestamp": "2026-01-01T00:00:00"}\n'
        )


@pytest.fixture
def logs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    path = tmp_path / "logs"
    path.mkdir()
    monkeypatch.setenv("GPTME_LOGS_HOME", str(path))
    return path


@pytest.fixture
def menus(monkeypatch: pytest.MonkeyPatch) -> list[list[str]]:
    """Fake the ``pick`` menu: record what is offered and choose the last entry once."""
    shown: list[list[str]] = []

    def pick(options, title, quit_keys=None):
        shown.append(options)
        index = len(options) - 1 if len(shown) == 1 else 0
        return options[index], index

    monkeypatch.setitem(sys.modules, "pick", SimpleNamespace(pick=pick))
    return shown


def test_no_menu_without_conversations(logs, menus):
    logdir = pick_log()

    assert menus == []
    assert logdir.parent == logs


def test_no_load_more_when_everything_is_listed(logs, menus):
    make_convs(logs, 2)

    logdir = pick_log(limit=2)

    assert len(menus) == 1
    assert menus[0][0] == "New conversation"
    assert len(menus[0]) == 3
    # the last entry is a conversation, so choosing it opens it
    assert logdir.name.startswith("conv-")


def test_load_more_lists_the_rest(logs, menus):
    make_convs(logs, 3)

    pick_log(limit=2)

    assert menus[0][-1] == "Load more"
    assert len(menus[0]) == 4
    assert "Load more" not in menus[1]
    assert len(menus[1]) == 4


@pytest.mark.parametrize(
    ("answers", "opens_listed"),
    [
        ([""], False),
        (["0"], False),
        (["1"], True),
        # not on the list: ask again
        (["x", "-1", "99", "2", " 1 "], True),
    ],
)
def test_numbered_menu_without_pick(logs, monkeypatch, answers, opens_listed):
    """On Windows ``pick`` is not installed, so the menu asks for a number."""
    make_convs(logs, 1)
    monkeypatch.setitem(sys.modules, "pick", None)
    left = iter(answers)
    monkeypatch.setattr("builtins.input", lambda _: next(left))

    logdir = pick_log()

    assert list(left) == []
    assert (logdir.name == "conv-000") is opens_listed


def test_choosing_from_the_menu_asks_nothing(logs, monkeypatch):
    make_convs(logs, 2)
    monkeypatch.setitem(
        sys.modules,
        "pick",
        SimpleNamespace(pick=lambda options, title, quit_keys: (options[1], 1)),
    )

    logdir, question = pick_log_or_question()

    assert logdir.name.startswith("conv-")
    assert question == ""


DOWN, ENTER, ESC = 258, 10, 27


@pytest.mark.skipif(sys.platform == "win32", reason="no pick on Windows")
@pytest.mark.parametrize(
    ("keys", "index", "text"),
    [
        # the text starts a new conversation, whatever its letters did before
        (b"What", -1, "W"),
        (b"just", -1, "ju"),
        (b"k What", -1, "W"),
        (b"jjjWhat", -1, "W"),
        (b"jjwhat", -1, "w"),
        (b"jQuery", -1, "jQ"),
        (b"k8s", -1, "k8"),
        (b"j'ai", -1, "j'"),
        ("über".encode(), -1, "ü"),
        ([DOWN, *b"ju"], -1, "ju"),
        # moving and choosing works as before
        ([ENTER], 0, ""),
        ([*b"jj", ENTER], 2, ""),
        ([*b"jjk", ENTER], 1, ""),
        ([DOWN, DOWN, ENTER], 2, ""),
        # Ctrl+Up, where the menu's library gets the single characters
        ([ESC, *b"[1;5A", DOWN, ENTER], 1, ""),
        ([ESC, *b"OP", DOWN, ENTER], 1, ""),
        ([ESC, *b"What"], -1, "W"),
    ],
)
def test_typing_into_the_menu(keys, index, text, monkeypatch):
    """A question typed into the menu vanished, and Enter opened an old chat."""
    _, stdin = os.openpty()
    monkeypatch.setattr(sys, "stdin", SimpleNamespace(fileno=lambda: stdin))
    assert run_menu(keys) == (index, text)


@pytest.mark.skipif(sys.platform == "win32", reason="no pick on Windows")
@pytest.mark.parametrize("question", [b"Okay", b"[draft] mail"])
def test_esc_and_then_a_question(question, monkeypatch):
    """After Esc, the first two letters of "Okay" were taken for a key like F1."""
    import time

    _, stdin = os.openpty()
    monkeypatch.setattr(sys, "stdin", SimpleNamespace(fileno=lambda: stdin))

    def keys():
        yield ESC
        time.sleep(0.05)
        yield from question

    assert run_menu(keys()) == (-1, chr(question[0]))


PASTE = [ESC, *b"[200~"]


@pytest.mark.skipif(sys.platform == "win32", reason="no pick on Windows")
@pytest.mark.parametrize(
    ("keys", "waiting", "index", "text"),
    [
        # a pasted text, also when its first line is empty
        ([DOWN, *PASTE], b"Hi,\rline 2\r\x1b[201~", -1, "Hi,\nline 2\n"),
        ([DOWN, *PASTE], b"\r\rHi\x1b[201~", -1, "\n\nHi"),
        ([*PASTE, DOWN, ENTER], b"\r\x1b[201~", 1, ""),
        # its control characters are text, not keys
        (PASTE, b"ab\bcd \x1b[31mred\x1b[201~", -1, "ab\bcd \x1b[31mred"),
        # Enter opens the marked chat, also when somebody types on at once
        ([DOWN, ENTER], b"continue\r", 1, ""),
        ([DOWN, ENTER], b"\r", 1, ""),
    ],
)
def test_paste_and_enter_with_more_input_waiting(
    keys, waiting, index, text, monkeypatch
):
    """The empty first line of a paste chose an entry, and the rest was sent alone."""
    import tty

    terminal, stdin = os.openpty()
    tty.setcbreak(stdin)  # as the menu does
    os.write(terminal, waiting)
    monkeypatch.setattr(sys, "stdin", SimpleNamespace(fileno=lambda: stdin))
    assert run_menu(keys) == (index, text)


@pytest.mark.skipif(sys.platform == "win32", reason="no pick on Windows")
def test_a_paste_that_pauses_arrives_whole(monkeypatch):
    """Over a slow connection, the rest of a paste came after the menu had closed."""
    import threading
    import tty

    terminal, stdin = os.openpty()
    tty.setcbreak(stdin)
    os.write(terminal, b"Hello")
    monkeypatch.setattr(sys, "stdin", SimpleNamespace(fileno=lambda: stdin))
    rest = threading.Timer(0.3, os.write, (terminal, b"\rworld\x1b[201~"))
    rest.start()
    try:
        assert run_menu(PASTE) == (-1, "Hello\nworld")
    finally:
        rest.join()


def test_on_windows_the_menu_only_chooses(logs, monkeypatch):
    """Windows can have ``pick`` too, but not what reading a question needs."""
    make_convs(logs, 1)

    def pick(options, title, quit_keys):
        assert quit_keys is None
        assert "type a question" not in title
        return options[1], 1

    monkeypatch.setitem(sys.modules, "pick", SimpleNamespace(pick=pick))
    monkeypatch.setattr("gptme.cli.conversation_picker.sys.platform", "win32")

    logdir, question = pick_log_or_question()

    assert (logdir.name, question) == ("conv-000", "")


@pytest.mark.parametrize(
    ("typed", "text"),
    [
        ("Hello\x7f!", "Hell!"),
        ("Hi\b\b\b\bYes", "Yes"),
        ("Hello\r\nWorld\r\n", "Hello\nWorld\n"),
        ("one\r\rtwo\n", "one\n\ntwo\n"),
        ("a\x1b[D\x1b[1;5Cb\x1bOPc\x01", "abc"),
        ("\tx = 1", "\tx = 1"),
        ("a\x1b[200~b\bc\x1b[201~d\x7f\x7f!", "ab\b!"),
    ],
)
def test_keys_typed_before_the_prompt_opens(typed, text):
    """Backspace arrived as a character, and CRLF as two line breaks."""
    assert _apply_keys(typed) == text


def run_menu(keys) -> tuple[object, str]:
    from unittest.mock import Mock

    import pick

    typed = _TypedQuestion()
    picker = pick.Picker(["new", "old 1", "old 2"], quit_keys=typed)
    screen = Mock()
    screen.getmaxyx.return_value = (24, 80)
    screen.getch.side_effect = iter(keys)

    index = picker.run_loop(screen, pick.Position(0, 0))[1]
    return index, typed.text


@pytest.mark.skipif(sys.platform == "win32", reason="no pick on Windows")
def test_typed_text_becomes_the_first_question(logs, monkeypatch):
    make_convs(logs, 2)

    def pick(options, title, quit_keys):
        assert "type a question" in title
        assert ord("W") in quit_keys
        return None, -1

    def get_input(prompt, default=""):
        return default + " "

    terminal, stdin = os.openpty()
    os.write(terminal, "hat is\rnew, Zoë?\r".encode())
    monkeypatch.setattr(sys, "stdin", SimpleNamespace(fileno=lambda: stdin))
    monkeypatch.setitem(sys.modules, "pick", SimpleNamespace(pick=pick))
    monkeypatch.setattr("gptme.util.prompt.get_input", get_input)

    logdir, question = pick_log_or_question()

    assert question == "What is\nnew, Zoë?"
    assert not logdir.name.startswith("conv-")


@pytest.mark.skipif(sys.platform == "win32", reason="no pick on Windows")
def test_ctrl_c_at_the_question_leaves_no_directory(logs, monkeypatch):
    make_convs(logs, 1)

    def pick(options, title, quit_keys):
        assert ord("W") in quit_keys
        return None, -1

    def get_input(prompt, default=""):
        raise KeyboardInterrupt

    monkeypatch.setitem(sys.modules, "pick", SimpleNamespace(pick=pick))
    monkeypatch.setattr(_TypedQuestion, "add_waiting_input", lambda self: None)
    monkeypatch.setattr("gptme.util.prompt.get_input", get_input)

    with pytest.raises(KeyboardInterrupt):
        pick_log_or_question()

    assert [path.name for path in logs.iterdir()] == ["conv-000"]
