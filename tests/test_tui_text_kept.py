"""Nothing that you, the model or another command wrote goes missing in the TUI."""

import io
import os
import subprocess
import sys
from unittest.mock import patch

import pytest

pytest.importorskip("textual")

from rich.console import Console
from textual import events

from gptme.hooks.elicitation import ElicitationRequest
from gptme.logmanager import LogManager
from gptme.message import Message
from gptme.tui.app import ChatInput, ElicitScreen, GptmeApp, renderables_for_message

TAGS = [
    ("Replace <name> with yours.", "Replace <name> with yours."),
    ("<name> comes first", "<name> comes first"),
    ("Use Vec<String> here", "Use Vec<String> here"),
    ("Before\n\n<Button>\n\nAfter", "<Button>"),
    ("- <app-id>: the id", "<app-id>: the id"),
    ("| a |\n|---|\n| <id> |", "<id>"),
    ("Replace `<name>` with yours.", "Replace <name> with yours."),  # the control
]


def _app(tmp_path, msgs=()) -> GptmeApp:
    return GptmeApp(
        LogManager(list(msgs), logdir=tmp_path / "chat", lock=False),
        workspace=tmp_path,
    )


def _screen(app: GptmeApp) -> str:
    return "\n".join(
        "".join(segment.text for segment in strip)
        for strip in app.screen._compositor.render_strips()
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("role", ["assistant", "user"])
async def test_tags_are_shown(tmp_path, role):
    app = _app(tmp_path, [Message(role, text) for text, _ in TAGS])
    async with app.run_test(size=(80, 70)) as pilot:
        await pilot.pause()
        screen = _screen(app)
    assert [shown for _, shown in TAGS if shown not in screen] == []


@pytest.mark.parametrize("role", ["assistant", "user"])
@pytest.mark.parametrize(("text", "shown"), TAGS)
def test_tags_are_shown_inline(role, text, shown):
    console = Console(file=io.StringIO(), width=80)
    for renderable in renderables_for_message(Message(role, text)):
        console.print(renderable)
    assert shown in console.file.getvalue()  # type: ignore[attr-defined]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("files", "typed", "completed"),
    [
        (["my.txt", "my notes.txt"], "read @my", "read @my.txt"),
        (["main.py", "makefile"], "see m", "see ./makefile"),
        (["main.py", "mail.py"], "see m", "see mai"),  # the control
    ],
)
async def test_tab_keeps_the_typed_word(tmp_path, monkeypatch, files, typed, completed):
    for name in files:
        (tmp_path / name).touch()
    monkeypatch.chdir(tmp_path)
    app = _app(tmp_path)
    async with app.run_test() as pilot:
        input_ = app.query_one("#input", ChatInput)
        input_._set_text(typed)
        await pilot.press("tab")
        seen = {input_.text}
        if len(input_.text) > len(typed) and input_.text != completed:
            await pilot.press("tab")
            seen.add(input_.text)
    assert completed in seen


@pytest.mark.asyncio
async def test_up_moves_inside_a_wrapped_draft(tmp_path):
    app = _app(tmp_path)
    async with app.run_test(size=(60, 24)) as pilot:
        input_ = app.query_one("#input", ChatInput)
        input_._history = ["old prompt"]
        draft = "word " * 30
        input_._set_text(draft)
        await pilot.pause()
        end = input_.cursor_location
        await pilot.press("up")
        assert input_.text == draft
        assert input_.cursor_location < end
        # from the first row on, Up still goes to the history, and Down comes back
        await pilot.press("up", "up")
        assert input_.text == "old prompt"
        await pilot.press("down")
        assert input_.text == draft


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["text", "secret"])
@pytest.mark.parametrize(
    ("pasted", "answer"),
    [
        ("one\r\n  two\nthree\n", "one\n  two\nthree"),
        ("\nafter a blank line", "after a blank line"),
        ("one line", "one line"),
        ("\n", ""),
    ],
)
async def test_pasted_answer_keeps_its_lines(tmp_path, kind, pasted, answer):
    app = _app(tmp_path)
    async with app.run_test() as pilot:
        answers: list = []
        screen = ElicitScreen(ElicitationRequest(type=kind, prompt="Value?"))
        app.push_screen(screen, answers.append)
        await pilot.pause()
        screen.query_one("#elicit-input").post_message(events.Paste(pasted))
        await pilot.pause()
        await pilot.press("enter")
        await pilot.pause()
    assert [response.value for response in answers] == [answer]


@pytest.mark.skipif(sys.platform == "win32", reason="needs a Unix terminal")
@pytest.mark.parametrize("piped", ["Traceback: boom\n", ""])
def test_piped_input_is_read_and_keys_still_work(piped):
    import fcntl
    import pty
    import termios

    code = (
        "import sys; from gptme.tui.main import _take_piped_input as take;"
        "print([take(), sys.__stdin__.fileno(), sys.__stdin__.isatty()], flush=True);"
        "print('key', input())"
    )
    master, slave = pty.openpty()
    process = subprocess.Popen(
        [sys.executable, "-c", code],
        stdin=subprocess.PIPE,
        stdout=slave,
        stderr=subprocess.DEVNULL,
        start_new_session=True,
        preexec_fn=lambda: fcntl.ioctl(1, termios.TIOCSCTTY, 0),
    )
    os.close(slave)
    os.write(master, b"k\n")  # typed while the other command still runs
    assert process.stdin
    process.stdin.write(piped.encode())
    process.stdin.close()
    output = b""
    try:
        while b"key k" not in output:
            output += os.read(master, 4096)
    except OSError:
        pass  # the process ended
    finally:
        os.close(master)
        process.wait(timeout=30)
    assert repr([piped, 0, True]) in output.decode()
    assert b"key k" in output


def test_piped_input_follows_the_first_prompt():
    from gptme.tui.main import _add_piped_input

    assert _add_piped_input(["fix", "then test"], "") == ["fix", "then test"]
    first, second = _add_piped_input(["fix", "then test"], "boom")
    assert first.startswith("fix\n\n")
    assert "boom" in first
    assert second == "then test"
    assert "boom" in _add_piped_input([], "boom")[0]


def test_acp_transcript_keeps_ordinary_text():
    pytest.importorskip("acp")
    from gptme.tui.acp import _transcript_text

    family = "\N{MAN}\u200d\N{GIRL}"
    text = f"all:\r\n\tgo build {family}\r"
    assert _transcript_text(text) == f"all:\n\tgo build {family}"
    # what could redraw or reorder the screen stays visible
    assert _transcript_text("a\rb \x1b[2J \u202e") == "a\\x0db \\x1b[2J \\u202e"


@pytest.mark.asyncio
@pytest.mark.parametrize("size", [1, 2, 100])
async def test_acp_line_ends_do_not_depend_on_the_chunks(tmp_path, size):
    pytest.importorskip("acp")
    from gptme.tui.acp import AcpApp

    app = AcpApp(["agent"], tmp_path, None, [])
    text = "one\r\ntwo\rthree\r\n"
    with patch.object(app._chat, "mount"):
        for start in range(0, len(text), size):
            app._append("agent", text[start : start + size])
    assert app._message is not None
    assert str(app._message.content) == "Agent\none\ntwo\\x0dthree\n"
