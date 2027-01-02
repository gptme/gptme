"""Nothing that you, the model or another command wrote goes missing in the TUI."""

import io
import os
import select
import subprocess
import sys
import time
from unittest.mock import patch

import pytest

pytest.importorskip("textual")

from rich.console import Console
from textual import events
from textual.widgets import Input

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
        (
            "a\u2028b\u2029c\x85d\x0be\x0cf\x1cg\x1dh\x1ei",
            "a\u2028b\u2029c\x85d\x0be\x0cf\x1cg\x1dh\x1ei",
        ),
        ("literal ␤ and\nactual newline", "literal ␤ and\nactual newline"),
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


@pytest.mark.asyncio
async def test_typed_newline_symbol_is_not_an_empty_answer(tmp_path):
    app = _app(tmp_path)
    async with app.run_test() as pilot:
        answers: list = []
        screen = ElicitScreen(
            ElicitationRequest(type="text", prompt="Value?", default="fallback")
        )
        app.push_screen(screen, answers.append)
        await pilot.pause()
        # Pilot.press cannot encode this Unicode key name; a terminal Key carries
        # both its name and its literal character.
        screen.query_one("#elicit-input").post_message(
            events.Key("symbol_for_newline", "␤")
        )
        await pilot.pause()
        assert screen.query_one("#elicit-input", Input).value == "␤"
        await pilot.press("enter")
        await pilot.pause()
    assert [response.value for response in answers] == ["␤"]


@pytest.mark.asyncio
async def test_editing_pasted_newline_uses_its_visible_cell(tmp_path):
    app = _app(tmp_path)
    async with app.run_test() as pilot:
        answers: list = []
        screen = ElicitScreen(ElicitationRequest(type="text", prompt="Value?"))
        app.push_screen(screen, answers.append)
        await pilot.pause()
        field = screen.query_one("#elicit-input", Input)
        field.post_message(events.Paste("ab\ncd"))
        await pilot.pause()
        assert field._value.plain == "ab␤cd"
        assert field._position_to_cell(4) == 4
        assert field._cell_offset_to_index(4) == 4
        await pilot.press("left", "left", "backspace", "enter")
        await pilot.pause()
    assert [response.value for response in answers] == ["abcd"]


@pytest.mark.asyncio
async def test_editing_after_an_invisible_control_character(tmp_path):
    # Rich drops \x0c from the drawn text, so its index is not a cell index.
    app = _app(tmp_path)
    async with app.run_test() as pilot:
        answers: list = []
        screen = ElicitScreen(ElicitationRequest(type="text", prompt="Value?"))
        app.push_screen(screen, answers.append)
        await pilot.pause()
        field = screen.query_one("#elicit-input", Input)
        field.post_message(events.Paste("a\x0cbc"))
        await pilot.pause()
        assert len(field._value.plain) == len(field.value)
        assert field._position_to_cell(3) == 3
        assert field._cell_offset_to_index(3) == 3
        assert field._cell_offset_to_index(2) == 2
        field.cursor_position = field._cell_offset_to_index(3)
        await pilot.press("X", "enter")
        await pilot.pause()
    assert [response.value for response in answers] == ["a\x0cbXc"]


def _with_piped_stdin(code: str, piped: str) -> str:
    import fcntl
    import pty
    import termios

    master, slave = pty.openpty()
    process = subprocess.Popen(
        [sys.executable, "-c", code],
        stdin=subprocess.PIPE,
        stdout=slave,
        stderr=slave,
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
        deadline = time.monotonic() + 30
        while b"key k" not in output:
            remaining = deadline - time.monotonic()
            assert remaining > 0 and select.select([master], [], [], remaining)[0], (
                f"child stalled: {output!r}"
            )
            chunk = os.read(master, 4096)
            if not chunk:
                break
            output += chunk
    except OSError:
        pass  # the process ended
    finally:
        try:
            process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait(timeout=5)
        finally:
            os.close(master)
    assert process.returncode == 0, output
    assert b"key k" in output
    return output.decode()


@pytest.mark.slow
@pytest.mark.skipif(sys.platform == "win32", reason="needs a Unix terminal")
@pytest.mark.parametrize("piped", ["Traceback: boom\n", ""])
def test_piped_input_is_read_and_keys_still_work(piped):
    code = (
        "import sys; from gptme.tui.main import _take_piped_input as take;"
        "print([take(), sys.__stdin__.fileno(), sys.__stdin__.isatty()], flush=True);"
        "print('key', input())"
    )
    assert repr([piped, 0, True]) in _with_piped_stdin(code, piped)


@pytest.mark.slow
@pytest.mark.skipif(sys.platform == "win32", reason="needs a Unix terminal")
@pytest.mark.parametrize("args", [["--resume"], ["-r"], ["--inline", "-r"]])
def test_piped_resume_reaches_the_picker(args):
    code = f"""
import click
from unittest.mock import patch
from gptme.tui.main import main

def pick():
    print('key', input(), flush=True)
    raise click.exceptions.Exit(0)

with patch('gptme.cli.main.pick_log', pick):
    main.main(args={args!r}, prog_name='gptme-tui')
"""
    _with_piped_stdin(code, "Traceback: boom\n")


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


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("initial", "cell", "expected"),
    [("a\u0301b", 2, "a\u0301bc"), ("ab\tcd", 4, "ab\tccd")],
)
async def test_click_answer_uses_display_cells(tmp_path, initial, cell, expected):
    app = _app(tmp_path)
    async with app.run_test() as pilot:
        answers: list = []
        screen = ElicitScreen(
            ElicitationRequest(type="text", prompt="Value?", default=initial)
        )
        app.push_screen(screen, answers.append)
        await pilot.pause()
        field = screen.query_one("#elicit-input", Input)
        await pilot.click(
            field,
            offset=(
                field.content_region.x - field.region.x + cell,
                field.content_region.y - field.region.y,
            ),
        )
        assert field.cursor_position == 3
        await pilot.press("c", "enter")
        await pilot.pause()
    assert [response.value for response in answers] == [expected]


@pytest.mark.asyncio
@pytest.mark.parametrize("paste_again", [False, True])
async def test_acp_cancel_does_not_expand_a_queued_literal_paste_label(
    tmp_path, monkeypatch, paste_again
):
    pytest.importorskip("acp")
    from unittest.mock import AsyncMock

    from gptme.tui.acp import AcpApp

    app = AcpApp(["agent"], tmp_path, None, [])
    monkeypatch.setattr(app, "_run_session", AsyncMock())
    monkeypatch.setattr(app.client, "cancel", AsyncMock())
    app.session_id = "session"
    async with app.run_test() as pilot:
        app.busy = True
        app._composer.post_message(events.Paste("one\ntwo\nthree\nfour\nfive\nsix"))
        await pilot.pause()
        label = app._composer.text
        assert label.startswith("[Pasted text #1")
        literal = f"keep this literal: {label}"
        app._prompts.put_nowait(literal)
        await app.action_interrupt()
        extra = "new1\nnew2\nnew3\nnew4\nnew5\nnew6" if paste_again else ""
        if paste_again:
            app._composer.post_message(events.Paste(extra))
            await pilot.pause()
        await pilot.press("enter")
        await pilot.pause()
    assert app._prompts.get_nowait() == (
        f"one\ntwo\nthree\nfour\nfive\nsix\n\n{literal}{extra}"
    )
