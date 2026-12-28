"""What a slash command leaves behind in the TUI: its output and the log."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

pytest.importorskip("textual")

from rich.console import Console

from gptme.commands import execute_cmd
from gptme.commands.base import command, unregister_command
from gptme.logmanager import LogManager
from gptme.message import Message
from gptme.tui.app import DISPLAY_SETTINGS, GptmeApp

if TYPE_CHECKING:
    from pathlib import Path


async def _run(app: GptmeApp, pilot, line: str) -> list[tuple[str, bool]]:
    shown: list[tuple[str, bool]] = []
    app._show_info = lambda text, error=False: shown.append((text, error))  # type: ignore[method-assign]
    app._handle_command(line)
    await app.workers.wait_for_complete()
    await pilot.pause()
    return shown


@pytest.fixture
def app(tmp_path: Path) -> GptmeApp:
    manager = LogManager(
        [Message("user", "hello"), Message("assistant", "hi")],
        logdir=tmp_path / "conversation",
        lock=False,
    )
    return GptmeApp(manager, workspace=tmp_path)


@pytest.mark.asyncio
async def test_command_output_has_no_colour_codes_or_padding(app):
    # Like the shared console: it chose its colours while stdout was a terminal.
    console = Console(force_terminal=True, color_system="standard", width=60)

    @command("testcolour")
    def cmd_colour(ctx) -> None:
        console.log("[bold]Token usage:[/] 42")
        print("  indented\n\nlast")

    try:
        async with app.run_test() as pilot:
            [(text, error)] = await _run(app, pilot, "/testcolour")
    finally:
        unregister_command("testcolour")
    assert not error
    assert "\x1b" not in text
    assert "Token usage: 42" in text
    assert text.endswith("  indented\n\nlast")
    assert all(line == line.rstrip() for line in text.splitlines())


@pytest.mark.asyncio
async def test_command_that_cannot_ask_leaves_nothing_for_the_model(app):
    async with app.run_test() as pilot:
        [(text, error)] = await _run(app, pilot, "/impersonate")
    assert error
    assert "needs interactive input" in text
    assert [m.content for m in app.manager.log] == ["hello", "hi"]


@pytest.mark.asyncio
async def test_failed_command_takes_its_partial_output_back(app):
    @command("testpartial", auto_undo=False)
    def cmd_partial(ctx):
        yield Message("system", "half")
        raise ValueError("no network")

    try:
        async with app.run_test() as pilot:
            [(text, error)] = await _run(app, pilot, "/testpartial")
    finally:
        unregister_command("testpartial")
    assert error
    assert "no network" in text
    assert [m.content for m in app.manager.log] == ["hello", "hi"]


@pytest.mark.asyncio
async def test_log_points_at_what_is_on_screen(app):
    async with app.run_test() as pilot:
        [(text, error)] = await _run(app, pilot, "/log")
        assert not error
        assert "/display hidden" in text
        assert not app.show_hidden
        await _run(app, pilot, "/log --hidden")
        assert app.show_hidden
    assert [m.content for m in app.manager.log] == ["hello", "hi"]


def test_every_display_setting_is_offered_for_completion(app):
    shown: list[str] = []
    app._show_info = lambda text, error=False: shown.append(text)
    app._display_command([])
    listed = [part.split(":")[0] for part in shown[0].splitlines()[0].split(", ")]
    assert listed == list(DISPLAY_SETTINGS)


def test_delete_says_how_to_skip_its_question(tmp_path, capsys, monkeypatch):
    def no_answer(prompt=""):
        raise EOFError

    monkeypatch.setattr("builtins.input", no_answer)
    manager = LogManager([Message("user", "hello")], logdir=tmp_path / "c", lock=False)
    msg = Message("user", "/delete other")
    manager.append(msg)
    assert execute_cmd(msg, manager)
    assert "/delete --force other" in capsys.readouterr().out
