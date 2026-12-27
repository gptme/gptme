"""A dialog shows all of what it asks about, or lets you scroll to its end."""

from pathlib import Path

import pytest

pytest.importorskip("textual")

from textual.widget import Widget
from textual.widgets import OptionList

from gptme.hooks.elicitation import ElicitationRequest
from gptme.logmanager import LogManager
from gptme.tui.app import ChatInput, ConfirmScreen, DialogScreen, ElicitScreen, GptmeApp


def _app(tmp_path: Path) -> GptmeApp:
    manager = LogManager([], logdir=tmp_path / "conv", lock=False)
    return GptmeApp(manager, workspace=tmp_path)


def _command(lines: int) -> str:
    return "\n".join(f"rm part{i}" for i in range(1, lines + 1))


def _assert_inside(area: Widget, screen: DialogScreen) -> None:
    dialog = screen.query_one("#confirm-dialog")
    assert area.region.height > 0
    assert area.region.bottom <= dialog.content_region.bottom


@pytest.mark.asyncio
@pytest.mark.parametrize("lines", [3, 15, 40])
async def test_end_of_a_command_can_be_reached(tmp_path, lines):
    """In an 80x24 terminal, lines past the ninth were cut off unseen."""
    app = _app(tmp_path)
    async with app.run_test(size=(80, 24)) as pilot:
        await pilot.pause()
        screen = ConfirmScreen(None, _command(lines))
        await app.push_screen(screen)
        await pilot.pause(0.6)
        preview = screen.query_one("#confirm-preview")
        _assert_inside(preview, screen)
        hidden = lines - preview.region.height
        assert preview.max_scroll_y == max(hidden, 0)
        assert preview.show_vertical_scrollbar == (hidden > 0)
        await pilot.press("end")
        await pilot.wait_for_scheduled_animations()
        assert preview.scroll_offset.y == preview.max_scroll_y


@pytest.mark.asyncio
async def test_preview_grows_back_with_the_terminal(tmp_path):
    app = _app(tmp_path)
    async with app.run_test(size=(80, 24)) as pilot:
        await pilot.pause()
        screen = ConfirmScreen(None, _command(15))
        await app.push_screen(screen)
        await pilot.pause(0.6)
        preview = screen.query_one("#confirm-preview")
        assert preview.max_scroll_y > 0
        await pilot.resize_terminal(80, 50)
        await pilot.pause(0.6)
        assert preview.region.height == 15
        assert preview.max_scroll_y == 0


@pytest.mark.asyncio
async def test_selected_option_stays_visible_in_a_long_list(tmp_path):
    app = _app(tmp_path)
    async with app.run_test(size=(80, 24)) as pilot:
        await pilot.pause()
        options = [f"option {i}" for i in range(30)]
        screen = ElicitScreen(
            ElicitationRequest(type="choice", prompt="Which?", options=options)
        )
        await app.push_screen(screen)
        await pilot.pause(0.6)
        choice = screen.query_one("#elicit-choice", OptionList)
        _assert_inside(choice, screen)
        await pilot.press("end")
        await pilot.wait_for_scheduled_animations()
        assert choice.highlighted == 29
        assert choice.scroll_offset.y == choice.max_scroll_y


@pytest.mark.asyncio
async def test_preselected_option_is_visible(tmp_path):
    """Enter submits it, so it must not be below the edge."""
    app = _app(tmp_path)
    async with app.run_test(size=(80, 24)) as pilot:
        await pilot.pause()
        options = [f"option {i}" for i in range(30)]
        screen = ElicitScreen(
            ElicitationRequest(
                type="choice", prompt="Which?", options=options, default="option 12"
            )
        )
        await app.push_screen(screen)
        await pilot.pause(0.6)
        await pilot.wait_for_scheduled_animations()
        choice = screen.query_one("#elicit-choice", OptionList)
        assert choice.highlighted == 12
        top = choice.scroll_offset.y
        assert top <= 12 < top + choice.scrollable_content_region.height


@pytest.mark.asyncio
async def test_preview_grows_back_when_the_message_box_shrinks(tmp_path):
    app = _app(tmp_path)
    async with app.run_test(size=(80, 30)) as pilot:
        await pilot.pause()
        row = app.query_one("#input-row")
        row.styles.height = 12
        await pilot.pause()
        screen = ConfirmScreen(None, _command(12))
        await app.push_screen(screen)
        await pilot.pause(0.6)
        preview = screen.query_one("#confirm-preview")
        assert preview.region.height < 12
        row.styles.height = 3
        await pilot.pause(0.6)
        assert preview.region.height == 12


@pytest.mark.parametrize("consent", [False, True])
@pytest.mark.asyncio
async def test_preview_grows_back_when_the_help_gets_shorter(tmp_path, consent):
    """Inline, the help shows the message being written until Esc."""
    app = _app(tmp_path)
    app.inline = True
    async with app.run_test(size=(80, 24)) as pilot:
        await pilot.pause()
        app.query_one("#input", ChatInput).text = "a message " * 20
        screen: DialogScreen = ConfirmScreen(None, _command(40))
        if consent:
            text = "\n".join(f"line {i}" for i in range(40))
            screen = ElicitScreen(
                ElicitationRequest(
                    type="confirmation", prompt="Agree?", description=text
                )
            )
        await app.push_screen(screen)
        await pilot.pause(0.6)
        preview = screen.query_one("#elicit-preview" if consent else "#confirm-preview")
        help_line = screen.query_one("#confirm-help")
        height, help_height = preview.region.height, help_line.region.height
        assert help_height > 1
        await pilot.press("escape")
        await pilot.pause(0.6)
        assert help_line.region.height < help_height
        assert preview.region.height == height + help_height - help_line.region.height
        _assert_inside(preview, screen)


@pytest.mark.asyncio
async def test_preview_keeps_its_place_when_the_message_box_grows(tmp_path):
    """Whoever reads the end of a command isn't thrown back to its start."""
    app = _app(tmp_path)
    async with app.run_test(size=(80, 30)) as pilot:
        await pilot.pause()
        screen = ConfirmScreen(None, _command(40))
        await app.push_screen(screen)
        await pilot.pause(0.6)
        preview = screen.query_one("#confirm-preview")
        await pilot.press("end")
        await pilot.wait_for_scheduled_animations()
        place = preview.scroll_offset.y
        height = preview.region.height
        assert place > 0
        app.query_one("#input-row").styles.height = 8
        await pilot.pause(0.6)
        assert preview.region.height < height
        assert preview.scroll_offset.y == place
        await pilot.resize_terminal(80, 28)
        await pilot.pause(0.6)
        assert preview.scroll_offset.y == place


@pytest.mark.asyncio
@pytest.mark.parametrize("again_at", ["_fit_and_scroll_back", "_scroll_back"])
async def test_preview_keeps_its_place_when_refits_overlap(
    tmp_path, monkeypatch, again_at
):
    """Dragging the window's edge asks for the next refit during the last one."""
    app = _app(tmp_path)
    async with app.run_test(size=(80, 30)) as pilot:
        await pilot.pause()
        screen = ConfirmScreen(None, _command(40))
        await app.push_screen(screen)
        await pilot.pause(0.6)
        preview = screen.query_one("#confirm-preview")
        await pilot.press("end")
        await pilot.wait_for_scheduled_animations()
        place = preview.scroll_offset.y
        assert place > 0

        step = getattr(screen, again_at)
        again: list[bool] = []

        def step_then_refit(*args):
            step(*args)
            if not again:
                again.append(True)
                screen._refit_scroll_area()

        monkeypatch.setattr(screen, again_at, step_then_refit)
        screen._refit_scroll_area()
        await pilot.pause(0.6)
        assert again
        assert preview.scroll_offset.y == place
        _assert_inside(preview, screen)


@pytest.mark.asyncio
@pytest.mark.parametrize("lines", [3, 40])
async def test_description_takes_the_rows_it_needs(tmp_path, lines):
    app = _app(tmp_path)
    async with app.run_test(size=(80, 24)) as pilot:
        await pilot.pause()
        screen = ElicitScreen(
            ElicitationRequest(
                type="confirmation", prompt="Go?", description=_command(lines)
            )
        )
        await app.push_screen(screen)
        await pilot.pause(0.6)
        preview = screen.query_one("#elicit-preview")
        _assert_inside(preview, screen)
        assert preview.region.height + preview.max_scroll_y == lines
        assert (preview.max_scroll_y > 0) == (lines == 40)
