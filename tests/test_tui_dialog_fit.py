"""A dialog shows all of what it asks about, or lets you scroll to its end."""

import asyncio
import time
from collections.abc import Callable
from pathlib import Path

import pytest

pytest.importorskip("textual")

from textual import events
from textual.widget import Widget
from textual.widgets import OptionList

from gptme.hooks.elicitation import ElicitationRequest
from gptme.llm.models import set_default_model
from gptme.logmanager import LogManager
from gptme.tui.app import (
    ChatInput,
    ChatScroll,
    ConfirmScreen,
    DialogScreen,
    ElicitScreen,
    GptmeApp,
    UrlConfirmScreen,
)


def _app(tmp_path: Path) -> GptmeApp:
    # the model of a provider whose key is set here can have a long name, which
    # wraps the status line and leaves the dialogs a row less
    set_default_model("local/test")
    manager = LogManager([], logdir=tmp_path / "conv", lock=False)
    return GptmeApp(manager, workspace=tmp_path)


def _command(lines: int) -> str:
    return "\n".join(f"rm part{i}" for i in range(1, lines + 1))


def _is_inside(area: Widget, screen: DialogScreen) -> bool:
    dialog = screen.query_one("#confirm-dialog")
    return area.region.height > 0 and (
        area.region.bottom <= dialog.content_region.bottom
    )


async def _until(pilot, condition: Callable[[], bool]) -> None:
    """Wait for the layout to get there, however long a busy machine takes."""
    deadline = time.monotonic() + 10
    while not condition():
        assert time.monotonic() < deadline, "the dialog never got there"
        await asyncio.sleep(0.01)
    await pilot.pause()
    assert condition(), "the dialog didn't stay there"


async def _open(pilot, screen: DialogScreen, area: str) -> Widget:
    """Open the dialog and wait until the part that scrolls fits into it."""
    await pilot.app.push_screen(screen)
    widget = screen.query_one(area)
    await _until(pilot, lambda: _is_inside(widget, screen))
    return widget


def _edge(screen: DialogScreen) -> str:
    """What the lower edge of the dialog says."""
    return str(screen.query_one("#confirm-dialog")._border_subtitle or "")


@pytest.mark.asyncio
@pytest.mark.parametrize("lines", [3, 15, 40])
async def test_end_of_a_command_can_be_reached(tmp_path, lines):
    """In an 80x24 terminal, lines past the ninth were cut off unseen."""
    app = _app(tmp_path)
    async with app.run_test(size=(80, 24)) as pilot:
        await pilot.pause()
        screen = ConfirmScreen(None, _command(lines))
        preview = await _open(pilot, screen, "#confirm-preview")
        hidden = lines - preview.region.height
        assert preview.max_scroll_y == max(hidden, 0)
        assert preview.show_vertical_scrollbar == (hidden > 0)
        await pilot.press("end")
        await pilot.wait_for_scheduled_animations()
        assert preview.scroll_offset.y == preview.max_scroll_y


@pytest.mark.asyncio
@pytest.mark.parametrize(("height", "words"), [(24, 10), (24, 200), (15, 10)])
async def test_end_of_a_command_can_be_reached_below_a_warning(tmp_path, height, words):
    """The warning quotes a path that the model chose, however long it is."""
    app = _app(tmp_path)
    async with app.run_test(size=(80, height)) as pilot:
        screen = ConfirmScreen(None, _command(12), warning="long/path " * words)
        preview = await _open(pilot, screen, "#confirm-preview")
        await _until(pilot, lambda: "more lines [pgdn]" in _edge(screen))
        for _ in range(12):
            await pilot.press("pagedown")
        await _until(pilot, lambda: preview.scroll_offset.y == preview.max_scroll_y > 0)
        command = preview.children[-1]
        assert command.region.bottom <= preview.region.bottom
        assert _is_inside(preview, screen)
        await _until(pilot, lambda: _edge(screen) == "")


@pytest.mark.asyncio
async def test_preview_grows_back_with_the_terminal(tmp_path):
    app = _app(tmp_path)
    async with app.run_test(size=(80, 24)) as pilot:
        await pilot.pause()
        screen = ConfirmScreen(None, _command(15))
        preview = await _open(pilot, screen, "#confirm-preview")
        assert preview.max_scroll_y > 0
        await pilot.resize_terminal(80, 50)
        await _until(pilot, lambda: preview.region.height == 15)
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
        choice = await _open(pilot, screen, "#elicit-choice")
        assert isinstance(choice, OptionList)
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
        choice = await _open(pilot, screen, "#elicit-choice")
        assert isinstance(choice, OptionList)
        assert choice.highlighted == 12

        def is_visible() -> bool:
            top = choice.scroll_offset.y
            return top <= 12 < top + choice.scrollable_content_region.height

        await _until(pilot, is_visible)


@pytest.mark.asyncio
async def test_preview_grows_back_when_the_message_box_shrinks(tmp_path):
    app = _app(tmp_path)
    async with app.run_test(size=(80, 30)) as pilot:
        await pilot.pause()
        row = app.query_one("#input-row")
        row.styles.height = 12
        await pilot.pause()
        screen = ConfirmScreen(None, _command(12))
        preview = await _open(pilot, screen, "#confirm-preview")
        assert preview.region.height < 12
        padding = app.query_one("#chat", ChatScroll).styles
        row.styles.height = 3
        await _until(pilot, lambda: preview.region.height == 12)
        # and the end of the chat isn't behind the higher dialog
        dialog = screen.query_one("#confirm-dialog")
        await _until(pilot, lambda: padding.padding.bottom == dialog.outer_size.height)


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
        area = "#elicit-preview" if consent else "#confirm-preview"
        preview = await _open(pilot, screen, area)
        help_line = screen.query_one("#confirm-help")
        height, help_height = preview.region.height, help_line.region.height
        assert help_height > 1
        await pilot.press("escape")
        await _until(pilot, lambda: help_line.region.height < help_height)
        rows = height + help_height - help_line.region.height
        await _until(pilot, lambda: preview.region.height == rows)
        assert _is_inside(preview, screen)


@pytest.mark.asyncio
async def test_preview_grows_back_when_esc_comes_at_once(tmp_path):
    app = _app(tmp_path)
    app.inline = True
    async with app.run_test(size=(80, 24)) as pilot:
        await pilot.pause()
        app.query_one("#input", ChatInput).text = "a message " * 20
        screen = ConfirmScreen(None, _command(40))
        await app.push_screen(screen)
        await pilot.press("escape")
        preview = screen.query_one("#confirm-preview")
        dialog = screen.query_one("#confirm-dialog")
        # 80% of 24 rows, less the border, title, keys and an empty line
        await _until(pilot, lambda: preview.region.height == 19 - 5)
        assert _is_inside(preview, screen)
        assert dialog.region.height == 19


@pytest.mark.asyncio
async def test_preview_keeps_its_place_when_the_message_box_grows(tmp_path):
    """Whoever reads the end of a command isn't thrown back to its start."""
    app = _app(tmp_path)
    async with app.run_test(size=(80, 30)) as pilot:
        await pilot.pause()
        screen = ConfirmScreen(None, _command(40))
        preview = await _open(pilot, screen, "#confirm-preview")
        await pilot.press("end")
        await pilot.wait_for_scheduled_animations()
        place = preview.scroll_offset.y
        height = preview.region.height
        assert place > 0
        app.query_one("#input-row").styles.height = 8
        await _until(pilot, lambda: preview.region.height < height)
        assert preview.scroll_offset.y == place
        height = preview.region.height
        await pilot.resize_terminal(80, 28)
        await _until(pilot, lambda: preview.region.height < height)
        assert preview.scroll_offset.y == place


@pytest.mark.asyncio
async def test_preview_never_jumps_while_the_window_changes(tmp_path, monkeypatch):
    """Each new size used to show the command at full height for a moment."""
    app = _app(tmp_path)
    async with app.run_test(size=(80, 30)) as pilot:
        await pilot.pause()
        screen = ConfirmScreen(None, _command(40))
        preview = await _open(pilot, screen, "#confirm-preview")
        await pilot.press("end")
        await pilot.wait_for_scheduled_animations()
        heights = [preview.outer_size.height]

        def on_resize(widget: Widget) -> None:
            if widget is preview:
                heights.append(widget.outer_size.height)

        monkeypatch.setattr(type(preview), "on_resize", on_resize, raising=False)
        for rows in (28, 26, 24):
            before = len(heights)
            await pilot.resize_terminal(80, rows)
            await _until(pilot, lambda n=before: len(heights) > n)  # type: ignore[misc]
            await _until(pilot, lambda: _is_inside(preview, screen))
        assert len(set(heights)) == 4
        assert heights == sorted(heights, reverse=True)
        assert preview.scroll_offset.y > 0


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
        preview = await _open(pilot, screen, "#elicit-preview")
        assert preview.region.height + preview.max_scroll_y == lines
        assert (preview.max_scroll_y > 0) == (lines == 40)


@pytest.mark.asyncio
@pytest.mark.parametrize("question", ["command", "urls", "consent"])
async def test_lower_edge_says_that_there_is_more(tmp_path, question):
    """`y` answers for the lines below, too, so nobody may miss that they exist."""
    screen: DialogScreen = ConfirmScreen(None, _command(40))
    if question == "urls":
        screen = UrlConfirmScreen([f"https://example.com/{i}" for i in range(40)])
    elif question == "consent":
        request = ElicitationRequest(
            type="confirmation", prompt="Go?", description=_command(40)
        )
        screen = ElicitScreen(request)
    app = _app(tmp_path)
    async with app.run_test(size=(80, 24)) as pilot:
        await pilot.pause()
        area = "#elicit-preview" if question == "consent" else "#confirm-preview"
        preview = await _open(pilot, screen, area)
        hidden = 40 - preview.region.height
        await _until(pilot, lambda: _edge(screen) == f"↓ {hidden} more lines [pgdn]")
        await pilot.press("pagedown")
        await _until(
            pilot, lambda: _edge(screen) not in ("", f"↓ {hidden} more lines [pgdn]")
        )
        await pilot.press("end")
        await _until(pilot, lambda: _edge(screen) == "")
        await pilot.press("up")
        await _until(pilot, lambda: _edge(screen) == "↓ 1 more line [pgdn]")


@pytest.mark.asyncio
async def test_lower_edge_is_silent_when_everything_is_shown(tmp_path):
    app = _app(tmp_path)
    async with app.run_test(size=(80, 24)) as pilot:
        await pilot.pause()
        screen = ConfirmScreen(None, _command(3))
        preview = await _open(pilot, screen, "#confirm-preview")
        screen._settle()
        await pilot.pause()
        assert preview.region.height == 3
        assert _edge(screen) == ""


@pytest.mark.asyncio
async def test_lower_edge_says_when_the_window_is_too_small(tmp_path):
    """Scrolling doesn't help when no line of the command fits."""
    app = _app(tmp_path)
    async with app.run_test(size=(80, 10)) as pilot:
        await pilot.pause()
        screen = ConfirmScreen(None, _command(5))
        await app.push_screen(screen)
        await _until(pilot, lambda: "window is too small" in _edge(screen))


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("rows", "edge"),
    [(24, "more lines"), (13, "the window is too small for the rest")],
)
async def test_lower_edge_of_a_list(tmp_path, rows, edge):
    """It names no key that a list ignores, and no count when no option shows."""
    app = _app(tmp_path)
    async with app.run_test(size=(80, rows)) as pilot:
        await pilot.pause()
        options = [f"option {i}" for i in range(30)]
        screen = ElicitScreen(
            ElicitationRequest(type="choice", prompt="Which?", options=options)
        )
        await app.push_screen(screen)
        await _until(pilot, lambda: _edge(screen).endswith(edge))
        await pilot.press("pagedown", "pageup")  # crashed when no option shows


def _shown(screen: DialogScreen) -> bool:
    """Every part of the dialog has at least a line inside its border."""
    dialog = screen.query_one("#confirm-dialog")
    return all(
        area.scrollable_content_region.height
        and area.region.bottom <= dialog.content_region.bottom
        for area in screen.query("#confirm-help, #elicit-input, " + screen.SCROLL_AREAS)
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("question", "text", "answers"),
    [
        (
            {"type": "choice", "prompt": "Which?", "options": list("abcde")},
            "#confirm-header",
            "#elicit-choice",
        ),
        (
            {"type": "multi_choice", "prompt": "Which?", "options": list("abcde")},
            "#confirm-header",
            "#elicit-multi",
        ),
        ({"type": "text", "prompt": "Name?"}, "#confirm-header", "#elicit-input"),
        (
            {"type": "choice", "options": list("abcde")},
            "#confirm-title",
            "#elicit-choice",
        ),
        ({"type": "confirmation"}, "#confirm-title", "#confirm-help"),
    ],
)
async def test_long_question_leaves_room_for_its_answers(
    tmp_path, question, text, answers
):
    """The answers were pushed out of the dialog, and PgDn crashed the app."""
    long = _command(30)
    key = "description" if "prompt" in question else "prompt"
    screen = ElicitScreen(ElicitationRequest(**{**question, key: long}))
    app = _app(tmp_path)
    async with app.run_test(size=(80, 24)) as pilot:
        await pilot.pause()
        await app.push_screen(screen)
        await _until(pilot, lambda: _shown(screen))
        answer = screen.query_one(answers)
        await _until(pilot, lambda: answer.max_scroll_y == 0)  # all of them
        part = screen.query_one(text).parent
        assert isinstance(part, Widget)
        assert part.region.height >= 3
        await _until(pilot, lambda: _edge(screen).endswith("more lines [pgdn]"))
        for _ in range(30):
            if part.scroll_offset.y == part.max_scroll_y:
                break
            await pilot.press("pagedown")
            await pilot.wait_for_scheduled_animations()
        assert part.scroll_offset.y == part.max_scroll_y > 0
        await _until(pilot, lambda: _edge(screen) == "")
        if isinstance(answer, OptionList):
            assert answer.highlighted == 0
            await pilot.press("down", "pagedown", "pagedown", "up", "down")
            assert answer.highlighted == 1  # one too many marks no other answer
        await pilot.press("pageup")
        await _until(pilot, lambda: part.scroll_offset.y < part.max_scroll_y)


@pytest.mark.asyncio
async def test_long_question_can_be_read_while_a_message_is_written(tmp_path):
    app = _app(tmp_path)
    async with app.run_test(size=(80, 24)) as pilot:
        await pilot.pause()
        app.query_one("#input", ChatInput).text = "a message"
        request = ElicitationRequest(
            type="choice", prompt=_command(30), options=["a", "b"]
        )
        screen = ElicitScreen(request)
        await app.push_screen(screen)
        await _until(pilot, lambda: _shown(screen))
        part = screen.query_one("#confirm-title").parent
        assert isinstance(part, Widget)
        await pilot.press("pagedown")
        await _until(pilot, lambda: part.scroll_offset.y > 0)
        assert screen.drafting
        assert not screen.answering


@pytest.mark.asyncio
async def test_long_question_comes_back_when_the_window_grows(tmp_path):
    """A part that was wholly cut off gets its rows again."""
    app = _app(tmp_path)
    async with app.run_test(size=(80, 40)) as pilot:
        await pilot.pause()
        request = ElicitationRequest(
            type="choice",
            prompt="Which?",
            description=_command(30),
            options=[f"option {i}" for i in range(10)],
        )
        screen = ElicitScreen(request)
        await app.push_screen(screen)
        await _until(pilot, lambda: _shown(screen))
        await pilot.resize_terminal(80, 8)
        await _until(pilot, lambda: "window is too small" in _edge(screen))
        await pilot.press("pagedown", "pagedown")  # crashed
        await pilot.resize_terminal(80, 24)
        await _until(pilot, lambda: _shown(screen))
        choice = screen.query_one("#elicit-choice")
        assert choice.scrollable_content_region.height >= 5


@pytest.mark.asyncio
async def test_long_header_leaves_room_for_the_command(tmp_path):
    screen = ConfirmScreen(None, _command(10))
    screen.confirmation_header = _command(20)
    app = _app(tmp_path)
    async with app.run_test(size=(80, 24)) as pilot:
        await pilot.pause()
        await app.push_screen(screen)
        await _until(pilot, lambda: _shown(screen))
        preview = screen.query_one("#confirm-preview")
        assert preview.has_focus
        assert preview.region.height >= 4


def _press_at_once(app: GptmeApp, *keys: str) -> None:
    """Press keys faster than a busy app handles them."""
    for key in keys:
        app.post_message(events.Key(key, key if len(key) == 1 else None))


@pytest.mark.asyncio
@pytest.mark.parametrize("letter", ["y", "a", "n"])
async def test_page_down_takes_back_a_letter_pressed_just_before(
    tmp_path, monkeypatch, letter
):
    """However busy the app is: this letter would run the command."""
    monkeypatch.setattr(DialogScreen, "ANSWER_DELAY", 0.5)
    app = _app(tmp_path)
    async with app.run_test(size=(80, 24)) as pilot:
        await pilot.pause()
        screen = ConfirmScreen(None, _command(40))
        preview = await _open(pilot, screen, "#confirm-preview")
        _press_at_once(app, letter, "pagedown")
        await _until(pilot, lambda: preview.scroll_offset.y > 0)
        await asyncio.sleep(screen.ANSWER_DELAY + 0.2)
        assert app.screen is screen
        assert screen._held is None
        assert not app.auto_confirm


@pytest.mark.asyncio
async def test_page_keys_keep_their_place_among_other_keys(tmp_path):
    """Enter would pick another option than the one people see marked."""
    app = _app(tmp_path)
    async with app.run_test(size=(80, 24)) as pilot:
        await pilot.pause()
        options = [f"option {i}" for i in range(30)]
        request = ElicitationRequest(type="choice", prompt="Which?", options=options)
        screen = ElicitScreen(request)
        choice = await _open(pilot, screen, "#elicit-choice")
        assert isinstance(choice, OptionList)
        _press_at_once(app, "end", "pageup")
        await _until(pilot, lambda: choice.highlighted not in (0, 29))


@pytest.mark.asyncio
@pytest.mark.parametrize("rows", [13, 16])
async def test_low_window_shows_the_header_of_a_command(tmp_path, rows):
    """Its only row was the empty one above it."""
    screen = ConfirmScreen(None, _command(12))
    screen.confirmation_header = "Destination: memory.md"
    app = _app(tmp_path)
    async with app.run_test(size=(80, rows)) as pilot:
        await pilot.pause()
        await app.push_screen(screen)
        header = screen.query_one("#confirm-header")
        part = header.parent
        assert isinstance(part, Widget)
        await _until(pilot, lambda: part.region.height > 0 and _edge(screen) != "")
        assert header.region.y == part.region.y
        dialog = screen.query_one("#confirm-dialog")
        assert header.region.bottom <= dialog.content_region.bottom


@pytest.mark.asyncio
async def test_page_down_works_at_once_after_the_window_grew(tmp_path):
    screen = ConfirmScreen(None, _command(60))
    screen.confirmation_header = _command(12)
    app = _app(tmp_path)
    async with app.run_test(size=(80, 24)) as pilot:
        await pilot.pause()
        await app.push_screen(screen)
        await _until(pilot, lambda: _shown(screen))
        header = screen.query_one("#confirm-header").parent
        assert isinstance(header, Widget)
        header.scroll_end(animate=False)
        await _until(pilot, lambda: header.scroll_offset.y > 0)
        await pilot.resize_terminal(80, 50)
        await _until(pilot, lambda: header.max_scroll_y == 0)
        await pilot.press("pagedown")
        preview = screen.query_one("#confirm-preview")
        await _until(pilot, lambda: preview.scroll_offset.y > 0)


@pytest.mark.asyncio
async def test_page_down_finds_a_header_that_went_back_to_its_start(tmp_path):
    """After a larger window it counted as read, and stayed out of reach."""
    screen = ConfirmScreen(None, _command(60))
    screen.confirmation_header = _command(12)
    app = _app(tmp_path)
    async with app.run_test(size=(80, 24)) as pilot:
        await pilot.pause()
        await app.push_screen(screen)
        await _until(pilot, lambda: _shown(screen))
        header = screen.query_one("#confirm-header").parent
        assert isinstance(header, Widget)
        header.scroll_end(animate=False)
        await _until(pilot, lambda: header.scroll_offset.y > 0)
        await pilot.resize_terminal(80, 50)
        await _until(pilot, lambda: header.max_scroll_y == 0)
        await pilot.resize_terminal(80, 24)
        await _until(pilot, lambda: header.max_scroll_y > 0 and _shown(screen))
        assert header.scroll_offset.y == 0
        await pilot.press("pagedown")
        await _until(pilot, lambda: header.scroll_offset.y > 0)
