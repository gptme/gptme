"""In a long chat only the messages near the view are laid out again at each
change, and nothing else about the chat is different for it."""

from pathlib import Path

import pytest

pytest.importorskip("textual")

from textual.widgets._collapsible import CollapsibleTitle

from gptme.logmanager import LogManager
from gptme.message import Message
from gptme.tui.app import (
    AssistantMessage,
    ChatMarkdown,
    ChatScroll,
    GptmeApp,
    UserMessage,
)

ROUNDS = 25


def _app(tmp_path: Path) -> GptmeApp:
    log: list[Message] = []
    for i in range(ROUNDS):
        log += [
            Message("user", f"question {i}"),
            Message(
                "assistant",
                f"## Answer {i}\n\nSome text.\n\n- one\n- two\n\n"
                f"| a | b |\n|---|---|\n| {i} | x |\n\n```shell\necho {i}\n```",
            ),
            Message("system", f"Ran command\n```stdout\n{i}\nmore\n```"),
        ]
    manager = LogManager(log, logdir=tmp_path / "conv", lock=False)
    return GptmeApp(manager, workspace=tmp_path)


def _frame(app: GptmeApp) -> list[str]:
    return [strip.text for strip in app.screen._compositor.render_strips()]


async def _settled(app: GptmeApp, pilot) -> ChatScroll:
    await app.wait_rendered()
    await pilot.pause()
    return app.query_one("#chat", ChatScroll)


async def _frames(tmp_path: Path) -> tuple[list[list[str]], int]:
    """What is on screen all the way up, then back down with a new message and
    in a wider window; and the most widgets a layout had."""
    app = _app(tmp_path)
    frames = []
    widgets = 0
    async with app.run_test(size=(80, 24)) as pilot:
        chat = await _settled(app, pilot)
        assert chat.is_anchored
        frames.append(_frame(app))
        for y in [*range(int(chat.max_scroll_y), 0, -17), 0]:
            chat.scroll_to(y=y, animate=False, immediate=True)
            await pilot.pause()
            frames.append(_frame(app))  # as scrolled, without a new layout
            app.screen.refresh(layout=True)
            await pilot.pause()
            widgets = max(widgets, len(app.screen._compositor.full_map))
            frames.append(_frame(app))
        for jump in (chat.scroll_end, chat.scroll_home):
            jump(animate=False, immediate=True)
            await pilot.pause()
            frames.append(_frame(app))
        app._show_message(Message("user", "a new one"))
        await _settled(app, pilot)
        frames.append(_frame(app))
        await pilot.resize_terminal(100, 30)
        await pilot.pause()
        frames.append(_frame(app))
        chat.scroll_end(animate=False, immediate=True)
        await pilot.pause()
        frames.append(_frame(app))
    return frames, widgets


@pytest.mark.asyncio
async def test_looks_the_same_with_far_fewer_widgets(tmp_path, monkeypatch):
    frames, widgets = await _frames(tmp_path / "near")
    monkeypatch.setattr(ChatScroll, "_place_all", True)
    expected, all_widgets = await _frames(tmp_path / "all")
    assert len(frames) > 10
    assert "question 0" in "\n".join(expected[-4])
    assert "a new one" in "\n".join(expected[-1])
    assert frames == expected
    assert widgets < all_widgets / 3


@pytest.mark.asyncio
async def test_a_message_out_of_view_can_be_found_and_scrolled_to(tmp_path):
    app = _app(tmp_path)
    async with app.run_test(size=(80, 24)) as pilot:
        chat = await _settled(app, pilot)
        first = app.query(AssistantMessage).first()
        assert chat.leaves_out(first)
        height = first.region.height
        assert height > 5
        assert first.region.bottom < 0
        first.scroll_visible(animate=False, immediate=True, top=True)
        await pilot.pause()
        assert not chat.leaves_out(first)
        assert first.region.height == height
        assert "Answer 0" in "\n".join(_frame(app))


@pytest.mark.asyncio
async def test_what_is_hidden_in_a_message_out_of_view_is_not_found(tmp_path):
    app = _app(tmp_path)
    async with app.run_test(size=(80, 24)) as pilot:
        chat = await _settled(app, pilot)
        first = app.query(AssistantMessage).first()
        text, call = first.query_one(ChatMarkdown), first.query_one(CollapsibleTitle)
        assert text.region
        text.display = False
        await pilot.pause()
        assert chat.leaves_out(first)
        assert call.region
        assert not text.region


@pytest.mark.asyncio
async def test_focus_stays_on_a_title_that_a_long_message_pushes_away(tmp_path):
    app = _app(tmp_path)
    async with app.run_test(size=(80, 24)) as pilot:
        chat = await _settled(app, pilot)
        title = app.query(CollapsibleTitle).last()
        title.focus(scroll_visible=False)
        await pilot.pause()
        assert title.region.y > 0
        height = chat.max_scroll_y
        app._show_message(Message("user", "line\n" * 100))
        while chat.max_scroll_y < height + 100:
            await pilot.pause()
        assert title.region.bottom < -24
        assert app.focused is title


@pytest.mark.asyncio
async def test_a_selection_past_the_view_is_copied_in_order(tmp_path):
    app = _app(tmp_path)
    async with app.run_test(size=(80, 24)) as pilot:
        await _settled(app, pilot)
        app.query_one("#chat", ChatScroll).text_select_all()
        text = app.screen.get_selected_text() or ""
        places = [text.find(f"Answer {i}\n") for i in range(ROUNDS)]
        assert -1 not in places
        assert places == sorted(places)
        assert len(app.query(UserMessage)) == ROUNDS
