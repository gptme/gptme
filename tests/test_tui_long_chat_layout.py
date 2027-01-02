"""In a long chat only the messages near the view are laid out again at each
change, and nothing else about the chat is different for it."""

import asyncio
from collections import Counter
from itertools import pairwise
from pathlib import Path
from typing import TYPE_CHECKING

import pytest

pytest.importorskip("textual")

from textual.app import App, ComposeResult
from textual.containers import Vertical
from textual.css.stylesheet import Stylesheet
from textual.widgets._collapsible import CollapsibleTitle
from textual.widgets._markdown import MarkdownHeader
from textual.widgets.markdown import MarkdownBlock

from gptme.logmanager import LogManager
from gptme.message import Message
from gptme.tui.app import (
    MARKDOWN_PIECE,
    AssistantMessage,
    ChatMarkdown,
    ChatScroll,
    GptmeApp,
    UserMessage,
    _stage,
)

if TYPE_CHECKING:
    from textual.dom import DOMNode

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


RICH_MARKDOWN = """# Title

Text

## Section

- one

  more of one
- two
  1. nested

     # heading in an item

> quoted
>
> # heading in a quote

```python
x = 1
```

| a | b |
|---|---|
| 1 | 2 |

Last
"""


class _MarkdownApp(App):
    CSS = GptmeApp.CSS

    def __init__(self, text: str) -> None:
        super().__init__()
        self.markdown = ChatMarkdown(text)

    def compose(self) -> ComposeResult:
        with Vertical(classes="message"):
            yield self.markdown


@pytest.mark.asyncio
async def test_blocks_are_styled_once(monkeypatch):
    """A message's blocks aren't all styled again for each one that is added."""
    styled: Counter[DOMNode] = Counter()
    apply = Stylesheet.apply

    def count(self, node, **kwargs):
        styled[node] += 1
        return apply(self, node, **kwargs)

    monkeypatch.setattr(Stylesheet, "apply", count)
    app = _MarkdownApp("")
    async with app.run_test() as pilot:
        await pilot.pause()
        markdown = ChatMarkdown(
            "\n\n".join(f"- item {n}\n\npara {n}" for n in range(40))
        )
        await app.query_one(Vertical).mount(markdown)
        await markdown.rendered.wait()
        await pilot.pause()
        blocks = list(markdown.query(MarkdownBlock))
        assert len(blocks) == 120
        assert {styled[block] for block in blocks} == {1}


@pytest.mark.asyncio
async def test_long_message_mounts_in_pieces():
    """Keys and frames get their turn while a long message is mounted."""
    app = _MarkdownApp("")
    async with app.run_test() as pilot:
        await pilot.pause()
        markdown = ChatMarkdown("\n\n".join(f"para {n}" for n in range(200)))
        message = Vertical(markdown, classes="message")
        _stage(message)
        seen = [0]

        async def watch() -> None:
            while not markdown.rendered.is_set():
                seen.append(len(markdown.children))
                assert not app._batch_count  # Hidden pieces must not hold up frames.
                await asyncio.sleep(0)

        watcher = asyncio.create_task(watch())
        await app.mount(message)
        await asyncio.wait_for(watcher, 20)
        assert len(markdown.children) == 200
        steps = [after - before for before, after in pairwise(seen)]
        assert max(steps) <= MARKDOWN_PIECE


@pytest.mark.asyncio
@pytest.mark.parametrize("group_turns", [False, True])
async def test_history_never_draws_partial_markdown(tmp_path, monkeypatch, group_turns):
    """Startup and rebuilds mount visible messages, unlike live stream swaps."""
    text = "\n\n".join(f"para {n}" for n in range(60))
    log = LogManager(
        [
            Message("user", "Show a long answer"),
            Message("assistant", text),
            Message("assistant", text),
        ],
        logdir=tmp_path / "history",
        lock=False,
    )
    app = GptmeApp(log, workspace=tmp_path)
    app.group_turns = group_turns
    partial: list[int] = []
    mounted: list[int] = []
    mount_all = ChatMarkdown.mount_all

    async def observe(self, widgets, **kwargs):
        await mount_all(self, widgets, **kwargs)
        count = len(self.children)
        if self._markdown.startswith("para 0"):
            mounted.append(count)
            if (
                0 < count < 60
                and all(node.display for node in self.ancestors_with_self)
                and not app._batch_count
            ):
                partial.append(count)

    monkeypatch.setattr(ChatMarkdown, "mount_all", observe)
    async with app.run_test(size=(80, 24)) as pilot:
        await _settled(app, pilot)
        assert mounted and max(mounted) == 60
        assert not partial, f"Startup could draw partial blocks: {partial}"
        mounted.clear()
        app._rebuild_chat()
        await _settled(app, pilot)
        assert mounted and max(mounted) == 60
        assert not partial, f"Rebuild could draw partial blocks: {partial}"


@pytest.mark.asyncio
async def test_first_and_last_block_have_no_outer_space():
    """No blank line above a heading that comes first, and none below the block
    that comes last, in the message or in a list item or quote."""
    app = _MarkdownApp(RICH_MARKDOWN)
    async with app.run_test() as pilot:
        await app.markdown.rendered.wait()
        await pilot.pause()
        blocks = list(app.markdown.query(MarkdownBlock))
        assert len(blocks) > 12
        for block in blocks:
            assert block.parent is not None
            siblings = list(block.parent.children)
            if block is siblings[-1]:
                assert block.styles.margin.bottom == 0, block
            if isinstance(block, MarkdownHeader) and block.parent is app.markdown:
                first = block is siblings[0]
                assert block.styles.margin.top == (0 if first else 1), block
        # and the space between two blocks is still there
        assert app.markdown.children[1].styles.margin.bottom == 1


@pytest.mark.asyncio
async def test_second_update_before_the_first_is_rendered():
    app = _MarkdownApp("")
    async with app.run_test() as pilot:
        await pilot.pause()
        markdown = app.markdown
        first, second = (
            markdown.update("# old\n\ntext"),
            markdown.update("# new"),
        )
        await first
        await second
        assert len(markdown.children) == 1
        assert markdown.source == "# new"
        assert [title for _, title, _ in markdown.table_of_contents] == ["new"]
