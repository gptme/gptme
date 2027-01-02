"""Streamed prose: only its unfinished end is rendered again (gptme/gptme#7857)."""

import pytest

pytest.importorskip("textual")

from textual.app import App, ComposeResult
from textual.containers import Vertical, VerticalScroll
from textual.widgets.markdown import MarkdownBlock

from gptme.tui.app import ChatMarkdown, GptmeApp, StreamProse

# Every kind of block next to different neighbours, and lines that change their
# meaning while they come in ("*" and "**not a list**", a table, a setext header)
TEXT = """Intro line.

## Plan

- a
- b

  more b
- c

Text after
over two lines

```python
x = 1

y = 2
```

### Next

#### Deeper

1. one
2. two

> quote
> more

| a | b |
|---|---|
| 1 | 2 |
| 3 | 4 |

---

last **bold**
* x
**not a list** end

Setext
------

fin"""


class ProseApp(App):
    CSS = GptmeApp.CSS

    def compose(self) -> ComposeResult:
        yield VerticalScroll(Vertical(id="message", classes="message assistant"))

    def __init__(self) -> None:
        super().__init__()
        self._render_tasks: set = set()

    async def rendered(self, pilot) -> None:
        while self._render_tasks:
            await next(iter(self._render_tasks))
            await pilot.pause()
        await pilot.pause()

    def rows(self) -> list[str]:
        region = self.query_one("#message").region
        strips = self.screen._compositor.render_strips()
        return [s.text.rstrip() for s in strips[region.y : region.bottom]]


def links(markdown: ChatMarkdown) -> list[str]:
    """The styled parts of each block, link addresses included."""
    return [
        str(block._content.spans)
        for block in markdown.children
        if isinstance(block, MarkdownBlock)
    ]


async def stream(app: ProseApp, pilot, text: str, step: int) -> StreamProse:
    prose = StreamProse(text[:step].strip())
    await app.query_one("#message").mount(prose)
    await app.rendered(pilot)
    for end in range(2 * step, len(text) + step, step):
        prose.set_text(text[:end].strip())
        await app.rendered(pilot)
    return prose


@pytest.mark.asyncio
@pytest.mark.parametrize("step", [7, 23, 60, 200])
async def test_streamed_text_looks_like_the_finished_message(step):
    app = ProseApp()
    async with app.run_test(size=(90, 90)) as pilot:
        whole = ChatMarkdown(TEXT)
        await app.query_one("#message").mount(whole)
        await whole.rendered.wait()
        await pilot.pause()
        want = app.rows()
        await whole.remove()

        prose = await stream(app, pilot, TEXT, step)
        assert prose.text == TEXT
        assert app.rows() == want


@pytest.mark.asyncio
@pytest.mark.parametrize("step", [7, 23, 200])
async def test_link_address_defined_in_a_finished_block(step):
    text = """Intro.

[1]: https://example.com/a

See [docs][1].

Again [the docs][1], and [new][2].

[2]: https://example.com/b

[1]: https://example.com/not-this-one

Then [both][1] of [them][2].

More"""
    app = ProseApp()
    async with app.run_test(size=(90, 90)) as pilot:
        whole = ChatMarkdown(text)
        await app.query_one("#message").mount(whole)
        await whole.rendered.wait()
        await pilot.pause()
        want = app.rows()
        addresses = links(whole)
        await whole.remove()

        prose = await stream(app, pilot, text, step)
        # "[new][2]" is the one link whose address comes after its own block
        got = [row.replace("[new][2]", "new") for row in app.rows()]
        assert got == want
        assert [a for md in prose.query(ChatMarkdown) for a in links(md)][-2:] == (
            addresses[-2:]
        )


@pytest.mark.asyncio
async def test_finished_blocks_are_not_rendered_again():
    """Rendering a long answer from its start at each update blocks typing."""
    app = ProseApp()
    async with app.run_test(size=(90, 90)) as pilot:
        first = "First paragraph.\n\nSecond paragraph.\n\nThird"
        prose = await stream(app, pilot, first, len(first))
        block = prose.query_one(ChatMarkdown).children[0]
        prose.set_text(first + " paragraph.\n\nFourth")
        await app.rendered(pilot)
        assert block.is_attached
        assert "Fourth" in "\n".join(app.rows())


@pytest.mark.asyncio
async def test_text_that_is_not_a_continuation_starts_over():
    app = ProseApp()
    async with app.run_test(size=(90, 90)) as pilot:
        prose = await stream(app, pilot, TEXT, 60)
        prose.set_text("Something else.\n\nEntirely.")
        await app.rendered(pilot)
        rows = [row.strip(" ┃▌█") for row in app.rows()]
        assert [row for row in rows if row] == ["Something else.", "Entirely."]


@pytest.mark.asyncio
async def test_tags_are_shown_while_streaming():
    text = "Replace <name> with yours.\n\n<Button>\n\nUse Vec<String> here"
    app = ProseApp()
    async with app.run_test(size=(90, 20)) as pilot:
        await stream(app, pilot, text, 7)
        shown = "\n".join(app.rows())
    assert all(part in shown for part in text.split("\n\n")), shown
