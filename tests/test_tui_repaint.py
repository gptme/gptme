"""Keep this portable across revisions: copy outside the tree for git bisect run python -m pytest."""

from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("textual")
from gptme.logmanager import LogManager
from gptme.message import Message
from gptme.tui.app import GptmeApp


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "prefix", ["<think>plan", '<think>plan</think>\n@save(id): {"content":"draft']
)
async def test_hidden_tokens_do_not_repaint_chat(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, prefix: str
) -> None:
    """Measure damage sent to display, not widget identity or just the final frame."""
    history = [Message("user", f"anchor{i}") for i in range(32)]
    app = GptmeApp(
        LogManager(history, logdir=tmp_path / "chat", lock=False), workspace=tmp_path
    )
    app.show_thinking = False
    app._statusline_cmd = None  # no external status command when run outside tests/
    async with app.run_test(size=(85, 32)) as pilot:
        await app.wait_rendered()
        app._begin_stream()
        await app.wait_rendered()
        app._on_stream_token(prefix)
        await pilot.pause()
        await pilot.wait_for_scheduled_animations()
        await pilot.pause()
        chat = app.query_one("#chat").region
        painted: list[int] = []
        display = app._display

        def record(screen: Any, update: Any) -> None:
            display(screen, update)
            if update is None or app._batch_count or screen is not app.screen:
                return
            # Ignore scrollbar-only damage and status/cursor updates outside chat.
            spans = getattr(update, "spans", [(y, 0, 85) for y in range(32)])
            painted.extend(
                y
                for y, left, right in spans
                if chat.y <= y < chat.bottom
                and left < chat.right - 1
                and right > chat.x
            )

        monkeypatch.setattr(app, "_display", record)
        for chunk in (" more", " hidden", " text"):
            app._on_stream_token(chunk)
            await pilot.pause()
        assert not painted, f"unchanged chat rows redrawn: {painted}"
        # Positive control: a changed count or a newly supplied path must paint.
        app._on_stream_token(
            "\nnext" if prefix.endswith("plan") else '", "path":"note.txt"}'
        )
        await pilot.pause()
        assert painted
