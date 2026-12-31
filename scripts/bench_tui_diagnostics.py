"""Timing-only hooks for the disposable benchmark TUI, never a normal session.

All timestamps use monotonic seconds, shared with the external PTY driver. No
payloads, status text, message text or keystrokes are written to the trace.
"""

from __future__ import annotations

import argparse
import json
import sys
import threading
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from collections.abc import Callable

    from rich.console import RenderableType
    from textual.screen import Screen


def install(path: Path, scroll: bool = False) -> None:
    from textual.containers import VerticalScroll

    from gptme.tui.app import GptmeApp

    trace = path.open("a", encoding="utf-8", buffering=1)
    lock = threading.Lock()

    def record(event: str, **numbers: float) -> None:
        with lock:
            trace.write(
                json.dumps({"event": event, "at": time.monotonic(), **numbers}) + "\n"
            )

    scroll_inputs = 0
    if scroll:
        # Count wheel inputs actually applied to the chat viewport. A single
        # frame can render several inputs, so movement is not a one-to-one ack.
        def wheel(method: Callable[..., bool]) -> Callable[..., bool]:
            def counted(self: VerticalScroll, *args: Any, **kwargs: Any) -> bool:
                nonlocal scroll_inputs
                moved = method(self, *args, **kwargs)
                if self.id == "chat" and moved:
                    scroll_inputs += 1
                return moved

            return counted

        for name in ("_scroll_up_for_pointer", "_scroll_down_for_pointer"):
            setattr(VerticalScroll, name, wheel(getattr(VerticalScroll, name)))

    mounted = GptmeApp.on_mount

    async def on_mount(self: GptmeApp) -> None:
        await mounted(self)
        last = time.monotonic()

        def heartbeat() -> None:
            nonlocal last
            now = time.monotonic()
            record("loop", gap_ms=max(0, now - last - 0.05) * 1000)
            last = now

        self.set_interval(0.05, heartbeat)
        if scroll:
            self.action_toggle_details()

            def center() -> None:
                chat = self.query_one("#chat", VerticalScroll)
                chat.release_anchor()
                chat.scroll_to(y=chat.max_scroll_y / 2, animate=False, immediate=True)

            self.set_timer(1, center)

    displayed = GptmeApp._display
    frame_number = 0

    def display(
        self: GptmeApp, screen: Screen, renderable: RenderableType | None
    ) -> None:
        nonlocal frame_number
        # post_display_hook also runs when a refresh is skipped (None/batch).
        # Only mark a real frame submitted to the terminal driver.
        driver = self._driver
        writes_frame = (
            renderable is not None
            and not self._batch_count
            and self._running
            and not self._closed
            and not self.is_headless
            and driver is not None
        )
        displayed(self, screen, renderable)
        if writes_frame and driver is not None:
            chat = self.query_one("#chat", VerticalScroll)
            frame_number += 1
            record(
                "redraw",
                frame=frame_number,
                scroll_y=chat.scroll_y,
                max_scroll_y=chat.max_scroll_y,
                scroll_inputs=scroll_inputs,
            )
            # Textual's Linux writer is asynchronous and flush() is a no-op.
            # Queue an invisible marker AFTER the frame through the same FIFO;
            # the parent measures receipt at the PTY, not submission here.
            driver.write(
                f"\x1b]777;gptme-bench;{frame_number};{chat.scroll_y};{chat.max_scroll_y};{scroll_inputs}\x07"
            )

    GptmeApp.on_mount = on_mount  # type: ignore[method-assign]
    GptmeApp._display = display  # type: ignore[method-assign, assignment]

    import gptme.tui.app as app_module

    original_command = app_module.run_statusline

    def run_statusline(command: str, payload: dict, cwd: Path) -> str | None:
        record("statusline_command:start")
        try:
            return original_command(command, payload, cwd)
        finally:
            # Before call_from_thread: don't attribute UI callback waiting to
            # the command's runtime.
            record("statusline_command:end")

    app_module.run_statusline = run_statusline

    # Include preparation (before build_payload), worker execution, callback and
    # display separately: a quick worker doesn't exonerate the UI callback.
    for name in (
        "_update_status",
        "_request_statusline",
        "_statusline_worker",
        "_show_statusline",
    ):
        original = getattr(GptmeApp, name)

        def wrap(method: Callable[..., Any], label: str) -> Callable[..., Any]:
            def timed(self: GptmeApp, *args: Any, **kwargs: Any) -> Any:
                record(label + ":start")
                try:
                    return method(self, *args, **kwargs)
                finally:
                    record(label + ":end")

            return timed

        setattr(GptmeApp, name, wrap(original, name))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--trace", type=Path, required=True)
    parser.add_argument("--scroll", action="store_true")
    args, rest = parser.parse_known_args()
    install(args.trace, args.scroll)
    sys.argv = ["gptme-tui", *rest]
    from gptme.tui.main import main as tui_main

    tui_main()


if __name__ == "__main__":
    main()
