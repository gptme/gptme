"""Helper for tests that open the TUI's work overview."""

import asyncio

from textual.pilot import Pilot

from gptme.tui.app import WorkOverviewScreen


async def overview_loaded(pilot: Pilot) -> None:
    """Wait until the overview on screen shows its rows instead of "Loading…".

    It reads them in a thread, and ``pilot.pause()`` doesn't wait for threads.
    """
    async with asyncio.timeout(20):
        while True:
            await pilot.pause()
            screen = pilot.app.screen
            if isinstance(screen, WorkOverviewScreen) and screen._loaded:
                break
            await asyncio.sleep(0.01)
    await pilot.pause()  # lay out the rows
