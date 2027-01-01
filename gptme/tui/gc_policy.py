"""Keep full garbage collections out of a running turn in the TUI.

A long conversation holds hundreds of thousands of objects. One full collection
scans all of them and stops every thread for 0.4 to 0.6 s; while a reply streams,
one runs every two to three seconds and typed keys wait for it (gptme/gptme#7857).

While a turn runs, young generations still collect as usual but the full
collection is pushed out of reach. One full collection runs once the turn is over
and nobody has typed for ``IDLE_SECONDS``.
"""

from __future__ import annotations

import gc
import time
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Callable

# Young generations are collected as usual; the oldest one effectively never.
TURN_THRESHOLD2 = 1_000_000
IDLE_SECONDS = 3.0


class TurnGC:
    """Defer the oldest-generation collection while a turn runs."""

    def __init__(
        self,
        *,
        idle: float = IDLE_SECONDS,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.idle = idle
        self._clock = clock
        self._saved: tuple[int, int, int] | None = None
        self._pending = False
        self._last_input: float | None = None

    @property
    def deferring(self) -> bool:
        return self._saved is not None

    def note_input(self) -> None:
        self._last_input = self._clock()

    def turn_started(self) -> None:
        self._pending = False
        if self._saved is not None or not gc.isenabled():
            return
        current = gc.get_threshold()
        self._saved = current
        gc.set_threshold(current[0], current[1], max(current[2], TURN_THRESHOLD2))

    def turn_ended(self) -> None:
        """Restore the thresholds; a full collection is now owed."""
        if self._saved is not None:
            gc.set_threshold(*self._saved)
            self._saved = None
            self._pending = True

    def collect_if_idle(self) -> float | None:
        """Run the owed collection if the user has been idle.

        Returns None when nothing is owed or the collection ran, else the
        seconds to wait before asking again.
        """
        if not self._pending:
            return None
        if self._saved is not None:
            # A new turn began in the meantime: it takes over.
            return None
        last = self._last_input
        wait = self.idle - (self._clock() - last) if last is not None else 0.0
        if wait > 0:
            return wait
        self._pending = False
        gc.collect()
        return None

    def close(self) -> None:
        self._pending = False
        self.turn_ended()
        self._pending = False
