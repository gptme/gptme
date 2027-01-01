"""Keep full garbage collections out of a running turn in the TUI.

A long conversation holds hundreds of thousands of objects. One full collection
scans all of them and stops every thread for 0.4 to 0.6 s; early in a streamed
reply these can run every few seconds and typed keys wait (gptme/gptme#7857).

While a turn runs, young generations still collect as usual but the full
collection is pushed out of reach. One full collection runs once the turn is over
and nobody has typed for ``IDLE_SECONDS``. After ``MAX_DEFER_SECONDS``, collect
at the next turn boundary (or idle check), even if input continues. A single
long-running turn is never interrupted by this deadline.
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
MAX_DEFER_SECONDS = 5 * 60.0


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
        self._active = False
        self._owed_since: float | None = None
        self._last_input: float | None = None

    @property
    def deferring(self) -> bool:
        return self._active

    def note_input(self) -> None:
        self._last_input = self._clock()

    def turn_started(self) -> None:
        self._active = gc.isenabled()
        if self._saved is not None or not self._active:
            return
        current = gc.get_threshold()
        self._saved = current
        self._owed_since = self._clock()
        gc.set_threshold(current[0], current[1], max(current[2], TURN_THRESHOLD2))

    def turn_ended(self) -> None:
        """Keep thresholds raised until idle; collect at an overdue boundary."""
        self._active = False
        if self._owed_since is not None and self._remaining() <= 0:
            self._collect()

    def _remaining(self) -> float:
        assert self._owed_since is not None
        return MAX_DEFER_SECONDS - (self._clock() - self._owed_since)

    def _restore(self) -> None:
        if self._saved is not None:
            gc.set_threshold(*self._saved)
            self._saved = None
        self._owed_since = None

    def _collect(self) -> None:
        # Respect an embedder disabling the collector after the turn started.
        if gc.isenabled():
            gc.collect()
        # Restore only after collection resets the counters. Restoring at turn
        # end lets Python collect immediately, bypassing our input-idle check.
        self._restore()

    def collect_if_idle(self) -> float | None:
        """Collect when input is idle or the deferral deadline has expired.

        Return seconds until the next check, or None if nothing is owed or a
        turn is running. That turn's end schedules the next check.
        """
        if self._owed_since is None or self._active:
            return None
        last = self._last_input
        wait = self.idle - (self._clock() - last) if last is not None else 0.0
        wait = min(wait, self._remaining())
        if wait > 0:
            return wait
        self._collect()
        return None

    def close(self) -> None:
        self._active = False
        self._restore()
