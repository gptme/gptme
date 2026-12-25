"""A conversation list that is read only as far as somebody looks at it.

Which conversations are the newest is known from the file times alone, so the
first page of a long list does not need the other conversations opened. The
listing keeps what it has read; the next page continues from there.
"""

import threading
import time
from collections.abc import Callable, Iterable, Iterator
from itertools import islice, pairwise
from pathlib import Path

from ..logmanager import ConversationMeta

# Conversations read in one go. Requests that share a listing take turns
# between batches, so a request for one page does not wait for a full read.
_BATCH = 50


def _newest_first(conv: ConversationMeta) -> tuple[float, str]:
    return (conv.modified, conv.id)


class ConversationListing:
    """Conversations of one logs dir, newest first, read on demand."""

    def __init__(
        self, logs_dir: Path, scan: Callable[[], Iterable[ConversationMeta]]
    ) -> None:
        self.logs_dir = logs_dir
        self.started = time.monotonic()
        self._scan = scan  # must yield newest first
        self._rest: Iterator[ConversationMeta] | None = None
        self._conversations: list[ConversationMeta] = []
        self._complete = False
        self._finishing = False
        self._read_lock = threading.Lock()  # held while files are read
        self._list_lock = threading.Lock()  # guards the list, never held for I/O

    def snapshot(self) -> tuple[list[ConversationMeta], bool]:
        """What has been read so far, and whether that is everything."""
        with self._list_lock:
            return self._conversations, self._complete

    def read(
        self, missing: Callable[[list[ConversationMeta]], int]
    ) -> tuple[list[ConversationMeta], bool]:
        """Read on until ``missing`` is 0 for the list, or all is read.

        ``missing`` says how many more conversations the caller needs at least.
        """
        while True:
            conversations, complete = self.snapshot()
            if complete or missing(conversations) <= 0:
                return conversations, complete
            with self._read_lock:
                # Another request may have read on while this one waited.
                conversations, complete = self.snapshot()
                n = missing(conversations)
                if not complete and n > 0:
                    self._read_batch(min(n, _BATCH))
            if n > _BATCH:
                # Locks are not fair: without a pause this thread would take it
                # again before one that waits for a single page wakes up.
                time.sleep(0.001)

    def claim_finish(self) -> bool:
        """True if nobody else is about to read the list to its end."""
        with self._list_lock:
            claimed, self._finishing = not self._finishing, True
            return claimed

    def release_finish(self) -> None:
        with self._list_lock:
            self._finishing = False

    def _read_batch(self, n: int) -> None:
        try:
            if self._rest is None:
                self._rest = iter(self._scan())
            batch = list(islice(self._rest, n))
        except BaseException:
            # A generator that raised only ever reports its end afterwards,
            # which would pass for a complete list. Start over next time.
            with self._list_lock:
                self._rest = None
                self._conversations = []
            raise
        with self._list_lock:
            keys = [_newest_first(c) for c in self._conversations[-1:] + batch]
            # A new list each time: callers hold on to the ones they were given.
            self._conversations = self._conversations + batch
            if any(newer < older for newer, older in pairwise(keys)):
                # Written to between the listing of the files and the reading.
                self._conversations.sort(key=_newest_first, reverse=True)
            self._complete = len(batch) < n

    def replace(self, old: ConversationMeta, new: ConversationMeta) -> bool:
        """Swap one entry; False if ``old`` is no longer in the list."""
        with self._list_lock:
            if not any(c is old for c in self._conversations):
                return False
            self._conversations = sorted(
                (new if c is old else c for c in self._conversations),
                key=_newest_first,
                reverse=True,
            )
            return True
