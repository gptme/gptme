"""Tickets that let one sandboxed preview page load itself.

A preview document runs in an opaque origin, so its browser sends no auth cookie
with the scripts, styles and WebSockets the page asks for, and a WebSocket comes
with ``Origin: null``, which any site can produce. The web UI therefore asks for a
ticket and puts it in the path of the page; relative URLs then carry it.

A ticket opens one port of the preview proxy and nothing else. It can be used many
times, because a page loads many files and may reconnect, and cannot ask for a new one.
"""

from __future__ import annotations

import secrets
import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass
from typing import TYPE_CHECKING

from ..util.url_redaction import PREVIEW_TICKET_PREFIX

if TYPE_CHECKING:
    from collections.abc import Iterator

# A ticket ends this long after its last use, and never outlives the maximum.
TICKET_IDLE_SECONDS = 10 * 60
TICKET_MAX_SECONDS = 8 * 60 * 60
# Beyond this the longest unused ticket makes room, so that asking in a loop cannot
# fill the memory. One with an open connection stays: its page may reconnect.
MAX_TICKETS = 256


@dataclass
class _Ticket:
    port: int
    created: float
    last_used: float
    in_use: int = 0

    def expired(self, now: float) -> bool:
        if now - self.created >= TICKET_MAX_SECONDS:
            return True
        return not self.in_use and now - self.last_used >= TICKET_IDLE_SECONDS


class PreviewTickets:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._tickets: dict[str, _Ticket] = {}

    def issue(self, port: int) -> str:
        """Return a new ticket for *port*."""
        ticket = PREVIEW_TICKET_PREFIX + secrets.token_urlsafe(24)
        now = time.monotonic()
        with self._lock:
            for key in [k for k, t in self._tickets.items() if t.expired(now)]:
                del self._tickets[key]
            unused = [k for k, t in self._tickets.items() if not t.in_use]
            if len(self._tickets) >= MAX_TICKETS and unused:
                del self._tickets[min(unused, key=lambda k: self._tickets[k].last_used)]
            self._tickets[ticket] = _Ticket(port, created=now, last_used=now)
        return ticket

    @contextmanager
    def use(self, ticket: str, port: int) -> Iterator[bool]:
        """Yield whether *ticket* opens *port*; it does not idle out meanwhile."""
        with self._lock:
            entry = self._tickets.get(ticket)
            now = time.monotonic()
            if entry is not None and (entry.port != port or entry.expired(now)):
                entry = None
            if entry is not None:
                entry.in_use += 1
                entry.last_used = now
        try:
            yield entry is not None
        finally:
            if entry is not None:
                with self._lock:
                    entry.in_use -= 1
                    entry.last_used = time.monotonic()


preview_tickets = PreviewTickets()
