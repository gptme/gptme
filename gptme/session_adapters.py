"""Harness adapters: list, read and message sessions of other agent harnesses.

``chats peers``/``read``/``send``, the ``chats`` tool (``list_peers``,
``read_chat``, ``send_peer_message``) and gptme-server's external-session steer
route all resolve non-gptme sessions through this registry. gptme's own
conversations stay on the built-in path in ``peers.py``; core ships no
adapters for other harnesses. Plugins add them through the entry-point group
``gptme.session_adapters``: each entry point loads either an adapter object or
a zero-argument callable returning one.

An adapter is any object with:

- ``harness``: the runtime key used by ``workspace_agents`` (e.g. ``"claude-code"``).
- ``list_peers(agents) -> list[dict]``: the harness's **live** sessions. The
  adapter checks liveness itself (e.g. against the harness's own registry and
  running PIDs). ``agents`` is an optional hint, the processes ``scan_agents``
  found when the caller already has them; it may be empty, and an adapter must
  not treat an empty list as "nothing running". Each dict needs
  ``conversation_id`` (the peer id, ``"<harness>:<session id>"``),
  ``runtime``, ``pid`` and ``addressable``, and may add ``name``, ``cwd``,
  ``status`` (``"busy"``/``"idle"``), ``transcript_path``, ``tmux_pane``...
- ``send(session_id, message, *, sender) -> dict``: queue a message. Returns a
  receipt with ``status`` ("queued") and ``message_id``. Must not interrupt a
  turn or answer an approval prompt.
- ``read(session_id, limit) -> list[dict]`` (optional): recent messages as
  ``{"role", "content", "timestamp"}``.
- ``session_for_transcript(path) -> str | None`` (optional): the live session
  that owns a transcript file (used by the server's steer route).

Callers resolve a target once, with ``resolve(peer_id)`` or
``peer_for_transcript(path)``, and use the returned ``ExternalPeer``.

Peer ids are namespaced (``claude-code:5f1c...``). Colons are legal in gptme
conversation names, so an existing local conversation with the same name takes
precedence over an adapter id. Receipts mean queued, not read or acted on.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from functools import lru_cache
from importlib.metadata import entry_points
from typing import Any, Protocol

logger = logging.getLogger(__name__)

ENTRY_POINT_GROUP = "gptme.session_adapters"


class SessionAdapter(Protocol):
    harness: str

    def list_peers(self, agents: list[Any]) -> list[dict[str, Any]]: ...

    def send(
        self, session_id: str, message: str, *, sender: str | None
    ) -> dict[str, Any]: ...


@lru_cache(maxsize=1)
def get_adapters() -> dict[str, SessionAdapter]:
    """Installed adapters by harness. A broken plugin is logged and skipped."""
    adapters: dict[str, SessionAdapter] = {}
    for ep in entry_points(group=ENTRY_POINT_GROUP):
        try:
            obj = ep.load()
            # A class or factory is called; an adapter object is used as is.
            is_factory = isinstance(obj, type) or (
                callable(obj) and not hasattr(obj, "harness")
            )
            adapter = obj() if is_factory else obj
            harness = adapter.harness
        except Exception as exc:  # pragma: no cover - depends on installed plugins
            logger.warning("Skipping session adapter %s: %s", ep.name, exc)
            continue
        if harness == "gptme":
            logger.warning("Ignoring adapter %s: gptme is built in", ep.name)
            continue
        adapters[harness] = adapter
    return adapters


@dataclass(frozen=True)
class ExternalPeer:
    """A resolved session of another harness: the adapter and its session id."""

    adapter: SessionAdapter
    session_id: str

    @property
    def peer_id(self) -> str:
        return f"{self.adapter.harness}:{self.session_id}"

    def send(self, message: str, *, sender: str | None) -> dict[str, Any]:
        return self.adapter.send(self.session_id, message, sender=sender)

    def read(self, limit: int) -> list[dict[str, Any]]:
        reader = getattr(self.adapter, "read", None)
        if reader is None:
            raise ValueError(f"The {self.adapter.harness} adapter cannot read sessions")
        messages: list[dict[str, Any]] = reader(self.session_id, limit)
        return messages


def resolve(peer_id: str) -> ExternalPeer | None:
    """The one place a peer id is resolved: ``"<harness>:<session id>"`` with an
    installed adapter for that harness, unless a local gptme conversation has
    exactly this name. Colons are legal in conversation names, and installing an
    adapter must never redirect reads or sends meant for an existing one."""
    harness, sep, session_id = peer_id.partition(":")
    if not sep or not session_id or _is_local_conversation(peer_id):
        return None
    adapter = get_adapters().get(harness)
    return ExternalPeer(adapter, session_id) if adapter else None


def _is_local_conversation(name: str) -> bool:
    from .dirs import get_logs_dir
    from .util.conversation_ids import is_valid_conversation_lookup

    return is_valid_conversation_lookup(name) and (get_logs_dir() / name).is_dir()


def external_peers(agents: list[Any]) -> list[dict[str, Any]]:
    """Live sessions from every installed adapter (``agents`` is only a hint)."""
    peers: list[dict[str, Any]] = []
    for harness, adapter in get_adapters().items():
        try:
            peers.extend(adapter.list_peers(agents))
        except Exception as exc:
            logger.warning("Session adapter %s failed to list peers: %s", harness, exc)
    return peers


def peer_for_transcript(path: str) -> ExternalPeer | None:
    """The live session of an installed adapter that owns this transcript."""
    for harness, adapter in get_adapters().items():
        finder = getattr(adapter, "session_for_transcript", None)
        if finder is None:
            continue
        try:
            session_id = finder(path)
        except Exception as exc:
            logger.warning("Session adapter %s failed on %s: %s", harness, path, exc)
            continue
        if session_id:
            return ExternalPeer(adapter, session_id)
    return None
