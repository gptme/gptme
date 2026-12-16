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
- ``list_peers(agents) -> list[dict]``: live, addressable sessions. ``agents``
  are the processes ``scan_agents`` found, for liveness; an adapter may also
  find sessions on its own. Each dict needs ``conversation_id`` (the peer id,
  ``"<harness>:<session id>"``), ``runtime``, ``pid`` and ``addressable``, and
  may add ``name``, ``cwd``, ``status``, ``transcript_path``, ``tmux_pane``...
- ``send(session_id, message, *, sender) -> dict``: queue a message. Returns a
  receipt with ``status`` ("queued") and ``message_id``. Must not interrupt a
  turn or answer an approval prompt.
- ``read(session_id, limit) -> list[dict]`` (optional): recent messages as
  ``{"role", "content", "timestamp"}``.
- ``session_for_transcript(path) -> str | None`` (optional): the live session
  that owns a transcript file (used by the server's steer route).

Peer ids are namespaced (``claude-code:5f1c...``). Colons are legal in gptme
conversation names, so an existing local conversation with the same name takes
precedence over an adapter id. Receipts mean queued, not read or acted on.
"""

from __future__ import annotations

import logging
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


def split_peer_id(peer_id: str) -> tuple[SessionAdapter, str] | None:
    """``"<harness>:<session id>"`` -> (adapter, session id), if one is installed.

    A local gptme conversation with exactly this name wins: colons are legal in
    conversation names, and installing an adapter must never redirect reads or
    sends meant for an existing conversation.
    """
    harness, sep, session_id = peer_id.partition(":")
    if not sep or not session_id or _is_local_conversation(peer_id):
        return None
    adapter = get_adapters().get(harness)
    return (adapter, session_id) if adapter else None


def _is_local_conversation(name: str) -> bool:
    from .dirs import get_logs_dir
    from .util.conversation_ids import is_valid_conversation_lookup

    return is_valid_conversation_lookup(name) and (get_logs_dir() / name).is_dir()


def external_peers(agents: list[Any]) -> list[dict[str, Any]]:
    """Addressable sessions from every installed adapter."""
    peers: list[dict[str, Any]] = []
    for harness, adapter in get_adapters().items():
        try:
            peers.extend(adapter.list_peers(agents))
        except Exception as exc:
            logger.warning("Session adapter %s failed to list peers: %s", harness, exc)
    return peers


def send(peer_id: str, message: str, *, sender: str | None) -> dict[str, Any]:
    found = split_peer_id(peer_id)
    if found is None:
        raise ValueError(f"No session adapter for {peer_id!r}")
    adapter, session_id = found
    return adapter.send(session_id, message, sender=sender)


def read(peer_id: str, limit: int) -> list[dict[str, Any]]:
    found = split_peer_id(peer_id)
    if found is None:
        raise ValueError(f"No session adapter for {peer_id!r}")
    adapter, session_id = found
    reader = getattr(adapter, "read", None)
    if reader is None:
        raise ValueError(f"The {adapter.harness} adapter cannot read sessions")
    messages: list[dict[str, Any]] = reader(session_id, limit)
    return messages


def peer_for_transcript(path: str) -> str | None:
    """The peer id of the live session that owns this transcript, if any."""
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
            return f"{harness}:{session_id}"
    return None
