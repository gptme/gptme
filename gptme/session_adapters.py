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

- ``cross_workspace_send`` (optional, default ``False``): sends from an agent
  (``chats send``, the ``chats`` tool) are refused unless the target session's
  ``cwd`` is inside the sender's workspace, matching how ``list_peers``
  filters. Set it to ``True`` only if the harness has its own authorisation.

Callers resolve a target once, with ``resolve(peer_id)`` or
``peer_for_transcript(path)``, and use the returned ``ExternalPeer``.

Hardening done by core, so adapters need not repeat it: a session id must be a
single safe path component (no ``/``, ``\\``, ``..`` or control characters)
before it reaches ``send``/``read``, and every adapter call runs under a
timeout (``ADAPTER_CALL_TIMEOUT``). An adapter that times out is skipped for
``ADAPTER_COOLDOWN`` seconds, so one hung adapter costs one timeout per
cooldown rather than one per call (the catalog scan makes thousands), and at
most ``ADAPTER_MAX_INFLIGHT`` unfinished calls per adapter exist at once, so a
call that never returns cannot accumulate threads.

Peer ids are namespaced (``claude-code:5f1c...``). Colons are legal in gptme
conversation names, so an existing local conversation with the same name takes
precedence over an adapter id. Receipts mean queued, not read or acted on.
"""

from __future__ import annotations

import contextvars
import logging
import threading
import time
from dataclasses import dataclass
from functools import lru_cache
from importlib.metadata import entry_points
from typing import TYPE_CHECKING, Any, Protocol, TypeVar

from .util.conversation_ids import conversation_id_error

if TYPE_CHECKING:
    from collections.abc import Callable

logger = logging.getLogger(__name__)

ENTRY_POINT_GROUP = "gptme.session_adapters"

# Seconds one adapter call may take before core gives up on it.
ADAPTER_CALL_TIMEOUT = 5.0
# Seconds an adapter is skipped after a timeout (bounds hung-thread build-up).
ADAPTER_COOLDOWN = 30.0
# Unfinished calls (running or abandoned after a timeout) allowed per adapter.
# Threads cannot be cancelled, so this bounds what a hung adapter can hold.
ADAPTER_MAX_INFLIGHT = 4

_T = TypeVar("_T")
_tripped_until: dict[str, float] = {}
_inflight: dict[str, int] = {}
_tripped_lock = threading.Lock()


class AdapterTimeoutError(TimeoutError):
    """An adapter call did not return in time, or the adapter is cooling down."""


def _call_adapter(
    harness: str, op: str, fn: Callable[..., _T], *args: Any, **kw: Any
) -> _T:
    """Run an adapter method with a timeout; trip a cooldown when it expires.

    The call runs in a daemon thread: Python cannot cancel it, but a hung
    adapter then neither blocks the caller nor interpreter exit. A timed-out
    ``send`` may or may not have queued the message.
    """
    with _tripped_lock:
        remaining = _tripped_until.get(harness, 0.0) - time.monotonic()
        if remaining > 0:
            raise AdapterTimeoutError(
                f"Session adapter {harness} timed out recently; retry in "
                f"{remaining:.0f}s"
            )
        # Reserved under the lock, so concurrent callers cannot all pass the check.
        if _inflight.get(harness, 0) >= ADAPTER_MAX_INFLIGHT:
            raise AdapterTimeoutError(
                f"Session adapter {harness} has {ADAPTER_MAX_INFLIGHT} calls "
                "still unfinished; not starting another"
            )
        _inflight[harness] = _inflight.get(harness, 0) + 1
    box: dict[str, Any] = {}
    # Adapters ran in the caller's context before the thread hop; keep that, so
    # workspace-aware plugins (get_workspace_cwd() etc.) see the session's.
    ctx = contextvars.copy_context()

    def run() -> None:
        try:
            box["value"] = ctx.run(fn, *args, **kw)
        except BaseException as exc:  # re-raised in the caller's thread
            box["error"] = exc
        finally:
            with _tripped_lock:
                _inflight[harness] -= 1

    thread = threading.Thread(target=run, name=f"adapter-{harness}-{op}", daemon=True)
    try:
        thread.start()
    except BaseException:
        with _tripped_lock:
            _inflight[harness] -= 1
        raise
    thread.join(ADAPTER_CALL_TIMEOUT)
    if thread.is_alive():
        with _tripped_lock:
            _tripped_until[harness] = time.monotonic() + ADAPTER_COOLDOWN
        raise AdapterTimeoutError(
            f"Session adapter {harness} {op} timed out after {ADAPTER_CALL_TIMEOUT:g}s"
        )
    if "error" in box:
        raise box["error"]
    return box["value"]


def validate_session_id(session_id: str) -> None:
    """Reject ids that are not a single safe path component (``../x``, NUL...).

    Adapters often map a session id to a file or registry key; core checks the
    charset once so every adapter gets the same guarantee.
    """
    error = conversation_id_error(session_id)
    if error:
        raise ValueError(f"Invalid session id {session_id!r}: {error}")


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
        return _call_adapter(
            self.adapter.harness,
            "send",
            self.adapter.send,
            self.session_id,
            message,
            sender=sender,
        )

    def cwd(self) -> str | None:
        """The session's working directory from the adapter's live listing, or
        ``None`` if it is not listed live or reports no ``cwd``."""
        for peer in _call_adapter(
            self.adapter.harness, "list_peers", self.adapter.list_peers, []
        ):
            if peer.get("conversation_id") == self.peer_id:
                cwd = peer.get("cwd")
                return cwd if isinstance(cwd, str) and cwd else None
        return None

    @property
    def cross_workspace_send(self) -> bool:
        return getattr(self.adapter, "cross_workspace_send", False) is True

    def read(self, limit: int) -> list[dict[str, Any]]:
        reader = getattr(self.adapter, "read", None)
        if reader is None:
            raise ValueError(f"The {self.adapter.harness} adapter cannot read sessions")
        messages: list[dict[str, Any]] = _call_adapter(
            self.adapter.harness, "read", reader, self.session_id, limit
        )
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
    if adapter is None:
        return None
    validate_session_id(session_id)
    return ExternalPeer(adapter, session_id)


def _is_local_conversation(name: str) -> bool:
    from .dirs import get_logs_dir
    from .util.conversation_ids import is_valid_conversation_lookup

    return is_valid_conversation_lookup(name) and (get_logs_dir() / name).is_dir()


def external_peers(agents: list[Any]) -> list[dict[str, Any]]:
    """Live sessions from every installed adapter (``agents`` is only a hint)."""
    peers: list[dict[str, Any]] = []
    for harness, adapter in get_adapters().items():
        try:
            peers.extend(
                _call_adapter(harness, "list_peers", adapter.list_peers, agents)
            )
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
            session_id = _call_adapter(harness, "session_for_transcript", finder, path)
        except Exception as exc:
            logger.warning("Session adapter %s failed on %s: %s", harness, path, exc)
            continue
        if session_id:
            try:
                validate_session_id(session_id)
            except ValueError as exc:
                logger.warning("Session adapter %s returned a bad id: %s", harness, exc)
                continue
            return ExternalPeer(adapter, session_id)
    return None
