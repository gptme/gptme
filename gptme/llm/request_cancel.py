"""Abort one thread-mode subagent's in-flight non-streaming provider read.

Cancel state is keyed by the ``Thread`` object. A recycled ident cannot
abort a later worker. The shared provider client stays open. A cancellable
worker that is still on the SDK's default HTTP client owns a fresh HTTP/1
client. That client's public httpcore trace hook records the sockets from
``connect_tcp.complete`` and ``start_tls.complete`` (also the unix-socket
complete event) before the response read, and cancel shuts those sockets
down so the blocked read raises.

Limits, deliberately:

- The thread is not killed, and a shared client is never closed.
- Streaming sends are not socket-aborted.
- A user-supplied HTTP client is not replaced. Pass it as ``http_client``;
  the context then yields ``None`` and only the cancel flag is set.
- DNS and a TCP handshake still inside ``connect_tcp`` have no socket yet.
  The flag stops the next send; that handshake is not aborted.
- The owned client is HTTP/1. Env proxies, default TLS, and the given
  redirect policy are rebuilt with the SDK default client class. A
  programmatic proxy, custom CA, or custom transport is not substituted.
"""

from __future__ import annotations

import socket
import threading
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from collections.abc import Iterator

    import httpx2

# Set on the worker when it releases, so a late abort cannot recreate state
# for a thread whose ident a new worker may reuse. The Thread object itself
# is the key; this attribute only covers the window after release where
# ``is_alive()`` is still true.
_RELEASED = "_gptme_request_cancel_released"

# Suffixes of the public httpcore/httpcore2 trace events. The prefix is the
# logger name (``connection.``, ``proxy.``, ``socks.``), so match the suffix.
_SOCKET_EVENTS = (
    "connect_tcp.complete",
    "start_tls.complete",
    "connect_unix_socket.complete",
)
_SDK_WRAPPER = "SyncHttpxClientWrapper"
_SDK_MODULES = ("anthropic.", "openai.")


class RequestAborted(Exception):
    """The owning thread-mode subagent cancelled this provider call."""


@dataclass
class _CancelState:
    """One worker's cancel flag, private client, and sockets it has connected."""

    event: threading.Event = field(default_factory=threading.Event)
    client: httpx2.Client | None = None
    sockets: list[socket.socket] = field(default_factory=list)


_lock = threading.Lock()
_by_thread: dict[threading.Thread, _CancelState] = {}


def register_thread_request_cancel(thread: threading.Thread) -> None:
    """Register *thread* before it is visible to cancel.

    ``abort_thread`` does nothing until this runs. A cancel that arrives
    after register and before bind is kept and adopted when the worker starts.
    """
    with _lock:
        if getattr(thread, _RELEASED, False):
            return
        if thread not in _by_thread:
            _by_thread[thread] = _CancelState()


def bind_thread_request_cancel() -> None:
    """Register this worker so a later cancel can find its provider call.

    Adopts a state that ``register_thread_request_cancel`` stored on this
    ``Thread`` before bind, including a cancel that arrived before the
    thread started.
    """
    thread = threading.current_thread()
    with _lock:
        setattr(thread, _RELEASED, False)
        if thread not in _by_thread:
            _by_thread[thread] = _CancelState()


def release_thread_request_cancel() -> None:
    """Drop this worker's registration. A later thread must not inherit it."""
    thread = threading.current_thread()
    client: httpx2.Client | None
    with _lock:
        setattr(thread, _RELEASED, True)
        state = _by_thread.pop(thread, None)
        client = state.client if state is not None else None
        if state is not None:
            state.client = None
            state.sockets.clear()
    if client is not None:
        client.close()


def request_aborted() -> bool:
    """Whether the current thread's provider call has been cancelled."""
    thread = threading.current_thread()
    with _lock:
        state = _by_thread.get(thread)
        return state is not None and state.event.is_set()


def abort_thread(thread: threading.Thread) -> None:
    """Unblock *thread*'s private provider read, if it was registered.

    Does nothing when *thread* was never registered or has already released.
    Never closes a client this thread does not own. A cancel after register
    and before bind is stored on *thread* and raised at the next send.
    """
    with _lock:
        state = _by_thread.get(thread)
        if state is None:
            return
        state.event.set()
        for sock in tuple(state.sockets):
            _shutdown_socket(sock)


def _shutdown_socket(sock: socket.socket) -> None:
    """Shut *sock* down so its owner's blocked read raises. Ignore a closed fd."""
    try:
        if sock.fileno() < 0:
            return
        sock.shutdown(socket.SHUT_RDWR)
    except OSError:
        return


def _register_stream(thread: threading.Thread, name: str, info: dict[str, Any]) -> None:
    """Record a socket from a public trace complete-event, under the cancel lock."""
    if not name.endswith(_SOCKET_EVENTS):
        return
    stream = info.get("return_value")
    getter = getattr(stream, "get_extra_info", None)
    if not callable(getter):
        return
    sock = getter("socket")
    if not isinstance(sock, socket.socket):
        return
    with _lock:
        state = _by_thread.get(thread)
        if state is None or state.client is None:
            if state is not None and state.event.is_set():
                _shutdown_socket(sock)
            return
        state.sockets.append(sock)
        if state.event.is_set():
            _shutdown_socket(sock)


def _keeps_custom_transport(http_client: object | None) -> bool:
    """True when *http_client* was supplied by the caller and must not be replaced."""
    if http_client is None:
        return False
    kind = type(http_client)
    return not (
        kind.__name__ == _SDK_WRAPPER and kind.__module__.startswith(_SDK_MODULES)
    )


def _fresh_client_cls(http_client: object | None) -> type[Any]:
    """SDK default client class, so a rebuild keeps that SDK's proxy and TLS setup."""
    if http_client is not None:
        for base in type(http_client).__mro__:
            if base.__name__ == "_DefaultHttpxClient":
                return base
    from anthropic import DefaultHttpxClient

    return DefaultHttpxClient


@contextmanager
def owned_provider_client(
    timeout: httpx2.Timeout | float | None,
    *,
    follow_redirects: bool,
    http_client: httpx2.Client | None = None,
) -> Iterator[httpx2.Client | None]:
    """Yield a private HTTP/1 client for a cancellable worker, else None.

    Unbound threads keep the shared provider client. ``http_client`` is the
    shared client's HTTP client, optional so ``owned_provider_client(timeout,
    follow_redirects=...)`` still works. A user-supplied transport is not
    replaced: the context yields None and cancel only sets the flag. The
    yielded client is closed when the request returns; cancel only shuts
    down sockets the trace hook has registered.
    """
    thread = threading.current_thread()
    with _lock:
        state = _by_thread.get(thread)
        aborted = state is not None and state.event.is_set()
    if state is None:
        yield None
        return
    if aborted:
        raise RequestAborted("Subagent cancelled before provider request")
    if _keeps_custom_transport(http_client):
        yield None
        return

    def _hook(request: Any) -> None:
        previous = request.extensions.get("trace")

        def _trace(name: str, info: dict[str, Any]) -> None:
            _register_stream(thread, name, info)
            if callable(previous):
                previous(name, info)

        request.extensions["trace"] = _trace

    client = _fresh_client_cls(http_client)(
        timeout=timeout,
        follow_redirects=follow_redirects,
        http1=True,
        http2=False,
        event_hooks={"request": [_hook]},
    )
    with _lock:
        state = _by_thread.get(thread)
        if state is None or state.event.is_set():
            client.close()
            raise RequestAborted("Subagent cancelled before provider request")
        state.client = client
    try:
        yield client
    finally:
        with _lock:
            current = _by_thread.get(thread)
            if current is not None and current.client is client:
                current.client = None
                current.sockets.clear()
        client.close()
