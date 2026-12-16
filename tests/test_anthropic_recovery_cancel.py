"""Recovery must not hide a default Anthropic send from worker cancel."""

from __future__ import annotations

import select
import socket
import threading
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import TYPE_CHECKING, Any

import httpx2
from anthropic import Anthropic

from gptme.llm import llm_anthropic
from gptme.llm.recovery import recovery_scope
from gptme.llm.request_cancel import (
    RequestAborted,
    abort_thread,
    bind_thread_request_cancel,
    owned_provider_client,
    release_thread_request_cancel,
)
from gptme.llm.retry_abort import interrupt_thread
from gptme.message import Message

if TYPE_CHECKING:
    import pytest

_EXIT_S = 2.0
_MODEL = "claude-sonnet-4-6"
_MESSAGES = [Message("system", "test"), Message("user", "stall")]


class _StallHandler(BaseHTTPRequestHandler):
    server: _StallServer

    def log_message(self, format: str, *args: object) -> None:
        return

    def do_POST(self) -> None:
        length = int(self.headers.get("Content-Length") or "0")
        if length:
            self.rfile.read(length)
        self.server.posts += 1
        self.server.arrived.set()
        while not self.server.stop.is_set():
            readable, _, _ = select.select([self.connection], [], [], 0.05)
            if not readable:
                continue
            try:
                peeked = self.connection.recv(1, socket.MSG_PEEK)
            except OSError:
                self.server.closed.set()
                return
            if peeked == b"":
                self.server.closed.set()
                return


class _StallServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True

    def __init__(self) -> None:
        super().__init__(("127.0.0.1", 0), _StallHandler)
        self.posts = 0
        self.arrived = threading.Event()
        self.closed = threading.Event()
        self.stop = threading.Event()


def _recording_owned(seen: list[dict[str, Any]]):
    @contextmanager
    def _record(*args: Any, **kwargs: Any):
        seen.append({"timeout": args[0] if args else kwargs.get("timeout"), **kwargs})
        with owned_provider_client(*args, **kwargs) as client:
            yield client

    return _record


def test_recovery_cancel_aborts_default_client_and_keeps_custom_transport(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A default client under recovery is cancellable; a supplied transport is not swapped."""
    monkeypatch.setenv("GPTME_LLM_MAX_RETRIES", "1")
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    seen: list[dict[str, Any]] = []
    monkeypatch.setattr(llm_anthropic, "owned_provider_client", _recording_owned(seen))

    server = _StallServer()
    server_thread = threading.Thread(target=server.serve_forever, daemon=True)
    server_thread.start()
    previous = llm_anthropic._anthropic
    previous_proxy = llm_anthropic._is_proxy
    worker: threading.Thread | None = None
    box: dict[str, str] = {}
    try:
        client = Anthropic(
            api_key="offline",
            base_url=f"http://127.0.0.1:{server.server_address[1]}",
            max_retries=2,
            timeout=30.0,
        )
        assert type(client._client).__name__ == "SyncHttpxClientWrapper"
        assert client._client.follow_redirects is True
        llm_anthropic._anthropic = client
        llm_anthropic._is_proxy = False

        def run() -> None:
            bind_thread_request_cancel()
            try:
                with recovery_scope():
                    llm_anthropic.chat(_MESSAGES, _MODEL, None)
                box["status"] = "response"
            except RequestAborted:
                box["status"] = "aborted"
            except Exception as exc:
                box["status"] = type(exc).__name__
            finally:
                release_thread_request_cancel()

        worker = threading.Thread(target=run)
        worker.start()
        assert server.arrived.wait(5), box
        abort_thread(worker)
        worker.join(_EXIT_S)
        assert not worker.is_alive(), box
        assert box["status"] == "aborted", box
        assert server.closed.wait(_EXIT_S)
        assert server.posts == 1
        assert seen[0]["http_client"] is client._client
        assert seen[0]["follow_redirects"] is False
        sent_timeout = seen[0]["timeout"]
        if isinstance(sent_timeout, httpx2.Timeout):
            assert sent_timeout.read is not None and sent_timeout.read <= 30.0
        else:
            assert sent_timeout == 30.0
        assert not client.is_closed()
    finally:
        server.stop.set()
        if worker is not None:
            interrupt_thread(worker)
            worker.join(_EXIT_S)
        server.shutdown()
        server.server_close()
        server_thread.join(_EXIT_S)
        llm_anthropic._anthropic = previous
        llm_anthropic._is_proxy = previous_proxy

    calls: list[httpx2.Request] = []

    def handle(request: httpx2.Request) -> httpx2.Response:
        calls.append(request)
        return httpx2.Response(
            200,
            json={
                "id": "msg",
                "type": "message",
                "role": "assistant",
                "model": _MODEL,
                "content": [{"type": "text", "text": "ok"}],
                "stop_reason": "end_turn",
                "usage": {"input_tokens": 1, "output_tokens": 1},
            },
        )

    custom = httpx2.Client(
        transport=httpx2.MockTransport(handle), follow_redirects=False
    )
    supplied = Anthropic(
        api_key="offline",
        base_url="https://custom.invalid",
        max_retries=2,
        timeout=30.0,
        http_client=custom,
    )
    llm_anthropic._anthropic = supplied
    llm_anthropic._is_proxy = False
    custom_worker: threading.Thread | None = None
    try:

        def run_custom() -> None:
            bind_thread_request_cancel()
            try:
                with recovery_scope():
                    llm_anthropic.chat(_MESSAGES, _MODEL, None)
                box["custom"] = "ok"
            except Exception as exc:
                box["custom"] = type(exc).__name__
            finally:
                release_thread_request_cancel()

        custom_worker = threading.Thread(target=run_custom)
        custom_worker.start()
        custom_worker.join(_EXIT_S)
        assert not custom_worker.is_alive(), box
        assert box["custom"] == "ok", box
        assert len(calls) == 1
        assert calls[0].url.host == "custom.invalid"
        assert not custom.is_closed
        assert seen[-1]["http_client"] is custom
        assert seen[-1]["follow_redirects"] is False
    finally:
        if custom_worker is not None and custom_worker.is_alive():
            interrupt_thread(custom_worker)
            custom_worker.join(_EXIT_S)
        supplied.close()
        llm_anthropic._anthropic = previous
        llm_anthropic._is_proxy = previous_proxy
