"""Regression for gptme/gptme#5233 row 13: cancel a thread-mode request that has not received any provider bytes."""

from __future__ import annotations

import importlib
import json
import select
import socket
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import TYPE_CHECKING

import pytest

if TYPE_CHECKING:
    from pathlib import Path

import gptme.tools.subagent.api as subagent_api
from gptme.llm import llm_openai
from gptme.llm.retry_abort import interrupt_thread
from gptme.tools.subagent.api import subagent, subagent_cancel, subagent_status
from gptme.tools.subagent.concurrency import _reset_slot_sem, get_slot_sem
from gptme.tools.subagent.types import Subagent, _subagents, _subagents_lock

_STALL_A = "INFLIGHT-STALL-A"
_STALL_B = "INFLIGHT-STALL-B"
_SIBLING_SUMMARY = "sibling-done"
_ACCEPT_BOUND_S = 10.0
_EXIT_BOUND_S = 2.0
_MODEL = "local/stall-test"


class _Hold:
    def __init__(self, marker: str, connection: socket.socket) -> None:
        self.marker = marker
        self.connection = connection
        self.closed = threading.Event()
        self.responded = threading.Event()


class _StallServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True

    def __init__(self) -> None:
        super().__init__(("127.0.0.1", 0), _StallHandler)
        self.holds: list[_Hold] = []
        self.arrived = threading.Condition()
        self.release_a = threading.Event()
        self.release_b = threading.Event()
        self.stop = threading.Event()

    @property
    def base_url(self) -> str:
        _host, port = self.server_address[:2]
        return f"http://127.0.0.1:{port}/v1"


class _StallHandler(BaseHTTPRequestHandler):
    server: _StallServer

    def log_message(self, format: str, *args: object) -> None:
        return

    def do_POST(self) -> None:
        length = int(self.headers.get("Content-Length") or "0")
        body = self.rfile.read(length) if length else b""
        if not self.path.endswith("/chat/completions"):
            self._send(404, b"{}")
            return
        marker = _stall_marker(body, self.server)
        if marker is None:
            self._send(200, _completion(body))
            return
        hold = _Hold(marker, self.connection)
        with self.server.arrived:
            self.server.holds.append(hold)
            self.server.arrived.notify_all()
        release = self.server.release_a if marker == _STALL_A else self.server.release_b
        if not _wait_until_released_or_closed(hold, release, self.server.stop):
            return
        self._send(200, _completion(body))
        hold.responded.set()

    def _send(self, status: int, payload: bytes) -> None:
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)


def _stall_marker(body: bytes, server: _StallServer) -> str | None:
    if _STALL_A.encode() in body and not server.release_a.is_set():
        return _STALL_A
    if _STALL_B.encode() in body and not server.release_b.is_set():
        return _STALL_B
    return None


def _wait_until_released_or_closed(
    hold: _Hold, release: threading.Event, stop: threading.Event
) -> bool:
    while not release.is_set() and not stop.is_set():
        readable, _, errored = select.select(
            [hold.connection], [], [hold.connection], 0.05
        )
        if not readable and not errored:
            continue
        try:
            peeked = hold.connection.recv(1, socket.MSG_PEEK)
        except OSError:
            hold.closed.set()
            return False
        if peeked == b"":
            hold.closed.set()
            return False
    return not stop.is_set()


def _completion(body: bytes) -> bytes:
    # Native tool format stores @complete(id): {}. A text-only reply is a failure.
    call_complete = _STALL_B.encode() in body
    message: dict[str, object] = {"role": "assistant", "content": _SIBLING_SUMMARY}
    if call_complete:
        message["tool_calls"] = [
            {
                "id": "call-sibling",
                "type": "function",
                "function": {"name": "complete", "arguments": "{}"},
            }
        ]
    payload = {
        "id": "chatcmpl-stall",
        "object": "chat.completion",
        "created": 0,
        "model": "stall-test",
        "choices": [
            {
                "index": 0,
                "message": message,
                "finish_reason": "tool_calls" if call_complete else "stop",
            }
        ],
        "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
    }
    return json.dumps(payload).encode()


def _wait_hold(server: _StallServer, marker: str) -> _Hold:
    with server.arrived:
        while not any(hold.marker == marker for hold in server.holds):
            if not server.arrived.wait(_ACCEPT_BOUND_S):
                seen = [hold.marker for hold in server.holds]
                pytest.fail(
                    f"provider never accepted {marker}; holds={seen}. "
                    "The worker did not reach a pre-response stall."
                )
        return next(hold for hold in server.holds if hold.marker == marker)


def _registered(agent_id: str) -> Subagent:
    with _subagents_lock:
        return next(agent for agent in _subagents if agent.agent_id == agent_id)


def _slot_is_free() -> bool:
    sem = get_slot_sem()
    if not sem.acquire(blocking=False):
        return False
    sem.release()
    return True


@pytest.mark.slow
@pytest.mark.no_retry
@pytest.mark.timeout(25)
def test_cancel_aborts_blocked_thread_request_and_keeps_sibling(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    server = _StallServer()
    server_thread = threading.Thread(target=server.serve_forever, daemon=True)
    previous_client = llm_openai.clients.get("local")
    stalled: Subagent | None = None
    sibling: Subagent | None = None

    def logdir_for(name: str) -> Path:
        path = tmp_path / name
        path.mkdir(parents=True, exist_ok=True)
        return path

    # gptme.cli.main is also the Click command; patch the module api.py imports.
    cli_main = importlib.import_module("gptme.cli.main")
    monkeypatch.setattr(cli_main, "get_logdir", logdir_for)
    monkeypatch.setenv("OPENAI_BASE_URL", server.base_url)
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    monkeypatch.delenv("LLM_API_TIMEOUT", raising=False)
    monkeypatch.setattr(subagent_api._exec, "_cleanup_isolation", lambda _sa: None)
    llm_openai.clients.pop("local", None)
    _reset_slot_sem(max_concurrent=2)
    server_thread.start()
    try:
        subagent(
            "inflight-a",
            _STALL_A,
            model=_MODEL,
            use_subprocess=False,
            context_window=0,
            workdir=tmp_path,
        )
        subagent(
            "inflight-b",
            _STALL_B,
            model=_MODEL,
            use_subprocess=False,
            context_window=0,
            workdir=tmp_path,
        )
        hold_a = _wait_hold(server, _STALL_A)
        hold_b = _wait_hold(server, _STALL_B)
        stalled = _registered("inflight-a")
        sibling = _registered("inflight-b")
        assert stalled.execution_mode == "thread"
        assert sibling.execution_mode == "thread"
        assert stalled.is_running()
        assert sibling.is_running()

        message = subagent_cancel("inflight-a")
        assert "cancelled" in message.lower()

        assert stalled.thread is not None
        stalled.thread.join(_EXIT_BOUND_S)
        assert not stalled.is_running(), (
            "cancelled thread-mode worker is still blocked in the provider "
            "request and still holds its concurrency slot"
        )
        assert hold_a.closed.wait(_EXIT_BOUND_S), (
            "worker exited without the provider connection closing; "
            "the in-flight request was not aborted"
        )
        assert not hold_a.responded.is_set(), (
            "stall was released by a response, not by cancellation"
        )
        assert not hold_b.closed.is_set(), (
            "cancelling one thread-mode worker closed the sibling's request"
        )
        assert sibling.is_running(), (
            "sibling worker exited when only the other was cancelled"
        )
        assert _slot_is_free(), "cancelled worker exited but did not release its slot"

        server.release_b.set()
        assert sibling.thread is not None
        sibling.thread.join(_ACCEPT_BOUND_S)
        assert not sibling.is_running(), (
            "sibling worker could not finish after its own provider response"
        )
        assert hold_b.responded.wait(_EXIT_BOUND_S), (
            "sibling connection did not receive the completion written for it"
        )
        outcome = subagent_status("inflight-b")
        assert outcome["status"] == "success", outcome
        assert _SIBLING_SUMMARY in str(outcome["result"]), outcome
    finally:
        server.stop.set()
        server.release_a.set()
        server.release_b.set()
        for agent in (stalled, sibling):
            if agent is not None and agent.thread is not None:
                interrupt_thread(agent.thread)
        with server.arrived:
            holds = list(server.holds)
        for hold in holds:
            try:
                hold.connection.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
        for agent in (stalled, sibling):
            if agent is not None and agent.thread is not None:
                agent.thread.join(_EXIT_BOUND_S)
        server.shutdown()
        server.server_close()
        server_thread.join(_EXIT_BOUND_S)
        if previous_client is None:
            llm_openai.clients.pop("local", None)
        else:
            llm_openai.clients["local"] = previous_client
        _reset_slot_sem()
