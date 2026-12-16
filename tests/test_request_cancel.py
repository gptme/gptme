"""Cancel state must not poison a provider call on an unregistered thread."""

from __future__ import annotations

import threading
from contextlib import contextmanager
from typing import TYPE_CHECKING

import httpx2
from anthropic import Anthropic

from gptme.llm import llm_anthropic
from gptme.llm.request_cancel import (
    RequestAborted,
    abort_thread,
    bind_thread_request_cancel,
    register_thread_request_cancel,
    release_thread_request_cancel,
)
from gptme.message import Message

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator

    import pytest

_MODEL = "claude-sonnet-4-6"
_MESSAGES = [Message("system", "test"), Message("user", "ping")]
_EXIT_S = 2.0


def _ok_response(request: httpx2.Request) -> httpx2.Response:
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
        request=request,
    )


@contextmanager
def _offline_client(
    monkeypatch: pytest.MonkeyPatch, calls: list[httpx2.Request]
) -> Iterator[None]:
    monkeypatch.setenv("GPTME_LLM_MAX_RETRIES", "1")
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)

    def handle(request: httpx2.Request) -> httpx2.Response:
        calls.append(request)
        return _ok_response(request)

    custom = httpx2.Client(
        transport=httpx2.MockTransport(handle), follow_redirects=False
    )
    supplied = Anthropic(
        api_key="offline",
        base_url="https://custom.invalid",
        max_retries=0,
        timeout=30.0,
        http_client=custom,
    )
    previous = llm_anthropic._anthropic
    previous_proxy = llm_anthropic._is_proxy
    llm_anthropic._anthropic = supplied
    llm_anthropic._is_proxy = False
    try:
        yield
    finally:
        supplied.close()
        llm_anthropic._anthropic = previous
        llm_anthropic._is_proxy = previous_proxy


def _send_once(box: dict[str, str]) -> None:
    bind_thread_request_cancel()
    try:
        llm_anthropic.chat(_MESSAGES, _MODEL, None)
        box["status"] = "ok"
    except RequestAborted:
        box["status"] = "aborted"
    except Exception as exc:
        box["status"] = type(exc).__name__
    finally:
        release_thread_request_cancel()


def _run_send(
    prepare: Callable[[threading.Thread], None],
) -> tuple[dict[str, str], threading.Thread]:
    box: dict[str, str] = {}
    worker = threading.Thread(target=_send_once, args=(box,), daemon=True)
    prepare(worker)
    worker.start()
    worker.join(_EXIT_S)
    return box, worker


def test_registered_prestart_cancel_aborts_provider_call_on_same_thread(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A cancel after register and before start still aborts that thread's send."""
    calls: list[httpx2.Request] = []

    def prepare(worker: threading.Thread) -> None:
        register_thread_request_cancel(worker)
        abort_thread(worker)

    with _offline_client(monkeypatch, calls):
        box, worker = _run_send(prepare)
        try:
            assert not worker.is_alive(), box
            assert box.get("status") == "aborted", box
            assert calls == []
        finally:
            if worker.is_alive():
                worker.join(_EXIT_S)


def test_unregistered_abort_does_not_cancel_later_provider_call_on_same_thread(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """abort_thread before register must not abort that thread's next send."""
    calls: list[httpx2.Request] = []

    def prepare(worker: threading.Thread) -> None:
        abort_thread(worker)

    with _offline_client(monkeypatch, calls):
        box, worker = _run_send(prepare)
        try:
            assert not worker.is_alive(), box
            assert box.get("status") == "ok", box
            assert len(calls) == 1
            assert calls[0].url.host == "custom.invalid"
        finally:
            if worker.is_alive():
                worker.join(_EXIT_S)
