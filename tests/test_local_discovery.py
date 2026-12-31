"""Tests for local OpenAI-compatible provider auto-discovery.

Probes hit a real HTTP server on loopback so we assert the actual
``/v1/models`` path and payload shape, not a mocked URL guess.
"""

from __future__ import annotations

import contextlib
import json
import socket
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from typing import TYPE_CHECKING

import pytest

from gptme.config.models import ProviderConfig
from gptme.llm.local_discovery import (
    LOCAL_PROVIDER_CANDIDATES,
    DiscoveryResult,
    LocalProviderCandidate,
    _endpoint_key,
    discover_local_providers,
)

if TYPE_CHECKING:
    from collections.abc import Iterable, Iterator


class _ModelsHandler(BaseHTTPRequestHandler):
    """Configurable /v1/models fixture. Class attrs set per test."""

    status: int = 200
    body: bytes = b""
    seen_paths: list[str] = []
    delay_s: float = 0.0

    def log_message(self, format: str, *args: object) -> None:
        return

    def do_GET(self) -> None:
        if self.delay_s:
            import time

            time.sleep(self.delay_s)
        path = self.path.split("?", 1)[0]
        type(self).seen_paths.append(path)
        if path != "/v1/models":
            self.send_error(404)
            return
        self.send_response(self.status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(self.body)))
        self.end_headers()
        if self.body:
            self.wfile.write(self.body)


def _serve(handler: type[BaseHTTPRequestHandler]) -> tuple[HTTPServer, str]:
    server = HTTPServer(("127.0.0.1", 0), handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    port = int(server.server_address[1])
    base = f"http://127.0.0.1:{port}/v1"
    return server, base


def _candidate(base_url: str, name: str = "ollama") -> LocalProviderCandidate:
    return LocalProviderCandidate(
        name=name,
        display_name=name,
        base_url=base_url,
        hint="test",
    )


def _openai_models_body(*ids: str) -> bytes:
    return json.dumps(
        {
            "object": "list",
            "data": [{"id": model_id, "object": "model"} for model_id in ids],
        }
    ).encode()


@pytest.fixture
def handler_cls():
    class H(_ModelsHandler):
        status = 200
        body = _openai_models_body("llama3.2:3b", "mistral:7b")
        seen_paths: list[str] = []
        delay_s = 0.0

    return H


def test_candidates_point_at_v1_models() -> None:
    """Hardcoded probes must hit /v1/models, not native APIs like /api/tags."""
    by_name = {c.name: c for c in LOCAL_PROVIDER_CANDIDATES}
    assert by_name["ollama"].models_url == "http://127.0.0.1:11434/v1/models"
    assert by_name["lmstudio"].models_url == "http://127.0.0.1:1234/v1/models"
    assert "/api/tags" not in by_name["ollama"].models_url


def test_discovers_openai_compat_models(handler_cls) -> None:
    server, base = _serve(handler_cls)
    try:
        results = discover_local_providers(
            candidates=[_candidate(base)],
            timeout=1.0,
        )
    finally:
        server.shutdown()

    assert len(results) == 1
    result = results[0]
    assert result.status == "up"
    assert result.models == ("llama3.2:3b", "mistral:7b")
    assert result.reason == "ok"
    assert handler_cls.seen_paths == ["/v1/models"]
    assert result.candidate.models_url.endswith("/v1/models")


def test_reports_connection_refused_instead_of_dropping() -> None:
    # Keep the socket bound-but-not-listening so the port stays reserved for
    # the duration of the probe, preventing any other process from binding to
    # it and causing spurious non-refused results.
    import socket

    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    base = f"http://127.0.0.1:{port}/v1"

    try:
        results = discover_local_providers(
            candidates=[_candidate(base, name="lmstudio")],
            timeout=0.3,
        )
    finally:
        sock.close()

    assert len(results) == 1
    assert results[0].status == "down"
    assert (
        "connection refused" in results[0].reason.lower()
        or "not running" in results[0].reason.lower()
    )
    assert results[0].models == ()


def test_rejects_native_ollama_tags_shape(handler_cls) -> None:
    """A 200 body that looks like /api/tags is incompatible, not a hit."""
    handler_cls.body = json.dumps(
        {"models": [{"name": "llama3.2:3b", "size": 1}]}
    ).encode()
    server, base = _serve(handler_cls)
    try:
        results = discover_local_providers(
            candidates=[_candidate(base)],
            timeout=1.0,
        )
    finally:
        server.shutdown()

    assert results[0].status == "incompatible"
    assert "api/tags" in results[0].reason or "data" in results[0].reason
    assert results[0].models == ()
    assert handler_cls.seen_paths == ["/v1/models"]


def test_rejects_html_on_known_port(handler_cls) -> None:
    handler_cls.body = b"<html>not a model server</html>"
    server, base = _serve(handler_cls)
    try:
        results = discover_local_providers(
            candidates=[_candidate(base)],
            timeout=1.0,
        )
    finally:
        server.shutdown()

    assert results[0].status == "incompatible"
    assert "JSON" in results[0].reason


def test_auth_required_is_not_silent(handler_cls) -> None:
    handler_cls.status = 401
    handler_cls.body = b'{"error":"unauthorized"}'
    server, base = _serve(handler_cls)
    try:
        results = discover_local_providers(
            candidates=[_candidate(base)],
            timeout=1.0,
        )
    finally:
        server.shutdown()

    assert results[0].status == "auth_required"
    assert "401" in results[0].reason


def test_http_404_is_reported(handler_cls) -> None:
    handler_cls.status = 404
    handler_cls.body = b"not found"
    server, base = _serve(handler_cls)
    try:
        results = discover_local_providers(
            candidates=[_candidate(base)],
            timeout=1.0,
        )
    finally:
        server.shutdown()

    assert results[0].status == "error"
    assert "404" in results[0].reason


def test_marks_already_configured_loopback_alias(handler_cls) -> None:
    server, base = _serve(handler_cls)
    try:
        # Config uses localhost; probe uses 127.0.0.1 — same endpoint.
        port = int(base.rsplit(":", 1)[1].split("/")[0])
        configured = [
            ProviderConfig(
                name="my-ollama",
                base_url=f"http://localhost:{port}/v1",
            )
        ]
        results = discover_local_providers(
            candidates=[_candidate(base, name="ollama")],
            configured=configured,
            timeout=1.0,
        )
    finally:
        server.shutdown()

    assert results[0].status == "up"
    assert results[0].configured_as == "my-ollama"


def test_env_disable_returns_empty(monkeypatch, handler_cls) -> None:
    monkeypatch.setenv("GPTME_NO_LOCAL_DISCOVERY", "1")
    server, base = _serve(handler_cls)
    try:
        results = discover_local_providers(
            candidates=[_candidate(base)],
            timeout=1.0,
        )
    finally:
        server.shutdown()
    assert results == []
    assert handler_cls.seen_paths == []


def test_refuses_non_loopback_host() -> None:
    results = discover_local_providers(
        candidates=[_candidate("http://example.com:11434/v1", name="remote-ollama")],
        timeout=0.2,
    )
    assert results[0].status == "error"
    assert "non-loopback" in results[0].reason


def test_up_with_empty_model_list_still_counts(handler_cls) -> None:
    handler_cls.body = json.dumps({"object": "list", "data": []}).encode()
    server, base = _serve(handler_cls)
    try:
        results = discover_local_providers(
            candidates=[_candidate(base)],
            timeout=1.0,
        )
    finally:
        server.shutdown()
    assert results[0].status == "up"
    assert results[0].models == ()


def test_case_distinct_paths_are_not_equal() -> None:
    # HTTP paths are case-sensitive; /V1 and /v1 are different resources.
    key_lower = _endpoint_key("http://localhost:11434/v1")
    key_upper = _endpoint_key("http://localhost:11434/V1")
    assert key_lower is not None
    assert key_upper is not None
    assert key_lower != key_upper


def test_default_candidates_include_ollama_and_lmstudio() -> None:
    names = [c.name for c in LOCAL_PROVIDER_CANDIDATES]
    assert names == ["ollama", "lmstudio"]


def test_endpoint_key_malformed_port_returns_none() -> None:
    # A TOML config typo like base_url="http://localhost:abc/v1" must not crash
    # _index_configured (and therefore gptme providers list) with a ValueError.
    assert _endpoint_key("http://localhost:abc/v1") is None
    assert _endpoint_key("http://127.0.0.1:notaport/v1") is None


def test_refuses_unspecified_address() -> None:
    # 0.0.0.0 is a bind address, not loopback. Probe must refuse it; config
    # matching still treats it as the same endpoint as 127.0.0.1.
    results = discover_local_providers(
        candidates=[_candidate("http://0.0.0.0:11434/v1", name="wildcard")],
        timeout=0.2,
    )
    assert results[0].status == "error"
    assert "non-loopback" in results[0].reason
    assert "0.0.0.0" in results[0].reason


def test_zero_addr_config_matches_loopback() -> None:
    key_loop = _endpoint_key("http://127.0.0.1:11434/v1")
    key_zero = _endpoint_key("http://0.0.0.0:11434/v1")
    key_local = _endpoint_key("http://localhost:11434/v1")
    assert key_loop is not None
    assert key_loop == key_zero == key_local


def test_malformed_candidate_port_does_not_crash() -> None:
    # Custom candidates are public API. A typo in the port must return an
    # error result, not propagate ValueError out of gptme providers list.
    results = discover_local_providers(
        candidates=[_candidate("http://127.0.0.1:abc/v1", name="bad-port")],
        timeout=0.2,
    )
    assert len(results) == 1
    assert results[0].status == "error"
    assert "invalid port" in results[0].reason.lower()


def _probe_raw_server(chunks: Iterable[bytes], timeout: float = 5.0) -> DiscoveryResult:
    """Probe a real loopback socket that answers one request with raw ``chunks``."""
    with socket.create_server(("127.0.0.1", 0)) as listener:

        def answer() -> None:
            conn, _ = listener.accept()
            with conn, contextlib.suppress(OSError):
                conn.recv(65536)
                for chunk in chunks:
                    conn.sendall(chunk)

        thread = threading.Thread(target=answer, daemon=True)
        thread.start()
        port = listener.getsockname()[1]
        candidate = LocalProviderCandidate(
            "fake", "Fake", f"http://127.0.0.1:{port}/v1", "hint"
        )
        (result,) = discover_local_providers(candidates=[candidate], timeout=timeout)
        thread.join(timeout=10)
    return result


def _drip(first: bytes, piece: bytes) -> Iterator[bytes]:
    """Send ``piece`` often enough that no single socket read ever times out."""
    yield first
    for _ in range(60):
        time.sleep(0.05)
        yield piece


@pytest.mark.parametrize(
    "body",
    [
        pytest.param(b"[" * 60_000, id="nested-arrays"),
        pytest.param(b'{"data": ' + b"9" * 5_000 + b"}", id="huge-integer"),
        pytest.param(
            b'{"data": [{"x": ' + b"[" * 900 + b"]" * 900 + b"}]}", id="nested-item"
        ),
    ],
)
def test_odd_json_is_incompatible_not_a_crash(body: bytes):
    head = b"HTTP/1.1 200 OK\r\nContent-Length: %d\r\n\r\n" % len(body)
    result = _probe_raw_server([head + body])
    assert result.status == "incompatible", result
    assert len(result.reason) < 500


@pytest.mark.parametrize(
    ("first", "piece"),
    [
        pytest.param(
            b"HTTP/1.1 200 OK\r\nContent-Length: 1000\r\n\r\n", b" ", id="body"
        ),
        # Without a length, a cut connection looks like the normal end of the body.
        pytest.param(
            b'HTTP/1.1 200 OK\r\n\r\n{"data": []}', b" ", id="body-until-close"
        ),
        pytest.param(b"HTTP/1.1 200 OK\r\n", b"X-A: b\r\n", id="headers"),
        pytest.param(b"HTTP/1.1 200 ", b"O", id="status-line"),
    ],
)
def test_timeout_covers_the_whole_exchange(first: bytes, piece: bytes):
    result = _probe_raw_server(_drip(first, piece), timeout=0.3)
    assert result.status == "down", result
    assert "timeout after 0.3s" in result.reason
    assert result.elapsed_s < 1.5


@pytest.mark.slow
@pytest.mark.parametrize("version", [b"HTTP/1.0", b"HTTP/1.1"])
@pytest.mark.parametrize("complete_body", [True, False], ids=["complete", "incomplete"])
def test_probe_waits_for_active_watchdog_before_closing(
    monkeypatch: pytest.MonkeyPatch, complete_body: bool, version: bytes
) -> None:
    """Keep the real deadline callback running while HTTP cleanup starts."""
    callback_started = threading.Event()
    callback_finished = threading.Event()
    release_callback = threading.Event()
    closed_during_callback: list[bool] = []
    original_shutdown = socket.socket.shutdown
    original_close = socket.socket.close
    original_connect = socket.socket.connect
    shutdown_socket: socket.socket | None = None
    releases: list[threading.Timer] = []

    def connect_with_long_read_timeout(
        sock: socket.socket, address: tuple[str, int]
    ) -> None:
        original_connect(sock, address)
        # Exercise the watchdog, not a race with the independent socket timeout.
        # Keep the production exchange deadline at 0.3s, but let reads wait for
        # the explicitly synchronized callback even on a contended test runner.
        sock.settimeout(5)

    def delayed_shutdown(sock: socket.socket, how: int) -> None:
        nonlocal shutdown_socket
        shutdown_socket = sock
        callback_started.set()
        try:
            assert release_callback.wait(5)
            original_shutdown(sock, how)
        finally:
            callback_finished.set()

    def tracked_close(sock: socket.socket) -> None:
        if sock is shutdown_socket:
            closed_during_callback.append(not callback_finished.is_set())
        original_close(sock)

    monkeypatch.setattr(socket.socket, "connect", connect_with_long_read_timeout)
    monkeypatch.setattr(socket.socket, "shutdown", delayed_shutdown)
    monkeypatch.setattr(socket.socket, "close", tracked_close)

    def answer() -> Iterator[bytes]:
        assert callback_started.wait(5)
        # Allow cleanup to run while shutdown is still executing. The delayed
        # release also lets a correct implementation join without deadlocking.
        release = threading.Timer(0.2, release_callback.set)
        releases.append(release)
        release.start()
        body = _openai_models_body()
        yield version + b" 200 OK\r\nContent-Length: %d\r\n\r\n" % len(body)
        yield body if complete_body else b"{"

    try:
        result = _probe_raw_server(answer(), timeout=0.3)
    finally:
        release_callback.set()
        for release in releases:
            release.join()
    assert result.status == "down"
    assert "timeout after 0.3s" in result.reason
    assert callback_finished.wait(5)
    assert closed_during_callback
    assert not any(closed_during_callback)
