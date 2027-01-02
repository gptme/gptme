"""Regression tests for pasted API keys with non-latin-1 or invalid header characters (#7997)."""

import http.server
import threading

import pytest
import requests

from gptme.llm.validate import (
    ApiKeyValidationStatus,
    validate_api_key,
    validate_api_key_status,
)


def _start_fake_provider() -> http.server.HTTPServer:
    class _Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            self.send_response(401)
            self.end_headers()
            self.wfile.write(b"{}")

        do_POST = do_GET

        def log_message(self, *_args: object) -> None:
            pass

    srv = http.server.HTTPServer(("127.0.0.1", 0), _Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv


@pytest.mark.parametrize("key", ["sk-abc\u200b", "sk-abc\u2026", "sk-abc\u201d"])
@pytest.mark.parametrize("provider", ["openai", "anthropic"])
def test_non_latin1_key_returns_invalid_instead_of_crashing(
    monkeypatch: pytest.MonkeyPatch, key: str, provider: str
) -> None:
    """Pasted keys with zero-width spaces, ellipses, or smart quotes must return INVALID."""
    srv = _start_fake_provider()
    try:
        real_get = requests.get
        real_post = requests.post

        def _rewrite(url: str) -> str:
            return (
                f"http://127.0.0.1:{srv.server_port}/"
                + url.split("//", 1)[1].split("/", 1)[1]
            )

        monkeypatch.setattr(
            requests, "get", lambda url, **kw: real_get(_rewrite(url), **kw)
        )
        monkeypatch.setattr(
            requests, "post", lambda url, **kw: real_post(_rewrite(url), **kw)
        )

        status, msg = validate_api_key_status(key, provider)
        assert status is ApiKeyValidationStatus.INVALID
        assert "Invalid API key" in msg

        ok, bool_msg = validate_api_key(key, provider)
        assert ok is False
        assert "Invalid API key" in bool_msg
    finally:
        srv.shutdown()
        srv.server_close()


def test_invalid_header_characters_return_invalid_not_unreachable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Keys containing header-breaking newlines must return INVALID, not UNREACHABLE."""
    srv = _start_fake_provider()
    try:
        real_get = requests.get
        monkeypatch.setattr(
            requests,
            "get",
            lambda url, **kw: real_get(
                f"http://127.0.0.1:{srv.server_port}/"
                + url.split("//", 1)[1].split("/", 1)[1],
                **kw,
            ),
        )
        status, msg = validate_api_key_status("sk-abc\nInjected: 1", "openai")
        assert status is ApiKeyValidationStatus.INVALID
        assert "Invalid API key" in msg
    finally:
        srv.shutdown()
        srv.server_close()
