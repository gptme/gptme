"""Regression tests for concurrent OpenAI subscription token refresh (#8004)."""

import base64
import http.server
import json
import threading
import time
import urllib.parse
from pathlib import Path
from typing import Any

import pytest

import gptme.llm.llm_openai_subscription as o


def _make_jwt(exp: float, sub: str = "acct") -> str:
    def _b64(data: dict[str, Any]) -> str:
        return base64.urlsafe_b64encode(json.dumps(data).encode()).rstrip(b"=").decode()

    return f"{_b64({'alg': 'none'})}.{_b64({'sub': sub, 'exp': exp})}.sig"


def test_concurrent_get_auth_rotates_refresh_token_once(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Concurrent get_auth() calls at expiry must refresh once, not reuse a rotating token."""
    token_path = tmp_path / "openai_subscription.json"
    monkeypatch.setattr(o, "_get_token_storage_path", lambda: token_path)
    monkeypatch.setattr(o, "_auth", None)

    state: dict[str, Any] = {"valid": {"R0"}, "seq": 0, "log": []}
    server_lock = threading.Lock()

    class _Handler(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *_args: object) -> None:
            pass

        def do_POST(self) -> None:
            length = int(self.headers["Content-Length"])
            body = urllib.parse.parse_qs(self.rfile.read(length).decode())
            rt = body["refresh_token"][0]
            time.sleep(0.15)
            with server_lock:
                if rt in state["valid"]:
                    state["valid"].discard(rt)
                    state["seq"] += 1
                    new_rt = f"R{state['seq']}"
                    state["valid"].add(new_rt)
                    status = 200
                    payload: dict[str, Any] = {
                        "access_token": _make_jwt(time.time() + 3600),
                        "refresh_token": new_rt,
                    }
                else:
                    status = 400
                    payload = {"error": "refresh_token_reused"}
                state["log"].append((rt, status))
            encoded = json.dumps(payload).encode()
            self.send_response(status)
            self.send_header("Connection", "close")
            self.send_header("Content-Length", str(len(encoded)))
            self.end_headers()
            self.wfile.write(encoded)

    class _Server(http.server.ThreadingHTTPServer):
        daemon_threads = True

    srv = _Server(("127.0.0.1", 0), _Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        monkeypatch.setattr(
            o, "OAUTH_TOKEN_URL", f"http://127.0.0.1:{srv.server_port}/oauth/token"
        )
        o._save_tokens(
            o.SubscriptionAuth(
                access_token=_make_jwt(time.time() - 10),
                refresh_token="R0",
                account_id="acct",
                expires_at=time.time() - 10,
            )
        )

        results: dict[int, o.SubscriptionAuth] = {}
        errors: dict[int, Exception] = {}

        def _worker(idx: int) -> None:
            try:
                results[idx] = o.get_auth()
            except Exception as exc:
                errors[idx] = exc

        threads = [threading.Thread(target=_worker, args=(i,)) for i in range(4)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        assert not errors, f"Concurrent callers failed: {errors}"
        assert len(results) == 4
        tokens = {auth.access_token for auth in results.values()}
        assert len(tokens) == 1
        assert state["log"] == [("R0", 200)]
    finally:
        srv.shutdown()
        srv.server_close()


def test_get_auth_reloads_fresh_token_from_disk_when_memory_is_stale(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """When another process refreshed the token on disk, get_auth() reuses it without refreshing."""
    token_path = tmp_path / "openai_subscription.json"
    monkeypatch.setattr(o, "_get_token_storage_path", lambda: token_path)

    stale = o.SubscriptionAuth(
        access_token=_make_jwt(time.time() - 10),
        refresh_token="R0",
        account_id="acct",
        expires_at=time.time() - 10,
    )
    fresh = o.SubscriptionAuth(
        access_token=_make_jwt(time.time() + 3600),
        refresh_token="R1",
        account_id="acct",
        expires_at=time.time() + 3600,
    )
    monkeypatch.setattr(o, "_auth", stale)
    o._save_tokens(fresh)

    def _fail_if_called(*_args: object, **_kwargs: object) -> o.SubscriptionAuth:
        raise AssertionError("_refresh_access_token should not be called")

    monkeypatch.setattr(o, "_refresh_access_token", _fail_if_called)

    got = o.get_auth()
    assert got.access_token == fresh.access_token
    assert got.refresh_token == "R1"
