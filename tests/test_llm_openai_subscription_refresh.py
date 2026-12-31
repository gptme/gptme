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
    # requests would send even a loopback URL to a configured proxy.
    monkeypatch.setenv("NO_PROXY", "127.0.0.1")
    monkeypatch.setenv("no_proxy", "127.0.0.1")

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


def _auth(expires_in: float, refresh_token: str) -> o.SubscriptionAuth:
    expires_at = time.time() + expires_in
    return o.SubscriptionAuth(
        access_token=_make_jwt(expires_at),
        refresh_token=refresh_token,
        account_id="acct",
        expires_at=expires_at,
    )


@pytest.mark.parametrize("load", [lambda: o.init(None), o.get_auth])
def test_valid_token_loads_when_the_lock_file_cannot_be_created(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, load: Any
) -> None:
    """A token in a read-only folder needs no refresh and must keep working."""
    token_path = tmp_path / "openai_subscription.json"
    monkeypatch.setattr(o, "_get_token_storage_path", lambda: token_path)
    monkeypatch.setattr(o, "_auth", None)
    stored = _auth(3600, "R0")
    o._save_tokens(stored)
    # A folder in its place fails for root too, unlike a read-only mode.
    (tmp_path / "openai_subscription.json.lock").mkdir()

    load()

    assert o._auth is not None
    assert o._auth.access_token == stored.access_token


def test_get_auth_waits_for_a_refresh_in_another_process(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The file lock held elsewhere delays the refresh, which is then not needed."""
    fcntl = pytest.importorskip("fcntl")
    token_path = tmp_path / "openai_subscription.json"
    monkeypatch.setattr(o, "_get_token_storage_path", lambda: token_path)
    monkeypatch.setattr(o, "_auth", None)
    refreshed: list[str] = []

    def _refresh(refresh_token: str, **_kwargs: object) -> o.SubscriptionAuth:
        refreshed.append(refresh_token)
        return _auth(3600, "wrong")

    monkeypatch.setattr(o, "_refresh_access_token", _refresh)
    o._save_tokens(_auth(-10, "R0"))
    got: list[o.SubscriptionAuth] = []

    # flock belongs to the open file, so a second open acts as another process.
    with open(tmp_path / "openai_subscription.json.lock", "wb") as other:
        fcntl.flock(other, fcntl.LOCK_EX)
        thread = threading.Thread(target=lambda: got.append(o.get_auth()))
        thread.start()
        thread.join(timeout=0.3)
        assert thread.is_alive()
        o._save_tokens(_auth(3600, "R1"))
    thread.join(timeout=10)

    assert [auth.refresh_token for auth in got] == ["R1"]
    assert refreshed == []
