"""Tests for the MCP OAuth helpers (token storage, loopback redirect, opt-out)."""

from __future__ import annotations

import asyncio
import json
import os
import socket
import threading
import urllib.error
import urllib.request
from typing import TYPE_CHECKING
from urllib.parse import urlsplit

import pytest
from pydantic import AnyUrl

if TYPE_CHECKING:
    from pathlib import Path

from gptme.mcp.oauth import (
    FileTokenStorage,
    LoopbackReceiver,
    OAuthLoginUnavailable,
    build_oauth_provider,
    close_oauth_provider,
    has_authorization_header,
    oauth_enabled,
    token_storage_path,
)

URL = "https://mcp.example.com/mcp"


def _token(access: str = "access-1"):
    from mcp.shared.auth import OAuthToken

    return OAuthToken(
        access_token=access, token_type="Bearer", refresh_token="refresh-1"
    )


def _client_info():
    from mcp.shared.auth import OAuthClientInformationFull

    return OAuthClientInformationFull(
        client_id="client-1",
        redirect_uris=[AnyUrl("http://127.0.0.1:1234/callback")],
    )


def test_has_authorization_header_is_case_insensitive():
    assert has_authorization_header({"Authorization": "Bearer x"})
    assert has_authorization_header({"authorization": "Bearer x"})
    assert not has_authorization_header({"X-Api-Key": "x"})
    assert not has_authorization_header(None)
    assert not has_authorization_header({})


def test_oauth_enabled_defaults_on_and_honours_opt_out():
    assert oauth_enabled({})
    assert not oauth_enabled({"GPTME_MCP_OAUTH": "0"})
    assert not oauth_enabled({"GPTME_MCP_OAUTH": "off"})
    assert oauth_enabled({"GPTME_MCP_OAUTH": "1"})


def test_token_storage_path_separates_servers_and_urls(tmp_path: Path):
    same_url = token_storage_path("alpha", URL, config_dir=tmp_path)
    other_server = token_storage_path("beta", URL, config_dir=tmp_path)
    other_url = token_storage_path("alpha", URL + "/v2", config_dir=tmp_path)
    assert same_url != other_server
    # A server moved to another resource must not reuse the old token.
    assert same_url != other_url
    assert same_url.parent == tmp_path / "mcp-oauth"


def test_file_storage_roundtrips_tokens_and_client_info(tmp_path: Path):
    storage = FileTokenStorage(tmp_path / "server.json")

    assert asyncio.run(storage.get_tokens()) is None
    assert asyncio.run(storage.get_client_info()) is None

    # The SDK saves registration before exchanging the authorization code.
    asyncio.run(storage.set_client_info(_client_info()))
    asyncio.run(storage.set_tokens(_token()))

    tokens = asyncio.run(storage.get_tokens())
    info = asyncio.run(storage.get_client_info())
    assert tokens is not None and tokens.access_token == "access-1"
    assert tokens.refresh_token == "refresh-1"
    assert info is not None and info.client_id == "client-1"

    # Writing one side must not drop the other.
    asyncio.run(storage.set_tokens(_token("access-2")))
    assert asyncio.run(storage.get_client_info()) is not None
    on_disk = json.loads((tmp_path / "server.json").read_text(encoding="utf-8"))
    assert set(on_disk) == {"tokens", "client_info"}


def test_file_storage_treats_corrupt_file_as_no_credentials(tmp_path: Path):
    path = tmp_path / "server.json"
    path.write_text("{not json", encoding="utf-8")
    storage = FileTokenStorage(path)

    assert asyncio.run(storage.get_tokens()) is None

    # A broken file must not stop a fresh authorization from being stored.
    asyncio.run(storage.set_tokens(_token("new")))
    tokens = asyncio.run(storage.get_tokens())
    assert tokens is not None and tokens.access_token == "new"


def test_file_storage_treats_undecodable_file_as_no_credentials(tmp_path: Path):
    path = tmp_path / "server.json"
    # A partially overwritten file is not valid UTF-8; that must not raise.
    path.write_bytes(b'\xff\xfe{"tokens"')
    storage = FileTokenStorage(path)

    assert asyncio.run(storage.get_tokens()) is None
    asyncio.run(storage.set_tokens(_token("fresh")))
    tokens = asyncio.run(storage.get_tokens())
    assert tokens is not None and tokens.access_token == "fresh"


def test_oauth_disabled_returns_no_provider(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("GPTME_MCP_OAUTH", "0")
    assert build_oauth_provider("demo", URL) is None


def test_provider_redirects_to_a_loopback_listener(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("GPTME_MCP_OAUTH", raising=False)
    handler = build_oauth_provider("demo", URL, can_prompt=False)
    assert handler is not None
    try:
        redirect_uris = handler.provider.context.client_metadata.redirect_uris or []
        assert len(redirect_uris) == 1
        redirect = str(redirect_uris[0])
        assert redirect.startswith("http://127.0.0.1:")
        assert redirect.endswith("/callback")
        assert (
            handler.provider.context.client_metadata.token_endpoint_auth_method
            == "none"
        )
    finally:
        close_oauth_provider(handler)


def test_redirect_handler_refuses_when_it_cannot_open_a_browser(
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.delenv("GPTME_MCP_OAUTH", raising=False)
    oauth = build_oauth_provider("demo", URL, can_prompt=False)
    assert oauth is not None
    redirect = oauth.provider.context.redirect_handler
    assert redirect is not None

    async def authorize() -> None:
        await redirect("https://auth.example.com/authorize?x=1")

    with pytest.raises(OAuthLoginUnavailable) as excinfo:
        asyncio.run(authorize())
    message = str(excinfo.value)
    assert "cannot open a browser" in message
    # The message has to say what to do instead of just failing.
    assert "[mcp.servers.headers]" in message
    # The transport reports this as a cancellation, so the handler has to keep
    # the reason for the caller to report it instead of a generic 401.
    assert isinstance(oauth.last_error, OAuthLoginUnavailable)
    close_oauth_provider(oauth)


def _get(url: str) -> int:
    try:
        with urllib.request.urlopen(url, timeout=5) as response:
            return int(response.status)
    except urllib.error.HTTPError as e:
        return int(e.code)


def test_loopback_receiver_returns_code_and_state():
    receiver = LoopbackReceiver()
    try:
        target = f"{receiver.redirect_uri}?code=abc123&state=nonce"
        thread = threading.Thread(target=_get, args=(target,), daemon=True)
        thread.start()
        code, state = asyncio.run(receiver.wait(5))
        thread.join(timeout=5)
        assert (code, state) == ("abc123", "nonce")
    finally:
        receiver.close()


def test_loopback_receiver_serves_a_second_flow_on_the_same_port():
    """A refresh failure restarts the flow; the registered port must still work."""
    receiver = LoopbackReceiver()
    try:
        for code in ("first-code", "second-code"):
            receiver.reset()
            target = f"{receiver.redirect_uri}?code={code}&state=s"
            thread = threading.Thread(target=_get, args=(target,), daemon=True)
            thread.start()
            assert asyncio.run(receiver.wait(5)) == (code, "s")
            thread.join(timeout=5)
    finally:
        receiver.close()


def test_loopback_receiver_surfaces_a_denied_authorization():
    receiver = LoopbackReceiver()
    try:
        target = f"{receiver.redirect_uri}?error=access_denied&error_description=nope"
        thread = threading.Thread(target=_get, args=(target,), daemon=True)
        thread.start()
        with pytest.raises(OAuthLoginUnavailable) as excinfo:
            asyncio.run(receiver.wait(5))
        thread.join(timeout=5)
        assert "nope" in str(excinfo.value)
    finally:
        receiver.close()


def test_loopback_receiver_times_out_instead_of_hanging():
    receiver = LoopbackReceiver()
    try:
        with pytest.raises(OAuthLoginUnavailable) as excinfo:
            asyncio.run(receiver.wait(0.1))
        assert "timed out" in str(excinfo.value)
    finally:
        receiver.close()


def test_closing_the_receiver_releases_a_pending_wait():
    receiver = LoopbackReceiver()

    async def scenario() -> str:
        task = asyncio.create_task(receiver.wait(30))
        await asyncio.sleep(0.2)  # let the worker thread start blocking
        receiver.close()
        with pytest.raises(OAuthLoginUnavailable) as excinfo:
            # If close() fails to wake the waiter this trips the guard instead
            # of hanging the test for the full OAuth timeout.
            await asyncio.wait_for(task, timeout=5)
        return str(excinfo.value)

    try:
        message = asyncio.run(scenario())
    finally:
        receiver.close()
    assert "closed" in message


def test_idle_connection_does_not_block_the_callback():
    """A browser may open the socket before sending the request."""
    receiver = LoopbackReceiver()
    redirect = urlsplit(receiver.redirect_uri)
    assert redirect.port is not None
    idle = socket.create_connection((redirect.hostname, redirect.port))
    try:
        thread = threading.Thread(
            target=_get,
            args=(f"{receiver.redirect_uri}?code=ok&state=s",),
            daemon=True,
        )
        thread.start()
        assert asyncio.run(receiver.wait(10)) == ("ok", "s")
        thread.join(timeout=5)
    finally:
        idle.close()
        receiver.close()


def _client_with_server(server, monkeypatch: pytest.MonkeyPatch):
    import gptme.mcp.client as client_module
    from gptme.config import Config
    from gptme.config.models import MCPConfig, UserConfig

    monkeypatch.delenv("GPTME_MCP_OAUTH", raising=False)
    config = Config(user=UserConfig(mcp=MCPConfig(enabled=True, servers=[server])))
    return client_module.MCPClient(config)


def _capture_auth(client, monkeypatch: pytest.MonkeyPatch) -> dict:
    import mcp.types as types

    captured: dict = {}

    async def fake_setup(url, headers, use_sse=False, auth=None):
        captured["auth"] = auth
        return types.ListToolsResult(tools=[]), None

    monkeypatch.setattr(client, "_setup_http_connection", fake_setup)
    return captured


def test_connect_skips_oauth_when_a_static_authorization_header_is_set(
    monkeypatch: pytest.MonkeyPatch,
):
    from gptme.config.models import MCPServerConfig

    server = MCPServerConfig(
        name="with-header", url=URL, headers={"Authorization": "Bearer static"}
    )
    client = _client_with_server(server, monkeypatch)
    captured = _capture_auth(client, monkeypatch)
    try:
        client.connect("with-header")
        # Static headers win: no browser round-trip may start on a 401.
        assert captured["auth"] is None
        assert client._oauth_provider is None
    finally:
        client.close()


def test_connect_enables_oauth_when_no_authorization_header_is_set(
    monkeypatch: pytest.MonkeyPatch,
):
    from gptme.config.models import MCPServerConfig

    server = MCPServerConfig(name="no-header", url=URL)
    client = _client_with_server(server, monkeypatch)
    captured = _capture_auth(client, monkeypatch)
    try:
        client.connect("no-header")
        assert captured["auth"] is not None
        assert client._oauth_provider is not None
        assert client._oauth_provider.provider is captured["auth"]
    finally:
        client.close()
    # close() releases the loopback listener.
    assert client._oauth_provider is None


@pytest.mark.slow
# A header value must not be a substring of the server name (or of the note
# naming the server): the leak assertion below checks the value is absent.
@pytest.mark.parametrize(
    "headers",
    [
        {},
        {"X-Api-Key": "wrong-secret"},
        {"X-Tenant": "acme"},
        {"User-Agent": "demo-agent"},
    ],
)
@pytest.mark.parametrize("challenge", [401, 403])
@pytest.mark.parametrize("register_ok", [True, False])
def test_oauth_flow_runs_discovery_and_reports_headless_clearly(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    register_ok: bool,
    headers: dict[str, str],
    challenge: int,
):
    """Drive real auth challenges through discovery, registration, and headless login.

    With ``register_ok=False`` dynamic client registration itself returns 401:
    the message must name that stage, not blame a cached token (#5152).
    Configured headers may be credentials or ordinary metadata: name them without
    claiming the server refused them or that their values are wrong.
    """
    import http.server

    import gptme.mcp.oauth as oauth_module
    from gptme.config.models import MCPServerConfig

    for key in (
        "HTTP_PROXY",
        "http_proxy",
        "HTTPS_PROXY",
        "https_proxy",
        "ALL_PROXY",
        "all_proxy",
        "GPTME_MCP_OAUTH",
    ):
        monkeypatch.delenv(key, raising=False)
    # Deterministic headless: no tty and no browser to open.
    monkeypatch.setattr(oauth_module, "_can_prompt_for_browser", lambda: False)
    # Keep the registered client info out of the developer's real config dir.
    monkeypatch.setattr(oauth_module, "get_config_dir", lambda: tmp_path)

    class _Handler(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        issuer = ""

        def _json(self, status: int, payload: dict) -> None:
            body = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            if self.path == "/.well-known/oauth-protected-resource":
                self._json(
                    200,
                    {
                        "resource": self.issuer + "/mcp",
                        "authorization_servers": [self.issuer],
                    },
                )
            elif self.path == "/.well-known/oauth-authorization-server":
                self._json(
                    200,
                    {
                        "issuer": self.issuer,
                        "authorization_endpoint": self.issuer + "/authorize",
                        "token_endpoint": self.issuer + "/token",
                        "registration_endpoint": self.issuer + "/register",
                        "response_types_supported": ["code"],
                        "grant_types_supported": [
                            "authorization_code",
                            "refresh_token",
                        ],
                        "code_challenge_methods_supported": ["S256"],
                    },
                )
            else:
                self._json(404, {"error": "not_found"})

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length") or 0)
            body = self.rfile.read(length) if length else b""
            if self.path == "/register" and not register_ok:
                self._json(401, {"error": "invalid_client"})
            elif self.path == "/register":
                payload = json.loads(body or b"{}")
                self._json(
                    201,
                    {
                        **payload,
                        "client_id": "test-client",
                        "client_id_issued_at": 1700000000,
                    },
                )
            else:
                self.send_response(challenge)
                self.send_header(
                    "WWW-Authenticate",
                    'Bearer realm="mcp", error="insufficient_scope", resource_metadata='
                    f'"{self.issuer}/.well-known/oauth-protected-resource"',
                )
                self.send_header("Content-Length", "0")
                self.end_headers()

        def log_message(self, format: str, *args: object) -> None:
            return

    httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    issuer = f"http://127.0.0.1:{httpd.server_address[1]}"
    _Handler.issuer = issuer
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()

    server = MCPServerConfig(name="oauth-demo", url=f"{issuer}/mcp", headers=headers)
    client = _client_with_server(server, monkeypatch)
    try:
        with pytest.raises(RuntimeError) as excinfo:
            client.connect("oauth-demo")
        message = str(excinfo.value)
        # The whole point: the 401 turns into an actionable sentence, not a
        # cancellation or a bare status code.
        if register_ok:
            assert "cannot open a browser" in message
        else:
            assert "dynamic client registration failed" in message
            assert "cached token" not in message
        assert "cancelled while connecting" not in message
        assert "refused the request" not in message
        assert ("The request included the configured" in message) == bool(headers)
        if headers:
            for name, value in headers.items():
                assert message.index(name) < message.index("OAuth")
                assert value not in message
            assert "If one supplies an API key" in message
            assert "OAuth sign-in may still be required" in message
            assert "(401)" not in message and "(403)" not in message
        # The listener is bound to a port; a failed handshake must release it
        # instead of holding it for the lifetime of the process.
        assert client._oauth_provider is None
    finally:
        client.close()
        httpd.shutdown()
        httpd.server_close()
        thread.join(timeout=2)


@pytest.mark.parametrize("headers", [{"X-Tenant": "acme"}, {"X-Token": "wrong-secret"}])
def test_connect_oauth_exception_does_not_blame_configured_headers(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, headers: dict[str, str]
):
    """The direct exception path must give the same neutral advice as cancellation."""
    from gptme.config.models import MCPServerConfig

    monkeypatch.setattr("gptme.mcp.oauth.get_config_dir", lambda: tmp_path)
    server = MCPServerConfig(name="oauth-demo", url=URL, headers=headers)
    client = _client_with_server(server, monkeypatch)

    async def fail_setup(url, headers, use_sse=False, auth=None):
        raise OAuthLoginUnavailable("cannot open a browser")

    monkeypatch.setattr(client, "_setup_http_connection", fail_setup)
    try:
        with pytest.raises(RuntimeError) as excinfo:
            client.connect("oauth-demo")
        message = str(excinfo.value)
        assert "cannot open a browser" in message
        assert "refused the request" not in message
        assert "The request included the configured" in message
        assert "If one supplies an API key" in message
        assert "OAuth sign-in may still be required" in message
        for name, value in headers.items():
            assert name in message
            assert value not in message
        assert client._oauth_provider is None
    finally:
        client.close()


def test_recorded_oauth_error_names_its_server(monkeypatch: pytest.MonkeyPatch):
    """The recorded-cause branch must name the server that needs a sign-in.

    The transport re-raises the handler's own exception, so it lands in the
    ``except Exception`` branch of ``_initialize_http_connection``. The
    RuntimeError built there is not an ``MCPOAuthError``, so ``connect()``
    re-raises it unchanged: without the server name in that branch, a user with
    several HTTP servers cannot tell which one to authorize.
    """
    import gptme.mcp.client as client_module
    from gptme.config.models import MCPServerConfig

    error = OAuthLoginUnavailable("cannot open a browser")

    class _Handler:
        provider = object()
        last_error = error

        def close(self) -> None:
            pass

    class _RaisingTransport:
        def __init__(self, *args, **kwargs) -> None:
            pass

        async def __aenter__(self):
            raise error

        async def __aexit__(self, *exc_info) -> bool:
            return False

    monkeypatch.setattr(
        client_module, "build_oauth_provider", lambda *a, **kw: _Handler()
    )
    monkeypatch.setattr(client_module, "streamablehttp_client", _RaisingTransport)
    server = MCPServerConfig(name="tenant-a", url=URL)
    client = _client_with_server(server, monkeypatch)
    try:
        with pytest.raises(RuntimeError) as excinfo:
            client.connect("tenant-a")
        message = str(excinfo.value)
        assert message.startswith("tenant-a: "), message
        assert "MCP OAuth failed: cannot open a browser" in message, message
        assert client._oauth_provider is None
    finally:
        client.close()


def test_initialize_budget_allows_a_browser_round_trip():
    import httpx

    from gptme.mcp.client import MCP_INITIALIZE_TIMEOUT_S, _initialize_timeout

    assert _initialize_timeout(None) == MCP_INITIALIZE_TIMEOUT_S
    # Browser consent happens inside initialize(), so the handshake cannot use
    # the plain 5 s budget once OAuth is in play.
    assert _initialize_timeout(httpx.Auth()) > 60


def test_auth_failure_says_the_oauth_flow_ran(monkeypatch: pytest.MonkeyPatch):
    import http.server

    from gptme.mcp.client import _diagnose_http_auth_failure

    for key in (
        "HTTP_PROXY",
        "http_proxy",
        "HTTPS_PROXY",
        "https_proxy",
        "ALL_PROXY",
        "all_proxy",
    ):
        monkeypatch.delenv(key, raising=False)

    class _Handler(http.server.BaseHTTPRequestHandler):
        # Drain the probe body and answer keep-alive style: leaving it unread
        # stalls the next probe on the same connection.
        protocol_version = "HTTP/1.1"

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length") or 0)
            if length:
                self.rfile.read(length)
            self.send_response(401)
            self.send_header(
                "WWW-Authenticate",
                'Bearer realm="mcp", resource_metadata='
                '"http://127.0.0.1/.well-known/oauth-protected-resource"',
            )
            self.send_header("Content-Length", "0")
            self.end_headers()

        def log_message(self, format: str, *args: object) -> None:
            return

    httpd = http.server.HTTPServer(("127.0.0.1", 0), _Handler)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    try:
        url = f"http://127.0.0.1:{httpd.server_address[1]}/mcp"
        plain = _diagnose_http_auth_failure(url, {})
        oauth = _diagnose_http_auth_failure(url, {}, True)
    finally:
        httpd.shutdown()
        httpd.server_close()
        thread.join(timeout=2)

    assert plain is not None and "did not run the MCP OAuth" in plain
    assert oauth is not None and "ran the MCP OAuth authorization-code flow" in oauth
    assert "OAuth protected-resource metadata" in oauth


def _store_registration(config_dir: Path, port: int) -> FileTokenStorage:
    from mcp.shared.auth import OAuthClientInformationFull

    storage = FileTokenStorage(token_storage_path("demo", URL, config_dir=config_dir))
    info = OAuthClientInformationFull(
        client_id="stored",
        redirect_uris=[AnyUrl(f"http://127.0.0.1:{port}/callback")],
    )
    asyncio.run(storage.set_client_info(info))
    return storage


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def test_new_session_listens_on_the_registered_port(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """The stored registration names a port the server may match exactly (#5163)."""
    monkeypatch.delenv("GPTME_MCP_OAUTH", raising=False)
    for _ in range(5):
        port = _free_port()
        _store_registration(tmp_path, port)
        handler = build_oauth_provider("demo", URL, config_dir=tmp_path)
        assert handler is not None
        try:
            # Another process can take the candidate after _free_port closes.
            # The occupied-port behavior is tested separately below.
            if urlsplit(handler.receiver.redirect_uri).port != port:
                continue
            redirect_uris = handler.provider.context.client_metadata.redirect_uris or []
            assert [str(uri) for uri in redirect_uris] == [
                f"http://127.0.0.1:{port}/callback"
            ]
            return
        finally:
            close_oauth_provider(handler)
    pytest.fail("could not reuse a registered port after five attempts")


@pytest.mark.parametrize(
    "uri",
    [
        "http://127.0.0.1:80/callback",
        "http://127.0.0.1:70000/callback",
        "http://example.com:8080/callback",
        "http://127.0.0.1:8080/other",
        17,
    ],
)
def test_registered_port_ignores_unusable_redirect_uris(tmp_path: Path, uri: object):
    path = tmp_path / "t.json"
    path.write_text(json.dumps({"client_info": {"redirect_uris": [uri]}}))
    assert FileTokenStorage(path).registered_port() is None


def test_tokens_of_a_replaced_registration_are_not_cached(tmp_path: Path):
    """A refresh in an older session must not pair its tokens with a new client."""

    async def run() -> None:
        path = tmp_path / "t.json"
        old, new = FileTokenStorage(path), FileTokenStorage(path)
        await old.set_client_info(_client_info())
        await old.set_tokens(_token("old-1"))
        await new.get_client_info()
        fresh = _client_info().model_copy(update={"client_id": "client-2"})
        await new.set_client_info(fresh)
        await new.set_tokens(_token("new-1"))
        await old.set_tokens(_token("old-2"))
        stored = await FileTokenStorage(path).get_tokens()
        assert stored is not None
        assert stored.access_token == "new-1"

    asyncio.run(run())


@pytest.mark.parametrize("queued", [False, True])
@pytest.mark.parametrize("write_error", [False, True])
def test_cancelled_save_finishes_before_the_cancellation_goes_on(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    queued: bool,
    write_error: bool,
):
    """A save finishes before the caller unwinds and drops its locks.

    The save runs in a worker thread, either already (hanging in ``fsync``) or
    still queued behind a busy one. Neither may be cut short by cancelling.
    A failed save is reported, but does not replace the caller's cancellation.
    """
    from concurrent.futures import ThreadPoolExecutor

    from gptme.mcp import oauth

    path = tmp_path / "t.json"
    entered, release = threading.Event(), threading.Event()
    real_fsync = os.fsync

    def slow_fsync(fd: int) -> None:
        entered.set()
        assert release.wait(5)
        if write_error:
            raise OSError(5, "Input/output error")
        real_fsync(fd)

    async def run() -> None:
        storage = FileTokenStorage(path)
        await storage.set_client_info(_client_info())
        await storage.set_tokens(_token("old"))
        loop = asyncio.get_running_loop()
        loop.set_default_executor(ThreadPoolExecutor(max_workers=1))
        if queued:
            busy = loop.run_in_executor(None, release.wait, 5)
        monkeypatch.setattr(oauth.os, "fsync", slow_fsync)
        save = asyncio.create_task(storage.set_tokens(_token("rotated")))
        while not (queued or entered.is_set()):
            await asyncio.sleep(0.005)
        await asyncio.sleep(0.02)
        save.cancel()
        for _ in range(10):
            await asyncio.sleep(0.005)
        assert not save.done()  # still saving, not unwound
        release.set()
        with pytest.raises(asyncio.CancelledError):
            await save
        stored = await FileTokenStorage(path).get_tokens()
        assert stored is not None
        assert stored.access_token == ("old" if write_error else "rotated")
        if write_error:
            assert f"cannot save {path}" in caplog.text
            assert "Input/output error" in caplog.text
        if queued:
            await busy

    asyncio.run(run())


@pytest.mark.parametrize("queued", [False, True])
def test_loop_shutdown_finishes_save_before_unwinding(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, queued: bool
) -> None:
    """asyncio.run cancels every task, not just the caller of set_tokens."""
    from concurrent.futures import ThreadPoolExecutor

    from gptme.mcp import oauth

    path = tmp_path / "t.json"
    entered, release, shutting_down = (
        threading.Event(),
        threading.Event(),
        threading.Event(),
    )
    unwound_after_save = []
    real_fsync = os.fsync

    def slow_fsync(fd: int) -> None:
        entered.set()
        assert release.wait(5)
        real_fsync(fd)

    def release_during_shutdown() -> None:
        assert shutting_down.wait(5)
        # Give asyncio.run time to cancel all tasks while the write is blocked.
        release.wait(0.1)
        release.set()

    async def run() -> None:
        storage = FileTokenStorage(path)
        await storage.set_client_info(_client_info())
        await storage.set_tokens(_token("old"))
        loop = asyncio.get_running_loop()
        loop.set_default_executor(ThreadPoolExecutor(max_workers=1))
        if queued:
            loop.run_in_executor(None, slow_fsync_wait)
        else:
            monkeypatch.setattr(oauth.os, "fsync", slow_fsync)

        async def save() -> None:
            try:
                await storage.set_tokens(_token("rotated"))
            finally:
                # This is where the provider would release the sign-in lock.
                unwound_after_save.append(
                    json.loads(path.read_text(encoding="utf-8"))["tokens"][
                        "access_token"
                    ]
                    == "rotated"
                )

        asyncio.create_task(save())
        while not entered.is_set():
            await asyncio.sleep(0.005)
        # Let the save submit its write even when it is queued.
        await asyncio.sleep(0.02)
        shutting_down.set()
        # Returning invokes asyncio.run's real cancel-all and executor shutdown.

    def slow_fsync_wait() -> None:
        entered.set()
        assert release.wait(5)

    releaser = threading.Thread(target=release_during_shutdown)
    releaser.start()
    try:
        asyncio.run(run())
    finally:
        release.set()
        shutting_down.set()
        releaser.join(timeout=5)
    assert unwound_after_save == [True]
    assert (
        json.loads(path.read_text(encoding="utf-8"))["tokens"]["access_token"]
        == "rotated"
    )


def test_replacing_registration_discards_old_tokens(tmp_path: Path):
    """Abandoning browser consent must not leave tokens for a different client."""

    async def run() -> None:
        storage = FileTokenStorage(tmp_path / "t.json")
        await storage.set_client_info(_client_info())
        await storage.set_tokens(_token())
        # Saving the same registration preserves its tokens.
        await storage.set_client_info(_client_info())
        assert await storage.get_tokens() is not None
        await storage.set_client_info(
            _client_info().model_copy(update={"client_id": "client-2"})
        )
        assert await storage.get_tokens() is None

    asyncio.run(run())


def _fail_next_read(
    monkeypatch: pytest.MonkeyPatch,
    path: Path,
    err: OSError | None = None,
    times: int | None = None,
) -> None:
    """Make the next read of ``path`` raise EIO (or ``err``), as a flaky disk would.

    An EIO fails every attempt of that read unless ``times`` says otherwise:
    storage reads again after one, and a single failure would not be seen.
    """
    from pathlib import Path as _Path

    from gptme.mcp import oauth

    if times is None:
        times = 1 if err else oauth._READ_ATTEMPTS
    real = _Path.read_text
    left = times

    def read_text(self, *args, **kwargs):
        nonlocal left
        if self == path and left:
            left -= 1
            raise err or OSError(5, "Input/output error")
        return real(self, *args, **kwargs)

    monkeypatch.setattr(_Path, "read_text", read_text)


def test_read_error_while_saving_registration_keeps_tokens(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """A transient read error must not look like "no registration" and wipe tokens."""

    async def run() -> None:
        path = tmp_path / "t.json"
        storage = FileTokenStorage(path)
        await storage.set_client_info(_client_info())
        await storage.set_tokens(_token("keep"))
        _fail_next_read(monkeypatch, path)
        with pytest.raises(OSError, match="Input/output error"):
            await storage.set_client_info(_client_info())
        stored = await FileTokenStorage(path).get_tokens()
        assert stored is not None and stored.access_token == "keep"

    asyncio.run(run())


def test_read_error_while_saving_refresh_is_not_silently_dropped(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """A refresh the provider issued must not vanish behind a read error."""

    async def run() -> None:
        path = tmp_path / "t.json"
        await FileTokenStorage(path).set_client_info(_client_info())
        storage = FileTokenStorage(path)
        await storage.get_client_info()
        _fail_next_read(monkeypatch, path)
        # Before the fix this returned silently and left the old token on disk.
        with pytest.raises(OSError, match="Input/output error"):
            await storage.set_tokens(_token("refreshed"))
        await storage.set_tokens(_token("refreshed"))
        stored = await FileTokenStorage(path).get_tokens()
        assert stored is not None and stored.access_token == "refreshed"

    asyncio.run(run())


def test_unreadable_token_file_is_replaced_not_stuck(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """EACCES is persistent: tokens we can never read cannot be lost, so repair."""

    async def run() -> None:
        path = tmp_path / "t.json"
        storage = FileTokenStorage(path)
        await storage.set_tokens(_token("old"))
        _fail_next_read(monkeypatch, path, PermissionError(13, "Permission denied"))
        await storage.set_client_info(_client_info())
        stored = await FileTokenStorage(path).get_client_info()
        assert stored is not None

    asyncio.run(run())


def test_read_error_on_get_is_not_no_credentials(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """A file this user may not read holds no sign-in; a failing disk may."""
    path = tmp_path / "t.json"
    storage = FileTokenStorage(path)
    asyncio.run(storage.set_tokens(_token()))
    _fail_next_read(monkeypatch, path, PermissionError(13, "Permission denied"))
    assert asyncio.run(storage.get_tokens()) is None
    _fail_next_read(monkeypatch, path)
    with pytest.raises(OSError, match="could not be read") as failed:
        asyncio.run(storage.get_tokens())
    assert failed.value.filename == str(path)


def test_brief_read_error_is_read_again(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """One failed read is often gone by the next: it neither drops nor fails."""

    async def run() -> None:
        path = tmp_path / "t.json"
        storage = FileTokenStorage(path)
        await storage.set_client_info(_client_info())
        await storage.set_tokens(_token("old"))
        _fail_next_read(monkeypatch, path, times=1)
        stored = await storage.get_tokens()
        assert stored is not None and stored.access_token == "old"
        _fail_next_read(monkeypatch, path, times=1)
        await storage.set_tokens(_token("refreshed"))
        stored = await FileTokenStorage(path).get_tokens()
        assert stored is not None and stored.access_token == "refreshed"

    asyncio.run(run())


def test_token_file_is_fsynced_before_it_replaces_the_old_one(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """The provider may have spent the old refresh token: flush it to disk first."""
    import os as _os

    events: list[str] = []
    real_fsync, real_replace = _os.fsync, _os.replace

    def fsync(fd):
        events.append("fsync")
        return real_fsync(fd)

    def replace(src, dst, *args, **kwargs):
        events.append("replace")
        return real_replace(src, dst, *args, **kwargs)

    monkeypatch.setattr("gptme.mcp.oauth.os.fsync", fsync)
    monkeypatch.setattr("gptme.mcp.oauth.os.replace", replace)
    asyncio.run(FileTokenStorage(tmp_path / "t.json").set_tokens(_token()))
    assert "replace" in events
    assert "fsync" in events[: events.index("replace")]


@pytest.mark.slow
def test_token_identity_check_and_write_are_atomic(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """A second process cannot replace registration between validation and save."""
    import subprocess
    import sys

    path = tmp_path / "t.json"
    old = FileTokenStorage(path)
    asyncio.run(old.set_client_info(_client_info()))
    asyncio.run(old.set_tokens(_token("old-1")))
    read = old._read
    writer = None

    def read_while_another_process_registers(**kwargs):
        nonlocal writer
        data = read(**kwargs)
        if writer is None:
            writer = subprocess.Popen(
                [
                    sys.executable,
                    "-c",
                    (
                        "import asyncio, sys; from pathlib import Path; "
                        "from gptme.mcp.oauth import FileTokenStorage; "
                        "print('ready', flush=True); "
                        "from mcp.shared.auth import OAuthClientInformationFull, OAuthToken; "
                        "s = FileTokenStorage(Path(sys.argv[1])); "
                        "asyncio.run(s.set_client_info(OAuthClientInformationFull(client_id='client-2', "
                        "redirect_uris=['http://127.0.0.1:1235/callback']))); "
                        "asyncio.run(s.set_tokens(OAuthToken(access_token='new-1', token_type='Bearer')))"
                    ),
                    str(path),
                ],
                stdout=subprocess.PIPE,
                text=True,
            )
            assert writer.stdout is not None
            assert writer.stdout.readline().strip() == "ready"
            try:
                # Imports are finished. With a lock the writer waits until our
                # transaction finishes, rather than replacing our snapshot.
                writer.wait(timeout=2)
            except subprocess.TimeoutExpired:
                pass
        return data

    monkeypatch.setattr(old, "_read", read_while_another_process_registers)
    try:
        asyncio.run(old.set_tokens(_token("old-2")))
        assert writer is not None
        assert writer.wait(timeout=10) == 0
        data = json.loads(path.read_text())
        assert data["client_info"]["client_id"] == "client-2"
        assert data["tokens"]["access_token"] == "new-1"
    finally:
        if writer is not None and writer.poll() is None:
            writer.kill()
            writer.wait(timeout=5)


@pytest.mark.slow
def test_two_sessions_never_share_the_registered_port():
    first = LoopbackReceiver()
    try:
        port = urlsplit(first.redirect_uri).port
        second = LoopbackReceiver(port=port)
        try:
            assert urlsplit(second.redirect_uri).port != port
        finally:
            second.close()
    finally:
        first.close()


@pytest.mark.slow
@pytest.mark.parametrize("can_prompt", [True, False])
@pytest.mark.parametrize("challenge", [401, 403])
def test_taken_registered_port_registers_again(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, can_prompt: bool, challenge: int
):
    """A server matching redirect URIs exactly still authorizes on another port."""
    import httpx

    monkeypatch.delenv("GPTME_MCP_OAUTH", raising=False)
    blocker = LoopbackReceiver()
    port = urlsplit(blocker.redirect_uri).port
    assert port is not None
    storage = _store_registration(tmp_path, port)
    registered = {"stored": [f"http://127.0.0.1:{port}/callback"]}
    authorized: list[str] = []

    def server(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path == "/register":
            body = json.loads(request.content)
            registered["fresh"] = body["redirect_uris"]
            return httpx.Response(201, json={**body, "client_id": "fresh"})
        if path == "/token":
            return httpx.Response(
                200, json={"access_token": "new", "token_type": "Bearer"}
            )
        if path == "/mcp":
            ok = request.headers.get("Authorization") == "Bearer new"
            return httpx.Response(
                200 if ok else challenge,
                headers={"WWW-Authenticate": 'Bearer error="insufficient_scope"'},
            )
        return httpx.Response(404)

    def browser(url: str) -> bool:
        params = dict(httpx.URL(url).params)
        redirect = params["redirect_uri"]
        # What the MCP SDK server does: an exact match, port included.
        assert redirect in registered[params["client_id"]]
        authorized.append(redirect)
        target = f"{redirect}?code=c&state={params['state']}"
        threading.Thread(
            target=lambda: urllib.request.urlopen(target, timeout=5).read(),
            daemon=True,
        ).start()
        return True

    monkeypatch.setattr("gptme.mcp.oauth.webbrowser.open", browser)
    handler = build_oauth_provider(
        "demo", URL, config_dir=tmp_path, can_prompt=can_prompt, timeout=10
    )
    assert handler is not None

    async def call() -> int:
        async with httpx.AsyncClient(
            transport=httpx.MockTransport(server), auth=handler.provider
        ) as client:
            return (await client.get(URL)).status_code

    try:
        if can_prompt:
            assert asyncio.run(call()) == 200
            assert authorized == [handler.receiver.redirect_uri]
        else:
            # Nobody can authorize: keep the registration another process uses.
            with pytest.raises(OAuthLoginUnavailable):
                asyncio.run(call())
            assert "fresh" not in registered
    finally:
        close_oauth_provider(handler)
        blocker.close()
    info = asyncio.run(storage.get_client_info())
    assert info is not None
    assert info.client_id == ("fresh" if can_prompt else "stored")


def test_unreadable_file_does_not_drop_a_token_for_a_known_client(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """An unreadable file says nothing about the registration: keep the new token."""

    async def run() -> None:
        path = tmp_path / "t.json"
        await FileTokenStorage(path).set_client_info(_client_info())
        storage = FileTokenStorage(path)
        await storage.get_client_info()
        _fail_next_read(monkeypatch, path, PermissionError(13, "Permission denied"))
        await storage.set_tokens(_token("rotated"))
        stored = await FileTokenStorage(path).get_tokens()
        assert stored is not None and stored.access_token == "rotated"
        # The replaced file keeps the registration, so the token is not orphaned
        # and a later refresh in the same session still persists.
        assert await FileTokenStorage(path).get_client_info() is not None
        await storage.set_tokens(_token("rotated-again"))
        stored = await FileTokenStorage(path).get_tokens()
        assert stored is not None and stored.access_token == "rotated-again"

    asyncio.run(run())


def test_unreadable_file_recovery_publishes_this_sessions_pair(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """Recovery cannot see a newer registration: it publishes a coherent pair."""
    from mcp.shared.auth import OAuthClientInformationFull

    async def run() -> None:
        path = tmp_path / "t.json"
        await FileTokenStorage(path).set_client_info(_client_info())
        a = FileTokenStorage(path)
        assert (await a.get_client_info()).client_id == "client-1"  # type: ignore[union-attr]
        b = FileTokenStorage(path)
        await b.set_client_info(
            OAuthClientInformationFull(
                client_id="client-2",
                redirect_uris=[AnyUrl("http://127.0.0.1:1234/callback")],
            )
        )
        await b.set_tokens(_token("b-token"))

        _fail_next_read(monkeypatch, path, PermissionError(13, "Permission denied"))
        await a.set_tokens(_token("a-token"))

        def stored_pair() -> tuple[str | None, str | None]:
            data = json.loads(path.read_text(encoding="utf-8"))
            return data["client_info"]["client_id"], data["tokens"]["access_token"]

        # A's registration and the tokens issued under it, never A's tokens
        # paired with B's client.
        assert stored_pair() == ("client-1", "a-token")
        # B's next refresh is refused as a registration change, so the pair
        # stays coherent.
        await b.set_tokens(_token("b-rotated"))
        assert stored_pair() == ("client-1", "a-token")

    asyncio.run(run())


def test_token_save_syncs_directory_after_replace(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """A rotated refresh token must survive power loss, not just a crash."""
    import gptme.mcp.oauth as oauth_mod

    events: list[str] = []
    real_replace = os.replace

    def replace(src, dst):
        events.append("replace")
        return real_replace(src, dst)

    monkeypatch.setattr(oauth_mod.os, "replace", replace)
    monkeypatch.setattr(
        oauth_mod, "fsync_directory", lambda d: events.append(f"dir:{d}")
    )
    asyncio.run(FileTokenStorage(tmp_path / "t.json").set_tokens(_token()))
    assert events == ["replace", f"dir:{tmp_path}"]


def test_storage_oserror_is_recorded_and_names_the_token_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """The transport swallows auth-flow errors: an EIO must reach ``last_error``."""
    import httpx

    from gptme.mcp.client import _describe_oauth_error, _refused_headers_note

    monkeypatch.delenv("GPTME_MCP_OAUTH", raising=False)
    handler = build_oauth_provider(
        "demo", URL, config_dir=tmp_path, can_prompt=False, timeout=1
    )
    assert handler is not None

    async def failing_flow(self, request):
        raise OSError(5, "Input/output error reading /x/t.json")
        yield request  # pragma: no cover - makes this an async generator

    monkeypatch.setattr(
        "mcp.client.auth.OAuthClientProvider.async_auth_flow", failing_flow
    )

    async def run() -> None:
        flow = handler.provider.async_auth_flow(httpx.Request("GET", URL))
        with pytest.raises(OSError, match="t.json"):
            await flow.__anext__()

    try:
        asyncio.run(run())
    finally:
        close_oauth_provider(handler)
    assert isinstance(handler.last_error, OSError)
    assert "t.json" in _describe_oauth_error(handler.last_error)
    # No request was sent, so the configured headers are not to blame.
    assert _refused_headers_note(handler.last_error, {"X-Api-Key": "k"}) == ""


def _static_server(**kw):
    from gptme.config import MCPServerConfig

    return MCPServerConfig(name="demo", url=URL, **kw)


def test_static_client_is_none_without_client_id():
    from gptme.mcp.oauth import static_oauth_client

    assert static_oauth_client(_static_server()) is None


def test_static_client_requires_a_redirect_port(monkeypatch: pytest.MonkeyPatch):
    from gptme.mcp.oauth import MCPOAuthError, static_oauth_client

    monkeypatch.delenv("GPTME_MCP_OAUTH", raising=False)
    with pytest.raises(MCPOAuthError, match="oauth_redirect_port"):
        static_oauth_client(_static_server(oauth_client_id="abc"))


def test_static_client_reads_secret_from_the_named_env(
    monkeypatch: pytest.MonkeyPatch,
):
    from gptme.mcp.oauth import MCPOAuthError, static_oauth_client

    monkeypatch.delenv("GPTME_MCP_OAUTH", raising=False)
    server = _static_server(
        oauth_client_id="abc",
        oauth_redirect_port=_free_port(),
        oauth_client_secret_env="DEMO_SECRET",
    )
    from gptme.config.models import MCPConfig, UserConfig

    monkeypatch.setattr(
        "gptme.config.user.load_user_config",
        lambda: UserConfig(mcp=MCPConfig(servers=[server])),
    )
    monkeypatch.delenv("DEMO_SECRET", raising=False)
    with pytest.raises(MCPOAuthError, match="DEMO_SECRET"):
        static_oauth_client(server)
    monkeypatch.setenv("DEMO_SECRET", "s3cret")
    client = static_oauth_client(server)
    assert client is not None
    assert client.client_secret == "s3cret"
    assert client.client_info().token_endpoint_auth_method == "client_secret_post"


def test_static_client_is_used_instead_of_registration(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    from gptme.mcp.oauth import StaticClientTokenStorage, StaticOAuthClient

    monkeypatch.delenv("GPTME_MCP_OAUTH", raising=False)
    port = _free_port()
    static = StaticOAuthClient("abc", port, client_secret="s3cret")
    handler = build_oauth_provider(
        "demo", URL, config_dir=tmp_path, can_prompt=False, static_client=static
    )
    assert handler is not None
    try:
        redirect_uris = handler.provider.context.client_metadata.redirect_uris
        assert redirect_uris is not None
        assert str(redirect_uris[0]) == f"http://127.0.0.1:{port}/callback"
        storage = handler.provider.context.storage
        assert isinstance(storage, StaticClientTokenStorage)
        info = asyncio.run(storage.get_client_info())
        assert info is not None
        assert info.client_id == "abc"
        assert info.client_secret == "s3cret"
        # A registration result never replaces the configured client.
        asyncio.run(storage.set_client_info(_client_info()))
        info = asyncio.run(storage.get_client_info())
        assert info is not None
        assert info.client_id == "abc"
        # The secret is not written to disk, and tokens for this client persist.
        assert "s3cret" not in storage.path.read_text()
        asyncio.run(storage.set_tokens(_token()))
        assert asyncio.run(storage.get_tokens()) is not None
    finally:
        close_oauth_provider(handler)


def test_changing_the_static_client_discards_old_tokens(tmp_path: Path):
    from gptme.mcp.oauth import StaticClientTokenStorage, StaticOAuthClient

    path = tmp_path / "tokens.json"
    first = StaticClientTokenStorage(path, StaticOAuthClient("abc", 4321))
    asyncio.run(first.get_client_info())
    asyncio.run(first.set_tokens(_token()))
    second = StaticClientTokenStorage(path, StaticOAuthClient("xyz", 4321))
    # The SDK loads tokens BEFORE loading client info.
    assert asyncio.run(second.get_tokens()) is None
    asyncio.run(second.get_client_info())
    assert asyncio.run(second.get_tokens()) is None


def test_static_client_refuses_a_taken_port(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    import socket

    from gptme.mcp.oauth import MCPOAuthError, StaticOAuthClient

    monkeypatch.delenv("GPTME_MCP_OAUTH", raising=False)
    with socket.socket() as busy:
        busy.bind(("127.0.0.1", 0))
        busy.listen()
        port = busy.getsockname()[1]
        handler = build_oauth_provider(
            "demo",
            URL,
            config_dir=tmp_path,
            can_prompt=True,
            static_client=StaticOAuthClient("abc", port),
        )
        assert handler is not None
        try:
            redirect = handler.provider.context.redirect_handler
            assert redirect is not None

            async def authorize() -> None:
                await redirect("https://example.com")

            with pytest.raises(MCPOAuthError, match="in use"):
                asyncio.run(authorize())
            assert isinstance(handler.last_error, OAuthLoginUnavailable)
        finally:
            close_oauth_provider(handler)


def test_static_client_disabled_ignores_invalid_config(monkeypatch: pytest.MonkeyPatch):
    from gptme.mcp.oauth import static_oauth_client

    monkeypatch.setenv("GPTME_MCP_OAUTH", "0")
    assert static_oauth_client(_static_server(oauth_client_id="abc")) is None


def test_static_secret_requires_matching_user_config(monkeypatch: pytest.MonkeyPatch):
    from gptme.config.models import UserConfig
    from gptme.mcp.oauth import MCPOAuthError, static_oauth_client

    monkeypatch.setattr("gptme.config.user.load_user_config", lambda: UserConfig())
    monkeypatch.delenv("GPTME_MCP_OAUTH", raising=False)
    monkeypatch.setenv("DEMO_SECRET", "synthetic-secret")
    server = _static_server(
        oauth_client_id="abc",
        oauth_redirect_port=4321,
        oauth_client_secret_env="DEMO_SECRET",
    )
    with pytest.raises(MCPOAuthError, match="user config"):
        static_oauth_client(server)


def test_static_cached_token_works_while_redirect_port_is_busy(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    import httpx

    from gptme.mcp.oauth import StaticOAuthClient

    monkeypatch.delenv("GPTME_MCP_OAUTH", raising=False)
    blocker = LoopbackReceiver()
    port = urlsplit(blocker.redirect_uri).port
    assert port is not None
    handler = None
    try:
        handler = build_oauth_provider(
            "demo",
            URL,
            config_dir=tmp_path,
            can_prompt=True,
            static_client=StaticOAuthClient("abc", port),
        )
        assert handler is not None
        storage = handler.provider.context.storage
        asyncio.run(storage.get_client_info())
        asyncio.run(storage.set_tokens(_token("cached")))

        def server(request: httpx.Request) -> httpx.Response:
            assert request.headers["Authorization"] == "Bearer cached"
            return httpx.Response(200)

        async def call() -> None:
            assert handler is not None
            async with httpx.AsyncClient(
                transport=httpx.MockTransport(server),
                auth=handler.provider,
            ) as client:
                assert (await client.get(URL)).status_code == 200

        asyncio.run(call())
    finally:
        close_oauth_provider(handler)
        blocker.close()


@pytest.mark.parametrize(
    "change",
    [
        {"url": "https://other.example/mcp"},
        {"oauth_client_id": "other-client"},
        {"oauth_redirect_port": 4322},
        {"oauth_client_secret_env": "OTHER_SECRET"},
    ],
)
def test_static_secret_rejects_changed_user_definition(
    monkeypatch: pytest.MonkeyPatch,
    change: dict,
):
    from dataclasses import replace

    from gptme.config.models import MCPConfig, UserConfig
    from gptme.mcp.oauth import MCPOAuthError, static_oauth_client

    monkeypatch.delenv("GPTME_MCP_OAUTH", raising=False)
    approved = _static_server(
        oauth_client_id="abc",
        oauth_redirect_port=4321,
        oauth_client_secret_env="DEMO_SECRET",
    )
    monkeypatch.setattr(
        "gptme.config.user.load_user_config",
        lambda: UserConfig(mcp=MCPConfig(servers=[approved])),
    )
    with pytest.raises(MCPOAuthError, match="user config"):
        static_oauth_client(replace(approved, **change))


def test_static_and_dynamic_clients_do_not_share_token_storage(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    from gptme.mcp.oauth import StaticOAuthClient

    monkeypatch.delenv("GPTME_MCP_OAUTH", raising=False)
    static = build_oauth_provider(
        "demo",
        URL,
        config_dir=tmp_path,
        static_client=StaticOAuthClient("abc", _free_port()),
    )
    dynamic = build_oauth_provider("demo", URL, config_dir=tmp_path)
    assert static is not None and dynamic is not None
    try:
        asyncio.run(static.provider.context.storage.get_client_info())
        asyncio.run(static.provider.context.storage.set_tokens(_token()))
        assert asyncio.run(dynamic.provider.context.storage.get_client_info()) is None
        assert asyncio.run(dynamic.provider.context.storage.get_tokens()) is None
    finally:
        close_oauth_provider(static)
        close_oauth_provider(dynamic)


def test_static_authorization_retries_a_previously_occupied_port(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    from gptme.mcp.oauth import StaticOAuthClient

    monkeypatch.delenv("GPTME_MCP_OAUTH", raising=False)
    monkeypatch.setattr("gptme.mcp.oauth.webbrowser.open", lambda url: True)
    blocker = LoopbackReceiver()
    port = urlsplit(blocker.redirect_uri).port
    assert port is not None
    handler = build_oauth_provider(
        "demo",
        URL,
        config_dir=tmp_path,
        can_prompt=True,
        static_client=StaticOAuthClient("abc", port),
    )
    assert handler is not None
    blocker.close()
    redirect = handler.provider.context.redirect_handler
    assert redirect is not None

    async def authorize() -> None:
        await redirect("https://example.com/authorize")

    try:
        asyncio.run(authorize())
        assert handler.receiver.redirect_uri == f"http://127.0.0.1:{port}/callback"
    finally:
        close_oauth_provider(handler)
