"""An MCP sign-in lasts as long as its stored refresh token, across sessions."""

from __future__ import annotations

import asyncio
import errno
import itertools
import json
import os
import pathlib
import subprocess
import sys
import threading
import time
from typing import TYPE_CHECKING
from urllib.parse import parse_qs, parse_qsl, urlencode, urlsplit

import httpx
import pytest
from mcp.client.auth import OAuthFlowError
from mcp.shared.auth import OAuthToken

if TYPE_CHECKING:
    from pathlib import Path

from gptme.mcp.oauth import (
    FileTokenStorage,
    OAuthLoginUnavailable,
    OAuthSignInBusy,
    StaticOAuthClient,
    build_oauth_provider,
    close_oauth_provider,
    token_storage_path,
)

URL = "https://mcp.example.com/mcp"
AUTH = "https://login.example.com"
OTHER = "https://other-login.example.net"


class FakeServer:
    """An MCP server whose separate sign-in server rotates refresh tokens."""

    def __init__(self) -> None:
        self._count = itertools.count(1)
        self.access: set[str] = set()
        self.refresh: set[str] = set()
        self.sent_refresh: list[str] = []
        self.browser = 0
        self.registered = 0
        self.redirect_uris: dict[str, list[str]] = {}
        self.refresh_status = 200
        self.return_refresh_token = True
        self.accept_new_tokens = True
        self.scope_required = False
        self.revoke_on_reuse = False
        self.on_refresh = lambda: None
        # The MCP server starts naming another sign-in server.
        self.names_other_server = False
        # The sign-in server's description can't be read (HTTP status).
        self.metadata_status: int | None = None
        # Refresh tokens that reached a server other than AUTH's token endpoint.
        self.misdelivered: list[tuple[str, str]] = []

    def _foreign(self, request: httpx.Request) -> httpx.Response | None:
        """Serve the servers a refresh token must never reach."""
        url = str(request.url)
        if url.startswith(f"{OTHER}/.well-known/"):
            return httpx.Response(
                200,
                json={
                    "issuer": OTHER,
                    "authorization_endpoint": f"{OTHER}/authorize",
                    "token_endpoint": f"{OTHER}/token",
                    "registration_endpoint": f"{OTHER}/register",
                    "code_challenge_methods_supported": ["S256"],
                },
            )
        if url.startswith(("https://mcp.example.com/", OTHER)) and url != URL:
            if "well-known" in url:
                return None
            form = dict(parse_qsl(request.content.decode()))
            if "refresh_token" in form:
                self.misdelivered.append((url, form["refresh_token"]))
            return httpx.Response(400, json={"error": "invalid_grant"})
        return None

    def _tokens(self) -> httpx.Response:
        n = next(self._count)
        body = {"access_token": f"a{n}", "token_type": "Bearer", "expires_in": 3600}
        if self.accept_new_tokens:
            self.access.add(f"a{n}")
        if self.return_refresh_token:
            body["refresh_token"] = f"r{n}"
            self.refresh.add(f"r{n}")
        return httpx.Response(200, json=body)

    def __call__(self, request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if (foreign := self._foreign(request)) is not None:
            return foreign
        if self.metadata_status and url.startswith(f"{AUTH}/.well-known/"):
            return httpx.Response(self.metadata_status)
        if url == URL:
            token = request.headers.get("Authorization", "").removeprefix("Bearer ")
            if token not in self.access:
                return httpx.Response(
                    401, headers={"WWW-Authenticate": 'Bearer scope="read"'}
                )
            if self.scope_required:
                challenge = 'Bearer error="insufficient_scope", scope="write"'
                return httpx.Response(403, headers={"WWW-Authenticate": challenge})
            return httpx.Response(200, json={})
        if url.startswith("https://mcp.example.com/.well-known/oauth-protected"):
            named = OTHER if self.names_other_server else AUTH
            return httpx.Response(
                200, json={"resource": URL, "authorization_servers": [named]}
            )
        if url.startswith(f"{AUTH}/.well-known/"):
            return httpx.Response(
                200,
                json={
                    "issuer": AUTH,
                    "authorization_endpoint": f"{AUTH}/authorize",
                    "token_endpoint": f"{AUTH}/oauth/token",
                    "registration_endpoint": f"{AUTH}/register",
                    "code_challenge_methods_supported": ["S256"],
                },
            )
        if url == f"{AUTH}/register":
            self.registered += 1
            client = json.loads(request.content)
            client_id = f"client-{self.registered}"
            self.redirect_uris[client_id] = client["redirect_uris"]
            return httpx.Response(201, json={**client, "client_id": client_id})
        if url == f"{AUTH}/oauth/token":
            form = dict(parse_qsl(request.content.decode()))
            if form["grant_type"] == "authorization_code":
                return self._tokens()
            token = form["refresh_token"]
            self.sent_refresh.append(token)
            self.on_refresh()
            if self.refresh_status != 200:
                return httpx.Response(self.refresh_status)
            if token not in self.refresh:
                if self.revoke_on_reuse:
                    self.access.clear()
                    self.refresh.clear()
                return httpx.Response(400, json={"error": "invalid_grant"})
            if self.return_refresh_token:
                self.refresh.discard(token)
            return self._tokens()
        return httpx.Response(404)

    def open_browser(self, url: str) -> bool:
        """Approve the sign-in the way a person would."""
        import urllib.request

        self.browser += 1
        query = parse_qs(urlsplit(url).query)
        if self.scope_required:
            assert "write" in query.get("scope", [""])[0].split()
            self.scope_required = False
        registered = self.redirect_uris[query["client_id"][0]]
        assert query["redirect_uri"][0] in registered
        back = urlencode({"code": "c", "state": query["state"][0]})
        target = f"{query['redirect_uri'][0]}?{back}"
        threading.Thread(
            target=lambda: urllib.request.urlopen(target, timeout=5).read(),
            daemon=True,
        ).start()
        return True


class Session:
    """One gptme process using the MCP server."""

    def __init__(
        self,
        server: FakeServer,
        config: Path,
        can_prompt=True,
        *,
        timeout: float = 10,
        sign_in_wait: float = 60,
    ) -> None:
        self.server = server
        handler = build_oauth_provider(
            "srv",
            URL,
            config_dir=config,
            can_prompt=can_prompt,
            timeout=timeout,
            sign_in_wait=sign_in_wait,
        )
        assert handler is not None
        self.handler = handler

    async def _send(self, request: httpx.Request) -> httpx.Response:
        response = self.server(request)
        for _ in range(5):  # let other tasks run, as a real network would
            await asyncio.sleep(0)
        return response

    async def call(self) -> int:
        async with httpx.AsyncClient(
            transport=httpx.MockTransport(self._send), auth=self.handler.provider
        ) as client:
            return (await client.post(URL, json={"hello": 1})).status_code

    def expire(self) -> None:
        """Let an hour pass: the token this session holds has run out."""
        self.server.access.clear()
        context = self.handler.provider.context
        if context.token_expiry_time:  # unknown for a token read from disk
            context.token_expiry_time = 1.0


@pytest.fixture
def server(monkeypatch: pytest.MonkeyPatch) -> FakeServer:
    monkeypatch.delenv("GPTME_MCP_OAUTH", raising=False)
    monkeypatch.setattr("gptme.mcp.oauth._RENEWED_ELSEWHERE_WAIT_S", 0.2)
    fake = FakeServer()
    monkeypatch.setattr("gptme.mcp.oauth.webbrowser.open", fake.open_browser)
    return fake


@pytest.fixture
def session(server: FakeServer, tmp_path: Path):
    """Start sessions that share one config folder."""
    started: list[Session] = []

    def start(
        can_prompt: bool = True, *, timeout: float = 10, sign_in_wait: float = 60
    ) -> Session:
        started.append(
            Session(
                server, tmp_path, can_prompt, timeout=timeout, sign_in_wait=sign_in_wait
            )
        )
        return started[-1]

    yield start
    for s in started:
        close_oauth_provider(s.handler)


@pytest.mark.parametrize("can_prompt", [True, False])
def test_new_session_refreshes_an_expired_sign_in(server, session, can_prompt):
    async def run() -> None:
        first = session()
        assert await first.call() == 200
        close_oauth_provider(first.handler)
        server.access.clear()

        assert await session(can_prompt).call() == 200
        assert server.sent_refresh == ["r1"]
        assert (server.browser, server.registered) == (1, 1)

    asyncio.run(run())


def test_refresh_works_while_another_session_holds_the_redirect_port(server, session):
    async def run() -> None:
        first = session()  # keeps listening on the registered port
        assert await first.call() == 200
        server.access.clear()

        assert await session().call() == 200
        assert (server.browser, server.registered) == (1, 1)

    asyncio.run(run())


def test_changed_sign_in_server_registers_this_sessions_redirect(
    server, session, tmp_path: Path
):
    """The old server's refresh token is useless there, and so is its client."""
    from mcp.shared.auth import OAuthClientInformationFull

    if "issuer" not in OAuthClientInformationFull.model_fields:
        pytest.skip("this mcp version doesn't record the sign-in server")

    async def run() -> None:
        first = session()  # keeps listening on the registered port
        assert await first.call() == 200
        path = token_storage_path("srv", URL, config_dir=tmp_path)
        data = json.loads(path.read_text(encoding="utf-8"))
        data["client_info"]["issuer"] = "https://old-login.example.com"
        path.write_text(json.dumps(data), encoding="utf-8")
        server.access.clear()

        assert await session().call() == 200
        assert server.sent_refresh == []
        assert (server.browser, server.registered) == (2, 2)

    asyncio.run(run())


def test_running_sessions_never_reuse_a_spent_refresh_token(server, session):
    async def run() -> None:
        a, b = session(), session()
        assert await a.call() == 200
        assert await b.call() == 200
        for s in (a, b, a, b):
            s.expire()
            assert await s.call() == 200
        assert server.sent_refresh == ["r1", "r2", "r3", "r4"]
        assert server.browser == 1

    asyncio.run(run())


@pytest.mark.parametrize("access_only", [True, False])
@pytest.mark.parametrize("known_expiry", [True, False])
def test_running_session_tries_the_access_token_saved_elsewhere(
    server, session, access_only, known_expiry
):
    async def run() -> None:
        a, b = session(), session(can_prompt=False)
        assert await a.call() == 200
        assert await b.call() == 200
        server.access.clear()
        if access_only:
            server.refresh.clear()
            server.return_refresh_token = False
        assert await a.call() == 200
        assert server.sent_refresh == ["r1"]

        if known_expiry:
            b.handler.provider.context.token_expiry_time = 1.0
        assert await b.call() == 200
        assert await b.call() == 200
        assert server.sent_refresh == ["r1"]
        assert server.browser == (2 if access_only else 1)

    asyncio.run(run())


@pytest.mark.parametrize("revoke_on_reuse", [True, False])
def test_sessions_starting_together_share_one_renewed_sign_in(
    server, session, revoke_on_reuse
):
    """Only one session spends the refresh token, even on strict servers."""
    server.revoke_on_reuse = revoke_on_reuse

    async def run() -> None:
        first = session()
        assert await first.call() == 200
        server.access.clear()

        started = [session(can_prompt=False) for _ in range(4)]
        assert await asyncio.gather(*(s.call() for s in started)) == [200] * 4
        assert server.sent_refresh == ["r1"]
        assert server.browser == 1

    asyncio.run(run())


@pytest.mark.parametrize("status", [400, 500])
def test_refused_refresh_asks_for_a_new_sign_in_once(server, session, status):
    async def run() -> None:
        assert await session().call() == 200
        server.access.clear()
        server.refresh_status = status

        assert await session().call() == 200
        assert server.sent_refresh == ["r1"]
        assert server.browser == 2

    asyncio.run(run())


@pytest.mark.slow
def test_cancelled_replacement_registration_does_not_mix_client_tokens(
    server, session, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    async def run() -> None:
        first = session()
        assert await first.call() == 200
        server.scope_required = True
        replacement = session()

        def cancel(url: str) -> bool:
            replacement.handler.receiver.close()
            return False

        monkeypatch.setattr("gptme.mcp.oauth.webbrowser.open", cancel)
        with pytest.raises(OAuthLoginUnavailable):
            await replacement.call()
        path = token_storage_path("srv", URL, config_dir=tmp_path)
        cancelled = json.loads(path.read_text(encoding="utf-8"))
        assert cancelled["client_info"]["client_id"] == "client-2"
        assert "tokens" not in cancelled

        monkeypatch.setattr("gptme.mcp.oauth.webbrowser.open", server.open_browser)
        server.scope_required = False
        # Cancelling another session's consent must not discard this session's
        # still-working access token or start another browser sign-in.
        assert await first.call() == 200
        assert server.browser == 1
        assert json.loads(path.read_text(encoding="utf-8")) == cancelled
        first.expire()
        assert await first.call() == 200
        assert server.sent_refresh == []  # never spend client-1's refresh token
        saved = json.loads(path.read_text(encoding="utf-8"))
        assert saved["client_info"]["client_id"] == "client-3"
        assert saved["tokens"]["access_token"] == "a2"

    asyncio.run(run())


@pytest.mark.parametrize("can_prompt", [True, False])
@pytest.mark.parametrize("cache_tokens", [None, {"access_token": 42}])
def test_running_session_keeps_valid_tokens_when_the_cache_loses_them(
    server, session, tmp_path: Path, can_prompt, cache_tokens
):
    async def run() -> None:
        assert await session().call() == 200
        running = session(can_prompt=can_prompt)
        assert await running.call() == 200
        path = token_storage_path("srv", URL, config_dir=tmp_path)
        data = json.loads(path.read_text(encoding="utf-8"))
        data["tokens"] = cache_tokens
        path.write_text(json.dumps(data), encoding="utf-8")

        assert await running.call() == 200
        assert await running.call() == 200
        assert server.browser == 1
        assert server.sent_refresh == []
        assert json.loads(path.read_text(encoding="utf-8")) == data

    asyncio.run(run())


def test_refused_refresh_in_a_running_session_is_not_repeated(server, session):
    async def run() -> None:
        s = session()
        assert await s.call() == 200
        s.expire()
        server.refresh.clear()

        assert await s.call() == 200
        assert server.sent_refresh == ["r1"]
        assert server.browser == 2

    asyncio.run(run())


@pytest.mark.slow
def test_browser_consent_does_not_block_a_working_session(server, session, monkeypatch):
    async def run() -> None:
        a, b = session(), session(can_prompt=False)
        assert await a.call() == 200
        assert await b.call() == 200
        replacement = session()
        original_send = replacement._send
        entered, release = asyncio.Event(), asyncio.Event()

        async def need_scope(request: httpx.Request) -> httpx.Response:
            if str(request.url) == URL and "Authorization" in request.headers:
                return httpx.Response(
                    403,
                    headers={
                        "WWW-Authenticate": 'Bearer error="insufficient_scope", scope="write"'
                    },
                )
            return await original_send(request)

        async def consent() -> tuple[str, str | None]:
            entered.set()
            await release.wait()
            raise OAuthLoginUnavailable("cancelled consent")

        monkeypatch.setattr(replacement, "_send", need_scope)
        monkeypatch.setattr("gptme.mcp.oauth.webbrowser.open", lambda url: True)
        monkeypatch.setattr(
            replacement.handler.provider.context, "callback_handler", consent
        )
        waiting = asyncio.create_task(replacement.call())
        try:
            await asyncio.wait_for(entered.wait(), timeout=2)
            assert await asyncio.wait_for(b.call(), timeout=1) == 200
            assert await asyncio.wait_for(a.call(), timeout=1) == 200
            assert server.sent_refresh == []
        finally:
            release.set()
            with pytest.raises(OAuthLoginUnavailable, match="cancelled consent"):
                await waiting

    asyncio.run(run())


@pytest.mark.slow
def test_a_waiting_tool_request_does_not_block_another_session(
    server, session, monkeypatch
):
    async def run() -> None:
        a, b = session(), session(can_prompt=False)
        assert await a.call() == 200
        assert await b.call() == 200
        entered, release = asyncio.Event(), asyncio.Event()
        original_send = a._send

        async def slow(request: httpx.Request) -> httpx.Response:
            if str(request.url) == URL:
                entered.set()
                await release.wait()
            return await original_send(request)

        monkeypatch.setattr(a, "_send", slow)
        waiting = asyncio.create_task(a.call())
        try:
            await asyncio.wait_for(entered.wait(), timeout=2)
            assert await asyncio.wait_for(b.call(), timeout=1) == 200
        finally:
            release.set()
            assert await waiting == 200

    asyncio.run(run())


@pytest.mark.slow
def test_another_process_holds_the_sign_in_lock_until_it_finishes(
    server, session, tmp_path: Path
):
    asyncio.run(session().call())
    server.access.clear()
    path = token_storage_path("srv", URL, config_dir=tmp_path)
    script = """
import asyncio, sys
from pathlib import Path
from gptme.mcp.oauth import _sign_in_lock
async def main():
    async with _sign_in_lock(Path(sys.argv[1])):
        print("locked", flush=True)
        await asyncio.to_thread(sys.stdin.read)
asyncio.run(main())
"""
    with subprocess.Popen(
        [sys.executable, "-c", script, str(path)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
    ) as child:
        assert child.stdout is not None and child.stdin is not None
        stdin = child.stdin
        try:
            assert child.stdout.readline() == "locked\n"

            async def run() -> None:
                pending = asyncio.create_task(session(can_prompt=False).call())
                await asyncio.sleep(0.1)
                assert not pending.done()
                pending.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await pending
                pending = asyncio.create_task(session(can_prompt=False).call())
                await asyncio.sleep(0.1)
                assert not pending.done()  # cancelling did not unlock the child
                stdin.close()
                assert await asyncio.wait_for(pending, timeout=10) == 200

            asyncio.run(run())
        finally:
            stdin.close()
        assert child.wait(timeout=10) == 0
    assert server.sent_refresh == ["r1"]


@pytest.mark.slow
@pytest.mark.parametrize("outcome", ["cancelled", "approved"])
@pytest.mark.parametrize("known_expiry", [True, False])
@pytest.mark.parametrize("share_provider", [False, True])
def test_waiting_behind_an_unanswered_consent_page_is_bounded(
    server, session, monkeypatch, tmp_path: Path, known_expiry, outcome, share_provider
):
    """A real sign-in waits for consent; another session that needs the lock to
    refresh gives up in time, and goes on once the consent ends either way."""

    async def run() -> None:
        first = session()
        assert await first.call() == 200
        close_oauth_provider(first.handler)  # free the registered redirect port
        consenting = session(sign_in_wait=0.3)
        waiter = (
            consenting
            if share_provider
            else session(can_prompt=False, sign_in_wait=0.3)
        )
        assert await waiter.call() == 200
        urls: list[str] = []
        opened = asyncio.Event()

        def open_browser(url: str) -> bool:
            urls.append(url)
            opened.set()  # nobody approves yet
            return True

        monkeypatch.setattr("gptme.mcp.oauth.webbrowser.open", open_browser)
        server.access.clear()
        server.refresh_status = 503  # the consenting session's refresh fails
        pending = asyncio.create_task(consenting.call())
        path = token_storage_path("srv", URL, config_dir=tmp_path)
        note = path.with_name(f".{path.name}.sign-in.json")
        try:
            await asyncio.wait_for(opened.wait(), timeout=5)
            assert json.loads(note.read_text())["pid"] == os.getpid()
            server.refresh_status = 200
            if known_expiry:
                waiter.handler.provider.context.token_expiry_time = 1.0
            with pytest.raises(OAuthSignInBusy, match=rf"pid {os.getpid()}\b"):
                await asyncio.wait_for(waiter.call(), timeout=5)
            assert isinstance(waiter.handler.last_error, OAuthSignInBusy)
            assert "in the browser" in str(waiter.handler.last_error)
            assert server.sent_refresh == ["r1"]  # only the failed one
            assert not pending.done()  # giving up did not end the other sign-in
            if outcome == "approved":
                server.open_browser(urls[0])
                assert await asyncio.wait_for(pending, timeout=5) == 200
        finally:
            if not pending.done():
                pending.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await pending
        assert not note.exists()
        # The lock is free again: the waiter uses the new sign-in or refreshes.
        assert await asyncio.wait_for(waiter.call(), timeout=5) == 200
        expected = ["r1"] if outcome == "approved" else ["r1", "r1"]
        assert server.sent_refresh == expected
        assert server.browser == (2 if outcome == "approved" else 1)

    asyncio.run(run())


@pytest.mark.slow
def test_another_process_in_consent_is_named_when_the_wait_ends(
    server, session, tmp_path: Path
):
    asyncio.run(session().call())
    server.access.clear()
    path = token_storage_path("srv", URL, config_dir=tmp_path)
    note = path.with_name(f".{path.name}.sign-in.json")
    note.write_text(json.dumps({"pid": os.getpid(), "since": 0, "until": 2e9}))
    gone = subprocess.Popen([sys.executable, "-c", ""])
    gone.wait()
    script = """
import asyncio, sys
from pathlib import Path
from gptme.mcp.oauth import _note_consent, _sign_in_lock
async def main():
    path = Path(sys.argv[1])
    async with _sign_in_lock(path):
        print("locked", flush=True)
        await asyncio.to_thread(sys.stdin.readline)
        _note_consent(path, 300)
        print("consent", flush=True)
        await asyncio.to_thread(sys.stdin.read)
asyncio.run(main())
"""
    with subprocess.Popen(
        [sys.executable, "-c", script, str(path)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
    ) as child:
        assert child.stdout is not None and child.stdin is not None
        stdin, stdout = child.stdin, child.stdout
        try:
            assert stdout.readline() == "locked\n"
            assert not note.exists()  # the new holder removed the stale note

            async def run() -> None:
                waiter = session(can_prompt=False, sign_in_wait=0.3)
                with pytest.raises(OAuthSignInBusy, match="renewing its sign-in"):
                    await asyncio.wait_for(waiter.call(), timeout=5)
                # A note left by a killed session, next to an older holder
                # that never removes notes, does not name that session.
                for stale in (
                    {"pid": child.pid, "since": 0, "until": 0},
                    {"pid": gone.pid, "since": 0, "until": time.time() + 300},
                ):
                    note.write_text(json.dumps(stale))
                    with pytest.raises(OAuthSignInBusy, match="renewing its sign-in"):
                        await asyncio.wait_for(waiter.call(), timeout=5)
                note.unlink()
                stdin.write("\n")
                stdin.flush()
                assert stdout.readline() == "consent\n"
                with pytest.raises(OAuthSignInBusy, match=rf"pid {child.pid}\b"):
                    await asyncio.wait_for(waiter.call(), timeout=5)
                stdin.close()
                assert await asyncio.wait_for(waiter.call(), timeout=10) == 200

            asyncio.run(run())
        finally:
            stdin.close()
        assert child.wait(timeout=10) == 0
    assert not note.exists()
    assert server.sent_refresh == ["r1"]


@pytest.mark.parametrize("known_expiry", [True, False])
def test_takeover_read_error_keeps_the_refresh_refusal_path(
    server, session, known_expiry
):
    async def run() -> None:
        first = session()
        assert await first.call() == 200
        close_oauth_provider(first.handler)
        late = session(can_prompt=False)
        assert await late.call() == 200
        if known_expiry:
            late.handler.provider.context.token_expiry_time = 1.0
        server.access.clear()
        server.refresh_status = 400
        original_send = late._send
        storage = late.handler.provider.context.storage
        read_tokens = storage.get_tokens
        injected = False

        async def send(request: httpx.Request) -> httpx.Response:
            response = await original_send(request)
            if parse_qs(request.content.decode()).get("grant_type") == [
                "refresh_token"
            ]:

                async def fail_once():
                    nonlocal injected
                    storage.get_tokens = read_tokens
                    injected = True
                    raise OSError("temporary cache-read failure during takeover")

                storage.get_tokens = fail_once
            return response

        late._send = send
        with pytest.raises(OAuthLoginUnavailable):
            await late.call()
        assert injected
        assert not any(isinstance(error, OSError) for error in late.handler.errors)

    asyncio.run(run())


def test_takeover_resource_retry_releases_the_credential_lock(server, session):
    async def run() -> None:
        late = session()
        assert await late.call() == 200
        winner = session(can_prompt=False)
        late.expire()
        assert await winner.call() == 200
        entered = asyncio.Event()
        resume = asyncio.Event()
        original_send = late._send

        async def send(request: httpx.Request) -> httpx.Response:
            response = await original_send(request)
            if str(request.url) == URL and response.status_code == 200:
                entered.set()
                await resume.wait()  # a tool call waiting for response headers
            return response

        late._send = send
        pending = asyncio.create_task(late.call())
        try:
            await asyncio.wait_for(entered.wait(), timeout=2)
            winner.expire()
            winner.handler.provider.context.token_expiry_time = 1.0
            # The first client took over a2 and retried the resource. That
            # nested yield must pass through the public flow's lock release.
            assert await asyncio.wait_for(winner.call(), timeout=2) == 200
        finally:
            resume.set()
            assert await asyncio.wait_for(pending, timeout=2) == 200
        assert server.sent_refresh == ["r1", "r2"]

    asyncio.run(run())


@pytest.mark.parametrize("cancel_at", ["discovery", "refresh"])
def test_cancelled_httpx_auth_releases_locks_for_the_next_client(
    server, session, tmp_path: Path, cancel_at
):
    async def run() -> None:
        first = session()
        assert await first.call() == 200
        close_oauth_provider(first.handler)
        server.access.clear()
        cancelled = session(can_prompt=False)
        entered = asyncio.Event()
        stopped = asyncio.Event()

        async def send(request: httpx.Request) -> httpx.Response:
            path = request.url.path
            at_cancel_point = (
                ".well-known" in path
                if cancel_at == "discovery"
                else path == "/oauth/token"
            )
            if at_cancel_point:
                entered.set()
                await stopped.wait()
            return await cancelled._send(request)

        async with httpx.AsyncClient(
            auth=cancelled.handler.provider, transport=httpx.MockTransport(send)
        ) as client:
            pending = asyncio.create_task(client.post(URL))
            await asyncio.wait_for(entered.wait(), timeout=2)
            pending.cancel()
            with pytest.raises(asyncio.CancelledError):
                await pending
            assert not cancelled.handler.provider._flow_lock.locked()
            # Both the same provider and another provider must get the lock.
            stopped.set()
            response = await asyncio.wait_for(client.post(URL), timeout=2)
            assert response.status_code == 200
            server.access.clear()
            assert (
                await asyncio.wait_for(session(can_prompt=False).call(), timeout=2)
                == 200
            )
            path = token_storage_path("srv", URL, config_dir=tmp_path)
            from gptme.mcp.oauth import _sign_in_lock

            async with _sign_in_lock(path, wait=0.1):
                pass

    asyncio.run(run())


def test_server_hiccup_does_not_end_the_sign_in(server, session):
    async def run() -> None:
        assert await session().call() == 200
        server.access.clear()
        server.refresh_status = 503

        headless = session(can_prompt=False)
        with pytest.raises(OAuthLoginUnavailable):
            await headless.call()
        server.refresh_status = 200
        assert await headless.call() == 200
        assert server.browser == 1

    asyncio.run(run())


def test_concurrent_requests_refresh_once(server, session):
    async def run() -> None:
        assert await session().call() == 200
        server.access.clear()

        late = session()
        assert await asyncio.gather(*(late.call() for _ in range(3))) == [200] * 3
        assert server.sent_refresh == ["r1"]
        assert server.browser == 1

    asyncio.run(run())


def test_cancelling_a_waiting_request_leaves_the_refresh_alone(server, session):
    async def run() -> None:
        assert await session().call() == 200
        server.access.clear()
        server.refresh.clear()

        late = session()
        first = asyncio.create_task(late.call())
        waiting = asyncio.create_task(late.call())
        server.on_refresh = waiting.cancel
        assert await first == 200
        assert waiting.cancelled()
        assert server.browser == 2

    asyncio.run(run())


def test_refused_refresh_without_a_browser_says_so(server, session):
    async def run() -> None:
        assert await session().call() == 200
        server.access.clear()
        server.refresh.clear()

        headless = session(can_prompt=False)
        with pytest.raises(OAuthLoginUnavailable):
            await headless.call()
        assert server.sent_refresh == ["r1"]

    asyncio.run(run())


def test_refreshed_token_that_is_refused_asks_for_a_new_sign_in(
    server, session, monkeypatch: pytest.MonkeyPatch
):
    """A refresh that succeeds but doesn't help must not hide the sign-in."""

    async def run() -> None:
        assert await session().call() == 200
        server.access.clear()
        server.accept_new_tokens = False

        def approve(url: str) -> bool:
            server.accept_new_tokens = True
            return server.open_browser(url)

        monkeypatch.setattr("gptme.mcp.oauth.webbrowser.open", approve)
        assert await session().call() == 200
        assert server.browser == 2

    asyncio.run(run())


def test_missing_scope_asks_for_a_new_sign_in(server, session):
    async def run() -> None:
        s = session()
        assert await s.call() == 200
        server.scope_required = True

        assert await s.call() == 200
        assert server.sent_refresh == []
        assert server.browser == 2

    asyncio.run(run())


@pytest.mark.parametrize("can_prompt", [True, False])
@pytest.mark.parametrize("known_expiry", [True, False])
def test_missing_scope_after_refresh_requires_authorization(
    server, session, can_prompt, known_expiry
):
    async def run() -> None:
        assert await session().call() == 200
        late = session(can_prompt=can_prompt)
        assert await late.call() == 200
        if known_expiry:
            # A real refresh records both the endpoint and the token's expiry.
            server.access.clear()
            assert await late.call() == 200
            late.expire()
        server.access.clear()
        server.scope_required = True

        if can_prompt:
            assert await late.call() == 200
            assert server.browser == 2
        else:
            with pytest.raises(OAuthLoginUnavailable):
                await late.call()
            assert server.browser == 1
        assert server.sent_refresh == (["r1", "r2"] if known_expiry else ["r1"])

    asyncio.run(run())


@pytest.mark.parametrize("known_expiry", [True, False])
@pytest.mark.parametrize("rotate_refresh_token", [True, False])
def test_refused_refresh_takes_over_external_access_token(
    server, session, tmp_path: Path, known_expiry, rotate_refresh_token
):
    async def run() -> None:
        first = session()
        assert await first.call() == 200
        close_oauth_provider(first.handler)
        late = session(can_prompt=False)
        assert await late.call() == 200
        if known_expiry:
            late.handler.provider.context.token_expiry_time = 1.0
        server.access.clear()
        server.return_refresh_token = rotate_refresh_token
        original_send = late._send
        superseded = False

        async def send(request: httpx.Request) -> httpx.Response:
            nonlocal superseded
            form = parse_qs(request.content.decode())
            if form.get("grant_type") == ["refresh_token"] and not superseded:
                superseded = True
                # An unrelated client wins while our refresh is in flight. Its
                # server response may rotate only the access token, not r1.
                tokens = server._tokens().json()
                if "refresh_token" not in tokens:
                    tokens["refresh_token"] = "r1"
                storage = FileTokenStorage(
                    token_storage_path("srv", URL, config_dir=tmp_path)
                )
                storage.issuing_endpoint = f"{AUTH}/oauth/token"
                await storage.set_tokens(OAuthToken(**tokens))
                return httpx.Response(
                    400, json={"error": "invalid_grant"}, request=request
                )
            return await original_send(request)

        late._send = send
        assert await late.call() == 200
        assert superseded
        assert server.browser == 1
        # A takeover with the same refresh token must not blacklist it forever.
        late.expire()
        assert await late.call() == 200
        assert server.sent_refresh == (["r2"] if rotate_refresh_token else ["r1"])
        assert server.browser == 1

    asyncio.run(run())


def test_refresh_token_is_kept_when_the_server_does_not_repeat_it(
    server, session, tmp_path: Path
):
    async def run() -> None:
        s = session()
        assert await s.call() == 200
        server.return_refresh_token = False
        s.expire()
        assert await s.call() == 200
        stored = await FileTokenStorage(
            token_storage_path("srv", URL, config_dir=tmp_path)
        ).get_tokens()
        assert stored is not None
        assert (stored.access_token, stored.refresh_token) == ("a2", "r1")

        server.access.clear()
        assert await session().call() == 200
        assert server.sent_refresh == ["r1", "r1"]
        assert server.browser == 1

    asyncio.run(run())


def _edit_stored_sign_in(tmp_path: Path, edit) -> None:
    path = token_storage_path("srv", URL, config_dir=tmp_path)
    data = json.loads(path.read_text(encoding="utf-8"))
    edit(data)
    path.write_text(json.dumps(data), encoding="utf-8")


def test_token_endpoint_is_saved_with_the_tokens(server, session, tmp_path: Path):
    async def run() -> None:
        s = session()
        assert await s.call() == 200
        path = token_storage_path("srv", URL, config_dir=tmp_path)
        saved = FileTokenStorage(path).saved_token_endpoint()
        assert saved == f"{AUTH}/oauth/token"
        s.expire()
        assert await s.call() == 200  # renewed through the same endpoint
        assert FileTokenStorage(path).saved_token_endpoint() == saved

    asyncio.run(run())


@pytest.mark.parametrize("strip_issuer", [True, False])
@pytest.mark.parametrize("can_prompt", [True, False])
def test_refresh_token_never_goes_to_another_sign_in_server(
    server, session, tmp_path: Path, monkeypatch, strip_issuer, can_prompt
):
    """After a 401 the MCP server names a server that never issued the token."""

    async def run() -> None:
        first = session()
        assert await first.call() == 200
        close_oauth_provider(first.handler)
        if strip_issuer:  # saved before issuer binding, or by mcp 1.28
            _edit_stored_sign_in(
                tmp_path, lambda d: d["client_info"].pop("issuer", None)
            )
        server.access.clear()
        server.names_other_server = True
        # A person asked to sign in at the other server declines.
        monkeypatch.setattr("gptme.mcp.oauth.webbrowser.open", lambda url: False)
        late = session(can_prompt, timeout=0.1)
        with pytest.raises((OAuthLoginUnavailable, OAuthFlowError)):
            await asyncio.wait_for(late.call(), 5)
        assert server.misdelivered == []
        assert server.sent_refresh == []

    asyncio.run(run())


def test_sign_in_without_a_saved_endpoint_asks_again(server, session, tmp_path: Path):
    """Saved by an older gptme: no proof where the refresh token came from."""

    async def run() -> None:
        first = session()
        assert await first.call() == 200
        close_oauth_provider(first.handler)
        _edit_stored_sign_in(tmp_path, lambda d: d.pop("token_endpoint"))
        server.access.clear()

        assert await session().call() == 200
        assert server.sent_refresh == []
        assert server.misdelivered == []
        assert (server.browser, server.registered) == (2, 1)
        saved = FileTokenStorage(
            token_storage_path("srv", URL, config_dir=tmp_path)
        ).saved_token_endpoint()
        assert saved == f"{AUTH}/oauth/token"  # the next start can refresh

        server.access.clear()
        assert await session().call() == 200
        assert server.sent_refresh == ["r2"]

    asyncio.run(run())


@pytest.mark.parametrize("status", [404, 503])
@pytest.mark.parametrize("strip_issuer", [True, False])
def test_unreadable_sign_in_server_description_does_not_misdirect_refresh(
    server, session, tmp_path: Path, status, strip_issuer
):
    """Without its description, the saved endpoint is used, not the MCP server's."""

    async def run() -> None:
        first = session()
        assert await first.call() == 200
        close_oauth_provider(first.handler)
        if strip_issuer:
            _edit_stored_sign_in(
                tmp_path, lambda d: d["client_info"].pop("issuer", None)
            )
        server.access.clear()
        server.metadata_status = status

        assert await session(False).call() == 200
        assert server.sent_refresh == ["r1"]
        assert server.misdelivered == []
        assert server.browser == 1

    asyncio.run(run())


# Saved endpoints that name no usable destination: httpx refuses the first three
# outright, and the rest would send the refresh token to a relative or
# non-HTTP address once the sign-in server's description is unavailable.
MALFORMED_ENDPOINTS = [
    f"{AUTH}/oauth/token\n",
    "https://login.example.com:token/oauth/token",
    "https://login.example.com/" + "t" * 70_000,
    "",
    "oauth/token",
    "https:///oauth/token",
    "file:///oauth/token",
]


@pytest.mark.parametrize("endpoint", MALFORMED_ENDPOINTS)
def test_malformed_saved_endpoint_asks_for_a_new_sign_in(
    server, session, tmp_path: Path, caplog, endpoint
):
    """A damaged or hand-edited endpoint is an unusable sign-in, not a crash."""

    async def run() -> None:
        first = session()
        assert await first.call() == 200
        close_oauth_provider(first.handler)
        _edit_stored_sign_in(tmp_path, lambda d: d.update(token_endpoint=endpoint))
        server.access.clear()

        with caplog.at_level("WARNING", logger="gptme.mcp.oauth"):
            again = session()
            assert await asyncio.wait_for(again.call(), 5) == 200
        assert caplog.text.count("malformed token endpoint") == 1
        assert again.handler.errors == []
        assert server.sent_refresh == []
        assert server.misdelivered == []
        assert (server.browser, server.registered) == (2, 1)
        saved = FileTokenStorage(
            token_storage_path("srv", URL, config_dir=tmp_path)
        ).saved_token_endpoint()
        assert saved == f"{AUTH}/oauth/token"  # the new sign-in repaired it

    asyncio.run(run())


@pytest.mark.parametrize("metadata_status", [None, 503])
@pytest.mark.parametrize("endpoint", MALFORMED_ENDPOINTS)
def test_malformed_saved_endpoint_without_a_browser_says_so(
    server, session, tmp_path: Path, endpoint, metadata_status
):
    """Headless, it names the missing browser; nothing refreshes anywhere."""

    async def run() -> None:
        first = session()
        assert await first.call() == 200
        close_oauth_provider(first.handler)
        _edit_stored_sign_in(tmp_path, lambda d: d.update(token_endpoint=endpoint))
        server.access.clear()
        server.metadata_status = metadata_status

        headless = session(can_prompt=False, timeout=0.1)
        with pytest.raises((OAuthLoginUnavailable, OAuthFlowError)):
            await asyncio.wait_for(headless.call(), 5)
        assert isinstance(headless.handler.last_error, OAuthLoginUnavailable)
        assert "cannot open a browser" in str(headless.handler.last_error)
        assert server.sent_refresh == []
        assert server.misdelivered == []
        assert server.browser == 1

    asyncio.run(run())


@pytest.mark.parametrize("expiry_known", [True, False])
@pytest.mark.parametrize(
    "damage", ["deleted", "damaged", "no endpoint", "malformed endpoint"]
)
def test_running_session_signs_in_again_when_its_saved_sign_in_is_lost(
    server, session, tmp_path: Path, damage, expiry_known
):
    """A refresh token with nowhere safe to go is dropped from memory too."""

    async def run() -> None:
        first = session()
        assert await first.call() == 200
        path = token_storage_path("srv", URL, config_dir=tmp_path)
        if damage == "deleted":
            path.unlink()
        elif damage == "damaged":
            path.write_text("{", encoding="utf-8")
        elif damage == "no endpoint":
            _edit_stored_sign_in(tmp_path, lambda d: d.pop("token_endpoint", None))
        else:
            _edit_stored_sign_in(
                tmp_path, lambda d: d.update(token_endpoint="http://[::1")
            )
        server.access.clear()
        first.handler.provider.context.token_expiry_time = 1.0 if expiry_known else None

        assert await asyncio.wait_for(first.call(), 5) == 200
        assert server.misdelivered == []
        assert server.browser == 2

    asyncio.run(run())


def _lock_path(tmp_path: Path, suffix: str) -> Path:
    path = token_storage_path("srv", URL, config_dir=tmp_path)
    return path.with_name(f".{path.name}.{suffix}")


def _fail_opening(monkeypatch: pytest.MonkeyPatch, target: Path, on_fail=None):
    """Make opening *target* fail the way an unwritable file does, for any user.

    Permission bits don't stop root and mean something else on Windows, so the
    error is raised at ``Path.open`` itself; every other file opens normally.
    """
    error = PermissionError(errno.EACCES, "Permission denied", str(target))
    attempts: list[object] = []
    real_open = pathlib.Path.open

    def open_(self, *args, **kwargs):
        if os.fspath(self) == os.fspath(target):
            attempts.append(on_fail() if on_fail else None)
            raise error
        return real_open(self, *args, **kwargs)

    monkeypatch.setattr(pathlib.Path, "open", open_)
    return error, attempts


class _FlakyEndpointRead:
    """Reading the saved endpoint fails with EIO on the disk, ``fail`` times.

    Only reads made to find where the refresh token may go fail; reading the
    tokens themselves works, as when a disk error lasts a moment.
    """

    def __init__(self, monkeypatch: pytest.MonkeyPatch, path: Path) -> None:
        import pathlib

        self.fail = 0
        self.failed = 0
        real = pathlib.Path.read_text

        def read_text(p: pathlib.Path, *args, **kwargs) -> str:
            if p == path and self.fail and self._for_endpoint():
                self.fail -= 1
                self.failed += 1
                raise OSError(5, "Input/output error")
            return real(p, *args, **kwargs)

        monkeypatch.setattr(pathlib.Path, "read_text", read_text)

    @staticmethod
    def _for_endpoint() -> bool:
        frame = sys._getframe(2)
        while frame is not None:
            if frame.f_code.co_name == "saved_token_endpoint":
                return True
            frame = frame.f_back  # type: ignore[assignment]
        return False


@pytest.mark.parametrize("failures", [1, 2])
@pytest.mark.parametrize("can_prompt", [True, False])
@pytest.mark.parametrize("running", [True, False])
def test_brief_read_failure_of_the_saved_endpoint_still_renews(
    server, session, tmp_path: Path, monkeypatch, running, can_prompt, failures
):
    """A failed read is read again: no browser, and the refresh goes to AUTH.

    Two failures reach a running session's reload after the 401 as well.
    """

    async def run() -> None:
        first = session()
        assert await first.call() == 200
        flaky = _FlakyEndpointRead(
            monkeypatch, token_storage_path("srv", URL, config_dir=tmp_path)
        )
        if running:
            first.expire()
            s = first
        else:
            close_oauth_provider(first.handler)
            server.access.clear()
            s = session(can_prompt)
        flaky.fail = failures

        assert await s.call() == 200
        assert flaky.failed == failures
        assert server.sent_refresh == ["r1"]
        assert server.misdelivered == []
        assert server.browser == 1

    asyncio.run(run())


@pytest.mark.parametrize("can_prompt", [True, False])
@pytest.mark.parametrize("running", [True, False])
def test_unreadable_saved_endpoint_is_reported_and_kept_for_the_next_request(
    server, session, tmp_path: Path, monkeypatch, running, can_prompt
):
    """A read that keeps failing says so instead of opening a browser."""

    async def run() -> None:
        first = session()
        assert await first.call() == 200
        flaky = _FlakyEndpointRead(
            monkeypatch, token_storage_path("srv", URL, config_dir=tmp_path)
        )
        if running:
            first.expire()
            s = first
        else:
            close_oauth_provider(first.handler)
            server.access.clear()
            s = session(can_prompt)
        flaky.fail = 1_000_000  # until the disk is back

        with pytest.raises(OSError, match="could not be read") as failed:
            await s.call()
        assert not isinstance(failed.value, OAuthLoginUnavailable)
        assert s.handler.last_error is failed.value
        assert "no new sign-in was started" in str(failed.value)
        assert flaky.failed > 1  # read again before giving up
        assert server.sent_refresh == []
        assert server.browser == 1

        # The disk is back: the same session renews the sign-in it kept.
        flaky.fail = 0
        assert await s.call() == 200
        assert server.sent_refresh == ["r1"]
        assert server.misdelivered == []
        assert (server.browser, server.registered) == (1, 1)

    asyncio.run(run())


@pytest.mark.parametrize("failures", [2, 1_000_000])
def test_read_failure_never_sends_the_refresh_token_to_another_server(
    server, session, tmp_path: Path, monkeypatch, failures
):
    """Read again or not, the saved endpoint still decides where it may go.

    The new session learns of the other sign-in server from the 401, before
    it reads where the refresh token came from.
    """

    async def run() -> None:
        first = session()
        assert await first.call() == 200
        flaky = _FlakyEndpointRead(
            monkeypatch, token_storage_path("srv", URL, config_dir=tmp_path)
        )
        close_oauth_provider(first.handler)
        server.access.clear()
        s = session(False)
        server.names_other_server = True
        monkeypatch.setattr("gptme.mcp.oauth.webbrowser.open", lambda url: False)
        flaky.fail = failures

        with pytest.raises((OSError, OAuthLoginUnavailable, OAuthFlowError)):
            await asyncio.wait_for(s.call(), 5)
        assert flaky.failed
        assert server.misdelivered == []
        assert server.sent_refresh == []

    asyncio.run(run())


@pytest.mark.parametrize("known_expiry", [True, False])
def test_sign_in_lock_failure_is_recorded_before_and_after_a_challenge(
    server, session, tmp_path: Path, monkeypatch, known_expiry
):
    """The transport needs the real error, including when reacquiring on 401.

    With a known expiry the lock is taken before the request is sent; with an
    unknown one the request goes out and the lock is taken after its 401.
    """

    async def run() -> None:
        running = session()
        assert await running.call() == 200
        running.expire()
        if not known_expiry:
            running.handler.provider.context.token_expiry_time = None
        answers: list[tuple[str, int]] = []
        send = running._send

        async def logged(request: httpx.Request) -> httpx.Response:
            response = await send(request)
            answers.append((str(request.url), response.status_code))
            return response

        running._send = logged
        error, attempts = _fail_opening(
            monkeypatch, _lock_path(tmp_path, "sign-in.lock"), lambda: list(answers)
        )

        with pytest.raises(PermissionError) as caught:
            await asyncio.wait_for(running.call(), 2)
        assert caught.value is error
        # Failed where intended: before sending, or after the server's 401.
        assert attempts == [[] if known_expiry else [(URL, 401)]]
        assert len(running.handler.errors) == 1
        assert running.handler.errors[0] is error
        assert server.sent_refresh == []

    asyncio.run(run())


@pytest.mark.parametrize("initialized", [True, False])
def test_static_client_write_failure_is_recorded_during_initialization_or_reload(
    server, tmp_path: Path, monkeypatch, initialized
):
    """A configured client may write both in SDK initialization and a reload."""

    async def run() -> None:
        handler = build_oauth_provider(
            "srv",
            URL,
            config_dir=tmp_path,
            can_prompt=False,
            static_client=StaticOAuthClient("configured-client", 4321),
        )
        assert handler is not None
        storage = handler.provider.context.storage
        assert isinstance(storage, FileTokenStorage)
        try:
            if initialized:
                await handler.provider._initialize()
                # Force a configured-client record write on the next reload.
                storage.path.unlink()
            lock = storage.path.with_name(f".{storage.path.name}.lock")
            error, attempts = _fail_opening(monkeypatch, lock)
            async with httpx.AsyncClient(
                transport=httpx.MockTransport(server), auth=handler.provider
            ) as client:
                with pytest.raises(PermissionError) as caught:
                    await client.post(URL, json={"hello": 1})
            assert caught.value is error
            assert len(attempts) == 1
            assert len(handler.errors) == 1
            assert handler.errors[0] is error
            assert server.browser == 0
            assert server.sent_refresh == []
        finally:
            close_oauth_provider(handler)

    asyncio.run(run())


@pytest.mark.skipif(
    sys.platform == "win32", reason="POSIX permission bits; Windows ignores 0o400"
)
def test_unwritable_sign_in_lock_is_recorded(server, session, tmp_path: Path):
    """The same failure from real file permissions, where they apply."""

    async def run() -> None:
        running = session()
        assert await running.call() == 200
        running.expire()
        lock = _lock_path(tmp_path, "sign-in.lock")
        lock.chmod(0o400)
        try:
            try:
                lock.open("a+b").close()
            except PermissionError:
                pass
            else:  # root, or CAP_DAC_OVERRIDE
                pytest.skip("this user can write a read-only file")
            with pytest.raises(PermissionError) as caught:
                await asyncio.wait_for(running.call(), 2)
            assert caught.value.filename == str(lock)
            assert running.handler.errors == [caught.value]
            assert server.sent_refresh == []
        finally:
            lock.chmod(0o600)

    asyncio.run(run())
