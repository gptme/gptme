"""Saved-sign-in read failures preserve credentials until the disk recovers."""

from __future__ import annotations

import asyncio
import contextvars
import inspect
import json
import pathlib
import socket
from pathlib import Path

import httpx
import pytest
from mcp.client.auth import OAuthFlowError
from test_mcp_oauth_refresh import URL

from gptme.mcp import oauth
from gptme.mcp.oauth import (
    FileTokenStorage,
    OAuthLoginUnavailable,
    StaticClientTokenStorage,
    StaticOAuthClient,
    build_oauth_provider,
    close_oauth_provider,
    token_storage_path,
)

pytest_plugins = ("test_mcp_oauth_refresh",)


class _FlakyRead:
    """Reading the token file fails with EIO on the disk, ``fail`` times.

    Only reads made by *reader* fail, as when a disk error lasts a moment: by
    default those that find where the refresh token may go, while reading the
    tokens themselves works.

    The disk read runs in a worker thread, whose stack does not show the
    coroutine that asked for it. So *reader* is wrapped to mark its context,
    which ``asyncio.to_thread`` carries over to the thread.
    """

    def __init__(
        self,
        monkeypatch: pytest.MonkeyPatch,
        path: Path,
        reader: str = "saved_token_endpoint",
    ) -> None:
        self.reader = reader
        self.fail = 0
        self.failed = 0
        real = pathlib.Path.read_text
        active: contextvars.ContextVar[bool] = contextvars.ContextVar(
            f"flaky-{reader}", default=False
        )

        def read_text(p: pathlib.Path, *args, **kwargs) -> str:
            if p == path and self.fail and active.get():
                self.fail -= 1
                self.failed += 1
                raise OSError(5, "Input/output error")
            return real(p, *args, **kwargs)

        monkeypatch.setattr(pathlib.Path, "read_text", read_text)

        owners = [
            cls
            for cls in (
                StaticClientTokenStorage,
                FileTokenStorage,
                oauth._RecordingOAuthClientProvider,
            )
            if reader in vars(cls)
        ]
        assert owners, f"no reader named {reader}"
        for owner in owners:
            original = vars(owner)[reader]
            if inspect.iscoroutinefunction(original):

                async def marked_async(*args, _original=original, **kwargs):
                    token = active.set(True)
                    try:
                        return await _original(*args, **kwargs)
                    finally:
                        active.reset(token)

                monkeypatch.setattr(owner, reader, marked_async)
            else:

                def marked(*args, _original=original, **kwargs):
                    token = active.set(True)
                    try:
                        return _original(*args, **kwargs)
                    finally:
                        active.reset(token)

                monkeypatch.setattr(owner, reader, marked)


@pytest.mark.parametrize("renewed_elsewhere", [True, False])
@pytest.mark.parametrize("can_prompt", [True, False])
@pytest.mark.parametrize("running", [True, False])
def test_read_error_after_refused_refresh_keeps_the_cache_not_a_usable_sign_in(
    server, session, tmp_path: Path, monkeypatch, running, can_prompt, renewed_elsewhere
):
    """A refused token is not usable, but an unreadable replacement may be."""

    async def run() -> None:
        first = session()
        assert await first.call() == 200
        path = token_storage_path("srv", URL, config_dir=tmp_path)
        saved = json.loads(path.read_text(encoding="utf-8"))
        s = session(can_prompt)
        if running:
            assert await s.call() == 200
        first.expire()
        flaky = _FlakyRead(monkeypatch, path, "_take_over_renewed_sign_in")
        flaky.fail = 1_000_000
        server.refresh_status = 400

        def refused() -> None:
            if renewed_elsewhere:
                # Another process spent r1 and saved its replacement while this
                # process's refresh was in flight. Its answer arrives as a 400.
                saved["tokens"] = server._tokens().json()
                path.write_text(json.dumps(saved), encoding="utf-8")

        server.on_refresh = refused
        with pytest.raises(OSError, match="cache was left unchanged") as failed:
            await s.call()
        assert s.handler.last_error is failed.value
        assert "no new sign-in was started" in str(failed.value)
        assert "it was kept" not in str(failed.value)
        assert flaky.failed > 1
        assert json.loads(path.read_text(encoding="utf-8")) == saved
        assert server.sent_refresh == ["r1"]
        assert (server.browser, server.registered) == (1, 1)

        flaky.fail = 0
        if renewed_elsewhere or can_prompt:
            assert await s.call() == 200
        else:
            with pytest.raises(OAuthLoginUnavailable):
                await s.call()
        # Never resubmit the refused token; reuse a replacement if there is one,
        # otherwise ask for a new sign-in only after the cache can be read.
        assert server.sent_refresh == ["r1"]
        assert server.browser == (2 if can_prompt and not renewed_elsewhere else 1)
        assert server.misdelivered == []

    asyncio.run(run())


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
        flaky = _FlakyRead(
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
        flaky = _FlakyRead(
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


@pytest.mark.parametrize("static", [False, True])
@pytest.mark.parametrize("reader", ["get_tokens", "get_client_info"])
@pytest.mark.parametrize("running", [True, False])
def test_unreadable_sign_in_starts_no_registration_or_browser(
    server, tmp_path: Path, monkeypatch, running, reader, static
):
    """Neither half of a sign-in that can't be read now counts as missing."""
    with socket.socket() as probe:  # the sign-in really listens on it
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    client = StaticOAuthClient("abc", port) if static else None
    server.redirect_uris["abc"] = [f"http://127.0.0.1:{port}/callback"]

    def start():
        handler = build_oauth_provider(
            "srv",
            URL,
            config_dir=tmp_path,
            can_prompt=True,
            timeout=10,
            static_client=client,
        )
        assert handler is not None
        return handler

    async def call(handler) -> int:
        async with httpx.AsyncClient(
            transport=httpx.MockTransport(server), auth=handler.provider
        ) as http:
            return (await http.post(URL, json={})).status_code

    async def run() -> None:
        handler = start()
        try:
            assert await call(handler) == 200
            registered = server.registered
            storage = handler.provider.context.storage
            assert isinstance(storage, FileTokenStorage)
            server.access.clear()
            if running:
                handler.provider.context.token_expiry_time = 1.0
            else:
                close_oauth_provider(handler)
                handler = start()
            flaky = _FlakyRead(monkeypatch, storage.path, reader)
            flaky.fail = 1_000_000

            with pytest.raises(OSError, match="no new sign-in was started") as failed:
                await call(handler)
            assert handler.last_error is failed.value
            assert server.sent_refresh == []
            assert (server.browser, server.registered) == (1, registered)

            flaky.fail = 0
            assert await call(handler) == 200
            assert server.sent_refresh == ["r1"]
            assert (server.browser, server.registered) == (1, registered)
        finally:
            close_oauth_provider(handler)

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
        flaky = _FlakyRead(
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
