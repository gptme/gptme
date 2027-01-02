"""A refused refresh token stays refused until another sign-in is saved (#8191)."""

from __future__ import annotations

import asyncio
import json
import pathlib
import sys
from pathlib import Path

import pytest
from test_mcp_oauth_refresh import URL

from gptme.mcp.oauth import OAuthLoginUnavailable, token_storage_path

pytest_plugins = ("test_mcp_oauth_refresh",)


def _fail_takeover_reads(monkeypatch: pytest.MonkeyPatch, path: Path) -> list[bool]:
    """Reading *path* fails with EIO inside the takeover while the flag is set."""
    failing = [True]
    real = pathlib.Path.read_text

    def read_text(p: pathlib.Path, *args, **kwargs) -> str:
        if p == path and failing[0]:
            frame = sys._getframe(1)
            while frame is not None:
                if frame.f_code.co_name == "_take_over_renewed_sign_in":
                    raise OSError(5, "Input/output error")
                frame = frame.f_back  # type: ignore[assignment]
        return real(p, *args, **kwargs)

    monkeypatch.setattr(pathlib.Path, "read_text", read_text)
    return failing


@pytest.mark.parametrize("renewal_accepted", [True, False])
def test_nonrotating_renewal_saved_elsewhere_lifts_the_refusal(
    server, session, tmp_path: Path, monkeypatch, renewal_accepted
):
    """A new access token stored with the refused refresh token earns one retry.

    Another session renewed with the same (nonrotating) refresh token while
    this session's refresh was refused and its takeover could not read the
    cache. Once the cache is readable, this session uses the new access token
    and, when that expires, renews instead of asking for a browser. A refresh
    token the server really refuses is then not sent again.
    """

    async def run() -> None:
        first = session()
        assert await first.call() == 200
        server.return_refresh_token = False  # refresh tokens are not rotated
        path = token_storage_path("srv", URL, config_dir=tmp_path)
        late = session(can_prompt=False)
        assert await late.call() == 200
        late.expire()

        failing = _fail_takeover_reads(monkeypatch, path)
        server.refresh_status = 400

        def renewed_elsewhere() -> None:
            # The other session's renewal with r1 succeeded and is saved while
            # this session's refresh with r1 is answered with a refusal.
            saved = json.loads(path.read_text(encoding="utf-8"))
            saved["tokens"] = {**server._tokens().json(), "refresh_token": "r1"}
            path.write_text(json.dumps(saved), encoding="utf-8")
            server.on_refresh = lambda: None

        server.on_refresh = renewed_elsewhere
        # Unreadable during takeover: no sign-in here (headless), and no save.
        with pytest.raises((OAuthLoginUnavailable, OSError)):
            await late.call()
        assert server.sent_refresh == ["r1"]
        saved = json.loads(path.read_text(encoding="utf-8"))
        assert (saved["tokens"]["access_token"], saved["tokens"]["refresh_token"]) == (
            "a2",
            "r1",
        )

        failing[0] = False
        server.refresh_status = 200
        assert await late.call() == 200  # the other session's access token
        assert server.sent_refresh == ["r1"]

        late.expire()
        if not renewal_accepted:
            server.refresh.clear()  # r1 is revoked now
        if renewal_accepted:
            assert await late.call() == 200
            assert server.sent_refresh == ["r1", "r1"]
        else:
            for _ in range(2):
                with pytest.raises(OAuthLoginUnavailable):
                    await late.call()
            # Retried once for the new access token, then never again.
            assert server.sent_refresh == ["r1", "r1"]
        assert (server.browser, server.registered) == (1, 1)
        assert server.misdelivered == []

    asyncio.run(run())


def test_refused_refresh_token_is_not_resent_while_the_cache_is_unchanged(
    server, session, tmp_path: Path, monkeypatch
):
    async def run() -> None:
        first = session()
        assert await first.call() == 200
        server.return_refresh_token = False
        path = token_storage_path("srv", URL, config_dir=tmp_path)
        saved = json.loads(path.read_text(encoding="utf-8"))
        late = session(can_prompt=False)
        assert await late.call() == 200
        late.expire()

        failing = _fail_takeover_reads(monkeypatch, path)
        server.refresh_status = 400
        with pytest.raises((OAuthLoginUnavailable, OSError)):
            await late.call()
        assert server.sent_refresh == ["r1"]

        failing[0] = False
        server.refresh_status = 200  # would accept r1, but it was refused
        for _ in range(2):
            with pytest.raises(OAuthLoginUnavailable):
                await late.call()
        assert server.sent_refresh == ["r1"]
        assert json.loads(path.read_text(encoding="utf-8")) == saved
        assert (server.browser, server.registered) == (1, 1)

    asyncio.run(run())
