"""Tests for the grok subscription provider."""

import json
import os
import stat
import time
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from gptme.llm.llm_grok_subscription import (
    GROK_AUTH_KEY,
    OAUTH_CLIENT_ID,
    OAUTH_ISSUER,
    SubscriptionAuth,
    _load_grok_cli_tokens,
    _load_grok_cli_tokens_with_key,
    _load_stored_tokens,
    _parse_expires_at,
    _refresh_access_token,
    _save_tokens,
    _update_grok_cli_tokens,
    get_auth,
    init,
)


def _make_auth(expired: bool = False) -> SubscriptionAuth:
    """Create a test SubscriptionAuth object."""
    return SubscriptionAuth(
        access_token="test-access-token",
        refresh_token="test-refresh-token",
        expires_at=1.0 if expired else 9_999_999_999.0,
    )


def _grok_cli_auth_file(tmp_path: Path, expired: bool = False) -> dict:
    """Build a grok CLI auth.json payload."""
    exp = (
        "2020-01-01T00:00:00.000000000Z"
        if expired
        else "2099-01-01T00:00:00.000000000Z"
    )
    return {
        GROK_AUTH_KEY: {
            "key": "cli-access-token",
            "auth_mode": "oidc",
            "refresh_token": "cli-refresh-token",
            "expires_at": exp,
            "oidc_issuer": OAUTH_ISSUER,
            "oidc_client_id": OAUTH_CLIENT_ID,
        }
    }


# ── _parse_expires_at ────────────────────────────────────────────────────────


def test_parse_expires_at_iso_z():
    # 2026-07-20T12:00:00Z = 1784548800
    ts = _parse_expires_at("2026-07-20T12:00:00.000000000Z")
    assert abs(ts - 1784548800.0) < 2


def test_parse_expires_at_invalid_falls_back():
    # Invalid expiry should return 0 (already expired) to force immediate refresh
    ts = _parse_expires_at("not-a-date")
    assert ts == 0.0


# ── _load_grok_cli_tokens ────────────────────────────────────────────────────


def test_load_grok_cli_tokens_no_file(tmp_path):
    with patch(
        "gptme.llm.llm_grok_subscription._get_grok_cli_auth_path",
        return_value=tmp_path / "nonexistent.json",
    ):
        assert _load_grok_cli_tokens() is None


def test_load_grok_cli_tokens_valid(tmp_path):
    auth_file = tmp_path / "auth.json"
    auth_file.write_text(json.dumps(_grok_cli_auth_file(tmp_path)))
    with patch(
        "gptme.llm.llm_grok_subscription._get_grok_cli_auth_path",
        return_value=auth_file,
    ):
        auth = _load_grok_cli_tokens()
    assert auth is not None
    assert auth.access_token == "cli-access-token"
    assert auth.refresh_token == "cli-refresh-token"
    assert auth.expires_at > time.time()


def test_load_grok_cli_tokens_fallback_variant_issuer(tmp_path):
    """A key with our client ID but a variant issuer URL is accepted as a fallback."""
    auth_file = tmp_path / "auth.json"
    auth_file.write_text(
        json.dumps(
            {
                f"https://auth2.x.ai::{OAUTH_CLIENT_ID}": {
                    "key": "fallback-token",
                    "refresh_token": "fallback-refresh",
                    "expires_at": "2099-01-01T00:00:00.000000000Z",
                }
            }
        )
    )
    with patch(
        "gptme.llm.llm_grok_subscription._get_grok_cli_auth_path",
        return_value=auth_file,
    ):
        auth = _load_grok_cli_tokens()
    assert auth is not None
    assert auth.access_token == "fallback-token"


def test_load_grok_cli_tokens_fallback_rejects_different_client(tmp_path):
    """A key with a different client ID is rejected even if it contains auth.x.ai."""
    auth_file = tmp_path / "auth.json"
    auth_file.write_text(
        json.dumps(
            {
                "https://auth.x.ai::different-client-id": {
                    "key": "wrong-token",
                    "refresh_token": "wrong-refresh",
                    "expires_at": "2099-01-01T00:00:00.000000000Z",
                }
            }
        )
    )
    with patch(
        "gptme.llm.llm_grok_subscription._get_grok_cli_auth_path",
        return_value=auth_file,
    ):
        auth = _load_grok_cli_tokens()
    assert auth is None


def test_update_grok_cli_tokens_writes_back_variant_key(tmp_path):
    """Write-back uses the same key the loader accepted, not only GROK_AUTH_KEY.

    Otherwise a refresh spends the refresh token stored under a variant key and
    auth.json keeps the spent one (gptme/gptme#5218 item 9).
    """
    variant_key = f"https://auth2.x.ai::{OAUTH_CLIENT_ID}"
    other_key = "https://auth.x.ai::different-client-id"
    auth_file = tmp_path / "auth.json"
    auth_file.write_text(
        json.dumps(
            {
                variant_key: {
                    "key": "old-token",
                    "refresh_token": "spent-refresh",
                    "expires_at": "2000-01-01T00:00:00.000000000Z",
                },
                other_key: {"key": "other", "refresh_token": "other-refresh"},
            }
        )
    )
    refreshed = SubscriptionAuth(
        access_token="new-token",
        refresh_token="new-refresh",
        expires_at=time.time() + 3600,
    )
    with patch(
        "gptme.llm.llm_grok_subscription._get_grok_cli_auth_path",
        return_value=auth_file,
    ):
        _update_grok_cli_tokens(refreshed)
        reloaded = _load_grok_cli_tokens()

    data = json.loads(auth_file.read_text())
    assert data[variant_key]["key"] == "new-token"
    assert data[variant_key]["refresh_token"] == "new-refresh"
    assert GROK_AUTH_KEY not in data
    assert data[other_key] == {"key": "other", "refresh_token": "other-refresh"}
    assert reloaded is not None
    assert reloaded.refresh_token == "new-refresh"


@pytest.mark.skipif(os.name != "posix", reason="grok CLI write-back uses flock")
def test_update_grok_cli_tokens_fsyncs_before_replace(tmp_path):
    """Rotated tokens must reach disk before the rename publishes them, and the
    directory is synced after it (power-loss durability, gptme/gptme#6084).

    The provider may already have spent the old refresh token, so a crash after
    the rename must not leave an empty auth.json (forces ``grok login``).
    """
    auth_file = tmp_path / "auth.json"
    auth_file.write_text(
        json.dumps(
            {
                GROK_AUTH_KEY: {
                    "key": "old-token",
                    "refresh_token": "old-refresh",
                    "expires_at": "2000-01-01T00:00:00.000000000Z",
                }
            }
        )
    )
    refreshed = SubscriptionAuth(
        access_token="new-token",
        refresh_token="new-refresh",
        expires_at=time.time() + 3600,
    )
    events: list[str] = []
    real_fsync = os.fsync
    real_replace = os.replace

    def _fsync(fd: int) -> None:
        events.append("fsync")
        real_fsync(fd)

    def _replace(src, dst):
        events.append("replace")
        real_replace(src, dst)

    with (
        patch(
            "gptme.llm.llm_grok_subscription._get_grok_cli_auth_path",
            return_value=auth_file,
        ),
        patch("os.fsync", _fsync),
        patch("os.replace", _replace),
        patch(
            "gptme.llm.llm_grok_subscription.fsync_directory",
            lambda d: events.append(f"dir:{d}"),
        ),
    ):
        _update_grok_cli_tokens(refreshed)

    assert events == ["fsync", "replace", f"dir:{tmp_path}"]
    assert json.loads(auth_file.read_text())[GROK_AUTH_KEY]["key"] == "new-token"


@pytest.mark.skipif(os.name != "posix", reason="st_mode is not an ACL on Windows")
@pytest.mark.parametrize("initial_mode", [0o600, 0o644])
def test_update_grok_cli_tokens_keeps_auth_file_private(tmp_path, initial_mode):
    """Write-back must not install a world-readable auth.json.

    The temp file used to be created at 0666 & ~umask and swapped in, so every
    refresh permanently widened ~/.grok/auth.json and exposed the live refresh
    token to other local users (gptme/gptme#5226).
    """
    auth_file = tmp_path / "auth.json"
    auth_file.write_text(
        json.dumps(
            {
                GROK_AUTH_KEY: {
                    "key": "old-token",
                    "refresh_token": "old-refresh",
                    "expires_at": "2000-01-01T00:00:00.000000000Z",
                }
            }
        )
    )
    auth_file.chmod(initial_mode)
    refreshed = SubscriptionAuth(
        access_token="new-token",
        refresh_token="new-refresh",
        expires_at=time.time() + 3600,
    )
    with patch(
        "gptme.llm.llm_grok_subscription._get_grok_cli_auth_path",
        return_value=auth_file,
    ):
        _update_grok_cli_tokens(refreshed)

    data = json.loads(auth_file.read_text())
    assert data[GROK_AUTH_KEY]["refresh_token"] == "new-refresh"
    mode = stat.S_IMODE(auth_file.stat().st_mode)
    assert mode & 0o077 == 0
    if initial_mode == 0o600:
        assert mode == 0o600


@pytest.mark.skipif(os.name != "posix", reason="grok CLI write-back uses flock")
def test_update_grok_cli_tokens_survives_stale_temp_file(tmp_path):
    """A staging path from a crashed run must not discard the refreshed tokens."""
    auth_file = tmp_path / "auth.json"
    auth_file.write_text(
        json.dumps(
            {
                GROK_AUTH_KEY: {
                    "key": "old-token",
                    "refresh_token": "spent-refresh",
                    "expires_at": "2000-01-01T00:00:00.000000000Z",
                }
            }
        )
    )
    # Occupy the old PID-named staging path with something no open can reuse:
    # a fixed ``auth.json.tmp.<pid>`` name would fail here, a fresh name won't.
    (tmp_path / f"auth.json.tmp.{os.getpid()}").mkdir()
    refreshed = SubscriptionAuth(
        access_token="new-token",
        refresh_token="new-refresh",
        expires_at=time.time() + 3600,
    )
    with patch(
        "gptme.llm.llm_grok_subscription._get_grok_cli_auth_path",
        return_value=auth_file,
    ):
        _update_grok_cli_tokens(refreshed)

    data = json.loads(auth_file.read_text())
    assert data[GROK_AUTH_KEY]["refresh_token"] == "new-refresh"
    leftovers = sorted(p.name for p in tmp_path.glob("auth.json.tmp.*"))
    assert leftovers == [f"auth.json.tmp.{os.getpid()}"]  # only the planted one


def test_update_grok_cli_tokens_ignores_other_clients(tmp_path):
    """Write-back never touches an entry belonging to a different OAuth client."""
    other_key = "https://auth.x.ai::different-client-id"
    original = {other_key: {"key": "other", "refresh_token": "other-refresh"}}
    auth_file = tmp_path / "auth.json"
    auth_file.write_text(json.dumps(original))
    with patch(
        "gptme.llm.llm_grok_subscription._get_grok_cli_auth_path",
        return_value=auth_file,
    ):
        _update_grok_cli_tokens(_make_auth())
    assert json.loads(auth_file.read_text()) == original


def test_update_grok_cli_tokens_writes_only_the_loaded_key(tmp_path):
    """A new login under another key is never overwritten by our refresh.

    ``GROK_AUTH_KEY`` is present so a write-back that ignored ``source_key``
    would pick it via the fallback lookup and fail the assertions below.
    """
    loaded_key = f"https://auth2.x.ai::{OAUTH_CLIENT_ID}"
    new_login_key = f"https://auth3.x.ai::{OAUTH_CLIENT_ID}"
    auth_file = tmp_path / "auth.json"
    auth_file.write_text(
        json.dumps(
            {
                GROK_AUTH_KEY: {
                    "key": "exact-key-token",
                    "refresh_token": "exact-key-refresh",
                },
                loaded_key: {
                    "key": "old-token",
                    "refresh_token": "spent-refresh",
                    "expires_at": "2000-01-01T00:00:00.000000000Z",
                },
                new_login_key: {
                    "key": "new-login",
                    "refresh_token": "new-login-refresh",
                },
            }
        )
    )
    refreshed = SubscriptionAuth(
        access_token="new-token",
        refresh_token="new-refresh",
        expires_at=time.time() + 3600,
    )
    with patch(
        "gptme.llm.llm_grok_subscription._get_grok_cli_auth_path",
        return_value=auth_file,
    ):
        _update_grok_cli_tokens(
            refreshed,
            source_key=loaded_key,
            expected_refresh_token="spent-refresh",
        )

    data = json.loads(auth_file.read_text())
    assert data[loaded_key]["refresh_token"] == "new-refresh"
    assert data[new_login_key] == {
        "key": "new-login",
        "refresh_token": "new-login-refresh",
    }
    assert data[GROK_AUTH_KEY] == {
        "key": "exact-key-token",
        "refresh_token": "exact-key-refresh",
    }


def test_update_grok_cli_tokens_skips_when_entry_changed(tmp_path):
    """If the same key was re-logged-in, do not clobber the fresher session."""
    key = f"https://auth2.x.ai::{OAUTH_CLIENT_ID}"
    auth_file = tmp_path / "auth.json"
    auth_file.write_text(
        json.dumps({key: {"key": "relogin", "refresh_token": "relogin-refresh"}})
    )
    refreshed = SubscriptionAuth(
        access_token="new-token",
        refresh_token="new-refresh",
        expires_at=time.time() + 3600,
    )
    with patch(
        "gptme.llm.llm_grok_subscription._get_grok_cli_auth_path",
        return_value=auth_file,
    ):
        _update_grok_cli_tokens(
            refreshed,
            source_key=key,
            expected_refresh_token="spent-refresh",
        )

    data = json.loads(auth_file.read_text())
    assert data[key] == {"key": "relogin", "refresh_token": "relogin-refresh"}


def test_load_grok_cli_tokens_null_exact_key_falls_back(tmp_path):
    """A null ``GROK_AUTH_KEY`` must not shadow a usable variant entry."""
    variant_key = f"https://auth2.x.ai::{OAUTH_CLIENT_ID}"
    auth_file = tmp_path / "auth.json"
    auth_file.write_text(
        json.dumps(
            {
                GROK_AUTH_KEY: None,
                variant_key: {
                    "key": "tok",
                    "refresh_token": "ref",
                    "expires_at": "2000-01-01T00:00:00.000000000Z",
                },
            }
        )
    )
    with patch(
        "gptme.llm.llm_grok_subscription._get_grok_cli_auth_path",
        return_value=auth_file,
    ):
        loaded = _load_grok_cli_tokens_with_key()
        assert loaded is not None
        assert loaded[0] == variant_key

        _update_grok_cli_tokens(
            SubscriptionAuth(
                access_token="new-token",
                refresh_token="new-refresh",
                expires_at=time.time() + 3600,
            ),
            source_key=variant_key,
            expected_refresh_token="ref",
        )

    data = json.loads(auth_file.read_text())
    assert data[variant_key]["refresh_token"] == "new-refresh"
    assert data[GROK_AUTH_KEY] is None


def test_load_grok_cli_tokens_with_key_returns_loaded_key(tmp_path):
    """The loader exposes the key so the write-back can target it."""
    variant_key = f"https://auth2.x.ai::{OAUTH_CLIENT_ID}"
    auth_file = tmp_path / "auth.json"
    auth_file.write_text(
        json.dumps(
            {variant_key: {"key": "tok", "refresh_token": "ref", "expires_at": ""}}
        )
    )
    with patch(
        "gptme.llm.llm_grok_subscription._get_grok_cli_auth_path",
        return_value=auth_file,
    ):
        loaded = _load_grok_cli_tokens_with_key()

    assert loaded is not None
    key, auth = loaded
    assert key == variant_key
    assert auth.access_token == "tok"


# ── _save_tokens / _load_stored_tokens ──────────────────────────────────────


def test_save_and_load_stored_tokens(tmp_path):
    token_path = tmp_path / "grok_subscription.json"
    auth = _make_auth()
    with patch(
        "gptme.llm.llm_grok_subscription._get_token_storage_path",
        return_value=token_path,
    ):
        _save_tokens(auth)
        loaded = _load_stored_tokens()

    assert loaded is not None
    assert loaded.access_token == auth.access_token
    assert loaded.refresh_token == auth.refresh_token
    assert abs(loaded.expires_at - auth.expires_at) < 1


def test_load_stored_tokens_missing(tmp_path):
    with patch(
        "gptme.llm.llm_grok_subscription._get_token_storage_path",
        return_value=tmp_path / "nonexistent.json",
    ):
        assert _load_stored_tokens() is None


# ── _refresh_access_token ────────────────────────────────────────────────────


def test_refresh_access_token_success(tmp_path):
    mock_response = MagicMock()
    mock_response.status_code = 200
    mock_response.json.return_value = {
        "access_token": "new-access-token",
        "refresh_token": "new-refresh-token",
        "expires_in": 21600,
    }
    token_path = tmp_path / "grok_subscription.json"
    with (
        patch(
            "gptme.llm.llm_grok_subscription.requests.post", return_value=mock_response
        ),
        patch(
            "gptme.llm.llm_grok_subscription._get_token_storage_path",
            return_value=token_path,
        ),
    ):
        auth = _refresh_access_token("old-refresh-token")

    assert auth.access_token == "new-access-token"
    assert auth.refresh_token == "new-refresh-token"
    assert auth.expires_at > time.time()


def test_refresh_access_token_http_error():
    mock_response = MagicMock()
    mock_response.status_code = 401
    mock_response.text = "Unauthorized"
    with (
        patch(
            "gptme.llm.llm_grok_subscription.requests.post", return_value=mock_response
        ),
        pytest.raises(ValueError, match="Token refresh failed: 401"),
    ):
        _refresh_access_token("bad-refresh-token")


# ── get_auth ─────────────────────────────────────────────────────────────────


def test_get_auth_uses_in_memory_cache():
    import gptme.llm.llm_grok_subscription as mod

    auth = _make_auth()
    mod._auth = auth
    try:
        result = get_auth()
    finally:
        mod._auth = None
    assert result is auth


def test_get_auth_loads_cli_tokens_when_valid(tmp_path):
    import gptme.llm.llm_grok_subscription as mod

    auth_file = tmp_path / "auth.json"
    auth_file.write_text(json.dumps(_grok_cli_auth_file(tmp_path)))
    mod._auth = None
    try:
        with (
            patch(
                "gptme.llm.llm_grok_subscription._get_grok_cli_auth_path",
                return_value=auth_file,
            ),
            patch(
                "gptme.llm.llm_grok_subscription._get_token_storage_path",
                return_value=tmp_path / "nonexistent.json",
            ),
        ):
            result = get_auth()
    finally:
        mod._auth = None
    assert result.access_token == "cli-access-token"


def test_get_auth_raises_when_no_tokens(tmp_path):
    import gptme.llm.llm_grok_subscription as mod

    mod._auth = None
    with (
        patch(
            "gptme.llm.llm_grok_subscription._get_grok_cli_auth_path",
            return_value=tmp_path / "nonexistent.json",
        ),
        patch(
            "gptme.llm.llm_grok_subscription._get_token_storage_path",
            return_value=tmp_path / "nonexistent.json",
        ),
        pytest.raises(ValueError, match="not authenticated"),
    ):
        get_auth()


def test_get_auth_refreshes_expired_cli_token(tmp_path):
    import gptme.llm.llm_grok_subscription as mod

    auth_file = tmp_path / "auth.json"
    auth_file.write_text(json.dumps(_grok_cli_auth_file(tmp_path, expired=True)))
    token_path = tmp_path / "grok_subscription.json"
    mod._auth = None

    mock_response = MagicMock()
    mock_response.status_code = 200
    mock_response.json.return_value = {
        "access_token": "refreshed-token",
        "refresh_token": "new-refresh",
        "expires_in": 21600,
    }

    try:
        with (
            patch(
                "gptme.llm.llm_grok_subscription._get_grok_cli_auth_path",
                return_value=auth_file,
            ),
            patch(
                "gptme.llm.llm_grok_subscription._get_token_storage_path",
                return_value=token_path,
            ),
            patch(
                "gptme.llm.llm_grok_subscription.requests.post",
                return_value=mock_response,
            ),
        ):
            result = get_auth()
    finally:
        mod._auth = None

    assert result.access_token == "refreshed-token"


# ── init ─────────────────────────────────────────────────────────────────────


def test_init_registers_openai_client(tmp_path):
    """init() must register an OpenAI client for grok-subscription."""
    auth_file = tmp_path / "auth.json"
    auth_file.write_text(json.dumps(_grok_cli_auth_file(tmp_path)))

    import gptme.llm.llm_grok_subscription as mod

    mod._auth = None

    class _FakeConfig:
        def get_env(self, k):
            return None

    with (
        patch(
            "gptme.llm.llm_grok_subscription._get_grok_cli_auth_path",
            return_value=auth_file,
        ),
        patch(
            "gptme.llm.llm_grok_subscription._get_token_storage_path",
            return_value=tmp_path / "nonexistent.json",
        ),
        patch("gptme.llm.llm_openai._init_openai_client") as mock_init,
    ):
        result = init(_FakeConfig())

    assert result is True
    mock_init.assert_called_once()
    call_args = mock_init.call_args
    assert call_args.args[0] == "grok-subscription"
    assert call_args.kwargs["api_key"] == "cli-access-token"
    assert "cli-chat-proxy.grok.com" in call_args.kwargs["base_url"]
    sent_version = call_args.kwargs.get("default_headers", {}).get(
        "x-grok-client-version"
    )
    assert sent_version
    # xAI's proxy answers HTTP 426 below 1.0.13 (0.1.202 was rejected 2026-10-02).
    assert tuple(int(p) for p in sent_version.split(".")) >= (1, 0, 13)

    mod._auth = None


def test_init_returns_true_without_tokens(tmp_path):
    """init() returns True even if no tokens are available (provider always reachable)."""
    import gptme.llm.llm_grok_subscription as mod

    mod._auth = None

    class _FakeConfig:
        def get_env(self, k):
            return None

    with (
        patch(
            "gptme.llm.llm_grok_subscription._get_grok_cli_auth_path",
            return_value=tmp_path / "nonexistent.json",
        ),
        patch(
            "gptme.llm.llm_grok_subscription._get_token_storage_path",
            return_value=tmp_path / "nonexistent.json",
        ),
    ):
        result = init(_FakeConfig())

    assert result is True
    mod._auth = None


# ── model metadata ───────────────────────────────────────────────────────────


def test_grok_subscription_model_in_registry():
    from gptme.llm.models import get_model

    meta = get_model("grok-subscription/grok-4.5")
    assert meta.provider == "grok-subscription"
    assert meta.model == "grok-4.5"
    assert meta.context == 500_000
    assert meta.supports_reasoning is True


def test_grok_subscription_in_providers_openai():
    from gptme.llm.models.types import PROVIDERS_OPENAI

    assert "grok-subscription" in PROVIDERS_OPENAI


def test_grok_subscription_in_builtin_providers():
    from gptme.llm.models.types import PROVIDERS

    assert "grok-subscription" in PROVIDERS


def test_grok_subscription_in_oauth_providers():
    from gptme.llm.validate import OAUTH_PROVIDERS

    assert "grok-subscription" in OAUTH_PROVIDERS


def test_grok_subscription_default_model():
    from gptme.llm import PROVIDER_DEFAULT_MODELS

    assert (
        PROVIDER_DEFAULT_MODELS.get("grok-subscription") == "grok-subscription/grok-4.6"
    )


def test_grok_subscription_appears_in_available_providers(tmp_path):
    """list_available_providers() lists grok-subscription when grok CLI auth file exists."""
    from gptme.llm import list_available_providers

    grok_cli_file = tmp_path / ".grok" / "auth.json"
    grok_cli_file.parent.mkdir()
    grok_cli_file.write_text(json.dumps(_grok_cli_auth_file(tmp_path)))

    # Path.home() re-reads HOME each call, so patching HOME is sufficient
    with patch.dict(
        os.environ,
        {"HOME": str(tmp_path), "XDG_CONFIG_HOME": str(tmp_path / "config")},
    ):
        providers = list_available_providers()

    provider_names = [p for p, _ in providers]
    assert "grok-subscription" in provider_names


def test_grok_subscription_supports_tools_api():
    """grok-subscription routes to an OpenAI-compatible proxy that supports
    function calling; `--tool-format tool` must not raise."""
    from gptme.llm.llm_openai import _spec2tool
    from gptme.llm.models import get_model
    from gptme.tools.base import Parameter, ToolSpec

    spec = ToolSpec(
        name="echo",
        desc="echo a value",
        parameters=[Parameter(name="value", type="string", description="v")],
    )
    tool = _spec2tool(spec, get_model("grok-subscription/grok-4.6"))
    assert tool["type"] == "function"
    assert tool["function"]["name"] == "echo"


def test_grok_46_is_registered():
    from gptme.llm.models import get_model

    meta = get_model("grok-subscription/grok-4.6")
    assert meta.provider == "grok-subscription"
    assert meta.model == "grok-4.6"
    assert meta.context == 500_000


# ── client-reuse regression ──────────────────────────────────────────────────


def _run_grok_paths(auth):
    """Run the production _chat_complete and _stream paths for grok-subscription
    with the downstream OpenAI call stubbed, counting _init_openai_client calls."""
    from gptme.llm import _chat_complete, _stream, llm_openai
    from gptme.message import Message

    builds = 0
    original_init = llm_openai._init_openai_client

    def counting_init(provider, **kwargs):
        nonlocal builds
        if provider == "grok-subscription":
            builds += 1
        return original_init(provider, **kwargs)

    messages = [Message(role="user", content="hello")]

    def stream_stub(*args, **kwargs):
        yield "ok"

    with (
        patch("gptme.llm.llm_grok_subscription.get_auth", return_value=auth),
        patch("gptme.llm.llm_openai._init_openai_client", side_effect=counting_init),
        patch("gptme.llm.llm_openai.chat", return_value=("ok", None)),
        patch("gptme.llm.llm_openai.stream", side_effect=stream_stub),
    ):
        try:
            _chat_complete(messages, "grok-subscription/grok-4.6", tools=None)
            _chat_complete(messages, "grok-subscription/grok-4.6", tools=None)
            list(_stream(messages, "grok-subscription/grok-4.6", tools=None))
            list(_stream(messages, "grok-subscription/grok-4.6", tools=None))
        finally:
            llm_openai.clients.pop("grok-subscription", None)
    return builds


def test_grok_client_not_rebuilt_when_token_unchanged():
    """Two consecutive production-path requests with a stable token must build
    the client exactly once — rebuilding per-request leaks the old pool."""
    auth = SubscriptionAuth(
        access_token="stable-token",
        refresh_token="rt",
        expires_at=9_999_999_999.0,
    )
    builds = _run_grok_paths(auth)
    assert builds == 1, (
        f"_init_openai_client was called {builds} time(s) across 4 production-path "
        "requests with an unchanged token; expected 1"
    )


def test_grok_client_rebuilt_when_token_changes():
    """A rotated access token must trigger exactly one rebuild."""
    auth_a = SubscriptionAuth(
        access_token="old-token", refresh_token="rt", expires_at=9_999_999_999.0
    )
    auth_b = SubscriptionAuth(
        access_token="new-token", refresh_token="rt", expires_at=9_999_999_999.0
    )

    # Alternate get_auth results: old token for first pair, new for the rest.
    responses = iter([auth_a, auth_a, auth_b, auth_b])

    def rotating_auth():
        return next(responses)

    from gptme.llm import llm_openai

    builds = 0
    original_init = llm_openai._init_openai_client

    def counting_init(provider, **kwargs):
        nonlocal builds
        if provider == "grok-subscription":
            builds += 1
        return original_init(provider, **kwargs)

    from gptme.llm import _chat_complete, _stream
    from gptme.message import Message

    messages = [Message(role="user", content="hello")]

    def stream_stub(*args, **kwargs):
        yield "ok"

    with (
        patch(
            "gptme.llm.llm_grok_subscription.get_auth",
            side_effect=rotating_auth,
        ),
        patch("gptme.llm.llm_openai._init_openai_client", side_effect=counting_init),
        patch("gptme.llm.llm_openai.chat", return_value=("ok", None)),
        patch("gptme.llm.llm_openai.stream", side_effect=stream_stub),
    ):
        try:
            _chat_complete(messages, "grok-subscription/grok-4.6", tools=None)
            _chat_complete(messages, "grok-subscription/grok-4.6", tools=None)
            list(_stream(messages, "grok-subscription/grok-4.6", tools=None))
            list(_stream(messages, "grok-subscription/grok-4.6", tools=None))
        finally:
            llm_openai.clients.pop("grok-subscription", None)

    assert builds == 2, (
        f"Expected exactly 2 rebuilds (initial + rotation), got {builds}"
    )


def test_get_auth_concurrent_threads_refresh_stored_token_once(tmp_path):
    """Concurrent get_auth() calls at expiry must only spend the refresh token once."""
    import threading

    import gptme.llm.llm_grok_subscription as mod

    token_path = tmp_path / "grok_subscription.json"
    mod._auth = None
    refresh_calls = 0
    call_lock = threading.Lock()
    barrier = threading.Barrier(4)

    with (
        patch(
            "gptme.llm.llm_grok_subscription._get_grok_cli_auth_path",
            return_value=tmp_path / "nonexistent.json",
        ),
        patch(
            "gptme.llm.llm_grok_subscription._get_token_storage_path",
            return_value=token_path,
        ),
    ):
        mod._save_tokens(
            SubscriptionAuth(
                access_token="old",
                refresh_token="R0",
                expires_at=time.time() - 10,
            )
        )

        def fake_post(url, data=None, headers=None, timeout=30):
            nonlocal refresh_calls
            time.sleep(0.05)
            with call_lock:
                refresh_calls += 1
                rt = data["refresh_token"]
                assert rt == "R0", f"reused refresh token {rt!r}"
            resp = MagicMock()
            resp.status_code = 200
            resp.json.return_value = {
                "access_token": "fresh-access",
                "refresh_token": "R1",
                "expires_in": 3600,
            }
            return resp

        results: list[str] = []

        def worker():
            barrier.wait()
            results.append(get_auth().access_token)

        try:
            with patch(
                "gptme.llm.llm_grok_subscription.requests.post",
                side_effect=fake_post,
            ):
                threads = [threading.Thread(target=worker) for _ in range(4)]
                for t in threads:
                    t.start()
                for t in threads:
                    t.join(timeout=5)
        finally:
            mod._auth = None

    assert refresh_calls == 1
    assert results == ["fresh-access"] * 4


def test_get_auth_concurrent_threads_refresh_cli_token_once_without_deadlock(
    tmp_path,
):
    """Concurrent get_auth() calls on expired grok CLI tokens refresh once and update auth.json."""
    import threading

    import gptme.llm.llm_grok_subscription as mod

    auth_file = tmp_path / "auth.json"
    auth_file.write_text(json.dumps(_grok_cli_auth_file(tmp_path, expired=True)))
    token_path = tmp_path / "grok_subscription.json"
    mod._auth = None
    refresh_calls = 0
    call_lock = threading.Lock()
    barrier = threading.Barrier(4)

    def fake_post(url, data=None, headers=None, timeout=30):
        nonlocal refresh_calls
        time.sleep(0.05)
        with call_lock:
            refresh_calls += 1
        resp = MagicMock()
        resp.status_code = 200
        resp.json.return_value = {
            "access_token": "cli-fresh",
            "refresh_token": "cli-R1",
            "expires_in": 3600,
        }
        return resp

    results: list[str] = []

    def worker():
        barrier.wait()
        results.append(get_auth().access_token)

    try:
        with (
            patch(
                "gptme.llm.llm_grok_subscription._get_grok_cli_auth_path",
                return_value=auth_file,
            ),
            patch(
                "gptme.llm.llm_grok_subscription._get_token_storage_path",
                return_value=token_path,
            ),
            patch(
                "gptme.llm.llm_grok_subscription.requests.post",
                side_effect=fake_post,
            ),
        ):
            threads = [threading.Thread(target=worker) for _ in range(4)]
            for t in threads:
                t.start()
            for t in threads:
                t.join(timeout=5)
    finally:
        mod._auth = None

    assert refresh_calls == 1
    assert results == ["cli-fresh"] * 4
    updated = json.loads(auth_file.read_text(encoding="utf-8"))
    key = next(iter(updated))
    assert updated[key]["key"] == "cli-fresh"
    assert updated[key]["refresh_token"] == "cli-R1"


def test_get_auth_reloads_fresh_tokens_under_file_lock(tmp_path):
    """If another process refreshes tokens before we acquire the lock, reload instead of refreshing."""
    import contextlib

    import gptme.llm.llm_grok_subscription as mod

    token_path = tmp_path / "grok_subscription.json"
    mod._auth = None

    with (
        patch(
            "gptme.llm.llm_grok_subscription._get_grok_cli_auth_path",
            return_value=tmp_path / "nonexistent.json",
        ),
        patch(
            "gptme.llm.llm_grok_subscription._get_token_storage_path",
            return_value=token_path,
        ),
    ):
        mod._save_tokens(
            SubscriptionAuth(
                access_token="stale",
                refresh_token="R0",
                expires_at=time.time() - 10,
            )
        )

        @contextlib.contextmanager
        def simulate_peer_refresh(_path):
            mod._save_tokens(
                SubscriptionAuth(
                    access_token="peer-fresh",
                    refresh_token="R1",
                    expires_at=time.time() + 3600,
                )
            )
            yield

        try:
            with (
                patch(
                    "gptme.llm.llm_grok_subscription._refresh_file_lock",
                    side_effect=simulate_peer_refresh,
                ),
                patch("gptme.llm.llm_grok_subscription.requests.post") as mock_post,
            ):
                result = get_auth()
        finally:
            mod._auth = None

    assert result.access_token == "peer-fresh"
    mock_post.assert_not_called()
