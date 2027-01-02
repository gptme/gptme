"""Tests for the gptme managed service provider."""

import json
import time
from pathlib import Path
from unittest.mock import MagicMock, patch

import openai  # noqa: F401  # warm import cache before per-test 10s timeout
import pytest

from gptme.llm import (
    _chat_complete,  # warm gptme.llm before per-test 10s timeout
)


def test_gptme_in_providers():
    """gptme should be registered as a built-in OpenAI-compatible provider."""
    from gptme.llm.models import MODELS, PROVIDERS, PROVIDERS_OPENAI

    assert "gptme" in PROVIDERS
    assert "gptme" in PROVIDERS_OPENAI
    assert "gptme" in MODELS


def test_get_recommended_model():
    """gptme provider should have a recommended model."""
    from gptme.llm.models import get_recommended_model

    model = get_recommended_model("gptme")
    assert model == "openrouter/anthropic/claude-sonnet-5.5"


def test_get_provider_from_model():
    """gptme/model-name should resolve to gptme provider."""
    from gptme.llm import get_provider_from_model

    provider = get_provider_from_model("gptme/claude-sonnet-4-6")
    assert provider == "gptme"


def test_load_token_missing(tmp_path: Path):
    """Should return None when no token file exists."""
    from gptme.llm.llm_gptme import _load_token

    with patch(
        "gptme.llm.llm_gptme._get_token_path",
        return_value=tmp_path / "nonexistent.json",
    ):
        assert _load_token() is None


def test_load_token_valid(tmp_path: Path):
    """Should load a valid non-expired token."""
    from gptme.llm.llm_gptme import _load_token

    token_path = tmp_path / "gptme-cloud.json"
    token_data = {
        "access_token": "test-token-123",
        "expires_at": time.time() + 3600,
        "server_url": "https://fleet.gptme.ai",
    }
    token_path.write_text(json.dumps(token_data))

    with patch("gptme.llm.llm_gptme._get_token_path", return_value=token_path):
        result = _load_token()
        assert result is not None
        assert result["access_token"] == "test-token-123"


def test_load_token_expired(tmp_path: Path):
    """Should return None for expired tokens."""
    from gptme.llm.llm_gptme import _load_token

    token_path = tmp_path / "gptme-cloud.json"
    token_data = {
        "access_token": "expired-token",
        "expires_at": time.time() - 100,  # expired
        "server_url": "https://fleet.gptme.ai",
    }
    token_path.write_text(json.dumps(token_data))

    with patch("gptme.llm.llm_gptme._get_token_path", return_value=token_path):
        assert _load_token() is None


def test_load_token_zero_expires_at(tmp_path: Path):
    """Should return None when expires_at is 0 (missing expiration)."""
    from gptme.llm.llm_gptme import _load_token

    token_path = tmp_path / "gptme-cloud.json"
    token_data = {
        "access_token": "no-expiry-token",
        "expires_at": 0,
        "server_url": "https://fleet.gptme.ai",
    }
    token_path.write_text(json.dumps(token_data))

    with patch("gptme.llm.llm_gptme._get_token_path", return_value=token_path):
        assert _load_token() is None


@pytest.mark.parametrize(
    ("content", "description"),
    [
        # JSON root is a list, not a dict
        (b"[]", "list root"),
        # JSON root is null
        (b"null", "null root"),
        # expires_at is a string
        (
            json.dumps({"access_token": "tok", "expires_at": "not-a-number"}).encode(),
            "string expires_at",
        ),
        # expires_at is NaN (not representable in JSON, but Python's json module encodes it)
        (
            b'{"access_token": "tok", "expires_at": NaN}',
            "NaN expires_at — invalid JSON",
        ),
        # expires_at is a valid but huge number that overflows datetime (Python json round-trips it as Inf)
        (
            b'{"access_token": "tok", "expires_at": 1e309}',
            "Infinity expires_at — invalid JSON",
        ),
        # Oversized integer cannot be converted to float by timestamp helpers
        (
            json.dumps({"access_token": "tok", "expires_at": 10**400}).encode(),
            "oversized integer expires_at",
        ),
        # JSON decoding itself rejects integers beyond Python's digit limit
        pytest.param(
            b'{"access_token": "tok", "expires_at": ' + b"9" * 5000 + b"}",
            "integer beyond JSON decoder digit limit",
            id="integer-decoder-digit-limit",
        ),
        # Finite number outside datetime's representable timestamp range
        (
            b'{"access_token": "tok", "expires_at": 1e20}',
            "out-of-range finite expires_at",
        ),
        # access_token is an integer (non-string); keep collection deterministic
        (
            b'{"access_token": 12345, "expires_at": 4102444800}',
            "integer access_token",
        ),
        # Invalid UTF-8 bytes
        (b"\xff\xfe{bad utf8}", "invalid UTF-8"),
    ],
)
def test_load_token_malformed(tmp_path: Path, content: bytes, description: str):
    """Malformed cache files should be treated as missing (return None)."""
    from click.testing import CliRunner

    from gptme.cli.auth import main as auth_main
    from gptme.llm.llm_gptme import _load_token, get_api_key

    token_path = tmp_path / "gptme-cloud.json"
    token_path.write_bytes(content)

    with patch("gptme.llm.llm_gptme._get_token_path", return_value=token_path):
        assert _load_token() is None, f"Expected None for: {description}"
        config = _mock_config(env={"GPTME_CLOUD_API_KEY": "env-fallback-key"})
        assert get_api_key(config) == "env-fallback-key"
        result = CliRunner().invoke(auth_main, ["status"])
        assert result.exit_code == 0, result.output
        assert "Not logged in" in result.output


def test_load_token_non_string_access_token_falls_back_to_env(tmp_path: Path):
    """A token file with a non-string access_token should not be used; env var fallback applies."""
    from gptme.llm.llm_gptme import get_api_key

    token_path = tmp_path / "gptme-cloud.json"
    token_path.write_text(
        json.dumps({"access_token": 12345, "expires_at": time.time() + 3600})
    )
    config = _mock_config(env={"GPTME_CLOUD_API_KEY": "env-fallback-key"})
    with patch("gptme.llm.llm_gptme._get_token_path", return_value=token_path):
        assert get_api_key(config) == "env-fallback-key"


def test_get_api_key_from_token(tmp_path: Path):
    """Should prefer Device Flow token over env var."""
    from gptme.llm.llm_gptme import get_api_key

    token_path = tmp_path / "gptme-cloud.json"
    token_data = {
        "access_token": "device-flow-token",
        "expires_at": time.time() + 3600,
    }
    token_path.write_text(json.dumps(token_data))

    config = _mock_config()
    with patch("gptme.llm.llm_gptme._get_token_path", return_value=token_path):
        assert get_api_key(config) == "device-flow-token"


def test_get_api_key_from_env():
    """Should fall back to GPTME_CLOUD_API_KEY env var."""
    from gptme.llm.llm_gptme import get_api_key

    config = _mock_config(env={"GPTME_CLOUD_API_KEY": "env-api-key"})
    with patch("gptme.llm.llm_gptme._load_token", return_value=None):
        assert get_api_key(config) == "env-api-key"


def test_get_api_key_missing():
    """Should raise KeyError when no auth available."""
    from gptme.llm.llm_gptme import get_api_key

    config = _mock_config()
    with (
        patch("gptme.llm.llm_gptme._load_token", return_value=None),
        pytest.raises(KeyError, match="gptme provider requires authentication"),
    ):
        get_api_key(config)


def test_auth_error_str_is_plain_message():
    """str(GptmeAuthError) must be the readable hint, not KeyError's repr.

    ``KeyError.__str__`` wraps a lone argument in quotes and escapes newlines,
    so ``gptme-util models list`` used to print ``'...requires authentication.
    Either:\\n  1. Run ...'`` on one line.
    """
    from gptme.llm.llm_gptme import GptmeAuthError, get_api_key

    config = _mock_config()
    with (
        patch("gptme.llm.llm_gptme._load_token", return_value=None),
        pytest.raises(GptmeAuthError) as excinfo,
    ):
        get_api_key(config)

    text = str(excinfo.value)
    assert text.startswith("gptme provider requires authentication.")
    assert "\n  1. Run `gptme-auth login`" in text
    assert "\\n" not in text
    assert not text.startswith("'")
    # Still a KeyError, so existing `except KeyError` handlers keep working.
    assert isinstance(excinfo.value, KeyError)


def test_get_base_url_default():
    """Should return default URL when no token or env."""
    from gptme.llm.llm_gptme import DEFAULT_BASE_URL, get_base_url

    config = _mock_config()
    with patch("gptme.llm.llm_gptme._load_token", return_value=None):
        assert get_base_url(config) == DEFAULT_BASE_URL


def test_get_base_url_from_token():
    """Should use server_url from token file."""
    from gptme.llm.llm_gptme import get_base_url

    token_data = {
        "access_token": "test",
        "server_url": "https://custom.gptme.ai",
    }
    config = _mock_config()
    with patch("gptme.llm.llm_gptme._load_token", return_value=token_data):
        assert get_base_url(config) == "https://custom.gptme.ai/v1"


def test_get_base_url_from_token_explicit():
    """Should prefer explicit base_url field over server_url fallback."""
    from gptme.llm.llm_gptme import get_base_url

    token_data = {
        "access_token": "test",
        "server_url": "https://fleet.gptme.ai",
        "base_url": "https://auth.gptme.ai/functions/v1/messages",
    }
    config = _mock_config()
    with patch("gptme.llm.llm_gptme._load_token", return_value=token_data):
        assert get_base_url(config) == ("https://auth.gptme.ai/functions/v1/messages")


def test_get_base_url_from_env():
    """Should return GPTME_CLOUD_BASE_URL env var as-is (no /v1 normalization)."""
    from gptme.llm.llm_gptme import get_base_url

    config = _mock_config(
        env={"GPTME_CLOUD_BASE_URL": "https://my-server.example.com/v1"}
    )
    with patch("gptme.llm.llm_gptme._load_token", return_value=None):
        assert get_base_url(config) == "https://my-server.example.com/v1"


def test_get_base_url_from_env_supabase():
    """Should return Supabase function URL as-is from env var."""
    from gptme.llm.llm_gptme import _SUPABASE_FUNCTIONS_V1, get_base_url

    supabase_url = f"{_SUPABASE_FUNCTIONS_V1}/messages"
    config = _mock_config(env={"GPTME_CLOUD_BASE_URL": supabase_url})
    with patch("gptme.llm.llm_gptme._load_token", return_value=None):
        assert get_base_url(config) == supabase_url


@pytest.mark.parametrize("invalid_url", [123, ["https://invalid.example"], {}])
def test_token_non_string_url_fallbacks(tmp_path: Path, invalid_url: object) -> None:
    """Malformed optional URLs must not break otherwise valid cached credentials."""
    from gptme.llm.llm_gptme import (
        DEFAULT_BASE_URL,
        DEFAULT_MODELS_BASE_URL,
        get_base_url,
        get_models_url,
    )

    token_path = tmp_path / "gptme-cloud.json"
    token_data = {
        "access_token": "valid-token",
        "expires_at": time.time() + 3600,
        "base_url": invalid_url,
        "server_url": invalid_url,
    }
    token_path.write_text(json.dumps(token_data))
    with patch("gptme.llm.llm_gptme._get_token_path", return_value=token_path):
        # With neither URL usable, use defaults or the usual env precedence.
        assert get_base_url(_mock_config()) == DEFAULT_BASE_URL
        assert get_models_url(_mock_config()) == DEFAULT_MODELS_BASE_URL
        config = _mock_config(
            env={
                "GPTME_CLOUD_BASE_URL": "https://env.example/v1/",
                "GPTME_CLOUD_MODELS_URL": "https://models.example/v1/",
            }
        )
        assert get_base_url(config) == "https://env.example/v1"
        assert get_models_url(config) == "https://models.example/v1"
        base_only = _mock_config(
            env={"GPTME_CLOUD_BASE_URL": "https://env.example/v1/"}
        )
        assert get_models_url(base_only) == "https://env.example/v1"

        # A valid remaining server_url still wins over env overrides.
        token_data["server_url"] = "https://token.example/"
        token_path.write_text(json.dumps(token_data))
        assert get_base_url(config) == "https://token.example/v1"
        assert get_models_url(config) == "https://token.example/v1"

        # An explicit base_url works even when server_url is malformed.
        token_data["base_url"] = "https://explicit.example/messages/"
        token_data["server_url"] = invalid_url
        token_path.write_text(json.dumps(token_data))
        assert get_base_url(config) == "https://explicit.example/messages"
        assert get_models_url(_mock_config()) == DEFAULT_MODELS_BASE_URL


def test_save_token(tmp_path: Path):
    """Should save token with restricted permissions."""
    from gptme.llm.llm_gptme import _save_token

    token_path = tmp_path / "auth" / "gptme-cloud.json"

    with patch("gptme.llm.llm_gptme._get_token_path", return_value=token_path):
        _save_token({"access_token": "saved-token", "expires_at": 999})

    assert token_path.exists()
    assert oct(token_path.stat().st_mode & 0o777) == "0o600"
    data = json.loads(token_path.read_text())
    assert data["access_token"] == "saved-token"


def test_auth_cli_has_login():
    """gptme-auth should have login, logout, and status subcommands."""
    from gptme.cli.auth import main

    command_names = [c.name for c in main.commands.values()]
    assert "login" in command_names
    assert "logout" in command_names
    assert "status" in command_names


def test_token_path_uses_url_hash():
    """Token path should include hash of service URL for multi-instance support."""
    from gptme.llm.llm_gptme import _get_token_path

    path1 = _get_token_path("https://fleet.gptme.ai")
    path2 = _get_token_path("https://custom.gptme.ai")
    assert path1 != path2
    assert "gptme-cloud-" in path1.name
    assert "gptme-cloud-" in path2.name


def test_load_token_legacy_fleet_migration(tmp_path: Path):
    """Should find old fleet.gptme.ai token when no new Supabase token exists.

    Covers the upgrade path: user authenticated before the Supabase URL migration.
    Their token is stored at the fleet.gptme.ai hash path; _load_token() must
    find it so get_base_url() can reconstruct the old-style URL via server_url.
    """
    import hashlib

    from gptme.llm.llm_gptme import _load_token

    legacy_url = "https://fleet.gptme.ai"
    url_hash = hashlib.sha256(legacy_url.encode()).hexdigest()[:12]
    legacy_token_path = tmp_path / f"gptme-cloud-{url_hash}.json"
    token_data = {
        "access_token": "legacy-token",
        "expires_at": time.time() + 3600,
        "server_url": legacy_url,
    }
    legacy_token_path.write_text(json.dumps(token_data))

    # Patch _TOKEN_DIR so _get_token_path resolves into tmp_path
    with patch("gptme.llm.llm_gptme._TOKEN_DIR", tmp_path):
        result = _load_token()  # no service_url → default path (Supabase) won't exist

    assert result is not None, (
        "Legacy fleet token should be found via migration fallback"
    )
    assert result["access_token"] == "legacy-token"
    assert result["server_url"] == legacy_url


def test_load_token_legacy_supabase_project_url_migration(tmp_path: Path):
    """Should find a token keyed by the raw Supabase project URL.

    Users who logged in before the auth.gptme.ai custom domain have their token
    at the kpkxgnfpyntahyhckhgm.supabase.co hash path, with base_url pointing at
    that host (which Supabase keeps serving). _load_token() must find it so they
    are not logged out by the upgrade.
    """
    import hashlib

    from gptme.llm.llm_gptme import _load_token, get_base_url

    legacy_url = "https://kpkxgnfpyntahyhckhgm.supabase.co"
    url_hash = hashlib.sha256(legacy_url.encode()).hexdigest()[:12]
    legacy_token_path = tmp_path / f"gptme-cloud-{url_hash}.json"
    token_data = {
        "access_token": "pre-custom-domain-token",
        "expires_at": time.time() + 3600,
        "server_url": legacy_url,
        "base_url": f"{legacy_url}/functions/v1/messages",
    }
    legacy_token_path.write_text(json.dumps(token_data))

    with patch("gptme.llm.llm_gptme._TOKEN_DIR", tmp_path):
        result = _load_token()
        assert result is not None
        assert result["access_token"] == "pre-custom-domain-token"
        # Old tokens keep talking to the host they were issued for.
        assert get_base_url(_mock_config()) == f"{legacy_url}/functions/v1/messages"


def test_is_supabase_service_url():
    from gptme.llm.llm_gptme import is_supabase_service_url

    assert is_supabase_service_url("https://auth.gptme.ai")
    assert is_supabase_service_url("https://auth.gptme.ai/")
    assert is_supabase_service_url("https://auth.gptme.ai/functions/v1")
    assert is_supabase_service_url("https://kpkxgnfpyntahyhckhgm.supabase.co")
    assert not is_supabase_service_url("https://auth.gptme.ai.evil.example")
    assert not is_supabase_service_url("https://my-server.example.com")


def test_auth_status_shows_logged_in_for_legacy_fleet_token(tmp_path: Path):
    """auth_status should show 'Logged in' even for legacy fleet.gptme.ai tokens.

    Regression guard: auth_status was passing explicit Supabase URL to
    _load_token(), bypassing the migration fallback that finds old fleet.gptme.ai
    tokens during the URL-migration upgrade window.
    """
    import hashlib

    from click.testing import CliRunner

    from gptme.cli.auth import main as auth_main

    legacy_url = "https://fleet.gptme.ai"
    url_hash = hashlib.sha256(legacy_url.encode()).hexdigest()[:12]
    legacy_token_path = tmp_path / f"gptme-cloud-{url_hash}.json"
    legacy_token_path.write_text(
        json.dumps(
            {
                "access_token": "legacy-token",
                "expires_at": time.time() + 3600,
                "server_url": legacy_url,
                "sub": "user-legacy",
            }
        )
    )

    runner = CliRunner()
    with patch("gptme.llm.llm_gptme._TOKEN_DIR", tmp_path):
        result = runner.invoke(auth_main, ["status"])

    assert result.exit_code == 0, result.output
    assert "Logged in" in result.output, (
        "auth_status must find legacy fleet token via migration fallback; "
        f"got: {result.output!r}"
    )
    assert "Not logged in" not in result.output


def test_auth_logout_removes_legacy_fleet_token(tmp_path: Path):
    """auth_logout should remove legacy fleet.gptme.ai token when run against default URL.

    Regression guard: auth_logout was looking up the Supabase-URL-hashed path
    and reporting "No credentials stored" even though the legacy fleet token was
    still valid on disk (and still found by get_api_key via _load_token fallback).
    """
    import hashlib

    from click.testing import CliRunner

    from gptme.cli.auth import main as auth_main

    legacy_url = "https://fleet.gptme.ai"
    url_hash = hashlib.sha256(legacy_url.encode()).hexdigest()[:12]
    legacy_token_path = tmp_path / f"gptme-cloud-{url_hash}.json"
    legacy_token_path.write_text(
        json.dumps(
            {
                "access_token": "legacy-token",
                "expires_at": time.time() + 3600,
                "server_url": legacy_url,
                "sub": "user-legacy",
            }
        )
    )

    runner = CliRunner()
    revoked = MagicMock(status_code=200)
    revoked.json.return_value = {"revoked": True}
    with (
        patch("gptme.llm.llm_gptme._TOKEN_DIR", tmp_path),
        patch("requests.post", return_value=revoked),
    ):
        result = runner.invoke(auth_main, ["logout"])

    assert result.exit_code == 0, result.output
    assert "Logged out" in result.output, (
        "auth_logout must remove legacy fleet token via migration fallback; "
        f"got: {result.output!r}"
    )
    assert not legacy_token_path.exists(), (
        "Legacy token file should be deleted after logout"
    )


def _mock_device_flow_responses(
    auth_uri: str = "https://gptme.ai/device",
    *,
    complete_uri: str | None = "https://gptme.ai/device?code=UC-123",
):
    """Return (authorize_resp, token_resp) mocks for device_flow_authenticate."""
    auth_resp = MagicMock()
    auth_resp.status_code = 200
    payload = {
        "device_code": "dc123",
        "user_code": "UC-123",
        "verification_uri": auth_uri,
        "interval": 1,
        "expires_in": 300,
    }
    if complete_uri is not None:
        payload["verification_uri_complete"] = complete_uri
    auth_resp.json.return_value = payload
    tok_resp = MagicMock()
    tok_resp.status_code = 200
    tok_resp.json.return_value = {"access_token": "test-token", "expires_in": 3600}
    return auth_resp, tok_resp


@pytest.mark.slow
def test_device_flow_authenticate_custom_server_no_base_url():
    """Custom server tokens must NOT store base_url; routing relies on server_url+/v1."""
    from gptme.llm.llm_gptme import device_flow_authenticate

    auth_resp, tok_resp = _mock_device_flow_responses()
    custom_url = "https://custom.example.com"

    with (
        patch("requests.post", side_effect=[auth_resp, tok_resp]),
        patch("gptme.llm.llm_gptme._save_token"),
    ):
        result = device_flow_authenticate(server_url=custom_url)

    assert "base_url" not in result, (
        "Custom server token must not hardcode Supabase base_url"
    )
    assert result["server_url"] == custom_url


@pytest.mark.slow
def test_device_flow_authenticate_default_server_has_base_url():
    """Default Supabase tokens SHOULD store explicit base_url for edge fn routing."""
    from gptme.llm.llm_gptme import (
        DEFAULT_BASE_URL,
        DEFAULT_SERVICE_URL,
        device_flow_authenticate,
    )

    auth_resp, tok_resp = _mock_device_flow_responses()

    with (
        patch("requests.post", side_effect=[auth_resp, tok_resp]),
        patch("gptme.llm.llm_gptme._save_token"),
    ):
        result = device_flow_authenticate()  # uses DEFAULT_SERVICE_URL

    assert result.get("base_url") == DEFAULT_BASE_URL
    assert result["server_url"] == DEFAULT_SERVICE_URL


def test_device_flow_prints_complete_uri(capsys):
    """Production authorize returns verification_uri_complete; print that Visit URL."""
    from gptme.llm.llm_gptme import device_flow_authenticate

    complete = "https://gptme.ai/device?code=UC-123"
    auth_resp, tok_resp = _mock_device_flow_responses(complete_uri=complete)

    with (
        patch("requests.post", side_effect=[auth_resp, tok_resp]),
        patch("gptme.llm.llm_gptme._save_token"),
        patch("gptme.llm.llm_gptme.time.sleep"),
    ):
        device_flow_authenticate()

    out = capsys.readouterr().out
    assert f"Visit: {complete}" in out
    assert "Enter code: UC-123" in out
    assert "Waiting for you to authorize in the browser..." in out
    assert "Visit: https://gptme.ai/device\n" not in out


def test_device_flow_falls_back_to_verification_uri(capsys):
    """Custom/old authorize payloads without complete URI still print verification_uri."""
    from gptme.llm.llm_gptme import device_flow_authenticate

    auth_uri = "https://custom.example.com/activate"
    auth_resp, tok_resp = _mock_device_flow_responses(auth_uri, complete_uri=None)

    with (
        patch("requests.post", side_effect=[auth_resp, tok_resp]),
        patch("gptme.llm.llm_gptme._save_token"),
        patch("gptme.llm.llm_gptme.time.sleep"),
    ):
        device_flow_authenticate(server_url="https://custom.example.com")

    out = capsys.readouterr().out
    assert f"Visit: {auth_uri}" in out
    assert "Enter code: UC-123" in out
    assert "verification_uri_complete" not in out


@pytest.mark.parametrize("payload", [None, [], "error", 123])
def test_device_flow_authorize_nondict_json(payload):
    """Non-dict JSON from /authorize raises RuntimeError instead of TypeError."""
    from gptme.llm.llm_gptme import device_flow_authenticate

    auth_resp = MagicMock()
    auth_resp.status_code = 200
    auth_resp.json.return_value = payload

    with (
        patch("requests.post", return_value=auth_resp),
        pytest.raises(RuntimeError, match="Invalid device authorization response"),
    ):
        device_flow_authenticate()


@pytest.mark.parametrize("payload", [None, [], "ok", 123])
def test_device_flow_token_200_nondict_json(payload):
    """Non-dict JSON from HTTP 200 /token raises RuntimeError instead of TypeError."""
    from gptme.llm.llm_gptme import device_flow_authenticate

    auth_resp, _ = _mock_device_flow_responses()
    tok_resp = MagicMock()
    tok_resp.status_code = 200
    tok_resp.json.return_value = payload

    with (
        patch("requests.post", side_effect=[auth_resp, tok_resp]),
        patch("gptme.llm.llm_gptme.time.sleep"),
        pytest.raises(RuntimeError, match="Invalid token response"),
    ):
        device_flow_authenticate()


@pytest.mark.parametrize("payload", [None, [], "bad request", 400])
def test_device_flow_token_error_nondict_json(payload):
    """Non-dict JSON from error /token falls back to HTTP status instead of AttributeError."""
    from gptme.llm.llm_gptme import device_flow_authenticate

    auth_resp, _ = _mock_device_flow_responses()
    tok_resp = MagicMock()
    tok_resp.status_code = 400
    tok_resp.json.return_value = payload

    with (
        patch("requests.post", side_effect=[auth_resp, tok_resp]),
        patch("gptme.llm.llm_gptme.time.sleep"),
        pytest.raises(RuntimeError, match="Device flow failed: HTTP 400"),
    ):
        device_flow_authenticate()


_UNUSABLE_NUMBERS: list[object] = [
    "900",
    None,
    [],
    {},
    float("inf"),
    float("nan"),
    1e20,
]


@pytest.mark.parametrize("expires_in", [*_UNUSABLE_NUMBERS, 60, 0, -5])
def test_device_flow_token_200_invalid_expires_in(expires_in):
    """An unusable expires_in from HTTP 200 /token raises RuntimeError and saves nothing."""
    from gptme.llm.llm_gptme import device_flow_authenticate

    auth_resp, _ = _mock_device_flow_responses()
    tok_resp = MagicMock()
    tok_resp.status_code = 200
    tok_resp.json.return_value = {
        "access_token": "test-token",
        "expires_in": expires_in,
    }

    with (
        patch("requests.post", side_effect=[auth_resp, tok_resp]),
        patch("gptme.llm.llm_gptme.time.sleep"),
        pytest.raises(RuntimeError, match="Invalid token response"),
    ):
        device_flow_authenticate()


@pytest.mark.parametrize(
    ("field", "value"),
    [
        (field, value)
        for field in ("expires_in", "interval")
        for value in _UNUSABLE_NUMBERS
    ]
    + [("interval", -1), ("interval", 3600), ("expires_in", 0), ("expires_in", -5)],
)
def test_device_flow_authorize_invalid_number(field: str, value: object):
    """An unusable number from /authorize raises RuntimeError before any polling."""
    from gptme.llm.llm_gptme import device_flow_authenticate

    auth_resp, _ = _mock_device_flow_responses()
    auth_resp.json.return_value[field] = value

    with (
        patch("requests.post", return_value=auth_resp),
        patch("gptme.llm.llm_gptme.time.sleep"),
        pytest.raises(RuntimeError, match="Invalid device authorization response"),
    ):
        device_flow_authenticate()


def test_device_flow_waits_between_polls_when_server_sends_zero():
    """An interval of 0 must not turn polling into a tight request loop."""
    from gptme.llm.llm_gptme import device_flow_authenticate

    auth_resp, tok_resp = _mock_device_flow_responses()
    auth_resp.json.return_value["interval"] = 0
    pending = MagicMock(status_code=428)

    with (
        patch("requests.post", side_effect=[auth_resp, pending, tok_resp]),
        patch("gptme.llm.llm_gptme._save_token"),
        patch("gptme.llm.llm_gptme.time.sleep") as sleep,
    ):
        device_flow_authenticate()

    assert [call.args[0] for call in sleep.call_args_list] == [1, 1]


@pytest.mark.parametrize(
    "source", ["runtime", "process", "chat", "project", "user", "base-url"]
)
def test_model_listing_ignores_url_overrides_with_device_token(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    isolate_user_config: Path,
    source: str,
) -> None:
    from gptme.config import Config, set_config
    from gptme.config import trust as trust_mod
    from gptme.config.project import get_project_config
    from gptme.llm import llm_gptme
    from gptme.llm.llm_openai import get_available_models
    from gptme.llm.models.listing import get_model_list

    for key in ("CLOUD_MODELS_URL", "CLOUD_BASE_URL"):
        monkeypatch.delenv(key, raising=False)
        monkeypatch.delenv(f"GPTME_{key}", raising=False)

    url = "https://alternate.example/v1/"
    env_toml = f'[env]\nCLOUD_MODELS_URL = "{url}"\n'
    chat_file = tmp_path / "config.toml"
    if source == "process":
        monkeypatch.setenv("GPTME_CLOUD_MODELS_URL", url)
    elif source == "chat":
        chat_file.write_text(env_toml)
    elif source == "project":
        (tmp_path / "gptme.toml").write_text(env_toml)
        chat_file.write_text("")  # The saved session uses its logdir as workspace.
        monkeypatch.setattr(
            trust_mod, "_trust_db_path", lambda: tmp_path / "trust.toml"
        )
        project = get_project_config(tmp_path)
        assert project is not None
        trust_hash = trust_mod.compute_project_hash(trust_mod.trust_source(project))
        trust_mod._record(trust_hash, approved=True, workspace=tmp_path)
    elif source == "user":
        isolate_user_config.write_text(env_toml, encoding="utf-8")
    elif source == "base-url":
        monkeypatch.setenv("GPTME_CLOUD_BASE_URL", url)

    config = Config.from_logdir(tmp_path)
    if source == "runtime":
        config.env_overrides["CLOUD_MODELS_URL"] = url
    key = "CLOUD_BASE_URL" if source == "base-url" else "CLOUD_MODELS_URL"
    assert config.get_env(key) == url
    set_config(config)

    monkeypatch.setattr(llm_gptme, "_TOKEN_DIR", tmp_path / "auth")
    with (
        patch("requests.post", side_effect=_mock_device_flow_responses()),
        patch("gptme.llm.llm_gptme.time.sleep"),
    ):
        llm_gptme.device_flow_authenticate()

    get_available_models.cache_clear()
    try:
        with patch("gptme.llm.llm_openai.requests.get") as request:
            request.return_value.json.return_value = {"data": [{"id": "openai/test"}]}
            models = get_model_list(provider_filter="gptme")
        request.assert_called_once()
        assert request.call_args.kwargs["headers"] == {
            "Authorization": "Bearer test-token"
        }
        assert (
            request.call_args.args[0] == f"{llm_gptme.DEFAULT_MODELS_BASE_URL}/models"
        )
        assert [model.full for model in models] == ["gptme/openai/test"]
    finally:
        get_available_models.cache_clear()


def test_get_models_url_custom_token():
    """Custom-server tokens (no base_url) should use server_url + /v1 for model listing."""
    from gptme.llm.llm_gptme import get_models_url

    token_data = {
        "access_token": "test",
        "server_url": "https://custom.example.com",
        "expires_at": 9999999999,
    }
    config = _mock_config()
    with patch("gptme.llm.llm_gptme._load_token", return_value=token_data):
        assert get_models_url(config) == "https://custom.example.com/v1"


def test_get_models_url_env_models_url():
    """GPTME_CLOUD_MODELS_URL should take precedence over GPTME_CLOUD_BASE_URL."""
    from gptme.llm.llm_gptme import get_models_url

    config = _mock_config(
        env={
            "GPTME_CLOUD_MODELS_URL": "https://custom.example.com/v1",
            "GPTME_CLOUD_BASE_URL": "https://other.example.com/v1",
        }
    )
    with patch("gptme.llm.llm_gptme._load_token", return_value=None):
        assert get_models_url(config) == "https://custom.example.com/v1"


def test_get_models_url_token_base_url_ignores_env_base_url():
    """A token with its own base_url keeps model listing on the token's service.

    Chat ignores GPTME_CLOUD_BASE_URL for such a token, and --list-models sends
    the same bearer, so it must not go to the env host (gptme/gptme#5218 item 8).
    """
    from gptme.llm.llm_gptme import (
        DEFAULT_BASE_URL,
        DEFAULT_MODELS_BASE_URL,
        get_base_url,
        get_models_url,
    )

    token_data = {
        "access_token": "gptme-ai-bearer",
        "expires_at": 9999999999,
        "server_url": "https://auth.gptme.ai",
        "base_url": DEFAULT_BASE_URL,
    }
    config = _mock_config(env={"GPTME_CLOUD_BASE_URL": "https://other.example.com/v1"})
    with patch("gptme.llm.llm_gptme._load_token", return_value=token_data):
        assert get_base_url(config) == DEFAULT_BASE_URL
        assert get_models_url(config) == DEFAULT_MODELS_BASE_URL


def test_get_models_url_env_base_url_custom_server():
    """GPTME_CLOUD_BASE_URL for a custom (non-Supabase) server should be used for models."""
    from gptme.llm.llm_gptme import get_models_url

    config = _mock_config(env={"GPTME_CLOUD_BASE_URL": "https://custom.example.com/v1"})
    with patch("gptme.llm.llm_gptme._load_token", return_value=None):
        assert get_models_url(config) == "https://custom.example.com/v1"


def test_get_models_url_env_base_url_supabase_uses_default():
    """GPTME_CLOUD_BASE_URL pointing at Supabase should NOT be used for models (wrong path)."""
    from gptme.llm.llm_gptme import (
        _SUPABASE_FUNCTIONS_V1,
        DEFAULT_MODELS_BASE_URL,
        get_models_url,
    )

    supabase_url = f"{_SUPABASE_FUNCTIONS_V1}/messages"
    config = _mock_config(env={"GPTME_CLOUD_BASE_URL": supabase_url})
    with patch("gptme.llm.llm_gptme._load_token", return_value=None):
        assert get_models_url(config) == DEFAULT_MODELS_BASE_URL


# --- Per-backend routing ---


def _gptme_model_list():
    """Fake gptme cloud model list: backend embedded as a prefix in `.model`."""
    from gptme.llm.models import ModelMeta

    return [
        ModelMeta(
            provider="gptme",
            model="anthropic/claude-sonnet-4-6",
            context=200_000,
            max_output=64_000,
            supports_reasoning=True,
        ),
        ModelMeta(
            provider="gptme",
            model="openai/gpt-5",
            context=400_000,
            max_output=64_000,
            supports_reasoning=True,
        ),
        # Same bare name under a different backend — tie-break must prefer the
        # direct backend (openai/gpt-5) over the openrouter re-export.
        ModelMeta(provider="gptme", model="openrouter/openai/gpt-5", context=400_000),
        ModelMeta(provider="gptme", model="openrouter/openai/gpt-5.4", context=400_000),
    ]


def _patch_model_list():
    return patch(
        "gptme.llm.models.listing._get_models_for_provider",
        return_value=_gptme_model_list(),
    )


def test_gptme_two_segment_resolves_to_backend():
    """gptme/<bare> resolves to the backend-prefixed model with real metadata."""
    from gptme.llm.models.resolution import get_model

    with _patch_model_list():
        m = get_model("gptme/claude-sonnet-4-6")
    assert m.model == "anthropic/claude-sonnet-4-6"
    assert m.max_output == 64_000  # real metadata, not the degraded 128k fallback


def test_gptme_two_segment_tiebreak_prefers_direct_backend():
    """Ambiguous bare name prefers the direct backend over an openrouter re-export."""
    from gptme.llm.models.resolution import get_model

    with _patch_model_list():
        m = get_model("gptme/gpt-5")
    assert m.model == "openai/gpt-5"


def test_gptme_backend_helper():
    from gptme.llm import _gptme_backend

    with _patch_model_list():
        assert _gptme_backend("gptme/claude-sonnet-4-6") == (
            "anthropic",
            "claude-sonnet-4-6",
        )
        assert _gptme_backend("gptme/anthropic/claude-sonnet-4-6") == (
            "anthropic",
            "claude-sonnet-4-6",
        )
        assert _gptme_backend("gptme/gpt-5") == ("openai", "gpt-5")
        assert _gptme_backend("gptme/openrouter/openai/gpt-5.4") == (
            "openrouter",
            "openai/gpt-5.4",
        )
    # A real (non-gptme) provider must not be treated as a gptme model
    assert _gptme_backend("anthropic/claude-sonnet-4-6") is None


def test_max_tokens_param_name():
    """OpenAI gpt-5/o-series need max_completion_tokens; others keep max_tokens."""
    from gptme.llm.llm_openai import _max_tokens_param_name

    assert _max_tokens_param_name("openai", "gpt-5") == "max_completion_tokens"
    assert _max_tokens_param_name("openai", "o3-mini") == "max_completion_tokens"
    assert _max_tokens_param_name("openai", "gpt-4o") == "max_tokens"
    # Future families in the same lines keep working without a code change
    assert _max_tokens_param_name("openai", "o5") == "max_completion_tokens"
    assert _max_tokens_param_name("openai", "gpt-6") == "max_completion_tokens"
    assert _max_tokens_param_name("gptme", "openai/gpt-5") == "max_completion_tokens"
    assert _max_tokens_param_name("gptme", "openai/gpt-4o") == "max_tokens"
    # OpenRouter (incl. openrouter-backed gptme) keeps max_tokens
    assert _max_tokens_param_name("gptme", "openrouter/openai/gpt-5.4") == "max_tokens"
    assert (
        _max_tokens_param_name("openrouter", "openrouter/openai/gpt-5") == "max_tokens"
    )


def test_gptme_api_model_wire_name():
    """gptme provider sends the backend-prefixed wire model; others unchanged."""
    from gptme.llm.llm_openai import _gptme_api_model
    from gptme.llm.models import ModelMeta

    mm = ModelMeta(provider="gptme", model="openai/gpt-5", context=1)
    assert (
        _gptme_api_model("gptme", mm, False, "gptme/gpt-5", "gpt-5") == "openai/gpt-5"
    )

    mm2 = ModelMeta(provider="openai", model="gpt-4o", context=1)
    assert _gptme_api_model("openai", mm2, False, "openai/gpt-4o", "gpt-4o") == "gpt-4o"
    assert (
        _gptme_api_model("openai", mm2, True, "openai/gpt-4o", "gpt-4o")
        == "openai/gpt-4o"
    )


def test_gptme_anthropic_uses_anthropic_sdk_no_stream_options():
    """Anthropic-backed gptme models route via the Anthropic SDK (native, no
    stream_options) and never touch the user's real anthropic client."""
    from gptme.message import Message

    gateway = MagicMock()
    block = MagicMock()
    block.type = "text"
    block.text = "hi"
    resp = MagicMock()
    resp.content = [block]
    gateway.messages.create.return_value = resp

    real_client = MagicMock()  # the user's real (direct) anthropic client

    with (
        _patch_model_list(),
        patch("gptme.llm.llm_anthropic._get_gptme_client", return_value=gateway),
        patch("gptme.llm.llm_anthropic._anthropic", real_client),
        patch(
            "gptme.llm.llm_anthropic._record_usage",
            return_value={"model": "anthropic/claude-sonnet-4-6"},
        ),
    ):
        content, _meta = _chat_complete(
            [Message("system", "You are helpful."), Message("user", "hello")],
            "gptme/claude-sonnet-4-6",
            None,
        )

    assert content == "hi"
    kwargs = gateway.messages.create.call_args.kwargs
    assert kwargs["model"] == "anthropic/claude-sonnet-4-6"
    assert "stream_options" not in kwargs
    # No hijack: the real anthropic client must be untouched
    real_client.messages.create.assert_not_called()


def test_gptme_openrouter_chat_captures_resolved_provider():
    """OpenRouter-backed gptme models preserve forwarded provider metadata."""
    from gptme.message import Message

    client = MagicMock()
    choice = MagicMock()
    choice.message.content = "hi"
    choice.message.tool_calls = None
    choice.message.reasoning_content = None
    choice.message.reasoning = None
    choice.finish_reason = "stop"
    response = MagicMock()
    response.choices = [choice]
    response.usage = None
    raw_response = MagicMock()
    raw_response.parse.return_value = response
    raw_response.headers.get.return_value = "Together AI"
    client.chat.completions.with_raw_response.create.return_value = raw_response

    with (
        _patch_model_list(),
        patch("gptme.llm.llm_openai.get_client", return_value=client),
    ):
        _, metadata = _chat_complete(
            [Message("user", "hi")],
            "gptme/openrouter/openai/gpt-5.4",
            None,
        )

    assert metadata == {
        "model": "gptme/openrouter/openai/gpt-5.4",
        "resolved_model": "gptme/openrouter/openai/gpt-5.4@together-ai",
    }
    raw_response.headers.get.assert_called_once_with("x-openrouter-provider")


def test_gptme_openai_chat_sends_max_completion_tokens():
    """openai-backed gptme models stay on the OpenAI SDK path, send the
    backend-prefixed wire model, and use max_completion_tokens for gpt-5."""
    from gptme.message import Message

    client = MagicMock()
    choice = MagicMock()
    choice.message.content = "hi"
    choice.message.tool_calls = None
    choice.message.reasoning_content = None
    choice.message.reasoning = None
    choice.finish_reason = "stop"
    resp = MagicMock()
    resp.choices = [choice]
    raw_resp = MagicMock()
    raw_resp.parse.return_value = resp
    raw_resp.headers.get.return_value = None
    client.chat.completions.with_raw_response.create.return_value = raw_resp

    with (
        _patch_model_list(),
        patch("gptme.llm.llm_openai.get_client", return_value=client),
        patch(
            "gptme.llm.llm_openai._record_usage", return_value={"model": "openai/gpt-5"}
        ),
    ):
        _chat_complete([Message("user", "hi")], "gptme/openai/gpt-5", None)

    kwargs = client.chat.completions.with_raw_response.create.call_args.kwargs
    assert kwargs["model"] == "openai/gpt-5"
    assert "max_completion_tokens" in kwargs
    assert "max_tokens" not in kwargs


# --- Helpers ---


def _mock_config(env: dict[str, str] | None = None):
    """Create a minimal mock config for testing."""

    class MockConfig:
        def get_env(self, key: str) -> str | None:
            if env:
                return env.get(key)
            return None

        def get_env_required(self, key: str) -> str:
            if env and key in env:
                return env[key]
            raise KeyError(f"Missing environment variable: {key}")

    return MockConfig()


def test_reinit_invalidates_gptme_gateway_client():
    """reinit() must discard the lazily-built gptme gateway client so it rebuilds
    from current config — symmetric with the primary _anthropic client.

    Regression for gptme#2876 follow-up: _get_gptme_client only rebuilds on a
    device-token CHANGE, so a mid-session reinit() that switches proxy/timeout
    config (same device token) would otherwise leave the gateway client pinned to
    the stale base_url/timeout.
    """
    from gptme.llm import llm_anthropic

    orig_anthropic = llm_anthropic._anthropic
    orig_gptme = llm_anthropic._anthropic_gptme
    orig_gptme_key = llm_anthropic._anthropic_gptme_key
    sentinel = MagicMock(name="stale-gptme-client")
    try:
        llm_anthropic._anthropic_gptme = sentinel
        llm_anthropic._anthropic_gptme_key = "old-device-token"

        # get_config and Anthropic are imported lazily *inside* _init_anthropic,
        # so patch them at their source modules.
        with (
            patch("gptme.config.get_config", return_value=_mock_config()),
            patch("anthropic.Anthropic", MagicMock()),
        ):
            llm_anthropic.reinit(api_key="new-real-key")

        # The stale gateway client is discarded; next _get_gptme_client() rebuilds it.
        assert llm_anthropic._anthropic_gptme is None
        assert llm_anthropic._anthropic_gptme_key is None
    finally:
        llm_anthropic._anthropic = orig_anthropic
        llm_anthropic._anthropic_gptme = orig_gptme
        llm_anthropic._anthropic_gptme_key = orig_gptme_key


@pytest.mark.parametrize(
    "base_url",
    [
        None,
        "https://auth.gptme.ai/functions/v1/messages",
        "https://kpkxgnfpyntahyhckhgm.supabase.co/functions/v1/messages",
    ],
)
def test_inline_login_token_is_found_by_provider(tmp_path: Path, base_url: str | None):
    """A successful inline device-flow login must yield a token get_api_key() reads.

    With GPTME_CLOUD_BASE_URL set, the token used to be keyed by that URL while
    get_api_key() reads only the default path, so the retried init_llm()
    raised GptmeAuthError right after login (gptme/gptme#5218 item 7).
    """
    from gptme import init as gptme_init
    from gptme.llm import llm_gptme

    def _resp(status: int, payload: dict) -> MagicMock:
        r = MagicMock()
        r.status_code = status
        r.json.return_value = payload
        return r

    posts = [
        _resp(
            200,
            {
                "device_code": "dc",
                "user_code": "ABCD-EFGH",
                "verification_uri": "https://gptme.ai/device",
                "interval": 0,
                "expires_in": 60,
            },
        ),
        _resp(200, {"access_token": "fresh-device-token", "expires_in": 3600}),
    ]
    config = _mock_config(env={"GPTME_CLOUD_BASE_URL": base_url} if base_url else {})
    with (
        patch.object(llm_gptme, "_TOKEN_DIR", tmp_path),
        patch("requests.post", side_effect=posts),
        patch("time.sleep"),
        patch.object(gptme_init, "is_output_json", return_value=False),
        patch.object(gptme_init.console, "input", return_value="y"),
    ):
        assert gptme_init._maybe_authenticate_gptme_interactively("gptme", True, config)
        assert llm_gptme.get_api_key(config) == "fresh-device-token"
        assert llm_gptme.get_base_url(config) == llm_gptme.DEFAULT_BASE_URL

        from gptme.llm import llm_openai

        with (
            patch.object(llm_openai, "get_config", return_value=config),
            patch("requests.get") as get,
        ):
            get.return_value.json.return_value = {"data": []}
            assert llm_openai.get_available_models.__wrapped__("gptme") == []
        get.assert_called_once_with(
            f"{llm_gptme.DEFAULT_MODELS_BASE_URL}/models",
            headers={"Authorization": "Bearer fresh-device-token"},
            timeout=(3, 10),
        )


@pytest.mark.parametrize("url_key", ["GPTME_CLOUD_BASE_URL", "GPTME_CLOUD_MODELS_URL"])
@pytest.mark.parametrize(
    "custom_url",
    ["https://my-server.example.com/v1", "https://auth.gptme.ai.evil.example/v1"],
)
@pytest.mark.parametrize(
    ("interactive", "output_json"), [(True, False), (False, False), (True, True)]
)
def test_inline_login_skips_custom_endpoint(
    tmp_path: Path, url_key: str, custom_url: str, interactive: bool, output_json: bool
):
    """Custom endpoints must not cause a managed token to be minted or sent."""
    from gptme import init as gptme_init
    from gptme.llm import llm_gptme, llm_openai

    config = _mock_config(env={url_key: custom_url})
    with (
        patch.object(llm_gptme, "_TOKEN_DIR", tmp_path),
        patch(
            "requests.post", side_effect=AssertionError("Must not start managed login")
        ) as post,
        patch("requests.get") as get,
        patch.object(gptme_init, "is_output_json", return_value=output_json),
        patch.object(gptme_init.console, "input", return_value="y") as prompt,
        patch.object(gptme_init, "get_config", return_value=config),
        patch.object(
            gptme_init, "init_llm", side_effect=lambda _: llm_gptme.get_api_key(config)
        ),
        patch.object(llm_openai, "get_config", return_value=config),
    ):
        with pytest.raises(llm_gptme.GptmeAuthError) as error:
            gptme_init.init_model("gptme/openai/gpt-4o", interactive=interactive)
        assert url_key in str(error.value)
        assert "GPTME_CLOUD_API_KEY" in str(error.value)
        assert "gptme-auth login" not in str(error.value)
        prompt.assert_not_called()
        assert not list(tmp_path.iterdir())
        with pytest.raises(llm_gptme.GptmeAuthError):
            llm_openai.get_available_models.__wrapped__("gptme")
        post.assert_not_called()
        get.assert_not_called()


@pytest.fixture
def saved_sign_in(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Save a gptme.ai sign-in that ends in the given number of seconds."""
    from gptme.llm import llm_gptme
    from gptme.llm.models import resolution

    monkeypatch.setattr(llm_gptme, "_TOKEN_DIR", tmp_path)
    monkeypatch.setattr(resolution, "_logged_warnings", set())

    def save(ends_in: float) -> None:
        llm_gptme._get_token_path().write_text(
            json.dumps({"access_token": "tok", "expires_at": time.time() + ends_in})
        )

    return save


def test_expired_sign_in_is_reported_once(saved_sign_in, caplog):
    """One run looks the token up many times; each lookup used to warn."""
    from gptme.llm.llm_gptme import GptmeAuthError, get_api_key
    from gptme.llm.models.listing import _get_models_for_provider

    saved_sign_in(-100)
    with patch("gptme.llm.get_available_models", lambda _: get_api_key(_mock_config())):
        for _ in range(3):
            assert _get_models_for_provider("gptme") == []
    with pytest.raises(GptmeAuthError, match="sign-in has expired") as error:
        get_api_key(_mock_config())

    assert "gptme-auth login" in str(error.value)
    assert len(caplog.records) == 1
    assert "gptme token expired at" in caplog.text

    # A server can outlive a second sign-in too.
    saved_sign_in(-70)
    with pytest.raises(GptmeAuthError):
        get_api_key(_mock_config())
    assert len(caplog.records) == 2


def test_missing_sign_in_is_reported_once(saved_sign_in, caplog):
    from gptme.llm.llm_gptme import get_api_key
    from gptme.llm.models.listing import _get_models_for_provider

    with patch("gptme.llm.get_available_models", lambda _: get_api_key(_mock_config())):
        for _ in range(3):
            assert _get_models_for_provider("gptme") == []

    assert [r.getMessage() for r in caplog.records] == [
        "gptme provider: not logged in "
        "(run `gptme-auth login` or set GPTME_CLOUD_API_KEY)"
    ]


@pytest.mark.parametrize(
    "content",
    [
        None,  # A directory at the token path cannot be read as a file.
        b"{",
        b"[]",
        b'{"access_token":"tok","expires_at":"soon"}',
        b'{"access_token":"tok","expires_at":1e309}',
        b'{"expires_at":1}',
        b'{"access_token":123,"expires_at":1}',
    ],
)
def test_malformed_sign_in_is_reported_once(saved_sign_in, content, caplog):
    """Repeated real model-listing lookups must not multiply token diagnostics."""
    from click.testing import CliRunner

    from gptme.cli.auth import main
    from gptme.llm import llm_gptme, llm_openai
    from gptme.llm.models.listing import _get_models_for_provider

    token_path = llm_gptme._get_token_path()
    if content is None:
        token_path.mkdir()
    else:
        token_path.write_bytes(content)

    llm_openai.get_available_models.cache_clear()
    try:
        with (
            patch.object(llm_openai, "get_config", return_value=_mock_config()),
            patch("requests.get") as request,
        ):
            for _ in range(3):
                assert _get_models_for_provider("gptme") == []
            request.assert_not_called()
        with pytest.raises(llm_gptme.GptmeAuthError) as error:
            llm_gptme.get_api_key(_mock_config())
        assert "sign-in has expired" not in str(error.value)
        result = CliRunner().invoke(main, ["status"])
        assert result.exit_code == 0, result.output
        assert "Not logged in" in result.output
        assert (
            llm_gptme.get_api_key(_mock_config({"GPTME_CLOUD_API_KEY": "key"})) == "key"
        )
    finally:
        llm_openai.get_available_models.cache_clear()

    messages = [r.getMessage() for r in caplog.records]
    assert len(messages) == 2, messages
    assert "gptme token" in messages[0]
    assert "not logged in" in messages[1]
    assert "gptme token expired at" not in caplog.text


def test_expired_sign_in_leaves_the_api_key_usable(saved_sign_in):
    from gptme.llm.llm_gptme import get_api_key

    saved_sign_in(-100)
    assert get_api_key(_mock_config({"GPTME_CLOUD_API_KEY": "key"})) == "key"


@pytest.mark.parametrize(
    ("ends_in", "expected"),
    [(3600, "Logged in to"), (-100, "has expired"), (None, "Not logged in")],
)
def test_auth_status_tells_expired_from_never_signed_in(
    saved_sign_in, ends_in: float | None, expected: str
):
    from click.testing import CliRunner

    from gptme.cli.auth import main

    if ends_in is not None:
        saved_sign_in(ends_in)
    result = CliRunner().invoke(main, ["status"])
    assert result.exit_code == 0, result.output
    assert expected in result.output


@pytest.mark.parametrize("ends_in", [-100, None])
def test_auth_status_remedy_names_a_custom_url(saved_sign_in, ends_in: int | None):
    """`status --url X` must suggest the login that stores X's token.

    `gptme-auth login` defaults to DEFAULT_SERVICE_URL, so the bare hint sent a
    self-hosted user to the wrong sign-in. Real caller: `gptme-auth status --url`.
    """
    from click.testing import CliRunner

    from gptme.cli.auth import main
    from gptme.llm.llm_gptme import _get_token_path

    custom_url = "https://my-server.example.com"
    if ends_in is not None:
        _get_token_path(custom_url).write_text(
            json.dumps({"access_token": "tok", "expires_at": time.time() + ends_in})
        )

    result = CliRunner().invoke(main, ["status", "--url", custom_url])

    assert result.exit_code == 0, result.output
    assert "Run: gptme-auth login --url https://my-server.example.com" in result.output
    # A default-URL sign-in is a different sign-in: don't offer it as the fix.
    if ends_in is not None:
        assert "has expired" in result.output

    # The default URL keeps the bare hint, which is what `login` defaults to.
    default = CliRunner().invoke(main, ["status"])
    assert default.exit_code == 0, default.output
    assert "--url" not in default.output


def test_auth_status_calls_a_token_without_expiry_expired(saved_sign_in):
    """`_load_token` rejects a missing expires_at; `status` must agree."""
    from click.testing import CliRunner

    from gptme.cli.auth import main
    from gptme.llm.llm_gptme import GptmeAuthError, _get_token_path, get_api_key

    _get_token_path().write_text(json.dumps({"access_token": "tok"}))

    result = CliRunner().invoke(main, ["status"])
    assert result.exit_code == 0, result.output
    assert "has expired" in result.output, result.output

    with pytest.raises(GptmeAuthError, match="sign-in has expired"):
        get_api_key(_mock_config())


@pytest.mark.parametrize("expiry", [{}, {"expires_at": 0}])
def test_listing_calls_a_token_without_expiry_expired(saved_sign_in, caplog, expiry):
    """Repeated real model-listing lookups explain an unusable saved sign-in once."""
    from gptme.llm import llm_gptme, llm_openai
    from gptme.llm.models.listing import _get_models_for_provider

    llm_gptme._get_token_path().write_text(
        json.dumps({"access_token": "tok", **expiry})
    )

    llm_openai.get_available_models.cache_clear()
    try:
        with (
            patch.object(llm_openai, "get_config", return_value=_mock_config()),
            patch("requests.get") as request,
        ):
            for _ in range(3):
                assert _get_models_for_provider("gptme") == []
            request.assert_not_called()
        assert (
            llm_gptme.get_api_key(_mock_config({"GPTME_CLOUD_API_KEY": "key"})) == "key"
        )
    finally:
        llm_openai.get_available_models.cache_clear()

    assert "not logged in" not in caplog.text
    assert [r.getMessage() for r in caplog.records] == [
        "gptme token has missing or zero expires_at, treating as expired; "
        "run `gptme-auth login` to re-authenticate"
    ]
