"""gptme managed service provider.

Uses the gptme cloud service as an OpenAI-compatible LLM proxy/gateway.
Authenticates via RFC 8628 Device Flow tokens from ``gptme-auth login``,
or falls back to a ``GPTME_CLOUD_API_KEY`` environment variable.

Usage:
    1. Authenticate: ``gptme-auth login``
    2. List models:  ``gptme --list-models`` (shows ``gptme/anthropic/MODEL`` etc.)
    3. Use models:   ``gptme -m gptme`` (the recommended one)

    Model IDs from the gptme cloud service include a provider prefix (e.g.
    ``anthropic/``, ``openai/``). The full model spec for gptme is therefore
    ``gptme/<provider>/<model>`` — e.g. ``gptme/anthropic/claude-sonnet-4-6``.

Token priority:
    1. Device Flow token from ``~/.config/gptme/auth/gptme-cloud-<hash>.json``
    2. ``GPTME_CLOUD_API_KEY`` environment variable
    3. Error with instructions

Base URL priority (chat completions):
    1. Token's ``base_url`` field (explicit, Supabase-aware)
    2. ``GPTME_CLOUD_BASE_URL`` environment variable
    3. Default: Supabase messages edge function

Models URL priority:
    1. Supabase functions/v1 base for tokens with an explicit ``base_url``
    2. Token's ``server_url`` field for custom-server tokens (no base_url)
    3. ``GPTME_CLOUD_MODELS_URL`` environment variable
    4. ``GPTME_CLOUD_BASE_URL`` for non-Supabase custom servers (env-var-only)
    5. Default: Supabase functions/v1 base

URL architecture:
    - LLM API calls go to Supabase edge functions, NOT fleet.gptme.ai.
    - fleet.gptme.ai only routes /api/v1/instances/ (traefik) and
      /api/v1/operator/ (fleet-operator). It has no /v1/chat/completions or
      /v1/models routes.
    - Chat completions: DEFAULT_BASE_URL (messages edge function)
    - Model listing:    DEFAULT_MODELS_BASE_URL (functions/v1 base)
    - Device auth:      DEFAULT_DEVICE_AUTH_URL (device-auth edge function)
"""

import hashlib
import json
import logging
import os
import stat
import tempfile
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

from ..config import Config
from ..constants import (
    DEFAULT_SERVICE_URL,
    LEGACY_SUPABASE_URL,
    SUPABASE_SERVICE_URLS,
    SUPABASE_URL,
    is_supabase_service_url,
)
from ..credentials import get_credentials_dir
from ..util.file_write import fsync_directory

logger = logging.getLogger(__name__)

# A token counts as expired this many seconds early.
_EXPIRY_MARGIN_S = 60


class GptmeAuthError(KeyError):
    """Raised when no valid gptme.ai credentials are found.

    Subclasses ``KeyError`` for backward compatibility with existing handlers.
    ``KeyError.__str__`` returns the *repr* of a single argument, which would
    print the multi-line hint as ``'...\\n  1. Run ...'``; render it verbatim.
    """

    def __str__(self) -> str:
        return str(self.args[0]) if len(self.args) == 1 else super().__str__()


# All gptme cloud API traffic goes through Supabase edge functions.
# fleet.gptme.ai is for user instance routing only (/api/v1/instances/, /api/v1/operator/).
# auth.gptme.ai is the Supabase custom domain in front of the managed project
# (kpkxgnfpyntahyhckhgm.supabase.co). Clients talk to the domain we control so a
# later move to self-hosted Supabase is a DNS change, not a client release.
_SUPABASE_URL = SUPABASE_URL
_SUPABASE_FUNCTIONS_V1 = f"{_SUPABASE_URL}/functions/v1"

# Chat completions endpoint — the messages function ignores sub-path, so the
# OpenAI SDK's /chat/completions suffix lands here without issue.
DEFAULT_BASE_URL = f"{_SUPABASE_FUNCTIONS_V1}/messages"

# Base for model listing — OpenAI SDK appends /models → /functions/v1/models ✓
DEFAULT_MODELS_BASE_URL = _SUPABASE_FUNCTIONS_V1

# DEFAULT_SERVICE_URL (token storage keying, not API calls) lives in ..constants.

# Device auth edge function.
DEFAULT_DEVICE_AUTH_URL = f"{_SUPABASE_FUNCTIONS_V1}/device-auth"

# Token storage directory
# get_credentials_dir() rejects an empty or relative XDG_CONFIG_HOME, which
# would otherwise put tokens under the current directory.
_TOKEN_DIR = get_credentials_dir() / "auth"

# Raw Supabase project URL that auth.gptme.ai fronts. Still served by Supabase;
# tokens created before the custom domain are keyed by it and carry it as base_url.
_LEGACY_SUPABASE_URL = LEGACY_SUPABASE_URL
_SUPABASE_SERVICE_URLS = SUPABASE_SERVICE_URLS

# Legacy service URLs whose token files should be checked as a migration fallback
# when no token exists at the current DEFAULT_SERVICE_URL path.
_LEGACY_SERVICE_URLS = [
    _LEGACY_SUPABASE_URL,
    "https://fleet.gptme.ai",
]


# Request headers the gptme.ai ``messages`` edge function reads for PostHog AI
# observability. It sets ``$ai_trace_id`` on every ``$ai_generation`` event from
# the conversation id, so all LLM calls of one conversation group into a trace.
# Sent only to the gptme proxy (see ``gptme_proxy_headers``), never upstream.
CONVERSATION_ID_HEADER = "X-Gptme-Conversation-Id"
INSTANCE_ID_HEADER = "X-Gptme-Instance-Id"
# The CLI conversation id is the log dir name, which ``--name`` makes free user
# text. Trace grouping only needs a stable, unique value, so send a UUIDv5 of
# the id: the readable name stays on the machine, and anyone who knows it can
# still recompute the trace id.
TRACE_ID_NAMESPACE = uuid.uuid5(uuid.NAMESPACE_URL, "https://gptme.ai/ai-trace-id")

# Path of the gptme-cloud messages edge function. Managed pods reach it at the
# Supabase URL the fleet operator injects as LLM_PROXY_URL, which can be an
# in-cluster gateway rather than auth.gptme.ai.
_MESSAGES_FUNCTION_PATH = "/functions/v1/messages"

# Printable ASCII except "%" is sent verbatim. Anything else (non-ASCII names,
# and "%" itself) is percent-encoded: HTTP clients encode header values as
# ASCII, and encoding "%" keeps distinct ids from mapping to one trace id.
_HEADER_SAFE_CHARS = "".join(chr(c) for c in range(0x20, 0x7F) if chr(c) != "%")


def is_gptme_proxy_url(url: str, instance_id: str | None = None) -> bool:
    """True if ``url`` is the gptme.ai LLM proxy (the cloud messages function).

    Always matches the managed service hosts. On a managed instance, also
    matches the configured ``LLM_PROXY_URL`` at the messages function path.
    A matching path alone is insufficient: custom providers on the same
    instance may use someone else's Supabase-based gateway.
    """
    from urllib.parse import urlsplit  # fmt: skip

    if is_supabase_service_url(url):
        return True
    if not instance_id:
        return False
    from ..config import get_config  # fmt: skip

    proxy_url = get_config().get_env("LLM_PROXY_URL")
    if not proxy_url:
        return False
    # OpenAI init() appends /messages when the configured URL omits it.
    proxy_url = proxy_url.rstrip("/")
    if not proxy_url.endswith("/messages"):
        proxy_url += "/messages"
    try:
        target = urlsplit(url.rstrip("/"))
        proxy = urlsplit(proxy_url)
    except ValueError:
        return False
    return (
        target.scheme in ("http", "https")
        and bool(target.netloc)
        and target.path.endswith(_MESSAGES_FUNCTION_PATH)
        and (target.scheme, target.netloc, target.path)
        == (proxy.scheme, proxy.netloc, proxy.path)
    )


def _header_value(value: str) -> str:
    from urllib.parse import quote  # fmt: skip

    return quote(value.strip(), safe=_HEADER_SAFE_CHARS)


def proxy_trace_id(conversation_id: str) -> str:
    """Opaque, stable trace id the proxy records as PostHog ``$ai_trace_id``."""
    return str(uuid.uuid5(TRACE_ID_NAMESPACE, conversation_id.strip()))


def gptme_proxy_headers(base_url: object) -> dict[str, str]:
    """Identity headers for a request to ``base_url``, if it is the gptme proxy.

    Returns ``{}`` for any other destination, so conversation and instance ids
    never reach a third-party provider. Computed per request: one server client
    serves many conversations.
    """
    if not base_url:
        return {}

    from ..config import get_config  # fmt: skip

    instance_id = (get_config().get_env("GPTME_INSTANCE_ID") or "").strip()
    if not is_gptme_proxy_url(str(base_url), instance_id):
        return {}

    from ..hooks.server_confirm import current_conversation_id  # fmt: skip
    from ..telemetry import get_conversation_context  # fmt: skip

    headers: dict[str, str] = {}
    # Server sessions set current_conversation_id; CLI chat() sets the
    # telemetry context from the log dir name.
    conversation_id = current_conversation_id.get() or get_conversation_context()[0]
    if conversation_id and conversation_id.strip():
        headers[CONVERSATION_ID_HEADER] = proxy_trace_id(conversation_id)
    if instance_id:
        headers[INSTANCE_ID_HEADER] = _header_value(instance_id)
    return headers


def _get_token_path(service_url: str | None = None) -> Path:
    """Get path to the Device Flow token file.

    Uses URL hash for multi-instance support.
    """
    url = service_url or DEFAULT_SERVICE_URL
    url_hash = hashlib.sha256(url.encode()).hexdigest()[:12]
    return _TOKEN_DIR / f"gptme-cloud-{url_hash}.json"


def _load_token(
    service_url: str | None = None, *, allow_expired: bool = False
) -> dict | None:
    """Load Device Flow token from disk.

    Returns the token dict if valid, None otherwise. With ``allow_expired`` an
    expired token is returned too, to tell "was signed in" from "never was".
    """
    from .models.resolution import log_warn_once

    token_path = _get_token_path(service_url)
    if not token_path.exists():
        # Migration: if using the default URL and no new token exists, check
        # legacy service URL paths so users authenticated before the Supabase
        # migration can still be found (their token has a server_url field
        # that get_base_url() uses to reconstruct the old-style URL).
        if service_url is None:
            for legacy_url in _LEGACY_SERVICE_URLS:
                legacy_path = _get_token_path(legacy_url)
                if legacy_path.exists():
                    token_path = legacy_path
                    break
            else:
                return None
        else:
            return None

    try:
        data = json.loads(token_path.read_bytes())
    except (ValueError, OSError, RecursionError) as e:
        # RecursionError: a deeply nested JSON document. Treat it like any other
        # unreadable token so callers can fall back to GPTME_CLOUD_API_KEY.
        log_warn_once(f"Failed to read gptme token: {e}")
        return None

    # Must be a JSON object — a list, null, string, etc. is not a valid token
    if not isinstance(data, dict):
        log_warn_once(
            "gptme token file is malformed (not a JSON object), treating as missing"
        )
        return None

    # Validate the credential before reporting expiry: a malformed file is not a
    # usable sign-in, even when its timestamp is in the past.
    access_token = data.get("access_token")
    if not isinstance(access_token, str) or not access_token:
        log_warn_once(
            "gptme token has missing or non-string access_token, treating as missing"
        )
        return None

    # Check expiration (with 60s buffer)
    # Treat missing/zero expires_at as expired to avoid bypassing expiration
    expires_at = data.get("expires_at", 0)
    if not isinstance(expires_at, (int, float)):
        log_warn_once("gptme token has non-numeric expires_at, treating as expired")
        return None
    # auth_status formats this timestamp. Validate its representability here so
    # malformed numbers also leave API-key fallback usable (including huge ints).
    try:
        datetime.fromtimestamp(expires_at, tz=timezone.utc)
    except (OverflowError, OSError, ValueError):
        log_warn_once("gptme token has out-of-range expires_at, treating as expired")
        return None
    if not allow_expired and (
        not expires_at or time.time() > expires_at - _EXPIRY_MARGIN_S
    ):
        if expires_at:
            # Every credential lookup comes through here: say it once. The time
            # makes a later sign-in that expires in the same process a new message.
            ended = datetime.fromtimestamp(expires_at, tz=timezone.utc)
            log_warn_once(
                f"gptme token expired at {ended:%Y-%m-%d %H:%M:%S} UTC, "
                "run `gptme-auth login` to re-authenticate"
            )
        else:
            log_warn_once(
                "gptme token has missing or zero expires_at, treating as expired; "
                "run `gptme-auth login` to re-authenticate"
            )
        return None

    return data


def sign_in_expired(service_url: str | None = None) -> bool:
    """Whether there is a stored sign-in and only its age makes it unusable."""
    data = _load_token(service_url, allow_expired=True)
    if not data:
        return False
    expires_at = data.get("expires_at", 0)
    # _load_token() rejects a missing or zero expires_at as expired; say the same
    # here, or `status`/the auth error call such a stored sign-in "not logged in".
    return not expires_at or time.time() > expires_at - _EXPIRY_MARGIN_S


def get_api_key(config: Config) -> str:
    """Get the API key for the gptme provider.

    Priority:
    1. Device Flow token from disk
    2. ``GPTME_CLOUD_API_KEY`` environment variable
    3. Raises an error with instructions
    """
    # Try Device Flow token first
    token_data = _load_token()
    access_token = token_data.get("access_token") if token_data else None
    if isinstance(access_token, str) and access_token:
        return access_token

    # Fall back to API key env var
    api_key = config.get_env("GPTME_CLOUD_API_KEY")
    if api_key:
        return api_key

    if sign_in_expired():
        raise GptmeAuthError(
            "Your gptme.ai sign-in has expired. Either:\n"
            "  1. Run `gptme-auth login` to sign in again\n"
            "  2. Set the GPTME_CLOUD_API_KEY environment variable"
        )
    raise GptmeAuthError(
        "gptme provider requires authentication. Either:\n"
        "  1. Run `gptme-auth login` to authenticate via Device Flow\n"
        "  2. Set the GPTME_CLOUD_API_KEY environment variable"
    )


def get_base_url(config: Config) -> str:
    """Get the base URL for gptme cloud chat completions.

    Checks (in order):
    1. Token file's ``base_url`` field (explicit, set by device_flow_authenticate)
    2. ``GPTME_CLOUD_BASE_URL`` environment variable
    3. Default: Supabase messages edge function

    The returned URL is used as the OpenAI SDK base_url. For chat completions,
    this points at the Supabase messages function. For model listing, use
    get_models_url() instead.
    """
    token_data = _load_token()
    if token_data:
        # New explicit base_url field (Supabase-aware, set by device_flow_authenticate)
        base_url_field = token_data.get("base_url")
        if isinstance(base_url_field, str) and base_url_field:
            return base_url_field.rstrip("/")
        # Legacy: token has server_url but no base_url — reconstruct old-style
        # (e.g. tokens saved before this fix, pointing at fleet.gptme.ai)
        server_url_field = token_data.get("server_url")
        if isinstance(server_url_field, str) and server_url_field:
            server_url = server_url_field.rstrip("/")
            if not server_url.endswith("/v1"):
                server_url += "/v1"
            return server_url

    env_url = config.get_env("GPTME_CLOUD_BASE_URL")
    if env_url:
        return env_url.rstrip("/")

    return DEFAULT_BASE_URL


def get_models_url(config: Config) -> str:
    """Get the base URL for gptme cloud model listing.

    The model-listing client appends /models to the returned URL.
    Checks (in order):
    1. Supabase functions/v1 base if the token has an explicit ``base_url``.
       Managed Device Flow tokens must not be redirected by configuration: chat
       already ignores URL overrides for them (see get_base_url), and the same
       bearer is sent here.
    2. Token file's ``server_url`` field (custom-server token without base_url)
       → uses server_url + /v1 as the models base
    3. ``GPTME_CLOUD_MODELS_URL`` environment variable
    4. ``GPTME_CLOUD_BASE_URL`` env var when pointing at a non-Supabase server
       → env-var-only users with custom OpenAI-compatible APIs
    5. Default: Supabase functions/v1 base
    """
    token_data = _load_token()
    if token_data:
        base_url_field = token_data.get("base_url")
        if isinstance(base_url_field, str) and base_url_field:
            # Managed tokens use the sibling models function. Do not let
            # configuration redirect requests carrying the Device Flow bearer.
            return DEFAULT_MODELS_BASE_URL

        # Custom-server token (server_url without explicit base_url)
        server_url_field = token_data.get("server_url")
        if isinstance(server_url_field, str) and server_url_field:
            server_url = server_url_field.rstrip("/")
            if not server_url.endswith("/v1"):
                server_url += "/v1"
            return server_url

    env_url = config.get_env("GPTME_CLOUD_MODELS_URL")
    if env_url:
        return env_url.rstrip("/")

    # For env-var-only users with a custom server (GPTME_CLOUD_BASE_URL not pointing
    # at Supabase), use the same base URL for model listing — standard OpenAI-compatible
    # APIs serve both /chat/completions and /models from the same base.
    base_url = config.get_env("GPTME_CLOUD_BASE_URL")
    if base_url and not is_supabase_service_url(base_url):
        return base_url.rstrip("/")

    return DEFAULT_MODELS_BASE_URL


def _expiry_timestamp(expires_in: float, more_than: float = 0) -> float:
    """Turn a server's ``expires_in`` (seconds) into a usable timestamp.

    Raises for values that are not numbers, not finite, out of range, or not
    ``more_than`` the given number of seconds.
    """
    if expires_in <= more_than:
        raise ValueError(f"expires_in too short: {expires_in}")
    expires_at = time.time() + expires_in
    datetime.fromtimestamp(expires_at, tz=timezone.utc)
    return expires_at


def device_flow_authenticate(
    server_url: str = DEFAULT_SERVICE_URL,
    device_auth_url: str = DEFAULT_DEVICE_AUTH_URL,
) -> dict:
    """Perform RFC 8628 Device Flow authentication.

    Args:
        server_url: Base URL of the gptme LLM service (without /v1 suffix).
            Used only for token storage keying, not for auth endpoints.
        device_auth_url: Base URL of the device-auth edge function.
            Defaults to the Supabase edge function that replaced the fleet-operator
            auth endpoints (gptme-cloud#287).

    Returns:
        Token data dict with access_token, expires_at, server_url.
    """
    import requests

    auth_base = device_auth_url.rstrip("/")
    service_base = server_url.rstrip("/").removesuffix("/v1")

    # Step 1: Request device authorization
    resp = requests.post(
        f"{auth_base}/authorize",
        json={"client_id": "gptme-cli"},
        timeout=30,
    )
    resp.raise_for_status()

    try:
        data = resp.json()
        if not isinstance(data, dict):
            raise TypeError(f"expected JSON object, got {type(data).__name__}")
        device_code = data["device_code"]
        user_code = data["user_code"]
        verification_uri = data["verification_uri"]
        verification_uri_complete = data.get("verification_uri_complete") or ""
        interval = data.get("interval", 5)
        expires_in = data.get("expires_in", 900)
        deadline = _expiry_timestamp(expires_in)
        # A longer interval would sleep past the deadline before the first poll.
        if not 0 <= interval < expires_in:
            raise ValueError(f"interval out of range: {interval}")
        # Zero would poll in a tight loop for as long as the code is valid.
        interval = max(interval, 1)
    except (KeyError, TypeError, ValueError, OverflowError, OSError) as e:
        raise RuntimeError(f"Invalid device authorization response: {e}") from e

    # Step 2: Display code to user. Prefer the RFC 8628 complete URI when the
    # server sends it so the user does not retype the code (gptme.ai production
    # returns https://gptme.ai/device?code=XXXX-XXXX).
    visit_uri = verification_uri_complete.strip() or verification_uri
    print(f"\nVisit: {visit_uri}")
    print(f"Enter code: {user_code}")
    print("Waiting for you to authorize in the browser...\n")

    # Step 3: Poll for token
    while time.time() < deadline:
        time.sleep(interval)

        try:
            poll_resp = requests.post(
                f"{auth_base}/token",
                json={
                    "device_code": device_code,
                    "client_id": "gptme-cli",
                    "grant_type": "urn:ietf:params:oauth:grant-type:device_code",
                },
                timeout=30,
            )
        except requests.RequestException:
            continue

        if poll_resp.status_code == 200:
            try:
                token_data = poll_resp.json()
                if not isinstance(token_data, dict):
                    raise TypeError(
                        f"expected JSON object, got {type(token_data).__name__}"
                    )
                access_token = token_data["access_token"]
                expires_at = _expiry_timestamp(
                    token_data.get("expires_in", 86400),
                    more_than=_EXPIRY_MARGIN_S,
                )
            except (KeyError, TypeError, ValueError, OverflowError, OSError) as e:
                raise RuntimeError(f"Invalid token response: {e}") from e

            # Save token; keyed by service URL.
            # base_url is only set for the default Supabase service — custom servers
            # use the server_url+/v1 fallback in get_base_url() instead.
            result: dict = {
                "access_token": access_token,
                "expires_at": expires_at,
                "server_url": service_base,
                "auth_url": auth_base,  # where `gptme-auth logout` ends it
            }
            if is_supabase_service_url(service_base):
                result["base_url"] = f"{service_base}/functions/v1/messages"
            _save_token(result, service_base)
            return result

        if poll_resp.status_code == 428:
            # authorization_pending — keep polling
            continue
        if poll_resp.status_code >= 500:
            # The device code stays valid, so a server hiccup is no reason to stop.
            continue

        # Other errors
        try:
            error_data = poll_resp.json()
            error = (
                error_data.get("error", "unknown")
                if isinstance(error_data, dict)
                else f"HTTP {poll_resp.status_code}"
            )
        except (json.JSONDecodeError, KeyError):
            error = f"HTTP {poll_resp.status_code}"

        if error == "authorization_pending":
            continue
        # A 429 that doesn't end the sign-in only means: ask less often.
        if error == "slow_down" or (
            poll_resp.status_code == 429
            and error not in ("access_denied", "expired_token")
        ):
            interval = min(interval + 5, 30)
            continue
        raise RuntimeError(f"Device flow failed: {error}")

    raise RuntimeError(
        "Device flow timed out — code expired. "
        "Sign in or create an account at gptme.ai and retry, "
        "or set an API key (gptme-onboard / provider env vars)."
    )


def _save_token(token_data: dict, service_url: str | None = None) -> None:
    """Publish private JSON without truncating a previous usable login on failure.

    Refuse destination aliases rather than replacing only one hard-link name or
    following a symlink. This is not a concurrent-writer guarantee; on POSIX the
    staged file and then the directory are fsynced for power-loss durability.
    POSIX mode 0600 does not establish native Windows ACL protection.
    """
    content = json.dumps(token_data, indent=2)
    token_path = _get_token_path(service_url)
    token_path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    try:
        info = token_path.lstat()
    except FileNotFoundError:
        info = None
    if info is not None and (not stat.S_ISREG(info.st_mode) or info.st_nlink != 1):
        raise ValueError("Token destination must be a regular, non-aliased file")

    # mkstemp opens exclusively with mode 0600, before any credential bytes are
    # written. A sibling keeps os.replace on the same filesystem.
    fd, name = tempfile.mkstemp(prefix=".gptme-token-", dir=token_path.parent)
    temporary = Path(name)
    try:
        try:
            stream = os.fdopen(fd, "w", encoding="utf-8")
        except BaseException:
            os.close(fd)
            raise
        with stream:
            stream.write(content)
            # Sync before the rename publishes it, and the directory after, so
            # neither a crash nor power loss leaves a truncated or reverted
            # token file (gptme/gptme#6084).
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, token_path)
        fsync_directory(token_path.parent)
    finally:
        temporary.unlink(missing_ok=True)
