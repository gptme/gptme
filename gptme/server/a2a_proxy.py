"""Build A2A discovery URLs without trusting forwarded hosts or schemes."""

import ipaddress
import os
import re
from urllib.parse import quote, unquote, urlsplit

from flask import request

_CLOUD_PREFIX = re.compile(r"/api/v1/instances/[A-Za-z0-9_-]+")
# WSGI mounts are not restricted to the cloud ID alphabet. Allow path-segment
# punctuation and spaces, but never URL delimiters or encoded separators.
_SCRIPT_ROOT = re.compile(r"(?:/(?:[A-Za-z0-9._~!$&'()*+,;=:@ -]|%20)+)+")
_PUBLIC_URL_ENV = "GPTME_A2A_PUBLIC_URL"


def _loopback_host(hostname: str) -> bool:
    if hostname == "localhost":
        return True
    try:
        return ipaddress.ip_address(hostname).is_loopback
    except ValueError:
        return False


def _validate_public_url(value: str) -> str:
    """Validate an operator-set public base URL and return it without a slash."""
    name = _PUBLIC_URL_ENV
    if any(
        char.isspace() or ord(char) < 0x20 or 0x7F <= ord(char) <= 0x9F
        for char in value
    ):
        raise ValueError(f"{name} must not contain whitespace or control characters")
    if "\\" in value:
        raise ValueError(f"{name} must not contain backslashes")
    if "?" in value or "#" in value:
        raise ValueError(f"{name} must not contain a query or fragment")

    try:
        parts = urlsplit(value)
        hostname = parts.hostname
        _ = parts.port
    except ValueError as exc:
        raise ValueError(f"Invalid {name}") from exc

    scheme = parts.scheme.lower()
    if scheme not in {"http", "https"}:
        raise ValueError(f"{name} must use an http or https scheme")
    if not parts.netloc or not hostname:
        raise ValueError(f"{name} must include a host")
    if parts.username is not None or parts.password is not None:
        raise ValueError(f"{name} must not include credentials")

    decoded_path = unquote(parts.path)
    while True:
        further_decoded = unquote(decoded_path)
        if further_decoded == decoded_path:
            break
        decoded_path = further_decoded
    if "\\" in decoded_path:
        raise ValueError(f"{name} must not contain backslashes")
    if any(segment in {".", ".."} for segment in decoded_path.split("/")):
        raise ValueError(f"{name} must not contain dot segments")

    if scheme == "http" and not _loopback_host(hostname.lower()):
        raise ValueError(f"{name} must use https unless the host is loopback")

    return value.rstrip("/")


def configured_public_url() -> str | None:
    """Return the validated explicit public base URL, if one is configured."""
    value = os.environ.get(_PUBLIC_URL_ENV)
    if not value:  # unset or empty: same convention as GPTME_TRUST_PROXY_HEADERS
        return None
    return _validate_public_url(value)


def validate_configured_public_url() -> None:
    """Fail startup when the explicit public base URL is invalid."""
    configured_public_url()


def endpoint_url() -> str:
    """Return this request's mounted A2A endpoint, or reject unsafe mounts.

    WSGI SCRIPT_NAME is server-provided and works without proxy-header trust.
    X-Forwarded-Prefix is opt-in and accepts only the cloud instance contract;
    the trusted proxy must overwrite client-supplied values. When both mount
    sources exist they must agree: never guess whether to concatenate them.
    The origin always comes from Flask's host_url, not forwarded host/proto.

    ``GPTME_A2A_PUBLIC_URL`` is an operator-set public base URL. When present
    it is authoritative: request-derived origin, mount and forwarded prefix
    are ignored, so a TLS-terminating proxy needs no forwarded-header trust.
    """
    public_url = configured_public_url()
    if public_url is not None:
        return public_url + "/api/a2a"

    mount = request.script_root
    if mount and (
        not _SCRIPT_ROOT.fullmatch(mount)
        or any(segment in {".", ".."} for segment in mount.split("/"))
    ):
        raise ValueError("Invalid WSGI mount prefix")

    if os.environ.get("GPTME_TRUST_PROXY_HEADERS", "").lower() in {"1", "true", "yes"}:
        prefix = request.headers.get("X-Forwarded-Prefix")
        if prefix is not None:
            if not _CLOUD_PREFIX.fullmatch(prefix):
                raise ValueError("Invalid forwarded prefix")
            if mount and mount != prefix:
                raise ValueError("Conflicting WSGI and forwarded mount prefixes")
            mount = prefix

    # WSGI SCRIPT_NAME is already decoded: a literal %20 names a different
    # mount from a space and must become %2520 in the advertised URL.
    return (
        request.host_url.rstrip("/")
        + quote(mount, safe="/!$&'()*+,;=:@~-._")
        + "/api/a2a"
    )
