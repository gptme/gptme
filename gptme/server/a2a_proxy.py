"""Build A2A discovery URLs without trusting forwarded hosts or schemes."""

import os
import re
from urllib.parse import quote

from flask import request

_CLOUD_PREFIX = re.compile(r"/api/v1/instances/[A-Za-z0-9_-]+")
# WSGI mounts are not restricted to the cloud ID alphabet. Allow path-segment
# punctuation and spaces, but never URL delimiters or encoded separators.
_SCRIPT_ROOT = re.compile(r"(?:/(?:[A-Za-z0-9._~!$&'()*+,;=:@ -]|%20)+)+")


def endpoint_url() -> str:
    """Return this request's mounted A2A endpoint, or reject unsafe mounts.

    WSGI SCRIPT_NAME is server-provided and works without proxy-header trust.
    X-Forwarded-Prefix is opt-in and accepts only the cloud instance contract;
    the trusted proxy must overwrite client-supplied values. When both mount
    sources exist they must agree: never guess whether to concatenate them.
    The origin always comes from Flask's host_url, not forwarded host/proto.
    """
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
