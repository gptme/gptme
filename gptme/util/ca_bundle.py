"""Fall back to certifi's CA bundle when a frozen build finds no system trust store.

The OpenAI and Anthropic SDKs use ``httpx2``, which on Linux trusts only
``SSL_CERT_FILE``/``SSL_CERT_DIR`` or the system store, never certifi. The
standalone ``gptme-server`` binary is meant for machines without Python, and a
slim container often has no ``ca-certificates`` either, so every provider call
failed with ``CERTIFICATE_VERIFY_FAILED`` (gptme/gptme#7198).
"""

import logging
import os
import platform
import re
import ssl
import sys
from pathlib import Path

from ..dirs import get_data_dir
from .file_write import write_private_text

logger = logging.getLogger(__name__)

# Where Linux distributions keep their CA bundle; the same list httpx2 and
# truststore fall back to when OpenSSL's compiled-in paths are unusable.
_CA_FILE_CANDIDATES = (
    "/etc/ssl/cert.pem",
    "/etc/pki/ca-trust/extracted/pem/tls-ca-bundle.pem",
    "/etc/pki/tls/cert.pem",
    "/etc/ssl/certs/ca-certificates.crt",
    "/etc/ssl/ca-bundle.pem",
)
_HASHED_CERT = re.compile(r"[0-9a-fA-F]{8}\.\d")


def _has_system_ca_store() -> bool:
    paths = ssl.get_default_verify_paths()
    if paths.openssl_cafile and os.path.isfile(paths.openssl_cafile):
        return True
    capath = paths.openssl_capath
    if capath and os.path.isdir(capath):
        try:
            if any(_HASHED_CERT.fullmatch(name) for name in os.listdir(capath)):
                return True
        except OSError:
            pass
    return any(os.path.isfile(path) for path in _CA_FILE_CANDIDATES)


def _fallback_file() -> Path:
    return get_data_dir() / "cacert.pem"


def _keep_bundle(bundle: str) -> str:
    """Copy certifi's bundle to a place that outlives this process.

    A onefile build unpacks certifi into a temp dir that dies with the server,
    while programs started from the shell tool (a tmux, a dev server) inherit
    SSL_CERT_FILE and may live on.
    """
    target = _fallback_file()
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        write_private_text(target, Path(bundle).read_text(encoding="utf-8"))
    except OSError as e:  # a read-only container: good for this process at least
        logger.warning("Could not copy the CA bundle to %s: %s", target, e)
        return bundle
    return str(target)


def use_certifi_without_system_store() -> str | None:
    """Point ``SSL_CERT_FILE`` at certifi's bundle if a frozen Linux build has no CA store.

    Returns the bundle path when the fallback was applied, else ``None``. Does
    nothing when the user set ``SSL_CERT_FILE``/``SSL_CERT_DIR`` (even to a path
    that is missing), when a system store exists, outside a frozen build, or on
    Windows/macOS, where httpx2 uses the OS trust store.
    """
    if not getattr(sys, "frozen", False):
        return None
    if platform.system() in ("Windows", "Darwin"):
        return None
    # Inherited from another server's fallback: decide again. A user's own override
    # that names a missing path is kept: the connection must fail rather than
    # silently trust public roots instead.
    cert_file = os.environ.get("SSL_CERT_FILE")
    if cert_file and cert_file == str(_fallback_file()):
        del os.environ["SSL_CERT_FILE"]
        cert_file = None
    cert_dir = os.environ.get("SSL_CERT_DIR")
    if cert_file or cert_dir:
        return None
    if _has_system_ca_store():
        return None
    try:
        import certifi

        bundle = _keep_bundle(certifi.where())
    except Exception as e:
        logger.warning("No system CA certificates found, and no fallback: %s", e)
        return None
    os.environ["SSL_CERT_FILE"] = bundle
    logger.info("No system CA certificates found; using the bundled %s", bundle)
    return bundle
