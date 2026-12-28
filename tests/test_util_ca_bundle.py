"""Tests for the frozen-build CA bundle fallback (gptme/gptme#7198)."""

import os
import ssl
import sys
from pathlib import Path

import certifi
import httpcore2
import httpcore2._ssl as httpcore2_ssl
import pytest

from gptme.util import ca_bundle


@pytest.fixture
def no_system_store(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    """A frozen Linux build on a machine without ca-certificates."""
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(ca_bundle.platform, "system", lambda: "Linux")
    for var in ("SSL_CERT_FILE", "SSL_CERT_DIR"):
        # setenv first so teardown removes a value the code under test sets.
        monkeypatch.setenv(var, "")
        monkeypatch.delenv(var)
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))
    missing = tmp_path / "missing"
    paths = ssl.DefaultVerifyPaths(
        cafile="",
        capath="",
        openssl_cafile_env="SSL_CERT_FILE",
        openssl_cafile=str(missing / "cert.pem"),
        openssl_capath_env="SSL_CERT_DIR",
        openssl_capath=str(missing / "certs"),
    )
    monkeypatch.setattr(ssl, "get_default_verify_paths", lambda: paths)
    monkeypatch.setattr(ca_bundle, "_CA_FILE_CANDIDATES", ())
    monkeypatch.setattr(httpcore2_ssl, "CA_FILE_CANDIDATES", [])
    return tmp_path


def test_falls_back_to_certifi(no_system_store):
    bundle = ca_bundle.use_certifi_without_system_store()
    assert bundle is not None
    assert os.environ["SSL_CERT_FILE"] == bundle
    assert Path(bundle).read_text(encoding="utf-8") == Path(certifi.where()).read_text(
        encoding="utf-8"
    )


def test_fallback_outlives_the_server(no_system_store, monkeypatch: pytest.MonkeyPatch):
    # A onefile server's extraction dir goes away with it. A program started from
    # its shell (a tmux, a pip-installed gptme) must not keep a dead path.
    extracted = no_system_store / "_MEI123" / "cacert.pem"
    extracted.parent.mkdir()
    extracted.write_text("roots", encoding="utf-8")
    monkeypatch.setattr(certifi, "where", lambda: str(extracted))
    ca_bundle.use_certifi_without_system_store()
    extracted.unlink()
    assert Path(os.environ["SSL_CERT_FILE"]).read_text(encoding="utf-8") == "roots"


@pytest.mark.skipif(
    sys.platform != "linux",
    reason="httpcore2 uses the OS trust store via truststore on macOS/Windows",
)
def test_httpx2_context_trusts_certifi_after_fallback(no_system_store):
    # Before the fallback, httpx2's default context (what the provider SDKs
    # use) holds no CA at all on such a machine.
    assert httpcore2.default_ssl_context().cert_store_stats()["x509_ca"] == 0
    ca_bundle.use_certifi_without_system_store()
    assert httpcore2.default_ssl_context().cert_store_stats()["x509_ca"] > 0


def test_keeps_user_cert_file(no_system_store, monkeypatch: pytest.MonkeyPatch):
    custom = no_system_store / "ca.pem"
    custom.write_text("", encoding="utf-8")
    monkeypatch.setenv("SSL_CERT_FILE", str(custom))
    assert ca_bundle.use_certifi_without_system_store() is None
    assert os.environ["SSL_CERT_FILE"] == str(custom)


def test_keeps_user_cert_dir(no_system_store, monkeypatch: pytest.MonkeyPatch):
    custom = no_system_store / "custom-certs"
    custom.mkdir()
    monkeypatch.setenv("SSL_CERT_DIR", str(custom))
    assert ca_bundle.use_certifi_without_system_store() is None
    assert "SSL_CERT_FILE" not in os.environ


def test_unwritable_data_dir_uses_the_shipped_bundle(
    no_system_store, monkeypatch: pytest.MonkeyPatch
):
    (no_system_store / "file").write_text("", encoding="utf-8")
    monkeypatch.setenv("XDG_DATA_HOME", str(no_system_store / "file"))
    assert ca_bundle.use_certifi_without_system_store() == certifi.where()


def test_inherited_fallback_is_refreshed(no_system_store):
    # A second server started from the first one's shell, maybe a newer version.
    bundle = ca_bundle.use_certifi_without_system_store()
    assert bundle is not None
    Path(bundle).write_text("old roots", encoding="utf-8")
    assert ca_bundle.use_certifi_without_system_store() == bundle
    assert Path(bundle).read_text(encoding="utf-8") == Path(certifi.where()).read_text(
        encoding="utf-8"
    )


def test_keeps_missing_user_cert_file(no_system_store, monkeypatch: pytest.MonkeyPatch):
    # A private-CA mount that is gone must fail the connection, not widen trust.
    missing = str(no_system_store / "private-ca" / "ca.pem")
    monkeypatch.setenv("SSL_CERT_FILE", missing)
    assert ca_bundle.use_certifi_without_system_store() is None
    assert os.environ["SSL_CERT_FILE"] == missing


def test_keeps_missing_user_cert_dir(no_system_store, monkeypatch: pytest.MonkeyPatch):
    missing = str(no_system_store / "private-certs")
    monkeypatch.setenv("SSL_CERT_DIR", missing)
    assert ca_bundle.use_certifi_without_system_store() is None
    assert os.environ["SSL_CERT_DIR"] == missing
    assert "SSL_CERT_FILE" not in os.environ


def test_private_ca_from_user_dotenv_wins(
    no_system_store, monkeypatch: pytest.MonkeyPatch
):
    # serve() loads ~/.env before choosing the fallback, so a private CA set
    # there is kept instead of being shadowed by certifi.
    from gptme.util.env_file import load_user_dotenv

    private = no_system_store / "private-ca.pem"
    private.write_text("", encoding="utf-8")
    home = no_system_store / "home"
    home.mkdir()
    (home / ".env").write_text(f"SSL_CERT_FILE={private}\n", encoding="utf-8")
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("USERPROFILE", str(home))
    # Would turn the load into a no-op and the test into a false pass.
    monkeypatch.delenv("PYTHON_DOTENV_DISABLED", raising=False)
    load_user_dotenv()
    assert ca_bundle.use_certifi_without_system_store() is None
    assert os.environ["SSL_CERT_FILE"] == str(private)


def test_keeps_system_bundle_file(no_system_store, monkeypatch: pytest.MonkeyPatch):
    bundle = no_system_store / "ca-certificates.crt"
    bundle.write_text("", encoding="utf-8")
    monkeypatch.setattr(ca_bundle, "_CA_FILE_CANDIDATES", (str(bundle),))
    assert ca_bundle.use_certifi_without_system_store() is None
    assert "SSL_CERT_FILE" not in os.environ


def test_keeps_hashed_system_cert_dir(no_system_store, monkeypatch: pytest.MonkeyPatch):
    certs = no_system_store / "certs"
    certs.mkdir()
    (certs / "a1b2c3d4.0").write_text("", encoding="utf-8")
    paths = ssl.get_default_verify_paths()._replace(openssl_capath=str(certs))
    monkeypatch.setattr(ssl, "get_default_verify_paths", lambda: paths)
    assert ca_bundle.use_certifi_without_system_store() is None


def test_ignores_unhashed_cert_dir(no_system_store, monkeypatch: pytest.MonkeyPatch):
    # An empty or unrehashed directory (e.g. /usr/lib/ssl/certs without
    # ca-certificates) is not a usable store.
    certs = no_system_store / "certs"
    certs.mkdir()
    (certs / "README").write_text("", encoding="utf-8")
    paths = ssl.get_default_verify_paths()._replace(openssl_capath=str(certs))
    monkeypatch.setattr(ssl, "get_default_verify_paths", lambda: paths)
    assert ca_bundle.use_certifi_without_system_store() is not None


def test_not_frozen_is_untouched(no_system_store, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(sys, "frozen", False)
    assert ca_bundle.use_certifi_without_system_store() is None
    assert "SSL_CERT_FILE" not in os.environ


@pytest.mark.parametrize("system", ["Darwin", "Windows"])
def test_os_trust_store_platforms_untouched(
    no_system_store, monkeypatch: pytest.MonkeyPatch, system: str
):
    monkeypatch.setattr(ca_bundle.platform, "system", lambda: system)
    assert ca_bundle.use_certifi_without_system_store() is None


def test_drops_an_inherited_fallback_when_there_is_a_system_store(
    no_system_store, monkeypatch: pytest.MonkeyPatch
):
    ca_bundle.use_certifi_without_system_store()
    bundle = no_system_store / "ca-certificates.crt"
    bundle.write_text("", encoding="utf-8")
    monkeypatch.setattr(ca_bundle, "_CA_FILE_CANDIDATES", (str(bundle),))
    assert ca_bundle.use_certifi_without_system_store() is None
    assert "SSL_CERT_FILE" not in os.environ
