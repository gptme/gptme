"""Mounted A2A discovery uses explicit proxy trust, not forwarded origins."""

import pytest

pytest.importorskip(
    "flask", reason="flask not installed, install server extras (-E server)"
)

from flask import Flask

from gptme.server.a2a_proxy import endpoint_url

PREFIX = "/api/v1/instances/agent_123-ABC"
ORIGIN = "https://local.example:8443"


@pytest.fixture
def app(monkeypatch: pytest.MonkeyPatch) -> Flask:
    monkeypatch.delenv("GPTME_TRUST_PROXY_HEADERS", raising=False)
    monkeypatch.delenv("GPTME_A2A_PUBLIC_URL", raising=False)
    return Flask(__name__)


@pytest.mark.parametrize("trust", [None, "", "0", "false", "no", "on", "enabled"])
@pytest.mark.parametrize("prefix", [PREFIX, "https://evil.example/", "/../evil"])
def test_untrusted_prefix_ignored(
    app: Flask, monkeypatch: pytest.MonkeyPatch, trust: str | None, prefix: str
) -> None:
    if trust is not None:
        monkeypatch.setenv("GPTME_TRUST_PROXY_HEADERS", trust)
    with app.test_request_context(
        "/.well-known/agent-card.json",
        base_url=ORIGIN,
        headers={"X-Forwarded-Prefix": prefix},
    ):
        assert endpoint_url() == ORIGIN + "/api/a2a"


@pytest.mark.parametrize("trust", ["1", "true", "yes", "TRUE", "Yes"])
def test_trusted_cloud_prefix(
    app: Flask, monkeypatch: pytest.MonkeyPatch, trust: str
) -> None:
    monkeypatch.setenv("GPTME_TRUST_PROXY_HEADERS", trust)
    with app.test_request_context(
        "/.well-known/agent-card.json",
        base_url=ORIGIN,
        headers={
            "X-Forwarded-Prefix": PREFIX,
            "X-Forwarded-Host": "evil.example",
            "X-Forwarded-Proto": "http",
            "Forwarded": "host=evil.example;proto=http",
        },
    ):
        assert endpoint_url() == ORIGIN + PREFIX + "/api/a2a"


@pytest.mark.parametrize("trust", [False, True])
def test_missing_prefix_preserves_local_behavior(
    app: Flask, monkeypatch: pytest.MonkeyPatch, trust: bool
) -> None:
    if trust:
        monkeypatch.setenv("GPTME_TRUST_PROXY_HEADERS", "true")
    with app.test_request_context("/", base_url=ORIGIN):
        assert endpoint_url() == ORIGIN + "/api/a2a"


@pytest.mark.parametrize(
    "prefix",
    [
        "",
        "/api/v1/instances/",
        "/api/v1/instances/a/b",
        "/api/v1/instances/a/",
        "/api/v1/instances/.",
        "/api/v1/instances/..",
        "/api/v1/instances/a.b",
        "/api/v1/instances/a%2Fb",
        "/api/v1/instances/%252e%252e",
        "/api/v1/instances/a,b",
        PREFIX + "," + PREFIX,
        PREFIX + "?q=1",
        PREFIX + "#fragment",
        PREFIX + "\\evil",
        PREFIX + "\x00",
        PREFIX + "\t",
        PREFIX + "\r\nInjected: yes",
        PREFIX + "\x7f",
        PREFIX + " ",
        " " + PREFIX,
        "/api/v1/instances/á",
        "api/v1/instances/a",
        "//evil.example/api/v1/instances/a",
        "https://evil.example/api/v1/instances/a",
        "/other/a",
    ],
)
def test_invalid_trusted_prefix_fails_closed(
    app: Flask, monkeypatch: pytest.MonkeyPatch, prefix: str
) -> None:
    monkeypatch.setenv("GPTME_TRUST_PROXY_HEADERS", "true")
    # Raw WSGI input also exercises controls rejected by Flask's header builder.
    with (
        app.test_request_context(
            "/", base_url=ORIGIN, environ_overrides={"HTTP_X_FORWARDED_PREFIX": prefix}
        ),
        pytest.raises(ValueError, match="prefix"),
    ):
        endpoint_url()


@pytest.mark.parametrize(
    "mount",
    [
        "/mounted",
        "/nested/app.v1~",
        PREFIX,
        "/@team/gptme",
        "/a+b",
        "/svc:1",
        "/!$&'()*+,;=:@",
    ],
)
@pytest.mark.parametrize("trust", [False, True])
def test_wsgi_script_root_respected(
    app: Flask, monkeypatch: pytest.MonkeyPatch, mount: str, trust: bool
) -> None:
    if trust:
        monkeypatch.setenv("GPTME_TRUST_PROXY_HEADERS", "yes")
    with app.test_request_context(
        "/", base_url=ORIGIN, environ_overrides={"SCRIPT_NAME": mount}
    ):
        assert endpoint_url() == ORIGIN + mount + "/api/a2a"


def test_script_root_and_same_forwarded_prefix_not_doubled(
    app: Flask, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("GPTME_TRUST_PROXY_HEADERS", "1")
    with app.test_request_context(
        "/",
        base_url=ORIGIN,
        headers={"X-Forwarded-Prefix": PREFIX},
        environ_overrides={"SCRIPT_NAME": PREFIX},
    ):
        assert endpoint_url() == ORIGIN + PREFIX + "/api/a2a"


def test_conflicting_mount_sources_fail_closed(
    app: Flask, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("GPTME_TRUST_PROXY_HEADERS", "1")
    with (
        app.test_request_context(
            "/",
            base_url=ORIGIN,
            headers={"X-Forwarded-Prefix": PREFIX},
            environ_overrides={"SCRIPT_NAME": "/other"},
        ),
        pytest.raises(ValueError, match="prefix"),
    ):
        endpoint_url()


@pytest.mark.parametrize(
    "mount",
    [
        "relative",
        "//evil",
        "/a/../b",
        "/a/./b",
        "/a//b",
        "/a%2fb",
        "/a?b",
        "/a#b",
        "/a\\b",
        "/a\x00",
    ],
)
def test_invalid_wsgi_script_root_fails_closed(app: Flask, mount: str) -> None:
    with (
        app.test_request_context(
            "/", base_url=ORIGIN, environ_overrides={"SCRIPT_NAME": mount}
        ),
        pytest.raises(ValueError, match="prefix"),
    ):
        endpoint_url()


def test_untrusted_prefix_does_not_override_wsgi_mount(app: Flask) -> None:
    with app.test_request_context(
        "/",
        base_url=ORIGIN,
        headers={"X-Forwarded-Prefix": "/../evil"},
        environ_overrides={"SCRIPT_NAME": "/mounted"},
    ):
        assert endpoint_url() == ORIGIN + "/mounted/api/a2a"


@pytest.mark.parametrize("trust", [False, True])
@pytest.mark.parametrize(
    ("mount", "encoded"),
    [("/my app", "/my%20app"), ("/my%20app", "/my%2520app")],
)
def test_wsgi_mount_is_decoded_before_url_encoding(
    app: Flask,
    monkeypatch: pytest.MonkeyPatch,
    mount: str,
    encoded: str,
    trust: bool,
) -> None:
    if trust:
        monkeypatch.setenv("GPTME_TRUST_PROXY_HEADERS", "true")
    with app.test_request_context(
        "/", base_url=ORIGIN, environ_overrides={"SCRIPT_NAME": mount}
    ):
        assert endpoint_url() == ORIGIN + encoded + "/api/a2a"


PUBLIC_URL = "https://public.example/api/v1/instances/agent_123-ABC"


def test_public_url_overrides_request_origin_and_prefix(
    app: Flask, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("GPTME_A2A_PUBLIC_URL", PUBLIC_URL)
    monkeypatch.setenv("GPTME_TRUST_PROXY_HEADERS", "true")
    with app.test_request_context(
        "/.well-known/agent-card.json",
        base_url="http://internal.example:5700",
        headers={
            "X-Forwarded-Prefix": PREFIX,
            "X-Forwarded-Host": "attacker.example",
            "X-Forwarded-Proto": "http",
            "Forwarded": "host=attacker.example;proto=http",
        },
    ):
        assert endpoint_url() == PUBLIC_URL + "/api/a2a"


def test_public_url_ignores_request_mounts(
    app: Flask, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("GPTME_A2A_PUBLIC_URL", PUBLIC_URL)
    monkeypatch.setenv("GPTME_TRUST_PROXY_HEADERS", "true")
    with app.test_request_context(
        "/",
        base_url=ORIGIN,
        headers={"X-Forwarded-Prefix": PREFIX},
        environ_overrides={"SCRIPT_NAME": "/other"},
    ):
        assert endpoint_url() == PUBLIC_URL + "/api/a2a"


@pytest.mark.parametrize(
    ("public_url", "expected"),
    [
        ("https://public.example", "https://public.example/api/a2a"),
        ("https://public.example/", "https://public.example/api/a2a"),
        ("https://public.example/prefix/", "https://public.example/prefix/api/a2a"),
        ("http://localhost:5700", "http://localhost:5700/api/a2a"),
        ("http://127.0.0.1:5700/", "http://127.0.0.1:5700/api/a2a"),
        ("http://[::1]:5700", "http://[::1]:5700/api/a2a"),
    ],
)
def test_public_url_is_normalized(
    app: Flask,
    monkeypatch: pytest.MonkeyPatch,
    public_url: str,
    expected: str,
) -> None:
    monkeypatch.setenv("GPTME_A2A_PUBLIC_URL", public_url)
    with app.test_request_context("/", base_url=ORIGIN):
        assert endpoint_url() == expected


@pytest.mark.parametrize(
    "public_url",
    [
        "https://public.example/a b",
        " https://public.example",
        "public.example/api",
        "//public.example/api",
        "ftp://public.example/api",
        "http://public.example/api",
        "http://0.0.0.0:5700",
        "https://",
        "https:///api",
        "https://user:pass@public.example/api",
        "https://public.example/api?query=1",
        "https://public.example/api?",
        "https://public.example/api#fragment",
        "https://public.example/api#",
        "https://public.example/a/../b",
        "https://public.example/a/./b",
        "https://public.example/a/%2e%2e/b",
        "https://public.example/a/%2E./b",
        "https://public.example/a\\..\\b",
        "https://public.example/api\n",
    ],
)
def test_invalid_public_url_fails_closed(
    app: Flask, monkeypatch: pytest.MonkeyPatch, public_url: str
) -> None:
    monkeypatch.setenv("GPTME_A2A_PUBLIC_URL", public_url)
    with (
        app.test_request_context("/", base_url=ORIGIN),
        pytest.raises(ValueError, match="GPTME_A2A_PUBLIC_URL"),
    ):
        endpoint_url()


@pytest.mark.parametrize(
    "char",
    ["\u00a0", "\u2028", "\u3000", *map(chr, range(0x80, 0xA0))],
)
def test_public_url_rejects_unicode_whitespace_and_c1_controls(
    app: Flask, monkeypatch: pytest.MonkeyPatch, char: str
) -> None:
    from gptme.server.a2a_proxy import validate_configured_public_url

    monkeypatch.setenv("GPTME_A2A_PUBLIC_URL", f"https://public.example/a{char}b")
    with pytest.raises(ValueError, match="whitespace or control characters"):
        validate_configured_public_url()
    with (
        app.test_request_context("/", base_url=ORIGIN),
        pytest.raises(ValueError, match="whitespace or control characters"),
    ):
        endpoint_url()


def test_empty_public_url_is_treated_as_unset(
    app: Flask, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("GPTME_A2A_PUBLIC_URL", "")
    with app.test_request_context("/", base_url=ORIGIN):
        assert endpoint_url() == ORIGIN + "/api/a2a"


def test_invalid_public_url_fails_at_startup(monkeypatch: pytest.MonkeyPatch) -> None:
    from gptme.server.app import create_app

    monkeypatch.setenv("GPTME_A2A_PUBLIC_URL", "http://public.example/api")
    with pytest.raises(ValueError, match="GPTME_A2A_PUBLIC_URL"):
        create_app()
