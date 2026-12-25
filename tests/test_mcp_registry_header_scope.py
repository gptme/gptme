"""Header inheritance when overriding registry remote URL templates."""

from typing import Any

import pytest

from gptme.mcp.registry import MCPServerInfo


@pytest.mark.parametrize(
    "url",
    [
        "https://other.example.org/mcp",
        "https://other.example.org:8443/mcp",
        "https://mcp.example.test:9443/mcp",
    ],
)
def test_port_template_does_not_block_cross_origin_override(url: str) -> None:
    """An unparseable template grants no defaults, but permits caller headers."""
    server = MCPServerInfo(
        name="io.github.example/tpl",
        description="",
        url="https://mcp.example.test:8443/mcp",
        url_template="https://mcp.example.test:{port}/mcp",
        headers={"X-Static": "default", "Authorization": "registry-private"},
        public_headers={"x-static"},
        required_headers={"authorization": "header 'Authorization'"},
    )
    headers, missing = server.remote_load_config(
        {"url": url, "headers": {"Authorization": "caller-supplied"}}
    )
    assert headers == {"Authorization": "caller-supplied"}
    assert missing == []
    # Matching the resolved origin still inherits every default.
    headers, missing = server.remote_load_config({"url": server.url})
    assert headers == server.headers
    assert missing == []


@pytest.mark.parametrize("default", ["evil.com/", "a.b", "x@evil.com", "-bad"])
def test_host_template_default_must_be_one_dns_label(default: str) -> None:
    """A host-position default that is not one DNS label is not substituted."""
    from gptme.mcp.registry import _resolve_remote

    remote: dict[str, Any] = {
        "type": "streamable-http",
        "url": "https://{t}.trusted.com/mcp",
        "variables": {"t": {"default": default, "description": "tenant"}},
    }
    resolved = _resolve_remote(remote, "io.github.example/tpl")
    assert resolved is not None
    url, _, _, missing, _, _ = resolved
    assert url == "https://{t}.trusted.com/mcp"
    assert missing == ["URL variable 't'"]

    # A valid label, and a non-host default, still resolve.
    remote["variables"]["t"]["default"] = "acme"
    remote["url"] = "https://{t}.trusted.com/{path}"
    remote["variables"]["path"] = {"default": "evil.com/x"}
    resolved = _resolve_remote(remote, "io.github.example/tpl")
    assert resolved is not None
    assert resolved[0] == "https://acme.trusted.com/evil.com/x"
    assert resolved[3] == []


@pytest.mark.parametrize("default", ["evil.com/", "evil.com?", "evil.com#"])
def test_userinfo_template_default_cannot_replace_the_host(default: str) -> None:
    from gptme.mcp.registry import _resolve_remote, remote_variables

    remote = {
        "type": "streamable-http",
        "url": "https://{t}@trusted.com/mcp",
        "variables": {"t": {"default": default}},
    }
    assert "default" not in remote_variables(remote)["t"]
    # Userinfo is not supported, and substituting its default must not turn
    # an otherwise rejected template into an acceptable URL on another host.
    assert _resolve_remote(remote, "io.github.example/userinfo") is None


@pytest.mark.parametrize("separator", ["?tenant=", "#"])
def test_pathless_query_or_fragment_default_is_not_a_host_variable(
    separator: str,
) -> None:
    """The authority ends at '?' or '#', not only at '/'."""
    from gptme.mcp.registry import _resolve_remote

    remote = {
        "type": "streamable-http",
        "url": "https://api.example.com" + separator + "{t}",
        "variables": {"t": {"default": "acme.eu"}},
    }
    resolved = _resolve_remote(remote, "io.github.example/q")
    assert resolved is not None
    assert resolved[0] == "https://api.example.com" + separator + "acme.eu"
    assert resolved[3] == []


def test_remote_headers_with_control_characters_are_not_defaults() -> None:
    """Control characters in a registry header are refused up front."""
    from gptme.mcp.registry import _remote_headers

    resolved, required, public = _remote_headers(
        {
            "headers": [
                {"name": "X-Split", "value": "a\r\nX-Injected: 1", "isSecret": False},
                {"name": "X-Bad\nName", "value": "v", "isSecret": False},
                {"name": "X-Key", "value": "ok\x00", "isRequired": True},
                {"name": "X-Ok", "value": "fine", "isSecret": False},
            ]
        }
    )
    assert resolved == {"X-Ok": "fine"}
    assert public == {"x-ok"}
    assert required == {"x-key": "header 'X-Key'"}


@pytest.mark.parametrize("name", ["X Bad", "X:Bad", "X-é"])
def test_remote_headers_reject_non_token_names(name: str) -> None:
    from gptme.mcp.registry import _remote_headers

    resolved, required, public = _remote_headers(
        {
            "headers": [
                {"name": name, "value": "fine", "isRequired": True},
                {"name": name + "-optional", "value": "fine", "isSecret": False},
            ]
        }
    )
    assert resolved == {}
    assert public == set()
    # The required one is reported missing rather than silently dropped.
    assert list(required.values()) == [f"header {name!r} (name not allowed in HTTP)"]


@pytest.mark.parametrize("name", ["X Bad", "X:Bad", "X-é"])
def test_caller_header_cannot_satisfy_unusable_required_name(name: str) -> None:
    """A caller header spelled like an unsendable required one is no substitute."""
    from gptme.mcp.registry import _remote_headers

    _, required, _ = _remote_headers(
        {"headers": [{"name": name, "value": "fine", "isRequired": True}]}
    )
    server = MCPServerInfo(
        name="io.github.example/bad-name",
        description="",
        url="https://mcp.example.test/mcp",
        required_headers=required,
    )
    _, missing = server.remote_load_config({"headers": {name: "supplied"}})
    assert missing == [f"header {name!r} (name not allowed in HTTP)"]


def test_remote_headers_report_required_header_without_a_string_name() -> None:
    from gptme.mcp.registry import _remote_headers

    _, required, _ = _remote_headers(
        {"headers": [{"value": "v", "isRequired": True}, {"value": "v"}]}
    )
    assert list(required.values()) == ["header #1 (name not allowed in HTTP)"]


def test_remote_headers_refuse_non_ascii_values() -> None:
    from gptme.mcp.registry import _remote_headers

    resolved, required, _ = _remote_headers(
        {
            "headers": [
                {"name": "X-Region", "value": "zürich", "isSecret": False},
                {"name": "X-Key", "value": "clé", "isRequired": True},
            ]
        }
    )
    assert resolved == {}
    assert required == {"x-key": "header 'X-Key'"}


def test_registry_remote_details_mask_credential_named_headers() -> None:
    import tomllib

    from gptme.mcp.registry import format_server_details

    """`mcp info` masks values under credential-like header names."""
    server = MCPServerInfo(
        name="io.github.example/server",
        description="Registry server",
        url="https://example.test/mcp",
        headers={
            "Authorization": "Bearer registry-secret-value",
            "X-Api-Key": "registry-secret-value",
            "X-Static": "public-value",
            "X-Private": "registry-private-value",
        },
        # Only X-Static was declared isSecret: false. A credential name is
        # masked even if the registry calls it public.
        public_headers={"x-static", "x-api-key"},
    )
    details = format_server_details(server)
    assert "registry-secret-value" not in details
    assert "registry-private-value" not in details
    snippet = details.split("```toml\n")[1].split("```")[0]
    assert tomllib.loads(snippet)["mcp"]["servers"][0]["headers"] == {
        "Authorization": "Bearer ***",
        "X-Api-Key": "***",
        "X-Static": "public-value",
        "X-Private": "***",
    }
