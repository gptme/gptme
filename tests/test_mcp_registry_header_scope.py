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
