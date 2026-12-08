"""Header inheritance when overriding registry remote URL templates."""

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
