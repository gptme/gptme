"""Regression tests for non-object official MCP registry search bodies."""

import logging
from unittest.mock import MagicMock, patch

import pytest

from gptme.mcp.registry import MCPRegistry, MCPServerInfo


def _mock_response(payload):
    resp = MagicMock()
    resp.raise_for_status.return_value = None
    resp.json.return_value = payload
    return resp


@pytest.mark.parametrize("payload", [None, [], "invalid", 123])
def test_search_all_rejects_non_object_official_body(payload, caplog):
    """Non-object search bodies return no official results without crashing."""
    reg = MCPRegistry()
    fallback = MCPServerInfo(
        name="mcp-so/demo",
        description="Fallback server from mcp.so",
        registry="mcp.so",
    )

    with (
        caplog.at_level(logging.WARNING, logger="gptme.mcp.registry"),
        patch("requests.get", return_value=_mock_response(payload)),
        patch.object(reg, "search_mcp_so", return_value=[fallback]),
    ):
        results = reg.search_all("demo")

    assert results == [fallback]
    assert any("expected JSON object" in r.message for r in caplog.records)


@pytest.mark.parametrize("payload", [None, [], "invalid"])
def test_get_exact_server_rejects_non_object_official_body(payload):
    """get_exact_server returns None instead of AttributeError on non-object bodies."""
    reg = MCPRegistry()
    with patch("requests.get", return_value=_mock_response(payload)):
        assert reg.get_exact_server("io.github.example/demo") is None


@pytest.mark.parametrize("payload", [None, [], "invalid"])
def test_get_server_details_rejects_non_object_official_body(payload):
    """get_server_details returns None instead of AttributeError on non-object bodies."""
    reg = MCPRegistry()
    with patch("requests.get", return_value=_mock_response(payload)):
        assert reg.get_server_details("demo") is None


def test_valid_object_search_body_still_works():
    """Valid object responses continue to work across search_all and lookups."""
    reg = MCPRegistry()
    payload = {
        "servers": [
            {
                "server": {
                    "name": "io.github.example/demo",
                    "description": "Demo server",
                    "version": "1.0.0",
                }
            }
        ]
    }
    with patch("requests.get", return_value=_mock_response(payload)):
        all_results = reg.search_all("demo")
        exact = reg.get_exact_server("io.github.example/demo")
        details = reg.get_server_details("io.github.example/demo")

    assert len(all_results) == 1
    assert all_results[0].name == "io.github.example/demo"
    assert exact is not None and exact.name == "io.github.example/demo"
    assert details is not None and details.name == "io.github.example/demo"


def _search(servers: object) -> list[MCPServerInfo]:
    with patch("requests.get", return_value=_mock_response({"servers": servers})):
        return MCPRegistry().search_official_registry("demo")


def test_one_unusable_field_does_not_hide_the_other_servers():
    good = {"server": {"name": "io.example/good"}}
    bad = {"server": {"name": "io.example/bad", "remotes": 1, "packages": 1}}
    assert [s.name for s in _search([bad, good])] == [
        "io.example/bad",
        "io.example/good",
    ]
    assert _search(5) == []


def test_a_server_with_an_unusable_package_beside_a_good_one_can_be_added():
    package = {"registryType": "npm", "identifier": "x", "version": "1.0.0"}
    [info] = _search([{"server": {"name": "io.example/x", "packages": [1, package]}}])
    assert info.command == "npx"
    info.require_pinned_package()
