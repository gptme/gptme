"""Tests for MCPRegistry.get_server_details identity validation."""

from unittest.mock import MagicMock, patch

import pytest

from gptme.mcp.registry import MCPRegistry

_DETAIL_ID = "12345678-1234-1234-1234-123456789abc"


def _get_server_details_with(detail: object, search_names: list[str]):
    """Call the real get_server_details with a mocked search and direct lookup."""
    search = MagicMock()
    search.json.return_value = {
        "servers": [{"server": {"name": n}} for n in search_names]
    }
    direct = MagicMock()
    direct.json.return_value = detail
    with patch("gptme.mcp.registry.requests.get", side_effect=[search, direct]):
        return MCPRegistry().get_server_details(_DETAIL_ID)


_BAD_NAMES = [
    pytest.param({}, id="missing"),
    pytest.param({"name": None}, id="null"),
    pytest.param({"name": ""}, id="empty"),
    pytest.param({"name": "  "}, id="blank"),
    pytest.param({"name": 123}, id="numeric"),
    pytest.param({"name": ["a"]}, id="list"),
    pytest.param({"name": {"a": 1}}, id="object"),
]
_BAD_IDS = [
    pytest.param({}, id="missing"),
    pytest.param({"id": None}, id="null"),
    pytest.param({"id": ""}, id="empty"),
    pytest.param({"id": 123}, id="numeric"),
    pytest.param({"id": ["a"]}, id="list"),
    pytest.param({"id": {"a": 1}}, id="object"),
]


@pytest.mark.parametrize("bad_id", _BAD_IDS)
@pytest.mark.parametrize("bad_name", _BAD_NAMES)
def test_detail_without_usable_identity_uses_search_fallback(bad_name, bad_id) -> None:
    info = _get_server_details_with(
        {**bad_name, **bad_id, "description": "from detail"},
        [f"io.example/{_DETAIL_ID}-extra"],
    )
    assert info is not None
    assert info.name == f"io.example/{_DETAIL_ID}-extra"
    assert info.partial_match is True


@pytest.mark.parametrize("bad_id", _BAD_IDS)
@pytest.mark.parametrize("bad_name", _BAD_NAMES)
def test_detail_without_usable_identity_and_no_search_is_none(bad_name, bad_id) -> None:
    assert _get_server_details_with({**bad_name, **bad_id}, []) is None


@pytest.mark.parametrize("detail", [None, [], "text", 7])
def test_detail_that_is_not_an_object_uses_search_fallback(detail) -> None:
    assert _get_server_details_with(detail, []) is None
    info = _get_server_details_with(detail, [f"io.example/{_DETAIL_ID}-extra"])
    assert info is not None and info.partial_match is True


@pytest.mark.parametrize("bad_name", _BAD_NAMES)
def test_detail_valid_id_replaces_malformed_name(bad_name) -> None:
    info = _get_server_details_with({**bad_name, "id": "io.example/canonical"}, [])
    assert info is not None
    assert info.name == "io.example/canonical"
    assert info.partial_match is False


def test_detail_canonical_name_is_kept_for_requested_uuid() -> None:
    """The returned name need not equal the UUID that was asked for."""
    info = _get_server_details_with(
        {"name": "io.example/canonical", "id": _DETAIL_ID}, []
    )
    assert info is not None
    assert info.name == "io.example/canonical"
    assert info.partial_match is False


def test_detail_with_malformed_config_and_metadata_keeps_valid_identity() -> None:
    info = _get_server_details_with(
        {"name": "io.example/canonical", "config": None, "metadata": ["x"]}, []
    )
    assert info is not None
    assert info.name == "io.example/canonical"
    assert info.command == ""
