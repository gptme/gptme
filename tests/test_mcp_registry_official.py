"""Regression tests for MCPRegistry official-registry parsing and lookups."""

from unittest.mock import MagicMock, patch

import pytest

from gptme.mcp.registry import MCPRegistry, format_server_details, format_server_list


@pytest.mark.parametrize(
    "package_arguments",
    [
        None,
        # Truthy non-lists: without the isinstance guard these reach `for arg in
        # pkg_args` and raise TypeError.
        42,
        {"name": "x"},
        "oops",
    ],
)
def test_search_official_registry_handles_malformed_package_arguments(
    package_arguments: object,
) -> None:
    """search_official_registry should tolerate null and non-list packageArguments."""
    reg = MCPRegistry()
    fake_resp = MagicMock()
    fake_resp.raise_for_status.return_value = None
    fake_resp.json.return_value = {
        "servers": [
            {
                "server": {
                    "name": "io.example/null-args",
                    "description": "Test server",
                    "version": "1.0.0",
                    "packages": [
                        {
                            "registryType": "npm",
                            "identifier": "@example/server",
                            "version": "1.0.0",
                            "transport": {"type": "stdio"},
                            "packageArguments": package_arguments,
                        }
                    ],
                },
                "_meta": {
                    "io.modelcontextprotocol.registry/official": {"isLatest": True}
                },
            }
        ]
    }

    with patch("gptme.mcp.registry.requests.get", return_value=fake_resp):
        servers = reg.search_official_registry("null-args")

    assert len(servers) == 1
    assert servers[0].name == "io.example/null-args"
    assert servers[0].command == "npx"
    assert servers[0].args == ["@example/server@1.0.0"]


def test_search_official_registry_handles_null_servers():
    """search_official_registry should tolerate JSON null servers list."""
    reg = MCPRegistry()
    fake_resp = MagicMock()
    fake_resp.raise_for_status.return_value = None
    fake_resp.json.return_value = {"servers": None}

    with patch("gptme.mcp.registry.requests.get", return_value=fake_resp):
        servers = reg.search_official_registry("anything")

    assert servers == []


@pytest.mark.parametrize(
    "name",
    ["io.example/detail-server-name", "12345678-1234-1234-1234-1234567890ab"],
)
@pytest.mark.parametrize("has_partial_match", [False, True])
def test_get_server_details_only_asks_routes_the_registry_has(
    name: str, has_partial_match: bool
) -> None:
    """`/v0/servers/{name}` is not a registry route: it is a 404 for every name."""
    response = MagicMock()
    response.json.return_value = {
        "servers": (
            [{"server": {"name": name + "-extra"}}] if has_partial_match else []
        )
    }

    with patch("gptme.mcp.registry.requests.get", return_value=response) as get:
        result = MCPRegistry().get_server_details(name)

    assert [call.args[0] for call in get.call_args_list] == [
        "https://registry.modelcontextprotocol.io/v0/servers"
    ]
    if has_partial_match:
        assert result is not None
        assert result.name == name + "-extra"
        assert result.partial_match
    else:
        assert result is None


def test_get_server_details_handles_non_json_response() -> None:
    """A proxy's HTML page with status 200 is "not found", not a crash."""
    response = MagicMock()
    response.json.side_effect = ValueError("Expecting value: line 1 column 1 (char 0)")

    with patch("gptme.mcp.registry.requests.get", return_value=response):
        assert MCPRegistry().get_server_details("io.example/server") is None


@pytest.mark.parametrize(
    "bad_entry", [None, [], "invalid", {"server": None}, {"server": []}]
)
def test_search_skips_invalid_entries_without_losing_valid_results(
    bad_entry: object,
) -> None:
    reg = MCPRegistry()
    response = MagicMock()
    response.json.return_value = {
        "servers": [
            {"server": {"name": "io.example/before"}},
            bad_entry,
            {"server": {"name": "io.example/after"}},
        ]
    }

    with patch("gptme.mcp.registry.requests.get", return_value=response):
        results = reg.search_all("io.example")

    assert [server.name for server in results] == [
        "io.example/before",
        "io.example/after",
    ]


@pytest.mark.parametrize("caller", ["get_exact_server", "get_server_details"])
def test_null_search_name_does_not_abort_lookup(caller: str) -> None:
    reg = MCPRegistry()
    response = MagicMock()
    response.json.return_value = {
        "servers": [
            {"server": {"name": None}},
            {"server": {"name": "io.example/valid"}},
        ]
    }

    with patch("gptme.mcp.registry.requests.get", return_value=response):
        result = getattr(reg, caller)("io.example/valid")

    assert result is not None
    assert result.name == "io.example/valid"


@pytest.mark.parametrize(
    "fields",
    [
        {"name": None},
        {"name": ""},
        {},
        {"name": 123},
        {"name": ["bad"]},
        {"name": {"bad": "name"}},
    ],
)
@pytest.mark.parametrize("caller", ["get_server_details", "search_all"])
@pytest.mark.parametrize("has_valid_result", [False, True])
def test_nameless_search_entries_are_not_partial_matches(
    fields: dict[str, object], caller: str, has_valid_result: bool
) -> None:
    reg = MCPRegistry()
    response = MagicMock()
    response.json.return_value = {
        "servers": [
            {"server": {"description": "x", **fields}},
            *([{"server": {"name": "io.example/target"}}] if has_valid_result else []),
        ]
    }

    with patch("gptme.mcp.registry.requests.get", return_value=response):
        result = getattr(reg, caller)("target")

    if caller == "search_all":
        assert [server.name for server in result] == (
            ["io.example/target"] if has_valid_result else []
        )
    elif has_valid_result:
        assert result is not None
        assert result.name == "io.example/target"
        assert result.partial_match
    else:
        assert result is None


@pytest.mark.parametrize(
    "package_arguments",
    [
        [None],
        ["foo"],
        "foo",
        42,
        {"name": "x"},
        [{"isRequired": True, "name": None}],
        [{"isRequired": True, "name": 123}],
        [{"isRequired": True, "name": "flag", "default": {"a": 1}}],
        [{"isRequired": True, "name": "flag", "default": ["a"]}],
        [None, {"isRequired": True, "name": "port", "default": 3000}, "foo"],
    ],
)
@pytest.mark.parametrize(
    "caller", ["search_all", "get_exact_server", "get_server_details"]
)
def test_malformed_package_arguments_preserve_search_results(
    package_arguments: object, caller: str
) -> None:
    reg = MCPRegistry()
    response = MagicMock()
    response.json.return_value = {
        "servers": [
            {"server": {"name": "io.example/before"}},
            {
                "server": {
                    "name": "io.example/package",
                    "packages": [
                        {
                            "registryType": "npm",
                            "identifier": "@example/server",
                            "version": "1.0.0",
                            "transport": {"type": "stdio"},
                            "packageArguments": package_arguments,
                        }
                    ],
                }
            },
            {"server": {"name": "io.example/after"}},
        ]
    }

    with patch("gptme.mcp.registry.requests.get", return_value=response):
        result = getattr(reg, caller)("io.example/after")

    if caller == "search_all":
        assert [server.name for server in result] == [
            "io.example/before",
            "io.example/package",
            "io.example/after",
        ]
        expected = ["@example/server@1.0.0"]
        if isinstance(package_arguments, list) and len(package_arguments) == 3:
            expected += ["--port", "3000"]
        assert result[1].args == expected
    else:
        assert result is not None
        assert result.name == "io.example/after"
        assert not result.partial_match


@pytest.mark.parametrize(
    "packages",
    [None, "npm", {"a": 1}, 42, [None], ["npm"], [None, {}, "npm"]],
)
@pytest.mark.parametrize(
    "caller", ["search_all", "get_exact_server", "get_server_details"]
)
def test_malformed_packages_preserve_valid_neighbors(
    packages: object, caller: str
) -> None:
    response = MagicMock()
    response.json.return_value = {
        "servers": [
            {"server": {"name": "io.example/before"}},
            {"server": {"name": "io.example/malformed", "packages": packages}},
            {"server": {"name": "io.example/after"}},
        ]
    }
    with patch("gptme.mcp.registry.requests.get", return_value=response):
        result = getattr(MCPRegistry(), caller)("io.example/after")

    if caller == "search_all":
        assert [server.name for server in result] == [
            "io.example/before",
            "io.example/malformed",
            "io.example/after",
        ]
        assert result[1].command == ""
        assert result[1].args == []
    else:
        assert result is not None
        assert result.name == "io.example/after"


def test_mixed_package_entries_preserve_valid_runnable_package() -> None:
    response = MagicMock()
    response.json.return_value = {
        "servers": [
            {
                "server": {
                    "name": "io.example/mixed",
                    "packages": [
                        None,
                        "npm",
                        {
                            "registryType": "npm",
                            "identifier": "@example/server",
                            "version": "1.0.0",
                            "transport": {"type": "stdio"},
                        },
                    ],
                }
            }
        ]
    }
    with patch("gptme.mcp.registry.requests.get", return_value=response):
        result = MCPRegistry().get_exact_server("io.example/mixed")
    assert result is not None
    assert result.command == "npx"
    assert result.args == ["@example/server@1.0.0"]


@pytest.mark.parametrize(
    ("field", "value", "expected"),
    [
        ("description", None, ""),
        ("version", None, ""),
        ("author", None, ""),
        ("tags", None, []),
        # A bare string is not a tag list: it must not render as "a, b, c".
        ("tags", "abc", []),
        ("tags", ["valid", None, 42], ["valid"]),
    ],
)
def test_search_null_text_fields_never_render_none(
    field: str, value: object, expected: object
) -> None:
    """The search path must not pass JSON null text/list fields through."""
    reg = MCPRegistry()
    fake_resp = MagicMock()
    fake_resp.raise_for_status.return_value = None
    fake_resp.json.return_value = {
        "servers": [{"server": {"name": "io.example/x", field: value}}]
    }

    with patch("gptme.mcp.registry.requests.get", return_value=fake_resp):
        results = reg.search_official_registry("demo")

    assert len(results) == 1
    result = results[0]
    assert getattr(result, field) == expected
    assert result.to_dict()[field] == expected
    rendered = format_server_details(result) + format_server_list([result])
    assert "None" not in rendered


def test_search_null_repository_url_is_empty() -> None:
    reg = MCPRegistry()
    fake_resp = MagicMock()
    fake_resp.raise_for_status.return_value = None
    fake_resp.json.return_value = {
        "servers": [{"server": {"name": "io.example/x", "repository": {"url": None}}}]
    }

    with patch("gptme.mcp.registry.requests.get", return_value=fake_resp):
        results = reg.search_official_registry("demo")

    assert len(results) == 1
    assert results[0].repository == ""
    assert results[0].to_dict()["repository"] == ""
    assert "Repository: None" not in format_server_list(results)
