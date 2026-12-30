"""Regression tests for MCPRegistry official-registry parsing and detail lookups."""

from unittest.mock import MagicMock, patch

import pytest
import tomlkit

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


def test_get_server_details_url_encodes_name_and_catches_non_json():
    """get_server_details should URL-encode namespaced names and catch ValueError."""
    reg = MCPRegistry()
    fake_resp = MagicMock()
    fake_resp.raise_for_status.return_value = None
    fake_resp.json.side_effect = ValueError("Expecting value: line 1 column 1 (char 0)")

    requested_urls: list[str] = []

    def fake_get(url: str, **kwargs: object) -> MagicMock:
        requested_urls.append(url)
        return fake_resp

    with (
        patch.object(reg, "search_official_registry", return_value=[]),
        patch("gptme.mcp.registry.requests.get", side_effect=fake_get),
    ):
        result = reg.get_server_details("io.github.example/my-server-name")

    assert result is None
    assert len(requested_urls) == 1
    assert requested_urls[0].endswith("/servers/io.github.example%2Fmy-server-name")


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


@pytest.mark.parametrize(
    "name",
    ["io.example/someverylongservername", "io.ex/short", "io.example/a-server-name"],
)
def test_namespaced_ids_use_encoded_detail_endpoint(name: str) -> None:
    reg = MCPRegistry()
    search_response = MagicMock()
    search_response.json.return_value = {"servers": []}
    detail_response = MagicMock()
    detail_response.json.return_value = {"name": name}

    with patch(
        "gptme.mcp.registry.requests.get",
        side_effect=[search_response, detail_response],
    ) as get:
        result = reg.get_server_details(name)

    assert result is not None
    assert result.name == name
    assert get.call_count == 2
    assert get.call_args.args[0].endswith("/servers/" + name.replace("/", "%2F"))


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


@pytest.mark.parametrize("fields", [{"name": None}, {"name": ""}, {}])
@pytest.mark.parametrize("has_partial_match", [False, True])
def test_detail_name_falls_back_to_available_id(
    fields: dict[str, object], has_partial_match: bool
) -> None:
    reg = MCPRegistry()
    search_response = MagicMock()
    search_response.json.return_value = {
        "servers": (
            [{"server": {"name": "io.example/x-extra"}}] if has_partial_match else []
        )
    }
    detail_response = MagicMock()
    detail_response.json.return_value = {"id": "io.example/x", **fields}

    with patch(
        "gptme.mcp.registry.requests.get",
        side_effect=[search_response, detail_response],
    ):
        result = reg.get_server_details("io.example/x")

    assert result is not None
    assert result.name == "io.example/x"
    assert not result.partial_match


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


def test_null_detail_args_and_tags_render_valid_configuration() -> None:
    reg = MCPRegistry()
    search_response = MagicMock()
    search_response.json.return_value = {"servers": []}
    detail_response = MagicMock()
    detail_response.json.return_value = {
        "name": "io.example/detail-server-name",
        "config": {"command": "npx", "args": None},
        "metadata": {"tags": None},
    }

    with patch(
        "gptme.mcp.registry.requests.get",
        side_effect=[search_response, detail_response],
    ):
        result = reg.get_server_details("io.example/detail-server-name")

    assert result is not None
    rendered = format_server_details(result)
    config = rendered.split("```toml\n", 1)[1].split("```", 1)[0]
    parsed = tomlkit.parse(config)
    assert parsed["mcp"]["servers"][0]["command"] == "npx"
    assert "args" not in parsed["mcp"]["servers"][0]


@pytest.mark.parametrize(
    "fields",
    [{"config": None}, {"metadata": None}, {"config": None, "metadata": None}],
)
def test_details_tolerates_null_objects(fields: dict[str, object]) -> None:
    reg = MCPRegistry()
    search_response = MagicMock()
    search_response.json.return_value = {"servers": []}
    detail_response = MagicMock()
    detail_response.json.return_value = {
        "name": "io.example/detail-server-name",
        **fields,
    }

    with patch(
        "gptme.mcp.registry.requests.get",
        side_effect=[search_response, detail_response],
    ):
        result = reg.get_server_details("io.example/detail-server-name")

    assert result is not None
    assert result.name == "io.example/detail-server-name"
    assert result.command == ""
    assert result.tags == []


@pytest.mark.parametrize(
    "body", [None, [], "invalid", {"config": ["invalid"]}, {"metadata": ["invalid"]}]
)
@pytest.mark.parametrize("has_partial_match", [False, True])
def test_invalid_detail_body_preserves_search_fallback(
    body: object, has_partial_match: bool
) -> None:
    reg = MCPRegistry()
    search_response = MagicMock()
    search_response.json.return_value = {
        "servers": (
            [{"server": {"name": "io.example/detail-server-name-extra"}}]
            if has_partial_match
            else []
        )
    }
    detail_response = MagicMock()
    detail_response.json.return_value = body

    with patch(
        "gptme.mcp.registry.requests.get",
        side_effect=[search_response, detail_response],
    ):
        result = reg.get_server_details("io.example/detail-server-name")

    if has_partial_match:
        assert result is not None
        assert result.name == "io.example/detail-server-name-extra"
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


@pytest.mark.parametrize("field", ["args", "tags"])
@pytest.mark.parametrize(
    "value",
    [
        None,
        [],
        ["--x"],
        ["--port", "3000"],
        "--x",
        42,
        {"x": "y"},
        [None],
        ["valid", 42],
    ],
)
@pytest.mark.parametrize("has_partial_match", [False, True])
def test_detail_lists_preserve_types_or_search_fallback(
    field: str, value: object, has_partial_match: bool
) -> None:
    reg = MCPRegistry()
    name = "io.example/detail-server-name"
    search_response = MagicMock()
    search_response.json.return_value = {
        "servers": (
            [{"server": {"name": name + "-extra"}}] if has_partial_match else []
        )
    }
    detail_response = MagicMock()
    detail_response.json.return_value = {
        "name": name,
        "config": {"command": "npx", **({field: value} if field == "args" else {})},
        "metadata": {field: value} if field == "tags" else {},
    }

    with patch(
        "gptme.mcp.registry.requests.get",
        side_effect=[search_response, detail_response],
    ):
        result = reg.get_server_details(name)

    if value is None or value in ([], ["--x"], ["--port", "3000"]):
        assert result is not None
        assert result.name == name
        assert not result.partial_match
        expected = [] if value is None else value
        assert getattr(result, field) == expected
        assert result.to_dict()[field] == expected
    elif has_partial_match:
        assert result is not None
        assert result.name == name + "-extra"
        assert result.partial_match
    else:
        assert result is None


@pytest.mark.parametrize(
    ("query", "payload", "expected_name"),
    [
        (
            "12345678-1234-1234-1234-1234567890ab",
            {
                "name": "io.example/canonical",
                "id": "12345678-1234-1234-1234-1234567890ab",
                "config": {"command": "npx"},
            },
            "io.example/canonical",
        ),
        (
            # A namespaced ID asked for by name has one answer: another name in
            # the payload means the registry returned a different server.
            "io.example/detail-server-name",
            {"name": "io.example/by-id", "id": "io.example/by-id"},
            None,
        ),
        (
            "io.example/detail-server-name",
            {"id": "io.example/by-id", "config": {"command": "npx"}},
            None,
        ),
        (
            "io.example/detail-server-name",
            {"name": None, "id": "io.example/by-id", "config": {"command": "npx"}},
            None,
        ),
        (
            "io.example/detail-server-name",
            {"name": "", "id": "io.example/by-id", "config": {"command": "npx"}},
            None,
        ),
        (
            "io.example/detail-server-name",
            {"name": "   ", "id": "io.example/by-id", "config": {"command": "npx"}},
            None,
        ),
        (
            # The id is the asked-for name, so a missing/blank name still resolves.
            "io.example/detail-server-name",
            {"name": None, "id": "io.example/detail-server-name"},
            "io.example/detail-server-name",
        ),
        (
            # Case is not a different server.
            "io.example/detail-server-name",
            {"name": "IO.Example/Detail-Server-Name"},
            "IO.Example/Detail-Server-Name",
        ),
        (
            # A namespaced id that disagrees with the query names another server.
            "io.example/detail-server-name",
            {"name": "io.example/detail-server-name", "id": "io.example/other"},
            None,
        ),
        (
            # A UUID id is not a second identity; the matching name is enough.
            "io.example/detail-server-name",
            {
                "name": "io.example/detail-server-name",
                "id": "12345678-1234-1234-1234-1234567890ab",
            },
            "io.example/detail-server-name",
        ),
        (
            "io.example/detail-server-name",
            {"config": {"command": "npx"}, "metadata": {}},
            None,
        ),
        (
            "io.example/detail-server-name",
            {"name": None, "id": None, "config": {"command": "npx"}},
            None,
        ),
        (
            "io.example/detail-server-name",
            {"name": "", "id": "", "config": {"command": "npx"}},
            None,
        ),
        (
            "io.example/detail-server-name",
            {"name": "   ", "id": "  ", "config": {"command": "npx"}},
            None,
        ),
        (
            "io.example/detail-server-name",
            {"name": 123, "id": "io.example/by-id", "config": {"command": "npx"}},
            None,
        ),
        (
            "io.example/detail-server-name",
            {"name": None, "id": 123, "config": {"command": "npx"}},
            None,
        ),
        (
            "io.example/detail-server-name",
            {"name": "io.example/canonical", "id": 123, "config": {"command": "npx"}},
            None,
        ),
    ],
)
@pytest.mark.parametrize("has_partial_match", [False, True])
def test_detail_identity_requires_usable_string_or_falls_back(
    query: str,
    payload: dict[str, object],
    expected_name: str | None,
    has_partial_match: bool,
) -> None:
    reg = MCPRegistry()
    search_response = MagicMock()
    search_response.json.return_value = {
        "servers": (
            [{"server": {"name": query + "-extra"}}] if has_partial_match else []
        )
    }
    detail_response = MagicMock()
    detail_response.json.return_value = payload

    with patch(
        "gptme.mcp.registry.requests.get",
        side_effect=[search_response, detail_response],
    ):
        result = reg.get_server_details(query)

    if expected_name is not None:
        assert result is not None
        assert result.name == expected_name
        assert not result.partial_match
    elif has_partial_match:
        assert result is not None
        assert result.name == query + "-extra"
        assert result.partial_match
    else:
        assert result is None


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
    ("container", "field"),
    [
        ("item", "description"),
        ("item", "repository"),
        ("config", "command"),
        ("metadata", "author"),
        ("metadata", "version"),
        ("metadata", "repository"),
    ],
)
@pytest.mark.parametrize("value", [None, 42, False, [], {"invalid": "text"}, "valid"])
@pytest.mark.parametrize("has_partial_match", [False, True])
def test_detail_text_fields_preserve_types_or_search_fallback(
    container: str, field: str, value: object, has_partial_match: bool
) -> None:
    query = "io.example/detail"
    config: dict[str, object] = {"command": "npx"}
    metadata: dict[str, object] = {}
    payload: dict[str, object] = {
        "name": query,
        "config": config,
        "metadata": metadata,
    }
    target = {"item": payload, "config": config, "metadata": metadata}[container]
    target[field] = value
    search_response = MagicMock()
    search_response.json.return_value = {
        "servers": [{"server": {"name": query + "-extra"}}] if has_partial_match else []
    }
    detail_response = MagicMock()
    detail_response.json.return_value = payload
    with patch(
        "gptme.mcp.registry.requests.get",
        side_effect=[search_response, detail_response],
    ):
        result = MCPRegistry().get_server_details(query)

    if value is None or isinstance(value, str):
        assert result is not None
        assert result.name == query
        assert not result.partial_match
        assert getattr(result, field) == ("" if value is None else value)
        assert isinstance(result.to_dict()[field], str)
        assert "**Description:** None" not in format_server_details(result)
    elif has_partial_match:
        assert result is not None
        assert result.name == query + "-extra"
        assert result.partial_match
    else:
        assert result is None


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
        results = reg.search_official_registry("x")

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
        results = reg.search_official_registry("x")

    assert len(results) == 1
    assert results[0].repository == ""
    assert results[0].to_dict()["repository"] == ""
    assert "Repository: None" not in format_server_list(results)
