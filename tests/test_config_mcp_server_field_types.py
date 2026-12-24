"""``[[mcp.servers]]`` fields must have their declared types.

The HTTP API builds server configs from JSON, where any field can be ``null``
or the wrong type. Accepted, a null crashed the later TOML save with a 500,
and a non-string ``url`` or ``transport`` was saved and then crashed
``is_http``/``is_sse`` on every later load.
"""

import pytest
import tomlkit

from gptme.config import ChatConfig
from gptme.config.models import MCPConfig, MCPServerConfig
from gptme.dirs import get_logs_dir

BAD_FIELDS = [
    ("name", None),
    ("name", 1),
    ("enabled", None),
    ("enabled", "false"),
    ("command", None),
    ("url", 123),
    ("transport", None),
    ("transport", 123),
    ("args", None),
    ("args", "--flag"),
    ("args", [1]),
    ("env", None),
    ("env", ["A=1"]),
    ("env", {"PORT": None}),
    ("env", {"PORT": [8080]}),
    ("headers", None),
    ("headers", {"X": None}),
    ("oauth_client_id", None),
    ("oauth_client_secret_env", None),
    ("oauth_redirect_port", None),
    ("oauth_redirect_port", True),
    ("oauth_redirect_port", "8765"),
]


@pytest.mark.parametrize(("field", "value"), BAD_FIELDS)
def test_from_dict_rejects_wrong_typed_server_field(field: str, value):
    server = {"name": "srv", "command": "srv-mcp", field: value}
    with pytest.raises(ValueError, match=field):
        MCPConfig.from_dict({"servers": [server]})


def test_valid_server_still_round_trips_to_toml():
    config = MCPConfig.from_dict(
        {
            "servers": [
                {
                    "name": "srv",
                    "enabled": False,
                    "command": "srv-mcp",
                    "args": ["--x"],
                    "env": {"A": "1"},
                    "url": "https://mcp.example/sse",
                    "headers": {"X": "y"},
                    "transport": "sse",
                    "oauth_client_id": "cid",
                    "oauth_client_secret_env": "SECRET",
                    "oauth_redirect_port": 8765,
                }
            ]
        }
    )
    assert config.servers[0].is_sse
    tomlkit.dumps({"mcp": config.to_dict()})


def test_scalar_env_and_header_values_become_strings():
    # Rejecting them would fail the whole project config over one server.
    config = MCPConfig.from_dict(
        {
            "servers": [
                {
                    "name": "srv",
                    "env": {"PORT": 8080, "DEBUG": True, "A": "x"},
                    "headers": {"X-Version": 2},
                }
            ]
        }
    )
    assert config.servers[0].env == {"PORT": "8080", "DEBUG": "true", "A": "x"}
    assert config.servers[0].headers == {"X-Version": "2"}


def test_empty_name_is_still_allowed():
    # Imports build unnamed configs and filter them out by name afterwards.
    assert MCPServerConfig(name="").name == ""


@pytest.mark.parametrize(("field", "value"), [("transport", 123), ("args", None)])
def test_put_user_mcp_rejects_wrong_type_without_writing(
    client, isolate_user_config, monkeypatch, field, value
):
    monkeypatch.setattr("gptme.config.core.reload_config", lambda: None)
    isolate_user_config.write_text("[mcp]\nenabled = true\n")
    original = isolate_user_config.read_bytes()
    server = {"name": "srv", "url": "https://mcp.example/x", field: value}

    response = client.put(
        "/api/v2/user/config/mcp", json={"enabled": True, "servers": [server]}
    )

    assert response.status_code == 400, response.get_json()
    assert field in response.get_json()["error"]
    assert isolate_user_config.read_bytes() == original


@pytest.mark.parametrize("method", ["create", "patch"])
def test_conversation_config_rejects_null_server_field(client, method: str):
    mcp = {
        "enabled": True,
        "servers": [{"name": "srv", "command": "srv-mcp", "env": None}],
    }
    body: dict = {"prompt": "test"}
    if method == "create":
        body["config"] = {"mcp": mcp}
    url = f"/api/v2/conversations/test-mcp-null-{method}"
    response = client.put(url, json=body)
    if method == "patch":
        assert response.status_code == 200, response.get_json()
        response = client.patch(f"{url}/config", json={"mcp": mcp})

    assert response.status_code == 400, response.get_json()
    assert "env" in response.get_json()["error"]


def test_masked_secret_is_kept_next_to_a_typed_env_value(client):
    """Saved strings must still match the typed values the client sends back.

    ``TOKEN_TTL`` looks like a secret, so it is compared on a separate path.
    """
    url = "/api/v2/conversations/test-mcp-typed-env"

    def body(key: str) -> dict:
        env = {"DEBUG": True, "TOKEN_TTL": 3600, "API_KEY": key}
        server = {"name": "srv", "command": "srv-mcp", "env": env}
        return {"mcp": {"enabled": False, "servers": [server]}}

    created = client.put(url, json={"prompt": "test", "config": body("real")})
    assert created.status_code == 200, created.get_json()
    response = client.patch(f"{url}/config", json=body("***"))

    assert response.status_code == 200, response.get_json()
    config = ChatConfig.from_logdir(get_logs_dir() / "test-mcp-typed-env")
    assert config.mcp is not None
    assert config.mcp.servers[0].env == {
        "DEBUG": "true",
        "TOKEN_TTL": "3600",
        "API_KEY": "real",
    }
