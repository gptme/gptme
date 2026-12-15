"""PUT /api/v2/user/config/mcp must not delete fields the editor did not change.

The webui saves the body it just got from GET. Fields the writer does not
emit (the oauth_* server fields) or [mcp] keys this version does not model
used to be deleted from config.toml on every save.
"""

import pytest
import tomlkit

pytest.importorskip("flask")

_CONFIG = """\
[mcp]
enabled = true
auto_start = false
future_mcp_key = "z"

[[mcp.servers]]
name = "gh"
url = "https://mcp.example/x"
oauth_client_id = "cid"
oauth_client_secret_env = "GH_SECRET"
oauth_redirect_port = 8765
"""


def test_put_round_trip_keeps_oauth_fields_and_unknown_mcp_keys(
    client, isolate_user_config, monkeypatch
):
    monkeypatch.setattr("gptme.config.core.reload_config", lambda: None)
    isolate_user_config.write_text(_CONFIG)

    body = client.get("/api/v2/user/config/mcp").get_json()
    body["servers"].append({"name": "new", "url": "https://n.example/mcp"})
    response = client.put("/api/v2/user/config/mcp", json=body)

    assert response.status_code == 200, response.get_json()
    saved = tomlkit.loads(isolate_user_config.read_text()).unwrap()["mcp"]
    assert saved["future_mcp_key"] == "z"
    gh, new = saved["servers"]
    assert gh == {
        "name": "gh",
        "enabled": True,
        "url": "https://mcp.example/x",
        "oauth_client_id": "cid",
        "oauth_client_secret_env": "GH_SECRET",
        "oauth_redirect_port": 8765,
    }
    assert new == {"name": "new", "enabled": True, "url": "https://n.example/mcp"}


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("oauth_client_id", {"a": 1}),
        ("oauth_client_id", False),
        ("oauth_client_secret_env", ["SECRET"]),
        ("oauth_client_secret_env", 0),
        ("oauth_redirect_port", "abc"),
        ("oauth_redirect_port", 8765.5),
        ("oauth_redirect_port", True),
        ("oauth_redirect_port", False),
    ],
)
def test_put_rejects_invalid_oauth_types_without_changing_config(
    client, isolate_user_config, monkeypatch, field, value
):
    monkeypatch.setattr("gptme.config.core.reload_config", lambda: None)
    isolate_user_config.write_text(_CONFIG)
    original = isolate_user_config.read_bytes()
    body = client.get("/api/v2/user/config/mcp").get_json()
    body["servers"][0][field] = value

    response = client.put("/api/v2/user/config/mcp", json=body)

    assert response.status_code == 400, response.get_json()
    assert field in response.get_json()["error"]
    assert isolate_user_config.read_bytes() == original
