"""Config PATCH must apply explicit resets the webui settings form sends.

The webui sends ``temperature: null`` / ``max_tokens: null`` / ``top_p: null``
for an empty field ("Empty = model default"), ``env: {}`` after removing the
last variable, and ``stream: true`` to re-enable streaming
(gptme/gptme#6173). It sends ``name: null`` for an emptied name
(gptme/gptme#7940).
"""

from uuid import uuid4

import pytest

pytest.importorskip("flask", reason="install server extras (-E server)")

from flask.testing import FlaskClient  # fmt: skip

pytestmark = [pytest.mark.timeout(30)]


def _create(client: FlaskClient) -> str:
    cid = f"patch-reset-{uuid4().hex}"
    r = client.put(
        f"/api/v2/conversations/{cid}",
        json={"prompt": "sys", "config": {"chat": {"tools": [], "workspace": "@log"}}},
    )
    assert r.status_code == 200, r.get_json()
    return cid


def _patch(client: FlaskClient, cid: str, body: dict) -> dict:
    r = client.patch(f"/api/v2/conversations/{cid}/config", json=body)
    assert r.status_code == 200, r.get_json()
    return r.get_json()["config"]


def _get(client: FlaskClient, cid: str) -> dict:
    return client.get(f"/api/v2/conversations/{cid}/config").get_json()


@pytest.mark.parametrize(
    ("field", "set_value", "reset_value"),
    [
        ("temperature", 0.7, None),
        ("top_p", 0.5, None),
        ("max_tokens", 1234, None),
        ("stream", False, True),
        ("interactive", False, True),
        ("tool_format", "xml", None),
        ("name", "Wrong name", None),
    ],
)
def test_patch_can_reset_chat_field(
    client: FlaskClient, field: str, set_value, reset_value
) -> None:
    cid = _create(client)
    config = _patch(client, cid, {"chat": {field: set_value}})
    assert config["chat"].get(field) == set_value

    config = _patch(client, cid, {"chat": {field: reset_value}})
    assert config["chat"].get(field) == reset_value
    assert _get(client, cid)["chat"].get(field) == reset_value


def test_patch_omitting_field_keeps_it(client: FlaskClient) -> None:
    cid = _create(client)
    _patch(client, cid, {"chat": {"temperature": 0.7, "stream": False}})
    _patch(client, cid, {"chat": {"top_p": 0.5}})
    chat = _get(client, cid)["chat"]
    assert chat["temperature"] == 0.7
    assert chat["stream"] is False
    assert chat["top_p"] == 0.5


def test_patch_can_remove_last_env_var(client: FlaskClient) -> None:
    cid = _create(client)
    assert _patch(client, cid, {"env": {"FOO": "1"}})["env"] == {"FOO": "1"}

    _patch(client, cid, {"env": {}})
    assert _get(client, cid)["env"] == {}


def test_patch_without_env_keeps_env(client: FlaskClient) -> None:
    cid = _create(client)
    _patch(client, cid, {"env": {"FOO": "1"}})
    _patch(client, cid, {"chat": {"temperature": 0.3}})
    assert _get(client, cid)["env"] == {"FOO": "1"}


@pytest.mark.parametrize(
    "raw",
    [
        '{"chat": {"temperature": true}}',
        '{"chat": {"temperature": NaN}}',
        '{"chat": {"top_p": Infinity}}',
        '{"chat": {"top_p": false}}',
        '{"chat": {"temperature": 1' + "0" * 400 + "}}",
    ],
)
def test_patch_rejects_bool_and_non_finite_sampling(
    client: FlaskClient, raw: str
) -> None:
    # bool passes isinstance(int) and NaN/inf pass isinstance(float); both used
    # to save with 200 and fail only in the provider call (gptme/gptme#6192).
    cid = _create(client)
    _patch(client, cid, {"chat": {"temperature": 0.7, "top_p": 0.5}})
    r = client.patch(
        f"/api/v2/conversations/{cid}/config",
        data=raw,
        content_type="application/json",
    )
    assert r.status_code == 400, r.get_json()
    chat = _get(client, cid)["chat"]
    assert chat["temperature"] == 0.7
    assert chat["top_p"] == 0.5


@pytest.mark.parametrize("field", ["stream", "interactive"])
def test_patch_null_bool_is_the_default_in_the_response(
    client: FlaskClient, field: str
) -> None:
    cid = _create(client)
    _patch(client, cid, {"chat": {field: False}})

    assert _patch(client, cid, {"chat": {field: None}})["chat"][field] is True
    assert _get(client, cid)["chat"][field] is True


def test_patch_null_interactive_keeps_the_interactive_prompt(
    client: FlaskClient,
) -> None:
    # The chat was saved as interactive, but its prompt told the model that no
    # user is available and not to ask before running commands.
    cid = f"patch-reset-{uuid4().hex}"
    r = client.put(f"/api/v2/conversations/{cid}", json={"prompt": "full"})
    assert r.status_code == 200, r.get_json()

    def prompt() -> str:
        log = client.get(f"/api/v2/conversations/{cid}").get_json()["log"]
        return "\n".join(m["content"] for m in log if m["role"] == "system")

    _patch(client, cid, {"chat": {"interactive": False}})
    assert "You are in non-interactive mode" in prompt()

    _patch(client, cid, {"chat": {"interactive": None}})
    assert "You are in non-interactive mode" not in prompt()
