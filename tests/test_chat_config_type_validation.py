"""Chat config type validation keeps bad values out of saved conversations.

A non-string ``chat.name`` accepted by the config PATCH endpoint used to be
saved and then break conversation search for every conversation, because the
listing path called ``.lower()`` on the value.
"""

import math
import uuid

import pytest

pytest.importorskip("flask", reason="flask not installed, install server extras")

from flask.testing import FlaskClient  # fmt: skip

from gptme.config import ChatConfig
from gptme.dirs import get_logs_dir


@pytest.fixture(autouse=True)
def _isolated_logs_home(tmp_path, monkeypatch):
    monkeypatch.setenv("GPTME_LOGS_HOME", str(tmp_path / "logs"))


@pytest.mark.parametrize(
    ("chat_patch", "error"),
    [
        ({"name": 123}, "chat.name must be a string"),
        ({"name": {"a": 1}}, "chat.name must be a string"),
        ({"stream": "no"}, "chat.stream must be a boolean"),
        ({"stream": None}, "chat.stream must be a boolean"),
        ({"interactive": "no"}, "chat.interactive must be a boolean"),
        ({"no_confirm": "x"}, "chat.no_confirm must be a boolean"),
        ({"allow_hosts": "github.com"}, "chat.allow_hosts must be a list of strings"),
        (
            {"allow_hosts": ["github.com", 1]},
            "chat.allow_hosts must be a list of strings",
        ),
        ({"temperature": True}, "chat.temperature must be a number"),
        ({"temperature": math.nan}, "chat.temperature must be a finite number"),
        ({"temperature": math.inf}, "chat.temperature must be a finite number"),
        ({"top_p": True}, "chat.top_p must be a number"),
        ({"top_p": math.nan}, "chat.top_p must be a finite number"),
        ({"max_tokens": -5}, "chat.max_tokens must be a positive integer"),
        ({"max_tokens": 0}, "chat.max_tokens must be a positive integer"),
    ],
)
def test_from_dict_rejects_invalid_chat_fields(chat_patch, error):
    with pytest.raises(ValueError, match=error):
        ChatConfig.from_dict({"chat": dict(chat_patch)})


def test_from_dict_keeps_valid_chat_fields():
    config = ChatConfig.from_dict(
        {
            "chat": {
                "name": "A name",
                "stream": False,
                "interactive": False,
                "no_confirm": None,
                "allow_hosts": ["github.com"],
                "temperature": 0,
                "top_p": 0.0,
                "max_tokens": 1,
            }
        }
    )

    assert config.name == "A name"
    assert config.stream is False
    assert config.interactive is False
    assert config.no_confirm is None
    assert config.allow_hosts == ["github.com"]
    assert config.temperature == 0
    assert config.top_p == 0.0
    assert config.max_tokens == 1


def _create_conversation(client: FlaskClient, conversation_id: str) -> None:
    response = client.put(f"/api/v2/conversations/{conversation_id}", json={})
    assert response.status_code == 200, response.get_json()


@pytest.mark.parametrize("name", [123, {"a": 1}])
def test_patch_rejects_non_string_name_and_search_survives(
    client: FlaskClient, name: object
):
    victim = f"hunt-victim-{uuid.uuid4().hex[:8]}"
    bad = f"hunt-{uuid.uuid4().hex[:10]}"
    _create_conversation(client, victim)
    _create_conversation(client, bad)

    response = client.patch(
        f"/api/v2/conversations/{bad}/config", json={"chat": {"name": name}}
    )

    assert response.status_code == 400, response.get_json()
    assert "chat.name must be a string" in response.get_json()["error"]

    # One rejected config must not break search for everyone.
    search = client.get("/api/v2/conversations", query_string={"search": "hunt-"})
    assert search.status_code == 200, search.get_json()
    ids = {item["id"] for item in search.get_json()}
    assert {victim, bad} <= ids


def test_legacy_non_string_name_does_not_break_search(client: FlaskClient):
    """A config saved before the fix must not 500 the shared search endpoint."""
    victim = f"hunt-victim-{uuid.uuid4().hex[:8]}"
    bad = f"hunt-legacy-{uuid.uuid4().hex[:10]}"
    _create_conversation(client, victim)
    _create_conversation(client, bad)
    (get_logs_dir() / bad / "config.toml").write_text(
        "[chat]\nname = 123\n", encoding="utf-8"
    )

    search = client.get("/api/v2/conversations", query_string={"search": "hunt-"})

    assert search.status_code == 200, search.get_json()
    ids = {item["id"] for item in search.get_json()}
    assert {victim, bad} <= ids
