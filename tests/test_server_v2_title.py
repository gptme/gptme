"""Renames and pins through the config API (#7858)."""

import uuid

import pytest

pytest.importorskip("flask", reason="flask not installed, install server extras")

from flask.testing import FlaskClient

from gptme.logmanager import rename_conversation
from gptme.logmanager.conversations import update_conversation_title


@pytest.fixture
def conv(client: FlaskClient) -> str:
    conv_id = f"title-{uuid.uuid4().hex[:8]}"
    response = client.put(
        f"/api/v2/conversations/{conv_id}",
        json={"messages": [{"role": "user", "content": "hi"}]},
    )
    assert response.status_code == 200
    return conv_id


def _config(client: FlaskClient, conv: str) -> dict:
    return client.get(f"/api/v2/conversations/{conv}/config").get_json()


def _patch(client: FlaskClient, conv: str, body: dict) -> dict:
    response = client.patch(f"/api/v2/conversations/{conv}/config", json=body)
    assert response.status_code == 200, response.get_json()
    return response.get_json()["config"]


def test_rename_is_manual_and_a_settings_echo_is_not_a_rename(client, conv):
    config = _config(client, conv)
    config["chat"]["name"] = "Mine"
    renamed = _patch(client, conv, config)
    assert renamed["title"]["origin"] == "manual"
    assert renamed["title"]["pinned"] is True  # the form's False is an echo

    renamed["chat"]["temperature"] = 0.5
    assert _patch(client, conv, renamed)["title"] == renamed["title"]


def test_stale_settings_form_keeps_a_newer_external_rename(client, conv):
    rename_conversation(conv, "Old")
    form = _config(client, conv)
    rename_conversation(conv, "From the sidebar")
    form["chat"]["temperature"] = 0.5
    saved = _patch(client, conv, form)
    assert saved["chat"]["name"] == "From the sidebar"
    assert saved["chat"]["temperature"] == 0.5


def test_pin_and_unpin_without_a_rename(client, conv):
    rename_conversation(conv, "Mine")
    off = _patch(client, conv, {"title": {"pinned": False}})
    assert (off["chat"]["name"], off["title"]["pinned"]) == ("Mine", False)
    update_conversation_title(conv, pinned=True)
    stale = _patch(client, conv, {"title": off["title"]})
    assert stale["title"]["pinned"] is True


@pytest.mark.parametrize("title", [[], "x", {"pinned": "yes"}, {"revision": 3}])
def test_malformed_title_is_rejected(client, conv, title):
    response = client.patch(
        f"/api/v2/conversations/{conv}/config", json={"title": title}
    )
    assert response.status_code == 400


def test_reads_show_an_external_rename(client, conv):
    url = f"/api/v2/conversations/{conv}"
    etag = client.get(url).headers["ETag"]
    rename_conversation(conv, "From the sidebar")
    fresh = client.get(url, headers={"If-None-Match": etag})
    assert fresh.status_code == 200
    assert fresh.get_json()["name"] == "From the sidebar"
    listed = client.get("/api/v2/conversations?limit=50").get_json()
    assert {c["id"]: c["name"] for c in listed}[conv] == "From the sidebar"


def test_external_rename_during_a_patch_is_kept(client, conv, monkeypatch):
    """Loading tools takes time between reading the title and saving it."""
    from gptme.server import api_v2

    rename_conversation(conv, "Old")
    form = _config(client, conv)
    form["chat"]["name"] = "From the web"
    init_tools = api_v2.init_tools

    def slow_init_tools(*args, **kwargs):
        rename_conversation(conv, "From the sidebar")
        return init_tools(*args, **kwargs)

    monkeypatch.setattr(api_v2, "init_tools", slow_init_tools)
    saved = _patch(client, conv, form)
    assert saved["chat"]["name"] == "From the sidebar"
    assert _config(client, conv)["title"] == saved["title"]


@pytest.mark.parametrize("name", ["", None, "New name"])
@pytest.mark.parametrize("pinned", [None, False, True])
@pytest.mark.parametrize("was_pinned", [False, True])
def test_only_a_changed_pin_is_a_choice(client, conv, name, pinned, was_pinned):
    """Otherwise a rename pins and clearing the name unpins."""
    update_conversation_title(conv, name="Old name", pinned=was_pinned)
    title = {"revision": _config(client, conv)["title"]["revision"]}
    if pinned is not None:
        title["pinned"] = pinned
    saved = _patch(client, conv, {"chat": {"name": name}, "title": title})
    expected_pin = bool(name) if pinned in (None, was_pinned) else pinned
    assert saved["chat"].get("name") == (name or None)
    assert saved["title"]["origin"] == "manual"
    assert saved["title"]["pinned"] is expected_pin
    assert _config(client, conv)["title"] == saved["title"]
