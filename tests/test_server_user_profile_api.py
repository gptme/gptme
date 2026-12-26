"""Tests for user profile and memory management API endpoints."""

from __future__ import annotations

import pytest

from gptme.config import reload_config
from gptme.config import user as user_config_mod
from gptme.memory import MemoryRoot, MemoryStore
from gptme.server.app import create_app


@pytest.fixture
def isolated_profile_env(tmp_path, monkeypatch):
    """Isolate user config.toml and MemoryStore to tmp_path."""
    cfg_dir = tmp_path / "config"
    cfg_dir.mkdir()
    cfg_file = cfg_dir / "config.toml"
    monkeypatch.setattr(user_config_mod, "config_path", str(cfg_file))
    reload_config()

    mem_dir = tmp_path / "memories"
    mem_dir.mkdir()
    store = MemoryStore([MemoryRoot(scope="user", path=mem_dir)])
    monkeypatch.setattr(
        "gptme.server.user_profile_api.MemoryStore.from_workspace",
        classmethod(lambda cls: store),
    )

    monkeypatch.setenv("GPTME_SERVER_TOKEN", "test-token")
    app = create_app()
    app.config["TESTING"] = True
    with app.test_client() as client:
        client.environ_base["HTTP_AUTHORIZATION"] = "Bearer test-token"
        yield client, store, cfg_file

    reload_config()


def test_default_config_is_neutral():
    assert user_config_mod.default_config.user.about == ""
    assert (
        user_config_mod.default_config.user.response_preference
        == "Adapt to how I write."
    )
    assert user_config_mod.default_config.prompt.project == {}


def test_get_and_update_user_profile(isolated_profile_env):
    client, _store, cfg_file = isolated_profile_env

    resp = client.get("/api/v2/user/profile")
    assert resp.status_code == 200
    assert resp.get_json() == {
        "name": "User",
        "about": "",
        "response_preference": "Adapt to how I write.",
    }

    put_resp = client.put(
        "/api/v2/user/profile",
        json={
            "name": "Anna",
            "about": "I run a small bakery.",
            "response_preference": "Explain things simply.",
        },
    )
    assert put_resp.status_code == 200
    assert put_resp.get_json() == {
        "name": "Anna",
        "about": "I run a small bakery.",
        "response_preference": "Explain things simply.",
    }
    assert cfg_file.exists()

    # Persisted across reloads
    reload_config()
    resp2 = client.get("/api/v2/user/profile")
    assert resp2.status_code == 200
    assert resp2.get_json()["about"] == "I run a small bakery."


def test_update_user_profile_validation(isolated_profile_env):
    client, _store, _cfg_file = isolated_profile_env
    resp = client.put("/api/v2/user/profile", json={"about": 123})
    assert resp.status_code == 400


def test_list_edit_and_forget_memories(isolated_profile_env):
    client, store, _cfg_file = isolated_profile_env
    store.save(
        "allergic-to-nuts",
        description="Allergic to nuts",
        body="Severe tree nut allergy.",
        type="user",
        scope="user",
    )

    list_resp = client.get("/api/v2/user/memories")
    assert list_resp.status_code == 200
    memories = list_resp.get_json()["memories"]
    assert len(memories) == 1
    assert memories[0]["name"] == "allergic-to-nuts"
    assert memories[0]["description"] == "Allergic to nuts"

    edit_resp = client.put(
        "/api/v2/user/memories/allergic-to-nuts",
        json={
            "description": "Allergic to tree nuts and peanuts",
            "body": "Avoid all nuts in recipes.",
            "scope": "user",
        },
    )
    assert edit_resp.status_code == 200
    assert edit_resp.get_json()["description"] == "Allergic to tree nuts and peanuts"
    assert edit_resp.get_json()["body"] == "Avoid all nuts in recipes."

    del_resp = client.delete("/api/v2/user/memories/allergic-to-nuts?scope=user")
    assert del_resp.status_code == 200
    assert del_resp.get_json() == {"status": "deleted", "name": "allergic-to-nuts"}

    list_after = client.get("/api/v2/user/memories")
    assert list_after.status_code == 200
    assert list_after.get_json()["memories"] == []

    missing_resp = client.delete("/api/v2/user/memories/allergic-to-nuts")
    assert missing_resp.status_code == 404
