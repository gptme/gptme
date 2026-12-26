"""The settings page "You": who the user says they are, and what gptme remembers."""

from pathlib import Path

import pytest

pytest.importorskip(
    "flask", reason="flask not installed, install server extras (-E server)"
)

from flask.testing import FlaskClient

import gptme.config.user as user_mod
from gptme.config import load_user_config
from gptme.memory import MemoryRoot, MemoryStore

PROFILE = "/api/v2/user/profile"
MEMORIES = "/api/v2/user/memories"


@pytest.fixture
def config_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    path = tmp_path / "config" / "config.toml"
    path.parent.mkdir()
    monkeypatch.setattr(user_mod, "config_path", str(path))
    return path


@pytest.fixture
def store(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> MemoryStore:
    """A user-wide root and the root of one conversation's folder."""
    roots = [
        MemoryRoot("user", tmp_path / "user-memory"),
        MemoryRoot("cc", tmp_path / "folder-memory"),
    ]
    monkeypatch.setattr(
        "gptme.server.user_api.MemoryStore.from_workspace",
        lambda workspace=None: MemoryStore(roots),
    )
    store = MemoryStore(roots)
    store.save("nuts", "Allergic to nuts", "Allergic to nuts", scope="user")
    store.save("oven", "The oven runs hot", "By ten degrees.", scope="cc")
    return store


def _listed(client: FlaskClient) -> dict[str, dict]:
    response = client.get(MEMORIES)
    assert response.status_code == 200
    return {m["text"]: m for m in response.get_json()["memories"]}


def test_nothing_is_said_about_an_unknown_person(client, config_file) -> None:
    empty = {"name": "", "about": "", "response_preference": ""}
    assert client.get(PROFILE).get_json() == empty


def test_a_saved_profile_reaches_the_config_file(client, config_file) -> None:
    config_file.write_text('# mine\n[user]\nname = "Ada"\navatar = "a.png"\n')
    response = client.put(PROFILE, json={"about": " I bake. ", "name": "Ada"})
    assert response.status_code == 200
    assert response.get_json() == {
        "name": "Ada",
        "about": "I bake.",
        "response_preference": "",
    }
    assert load_user_config().user.about == "I bake."
    # The rest of the file is left alone.
    assert config_file.read_text().startswith('# mine\n[user]\nname = "Ada"\navatar')


def test_a_value_from_the_local_file_is_changed_there(client, config_file) -> None:
    local = config_file.parent / "config.local.toml"
    local.write_text('[user]\nabout = "old"\n')
    response = client.put(PROFILE, json={"about": "new", "response_preference": "b"})
    assert response.get_json()["about"] == "new"
    assert "new" in local.read_text()
    assert "response_preference" not in local.read_text()


def test_cleared_values_stay_cleared(client, config_file) -> None:
    config_file.write_text(
        '[user]\nname = "Ada"\n[prompt]\nabout_user = "I am a programmer."\n'
    )
    assert client.get(PROFILE).get_json()["about"] == "I am a programmer."
    response = client.put(PROFILE, json={"about": "", "name": ""})
    assert response.get_json()["about"] == ""
    assert response.get_json()["name"] == ""
    assert load_user_config().user.name == "User"


@pytest.mark.parametrize(
    "body",
    [
        [],
        {"about": 1},
        {"about": None},
        {"avatar": "x"},
        {"name": "two\nlines"},
        {"name": "x" * 101},
        {"about": "x" * 4001},
    ],
)
def test_a_bad_profile_is_refused(client, config_file, body) -> None:
    assert client.put(PROFILE, json=body).status_code == 400
    assert not config_file.exists() or "x" not in config_file.read_text()


def test_memories_of_everywhere_and_of_a_folder_are_listed(client, store) -> None:
    memories = _listed(client)
    assert list(memories) == [
        "Allergic to nuts",
        "The oven runs hot\n\nBy ten degrees.",
    ]
    assert memories["Allergic to nuts"]["folder"] is None
    assert memories["The oven runs hot\n\nBy ten degrees."]["folder"]


def test_a_memory_is_changed(client, store) -> None:
    memory = _listed(client)["Allergic to nuts"]
    response = client.post(
        MEMORIES,
        json={
            "path": memory["path"],
            "shown_text": memory["text"],
            "text": "Allergic to hazelnuts\nWalnuts are fine.",
        },
    )
    assert response.status_code == 200
    entry = store.get("nuts")
    assert entry is not None
    assert entry.description == "Allergic to hazelnuts"
    assert entry.body.strip() == "Walnuts are fine."
    index = (store.root("user").path / "MEMORY.md").read_text()
    assert "Allergic to hazelnuts" in index
    assert "Allergic to nuts" not in index


@pytest.mark.parametrize("extra", [{}, {"text": None}])
def test_a_forgotten_memory_is_gone_from_the_index_too(client, store, extra) -> None:
    memory = _listed(client)["Allergic to nuts"]
    response = client.post(
        MEMORIES,
        json={"path": memory["path"], "shown_text": memory["text"], **extra},
    )
    assert response.status_code == 200
    assert [m["text"] for m in response.get_json()["memories"]] == [
        "The oven runs hot\n\nBy ten degrees."
    ]
    assert not Path(memory["path"]).exists()
    assert "nuts" not in (store.root("user").path / "MEMORY.md").read_text()


def test_only_a_listed_file_can_be_changed(client, store, tmp_path) -> None:
    other = tmp_path / "notes.md"
    other.write_text("keep me")
    response = client.post(MEMORIES, json={"path": str(other), "shown_text": "keep me"})
    assert response.status_code == 404
    assert other.read_text() == "keep me"


def test_a_memory_that_changed_meanwhile_is_kept(client, store) -> None:
    memory = _listed(client)["Allergic to nuts"]
    store.save("nuts", "Allergic to eggs", "Allergic to eggs", scope="user")
    response = client.post(
        MEMORIES, json={"path": memory["path"], "shown_text": memory["text"]}
    )
    assert response.status_code == 409
    assert Path(memory["path"]).exists()


def test_an_empty_text_does_not_forget(client, store) -> None:
    memory = _listed(client)["Allergic to nuts"]
    body = {"path": memory["path"], "shown_text": memory["text"], "text": " "}
    assert client.post(MEMORIES, json=body).status_code == 400
    assert Path(memory["path"]).exists()
