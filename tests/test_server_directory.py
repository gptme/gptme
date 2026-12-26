"""GET /api/v2/server/directory: the folder gptme-server was started in."""

from pathlib import Path

import pytest

pytest.importorskip(
    "flask", reason="flask not installed, install server extras (-E server)"
)

from flask.testing import FlaskClient  # fmt: skip

from gptme.server import workspace_api  # fmt: skip

URL = "/api/v2/server/directory"


def test_names_the_start_folder(client: FlaskClient, tmp_path: Path, monkeypatch):
    monkeypatch.setattr(workspace_api, "INITIAL_WORKING_DIRECTORY", tmp_path)
    response = client.get(URL)
    assert response.status_code == 200
    assert response.get_json() == {"path": str(tmp_path)}


def test_a_chat_can_work_there(client: FlaskClient, tmp_path: Path, monkeypatch):
    """The path is accepted as is when a client sends it as the workspace."""
    monkeypatch.setattr(workspace_api, "INITIAL_WORKING_DIRECTORY", tmp_path)
    path = client.get(URL).get_json()["path"]
    conversation = f"/api/v2/conversations/test-server-directory-{tmp_path.name}"
    created = client.put(conversation, json={"config": {"chat": {"workspace": path}}})
    assert created.status_code == 200, created.get_json()
    config = client.get(f"{conversation}/config").get_json()
    assert config["chat"]["workspace"] == str(tmp_path)


@pytest.mark.parametrize("folder", ["root", "gone"])
def test_offers_no_unusable_folder(
    client: FlaskClient, tmp_path: Path, monkeypatch, folder: str
):
    path = Path(tmp_path.anchor) if folder == "root" else tmp_path / "gone"
    monkeypatch.setattr(workspace_api, "INITIAL_WORKING_DIRECTORY", path)
    assert client.get(URL).get_json() == {"path": None}


def test_needs_the_token(client: FlaskClient, monkeypatch):
    """Unlike /api/v2, which anybody may ask."""
    monkeypatch.delenv("GPTME_DISABLE_AUTH", raising=False)
    monkeypatch.setattr("gptme.server.auth._auth_enabled", True)
    monkeypatch.setattr("gptme.server.auth._server_token", "secret")
    response = client.get(URL)
    assert response.status_code == 401
    assert "path" not in response.get_json()
