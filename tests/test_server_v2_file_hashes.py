"""Clients need attachment hashes keyed like ``files`` to load the exact bytes."""

from pathlib import Path

import pytest

pytest.importorskip("flask")

from gptme.logmanager import LogManager
from gptme.message import Message
from gptme.server.api_v2_common import msg2dict
from gptme.server.session_models import ConversationSession, SessionManager
from gptme.server.session_step import _append_and_notify


def test_appended_attachment_is_announced_with_its_snapshot(
    tmp_path: Path, monkeypatch
):
    workspace = tmp_path / "ws"
    workspace.mkdir()
    image = workspace / "shot.png"
    image.write_bytes(b"as viewed")
    (tmp_path / "log").mkdir()
    (tmp_path / "log" / "workspace").symlink_to(workspace)
    manager = LogManager.load(tmp_path / "log", create=True)

    events: list = []
    monkeypatch.setattr(
        SessionManager, "add_event", lambda _id, event: events.append(event)
    )
    _append_and_notify(
        manager,
        ConversationSession(id="s", conversation_id="c"),
        Message("system", f"Viewing image at `{image}`", files=[image]),
    )

    message = events[0]["message"]
    assert message["files"] == ["shot.png"]
    digest = message["file_hashes"]["shot.png"]
    assert (manager.logdir / "files" / f"{digest}.png").read_bytes() == b"as viewed"
    assert msg2dict(manager.log[-1], workspace, manager.logdir) == message


def test_conversation_get_keys_hashes_like_files(tmp_path: Path, monkeypatch):
    from gptme.server.app import create_app

    monkeypatch.setenv("GPTME_LOGS_HOME", str(tmp_path / "logs"))
    monkeypatch.setenv("GPTME_DISABLE_AUTH", "true")
    logdir = tmp_path / "logs" / "with-image"
    attachment = logdir / "attachments" / "shot.png"
    attachment.parent.mkdir(parents=True)
    attachment.write_bytes(b"as viewed")
    manager = LogManager.load(logdir, create=True)
    manager.append(Message("system", "Viewing image", files=[attachment]))
    manager.write()

    response = create_app().test_client().get("/api/v2/conversations/with-image")

    message = response.get_json()["log"][-1]
    assert message["files"] == ["attachments/shot.png"]
    assert list(message["file_hashes"]) == message["files"]


def test_posted_message_is_announced_with_its_snapshot(tmp_path: Path, monkeypatch):
    from gptme.server.app import create_app

    monkeypatch.setenv("GPTME_LOGS_HOME", str(tmp_path / "logs"))
    monkeypatch.setenv("GPTME_DISABLE_AUTH", "true")
    logdir = tmp_path / "logs" / "with-upload"
    attachment = logdir / "workspace" / "shot.png"
    attachment.parent.mkdir(parents=True)
    attachment.write_bytes(b"uploaded")
    LogManager.load(logdir, create=True).write()
    events: list = []
    monkeypatch.setattr(
        SessionManager, "add_event", lambda _id, event: events.append(event)
    )

    response = (
        create_app()
        .test_client()
        .post(
            "/api/v2/conversations/with-upload",
            json={"role": "user", "content": "look", "files": ["shot.png"]},
        )
    )

    assert response.status_code == 200, response.get_json()
    message = events[-1]["message"]
    assert list(message["file_hashes"]) == message["files"]


def test_snapshot_is_served_under_the_client_path_suffix(tmp_path: Path, monkeypatch):
    from gptme.server.app import create_app

    monkeypatch.setenv("GPTME_LOGS_HOME", str(tmp_path / "logs"))
    monkeypatch.setenv("GPTME_DISABLE_AUTH", "true")
    logdir = tmp_path / "logs" / "with-symlink"
    (logdir / "files").mkdir(parents=True)
    (logdir / "files" / "abc123.png").write_bytes(b"snapshot")
    LogManager.load(logdir, create=True).write()

    response = (
        create_app()
        .test_client()
        .get("/api/v2/conversations/with-symlink/files/files/abc123.PNG")
    )

    assert response.status_code == 200
    assert response.data == b"snapshot"
