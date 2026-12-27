"""Uploaded attachments resolve against the logdir when the workspace is not @log.

Regression for gptme/gptme#5909: upload stores files in ``<logdir>/attachments``
and returns logdir-relative paths, but messages resolved them against the
workspace, so the model never saw the file and a content-only PATCH repointed
a working attachment at a missing path.
"""

import io
import random
from pathlib import Path

import pytest

pytest.importorskip("flask", reason="flask not installed; install -E server")

from flask.testing import FlaskClient

from gptme.logmanager import LogManager


def _create(client: FlaskClient, workspace: Path) -> str:
    conversation_id = f"test-attach-ws-{random.randint(0, 10**9)}"
    resp = client.put(
        f"/api/v2/conversations/{conversation_id}",
        json={"messages": [], "config": {"chat": {"workspace": str(workspace)}}},
    )
    assert resp.status_code == 200, resp.get_json()
    return conversation_id


def _upload(client: FlaskClient, conversation_id: str, name: str) -> str:
    resp = client.post(
        f"/api/v2/conversations/{conversation_id}/workspace/upload",
        data={"file": (io.BytesIO(b"hello"), name)},
        content_type="multipart/form-data",
    )
    assert resp.status_code == 200, resp.get_json()
    (path,) = [f["path"] for f in resp.get_json()["files"]]
    return path


def _stored_files(conversation_id: str, index: int) -> list[Path]:
    manager = LogManager.load(conversation_id)
    return [Path(str(f)) for f in manager.log.messages[index].files]


def test_upload_then_message_and_content_edit_keep_the_file(
    client: FlaskClient, tmp_path: Path
):
    workspace = tmp_path / "ws"
    workspace.mkdir()
    conversation_id = _create(client, workspace)
    rel = _upload(client, conversation_id, "note.txt")
    assert rel == "attachments/note.txt"

    resp = client.post(
        f"/api/v2/conversations/{conversation_id}",
        json={"role": "user", "content": "see file", "files": [rel]},
    )
    assert resp.status_code == 200, resp.get_json()
    log = client.get(f"/api/v2/conversations/{conversation_id}").get_json()["log"]
    index = next(i for i, m in enumerate(log) if m["content"] == "see file")
    (stored,) = _stored_files(conversation_id, index)
    assert stored.is_file(), stored
    assert stored.read_bytes() == b"hello"

    # The webui resends the GET list with an edited text.
    resp = client.patch(
        f"/api/v2/conversations/{conversation_id}/messages/{index}",
        json={"content": "see file (edited)", "files": log[index]["files"]},
    )
    assert resp.status_code == 200, resp.get_json()
    assert _stored_files(conversation_id, index) == [stored]


def test_content_edit_does_not_swap_a_workspace_attachment_for_a_same_named_upload(
    client: FlaskClient, tmp_path: Path
):
    """Greptile P1 on gptme/gptme#6772: resending GET's list must not repoint."""
    workspace = tmp_path / "ws"
    (workspace / "attachments").mkdir(parents=True)
    (workspace / "attachments" / "note.txt").write_text("workspace original")
    conversation_id = _create(client, workspace)
    resp = client.post(
        f"/api/v2/conversations/{conversation_id}",
        json={"role": "user", "content": "orig", "files": ["attachments/note.txt"]},
    )
    assert resp.status_code == 200, resp.get_json()
    log = client.get(f"/api/v2/conversations/{conversation_id}").get_json()["log"]
    index = next(i for i, m in enumerate(log) if m["content"] == "orig")
    (before,) = _stored_files(conversation_id, index)
    assert before == (workspace / "attachments" / "note.txt").resolve()

    # A later upload with the same name now exists under the logdir.
    assert _upload(client, conversation_id, "note.txt") == "attachments/note.txt"

    resp = client.patch(
        f"/api/v2/conversations/{conversation_id}/messages/{index}",
        json={"content": "orig (edited)", "files": log[index]["files"]},
    )
    assert resp.status_code == 200, resp.get_json()
    assert _stored_files(conversation_id, index) == [before]


def test_adding_a_file_keeps_the_existing_workspace_attachment_pinned(
    client: FlaskClient, tmp_path: Path
):
    """A files edit that adds an entry keeps a resent entry on its stored file.

    Without the pin, the same-named upload under the logdir would win for the
    resent ``attachments/note.txt`` and silently replace the workspace file.
    """
    workspace = tmp_path / "ws"
    (workspace / "attachments").mkdir(parents=True)
    (workspace / "attachments" / "note.txt").write_text("workspace original")
    conversation_id = _create(client, workspace)
    resp = client.post(
        f"/api/v2/conversations/{conversation_id}",
        json={"role": "user", "content": "orig", "files": ["attachments/note.txt"]},
    )
    assert resp.status_code == 200, resp.get_json()
    log = client.get(f"/api/v2/conversations/{conversation_id}").get_json()["log"]
    index = next(i for i, m in enumerate(log) if m["content"] == "orig")
    (before,) = _stored_files(conversation_id, index)

    assert _upload(client, conversation_id, "note.txt") == "attachments/note.txt"
    (workspace / "extra.txt").write_text("extra")

    resp = client.patch(
        f"/api/v2/conversations/{conversation_id}/messages/{index}",
        json={"files": [*log[index]["files"], "extra.txt"]},
    )
    assert resp.status_code == 200, resp.get_json()
    assert _stored_files(conversation_id, index) == [
        before,
        (workspace / "extra.txt").resolve(),
    ]


def test_workspace_file_named_attachments_still_resolves_to_workspace(
    client: FlaskClient, tmp_path: Path
):
    workspace = tmp_path / "ws"
    (workspace / "attachments").mkdir(parents=True)
    (workspace / "attachments" / "own.txt").write_text("mine")
    conversation_id = _create(client, workspace)
    resp = client.post(
        f"/api/v2/conversations/{conversation_id}",
        json={"role": "user", "content": "x", "files": ["attachments/own.txt"]},
    )
    assert resp.status_code == 200, resp.get_json()
    log = client.get(f"/api/v2/conversations/{conversation_id}").get_json()["log"]
    index = next(i for i, m in enumerate(log) if m["content"] == "x")
    assert _stored_files(conversation_id, index) == [
        (workspace / "attachments" / "own.txt").resolve()
    ]


def test_attachment_path_cannot_escape_the_attachments_dir(
    client: FlaskClient, tmp_path: Path
):
    workspace = tmp_path / "ws"
    workspace.mkdir()
    conversation_id = _create(client, workspace)
    logdir = LogManager.load(conversation_id).logdir
    # A real file in the logdir, outside attachments/: it exists, so only the
    # containment check keeps `attachments/../secret.txt` from resolving to it.
    (logdir / "secret.txt").write_text("not an attachment")
    resp = client.post(
        f"/api/v2/conversations/{conversation_id}",
        json={"role": "user", "content": "x", "files": ["attachments/../secret.txt"]},
    )
    assert resp.status_code == 200, resp.get_json()
    log = client.get(f"/api/v2/conversations/{conversation_id}").get_json()["log"]
    index = next(i for i, m in enumerate(log) if m["content"] == "x")
    # Falls through to the workspace, never to the logdir file.
    assert _stored_files(conversation_id, index) == [
        (workspace / "secret.txt").resolve()
    ]

    resp = client.post(
        f"/api/v2/conversations/{conversation_id}",
        json={"role": "user", "content": "y", "files": ["attachments/../../etc"]},
    )
    assert resp.status_code == 400
