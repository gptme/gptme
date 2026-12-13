"""Regression tests for retrying a failed conversation PUT."""

from pathlib import Path
from unittest.mock import patch

import pytest

from gptme.dirs import get_logs_dir

pytest.importorskip(
    "flask", reason="flask not installed, install server extras (-E server)"
)

from flask.testing import FlaskClient  # fmt: skip

from gptme.server.session_models import SessionManager  # fmt: skip


@pytest.mark.parametrize(
    "failure_point",
    [
        "get_prompt",
        "LogManager.write",
        "ChatConfig.save",
        "SessionManager.create_session",
        "flask.jsonify",
    ],
)
def test_failed_create_can_be_retried(
    client: FlaskClient, tmp_path: Path, failure_point: str
) -> None:
    cid = "retry-create"
    url = f"/api/v2/conversations/{cid}"
    logdir = get_logs_dir() / cid
    workspace = tmp_path / "project"
    workspace.mkdir()
    keep = workspace / "notes.txt"
    keep.write_text("keep me")
    body = {
        "prompt": "none",
        "config": {"chat": {"workspace": str(workspace)}},
        "messages": [{"role": "user", "content": "hello"}],
    }

    with patch(
        f"gptme.server.api_v2.{failure_point}", side_effect=OSError("failed once")
    ):
        assert client.put(url, json=body).status_code == 500

    assert not logdir.exists()
    assert not SessionManager.get_sessions_for_conversation(cid)
    assert keep.read_text() == "keep me"
    retry = client.put(url, json=body)
    assert retry.status_code == 200
    assert SessionManager.get_session(retry.get_json()["session_id"]) is not None

    # A real duplicate must still be rejected without changing the saved chat.
    assert client.put(url, json={"prompt": "different"}).status_code == 409
    log = client.get(url).get_json()["log"]
    assert [m["content"] for m in log if m["role"] == "user"] == ["hello"]


def test_invalid_attachment_create_can_be_retried(
    client: FlaskClient, tmp_path: Path
) -> None:
    cid = "retry-invalid-attachment"
    url = f"/api/v2/conversations/{cid}"
    logdir = get_logs_dir() / cid
    workspace = tmp_path / "project"
    workspace.mkdir()
    attachment = workspace / "notes.txt"
    attachment.write_text("ready")
    message = {"role": "user", "content": "hello", "files": [str(attachment)]}
    body = {
        "prompt": "none",
        "config": {"chat": {"workspace": str(workspace)}},
        "messages": [message],
    }

    assert client.put(url, json=body).status_code == 400
    assert not logdir.exists()
    message["files"] = [attachment.name]

    retry = client.put(url, json=body)
    assert retry.status_code == 200
    assert (logdir / "config.toml").exists()
