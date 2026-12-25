"""The workspace preview sends what a browser can show or play as bytes."""

import pytest

from gptme.logmanager import LogManager
from gptme.message import Message

pytest.importorskip("flask", reason="flask not installed, install server extras")


@pytest.fixture
def workspace(tmp_path, monkeypatch):
    monkeypatch.setenv("GPTME_LOGS_HOME", str(tmp_path / "logs"))
    manager = LogManager([Message("user", "hi")], logdir=tmp_path / "logs" / "conv")
    manager.write()
    manager.workspace.mkdir(parents=True, exist_ok=True)
    return manager.workspace


def preview(client, name):
    return client.get(f"/api/v2/conversations/conv/workspace/{name}/preview")


@pytest.mark.parametrize(
    ("name", "mime"),
    [
        ("invoice.pdf", "application/pdf"),  # text-like bytes, still a PDF
        ("Beep.WAV", "audio/wav"),
        ("film.mp4", "video/mp4"),
    ],
)
def test_media_is_sent_as_bytes(client, workspace, name, mime):
    (workspace / name).write_bytes(b"%PDF-1.4 1 0 obj")
    response = preview(client, name)
    assert response.mimetype == mime
    assert response.data == b"%PDF-1.4 1 0 obj"
    assert response.headers["X-Content-Type-Options"] == "nosniff"


def test_typescript_stays_text(client, workspace):
    (workspace / "app.ts").write_text("const a = 1;\n")
    assert preview(client, "app.ts").get_json()["type"] == "text"


def test_too_large_to_hold_in_the_page(client, workspace, monkeypatch):
    monkeypatch.setattr("gptme.server.workspace_api.MAX_MEDIA_PREVIEW_BYTES", 3)
    (workspace / "film.mp4").write_bytes(b"0123456789")
    assert preview(client, "film.mp4").get_json()["type"] == "binary"
