"""The workspace preview sends what a browser can show or play as bytes."""

import errno
import os
from pathlib import Path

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


def test_text_start_and_show_more(client, workspace):
    (workspace / "big.log").write_text("x" * 100)
    first = client.get(
        "/api/v2/conversations/conv/workspace/big.log/preview?max_bytes=10"
    ).get_json()
    assert first == {
        "type": "text",
        "content": "x" * 10,
        "truncated": True,
        "total_size": 100,
    }
    more = client.get(
        "/api/v2/conversations/conv/workspace/big.log/preview?max_bytes=1000"
    ).get_json()
    assert more == {"type": "text", "content": "x" * 100}


def _zip(client, query=""):
    import io
    import zipfile

    response = client.get(f"/api/v2/conversations/conv/workspace-zip{query}")
    if response.status_code != 200:
        return response.status_code, response.get_json()
    assert response.mimetype == "application/zip"
    assert response.headers["X-Content-Type-Options"] == "nosniff"
    with zipfile.ZipFile(io.BytesIO(response.data)) as zf:
        assert all(i.date_time[0] > 1980 for i in zf.infolist())  # the files' dates
        return response.headers["Content-Disposition"], {
            n: zf.read(n) for n in zf.namelist()
        }


def test_zip_of_a_folder(client, workspace, tmp_path):
    site = workspace / "site"
    (site / "css").mkdir(parents=True)
    (site / "index.html").write_text("<h1>hi</h1>")
    (site / "css" / "a.css").write_text("h1{}")
    (site / ".env").write_text("SECRET=1")
    (tmp_path / "outside.txt").write_text("not yours")
    (site / "link.txt").symlink_to(tmp_path / "outside.txt")
    (site / "linkdir").symlink_to(tmp_path)

    disposition, files = _zip(client, "?path=site")
    assert "site.zip" in disposition
    assert files == {"css/a.css": b"h1{}", "index.html": b"<h1>hi</h1>"}

    _, files = _zip(client, "?path=site&show_hidden=true")
    assert set(files) == {"css/a.css", "index.html", ".env"}

    disposition, files = _zip(client)
    assert "workspace.zip" in disposition
    assert "site/index.html" in files

    disposition, files = _zip(client, "?root=attachments")
    assert "attachments.zip" in disposition
    assert files == {}


def test_zip_refuses_too_much_in_words(client, workspace, monkeypatch):
    monkeypatch.setattr("gptme.server.workspace_api.MAX_ZIP_FILES", 1)
    (workspace / "a.txt").write_text("a")
    (workspace / "b.txt").write_text("b")
    status, body = _zip(client)
    assert status == 413
    assert "more than 1 files" in body["error"]


@pytest.mark.parametrize("query", ["?path=../..", "?path=nope", "?root=etc"])
def test_zip_outside_or_missing(client, workspace, query):
    status, _ = _zip(client, query)
    assert status in (400, 404)


def test_zip_counts_bytes_again_while_copying(client, workspace, monkeypatch):
    """A file that grows after the walk still can't pass the limit."""
    real_lstat = os.lstat
    monkeypatch.setattr("gptme.server.workspace_api.MAX_ZIP_BYTES", 5)

    class Small:  # the walk sees 2 bytes, the copy reads 10
        def __init__(self, st):
            self.st_mode, self.st_size = st.st_mode, 2

    (workspace / "grows.log").write_text("a" * 10)
    monkeypatch.setattr(
        "gptme.server.workspace_api.Path.lstat", lambda self: Small(real_lstat(self))
    )
    status, body = _zip(client)
    assert status == 413
    assert "too much for one ZIP" in body["error"]


@pytest.mark.parametrize("gone", [True, False])
def test_zip_leaves_out_only_removed_files(client, workspace, monkeypatch, gone):
    """A read error fails the download; it must not bring a ZIP with files missing."""
    (workspace / "a.txt").write_text("a")
    (workspace / "b.txt").write_text("b")
    real_lstat = Path.lstat

    def lstat(self):
        if self.name == "b.txt":
            code = errno.ENOENT if gone else errno.EIO
            raise OSError(code, os.strerror(code), str(self))
        return real_lstat(self)

    monkeypatch.setattr("gptme.server.workspace_api.Path.lstat", lstat)
    result, files = _zip(client)
    if gone:
        assert files == {"a.txt": b"a"}
    else:
        assert result == 500


def test_zip_fails_when_a_folder_cannot_be_listed(client, workspace, monkeypatch):
    (workspace / "a.txt").write_text("a")
    (workspace / "sub").mkdir()
    real_scandir = os.scandir

    def scandir(path="."):
        if str(path).endswith("sub"):
            raise PermissionError(errno.EACCES, "Permission denied", str(path))
        return real_scandir(path)

    monkeypatch.setattr(os, "scandir", scandir)
    status, _ = _zip(client)
    assert status == 500
