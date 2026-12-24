"""Regression tests for workspace_api.py symlinked roots, loops, and attachments."""

from __future__ import annotations

import io
import os
from typing import TYPE_CHECKING
from unittest.mock import patch

if TYPE_CHECKING:
    from pathlib import Path

import pytest

# Skip if flask not installed - MUST be before any imports that use flask
pytest.importorskip(
    "flask", reason="flask not installed, install server extras (-E server)"
)

import flask

import gptme.server.workspace_api as ws_api
from gptme.server.workspace_api import safe_workspace_path, workspace_api


class _FakeManager:
    def __init__(self, logdir: Path, workspace: Path) -> None:
        self.logdir = logdir
        self.workspace = workspace


@pytest.fixture
def ws_client(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("GPTME_SERVER_TOKEN", "test-workspace-hardening-token")
    app = flask.Flask(__name__)
    app.register_blueprint(workspace_api)
    client = app.test_client()
    client.environ_base["HTTP_AUTHORIZATION"] = "Bearer test-workspace-hardening-token"
    return client


@pytest.mark.usefixtures("requires_symlinks")
class TestServeConversationFileSnapshotRoot:
    """Snapshot fallback must enforce containment and pass non-None serve_root."""

    def test_snapshot_fallback_on_symlinked_logdir_passes_serve_root(
        self, tmp_path: Path, ws_client
    ) -> None:
        real_logs = tmp_path / "real_logs"
        real_logdir = real_logs / "conv1"
        (real_logdir / "files").mkdir(parents=True)
        link_logs = tmp_path / "link_logs"
        link_logs.symlink_to(real_logs)
        link_logdir = link_logs / "conv1"

        ws = tmp_path / "ws"
        ws.mkdir()

        snap_hash = "a" * 16
        (real_logdir / "files" / f"{snap_hash}.png").write_bytes(b"PNGDATA")

        seen_roots: list[Path | None] = []
        orig_send_raw = ws_api._send_raw

        def spy_send_raw(path, root=None, fobj=None, **kwargs):
            seen_roots.append(root)
            return orig_send_raw(path, root=root, fobj=fobj, **kwargs)

        mgr = _FakeManager(link_logdir, ws)
        with (
            patch.object(ws_api.LogManager, "load", return_value=mgr),
            patch.object(ws_api, "_send_raw", side_effect=spy_send_raw),
        ):
            resp = ws_client.get(
                f"/api/v2/conversations/conv1/files/files/{snap_hash}.jpg"
            )

        assert resp.status_code == 200
        assert resp.data == b"PNGDATA"
        assert len(seen_roots) == 1
        assert seen_roots[0] is not None
        assert seen_roots[0].resolve() == real_logdir.resolve()

    def test_snapshot_symlink_escape_rejected_on_symlinked_logdir(
        self, tmp_path: Path, ws_client
    ) -> None:
        real_logs = tmp_path / "real_logs"
        real_logdir = real_logs / "conv1"
        (real_logdir / "files").mkdir(parents=True)
        link_logs = tmp_path / "link_logs"
        link_logs.symlink_to(real_logs)
        link_logdir = link_logs / "conv1"

        ws = tmp_path / "ws"
        ws.mkdir()

        secret = tmp_path / "outside_secret.txt"
        secret.write_text("TOP_SECRET")
        evil_hash = "b" * 16
        (real_logdir / "files" / f"{evil_hash}.png").symlink_to(secret)

        mgr = _FakeManager(link_logdir, ws)
        with patch.object(ws_api.LogManager, "load", return_value=mgr):
            resp = ws_client.get(
                f"/api/v2/conversations/conv1/files/files/{evil_hash}.jpg"
            )

        assert resp.status_code == 404
        assert b"TOP_SECRET" not in resp.data


@pytest.mark.usefixtures("requires_symlinks")
class TestSymlinkedWorkspaceAndLogdir:
    """browse_workspace and preview_file must work when workspace/logdir is a symlink."""

    def _setup_symlinked(self, tmp_path: Path) -> _FakeManager:
        real_logs = tmp_path / "real_logs"
        real_logdir = real_logs / "conv1"
        (real_logdir / "attachments").mkdir(parents=True)
        (real_logdir / "attachments" / "note.txt").write_text("attached\n")
        link_logs = tmp_path / "link_logs"
        link_logs.symlink_to(real_logs)

        real_ws = tmp_path / "real_ws"
        (real_ws / "sub").mkdir(parents=True)
        (real_ws / "hello.txt").write_text("hello\n")
        (real_ws / "sub" / "nested.txt").write_text("nested\n")
        (real_ws / "blob.bin").write_bytes(b"\x00\x01\x02\xff\xfe")
        link_ws = tmp_path / "link_ws"
        link_ws.symlink_to(real_ws)

        return _FakeManager(link_logs / "conv1", link_ws)

    def test_browse_directory_on_symlinked_workspace(
        self, tmp_path: Path, ws_client
    ) -> None:
        mgr = self._setup_symlinked(tmp_path)
        with patch.object(ws_api.LogManager, "load", return_value=mgr):
            resp = ws_client.get("/api/v2/conversations/conv1/workspace")
        assert resp.status_code == 200
        entries = {item["name"]: item["path"] for item in resp.get_json()}
        assert entries["hello.txt"] == "hello.txt"
        assert entries["sub"] == "sub"

    def test_browse_single_file_on_symlinked_workspace(
        self, tmp_path: Path, ws_client
    ) -> None:
        mgr = self._setup_symlinked(tmp_path)
        with patch.object(ws_api.LogManager, "load", return_value=mgr):
            resp = ws_client.get("/api/v2/conversations/conv1/workspace/sub/nested.txt")
        assert resp.status_code == 200
        assert resp.get_json()["path"] == "sub/nested.txt"

    def test_browse_attachments_on_symlinked_logdir(
        self, tmp_path: Path, ws_client
    ) -> None:
        mgr = self._setup_symlinked(tmp_path)
        with patch.object(ws_api.LogManager, "load", return_value=mgr):
            resp = ws_client.get(
                "/api/v2/conversations/conv1/workspace?root=attachments"
            )
        assert resp.status_code == 200
        names = [item["name"] for item in resp.get_json()]
        assert "note.txt" in names

    def test_preview_binary_metadata_on_symlinked_workspace(
        self, tmp_path: Path, ws_client
    ) -> None:
        mgr = self._setup_symlinked(tmp_path)
        with patch.object(ws_api.LogManager, "load", return_value=mgr):
            resp = ws_client.get(
                "/api/v2/conversations/conv1/workspace/blob.bin/preview"
            )
        assert resp.status_code == 200
        body = resp.get_json()
        assert body["type"] == "binary"
        assert body["metadata"]["path"] == "blob.bin"


@pytest.mark.usefixtures("requires_symlinks")
class TestSymlinkLoopRoots:
    """Symlink-loop workspace/logdir roots must raise ValueError (not 500)."""

    def _make_loop(self, tmp_path: Path) -> Path:
        loop_a = tmp_path / "loop_a"
        loop_b = tmp_path / "loop_b"
        loop_a.symlink_to(loop_b)
        loop_b.symlink_to(loop_a)
        return loop_a

    def test_safe_workspace_path_loop_workspace_raises_value_error(
        self, tmp_path: Path
    ) -> None:
        loop_dir = self._make_loop(tmp_path)
        with pytest.raises(ValueError, match="cannot be resolved"):
            safe_workspace_path(loop_dir, "foo.txt")

    def test_serve_conversation_file_fallback_loop_workspace_returns_404(
        self, tmp_path: Path, ws_client
    ) -> None:
        loop_dir = self._make_loop(tmp_path)
        logdir = tmp_path / "conv_loop"
        logdir.mkdir()
        mgr = _FakeManager(logdir, loop_dir)
        with patch.object(ws_api.LogManager, "load", return_value=mgr):
            resp = ws_client.get("/api/v2/conversations/conv_loop/files/missing.txt")
        assert resp.status_code == 404

    def test_serve_conversation_file_workspace_prefix_loop_returns_400(
        self, tmp_path: Path, ws_client
    ) -> None:
        loop_dir = self._make_loop(tmp_path)
        logdir = tmp_path / "conv_loop"
        logdir.mkdir()
        (logdir / "workspace").symlink_to(loop_dir)
        mgr = _FakeManager(logdir, loop_dir)
        with patch.object(ws_api.LogManager, "load", return_value=mgr):
            resp = ws_client.get(
                "/api/v2/conversations/conv_loop/files/workspace/foo.txt"
            )
        assert resp.status_code == 400


class TestAttachmentsAndNonRegularEntries:
    """Non-directory attachments roots and non-regular workspace entries return 404."""

    def test_preview_attachments_regular_file_returns_404(
        self, tmp_path: Path, ws_client
    ) -> None:
        logdir = tmp_path / "conv_file_att"
        logdir.mkdir()
        (logdir / "attachments").write_text("not a dir")
        ws = tmp_path / "ws"
        ws.mkdir()
        mgr = _FakeManager(logdir, ws)
        with patch.object(ws_api.LogManager, "load", return_value=mgr):
            resp = ws_client.get(
                "/api/v2/conversations/conv_file_att/workspace/a.txt/preview?root=attachments"
            )
        assert resp.status_code == 404

    def test_download_attachments_regular_file_returns_404(
        self, tmp_path: Path, ws_client
    ) -> None:
        logdir = tmp_path / "conv_file_att"
        logdir.mkdir()
        (logdir / "attachments").write_text("not a dir")
        ws = tmp_path / "ws"
        ws.mkdir()
        mgr = _FakeManager(logdir, ws)
        with patch.object(ws_api.LogManager, "load", return_value=mgr):
            resp = ws_client.get(
                "/api/v2/conversations/conv_file_att/workspace/a.txt/download?root=attachments"
            )
        assert resp.status_code == 404

    @pytest.mark.usefixtures("requires_symlinks")
    def test_browse_attachments_dangling_symlink_returns_404(
        self, tmp_path: Path, ws_client
    ) -> None:
        logdir = tmp_path / "conv_dangling_att"
        logdir.mkdir()
        (logdir / "attachments").symlink_to(tmp_path / "nonexistent")
        ws = tmp_path / "ws"
        ws.mkdir()
        mgr = _FakeManager(logdir, ws)
        with patch.object(ws_api.LogManager, "load", return_value=mgr):
            resp = ws_client.get(
                "/api/v2/conversations/conv_dangling_att/workspace?root=attachments"
            )
        assert resp.status_code == 404

    @pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="POSIX FIFOs only")
    def test_browse_fifo_returns_404_without_path_leak(
        self, tmp_path: Path, ws_client
    ) -> None:
        logdir = tmp_path / "conv_fifo"
        logdir.mkdir()
        ws = tmp_path / "ws"
        ws.mkdir()
        os.mkfifo(ws / "pipe.fifo")
        mgr = _FakeManager(logdir, ws)
        with patch.object(ws_api.LogManager, "load", return_value=mgr):
            resp = ws_client.get("/api/v2/conversations/conv_fifo/workspace/pipe.fifo")
        assert resp.status_code == 404
        assert str(ws) not in str(resp.get_json())

    @pytest.mark.usefixtures("requires_symlinks")
    @pytest.mark.parametrize(
        "subpath", ["", "/secret.txt", "/secret.txt/preview", "/secret.txt/download"]
    )
    def test_attachments_symlink_out_of_logdir_is_not_served(
        self, tmp_path: Path, ws_client, subpath: str
    ) -> None:
        outside = tmp_path / "outside"
        outside.mkdir()
        (outside / "secret.txt").write_text("TOP_SECRET")
        logdir = tmp_path / "conv_escape"
        logdir.mkdir()
        (logdir / "attachments").symlink_to(outside)
        mgr = _FakeManager(logdir, tmp_path / "ws")
        with patch.object(ws_api.LogManager, "load", return_value=mgr):
            resp = ws_client.get(
                f"/api/v2/conversations/conv_escape/workspace{subpath}?root=attachments"
            )
        assert resp.status_code == 404
        assert b"secret" not in resp.data.lower()

    @pytest.mark.usefixtures("requires_symlinks")
    def test_upload_does_not_write_through_escaping_attachments(
        self, tmp_path: Path, ws_client
    ) -> None:
        outside = tmp_path / "outside"
        outside.mkdir()
        logdir = tmp_path / "conv_escape"
        logdir.mkdir()
        (logdir / "attachments").symlink_to(outside)
        mgr = _FakeManager(logdir, tmp_path / "ws")
        with patch.object(ws_api.LogManager, "load", return_value=mgr):
            resp = ws_client.post(
                "/api/v2/conversations/conv_escape/workspace/upload",
                data={"file": (io.BytesIO(b"x"), "up.txt")},
            )
        assert resp.status_code == 409
        assert list(outside.iterdir()) == []

    def test_upload_with_attachments_regular_file_returns_409(
        self, tmp_path: Path, ws_client
    ) -> None:
        logdir = tmp_path / "conv_file_att"
        logdir.mkdir()
        (logdir / "attachments").write_text("not a dir")
        mgr = _FakeManager(logdir, tmp_path / "ws")
        with patch.object(ws_api.LogManager, "load", return_value=mgr):
            resp = ws_client.post(
                "/api/v2/conversations/conv_file_att/workspace/upload",
                data={"file": (io.BytesIO(b"x"), "up.txt")},
            )
        assert resp.status_code == 409

    @pytest.mark.usefixtures("requires_symlinks")
    def test_upload_on_symlinked_logdir(self, tmp_path: Path, ws_client) -> None:
        real_logs = tmp_path / "real_logs"
        (real_logs / "conv1").mkdir(parents=True)
        link_logs = tmp_path / "link_logs"
        link_logs.symlink_to(real_logs)
        mgr = _FakeManager(link_logs / "conv1", tmp_path / "ws")
        with patch.object(ws_api.LogManager, "load", return_value=mgr):
            resp = ws_client.post(
                "/api/v2/conversations/conv1/workspace/upload",
                data={"file": (io.BytesIO(b"x"), "up.txt")},
            )
        assert resp.status_code == 200
        assert (real_logs / "conv1" / "attachments" / "up.txt").read_bytes() == b"x"


@pytest.mark.usefixtures("requires_symlinks")
def test_message_attachment_does_not_follow_escaping_attachments(
    tmp_path: Path,
) -> None:
    from gptme.server.api_v2 import _validate_message_file_references

    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "secret.txt").write_text("TOP_SECRET")
    ws = tmp_path / "ws"
    ws.mkdir()
    real_logs = tmp_path / "real_logs"
    (real_logs / "escape").mkdir(parents=True)
    (real_logs / "escape" / "attachments").symlink_to(outside)
    upload = real_logs / "ok" / "attachments" / "note.txt"
    upload.parent.mkdir(parents=True)
    upload.write_text("attached")
    link_logs = tmp_path / "link_logs"
    link_logs.symlink_to(real_logs)

    escaped = _validate_message_file_references(
        ["attachments/secret.txt"], ws, logdir=real_logs / "escape"
    )
    assert escaped == [ws.resolve() / "attachments" / "secret.txt"]
    # A symlinked logs directory is not an escape.
    kept = _validate_message_file_references(
        ["attachments/note.txt"], ws, logdir=link_logs / "ok"
    )
    assert kept == [upload.resolve()]
