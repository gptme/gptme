"""Hardening tests for workspace_api.list_directory() and WorkspaceFile."""

from __future__ import annotations

import os
import signal
import socket
from pathlib import Path
from unittest.mock import patch
from uuid import uuid4

import pytest

# Skip if flask not installed - MUST be before any imports that use flask
flask = pytest.importorskip(
    "flask", reason="flask not installed, install server extras (-E server)"
)

from gptme.server.workspace_api import WorkspaceFile, list_directory, workspace_api


class _HangTimeout(BaseException):
    """Not an OSError subclass so WorkspaceFile.is_text cannot swallow it."""


def _make_unix_socket(path: Path) -> socket.socket:
    sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    sock.bind(str(path))
    return sock


@pytest.mark.usefixtures("requires_symlinks")
class TestListDirectorySymlinkContainment:
    """list_directory() must not disclose metadata of targets outside workspace."""

    def test_skips_escaping_file_symlink(self, tmp_path: Path) -> None:
        ws = tmp_path / "ws"
        ws.mkdir()
        outside = tmp_path / "outside"
        outside.mkdir()
        secret = outside / "secret.txt"
        secret.write_text("TOP_SECRET")

        (ws / "ok.txt").write_text("ok")
        (ws / "leak.txt").symlink_to(secret)

        names = {e["name"] for e in list_directory(ws, ws)}
        assert names == {"ok.txt"}

    def test_skips_escaping_directory_symlink(self, tmp_path: Path) -> None:
        ws = tmp_path / "ws"
        ws.mkdir()
        ext = tmp_path / "ext_dir"
        ext.mkdir()
        (ext / "private.key").write_text("PRIVATE")

        (ws / "ok.txt").write_text("ok")
        (ws / "ext_link").symlink_to(ext)

        names = {e["name"] for e in list_directory(ws, ws)}
        assert names == {"ok.txt"}

    def test_skips_sibling_prefix_symlink(self, tmp_path: Path) -> None:
        ws = tmp_path / "ws"
        ws.mkdir()
        sibling = tmp_path / "ws-secret"
        sibling.mkdir()
        (sibling / "key.txt").write_text("SIBLING")

        (ws / "ok.txt").write_text("ok")
        (ws / "sib.txt").symlink_to(sibling / "key.txt")

        names = {e["name"] for e in list_directory(ws, ws)}
        assert names == {"ok.txt"}

    def test_skips_chained_and_relative_escaping_symlinks(self, tmp_path: Path) -> None:
        ws = tmp_path / "ws"
        ws.mkdir()
        outside = tmp_path / "outside"
        outside.mkdir()
        secret = outside / "secret.txt"
        secret.write_text("SECRET")

        (ws / "ok.txt").write_text("ok")
        (ws / "hop").symlink_to(secret)
        (ws / "chain.txt").symlink_to(ws / "hop")
        (ws / "rel.txt").symlink_to(Path("..") / "outside" / "secret.txt")

        names = {e["name"] for e in list_directory(ws, ws)}
        assert names == {"ok.txt"}

    def test_skips_hidden_escaping_symlink_when_show_hidden(
        self, tmp_path: Path
    ) -> None:
        ws = tmp_path / "ws"
        ws.mkdir()
        outside = tmp_path / "outside"
        outside.mkdir()
        secret = outside / "secret.txt"
        secret.write_text("SECRET")

        (ws / ".visible_hidden").write_text("ok")
        (ws / ".leak_hidden").symlink_to(secret)

        names = {e["name"] for e in list_directory(ws, ws, show_hidden=True)}
        assert names == {".visible_hidden"}

    def test_keeps_in_workspace_symlinks(self, tmp_path: Path) -> None:
        ws = tmp_path / "ws"
        ws.mkdir()
        (ws / "real.txt").write_text("hello")
        sub = ws / "subdir"
        sub.mkdir()
        (ws / "link.txt").symlink_to(ws / "real.txt")
        (ws / "rel_link.txt").symlink_to("real.txt")
        (ws / "dir_link").symlink_to(sub)

        entries = {e["name"]: e for e in list_directory(ws, ws)}
        assert set(entries) == {
            "real.txt",
            "subdir",
            "link.txt",
            "rel_link.txt",
            "dir_link",
        }
        assert entries["link.txt"]["type"] == "file"
        assert entries["link.txt"]["path"] == "link.txt"
        assert entries["dir_link"]["type"] == "directory"
        assert entries["dir_link"]["path"] == "dir_link"

    def test_rejects_escaping_target_directory(self, tmp_path: Path) -> None:
        ws = tmp_path / "ws"
        ws.mkdir()
        ext = tmp_path / "ext_dir"
        ext.mkdir()
        (ext / "private.key").write_text("PRIVATE")
        (ws / "ext_link").symlink_to(ext)

        with pytest.raises(ValueError, match="escapes workspace"):
            list_directory(ws / "ext_link", ws)

    def test_rejects_looping_target_directory(self, tmp_path: Path) -> None:
        ws = tmp_path / "ws"
        ws.mkdir()
        (ws / "a").symlink_to(ws / "b")
        (ws / "b").symlink_to(ws / "a")

        with pytest.raises(ValueError, match="cannot be resolved"):
            list_directory(ws / "a", ws)

    def test_symlinked_workspace_with_resolved_path(self, tmp_path: Path) -> None:
        real_ws = tmp_path / "real_ws"
        real_ws.mkdir()
        (real_ws / "hello.txt").write_text("hello")
        ws_link = tmp_path / "ws_link"
        ws_link.symlink_to(real_ws)

        wf = WorkspaceFile(real_ws.resolve() / "hello.txt", ws_link)
        assert wf.relative_path == "hello.txt"

        entries = list_directory(real_ws.resolve(), ws_link)
        assert [e["name"] for e in entries] == ["hello.txt"]
        assert entries[0]["path"] == "hello.txt"


class TestNonRegularFiles:
    """FIFOs and Unix sockets must not be reported as regular files or hang."""

    @pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="mkfifo not available")
    def test_list_directory_skips_fifo_and_symlink_to_fifo(
        self, tmp_path: Path
    ) -> None:
        ws = tmp_path / "ws"
        ws.mkdir()
        (ws / "ok.txt").write_text("ok")
        fifo = ws / "pipe"
        os.mkfifo(fifo)
        os.mkfifo(ws / "pipe.txt")
        if hasattr(os, "symlink"):
            try:
                (ws / "pipe_link").symlink_to(fifo)
            except OSError:
                pass

        names = {e["name"] for e in list_directory(ws, ws)}
        assert names == {"ok.txt"}

    @pytest.mark.skipif(not hasattr(socket, "AF_UNIX"), reason="AF_UNIX not available")
    def test_list_directory_skips_unix_socket(self, tmp_path: Path) -> None:
        ws = tmp_path / "ws"
        ws.mkdir()
        (ws / "ok.txt").write_text("ok")
        sock = _make_unix_socket(ws / "agent.sock")
        try:
            names = {e["name"] for e in list_directory(ws, ws)}
            assert names == {"ok.txt"}
        finally:
            sock.close()

    @pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="mkfifo not available")
    def test_to_dict_rejects_fifo(self, tmp_path: Path) -> None:
        fifo = tmp_path / "pipe"
        os.mkfifo(fifo)
        with pytest.raises(ValueError, match="neither a regular file nor a directory"):
            WorkspaceFile(fifo, tmp_path).to_dict()

    @pytest.mark.skipif(not hasattr(socket, "AF_UNIX"), reason="AF_UNIX not available")
    def test_to_dict_rejects_unix_socket(self, tmp_path: Path) -> None:
        sock_path = tmp_path / "agent.sock"
        sock = _make_unix_socket(sock_path)
        try:
            with pytest.raises(
                ValueError, match="neither a regular file nor a directory"
            ):
                WorkspaceFile(sock_path, tmp_path).to_dict()
        finally:
            sock.close()

    @pytest.mark.skipif(
        not hasattr(os, "mkfifo") or not hasattr(signal, "SIGALRM"),
        reason="mkfifo/SIGALRM not available",
    )
    def test_is_text_fifo_does_not_hang_and_returns_false(self, tmp_path: Path) -> None:
        fifo = tmp_path / "pipe"
        os.mkfifo(fifo)
        fifo_txt = tmp_path / "pipe.txt"
        os.mkfifo(fifo_txt)

        def _on_alarm(_signum: int, _frame: object) -> None:
            raise _HangTimeout("WorkspaceFile.is_text hung on FIFO")

        old_handler = signal.signal(signal.SIGALRM, _on_alarm)
        signal.alarm(2)
        try:
            assert WorkspaceFile(fifo, tmp_path).is_text is False
            assert WorkspaceFile(fifo_txt, tmp_path).is_text is False
        finally:
            signal.alarm(0)
            signal.signal(signal.SIGALRM, old_handler)

    def test_is_text_directory_and_missing_return_false(self, tmp_path: Path) -> None:
        subdir = tmp_path / "dir.txt"
        subdir.mkdir()
        assert WorkspaceFile(subdir, tmp_path).is_text is False
        assert WorkspaceFile(tmp_path / "missing.txt", tmp_path).is_text is False


@pytest.mark.usefixtures("requires_symlinks")
def test_browse_workspace_api_hides_escaping_symlinks_and_special_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    secret = outside / "secret.txt"
    secret.write_text("SECRET_CONTENT")

    (ws / "hello.txt").write_text("hello")
    (ws / "in_link.txt").symlink_to(ws / "hello.txt")
    (ws / "leak.txt").symlink_to(secret)
    if hasattr(os, "mkfifo"):
        os.mkfifo(ws / "pipe")

    conv_id = f"ws-hardening-{uuid4().hex[:8]}"
    conv_dir = tmp_path / "logs" / conv_id
    conv_dir.mkdir(parents=True)
    att_dir = conv_dir / "attachments"
    att_dir.mkdir()
    (att_dir / "ok.txt").write_text("ok")
    (att_dir / "att_leak.txt").symlink_to(secret)
    if hasattr(os, "mkfifo"):
        os.mkfifo(att_dir / "att_pipe")

    class _FakeManager:
        logdir = conv_dir
        workspace = ws

    monkeypatch.setenv("GPTME_SERVER_TOKEN", "test-hardening-token")
    app = flask.Flask(__name__)
    app.register_blueprint(workspace_api)
    app.config["TESTING"] = True
    client = app.test_client()
    headers = {"Authorization": "Bearer test-hardening-token"}

    with patch(
        "gptme.server.workspace_api.LogManager.load", return_value=_FakeManager()
    ):
        r_ws = client.get(f"/api/v2/conversations/{conv_id}/workspace", headers=headers)
        r_att = client.get(
            f"/api/v2/conversations/{conv_id}/workspace?root=attachments",
            headers=headers,
        )

    assert r_ws.status_code == 200
    assert {e["name"] for e in r_ws.get_json()} == {"hello.txt", "in_link.txt"}
    assert r_att.status_code == 200
    assert {e["name"] for e in r_att.get_json()} == {"ok.txt"}
