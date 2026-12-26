"""Serving files of a conversation whose workspace is its own log folder."""

import re
from uuid import uuid4

import pytest

pytest.importorskip("flask", reason="flask not installed; install -E server")

from flask.testing import FlaskClient


class TestServeFileWhenLogdirIsWorkspace:
    """A conversation without a `workspace` link uses its log folder as workspace.

    Regression for gptme/gptme#7370: ordinary files at the top level were
    refused with 404, so images and linked files did not load.
    """

    @pytest.fixture
    def conv(self, client: FlaskClient):
        from gptme.logmanager import LogManager

        convname = f"test-logdir-ws-{uuid4().hex[:8]}"
        resp = client.put(f"/api/v2/conversations/{convname}", json={"prompt": "Test."})
        assert resp.status_code == 200
        logdir = LogManager.load(convname, lock=False).logdir
        link = logdir / "workspace"
        if link.is_symlink():
            link.unlink()
        elif link.is_dir():
            link.rmdir()
        config = logdir / "config.toml"
        config.write_text(
            re.sub(
                r"(?m)^workspace = .*$",
                f"workspace = '{logdir}'",
                config.read_text(),
            )
        )
        assert LogManager.load(convname, lock=False).workspace == logdir.resolve()
        return convname, logdir

    def test_ordinary_files_are_served(self, client: FlaskClient, conv):
        name, logdir = conv
        (logdir / "notes.txt").write_text("hello")
        (logdir / "plot.png").write_bytes(b"\x89PNG\r\n\x1a\n")
        resp = client.get(f"/api/v2/conversations/{name}/files/notes.txt")
        assert resp.status_code == 200 and resp.data == b"hello"
        resp = client.get(f"/api/v2/conversations/{name}/files/plot.png")
        assert resp.status_code == 200 and resp.mimetype == "image/png"

    @pytest.mark.parametrize(
        "rel",
        [
            "config.toml",
            "conversation.jsonl",
            "lossless.jsonl",
            ".lock",
            ".conversation.jsonl.lock",
            "branches/side.jsonl",
        ],
    )
    def test_internal_files_stay_refused(self, client: FlaskClient, conv, rel: str):
        name, logdir = conv
        target = logdir / rel
        target.parent.mkdir(exist_ok=True)
        target.write_text("[mcp]\nsecret = 'x'\n")
        resp = client.get(f"/api/v2/conversations/{name}/files/{rel}")
        assert resp.status_code == 404
        assert b"secret" not in resp.data

    def test_state_names_match_case_insensitively(self, conv):
        """On a case-insensitive filesystem `CONFIG.TOML` is the config file."""
        from gptme.server.workspace_api import _is_logdir_state_file

        _, logdir = conv
        for rel in ["CONFIG.TOML", "Conversation.JSONL", "Branches/x.jsonl"]:
            assert _is_logdir_state_file(logdir.resolve() / rel, logdir), rel
        assert not _is_logdir_state_file(logdir.resolve() / "Notes.txt", logdir)


class TestServeFileWithSeparateWorkspace:
    """The narrow state-file refusal applies only when workspace == logdir."""

    def test_top_level_logdir_file_not_served_when_workspace_escapes(
        self, client: FlaskClient, tmp_path
    ):
        from gptme.logmanager import LogManager

        convname = f"test-sep-ws-{uuid4().hex[:8]}"
        resp = client.put(f"/api/v2/conversations/{convname}", json={"prompt": "Test."})
        assert resp.status_code == 200
        manager = LogManager.load(convname, lock=False)
        logdir, workspace = manager.logdir, manager.workspace
        assert workspace.resolve() != logdir.resolve()
        # A top-level logdir file that is not named state, and a workspace
        # entry of the same name that points outside the workspace.
        (logdir / "extra.json").write_text('{"secret": "x"}')
        outside = tmp_path / "outside.txt"
        outside.write_text("outside")
        (workspace / "extra.json").symlink_to(outside)
        resp = client.get(f"/api/v2/conversations/{convname}/files/extra.json")
        assert resp.status_code == 404
        assert b"secret" not in resp.data
