"""Hardening tests for the artifact registry API (symlinks, loops, special files).

Covers escaping symlinks in ``attachments/``, descriptor paths that point
outside the conversation, symlink-loop workspace/logdir roots, non-regular
files, unreadable attachment directories, and malformed descriptors.
"""

import json
import os
import sys
from pathlib import Path
from typing import cast
from uuid import uuid4

import pytest

pytest.importorskip(
    "flask", reason="flask not installed, install server extras (-E server)"
)

from flask.testing import FlaskClient  # fmt: skip

from gptme.dirs import get_logs_dir  # fmt: skip
from gptme.logmanager import LogManager  # fmt: skip
from gptme.message import Message, MessageMetadata  # fmt: skip
from gptme.server.artifacts_api import derive_artifacts  # fmt: skip

pytestmark = [pytest.mark.timeout(10)]

IS_ROOT = hasattr(os, "geteuid") and os.geteuid() == 0
HAS_MKFIFO = hasattr(os, "mkfifo")


def _manager(logdir: Path, messages: list[Message] | None = None) -> LogManager:
    return LogManager(log=messages or [], logdir=logdir, lock=False)


def _titles(arts) -> list[str]:
    return sorted(a.title for a in arts)


def _save_msg(path: str) -> Message:
    return Message("assistant", "```" + "save " + path + "\nx\n" + "```" + "\n")


def _conv_dir(name_prefix: str = "test-artifacts-hard") -> tuple[str, Path]:
    name = f"{name_prefix}-{uuid4().hex[:8]}"
    logdir = get_logs_dir() / name
    logdir.mkdir(parents=True, exist_ok=True)
    (logdir / "conversation.jsonl").write_text(
        json.dumps(
            {"role": "user", "content": "hi", "timestamp": "2026-12-24T10:00:00"}
        )
        + "\n"
    )
    return name, logdir


def _write_meta(logdir: Path, meta: dict) -> None:
    (logdir / "conversation.jsonl").write_text(
        json.dumps(
            {
                "role": "system",
                "content": "x",
                "timestamp": "2026-12-24T10:00:00",
                "metadata": meta,
            }
        )
        + "\n"
    )


@pytest.fixture
def outside(tmp_path_factory) -> Path:
    out = tmp_path_factory.mktemp("outside")
    (out / "secret.txt").write_text("TOP_SECRET_OUTSIDE" * 4)
    return out


class TestAttachmentSymlinks:
    def test_attachments_dir_symlink_outside_logdir_not_listed(
        self, tmp_path, outside, requires_symlinks
    ):
        (tmp_path / "attachments").symlink_to(outside)
        assert derive_artifacts(_manager(tmp_path)) == []

    def test_attachment_file_symlink_outside_not_listed(
        self, tmp_path, outside, requires_symlinks
    ):
        att = tmp_path / "attachments"
        att.mkdir()
        (att / "ok.txt").write_text("ok")
        (att / "leak.txt").symlink_to(outside / "secret.txt")
        assert _titles(derive_artifacts(_manager(tmp_path))) == ["ok.txt"]

    def test_attachment_file_symlink_to_workspace_not_listed(
        self, tmp_path, requires_symlinks
    ):
        ws = tmp_path / "real_ws"
        ws.mkdir()
        (ws / "w.txt").write_text("w")
        att = tmp_path / "attachments"
        att.mkdir()
        (att / "tow.txt").symlink_to(ws / "w.txt")
        assert derive_artifacts(_manager(tmp_path)) == []

    def test_internal_attachment_symlink_still_listed(
        self, tmp_path, requires_symlinks
    ):
        att = tmp_path / "attachments"
        att.mkdir()
        (att / "real.txt").write_text("ok")
        (att / "alias.txt").symlink_to("real.txt")
        arts = derive_artifacts(_manager(tmp_path))
        assert _titles(arts) == ["alias.txt", "real.txt"]
        assert {a.size for a in arts} == {2}

    def test_symlinked_logdir_still_lists_attachments(
        self, tmp_path, requires_symlinks
    ):
        real = tmp_path / "real_logs" / "conv"
        (real / "attachments").mkdir(parents=True)
        (real / "attachments" / "a.txt").write_text("a")
        link = tmp_path / "link_logs"
        link.symlink_to(tmp_path / "real_logs")
        arts = derive_artifacts(_manager(link / "conv"))
        assert _titles(arts) == ["a.txt"]
        assert arts[0].size == 1

    def test_symlinked_attachments_dir_inside_logdir_still_listed(
        self, tmp_path, requires_symlinks
    ):
        other = tmp_path / "other"
        other.mkdir()
        (other / "o.txt").write_text("o")
        (tmp_path / "attachments").symlink_to(other)
        assert _titles(derive_artifacts(_manager(tmp_path))) == ["o.txt"]

    def test_symlink_loop_inside_attachments_skipped(self, tmp_path, requires_symlinks):
        att = tmp_path / "attachments"
        att.mkdir()
        (att / "ok.txt").write_text("ok")
        (att / "l1").symlink_to(att / "l2")
        (att / "l2").symlink_to(att / "l1")
        (att / "self").symlink_to("self")
        assert _titles(derive_artifacts(_manager(tmp_path))) == ["ok.txt"]

    def test_attachments_dir_symlink_loop_skipped(self, tmp_path, requires_symlinks):
        (tmp_path / "attachments").symlink_to(tmp_path / "attachments")
        assert derive_artifacts(_manager(tmp_path)) == []

    def test_dangling_and_regular_file_attachments(self, tmp_path, requires_symlinks):
        (tmp_path / "attachments").symlink_to(tmp_path / "missing")
        assert derive_artifacts(_manager(tmp_path)) == []
        other = tmp_path / "other"
        other.mkdir()
        (other / "attachments").write_text("not a dir")
        assert derive_artifacts(_manager(other)) == []

    @pytest.mark.skipif(not HAS_MKFIFO, reason="mkfifo not available")
    def test_fifo_in_attachments_not_listed(self, tmp_path):
        att = tmp_path / "attachments"
        att.mkdir()
        (att / "ok.txt").write_text("ok")
        os.mkfifo(att / "pipe")
        assert _titles(derive_artifacts(_manager(tmp_path))) == ["ok.txt"]

    @pytest.mark.skipif(
        sys.platform != "linux", reason="needs a filesystem that allows any bytes"
    )
    def test_attachment_name_that_is_not_utf8_is_skipped(self, tmp_path):
        att = tmp_path / "attachments"
        att.mkdir()
        (att / "ok.txt").write_text("ok")
        (att / os.fsdecode(b"caf\xe9.txt")).write_text("latin-1 name")
        assert _titles(derive_artifacts(_manager(tmp_path))) == ["ok.txt"]

    @pytest.mark.skipif(IS_ROOT or os.name == "nt", reason="needs POSIX permissions")
    def test_unreadable_attachments_dir_does_not_raise(self, tmp_path):
        att = tmp_path / "attachments"
        att.mkdir()
        (att / "a.txt").write_text("a")
        os.chmod(att, 0)
        try:
            assert derive_artifacts(_manager(tmp_path)) == []
        finally:
            os.chmod(att, 0o755)

    @pytest.mark.skipif(IS_ROOT or os.name == "nt", reason="needs POSIX permissions")
    def test_unsearchable_attachments_dir_does_not_raise(self, tmp_path):
        att = tmp_path / "attachments"
        att.mkdir()
        (att / "a.txt").write_text("a")
        os.chmod(att, 0o400)
        try:
            assert derive_artifacts(_manager(tmp_path)) == []
        finally:
            os.chmod(att, 0o755)


class TestWorkspaceArtifacts:
    def test_workspace_symlink_loop_does_not_raise(self, tmp_path, requires_symlinks):
        (tmp_path / "workspace").symlink_to(tmp_path / "wl")
        (tmp_path / "wl").symlink_to(tmp_path / "workspace")
        (tmp_path / "attachments").mkdir()
        (tmp_path / "attachments" / "a.txt").write_text("a")
        # RuntimeError (<3.13) / OSError(ELOOP) (3.13+) must not escape.
        assert _titles(derive_artifacts(_manager(tmp_path))) == ["a.txt"]

    def test_tool_write_to_a_looping_symlink_does_not_raise(
        self, tmp_path, requires_symlinks
    ):
        ws = tmp_path / "workspace"
        ws.mkdir()
        (ws / "l1").symlink_to(ws / "l2")
        (ws / "l2").symlink_to(ws / "l1")
        (ws / "ok.txt").write_text("ok")
        msgs = [_save_msg("l1"), _save_msg("ok.txt")]
        assert "ok.txt" in _titles(derive_artifacts(_manager(tmp_path, msgs)))

    def test_tool_write_escaping_symlink_not_listed(
        self, tmp_path, outside, requires_symlinks
    ):
        ws = tmp_path / "workspace"
        ws.mkdir()
        (ws / "esc.txt").symlink_to(outside / "secret.txt")
        assert derive_artifacts(_manager(tmp_path, [_save_msg("esc.txt")])) == []

    def test_symlinked_workspace_root_still_lists_tool_writes(
        self, tmp_path, requires_symlinks
    ):
        ws = tmp_path / "real_ws"
        ws.mkdir()
        (ws / "hello.txt").write_text("hello")
        logdir = tmp_path / "conv"
        logdir.mkdir()
        (logdir / "workspace").symlink_to(ws)
        arts = derive_artifacts(_manager(logdir, [_save_msg("hello.txt")]))
        assert _titles(arts) == ["hello.txt"]
        assert arts[0].size == 5

    @pytest.mark.skipif(not HAS_MKFIFO, reason="mkfifo not available")
    def test_tool_write_fifo_not_listed(self, tmp_path):
        ws = tmp_path / "workspace"
        ws.mkdir()
        os.mkfifo(ws / "p.fifo")
        assert derive_artifacts(_manager(tmp_path, [_save_msg("p.fifo")])) == []

    def test_tool_write_directory_not_listed(self, tmp_path):
        ws = tmp_path / "workspace"
        (ws / "dd").mkdir(parents=True)
        assert derive_artifacts(_manager(tmp_path, [_save_msg("dd")])) == []

    def test_tool_write_text_that_cannot_be_encoded(self, tmp_path):
        patch = "<<<<<<< ORIGINAL\nold\n=======\n\ud800\n>>>>>>> UPDATED"
        msgs = [
            _save_msg("caf\udce9.txt"),
            Message("assistant", f"```patch p.txt\n{patch}\n```\n"),
        ]
        arts = derive_artifacts(_manager(tmp_path, msgs))
        assert [(a.title, a.diff) for a in arts] == [("p.txt", None)]

    def test_tool_write_missing_file_still_listed(self, tmp_path):
        arts = derive_artifacts(_manager(tmp_path, [_save_msg("gone.txt")]))
        assert _titles(arts) == ["gone.txt"]
        assert arts[0].size is None


def _desc(**kwargs) -> Message:
    return Message(
        "system", "x", metadata=cast(MessageMetadata, {"artifacts": [kwargs]})
    )


class TestDescriptorPaths:
    def test_absolute_descriptor_outside_has_no_size(self, tmp_path, outside):
        for source_type in ("workspace", "attachment"):
            msg = _desc(source_type=source_type, path=str(outside / "secret.txt"))
            arts = derive_artifacts(_manager(tmp_path, [msg]))
            assert len(arts) == 1
            assert arts[0].size is None

    def test_attachment_descriptor_traversal_has_no_size(self, tmp_path):
        logdir = tmp_path / "conv"
        logdir.mkdir()
        (tmp_path / "secret.txt").write_text("secret")
        msg = _desc(source_type="attachment", path="../secret.txt")
        arts = derive_artifacts(_manager(logdir, [msg]))
        assert len(arts) == 1
        assert arts[0].size is None

    def test_attachment_descriptor_symlink_escape_has_no_size(
        self, tmp_path, outside, requires_symlinks
    ):
        att = tmp_path / "attachments"
        att.mkdir()
        (att / "leak.txt").symlink_to(outside / "secret.txt")
        msg = _desc(source_type="attachment", path="attachments/leak.txt")
        arts = derive_artifacts(_manager(tmp_path, [msg]))
        assert len(arts) == 1
        assert arts[0].size is None

    def test_relative_workspace_descriptor_resolved_against_workspace(self, tmp_path):
        ws = tmp_path / "workspace"
        ws.mkdir()
        (ws / "data.csv").write_text("a,b\n")
        msg = _desc(source_type="workspace", path="data.csv")
        arts = derive_artifacts(_manager(tmp_path, [msg]))
        assert arts[0].size == 4

    def test_relative_workspace_descriptor_does_not_stat_cwd(
        self, tmp_path, monkeypatch
    ):
        cwd = tmp_path / "server_cwd"
        cwd.mkdir()
        (cwd / "cwd_only.txt").write_text("server cwd file")
        monkeypatch.chdir(cwd)
        logdir = tmp_path / "conv"
        (logdir / "workspace").mkdir(parents=True)
        msg = _desc(source_type="workspace", path="cwd_only.txt")
        arts = derive_artifacts(_manager(logdir, [msg]))
        assert len(arts) == 1
        assert arts[0].size is None

    def test_absolute_descriptor_inside_workspace_keeps_size(self, tmp_path):
        # Python plot artifacts declare absolute paths inside the workspace.
        ws = tmp_path / "workspace"
        ws.mkdir()
        (ws / "plot.png").write_bytes(b"12345")
        msg = _desc(source_type="attachment", path=str(ws / "plot.png"))
        arts = derive_artifacts(_manager(tmp_path, [msg]))
        assert arts[0].size == 5

    def test_relative_attachment_descriptor_keeps_size(self, tmp_path):
        att = tmp_path / "attachments"
        att.mkdir()
        (att / "plot.png").write_bytes(b"\x89PNG")
        msg = _desc(source_type="attachment", path="attachments/plot.png")
        arts = derive_artifacts(_manager(tmp_path, [msg]))
        assert arts[0].size == 4

    @pytest.mark.skipif(not HAS_MKFIFO, reason="mkfifo not available")
    def test_descriptor_fifo_has_no_size(self, tmp_path):
        ws = tmp_path / "workspace"
        ws.mkdir()
        os.mkfifo(ws / "p.fifo")
        msg = _desc(source_type="workspace", path=str(ws / "p.fifo"))
        arts = derive_artifacts(_manager(tmp_path, [msg]))
        assert len(arts) == 1
        assert arts[0].size is None


class TestMalformedDescriptors:
    @pytest.mark.parametrize(
        "bad",
        [
            {"source_type": "attachment", "path": 123},
            {"source_type": "attachment", "path": ["a"]},
            {"source_type": "attachment", "path": {"a": 1}},
            {"source_type": "attachment", "path": True},
            {"source_type": "workspace", "path": "a\x00b"},
            {"source_type": "workspace", "path": "\ud800"},
            {"source_type": "external", "url": 123},
            {"source_type": "external", "url": ["x"]},
            {"source_type": "inline", "title": ["a"]},
            {"source_type": "attachment", "path": "a.txt", "kind": ["image"]},
            {"source_type": "attachment", "path": "a.txt", "mime_type": 5},
            {"source_type": "attachment", "path": "a.txt", "title": {"a": 1}},
            {"source_type": "attachment", "path": "a.txt", "tool": ["x"]},
            {"source_type": ["inline"]},
            {"source_type": {"a": 1}},
            {"source_type": "external", "url": "\ud800"},
            {"source_type": "inline", "title": "\ud800"},
        ],
    )
    def test_malformed_descriptor_skipped_good_one_kept(self, tmp_path, bad):
        msg = Message(
            "system",
            "x",
            metadata={"artifacts": [bad, {"source_type": "inline", "title": "good"}]},
        )
        assert _titles(derive_artifacts(_manager(tmp_path, [msg]))) == ["good"]

    @pytest.mark.parametrize(
        "desc",
        [
            {"source_type": "external", "url": "http://["},
            {"source_type": "inline", "title": "//[TODO] notes"},
        ],
    )
    def test_url_like_text_that_cannot_be_parsed_is_kept(self, tmp_path, desc):
        arts = derive_artifacts(_manager(tmp_path, [_desc(**desc)]))
        assert len(arts) == 1
        assert arts[0].mime_type is None

    def test_diff_that_cannot_be_encoded_is_dropped(self, tmp_path):
        msg = _desc(source_type="inline", title="t", diff="\ud800")
        arts = derive_artifacts(_manager(tmp_path, [msg]))
        assert [(a.title, a.diff) for a in arts] == [("t", None)]

    def test_empty_unused_path_keeps_the_artifact(self, tmp_path):
        desc = {"source_type": "external", "url": "https://example.com/r.png"}
        arts = derive_artifacts(_manager(tmp_path, [_desc(**desc, path="")]))
        assert _titles(arts) == ["https://example.com/r.png"]


class TestArtifactRoutesHardening:
    def test_malformed_descriptor_route_returns_200(self, client: FlaskClient):
        name, logdir = _conv_dir()
        _write_meta(logdir, {"artifacts": [{"source_type": "attachment", "path": 123}]})
        resp = client.get(f"/api/v2/conversations/{name}/artifacts")
        assert resp.status_code == 200
        assert resp.get_json() == {"artifacts": []}

    def test_escaping_attachment_symlink_route(
        self, client: FlaskClient, outside, requires_symlinks
    ):
        name, logdir = _conv_dir()
        att = logdir / "attachments"
        att.mkdir(exist_ok=True)
        (att / "ok.txt").write_text("ok")
        (att / "leak.txt").symlink_to(outside / "secret.txt")
        resp = client.get(f"/api/v2/conversations/{name}/artifacts")
        assert resp.status_code == 200
        titles = [a["title"] for a in resp.get_json()["artifacts"]]
        assert titles == ["ok.txt"]
        assert b"TOP_SECRET" not in resp.data
