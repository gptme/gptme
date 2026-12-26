"""A fork keeps its own files when the source's workspace is in its log folder."""

import os
from pathlib import Path

import pytest

pytest.importorskip("flask")

from gptme.config import ChatConfig
from gptme.dirs import get_logs_dir
from gptme.logmanager.fork import copy_workspace_for_fork

_SRC = "fork-workspace-src"


def _create(client, **chat):
    r = client.put(
        f"/api/v2/conversations/{_SRC}",
        json={
            "config": {"chat": chat},
            "messages": [{"role": "user", "content": "hello"}],
        },
    )
    assert r.status_code == 200, r.get_json()


def _fork(client) -> Path:
    r = client.post(f"/api/v2/conversations/{_SRC}/fork?after_message=0")
    assert r.status_code == 200, r.get_json()
    return get_logs_dir() / r.get_json()["conversation_id"]


def test_fork_survives_deleting_its_source(client):
    _create(client)
    source_file = get_logs_dir() / _SRC / "workspace" / "sub" / "report.txt"
    source_file.parent.mkdir()
    source_file.write_text("work")

    fork = _fork(client)
    fork_file = fork / "workspace" / "sub" / "report.txt"
    assert not (fork / "workspace").is_symlink()
    assert ChatConfig.from_logdir(fork).workspace == (fork / "workspace").resolve()

    fork_file.write_text("changed in fork")
    assert source_file.read_text() == "work"

    assert client.delete(f"/api/v2/conversations/{_SRC}").status_code == 200
    assert fork_file.read_text() == "changed in fork"
    r = client.get(f"/api/v2/conversations/{fork.name}/workspace")
    assert r.status_code == 200
    assert [f["name"] for f in r.get_json()] == ["sub"]


@pytest.mark.parametrize("subdir", ["proj", "projects/sub"])
def test_fork_copies_any_workspace_in_the_log_folder(client, subdir):
    _create(client)
    workspace = get_logs_dir() / _SRC / subdir
    workspace.mkdir(parents=True)
    (workspace / "report.txt").write_text("work")
    r = client.patch(
        f"/api/v2/conversations/{_SRC}/config",
        json={"chat": {"workspace": str(workspace)}},
    )
    assert r.status_code == 200, r.get_json()

    fork = _fork(client)
    assert client.delete(f"/api/v2/conversations/{_SRC}").status_code == 200

    assert ChatConfig.from_logdir(fork).workspace == (fork / subdir).resolve()
    assert (fork / subdir / "report.txt").read_text() == "work"


def test_fork_uses_its_own_log_folder_as_workspace(tmp_path):
    source, dest = tmp_path / "source", tmp_path / "dest"
    for logdir in (source, dest):
        logdir.mkdir()
        (logdir / "conversation.jsonl").write_text(logdir.name)

    assert copy_workspace_for_fork(source, source, dest) == dest.resolve()
    assert (dest / "conversation.jsonl").read_text() == "dest"


def test_fork_shares_an_external_workspace(client, tmp_path):
    project = tmp_path / "project"
    project.mkdir()
    _create(client, workspace=str(project))

    fork = _fork(client)

    assert ChatConfig.from_logdir(fork).workspace == project.resolve()


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="needs FIFOs")
def test_fork_keeps_workspace_symlinks_and_skips_fifos(client, tmp_path):
    outside = tmp_path / "outside.txt"
    outside.write_text("outside")
    _create(client)
    workspace = get_logs_dir() / _SRC / "workspace"
    (workspace / "link").symlink_to(outside)
    (workspace / "dangling").symlink_to("nowhere")
    os.mkfifo(workspace / "pipe")

    copy = _fork(client) / "workspace"

    assert (copy / "link").is_symlink()
    assert (copy / "dangling").is_symlink()
    assert not (copy / "pipe").exists()


def test_fork_does_not_link_to_a_missing_source_workspace(client):
    _create(client)
    (get_logs_dir() / _SRC / "workspace").rmdir()

    fork = _fork(client)

    assert (fork / "workspace").is_dir()
    assert not (fork / "workspace").is_symlink()
