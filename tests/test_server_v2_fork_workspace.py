"""A fork keeps its own files when the source's workspace is in its log folder."""

import errno
import os
import shutil
from dataclasses import replace
from pathlib import Path

import pytest

pytest.importorskip("flask")

from gptme.config import ChatConfig
from gptme.dirs import get_logs_dir
from gptme.logmanager import LogManager, delete_conversation
from gptme.logmanager import fork as fork_module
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


def _fork(client, after_message=0) -> Path:
    r = client.post(f"/api/v2/conversations/{_SRC}/fork?after_message={after_message}")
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


def test_forked_messages_point_at_the_copied_files(client):
    _create(client)
    workspace = get_logs_dir() / _SRC / "workspace"
    (workspace / "report.txt").write_text("work")
    r = client.post(
        f"/api/v2/conversations/{_SRC}",
        json={"role": "user", "content": "read this", "files": ["report.txt"]},
    )
    assert r.status_code == 200, r.get_json()

    messages = LogManager.load(_SRC, lock=False).log.messages
    fork = _fork(client, after_message=len(messages) - 1)
    assert client.delete(f"/api/v2/conversations/{_SRC}").status_code == 200

    message = LogManager.load(fork, lock=False).log.messages[-1]
    copy = (fork / "workspace" / "report.txt").resolve()
    assert message.files == [copy]
    assert copy.read_text() == "work"
    assert list(message.file_hashes) == [str(copy)]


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


def test_fork_links_into_the_workspace_point_at_the_copy(client, tmp_path):
    _create(client)
    workspace = get_logs_dir() / _SRC / "workspace"
    (workspace / "data").mkdir()
    (workspace / "data" / "a.txt").write_text("work")
    (workspace / "absolute").symlink_to(workspace / "data")
    (workspace / "resolved").symlink_to(workspace.resolve() / "data" / "a.txt")
    (workspace / "relative").symlink_to("data")
    (workspace / "outside").symlink_to(tmp_path)
    beside = f"{workspace}/../config.toml"
    (workspace / "beside").symlink_to(beside)

    copy = _fork(client) / "workspace"
    assert client.delete(f"/api/v2/conversations/{_SRC}").status_code == 200

    assert (copy / "absolute" / "a.txt").read_text() == "work"
    assert (copy / "resolved").read_text() == "work"
    assert (copy / "relative" / "a.txt").read_text() == "work"
    assert os.readlink(copy / "outside") == str(tmp_path)
    assert os.readlink(copy / "beside") == beside


@pytest.mark.skipif(
    not hasattr(os, "geteuid") or os.geteuid() == 0, reason="root reads everything"
)
def test_fork_skips_unreadable_files(client):
    _create(client)
    workspace = get_logs_dir() / _SRC / "workspace"
    (workspace / "readable").write_text("work")
    (workspace / "secret").write_text("x")
    (workspace / "secret").chmod(0)
    (workspace / "closed").mkdir()
    (workspace / "closed").chmod(0)
    try:
        copy = _fork(client) / "workspace"
    finally:
        (workspace / "closed").chmod(0o700)

    assert [p.name for p in copy.iterdir()] == ["readable"]


@pytest.mark.skipif(
    not hasattr(os, "geteuid") or os.geteuid() == 0,
    reason="root ignores read-only folders",
)
def test_fork_of_a_read_only_folder_can_be_relinked_and_deleted(client):
    _create(client)
    workspace = get_logs_dir() / _SRC / "workspace"
    folder = workspace / "read-only"
    folder.mkdir()
    (workspace / "a.txt").write_text("work")
    (folder / "link").symlink_to(workspace / "a.txt")
    folder.chmod(0o555)
    try:
        fork = _fork(client)
    finally:
        folder.chmod(0o755)

    assert os.readlink(fork / "workspace" / "read-only" / "link") == str(
        (fork / "workspace" / "a.txt").resolve()
    )
    assert client.delete(f"/api/v2/conversations/{fork.name}").status_code == 200
    assert not fork.exists()


@pytest.mark.parametrize("kind", ["file", "folder", "link"])
def test_fork_skips_what_is_deleted_during_the_copy(client, monkeypatch, kind):
    _create(client)
    workspace = get_logs_dir() / _SRC / "workspace"
    (workspace / "kept").write_text("work")
    gone = workspace / "gone"
    if kind == "file":
        gone.write_text("x")
    elif kind == "folder":
        gone.mkdir()
    else:
        gone.symlink_to("kept")
    is_copyable = fork_module._is_copyable

    def delete_after_check(path):
        result = is_copyable(path)
        if path.name == "gone":
            path.rmdir() if kind == "folder" else path.unlink()
        return result

    monkeypatch.setattr(fork_module, "_is_copyable", delete_after_check)

    copy = _fork(client) / "workspace"

    assert [p.name for p in copy.iterdir()] == ["kept"]


def test_other_copy_errors_still_fail(tmp_path, monkeypatch):
    source = tmp_path / "source"
    (source / "workspace").mkdir(parents=True)
    (source / "workspace" / "a.txt").write_text("work")

    def disk_full(*args, **kwargs):
        raise OSError(errno.ENOSPC, "No space left on device")

    monkeypatch.setattr("shutil.copyfile", disk_full)

    with pytest.raises(shutil.Error, match="No space left"):
        copy_workspace_for_fork(source / "workspace", source, tmp_path / "dest")


def _link_like_an_old_fork(fork: Path, target: Path) -> None:
    """Put back what a fork was before it got its own copy: a link."""
    shutil.rmtree(fork / "workspace")
    config = ChatConfig.from_logdir(fork, create_workspace=False)
    replace(config, workspace=target.resolve()).save()
    assert (fork / "workspace").is_symlink()


@pytest.mark.parametrize("subdir", ["workspace", "workspace/sub", "projects/sub"])
@pytest.mark.parametrize("how", ["server", "cli"])
def test_old_fork_keeps_its_files_when_the_source_is_deleted(client, how, subdir):
    _create(client)
    shared = get_logs_dir() / _SRC / subdir
    shared.mkdir(parents=True, exist_ok=True)
    (shared / "report.txt").write_text("work")
    (shared / "link").symlink_to(shared / "report.txt")
    (shared / "nested").mkdir()
    (shared / "nested" / "relative").symlink_to("../report.txt")
    forks = [_fork(client), _fork(client)]
    for fork in forks:
        _link_like_an_old_fork(fork, shared)

    if how == "server":
        assert client.delete(f"/api/v2/conversations/{_SRC}").status_code == 200
    else:
        assert delete_conversation(_SRC)

    assert not (get_logs_dir() / _SRC).exists()
    for fork in forks:
        own = fork / "workspace"
        assert not own.is_symlink()
        assert ChatConfig.from_logdir(fork).workspace == own.resolve()
        assert (own / "report.txt").read_text() == "work"
        assert (own / "link").read_text() == "work"
        assert (own / "nested" / "relative").read_text() == "work"
        assert not list(fork.glob(".workspace-*"))


@pytest.mark.parametrize("how", ["server", "cli"])
@pytest.mark.parametrize("config_kind", ["unknown-key", "malformed", "wrong-type"])
def test_old_fork_with_invalid_config_keeps_its_files(client, how, config_kind):
    _create(client)
    workspace = get_logs_dir() / _SRC / "workspace"
    (workspace / "report.txt").write_text("work")
    fork = _fork(client)
    _link_like_an_old_fork(fork, workspace)
    config_path = fork / "config.toml"
    if config_kind == "unknown-key":
        config = f'[chat]\nworkspace = "{workspace.as_posix()}"\nfuture_key = 1\n'
    elif config_kind == "malformed":
        config = "[chat\n"
    else:
        config = "[chat]\ntools = 42\n"
    config_path.write_text(config)

    can_save = config_kind == "unknown-key"
    if how == "server":
        assert client.delete(f"/api/v2/conversations/{_SRC}").status_code == (
            200 if can_save else 500
        )
    elif can_save:
        assert delete_conversation(_SRC)
    else:
        with pytest.raises(OSError, match="repair the fork config"):
            delete_conversation(_SRC)

    assert (get_logs_dir() / _SRC).exists() == (not can_save)
    own = fork / "workspace"
    assert own.is_symlink() == (not can_save)
    assert (own / "report.txt").read_text() == "work"
    assert not list(fork.glob(".workspace-*"))
    if can_save:
        assert "future_key = 1" in config_path.read_text()
        assert ChatConfig.from_logdir(fork).workspace == own.resolve()
    else:
        assert config_path.read_text() == config


@pytest.mark.parametrize("how", ["server", "cli"])
def test_old_fork_keeps_files_when_source_logdir_is_a_link(client, tmp_path, how):
    _create(client)
    source = get_logs_dir() / _SRC
    workspace = source / "workspace"
    (workspace / "report.txt").write_text("work")
    stored = tmp_path / "stored-source"
    source.rename(stored)
    source.symlink_to(stored, target_is_directory=True)
    fork = _fork(client)
    _link_like_an_old_fork(fork, workspace)
    # Keep the lexical alias: old forks can link through the source symlink.
    (fork / "workspace").unlink()
    (fork / "workspace").symlink_to(workspace, target_is_directory=True)

    if how == "server":
        assert client.delete(f"/api/v2/conversations/{_SRC}").status_code == 200
    else:
        assert delete_conversation(_SRC)

    assert not source.exists()
    assert (stored / "workspace" / "report.txt").read_text() == "work"
    assert (fork / "workspace" / "report.txt").read_text() == "work"
    assert not (fork / "workspace").is_symlink()
    assert ChatConfig.from_logdir(fork).workspace == (fork / "workspace").resolve()


@pytest.mark.parametrize("fails", ["copy", "save"])
def test_source_is_kept_when_an_old_fork_cannot_be_copied(client, monkeypatch, fails):
    _create(client)
    workspace = get_logs_dir() / _SRC / "workspace"
    (workspace / "report.txt").write_text("work")
    fork = _fork(client)
    _link_like_an_old_fork(fork, workspace)

    def denied(*args, **kwargs):
        raise OSError(errno.ENOSPC, "No space left on device")

    if fails == "copy":
        monkeypatch.setattr(fork_module.shutil, "copytree", denied)
    else:
        monkeypatch.setattr(ChatConfig, "save", denied)
    assert client.delete(f"/api/v2/conversations/{_SRC}").status_code == 500

    assert (workspace / "report.txt").read_text() == "work"
    assert (fork / "workspace").resolve() == workspace.resolve()
    assert not list(fork.glob(".workspace-*"))


def test_deleting_a_conversation_leaves_other_workspace_links_alone(client, tmp_path):
    _create(client, workspace=str(tmp_path))
    (tmp_path / "report.txt").write_text("work")
    fork = _fork(client)
    assert client.delete(f"/api/v2/conversations/{_SRC}").status_code == 200
    assert (fork / "workspace").is_symlink()
    assert (fork / "workspace" / "report.txt").read_text() == "work"


def test_deleting_a_conversation_whose_own_workspace_is_a_link(client):
    _create(client)
    workspace = get_logs_dir() / _SRC / "proj"
    workspace.mkdir()
    _link_like_an_old_fork(get_logs_dir() / _SRC, workspace)
    assert client.delete(f"/api/v2/conversations/{_SRC}").status_code == 200
    assert not (get_logs_dir() / _SRC).exists()


def test_old_fork_of_a_workspace_that_is_the_log_folder_keeps_its_files(client):
    _create(client)
    source = get_logs_dir() / _SRC
    (source / "report.txt").write_text("work")
    fork = _fork(client)
    _link_like_an_old_fork(fork, source)
    before = (fork / "conversation.jsonl").read_bytes()
    assert delete_conversation(_SRC)
    assert (fork / "workspace" / "report.txt").read_text() == "work"
    assert (fork / "conversation.jsonl").read_bytes() == before


def test_a_looping_workspace_link_elsewhere_does_not_block_deleting(client):
    _create(client)
    other = get_logs_dir() / "unrelated"
    other.mkdir()
    (other / "workspace").symlink_to("workspace")
    assert client.delete(f"/api/v2/conversations/{_SRC}").status_code == 200
    assert not (get_logs_dir() / _SRC).exists()
    assert (other / "workspace").is_symlink()


@pytest.mark.parametrize("how", ["server", "cli"])
def test_old_fork_whose_config_the_loader_rejects_keeps_its_files(
    client, monkeypatch, how
):
    _create(client)
    workspace = get_logs_dir() / _SRC / "workspace"
    (workspace / "report.txt").write_text("work")
    fork = _fork(client)
    _link_like_an_old_fork(fork, workspace)
    real = ChatConfig.from_logdir.__func__  # type: ignore[attr-defined]

    def rejects_the_fork(cls, path, **kwargs):
        if Path(path) == fork:
            raise ValueError("chat.name must be a string")
        return real(cls, path, **kwargs)

    monkeypatch.setattr(ChatConfig, "from_logdir", classmethod(rejects_the_fork))
    if how == "server":
        assert client.delete(f"/api/v2/conversations/{_SRC}").status_code == 500
    else:
        with pytest.raises(OSError, match="Cannot update workspace"):
            delete_conversation(_SRC)

    assert (get_logs_dir() / _SRC).exists()
    assert (fork / "workspace").is_symlink()
    assert (fork / "workspace" / "report.txt").read_text() == "work"
    assert not list(fork.glob(".workspace-*"))


def test_a_link_that_vanished_leaves_no_copy_folder_behind(client, monkeypatch):
    _create(client)
    workspace = get_logs_dir() / _SRC / "workspace"
    fork = _fork(client)
    _link_like_an_old_fork(fork, workspace)

    def gone(path):
        raise FileNotFoundError(errno.ENOENT, "link removed meanwhile")

    monkeypatch.setattr(fork_module.os, "readlink", gone)
    with pytest.raises(OSError, match="removed meanwhile"):
        fork_module._detach_fork(fork, fork / "workspace", workspace, workspace)
    assert not list(fork.glob(".workspace-*"))
