"""gptme-agent create into a directory the user already made, empty."""

from __future__ import annotations

import errno
import os
import shutil
import subprocess
from typing import TYPE_CHECKING

import pytest
from click.testing import CliRunner

from gptme.agent.cli import main
from gptme.agent.workspace import WorkspaceError, create_workspace_from_template

if TYPE_CHECKING:
    from pathlib import Path


@pytest.fixture(autouse=True)
def _allow_test_git_identity(monkeypatch):
    # Some boxes refuse commits under an identity they don't know.
    monkeypatch.setenv("ALLOW_GIT_IDENTITY", "1")


def _template(root: Path, fork_script: str | None = None) -> Path:
    tpl = root / "tpl"
    tpl.mkdir()
    (tpl / "gptme.toml").write_text('[agent]\nname = "template"\n')
    if fork_script is not None:
        script = tpl / "scripts" / "fork.sh"
        script.parent.mkdir()
        script.write_text(fork_script)
        script.chmod(0o755)
    git = ["git", "-C", str(tpl), "-c", "user.name=t", "-c", "user.email=t@example.com"]
    for args in (["init", "-q", "-b", "master"], ["add", "."], ["commit", "-qm", "x"]):
        subprocess.run([*git, *args], check=True)
    return tpl


def _create(tpl: Path, dest: Path, fork_command: str | None = None) -> Path:
    return create_workspace_from_template(
        path=dest,
        agent_name="bob",
        template_repo=str(tpl),
        template_branch="master",
        fork_command=fork_command,
    )


def test_create_workspace_accepts_empty_directory(tmp_path: Path):
    tpl, dest = _template(tmp_path), tmp_path / "agent"
    dest.mkdir()
    _create(tpl, dest)
    assert (dest / "gptme.toml").exists()
    assert (dest / ".git").is_dir()


def test_the_empty_directory_is_kept_not_replaced(tmp_path: Path):
    """A shell that did ``cd agent`` must still be standing in the workspace."""
    tpl, dest = _template(tmp_path), tmp_path / "agent"
    dest.mkdir()
    inode = dest.stat().st_ino
    _create(tpl, dest)
    assert dest.stat().st_ino == inode


@pytest.mark.slow
@pytest.mark.parametrize("existing", [False, True])
@pytest.mark.parametrize(
    "setup",
    [
        'mkdir "$1" && cp gptme.toml "$1/"',
        'cp -r . "$1"',
        'git clone . "$1"',
        'mkdir "$1" && cp gptme.toml "$1/" && mkdir "$1/data" '
        '&& ln -s data "$1/link" && ln -s ../gptme.toml "$1/data/config"',
    ],
)
def test_create_workspace_with_fork_script(tmp_path: Path, existing: bool, setup: str):
    tpl = _template(tmp_path, f'#!/bin/sh\nset -e\n[ ! -e "$1" ]\n{setup}\n')
    dest = tmp_path / "agent"
    if existing:
        dest.mkdir()
    # The script gets an absent destination with an existing parent in both modes.
    _create(tpl, dest, fork_command="./scripts/fork.sh {path} {name}")
    assert (dest / "gptme.toml").exists()
    if "ln -s" in setup:
        assert (dest / "link").is_symlink()
        assert (dest / "link" / "config").read_text() == (
            dest / "gptme.toml"
        ).read_text()
        assert (dest / "data" / "config").is_symlink()


@pytest.mark.slow
def test_cli_create_dot_with_fork_script(tmp_path: Path, monkeypatch):
    tpl = _template(tmp_path, '#!/bin/sh\nset -e\nmkdir "$1"\ncp gptme.toml "$1/"\n')
    dest = tmp_path / "agent"
    dest.mkdir()
    inode = dest.stat().st_ino
    monkeypatch.chdir(dest)
    result = CliRunner().invoke(main, ["create", ".", "--template-repo", str(tpl)])
    assert result.exit_code == 0, result.output
    assert "Workspace created!" in result.output
    assert (dest / "gptme.toml").is_file()
    assert dest.stat().st_ino == inode


def test_a_failed_create_leaves_the_empty_directory_as_it_was(tmp_path: Path):
    tpl = _template(tmp_path, '#!/bin/sh\nmkdir -p "$1"\ntouch "$1/half"\nexit 3\n')
    dest = tmp_path / "agent"
    dest.mkdir()
    with pytest.raises(WorkspaceError, match="Fork command failed"):
        _create(tpl, dest, fork_command="./scripts/fork.sh {path} {name}")
    assert dest.is_dir()
    assert list(dest.iterdir()) == []


def test_a_directory_with_files_is_still_refused(tmp_path: Path):
    tpl, dest = _template(tmp_path), tmp_path / "agent"
    dest.mkdir()
    (dest / "notes.txt").write_text("mine")
    with pytest.raises(WorkspaceError, match="already exists"):
        _create(tpl, dest)
    assert [p.name for p in dest.iterdir()] == ["notes.txt"]


def test_a_file_at_the_destination_is_still_refused(tmp_path: Path):
    tpl, dest = _template(tmp_path), tmp_path / "agent"
    dest.write_text("a file")
    with pytest.raises(WorkspaceError, match="already exists"):
        _create(tpl, dest)
    assert dest.read_text() == "a file"


def test_files_put_there_while_cloning_are_kept(tmp_path: Path, monkeypatch):
    tpl = _template(tmp_path, '#!/bin/sh\nmkdir -p "$1"\ncp gptme.toml "$1/"\n')
    dest = tmp_path / "agent"
    dest.mkdir()
    fork = tpl / "scripts" / "fork.sh"
    # The script runs after the destination was checked; add a file just then.
    fork.write_text(
        f'#!/bin/sh\nmkdir -p "$1"\ncp gptme.toml "$1/"\ntouch "{dest}/theirs"\n'
    )
    subprocess.run(
        [
            "git",
            "-C",
            str(tpl),
            "-c",
            "user.name=t",
            "-c",
            "user.email=t@e.com",
            "commit",
            "-qam",
            "y",
        ],
        check=True,
    )
    with pytest.raises(WorkspaceError, match="no longer empty"):
        _create(tpl, dest, fork_command="./scripts/fork.sh {path} {name}")
    assert sorted(p.name for p in dest.iterdir()) == ["theirs"]
    assert os.path.isdir(dest)


@pytest.mark.slow
@pytest.mark.parametrize("directory", [False, True])
@pytest.mark.parametrize("fork_command", [None, "./scripts/fork.sh {path} {name}"])
def test_failed_cross_device_copy_is_removed_and_create_can_retry(
    tmp_path: Path, monkeypatch, directory: bool, fork_command: str | None
):
    payload = "z-payload" if directory else "z-payload.txt"
    tpl = _template(
        tmp_path,
        f'#!/bin/sh\nset -e\nmkdir -p "$1"\ncp gptme.toml "$1/"\ncp -r {payload} "$1/"\n',
    )
    data = tpl / payload
    if directory:
        data.mkdir()
        data = data / "data"
    data.write_text("payload")
    git = ["git", "-C", str(tpl), "-c", "user.name=t", "-c", "user.email=t@example.com"]
    subprocess.run([*git, "add", payload], check=True)
    subprocess.run([*git, "commit", "-qm", "add payload"], check=True)
    dest = tmp_path / "agent"
    dest.mkdir()
    inode = dest.stat().st_ino
    real_rename, real_copyfileobj = os.rename, shutil.copyfileobj
    copied: list[str] = []

    def cross_device_rename(src, dst):
        if str(dst).startswith(str(dest) + os.sep):
            raise OSError(errno.EXDEV, "different filesystem")
        return real_rename(src, dst)

    def failing_copyfileobj(src, dst, length=0):
        if str(dst.name).startswith(str(dest) + os.sep):
            copied.append(str(dst.name))
            if payload in str(dst.name):
                # Fail after a partial write through the real exclusive handle.
                dst.write(b"partial")
                raise OSError(errno.ENOSPC, "disk full")
        return real_copyfileobj(src, dst, length)

    with monkeypatch.context() as m:
        m.setattr(os, "rename", cross_device_rename)
        m.setattr(shutil, "copyfileobj", failing_copyfileobj)
        with pytest.raises(WorkspaceError, match="Failed to move the workspace"):
            _create(tpl, dest, fork_command=fork_command)
    assert any(p.endswith("gptme.toml") for p in copied)
    assert any(payload in p for p in copied)
    assert dest.stat().st_ino == inode
    assert list(dest.iterdir()) == []
    assert not list(tmp_path.glob(".agent.*"))
    _create(tpl, dest, fork_command=fork_command)
    assert (dest / payload).exists()


@pytest.mark.slow
@pytest.mark.parametrize("collision", ["file", "directory", "symlink"])
def test_entry_created_after_empty_check_is_not_overwritten(
    tmp_path: Path, monkeypatch, collision: str
):
    import gptme.agent.workspace as workspace

    tpl = _template(tmp_path)
    dest = tmp_path / "agent"
    dest.mkdir()
    target = dest / "gptme.toml"
    other = tmp_path / "other"
    other.write_text("theirs")
    checks = 0
    real_is_empty_dir = workspace._is_empty_dir

    def is_empty_then_write(path):
        nonlocal checks
        empty = real_is_empty_dir(path)
        if path == dest:
            checks += 1
            # Pre-clone, post-claim, then the final publication check.
            if checks == 3:
                if collision == "directory":
                    target.mkdir()
                    (target / "theirs").write_text("theirs")
                elif collision == "symlink":
                    target.symlink_to(other)
                else:
                    target.write_text("theirs")
        return empty

    monkeypatch.setattr(workspace, "_is_empty_dir", is_empty_then_write)
    with pytest.raises(WorkspaceError, match="Failed to move the workspace"):
        _create(tpl, dest)
    assert checks == 3
    assert list(dest.iterdir()) == [target]
    if collision == "directory":
        assert (target / "theirs").read_text() == "theirs"
    else:
        assert target.read_text() == "theirs"
    assert target.is_symlink() == (collision == "symlink")
    assert other.read_text() == "theirs"


@pytest.mark.slow
@pytest.mark.parametrize("fork_command", [None, "./scripts/fork.sh {path} {name}"])
@pytest.mark.parametrize("collision", ["file", "directory", "symlink", "rollback"])
def test_concurrent_descendants_survive_publication(
    tmp_path: Path, monkeypatch, fork_command: str | None, collision: str
):
    """Exercise the reported nested overwrite and recursive rollback via create."""
    from pathlib import Path

    tpl = _template(tmp_path, '#!/bin/sh\nset -e\ncp -r . "$1"\n')
    (tpl / "z-failure").write_text("payload")
    git = ["git", "-C", str(tpl), "-c", "user.name=t", "-c", "user.email=t@example.com"]
    subprocess.run([*git, "add", "."], check=True)
    subprocess.run([*git, "commit", "-qm", "add final payload"], check=True)
    dest = tmp_path / "agent"
    dest.mkdir()
    inode = dest.stat().st_ino
    other = tmp_path / "other"
    other.write_text("theirs")
    real_mkdir, real_copyfileobj = os.mkdir, shutil.copyfileobj
    real_copystat = shutil.copystat
    inserted = False
    target = dest / "scripts" / ("theirs" if collision == "rollback" else "fork.sh")

    def mkdir_then_add_descendant(path, *args, **kwargs):
        nonlocal inserted
        result = real_mkdir(path, *args, **kwargs)
        if (
            Path(path) == dest / "scripts"
            or (path == "scripts" and kwargs.get("dir_fd") is not None)
        ) and not inserted:
            inserted = True
            if collision == "directory":
                target.mkdir()
                (target / "theirs").write_text("theirs")
            elif collision == "symlink":
                target.symlink_to(other)
            else:
                target.write_text("theirs")
        return result

    def fail_after_scripts(src, dst, length=0):
        if collision == "rollback" and Path(dst.name) == dest / "z-failure":
            raise OSError(errno.ENOSPC, "disk full after publishing scripts")
        return real_copyfileobj(src, dst, length)

    def fail_old_copy_after_scripts(src, dst, *, follow_symlinks=True):
        # Also reproduce rollback against the former copytree/copy2 path,
        # whose platform fast-copy operation need not call copyfileobj.
        if collision == "rollback" and Path(dst) == dest / "z-failure":
            raise OSError(errno.ENOSPC, "disk full after publishing scripts")
        return real_copystat(src, dst, follow_symlinks=follow_symlinks)

    monkeypatch.setattr(os, "mkdir", mkdir_then_add_descendant)
    monkeypatch.setattr(shutil, "copyfileobj", fail_after_scripts)
    monkeypatch.setattr(shutil, "copystat", fail_old_copy_after_scripts)
    with pytest.raises(WorkspaceError, match="Failed to move the workspace"):
        _create(tpl, dest, fork_command=fork_command)
    assert inserted
    assert dest.stat().st_ino == inode
    assert target.is_symlink() == (collision == "symlink")
    if collision == "directory":
        assert (target / "theirs").read_text() == "theirs"
    else:
        assert target.read_text() == "theirs"
    assert other.read_text() == "theirs"
    # Only the unowned entry and its containing directory remain, not our files.
    assert list(dest.iterdir()) == [dest / "scripts"]
    assert list((dest / "scripts").iterdir()) == [target]
    assert not list(tmp_path.glob(".agent.*"))


@pytest.mark.slow
@pytest.mark.parametrize("fork_command", [None, "./scripts/fork.sh {path} {name}"])
@pytest.mark.parametrize("replacement", ["file", "symlink"])
def test_replacement_during_copy_does_not_receive_template_metadata(
    tmp_path: Path, monkeypatch, fork_command: str | None, replacement: str
):
    """copystat must not follow the pathname after the exclusive open."""
    from pathlib import Path

    tpl = _template(tmp_path, '#!/bin/sh\nset -e\ncp -r . "$1"\n')
    dest = tmp_path / "agent"
    dest.mkdir()
    target = dest / "scripts" / "fork.sh"
    other = tmp_path / "other"
    other.write_text("theirs")
    other.chmod(0o600)
    os.utime(other, ns=(1_000_000_000, 2_000_000_000))
    original_metadata = other.stat()
    original_copyfileobj = shutil.copyfileobj
    swapped = False

    def copy_then_replace(src, dst, length=0):
        nonlocal swapped
        result = original_copyfileobj(src, dst, length)
        if Path(dst.name) == target:
            swapped = True
            # Keep our original inode alive, ruling out immediate inode reuse.
            target.rename(tmp_path / "original-output")
            if replacement == "symlink":
                target.symlink_to(other)
            else:
                target.write_bytes(other.read_bytes())
                target.chmod(0o600)
                os.utime(target, ns=(1_000_000_000, 2_000_000_000))
        return result

    monkeypatch.setattr(shutil, "copyfileobj", copy_then_replace)
    error = None
    try:
        _create(tpl, dest, fork_command=fork_command)
    except WorkspaceError as exc:
        error = exc
    assert swapped
    assert target.read_text() == "theirs"
    assert target.is_symlink() == (replacement == "symlink")
    for path in (other, target):
        assert path.stat().st_mode == original_metadata.st_mode
        assert path.stat().st_mtime_ns == original_metadata.st_mtime_ns
    assert error is not None
    assert "Failed to move the workspace" in str(error)


@pytest.mark.slow
@pytest.mark.parametrize("interrupted", [False, True])
@pytest.mark.skipif(os.name == "nt", reason="POSIX permission modes")
def test_private_output_is_restricted_before_copying(
    tmp_path: Path, monkeypatch, interrupted: bool
):
    """The real fork path must never publish a 0600 file as umask-derived 0644."""
    from pathlib import Path
    from stat import S_IMODE

    tpl = _template(
        tmp_path,
        '#!/bin/sh\nset -e\nmkdir "$1"\ncp gptme.toml "$1/"\n'
        'mkdir -m 700 "$1/private"\nprintf synthetic > "$1/private/.env"\n'
        'chmod 600 "$1/private/.env"\n',
    )
    dest = tmp_path / "agent"
    dest.mkdir()
    observed = []
    real_copy = shutil.copyfileobj

    def observe_copy(src, dst, length=0):
        if Path(dst.name) == dest / "private" / ".env":
            dst.write(b"synthetic")
            dst.flush()
            observed.append(
                (
                    S_IMODE(os.fstat(dst.fileno()).st_mode),
                    S_IMODE((dest / "private").stat().st_mode),
                )
            )
            if interrupted:
                raise OSError(errno.ENOSPC, "interrupted private copy")
        return real_copy(src, dst, length)

    monkeypatch.setattr(shutil, "copyfileobj", observe_copy)
    previous_umask = os.umask(0o022)
    try:
        if interrupted:
            with pytest.raises(WorkspaceError, match="Failed to move the workspace"):
                _create(tpl, dest, fork_command="./scripts/fork.sh {path} {name}")
        else:
            _create(tpl, dest, fork_command="./scripts/fork.sh {path} {name}")
    finally:
        os.umask(previous_umask)
    assert observed == [(0o600, 0o700)]
    if interrupted:
        assert list(dest.iterdir()) == []
    else:
        assert S_IMODE((dest / "private" / ".env").stat().st_mode) == 0o600


@pytest.mark.slow
@pytest.mark.parametrize("fail_later", [False, True])
@pytest.mark.skipif(os.name == "nt", reason="POSIX read-only directories")
def test_readonly_fork_output_success_and_rollback(
    tmp_path: Path, monkeypatch, fail_later: bool
):
    """Actual 0555 output, without injecting a staging-deletion failure."""
    from pathlib import Path
    from stat import S_IMODE

    if os.geteuid() == 0:
        pytest.skip("Permission errors require a non-root user")
    tpl = _template(
        tmp_path,
        '#!/bin/sh\nset -e\nmkdir "$1"\ncp gptme.toml "$1/"\n'
        'mkdir "$1/readonly"\nprintf payload > "$1/readonly/data"\n'
        'chmod 555 "$1/readonly"\nprintf last > "$1/z-last"\n',
    )
    dest = tmp_path / "agent"
    dest.mkdir()
    inode = dest.stat().st_ino
    real_copy = shutil.copyfileobj

    def fail_after_readonly(src, dst, length=0):
        if Path(dst.name) == dest / "z-last":
            raise OSError(errno.ENOSPC, "disk full after readonly directory")
        return real_copy(src, dst, length)

    try:
        if fail_later:
            with monkeypatch.context() as m:
                m.setattr(shutil, "copyfileobj", fail_after_readonly)
                with pytest.raises(
                    WorkspaceError, match="Failed to move the workspace"
                ):
                    _create(tpl, dest, fork_command="./scripts/fork.sh {path} {name}")
            assert list(dest.iterdir()) == []
            _create(tpl, dest, fork_command="./scripts/fork.sh {path} {name}")
        else:
            _create(tpl, dest, fork_command="./scripts/fork.sh {path} {name}")
        assert dest.stat().st_ino == inode
        assert (dest / "readonly" / "data").read_text() == "payload"
        assert S_IMODE((dest / "readonly").stat().st_mode) == 0o555
        assert not list(tmp_path.glob(".agent.*"))
    finally:
        # Permit pytest to clean up even when demonstrating the original bug.
        for path in tmp_path.rglob("readonly"):
            path.chmod(0o755)


@pytest.mark.slow
@pytest.mark.skipif(os.name == "nt", reason="POSIX directory descriptors")
@pytest.mark.parametrize("fork_command", [None, "./scripts/fork.sh {path} {name}"])
@pytest.mark.parametrize("timing", ["listing", "opening"])
def test_parent_replacement_does_not_redirect_descendant_publication(
    tmp_path: Path, monkeypatch, fork_command: str | None, timing: str
):
    """Keep publication in the directory we opened, not a replacement link."""
    import builtins
    from pathlib import Path

    tpl = _template(tmp_path, '#!/bin/sh\nset -e\ncp -r . "$1"\n')
    private = tpl / "private"
    private.mkdir(mode=0o700)
    (private / "fixture").write_text("synthetic fixture")
    subprocess.run(["git", "-C", str(tpl), "add", "."], check=True)
    subprocess.run(
        [
            "git",
            "-C",
            str(tpl),
            "-c",
            "user.name=t",
            "-c",
            "user.email=t@e.com",
            "commit",
            "-qm",
            "fixture",
        ],
        check=True,
    )
    dest = tmp_path / "agent"
    dest.mkdir()
    target = dest / "private"
    other = tmp_path / "unrelated"
    other.mkdir()
    original_iterdir = Path.iterdir
    real_copy = shutil.copyfileobj
    real_open = builtins.open
    outside_writes = []
    replaced = False

    def observe_copy(src, dst, length=0):
        if Path(dst.name) == target / "fixture":
            outside_writes.append((other / "fixture").exists())
        return real_copy(src, dst, length)

    def replace_parent():
        nonlocal replaced
        replaced = True
        target.rename(tmp_path / "original-directory")
        target.symlink_to(other, target_is_directory=True)

    def list_source_then_replace(path):
        if (
            timing == "listing"
            and path.name == "private"
            and path != target
            and target.exists()
            and not replaced
        ):
            replace_parent()
        return original_iterdir(path)

    def open_then_replace(path, *args, **kwargs):
        if timing == "opening" and path == target / "fixture" and not replaced:
            replace_parent()
        return real_open(path, *args, **kwargs)

    monkeypatch.setattr(Path, "iterdir", list_source_then_replace)
    monkeypatch.setattr(builtins, "open", open_then_replace)
    monkeypatch.setattr(shutil, "copyfileobj", observe_copy)
    with pytest.raises(WorkspaceError, match="Failed to move the workspace"):
        _create(tpl, dest, fork_command=fork_command)
    assert replaced
    assert not any(outside_writes)
    assert list(other.iterdir()) == []
    assert target.is_symlink()


@pytest.mark.slow
@pytest.mark.parametrize("fork_command", [None, "./scripts/fork.sh {path} {name}"])
def test_cancelled_publication_rolls_back_and_can_retry(
    tmp_path: Path, monkeypatch, fork_command: str | None
):
    from pathlib import Path

    tpl = _template(tmp_path, '#!/bin/sh\nset -e\ncp -r . "$1"\n')
    dest = tmp_path / "agent"
    dest.mkdir()
    real_copy = shutil.copyfileobj

    def cancel(src, dst, length=0):
        if Path(dst.name) == dest / "gptme.toml":
            dst.write(b"partial")
            raise KeyboardInterrupt
        return real_copy(src, dst, length)

    with monkeypatch.context() as m:
        m.setattr(shutil, "copyfileobj", cancel)
        with pytest.raises(KeyboardInterrupt):
            _create(tpl, dest, fork_command=fork_command)
    assert list(dest.iterdir()) == []
    assert not list(tmp_path.glob(".agent.*"))
    _create(tpl, dest, fork_command=fork_command)
    assert (dest / "gptme.toml").is_file()
