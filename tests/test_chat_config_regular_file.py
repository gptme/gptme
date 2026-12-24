"""config.toml and .config.lock are only used when they are regular files."""

import os
import sys
from pathlib import Path

import pytest

from gptme.config.chat import ChatConfig, chat_config_lock

posix_only = pytest.mark.skipif(
    sys.platform == "win32", reason="needs FIFOs and unprivileged symlinks"
)


@pytest.fixture
def logdir(tmp_path: Path) -> Path:
    path = tmp_path / "conv"
    path.mkdir()
    return path


@posix_only
def test_fifo_config_does_not_block(logdir: Path):
    os.mkfifo(logdir / "config.toml")
    config = ChatConfig.from_logdir(logdir, create_workspace=False)
    # Read-only fallback: save() cannot replace what it could not read.
    assert config._logdir is None
    assert ChatConfig.load_or_create(logdir, ChatConfig())._logdir is None


@posix_only
def test_symlinked_config_is_not_read_or_copied(logdir: Path, tmp_path: Path):
    other = tmp_path / "user.toml"
    other.write_text('[env]\nAPI_KEY = "sk-secret"\n')
    (logdir / "config.toml").symlink_to(other)

    config = ChatConfig.from_logdir(logdir, create_workspace=False)
    assert config.env == {}
    assert config._logdir is None

    with pytest.raises(OSError, match="symlinked"):
        ChatConfig(_logdir=logdir).save()
    assert (logdir / "config.toml").is_symlink()


@posix_only
@pytest.mark.parametrize("target", ["missing.toml", "config.toml"])
def test_dangling_or_looping_config_link_is_not_replaced(logdir: Path, target: str):
    link = logdir / "config.toml"
    link.symlink_to(logdir / target)
    assert ChatConfig.from_logdir(logdir, create_workspace=False)._logdir is None
    with pytest.raises(OSError, match="symlinked"):
        ChatConfig(_logdir=logdir).save()
    assert link.is_symlink()


@posix_only
def test_lock_does_not_follow_symlink(logdir: Path, tmp_path: Path):
    victim = tmp_path / "victim"
    (logdir / ".config.lock").symlink_to(victim)
    with pytest.raises(OSError, match="symlinked"), chat_config_lock(logdir):
        pass
    assert not victim.exists()


@posix_only
def test_symlinked_logdir_still_works(tmp_path: Path):
    real = tmp_path / "real"
    real.mkdir()
    (real / "config.toml").write_text('[chat]\nmodel = "openai/gpt-4o"\n')
    link = tmp_path / "link"
    link.symlink_to(real, target_is_directory=True)

    config = ChatConfig.from_logdir(link, create_workspace=False)
    assert config.model == "openai/gpt-4o"
    config.save()
    assert ChatConfig.from_logdir(link, create_workspace=False).model == "openai/gpt-4o"
