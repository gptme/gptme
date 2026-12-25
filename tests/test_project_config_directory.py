"""A non-file ``gptme.toml`` must not crash ``get_project_config``."""

import os
from pathlib import Path

import pytest

from gptme.config.project import (
    _get_project_config_cached,
    _warn_ignored_config,
    get_project_config,
)


def test_directory_named_gptme_toml_falls_through_to_github(tmp_path: Path):
    """workspace/gptme.toml as a directory must not hide .github/gptme.toml."""
    _get_project_config_cached.cache_clear()
    workspace = tmp_path / "workspace"
    (workspace / "gptme.toml").mkdir(parents=True)
    github = workspace / ".github"
    github.mkdir()
    (github / "gptme.toml").write_text('[prompt]\nfiles = ["README.md"]\n')
    try:
        cfg = get_project_config(workspace, quiet=True)
    finally:
        _get_project_config_cached.cache_clear()
    assert cfg is not None
    assert cfg.files == ["README.md"]


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="needs os.mkfifo")
@pytest.mark.timeout(10)
def test_fifo_named_gptme_toml_falls_through_to_github(tmp_path: Path):
    """A FIFO at workspace/gptme.toml must not block prompt assembly."""
    _get_project_config_cached.cache_clear()
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    os.mkfifo(workspace / "gptme.toml")
    github = workspace / ".github"
    github.mkdir()
    (github / "gptme.toml").write_text('[prompt]\nfiles = ["README.md"]\n')
    try:
        cfg = get_project_config(workspace, quiet=True)
    finally:
        _get_project_config_cached.cache_clear()
    assert cfg is not None
    assert cfg.files == ["README.md"]


def _load(workspace: Path):
    _get_project_config_cached.cache_clear()
    _warn_ignored_config.cache_clear()
    try:
        return get_project_config(workspace, quiet=True)
    finally:
        _get_project_config_cached.cache_clear()


def _ignored(caplog: pytest.LogCaptureFixture) -> list[str]:
    return [
        r.getMessage()
        for r in caplog.records
        if r.getMessage().startswith("Ignoring project config")
    ]


@pytest.mark.skipif(
    not hasattr(os, "geteuid") or os.geteuid() == 0,
    reason="needs a non-root POSIX user for an unreadable file",
)
def test_unreadable_gptme_toml_warns_once_and_falls_through(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
):
    """An unreadable gptme.toml is skipped with one warning, not silently."""
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    config = workspace / "gptme.toml"
    config.write_text('[prompt]\nfiles = ["mine.md"]\n')
    config.chmod(0)
    github = workspace / ".github"
    github.mkdir()
    (github / "gptme.toml").write_text('[prompt]\nfiles = ["README.md"]\n')
    try:
        with caplog.at_level("WARNING", logger="gptme.config.project"):
            cfg = _load(workspace)
            # Prompt assembly reads the config on every step; warn only once.
            get_project_config(workspace, quiet=True)
    finally:
        config.chmod(0o644)
        _get_project_config_cached.cache_clear()
    assert cfg is not None
    assert cfg.files == ["README.md"]
    messages = _ignored(caplog)
    assert len(messages) == 1
    assert str(config) in messages[0]
    assert "Permission denied" in messages[0]


def test_directory_named_gptme_toml_warns(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
):
    workspace = tmp_path / "workspace"
    (workspace / "gptme.toml").mkdir(parents=True)
    with caplog.at_level("WARNING", logger="gptme.config.project"):
        assert _load(workspace) is None
    messages = _ignored(caplog)
    assert len(messages) == 1
    assert "not a regular file" in messages[0]


@pytest.mark.parametrize("target", ["missing.toml", "not-a-dir/gptme.toml"])
def test_dangling_config_symlink_warns_once_and_falls_through(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, target: str
):
    """An existing symlink with an unavailable target is not an absent config."""
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    (workspace / "not-a-dir").write_text("not a directory")
    config = workspace / "gptme.toml"
    try:
        config.symlink_to(target)
    except (OSError, NotImplementedError):
        pytest.skip("symlinks unavailable")
    github = workspace / ".github"
    github.mkdir()
    (github / "gptme.toml").write_text('[prompt]\nfiles = ["README.md"]\n')
    with caplog.at_level("WARNING", logger="gptme.config.project"):
        cfg = _load(workspace)
        get_project_config(workspace, quiet=True)
    assert cfg is not None
    assert cfg.files == ["README.md"]
    messages = _ignored(caplog)
    assert len(messages) == 1
    assert str(config) in messages[0]
    assert "symlink target is unavailable" in messages[0]


def test_absent_project_config_does_not_warn(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
):
    """Absent candidates are the normal case and must stay quiet."""
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    with caplog.at_level("WARNING", logger="gptme.config.project"):
        assert _load(workspace) is None
    assert _ignored(caplog) == []
