"""A non-file ``gptme.toml`` must not crash ``get_project_config``."""

import os
from pathlib import Path

import pytest

from gptme.config.project import _get_project_config_cached, get_project_config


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
