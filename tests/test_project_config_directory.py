"""A non-file ``gptme.toml`` must not crash ``get_project_config``."""

from pathlib import Path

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
