"""Validation of PluginsConfig, LessonsConfig, RagConfig, ShellConfig, SubagentConfig,
ProjectConfig.exclude, and ProjectConfig.to_dict() list-null serialization."""

from pathlib import Path

import pytest

from gptme.config.models import (
    LessonsConfig,
    PluginsConfig,
    ProjectConfig,
    RagConfig,
)
from gptme.config.project import _get_project_config_cached, get_project_config


@pytest.mark.parametrize(
    ("payload", "match"),
    [
        ({"plugins": {"paths": None}}, r"plugins.paths must be a list of strings"),
        ({"plugins": {"paths": "x"}}, r"plugins.paths must be a list of strings"),
        ({"plugins": {"enabled": "x"}}, r"plugins.enabled must be a list of strings"),
        ({"lessons": {"dirs": None}}, r"lessons.dirs must be a list of strings"),
        ({"exclude": None}, r"exclude must be a list of strings"),
        ({"prompt": {"exclude": None}}, r"prompt.exclude must be a list of strings"),
        ({"rag": {"enabled": None}}, r"rag.enabled must be true or false"),
        ({"rag": {"post_process": None}}, r"rag.post_process must be true or false"),
        (
            {"rag": {"workspace_only": None}},
            r"rag.workspace_only must be true or false",
        ),
        ({"rag": {"paths": None}}, r"rag.paths must be a list of strings"),
    ],
)
def test_project_config_rejects_null_and_wrong_types(payload: dict, match: str):
    with pytest.raises(ValueError, match=match):
        ProjectConfig.from_dict(dict(payload))


def test_direct_dataclass_constructors_validate():
    with pytest.raises(ValueError, match=r"plugins.paths"):
        PluginsConfig(paths=None)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match=r"plugins.enabled"):
        PluginsConfig(enabled="bad")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match=r"lessons.dirs"):
        LessonsConfig(dirs=None)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match=r"rag.workspace_only"):
        RagConfig(workspace_only=None)  # type: ignore[arg-type]


def test_invalid_tuning_values_do_not_stop_the_config_loading(tmp_path: Path):
    """A stray `spool_quota_mb = 0` falls back in the reader; it must not make
    the whole project config unloadable (and drop prompt, files, agent)."""
    _get_project_config_cached.cache_clear()
    (tmp_path / "gptme.toml").write_text(
        '[shell]\nspool_quota_mb = 0\n[subagent]\nmax_concurrent = 0\n[prompt]\nfiles = ["a.md"]\n'
    )
    loaded = get_project_config(tmp_path, quiet=True)
    assert loaded is not None
    assert loaded.files == ["a.md"]


def test_to_dict_keeps_nulls_inside_plugin_lists(tmp_path: Path):
    """A plugin owns its lists; dropping a None would shift the indexes it reads."""
    cfg = ProjectConfig.from_dict(
        {"plugin": {"demo": {"items": [None, "a", {"k": None, "v": 1}]}}},
        workspace=tmp_path,
    )
    assert cfg.to_dict()["plugin"] == {
        "demo": {"items": [None, "a", {"k": None, "v": 1}]}
    }
