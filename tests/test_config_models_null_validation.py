"""Validation of PluginsConfig, LessonsConfig, RagConfig, ShellConfig, SubagentConfig,
ProjectConfig.exclude, and ProjectConfig.to_dict() list-null serialization."""

import math
from pathlib import Path

import pytest
import tomlkit

from gptme.agent.workspace import _merge_project_config
from gptme.config.models import (
    LessonsConfig,
    PluginsConfig,
    ProjectConfig,
    RagConfig,
    ShellConfig,
    SubagentConfig,
)
from gptme.config.project import _get_project_config_cached, get_project_config
from gptme.config.user import InvalidConfigError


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
        (
            {"shell": {"spool_quota_mb": None}},
            r"shell.spool_quota_mb must be a positive integer",
        ),
        (
            {"shell": {"spool_quota_mb": True}},
            r"shell.spool_quota_mb must be a positive integer",
        ),
        (
            {"shell": {"spool_quota_mb": "32"}},
            r"shell.spool_quota_mb must be a positive integer",
        ),
        (
            {"shell": {"spool_quota_mb": 0}},
            r"shell.spool_quota_mb must be a positive integer",
        ),
        (
            {"shell": {"spool_quota_mb": -5}},
            r"shell.spool_quota_mb must be a positive integer",
        ),
        (
            {"shell": {"spool_quota_mb": 1.5}},
            r"shell.spool_quota_mb must be a positive integer",
        ),
        (
            {"shell": {"spool_quota_mb": [None]}},
            r"shell.spool_quota_mb must be a positive integer",
        ),
        (
            {"subagent": {"max_concurrent": True}},
            r"subagent.max_concurrent must be a positive integer",
        ),
        (
            {"subagent": {"max_concurrent": "4"}},
            r"subagent.max_concurrent must be a positive integer",
        ),
        (
            {"subagent": {"max_concurrent": 0}},
            r"subagent.max_concurrent must be a positive integer",
        ),
        (
            {"subagent": {"max_concurrent": -1}},
            r"subagent.max_concurrent must be a positive integer",
        ),
        (
            {"subagent": {"max_concurrent": 1.5}},
            r"subagent.max_concurrent must be a positive integer",
        ),
        (
            {"subagent": {"max_concurrent": [None]}},
            r"subagent.max_concurrent must be a positive integer",
        ),
        (
            {"subagent": {"drain_timeout": True}},
            r"subagent.drain_timeout must be a non-negative finite number",
        ),
        (
            {"subagent": {"drain_timeout": "5"}},
            r"subagent.drain_timeout must be a non-negative finite number",
        ),
        (
            {"subagent": {"drain_timeout": -1}},
            r"subagent.drain_timeout must be a non-negative finite number",
        ),
        (
            {"subagent": {"drain_timeout": math.nan}},
            r"subagent.drain_timeout must be a non-negative finite number",
        ),
        (
            {"subagent": {"drain_timeout": math.inf}},
            r"subagent.drain_timeout must be a non-negative finite number",
        ),
        (
            {"subagent": {"drain_timeout": 10**400}},
            r"subagent.drain_timeout must be a non-negative finite number",
        ),
        (
            {"subagent": {"drain_timeout": [None]}},
            r"subagent.drain_timeout must be a non-negative finite number",
        ),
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
    with pytest.raises(ValueError, match=r"shell.spool_quota_mb"):
        ShellConfig(spool_quota_mb=0)
    with pytest.raises(ValueError, match=r"subagent.max_concurrent"):
        SubagentConfig(max_concurrent=0)
    with pytest.raises(ValueError, match=r"subagent.drain_timeout"):
        SubagentConfig(drain_timeout=-1)


@pytest.mark.parametrize(
    ("toml_text", "match"),
    [
        ("[shell]\nspool_quota_mb = 0\n", r"shell.spool_quota_mb"),
        ("[shell]\nspool_quota_mb = true\n", r"shell.spool_quota_mb"),
        ("[subagent]\nmax_concurrent = 0\n", r"subagent.max_concurrent"),
        ("[subagent]\ndrain_timeout = nan\n", r"subagent.drain_timeout"),
        ("[subagent]\ndrain_timeout = -2\n", r"subagent.drain_timeout"),
    ],
)
def test_get_project_config_rejects_invalid_shell_and_subagent_toml(
    tmp_path: Path, toml_text: str, match: str
):
    _get_project_config_cached.cache_clear()
    (tmp_path / "gptme.toml").write_text(toml_text)
    with pytest.raises(InvalidConfigError, match=match):
        get_project_config(tmp_path, quiet=True)


def test_to_dict_strips_nulls_inside_plugin_lists_for_toml_roundtrip(tmp_path: Path):
    _get_project_config_cached.cache_clear()
    cfg = ProjectConfig.from_dict(
        {
            "plugins": {"enabled": None},
            "subagent": {"max_concurrent": 4, "drain_timeout": 0},
            "shell": {"spool_quota_mb": 64},
            "plugin": {
                "demo": {
                    "items": [None, "a", {"k": None, "v": 1}],
                }
            },
        },
        workspace=tmp_path,
    )
    _merge_project_config(tmp_path, "testagent", cfg)
    loaded = get_project_config(tmp_path, quiet=True)
    assert loaded is not None
    assert loaded.plugins.enabled is None
    assert loaded.subagent == SubagentConfig(max_concurrent=4, drain_timeout=0)
    assert loaded.shell == ShellConfig(spool_quota_mb=64)
    assert loaded.plugin == {"demo": {"items": ["a", {"v": 1}]}}
    # Also verify raw tomlkit.dumps directly
    assert tomlkit.dumps(cfg.to_dict())
