"""Validation of ProjectConfig prompt, context_cmd, plugin, agent.name and rag numbers."""

import math
from pathlib import Path

import pytest
import tomlkit

from gptme.config.models import AgentConfig, ProjectConfig, RagConfig
from gptme.config.project import _get_project_config_cached, get_project_config
from gptme.config.user import InvalidConfigError


@pytest.mark.parametrize("bad", [5, True, ["x"]])
def test_project_prompt_must_be_string(bad):
    with pytest.raises(ValueError, match=r"prompt must be a string"):
        ProjectConfig.from_dict({"prompt": bad})
    with pytest.raises(ValueError, match=r"prompt.prompt must be a string"):
        ProjectConfig.from_dict({"prompt": {"prompt": bad}})


@pytest.mark.parametrize("bad", [5, True, ["echo", "hi"]])
def test_project_context_cmd_must_be_string(bad):
    with pytest.raises(ValueError, match=r"context_cmd must be a string"):
        ProjectConfig.from_dict({"context_cmd": bad})
    with pytest.raises(ValueError, match=r"prompt.context_cmd must be a string"):
        ProjectConfig.from_dict({"prompt": {"context_cmd": bad}})


@pytest.mark.parametrize(
    ("toml_text", "match"),
    [
        ("prompt = 123\n", r"prompt must be a string"),
        ("[prompt]\nprompt = 123\n", r"prompt.prompt must be a string"),
        ('context_cmd = ["echo", "hi"]\n', r"context_cmd must be a string"),
        ("[prompt]\ncontext_cmd = 123\n", r"prompt.context_cmd must be a string"),
    ],
)
def test_get_project_config_rejects_bad_prompt_and_context_cmd(
    tmp_path: Path, toml_text: str, match: str
):
    _get_project_config_cached.cache_clear()
    (tmp_path / "gptme.toml").write_text(toml_text)
    with pytest.raises(InvalidConfigError, match=match):
        get_project_config(tmp_path, quiet=True)


def test_prompt_table_parse_does_not_mutate_caller():
    prompt_tbl = {"prompt": "hi", "files": ["a.md"]}
    cfg = ProjectConfig.from_dict({"prompt": prompt_tbl})
    assert cfg.prompt == "hi"
    assert prompt_tbl == {"prompt": "hi", "files": ["a.md"]}


@pytest.mark.parametrize("bad_toml", ["false", "0", '""', "[]"])
def test_falsy_non_table_plugin_section_rejected(tmp_path: Path, bad_toml: str):
    _get_project_config_cached.cache_clear()
    (tmp_path / "gptme.toml").write_text(f"plugin = {bad_toml}\n")
    with pytest.raises(InvalidConfigError, match="plugin must be an object"):
        get_project_config(tmp_path, quiet=True)


def test_local_falsy_plugin_does_not_wipe_base_plugin_tables(tmp_path: Path):
    _get_project_config_cached.cache_clear()
    (tmp_path / "gptme.toml").write_text("[plugin.foo]\nx = 1\n")
    (tmp_path / "gptme.local.toml").write_text("plugin = false\n")
    with pytest.raises(InvalidConfigError, match="plugin must be an object"):
        get_project_config(tmp_path, quiet=True)


def test_agent_name_none_rejected():
    with pytest.raises(ValueError, match=r"agent.name must be a string"):
        ProjectConfig.from_dict({"agent": {"name": None}})
    with pytest.raises(ValueError, match=r"agent.name must be a string"):
        AgentConfig(name=None)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"min_relevance": math.nan}, r"rag.min_relevance must be a finite number"),
        ({"min_relevance": math.inf}, r"rag.min_relevance must be a finite number"),
        ({"min_relevance": -math.inf}, r"rag.min_relevance must be a finite number"),
        ({"min_relevance": 10**400}, r"rag.min_relevance must be a finite number"),
        ({"max_tokens": -10}, r"rag.max_tokens must be a positive integer"),
    ],
)
def test_rag_config_rejects_invalid_numeric(kwargs: dict, match: str):
    with pytest.raises(ValueError, match=match):
        ProjectConfig.from_dict({"rag": kwargs})
    with pytest.raises(ValueError, match=match):
        RagConfig(**kwargs)


def test_rag_max_tokens_zero_still_means_no_limit(tmp_path: Path):
    """0.40.0 accepted 0, so a project that has it must still open."""
    _get_project_config_cached.cache_clear()
    (tmp_path / "gptme.toml").write_text("[rag]\nmax_tokens = 0\n")
    config = get_project_config(tmp_path, quiet=True)
    assert config is not None
    assert config.rag.max_tokens == 0


@pytest.mark.parametrize("toml_val", ["nan", "inf", "-inf"])
def test_get_project_config_rejects_nonfinite_rag_min_relevance(
    tmp_path: Path, toml_val: str
):
    _get_project_config_cached.cache_clear()
    (tmp_path / "gptme.toml").write_text(f"[rag]\nmin_relevance = {toml_val}\n")
    with pytest.raises(InvalidConfigError, match=r"rag.min_relevance"):
        get_project_config(tmp_path, quiet=True)


def test_valid_project_config_roundtrip(tmp_path: Path):
    _get_project_config_cached.cache_clear()
    cfg = ProjectConfig.from_dict(
        {
            "agent": {"name": "Bob"},
            "prompt": {"prompt": "Be concise", "context_cmd": "echo hi"},
            "plugin": {"demo": {"k": 1}},
            "rag": {"enabled": True, "max_tokens": 1000, "min_relevance": 0.5},
        }
    )
    (tmp_path / "gptme.toml").write_text(tomlkit.dumps(cfg.to_dict()))
    loaded = get_project_config(tmp_path, quiet=True)
    assert loaded is not None
    assert loaded.agent is not None and loaded.agent.name == "Bob"
    assert loaded.prompt == "Be concise"
    assert loaded.plugin == {"demo": {"k": 1}}
