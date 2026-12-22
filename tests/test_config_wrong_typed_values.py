"""Hand-edited wrong-typed config values must give clean errors, not tracebacks."""

import pytest
from click.testing import CliRunner

from gptme.cli.util import main
from gptme.config.models import ProjectConfig, ProviderConfig
from gptme.config.user import InvalidConfigError, load_user_config


@pytest.mark.parametrize("bad", [5, True, ["x"]])
def test_project_base_prompt_must_be_string(bad):
    with pytest.raises(ValueError, match="base_prompt must be a string"):
        ProjectConfig.from_dict({"base_prompt": bad})
    with pytest.raises(ValueError, match="prompt.base_prompt must be a string"):
        ProjectConfig.from_dict({"prompt": {"base_prompt": bad}})


def test_project_base_prompt_string_ok():
    assert ProjectConfig.from_dict({"base_prompt": "hi"}).base_prompt == "hi"


@pytest.mark.parametrize(
    "kwargs",
    [
        {"name": 5, "base_url": "x"},
        {"name": "a", "base_url": 5},
        {"name": "a", "base_url": "x", "api_key": 5},
        {"name": "a", "base_url": "x", "api_key_env": ["K"]},
    ],
)
def test_provider_config_rejects_wrong_types(kwargs):
    with pytest.raises(TypeError):
        ProviderConfig(**kwargs)


def test_provider_config_ok():
    assert ProviderConfig(name="a", base_url="x").name == "a"


def test_user_env_not_a_table_is_invalid_config_error(tmp_path):
    cfg = tmp_path / "config.toml"
    cfg.write_text("env = 5\n")
    with pytest.raises(
        InvalidConfigError, match=r"config\.toml.*env must be an object"
    ):
        load_user_config(str(cfg))


def test_user_bad_provider_name_is_skipped(tmp_path):
    cfg = tmp_path / "config.toml"
    cfg.write_text('[[providers]]\nname = 5\nbase_url = "x"\n')
    assert load_user_config(str(cfg)).providers == []


@pytest.mark.parametrize(
    ("key", "bad"),
    [
        ("enabled", "false"),
        ("enabled", 1),
        ("post_process", "false"),
        ("workspace_only", "false"),
        ("max_tokens", "lots"),
        ("max_tokens", True),
        ("max_tokens", 1.5),
        ("min_relevance", "high"),
        ("paths", "src"),
        ("paths", [1]),
        ("post_process_model", 5),
    ],
)
def test_rag_wrong_type_rejected(key, bad):
    # A quoted "false" used to enable RAG: tools/rag.py checks truthiness.
    with pytest.raises(ValueError, match=f"rag.{key}"):
        ProjectConfig.from_dict({"rag": {key: bad}})


@pytest.mark.parametrize(
    "agent",
    [
        {"name": 5},
        {"name": "a", "avatar": 5},
        {"name": "a", "urls": "x"},
        {"name": "a", "urls": {"d": 5}},
    ],
)
def test_agent_wrong_type_rejected(agent):
    with pytest.raises(ValueError, match="agent"):
        ProjectConfig.from_dict({"agent": agent})


def test_rag_and_agent_valid_values_load():
    c = ProjectConfig.from_dict(
        {
            "rag": {
                "enabled": True,
                "max_tokens": 2000,
                "min_relevance": 0.5,
                "paths": ["a"],
            },
            "agent": {"name": "a", "avatar": "x.png", "urls": {"d": "https://x"}},
        }
    )
    assert c.rag.enabled and c.rag.max_tokens == 2000 and c.rag.min_relevance == 0.5
    assert c.agent and c.agent.urls == {"d": "https://x"}
    assert ProjectConfig.from_dict({"rag": {"min_relevance": 1}}).rag.min_relevance == 1


def test_rag_max_tokens_float_says_integer():
    with pytest.raises(ValueError, match=r"rag\.max_tokens must be an integer"):
        ProjectConfig.from_dict({"rag": {"max_tokens": 1.5}})
    with pytest.raises(ValueError, match=r"rag\.min_relevance must be a number"):
        ProjectConfig.from_dict({"rag": {"min_relevance": "high"}})


@pytest.mark.parametrize(
    "toml",
    ['[rag]\nenabled = "false"\n', "[agent]\nname = 5\n", "base_prompt = 5\n"],
)
def test_context_files_wrong_typed_config_is_clean_error(tmp_path, toml):
    cfg = tmp_path / "gptme.toml"
    cfg.write_text(toml)
    result = CliRunner().invoke(main, ["context", "files", "--config", str(cfg)])
    assert result.exit_code == 1
    assert isinstance(result.exception, SystemExit)  # ClickException, no traceback
    assert str(cfg) in result.output
