"""Hand-edited wrong-typed config values must give clean errors, not tracebacks."""

import pytest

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
