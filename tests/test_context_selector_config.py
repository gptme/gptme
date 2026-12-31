"""Value validation for ``[context.selector]``."""

import pytest

from gptme.config import get_project_config
from gptme.config.user import InvalidConfigError
from gptme.context.selector.config import ContextSelectorConfig
from gptme.context.selector.file_config import FileSelectorConfig


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("max_selected", -1),
        ("max_candidates", -1),
        ("max_selected", "3"),
        ("max_candidates", 2.5),
        ("max_selected", True),
        ("max_tokens", 0),
        ("max_input_bytes", -1),
        ("max_provider_requests", "1"),
        ("strategy", "rules"),
        ("enabled", "false"),
        ("lesson_use_yaml_metadata", "false"),
        ("llm_model", 4),
        ("lesson_priority_boost", "bad"),
        ("lesson_priority_boost", {"high": "2.0"}),
    ],
)
@pytest.mark.parametrize("cls", [ContextSelectorConfig, FileSelectorConfig])
def test_rejects_bad_value(cls, key, value):
    with pytest.raises(ValueError, match=rf"context\.selector\.{key} must be"):
        cls.from_dict({key: value})


@pytest.mark.parametrize(
    ("config", "key"),
    [
        ({"max_input_bytes": 4096}, "max_input_bytes"),
        ({"max_provider_requests": 1}, "max_provider_requests"),
        (
            {"max_input_bytes": 4096, "max_provider_requests": 1, "max_tokens": None},
            "max_tokens",
        ),
    ],
)
def test_rejects_incomplete_request_bounds(
    config: dict[str, int | None], key: str
) -> None:
    with pytest.raises(ValueError, match=rf"^context\.selector\.{key} "):
        ContextSelectorConfig.from_dict(config)


def test_accepts_valid_values():
    config = ContextSelectorConfig.from_dict(
        {
            "strategy": "rule",
            "max_candidates": 0,
            "max_selected": 0,
            "max_tokens": None,
            "lesson_priority_boost": {"high": 2},
        }
    )
    assert config.max_selected == 0


def test_unknown_key_is_ignored_with_a_warning(caplog):
    """``cost_limit_daily`` never limited anything; don't let it look like a cap."""
    config = ContextSelectorConfig.from_dict(
        {"cost_limit_daily": 0.05, "max_selected": 3}
    )
    assert config.max_selected == 3
    assert "['cost_limit_daily'] (ignored)" in caplog.text


def test_no_warning_about_settings_that_gptme_wrote_itself(caplog):
    """The first start of 0.35 to 0.39 saved every default, these three among them."""
    config = ContextSelectorConfig.from_dict(
        {
            "max_selected": 3,
            "cost_limit_daily": 0.3,
            "file_mention_weight": 2.0,
            "file_recency_weight": 1.0,
        }
    )
    assert config.max_selected == 3
    assert not caplog.records


def test_project_config_names_the_file(tmp_path):
    (tmp_path / "gptme.toml").write_text("[context.selector]\nmax_selected = -1\n")

    with pytest.raises(InvalidConfigError, match=r"gptme\.toml.*max_selected"):
        get_project_config(tmp_path)


def test_default_selection_model_is_not_being_retired():
    """Nobody chose this model, so nobody would notice when it is switched off."""
    from gptme.llm.models import get_model

    assert not get_model(ContextSelectorConfig().llm_model).deprecated
