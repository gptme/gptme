"""Wrong types in hooks.scripts, [plugin] and [lessons] must be reported clearly.

Follows tests/test_user_config_scalar_table_types.py (#6513).
"""

import logging
from pathlib import Path

import pytest

from gptme.config.models import ProjectConfig
from gptme.config.user import (
    InvalidConfigError,
    get_user_config_runtime_path,
    load_user_config,
)
from gptme.util import path_with_tilde


@pytest.fixture
def config_file(tmp_path: Path) -> Path:
    return tmp_path / "config.toml"


@pytest.mark.parametrize(
    ("entry", "message"),
    [
        ('event = "session.start"\ncommand = 5', "command must be a string"),
        ('event = "session.start"\ncommand = ["a"]', "command must be a string"),
        ('event = ["session.start"]\ncommand = "a"', "event must be a string"),
        ('event = "nope"\ncommand = "a"', "unsupported hooks.scripts event"),
        ('event = "session.start"', "invalid hooks.scripts config"),
    ],
)
def test_bad_user_script_hook_names_the_file(config_file: Path, entry, message):
    config_file.write_text(f"[[hooks.scripts]]\n{entry}\n", encoding="utf-8")
    with pytest.raises(InvalidConfigError, match=message) as exc:
        load_user_config(str(config_file))
    assert str(path_with_tilde(config_file)) in str(exc.value)


def test_bad_project_script_hook_command_is_a_value_error():
    hook = {"event": "session.start", "command": 5}
    with pytest.raises(ValueError, match="command must be a string"):
        ProjectConfig.from_dict({"hooks": {"scripts": [hook]}})


@pytest.mark.parametrize("section", ["plugin", "lessons"])
def test_scalar_user_section_warns_and_defaults(config_file: Path, section, caplog):
    config_file.write_text(f'{section} = "x"\n', encoding="utf-8")
    with caplog.at_level(logging.WARNING):
        cfg = load_user_config(str(config_file))
    assert f"[{section}] should be a table, got str" in caplog.text
    assert cfg.plugin == {}
    assert cfg.lessons is None


@pytest.mark.parametrize("section", ["plugin", "lessons"])
def test_scalar_runtime_section_is_rejected(config_file: Path, section):
    """An operator overlay is never replaced by defaults."""
    config_file.write_text("", encoding="utf-8")
    runtime = get_user_config_runtime_path(str(config_file))
    runtime.write_text(f'{section} = "x"\n', encoding="utf-8")
    with pytest.raises(InvalidConfigError, match="should be a table"):
        load_user_config(str(config_file))


def test_project_plugin_scalar_is_dropped_with_a_warning(tmp_path: Path, caplog):
    data = {
        "plugin": {"foo": 5, "retrieval": {"limit": 3}},
        "agent": {"name": "Bob"},
    }
    with caplog.at_level(logging.WARNING):
        cfg = ProjectConfig.from_dict(data, workspace=tmp_path)
    assert cfg.plugin == {"retrieval": {"limit": 3}}
    assert cfg.agent is not None
    assert cfg.agent.name == "Bob"
    assert "plugin.foo in the project config" in caplog.text
    assert "must be a table, got int" in caplog.text
