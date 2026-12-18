"""User config list-of-string fields must reject wrong types up front.

Mirrors tests/test_project_config_list_types.py for the project layer.
"""

from pathlib import Path

import pytest

from gptme.config.core import Config
from gptme.config.user import InvalidConfigError, load_user_config
from gptme.util import path_with_tilde


@pytest.fixture
def config_file(tmp_path: Path) -> Path:
    return tmp_path / "config.toml"


@pytest.mark.parametrize(
    ("text", "key"),
    [
        ('[plugins]\npaths = "~/plugins"\n', "plugins.paths"),
        ("[plugins]\npaths = [1, 2]\n", "plugins.paths"),
        ('[plugins]\npaths = {a = "x"}\n', "plugins.paths"),
        ('[plugins]\nenabled = "my-plugin"\n', "plugins.enabled"),
        ('[plugins]\nenabled = ["a", 1]\n', "plugins.enabled"),
        ("[plugins]\nenabled = true\n", "plugins.enabled"),
        ('[prompt]\nfiles = "~/AGENTS.md"\n', "prompt.files"),
        ("[prompt]\nfiles = [1]\n", "prompt.files"),
        ('[lessons]\ndirs = "~/lessons"\n', "lessons.dirs"),
        ("[lessons]\ndirs = [5]\n", "lessons.dirs"),
    ],
)
def test_wrong_typed_user_list_is_rejected(config_file: Path, text: str, key: str):
    config_file.write_text(text, encoding="utf-8")
    with pytest.raises(InvalidConfigError, match=f"{key} must be a list of strings"):
        load_user_config(str(config_file))


def test_error_names_the_file(config_file: Path):
    config_file.write_text('[plugins]\npaths = "~/plugins"\n', encoding="utf-8")
    with pytest.raises(InvalidConfigError) as exc:
        load_user_config(str(config_file))
    # The message abbreviates $HOME, which may contain tmp_path.
    assert str(path_with_tilde(config_file)) in str(exc.value)


def test_error_names_the_local_layer_that_set_the_key(config_file: Path):
    config_file.write_text('[plugins]\npaths = ["~/plugins"]\n', encoding="utf-8")
    local = config_file.with_name("config.local.toml")
    local.write_text('[plugins]\nenabled = "my-plugin"\n', encoding="utf-8")
    with pytest.raises(InvalidConfigError, match="plugins.enabled") as exc:
        load_user_config(str(config_file))
    assert "config.local.toml" in str(exc.value)


def test_valid_user_plugin_lists_still_load(config_file: Path):
    config_file.write_text(
        '[plugins]\npaths = ["~/plugins", "/opt/plugins"]\nenabled = ["gptme-tts"]\n',
        encoding="utf-8",
    )
    cfg = load_user_config(str(config_file))
    assert cfg.plugins.paths == ["~/plugins", "/opt/plugins"]
    assert cfg.plugins.enabled == ["gptme-tts"]
    _, enabled = Config(user=cfg).get_plugin_config()
    assert enabled == ["gptme-tts"]


def test_empty_and_missing_user_plugin_lists_still_load(config_file: Path):
    config_file.write_text("[plugins]\nenabled = []\n", encoding="utf-8")
    cfg = load_user_config(str(config_file))
    assert cfg.plugins.paths == []
    assert cfg.plugins.enabled == []


def test_valid_user_prompt_files_and_lesson_dirs_still_load(config_file: Path):
    config_file.write_text(
        '[prompt]\nfiles = ["~/AGENTS.md"]\n[lessons]\ndirs = ["~/lessons"]\n',
        encoding="utf-8",
    )
    cfg = load_user_config(str(config_file))
    assert cfg.prompt.files == ["~/AGENTS.md"]
    assert cfg.lessons is not None
    assert cfg.lessons.dirs == ["~/lessons"]
