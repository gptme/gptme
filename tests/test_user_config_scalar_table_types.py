"""User config scalar-string and table fields must reject wrong types up front.

Follows tests/test_user_config_list_types.py (#6502): wrong-typed values raise
InvalidConfigError naming the config layer, instead of failing later with an
AttributeError while building the prompt or reading plugin settings.
"""

from pathlib import Path

import pytest

from gptme.config.user import InvalidConfigError, load_user_config
from gptme.util import path_with_tilde


@pytest.fixture
def config_file(tmp_path: Path) -> Path:
    return tmp_path / "config.toml"


@pytest.mark.parametrize(
    ("text", "key"),
    [
        ("[prompt]\nabout_user = 5\n", "prompt.about_user"),
        ('[prompt]\nabout_user = ["x"]\n', "prompt.about_user"),
        ("[prompt]\nabout_user = true\n", "prompt.about_user"),
        ("[prompt]\nresponse_preference = 5\n", "prompt.response_preference"),
        ("[user]\nabout = 5\n", "user.about"),
        ("[user]\nabout = 1.5\n", "user.about"),
        ("[user]\nresponse_preference = 5\n", "user.response_preference"),
        ("[user]\nresponse_preference = {a = 1}\n", "user.response_preference"),
        ("[user]\nname = 5\n", "user.name"),
        ("[user]\navatar = 5\n", "user.avatar"),
    ],
)
def test_wrong_typed_user_string_is_rejected(config_file: Path, text: str, key: str):
    config_file.write_text(text, encoding="utf-8")
    with pytest.raises(InvalidConfigError, match=f"{key} must be a string"):
        load_user_config(str(config_file))


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ('[prompt]\nproject = "x"\n', "prompt.project must be a table"),
        ("[prompt]\nproject = 5\n", "prompt.project must be a table"),
        ("[prompt.project]\nmyproj = 5\n", "prompt.project.myproj must be a string"),
        (
            '[prompt.project]\nmyproj = ["a"]\n',
            "prompt.project.myproj must be a string",
        ),
        ("[plugin]\nretrieval = 5\n", "plugin.retrieval must be a table"),
        ('[plugin]\nretrieval = "x"\n', "plugin.retrieval must be a table"),
        ("[plugin]\nretrieval = [1]\n", "plugin.retrieval must be a table"),
    ],
)
def test_wrong_typed_user_table_is_rejected(config_file: Path, text: str, message: str):
    config_file.write_text(text, encoding="utf-8")
    with pytest.raises(InvalidConfigError, match=message):
        load_user_config(str(config_file))


def test_error_names_the_file(config_file: Path):
    config_file.write_text("[user]\nabout = 5\n", encoding="utf-8")
    with pytest.raises(InvalidConfigError) as exc:
        load_user_config(str(config_file))
    # The message abbreviates $HOME, which may contain tmp_path.
    assert str(path_with_tilde(config_file)) in str(exc.value)


def test_error_names_the_local_layer_that_set_the_key(config_file: Path):
    config_file.write_text('[user]\nabout = "ok"\n', encoding="utf-8")
    local = config_file.with_name("config.local.toml")
    local.write_text("[plugin]\nretrieval = 5\n", encoding="utf-8")
    with pytest.raises(InvalidConfigError, match="plugin.retrieval") as exc:
        load_user_config(str(config_file))
    assert "config.local.toml" in str(exc.value)


def test_valid_user_strings_and_tables_still_load(config_file: Path):
    config_file.write_text(
        '[user]\nname = "Erik"\nabout = "About me."\n'
        'response_preference = "Short."\navatar = "~/me.png"\n'
        '[prompt]\nabout_user = "Legacy about."\n'
        'response_preference = "Legacy pref."\n'
        '[prompt.project]\ngptme = "About gptme."\n'
        '[plugin.retrieval]\nbackend = "qmd"\nlimit = 5\nenabled = true\n',
        encoding="utf-8",
    )
    cfg = load_user_config(str(config_file))
    assert cfg.user.name == "Erik"
    assert cfg.user.about == "About me."
    assert cfg.user.response_preference == "Short."
    assert cfg.user.avatar == "~/me.png"
    assert cfg.prompt.project["gptme"] == "About gptme."
    assert cfg.plugin == {"retrieval": {"backend": "qmd", "limit": 5, "enabled": True}}


def test_empty_and_missing_user_strings_and_tables_still_load(config_file: Path):
    config_file.write_text(
        '[user]\nabout = ""\nresponse_preference = ""\n[prompt.project]\n',
        encoding="utf-8",
    )
    cfg = load_user_config(str(config_file))
    assert cfg.user.about == ""
    assert cfg.user.response_preference == ""
    assert cfg.prompt.project == {}
    assert cfg.plugin == {}

    config_file.write_text("", encoding="utf-8")
    cfg = load_user_config(str(config_file))
    assert cfg.user.name == "User"
    assert cfg.prompt.project == {}


def test_bad_project_prompt_blames_the_layer_that_set_it(config_file: Path):
    """A valid entry in config.local.toml must not draw the blame for a bad
    entry in config.toml; both survive the merge under the same table."""
    config_file.write_text("[prompt.project]\nbad = 5\n", encoding="utf-8")
    local = config_file.with_name("config.local.toml")
    local.write_text('[prompt.project]\ngood = "ok"\n', encoding="utf-8")
    with pytest.raises(InvalidConfigError) as exc:
        load_user_config(str(config_file))
    msg = str(exc.value)
    assert str(path_with_tilde(config_file)) in msg
    assert str(path_with_tilde(local)) not in msg
    assert "prompt.project.bad must be a string" in msg
