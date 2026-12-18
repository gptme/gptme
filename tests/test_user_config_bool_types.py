"""User config boolean flags must reject non-boolean values up front.

A quoted ``"false"`` is a non-empty string and therefore truthy, so
``enabled = "false"`` would silently turn MCP or context on. Companion to
tests/test_user_config_list_types.py (SuperuserLabs/bob-orbit#159).
"""

from pathlib import Path

import pytest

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
    ("text", "key"),
    [
        ('[mcp]\nenabled = "false"\n', "mcp.enabled"),
        ('[mcp]\nauto_start = "false"\n', "mcp.auto_start"),
        ("[mcp]\nenabled = 0\n", "mcp.enabled"),
        ('[context]\nenabled = "false"\n', "context.enabled"),
        ("[context]\nenabled = 1\n", "context.enabled"),
    ],
)
def test_non_boolean_user_flag_is_rejected(config_file: Path, text: str, key: str):
    config_file.write_text(text, encoding="utf-8")
    with pytest.raises(InvalidConfigError, match=f"{key} must be true or false"):
        load_user_config(str(config_file))


def test_error_names_the_file(config_file: Path):
    config_file.write_text('[context]\nenabled = "false"\n', encoding="utf-8")
    with pytest.raises(InvalidConfigError) as exc:
        load_user_config(str(config_file))
    assert str(path_with_tilde(config_file)) in str(exc.value)


def test_error_names_the_local_layer_that_set_the_key(config_file: Path):
    config_file.write_text("[mcp]\nenabled = true\n", encoding="utf-8")
    local = config_file.with_name("config.local.toml")
    local.write_text('[mcp]\nauto_start = "false"\n', encoding="utf-8")
    with pytest.raises(InvalidConfigError, match="mcp.auto_start") as exc:
        load_user_config(str(config_file))
    assert "config.local.toml" in str(exc.value)


@pytest.mark.parametrize("section", ["mcp", "context"])
def test_runtime_overlay_string_flag_fails_loud(config_file: Path, section: str):
    # The user file sets a valid value, so only the runtime check can catch it.
    config_file.write_text(f"[{section}]\nenabled = true\n", encoding="utf-8")
    get_user_config_runtime_path(str(config_file)).write_text(
        f'[{section}]\nenabled = "false"\n', encoding="utf-8"
    )
    with pytest.raises(
        InvalidConfigError, match=f"{section}.enabled must be true or false"
    ):
        load_user_config(str(config_file))


@pytest.mark.parametrize("value", ["true", "false"])
def test_real_booleans_still_load(config_file: Path, value: str):
    config_file.write_text(
        f"[mcp]\nenabled = {value}\nauto_start = {value}\n"
        f"[context]\nenabled = {value}\n",
        encoding="utf-8",
    )
    cfg = load_user_config(str(config_file))
    assert cfg.mcp is not None
    assert cfg.mcp.enabled is (value == "true")
    assert cfg.mcp.auto_start is (value == "true")
    assert cfg.context.enabled is (value == "true")


def test_missing_flags_keep_defaults(config_file: Path):
    config_file.write_text("[mcp]\n[context]\n", encoding="utf-8")
    cfg = load_user_config(str(config_file))
    assert cfg.mcp is not None
    assert cfg.mcp.enabled is False
    assert cfg.mcp.auto_start is False
