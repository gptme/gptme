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


def test_per_server_string_enabled_is_rejected(config_file: Path):
    """An invalid activation flag must fail closed, not fall back to defaults."""
    config_file.write_text(
        "[mcp]\nenabled = true\n\n"
        '[[mcp.servers]]\nname = "x"\nenabled = "false"\ncommand = "x"\n\n'
        '[[mcp.servers]]\nname = "ok"\nenabled = false\ncommand = "ok"\n',
        encoding="utf-8",
    )
    with pytest.raises(InvalidConfigError, match="must be true or false") as exc:
        load_user_config(str(config_file))
    assert str(path_with_tilde(config_file)) in str(exc.value)


def test_runtime_per_server_string_enabled_fails_loud(config_file: Path):
    # Valid user server so only the runtime parser can catch the quoted flag.
    config_file.write_text(
        "[mcp]\nenabled = true\n\n"
        '[[mcp.servers]]\nname = "ok"\nenabled = true\ncommand = "ok"\n',
        encoding="utf-8",
    )
    get_user_config_runtime_path(str(config_file)).write_text(
        '[[mcp.servers]]\nname = "x"\nenabled = "false"\ncommand = "x"\n',
        encoding="utf-8",
    )
    with pytest.raises(InvalidConfigError, match="must be true or false"):
        load_user_config(str(config_file))


@pytest.mark.parametrize("base_layer", ["main", "runtime"])
@pytest.mark.parametrize("value", ['"false"', '"true"', "0", "1"])
def test_local_non_boolean_enabled_override_fails_closed(
    config_file: Path, base_layer: str, value: str
):
    """A malformed disable override must not leave the lower-layer server on."""
    base_file = (
        config_file
        if base_layer == "main"
        else get_user_config_runtime_path(str(config_file))
    )
    base_file.write_text(
        "[mcp]\nenabled = true\n\n"
        '[[mcp.servers]]\nname = "keep-me"\nenabled = true\ncommand = "server-command"\n',
        encoding="utf-8",
    )
    config_file.with_name("config.local.toml").write_text(
        f'[[mcp.servers]]\nname = "keep-me"\nenabled = {value}\n',
        encoding="utf-8",
    )
    with pytest.raises(InvalidConfigError, match="must be true or false") as exc:
        load_user_config(str(config_file))
    assert "config.local.toml" in str(exc.value)
