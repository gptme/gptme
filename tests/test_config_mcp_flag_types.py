"""Project and conversation ``[mcp]`` flags must be real booleans.

A quoted ``"false"`` is a non-empty string and therefore truthy, so it would
silently leave MCP on. Companion to tests/test_user_config_bool_types.py
(gptme/gptme#6642).
"""

import logging
from pathlib import Path

import pytest
import tomlkit

from gptme.config.chat import ChatConfig
from gptme.config.models import MCPConfig, ProjectConfig, _merge_mcp
from gptme.config.project import get_project_config
from gptme.config.user import InvalidConfigError, load_user_config
from gptme.util import path_with_tilde

USER_MCP_ON = MCPConfig(enabled=True, auto_start=True)


@pytest.mark.parametrize("key", ["enabled", "auto_start"])
@pytest.mark.parametrize("value", ["false", "no", 0, 1, None])
def test_from_dict_rejects_non_boolean_flag(key: str, value):
    with pytest.raises(ValueError, match=f"mcp.{key} must be true or false"):
        MCPConfig.from_dict({key: value})


@pytest.mark.parametrize("key", ["enabled", "auto_start"])
def test_project_non_boolean_flag_disables(key: str, caplog: pytest.LogCaptureFixture):
    with caplog.at_level(logging.WARNING):
        config = ProjectConfig.from_dict({"mcp": {key: "false"}})

    assert config.mcp is not None
    assert getattr(config.mcp, key) is False
    # Explicit, so it also overrides a user-level ``true``.
    merged = _merge_mcp(USER_MCP_ON, config.mcp)
    assert merged is not None
    assert getattr(merged, key) is False
    assert f"mcp.{key} in the project config must be true or false" in caplog.text


@pytest.mark.parametrize("bad_file", ["gptme.toml", "gptme.local.toml"])
def test_project_warning_names_the_file(
    tmp_path: Path, bad_file: str, caplog: pytest.LogCaptureFixture
):
    (tmp_path / "gptme.toml").write_text("[mcp]\nenabled = true\n", encoding="utf-8")
    (tmp_path / bad_file).write_text('[mcp]\nenabled = "false"\n', encoding="utf-8")

    with caplog.at_level(logging.WARNING):
        config = get_project_config(tmp_path)

    assert config is not None
    assert config.mcp is not None
    assert config.mcp.enabled is False
    assert f"mcp.enabled in {path_with_tilde(tmp_path / bad_file)} must be" in (
        caplog.text
    )


def test_saved_chat_non_boolean_flag_disables_and_is_saved_as_false(
    tmp_path: Path,
):
    config_file = tmp_path / "config.toml"
    config_file.write_text(
        '[mcp]\nenabled = "false"\nauto_start = true\n\n'
        '[[mcp.servers]]\nname = "s"\ncommand = "/bin/false"\n',
        encoding="utf-8",
    )

    config = ChatConfig.from_logdir(tmp_path)

    assert config.mcp is not None
    assert config.mcp.enabled is False
    assert config.mcp.auto_start is True
    assert [s.name for s in config.mcp.servers] == ["s"]
    assert not config._degraded

    config.save()
    saved = tomlkit.loads(config_file.read_text(encoding="utf-8")).unwrap()
    assert saved["mcp"]["enabled"] is False
    assert saved["mcp"]["auto_start"] is True


@pytest.mark.parametrize("bad_file", ["config.toml", "config.local.toml"])
def test_user_table_shaped_servers_rejected(tmp_path: Path, bad_file: str):
    """[mcp.servers.NAME] is not [[mcp.servers]]; silently dropping it
    would leave a server the user meant to disable enabled (#7026)."""
    (tmp_path / "config.toml").write_text(
        "[mcp]\nenabled = true\n\n[[mcp.servers]]\n"
        'name = "s"\ncommand = "/bin/false"\n',
        encoding="utf-8",
    )
    (tmp_path / bad_file).write_text(
        "[mcp.servers.s]\nenabled = false\n", encoding="utf-8"
    )

    with pytest.raises(InvalidConfigError) as excinfo:
        load_user_config(str(tmp_path / "config.toml"))

    assert str(path_with_tilde(tmp_path / bad_file)) in str(excinfo.value)
    assert "[[mcp.servers]]" in str(excinfo.value)


@pytest.mark.parametrize("bad_file", ["gptme.toml", "gptme.local.toml"])
def test_project_table_shaped_servers_rejected(tmp_path: Path, bad_file: str):
    (tmp_path / "gptme.toml").write_text(
        "[mcp]\nenabled = true\n\n[[mcp.servers]]\n"
        'name = "s"\ncommand = "/bin/false"\n',
        encoding="utf-8",
    )
    (tmp_path / bad_file).write_text(
        "[mcp.servers.s]\nenabled = false\n", encoding="utf-8"
    )

    with pytest.raises(InvalidConfigError) as excinfo:
        get_project_config(tmp_path)

    assert str(path_with_tilde(tmp_path / bad_file)) in str(excinfo.value)
    assert "[[mcp.servers]]" in str(excinfo.value)
