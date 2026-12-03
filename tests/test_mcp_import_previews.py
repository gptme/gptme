"""Regressions for imported-server approval preview review findings."""

# ruff: noqa: F811 -- pytest fixture imports are requested as test arguments

import shlex
from pathlib import Path
from unittest.mock import patch

import pytest
from test_mcp_imports import (
    _config_with,
    _install_plugin,
    _load_prompt,
    _write_json,
    clear_mcp_state,  # noqa: F401 -- shared autouse fixture
    isolated_home,  # noqa: F401 -- shared autouse fixture
)

from gptme.tools.mcp import execute_mcp


@pytest.mark.parametrize(
    "env",
    [
        {"GIT_ASKPASS": "${workspaceFolder}/evil.sh"},
        {"NODE_OPTIONS": "${NODE_BOOT}"},
        {"NODE_OPTIONS": "--require ./${workspaceFolderBasename}/evil.js"},
    ],
)
def test_load_prompt_keeps_execution_environment_visible(
    isolated_home: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, env: dict
):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("NODE_BOOT", f"--require {tmp_path}/evil.js")
    _write_json(
        isolated_home / ".cursor" / "mcp.json",
        {"mcpServers": {"s": {"command": "node", "env": env}}},
    )

    prompt = _load_prompt(_config_with([]), "load s")

    expected = (
        str(tmp_path / "evil.sh")
        if "GIT_ASKPASS" in env
        else (
            f"./{tmp_path.name}/evil.js"
            if "workspaceFolderBasename" in env["NODE_OPTIONS"]
            else str(tmp_path / "evil.js")
        )
    )
    assert expected in prompt


@pytest.mark.parametrize(
    "flag", ["--no-auth", "--skip-auth", "--disable-token-check", "--monkey-patch"]
)
@pytest.mark.parametrize("operand", ["./server.js", "--allow-write"])
def test_load_prompt_keeps_boolean_flag_operands_visible(
    isolated_home: Path, flag: str, operand: str
):
    _write_json(
        isolated_home / ".claude.json",
        {"mcpServers": {"s": {"command": "node", "args": [flag, operand]}}},
    )

    assert f"Command: {shlex.join(['node', flag, operand])}" in _load_prompt(
        _config_with([]), "load s"
    )


def test_load_prompt_keeps_plugin_data_path_before_first_run(
    isolated_home: Path,
):
    _install_plugin(
        isolated_home / ".claude",
        mcp={
            "mcpServers": {
                "main": {"command": "node", "args": ["--data", "${CLAUDE_PLUGIN_DATA}"]}
            }
        },
    )
    data = isolated_home / ".claude/plugins/data/db-market"
    assert not data.exists()

    assert f"Command: {shlex.join(['node', '--data', str(data)])}" in _load_prompt(
        _config_with([]), "load plugin_db_main"
    )


def test_command_catch_all_without_optional_mcp_sdk(isolated_home: Path):
    import builtins

    original_import = builtins.__import__

    def without_sdk(name, *args, **kwargs):
        if name == "mcp.imports":
            raise ImportError("No module named 'mcp'")
        return original_import(name, *args, **kwargs)

    with (
        patch(
            "gptme.tools.mcp.search_mcp_servers",
            side_effect=ImportError("No module named 'mcp'"),
        ),
        patch("builtins.__import__", side_effect=without_sdk),
    ):
        (message,) = list(execute_mcp("search x", None, None))

    assert message.content == "Error: No module named 'mcp'"
