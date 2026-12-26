"""Tests for gptme-server --tools parsing (parity with the main CLI's `none`)."""

import os
import subprocess
import sys
from pathlib import Path

import pytest

pytest.importorskip(
    "flask", reason="flask not installed, install server extras (-E server)"
)

from gptme.server.cli import _parse_tools_allowlist


def test_none_flag_returns_none():
    # Flag not passed -> use default tools.
    assert _parse_tools_allowlist(None) is None


def test_tools_none_disables_all_tools():
    # `--tools none` must disable all tools, like the main `gptme` CLI,
    # instead of crashing with "Tool 'none' not found".
    assert _parse_tools_allowlist("none") == []
    assert _parse_tools_allowlist("NONE") == []
    assert _parse_tools_allowlist(" none ") == []


def test_regular_tool_list_is_split_and_stripped():
    assert _parse_tools_allowlist("read,shell") == ["read", "shell"]
    assert _parse_tools_allowlist(" read , shell ") == ["read", "shell"]
    assert _parse_tools_allowlist("read,,shell,") == ["read", "shell"]


def test_none_cannot_be_combined_with_other_tools():
    import click

    with pytest.raises(click.UsageError):
        _parse_tools_allowlist("read,none")


@pytest.mark.parametrize("key", [{}, {"OPENAI_API_KEY": "sk-test"}])
def test_an_invalid_tool_allowlist_ends_the_start_with_one_line(tmp_path, key):
    # Without a key the server starts a second time, in setup mode.
    repo = Path(__file__).resolve().parents[1]
    env = {
        name: os.environ[name] for name in ("PATH", "SYSTEMROOT") if name in os.environ
    }
    env.update(
        HOME=str(tmp_path),
        USERPROFILE=str(tmp_path),
        XDG_CONFIG_HOME=str(tmp_path / ".config"),
        PYTHONPATH=str(repo),
        PYTHON_DOTENV_DISABLED="1",
        TOOL_ALLOWLIST="-shell,save",
        **key,
    )
    result = subprocess.run(
        [sys.executable, "-m", "gptme.server", "serve", "--port", "0"],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
        timeout=60,
    )

    assert result.returncode == 1
    assert "Error: Invalid TOOL_ALLOWLIST '-shell,save'" in result.stderr
    assert "Traceback" not in result.stdout + result.stderr
