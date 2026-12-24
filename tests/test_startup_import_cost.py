"""Guard provider/MCP SDKs from being imported on every gptme start.

Tool discovery (`gptme-util tools list`, every `gptme` run) imports every
built-in tool module, and the SESSION_START hooks touch `gptme.mcp`. Neither
may pull in `anthropic` (~0.5 s) or the MCP SDK (~0.12 s) as a side effect:
a user on another provider, or with no MCP servers configured, would pay for
them on every start.
"""

import os
import subprocess
import sys
from pathlib import Path

import pytest

_REPO_ROOT = str(Path(__file__).parent.parent)


def _run(code: str, tmp_path: Path) -> subprocess.CompletedProcess[str]:
    env = {
        **os.environ,
        "PYTHONPATH": _REPO_ROOT,
        "XDG_CONFIG_HOME": str(tmp_path / "config"),
        "XDG_DATA_HOME": str(tmp_path / "data"),
        "XDG_STATE_HOME": str(tmp_path / "state"),
        "GPTME_LOGS_HOME": str(tmp_path / "logs"),
    }
    return subprocess.run(
        [sys.executable, "-c", code],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
        timeout=120,
        env=env,
    )


@pytest.mark.parametrize(
    ("module", "heavy"),
    [
        ("gptme.tools.autocompact.native_anthropic", "anthropic"),
        ("gptme.mcp", "mcp"),
        ("gptme.mcp.imports", "mcp"),
        ("gptme.tools.mcp", "mcp"),
        # `gptme --version` loads these two; Message alone doubled its time.
        ("gptme.cli.main", "gptme.message"),
        ("gptme.cli.delegate_option", "gptme.message"),
    ],
)
def test_module_does_not_import_heavy_sdk(module: str, heavy: str, tmp_path: Path):
    code = f"import sys, {module}; assert {heavy!r} not in sys.modules, {heavy!r}"
    result = _run(code, tmp_path)
    assert result.returncode == 0, result.stderr


def test_tool_discovery_does_not_import_anthropic(tmp_path: Path):
    code = """
import sys
from gptme.tools import get_available_tools
assert get_available_tools()
assert "anthropic" not in sys.modules, "tool discovery imported anthropic"
"""
    result = _run(code, tmp_path)
    assert result.returncode == 0, result.stderr


def test_mcp_client_still_importable_lazily(tmp_path: Path):
    code = """
import sys
import gptme.mcp as m
assert "mcp" not in sys.modules
client_cls = m.MCPClient          # lazy attribute
from gptme.mcp import MCPClient   # and the from-import form
assert client_cls is MCPClient and client_cls.__name__ == "MCPClient"
assert "mcp" in sys.modules
"""
    result = _run(code, tmp_path)
    assert result.returncode == 0, result.stderr
