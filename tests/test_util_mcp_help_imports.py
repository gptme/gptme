"""`gptme-util mcp ... --help` must not import the MCP SDK (it is only needed to run a command)."""

import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent


@pytest.mark.parametrize("sub", [[], ["list"], ["add"], ["test"], ["serve"]])
def test_mcp_help_does_not_import_mcp_sdk(sub: list[str]) -> None:
    code = (
        "import sys\n"
        "from gptme.cli.cmd_mcp import mcp\n"
        f"try:\n    mcp.main(['--help'] if not {sub!r} else [*{sub!r}, '--help'], standalone_mode=False)\n"
        "except SystemExit:\n    pass\n"
        "bad = [m for m in ('mcp', 'starlette', 'uvicorn', 'pydantic_settings') if m in sys.modules]\n"
        "assert not bad, bad\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        cwd=ROOT,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr[-800:]
