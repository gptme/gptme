"""A stdio MCP server's stderr goes to a log file, never the terminal."""

import sys
import textwrap
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from gptme.config import MCPServerConfig
from gptme.mcp import client as mcp_client
from gptme.mcp.client import MCPClient, _open_stdio_server_errlog

SERVER = textwrap.dedent(
    """
    import sys
    from mcp.server.fastmcp import FastMCP

    print("[fixture-mcp] starting", file=sys.stderr, flush=True)
    mcp = FastMCP("fixture")

    @mcp.tool()
    def ping() -> str:
        return "pong"

    mcp.run()
    """
)


def test_errlog_name_is_sanitized(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path))
    with _open_stdio_server_errlog("../evil name") as f:
        path = Path(f.name)
    assert path.parent == tmp_path / "gptme" / "mcp"
    assert path.name == ".._evil_name.log"


@pytest.mark.timeout(60)
def test_stdio_server_stderr_goes_to_log(
    tmp_path: Path, monkeypatch, capfd: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path))
    script = tmp_path / "server.py"
    script.write_text(SERVER)
    server = MCPServerConfig(name="fixture", command=sys.executable, args=[str(script)])
    config: Any = SimpleNamespace(mcp=SimpleNamespace(enabled=True, servers=[server]))
    client = MCPClient(config)
    try:
        tools, _ = client.connect("fixture")
        assert [t.name for t in tools.tools] == ["ping"]
    finally:
        client.close()
    assert "[fixture-mcp]" not in capfd.readouterr().err
    log = (tmp_path / "gptme" / "mcp" / "fixture.log").read_text()
    assert "[fixture-mcp] starting" in log


def test_errlog_rotates_when_large(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path))
    monkeypatch.setattr(mcp_client, "MCP_STDERR_LOG_MAX_BYTES", 10)
    log = tmp_path / "gptme" / "mcp" / "big.log"
    log.parent.mkdir(parents=True)
    log.write_text("x" * 20)
    with _open_stdio_server_errlog("big") as f:
        f.write("new")
    assert log.read_text() == "new"
    assert (log.parent / "big.log.1").read_text() == "x" * 20
