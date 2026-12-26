"""What somebody sees when a first MCP server hangs, chats on stdout or isn't approved."""

import logging
import sys
from pathlib import Path

import pytest
from click.testing import CliRunner

from gptme.cli.util import main as util_main
from gptme.config import Config, MCPConfig, MCPServerConfig, UserConfig, trust
from gptme.mcp import client as mcp_client
from gptme.mcp.client import MCPClient
from gptme.mcp.imports import IMPORT_ENV_VAR

GREETING_SERVER = """
print("Starting my server v1 ...", flush=True)
from mcp.server.fastmcp import FastMCP
mcp = FastMCP("fixture")

@mcp.tool()
def ping() -> str:
    return "pong"

mcp.run()
"""


def _client(name: str, code: str) -> MCPClient:
    server = MCPServerConfig(name=name, command=sys.executable, args=["-c", code])
    return MCPClient(
        Config(user=UserConfig(mcp=MCPConfig(enabled=True, servers=[server])))
    )


@pytest.fixture(autouse=True)
def state_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))


def test_hanging_server_is_named_while_waiting(monkeypatch, caplog):
    monkeypatch.setattr(mcp_client, "MCP_SLOW_START_NOTICE_S", 0.2)
    monkeypatch.setattr(mcp_client, "MCP_INITIALIZE_STDIO_TIMEOUT_S", 1.0)
    client = _client("sleepy", "import time; time.sleep(60)")
    try:
        with (
            caplog.at_level(logging.WARNING),
            pytest.raises(TimeoutError, match="no answer within 1 seconds"),
        ):
            client.connect("sleepy")
    finally:
        client.close()
    assert "Still waiting for MCP server sleepy to start" in caplog.text


def test_connect_on_a_closed_client_still_says_not_connected():
    client = _client("chatty", GREETING_SERVER)
    client.loop.close()
    with pytest.raises(mcp_client.MCPNotConnectedError):
        client.connect("chatty")


def test_greeting_on_stdout_is_one_warning(caplog):
    client = _client("chatty", GREETING_SERVER)
    try:
        with caplog.at_level(logging.WARNING):
            tools, _ = client.connect("chatty")
    finally:
        client.close()
    assert [tool.name for tool in tools.tools] == ["ping"]
    (record,) = [r for r in caplog.records if r.name == "mcp.client.stdio"]
    assert record.levelno == logging.WARNING
    assert record.exc_info is None
    assert "not an MCP message" in record.getMessage()
    assert "Still waiting" not in caplog.text


@pytest.mark.parametrize("project_enabled", [False, True])
@pytest.mark.parametrize("globally_enabled", [False, True])
@pytest.mark.parametrize(
    ("command", "exit_code"), [("list", 0), ("test", 1), ("info", 1)]
)
def test_unapproved_project_server_is_not_called_missing(
    tmp_path, monkeypatch, project_enabled, globally_enabled, command, exit_code
):
    monkeypatch.setattr(trust, "_launcher_trusts_all", False)
    monkeypatch.setattr(trust, "_trust_db_path", lambda: tmp_path / "trust.toml")
    # Keep this machine's Claude, Codex and Cursor servers out of the result.
    monkeypatch.setenv(IMPORT_ENV_VAR, "0")
    monkeypatch.setattr(
        "gptme.config.core.load_user_config",
        lambda: UserConfig(mcp=MCPConfig(enabled=globally_enabled)),
    )
    (tmp_path / "gptme.toml").write_text(
        f"[mcp]\nenabled = {str(project_enabled).lower()}\n"
        '[[mcp.servers]]\nname = "notes"\ncommand = "must-not-run"\n'
    )
    monkeypatch.chdir(tmp_path)

    args = ["mcp", command] + ([] if command == "list" else ["notes"])
    result = CliRunner().invoke(util_main, args)

    assert result.exit_code == exit_code
    assert "not approved yet: notes" in result.output
    assert "start `gptme` in this directory" in result.output
    for wrong in ("No MCP servers", "not found", "registries"):
        assert wrong not in result.output
    # Approval alone would leave MCP off, so `list` and `test` say that as well.
    if command != "info":
        assert ("MCP is disabled" in result.output) == (not project_enabled)
