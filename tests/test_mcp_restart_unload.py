"""A reconnect must not undo an explicit unload or replace a newer load."""

from concurrent.futures import ThreadPoolExecutor
from threading import Event
from unittest.mock import MagicMock, patch

import pytest
from mcp.types import ListToolsResult

from gptme.config import Config, MCPConfig, MCPServerConfig
from gptme.mcp.client import MCPClient
from gptme.tools import clear_tools
from gptme.tools import mcp_adapter as adapter


@pytest.mark.parametrize("dynamic", [False, True])
@pytest.mark.parametrize("reload", [False, True])
@pytest.mark.parametrize("connect_fails", [False, True])
def test_unload_wins_over_in_flight_restart(
    dynamic: bool, reload: bool, connect_fails: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = Config()
    config.user.mcp = MCPConfig(
        enabled=True,
        servers=[MCPServerConfig(name="race-server", command="unused")],
    )
    clients: dict[str, MCPClient] = {}
    monkeypatch.setattr(adapter, "_dynamic_servers", clients if dynamic else {})
    monkeypatch.setattr(adapter, "_mcp_clients", {} if dynamic else clients)
    monkeypatch.setattr(adapter, "_dynamic_server_tool_names", {})
    monkeypatch.setattr(adapter, "_config_server_tool_names", {})
    monkeypatch.setattr(adapter, "get_config", lambda: config)
    monkeypatch.setattr(adapter, "set_config", lambda _: None)
    old = MagicMock(spec=MCPClient)
    clients["race-server"] = old
    replacement = MagicMock(spec=MCPClient)
    reloaded = MagicMock(spec=MCPClient)
    reloaded.connect.return_value = (ListToolsResult(tools=[]), MagicMock())
    connecting = Event()
    release = Event()

    def connect(name: str) -> tuple[ListToolsResult, MagicMock]:
        connecting.set()
        assert release.wait(5), "test did not release reconnect"
        if connect_fails:
            raise RuntimeError("reconnect failed")
        return ListToolsResult(tools=[]), MagicMock()

    replacement.connect.side_effect = connect
    clear_tools()
    try:
        with (
            patch("gptme.mcp.client.MCPClient", side_effect=[replacement, reloaded]),
            ThreadPoolExecutor(max_workers=1) as pool,
        ):
            pending = pool.submit(adapter._restart_mcp_client, "race-server", config)
            try:
                assert connecting.wait(5), "restart did not reach connect"
                assert "Successfully unloaded" in adapter.unload_mcp_server(
                    "race-server"
                )
                assert "race-server" not in adapter.get_mcp_clients()
                if reload:
                    assert "Successfully loaded" in adapter.load_mcp_server(
                        "race-server"
                    )
            finally:
                release.set()
            error = (
                "reconnect failed" if connect_fails else "changed while reconnecting"
            )
            with pytest.raises(RuntimeError, match=error):
                pending.result(timeout=5)

        replacement.close.assert_called_once_with()
        if reload:
            assert adapter.get_mcp_clients()["race-server"] is reloaded
            reloaded.close.assert_not_called()
            assert config.mcp.servers[0].enabled
        else:
            assert "race-server" not in adapter.get_mcp_clients()
            assert not config.mcp.servers[0].enabled
            with patch("gptme.mcp.client.MCPClient", return_value=reloaded):
                assert "Successfully loaded" in adapter.load_mcp_server("race-server")
            assert adapter.get_mcp_clients()["race-server"] is reloaded
    finally:
        clear_tools()


def test_restart_does_not_connect_an_unloaded_server(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(adapter, "_mcp_clients", {})
    monkeypatch.setattr(adapter, "_dynamic_servers", {})
    with (
        patch("gptme.mcp.client.MCPClient") as client,
        pytest.raises(RuntimeError, match="no longer loaded"),
    ):
        adapter._restart_mcp_client("missing", Config())
    client.assert_not_called()
