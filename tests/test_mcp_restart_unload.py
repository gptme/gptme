"""A reconnect must not undo an explicit unload or replace a newer load."""

from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from threading import Barrier, Event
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
            if dynamic and reload and not connect_fails:
                assert pending.result(timeout=5) is reloaded
            else:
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


@pytest.mark.parametrize("dynamic", [False, True])
def test_concurrent_restarts_retry_against_the_winning_client(
    dynamic: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    clients: dict[str, MCPClient] = {}
    monkeypatch.setattr(adapter, "_dynamic_servers", clients if dynamic else {})
    monkeypatch.setattr(adapter, "_mcp_clients", {} if dynamic else clients)
    old = MagicMock(spec=MCPClient)
    clients["race-server"] = old
    failed_calls = Barrier(2)
    reconnects = Barrier(2)
    release_loser = Event()
    winner = MagicMock(spec=MCPClient)
    loser = MagicMock(spec=MCPClient)
    winner.call_tool.return_value = "healthy result"

    def fail_call(*args: object) -> None:
        failed_calls.wait(timeout=5)
        raise RuntimeError("connection closed")

    def connect_winner(name: str) -> tuple[ListToolsResult, MagicMock]:
        reconnects.wait(timeout=5)
        return ListToolsResult(tools=[]), MagicMock()

    def connect_loser(name: str) -> tuple[ListToolsResult, MagicMock]:
        reconnects.wait(timeout=5)
        assert release_loser.wait(5), "test did not release second reconnect"
        return ListToolsResult(tools=[]), MagicMock()

    old.call_tool.side_effect = fail_call
    winner.connect.side_effect = connect_winner
    loser.connect.side_effect = connect_loser
    with (
        patch("gptme.mcp.client.MCPClient", side_effect=[winner, loser]),
        ThreadPoolExecutor(max_workers=2) as pool,
    ):
        first = pool.submit(
            adapter._call_mcp_tool_with_retry,
            "race-server",
            "example",
            {},
            Config(),
            clients=clients,
        )

        second = pool.submit(
            adapter._call_mcp_tool_with_retry,
            "race-server",
            "example",
            {},
            Config(),
            clients=clients,
        )
        try:
            # Both reconnects captured old; the first one can publish and retry.
            done, _ = wait([first, second], timeout=5, return_when=FIRST_COMPLETED)
            assert len(done) == 1
            assert done.pop().result() == "healthy result"
        finally:
            release_loser.set()
        assert first.result(timeout=5) == "healthy result"
        assert second.result(timeout=5) == "healthy result"

    assert clients["race-server"] is winner
    loser.close.assert_called_once_with()
    winner.close.assert_not_called()
    assert winner.call_tool.call_count == 2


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
