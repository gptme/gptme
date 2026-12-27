"""A reconnect must not undo an explicit unload or replace a newer load."""

import asyncio
import inspect
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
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
            if dynamic and reload:
                # Unload+reload published a live client in the same registry
                # the stale reconnect captured. Both connect success and
                # connect failure must retry against that winner.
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


@pytest.mark.parametrize("dynamic", [False, True])
def test_failed_concurrent_reconnect_retries_against_the_winning_client(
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
        raise RuntimeError("reconnect failed")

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


@pytest.mark.parametrize("dynamic", [False, True])
@pytest.mark.parametrize("unload", [False, True])
@pytest.mark.parametrize("both_fail", [False, True])
def test_failed_reconnect_does_not_detach_an_in_flight_peer(
    dynamic: bool, unload: bool, both_fail: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = Config()
    config.user.mcp = MCPConfig(
        enabled=True,
        servers=[MCPServerConfig(name="race-server", command="unused")],
    )
    old = MagicMock(spec=MCPClient)
    clients = {"race-server": old}
    monkeypatch.setattr(adapter, "_dynamic_servers", clients if dynamic else {})
    monkeypatch.setattr(adapter, "_mcp_clients", {} if dynamic else clients)
    monkeypatch.setattr(adapter, "_dynamic_server_tool_names", {})
    monkeypatch.setattr(adapter, "_config_server_tool_names", {})
    monkeypatch.setattr(adapter, "get_config", lambda: config)
    monkeypatch.setattr(adapter, "set_config", lambda _: None)
    reconnects = Barrier(2)
    first_connecting = Event()
    release_peer = Event()
    failed = MagicMock(spec=MCPClient)
    peer = MagicMock(spec=MCPClient)

    def fail_connect(name: str) -> None:
        first_connecting.set()
        reconnects.wait(timeout=5)
        raise RuntimeError("reconnect failed")

    def peer_connect(name: str) -> tuple[ListToolsResult, MagicMock]:
        reconnects.wait(timeout=5)
        assert release_peer.wait(5)
        if both_fail:
            raise RuntimeError("peer reconnect failed")
        return ListToolsResult(tools=[]), MagicMock()

    failed.connect.side_effect = fail_connect
    peer.connect.side_effect = peer_connect
    with (
        patch("gptme.mcp.client.MCPClient", side_effect=[failed, peer]),
        ThreadPoolExecutor(max_workers=2) as pool,
    ):
        first = pool.submit(adapter._restart_mcp_client, "race-server", config, old)
        assert first_connecting.wait(5)
        second = pool.submit(adapter._restart_mcp_client, "race-server", config, old)
        try:
            with pytest.raises(RuntimeError, match="^reconnect failed$"):
                first.result(timeout=5)
            # The failed caller may fail, but must not disable its peer's server.
            assert clients.get("race-server") is old
            assert config.mcp.servers[0].enabled
            if unload:
                assert "Successfully unloaded" in adapter.unload_mcp_server(
                    "race-server"
                )
                assert not clients
        finally:
            release_peer.set()
        if both_fail or unload:
            with pytest.raises(
                RuntimeError, match="peer reconnect failed|changed while reconnecting"
            ):
                second.result(timeout=5)
        else:
            assert second.result(timeout=5) is peer

    failed.close.assert_called_once_with()
    if both_fail or unload:
        assert not clients
        assert not config.mcp.servers[0].enabled
        peer.close.assert_called_once_with()
    else:
        assert clients["race-server"] is peer
        assert config.mcp.servers[0].enabled
        peer.close.assert_not_called()


@pytest.mark.parametrize("dynamic", [False, True])
def test_staggered_failure_does_not_close_the_winning_client(
    dynamic: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    clients: dict[str, MCPClient] = {}
    monkeypatch.setattr(adapter, "_dynamic_servers", clients if dynamic else {})
    monkeypatch.setattr(adapter, "_mcp_clients", {} if dynamic else clients)
    old = MagicMock(spec=MCPClient)
    clients["race-server"] = old
    failed_calls = Barrier(2)
    retry_started = Event()
    stale_failure_handled = Event()
    winner_closed = Event()
    winner = MagicMock(spec=MCPClient)
    winner.connect.return_value = (ListToolsResult(tools=[]), MagicMock())
    winner.close.side_effect = winner_closed.set

    def fail_call(*args: object) -> None:
        caller = failed_calls.wait(timeout=5)
        if caller == 1:
            assert retry_started.wait(5)
        raise RuntimeError("connection closed")

    def retry_call(*args: object) -> str:
        retry_started.set()
        assert stale_failure_handled.wait(5)
        if winner_closed.is_set():
            raise RuntimeError("connection closed")
        return "healthy result"

    old.call_tool.side_effect = fail_call
    winner.call_tool.side_effect = retry_call
    restart = adapter._restart_mcp_client

    def reconnect(
        server_name: str,
        config: Config,
        failed_client: MCPClient | None = None,
        clients=None,
    ) -> MCPClient:
        try:
            if failed_client is None:
                return restart(server_name, config)
            return restart(server_name, config, failed_client, clients)
        finally:
            if retry_started.is_set():
                stale_failure_handled.set()

    with (
        patch("gptme.mcp.client.MCPClient", return_value=winner) as constructor,
        patch.object(adapter, "_restart_mcp_client", side_effect=reconnect),
        ThreadPoolExecutor(max_workers=2) as pool,
    ):
        pending = [
            pool.submit(
                adapter._call_mcp_tool_with_retry,
                "race-server",
                "example",
                {},
                Config(),
                clients=clients,
            )
            for _ in range(2)
        ]
        assert [call.result(timeout=5) for call in pending] == [
            "healthy result",
            "healthy result",
        ]
    constructor.assert_called_once()
    winner.close.assert_not_called()
    assert clients["race-server"] is winner


@pytest.mark.parametrize("failed_restart", [False, True])
def test_slow_unload_close_does_not_block_another_server(
    failed_restart: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = Config()
    slow = MagicMock(spec=MCPClient)
    other = MagicMock(spec=MCPClient)
    clients = {"slow": slow, "other": other}
    monkeypatch.setattr(adapter, "_mcp_clients", clients)
    monkeypatch.setattr(adapter, "_dynamic_servers", {})
    monkeypatch.setattr(adapter, "_config_server_tool_names", {})
    monkeypatch.setattr(adapter, "get_config", lambda: config)
    closing = Event()
    release_close = Event()
    replacement = MagicMock(spec=MCPClient)
    replacement.connect.side_effect = RuntimeError("reconnect failed")
    closes = 0

    def close() -> None:
        nonlocal closes
        closes += 1
        # A failed restart closes the old client once before reconnecting.
        if closes == (2 if failed_restart else 1):
            closing.set()
            assert release_close.wait(5)

    slow.close.side_effect = close
    with (
        patch("gptme.mcp.client.MCPClient", return_value=replacement),
        ThreadPoolExecutor(max_workers=2) as pool,
    ):
        pending: Future[MCPClient] | Future[str]
        if failed_restart:
            pending = pool.submit(adapter._restart_mcp_client, "slow", config)
        else:
            pending = pool.submit(adapter.unload_mcp_server, "slow")
        try:
            assert closing.wait(5)
            assert "slow" not in clients
            unrelated = pool.submit(adapter.unload_mcp_server, "other")
            assert "Successfully unloaded" in unrelated.result(timeout=1)
        finally:
            release_close.set()
        if failed_restart:
            with pytest.raises(RuntimeError, match="reconnect failed"):
                pending.result(timeout=5)
        else:
            result = pending.result(timeout=5)
            assert isinstance(result, str)
            assert "Successfully unloaded" in result
    other.close.assert_called_once_with()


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


def test_call_during_in_flight_restart_retries_on_the_replacement(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """#5988: a sibling call that finds the closed client reconnects and retries.

    The restarting call keeps the closed client registered while its handshake
    runs, so a concurrent call reaches ``call_tool`` with no session.
    """
    from gptme.mcp.client import MCPNotConnectedError, _is_connection_error

    config = Config()
    config.user.mcp = MCPConfig(
        enabled=True,
        servers=[MCPServerConfig(name="race-server", command="unused")],
    )
    clients: dict[str, MCPClient] = {}
    monkeypatch.setattr(adapter, "_mcp_clients", clients)
    monkeypatch.setattr(adapter, "_dynamic_servers", {})
    old = MCPClient(config=config)  # real client: no session, like a closed one
    clients["race-server"] = old
    slow = MagicMock(spec=MCPClient)
    fast = MagicMock(spec=MCPClient)
    fast.connect.return_value = (ListToolsResult(tools=[]), MagicMock())
    fast.call_tool.return_value = "ok"
    connecting = Event()
    release = Event()

    def slow_connect(name: str) -> tuple[ListToolsResult, MagicMock]:
        connecting.set()
        assert release.wait(5), "test did not release reconnect"
        return ListToolsResult(tools=[]), MagicMock()

    slow.connect.side_effect = slow_connect
    with pytest.raises(MCPNotConnectedError) as info:
        old.call_tool("tool", {})
    assert _is_connection_error(info.value)

    with (
        patch("gptme.mcp.client.MCPClient", side_effect=[slow, fast]),
        ThreadPoolExecutor(max_workers=1) as pool,
    ):
        pending = pool.submit(adapter._restart_mcp_client, "race-server", config)
        try:
            assert connecting.wait(5), "restart did not reach connect"
            assert clients["race-server"] is old
            result = adapter._call_mcp_tool_with_retry(
                "race-server", "tool", {}, config, max_retries=1
            )
        finally:
            release.set()
        assert pending.result(timeout=5) is fast

    assert result == "ok"
    assert clients["race-server"] is fast
    slow.close.assert_called()


def test_closed_mid_call_is_not_a_retryable_connection_error() -> None:
    """Cancellation during a sent call keeps the plain error: the tool may have run."""
    from gptme.mcp.client import _is_connection_error

    client = MCPClient(config=Config())
    started = False

    async def cancel_mid_call() -> None:
        nonlocal started
        started = True
        task = asyncio.current_task()
        assert task is not None
        task.cancel()
        await asyncio.sleep(0)

    try:
        with pytest.raises(RuntimeError, match="^MCP client is closed$") as info:
            client._run_async(cancel_mid_call())
        assert started
        assert not _is_connection_error(info.value)
        assert client._operation is None
    finally:
        client.close()


@pytest.mark.parametrize(
    ("method", "args"),
    [
        ("call_tool", ("example", {})),
        ("list_resources", ()),
        ("read_resource", ("file:///example",)),
        ("list_resource_templates", ()),
        ("list_prompts", ()),
        ("get_prompt", ("example",)),
    ],
)
def test_sessionless_requests_are_retryable(method: str, args: tuple) -> None:
    """Every request guard reports a pre-send failure, not an uncertain call."""
    from gptme.mcp.client import MCPNotConnectedError, _is_connection_error

    client = MCPClient(config=Config())
    try:
        with pytest.raises(MCPNotConnectedError, match="Not connected") as info:
            getattr(client, method)(*args)
        assert _is_connection_error(info.value)
    finally:
        client.close()


@pytest.mark.parametrize("closed_loop", [False, True])
def test_closed_client_rejects_and_closes_unsent_coroutine(closed_loop: bool) -> None:
    from gptme.mcp.client import MCPNotConnectedError, _is_connection_error

    client = MCPClient(config=Config())
    started = False

    async def request() -> None:
        nonlocal started
        started = True

    coro = request()
    if closed_loop:
        client.loop.close()
    else:
        client._closing.set()
    try:
        with pytest.raises(MCPNotConnectedError, match="MCP client is closed") as info:
            client._run_async(coro)
        assert _is_connection_error(info.value)
        assert not started
        assert inspect.getcoroutinestate(coro) == inspect.CORO_CLOSED
    finally:
        client.close()
