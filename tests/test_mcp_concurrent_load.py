"""Concurrent loads of one MCP server must not leak a second client (#5985)."""

from concurrent.futures import ThreadPoolExecutor
from threading import Event
from unittest.mock import MagicMock, patch

import pytest
from mcp.types import ListToolsResult

from gptme.config import Config, MCPConfig, MCPServerConfig
from gptme.mcp.client import MCPClient
from gptme.tools import clear_tools
from gptme.tools import mcp_adapter as adapter


@pytest.fixture
def registry(monkeypatch: pytest.MonkeyPatch) -> dict[str, MCPClient]:
    config = Config()
    config.user.mcp = MCPConfig(
        enabled=True,
        servers=[MCPServerConfig(name="race-server", command="unused")],
    )
    dynamic: dict[str, MCPClient] = {}
    monkeypatch.setattr(adapter, "_dynamic_servers", dynamic)
    monkeypatch.setattr(adapter, "_mcp_clients", {})
    monkeypatch.setattr(adapter, "_dynamic_server_tool_names", {})
    monkeypatch.setattr(adapter, "_config_server_tool_names", {})
    monkeypatch.setattr(adapter, "_loading_servers", set())
    monkeypatch.setattr(adapter, "get_config", lambda: config)
    monkeypatch.setattr(adapter, "set_config", lambda _: None)
    clear_tools()
    return dynamic


@pytest.mark.parametrize("connect_fails", [False, True])
def test_concurrent_load_never_connects_a_second_client(
    registry: dict[str, MCPClient], connect_fails: bool
) -> None:
    connecting = Event()
    release = Event()
    created: list[MagicMock] = []

    def connect(name: str) -> tuple[ListToolsResult, MagicMock]:
        connecting.set()
        assert release.wait(5), "test did not release connect"
        if connect_fails:
            raise RuntimeError("connect failed")
        return ListToolsResult(tools=[]), MagicMock()

    def make_client(*args: object, **kwargs: object) -> MagicMock:
        client = MagicMock(spec=MCPClient)
        client.connect.side_effect = connect
        created.append(client)
        return client

    with (
        patch("gptme.mcp.client.MCPClient", side_effect=make_client),
        ThreadPoolExecutor(1) as pool,
    ):
        first = pool.submit(adapter.load_mcp_server, "race-server")
        assert connecting.wait(5)
        # The first load is inside connect(); a second load of the same name
        # must be refused without starting another client.
        second = adapter.load_mcp_server("race-server")
        release.set()
        first_result = first.result(5)

    assert second == "Server 'race-server' is already being loaded."
    assert len(created) == 1
    if connect_fails:
        assert "Failed to load" in first_result
        assert registry == {}
        created[0].close.assert_called_once()
    else:
        assert "Successfully loaded" in first_result
        assert registry == {"race-server": created[0]}
        created[0].close.assert_not_called()
    # The reservation is released either way.
    assert adapter._loading_servers == set()


def test_failed_load_releases_reservation_for_retry(
    registry: dict[str, MCPClient],
) -> None:
    failing = MagicMock(spec=MCPClient)
    failing.connect.side_effect = RuntimeError("connect failed")
    working = MagicMock(spec=MCPClient)
    working.connect.return_value = (ListToolsResult(tools=[]), MagicMock())

    with patch("gptme.mcp.client.MCPClient", side_effect=[failing, working]):
        assert "Failed to load" in adapter.load_mcp_server("race-server")
        assert "Successfully loaded" in adapter.load_mcp_server("race-server")

    assert registry == {"race-server": working}
    assert adapter.load_mcp_server("race-server") == (
        "Server 'race-server' is already loaded."
    )


def test_create_mcp_tools_skips_a_server_being_loaded(
    registry: dict[str, MCPClient],
) -> None:
    connecting = Event()
    release = Event()
    created: list[MagicMock] = []
    connects = 0

    def connect(name: str) -> tuple[ListToolsResult, MagicMock]:
        nonlocal connects
        connects += 1
        if connects == 1:
            connecting.set()
            assert release.wait(5), "test did not release connect"
        return ListToolsResult(tools=[]), MagicMock()

    def make_client(*args: object, **kwargs: object) -> MagicMock:
        client = MagicMock(spec=MCPClient)
        client.connect.side_effect = connect
        client.tools = ListToolsResult(tools=[])
        created.append(client)
        return client

    with (
        patch("gptme.mcp.client.MCPClient", side_effect=make_client),
        ThreadPoolExecutor(1) as pool,
    ):
        first = pool.submit(adapter.load_mcp_server, "race-server")
        assert connecting.wait(5)
        # A capabilities refresh must not connect a second client while the
        # load is still inside connect() and has not published yet.
        adapter.create_mcp_tools(adapter.get_config())
        release.set()
        first_result = first.result(5)

    assert "Successfully loaded" in first_result
    assert connects == 1
    assert len(created) == 1
    assert adapter._mcp_clients == {}
    assert registry == {"race-server": created[0]}
    assert adapter._loading_servers == set()


@pytest.mark.parametrize("connect_fails", [False, True])
def test_load_skips_a_server_being_created_by_refresh(
    registry: dict[str, MCPClient], connect_fails: bool
) -> None:
    connecting = Event()
    release = Event()
    created: list[MagicMock] = []

    def connect(name: str) -> tuple[ListToolsResult, MagicMock]:
        if not connecting.is_set():
            connecting.set()
            assert release.wait(5), "test did not release connect"
            if connect_fails:
                raise RuntimeError("connect failed")
        return ListToolsResult(tools=[]), MagicMock()

    def make_client(*args: object, **kwargs: object) -> MagicMock:
        client = MagicMock(spec=MCPClient)
        client.connect.side_effect = connect
        client.tools = ListToolsResult(tools=[])
        created.append(client)
        return client

    with (
        patch("gptme.mcp.client.MCPClient", side_effect=make_client),
        ThreadPoolExecutor(1) as pool,
    ):
        first = pool.submit(adapter.create_mcp_tools, adapter.get_config())
        assert connecting.wait(5)
        try:
            second = adapter.load_mcp_server("race-server")
        finally:
            release.set()
        first.result(5)

        assert second == "Server 'race-server' is already being loaded."
        assert len(created) == 1
        assert registry == {}
        assert adapter._loading_servers == set()
        if connect_fails:
            assert adapter._mcp_clients == {}
            created[0].close.assert_called_once()
            assert "Successfully loaded" in adapter.load_mcp_server("race-server")
        else:
            assert adapter._mcp_clients == {"race-server": created[0]}
            created[0].close.assert_not_called()
            assert adapter.load_mcp_server("race-server") == (
                "Server 'race-server' is already loaded."
            )
            adapter.create_mcp_tools(adapter.get_config())
            assert len(created) == 1


def test_concurrent_refreshes_both_receive_tools(
    registry: dict[str, MCPClient],
) -> None:
    from concurrent.futures import TimeoutError

    from mcp.types import Tool

    connecting = Event()
    second_started = Event()
    release = Event()
    listing = ListToolsResult(
        tools=[Tool(name="ping", inputSchema={"type": "object", "properties": {}})]
    )
    client = MagicMock(spec=MCPClient)
    client.tools = listing

    def connect(name: str) -> tuple[ListToolsResult, MagicMock]:
        connecting.set()
        assert release.wait(5), "test did not release connect"
        return listing, MagicMock()

    def refresh_again() -> list[adapter.ToolSpec]:
        second_started.set()
        return adapter.create_mcp_tools(adapter.get_config())

    client.connect.side_effect = connect
    with (
        patch("gptme.mcp.client.MCPClient", return_value=client) as factory,
        ThreadPoolExecutor(2) as pool,
    ):
        first = pool.submit(adapter.create_mcp_tools, adapter.get_config())
        assert connecting.wait(5)
        second = pool.submit(refresh_again)
        assert second_started.wait(5)
        try:
            with pytest.raises(TimeoutError):
                second.result(timeout=0.1)
        finally:
            release.set()
        first_specs = first.result(5)
        second_specs = second.result(5)

    assert [spec.name for spec in first_specs] == ["race-server.ping"]
    assert [spec.name for spec in second_specs] == ["race-server.ping"]
    factory.assert_called_once()
    assert registry == {}
    assert adapter._loading_servers == set()


def test_refresh_replaces_client_after_server_config_changes(
    registry: dict[str, MCPClient],
) -> None:
    from mcp.types import Tool

    listing = ListToolsResult(
        tools=[Tool(name="ping", inputSchema={"type": "object", "properties": {}})]
    )
    created: list[MagicMock] = []

    def make_client(*, config: Config) -> MagicMock:
        client = MagicMock(spec=MCPClient)
        client.config = config
        client.tools = listing
        client.connect.return_value = (listing, MagicMock())
        created.append(client)
        return client

    with patch("gptme.mcp.client.MCPClient", side_effect=make_client):
        config = adapter.get_config()
        adapter.create_mcp_tools(config)
        # In-place edits must be detected too, not just a new Config object.
        assert config.user.mcp is not None
        config.user.mcp.servers[0].command = "changed"
        specs = adapter.create_mcp_tools(config)

    assert len(created) == 2
    created[0].close.assert_called_once()
    assert adapter._mcp_clients == {"race-server": created[1]}
    assert [spec.name for spec in specs] == ["race-server.ping"]


def test_refresh_snapshots_definition_before_connect(
    registry: dict[str, MCPClient],
) -> None:
    from mcp.types import Tool

    connecting = Event()
    release = Event()
    created: list[MagicMock] = []
    listing = ListToolsResult(
        tools=[Tool(name="ping", inputSchema={"type": "object", "properties": {}})]
    )

    def make_client(*, config: Config) -> MagicMock:
        client = MagicMock(spec=MCPClient)
        client.tools = listing

        def connect(name: str) -> tuple[ListToolsResult, MagicMock]:
            connecting.set()
            assert release.wait(5), "test did not release connect"
            return listing, MagicMock()

        client.connect.side_effect = connect
        created.append(client)
        return client

    with (
        patch("gptme.mcp.client.MCPClient", side_effect=make_client),
        ThreadPoolExecutor(1) as pool,
    ):
        config = adapter.get_config()
        first = pool.submit(adapter.create_mcp_tools, config)
        assert connecting.wait(5)
        assert config.user.mcp is not None
        config.user.mcp.servers[0].command = "changed"
        release.set()
        first.result(5)
        specs = adapter.create_mcp_tools(config)

    assert len(created) == 2
    created[0].close.assert_called_once()
    assert adapter._mcp_clients == {"race-server": created[1]}
    assert [spec.name for spec in specs] == ["race-server.ping"]


def test_refresh_reuses_reconnected_client(
    registry: dict[str, MCPClient],
) -> None:
    created: list[MagicMock] = []

    def make_client(**kwargs: object) -> MagicMock:
        client = MagicMock(spec=MCPClient)
        client.tools = ListToolsResult(tools=[])
        client.connect.return_value = (client.tools, MagicMock())
        created.append(client)
        return client

    with patch("gptme.mcp.client.MCPClient", side_effect=make_client):
        config = adapter.get_config()
        adapter.create_mcp_tools(config)
        restarted = adapter._restart_mcp_client("race-server", config)
        adapter.create_mcp_tools(config)

    assert len(created) == 2
    assert adapter._mcp_clients == {"race-server": restarted}
    created[1].close.assert_not_called()
    created[1].copy_session_settings_from.assert_called_once_with(created[0])


def test_restart_waits_for_refresh_replacement(
    registry: dict[str, MCPClient],
) -> None:
    from concurrent.futures import TimeoutError

    connecting = Event()
    release = Event()
    restarting = Event()
    created: list[MagicMock] = []

    def make_client(**kwargs: object) -> MagicMock:
        client = MagicMock(spec=MCPClient)
        client.tools = ListToolsResult(tools=[])
        client.connect.return_value = (client.tools, MagicMock())
        created.append(client)
        if len(created) == 2:

            def connect(name: str) -> tuple[ListToolsResult, MagicMock]:
                connecting.set()
                assert release.wait(5)
                return client.tools, MagicMock()

            client.connect.side_effect = connect
        return client

    def restart(config: Config) -> MCPClient:
        restarting.set()
        return adapter._restart_mcp_client("race-server", config)

    with (
        patch("gptme.mcp.client.MCPClient", side_effect=make_client),
        ThreadPoolExecutor(2) as pool,
    ):
        config = adapter.get_config()
        adapter.create_mcp_tools(config)
        assert config.user.mcp is not None
        config.user.mcp.servers[0].command = "changed"
        refresh = pool.submit(adapter.create_mcp_tools, config)
        assert connecting.wait(5)
        reconnect = pool.submit(restart, config)
        assert restarting.wait(5)
        try:
            with pytest.raises(TimeoutError):
                reconnect.result(timeout=0.1)
        finally:
            release.set()
        refresh.result(5)
        replacement = reconnect.result(5)

    assert adapter._mcp_clients == {"race-server": replacement}
    assert len(created) == 3
    created[0].close.assert_called_once()
    created[1].close.assert_called_once()
    created[2].close.assert_not_called()
    assert adapter._loading_servers == set()


@pytest.mark.parametrize("strict", [False, True])
def test_failed_stale_client_close_does_not_poison_refresh(
    registry: dict[str, MCPClient], strict: bool
) -> None:
    old = MagicMock(spec=MCPClient)
    old.tools = ListToolsResult(tools=[])
    old.connect.return_value = (old.tools, MagicMock())
    replacement = MagicMock(spec=MCPClient)
    replacement.tools = ListToolsResult(tools=[])
    replacement.connect.return_value = (replacement.tools, MagicMock())
    config = adapter.get_config()
    with patch("gptme.mcp.client.MCPClient", side_effect=[old, replacement]):
        adapter.create_mcp_tools(config)
        old.close.side_effect = RuntimeError("close failed")
        assert config.user.mcp is not None
        config.user.mcp.servers[0].command = "changed"
        if strict:
            with pytest.raises(RuntimeError, match="close failed"):
                adapter.create_mcp_tools(config, strict=True)
        else:
            adapter.create_mcp_tools(config)
        assert adapter._mcp_clients == {}
        adapter.create_mcp_tools(config, strict=strict)

    assert adapter._mcp_clients == {"race-server": replacement}
    old.close.assert_called_once()
    assert adapter._loading_servers == set()


def test_refresh_tracks_reconnected_tool_names_for_unload(
    registry: dict[str, MCPClient],
) -> None:
    from mcp.types import Tool

    from gptme.tools import get_tool, load_dynamic_tool_specs

    clients = []
    for name in ("ping", "pong"):
        client = MagicMock(spec=MCPClient)
        client.tools = ListToolsResult(
            tools=[Tool(name=name, inputSchema={"type": "object", "properties": {}})]
        )
        client.connect.return_value = (client.tools, MagicMock())
        clients.append(client)
    config = adapter.get_config()
    with patch("gptme.mcp.client.MCPClient", side_effect=clients):
        adapter.create_mcp_tools(config)
        adapter._restart_mcp_client("race-server", config)
        load_dynamic_tool_specs(adapter.create_mcp_tools(config))
        assert get_tool("race-server.pong") is not None
        adapter.unload_mcp_server("race-server")

    assert get_tool("race-server.pong") is None
    clients[1].close.assert_called_once()


@pytest.mark.parametrize("replacement_fails", [False, True])
def test_changed_definition_removes_previous_tools(
    registry: dict[str, MCPClient], replacement_fails: bool
) -> None:
    from mcp.types import Tool

    from gptme.tools import (
        _get_available_tools_cache,
        _set_available_tools_cache,
        get_tool,
        load_dynamic_tool_specs,
    )

    old = MagicMock(spec=MCPClient)
    old.tools = ListToolsResult(
        tools=[Tool(name="ping", inputSchema={"type": "object", "properties": {}})]
    )
    old.connect.return_value = (old.tools, MagicMock())
    replacement = MagicMock(spec=MCPClient)
    replacement.tools = ListToolsResult(
        tools=[Tool(name="pong", inputSchema={"type": "object", "properties": {}})]
    )
    replacement.connect.return_value = (replacement.tools, MagicMock())
    if replacement_fails:
        replacement.connect.side_effect = RuntimeError("replacement failed")
    config = adapter.get_config()
    with patch("gptme.mcp.client.MCPClient", side_effect=[old, replacement]):
        initial_specs = adapter.create_mcp_tools(config)
        load_dynamic_tool_specs(initial_specs)
        _set_available_tools_cache(initial_specs)
        assert get_tool("race-server.ping") is not None
        assert config.user.mcp is not None
        config.user.mcp.servers[0].command = "changed"
        load_dynamic_tool_specs(adapter.create_mcp_tools(config))

    # Previously registered specs must disappear even if replacement fails.
    assert get_tool("race-server.ping") is None
    assert _get_available_tools_cache() == []
    old.close.assert_called_once()
    if replacement_fails:
        assert adapter._mcp_clients == {}
        assert "race-server" not in adapter._config_server_tool_names
        assert get_tool("race-server.pong") is None
        replacement.close.assert_called_once()
    else:
        assert get_tool("race-server.pong") is not None
        assert adapter._config_server_tool_names["race-server"] == ["race-server.pong"]
        assert "Successfully unloaded" in adapter.unload_mcp_server("race-server")
        assert get_tool("race-server.pong") is None
