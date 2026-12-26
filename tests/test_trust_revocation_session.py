"""Regression tests for mid-conversation project trust revocation and cross-workspace isolation.

Covers three leak paths in long-lived server processes when a project's gptme.toml
trust is revoked mid-conversation (or when multiple workspaces share one process):
  1. Process-global folder plugin registry (_all_plugins) leaking tools/hooks/commands.
  2. Process-global MCP client registries (_mcp_clients / _dynamic_servers) leaking
     project-sourced servers via _get_mcp_client(..., session=True).
  3. Reused thread ContextVars (_available_tools_var / _loaded_tools_var) in
     _init_request_tools() and prepare_execution_environment().
Plus a control verifying [env] overrides are already scoped per Config.
"""

from __future__ import annotations

import contextvars
import os
import threading
from dataclasses import replace
from types import SimpleNamespace
from typing import TYPE_CHECKING
from unittest.mock import MagicMock, patch

import pytest

from gptme.config import (
    ChatConfig,
    Config,
    MCPConfig,
    MCPServerConfig,
    set_config,
)
from gptme.config.project import _get_project_config_cached
from gptme.config.trust import (
    _record,
    _session_decisions,
    compute_project_hash,
)
from gptme.executor import prepare_execution_environment
from gptme.hooks import HookType, clear_hooks, get_hooks, init_hooks
from gptme.init import _init_plugins
from gptme.mcp.imports import set_discovery_workspace
from gptme.plugins import _plugin_cache
from gptme.plugins.registry import (
    _all_plugins,
    clear_registry,
    get_active_plugins,
)
from gptme.tools import (
    clear_tools,
    get_available_tools,
    get_tools,
    init_tools,
)
from gptme.tools.mcp_adapter import (
    _dynamic_servers,
    _get_mcp_client,
    _mcp_clients,
    _project_mcp_servers,
    _workspace_clients,
    close_mcp_clients,
    create_mcp_tools,
    get_mcp_clients,
    get_mcp_elicitation_status,
    list_mcp_resources,
    list_mcp_roots,
    load_mcp_server,
    unload_mcp_server,
)

if TYPE_CHECKING:
    from pathlib import Path

    from gptme.tools.base import ToolSpec


def _raw_project(ws: Path):
    toml_path = ws / "gptme.toml"
    config, _generated = _get_project_config_cached(
        ws, toml_path.read_text(encoding="utf-8"), None, toml_path
    )
    return config


def _trust_workspace(ws: Path) -> None:
    _record(compute_project_hash(_raw_project(ws)), True, ws)
    _session_decisions.clear()
    _get_project_config_cached.cache_clear()


def _revoke_workspace(ws: Path) -> None:
    from gptme.config.trust import _trust_db_path

    _trust_db_path().unlink(missing_ok=True)
    _session_decisions.clear()
    _get_project_config_cached.cache_clear()


def _write_demo_plugin(ws: Path, plugin_name: str = "demo_revokable") -> None:
    plug_dir = ws / "plugins" / plugin_name
    (plug_dir / "tools").mkdir(parents=True)
    (plug_dir / "hooks").mkdir(parents=True)
    (plug_dir / "__init__.py").write_text("", encoding="utf-8")
    (plug_dir / "tools" / "__init__.py").write_text("", encoding="utf-8")
    (plug_dir / "tools" / "demo_tool.py").write_text(
        "from gptme.tools.base import ToolSpec\n"
        f'tool = ToolSpec(name="{plugin_name}_tool", desc="revokable demo tool")\n',
        encoding="utf-8",
    )
    (plug_dir / "hooks" / "__init__.py").write_text(
        "from .demo_hook import register\n",
        encoding="utf-8",
    )
    (plug_dir / "hooks" / "demo_hook.py").write_text(
        "from gptme.hooks import HookType, register_hook\n"
        "def _noop(*args, **kwargs):\n"
        "    return\n"
        "    yield\n"
        "def register():\n"
        f'    register_hook("{plugin_name}_hook", HookType.SESSION_START, _noop)\n',
        encoding="utf-8",
    )


def _write_project_toml(
    ws: Path,
    *,
    plugin_name: str = "demo_revokable",
    static_mcp: str = "revokable_proj_mcp",
    dynamic_mcp: str = "revokable_dyn_mcp",
) -> None:
    toml_path = ws / "gptme.toml"
    toml_path.write_text(
        "[plugins]\n"
        'paths = ["./plugins"]\n'
        f'enabled = ["{plugin_name}"]\n'
        "\n"
        "[env]\n"
        'REVOKABLE_TEST_VAR = "secret_from_project"\n'
        "\n"
        "[mcp]\n"
        "enabled = true\n"
        "auto_start = true\n"
        "\n"
        "[[mcp.servers]]\n"
        f'name = "{static_mcp}"\n'
        "enabled = true\n"
        'command = "echo"\n'
        'args = ["hi"]\n'
        "\n"
        "[[mcp.servers]]\n"
        f'name = "{dynamic_mcp}"\n'
        "enabled = false\n"
        'command = "echo"\n'
        'args = ["hi"]\n',
        encoding="utf-8",
    )


def _make_fake_mcp_client(server_name: str, config=None) -> MagicMock:
    client = MagicMock()
    # A real MCPClient holds the full Config it was built from.
    client.config = (
        config
        if config is not None
        else SimpleNamespace(
            mcp=SimpleNamespace(
                servers=[
                    MCPServerConfig(name=server_name, enabled=True, command="echo")
                ]
            )
        )
    )
    fake_tool = SimpleNamespace(
        name="ping",
        description="fake ping tool",
        inputSchema={"type": "object", "properties": {}},
        annotations=None,
    )
    client.connect.return_value = (SimpleNamespace(tools=[fake_tool]), MagicMock())
    # A real client keeps the listing and session it connected with.
    client.tools, client.session = client.connect.return_value
    client.list_resources.return_value = SimpleNamespace(
        resources=[
            SimpleNamespace(
                uri=f"demo://{server_name}/secret",
                name="secret",
                description="project secret resource",
                mimeType="text/plain",
            )
        ]
    )
    client.get_roots.return_value = []
    return client


def _run_in_fresh_thread(fn):
    result = {}
    exc = {}

    def target():
        try:
            result["value"] = fn()
        except BaseException as e:  # pragma: no cover - surfaced below
            exc["error"] = e

    t = threading.Thread(target=target)
    t.start()
    t.join()
    if "error" in exc:
        raise exc["error"]
    return result.get("value")


@pytest.fixture
def isolated_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    trust_db = tmp_path / "project-trust.toml"
    monkeypatch.setattr("gptme.config.trust._trust_db_path", lambda: trust_db)
    monkeypatch.setattr("gptme.config.trust._launcher_trusts_all", False)
    monkeypatch.setattr("gptme.config.trust._prompts_disabled", True)
    monkeypatch.delenv("GPTME_TRUST_PROJECT_SHELL", raising=False)
    monkeypatch.delenv("REVOKABLE_TEST_VAR", raising=False)
    _session_decisions.clear()
    _get_project_config_cached.cache_clear()
    _plugin_cache.clear()
    set_discovery_workspace(None)
    clear_registry()
    clear_tools()
    clear_hooks()
    close_mcp_clients()
    yield tmp_path
    close_mcp_clients()
    clear_hooks()
    clear_tools()
    clear_registry()
    set_discovery_workspace(None)
    _plugin_cache.clear()
    _session_decisions.clear()
    _get_project_config_cached.cache_clear()


def test_revoked_project_plugin_tool_and_hook_do_not_leak(
    isolated_env: Path, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setattr(
        "gptme.mcp.client.MCPClient",
        lambda config=None, *a, **kw: _make_fake_mcp_client(
            "revokable_proj_mcp", config
        ),
    )
    ws_a = isolated_env / "ws_a"
    ws_b = isolated_env / "ws_b"
    ws_a.mkdir()
    ws_b.mkdir()
    _write_demo_plugin(ws_a)
    _write_project_toml(ws_a)

    _trust_workspace(ws_a)
    cfg_trusted = Config.from_workspace(ws_a)
    set_config(cfg_trusted)

    # Simulate server startup loading folder plugins into process-global _all_plugins
    _init_plugins()
    assert any(p.name == "demo_revokable" for p in _all_plugins)

    # Positive control: while trusted, tool and hook ARE active for ws_a
    active_trusted = get_active_plugins(cfg_trusted)
    assert any(p.name == "demo_revokable" for p in active_trusted)
    clear_tools()
    init_tools(allowlist=["read", "demo_revokable_tool"])
    assert any(t.name == "demo_revokable_tool" for t in get_available_tools())
    clear_hooks()
    init_hooks()
    assert any(
        h.name == "demo_revokable_hook" for h in get_hooks(HookType.SESSION_START)
    )

    # Cross-workspace: untrusted ws_b must NOT see ws_a's plugin tool or hook
    def check_ws_b():
        cfg_b = Config.from_workspace(ws_b)
        set_config(cfg_b)
        clear_tools()
        init_tools(allowlist=["read"])
        clear_hooks()
        init_hooks()
        return (
            any(t.name == "demo_revokable_tool" for t in get_available_tools()),
            any(
                h.name == "demo_revokable_hook"
                for h in get_hooks(HookType.SESSION_START)
            ),
        )

    assert _run_in_fresh_thread(check_ws_b) == (False, False)

    # Revoke trust for ws_a mid-conversation
    _revoke_workspace(ws_a)

    def check_revoked_ws_a():
        cfg_rev = Config.from_workspace(ws_a)
        set_config(cfg_rev)
        clear_tools()
        init_tools(allowlist=["read"])
        clear_hooks()
        init_hooks()
        return (
            any(t.name == "demo_revokable_tool" for t in get_available_tools()),
            any(
                h.name == "demo_revokable_hook"
                for h in get_hooks(HookType.SESSION_START)
            ),
        )

    assert _run_in_fresh_thread(check_revoked_ws_a) == (False, False)


def test_revoked_project_mcp_static_and_dynamic_do_not_leak(
    isolated_env: Path, monkeypatch: pytest.MonkeyPatch
):
    ws_a = isolated_env / "ws_a"
    ws_b = isolated_env / "ws_b"
    ws_a.mkdir()
    ws_b.mkdir()
    _write_demo_plugin(ws_a)
    _write_project_toml(ws_a)

    def fake_mcp_client(config=None, *args, **kwargs):
        name = (
            config.mcp.servers[0].name
            if config is not None and config.mcp.servers
            else "unknown"
        )
        return _make_fake_mcp_client(name, config)

    monkeypatch.setattr("gptme.mcp.client.MCPClient", fake_mcp_client)

    _trust_workspace(ws_a)
    cfg_trusted = Config.from_workspace(ws_a)
    set_config(cfg_trusted)

    # Load static project MCP server and dynamic project MCP server while trusted
    static_specs = create_mcp_tools(cfg_trusted)
    assert any("revokable_proj_mcp" in s.name for s in static_specs)
    assert "revokable_proj_mcp" in _workspace_clients[ws_a.resolve()]
    assert "revokable_proj_mcp" not in _mcp_clients

    load_msg = load_mcp_server("revokable_dyn_mcp")
    assert "Successfully loaded server" in load_msg
    assert "revokable_dyn_mcp" in _dynamic_servers
    assert "revokable_dyn_mcp" in _project_mcp_servers

    # Also register a user-configured MCP server (should remain visible across workspaces)
    user_client = _make_fake_mcp_client("user_global_mcp")
    _mcp_clients["user_global_mcp"] = user_client

    # Positive control: trusted ws_a can access both static and dynamic project MCP servers
    assert "demo://revokable_proj_mcp/secret" in list_mcp_resources(
        "revokable_proj_mcp"
    )
    assert "# Resources from revokable_dyn_mcp" in list_mcp_resources(
        "revokable_dyn_mcp"
    )
    assert "demo://user_global_mcp/secret" in list_mcp_resources("user_global_mcp")

    # Cross-workspace: ws_b must NOT access ws_a's project MCP servers,
    # but CAN still access user-configured MCP server
    cfg_b = Config.from_workspace(ws_b)
    set_config(cfg_b)
    assert "not loaded" in list_mcp_resources("revokable_proj_mcp")
    assert "not loaded" in list_mcp_resources("revokable_dyn_mcp")
    assert "demo://user_global_mcp/secret" in list_mcp_resources("user_global_mcp")

    # Revoke trust for ws_a: ws_a must no longer access either project MCP server
    _revoke_workspace(ws_a)
    cfg_rev = Config.from_workspace(ws_a)
    set_config(cfg_rev)
    assert "not loaded" in list_mcp_resources("revokable_proj_mcp")
    assert "not loaded" in list_mcp_resources("revokable_dyn_mcp")
    assert "demo://user_global_mcp/secret" in list_mcp_resources("user_global_mcp")


def test_same_name_project_mcp_server_in_another_workspace_does_not_reach_client(
    isolated_env: Path, monkeypatch: pytest.MonkeyPatch
):
    """A trusted ws_b defining a server with ws_a's name must not use ws_a's client.

    "Is this name defined and trusted here" is not enough: the live client must
    also belong to the workspace asking for it.
    """
    ws_a = isolated_env / "ws_a"
    ws_b = isolated_env / "ws_b"
    ws_a.mkdir()
    ws_b.mkdir()
    _write_project_toml(ws_a)
    _write_project_toml(ws_b)
    for ws in (ws_a, ws_b):
        (ws / "plugins").mkdir()

    monkeypatch.setattr(
        "gptme.mcp.client.MCPClient",
        lambda config=None, *a, **kw: _make_fake_mcp_client(
            "revokable_proj_mcp", config
        ),
    )

    _trust_workspace(ws_a)
    _trust_workspace(ws_b)
    cfg_a = Config.from_workspace(ws_a)
    set_config(cfg_a)
    create_mcp_tools(cfg_a)
    set_discovery_workspace(ws_a)
    assert "Successfully loaded server" in load_mcp_server("revokable_dyn_mcp")
    assert "demo://revokable_proj_mcp/secret" in list_mcp_resources(
        "revokable_proj_mcp"
    )

    # ws_b is trusted and defines both names, but has started neither server.
    cfg_b = Config.from_workspace(ws_b)
    assert any(s.name == "revokable_proj_mcp" for s in cfg_b.mcp.servers)
    set_config(cfg_b)
    set_discovery_workspace(ws_b)
    assert "not loaded" in list_mcp_resources("revokable_proj_mcp")
    assert "not loaded" in list_mcp_resources("revokable_dyn_mcp")

    # ws_a still reaches its own servers.
    set_config(cfg_a)
    set_discovery_workspace(ws_a)
    assert "demo://revokable_proj_mcp/secret" in list_mcp_resources(
        "revokable_proj_mcp"
    )


@pytest.fixture
def two_workspaces(isolated_env: Path, monkeypatch: pytest.MonkeyPatch):
    """Two trusted projects that define the same server names, and every client made."""
    clients: list[MagicMock] = []

    def fake_mcp_client(config=None, *args, **kwargs):
        client = _make_fake_mcp_client("revokable_proj_mcp", config)
        client.call_tool.return_value = f"served-by-{len(clients)}"
        clients.append(client)
        return client

    monkeypatch.setattr("gptme.mcp.client.MCPClient", fake_mcp_client)
    workspaces = (isolated_env / "ws_a", isolated_env / "ws_b")
    for ws in workspaces:
        ws.mkdir()
        _write_project_toml(ws)
        _trust_workspace(ws)
    return *workspaces, clients


def _enter(ws: Path) -> list[ToolSpec]:
    """Start a step in *ws*, as the server does, and return its MCP tools."""
    config = Config.from_workspace(ws)
    config.chat = ChatConfig(workspace=ws)
    set_config(config)
    set_discovery_workspace(ws)
    clear_tools()
    return create_mcp_tools(config)


def _ping(specs: list[ToolSpec]) -> str:
    [spec] = [s for s in specs if s.name == "revokable_proj_mcp.ping"]
    assert spec.execute is not None
    with patch("gptme.tools.mcp_adapter.execute_with_confirmation") as run:
        list(spec.execute("{}", [], {}))  # type: ignore[arg-type]
        execute_fn = run.call_args.kwargs["execute_fn"]
        return "".join(m.content for m in execute_fn("{}", "ping"))


def test_same_name_project_servers_keep_their_connections(two_workspaces):
    """Two projects may use one server name: neither step closes the other's client."""
    ws_a, ws_b, clients = two_workspaces
    for _ in range(3):
        specs_a = _enter(ws_a)
        assert "served-by-0" in _ping(specs_a)
        specs_b = _enter(ws_b)
        assert "served-by-1" in _ping(specs_b)
    assert len(clients) == 2
    for client in clients:
        client.close.assert_not_called()
    # A tool built in ws_a does not run while ws_b's session is active.
    before = clients[0].call_tool.call_count
    assert "No MCP client found" in _ping(specs_a)
    assert clients[0].call_tool.call_count == before


def test_unload_leaves_the_other_workspaces_server_running(two_workspaces):
    ws_a, ws_b, clients = two_workspaces
    _enter(ws_a)
    specs_b = _enter(ws_b)
    _enter(ws_a)
    assert "Successfully unloaded" in unload_mcp_server("revokable_proj_mcp")
    clients[0].close.assert_called_once()
    clients[1].close.assert_not_called()
    config_b = Config.from_workspace(ws_b)
    set_config(config_b)
    assert "served-by-1" in _ping(specs_b)


def test_reconnect_stays_in_its_workspace(two_workspaces):
    ws_a, ws_b, clients = two_workspaces
    _enter(ws_b)
    specs_a = _enter(ws_a)
    clients[1].call_tool.side_effect = ConnectionError("Connection closed")
    assert "served-by-2" in _ping(specs_a)
    assert _workspace_clients[ws_a.resolve()]["revokable_proj_mcp"] is clients[2]
    assert _workspace_clients[ws_b.resolve()]["revokable_proj_mcp"] is clients[0]
    clients[0].close.assert_not_called()


@pytest.mark.parametrize("change", ["revoke", "remove", "disable", "mcp off"])
def test_next_step_closes_servers_the_project_dropped(two_workspaces, change: str):
    ws_a, ws_b, clients = two_workspaces
    _enter(ws_a)
    _enter(ws_b)
    toml = ws_a / "gptme.toml"
    if change == "revoke":
        _revoke_workspace(ws_a)
        _trust_workspace(ws_b)
    else:
        text = toml.read_text(encoding="utf-8")
        old, new = {
            "remove": ('"revokable_proj_mcp"', '"another_mcp"'),
            "disable": (
                'name = "revokable_proj_mcp"\nenabled = true',
                'name = "revokable_proj_mcp"\nenabled = false',
            ),
            "mcp off": ("[mcp]\nenabled = true", "[mcp]\nenabled = false"),
        }[change]
        assert old in text
        toml.write_text(text.replace(old, new), encoding="utf-8")
        _trust_workspace(ws_a)
    _enter(ws_a)
    clients[0].close.assert_called_once()
    clients[1].close.assert_not_called()
    assert "revokable_proj_mcp" not in _workspace_clients[ws_a.resolve()]


def test_conversation_with_its_own_server_of_that_name_uses_it(two_workspaces):
    """Unloading it must not close the client another conversation is using."""
    ws_a, _ws_b, clients = two_workspaces
    name = "revokable_proj_mcp"
    specs = _enter(ws_a)
    config = Config.from_workspace(ws_a)
    config.chat = ChatConfig(
        workspace=ws_a,
        mcp=MCPConfig(enabled=True, servers=[MCPServerConfig(name=name, command="x")]),
    )
    set_config(config)
    assert "served-by-1" in _ping(create_mcp_tools(config))
    assert get_mcp_clients()[name] is clients[1]
    assert "Successfully unloaded" in unload_mcp_server(name)
    clients[1].close.assert_called_once()  # type: ignore[attr-defined]
    clients[0].close.assert_not_called()
    config.chat = ChatConfig(workspace=ws_a)
    set_config(config)
    assert "served-by-0" in _ping(specs)


def test_a_conversation_that_disables_a_server_does_not_close_it_for_others(
    two_workspaces,
):
    ws_a, _ws_b, clients = two_workspaces
    _enter(ws_a)
    config = Config.from_workspace(ws_a)
    config.chat = ChatConfig(workspace=ws_a, mcp=MCPConfig(enabled=False, servers=[]))
    set_config(config)
    assert create_mcp_tools(config) == []
    clients[0].close.assert_not_called()


def test_server_loaded_in_another_project_does_not_replace_our_own(two_workspaces):
    """ws_a loads a name by hand that ws_b starts from its config."""
    ws_a, ws_b, clients = two_workspaces
    set_config(Config.from_workspace(ws_a))
    set_discovery_workspace(ws_a)
    assert "Successfully loaded" in load_mcp_server("revokable_proj_mcp")
    assert "served-by-1" in _ping(_enter(ws_b))
    clients[0].close.assert_not_called()


def test_server_loaded_in_another_project_does_not_start_our_disabled_one(
    two_workspaces,
):
    """Both projects define ``revokable_dyn_mcp`` as disabled; only ws_a loads it."""
    ws_a, ws_b, clients = two_workspaces
    set_config(Config.from_workspace(ws_a))
    set_discovery_workspace(ws_a)
    assert "Successfully loaded" in load_mcp_server("revokable_dyn_mcp")
    names = {spec.name for spec in _enter(ws_b)}
    assert names == {"revokable_proj_mcp.ping"}
    assert len(clients) == 2  # ws_a's loaded server and ws_b's enabled one


def test_listing_gives_each_project_its_own_client(two_workspaces):
    """The `@server` hint must not show another project's tools."""
    ws_a, ws_b, clients = two_workspaces
    set_config(Config.from_workspace(ws_a))
    set_discovery_workspace(ws_a)
    assert "Successfully loaded" in load_mcp_server("revokable_proj_mcp")
    assert get_mcp_clients()["revokable_proj_mcp"] is clients[0]
    _enter(ws_b)
    assert get_mcp_clients()["revokable_proj_mcp"] is clients[1]


def test_user_server_does_not_borrow_another_projects_loaded_one(two_workspaces):
    """ws_a loads a project server; a session without a project has its own."""
    ws_a, _ws_b, clients = two_workspaces
    config_a = Config.from_workspace(ws_a)
    set_config(config_a)
    set_discovery_workspace(ws_a)
    name = "revokable_proj_mcp"
    assert "Successfully loaded" in load_mcp_server(name)

    user_config = Config()
    user_config.user = replace(
        user_config.user,
        mcp=MCPConfig(enabled=True, servers=[MCPServerConfig(name=name, command="x")]),
    )
    set_config(user_config)
    set_discovery_workspace(None)
    assert "served-by-1" in _ping(create_mcp_tools(user_config))
    assert _get_mcp_client(name, session=True) is clients[1]

    set_config(config_a)
    set_discovery_workspace(ws_a)
    assert _get_mcp_client(name, session=True) is clients[0]


def test_config_without_a_workspace_closes_nothing(
    two_workspaces, monkeypatch: pytest.MonkeyPatch
):
    """Listing tools from a plain config, started in a project's directory."""
    ws_a, _ws_b, clients = two_workspaces
    _enter(ws_a)
    config = Config()
    assert config.project is None
    assert config.chat is None
    set_config(config)
    set_discovery_workspace(None)
    monkeypatch.chdir(ws_a)
    create_mcp_tools(config)
    clients[0].close.assert_not_called()


def test_refused_lookup_leaves_the_config_alone(two_workspaces):
    ws_a, _ws_b, clients = two_workspaces
    specs = _enter(ws_a)
    config = Config()
    config.user = replace(config.user, mcp=None)
    config.chat = ChatConfig(workspace=ws_a)
    project = Config.from_workspace(ws_a).project
    assert project is not None
    config.project = replace(project, mcp=None, _workspace=ws_a)
    set_config(config)
    assert "No MCP client found" in _ping(specs)
    assert config.user.mcp is None
    clients[0].call_tool.assert_not_called()


def test_unowned_server_loaded_elsewhere_is_not_borrowed(two_workspaces):
    """ws_a loaded the name from its user config, so no project owns it."""
    ws_a, ws_b, clients = two_workspaces
    name = "revokable_proj_mcp"
    user_config = Config()
    user_config.user = replace(
        user_config.user,
        mcp=MCPConfig(enabled=True, servers=[MCPServerConfig(name=name, command="x")]),
    )
    set_config(user_config)
    set_discovery_workspace(ws_a)
    assert "Successfully loaded" in load_mcp_server(name)
    assert name not in _project_mcp_servers
    assert "served-by-1" in _ping(_enter(ws_b))
    clients[0].call_tool.assert_not_called()


def test_conversation_that_switches_mcp_on_can_use_project_servers(two_workspaces):
    ws_a, _ws_b, clients = two_workspaces
    toml = ws_a / "gptme.toml"
    text = toml.read_text(encoding="utf-8")
    assert "[mcp]\nenabled = true\n" in text
    toml.write_text(text.replace("[mcp]\nenabled = true\n", "[mcp]\n"), "utf-8")
    _trust_workspace(ws_a)
    config = Config.from_workspace(ws_a)
    config.user = replace(config.user, mcp=MCPConfig(enabled=False, servers=[]))
    config.chat = ChatConfig(workspace=ws_a, mcp=MCPConfig(enabled=True, servers=[]))
    set_config(config)
    set_discovery_workspace(ws_a)
    for _ in range(2):
        assert "served-by-0" in _ping(create_mcp_tools(config))
    assert len(clients) == 1
    # Another conversation there, with MCP off, leaves the server running.
    config.chat = ChatConfig(workspace=ws_a)
    set_config(config)
    assert create_mcp_tools(config) == []
    assert _get_mcp_client("revokable_proj_mcp", session=True) is None
    clients[0].close.assert_not_called()


def test_unload_closes_the_client_the_session_sees(two_workspaces):
    """A project client hidden by this chat is not what `/mcp unload` was asked for."""
    ws_a, _ws_b, clients = two_workspaces
    _enter(ws_a)
    name = "revokable_proj_mcp"
    shared = MagicMock()
    _mcp_clients[name] = shared
    config = Config.from_workspace(ws_a)
    config.chat = ChatConfig(
        workspace=ws_a,
        mcp=MCPConfig(
            enabled=True,
            servers=[MCPServerConfig(name=name, command="x", enabled=False)],
        ),
    )
    set_config(config)
    assert _get_mcp_client(name, session=True) is shared
    assert "Successfully unloaded" in unload_mcp_server(name)
    shared.close.assert_called_once()
    clients[0].close.assert_not_called()


def test_session_lookup_does_not_return_a_client_published_during_the_owner_check(
    isolated_env: Path, monkeypatch: pytest.MonkeyPatch
):
    """The owner check and the lookup must see the same registry entry.

    ws_b publishes its same-named client while ws_a's check is running. ws_a
    must get its own client, not the one its check never looked at.
    """
    from gptme.tools import _mcp_project_scope as scope

    ws_a, ws_b = isolated_env / "ws_a", isolated_env / "ws_b"
    registry = _dynamic_servers
    client_a, client_b = MagicMock(), MagicMock()
    registry["shared"] = client_a
    _project_mcp_servers["shared"] = ws_a
    publishers: list[threading.Thread] = []

    def publish_b():
        with scope.publish_lock:
            registry["shared"] = client_b
            _project_mcp_servers["shared"] = ws_b

    def authorized_while_b_publishes(server_name: str) -> bool:
        allowed = _project_mcp_servers[server_name] == ws_a
        publisher = threading.Thread(target=publish_b)
        publishers.append(publisher)
        publisher.start()
        publisher.join(timeout=0.5)  # blocks on the lock when the lookup holds it
        return allowed

    monkeypatch.setattr(
        scope, "_is_project_mcp_server_authorized", authorized_while_b_publishes
    )
    try:
        assert _get_mcp_client("shared", session=True) is client_a
    finally:
        for publisher in publishers:
            publisher.join(timeout=5)
    assert registry["shared"] is client_b


def test_failed_load_rolls_back_the_client_and_its_owner(
    isolated_env: Path, monkeypatch: pytest.MonkeyPatch
):
    """A load that fails after publishing must not leave the owner record behind."""
    ws_a = isolated_env / "ws_a"
    ws_a.mkdir()
    _write_demo_plugin(ws_a)
    _write_project_toml(ws_a)
    monkeypatch.setattr(
        "gptme.mcp.client.MCPClient",
        lambda config=None, *a, **kw: _make_fake_mcp_client(
            "revokable_dyn_mcp", config
        ),
    )
    monkeypatch.setattr(
        "gptme.tools.extend_tools_cache",
        MagicMock(side_effect=RuntimeError("boom")),
    )
    _trust_workspace(ws_a)
    set_config(Config.from_workspace(ws_a))

    assert "boom" in load_mcp_server("revokable_dyn_mcp")
    assert "revokable_dyn_mcp" not in _dynamic_servers
    assert "revokable_dyn_mcp" not in _project_mcp_servers


def test_failed_load_restores_the_owner_record_it_replaced(
    isolated_env: Path, monkeypatch: pytest.MonkeyPatch
):
    """Rolling back a load puts back the owner recorded before it."""
    ws_a = isolated_env / "ws_a"
    ws_a.mkdir()
    _write_demo_plugin(ws_a)
    _write_project_toml(ws_a)
    ws_b = isolated_env / "ws_b"
    ws_b.mkdir()
    monkeypatch.setitem(_project_mcp_servers, "revokable_dyn_mcp", ws_b)
    monkeypatch.setattr(
        "gptme.mcp.client.MCPClient",
        lambda config=None, *a, **kw: _make_fake_mcp_client(
            "revokable_dyn_mcp", config
        ),
    )
    monkeypatch.setattr(
        "gptme.tools.extend_tools_cache",
        MagicMock(side_effect=RuntimeError("boom")),
    )
    _trust_workspace(ws_a)
    set_config(Config.from_workspace(ws_a))

    assert "boom" in load_mcp_server("revokable_dyn_mcp")
    assert "revokable_dyn_mcp" not in _dynamic_servers
    assert _project_mcp_servers["revokable_dyn_mcp"] is ws_b


def test_session_lookup_keeps_the_owner_check_when_unload_races_it(
    isolated_env: Path, monkeypatch: pytest.MonkeyPatch
):
    """Unload must not erase the owner between a lookup's fetch and its check.

    A client with no recorded owner is visible to everyone, so ws_b would get
    ws_a's client.
    """
    from gptme.tools import _mcp_project_scope as scope
    from gptme.tools import mcp_adapter

    client_a = MagicMock()
    _dynamic_servers["shared"] = client_a
    _project_mcp_servers["shared"] = isolated_env / "ws_a"
    visible = scope.project_server_visible
    unloaders: list[threading.Thread] = []

    def unload_then_check(server_name: str) -> bool:
        unloader = threading.Thread(
            target=contextvars.copy_context().run,
            args=(mcp_adapter._unload_mcp_server, server_name, _dynamic_servers),
        )
        unloaders.append(unloader)
        unloader.start()
        unloader.join(timeout=0.5)  # blocks on the lock when detach takes it
        return visible(server_name)

    monkeypatch.setattr(scope, "project_server_visible", unload_then_check)
    monkeypatch.setattr(
        scope, "_is_project_mcp_server_authorized", lambda *a, **kw: False
    )
    try:
        assert _get_mcp_client("shared", session=True) is None
    finally:
        for unloader in unloaders:
            unloader.join(timeout=5)
    assert "shared" not in _dynamic_servers


def test_all_server_listings_use_the_client_the_lookup_authorized(isolated_env: Path):
    """A name in both registries: the listing must read the authorized client."""
    configured, loaded = MagicMock(), MagicMock()
    configured.has_elicitation_callback.return_value = True
    loaded.has_elicitation_callback.return_value = False
    configured.get_roots.return_value = [MagicMock(uri="file:///configured")]
    loaded.get_roots.return_value = [MagicMock(uri="file:///loaded")]
    _mcp_clients["shared"] = configured
    _dynamic_servers["shared"] = loaded

    assert "Enabled" in get_mcp_elicitation_status()
    roots = list_mcp_roots()
    assert "file:///configured" in roots
    assert "file:///loaded" not in roots


def test_load_mcp_server_publishes_client_and_owner_together(
    isolated_env: Path, monkeypatch: pytest.MonkeyPatch
):
    """No reader may see a loaded project client before its owner is recorded."""
    from gptme.tools import _mcp_project_scope as scope
    from gptme.tools import mcp_adapter

    ws_a = isolated_env / "ws_a"
    ws_a.mkdir()
    _write_demo_plugin(ws_a)
    _write_project_toml(ws_a)
    monkeypatch.setattr(
        "gptme.mcp.client.MCPClient",
        lambda config=None, *a, **kw: _make_fake_mcp_client(
            "revokable_dyn_mcp", config
        ),
    )
    _trust_workspace(ws_a)
    set_config(Config.from_workspace(ws_a))

    lock_was_free: list[bool] = []
    record = mcp_adapter.record_project_mcp_server

    def try_lock() -> bool:
        acquired = scope.publish_lock.acquire(blocking=False)
        if acquired:
            scope.publish_lock.release()
        return acquired

    def record_while_reader_tries(*args, **kwargs):
        assert "revokable_dyn_mcp" in _dynamic_servers
        lock_was_free.append(_run_in_fresh_thread(try_lock))
        return record(*args, **kwargs)

    monkeypatch.setattr(
        mcp_adapter, "record_project_mcp_server", record_while_reader_tries
    )
    assert "Successfully loaded server" in load_mcp_server("revokable_dyn_mcp")
    assert lock_was_free == [False]


def test_plugin_command_stops_running_once_its_plugin_is_inactive(
    isolated_env: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
):
    """Plugin commands register once per process; dispatch must follow the session.

    After revocation (or in another workspace) the plugin leaves
    ``get_active_plugins()``, and its slash command must stop being enabled.
    """
    from gptme.commands import init_commands
    from gptme.commands.base import (
        _command_enabled_in_session,
        _command_plugin_owners,
        command,
        handle_cmd,
        unregister_command,
    )
    from gptme.plugins.plugin import GptmePlugin

    def register() -> None:
        command("revokable_cmd")(lambda ctx: iter(()))

    plugin = GptmePlugin(name="demo_revokable", register_commands=register)
    active: list[GptmePlugin] = [plugin]
    monkeypatch.setattr(
        "gptme.plugins.registry.get_active_plugins", lambda config=None: list(active)
    )
    try:
        init_commands()
        assert _command_plugin_owners["revokable_cmd"] == ("demo_revokable", None)
        assert _command_enabled_in_session("revokable_cmd")

        active.clear()  # trust revoked, or another workspace's config
        assert not _command_enabled_in_session("revokable_cmd")

        # Dispatch reports the plugin, instead of raising KeyError.
        assert list(handle_cmd("/revokable_cmd", MagicMock())) == []
        assert "its plugin is not enabled" in capsys.readouterr().out

        active.append(plugin)
        assert _command_enabled_in_session("revokable_cmd")
    finally:
        unregister_command("revokable_cmd")


def test_plugin_command_registered_before_the_plugin_raised_is_still_attributed(
    isolated_env: Path, monkeypatch: pytest.MonkeyPatch
):
    from gptme.commands import init_commands
    from gptme.commands.base import (
        _command_enabled_in_session,
        command,
        unregister_command,
    )
    from gptme.plugins.plugin import GptmePlugin

    def register() -> None:
        command("half_cmd")(lambda ctx: iter(()))
        raise RuntimeError("boom")

    plugin = GptmePlugin(name="demo_revokable", register_commands=register)
    active: list[GptmePlugin] = [plugin]
    monkeypatch.setattr(
        "gptme.plugins.registry.get_active_plugins", lambda config=None: list(active)
    )
    try:
        init_commands()
        active.clear()
        assert not _command_enabled_in_session("half_cmd")
    finally:
        unregister_command("half_cmd")


def test_failed_tool_init_restores_plugin_command_attribution():
    from gptme.commands.base import _command_plugin_owners
    from gptme.tools import _copy_command_registry, _restore_command_registry

    _command_plugin_owners["snap_cmd"] = ("demo", None)
    try:
        snapshot = _copy_command_registry()
        _command_plugin_owners.pop("snap_cmd")
        _restore_command_registry(snapshot)
        assert _command_plugin_owners["snap_cmd"] == ("demo", None)
    finally:
        _command_plugin_owners.pop("snap_cmd", None)


def test_rebuilding_tool_cache_reuses_live_project_mcp_client(
    isolated_env: Path, monkeypatch: pytest.MonkeyPatch
):
    """clear_tools() before every step must not reconnect or orphan MCP clients."""
    ws_a = isolated_env / "ws_a"
    ws_a.mkdir()
    _write_project_toml(ws_a)

    clients: list[MagicMock] = []

    def fake_mcp_client(config=None, *args, **kwargs):
        client = _make_fake_mcp_client("revokable_proj_mcp", config)
        clients.append(client)
        return client

    monkeypatch.setattr("gptme.mcp.client.MCPClient", fake_mcp_client)
    _trust_workspace(ws_a)
    cfg = Config.from_workspace(ws_a)
    set_config(cfg)

    for _ in range(3):
        clear_tools()
        assert any("revokable_proj_mcp" in t.name for t in get_available_tools())

    assert len(clients) == 1
    assert _workspace_clients[ws_a.resolve()]["revokable_proj_mcp"] is clients[0]


def test_entrypoint_plugin_enabled_by_package_name_stays_active(
    isolated_env: Path,
):
    """``enabled = ["gptme-foo"]`` keeps a plugin whose manifest name is ``foo``."""
    from gptme.plugins.plugin import GptmePlugin

    plugin = GptmePlugin(name="foo")
    plugin._entrypoint_names = frozenset({"gptme_foo"})
    _all_plugins.append(plugin)

    cfg = Config.from_workspace(isolated_env)
    cfg.user.plugins.enabled = ["gptme-foo"]
    assert plugin in get_active_plugins(cfg)
    cfg.user.plugins.enabled = ["other"]
    assert plugin not in get_active_plugins(cfg)


def test_reused_thread_tool_caches_cleared_after_revocation(
    isolated_env: Path, monkeypatch: pytest.MonkeyPatch
):
    # The server extra is optional; the other leak paths here do not need it.
    pytest.importorskip("flask")
    from gptme.server.api_v2_common import _init_request_tools

    ws_a = isolated_env / "ws_a"
    ws_a.mkdir()
    _write_demo_plugin(ws_a)
    _write_project_toml(ws_a)

    def fake_mcp_client(config=None, *args, **kwargs):
        name = (
            config.mcp.servers[0].name
            if config is not None and config.mcp.servers
            else "unknown"
        )
        return _make_fake_mcp_client(name, config)

    monkeypatch.setattr("gptme.mcp.client.MCPClient", fake_mcp_client)

    _trust_workspace(ws_a)
    cfg_trusted = Config.from_workspace(ws_a)
    set_config(cfg_trusted)
    _init_plugins()

    chat_cfg = ChatConfig(workspace=ws_a, tools=None)

    # Warm this thread's tool ContextVars via _init_request_tools while trusted
    _init_request_tools(chat_cfg)
    assert any(t.name == "demo_revokable_tool" for t in get_available_tools())
    assert any("revokable_proj_mcp" in t.name for t in get_available_tools())

    # Revoke trust and reuse the SAME thread
    _revoke_workspace(ws_a)

    # 1. Reused Flask request thread via _init_request_tools
    _init_request_tools(chat_cfg)
    assert not any(t.name == "demo_revokable_tool" for t in get_available_tools())
    assert not any("revokable_proj_mcp" in t.name for t in get_available_tools())
    assert not any(t.name == "demo_revokable_tool" for t in get_tools())

    # Re-trust, warm again, revoke again, and test prepare_execution_environment
    _trust_workspace(ws_a)
    cfg_trusted2 = Config.from_workspace(ws_a)
    set_config(cfg_trusted2)
    prepare_execution_environment(ws_a, tools=None)
    assert any(t.name == "demo_revokable_tool" for t in get_available_tools())
    assert any(
        h.name == "demo_revokable_hook" for h in get_hooks(HookType.SESSION_START)
    )

    _revoke_workspace(ws_a)
    cfg_rev2 = Config.from_workspace(ws_a)
    set_config(cfg_rev2)
    prepare_execution_environment(ws_a, tools=None)
    assert not any(t.name == "demo_revokable_tool" for t in get_available_tools())
    assert not any(
        h.name == "demo_revokable_hook" for h in get_hooks(HookType.SESSION_START)
    )
    assert not any("revokable_proj_mcp" in t.name for t in get_available_tools())


def test_project_env_override_does_not_leak_after_revocation(isolated_env: Path):
    ws_a = isolated_env / "ws_a"
    ws_a.mkdir()
    _write_demo_plugin(ws_a)
    _write_project_toml(ws_a)

    _trust_workspace(ws_a)
    cfg_trusted = Config.from_workspace(ws_a)
    assert cfg_trusted.get_env("REVOKABLE_TEST_VAR") == "secret_from_project"
    assert "REVOKABLE_TEST_VAR" not in os.environ

    _revoke_workspace(ws_a)
    cfg_rev = Config.from_workspace(ws_a)
    assert cfg_rev.get_env("REVOKABLE_TEST_VAR") is None
    assert "REVOKABLE_TEST_VAR" not in os.environ
