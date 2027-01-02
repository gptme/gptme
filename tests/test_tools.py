import logging
import sys
import tempfile
import types
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from gptme.message import Message
from gptme.tools import (
    _collect_tool_modules,
    _discover_tools,
    clear_tools,
    execute_msg,
    get_available_tools,
    get_tool,
    get_tool_for_langtag,
    get_toolchain,
    get_tools,
    has_tool,
    init_tools,
    is_supported_langtag,
    load_tool,
)
from gptme.tools._allowlist import READ_ONLY_TOOL_PRESET
from gptme.tools.base import load_from_file, set_tool_format


def test_init_tools():
    init_tools()

    assert len(get_tools()) > 1


def test_init_tools_include_mcp_false_does_not_create_mcp_tools(monkeypatch):
    """Snapshot/export paths must be able to init tools without connecting MCP."""
    calls: list[object] = []

    def fake_create(config: object) -> list:
        calls.append(config)
        return []

    monkeypatch.setattr("gptme.tools.mcp_adapter.create_mcp_tools", fake_create)
    clear_tools()
    init_tools(allowlist=["save"], include_mcp=False)
    assert calls == []
    assert [t.name for t in get_tools()] == ["save"]


def test_init_tools_include_mcp_false_accepts_mcp_only_allowlist():
    """MCP-only allowlists must not ValueError when MCP discovery is skipped."""
    clear_tools()
    tools = init_tools(
        allowlist=["discord.read_channel", "discord.*"], include_mcp=False
    )
    assert all(not t.is_mcp for t in tools)
    assert "discord.read_channel" not in {t.name for t in tools}


def test_init_tools_allowlist():
    clear_tools()  # ensure clean state regardless of test ordering
    init_tools(allowlist=["save"])
    assert len(get_tools()) == 1
    assert get_tools()[0].name == "save"

    clear_tools()  # clear before testing second allowlist
    init_tools(allowlist=["save", "patch"])
    assert len(get_tools()) == 2


def test_read_only_tool_preset_loads_only_observation_tools():
    clear_tools()

    tools = init_tools(allowlist=["read-only"])
    available = {tool.name: tool for tool in get_available_tools(include_mcp=False)}

    assert [tool.name for tool in tools] == list(READ_ONLY_TOOL_PRESET)
    assert set(READ_ONLY_TOOL_PRESET) <= set(available)
    assert all("read-only" in tool.hints for tool in tools)


def test_read_only_tool_preset_blocks_mutating_and_execution_tools():
    clear_tools()
    set_tool_format("tool")
    init_tools(allowlist=["read-only"])

    content = """@save(call-save): {"path": "x.txt", "content": "x"}
@append(call-append): {"path": "x.txt", "content": "x"}
@patch(call-patch): {"path": "x.txt", "patch": "@@\\n-x\\n+y"}
@ipython(call-ipython): {"code": "print(1)"}
@shell(call-shell): {"command": "echo unsafe"}"""

    results = list(execute_msg(Message("assistant", content)))

    assert {result.call_id for result in results} == {
        "call-save",
        "call-append",
        "call-patch",
        "call-ipython",
        "call-shell",
    }
    assert all("not available for execution" in result.content for result in results)


def test_read_only_tool_preset_allows_read_tool(tmp_path):
    clear_tools()
    set_tool_format("tool")
    init_tools(allowlist=["read-only"])
    target = tmp_path / "example.txt"
    target.write_text("hello audit mode\n")

    results = list(
        execute_msg(Message("assistant", f'@read(call-read): {{"path": "{target!s}"}}'))
    )

    assert len(results) == 1
    assert results[0].call_id == "call-read"
    assert "hello audit mode" in results[0].content


def test_disabled_by_default_tool_error_includes_enable_hint():
    """Error for a disabled-by-default tool should tell the user how to enable it."""
    clear_tools()
    set_tool_format("tool")
    # Init without 'restart' — it's disabled_by_default and not in the allowlist
    init_tools(allowlist=["shell"])

    results = list(execute_msg(Message("assistant", "@restart(call-restart): {}")))

    assert len(results) == 1
    assert results[0].call_id == "call-restart"
    assert "not available for execution" in results[0].content
    assert "--tools +restart" in results[0].content


def test_disabled_tool_hint_uses_cache_not_rediscovery(monkeypatch):
    """Unavailable-tool errors must not rediscover tools (can raise or stall)."""
    clear_tools()
    set_tool_format("tool")
    init_tools(allowlist=["shell"])

    def boom(*_args, **_kwargs):
        raise RuntimeError("must not rediscover on the unavailable-tool path")

    monkeypatch.setattr("gptme.tools._discover_tools", boom)

    results = list(execute_msg(Message("assistant", "@restart(call-restart): {}")))

    assert len(results) == 1
    assert results[0].call_id == "call-restart"
    assert "--tools +restart" in results[0].content


def test_unavailable_tool_error_pairs_when_cache_empty():
    """Structured tool_use still pairs if the available-tools cache is empty."""
    clear_tools()
    set_tool_format("tool")

    results = list(execute_msg(Message("assistant", '@unknown(call-x): {"x": 1}')))

    assert len(results) == 1
    assert results[0].call_id == "call-x"
    assert "not available for execution" in results[0].content
    assert "--tools +" not in results[0].content


@pytest.fixture
def _clear_tools_after(monkeypatch):
    # ipython registers loaded tools' functions in a module-global that
    # clear_tools() does not reset; keep subagent's out of later tests.
    monkeypatch.setattr("gptme.tools.python.registered_functions", {})
    yield
    clear_tools()


@pytest.mark.usefixtures("_clear_tools_after")
def test_function_only_tool_without_ipython_is_called_directly(caplog):
    """`-t shell,subagent` must be able to call subagent without ipython (#4953, #4964).

    ipython is not silently granted (it is arbitrary code execution); instead
    the function-only tool gets a direct call path for its own functions.
    """
    clear_tools()
    set_tool_format("tool")

    with caplog.at_level(logging.WARNING, logger="gptme.tools"):
        tools = init_tools(allowlist=["shell", "subagent"])

    # Allowlisting stays authoritative: ipython is not silently granted.
    assert {tool.name for tool in tools} == {"shell", "subagent"}
    assert "called as Python functions" not in caplog.text

    # The call reaches the tool: a call without its required `code` argument is
    # rejected by name instead of being claimed unavailable or run.
    results = list(
        execute_msg(Message("assistant", '@subagent(call-sub): {"agent_id": "beta"}'))
    )

    assert len(results) == 1
    assert results[0].call_id == "call-sub"
    assert "not available for execution" not in results[0].content
    assert "missing required argument(s) code" in results[0].content
    # It also says what `code` is, with an example call.
    assert "- `code`: Exactly one call" in results[0].content
    assert "subagent(" in results[0].content
    assert "--tools +subagent" not in results[0].content


@pytest.mark.usefixtures("_clear_tools_after")
def test_function_only_tool_with_ipython_hints_ipython():
    init_tools(allowlist=["shell", "subagent", "ipython"])

    # With ipython loaded the tool stays function-only; calling it directly
    # points at ipython, without claiming ipython is missing.
    set_tool_format("tool")
    results = list(
        execute_msg(Message("assistant", '@subagent(call-sub): {"agent_id": "b"}'))
    )
    assert len(results) == 1
    assert "through the 'ipython' tool" in results[0].content
    assert "not loaded" not in results[0].content
    assert "--tools +subagent" not in results[0].content


@pytest.mark.usefixtures("_clear_tools_after")
@pytest.mark.parametrize("installation", ["unload_ipython", "set_tools", "dynamic"])
def test_unwrapped_function_only_hint_does_not_grant_ipython(installation: str) -> None:
    """Loaded-but-unwrapped tools must recommend a reload, not arbitrary code."""
    from gptme.tools import load_dynamic_tool_specs, set_tools, unload_tool

    clear_tools()
    if installation == "unload_ipython":
        init_tools(allowlist=["subagent", "ipython"])
        unload_tool("ipython")
    else:
        init_tools(allowlist=["subagent"])
        raw = next(t for t in get_available_tools() if t.name == "subagent")
        assert raw.is_function_only
        if installation == "set_tools":
            set_tools([raw])
        else:
            unload_tool("subagent")
            load_dynamic_tool_specs([raw])

    tool = get_tool("subagent")
    assert tool is not None and tool.is_function_only
    assert not has_tool("ipython")
    set_tool_format("tool")
    results = list(execute_msg(Message("assistant", "@subagent(call-sub): {}")))

    assert len(results) == 1
    assert results[0].call_id == "call-sub"
    hint = results[0].content
    assert "not available for execution" in hint
    assert "reload" in hint.lower()
    assert "direct call path" in hint
    assert "ipython" not in hint

    # Follow the recovery advice without introducing any new capability.
    unload_tool("subagent")
    reloaded = load_tool("subagent")
    assert reloaded.execute is not None
    assert not reloaded.is_function_only
    assert {t.name for t in get_tools()} == {"subagent"}


@pytest.mark.usefixtures("_clear_tools_after")
@pytest.mark.parametrize("structured", [False, True])
def test_function_only_hint_names_registered_callable(structured: bool) -> None:
    """The recovery example must use the name registered in IPython."""
    from gptme.tools.base import ToolFunction, ToolSpec

    def ping() -> str:
        return "pong"

    # Explicit metadata may also differ from the callable's Python name.
    function = ToolFunction(name="metadata_alias", fn=ping) if structured else ping
    tool = ToolSpec(name="helpers", desc="Helpers", functions=[function])
    clear_tools()
    available = get_available_tools()
    available.append(tool)
    init_tools(allowlist=["helpers", "ipython"])
    set_tool_format("tool")

    results = list(execute_msg(Message("assistant", "@helpers(call-x): {}")))

    assert len(results) == 1
    assert results[0].call_id == "call-x"
    hint = results[0].content
    assert "through the 'ipython' tool, e.g. ping(...)" in hint
    assert "helpers(...)" not in hint
    assert "metadata_alias(...)" not in hint


def test_read_only_tool_preset_cannot_be_combined_with_other_tools():
    clear_tools()

    with pytest.raises(ValueError, match="cannot be combined"):
        init_tools(allowlist=["read-only", "save"])


def test_init_tools_allowlist_glob_matches_mcp_tools():
    from gptme.tools.base import ToolSpec

    fake_tools = [
        ToolSpec(name="discord.read_channel", desc="Read", is_mcp=True),
        ToolSpec(name="discord.send_message", desc="Send", is_mcp=True),
        ToolSpec(name="save", desc="Save"),
    ]

    clear_tools()
    with patch("gptme.tools.get_available_tools", return_value=fake_tools):
        init_tools(allowlist=["discord.*"])

    assert [tool.name for tool in get_tools()] == [
        "discord.read_channel",
        "discord.send_message",
    ]


def test_init_tools_error_explains_loaded_tools_mismatch():
    from gptme.tools.base import ToolSpec

    clear_tools()
    fake_tools = [ToolSpec(name="save", desc="Save")]

    with (
        patch("gptme.tools.get_toolchain", return_value=[]),
        patch("gptme.tools.get_available_tools", return_value=fake_tools),
        pytest.raises(ValueError, match="should have been loaded"),
    ):
        init_tools(allowlist=["save"])


def test_init_tools_allowlist_from_env():
    clear_tools()  # ensure clean state regardless of test ordering

    # Define the behavior for get_env based on the input key
    def mock_get_env(key, default=None):
        if key == "TOOL_ALLOWLIST":
            return "save,patch"
        return default  # Return the default value for other keys

    with patch("gptme.config.get_config") as mock_get_config:
        # Mock the get_config function to return a mock object
        mock_config = mock_get_config.return_value
        # Mock the get_env method to return the custom_env_value
        mock_config.get_env.side_effect = mock_get_env
        # No plugin search paths / allowlist for this test
        mock_config.get_plugin_config.return_value = ([], None)

        init_tools()

    assert len(get_tools()) == 2


def test_init_tools_fails():
    with pytest.raises(ValueError, match="not found"):
        init_tools(allowlist=["save", "missing_tool"])


def test_plugin_init_failure_is_skipped(tmp_path):
    """A plugin tool whose init() raises should be skipped, not abort init_tools()."""
    bad_plugin = tmp_path / "bad_plugin.py"
    bad_plugin.write_text(
        "from gptme.tools.base import ToolSpec\n"
        "\n"
        "def _init():\n"
        "    raise RuntimeError('broken plugin')\n"
        "\n"
        "tool = ToolSpec(name='bad_tool', desc='broken', init=_init)\n"
    )
    good_plugin = tmp_path / "good_plugin.py"
    good_plugin.write_text(
        "from gptme.tools.base import ToolSpec\n"
        "\n"
        "def _init():\n"
        "    return ToolSpec(name='good_tool', desc='works')\n"
        "\n"
        "tool = ToolSpec(name='good_tool', desc='works', init=_init)\n"
    )

    clear_tools()
    tools = init_tools(allowlist=[str(bad_plugin), str(good_plugin)])
    tool_names = [t.name for t in tools]

    assert "good_tool" in tool_names, "working plugin tool must be loaded"
    assert "bad_tool" not in tool_names, "broken plugin tool must be skipped"


def _entry_point(name: str, load):
    """Minimal importlib.metadata.EntryPoint stand-in (no dist → skip security scan)."""
    return SimpleNamespace(name=name, module=name, load=load)


@pytest.mark.parametrize("explicit", [False, True])
@pytest.mark.parametrize("dependent", [False, True, "module"])
def test_entrypoint_plugin_bad_init_is_skipped_and_sibling_loaded(explicit, dependent):
    """Entry-point plugin tools with a bad init() must skip, not abort (#5214 item 6).

    File-path plugins already go through ``_init_single_tool(on_error="skip")``.
    Direct ``GptmePlugin.tools`` specs take the named-tool path, which used
    ``on_error="raise"`` and crashed ``gptme.init.init`` on ``init() is None``.
    """
    from gptme.plugins.entrypoints import clear_entrypoint_cache
    from gptme.plugins.plugin import GptmePlugin
    from gptme.plugins.registry import clear_registry, discover_all_plugins
    from gptme.tools.base import ToolSpec

    def bad_init():
        return None

    def good_init():
        return ToolSpec(name="issue5214_goodtool", desc="works")

    plugin = GptmePlugin(
        name="issue5214_plugin",
        tools=[
            ToolSpec(name="issue5214_badtool", desc="broken", init=bad_init),
            ToolSpec(name="issue5214_goodtool", desc="works", init=good_init),
        ],
    )
    if dependent:
        plugin.tools.append(
            ToolSpec(
                name="issue5214_dependent",
                desc="needs broken companion",
                requires_tools=["issue5214_badtool"],
            )
        )
    mock_ep = _entry_point("issue5214_plugin", MagicMock(return_value=plugin))

    clear_tools()
    clear_registry()
    clear_entrypoint_cache()
    try:
        with patch("gptme.plugins.entrypoints.entry_points", return_value=[mock_ep]):
            discover_all_plugins()
            allowlist = [t.name for t in plugin.tools] if explicit else None
            if dependent == "module":
                # A module-exported spec takes the ordinary named-tool path,
                # not the direct GptmePlugin.tools path.
                module_tool = plugin.tools.pop()
                get_available_tools().append(module_tool)
            tools = init_tools(allowlist)
        names = {t.name for t in tools}
        assert "issue5214_goodtool" in names
        assert "issue5214_badtool" not in names
        assert "issue5214_dependent" not in names
    finally:
        clear_registry()
        clear_entrypoint_cache()
        clear_tools()


@pytest.mark.parametrize("source", ["entrypoint", "folder"])
@pytest.mark.parametrize("explicit", [False, True])
def test_module_plugin_bad_init_is_skipped(source, explicit, monkeypatch):
    from gptme.config import get_config
    from gptme.plugins.plugin import GptmePlugin
    from gptme.plugins.registry import clear_registry, discover_all_plugins
    from gptme.tools.base import ToolSpec

    def bad_init():
        return None

    module = types.ModuleType("issue5214_module")
    module.__dict__.update(
        bad=ToolSpec(name="module_bad", desc="broken", init=bad_init),
        good=ToolSpec(name="module_good", desc="works"),
    )
    monkeypatch.setitem(sys.modules, module.__name__, module)
    plugin = GptmePlugin(name="module_plugin", tool_modules=[module.__name__])
    monkeypatch.setattr(
        "gptme.plugins.entrypoints.entry_points",
        lambda **_: (
            [_entry_point(plugin.name, lambda: plugin)]
            if source == "entrypoint"
            else []
        ),
    )
    if source == "folder":
        monkeypatch.setattr(
            get_config(), "get_plugin_config", lambda: ([Path("plugins")], None)
        )
        monkeypatch.setattr(
            "gptme.tools.get_plugin_tool_modules", lambda *a, **kw: [module.__name__]
        )
    clear_registry()
    clear_tools()
    try:
        discover_all_plugins()
        tools = init_tools(["module_bad", "module_good"] if explicit else None)
        names = {t.name for t in tools}
        assert "module_good" in names
        assert "module_bad" not in names
    finally:
        clear_registry()
        clear_tools()


def test_plugin_name_collision_does_not_hide_builtin_init_failure(monkeypatch):
    from gptme.plugins.plugin import GptmePlugin
    from gptme.plugins.registry import clear_registry, discover_all_plugins
    from gptme.tools.base import ToolSpec

    def broken_init():
        raise RuntimeError("builtin init failed")

    builtin = ToolSpec(name="shell", desc="builtin", init=broken_init)
    plugin = GptmePlugin(
        name="collision", tools=[ToolSpec(name="shell", desc="plugin")]
    )
    monkeypatch.setattr(
        "gptme.plugins.entrypoints.entry_points",
        lambda **_: [_entry_point(plugin.name, lambda: plugin)],
    )
    clear_registry()
    clear_tools()
    try:
        discover_all_plugins()
        # Preserve normal discovery order: builtins precede direct plugin specs.
        monkeypatch.setattr(
            "gptme.tools._discover_tools",
            lambda modules: [builtin] if "gptme.tools" in modules else [],
        )
        with pytest.raises(RuntimeError, match="builtin init failed"):
            init_tools(["shell"])
    finally:
        clear_registry()
        clear_tools()


@pytest.mark.parametrize(
    "allowlist", [None, "+issue5214_cached_good", "issue5214_cached_good"]
)
def test_cli_setup_get_toolchain_does_not_hide_later_plugin_tools(tmp_path, allowlist):
    """``setup_config_from_cli`` must not freeze a plugin-less tool cache (#5214).

    CLI setup calls ``get_toolchain(None)`` before ``_init_plugins()``. Caching
    that snapshot hid entry-point tools from later ``init_tools()`` / ``/tools``.
    """
    from gptme.config import setup_config_from_cli
    from gptme.init import _init_plugins
    from gptme.plugins.entrypoints import clear_entrypoint_cache
    from gptme.plugins.plugin import GptmePlugin
    from gptme.plugins.registry import clear_registry
    from gptme.tools.base import ToolSpec

    def good_init():
        return ToolSpec(name="issue5214_cached_good", desc="works")

    plugin = GptmePlugin(
        name="issue5214_cached",
        tools=[ToolSpec(name="issue5214_cached_good", desc="works", init=good_init)],
    )
    mock_ep = _entry_point("issue5214_cached", MagicMock(return_value=plugin))

    clear_tools()
    clear_registry()
    clear_entrypoint_cache()
    try:
        # Phase 1: CLI setup's get_toolchain(None) with no plugins discovered yet.
        mcp_spec = ToolSpec(name="existing_server.tool", desc="existing", is_mcp=True)
        with (
            patch("gptme.plugins.entrypoints.entry_points", return_value=[]),
            patch("gptme.tools.mcp_adapter.create_mcp_tools", return_value=[mcp_spec]),
        ):
            names_before = {t.name for t in get_toolchain(None)}
        assert "issue5214_cached_good" not in names_before

        # Phase 2: real init() order — discover plugins, then init_tools.
        with (
            patch("gptme.plugins.entrypoints.entry_points", return_value=[mock_ep]),
            patch(
                "gptme.tools.mcp_adapter.create_mcp_tools", return_value=[]
            ) as create_mcp,
        ):
            config = setup_config_from_cli(
                workspace=tmp_path,
                logdir=tmp_path / "logs",
                tool_allowlist=allowlist,
                discover_plugins=True,
            )
            assert config.chat is not None
            tools = init_tools(config.chat.tools)
            _init_plugins()
            init_tools(config.chat.tools)
        names = {t.name for t in tools}
        assert "issue5214_cached_good" in names
        create_mcp.assert_not_called()  # Reuse the initial MCP discovery snapshot.
        assert next(t for t in get_available_tools() if t.is_mcp) is mcp_spec
    finally:
        clear_registry()
        clear_entrypoint_cache()
        clear_tools()


def test_mixed_plugin_companions_initialize_before_consumers():
    from gptme.plugins.plugin import GptmePlugin
    from gptme.plugins.registry import clear_registry, discover_all_plugins
    from gptme.tools.base import ToolSpec

    provider = ToolSpec(name="a_provider", desc="provider")

    def init_consumer():
        assert has_tool("a_provider")
        return ToolSpec(
            name="z_consumer", desc="consumer", requires_tools=["a_provider"]
        )

    consumer = ToolSpec(
        name="z_consumer",
        desc="consumer",
        init=init_consumer,
        requires_tools=["a_provider"],
    )
    plugin = GptmePlugin(name="mixed_plugin", tools=[provider])
    clear_registry()
    clear_tools()
    try:
        with patch(
            "gptme.plugins.entrypoints.entry_points",
            return_value=[_entry_point("mixed_plugin", lambda: plugin)],
        ):
            discover_all_plugins()
            get_available_tools().append(consumer)
            tools = init_tools(["a_provider", "z_consumer"])
        assert {t.name for t in tools} == {"a_provider", "z_consumer"}
    finally:
        clear_registry()
        clear_tools()


def test_cli_plugin_discovery_sees_resumed_chat_env(tmp_path, monkeypatch):
    from gptme.config import ChatConfig, get_config, setup_config_from_cli
    from gptme.plugins.plugin import GptmePlugin
    from gptme.plugins.registry import clear_registry
    from gptme.tools.base import ToolSpec

    key = "ISSUE5214_CHAT_CREDENTIAL"
    monkeypatch.delenv(key, raising=False)
    monkeypatch.delenv(f"GPTME_{key}", raising=False)
    logdir = tmp_path / "logs"
    logdir.mkdir()
    ChatConfig(_logdir=logdir, env={key: "saved"}).save()

    def load_plugin():
        return GptmePlugin(
            name="chat_env_plugin",
            tools=[
                ToolSpec(
                    name="chat_env_tool",
                    desc="needs saved credential",
                    available=bool(get_config().get_env(key)),
                )
            ],
        )

    monkeypatch.setattr(
        "gptme.plugins.entrypoints.entry_points",
        lambda **_: [_entry_point("chat_env_plugin", load_plugin)],
    )
    clear_registry()
    clear_tools()
    try:
        config = setup_config_from_cli(
            workspace=tmp_path,
            logdir=logdir,
            tool_allowlist="+chat_env_tool",
            discover_plugins=True,
        )
        assert config.chat is not None
        assert "chat_env_tool" in {t.name for t in init_tools(config.chat.tools)}
    finally:
        clear_registry()
        clear_tools()


def test_cli_plugin_discovery_loads_user_dotenv_first(tmp_path, monkeypatch):
    import os

    from gptme.config import setup_config_from_cli
    from gptme.plugins.plugin import GptmePlugin
    from gptme.plugins.registry import clear_registry
    from gptme.tools.base import ToolSpec

    key = "GPTME_TEST_PLUGIN_CREDENTIAL"
    monkeypatch.delenv(key, raising=False)
    monkeypatch.delenv("PYTHON_DOTENV_DISABLED", raising=False)
    dotenv = tmp_path / "user.env"
    dotenv.write_text(f"{key}=configured\n")
    monkeypatch.setattr("gptme.util.env_file._candidates", lambda: [dotenv])

    def load_plugin():
        return GptmePlugin(
            name="dotenv_plugin",
            tools=[
                ToolSpec(
                    name="dotenv_tool",
                    desc="credential",
                    available=bool(os.getenv(key)),
                )
            ],
        )

    clear_registry()
    clear_tools()
    try:
        with patch(
            "gptme.plugins.entrypoints.entry_points",
            return_value=[_entry_point("dotenv_plugin", load_plugin)],
        ):
            config = setup_config_from_cli(
                workspace=tmp_path,
                logdir=tmp_path / "logs",
                tool_allowlist="+dotenv_tool",
                discover_plugins=True,
            )
            assert config.chat is not None
            assert "dotenv_tool" in {t.name for t in init_tools(config.chat.tools)}
    finally:
        clear_registry()
        clear_tools()
        os.environ.pop(key, None)


def test_plugin_init_failure_unregisters_partial_hooks(tmp_path):
    """A skipped plugin must not leave hooks registered from a partial init."""
    from gptme.hooks import clear_hooks, get_hooks

    leaky_plugin = tmp_path / "leaky_plugin.py"
    leaky_plugin.write_text(
        "from gptme.tools.base import ToolSpec\n"
        "\n"
        "def _good_hook(**kwargs):\n"
        "    return None\n"
        "\n"
        "tool = ToolSpec(\n"
        "    name='leaky_tool',\n"
        "    desc='partial hooks',\n"
        "    hooks={\n"
        "        'good': ('session.start', _good_hook, 0),\n"
        "        'bad': None,\n"
        "    },\n"
        ")\n"
    )
    good_plugin = tmp_path / "good_hook_plugin.py"
    good_plugin.write_text(
        "from gptme.tools.base import ToolSpec\n"
        "\n"
        "def _ok_hook(**kwargs):\n"
        "    return None\n"
        "\n"
        "tool = ToolSpec(\n"
        "    name='ok_tool',\n"
        "    desc='healthy hooks',\n"
        "    hooks={'ok': ('session.start', _ok_hook, 0)},\n"
        ")\n"
    )

    clear_tools()
    clear_hooks()
    tools = init_tools(allowlist=[str(leaky_plugin), str(good_plugin)])
    tool_names = [t.name for t in tools]
    hook_names = [h.name for h in get_hooks()]

    assert "leaky_tool" not in tool_names
    assert "ok_tool" in tool_names
    assert not any(name.startswith("leaky_tool.") for name in hook_names)
    assert "ok_tool.ok" in hook_names


def test_plugin_skipped_when_required_companion_init_fails(tmp_path):
    """A plugin whose required companion fails init() must not stay loaded."""
    plugin = tmp_path / "dependent_plugin.py"
    plugin.write_text(
        "from gptme.tools.base import ToolSpec\n"
        "\n"
        "def _init():\n"
        "    raise RuntimeError('companion broken')\n"
        "\n"
        "primary = ToolSpec(\n"
        "    name='dependent_tool',\n"
        "    desc='needs companion',\n"
        "    requires_tools=['needed_tool'],\n"
        ")\n"
        "companion = ToolSpec(\n"
        "    name='needed_tool',\n"
        "    desc='fails',\n"
        "    init=_init,\n"
        ")\n"
    )

    clear_tools()
    tools = init_tools(allowlist=[str(plugin)])
    tool_names = [t.name for t in tools]

    assert "needed_tool" not in tool_names
    assert "dependent_tool" not in tool_names


def test_cascade_unload_unregisters_commands(tmp_path):
    """A cycle member unloaded after its companion fails must drop its commands."""
    from gptme.commands.base import get_registered_commands

    plugin = tmp_path / "cycle_cmd_plugin.py"
    plugin.write_text(
        "from collections.abc import Generator\n"
        "from gptme.commands.base import CommandContext\n"
        "from gptme.message import Message\n"
        "from gptme.tools.base import ToolSpec\n"
        "\n"
        "def _cmd(_ctx: CommandContext) -> Generator[Message, None, None]:\n"
        "    yield from ()\n"
        "\n"
        "def _boom():\n"
        "    raise RuntimeError('companion broken')\n"
        "\n"
        "primary = ToolSpec(\n"
        "    name='cycle_cmd_tool',\n"
        "    desc='loads then unloads',\n"
        "    requires_tools=['cycle_fail_tool'],\n"
        "    commands={'cycle-cmd': _cmd},\n"
        ")\n"
        "companion = ToolSpec(\n"
        "    name='cycle_fail_tool',\n"
        "    desc='fails',\n"
        "    requires_tools=['cycle_cmd_tool'],\n"
        "    init=_boom,\n"
        ")\n"
    )

    clear_tools()
    tools = init_tools(allowlist=[str(plugin)])
    tool_names = [t.name for t in tools]

    assert "cycle_cmd_tool" not in tool_names
    assert "cycle_fail_tool" not in tool_names
    assert "cycle-cmd" not in get_registered_commands()


def test_cyclic_companion_plugins_both_load(tmp_path):
    """Mutually required file-path plugins must still initialize together."""
    plugin = tmp_path / "cycle_ok.py"
    plugin.write_text(
        "from gptme.tools.base import ToolSpec\n"
        "\n"
        "a = ToolSpec(name='cycle_a', desc='a', requires_tools=['cycle_b'])\n"
        "b = ToolSpec(name='cycle_b', desc='b', requires_tools=['cycle_a'])\n"
    )

    clear_tools()
    tools = init_tools(allowlist=[str(plugin)])
    tool_names = [t.name for t in tools]

    assert "cycle_a" in tool_names
    assert "cycle_b" in tool_names


def test_cyclic_companion_init_failure_unloads_pair(tmp_path):
    """If one side of a companion cycle fails init(), neither stays loaded."""
    plugin = tmp_path / "cycle_fail.py"
    plugin.write_text(
        "from gptme.tools.base import ToolSpec\n"
        "\n"
        "def _init_b():\n"
        "    raise RuntimeError('cycle b broken')\n"
        "\n"
        "a = ToolSpec(name='cycle_a', desc='a', requires_tools=['cycle_b'])\n"
        "b = ToolSpec(\n"
        "    name='cycle_b',\n"
        "    desc='b',\n"
        "    requires_tools=['cycle_a'],\n"
        "    init=_init_b,\n"
        ")\n"
    )

    clear_tools()
    tools = init_tools(allowlist=[str(plugin)])
    tool_names = [t.name for t in tools]

    assert "cycle_a" not in tool_names
    assert "cycle_b" not in tool_names


def test_cycle_member_init_retries_after_companion_loads(tmp_path):
    """A cycle member whose init() needs its companion must still load.

    File order puts the needy member first so picking pending[0] to break the
    cycle would skip the whole pair.
    """
    plugin = tmp_path / "cycle_init_order.py"
    plugin.write_text(
        "from gptme.tools import has_tool\n"
        "from gptme.tools.base import ToolSpec\n"
        "\n"
        "def _init_a():\n"
        "    if not has_tool('cycle_b'):\n"
        "        raise RuntimeError('cycle_b not loaded yet')\n"
        "    return ToolSpec(name='cycle_a', desc='a', requires_tools=['cycle_b'])\n"
        "\n"
        "a = ToolSpec(\n"
        "    name='cycle_a',\n"
        "    desc='a',\n"
        "    requires_tools=['cycle_b'],\n"
        "    init=_init_a,\n"
        ")\n"
        "b = ToolSpec(name='cycle_b', desc='b', requires_tools=['cycle_a'])\n"
    )

    clear_tools()
    tools = init_tools(allowlist=[str(plugin)])
    tool_names = [t.name for t in tools]

    assert "cycle_a" in tool_names
    assert "cycle_b" in tool_names


def test_cycle_dependent_waits_for_cycle_members(tmp_path):
    """A tool that depends on a cycle must not be initialized to break it."""
    plugin = tmp_path / "cycle_plus_dependent.py"
    plugin.write_text(
        "from gptme.tools import has_tool\n"
        "from gptme.tools.base import ToolSpec\n"
        "\n"
        "def _init_c():\n"
        "    if not has_tool('cycle_a'):\n"
        "        raise RuntimeError('cycle_a not loaded yet')\n"
        "    return ToolSpec(name='cycle_c', desc='c', requires_tools=['cycle_a'])\n"
        "\n"
        "c = ToolSpec(\n"
        "    name='cycle_c',\n"
        "    desc='c',\n"
        "    requires_tools=['cycle_a'],\n"
        "    init=_init_c,\n"
        ")\n"
        "a = ToolSpec(name='cycle_a', desc='a', requires_tools=['cycle_b'])\n"
        "b = ToolSpec(name='cycle_b', desc='b', requires_tools=['cycle_a'])\n"
    )

    clear_tools()
    tools = init_tools(allowlist=[str(plugin)])
    tool_names = [t.name for t in tools]

    assert "cycle_a" in tool_names
    assert "cycle_b" in tool_names
    assert "cycle_c" in tool_names


def test_tool_loading_with_package():
    found = _discover_tools(["gptme.tools"])

    found_names = [t.name for t in found]

    assert "save" in found_names
    assert "ipython" in found_names


def test_tool_loading_with_module():
    found = _discover_tools(["gptme.tools.save"])

    found_names = [t.name for t in found]

    assert "save" in found_names
    assert "ipython" not in found_names


def test_tool_loading_with_missing_package():
    found = _discover_tools(["gptme.fake_"])
    assert not found


def test_discover_tools_names_the_module_that_is_missing(tmp_path, monkeypatch, caplog):
    """A tool module that imports a missing package was called "not found" itself."""
    (tmp_path / "needs_nosuch.py").write_text("import nosuch_pkg\n", encoding="utf-8")
    monkeypatch.syspath_prepend(tmp_path)

    assert _discover_tools(["needs_nosuch"]) == []
    assert "Could not load tool module needs_nosuch" in caplog.text
    assert "No module named 'nosuch_pkg'" in caplog.text
    assert "To add nosuch_pkg" in caplog.text

    caplog.clear()
    assert _discover_tools(["nosuch_pkg.tools"]) == []
    assert "Module or package nosuch_pkg.tools not found" in caplog.text


@pytest.mark.parametrize("importer", ["tool.py", "__init__.py"])
def test_discover_tools_knows_the_users_own_second_file(
    tmp_path, monkeypatch, caplog, importer
):
    """`import helper` for mypkg/helper.py: not a package to install from PyPI."""
    # A name for each case: Python keeps what it imported.
    package = tmp_path / f"own_{importer.strip('_').partition('.')[0]}_tools"
    package.mkdir()
    for name in ("__init__.py", "tool.py", "nosuch_helper.py"):
        (package / name).touch()
    (package / importer).write_text("import nosuch_helper\n", encoding="utf-8")
    monkeypatch.syspath_prepend(tmp_path)

    assert _discover_tools([f"{package.name}.tool"]) == []
    assert f"nosuch_helper is next to {importer}" in caplog.text
    assert f'Add "{package}" to PYTHONPATH' in caplog.text
    assert "To add nosuch_helper" not in caplog.text


def test_discover_tools_helps_with_a_package_of_tools(tmp_path, monkeypatch, caplog):
    """An empty __init__.py and a file for each tool: the same help as for one module."""
    package = tmp_path / "manytools"
    package.mkdir()
    (package / "__init__.py").touch()
    (package / "search.py").write_text("import nosuch_pkg\n", encoding="utf-8")
    monkeypatch.syspath_prepend(tmp_path)

    assert _discover_tools(["manytools"]) == []
    assert "'nosuch_pkg' for module manytools.search" in caplog.text
    assert "To add nosuch_pkg" in caplog.text


def test_discover_tools_gives_no_command_for_gptmes_own_tools(monkeypatch, caplog):
    """What they need comes with an extra of gptme, not with `--with`."""
    import gptme.tools

    def missing(name):
        raise ModuleNotFoundError("No module named 'nosuch_pkg'", name="nosuch_pkg")

    monkeypatch.setattr("gptme.tools.importlib.import_module", missing)
    _collect_tool_modules("gptme.tools", gptme.tools)
    assert "'nosuch_pkg' for module gptme.tools.save" in caplog.text

    assert _discover_tools(["gptme.tools.save"]) == []
    assert "Could not load tool module gptme.tools.save" in caplog.text
    assert "To add nosuch_pkg" not in caplog.text


def test_tool_loading_handles_mutating_module_members(monkeypatch):
    from gptme.tools.base import ToolSpec

    class MutatingDirModule(types.ModuleType):
        raised = False

        def __dir__(self):
            if not self.raised:
                self.raised = True
                self.late_tool = ToolSpec(name="late", desc="Late")
                raise RuntimeError("dictionary changed size during iteration")
            return super().__dir__()

    module = MutatingDirModule("fake_mutating_tools")
    module.__dict__["initial_tool"] = ToolSpec(name="initial", desc="Initial")
    monkeypatch.setitem(sys.modules, module.__name__, module)

    found = _discover_tools([module.__name__])

    assert {tool.name for tool in found} == {"initial", "late"}


def test_load_from_file_handles_mutating_module_members(tmp_path):
    tool_file = tmp_path / "mutating_tool.py"
    tool_file.write_text(
        """
from gptme.tools.base import ToolSpec

tool = ToolSpec(name="custom", desc="Custom")
_raised = False

def __dir__():
    global _raised, late_tool
    if not _raised:
        _raised = True
        late_tool = ToolSpec(name="late_custom", desc="Late custom")
        raise RuntimeError("dictionary changed size during iteration")
    return list(globals())
""".lstrip()
    )

    found = load_from_file(tool_file)

    assert {tool.name for tool in found} == {"custom", "late_custom"}


def test_get_available_tools():
    # Clear cache to ensure test uses mocked config
    clear_tools()
    # Also clear the plugin registry so globally-discovered plugins (e.g. an
    # installed gptme-tts) don't leak extra tools into this exact-set assertion.
    from gptme.plugins.registry import clear_registry

    clear_registry()
    custom_env_value = "gptme.tools.save,gptme.tools.patch"

    with patch("gptme.config.get_config") as mock_get_config:
        # Mock the get_config function to return a mock object
        mock_config = mock_get_config.return_value
        # Mock the get_env method to return the custom_env_value
        mock_config.get_env.return_value = custom_env_value
        # No plugin search paths / allowlist for this test
        mock_config.get_plugin_config.return_value = ([], None)

        tools = get_available_tools()

    assert len(tools) == 3
    assert [t.name for t in tools] == ["append", "patch", "save"]


def test_has_tool():
    init_tools(allowlist=["save"])

    assert has_tool("save")
    assert not has_tool("anothertool")


def test_get_tool():
    init_tools(allowlist=["save"])

    tool_save = get_tool("save")

    assert tool_save
    assert tool_save.name == "save"

    assert not get_tool("anothertool")


def test_get_tool_for_lang_tag():
    init_tools(allowlist=["save", "ipython"])

    assert (tool_python := get_tool_for_langtag("ipython"))
    assert tool_python.name == "ipython"

    assert not get_tool_for_langtag("randomtag")


def test_is_supported_lang_tag():
    init_tools(allowlist=["save"])

    assert is_supported_langtag("save")
    assert not is_supported_langtag("randomtag")


def test_load_tool():
    """Test loading a tool mid-conversation."""
    clear_tools()
    init_tools(allowlist=["save"])
    assert has_tool("save")
    assert not has_tool("patch")

    # Load 'patch' mid-conversation
    tool = load_tool("patch")
    assert tool.name == "patch"
    assert has_tool("patch")
    assert len(get_tools()) == 2


def test_load_tool_already_loaded():
    """Test that loading an already-loaded tool raises ValueError."""
    clear_tools()
    init_tools(allowlist=["save"])

    with pytest.raises(ValueError, match="already loaded"):
        load_tool("save")


def test_load_tool_not_found():
    """Test that loading a non-existent tool raises ValueError."""
    clear_tools()
    init_tools(allowlist=["save"])

    with pytest.raises(ValueError, match="not found"):
        load_tool("nonexistent_tool_xyz")


def test_load_tool_unavailable():
    """Test that loading an unavailable tool raises ValueError."""
    from gptme.tools.base import ToolSpec

    clear_tools()
    init_tools(allowlist=["save"])

    # Inject a fake unavailable tool into the available tools cache
    available = get_available_tools()
    unavailable_tool = ToolSpec(
        name="fake_unavailable",
        desc="A fake unavailable tool",
        available=False,
    )
    available.append(unavailable_tool)

    with pytest.raises(ValueError, match="unavailable"):
        load_tool("fake_unavailable")


def test_load_tool_context_isolation():
    """Test that tool loading is context-local (ContextVar per-thread).

    Each thread has its own tool state via ContextVar, so loading the same
    tool in two threads should succeed independently in both.
    """
    import threading

    results: list[str] = []

    def load_in_thread():
        # Each thread gets its own ContextVar state
        clear_tools()
        init_tools(allowlist=["save"])
        tool = load_tool("patch")
        results.append(tool.name)

    t1 = threading.Thread(target=load_in_thread)
    t2 = threading.Thread(target=load_in_thread)
    t1.start()
    t2.start()
    t1.join()
    t2.join()

    # Both threads should independently succeed
    assert len(results) == 2
    assert all(name == "patch" for name in results)


def test_load_multiple_tools_sequentially():
    """Test loading multiple tools one after another."""
    clear_tools()
    init_tools(allowlist=["save"])
    assert len(get_tools()) == 1

    load_tool("patch")
    assert len(get_tools()) == 2
    assert has_tool("patch")

    load_tool("append")
    assert len(get_tools()) == 3
    assert has_tool("append")


# --- File-based tool loading tests ---

_SAMPLE_TOOL_PY = """\
from gptme.tools.base import ToolSpec

sample_tool = ToolSpec(
    name="sample_file_tool",
    desc="A sample tool loaded from a file",
    available=True,
)
"""


def test_load_from_file():
    """Test loading a ToolSpec from a .py file."""
    with tempfile.NamedTemporaryFile(
        encoding="utf-8", suffix=".py", mode="w", delete=False
    ) as f:
        f.write(_SAMPLE_TOOL_PY)
        f.flush()
        path = Path(f.name)

    try:
        tools = load_from_file(path)
        assert len(tools) == 1
        assert tools[0].name == "sample_file_tool"
    finally:
        path.unlink()


def test_load_from_file_not_found():
    """Test that loading from a non-existent file raises ValueError."""
    with pytest.raises(ValueError, match="does not exist"):
        load_from_file(Path("/tmp/nonexistent_tool_xyz.py"))


def test_load_from_file_not_py():
    """Test that loading a non-.py file raises ValueError."""
    with tempfile.NamedTemporaryFile(
        encoding="utf-8", suffix=".txt", mode="w", delete=False
    ) as f:
        f.write("not a tool")
        path = Path(f.name)

    try:
        with pytest.raises(ValueError, match=".py file"):
            load_from_file(path)
    finally:
        path.unlink()


def test_init_tools_with_file_path():
    """Test that init_tools supports .py file paths in the allowlist."""
    with tempfile.NamedTemporaryFile(
        encoding="utf-8", suffix=".py", mode="w", delete=False
    ) as f:
        f.write(_SAMPLE_TOOL_PY)
        f.flush()
        path = Path(f.name)

    try:
        clear_tools()
        init_tools(allowlist=[str(path)])
        tools = get_tools()
        tool_names = [t.name for t in tools]
        assert "sample_file_tool" in tool_names
    finally:
        path.unlink()


def test_init_tools_mixed_names_and_files():
    """Test init_tools with both tool names and file paths."""
    with tempfile.NamedTemporaryFile(
        encoding="utf-8", suffix=".py", mode="w", delete=False
    ) as f:
        f.write(_SAMPLE_TOOL_PY)
        f.flush()
        path = Path(f.name)

    try:
        clear_tools()
        init_tools(allowlist=["save", str(path)])
        tools = get_tools()
        tool_names = [t.name for t in tools]
        assert "save" in tool_names
        assert "sample_file_tool" in tool_names
        assert len(tools) == 2
    finally:
        path.unlink()


def test_load_from_file_collision():
    """Test that two .py files with the same filename from different dirs both load correctly."""
    import tempfile

    tool1_py = """\
from gptme.tools.base import ToolSpec

tool1 = ToolSpec(
    name="collision_tool_1",
    desc="Tool 1",
    available=True,
)
"""
    tool2_py = """\
from gptme.tools.base import ToolSpec

tool2 = ToolSpec(
    name="collision_tool_2",
    desc="Tool 2",
    available=True,
)
"""
    with tempfile.TemporaryDirectory() as dir1, tempfile.TemporaryDirectory() as dir2:
        path1 = Path(dir1) / "mytool.py"
        path2 = Path(dir2) / "mytool.py"  # same filename, different directory
        path1.write_text(tool1_py)
        path2.write_text(tool2_py)

        tools1 = load_from_file(path1)
        tools2 = load_from_file(path2)

        assert len(tools1) == 1
        assert tools1[0].name == "collision_tool_1"
        assert len(tools2) == 1
        assert tools2[0].name == "collision_tool_2"


# --- get_toolchain strict/non-strict tests ---


def test_get_toolchain_strict_raises_on_missing():
    """Test that get_toolchain raises ValueError for unknown tools when strict=True."""
    with pytest.raises(ValueError, match="not found"):
        get_toolchain(["nonexistent_tool_xyz"], strict=True)


def test_get_toolchain_strict_raises_on_unavailable():
    """Test that get_toolchain raises ValueError for unavailable tools when strict=True."""
    from gptme.tools.base import ToolSpec

    available = get_available_tools()
    unavailable_tool = ToolSpec(
        name="fake_unavailable_strict",
        desc="A fake unavailable tool",
        available=False,
    )
    available.append(unavailable_tool)

    try:
        with pytest.raises(ValueError, match="unavailable"):
            get_toolchain(["fake_unavailable_strict"], strict=True)
    finally:
        available.remove(unavailable_tool)


def test_get_toolchain_unavailable_uses_available_hint():
    """An unavailable tool's available_hint is surfaced in the error message."""
    from gptme.tools.base import ToolSpec

    available = get_available_tools()
    unavailable_tool = ToolSpec(
        name="fake_with_hint",
        desc="A fake unavailable tool",
        available=False,
        available_hint="start the fake server (or set FAKE_BACKEND=cloud)",
    )
    available.append(unavailable_tool)
    try:
        with pytest.raises(
            ValueError, match="start the fake server .or set FAKE_BACKEND=cloud."
        ):
            get_toolchain(["fake_with_hint"], strict=True)
    finally:
        available.remove(unavailable_tool)


def test_unavailable_message_falls_back_to_generic():
    """Without a hint, the message is accurate (not 'invalid choice'/'missing deps')."""
    from gptme.tools import _unavailable_message
    from gptme.tools.base import ToolSpec

    spec = ToolSpec(name="foo", desc="x", available=False)
    msg = _unavailable_message("foo", [spec])
    assert msg.startswith("Tool 'foo' is unavailable")
    assert "availability check failed" in msg


def test_get_toolchain_nonstrict_skips_missing():
    """Test that get_toolchain skips unknown tools when strict=False."""
    # Should not raise, just warn and skip
    tools = get_toolchain(["save", "nonexistent_tool_xyz"], strict=False)
    tool_names = [t.name for t in tools]
    assert "save" in tool_names
    assert "nonexistent_tool_xyz" not in tool_names


def test_get_toolchain_glob_matches_mcp_tools():
    """Glob allowlists should match grouped MCP tool names."""
    from gptme.tools.base import ToolSpec

    fake_tools = [
        ToolSpec(name="discord.read_channel", desc="Read", is_mcp=True),
        ToolSpec(name="discord.send_message", desc="Send", is_mcp=True),
        ToolSpec(name="save", desc="Save"),
    ]

    with patch("gptme.tools.get_available_tools", return_value=fake_tools):
        tools = get_toolchain(["discord.*"], strict=True)

    assert [tool.name for tool in tools] == [
        "discord.read_channel",
        "discord.send_message",
    ]


def test_get_toolchain_warns_when_plain_allowlist_excludes_mcp_tools():
    """Plain allowlists should warn once when they filter out available MCP tools."""
    import gptme.tools
    from gptme.tools.base import ToolSpec

    clear_tools()
    fake_tools = [
        ToolSpec(name="discord.read_channel", desc="Read", is_mcp=True),
        ToolSpec(name="discord.send_message", desc="Send", is_mcp=True),
        ToolSpec(name="save", desc="Save"),
    ]

    with (
        patch("gptme.tools.get_available_tools", return_value=fake_tools),
        patch.object(gptme.tools, "_warned_mcp_allowlists", set()),
        patch.object(gptme.tools.logger, "warning") as mock_warning,
    ):
        tools = get_toolchain(["save"], strict=True)
        repeated_tools = get_toolchain(["save"], strict=True)

    assert [tool.name for tool in tools] == ["save"]
    assert [tool.name for tool in repeated_tools] == ["save"]
    mock_warning.assert_called_once()
    args = mock_warning.call_args.args
    rendered_warning = args[0] % args[1:]
    assert "Tool allowlist excluded MCP tools" in rendered_warning
    assert "discord.read_channel" in rendered_warning
    assert "discord.send_message" in rendered_warning
    assert "<server>.*" in rendered_warning


def test_normalize_tool_allowlist_does_not_warn_per_item():
    """Normalizing a multi-tool allowlist must not emit one MCP warning per tool."""
    import gptme.tools
    from gptme.config.cli_setup import _normalize_tool_allowlist
    from gptme.tools.base import ToolSpec

    clear_tools()
    fake_tools = [
        ToolSpec(name="time.get_current_time", desc="Time", is_mcp=True),
        ToolSpec(name="save", desc="Save"),
        ToolSpec(name="shell", desc="Shell"),
    ]

    with (
        patch("gptme.tools.get_available_tools", return_value=fake_tools),
        patch.object(gptme.tools, "_warned_mcp_allowlists", set()),
        patch.object(gptme.tools.logger, "warning") as mock_warning,
    ):
        normalized = _normalize_tool_allowlist(["save", "shell"])

    assert normalized == ["save", "shell"]
    mock_warning.assert_not_called()


def test_builtin_tool_descriptions_are_not_truncated(monkeypatch):
    """A built-in tool's description must fit the cap, or its end is dropped.

    Every available tool is loaded, because ipython names the functions of all
    of them. The names go into registries of their own: the real ones are shared
    by the whole process, so tests before and after this one would see each other.
    """
    from gptme.tools import python as python_tool
    from gptme.tools.base import MAX_TOOL_DESCRIPTION_LENGTH

    monkeypatch.setattr(python_tool, "registered_functions", {})
    monkeypatch.setattr(python_tool, "registered_function_tools", {})
    available = get_available_tools(include_mcp=False)
    init_tools([tool.name for tool in available if tool.is_available])
    # Mirror the composite expression used in _spec2tool (llm_openai.py) to catch
    # tools whose spec.desc alone would exceed the limit (e.g. no instructions set).
    lengths = {
        tool.name: len(tool.get_instructions("tool") or tool.desc or "")
        for tool in get_tools()
    }
    assert "ipython" in lengths
    too_long = {n: c for n, c in lengths.items() if c > MAX_TOOL_DESCRIPTION_LENGTH}
    assert not too_long


def test_get_toolchain_nonstrict_skips_unavailable():
    """Test that get_toolchain skips unavailable tools when strict=False."""
    from gptme.tools.base import ToolSpec

    available = get_available_tools()
    unavailable_tool = ToolSpec(
        name="fake_unavailable_nonstrict",
        desc="A fake unavailable tool",
        available=False,
    )
    available.append(unavailable_tool)

    try:
        tools = get_toolchain(["save", "fake_unavailable_nonstrict"], strict=False)
        tool_names = [t.name for t in tools]
        assert "save" in tool_names
        assert "fake_unavailable_nonstrict" not in tool_names
    finally:
        available.remove(unavailable_tool)


def test_plain_thread_subagent_cannot_clobber_parent_tool_list():
    """Regression guard for the #554 "transient non-runnable" root cause.

    The historical hypothesis was that a thread-mode subagent shares the parent's
    ``_loaded_tools_var`` list object (because "threading.Thread copies the parent
    context") and mutates it mid-turn, making an already-loaded parent tool
    transiently non-runnable. That premise is false:

    - A plain ``threading.Thread`` starts with a *fresh, empty* contextvars
      context, so the child's ``_loaded_tools_var`` is independent of the parent's.
    - The loaded-tools list is only ever appended to in place or replaced via
      ``.set()`` (a context-local rebind); it is never cleared/removed in place.

    Together these make it impossible for a plain-thread subagent to remove a
    tool the parent already loaded. This test locks that invariant in.
    """
    import threading

    from gptme.tools import _loaded_tools_var
    from gptme.tools.base import ToolSpec

    def _noop_execute(*_args, **_kwargs):
        yield None

    read_like = ToolSpec(
        name="read", desc="d", execute=_noop_execute, block_types=["read"]
    )
    parent_list = [read_like]
    token = _loaded_tools_var.set(parent_list)
    try:
        loaded_read = get_tool("read")
        assert loaded_read is not None and loaded_read.execute

        observations: dict[str, object] = {}

        def child():
            observations["child_sees_parent_list"] = (
                _loaded_tools_var.get() is parent_list
            )
            # Whatever the child does to its own tool list (clear + repopulate,
            # exactly like _create_subagent_thread does) must not touch the parent.
            clear_tools()
            _loaded_tools_var.set(
                [ToolSpec(name="save", desc="d", execute=_noop_execute)]
            )

        t = threading.Thread(target=child)
        t.start()
        t.join()

        # In standard GIL-enabled builds a plain thread starts with a fresh
        # context, so the child must NOT see the parent's list.
        # In Python 3.13 free-threaded builds (python3.13t, PEP 703) the thread
        # DOES copy the parent's context at creation time, so the child WILL see
        # the parent's list — clear_tools() is the load-bearing isolation there.
        _is_freethreaded = not getattr(sys, "_is_gil_enabled", lambda: True)()
        if _is_freethreaded:
            assert observations["child_sees_parent_list"] is True
        else:
            assert observations["child_sees_parent_list"] is False
        # Parent's read is still loaded and runnable after the child ran.
        assert _loaded_tools_var.get() is parent_list
        read_after = get_tool("read")
        assert read_after is not None and read_after.execute
    finally:
        _loaded_tools_var.reset(token)
