"""``watch`` is part of the default toolset in interactive sessions only."""

import pytest

from gptme.config import ChatConfig, get_config, setup_config_from_cli
from gptme.tools import clear_tools, init_tools


def _setup(tmp_path, tool_allowlist, interactive):
    workspace = tmp_path / "workspace"
    workspace.mkdir(exist_ok=True)
    return setup_config_from_cli(
        workspace=workspace,
        logdir=tmp_path / "logs",
        model=None,
        tool_allowlist=tool_allowlist,
        tool_format=None,
        stream=True,
        interactive=interactive,
        agent_path=None,
    )


@pytest.fixture(autouse=True)
def _isolate(monkeypatch):
    monkeypatch.delenv("TOOL_ALLOWLIST", raising=False)
    monkeypatch.delenv("GPTME_TOOL_ALLOWLIST", raising=False)
    config = get_config()
    previous = config.chat
    clear_tools()
    yield
    clear_tools()
    get_config().chat = previous


@pytest.mark.parametrize("interactive", [True, False])
def test_default_session_loads_watch_only_when_interactive(tmp_path, interactive):
    config = _setup(tmp_path, None, interactive)
    # Nothing is pinned in the saved conversation config by the default.
    assert config.chat
    if interactive:
        assert config.chat.tools is None

    loaded = [t.name for t in init_tools(config.chat.tools, interactive=interactive)]

    assert ("watch" in loaded) is interactive


@pytest.mark.parametrize(
    ("allowlist", "interactive", "expected"),
    [
        ("+subagent", True, True),
        ("+subagent", False, False),
        ("-patch", True, True),
        ("-watch", True, False),
        ("-shell", True, False),
        ("shell,save", True, False),
    ],
)
def test_tool_flag_and_watch(tmp_path, allowlist, interactive, expected):
    config = _setup(tmp_path, allowlist, interactive)

    assert config.chat
    assert ("watch" in (config.chat.tools or [])) is expected


@pytest.mark.parametrize("allowlist", [None, "+save", "-patch"])
def test_tool_modules_without_watch_still_start(tmp_path, monkeypatch, allowlist):
    monkeypatch.setenv("TOOL_MODULES", "gptme.tools.shell,gptme.tools.save")
    config = _setup(tmp_path, allowlist, True)
    assert config.chat

    loaded = [t.name for t in init_tools(config.chat.tools, interactive=True)]

    assert "shell" in loaded
    assert "watch" not in loaded


def test_explicit_saved_list_does_not_gain_watch(tmp_path):
    config = get_config()
    config.chat = ChatConfig(tools=["shell"], interactive=True)

    loaded = [t.name for t in init_tools(None, interactive=True)]

    assert "watch" not in loaded
