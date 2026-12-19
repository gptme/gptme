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


@pytest.mark.parametrize("allowlist", ["+subagent", "-patch", "+save"])
def test_implicit_watch_dropped_on_noninteractive_resume(tmp_path, allowlist):
    """``--tools +subagent`` / ``-patch`` must not leak watch into a
    ``--non-interactive`` resume. The caller is setup_config_from_cli with
    no ``--tools`` on the second run (gptme/gptme#6519)."""
    first = _setup(tmp_path, allowlist, True)
    assert first.chat
    assert "watch" in (first.chat.tools or [])
    loaded = [t.name for t in init_tools(first.chat.tools, interactive=True)]
    assert "watch" in loaded

    clear_tools()
    resumed = _setup(tmp_path, None, False)
    assert resumed.chat
    loaded = [t.name for t in init_tools(resumed.chat.tools, interactive=False)]
    assert "watch" not in loaded
    saved = ChatConfig.from_logdir(tmp_path / "logs")
    assert saved.implicit_watch
    assert "watch" in (saved.tools or [])

    clear_tools()
    again = _setup(tmp_path, None, True)
    assert again.chat
    assert "watch" in [t.name for t in init_tools(again.chat.tools, interactive=True)]


def test_plus_subagent_keeps_watch_on_interactive_resume(tmp_path):
    _setup(tmp_path, "+subagent", True)
    clear_tools()
    resumed = _setup(tmp_path, None, True)
    assert resumed.chat
    loaded = [t.name for t in init_tools(resumed.chat.tools, interactive=True)]
    assert "watch" in loaded


def test_explicit_plus_watch_noninteractive_keeps_watch(tmp_path):
    config = _setup(tmp_path, "+watch", False)
    assert config.chat
    loaded = [t.name for t in init_tools(config.chat.tools, interactive=False)]
    assert "watch" in loaded


@pytest.mark.parametrize(
    "allowlist",
    [
        "shell,watch",
        "+watch",
        "+subagent,watch",
        "shell,watch,subagent",
        "shell,save,patch,append,ipython,watch",
    ],
)
def test_explicit_saved_watch_kept_on_noninteractive_resume(tmp_path, allowlist):
    """``--tools shell,watch`` / ``+watch`` must keep watch on a
    ``--non-interactive`` resume with no ``--tools`` (gptme/gptme#6519)."""
    first = _setup(tmp_path, allowlist, True)
    assert first.chat
    assert "watch" in (first.chat.tools or [])

    clear_tools()
    resumed = _setup(tmp_path, None, False)
    assert resumed.chat
    loaded = [t.name for t in init_tools(resumed.chat.tools, interactive=False)]
    assert "watch" in loaded


@pytest.mark.parametrize("allowlist", ["shell,watch", "+watch", "+subagent,watch"])
def test_explicit_override_clears_implicit_watch(tmp_path, allowlist):
    first = _setup(tmp_path, "+save", True)
    assert first.chat and first.chat.implicit_watch
    clear_tools()
    override = _setup(tmp_path, allowlist, True)
    assert override.chat and not override.chat.implicit_watch
    clear_tools()
    resumed = _setup(tmp_path, None, False)
    assert resumed.chat
    assert "watch" in [
        t.name for t in init_tools(resumed.chat.tools, interactive=False)
    ]


def test_legacy_saved_watch_list_is_explicit(tmp_path):
    """No provenance means an explicit list, regardless of its shape."""
    from gptme.tools import get_toolchain

    tools = [t.name for t in get_toolchain(None)] + ["watch", "subagent"]
    ChatConfig(_logdir=tmp_path / "logs", tools=tools).save()
    resumed = _setup(tmp_path, None, False)
    assert resumed.chat
    assert "watch" in [
        t.name for t in init_tools(resumed.chat.tools, interactive=False)
    ]


def test_replacement_tool_list_clears_implicit_watch(tmp_path):
    """The config loader used by server PATCH must reset old provenance too."""
    first = _setup(tmp_path, "+save", True)
    assert first.chat and first.chat.implicit_watch
    replaced = ChatConfig.load_or_create(
        tmp_path / "logs", ChatConfig(tools=["shell", "watch"])
    ).save()
    assert not replaced.implicit_watch
    clear_tools()
    resumed = _setup(tmp_path, None, False)
    assert resumed.chat
    assert "watch" in [
        t.name for t in init_tools(resumed.chat.tools, interactive=False)
    ]


def test_explicit_majority_of_defaults_keeps_watch(tmp_path):
    from gptme.tools import get_toolchain

    defaults = [t.name for t in get_toolchain(None)]
    # The old heuristic dropped watch when the explicit list omitted just one
    # default, even though watch was named. Match that boundary exactly.
    allowlist = ",".join([*defaults[:-1], "watch"])
    _setup(tmp_path, allowlist, True)
    clear_tools()
    resumed = _setup(tmp_path, None, False)
    assert resumed.chat
    assert "watch" in [
        t.name for t in init_tools(resumed.chat.tools, interactive=False)
    ]


@pytest.mark.parametrize("interactive", [True, False])
def test_plain_delegate_keeps_interactive_defaults(tmp_path, monkeypatch, interactive):
    """``gptme --delegate`` with no ``-t`` is the default toolset plus
    ``subagent``; it must not lose ``watch`` in an interactive session."""
    monkeypatch.setenv("GPTME_DELEGATE", "3")
    config = _setup(tmp_path, None, interactive)

    assert config.chat
    tools = config.chat.tools or []
    assert "subagent" in tools
    assert ("watch" in tools) is interactive
    assert config.chat.implicit_watch is interactive

    loaded = [t.name for t in init_tools(config.chat.tools, interactive=interactive)]
    assert ("watch" in loaded) is interactive
