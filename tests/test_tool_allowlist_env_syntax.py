"""TOOL_ALLOWLIST from env/[env] is documented alongside --tools (docs/tools.rst
'Pass ... to --tools (CLI) or set the TOOL_ALLOWLIST environment variable',
followed by +/-/none examples) but cli_setup only does a plain split."""

import re

import pytest

from gptme.config import setup_config_from_cli


@pytest.fixture(autouse=True)
def isolate_tool_env(monkeypatch):
    for key in (
        "TOOL_ALLOWLIST",
        "GPTME_TOOL_ALLOWLIST",
        "TOOL_FORMAT",
        "GPTME_TOOL_FORMAT",
    ):
        monkeypatch.delenv(key, raising=False)


@pytest.mark.parametrize(
    ("value", "check"),
    [
        ("-shell", lambda tools: "shell" not in tools and "save" in tools),
        # every exclusion carries its own '-', as in --tools=-shell,-computer
        (
            "-save,-shell",
            lambda tools: "shell" not in tools and "save" not in tools,
        ),
        (
            "-save, -shell",
            lambda tools: "shell" not in tools and "save" not in tools,
        ),
        # use opt-in tools with no availability check (browser/rag need extras)
        (
            "+form,+choice",
            lambda tools: "form" in tools and "choice" in tools and "shell" in tools,
        ),
        ("+form", lambda tools: "form" in tools and "shell" in tools),
        ("none", lambda tools: tools == []),
    ],
)
def test_tool_allowlist_env_supports_cli_syntax(tmp_path, monkeypatch, value, check):
    monkeypatch.setenv("TOOL_ALLOWLIST", value)
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    logdir = tmp_path / "logs"
    logdir.mkdir()

    config = setup_config_from_cli(
        workspace=workspace,
        logdir=logdir,
        model=None,
        tool_allowlist=None,
        tool_format=None,
        stream=True,
        interactive=True,
        agent_path=None,
    )
    assert config.chat is not None
    assert check(config.chat.tools or []), config.chat.tools


@pytest.mark.parametrize("value", [" ", ",", " , , ", "\t", " ,\n"])
@pytest.mark.parametrize("interactive", [True, False])
def test_empty_tool_allowlist_does_not_enable_defaults(
    tmp_path, monkeypatch, value, interactive
):
    from gptme.config import ChatConfig
    from gptme.config.cli_setup import tools_from_setting

    monkeypatch.setenv("TOOL_ALLOWLIST", value)
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    logdir = tmp_path / "logs"
    config = setup_config_from_cli(
        workspace=workspace, logdir=logdir, interactive=interactive
    )
    assert config.chat is not None
    assert config.chat.tools == ([] if interactive else ["complete"])
    assert ChatConfig.from_logdir(logdir).tools == []
    # The server and gptme-util read the same setting through this function.
    assert tools_from_setting(value, list) == []


INVALID = ["-shell,save", "+form,-shell", "none,shell", "-read-only"]


@pytest.mark.parametrize("value", INVALID)
def test_invalid_tool_allowlist_env_is_an_error(tmp_path, monkeypatch, value):
    """Falling back to the defaults would turn on what the setting leaves out:
    "-shell,save" would start with the shell. An unknown name is an error too."""
    monkeypatch.setenv("TOOL_ALLOWLIST", value)
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    with pytest.raises(
        ValueError, match=f"Invalid TOOL_ALLOWLIST '{re.escape(value)}'"
    ):
        setup_config_from_cli(workspace=workspace, logdir=tmp_path / "logs")


def test_tools_flag_wins_over_an_invalid_setting(tmp_path, monkeypatch):
    """The way out for somebody who cannot change the setting."""
    monkeypatch.setenv("TOOL_ALLOWLIST", "-shell,save")
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    config = setup_config_from_cli(
        workspace=workspace,
        logdir=tmp_path / "logs",
        tool_allowlist="save",
        interactive=False,
    )
    assert config.chat is not None
    assert "shell" not in (config.chat.tools or [])


@pytest.mark.parametrize("value", ["-SHELL", "-shel", "-save,-shel"])
def test_tool_allowlist_env_warns_on_unknown_exclusion(
    tmp_path, monkeypatch, caplog, value
):
    """An unknown exclusion warns like --tools instead of forcing plugin
    discovery (and a hard startup failure) during config setup."""
    monkeypatch.setenv("TOOL_ALLOWLIST", value)
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    with caplog.at_level("WARNING", logger="gptme.config.cli_setup"):
        config = setup_config_from_cli(workspace=workspace, logdir=tmp_path / "logs")
    assert config.chat is not None
    assert "not in the default toolset" in caplog.text


def test_tool_allowlist_env_complete_exclusion_does_not_warn_noninteractive(
    tmp_path, monkeypatch, caplog
):
    """-complete is applied non-interactively, so it must not log "cannot be excluded"."""
    monkeypatch.setenv("TOOL_ALLOWLIST", "-complete")
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    with caplog.at_level("WARNING", logger="gptme.config.cli_setup"):
        config = setup_config_from_cli(
            workspace=workspace, logdir=tmp_path / "logs", interactive=False
        )
    assert config.chat is not None
    assert "complete" not in (config.chat.tools or [])
    assert "not in the default toolset" not in caplog.text


@pytest.mark.parametrize("value", ["-form", "-someserver.sometool"])
def test_tool_allowlist_env_allows_non_default_exclusion(tmp_path, monkeypatch, value):
    """Opt-in tools and MCP names are valid to exclude even if not loaded."""
    monkeypatch.setenv("TOOL_ALLOWLIST", value)
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    config = setup_config_from_cli(workspace=workspace, logdir=tmp_path / "logs")
    assert config.chat is not None
    assert "shell" in (config.chat.tools or [])


def test_parser_strips_each_exclusion_prefix():
    """The internal exclusion spec has one leading '-', not one per name."""
    from gptme.config.cli_setup import parse_tool_specs

    spec = parse_tool_specs(["-save,-shell"])
    assert spec == "-save,shell"
    assert spec[1:].split(",") == ["save", "shell"]


@pytest.mark.parametrize(
    "spec", ["+none", "-none", "+NoNe", "+none,shell", "- none", "+ none", "-\tNoNe"]
)
def test_parser_rejects_prefixed_none(spec):
    from gptme.config.cli_setup import parse_tool_specs

    with pytest.raises(ValueError, match="'none'"):
        parse_tool_specs([spec])


def test_env_preset_cannot_be_combined_with_other_tools(tmp_path, monkeypatch):
    monkeypatch.setenv("TOOL_ALLOWLIST", "read-only,shell")
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    with pytest.raises(ValueError, match="cannot be combined"):
        setup_config_from_cli(
            workspace=workspace, logdir=tmp_path / "logs", interactive=False
        )


@pytest.mark.parametrize(
    ("value", "loaded", "not_loaded"),
    [
        ("-shell", "save", "shell"),
        ("+form", "form", "choice"),
        ("save, patch", "patch", "shell"),
        ("none", None, "save"),
    ],
)
def test_init_tools_reads_the_setting_like_the_cli(
    monkeypatch, value, loaded, not_loaded
):
    """gptme-server and gptme-util reach init_tools() without the CLI's config
    setup; "-shell" was looked up there as a tool called "-shell"."""
    from gptme.config import Config, set_config
    from gptme.tools import clear_tools, get_tools, init_tools

    monkeypatch.setenv("TOOL_ALLOWLIST", value)
    set_config(Config())
    clear_tools()
    try:
        init_tools(include_mcp=False)
        names = {t.name for t in get_tools()}
    finally:
        clear_tools()
    assert loaded is None or loaded in names
    assert not_loaded not in names


@pytest.mark.parametrize(
    ("value", "interactive", "expect_watch", "expect_complete"),
    [
        ("-shell", True, False, False),
        ("-shell", False, False, True),
        ("+form", True, True, False),
        ("+form", False, False, True),
        ("-watch", True, False, False),
        ("-complete", True, True, False),
        ("-complete", False, False, False),
        ("-shell, -complete", False, False, False),
    ],
)
def test_init_tools_matches_cli_for_relative_tool_allowlist(
    tmp_path, monkeypatch, value, interactive, expect_watch, expect_complete
):
    """init_tools(None) and setup_config_from_cli must resolve +/- TOOL_ALLOWLIST
    to the same tool set, including interactive watch and non-interactive complete."""
    from gptme.config import ChatConfig, Config, set_config
    from gptme.tools import clear_tools, get_tools, init_tools

    monkeypatch.setenv("TOOL_ALLOWLIST", value)

    workspace = tmp_path / "workspace"
    workspace.mkdir()
    cli_config = setup_config_from_cli(
        workspace=workspace,
        logdir=tmp_path / "logs",
        interactive=interactive,
    )
    assert cli_config.chat is not None
    clear_tools()
    try:
        init_tools(cli_config.chat.tools, include_mcp=False, interactive=interactive)
        cli_names = {t.name for t in get_tools()}
    finally:
        clear_tools()

    set_config(Config(chat=ChatConfig(interactive=interactive)))
    clear_tools()
    try:
        init_tools(include_mcp=False)
        direct_names = {t.name for t in get_tools()}
    finally:
        clear_tools()

    assert direct_names == cli_names
    assert ("watch" in direct_names) is expect_watch
    assert ("complete" in direct_names) is expect_complete


@pytest.mark.parametrize(
    "value", ["-complete", "-shell,-complete", "-shell, -complete"]
)
def test_init_tools_honors_complete_exclusion_when_noninteractive(monkeypatch, value):
    """Excluding complete in TOOL_ALLOWLIST must not be undone when interactive=False."""
    from gptme.config import ChatConfig, Config, set_config
    from gptme.tools import clear_tools, get_tools, init_tools

    monkeypatch.setenv("TOOL_ALLOWLIST", value)
    set_config(Config(chat=ChatConfig(interactive=False)))
    clear_tools()
    try:
        init_tools(include_mcp=False)
        names = {t.name for t in get_tools()}
    finally:
        clear_tools()
    assert "complete" not in names
    if "shell" in value:
        assert "shell" not in names


def test_init_tools_without_a_chat_adds_no_session_tools(monkeypatch):
    """Like the defaults: `watch` and `complete` belong to a conversation."""
    from gptme.config import Config, set_config
    from gptme.tools import clear_tools, get_tools, init_tools

    monkeypatch.setenv("TOOL_ALLOWLIST", "+form")
    set_config(Config())
    clear_tools()
    try:
        init_tools(include_mcp=False)
        names = {t.name for t in get_tools()}
    finally:
        clear_tools()
    assert "form" in names
    assert not names & {"watch", "complete"}


@pytest.mark.parametrize(
    ("value", "interactive", "expect_shell", "expect_complete"),
    [("-shell", True, False, False), ("-shell", False, False, True)]
    + [("+form", None, True, False), ("+form", False, True, True)],
)
def test_tools_from_setting_resolves_a_relative_value(
    value, interactive, expect_shell, expect_complete
):
    """The server and gptme-util read the setting this way, not through init_tools."""
    from gptme.config.cli_setup import tools_from_setting
    from gptme.tools import get_toolchain

    names = tools_from_setting(
        value,
        lambda: get_toolchain(None, strict=False, include_mcp=False),
        interactive=interactive,
        include_mcp=False,
    )
    assert names is not None
    assert ("shell" in names) is expect_shell
    assert ("complete" in names) is expect_complete


@pytest.mark.parametrize("value", [*INVALID, "read-only,shell", "+read-only"])
def test_init_tools_refuses_an_invalid_setting(monkeypatch, value):
    from gptme.config import Config, set_config
    from gptme.tools import UnknownToolError, clear_tools, get_tools, init_tools

    monkeypatch.setenv("TOOL_ALLOWLIST", value)
    set_config(Config())
    clear_tools()
    try:
        # the class whose message gptme-server and gptme-util print in one line
        with pytest.raises(UnknownToolError, match="Invalid TOOL_ALLOWLIST"):
            init_tools(include_mcp=False)
        assert get_tools() == []
    finally:
        clear_tools()
