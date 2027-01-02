"""Relative ``+x``/``-x`` tool selections persist and re-resolve on resume."""

from __future__ import annotations

import re
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from gptme.commands.base import CommandContext
from gptme.commands.llm import cmd_tools
from gptme.config import ChatConfig, get_config, setup_config_from_cli
from gptme.message import Message
from gptme.tools import (
    UnknownToolError,
    clear_tools,
    get_toolchain,
    get_tools,
    init_tools,
    relative_tool_selector,
    resolve_tool_allowlist_spec,
)
from gptme.tools._allowlist import (
    canonicalize_relative_spec,
    parse_tool_specs,
    relative_spec_additions,
    relative_spec_exclusions,
)
from gptme.tools.base import ToolSpec

NEW_DEFAULT = "new_default_tool"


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


@contextmanager
def _inject_default(name: str = NEW_DEFAULT):
    """Make ``get_toolchain(None)`` include an extra default tool.

    Patches both the tools module (resolve) and cli_setup (normalize).
    """
    extra = ToolSpec(name=name, desc="simulated upgrade default")
    real = get_toolchain

    def wrapped(allowlist=None, **kwargs):
        if allowlist is not None and extra.name in allowlist:
            filtered = [item for item in allowlist if item != extra.name]
            result = list(real(filtered, **kwargs))
            if extra.name not in [t.name for t in result]:
                result.append(extra)
            return result
        result = list(real(allowlist, **kwargs))
        if allowlist is None and extra.name not in [t.name for t in result]:
            result.append(extra)
        return result

    with (
        patch("gptme.tools.get_toolchain", wrapped),
        patch("gptme.config.cli_setup.get_toolchain", wrapped),
    ):
        yield


def test_relative_selector_shape():
    assert relative_tool_selector(["+read"]) == "+read"
    assert relative_tool_selector(["-watch"]) == "-watch"
    assert relative_tool_selector(["-save,-shell"]) == "-save,shell"
    assert relative_tool_selector(["+read,+browser"]) == "+read,browser"
    assert relative_tool_selector(["+subagent,watch"]) == "+subagent,watch"
    assert relative_tool_selector(["+read", "+browser"]) == "+read,browser"
    assert relative_tool_selector(["-shell", "-watch"]) == "-shell,watch"
    assert relative_tool_selector(["shell"]) is None
    assert relative_tool_selector(["read-only"]) is None
    assert relative_tool_selector([]) is None
    assert relative_tool_selector(None) is None
    assert relative_tool_selector(["+read", "subagent"]) == "+read,subagent"


def test_relative_selector_reads_a_bare_name_next_to_an_exclusion_as_an_addition():
    """The web UI appends the tool a user adds, so ``-watch`` + ``subagent`` is
    "the defaults minus watch plus subagent". ``--tools`` still refuses the mix."""
    assert relative_tool_selector(["-watch", "subagent"]) == "-watch,+subagent"
    assert relative_tool_selector(["-shell,watch", "a", "b"]) == "-shell,watch,+a,+b"
    # The spec reads back as itself, which is what a resume saves.
    assert relative_tool_selector(["-watch,+subagent"]) == "-watch,+subagent"
    assert relative_spec_additions("-watch,+subagent") == ("subagent",)
    assert relative_spec_exclusions("-watch,+subagent") == ("watch",)
    assert relative_spec_additions("+read,browser") == ("read", "browser")
    assert relative_spec_additions("-watch") == ()
    with pytest.raises(ValueError, match="Cannot mix bare tool names"):
        parse_tool_specs(["-watch,subagent"])


def test_canonicalize_relative_spec_keeps_the_addition_sign(tmp_path, monkeypatch):
    (tmp_path / "custom_rel.py").write_text("# placeholder\n")
    monkeypatch.chdir(tmp_path)
    assert canonicalize_relative_spec("-watch,+./custom_rel.py") == (
        f"-watch,+{tmp_path / 'custom_rel.py'}"
    )


def test_saved_exclusion_with_an_added_tool_resumes_with_both(tmp_path):
    """``-watch`` saved, then ``subagent`` added by a settings save: the resume
    drops watch, adds subagent and follows the defaults."""
    logdir = tmp_path / "logs"
    logdir.mkdir()
    ChatConfig(_logdir=logdir, tools=["-watch", "subagent"]).save()
    with _inject_default():
        resumed = _setup(tmp_path, None, True)
    assert resumed.chat
    tools = resumed.chat.tools or []
    assert "watch" not in tools
    assert "subagent" in tools
    assert NEW_DEFAULT in tools
    assert ChatConfig.from_logdir(logdir).tools == ["-watch,+subagent"]
    # Resuming the saved form again changes nothing.
    clear_tools()
    again = _setup(tmp_path, None, True)
    assert again.chat
    assert "watch" not in (again.chat.tools or [])
    assert "subagent" in (again.chat.tools or [])


@pytest.mark.parametrize("selection", [["-none"], ["+none"], ["+read,none"], ["-NONE"]])
def test_relative_selector_refuses_none_like_the_parser(selection):
    """`--tools -none` is refused; a saved or API list must not load the defaults."""
    with pytest.raises(ValueError, match="'none' must be used alone"):
        relative_tool_selector(selection)


def test_canonicalize_relative_spec_paths(tmp_path, monkeypatch):
    tool_file = tmp_path / "custom_rel.py"
    tool_file.write_text("# placeholder\n")
    monkeypatch.chdir(tmp_path)
    assert canonicalize_relative_spec("+read") == "+read"
    assert canonicalize_relative_spec("+./custom_rel.py") == f"+{tool_file.resolve()}"
    assert (
        canonicalize_relative_spec(f"+read,{tool_file}")
        == f"+read,{tool_file.resolve()}"
    )


def test_plus_read_persists_and_picks_up_new_default(tmp_path):
    first = _setup(tmp_path, "+read", True)
    assert first.chat
    assert "read" in (first.chat.tools or [])
    assert NEW_DEFAULT not in (first.chat.tools or [])
    saved = ChatConfig.from_logdir(tmp_path / "logs")
    assert saved.tools == ["+read"]
    assert not saved.implicit_watch

    clear_tools()
    with _inject_default():
        resumed = _setup(tmp_path, None, True)
    assert resumed.chat
    assert "read" in (resumed.chat.tools or [])
    assert NEW_DEFAULT in (resumed.chat.tools or [])
    assert ChatConfig.from_logdir(tmp_path / "logs").tools == ["+read"]


def test_minus_watch_persists_and_picks_up_new_default(tmp_path):
    first = _setup(tmp_path, "-watch", True)
    assert first.chat
    assert "watch" not in (first.chat.tools or [])
    saved = ChatConfig.from_logdir(tmp_path / "logs")
    assert saved.tools == ["-watch"]
    assert not saved.implicit_watch

    clear_tools()
    with _inject_default():
        resumed = _setup(tmp_path, None, True)
    assert resumed.chat
    assert NEW_DEFAULT in (resumed.chat.tools or [])
    assert "watch" not in (resumed.chat.tools or [])
    assert ChatConfig.from_logdir(tmp_path / "logs").tools == ["-watch"]


@pytest.mark.parametrize("saved", ["+resume_unknown_tool", "resume_unknown_tool"])
def test_saved_unknown_tool_is_skipped_with_a_warning(tmp_path, saved, caplog):
    """A saved tool that cannot be found here is skipped, plain or after a ``+``."""
    ChatConfig(_logdir=tmp_path / "logs", tools=[saved]).save()
    resumed = _setup(tmp_path, None, True)
    assert resumed.chat
    loaded = [t.name for t in init_tools(resumed.chat.tools, interactive=True)]
    assert "resume_unknown_tool" not in loaded
    assert "'resume_unknown_tool' is not known here" in caplog.text
    # The saved choice stays on disk, so the tool returns where it exists.
    assert ChatConfig.from_logdir(tmp_path / "logs").tools == [saved]


@pytest.mark.parametrize("glob", ["resume_down_server.*", "resume_none_*"])
def test_saved_glob_matching_no_tool_is_skipped_with_a_warning(tmp_path, glob, caplog):
    """``+github.*`` saved while an MCP server was up must resume with it down."""
    ChatConfig(_logdir=tmp_path / "logs", tools=[f"+{glob}"]).save()
    resumed = _setup(tmp_path, None, True)
    assert resumed.chat
    loaded = [t.name for t in init_tools(resumed.chat.tools, interactive=True)]
    assert loaded
    assert f"No tool here matches '{glob}'" in caplog.text
    # The saved choice stays on disk, so the glob matches again with the server up.
    assert ChatConfig.from_logdir(tmp_path / "logs").tools == [f"+{glob}"]


def test_saved_exclusion_with_a_glob_matching_no_tool_resumes(tmp_path, caplog):
    """The web UI can add ``github.*`` to a conversation saved with ``-watch``."""
    saved = ["-watch", "resume_down_server.*"]
    ChatConfig(_logdir=tmp_path / "logs", tools=saved).save()
    resumed = _setup(tmp_path, None, True)
    assert resumed.chat
    loaded = [t.name for t in init_tools(resumed.chat.tools, interactive=True)]
    assert loaded
    assert "watch" not in loaded
    assert "No tool here matches 'resume_down_server.*'" in caplog.text
    assert ChatConfig.from_logdir(tmp_path / "logs").tools == [
        "-watch,+resume_down_server.*"
    ]


def test_typed_glob_matching_no_tool_still_errors(tmp_path):
    with pytest.raises(UnknownToolError, match="resume_down_server"):
        _setup(tmp_path, "+resume_down_server.*", True)


@pytest.mark.parametrize("selection", ["+typo_tool", "+./missing.py"])
def test_invalid_relative_override_preserves_saved_selection(tmp_path, selection):
    logdir = tmp_path / "logs"
    ChatConfig(_logdir=logdir, tools=["shell"]).save()
    before = (logdir / "config.toml").read_bytes()

    with pytest.raises(ValueError, match="typo_tool|missing.py"):
        _setup(tmp_path, selection, True)

    assert (logdir / "config.toml").read_bytes() == before
    assert ChatConfig.from_logdir(logdir).tools == ["shell"]


def test_relative_save_omits_false_implicit_watch(tmp_path):
    config = _setup(tmp_path, "+read", True)
    path = tmp_path / "logs" / "config.toml"
    assert "implicit_watch" not in path.read_text()
    assert config.chat
    config.chat.save()
    assert "implicit_watch" not in path.read_text()
    assert ChatConfig.from_logdir(path.parent).tools == ["+read"]


def test_historical_concrete_list_stays_frozen(tmp_path):
    ChatConfig(_logdir=tmp_path / "logs", tools=["shell"]).save()
    with _inject_default():
        resumed = _setup(tmp_path, None, True)
    assert resumed.chat
    assert resumed.chat.tools == ["shell"]
    assert NEW_DEFAULT not in (resumed.chat.tools or [])


def test_none_stays_empty(tmp_path):
    first = _setup(tmp_path, "", True)
    assert first.chat
    assert first.chat.tools == []
    assert ChatConfig.from_logdir(tmp_path / "logs").tools == []

    clear_tools()
    with _inject_default():
        resumed = _setup(tmp_path, None, True)
    assert resumed.chat
    assert resumed.chat.tools == []
    assert ChatConfig.from_logdir(tmp_path / "logs").tools == []


def test_preset_stays_preset(tmp_path):
    first = _setup(tmp_path, "read-only", True)
    assert first.chat
    assert first.chat.tools == ["read-only"]
    assert ChatConfig.from_logdir(tmp_path / "logs").tools == ["read-only"]

    clear_tools()
    with _inject_default():
        resumed = _setup(tmp_path, None, True)
    assert resumed.chat
    assert resumed.chat.tools == ["read-only"]
    assert ChatConfig.from_logdir(tmp_path / "logs").tools == ["read-only"]


def test_cli_replacement_clears_relative_selector(tmp_path):
    _setup(tmp_path, "+read", True)
    assert ChatConfig.from_logdir(tmp_path / "logs").tools == ["+read"]

    clear_tools()
    replaced = _setup(tmp_path, "shell,save", True)
    assert replaced.chat
    assert replaced.chat.tools == ["shell", "save"]
    saved = ChatConfig.from_logdir(tmp_path / "logs")
    assert saved.tools == ["shell", "save"]
    assert not saved.implicit_watch

    clear_tools()
    with _inject_default():
        resumed = _setup(tmp_path, None, True)
    assert resumed.chat
    assert resumed.chat.tools == ["shell", "save"]
    assert NEW_DEFAULT not in (resumed.chat.tools or [])


def test_tool_allowlist_env_persists_relative(tmp_path, monkeypatch):
    monkeypatch.setenv("TOOL_ALLOWLIST", "+read")
    first = _setup(tmp_path, None, True)
    assert first.chat
    assert "read" in (first.chat.tools or [])
    assert ChatConfig.from_logdir(tmp_path / "logs").tools == ["+read"]


@pytest.mark.parametrize(
    ("configured", "flag", "expected"),
    [
        ("read,save", "-save", ["read"]),
        ("read,save", "+patch", ["read", "save", "patch"]),
        ("read,save", "-shell", ["read", "save"]),  # not in the list: no error
        ("read-only", "+save", ["read", "save"]),
        ("none", "+read", ["read"]),
        (",", "+read", ["read"]),
        ("read,save", "shell", ["shell"]),  # an exact list still replaces it
    ],
)
def test_relative_flag_changes_the_configured_list(
    tmp_path, monkeypatch, configured, flag, expected
):
    """``--tools=-x`` must not bring back tools that TOOL_ALLOWLIST leaves out."""
    monkeypatch.setenv("TOOL_ALLOWLIST", configured)
    first = _setup(tmp_path, flag, True)
    assert first.chat
    assert first.chat.tools == expected
    assert ChatConfig.from_logdir(tmp_path / "logs").tools == expected

    monkeypatch.delenv("TOOL_ALLOWLIST")
    resumed = _setup(tmp_path, None, True)
    assert resumed.chat
    assert resumed.chat.tools == expected


def test_relative_flag_joins_a_relative_setting(tmp_path, monkeypatch):
    monkeypatch.setenv("TOOL_ALLOWLIST", "-shell")
    first = _setup(tmp_path, "-save", True)
    assert first.chat
    tools = first.chat.tools or []
    assert "read" in tools
    assert not {"shell", "save"} & set(tools)
    assert ChatConfig.from_logdir(tmp_path / "logs").tools == ["-shell,save"]


@pytest.mark.parametrize(
    ("configured", "flag", "saved", "excluded", "added"),
    [
        ("-shell", "-save", "-shell,save", {"shell", "save"}, set()),
        ("+read", "+save", "+read,save", set(), {"read", "save"}),
        ("-shell", "+save", "-shell,+save", {"shell"}, {"save"}),
        ("+save", "-save", "-save", {"save"}, set()),
        ("-save", "+save", "+save", set(), {"save"}),
        ("-complete", "+read", "-complete,+read", {"complete"}, {"read"}),
    ],
)
@pytest.mark.parametrize("interactive", [False, True])
def test_relative_config_and_flag_round_trip(
    tmp_path, monkeypatch, configured, flag, saved, excluded, added, interactive
):
    """Compose both signs, then reload without the setting or flag.

    In particular, composing ``-shell`` with ``+save`` stores
    ``-shell,+save``: the plus is an addition inside a saved exclusion, not
    another exclusion or the CLI parser's mixed-sign input syntax.
    """
    monkeypatch.setenv("TOOL_ALLOWLIST", configured)
    first = _setup(tmp_path, flag, interactive)
    assert first.chat
    tools = set(first.chat.tools or [])
    assert not excluded & tools
    assert added <= tools
    assert ChatConfig.from_logdir(tmp_path / "logs").tools == [saved]

    monkeypatch.delenv("TOOL_ALLOWLIST")
    clear_tools()
    resumed = _setup(tmp_path, None, interactive)
    assert resumed.chat
    assert set(resumed.chat.tools or []) == tools
    assert ChatConfig.from_logdir(tmp_path / "logs").tools == [saved]
    resumed.chat.save()
    assert ChatConfig.from_logdir(tmp_path / "logs").tools == [saved]


@pytest.mark.parametrize("configured", ["+", "-", "+,", "-,"])
@pytest.mark.parametrize("flag", ["-save", "+save"])
def test_lone_sign_setting_means_the_defaults(tmp_path, monkeypatch, configured, flag):
    assert parse_tool_specs([configured]) is None
    baseline_path = tmp_path / "baseline"
    baseline_path.mkdir()
    baseline = _setup(baseline_path, flag, True)
    assert baseline.chat
    expected = list(baseline.chat.tools or [])

    clear_tools()
    monkeypatch.setenv("TOOL_ALLOWLIST", configured)
    first = _setup(tmp_path, flag, True)
    assert first.chat
    assert first.chat.tools == expected
    assert ChatConfig.from_logdir(tmp_path / "logs").tools == [flag]
    assert "shell" in expected
    assert ("save" in expected) == flag.startswith("+")


@pytest.mark.parametrize("flag", ["-complete", "-save"])
def test_excluded_complete_stays_out_of_a_configured_list(tmp_path, monkeypatch, flag):
    """An exact list cannot spell ``-complete``, so it holds for that run only."""
    monkeypatch.setenv("TOOL_ALLOWLIST", "read,save")
    first = _setup(tmp_path, flag, False)
    assert first.chat
    assert ("complete" in (first.chat.tools or [])) == (flag != "-complete")


@pytest.mark.parametrize("configured", [None, "+save", "read,save"])
@pytest.mark.parametrize(
    ("flag", "message"),
    [
        ("-s*", "Exclusions must name tools exactly"),
        ("+read-only", "cannot be combined with other tools"),
    ],
)
def test_invalid_relative_flag_names_the_flag_not_the_setting(
    tmp_path, monkeypatch, configured, flag, message
):
    """Direct setup callers get the same literal exclusion contract as the CLI."""
    if configured is not None:
        monkeypatch.setenv("TOOL_ALLOWLIST", configured)
    with pytest.raises(ValueError, match=message) as error:
        _setup(tmp_path, flag, True)
    assert f"tool selection {flag!r}" in str(error.value)
    assert "TOOL_ALLOWLIST" not in str(error.value)


@pytest.mark.parametrize("configured", ["s*,read", "read,-shell"])
def test_relative_flag_refuses_an_unclear_setting(tmp_path, monkeypatch, configured):
    """A pattern could bring the excluded tool back; a broken value is no default."""
    monkeypatch.setenv("TOOL_ALLOWLIST", configured)
    with pytest.raises(ValueError, match="TOOL_ALLOWLIST"):
        _setup(tmp_path, "-save", True)


def test_relative_flag_refuses_an_addition_that_brings_an_exclusion_back(
    tmp_path, monkeypatch
):
    monkeypatch.setenv("TOOL_ALLOWLIST", "read,save")
    with pytest.raises(ValueError, match="save"):
        _setup(tmp_path, "-save,+s*", True)


def test_custom_tool_path_relative_spec(tmp_path):
    tool_file = tmp_path / "custom_rel.py"
    tool_file.write_text(
        "from gptme.tools.base import ToolSpec\n"
        'tool = ToolSpec(name="custom_rel", desc="custom")\n'
    )
    spec = f"+{tool_file}"
    first = _setup(tmp_path, spec, True)
    assert first.chat
    live = first.chat.tools or []
    assert any(Path(item).name == "custom_rel.py" for item in live)
    assert "shell" in live
    saved = ChatConfig.from_logdir(tmp_path / "logs")
    assert saved.tools == [f"+{tool_file.resolve()}"]

    clear_tools()
    resumed = _setup(tmp_path, None, True)
    assert resumed.chat
    loaded = [t.name for t in init_tools(resumed.chat.tools, interactive=True)]
    assert "custom_rel" in loaded
    assert "shell" in loaded
    assert ChatConfig.from_logdir(tmp_path / "logs").tools == [spec]


def test_custom_tool_path_relative_spec_is_cwd_independent(tmp_path, monkeypatch):
    work = tmp_path / "work"
    work.mkdir()
    tool_file = work / "custom_rel.py"
    tool_file.write_text(
        "from gptme.tools.base import ToolSpec\n"
        'tool = ToolSpec(name="custom_rel", desc="custom")\n'
    )
    monkeypatch.chdir(work)
    first = _setup(tmp_path, "+./custom_rel.py", True)
    assert first.chat
    saved = ChatConfig.from_logdir(tmp_path / "logs")
    assert saved.tools == [f"+{tool_file.resolve()}"]

    other = tmp_path / "other"
    other.mkdir()
    monkeypatch.chdir(other)
    clear_tools()
    resumed = _setup(tmp_path, None, True)
    assert resumed.chat
    loaded = [t.name for t in init_tools(resumed.chat.tools, interactive=True)]
    assert "custom_rel" in loaded
    assert ChatConfig.from_logdir(tmp_path / "logs").tools == [
        f"+{tool_file.resolve()}"
    ]


def test_later_save_keeps_relative_spec(tmp_path):
    first = _setup(tmp_path, "+read", True)
    assert first.chat
    assert first.chat._relative_tool_spec == "+read"
    assert "read" in (first.chat.tools or [])
    first.chat.name = "named"
    first.chat.save()
    saved = ChatConfig.from_logdir(tmp_path / "logs")
    assert saved.tools == ["+read"]
    assert saved.name == "named"
    assert not saved.implicit_watch


@pytest.mark.parametrize("interactive", [True, False])
@pytest.mark.parametrize("replacement", [[], ["read"]])
def test_save_writes_tools_a_caller_replaced(tmp_path, interactive, replacement):
    """The selector is a hint for the unchanged expansion, not for a new list."""
    first = _setup(tmp_path, "+read", interactive)
    assert first.chat
    first.chat.save()
    assert ChatConfig.from_logdir(tmp_path / "logs").tools == ["+read"]
    first.chat.tools = replacement
    first.chat.save()
    assert ChatConfig.from_logdir(tmp_path / "logs").tools == replacement


def test_init_tools_expands_relative_selector():
    loaded = [t.name for t in init_tools(["+read"], interactive=False)]
    defaults = [t.name for t in get_toolchain(None)]
    assert "read" in loaded
    assert "watch" not in loaded
    for name in defaults:
        assert name in loaded


def test_init_tools_relative_respects_interactive_watch():
    interactive = [t.name for t in init_tools(["+read"], interactive=True)]
    assert "watch" in interactive
    clear_tools()
    noninteractive = [t.name for t in init_tools(["+read"], interactive=False)]
    assert "watch" not in noninteractive


def test_init_tools_relative_include_mcp_false_skips_mcp(monkeypatch):
    calls: list[object] = []

    def fake_create(config: object) -> list:
        calls.append(config)
        return []

    monkeypatch.setattr("gptme.tools.mcp_adapter.create_mcp_tools", fake_create)
    clear_tools()
    loaded = init_tools(["+read"], include_mcp=False, interactive=False)
    assert calls == []
    assert "read" in [t.name for t in loaded]
    assert "read" in [t.name for t in get_tools()]


@pytest.mark.parametrize("selection", ["read,-shell", "read,none", "+read,-shell"])
def test_init_tools_invalid_env_allowlist_is_refused(monkeypatch, selection):
    monkeypatch.setenv("TOOL_ALLOWLIST", selection)
    get_config().chat = None

    with pytest.raises(ValueError, match="TOOL_ALLOWLIST"):
        init_tools(None)

    assert get_tools() == []


def test_init_tools_exact_env_allowlist_stays_restricted(monkeypatch):
    monkeypatch.setenv("TOOL_ALLOWLIST", "read")
    get_config().chat = None

    assert [tool.name for tool in init_tools(None)] == ["read"]


def test_init_tools_parses_tool_allowlist_env_mixed(monkeypatch):
    monkeypatch.setenv("TOOL_ALLOWLIST", "+read,save")
    get_config().chat = None
    clear_tools()
    loaded = [t.name for t in init_tools(interactive=False)]
    assert "read" in loaded
    assert "save" in loaded
    assert "shell" in loaded


@pytest.mark.parametrize("selection", ["+read", "-watch"])
def test_init_tools_relative_env_tolerates_unloadable_default(monkeypatch, selection):
    """A default tool with a missing companion is skipped, as for plain defaults."""
    monkeypatch.setenv("TOOL_ALLOWLIST", selection)
    get_config().chat = None
    clear_tools()
    real = get_toolchain

    def strict_blind(allowlist=None, **kwargs):
        if allowlist is None and kwargs.get("strict", True):
            raise UnknownToolError("companion unavailable")
        return real(allowlist, **kwargs)

    with patch("gptme.tools.get_toolchain", strict_blind):
        loaded = [t.name for t in init_tools(None, interactive=True)]
    assert "shell" in loaded


@pytest.mark.parametrize("selection", ["+read", "-watch"])
@pytest.mark.parametrize("source", ["env", "saved"])
def test_init_tools_relative_keeps_complete_when_autonomous(
    monkeypatch, selection, source
):
    """Like plain defaults: without ``complete`` the session cannot end its turn."""
    chat = ChatConfig(interactive=False)
    if source == "env":
        monkeypatch.setenv("TOOL_ALLOWLIST", selection)
    else:
        chat.tools = [selection]
    get_config().chat = chat
    clear_tools()
    assert "complete" in [t.name for t in init_tools()]
    clear_tools()
    assert "complete" not in [t.name for t in init_tools(interactive=True)]


@pytest.mark.parametrize(
    "saved",
    [["+read,-shell"], ["+read", "-shell"], ["-shell", "+read"]],
)
def test_mixed_saved_selection_is_refused_by_name(tmp_path, saved):
    """Refused, not dropped: falling back to defaults would re-enable ``shell``."""
    logdir = tmp_path / "logs"
    logdir.mkdir()
    ChatConfig(_logdir=logdir, tools=saved).save()
    with pytest.raises(ValueError, match="Cannot mix .*" + re.escape(repr(saved))):
        _setup(tmp_path, None, True)


def test_cmd_tools_load_replaces_relative_selector(tmp_path):
    _setup(tmp_path, "+read", True)
    logdir = tmp_path / "logs"
    assert ChatConfig.from_logdir(logdir).tools == ["+read"]

    manager = MagicMock()
    manager.log = MagicMock()
    manager.log.messages = [Message("user", "hello")]
    manager.logdir = logdir
    ctx = CommandContext(
        args=["load", "python"], full_args="load python", manager=manager
    )
    replacement = Message("system", "replacement")
    model_meta = MagicMock(full="provider/model")

    with (
        patch("gptme.llm.models.get_default_model", return_value=model_meta),
        patch("gptme.commands.llm._replacement_prompt", return_value=[replacement]),
        patch("gptme.tools.load_tool") as load_tool,
        patch("gptme.tools.get_tools") as get_tools_mock,
    ):
        load_tool.return_value = ToolSpec(name="python", desc="python")
        get_tools_mock.return_value = [
            ToolSpec(name="shell", desc="shell"),
            ToolSpec(name="read", desc="read"),
            ToolSpec(name="python", desc="python"),
        ]
        list(cmd_tools(ctx) or [])

    saved = ChatConfig.from_logdir(logdir)
    assert saved.tools == ["shell", "read", "python"]
    assert not saved.implicit_watch

    clear_tools()
    with _inject_default():
        resumed = _setup(tmp_path, None, True)
    assert resumed.chat
    assert resumed.chat.tools == ["shell", "read", "python"]
    assert NEW_DEFAULT not in (resumed.chat.tools or [])


@pytest.mark.parametrize("saved", ["-shell,docs.search", "-github.create_issue"])
def test_cmd_tools_load_with_saved_exclusion_keeps_no_exclusion_entry(tmp_path, saved):
    """A saved ``-x`` spec names no tool the user chose, so it must not be kept
    as an "unavailable" entry that makes the next resume refuse the mixed list."""
    logdir = tmp_path / "logs"
    logdir.mkdir()
    ChatConfig(_logdir=logdir, tools=[saved]).save()

    manager = MagicMock()
    manager.log = MagicMock()
    manager.log.messages = [Message("user", "hello")]
    manager.logdir = logdir
    ctx = CommandContext(
        args=["load", "python"], full_args="load python", manager=manager
    )
    model_meta = MagicMock(full="provider/model")

    with (
        patch("gptme.llm.models.get_default_model", return_value=model_meta),
        patch(
            "gptme.commands.llm._replacement_prompt",
            return_value=[Message("system", "replacement")],
        ),
        patch("gptme.tools.load_tool") as load_tool,
        patch("gptme.tools.get_tools") as get_tools_mock,
    ):
        load_tool.return_value = ToolSpec(name="python", desc="python")
        get_tools_mock.return_value = [
            ToolSpec(name="read", desc="read"),
            ToolSpec(name="python", desc="python"),
        ]
        list(cmd_tools(ctx) or [])

    tools = ChatConfig.from_logdir(logdir).tools
    assert tools == ["read", "python"]
    assert relative_tool_selector(tools) is None


def test_resume_of_saved_selector_tolerates_unloadable_default(tmp_path):
    """A saved +x resumes when a default tool's companion is missing, like init_tools."""
    _setup(tmp_path, "+read", True)
    clear_tools()
    real = get_toolchain

    def strict_blind(allowlist=None, **kwargs):
        if allowlist is None and kwargs.get("strict", True):
            raise UnknownToolError("companion unavailable")
        return real(allowlist, **kwargs)

    with patch("gptme.tools.get_toolchain", strict_blind):
        resumed = _setup(tmp_path, None, True)
    assert resumed.chat
    assert "read" in (resumed.chat.tools or [])


def test_cmd_tools_load_keeps_complete_a_loaded_tool_requires(tmp_path):
    _setup(tmp_path, "+read", True)
    logdir = tmp_path / "logs"
    manager = MagicMock()
    manager.log = MagicMock()
    manager.log.messages = [Message("user", "hello")]
    manager.logdir = logdir
    ctx = CommandContext(
        args=["load", "finisher"], full_args="load finisher", manager=manager
    )
    finisher = ToolSpec(name="finisher", desc="f", requires_tools=["complete"])
    with (
        patch("gptme.llm.models.get_default_model") as model,
        patch(
            "gptme.commands.llm._replacement_prompt",
            return_value=[Message("system", "replacement")],
        ),
        patch("gptme.tools.load_tool", return_value=finisher),
        patch("gptme.tools.get_tools") as get_tools_mock,
    ):
        model.return_value = MagicMock(full="provider/model")
        get_tools_mock.return_value = [
            ToolSpec(name="shell", desc="shell"),
            finisher,
            ToolSpec(name="complete", desc="complete"),
        ]
        list(cmd_tools(ctx) or [])

    assert ChatConfig.from_logdir(logdir).tools == ["shell", "finisher", "complete"]


def test_cmd_tools_load_tolerates_unloadable_default(tmp_path):
    """The provenance lookup skips a default whose companion is missing, like init_tools."""
    _setup(tmp_path, "+read", True)
    logdir = tmp_path / "logs"
    manager = MagicMock()
    manager.log = MagicMock()
    manager.log.messages = [Message("user", "hello")]
    manager.logdir = logdir
    ctx = CommandContext(
        args=["load", "python"], full_args="load python", manager=manager
    )
    real = get_toolchain

    def strict_blind(allowlist=None, **kwargs):
        if allowlist is None and kwargs.get("strict", True):
            raise UnknownToolError("companion unavailable")
        return real(allowlist, **kwargs)

    with (
        patch("gptme.llm.models.get_default_model") as model,
        patch(
            "gptme.commands.llm._replacement_prompt",
            return_value=[Message("system", "replacement")],
        ),
        patch("gptme.tools.load_tool") as load_tool,
        patch("gptme.tools.get_tools") as get_tools_mock,
        patch("gptme.tools.get_toolchain", strict_blind),
    ):
        model.return_value = MagicMock(full="provider/model")
        load_tool.return_value = ToolSpec(name="python", desc="python")
        get_tools_mock.return_value = [
            ToolSpec(name="shell", desc="shell"),
            ToolSpec(name="read", desc="read"),
            ToolSpec(name="python", desc="python"),
        ]
        list(cmd_tools(ctx) or [])

    assert ChatConfig.from_logdir(logdir).tools == ["shell", "read", "python"]


def test_cmd_tools_load_keeps_implicit_watch_on_defaults(tmp_path):
    logdir = tmp_path / "logs"
    ChatConfig(
        _logdir=logdir,
        tools=["shell", "save", "watch"],
        implicit_watch=True,
    ).save()
    assert ChatConfig.from_logdir(logdir).implicit_watch

    manager = MagicMock()
    manager.log = MagicMock()
    manager.log.messages = [Message("user", "hello")]
    manager.logdir = logdir
    ctx = CommandContext(
        args=["load", "python"], full_args="load python", manager=manager
    )
    replacement = Message("system", "replacement")
    model_meta = MagicMock(full="provider/model")

    with (
        patch("gptme.llm.models.get_default_model", return_value=model_meta),
        patch("gptme.commands.llm._replacement_prompt", return_value=[replacement]),
        patch("gptme.tools.load_tool") as load_tool,
        patch("gptme.tools.get_tools") as get_tools_mock,
    ):
        load_tool.return_value = ToolSpec(name="python", desc="python")
        get_tools_mock.return_value = [
            ToolSpec(name="shell", desc="shell"),
            ToolSpec(name="python", desc="python"),
        ]
        list(cmd_tools(ctx) or [])

    saved = ChatConfig.from_logdir(logdir)
    assert saved.tools == ["shell", "python"]
    assert saved.implicit_watch


def test_cmd_tools_load_watch_clears_implicit_watch(tmp_path):
    logdir = tmp_path / "logs"
    ChatConfig(
        _logdir=logdir,
        tools=["shell", "save"],
        implicit_watch=True,
    ).save()

    manager = MagicMock()
    manager.log = MagicMock()
    manager.log.messages = [Message("user", "hello")]
    manager.logdir = logdir
    ctx = CommandContext(
        args=["load", "watch"], full_args="load watch", manager=manager
    )
    replacement = Message("system", "replacement")
    model_meta = MagicMock(full="provider/model")

    with (
        patch("gptme.llm.models.get_default_model", return_value=model_meta),
        patch("gptme.commands.llm._replacement_prompt", return_value=[replacement]),
        patch("gptme.tools.load_tool") as load_tool,
        patch("gptme.tools.get_tools") as get_tools_mock,
    ):
        load_tool.return_value = ToolSpec(name="watch", desc="watch")
        get_tools_mock.return_value = [
            ToolSpec(name="shell", desc="shell"),
            ToolSpec(name="save", desc="save"),
            ToolSpec(name="watch", desc="watch"),
        ]
        list(cmd_tools(ctx) or [])

    saved = ChatConfig.from_logdir(logdir)
    assert saved.tools == ["shell", "save", "watch"]
    assert not saved.implicit_watch


@pytest.mark.parametrize("saved_interactive", [False, True])
@pytest.mark.parametrize(
    ("selector", "tool_name", "implicit"),
    [
        ("+read", "python", True),
        ("-save", "python", True),
        ("+watch", "python", False),
        ("+wat*", "python", False),
        ("+w*", "python", False),
        ("-watch", "watch", False),
        ("-save,+wat*", "python", False),
    ],
)
def test_relative_tools_load_preserves_watch_provenance(
    tmp_path, selector, tool_name, implicit, saved_interactive
):
    """Resolve interactively, run /tools load, then resume non-interactively."""
    _setup(tmp_path, selector, saved_interactive)
    clear_tools()
    first = _setup(tmp_path, None, True)
    assert first.chat
    init_tools(first.chat.tools, interactive=True)
    logdir = tmp_path / "logs"
    assert ChatConfig.from_logdir(logdir).tools == [selector]
    manager = MagicMock()
    manager.log.messages = [Message("user", "hello")]
    manager.logdir = logdir
    ctx = CommandContext(
        args=["load", tool_name], full_args=f"load {tool_name}", manager=manager
    )
    from gptme.tools import get_available_tools

    # Supply the optional Python tool without starting a real kernel; keep the
    # real loaded tool set and load_tool persistence path, including watch.
    available = get_available_tools() + [ToolSpec(name="python", desc="python")]
    with (
        patch("gptme.tools.get_available_tools", return_value=available),
        patch(
            "gptme.llm.models.get_default_model",
            return_value=MagicMock(full="provider/model"),
        ),
        patch("gptme.commands.llm._replacement_prompt", return_value=[]),
    ):
        list(cmd_tools(ctx) or [])
    saved = ChatConfig.from_logdir(logdir)
    assert "watch" in (saved.tools or [])
    assert saved.implicit_watch is implicit
    # Auto-naming later saves this same live object, not the disk copy used by
    # cmd_tools. It must not restore the old selector or stale watch provenance.
    assert first.chat._relative_tool_spec is None
    assert first.chat.tools == saved.tools
    assert first.chat.implicit_watch is implicit
    first.chat.name = "named after loading"
    first.chat.save()
    assert ChatConfig.from_logdir(logdir).tools == saved.tools
    clear_tools()
    resumed = _setup(tmp_path, None, False)
    assert resumed.chat
    with patch("gptme.tools.get_available_tools", return_value=available):
        loaded = [
            tool.name for tool in init_tools(resumed.chat.tools, interactive=False)
        ]
    assert ("watch" in loaded) is (not implicit)


def test_default_tools_load_preserves_implicit_watch(tmp_path):
    """A plain-defaults session that loads a tool keeps watch provenance.

    ``chat.tools`` is ``None`` in a session started without ``--tools``; watch
    is loaded by ``init_tools``' interactive default. ``/tools load`` then
    writes a concrete list, and the saved provenance must still mark watch as
    implicit so a non-interactive resume drops it.
    """
    first = _setup(tmp_path, None, True)
    assert first.chat
    assert first.chat.tools is None
    init_tools(first.chat.tools, interactive=True)
    logdir = tmp_path / "logs"
    assert ChatConfig.from_logdir(logdir).tools is None
    manager = MagicMock()
    manager.log.messages = [Message("user", "hello")]
    manager.logdir = logdir
    ctx = CommandContext(
        args=["load", "python"], full_args="load python", manager=manager
    )
    from gptme.tools import get_available_tools

    available = get_available_tools() + [ToolSpec(name="python", desc="python")]
    with (
        patch("gptme.tools.get_available_tools", return_value=available),
        patch(
            "gptme.llm.models.get_default_model",
            return_value=MagicMock(full="provider/model"),
        ),
        patch("gptme.commands.llm._replacement_prompt", return_value=[]),
    ):
        list(cmd_tools(ctx) or [])

    saved = ChatConfig.from_logdir(logdir)
    assert "watch" in (saved.tools or [])
    assert saved.implicit_watch
    assert first.chat.tools == saved.tools
    assert first.chat.implicit_watch

    clear_tools()
    resumed = _setup(tmp_path, None, False)
    assert resumed.chat
    assert "watch" not in (resumed.chat.tools or [])
    with patch("gptme.tools.get_available_tools", return_value=available):
        loaded = [
            tool.name for tool in init_tools(resumed.chat.tools, interactive=False)
        ]
    assert "watch" not in loaded


@pytest.mark.parametrize(
    ("selection", "load", "kept"),
    [
        (None, "clarify", False),
        ("+todo", "clarify", False),
        ("-watch", "clarify", False),
        ("shell", "clarify", False),
        ("+comp*", "clarify", True),
        ("shell,complete", "clarify", True),
    ],
)
def test_tools_load_saves_complete_only_if_chosen(tmp_path, selection, load, kept):
    """An autonomous run adds ``complete`` by itself. ``/tools load`` must not save
    it as the user's choice, or a later interactive resume offers it."""
    first = _setup(tmp_path, selection, False)
    assert first.chat
    first.chat.interactive = False
    init_tools(first.chat.tools, interactive=False)
    logdir = tmp_path / "logs"
    manager = MagicMock(logdir=logdir)
    with (
        patch(
            "gptme.llm.models.get_default_model",
            return_value=MagicMock(full="provider/model"),
        ),
        patch("gptme.commands.llm._replacement_prompt", return_value=[]),
    ):
        list(
            cmd_tools(
                CommandContext(
                    args=["load", load], full_args=f"load {load}", manager=manager
                )
            )
            or []
        )
    assert "complete" in [tool.name for tool in get_tools()]
    saved = ChatConfig.from_logdir(logdir).tools or []
    assert load in saved
    assert ("complete" in saved) is kept


@pytest.mark.parametrize("selection", ["+myplugin_tool", "-watch"])
def test_relative_resume_discovers_registry_plugins(tmp_path, monkeypatch, selection):
    """The TUI setup caller defers discovery unless relative expansion needs it."""
    from gptme.plugins import registry
    from gptme.plugins.plugin import GptmePlugin

    plugin = GptmePlugin(
        name="selection-test", tools=[ToolSpec(name="myplugin_tool", desc="plugin")]
    )
    monkeypatch.setattr(registry, "_all_plugins", [])

    def discover(**kwargs):
        registry._all_plugins[:] = [plugin]
        return [plugin]

    monkeypatch.setattr("gptme.plugins.discover_all_plugins", discover)
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    setup_config_from_cli(
        workspace=workspace,
        logdir=tmp_path / "logs",
        model=None,
        tool_allowlist=selection,
        tool_format=None,
        stream=True,
        interactive=True,
        agent_path=None,
        discover_plugins=True,
    )
    clear_tools()
    registry._all_plugins.clear()
    resumed = _setup(tmp_path, None, True)
    assert resumed.chat
    assert "myplugin_tool" in (resumed.chat.tools or [])
    assert "myplugin_tool" in [t.name for t in init_tools(resumed.chat.tools)]


@pytest.mark.parametrize("init_kind", ["none", "original", "replacement"])
def test_tools_load_preserves_custom_file_on_resume(tmp_path, monkeypatch, init_kind):
    tool_file = tmp_path / "custom_rel.py"
    init_source = {
        "none": "",
        "original": "def init():\n    return tool\n",
        "replacement": (
            'def init():\n    return ToolSpec(name="custom_rel", desc="initialized")\n'
        ),
    }[init_kind]
    tool_file.write_text(
        "from gptme.tools.base import ToolSpec\n"
        + init_source
        + 'tool = ToolSpec(name="custom_rel", desc="custom"'
        + (", init=init" if init_kind != "none" else "")
        + ")\n"
    )
    monkeypatch.chdir(tmp_path)
    first = _setup(tmp_path, "+./custom_rel.py", True)
    assert first.chat
    init_tools(first.chat.tools)
    monkeypatch.setattr(
        "gptme.commands.llm._replacement_prompt", lambda *a, **k: iter(())
    )
    monkeypatch.setattr(
        "gptme.llm.models.get_default_model", lambda: MagicMock(full="test")
    )
    manager = MagicMock(logdir=tmp_path / "logs")
    list(
        cmd_tools(
            CommandContext(
                manager=manager, args=["load", "complete"], full_args="load complete"
            )
        )
    )
    saved = ChatConfig.from_logdir(tmp_path / "logs")
    assert str(tool_file) in (saved.tools or [])
    assert "custom_rel" not in (saved.tools or [])
    clear_tools()
    resumed = _setup(tmp_path, None, True)
    assert resumed.chat
    assert "custom_rel" in [t.name for t in init_tools(resumed.chat.tools)]


@pytest.mark.parametrize("interactive", [False, True])
def test_excluded_watch_resume_and_load_do_not_warn(
    tmp_path, monkeypatch, caplog, interactive
):
    first = _setup(tmp_path, "-watch", True)
    assert first.chat
    clear_tools()
    caplog.clear()
    resumed = _setup(tmp_path, None, interactive)
    assert resumed.chat
    init_tools(resumed.chat.tools)
    assert "clarify" not in [tool.name for tool in get_tools()]
    monkeypatch.setattr(
        "gptme.commands.llm._replacement_prompt", lambda *a, **k: iter(())
    )
    monkeypatch.setattr(
        "gptme.llm.models.get_default_model", lambda: MagicMock(full="test")
    )
    manager = MagicMock(logdir=tmp_path / "logs")
    list(
        cmd_tools(
            CommandContext(
                manager=manager, args=["load", "clarify"], full_args="load clarify"
            )
        )
    )
    assert "clarify" in [tool.name for tool in get_tools()]
    saved = ChatConfig.from_logdir(tmp_path / "logs")
    assert "clarify" in (saved.tools or [])
    assert "watch" not in [tool.name for tool in get_tools()]
    assert "watch" not in (saved.tools or [])
    assert "cannot be excluded" not in caplog.text


def test_excluded_complete_does_not_warn_on_resume(tmp_path, caplog):
    """A saved ``-complete`` re-resolves on each resume; it is a valid exclusion."""
    first = _setup(tmp_path, "-complete", True)
    assert first.chat
    assert ChatConfig.from_logdir(tmp_path / "logs").tools == ["-complete"]

    clear_tools()
    caplog.clear()
    resumed = _setup(tmp_path, None, True)
    assert resumed.chat
    init_tools(resumed.chat.tools)
    assert "cannot be excluded" not in caplog.text
    assert ChatConfig.from_logdir(tmp_path / "logs").tools == ["-complete"]


def test_live_save_after_env_limited_resume_keeps_the_saved_selector(tmp_path):
    """A later save of the live config must not freeze this run's env tools."""
    first = _setup(tmp_path, "-browser", True)
    assert first.chat
    logdir = tmp_path / "logs"
    assert ChatConfig.from_logdir(logdir).tools == ["-browser"]

    clear_tools()
    resumed = setup_config_from_cli(
        workspace=tmp_path / "workspace",
        logdir=logdir,
        model=None,
        tool_allowlist="+read",
        tool_format=None,
        stream=True,
        interactive=True,
        agent_path=None,
        tools_for_this_run=True,
    )
    assert resumed.chat
    assert "read" in (resumed.chat.tools or [])

    # ``/tools load`` and other later saves write from the live config.
    resumed.chat.save()
    assert ChatConfig.from_logdir(logdir).tools == ["-browser"]


@pytest.mark.parametrize("saved", ["-browser", None])
def test_tools_load_in_an_env_limited_resume_does_not_widen_the_saved_tools(
    tmp_path, saved
):
    """The environment limits one run: ``/tools load`` must not save its expansion."""
    first = _setup(tmp_path, saved, True)
    assert first.chat
    logdir = tmp_path / "logs"
    before = (logdir / "config.toml").read_text()

    clear_tools()
    resumed = setup_config_from_cli(
        workspace=tmp_path / "workspace",
        logdir=logdir,
        model=None,
        tool_allowlist="+read",
        tool_format=None,
        stream=True,
        interactive=True,
        agent_path=None,
        tools_for_this_run=True,
    )
    assert resumed.chat
    assert get_config().chat is resumed.chat

    manager = MagicMock()
    manager.log = MagicMock()
    manager.log.messages = [Message("user", "hello")]
    manager.logdir = logdir
    ctx = CommandContext(
        args=["load", "python"], full_args="load python", manager=manager
    )
    with (
        patch("gptme.llm.models.get_default_model", return_value=MagicMock(full="m")),
        patch("gptme.commands.llm._replacement_prompt", return_value=[]),
        patch("gptme.tools.load_tool") as load_tool,
        patch("gptme.tools.get_tools") as get_tools_mock,
    ):
        load_tool.return_value = ToolSpec(name="python", desc="python")
        get_tools_mock.return_value = [
            ToolSpec(name="shell", desc="shell"),
            ToolSpec(name="read", desc="read"),
            ToolSpec(name="browser", desc="browser"),
            ToolSpec(name="python", desc="python"),
        ]
        list(cmd_tools(ctx) or [])

    assert (logdir / "config.toml").read_text() == before
    # A later save of the live config (auto-naming) still writes the saved value.
    resumed.chat.save()
    assert (logdir / "config.toml").read_text() == before


@pytest.mark.parametrize("value", [",", ",,", " , "])
def test_tui_separator_only_selection_disables_tools(tmp_path, monkeypatch, value):
    pytest.importorskip("textual")
    from click.testing import CliRunner

    from gptme.tui import main as tui_main

    captured = []

    class SetupReached(Exception):
        pass

    real_setup = setup_config_from_cli

    def setup(**kwargs):
        config = real_setup(**kwargs)
        assert config.chat is not None
        captured.append(config.chat.tools)
        raise SetupReached

    monkeypatch.setattr(tui_main, "setup_config_from_cli", setup)
    result = CliRunner().invoke(
        tui_main.main,
        ["--name", "empty-tools", "--workspace", str(tmp_path), "--tools", value],
    )
    assert isinstance(result.exception, SetupReached), result.output
    assert captured == [[]]


@pytest.mark.parametrize("value", ["+", "-"])
def test_tui_bare_prefix_keeps_defaults(tmp_path, monkeypatch, value):
    """A bare prefix means "defaults", not "no tools".

    ``parse_tool_specs(["+"] )`` returns None (no explicit boundary). The TUI
    must not turn that into an empty selection, which would disable every tool.
    """
    pytest.importorskip("textual")
    from click.testing import CliRunner

    from gptme.tui import main as tui_main

    captured = []

    class SetupReached(Exception):
        pass

    real_setup = setup_config_from_cli

    def setup(**kwargs):
        config = real_setup(**kwargs)
        assert config.chat is not None
        captured.append(config.chat.tools)
        raise SetupReached

    monkeypatch.setattr(tui_main, "setup_config_from_cli", setup)
    result = CliRunner().invoke(
        tui_main.main,
        ["--name", "bare-prefix", "--workspace", str(tmp_path), "--tools", value],
    )
    assert isinstance(result.exception, SetupReached), result.output
    assert captured == [None]


def test_early_plugin_discovery_loads_dotenv_and_saved_chat(tmp_path, monkeypatch):
    """Relative specs trigger plugin discovery early; prep credentials/settings first.

    Plugin factories may read the user's ``.env`` and the saved conversation
    settings, and their results are cached, so discovery must run after both are
    in place (Greptile P1 on gptme/gptme#6603).
    """
    _setup(tmp_path, "+read", True)  # creates the saved conversation

    calls: list[str] = []
    seen_chat: list[ChatConfig] = []

    def fake_plugins():
        calls.append("plugins")
        chat = get_config().chat
        assert chat is not None
        seen_chat.append(chat)

    monkeypatch.setattr(
        "gptme.util.env_file.load_user_dotenv", lambda: calls.append("dotenv")
    )
    monkeypatch.setattr("gptme.init._init_plugins", fake_plugins)
    _setup(tmp_path, None, True)

    assert calls == ["dotenv", "plugins"]
    assert seen_chat and list(seen_chat[0].tools or []) == ["+read"]


def test_early_plugin_discovery_sees_the_workspace_in_use(tmp_path, monkeypatch):
    """With ``-w`` on a resume, plugins read that workspace, not the saved one."""
    _setup(tmp_path, "+read", True)
    other = tmp_path / "other"
    other.mkdir()
    seen: list[Path] = []

    def fake_plugins():
        chat = get_config().chat
        assert chat is not None
        seen.append(chat.workspace)

    monkeypatch.setattr("gptme.init._init_plugins", fake_plugins)
    setup_config_from_cli(
        workspace=other,
        logdir=tmp_path / "logs",
        interactive=True,
        workspace_explicit=True,
    )

    assert seen == [other]


@pytest.mark.parametrize("include_mcp", [False, True])
@pytest.mark.parametrize("connected", [False, True])
def test_excluded_mcp_tool_does_not_warn(caplog, monkeypatch, include_mcp, connected):
    """An offline MCP server does not turn its saved exclusions into typos."""
    from gptme.tools import get_available_tools

    available = get_available_tools(include_mcp=False)
    mcp = ToolSpec(name="github.create_issue", desc="create issue", is_mcp=True)
    monkeypatch.setattr(
        "gptme.tools.get_available_tools",
        lambda include_mcp=True: (
            available + ([mcp] if include_mcp and connected else [])
        ),
    )
    names, _ = resolve_tool_allowlist_spec(
        "-github.create_issue", interactive=True, include_mcp=include_mcp
    )
    assert mcp.name not in names
    assert "cannot be excluded" not in caplog.text


@pytest.mark.parametrize("include_mcp", [False, True])
def test_invalid_local_exclusion_still_warns(caplog, include_mcp):
    resolve_tool_allowlist_spec(
        "-not_a_local_tool", interactive=True, include_mcp=include_mcp
    )
    assert "not_a_local_tool" in caplog.text
    assert "cannot be excluded" in caplog.text


@pytest.mark.parametrize("mcp_state", ["disabled", "offline", "connected"])
def test_saved_mcp_exclusion_survives_resume_and_load(
    tmp_path, monkeypatch, caplog, mcp_state
):
    from gptme.tools import get_available_tools

    available = get_available_tools(include_mcp=False)
    mcp = ToolSpec(name="github.create_issue", desc="create issue", is_mcp=True)
    monkeypatch.setattr(
        "gptme.tools.get_available_tools",
        lambda include_mcp=True: (
            available + ([mcp] if include_mcp and mcp_state == "connected" else [])
        ),
    )
    _setup(tmp_path, "-github.create_issue", True)
    clear_tools()
    caplog.clear()
    resumed = _setup(tmp_path, None, True)
    assert resumed.chat
    init_tools(resumed.chat.tools, include_mcp=mcp_state != "disabled")
    monkeypatch.setattr("gptme.commands.llm._replacement_prompt", lambda *a, **k: [])
    monkeypatch.setattr(
        "gptme.llm.models.get_default_model", lambda: MagicMock(full="mock/test")
    )
    manager = MagicMock(logdir=tmp_path / "logs")
    list(
        cmd_tools(
            CommandContext(
                manager=manager, args=["load", "clarify"], full_args="load clarify"
            )
        )
    )
    assert mcp.name not in {t.name for t in get_tools()}
    assert mcp.name not in (ChatConfig.from_logdir(tmp_path / "logs").tools or [])
    assert "cannot be excluded" not in caplog.text


def test_tools_load_of_a_tool_requiring_watch_saves_watch_as_explicit(tmp_path):
    """A non-interactive default session has no ``watch``; a tool that requires it
    brings it in, and a later non-interactive resume must keep it."""
    logdir = tmp_path / "logs"
    ChatConfig(_logdir=logdir).save()
    assert ChatConfig.from_logdir(logdir).tools is None

    manager = MagicMock()
    manager.log.messages = [Message("user", "hello")]
    manager.logdir = logdir
    ctx = CommandContext(
        args=["load", "observer"], full_args="load observer", manager=manager
    )
    loaded = [ToolSpec(name="shell", desc="shell")]
    observer = ToolSpec(name="observer", desc="observer", requires_tools=["watch"])

    def fake_load_tool(name, **kwargs):
        loaded.extend([observer, ToolSpec(name="watch", desc="watch")])
        return observer

    with (
        patch("gptme.llm.models.get_default_model", return_value=MagicMock(full="p/m")),
        patch("gptme.commands.llm._replacement_prompt", return_value=[]),
        patch("gptme.tools.load_tool", side_effect=fake_load_tool),
        patch("gptme.tools.get_tools", side_effect=lambda: list(loaded)),
    ):
        list(cmd_tools(ctx) or [])

    saved = ChatConfig.from_logdir(logdir)
    assert saved.tools == ["shell", "observer", "watch"]
    assert not saved.implicit_watch


def test_tools_load_of_a_tool_requiring_the_implicit_watch_makes_it_explicit(tmp_path):
    """Interactive defaults load ``watch`` by themselves; loading a tool that
    requires it makes the saved ``watch`` a choice."""
    logdir = tmp_path / "logs"
    ChatConfig(_logdir=logdir).save()
    manager = MagicMock()
    manager.log.messages = [Message("user", "hello")]
    manager.logdir = logdir
    ctx = CommandContext(
        args=["load", "observer"], full_args="load observer", manager=manager
    )
    loaded = [ToolSpec(name="shell", desc="shell"), ToolSpec(name="watch", desc="w")]
    observer = ToolSpec(name="observer", desc="observer", requires_tools=["watch"])

    def fake_load_tool(name, **kwargs):
        loaded.append(observer)
        return observer

    with (
        patch("gptme.llm.models.get_default_model", return_value=MagicMock(full="p/m")),
        patch("gptme.commands.llm._replacement_prompt", return_value=[]),
        patch("gptme.tools.load_tool", side_effect=fake_load_tool),
        patch("gptme.tools.get_tools", side_effect=lambda: list(loaded)),
    ):
        list(cmd_tools(ctx) or [])

    saved = ChatConfig.from_logdir(logdir)
    assert saved.tools == ["shell", "watch", "observer"]
    assert not saved.implicit_watch


def test_tools_load_keeps_a_watch_that_an_earlier_tool_requires(tmp_path):
    """``+observer`` brought ``watch`` in before this load: a non-interactive
    resume must not drop it from under ``observer``."""
    logdir = tmp_path / "logs"
    ChatConfig(_logdir=logdir, tools=["+observer"]).save()
    manager = MagicMock()
    manager.log.messages = [Message("user", "hello")]
    manager.logdir = logdir
    ctx = CommandContext(args=["load", "read"], full_args="load read", manager=manager)
    loaded = [
        ToolSpec(name="observer", desc="observer", requires_tools=["watch"]),
        ToolSpec(name="watch", desc="w"),
    ]
    read = ToolSpec(name="read", desc="read")

    def fake_load_tool(name, **kwargs):
        loaded.append(read)
        return read

    with (
        patch("gptme.llm.models.get_default_model", return_value=MagicMock(full="p/m")),
        patch("gptme.commands.llm._replacement_prompt", return_value=[]),
        patch("gptme.tools.load_tool", side_effect=fake_load_tool),
        patch("gptme.tools.get_tools", side_effect=lambda: list(loaded)),
        patch(
            "gptme.tools.resolve_tool_allowlist_spec",
            return_value=(["observer", "watch"], True),
        ),
    ):
        list(cmd_tools(ctx) or [])

    saved = ChatConfig.from_logdir(logdir)
    assert saved.tools == ["observer", "watch", "read"]
    assert not saved.implicit_watch


def _resume_under_env(tmp_path, tool_allowlist, interactive=True):
    """Resume the conversation in ``tmp_path/logs`` as the CLI does for an env limit."""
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
        tools_for_this_run=True,
    )


def test_env_limited_resume_does_not_freeze_defaults_on_a_later_save(
    tmp_path, monkeypatch
):
    """A conversation saved with plain defaults keeps following the defaults.

    Resuming it under an environment allowlist expands this run's tools in
    memory. A later save from that live config (auto-naming, a settings save)
    must write the saved defaults back, not this run's expansion.
    """
    _setup(tmp_path, None, True)
    assert ChatConfig.from_logdir(tmp_path / "logs").tools is None

    clear_tools()
    monkeypatch.setenv("TOOL_ALLOWLIST", "+read")
    resumed = _resume_under_env(tmp_path, "+read")
    assert resumed.chat
    assert "read" in (resumed.chat.tools or [])
    assert ChatConfig.from_logdir(tmp_path / "logs").tools is None

    resumed.chat.save()
    assert ChatConfig.from_logdir(tmp_path / "logs").tools is None


def test_env_limited_resume_keeps_a_saved_concrete_list(tmp_path, monkeypatch):
    """The same for a conversation saved with an explicit list of names."""
    ChatConfig(_logdir=tmp_path / "logs", tools=["shell", "save"]).save()

    clear_tools()
    monkeypatch.setenv("TOOL_ALLOWLIST", "+read")
    resumed = _resume_under_env(tmp_path, "+read")
    assert resumed.chat
    assert "read" in (resumed.chat.tools or [])

    resumed.chat.save()
    assert ChatConfig.from_logdir(tmp_path / "logs").tools == ["shell", "save"]


def test_env_limited_noninteractive_resume_keeps_the_saved_tools(tmp_path, monkeypatch):
    """The non-interactive `complete` adjustment is this run's, not the saved value."""
    _setup(tmp_path, None, True)
    assert ChatConfig.from_logdir(tmp_path / "logs").tools is None

    clear_tools()
    monkeypatch.setenv("TOOL_ALLOWLIST", "+read")
    resumed = _resume_under_env(tmp_path, "+read", interactive=False)
    assert resumed.chat
    assert "complete" in (resumed.chat.tools or [])

    resumed.chat.save()
    assert ChatConfig.from_logdir(tmp_path / "logs").tools is None


def test_relative_flag_sees_the_setting_of_a_saved_chat_without_plugin_discovery(
    tmp_path,
):
    """Frontends that skip plugin discovery attach the saved chat later."""
    logdir = tmp_path / "logs"
    ChatConfig(env={"TOOL_ALLOWLIST": "read,save"}, _logdir=logdir).save()
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    resumed = setup_config_from_cli(
        workspace=workspace,
        logdir=logdir,
        model=None,
        tool_allowlist="-save",
        tool_format=None,
        stream=True,
        interactive=True,
        agent_path=None,
        discover_plugins=False,
    )
    assert resumed.chat
    assert resumed.chat.tools == ["read"]


def test_relative_flag_over_an_exact_setting_still_discovers_plugins_late(
    tmp_path, monkeypatch
):
    """Without discovery up front, a plugin tool must load before names are checked."""
    from gptme.plugins import registry
    from gptme.plugins.plugin import GptmePlugin

    plugin = GptmePlugin(
        name="late-test", tools=[ToolSpec(name="late_plugin_tool", desc="plugin")]
    )
    monkeypatch.setattr(registry, "_all_plugins", [])

    def discover(**kwargs):
        registry._all_plugins[:] = [plugin]
        return [plugin]

    monkeypatch.setattr("gptme.plugins.discover_all_plugins", discover)
    monkeypatch.setenv("TOOL_ALLOWLIST", "read")
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    resumed = setup_config_from_cli(
        workspace=workspace,
        logdir=tmp_path / "logs",
        model=None,
        tool_allowlist="+late_plugin_tool",
        tool_format=None,
        stream=True,
        interactive=True,
        agent_path=None,
        discover_plugins=False,
    )
    registry._all_plugins.clear()
    assert resumed.chat
    assert resumed.chat.tools == ["read", "late_plugin_tool"]


def test_relative_flag_on_a_resumed_conversation_ignores_the_setting(
    tmp_path, monkeypatch
):
    """A resumed conversation's own tools outrank TOOL_ALLOWLIST as the base."""
    first = _setup(tmp_path, "shell,read,save", True)
    assert first.chat
    assert first.chat.tools == ["shell", "read", "save"]

    monkeypatch.setenv("TOOL_ALLOWLIST", "read,save")
    clear_tools()
    resumed = _setup(tmp_path, "-save", True)
    assert resumed.chat
    tools = resumed.chat.tools or []
    assert "shell" in tools
    assert "save" not in tools


@pytest.mark.parametrize(
    ("start", "flag", "saved"),
    [
        ("read,save", "-save", ["read"]),
        ("read,save", "+vision", ["read", "save", "vision"]),
        ("read,save", "-shell", ["read", "save"]),  # not there: no error
        ("read", "-read", []),
        ("read-only", "-shell", ["read-only"]),  # still the preset
        ("read-only", "+todo", ["read", "todo"]),
        ("", "+read", ["read"]),  # started with --tools none
        ("-shell", "+read", ["-shell,+read"]),
        ("-shell", "-save", ["-shell,save"]),
        ("-shell", "+shell", ["+shell"]),
        ("+vision", "-save", ["-save,+vision"]),
        (None, "-shell", ["-shell"]),  # no list of its own: the defaults
    ],
)
def test_relative_flag_on_a_resume_changes_the_conversations_tools(
    tmp_path, start, flag, saved
):
    """``-x``/``+x`` must not bring back tools the conversation was started without."""
    _setup(tmp_path, start, True)
    clear_tools()
    resumed = _setup(tmp_path, flag, True)
    assert resumed.chat
    assert ChatConfig.from_logdir(tmp_path / "logs").tools == saved
    if start != "+vision" and flag != "+shell":
        assert "shell" not in (resumed.chat.tools or [])

    # The next plain resume has the same tools.
    clear_tools()
    again = _setup(tmp_path, None, True)
    assert again.chat
    assert set(again.chat.tools or []) == set(resumed.chat.tools or [])


def test_relative_flags_on_two_resumes_after_a_configured_start(tmp_path, monkeypatch):
    """Each flag changes what the last run saved; the setting only starts it."""
    monkeypatch.setenv("TOOL_ALLOWLIST", "read,save")
    for flag, tools in [
        (None, ["read", "save"]),
        ("-save", ["read"]),
        ("+save", ["read", "save"]),
    ]:
        clear_tools()
        config = _setup(tmp_path, flag, True)
        assert config.chat
        assert config.chat.tools == tools
        assert ChatConfig.from_logdir(tmp_path / "logs").tools == tools


@pytest.mark.parametrize(
    ("start", "flag", "saved"),
    [
        (["read", "gone_tool"], "+save", ["read", "save", "gone_tool"]),
        (["read", "save", "gone_tool"], "-save", ["read", "gone_tool"]),
        (["-shell,+gone_tool"], "+read", ["-shell,+gone_tool,+read"]),
        # A pattern stays a pattern, whether it matches something now or not.
        (["read", "gone*"], "+save", ["read", "save", "gone*"]),
        (["read", "github.*"], "+save", ["read", "save", "github.*"]),
        (["read", "vis*"], "+save", ["read", "save", "vis*"]),
        (["save", "hint:read-only"], "+todo", ["save", "todo", "hint:read-only"]),
    ],
)
def test_relative_flag_on_a_resume_tolerates_a_saved_tool_that_is_gone(
    tmp_path, start, flag, saved
):
    """It is skipped as on a plain resume; only a typed name has to exist."""
    _setup(tmp_path, "read", True)
    stored = ChatConfig.from_logdir(tmp_path / "logs")
    stored.tools = start
    stored.save()
    clear_tools()
    _setup(tmp_path, flag, True)
    assert ChatConfig.from_logdir(tmp_path / "logs").tools == saved

    clear_tools()
    with pytest.raises(ValueError, match="no_such_tool"):
        _setup(tmp_path, "+no_such_tool", True)


def test_relative_flag_on_a_resume_keeps_an_automatic_watch_automatic(tmp_path):
    _setup(tmp_path, "read", True)
    stored = ChatConfig.from_logdir(tmp_path / "logs")
    stored.tools, stored.implicit_watch = ["read", "save", "watch"], True
    stored.save()
    clear_tools()
    _setup(tmp_path, "-save", True)
    after = ChatConfig.from_logdir(tmp_path / "logs")
    assert (after.tools, after.implicit_watch) == (["read", "watch"], True)


def test_relative_flag_on_a_resume_names_a_pattern_it_cannot_change(tmp_path):
    _setup(tmp_path, "read", True)
    stored = ChatConfig.from_logdir(tmp_path / "logs")
    stored.tools = ["+github.*"]
    stored.save()
    clear_tools()
    with pytest.raises(ValueError, match="this conversation's tools"):
        _setup(tmp_path, "-github.create_issue", True)


@pytest.mark.parametrize(
    ("configured", "flag", "saved"),
    [
        ("-shell", "+sh*", "+sh*"),
        ("-shell,-save", "+sh*", "-save,+sh*"),
    ],
)
def test_pattern_addition_overrides_a_configured_exclusion(
    tmp_path, monkeypatch, configured, flag, saved
):
    """The flag wins over the setting: it adds what the setting excluded."""
    monkeypatch.setenv("TOOL_ALLOWLIST", configured)
    first = _setup(tmp_path, flag, True)
    assert first.chat
    assert "shell" in (first.chat.tools or [])
    assert ChatConfig.from_logdir(tmp_path / "logs").tools == [saved]
