"""Changing the agent profile of a saved conversation on resume.

Its instructions and tools change together, and a start that fails undoes both.
"""

import errno
import json
import sys
from pathlib import Path

import click
import pytest
from test_cli_resume_model_tool_format import (
    ANTHROPIC,
    _generations,
    _log_rows,
    _provider_context,
    _run_cli,
    _saved,
    _start,
    isolate,  # noqa: F401 - autouse fixture
)

from gptme.config import ChatConfig, setup_config_from_cli
from gptme.profiles import get_profile
from gptme.tools._allowlist import (
    apply_spec_to_profile_tools,
    expand_tool_allowlist_presets,
)


@pytest.mark.parametrize("applied", ["at the start", "on a resume"])
def test_cli_resume_can_leave_a_profile(tmp_path, applied):
    explorer = ["--agent-profile", "explorer"]
    start = explorer if applied == "at the start" else []
    first = _run_cli(tmp_path, "-m", "mock/echo", *start, "hi", tools=None)
    assert first.returncode == 0, first.stderr
    if not start:
        second = _run_cli(tmp_path, *explorer, "hi", tools=None)
        assert second.returncode == 0, second.stderr
    assert "EXPLORER mode" in _provider_context(tmp_path)
    logdir = tmp_path / "logs" / "resume-fmt"
    assert _saved(logdir)["tools"] == ["read", "chats"]

    default = ["--agent-profile", "default"]
    left = _run_cli(tmp_path, *default, "again", tools=None)
    assert left.returncode == 0, left.stderr
    context = _provider_context(tmp_path)
    assert "EXPLORER mode" not in context
    assert "## save" in context
    gens = _generations(_log_rows(tmp_path))

    for args in ([], default):
        same = _run_cli(tmp_path, *args, "once more", tools=None)
        assert same.returncode == 0, same.stderr
        assert "EXPLORER mode" not in _provider_context(tmp_path)
        assert _generations(_log_rows(tmp_path)) == gens


@pytest.mark.parametrize("env_tools", ["read", "+read", "none"])
@pytest.mark.parametrize("saved_tools", [["read", "chats"], ["read"], ["-save"]])
@pytest.mark.parametrize("interactive", [True, False])
def test_leaving_profile_env_tools_later_save(
    tmp_path: Path, env_tools: str, saved_tools: list[str], interactive: bool
) -> None:
    ws, logdir = _start(tmp_path, ANTHROPIC)
    saved = ChatConfig.from_logdir(logdir)
    saved.agent_profile = "explorer"
    saved.tools = saved_tools
    # Only explorer's own list came from the profile; the others were chosen.
    from_profile = saved_tools == ["read", "chats"]
    saved.profile_tool_spec = "" if from_profile else None
    saved.save()
    expected = None if from_profile else saved_tools

    cfg = setup_config_from_cli(
        workspace=ws,
        logdir=logdir,
        agent_profile="default",
        tool_allowlist="" if env_tools == "none" else env_tools,
        tools_for_this_run=True,
        interactive=interactive,
    )
    assert cfg.chat is not None
    assert _saved(logdir).get("tools") == expected
    # Auto-naming and other later saves use the live env-limited object.
    cfg.chat.name = "renamed"
    cfg.chat.save()
    assert _saved(logdir).get("tools") == expected
    assert _saved(logdir)["agent_profile"] == "default"

    again = setup_config_from_cli(workspace=ws, logdir=logdir, interactive=interactive)
    assert again.chat is not None
    assert _saved(logdir).get("tools") == expected


@pytest.mark.slow
@pytest.mark.parametrize("env_tools", ["read", "+read", "none"])
@pytest.mark.parametrize("chosen_tools", [None, "read"])
def test_cli_resume_leaving_profile_with_env_tools(
    tmp_path: Path, env_tools: str, chosen_tools: str | None
) -> None:
    """The env limits this run, not the tools saved after an explicit profile exit."""
    first = _run_cli(
        tmp_path,
        "-m",
        "mock/echo",
        "--agent-profile",
        "explorer",
        "hi",
        tools=chosen_tools,
    )
    assert first.returncode == 0, first.stderr
    logdir = tmp_path / "logs" / "resume-fmt"
    expected = _saved(logdir).get("tools") if chosen_tools is not None else None

    left = _run_cli(
        tmp_path,
        "--agent-profile",
        "default",
        "again",
        tools=None,
        extra_env={"GPTME_TOOL_ALLOWLIST": env_tools},
    )
    assert left.returncode == 0, left.stderr
    assert _saved(logdir)["agent_profile"] == "default"
    assert _saved(logdir).get("tools") == expected

    # A new process without the env must not stay frozen on explorer's tools.
    resumed = _run_cli(tmp_path, "once more", tools=None)
    assert resumed.returncode == 0, resumed.stderr
    assert _saved(logdir).get("tools") == expected
    assert ("## save" in _provider_context(tmp_path)) == (chosen_tools is None)
    assert "EXPLORER mode" not in _provider_context(tmp_path)


def test_cli_resume_leaving_a_profile_keeps_tools_chosen_by_hand(tmp_path):
    explorer = ["--agent-profile", "explorer"]
    first = _run_cli(tmp_path, "-m", "mock/echo", *explorer, "hi", tools="read")
    assert first.returncode == 0, first.stderr

    left = _run_cli(tmp_path, "--agent-profile", "default", "again", tools=None)
    assert left.returncode == 0, left.stderr
    context = _provider_context(tmp_path)
    assert "EXPLORER mode" not in context
    assert "## save" not in context
    assert _saved(tmp_path / "logs" / "resume-fmt")["tools"] == ["read"]


@pytest.mark.parametrize("hand_tools", ["read,chats", "chats,read"])
def test_cli_resume_leaving_a_profile_keeps_its_list_chosen_by_hand(
    tmp_path, hand_tools
):
    """A typed list equal to the profile's is still the user's boundary."""
    explorer = ["--agent-profile", "explorer"]
    first = _run_cli(tmp_path, "-m", "mock/echo", *explorer, "hi", tools=hand_tools)
    assert first.returncode == 0, first.stderr
    logdir = tmp_path / "logs" / "resume-fmt"
    assert sorted(_saved(logdir)["tools"]) == ["chats", "read"]

    for args in (["--agent-profile", "default"], []):
        run = _run_cli(tmp_path, *args, "again", tools=None)
        assert run.returncode == 0, run.stderr
        context = _provider_context(tmp_path)
        assert "EXPLORER mode" not in context
        assert "## save" not in context
        assert sorted(_saved(logdir)["tools"]) == ["chats", "read"]


@pytest.mark.slow
@pytest.mark.parametrize("repeat_profile", [False, True])
def test_cli_resume_explicit_tools_replace_profile_provenance(
    tmp_path: Path, repeat_profile: bool
) -> None:
    first = _run_cli(
        tmp_path, "-m", "mock/echo", "--agent-profile", "explorer", "hi", tools=None
    )
    assert first.returncode == 0, first.stderr
    logdir = tmp_path / "logs" / "resume-fmt"
    assert _saved(logdir)["profile_tool_spec"] == ""

    chosen = _run_cli(
        tmp_path,
        *(["--agent-profile", "explorer"] if repeat_profile else []),
        "again",
        tools="read,chats",
    )
    assert chosen.returncode == 0, chosen.stderr
    assert "profile_tool_spec" not in _saved(logdir)
    for args in (["--agent-profile", "default"], []):
        resumed = _run_cli(tmp_path, *args, "again", tools=None)
        assert resumed.returncode == 0, resumed.stderr
        assert _saved(logdir)["tools"] == ["read", "chats"]
        assert "## save" not in _provider_context(tmp_path)
        assert "EXPLORER mode" not in _provider_context(tmp_path)


@pytest.mark.slow
@pytest.mark.skipif(sys.platform == "win32", reason="requires a POSIX pseudo-terminal")
@pytest.mark.parametrize("exit_interactive", [True, False])
@pytest.mark.parametrize("change", [None, "-chats", "+watch"])
def test_cli_resume_leaves_interactive_profile_tools(
    tmp_path: Path, exit_interactive: bool, change: str | None
) -> None:
    first = _run_cli(
        tmp_path,
        "-m",
        "mock/echo",
        "--agent-profile",
        "explorer",
        "hi",
        tools=change,
        interactive=True,
    )
    assert first.returncode == 0, first.stderr
    assert "You are in interactive mode." in _provider_context(tmp_path)
    logdir = tmp_path / "logs" / "resume-fmt"
    assert _saved(logdir).get("implicit_watch", False) is False
    assert ("watch" in _saved(logdir)["tools"]) == (change == "+watch")

    left = _run_cli(
        tmp_path,
        "--agent-profile",
        "default",
        "again",
        tools=None,
        interactive=exit_interactive,
    )
    assert left.returncode == 0, left.stderr
    expected = [change] if change else None
    assert _saved(logdir).get("tools") == expected
    assert _saved(logdir).get("implicit_watch", False) is False
    assert "profile_tool_spec" not in _saved(logdir)
    assert "## save" in _provider_context(tmp_path)
    assert "EXPLORER mode" not in _provider_context(tmp_path)

    resumed = _run_cli(tmp_path, "once more", tools=None, interactive=exit_interactive)
    assert resumed.returncode == 0, resumed.stderr
    assert _saved(logdir).get("tools") == expected
    assert "## save" in _provider_context(tmp_path)


@pytest.mark.slow
@pytest.mark.parametrize("repeat_profile", [False, True])
def test_cli_resume_clears_removed_embedded_profile_instructions(
    tmp_path: Path, repeat_profile: bool
) -> None:
    profiles = tmp_path / "config" / "gptme" / "profiles"
    profiles.mkdir(parents=True)
    profile = profiles / "custom.toml"
    definition = 'name = "custom"\ndescription = "CLI regression"\ntools = ["read"]\n'
    profile.write_text(definition + 'system_prompt = "OLD-INSTRUCTIONS"\n')
    first = _run_cli(
        tmp_path, "-m", "mock/echo", "--agent-profile", "custom", "hi", tools=None
    )
    assert first.returncode == 0, first.stderr
    assert "OLD-INSTRUCTIONS" in _provider_context(tmp_path)

    profile.write_text(definition)
    for args in (
        ["--agent-profile", "custom"] if repeat_profile else [],
        [],
    ):
        resumed = _run_cli(tmp_path, *args, "again", tools=None)
        assert resumed.returncode == 0, resumed.stderr
        assert "OLD-INSTRUCTIONS" not in _provider_context(tmp_path)
        assert _saved(tmp_path / "logs" / "resume-fmt")["tools"] == ["read"]


@pytest.mark.parametrize(
    ("change", "saved_in_profile", "present", "absent"),
    [
        ("+todo", ["chats", "read", "todo"], "## todo", None),
        ("-chats", ["read"], "## save", "## chats"),
    ],
)
def test_cli_resume_leaving_a_profile_applies_a_relative_change_to_the_defaults(
    tmp_path, change, saved_in_profile, present, absent
):
    """``--tools +x``/``-x`` changed the profile's list; outside it, the defaults."""
    explorer = ["--agent-profile", "explorer"]
    first = _run_cli(tmp_path, "-m", "mock/echo", *explorer, "hi", tools=change)
    assert first.returncode == 0, first.stderr
    logdir = tmp_path / "logs" / "resume-fmt"
    assert sorted(_saved(logdir)["tools"]) == saved_in_profile

    left = _run_cli(tmp_path, "--agent-profile", "default", "again", tools=None)
    assert left.returncode == 0, left.stderr
    assert _saved(logdir)["tools"] == [change]
    assert "profile_tool_spec" not in _saved(logdir)
    context = _provider_context(tmp_path)
    assert "EXPLORER mode" not in context
    assert "## save" in context
    assert present in context
    assert absent is None or absent not in context
    gens = _generations(_log_rows(tmp_path))

    # A plain resume keeps that selection and the prompt that describes it.
    same = _run_cli(tmp_path, "once more", tools=None)
    assert same.returncode == 0, same.stderr
    assert _saved(logdir)["tools"] == [change]
    assert _generations(_log_rows(tmp_path)) == gens


def test_failed_profile_change_keeps_a_newer_selection(tmp_path):
    """A failed start restores only what no other process has changed since."""
    from gptme.commands.resume_prompt import undo_unfinished_model_switch

    first = _run_cli(
        tmp_path, "-m", "mock/echo", "--agent-profile", "explorer", "hi", tools=None
    )
    assert first.returncode == 0, first.stderr
    logdir = tmp_path / "logs" / "resume-fmt"

    # This start leaves explorer (same model), then fails before the prompt...
    setup_config_from_cli(
        workspace=tmp_path / "ws", logdir=logdir, agent_profile="default"
    )
    assert _saved(logdir)["agent_profile"] == "default"
    # ...while another process finishes its own change with --tools read.
    newer = ChatConfig.from_logdir(logdir)
    newer.tools = ["read"]
    newer.save()

    undo_unfinished_model_switch()
    assert _saved(logdir)["agent_profile"] == "default"
    assert _saved(logdir)["tools"] == ["read"]


def test_failed_profile_change_alone_is_undone(tmp_path):
    """Control for the test above: without another process, the old profile returns."""
    from gptme.commands.resume_prompt import undo_unfinished_model_switch

    first = _run_cli(
        tmp_path, "-m", "mock/echo", "--agent-profile", "explorer", "hi", tools=None
    )
    assert first.returncode == 0, first.stderr
    logdir = tmp_path / "logs" / "resume-fmt"
    before = _saved(logdir)

    setup_config_from_cli(
        workspace=tmp_path / "ws", logdir=logdir, agent_profile="default"
    )
    assert _saved(logdir)["agent_profile"] == "default"
    undo_unfinished_model_switch()
    assert _saved(logdir) == before


@pytest.mark.parametrize("profile_tools", [["re*"], ["-save"], ["{dir}/mine.py"], []])
def test_cli_resume_leaving_a_profile_drops_its_tools_in_any_form(
    tmp_path, profile_tools
):
    """Patterns, relative lists and files are saved in another form than written."""
    (tmp_path / "mine.py").write_text(
        "from gptme.tools.base import ToolSpec\n"
        'tool = ToolSpec(name="mine", desc="My tool")\n'
    )
    profiles = tmp_path / "config" / "gptme" / "profiles"
    profiles.mkdir(parents=True)
    tools = [t.replace("{dir}", f"{tmp_path}/ws/..") for t in profile_tools]
    (profiles / "custom.toml").write_text(
        f'name = "custom"\ndescription = "test"\ntools = {json.dumps(tools)}\n'
    )
    first = _run_cli(
        tmp_path, "-m", "mock/echo", "--agent-profile", "custom", "hi", tools=None
    )
    assert first.returncode == 0, first.stderr
    assert "## save" not in _provider_context(tmp_path)

    left = _run_cli(tmp_path, "--agent-profile", "default", "again", tools=None)
    assert left.returncode == 0, left.stderr
    assert "## save" in _provider_context(tmp_path)


def test_cli_resume_entering_a_profile_with_tools_keeps_them_despite_env(tmp_path):
    """The env limits this run; the profile being entered keeps its own tools."""
    profiles = tmp_path / "config" / "gptme" / "profiles"
    profiles.mkdir(parents=True)
    (profiles / "custom.toml").write_text(
        'name = "custom"\ndescription = "Tools of its own"\ntools = ["read"]\n'
    )
    first = _run_cli(
        tmp_path, "-m", "mock/echo", "--agent-profile", "explorer", "hi", tools=None
    )
    assert first.returncode == 0, first.stderr
    logdir = tmp_path / "logs" / "resume-fmt"

    moved = _run_cli(
        tmp_path,
        "--agent-profile",
        "custom",
        "again",
        tools=None,
        extra_env={"GPTME_TOOL_ALLOWLIST": "none"},
    )
    assert moved.returncode == 0, moved.stderr
    assert _saved(logdir)["agent_profile"] == "custom"
    assert _saved(logdir)["tools"] == ["read"]

    resumed = _run_cli(tmp_path, "once more", tools=None)
    assert resumed.returncode == 0, resumed.stderr
    assert _saved(logdir)["tools"] == ["read"]
    context = _provider_context(tmp_path)
    assert "EXPLORER mode" not in context
    assert "## save" not in context


def test_failed_start_after_leaving_a_profile_restores_it(tmp_path):
    first = _run_cli(
        tmp_path, "-m", "mock/echo", "--agent-profile", "explorer", "hi", tools=None
    )
    assert first.returncode == 0, first.stderr
    logdir = tmp_path / "logs" / "resume-fmt"
    before = _saved(logdir)
    assert before["agent_profile"] == "explorer"

    failed = _run_cli(
        tmp_path,
        "--agent-profile",
        "default",
        "-m",
        "no-such-provider/x",
        "again",
        tools=None,
    )
    assert failed.returncode == 2, failed.stderr
    # The unfinished change is undone, not half-applied.
    assert _saved(logdir)["agent_profile"] == "explorer"
    assert _saved(logdir)["tools"] == before["tools"]

    # So the retry still sees a change, and replaces the prompt.
    retry = _run_cli(tmp_path, "--agent-profile", "default", "again", tools=None)
    assert retry.returncode == 0, retry.stderr
    assert "EXPLORER mode" not in _provider_context(tmp_path)
    assert _saved(logdir)["agent_profile"] == "default"


def test_profile_change_replacement_ignores_no_workspace_env(tmp_path):
    """GPTME_NO_WORKSPACE must not reshape a prompt replaced for another reason."""
    ws = tmp_path / "ws"
    ws.mkdir()
    (ws / "AGENTS.md").write_text("WORKSPACE-MARKER\n")
    first = _run_cli(
        tmp_path, "-m", "mock/echo", "--agent-profile", "explorer", "hi", tools=None
    )
    assert first.returncode == 0, first.stderr
    assert "WORKSPACE-MARKER" in _provider_context(tmp_path)

    moved = _run_cli(
        tmp_path,
        "--agent-profile",
        "default",
        "again",
        tools=None,
        extra_env={"GPTME_NO_WORKSPACE": "1"},
    )
    assert moved.returncode == 0, moved.stderr
    context = _provider_context(tmp_path)
    assert "EXPLORER mode" not in context
    assert "WORKSPACE-MARKER" in context


def test_cli_resume_entering_a_profile_with_unresolvable_tools_is_refused(tmp_path):
    """Under an env override the profile's tools must not be saved as None."""
    profiles = tmp_path / "config" / "gptme" / "profiles"
    profiles.mkdir(parents=True)
    (profiles / "custom.toml").write_text(
        'name = "custom"\ndescription = "Gone"\ntools = ["'
        + str(tmp_path / "mine.py")
        + '"]\n'
    )
    first = _run_cli(tmp_path, "-m", "mock/echo", "hi", tools=None)
    assert first.returncode == 0, first.stderr
    logdir = tmp_path / "logs" / "resume-fmt"
    before = _saved(logdir)

    moved = _run_cli(
        tmp_path,
        "--agent-profile",
        "custom",
        "again",
        tools=None,
        extra_env={"GPTME_TOOL_ALLOWLIST": "none"},
    )
    assert moved.returncode != 0
    assert _saved(logdir).get("tools") == before.get("tools")
    assert _saved(logdir).get("agent_profile") == before.get("agent_profile")


def test_cli_resume_entering_a_profile_with_tools_from_none_keeps_them(tmp_path):
    """Same, for a conversation that had no profile (and so no profile tools)."""
    profiles = tmp_path / "config" / "gptme" / "profiles"
    profiles.mkdir(parents=True)
    (profiles / "custom.toml").write_text(
        'name = "custom"\ndescription = "Tools of its own"\ntools = ["read"]\n'
    )
    first = _run_cli(tmp_path, "-m", "mock/echo", "hi", tools=None)
    assert first.returncode == 0, first.stderr
    logdir = tmp_path / "logs" / "resume-fmt"

    moved = _run_cli(
        tmp_path,
        "--agent-profile",
        "custom",
        "again",
        tools=None,
        extra_env={"GPTME_TOOL_ALLOWLIST": "none"},
    )
    assert moved.returncode == 0, moved.stderr
    assert _saved(logdir)["tools"] == ["read"]
    resumed = _run_cli(tmp_path, "once more", tools=None)
    assert resumed.returncode == 0, resumed.stderr
    assert _saved(logdir)["tools"] == ["read"]
    assert "## save" not in _provider_context(tmp_path)


def test_cli_env_profile_sets_aside_the_embedded_one_for_one_run(tmp_path):
    """GPTME_AGENT_PROFILE replaces a profile captured in the startup prompt, with
    or without instructions of its own, and only for that run."""
    from gptme.logmanager import Log, prepare_messages
    from gptme.message import RUN_SCOPE

    def sent_during_run() -> str:
        """What that run's process sent: its messages carry its own scope."""
        path = tmp_path / "logs" / "resume-fmt" / "conversation.jsonl"
        msgs = Log.read_jsonl(path).messages
        scope = (msgs[-1].metadata or {}).get("run_scope") or next(
            m.metadata["run_scope"]
            for m in reversed(msgs)
            if m.metadata and "run_scope" in m.metadata
        )
        own = [
            m.replace(metadata={**m.metadata, "run_scope": RUN_SCOPE})
            if m.metadata and m.metadata.get("run_scope") == scope
            else m
            for m in msgs
        ]
        return "\n".join(m.content for m in prepare_messages(own))

    first = _run_cli(
        tmp_path, "-m", "mock/echo", "--agent-profile", "explorer", "hi", tools=None
    )
    assert first.returncode == 0, first.stderr
    assert "EXPLORER mode" in _provider_context(tmp_path)

    profiles = tmp_path / "config" / "gptme" / "profiles"
    profiles.mkdir(parents=True)
    (profiles / "other.toml").write_text(
        'name = "other"\ndescription = "test"\nsystem_prompt = "OTHER-RULES"\n'
    )
    for name in ("default", "other"):
        run = _run_cli(
            tmp_path, name, extra_env={"GPTME_AGENT_PROFILE": name}, tools=None
        )
        assert run.returncode == 0, run.stderr
        sent = sent_during_run()
        assert "EXPLORER mode" not in sent
        assert f"# Agent Profile: {name}" in sent
        assert _generations(_log_rows(tmp_path)) == []
        # The conversation itself still has its own profile.
        assert "EXPLORER mode" in _provider_context(tmp_path)

    last = _run_cli(tmp_path, "plain", tools=None)
    assert last.returncode == 0, last.stderr
    assert _provider_context(tmp_path).count("EXPLORER mode") == 1


def test_cli_custom_system_that_looks_like_a_profile_is_kept(tmp_path):
    """A heading in the user's own --system is not taken for a profile section."""
    custom = "# Agent Profile: documentation\n\nCUSTOM-MARKER"
    default = ["--agent-profile", "default"]
    first = _run_cli(tmp_path, "-m", "mock/echo", *default, "--system", custom, "hi")
    assert first.returncode == 0, first.stderr
    for args in ([], [], default):
        again = _run_cli(tmp_path, *args, "again")
        assert again.returncode == 0, again.stderr
        assert _generations(_log_rows(tmp_path)) == []
        context = _provider_context(tmp_path)
        assert "CUSTOM-MARKER" in context
        assert "## save" in context


def test_failed_profile_change_ignores_a_save_right_after_its_own(
    tmp_path, monkeypatch
):
    """Another process saving just after this one is not mistaken for this one."""
    from gptme.commands.resume_prompt import undo_unfinished_model_switch

    first = _run_cli(
        tmp_path, "-m", "mock/echo", "--agent-profile", "explorer", "hi", tools=None
    )
    assert first.returncode == 0, first.stderr
    logdir = tmp_path / "logs" / "resume-fmt"
    save = ChatConfig.save

    def save_then_other_process(self):
        result = save(self)
        other = ChatConfig.from_logdir(logdir)
        other.agent_profile, other.tools = "isolated", ["read"]
        save(other)
        return result

    with monkeypatch.context() as patch:
        patch.setattr(ChatConfig, "save", save_then_other_process)
        setup_config_from_cli(
            workspace=tmp_path / "ws", logdir=logdir, agent_profile="default"
        )
    undo_unfinished_model_switch()
    assert _saved(logdir)["agent_profile"] == "isolated"
    assert _saved(logdir)["tools"] == ["read"]


def test_interrupted_profile_change_leaves_no_message_behind(tmp_path):
    """Ctrl-C while the new prompt is generated undoes the whole change."""
    first = _run_cli(tmp_path, "-m", "mock/echo", "hi", tools=None)
    assert first.returncode == 0, first.stderr
    patch = tmp_path / "patch"
    patch.mkdir()
    (patch / "sitecustomize.py").write_text(
        "import gptme.commands.llm as llm\n"
        "def interrupt(*args, **kwargs):\n"
        "    raise KeyboardInterrupt\n"
        "llm._replacement_prompt = interrupt\n"
    )
    explorer = ["--agent-profile", "explorer"]
    path = {"PYTHONPATH": str(patch)}
    stopped = _run_cli(tmp_path, *explorer, "two", extra_env=path, tools=None)
    assert stopped.returncode != 0
    assert "agent_profile" not in _saved(tmp_path / "logs" / "resume-fmt")

    plain = _run_cli(tmp_path, "three", tools=None)
    assert plain.returncode == 0, plain.stderr
    assert "EXPLORER mode" not in _provider_context(tmp_path)


def test_undoing_a_profile_change_holds_the_config_lock(tmp_path, monkeypatch):
    """Otherwise a save between its comparison and its write would be lost."""
    fcntl = pytest.importorskip("fcntl")

    from gptme.commands.resume_prompt import undo_unfinished_model_switch

    ws, logdir = _start(tmp_path, ANTHROPIC, agent_profile="explorer")
    (logdir / "conversation.jsonl").write_text("{}\n")
    setup_config_from_cli(workspace=ws, logdir=logdir, agent_profile="default")
    save, held = ChatConfig.save, []

    def checked_save(self):
        with (logdir / ".config.lock").open("a+b") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                held.append(False)
            except BlockingIOError:
                held.append(True)
        return save(self)

    monkeypatch.setattr(ChatConfig, "save", checked_save)
    undo_unfinished_model_switch()
    assert held == [True]
    assert _saved(logdir)["agent_profile"] == "explorer"


def test_interrupt_between_prompt_messages_keeps_config_and_prompt_together(tmp_path):
    """Once part of the new prompt is saved, the change of profile stays too."""
    explorer = ["--agent-profile", "explorer"]
    first = _run_cli(tmp_path, "-m", "mock/echo", *explorer, "hi", tools=None)
    assert first.returncode == 0, first.stderr
    patch = tmp_path / "patch"
    patch.mkdir()
    (patch / "sitecustomize.py").write_text(
        "from gptme.logmanager import LogManager\n"
        "append = LogManager.append\n"
        "def interrupt(self, msg, *args, **kwargs):\n"
        "    new = 'prompt_generation' in (msg.metadata or {})\n"
        "    if new and any('prompt_generation' in (m.metadata or {}) for m in self.log):\n"
        "        raise KeyboardInterrupt  # before the second message\n"
        "    append(self, msg, *args, **kwargs)\n"
        "LogManager.append = interrupt\n"
    )
    default = ["--agent-profile", "default"]
    path = {"PYTHONPATH": str(patch)}
    stopped = _run_cli(tmp_path, *default, "two", extra_env=path, tools=None)
    assert stopped.returncode != 0
    assert len(_generations(_log_rows(tmp_path))) == 1

    plain = _run_cli(tmp_path, "three", tools=None)
    assert plain.returncode == 0, plain.stderr
    saved = _saved(tmp_path / "logs" / "resume-fmt")
    assert (saved["agent_profile"], saved.get("tools")) == ("default", None)
    context = _provider_context(tmp_path)
    assert "EXPLORER mode" not in context
    assert "## save" in context


def test_repeating_profile_after_a_narrower_tool_list_updates_the_prompt(tmp_path):
    """Repeating the profile without ``--tools`` loads the profile's tools again.

    Start with ``--agent-profile explorer --tools read``. Resume with
    ``--agent-profile explorer`` and no ``--tools``. The profile's ``chats``
    tool is back in the saved list, so the prompt has to describe it too.
    """
    first = _run_cli(
        tmp_path,
        "-m",
        "mock/echo",
        "--agent-profile",
        "explorer",
        "hi",
        tools="read",
    )
    assert first.returncode == 0, first.stderr
    assert "chats" not in (_saved(tmp_path / "logs" / "resume-fmt").get("tools") or [])
    assert "## chats" not in _provider_context(tmp_path)

    again = _run_cli(tmp_path, "--agent-profile", "explorer", "again", tools=None)
    assert again.returncode == 0, again.stderr
    assert "chats" in (_saved(tmp_path / "logs" / "resume-fmt").get("tools") or [])
    assert "## chats" in _provider_context(tmp_path)


def _interrupt_before_second_prompt_message(tmp_path: Path) -> dict[str, str]:
    patch = tmp_path / "patch"
    patch.mkdir()
    (patch / "sitecustomize.py").write_text(
        "from gptme.logmanager import LogManager\n"
        "append = LogManager.append\n"
        "def interrupt(self, msg, *args, **kwargs):\n"
        "    new = 'prompt_generation' in (msg.metadata or {})\n"
        "    if new and any('prompt_generation' in (m.metadata or {}) for m in self.log):\n"
        "        raise KeyboardInterrupt\n"
        "    append(self, msg, *args, **kwargs)\n"
        "LogManager.append = interrupt\n"
    )
    return {"PYTHONPATH": str(patch)}


def test_interrupted_replacement_is_finished_on_the_next_resume(tmp_path):
    """A prompt cut off after its first message is not treated as complete.

    The first message already carries the new profile, tools and workspace.
    The workspace file is a later message. Stopping there used to leave the
    model without that file, because the next plain resume saw matching stamps.
    """
    ws = tmp_path / "ws"
    ws.mkdir()
    (ws / "AGENTS.md").write_text("WORKSPACE-MARKER\n")
    first = _run_cli(
        tmp_path, "-m", "mock/echo", "--agent-profile", "explorer", "hi", tools=None
    )
    assert first.returncode == 0, first.stderr
    assert "WORKSPACE-MARKER" in _provider_context(tmp_path)

    stopped = _run_cli(
        tmp_path,
        "--agent-profile",
        "default",
        "two",
        extra_env=_interrupt_before_second_prompt_message(tmp_path),
        tools=None,
    )
    assert stopped.returncode != 0
    assert "WORKSPACE-MARKER" not in _provider_context(tmp_path)

    plain = _run_cli(tmp_path, "three", tools=None)
    assert plain.returncode == 0, plain.stderr
    context = _provider_context(tmp_path)
    assert "WORKSPACE-MARKER" in context
    assert "EXPLORER mode" not in context


def test_profile_edited_before_a_model_switch_is_sent_once(tmp_path):
    """The new prompt has the edited section, so no message replaces the old one."""
    profiles = tmp_path / "config" / "gptme" / "profiles"
    profiles.mkdir(parents=True)
    profile = profiles / "custom.toml"
    definition = 'name = "custom"\ndescription = "test"\nsystem_prompt = '
    profile.write_text(definition + '"RULE"\n')
    custom = ["--agent-profile", "custom"]
    first = _run_cli(tmp_path, "-m", "mock/echo", *custom, "hi")
    assert first.returncode == 0, first.stderr

    profile.write_text(definition + '"RULE PLUS"\n')
    for args in ([], ["-m", "mock/static"], []):
        run = _run_cli(tmp_path, *args, "again")
        assert run.returncode == 0, run.stderr
        context = _provider_context(tmp_path)
        assert context.count("PLUS") == 1
        assert context.count("# Agent Profile: custom") == 1


def _drop_profile_record(tmp_path: Path, *, everything: bool) -> None:
    """A conversation saved before prompts recorded which profile made them."""
    path = tmp_path / "logs" / "resume-fmt" / "conversation.jsonl"
    rows = _log_rows(tmp_path)
    for row in rows:
        if everything:
            row["metadata"] = None
            continue
        meta = dict(row.get("metadata") or {})
        meta.pop("prompt_profile", None)
        meta.pop("prompt_profile_text", None)
        row["metadata"] = meta or None
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))


@pytest.mark.parametrize("record", ["profile key missing", "no metadata"])
def test_repeating_saved_profile_keeps_unstamped_custom_system(tmp_path, record):
    """The profile already saved with the conversation is not a new one.

    A prompt from before ``prompt_profile`` has no stamp. Resuming with that
    same ``--agent-profile`` used to rebuild the prompt anyway. Nothing
    recorded the custom ``--system``, so the rebuild dropped it and ran
    ``context_cmd`` again. A new prompt generation is that rebuild.
    """
    custom = "MY RULES stay"
    first = _run_cli(
        tmp_path,
        "-m",
        "mock/echo",
        "--system",
        custom,
        "--agent-profile",
        "explorer",
        "hi",
        tools=None,
    )
    assert first.returncode == 0, first.stderr
    assert custom in _provider_context(tmp_path)
    assert "EXPLORER mode" in _provider_context(tmp_path)
    _drop_profile_record(tmp_path, everything=record == "no metadata")
    generations = _generations(_log_rows(tmp_path))

    again = _run_cli(tmp_path, "--agent-profile", "explorer", "again", tools=None)
    assert again.returncode == 0, again.stderr
    assert _generations(_log_rows(tmp_path)) == generations
    context = _provider_context(tmp_path)
    assert custom in context
    assert "EXPLORER mode" in context


@pytest.mark.parametrize(
    ("before", "after"), [("", ""), ("", "NEW-BODY"), ("OLD-BODY", "NEW-BODY")]
)
def test_unstamped_custom_system_with_a_profile_heading_is_kept(
    tmp_path, before, after
):
    """``--system`` text that starts like a profile section still reaches the model."""
    profiles = tmp_path / "config" / "gptme" / "profiles"
    profiles.mkdir(parents=True)

    def write_profile(body: str) -> None:
        (profiles / "custom.toml").write_text(
            'name = "custom"\ndescription = "CLI regression"\n'
            + (f'system_prompt = "{body}"\n' if body else "")
        )

    write_profile(before)
    profile = ["--agent-profile", "custom"]
    custom = "# Agent Profile: custom\n\nMY RULES"
    start = ["-m", "mock/echo", *profile, "--system", custom]
    first = _run_cli(tmp_path, *start, "hi", tools=None)
    assert first.returncode == 0, first.stderr
    _drop_profile_record(tmp_path, everything=True)

    write_profile(after)
    for args in ([], profile, []):
        again = _run_cli(tmp_path, *args, "again", tools=None)
        assert again.returncode == 0, again.stderr
        context = _provider_context(tmp_path)
        assert "MY RULES" in context
        assert after in context


def test_switching_profile_on_an_unstamped_log_still_replaces_it(tmp_path):
    """A different ``--agent-profile`` still replaces a prompt without the stamp."""
    custom = "MY RULES stay"
    first = _run_cli(
        tmp_path,
        "-m",
        "mock/echo",
        "--system",
        custom,
        "--agent-profile",
        "explorer",
        "hi",
        tools=None,
    )
    assert first.returncode == 0, first.stderr
    _drop_profile_record(tmp_path, everything=True)

    switched = _run_cli(tmp_path, "--agent-profile", "default", "again", tools=None)
    assert switched.returncode == 0, switched.stderr
    assert len(_generations(_log_rows(tmp_path))) == 1
    assert "EXPLORER mode" not in _provider_context(tmp_path)


def test_explicit_tools_still_replace_an_unstamped_prompt(tmp_path):
    """``--tools`` is its own choice, even when the saved profile is repeated."""
    first = _run_cli(
        tmp_path,
        "-m",
        "mock/echo",
        "--system",
        "MY RULES stay",
        "--agent-profile",
        "explorer",
        "hi",
        tools=None,
    )
    assert first.returncode == 0, first.stderr
    _drop_profile_record(tmp_path, everything=True)

    chosen = _run_cli(tmp_path, "--agent-profile", "explorer", "again", tools="read")
    assert chosen.returncode == 0, chosen.stderr
    assert len(_generations(_log_rows(tmp_path))) == 1
    assert "MY RULES stay" not in _provider_context(tmp_path)


@pytest.mark.slow
@pytest.mark.parametrize("owned_spec", [None, ""])
def test_library_tool_override_replaces_profile_provenance(tmp_path, owned_spec):
    """The library's explicit list is a boundary even when equal to explorer's."""
    first = _run_cli(
        tmp_path, "-m", "mock/echo", "--agent-profile", "explorer", "hi", tools=None
    )
    assert first.returncode == 0, first.stderr
    logdir = tmp_path / "logs" / "resume-fmt"
    assert _saved(logdir)["profile_tool_spec"] == ""

    ChatConfig.load_or_create(
        logdir,
        cli_config=ChatConfig(tools=["read", "chats"], profile_tool_spec=owned_spec),
    ).save()
    for args in (["--agent-profile", "default"], []):
        run = _run_cli(tmp_path, *args, "again", tools=None)
        assert run.returncode == 0, run.stderr
        saved = _saved(logdir)
        assert saved.get("tools") == (None if owned_spec == "" else ["read", "chats"])
        assert ("## save" in _provider_context(tmp_path)) == (owned_spec == "")
        assert "EXPLORER mode" not in _provider_context(tmp_path)


@pytest.mark.slow
@pytest.mark.parametrize(
    ("old", "new"), [("explorer", "default"), ("default", "explorer")]
)
def test_profile_saved_before_first_prompt_message_recovers_on_plain_resume(
    tmp_path, old, new
):
    """A hard exit skips cleanup after config save but before prompt publication."""
    first = _run_cli(
        tmp_path, "-m", "mock/echo", "--agent-profile", old, "hi", tools=None
    )
    assert first.returncode == 0, first.stderr
    patch = tmp_path / "patch"
    patch.mkdir()
    (patch / "sitecustomize.py").write_text(
        "import os\n"
        "from gptme.logmanager import LogManager\n"
        "append = LogManager.append\n"
        "def stop(self, msg, *args, **kwargs):\n"
        "    if 'prompt_generation' in (msg.metadata or {}):\n"
        "        os._exit(73)\n"
        "    return append(self, msg, *args, **kwargs)\n"
        "LogManager.append = stop\n"
    )
    stopped = _run_cli(
        tmp_path,
        "--agent-profile",
        new,
        "two",
        tools=None,
        extra_env={"PYTHONPATH": str(patch)},
    )
    assert stopped.returncode == 73, stopped.stderr
    assert _saved(tmp_path / "logs" / "resume-fmt")["agent_profile"] == new
    assert _generations(_log_rows(tmp_path)) == []

    for _ in range(2):
        plain = _run_cli(tmp_path, "again", tools=None)
        assert plain.returncode == 0, plain.stderr
        context = _provider_context(tmp_path)
        assert ("EXPLORER mode" in context) == (new == "explorer")
        assert ("## save" in context) == (new == "default")
    assert len(_generations(_log_rows(tmp_path))) == 1


@pytest.mark.slow
def test_removing_edited_profile_after_model_switch_leaves_no_suffix(tmp_path):
    """Historical shorter instructions must not preempt the recorded replacement."""
    profiles = tmp_path / "config" / "gptme" / "profiles"
    profiles.mkdir(parents=True)
    profile = profiles / "custom.toml"
    definition = 'name = "custom"\ndescription = "test"\n'
    profile.write_text(definition + 'system_prompt = "RULE"\n')
    first = _run_cli(tmp_path, "-m", "mock/echo", "--agent-profile", "custom", "hi")
    assert first.returncode == 0, first.stderr
    again = _run_cli(tmp_path, "again")
    assert again.returncode == 0, again.stderr
    profile.write_text(definition + 'system_prompt = "RULE PLUS"\n')
    for args in ([], ["-m", "mock/static"]):
        run = _run_cli(tmp_path, *args, "again")
        assert run.returncode == 0, run.stderr
        assert _provider_context(tmp_path).count("RULE PLUS") == 1

    profile.write_text(definition)
    for _ in range(2):
        run = _run_cli(tmp_path, "again")
        assert run.returncode == 0, run.stderr
        context = _provider_context(tmp_path)
        assert "RULE" not in context
        assert "PLUS" not in context


def _profile_tools(name: str) -> list[str]:
    profile = get_profile(name)
    assert profile and profile.tools
    return profile.tools


@pytest.mark.parametrize("via", ["default", "two profiles", "a repeat"])
@pytest.mark.parametrize("chosen", ["-shell", "read,save", "none"])
def test_leaving_a_profile_brings_back_the_tools_chosen_before_it(
    tmp_path, via, chosen
):
    """The profile replaces the typed list only while it applies."""
    from gptme.tools._allowlist import parse_tool_specs

    ws, logdir = _start(tmp_path, ANTHROPIC, tool_allowlist=parse_tool_specs([chosen]))
    before = _saved(logdir)["tools"]
    profiles = {"default": ["explorer"], "two profiles": ["explorer", "isolated"]}
    for name in profiles.get(via, ["explorer", "explorer"]):
        setup_config_from_cli(
            workspace=ws,
            logdir=logdir,
            agent_profile=name,
            # As the CLI passes a profile's tools.
            tool_allowlist=",".join(_profile_tools(name)),
            profile_tool_spec="",
        )
        assert _saved(logdir)["tools"] != before
        assert _saved(logdir)["tools_before_profile"] == before
        setup_config_from_cli(workspace=ws, logdir=logdir)  # a plain resume
        assert _saved(logdir)["tools_before_profile"] == before

    setup_config_from_cli(workspace=ws, logdir=logdir, agent_profile="default")
    assert _saved(logdir)["tools"] == before
    assert "tools_before_profile" not in _saved(logdir)


def test_cli_excluded_tool_stays_out_after_a_profile(tmp_path):
    first = _run_cli(tmp_path, "-m", "mock/echo", "--tools=-shell", "hi", tools=None)
    assert first.returncode == 0, first.stderr
    for name in ("explorer", "default"):
        run = _run_cli(tmp_path, "--agent-profile", name, "again", tools=None)
        assert run.returncode == 0, run.stderr
    assert _saved(tmp_path / "logs" / "resume-fmt")["tools"] == ["-shell"]
    context = _provider_context(tmp_path)
    assert "## save" in context
    assert "## shell" not in context


@pytest.mark.slow
@pytest.mark.parametrize(
    ("chosen", "change", "restored"),
    [
        (["-chats,-save"], "+shell", ["-chats,save,+shell"]),
        (["-chats,-save"], "+save", ["-chats,+save"]),
        (["-chats", "+todo"], "-read", ["-chats,read,+todo"]),
    ],
)
def test_cli_several_exclusions_survive_a_changed_profile(
    tmp_path: Path, chosen: list[str], change: str, restored: list[str]
) -> None:
    """A saved ``-chats,save`` excludes both; it is not what a user may type."""
    for i, tools in enumerate(chosen):
        model = [] if i else ["-m", "mock/echo"]
        run = _run_cli(tmp_path, *model, "hi", tools=tools)
        assert run.returncode == 0, run.stderr
    logdir = tmp_path / "logs" / "resume-fmt"
    entered = _run_cli(tmp_path, "--agent-profile", "explorer", "again", tools=change)
    assert entered.returncode == 0, entered.stderr

    left = _run_cli(tmp_path, "--agent-profile", "default", "again", tools=None)
    assert left.returncode == 0, left.stderr
    assert "Keeping this conversation's tools" not in left.stderr
    assert _saved(logdir)["tools"] == restored
    assert "## chats" not in _provider_context(tmp_path)


@pytest.mark.slow
def test_cli_change_to_a_profile_with_several_exclusions(tmp_path: Path) -> None:
    profiles = tmp_path / "config" / "gptme" / "profiles"
    profiles.mkdir(parents=True)
    (profiles / "custom.toml").write_text(
        'name = "custom"\ndescription = "test"\ntools = ["-chats", "-save"]\n'
    )
    first = _run_cli(tmp_path, "-m", "mock/echo", "hi", tools="read")
    assert first.returncode == 0, first.stderr
    logdir = tmp_path / "logs" / "resume-fmt"
    entered = _run_cli(tmp_path, "--agent-profile", "custom", "again", tools=None)
    assert entered.returncode == 0, entered.stderr
    assert _saved(logdir)["tools"] == ["-chats,save"]

    for change, tools in (("+todo", "-chats,save,+todo"), ("-read", None)):
        run = _run_cli(tmp_path, "again", tools=change)
        assert run.returncode == 0, run.stderr
        assert _saved(logdir)["tools"] == [tools or "-chats,save,read,+todo"]

    left = _run_cli(tmp_path, "--agent-profile", "default", "again", tools=None)
    assert left.returncode == 0, left.stderr
    assert "Keeping this conversation's tools" not in left.stderr
    assert _saved(logdir)["tools"] == ["todo"]


@pytest.mark.slow
@pytest.mark.parametrize("change", ["+todo", "-chats", "+"])
def test_cli_change_to_a_profile_of_the_defaults_keeps_them(
    tmp_path: Path, change: str
) -> None:
    profiles = tmp_path / "config" / "gptme" / "profiles"
    profiles.mkdir(parents=True)
    (profiles / "custom.toml").write_text(
        'name = "custom"\ndescription = "test"\ntools = ["+"]\n'
    )
    first = _run_cli(tmp_path, "-m", "mock/echo", "hi", tools="read")
    assert first.returncode == 0, first.stderr
    for profile in (["--agent-profile", "custom"], []):
        run = _run_cli(tmp_path, *profile, "again", tools=change)
        assert run.returncode == 0, run.stderr
        assert "## save" in _provider_context(tmp_path)

    left = _run_cli(tmp_path, "--agent-profile", "default", "again", tools=None)
    assert left.returncode == 0, left.stderr
    kept = ["read", "todo"] if change == "+todo" else ["read"]
    assert _saved(tmp_path / "logs" / "resume-fmt")["tools"] == kept


def test_cli_switch_between_two_profiles_that_name_tools(tmp_path):
    logdir = tmp_path / "logs" / "resume-fmt"
    for name in ("explorer", "isolated"):
        run = _run_cli(
            tmp_path, "-m", "mock/echo", "--agent-profile", name, "hi", tools=None
        )
        assert run.returncode == 0, run.stderr
        assert sorted(_saved(logdir)["tools"]) == sorted(_profile_tools(name))
    left = _run_cli(tmp_path, "--agent-profile", "default", "again", tools=None)
    assert left.returncode == 0, left.stderr
    assert "tools" not in _saved(logdir)
    assert "## save" in _provider_context(tmp_path)


@pytest.mark.parametrize("where", ["TOOL_ALLOWLIST", "[env]"])
def test_leaving_a_profile_falls_back_to_the_configured_tools(tmp_path, where):
    """Without tools of its own, a conversation uses the setting, not the defaults."""
    first = _run_cli(
        tmp_path, "-m", "mock/echo", "--agent-profile", "explorer", "hi", tools=None
    )
    assert first.returncode == 0, first.stderr
    extra_env = {}
    if where == "[env]":
        config = tmp_path / "config" / "gptme" / "config.toml"
        config.parent.mkdir(parents=True, exist_ok=True)
        config.write_text('[env]\nTOOL_ALLOWLIST = "read,save"\n')
    else:
        extra_env = {"TOOL_ALLOWLIST": "read,save"}
    left = _run_cli(
        tmp_path,
        "--agent-profile",
        "default",
        "again",
        tools=None,
        extra_env=extra_env,
    )
    assert left.returncode == 0, left.stderr
    assert _saved(tmp_path / "logs" / "resume-fmt")["tools"] == ["read", "save"]
    context = _provider_context(tmp_path)
    assert "## save" in context
    assert "## shell" not in context


def test_env_profile_leaves_the_saved_profile_and_tools_alone(tmp_path):
    first = _run_cli(
        tmp_path, "-m", "mock/echo", "--agent-profile", "explorer", "hi", tools=None
    )
    assert first.returncode == 0, first.stderr
    logdir = tmp_path / "logs" / "resume-fmt"
    before = _saved(logdir)
    for name in ("default", "isolated"):
        run = _run_cli(
            tmp_path, "again", tools=None, extra_env={"GPTME_AGENT_PROFILE": name}
        )
        assert run.returncode == 0, run.stderr
        assert _saved(logdir) == before


def test_env_profile_keeps_the_saved_profiles_behavior(tmp_path):
    profiles = tmp_path / "config" / "gptme" / "profiles"
    profiles.mkdir(parents=True)
    (profiles / "custom.toml").write_text(
        'name = "custom"\ndescription = "test"\n[behavior]\nread_only = true\n'
    )
    first = _run_cli(
        tmp_path, "-m", "mock/echo", "--agent-profile", "custom", "hi", tools=None
    )
    assert first.returncode == 0, first.stderr
    assert "## shell" not in _provider_context(tmp_path)

    # --tools makes this run describe its tools to the model again.
    run = _run_cli(
        tmp_path,
        "again",
        tools="read,shell",
        extra_env={"GPTME_AGENT_PROFILE": "default"},
    )
    assert run.returncode == 0, run.stderr
    context = _provider_context(tmp_path)
    assert "## read" in context
    assert "## shell" not in context

    # Leaving the profile for good does lift it.
    left = _run_cli(tmp_path, "--agent-profile", "default", "again", tools="read,shell")
    assert left.returncode == 0, left.stderr
    assert "## shell" in _provider_context(tmp_path)


@pytest.mark.parametrize("env_profile", [None, "default"])
def test_relative_tools_on_resume_change_the_saved_profiles_list(tmp_path, env_profile):
    first = _run_cli(
        tmp_path, "-m", "mock/echo", "--agent-profile", "explorer", "hi", tools=None
    )
    assert first.returncode == 0, first.stderr
    logdir = tmp_path / "logs" / "resume-fmt"
    extra_env = {"GPTME_AGENT_PROFILE": env_profile} if env_profile else {}
    run = _run_cli(tmp_path, "--tools=-chats", "again", tools=None, extra_env=extra_env)
    assert run.returncode == 0, run.stderr
    assert _saved(logdir)["tools"] == ["read"]
    assert _saved(logdir)["profile_tool_spec"] == "-chats"
    assert "## save" not in _provider_context(tmp_path)

    absent = _run_cli(tmp_path, "--tools=-shell", "again", tools=None)
    assert absent.returncode == 2
    assert "'explorer': Cannot exclude shell" in absent.stderr
    assert _saved(logdir)["tools"] == ["read"]


def test_configured_tools_keep_an_unstamped_custom_system(tmp_path):
    """Nobody asked for another prompt, and the custom text was never recorded."""
    first = _run_cli(
        tmp_path, "-m", "mock/echo", "--system", "MY RULES stay", "hi", tools=None
    )
    assert first.returncode == 0, first.stderr
    _drop_profile_record(tmp_path, everything=True)
    setting = {"TOOL_ALLOWLIST": "read"}
    for warns in (True, False):
        run = _run_cli(tmp_path, "again", tools=None, extra_env=setting)
        assert run.returncode == 0, run.stderr
        assert _generations(_log_rows(tmp_path)) == []
        assert "MY RULES stay" in _provider_context(tmp_path)
        assert ("TOOL_ALLOWLIST" in run.stderr) == warns


def test_configured_tools_still_update_a_recorded_prompt(tmp_path):
    first = _run_cli(
        tmp_path, "-m", "mock/echo", "--system", "MY RULES stay", "hi", tools=None
    )
    assert first.returncode == 0, first.stderr
    run = _run_cli(tmp_path, "again", tools=None, extra_env={"TOOL_ALLOWLIST": "read"})
    assert run.returncode == 0, run.stderr
    assert len(_generations(_log_rows(tmp_path))) == 1
    assert "MY RULES stay" in _provider_context(tmp_path)


def test_a_held_config_lock_ends_the_start_with_a_message(tmp_path, monkeypatch):
    pytest.importorskip("fcntl")
    from gptme.commands.resume_prompt import undo_unfinished_model_switch
    from gptme.config import cli_setup
    from gptme.config.chat import chat_config_lock

    ws, logdir = _start(tmp_path, ANTHROPIC, agent_profile="explorer")
    (logdir / "conversation.jsonl").write_text("{}\n")
    monkeypatch.setattr(cli_setup, "CONFIG_LOCK_TIMEOUT", 0.1)
    with chat_config_lock(logdir), pytest.raises(click.ClickException) as error:
        setup_config_from_cli(workspace=ws, logdir=logdir, agent_profile="default")
    assert "Another gptme process" in str(error.value)
    assert _saved(logdir)["agent_profile"] == "explorer"

    # Free again, it works; then the undo gives up on a held one, too.
    setup_config_from_cli(workspace=ws, logdir=logdir, agent_profile="default")
    with chat_config_lock(logdir):
        undo_unfinished_model_switch()
    assert _saved(logdir)["agent_profile"] == "default"


def test_config_lock_without_fcntl_waits_and_times_out(tmp_path, monkeypatch):
    """On Windows a busy lock is an OSError, which must not end a plain wait."""
    from gptme.config import chat

    class Msvcrt:
        LK_NBLCK, LK_UNLCK = 1, 2
        busy = 3

        def locking(self, fd, mode, size):
            if mode == self.LK_NBLCK and self.busy:
                self.busy -= 1
                raise PermissionError(errno.EACCES, "Permission denied")

    fake = Msvcrt()
    monkeypatch.setattr(chat, "fcntl", None)
    monkeypatch.setattr(chat, "msvcrt", fake)
    with chat.chat_config_lock(tmp_path):
        assert fake.busy == 0
    fake.busy = 10**6
    with pytest.raises(TimeoutError), chat.chat_config_lock(tmp_path, timeout=0.1):
        pass


def test_excluding_complete_from_the_saved_profiles_list_lasts(tmp_path):
    # As the CLI starts it: the profile's list saved, marked as the profile's.
    ws, logdir = _start(
        tmp_path,
        ANTHROPIC,
        agent_profile="explorer",
        tool_allowlist="read,chats",
        profile_tool_spec="",
    )
    for tools in ("-complete", None):
        cfg = setup_config_from_cli(
            workspace=ws, logdir=logdir, tool_allowlist=tools, interactive=False
        )
        assert cfg.chat is not None
        assert cfg.chat.tools == ["read", "chats"]


@pytest.mark.parametrize("owned_spec", ["", None])
def test_library_tool_override_of_a_profiles_list_keeps_the_tools_before_it(
    tmp_path, owned_spec
):
    ws, logdir = _start(tmp_path, ANTHROPIC, tool_allowlist="-shell")
    setup_config_from_cli(workspace=ws, logdir=logdir, agent_profile="explorer")
    assert _saved(logdir)["tools_before_profile"] == ["-shell"]
    ChatConfig.load_or_create(
        logdir,
        cli_config=ChatConfig(tools=["read", "chats"], profile_tool_spec=owned_spec),
    ).save()
    expected = ["-shell"] if owned_spec == "" else None
    assert _saved(logdir).get("tools_before_profile") == expected


def test_leaving_a_deleted_profile_never_widens_the_tools(tmp_path):
    """What it brought can't be checked any more, so its tools stay."""
    profiles = tmp_path / "config" / "gptme" / "profiles"
    profiles.mkdir(parents=True)
    profile = profiles / "custom.toml"
    profile.write_text('name = "custom"\ndescription = "test"\ntools = ["read"]\n')
    for args in (["--tools=-chats"], ["--agent-profile", "custom"]):
        run = _run_cli(tmp_path, "-m", "mock/echo", *args, "hi", tools=None)
        assert run.returncode == 0, run.stderr
    profile.unlink()
    left = _run_cli(tmp_path, "--agent-profile", "default", "again", tools=None)
    assert left.returncode == 0, left.stderr
    assert _saved(tmp_path / "logs" / "resume-fmt")["tools"] == ["read"]


@pytest.mark.parametrize(
    ("chosen", "change", "expected"),
    [
        ("-shell", "+todo", ["-shell,+todo"]),
        ("-shell", "-chats", ["-shell,chats"]),
        ("-shell", "+shell", ["+shell"]),
        ("read,save", "+todo", ["read", "save", "todo"]),
        ("read,save", "-chats", ["read", "save"]),
        ("read,save", "-read", ["save"]),
        ("", "+todo", ["todo"]),
        ("", "-chats", []),
        ("read-only", "-chats,+todo", None),
    ],
)
@pytest.mark.parametrize("together", [True, False])
def test_a_change_to_the_profiles_list_applies_to_the_tools_before_it(
    tmp_path, chosen, change, expected, together
):
    """An excluded tool must not come back because another one was added."""
    ws, logdir = _start(tmp_path, ANTHROPIC, tool_allowlist=chosen)
    if expected is None:  # a preset, applied as its own names
        preset = expand_tool_allowlist_presets([chosen]) or []
        expected = [t for t in preset if t != "chats"] + ["todo"]
    if together:
        setup_config_from_cli(
            workspace=ws,
            logdir=logdir,
            agent_profile="explorer",
            tool_allowlist=apply_spec_to_profile_tools(
                change, _profile_tools("explorer")
            ),
            profile_tool_spec=change,
        )
    else:
        setup_config_from_cli(workspace=ws, logdir=logdir, agent_profile="explorer")
        setup_config_from_cli(workspace=ws, logdir=logdir, tool_allowlist=change)
    setup_config_from_cli(workspace=ws, logdir=logdir, agent_profile="default")
    assert _saved(logdir)["tools"] == expected


@pytest.mark.parametrize(
    ("typed", "change", "expected"),
    [
        ("read", "+todo", ["read", "todo"]),
        ("read,save,shell", "-shell", ["read", "save"]),
    ],
)
def test_cli_resume_relative_change_is_applied_to_a_typed_list_not_to_the_profile(
    tmp_path, typed, change, expected
):
    """A list typed with the profile is the user's, not the profile's own.

    ``+todo`` must not bring back the profile's ``chats``, and ``-shell`` must not
    be refused because the profile's list has no ``shell``.
    """
    first = _run_cli(
        tmp_path, "-m", "mock/echo", "--agent-profile", "explorer", "hi", tools=typed
    )
    assert first.returncode == 0, first.stderr
    logdir = tmp_path / "logs" / "resume-fmt"
    assert "profile_tool_spec" not in _saved(logdir)

    resumed = _run_cli(tmp_path, "again", tools=change)
    assert resumed.returncode == 0, resumed.stderr
    assert _saved(logdir)["tools"] == expected
    assert "profile_tool_spec" not in _saved(logdir)


@pytest.mark.slow
@pytest.mark.parametrize("typed", ["read,chats", "chats,read", "read"])
@pytest.mark.parametrize("via", ["repeat", "another profile"])
def test_cli_repeating_profile_remembers_an_explicit_list(
    tmp_path: Path, typed: str, via: str
) -> None:
    """Reapplying a profile temporarily replaces even an equal explicit list."""
    first = _run_cli(
        tmp_path, "-m", "mock/echo", "--agent-profile", "explorer", "hi", tools=typed
    )
    assert first.returncode == 0, first.stderr
    logdir = tmp_path / "logs" / "resume-fmt"
    before = _saved(logdir)["tools"]
    assert "profile_tool_spec" not in _saved(logdir)

    profiles = ["explorer"] if via == "repeat" else ["isolated", "explorer"]
    for name in profiles:
        run = _run_cli(tmp_path, "--agent-profile", name, "again", tools=None)
        assert run.returncode == 0, run.stderr
        assert _saved(logdir)["tools_before_profile"] == before

    for args in (["--agent-profile", "default"], []):
        run = _run_cli(tmp_path, *args, "again", tools=None)
        assert run.returncode == 0, run.stderr
        assert _saved(logdir)["tools"] == before
        assert "## save" not in _provider_context(tmp_path)
        assert "EXPLORER mode" not in _provider_context(tmp_path)


@pytest.mark.slow
@pytest.mark.parametrize("via_profile", [True, False])
@pytest.mark.parametrize("env_tools", [None, "read"])
def test_cli_saved_missing_tool_survives_profile_exit(
    tmp_path: Path, via_profile: bool, env_tools: str | None
) -> None:
    """Restoring a saved file selection behaves like a plain resume of it."""
    tool = tmp_path / "mine.py"
    tool.write_text(
        "from gptme.tools.base import ToolSpec\n"
        'tool = ToolSpec(name="mine", desc="My tool")\n'
    )
    first = _run_cli(tmp_path, "-m", "mock/echo", "hi", tools=f"read,{tool}")
    assert first.returncode == 0, first.stderr
    logdir = tmp_path / "logs" / "resume-fmt"
    before = _saved(logdir)["tools"]
    if via_profile:
        entered = _run_cli(tmp_path, "--agent-profile", "explorer", "again", tools=None)
        assert entered.returncode == 0, entered.stderr
    tool.unlink()

    extra_env = {"GPTME_TOOL_ALLOWLIST": env_tools} if env_tools else {}
    for args in (["--agent-profile", "default"] if via_profile else [], []):
        run = _run_cli(tmp_path, *args, "again", tools=None, extra_env=extra_env)
        assert run.returncode == 0, run.stderr
        assert _saved(logdir)["tools"] == before
        assert "## read" in _provider_context(tmp_path)
        assert "## shell" not in _provider_context(tmp_path)
        assert "EXPLORER mode" not in _provider_context(tmp_path)


@pytest.mark.slow
@pytest.mark.parametrize(
    "change",
    ["edited", "tool file removed", "tools setting removed", "profile removed"],
)
def test_leaving_a_changed_profile_keeps_its_tools_and_says_how_to_choose(
    tmp_path, change
):
    """gptme#8269: tools that no longer match the profile are kept, never widened."""
    tool_file = tmp_path / "mine.py"
    tool_file.write_text(
        "from gptme.tools.base import ToolSpec\n"
        'tool = ToolSpec(name="mine", desc="My tool")\n'
    )
    profiles = tmp_path / "config" / "gptme" / "profiles"
    profiles.mkdir(parents=True)
    profile = profiles / "custom.toml"
    definition = 'name = "custom"\ndescription = "test"\n'
    profile.write_text(definition + f'tools = ["read", "{tool_file}"]\n')
    first = _run_cli(
        tmp_path, "-m", "mock/echo", "--agent-profile", "custom", "hi", tools=None
    )
    assert first.returncode == 0, first.stderr
    logdir = tmp_path / "logs" / "resume-fmt"
    kept = _saved(logdir)["tools"]
    assert "## save" not in _provider_context(tmp_path)
    if change == "edited":
        profile.write_text(definition + 'tools = ["read", "chats"]\n')
    elif change == "tools setting removed":
        profile.write_text(definition)
    elif change == "profile removed":
        profile.unlink()
    else:
        tool_file.unlink()

    left = _run_cli(tmp_path, "--agent-profile", "default", "again", tools=None)
    assert left.returncode == 0, left.stderr
    assert "profile 'custom'" in left.stderr
    assert "--tools" in left.stderr
    assert _saved(logdir)["agent_profile"] == "default"
    # Ownership is unresolved: the restriction stays, on this run and the next.
    assert _saved(logdir)["tools"] == kept
    assert "## save" not in _provider_context(tmp_path)
    plain = _run_cli(tmp_path, "once more", tools=None)
    assert plain.returncode == 0, plain.stderr
    assert "profile 'custom'" not in plain.stderr
    assert _saved(logdir)["tools"] == kept
    assert "## save" not in _provider_context(tmp_path)

    # Further changes between profiles without tools must not attribute the
    # retained list to those profiles or repeat the warning.
    (profiles / "observer.toml").write_text('name = "observer"\ndescription = "test"\n')
    for next_profile in ("observer", "default"):
        changed = _run_cli(
            tmp_path, "--agent-profile", next_profile, "again", tools=None
        )
        assert changed.returncode == 0, changed.stderr
        assert "Keeping this conversation's tools" not in changed.stderr
        assert _saved(logdir)["agent_profile"] == next_profile
        assert _saved(logdir)["tools"] == kept
        assert "profile_tool_spec" not in _saved(logdir)
        assert "## save" not in _provider_context(tmp_path)

    chosen = _run_cli(tmp_path, "now save", tools="read,save")
    assert chosen.returncode == 0, chosen.stderr
    assert _saved(logdir)["tools"] == ["read", "save"]
    assert "## save" in _provider_context(tmp_path)


@pytest.mark.slow
@pytest.mark.parametrize(
    ("changes", "absent", "restored"),
    [
        (("-chats", "+todo", "+watch"), "chats", ["read", "save", "todo", "watch"]),
        (("+todo", "-todo", "+watch"), "todo", ["read", "save", "watch"]),
        (("-chats", "+chats"), "todo", ["read", "save", "chats"]),
        (("+todo", "-chats", "+chats"), "save", ["read", "save", "todo", "chats"]),
    ],
)
def test_cli_profile_relative_edits_accumulate_on_resume(
    tmp_path: Path, changes: tuple[str, ...], absent: str, restored: list[str]
) -> None:
    first = _run_cli(tmp_path, "-m", "mock/echo", "hi", tools="read,save")
    assert first.returncode == 0, first.stderr
    entered = _run_cli(tmp_path, "--agent-profile", "explorer", "again", tools=None)
    assert entered.returncode == 0, entered.stderr
    for change in changes:
        run = _run_cli(tmp_path, "again", tools=change)
        assert run.returncode == 0, run.stderr
    assert absent not in _saved(tmp_path / "logs" / "resume-fmt")["tools"]
    left = _run_cli(tmp_path, "--agent-profile", "default", "again", tools=None)
    assert left.returncode == 0, left.stderr
    assert _saved(tmp_path / "logs" / "resume-fmt")["tools"] == restored


@pytest.mark.slow
def test_cli_profile_adjustment_restores_a_missing_saved_tool(tmp_path: Path) -> None:
    tool = tmp_path / "mine.py"
    tool.write_text(
        "from gptme.tools.base import ToolSpec\n"
        'tool = ToolSpec(name="mine", desc="My tool")\n'
    )
    first = _run_cli(tmp_path, "-m", "mock/echo", "hi", tools=f"read,{tool}")
    assert first.returncode == 0, first.stderr
    entered = _run_cli(tmp_path, "--agent-profile", "explorer", "again", tools="+todo")
    assert entered.returncode == 0, entered.stderr
    tool.unlink()
    for args in (["--agent-profile", "default"], []):
        run = _run_cli(tmp_path, *args, "again", tools=None)
        assert run.returncode == 0, run.stderr
        assert _saved(tmp_path / "logs" / "resume-fmt")["tools"] == [
            "read",
            str(tool),
            "todo",
        ]


@pytest.mark.slow
def test_cli_leaving_a_defaults_profile_restores_the_tools_chosen_before_it(
    tmp_path: Path,
) -> None:
    """A profile of ``["+"]`` means the defaults, stored as no tool list.

    Leaving it must bring back ``--tools read``, not the default tools.
    """
    profiles = tmp_path / "config" / "gptme" / "profiles"
    profiles.mkdir(parents=True)
    (profiles / "custom.toml").write_text(
        'name = "custom"\ndescription = "test"\ntools = ["+"]\n'
    )
    first = _run_cli(tmp_path, "-m", "mock/echo", "hi", tools="read")
    assert first.returncode == 0, first.stderr
    logdir = tmp_path / "logs" / "resume-fmt"
    assert _saved(logdir)["tools"] == ["read"]

    entered = _run_cli(tmp_path, "--agent-profile", "custom", "again", tools=None)
    assert entered.returncode == 0, entered.stderr
    assert "tools" not in _saved(logdir)
    assert _saved(logdir)["tools_before_profile"] == ["read"]

    for args in (["--agent-profile", "default"], []):
        run = _run_cli(tmp_path, *args, "again", tools=None)
        assert run.returncode == 0, run.stderr
        assert _saved(logdir)["tools"] == ["read"]
        assert "tools_before_profile" not in _saved(logdir)
        context = _provider_context(tmp_path)
        assert "## read" in context
        assert "## shell" not in context
        assert "## save" not in context


@pytest.mark.slow
def test_cli_relative_edit_of_a_profile_keeps_a_missing_saved_tool(
    tmp_path: Path,
) -> None:
    """``--tools +todo`` on a saved profile list must not revalidate its files.

    Excluding a name next to a tool file is refused separately: the file may
    still export that name.
    """
    tool = tmp_path / "mine.py"
    tool.write_text(
        "from gptme.tools.base import ToolSpec\n"
        'tool = ToolSpec(name="mine", desc="My tool")\n'
    )
    profiles = tmp_path / "config" / "gptme" / "profiles"
    profiles.mkdir(parents=True)
    (profiles / "custom.toml").write_text(
        f'name = "custom"\ndescription = "test"\ntools = ["read", "{tool}"]\n'
    )
    first = _run_cli(
        tmp_path, "-m", "mock/echo", "--agent-profile", "custom", "hi", tools=None
    )
    assert first.returncode == 0, first.stderr
    logdir = tmp_path / "logs" / "resume-fmt"
    before = _saved(logdir)["tools"]
    assert before == ["read", str(tool)]
    tool.unlink()

    edited = _run_cli(tmp_path, "again", tools="+todo")
    assert edited.returncode == 0, edited.stderr
    assert "Tool file does not exist:" not in edited.stderr
    assert _saved(logdir)["tools"] == [*before, "todo"]
    context = _provider_context(tmp_path)
    assert "## read" in context
    assert "## todo" in context
    assert "## shell" not in context


@pytest.mark.slow
def test_cli_relative_edit_keeps_a_missing_file_added_to_a_profile(
    tmp_path: Path,
) -> None:
    """The same for a file in a saved ``+x`` selection, which is one entry."""
    tool = tmp_path / "mine.py"
    tool.write_text(
        "from gptme.tools.base import ToolSpec\n"
        'tool = ToolSpec(name="mine", desc="My tool")\n'
    )
    profiles = tmp_path / "config" / "gptme" / "profiles"
    profiles.mkdir(parents=True)
    (profiles / "custom.toml").write_text(
        f'name = "custom"\ndescription = "test"\ntools = ["+subagent", "+{tool}"]\n'
    )
    first = _run_cli(
        tmp_path, "-m", "mock/echo", "--agent-profile", "custom", "hi", tools=None
    )
    assert first.returncode == 0, first.stderr
    tool.unlink()

    edited = _run_cli(tmp_path, "again", tools="+todo")
    assert edited.returncode == 0, edited.stderr
    logdir = tmp_path / "logs" / "resume-fmt"
    assert _saved(logdir)["tools"] == [f"+subagent,{tool},todo"]
    assert "## todo" in _provider_context(tmp_path)

    # What is typed now is still checked.
    wrong = _run_cli(tmp_path, "again", tools="+nosuchtool")
    assert wrong.returncode != 0
    assert "nosuchtool" in wrong.stderr
    assert _saved(logdir)["tools"] == [f"+subagent,{tool},todo"]


@pytest.mark.slow
def test_cli_profile_glob_addition_restores_the_tools_chosen_before_it(
    tmp_path: Path,
) -> None:
    """``--tools '+re*'`` on explorer must not stick when the profile is left.

    The glob matches ``read``, which the profile already has. The saved list
    deduplicates that; the exit comparison has to use the same list. Not ``r*``:
    that also matches ``rag``, which needs ``gptme-rag`` in PATH.
    """
    first = _run_cli(tmp_path, "-m", "mock/echo", "hi", tools="read,save")
    assert first.returncode == 0, first.stderr
    logdir = tmp_path / "logs" / "resume-fmt"
    assert _saved(logdir)["tools"] == ["read", "save"]

    entered = _run_cli(tmp_path, "--agent-profile", "explorer", "again", tools="+re*")
    assert entered.returncode == 0, entered.stderr
    for args in (["--agent-profile", "default"], []):
        run = _run_cli(tmp_path, *args, "again", tools=None)
        assert run.returncode == 0, run.stderr
        # The glob stays, applied to the list from before the profile.
        # ``chats`` was the profile's, so it does not.
        assert _saved(logdir)["tools"] == [
            "read",
            "save",
            "recall",
            "request_tool_change",
            "restart",
        ]
        context = _provider_context(tmp_path)
        assert "## save" in context
        assert "## chats" not in context
        assert "## shell" not in context
        assert "EXPLORER mode" not in context


@pytest.mark.slow
def test_cli_adding_a_tool_the_profile_already_has_restores_the_earlier_list(
    tmp_path: Path,
) -> None:
    """``+read`` on explorer must not reorder the list and block the exit."""
    first = _run_cli(tmp_path, "-m", "mock/echo", "hi", tools="read,save")
    assert first.returncode == 0, first.stderr
    entered = _run_cli(tmp_path, "--agent-profile", "explorer", "again", tools="+read")
    assert entered.returncode == 0, entered.stderr
    logdir = tmp_path / "logs" / "resume-fmt"
    for args in (["--agent-profile", "default"], []):
        run = _run_cli(tmp_path, *args, "again", tools=None)
        assert run.returncode == 0, run.stderr
        assert _saved(logdir)["tools"] == ["read", "save"]
        context = _provider_context(tmp_path)
        assert "## save" in context
        assert "## chats" not in context
        assert "## shell" not in context


@pytest.mark.slow
def test_cli_a_glob_brings_back_a_tool_excluded_from_the_profile(
    tmp_path: Path,
) -> None:
    """``+re*`` after ``-read`` brings ``read`` back; the exclusion is applied first.

    Replaying ``-read,+re*`` through the profile resolver rejects the pair, and
    the exit then keeps the profile's list. ``read`` was already removed from
    the tools chosen before the profile, so the restored list starts at
    ``save`` and the glob adds ``read`` back.
    """
    first = _run_cli(tmp_path, "-m", "mock/echo", "hi", tools="read,save")
    assert first.returncode == 0, first.stderr
    entered = _run_cli(tmp_path, "--agent-profile", "explorer", "again", tools="-read")
    assert entered.returncode == 0, entered.stderr
    logdir = tmp_path / "logs" / "resume-fmt"
    assert "read" not in _saved(logdir)["tools"]
    edited = _run_cli(tmp_path, "again", tools="+re*")
    assert edited.returncode == 0, edited.stderr
    for args in (["--agent-profile", "default"], []):
        run = _run_cli(tmp_path, *args, "again", tools=None)
        assert run.returncode == 0, run.stderr
        assert _saved(logdir)["tools"] == [
            "save",
            "read",
            "recall",
            "request_tool_change",
            "restart",
        ]
        context = _provider_context(tmp_path)
        assert "## read" in context
        assert "## save" in context
        assert "## chats" not in context
        assert "## shell" not in context


def test_env_profile_keeps_a_read_only_profile_when_nothing_was_logged_yet(tmp_path):
    """A first start that failed saved the profile, but no message."""
    profiles = tmp_path / "config" / "gptme" / "profiles"
    profiles.mkdir(parents=True)
    (profiles / "custom.toml").write_text(
        'name = "custom"\ndescription = "test"\n[behavior]\nread_only = true\n'
    )
    first = _run_cli(
        tmp_path, "-m", "mock/echo", "--agent-profile", "custom", "hi", tools=None
    )
    assert first.returncode == 0, first.stderr
    logdir = tmp_path / "logs" / "resume-fmt"
    (logdir / "conversation.jsonl").unlink()

    run = _run_cli(
        tmp_path,
        "again",
        tools="read,shell",
        extra_env={"GPTME_AGENT_PROFILE": "default"},
    )
    assert run.returncode == 0, run.stderr
    assert _saved(logdir)["agent_profile"] == "custom"
    context = _provider_context(tmp_path)
    assert "## read" in context
    assert "## shell" not in context


@pytest.mark.parametrize("profile_now", ["deleted", "names no tools"])
def test_relative_tools_never_widen_the_list_of_a_changed_profile(
    tmp_path, profile_now
):
    """``+todo`` adds to the saved tools, not to the defaults."""
    profiles = tmp_path / "config" / "gptme" / "profiles"
    profiles.mkdir(parents=True)
    profile = profiles / "custom.toml"
    header = 'name = "custom"\ndescription = "test"\n'
    profile.write_text(header + 'tools = ["read"]\n')
    first = _run_cli(
        tmp_path, "-m", "mock/echo", "--agent-profile", "custom", "hi", tools=None
    )
    assert first.returncode == 0, first.stderr
    if profile_now == "deleted":
        profile.unlink()
    else:
        profile.write_text(header)

    for args in (["--tools", "+todo"], [], ["--agent-profile", "default"]):
        run = _run_cli(tmp_path, *args, "again", tools=None)
        assert run.returncode == 0, run.stderr
        assert _saved(tmp_path / "logs" / "resume-fmt")["tools"] == ["read", "todo"]
        assert "## shell" not in _provider_context(tmp_path)


@pytest.mark.parametrize("moved", [True, False])
def test_configured_tools_say_the_prompt_is_kept_only_when_it_is(tmp_path, moved):
    """A new workspace replaces a prompt that didn't record its tools."""
    first = _run_cli(tmp_path, "-m", "mock/echo", "hi", tools=None)
    assert first.returncode == 0, first.stderr
    rows = _log_rows(tmp_path)
    for row in rows:
        (row.get("metadata") or {}).pop("prompt_tools", None)
    path = tmp_path / "logs" / "resume-fmt" / "conversation.jsonl"
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    other = tmp_path / "other"
    other.mkdir()

    args = ["-w", str(other)] if moved else []
    run = _run_cli(
        tmp_path, *args, "again", tools=None, extra_env={"TOOL_ALLOWLIST": "read"}
    )
    assert run.returncode == 0, run.stderr
    assert len(_generations(_log_rows(tmp_path))) == (1 if moved else 0)
    assert ("its system prompt is kept" in " ".join(run.stderr.split())) != moved
