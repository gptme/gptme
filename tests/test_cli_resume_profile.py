"""Changing the agent profile of a saved conversation on resume.

Its instructions and tools change together, and a start that fails undoes both.
"""

import json
import re
import sys
from pathlib import Path

import pytest
from test_cli_resume_model_tool_format import (
    ANTHROPIC,
    OPENAI,
    _generations,
    _log_rows,
    _provider_context,
    _run_cli,
    _saved,
    _start,
    isolate,  # noqa: F401 - autouse fixture
)

from gptme.config import ChatConfig, setup_config_from_cli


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
        other.agent_profile, other.tools = "researcher", ["read"]
        save(other)
        return result

    with monkeypatch.context() as patch:
        patch.setattr(ChatConfig, "save", save_then_other_process)
        setup_config_from_cli(
            workspace=tmp_path / "ws", logdir=logdir, agent_profile="default"
        )
    undo_unfinished_model_switch()
    assert _saved(logdir)["agent_profile"] == "researcher"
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


def _said(run) -> str:
    """stderr as one line: the console wraps long warnings.

    A wrap also inserts ANSI resets between words, which would split the phrase.
    """
    plain = re.sub(r"\x1b\[[0-9;]*m", "", run.stderr)
    return " ".join(plain.split())


def _sent_during_last_run(tmp_path: Path) -> str:
    """What the last run's process sent: its run-scoped messages count too."""
    from gptme.logmanager import Log, prepare_messages
    from gptme.message import RUN_SCOPE

    path = tmp_path / "logs" / "resume-fmt" / "conversation.jsonl"
    msgs = Log.read_jsonl(path).messages
    scope = next(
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


@pytest.mark.slow
@pytest.mark.parametrize("record", ["profile key missing", "no metadata"])
def test_env_profile_on_an_old_prompt_warns_that_the_old_one_stays(tmp_path, record):
    """gptme#8269: a prompt from before ``prompt_profile_text`` has no marked
    profile section, so GPTME_AGENT_PROFILE can't take it out. Say so and how
    to switch for good, instead of implying the old profile is gone."""
    first = _run_cli(
        tmp_path, "-m", "mock/echo", "--agent-profile", "explorer", "hi", tools=None
    )
    assert first.returncode == 0, first.stderr
    _drop_profile_record(tmp_path, everything=record == "no metadata")
    logdir = tmp_path / "logs" / "resume-fmt"
    profiles = tmp_path / "config" / "gptme" / "profiles"
    profiles.mkdir(parents=True)
    (profiles / "other.toml").write_text(
        'name = "other"\ndescription = "test"\nsystem_prompt = "OTHER-RULES"\n'
    )

    env_run = _run_cli(
        tmp_path, "again", extra_env={"GPTME_AGENT_PROFILE": "other"}, tools=None
    )
    assert env_run.returncode == 0, env_run.stderr
    assert "holds the instructions of profile 'explorer'" in _said(env_run)
    assert "--agent-profile NAME" in _said(env_run)
    sent = _sent_during_last_run(tmp_path)
    assert "EXPLORER mode" in sent
    assert "OTHER-RULES" in sent
    assert _saved(logdir)["agent_profile"] == "explorer"

    plain = _run_cli(tmp_path, "plain", tools=None)
    assert plain.returncode == 0, plain.stderr
    assert "holds the instructions" not in _said(plain)
    context = _provider_context(tmp_path)
    assert context.count("EXPLORER mode") == 1
    assert "OTHER-RULES" not in context

    # The way out the warning names: the typed profile replaces the old prompt.
    switched = _run_cli(tmp_path, "--agent-profile", "other", "now", tools=None)
    assert switched.returncode == 0, switched.stderr
    assert "holds the instructions" not in _said(switched)
    assert _saved(logdir)["agent_profile"] == "other"
    for _ in range(2):
        context = _provider_context(tmp_path)
        assert "EXPLORER mode" not in context
        assert context.count("OTHER-RULES") == 1
        later = _run_cli(tmp_path, "later", tools=None)
        assert later.returncode == 0, later.stderr
        assert "older gptme" not in _said(later)


@pytest.mark.slow
def test_env_profile_on_a_marked_prompt_does_not_warn(tmp_path):
    """A prompt that marks its profile section has it taken out: no warning."""
    first = _run_cli(
        tmp_path, "-m", "mock/echo", "--agent-profile", "explorer", "hi", tools=None
    )
    assert first.returncode == 0, first.stderr
    run = _run_cli(
        tmp_path, "again", extra_env={"GPTME_AGENT_PROFILE": "default"}, tools=None
    )
    assert run.returncode == 0, run.stderr
    assert "older gptme" not in _said(run)
    assert "EXPLORER mode" not in _sent_during_last_run(tmp_path)


@pytest.mark.slow
@pytest.mark.parametrize(
    "change",
    [["--agent-profile", "default"], ["--agent-profile", "explorer", "-t", "read"]],
    ids=["other profile", "explicit tools"],
)
@pytest.mark.parametrize("record", ["no metadata", "tool format only"])
def test_rebuilding_an_unstamped_prompt_warns_about_custom_system(
    tmp_path, change, record
):
    """gptme#8269: nothing recorded an old conversation's ``--system``. A real
    rebuild (another profile, explicit tools) can't keep it, so say so before
    the model runs, keep the old prompt in the log and take ``--system`` again."""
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
    _drop_profile_record(tmp_path, everything=record == "no metadata")
    logdir = tmp_path / "logs" / "resume-fmt"
    if record == "tool format only":
        rows = _log_rows(tmp_path)
        for row in rows:
            if row.get("metadata"):
                row["metadata"].pop("prompt_args", None)
        assert rows[0]["metadata"]["prompt_tool_format"] == "markdown"
        (logdir / "conversation.jsonl").write_text(
            "".join(json.dumps(row) + "\n" for row in rows)
        )

    rebuilt = _run_cli(tmp_path, *change, "again", tools=None)
    assert rebuilt.returncode == 0, rebuilt.stderr
    assert "did not record whether it was started with --system" in _said(rebuilt)
    assert "conversation.jsonl" in _said(rebuilt)
    assert "--system 'YOUR INSTRUCTIONS'" in _said(rebuilt)
    assert len(_generations(_log_rows(tmp_path))) == 1
    assert custom not in _provider_context(tmp_path)
    # The history keeps the old prompt.
    assert custom in _log_rows(tmp_path)[0]["content"]
    saved_after_change = _saved(logdir)

    plain = _run_cli(tmp_path, "plain", tools=None)
    assert plain.returncode == 0, plain.stderr
    assert "--system" not in _said(plain)
    assert _saved(logdir) == saved_after_change
    assert len(_generations(_log_rows(tmp_path))) == 1
    assert custom not in _provider_context(tmp_path)

    # Supplying the text again puts it back, and later plain resumes keep it.
    again = _run_cli(tmp_path, "--system", custom, "restored", tools=None)
    assert again.returncode == 0, again.stderr
    assert "did not record" not in _said(again)
    assert _saved(logdir) == saved_after_change
    for _ in range(2):
        context = _provider_context(tmp_path)
        assert context.count(custom) == 1
        later = _run_cli(tmp_path, "later", tools=None)
        assert later.returncode == 0, later.stderr
        assert "did not record" not in _said(later)
    assert len(_generations(_log_rows(tmp_path))) == 2


def test_rebuilding_a_stamped_prompt_keeps_custom_system_without_warning(tmp_path):
    """A prompt that recorded its ``--system`` carries it into the rebuild."""
    custom = "MY RULES stay"
    first = _run_cli(tmp_path, "-m", "mock/echo", "--system", custom, "hi", tools=None)
    assert first.returncode == 0, first.stderr
    switched = _run_cli(tmp_path, "--agent-profile", "explorer", "again", tools=None)
    assert switched.returncode == 0, switched.stderr
    assert "did not record" not in _said(switched)
    assert len(_generations(_log_rows(tmp_path))) == 1
    context = _provider_context(tmp_path)
    assert custom in context
    assert "EXPLORER mode" in context


@pytest.mark.slow
def test_env_profile_over_an_old_resume_message_does_not_warn(tmp_path):
    """An older resume added the saved profile as its own message, not inside
    the prompt. The run-only profile supersedes that message: nothing stays."""
    first = _run_cli(
        tmp_path, "-m", "mock/echo", "--agent-profile", "explorer", "hi", tools=None
    )
    assert first.returncode == 0, first.stderr
    rows = _log_rows(tmp_path)
    section = rows[0]["metadata"]["prompt_profile_text"]
    _drop_profile_record(tmp_path, everything=True)
    rows = _log_rows(tmp_path)
    assert section in rows[0]["content"]
    rows[0]["content"] = rows[0]["content"].replace(section, "")
    applied = {
        **rows[0],
        "content": section,
        "metadata": {"resume_key": "agent_profile"},
    }
    path = tmp_path / "logs" / "resume-fmt" / "conversation.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in [*rows, applied]))
    assert "EXPLORER mode" in _provider_context(tmp_path)

    run = _run_cli(
        tmp_path, "again", extra_env={"GPTME_AGENT_PROFILE": "default"}, tools=None
    )
    assert run.returncode == 0, run.stderr
    assert "holds the instructions" not in _said(run)
    assert "EXPLORER mode" not in _sent_during_last_run(tmp_path)


def _drop_tool_format_stamp(tmp_path: Path) -> None:
    """A prompt from before ``prompt_tool_format``, with its other metadata kept."""
    path = tmp_path / "logs" / "resume-fmt" / "conversation.jsonl"
    rows = _log_rows(tmp_path)
    for row in rows:
        meta = dict(row.get("metadata") or {})
        meta.pop("prompt_tool_format", None)
        row["metadata"] = meta or None
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))


@pytest.mark.slow
def test_failed_headless_start_does_not_warn_about_custom_system(tmp_path):
    """A headless first start that dies before its prompt logs the error as a
    system message. Retrying with ``-m`` rebuilds a prompt, but there was no
    old one, so it must not say a custom ``--system`` was lost."""
    failed = _run_cli(tmp_path, "-m", "openai/gpt-4o", "hi")
    assert failed.returncode != 0
    rows = _log_rows(tmp_path)
    assert rows, "a headless failure logs the error"
    assert all(not row.get("pinned") for row in rows)
    assert any((row.get("metadata") or {}).get("error") for row in rows)
    assert not any(
        (row.get("metadata") or {}).get("prompt_tool_format") for row in rows
    )

    retry = _run_cli(tmp_path, "-m", "mock/echo", "hi")
    assert retry.returncode == 0, retry.stderr
    assert "did not record" not in _said(retry)
    assert _generations(_log_rows(tmp_path)), "the model change still builds a prompt"


@pytest.mark.slow
def test_recorded_absence_of_system_does_not_warn_on_an_old_prompt(tmp_path):
    """``--no-workspace`` records ``prompt_args`` with no ``--system``. A prompt
    from before ``prompt_tool_format`` still has that record, so a rebuild must
    not say gptme never wrote down whether ``--system`` was used."""
    first = _run_cli(tmp_path, "--no-workspace", "-m", "mock/echo", "hi", tools=None)
    assert first.returncode == 0, first.stderr
    recorded = _log_rows(tmp_path)[0]["metadata"]["prompt_args"]
    assert "system_prompt" in recorded
    assert not recorded["system_prompt"]
    _drop_tool_format_stamp(tmp_path)

    rebuilt = _run_cli(tmp_path, "--agent-profile", "explorer", "again", tools=None)
    assert rebuilt.returncode == 0, rebuilt.stderr
    assert "did not record" not in _said(rebuilt)
    assert len(_generations(_log_rows(tmp_path))) == 1


@pytest.mark.slow
def test_instructionless_env_profile_on_an_old_prompt_does_not_warn(tmp_path):
    """``GPTME_AGENT_PROFILE=default`` adds no instructions. On an unmarked old
    prompt it is not sent, and the run is a plain resume: no warning that the
    user gets both profiles."""
    first = _run_cli(
        tmp_path, "-m", "mock/echo", "--agent-profile", "explorer", "hi", tools=None
    )
    assert first.returncode == 0, first.stderr
    _drop_profile_record(tmp_path, everything=True)
    logdir = tmp_path / "logs" / "resume-fmt"

    run = _run_cli(
        tmp_path, "again", extra_env={"GPTME_AGENT_PROFILE": "default"}, tools=None
    )
    assert run.returncode == 0, run.stderr
    assert "holds the instructions" not in _said(run)
    assert "older gptme" not in _said(run)
    # The run-only message is not in the log at all. Preparing the log in this
    # process would hide it anyway, because its run_scope belongs to the CLI.
    assert not any(
        "This profile adds no instructions" in (row.get("content") or "")
        for row in _log_rows(tmp_path)
    )
    assert "EXPLORER mode" in _provider_context(tmp_path)
    assert _saved(logdir)["agent_profile"] == "explorer"


@pytest.mark.slow
def test_edited_same_profile_on_an_old_prompt_warns(tmp_path):
    """Editing a profile's instructions and selecting it again with
    ``GPTME_AGENT_PROFILE`` still leaves the old text in an unmarked prompt.
    Same name is not a reason to stay quiet. The same text, unchanged, is.
    ``--agent-profile NAME --system full`` then replaces the old prompt."""
    profiles = tmp_path / "config" / "gptme" / "profiles"
    profiles.mkdir(parents=True)
    profile = profiles / "custom.toml"
    profile.write_text(
        'name = "custom"\ndescription = "test"\nsystem_prompt = "OLD-RULES"\n'
    )
    first = _run_cli(
        tmp_path, "-m", "mock/echo", "--agent-profile", "custom", "hi", tools=None
    )
    assert first.returncode == 0, first.stderr
    _drop_profile_record(tmp_path, everything=True)
    unmarked = (tmp_path / "logs" / "resume-fmt" / "conversation.jsonl").read_text()

    quiet = _run_cli(
        tmp_path, "same", extra_env={"GPTME_AGENT_PROFILE": "custom"}, tools=None
    )
    assert quiet.returncode == 0, quiet.stderr
    assert "holds the instructions" not in _said(quiet)
    # That resume may append the same text. Put the unmarked prompt back so
    # the edit is judged on its own, not against that copy.
    (tmp_path / "logs" / "resume-fmt" / "conversation.jsonl").write_text(unmarked)

    profile.write_text(
        'name = "custom"\ndescription = "test"\nsystem_prompt = "NEW-RULES"\n'
    )
    run = _run_cli(
        tmp_path, "again", extra_env={"GPTME_AGENT_PROFILE": "custom"}, tools=None
    )
    assert run.returncode == 0, run.stderr
    assert "holds the instructions of profile 'custom'" in _said(run)
    # No run_scope: the same name is re-applied as the conversation's profile,
    # so the provider context is the persisted log.
    context = _provider_context(tmp_path)
    assert "OLD-RULES" in context
    assert "NEW-RULES" in context

    replaced = _run_cli(
        tmp_path, "--agent-profile", "custom", "--system", "full", "now", tools=None
    )
    assert replaced.returncode == 0, replaced.stderr
    assert "holds the instructions" not in _said(replaced)
    context = _provider_context(tmp_path)
    assert "NEW-RULES" in context
    assert "OLD-RULES" not in context


@pytest.mark.slow
def test_plain_resume_of_an_edited_profile_does_not_blame_the_env(tmp_path):
    """gptme#8306: a plain resume never set ``GPTME_AGENT_PROFILE``.

    The unmarked prompt still holds ``OLD-RULES`` and this run appends
    ``NEW-RULES``, so the warning names that edit. A later
    ``GPTME_AGENT_PROFILE=other`` still has ``OLD-RULES`` in the prompt: the
    resume message from the edit is the new text, and that is not a reason to
    stay quiet.
    """
    profiles = tmp_path / "config" / "gptme" / "profiles"
    profiles.mkdir(parents=True)
    profile = profiles / "custom.toml"
    profile.write_text(
        'name = "custom"\ndescription = "test"\nsystem_prompt = "OLD-RULES"\n'
    )
    (profiles / "other.toml").write_text(
        'name = "other"\ndescription = "test"\nsystem_prompt = "OTHER-RULES"\n'
    )
    first = _run_cli(
        tmp_path, "-m", "mock/echo", "--agent-profile", "custom", "hi", tools=None
    )
    assert first.returncode == 0, first.stderr
    _drop_profile_record(tmp_path, everything=True)
    unmarked = (tmp_path / "logs" / "resume-fmt" / "conversation.jsonl").read_text()

    unchanged = _run_cli(tmp_path, "same", tools=None)
    assert unchanged.returncode == 0, unchanged.stderr
    assert "holds the instructions" not in _said(unchanged)
    # That resume may append the same text. Put the unmarked prompt back so
    # the edit is judged on its own, not against that copy.
    (tmp_path / "logs" / "resume-fmt" / "conversation.jsonl").write_text(unmarked)

    profile.write_text(
        'name = "custom"\ndescription = "test"\nsystem_prompt = "NEW-RULES"\n'
    )
    plain = _run_cli(tmp_path, "edited", tools=None)
    assert plain.returncode == 0, plain.stderr
    said = _said(plain)
    assert "holds the instructions of profile 'custom'" in said
    assert "GPTME_AGENT_PROFILE" not in said
    assert "current instructions" in said
    assert "--agent-profile custom" in said
    context = _provider_context(tmp_path)
    assert "OLD-RULES" in context
    assert "NEW-RULES" in context

    env_run = _run_cli(
        tmp_path, "override", extra_env={"GPTME_AGENT_PROFILE": "other"}, tools=None
    )
    assert env_run.returncode == 0, env_run.stderr
    said = _said(env_run)
    assert "holds the instructions of profile 'custom'" in said
    assert "GPTME_AGENT_PROFILE" in said
    sent = _sent_during_last_run(tmp_path)
    assert "OLD-RULES" in sent
    assert "OTHER-RULES" in sent
    assert "NEW-RULES" not in sent


@pytest.mark.slow
def test_edited_profile_on_a_prompt_that_kept_its_tool_stamp_can_be_replaced(
    tmp_path,
):
    """A 0.41.3 prompt has ``prompt_tool_format`` and no profile stamp.

    A plain resume after an edit names an explicit ``--system full`` choice.
    The tool stamp does not establish profile ownership; repeating the saved
    profile alone cannot safely replace an unmarked prompt.
    """
    profiles = tmp_path / "config" / "gptme" / "profiles"
    profiles.mkdir(parents=True)
    profile = profiles / "custom.toml"
    profile.write_text(
        'name = "custom"\ndescription = "test"\nsystem_prompt = "OLD-RULES"\n'
    )
    first = _run_cli(
        tmp_path, "-m", "mock/echo", "--agent-profile", "custom", "hi", tools=None
    )
    assert first.returncode == 0, first.stderr
    _drop_profile_record(tmp_path, everything=False)
    rows = _log_rows(tmp_path)
    assert rows[0]["metadata"]["prompt_tool_format"]
    assert "prompt_profile" not in rows[0]["metadata"]
    profile.write_text(
        'name = "custom"\ndescription = "test"\nsystem_prompt = "NEW-RULES"\n'
    )

    plain = _run_cli(tmp_path, "edited", tools=None)
    assert plain.returncode == 0, plain.stderr
    assert "--agent-profile custom --system full" in _said(plain)

    replaced = _run_cli(
        tmp_path, "--agent-profile", "custom", "--system", "full", "now", tools=None
    )
    assert replaced.returncode == 0, replaced.stderr
    assert len(_generations(_log_rows(tmp_path))) == 1
    context = _provider_context(tmp_path)
    assert "NEW-RULES" in context
    assert "OLD-RULES" not in context


@pytest.mark.slow
def test_shortened_profile_on_an_old_prompt_is_replaced(tmp_path):
    """A shorter edit still warns; explicit prompt replacement removes it."""
    profiles = tmp_path / "config" / "gptme" / "profiles"
    profiles.mkdir(parents=True)
    profile = profiles / "custom.toml"
    profile.write_text(
        'name = "custom"\ndescription = "test"\nsystem_prompt = "RULE PLUS"\n'
    )
    first = _run_cli(
        tmp_path, "-m", "mock/echo", "--agent-profile", "custom", "hi", tools=None
    )
    assert first.returncode == 0, first.stderr
    _drop_profile_record(tmp_path, everything=True)
    profile.write_text(
        'name = "custom"\ndescription = "test"\nsystem_prompt = "RULE"\n'
    )

    plain = _run_cli(tmp_path, "edited", tools=None)
    assert plain.returncode == 0, plain.stderr
    said = _said(plain)
    assert "current instructions" in said
    assert "--agent-profile custom" in said
    assert "GPTME_AGENT_PROFILE" not in said
    assert "--agent-profile custom --system full" in said

    replaced = _run_cli(
        tmp_path, "--agent-profile", "custom", "--system", "full", "now", tools=None
    )
    assert replaced.returncode == 0, replaced.stderr
    assert len(_generations(_log_rows(tmp_path))) == 1
    context = _provider_context(tmp_path)
    assert "RULE" in context
    assert "PLUS" not in context


@pytest.mark.slow
def test_a_heading_inside_a_profile_is_not_an_edit(tmp_path):
    """A heading in the instructions is part of the profile.

    Repeating ``--agent-profile`` must not rebuild, or an unrecorded
    ``--system`` would be dropped though the profile text did not change.
    """
    custom = "MY RULES stay"
    text = "RULE\n\n# Details\n\nMORE"
    profiles = tmp_path / "config" / "gptme" / "profiles"
    profiles.mkdir(parents=True)
    (profiles / "custom.toml").write_text(
        'name = "custom"\ndescription = "test"\nsystem_prompt = """\n'
        + text
        + '\n"""\n'
    )
    first = _run_cli(
        tmp_path,
        "-m",
        "mock/echo",
        "--system",
        custom,
        "--agent-profile",
        "custom",
        "hi",
        tools=None,
    )
    assert first.returncode == 0, first.stderr
    assert "MORE" in _provider_context(tmp_path)
    _drop_profile_record(tmp_path, everything=True)
    generations = _generations(_log_rows(tmp_path))

    again = _run_cli(tmp_path, "--agent-profile", "custom", "again", tools=None)
    assert again.returncode == 0, again.stderr
    assert _generations(_log_rows(tmp_path)) == generations
    context = _provider_context(tmp_path)
    assert custom in context
    assert "MORE" in context
    assert "did not record" not in _said(again)


@pytest.mark.slow
def test_clearing_a_profile_on_an_old_prompt_replaces_it(tmp_path):
    """Clearing a profile needs explicit replacement of the unmarked prompt.

    Empty current instructions do not prove an old heading was profile-owned.
    Keep the old prompt on a same-name resume until --system is explicit.
    """
    profiles = tmp_path / "config" / "gptme" / "profiles"
    profiles.mkdir(parents=True)
    profile = profiles / "custom.toml"
    profile.write_text(
        'name = "custom"\ndescription = "test"\nsystem_prompt = "OLD-RULES"\n'
    )
    first = _run_cli(
        tmp_path, "-m", "mock/echo", "--agent-profile", "custom", "hi", tools=None
    )
    assert first.returncode == 0, first.stderr
    _drop_profile_record(tmp_path, everything=True)
    profile.write_text('name = "custom"\ndescription = "test"\nsystem_prompt = ""\n')

    unchanged = _run_cli(tmp_path, "--agent-profile", "custom", "keep", tools=None)
    assert unchanged.returncode == 0, unchanged.stderr
    assert not _generations(_log_rows(tmp_path))
    assert "OLD-RULES" in _provider_context(tmp_path)

    replaced = _run_cli(
        tmp_path, "--agent-profile", "custom", "--system", "full", "now", tools=None
    )
    assert replaced.returncode == 0, replaced.stderr
    assert len(_generations(_log_rows(tmp_path))) == 1
    assert "OLD-RULES" not in _provider_context(tmp_path)


def test_profile_warning_is_not_repeated_when_the_message_is_already_there(
    tmp_path, caplog
):
    """The warning is about a message this run sends. A second apply of the
    same one is skipped, so it must not warn again."""
    from gptme.commands.resume_prompt import (
        _apply_resume_msgs,
        profile_resume_message,
    )
    from gptme.logmanager import LogManager
    from gptme.message import Message
    from gptme.profiles import Profile

    ws, logdir = _start(tmp_path, ANTHROPIC)
    saved = ChatConfig.from_logdir(logdir)
    saved.agent_profile = "explorer"
    saved.save()
    cfg = setup_config_from_cli(workspace=ws, logdir=logdir)
    assert cfg._cli_resume_saved_profile == "explorer"

    manager = LogManager(
        [
            Message(
                "system",
                "Core.\n\n# Agent Profile: explorer\n\nYou are in EXPLORER mode.",
                pinned=True,
                hide=True,
            )
        ],
        logdir=tmp_path / "old-prompt",
    )
    msg = profile_resume_message(
        Profile(name="other", description="test", system_prompt="OTHER-RULES"),
        this_run_only=True,
    )
    _apply_resume_msgs(manager, [msg])
    assert "holds the instructions of profile 'explorer'" in caplog.text
    assert any("OTHER-RULES" in m.content for m in manager.log)
    caplog.clear()
    _apply_resume_msgs(manager, [msg])
    assert "holds the instructions" not in caplog.text
    assert sum("OTHER-RULES" in m.content for m in manager.log) == 1


def test_no_custom_system_warning_without_an_old_prompt(tmp_path, caplog):
    """A first start that failed before writing its prompt left an empty log:
    there is no old prompt whose --system could be lost."""
    from gptme.commands.resume_prompt import (
        ResumePromptArgs,
        append_cli_resume_prompt,
    )

    class Manager:
        log: list = []
        logfile = tmp_path / "conversation.jsonl"

        def append(self, msg):
            self.log.append(msg)

    ws, logdir = _start(tmp_path, ANTHROPIC)
    cfg = setup_config_from_cli(workspace=ws, logdir=logdir, model=OPENAI)
    assert cfg.chat is not None and cfg.chat.tool_format == "tool"
    cfg._cli_resume_prompt = ResumePromptArgs()
    manager = Manager()
    append_cli_resume_prompt(manager, model=OPENAI, tool_format="tool")
    assert manager.log, "the format change still builds a prompt"
    assert "did not record" not in caplog.text


@pytest.mark.slow
@pytest.mark.parametrize("name", ["default", "custom"])
@pytest.mark.parametrize("record", ["profile key missing", "no metadata"])
def test_profile_heading_in_custom_system_does_not_trigger_a_rebuild(
    tmp_path, name, record
):
    """The review's actual --system text is not proof of profile ownership."""
    if name == "custom":
        profiles = tmp_path / "config" / "gptme" / "profiles"
        profiles.mkdir(parents=True)
        (profiles / "custom.toml").write_text(
            'name = "custom"\ndescription = "test"\nsystem_prompt = "PROFILE-RULES"\n'
        )
    custom = f"# Agent Profile: {name}\n\nMY RULES"
    first = _run_cli(
        tmp_path,
        "-m",
        "mock/echo",
        "--system",
        custom,
        "--agent-profile",
        name,
        "hi",
        tools=None,
    )
    assert first.returncode == 0, first.stderr
    _drop_profile_record(tmp_path, everything=record == "no metadata")
    # The tool-format era did not always record --system either.
    if record == "profile key missing":
        path = tmp_path / "logs" / "resume-fmt" / "conversation.jsonl"
        rows = _log_rows(tmp_path)
        for row in rows:
            if row.get("metadata"):
                row["metadata"].pop("prompt_args", None)
        path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    generations = _generations(_log_rows(tmp_path))
    saved = _saved(tmp_path / "logs" / "resume-fmt")
    for args in (["--agent-profile", name], []):
        again = _run_cli(tmp_path, *args, "again", tools=None)
        assert again.returncode == 0, again.stderr
        assert _generations(_log_rows(tmp_path)) == generations
        assert custom in _provider_context(tmp_path)
        assert _saved(tmp_path / "logs" / "resume-fmt") == saved
        assert "did not record" not in _said(again)
        assert "holds the instructions" not in _said(again)

    replaced = _run_cli(
        tmp_path,
        "--agent-profile",
        name,
        "--system",
        "full",
        "--system",
        custom,
        "replace",
        tools=None,
    )
    assert replaced.returncode == 0, replaced.stderr
    assert len(_generations(_log_rows(tmp_path))) == 1
    for _ in range(2):
        plain = _run_cli(tmp_path, "plain", tools=None)
        assert plain.returncode == 0, plain.stderr
        assert _provider_context(tmp_path).count("MY RULES") == 1
        if name == "custom":
            assert _provider_context(tmp_path).count("PROFILE-RULES") == 1
        assert "holds the instructions" not in _said(plain)
        assert "did not record" not in _said(plain)
        assert len(_generations(_log_rows(tmp_path))) == 1


@pytest.mark.slow
@pytest.mark.parametrize("selection", ["saved", "environment"])
def test_profile_that_was_empty_on_creation_does_not_warn_of_embedded_text(
    tmp_path, selection
):
    """No old section exists, even if the saved profile has instructions today."""
    profiles = tmp_path / "config" / "gptme" / "profiles"
    profiles.mkdir(parents=True)
    profile = profiles / "custom.toml"
    definition = 'name = "custom"\ndescription = "test"\n'
    profile.write_text(definition)
    (profiles / "other.toml").write_text(
        'name = "other"\ndescription = "test"\nsystem_prompt = "OTHER-RULES"\n'
    )
    first = _run_cli(
        tmp_path,
        "-m",
        "mock/echo",
        "--system",
        "MY RULES",
        "--agent-profile",
        "custom",
        "hi",
        tools=None,
    )
    assert first.returncode == 0, first.stderr
    _drop_profile_record(tmp_path, everything=True)
    assert "# Agent Profile: custom" not in _log_rows(tmp_path)[0]["content"]
    profile.write_text(definition + 'system_prompt = "NEW-RULES"\n')
    run = _run_cli(
        tmp_path,
        "again",
        tools=None,
        extra_env={"GPTME_AGENT_PROFILE": "other"}
        if selection == "environment"
        else None,
    )
    assert run.returncode == 0, run.stderr
    assert "holds the instructions" not in _said(run)
    assert "older copy" not in _said(run)
    context = (
        _sent_during_last_run(tmp_path)
        if selection == "environment"
        else _provider_context(tmp_path)
    )
    assert "MY RULES" in context
    assert ("OTHER-RULES" if selection == "environment" else "NEW-RULES") in context
    assert not _generations(_log_rows(tmp_path))


@pytest.mark.slow
@pytest.mark.parametrize("old_rules", ["", "OLD-RULES"])
@pytest.mark.parametrize("env", [{}, {"GPTME_AGENT_PROFILE": "other"}])
def test_profile_heading_in_custom_system_is_not_an_old_copy(tmp_path, old_rules, env):
    """Only a section that gptme added counts, not the user's own heading."""
    profiles = tmp_path / "config" / "gptme" / "profiles"
    profiles.mkdir(parents=True)

    def write_profile(name: str, rules: str) -> None:
        (profiles / f"{name}.toml").write_text(
            f'name = "{name}"\ndescription = "test"\nsystem_prompt = "{rules}"\n'
        )

    write_profile("custom", old_rules)
    write_profile("other", "OTHER-RULES")
    custom = "# Agent Profile: custom\n\nMY RULES"
    start = ["-m", "mock/echo", "--agent-profile", "custom", "--system", custom]
    first = _run_cli(tmp_path, *start, "hi", tools=None)
    assert first.returncode == 0, first.stderr
    _drop_profile_record(tmp_path, everything=True)

    write_profile("custom", "NEW-RULES")
    run = _run_cli(tmp_path, "again", tools=None, extra_env=env)
    assert run.returncode == 0, run.stderr
    sent = _sent_during_last_run(tmp_path) if env else _provider_context(tmp_path)
    assert ("OTHER-RULES" if env else "NEW-RULES") in sent
    assert ("holds the instructions" in _said(run)) is bool(old_rules)


@pytest.mark.slow
@pytest.mark.parametrize("record", ["profile key missing", "no metadata"])
def test_cleared_embedded_profile_still_warns_when_an_env_profile_is_added(
    tmp_path, record
):
    profiles = tmp_path / "config" / "gptme" / "profiles"
    profiles.mkdir(parents=True)
    profile = profiles / "custom.toml"
    definition = 'name = "custom"\ndescription = "test"\n'
    profile.write_text(definition + 'system_prompt = "OLD-RULES"\n')
    (profiles / "other.toml").write_text(
        'name = "other"\ndescription = "test"\nsystem_prompt = "OTHER-RULES"\n'
    )
    first = _run_cli(
        tmp_path,
        "-m",
        "mock/echo",
        "--agent-profile",
        "custom",
        "hi",
        tools=None,
    )
    assert first.returncode == 0, first.stderr
    _drop_profile_record(tmp_path, everything=record == "no metadata")
    profile.write_text(definition + 'system_prompt = ""\n')
    run = _run_cli(
        tmp_path,
        "again",
        extra_env={"GPTME_AGENT_PROFILE": "other"},
        tools=None,
    )
    assert run.returncode == 0, run.stderr
    context = _sent_during_last_run(tmp_path)
    assert "OLD-RULES" in context and "OTHER-RULES" in context
    assert "holds the instructions of profile 'custom'" in _said(run)
    assert "--agent-profile NAME --system full" in _said(run)
    assert not _generations(_log_rows(tmp_path))


@pytest.mark.slow
@pytest.mark.parametrize("change", [["--agent-profile", "explorer"], ["-t", "read"]])
def test_current_default_prompt_rebuild_does_not_warn_of_unrecorded_system(
    tmp_path, change
):
    first = _run_cli(tmp_path, "-m", "mock/echo", "hi", tools=None)
    assert first.returncode == 0, first.stderr
    meta = _log_rows(tmp_path)[0]["metadata"]
    assert "prompt_profile" in meta
    assert "prompt_args" not in meta
    changed = _run_cli(tmp_path, *change, "again", tools=None)
    assert changed.returncode == 0, changed.stderr
    assert len(_generations(_log_rows(tmp_path))) == 1
    assert "did not record" not in _said(changed)
