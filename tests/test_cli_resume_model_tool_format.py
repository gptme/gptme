"""Resuming with ``-m <other-model>`` must follow ``/model`` for the tool format.

A CLI resume used to keep the saved conversation's frozen ``tool_format`` even
when ``-m`` switched to a model with a different default, and it kept the
persisted system prompt written for the old model/format.
"""

import contextlib
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import cast

import pytest
import tomllib

from gptme.config import ChatConfig, get_config, reload_config, setup_config_from_cli

ANTHROPIC = "anthropic/claude-sonnet-4-20250514"  # default_tool_format None -> markdown
OPENAI = "openai/gpt-4o"  # default_tool_format "tool"


@pytest.fixture(autouse=True)
def isolate(tmp_path_factory, monkeypatch):
    home = tmp_path_factory.mktemp("home")
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(home / ".config"))
    monkeypatch.setenv("XDG_DATA_HOME", str(home / ".local/share"))
    monkeypatch.setenv("XDG_STATE_HOME", str(home / ".local/state"))
    for k in list(os.environ):
        if k.endswith("_API_KEY") or k in (
            "MODEL",
            "GPTME_MODEL",
            "TOOL_FORMAT",
            "GPTME_TOOL_FORMAT",
            "TOOL_ALLOWLIST",
            "GPTME_TOOL_ALLOWLIST",
            "NO_WORKSPACE",
            "GPTME_NO_WORKSPACE",
            "CONTEXT",
            "GPTME_CONTEXT",
            "AGENT_PROFILE",
            "GPTME_AGENT_PROFILE",
        ):
            monkeypatch.delenv(k, raising=False)
    import gptme.config as config_module
    import gptme.config.user as user_module
    from gptme.config.core import _config_var

    cfg = home / ".config" / "gptme" / "config.toml"
    monkeypatch.setattr(user_module, "config_path", str(cfg))
    monkeypatch.setattr(config_module, "config_path", str(cfg))
    token = _config_var.set(None)
    cwd = os.getcwd()
    try:
        yield
    finally:
        _config_var.reset(token)
        os.chdir(cwd)


def _saved(logdir: Path) -> dict:
    return tomllib.loads((logdir / "config.toml").read_text()).get("chat", {})


def _start(tmp_path: Path, model: str, **kwargs) -> tuple[Path, Path]:
    ws = tmp_path / "ws"
    ws.mkdir(exist_ok=True)
    logdir = tmp_path / "logs" / "conv"
    logdir.mkdir(parents=True, exist_ok=True)
    setup_config_from_cli(workspace=ws, logdir=logdir, model=model, **kwargs)
    return ws, logdir


def test_resume_with_different_model_uses_new_model_default(tmp_path):
    ws, logdir = _start(tmp_path, ANTHROPIC)
    assert _saved(logdir)["tool_format"] == "markdown"

    cfg = setup_config_from_cli(workspace=ws, logdir=logdir, model=OPENAI)
    assert cfg.chat is not None
    assert cfg.chat.model == OPENAI
    assert cfg.chat.tool_format == "tool"
    # Persisted like /model, so the next resume without -m keeps "tool".
    assert _saved(logdir)["tool_format"] == "tool"

    again = setup_config_from_cli(workspace=ws, logdir=logdir)
    assert again.chat is not None and again.chat.tool_format == "tool"


def test_resume_switching_to_model_without_default_keeps_saved_format(tmp_path):
    # /model: new_tool_format = default_tool_format or current_tool_format.
    ws, logdir = _start(tmp_path, OPENAI)
    assert _saved(logdir)["tool_format"] == "tool"
    cfg = setup_config_from_cli(workspace=ws, logdir=logdir, model=ANTHROPIC)
    assert cfg.chat is not None and cfg.chat.tool_format == "tool"


def test_resume_with_same_model_keeps_saved_format(tmp_path):
    ws, logdir = _start(tmp_path, ANTHROPIC)
    # Saved format deliberately differs from the model's default.
    saved = ChatConfig.from_logdir(logdir)
    saved.tool_format = "xml"
    saved.save()
    cfg = setup_config_from_cli(workspace=ws, logdir=logdir, model=ANTHROPIC)
    assert cfg.chat is not None and cfg.chat.tool_format == "xml"
    assert _saved(logdir)["tool_format"] == "xml"


def test_resume_without_model_flag_keeps_saved_format(tmp_path):
    ws, logdir = _start(tmp_path, ANTHROPIC)
    saved = ChatConfig.from_logdir(logdir)
    saved.tool_format = "xml"
    saved.save()
    cfg = setup_config_from_cli(workspace=ws, logdir=logdir)
    assert cfg.chat is not None and cfg.chat.tool_format == "xml"
    assert cfg.chat.model == ANTHROPIC


def test_explicit_tool_format_wins_over_model_switch(tmp_path):
    ws, logdir = _start(tmp_path, ANTHROPIC)
    cfg = setup_config_from_cli(
        workspace=ws, logdir=logdir, model=OPENAI, tool_format="xml"
    )
    assert cfg.chat is not None and cfg.chat.tool_format == "xml"


def test_tool_format_env_wins_over_model_switch(tmp_path, monkeypatch):
    ws, logdir = _start(tmp_path, ANTHROPIC)
    monkeypatch.setenv("TOOL_FORMAT", "xml")
    cfg = setup_config_from_cli(workspace=ws, logdir=logdir, model=OPENAI)
    assert cfg.chat is not None and cfg.chat.tool_format == "xml"


def test_chat_env_tool_format_wins_over_model_switch_without_plugin_discovery(
    tmp_path,
):
    """TUI path: ``setup_config_from_cli`` is called without ``discover_plugins``,
    so ``config.chat`` is unattached and only the resolution copy carries the
    saved chat's own ``[env].TOOL_FORMAT``."""
    ws, logdir = _start(tmp_path, ANTHROPIC)
    text = (logdir / "config.toml").read_text()
    assert "[env]\n" in text
    (logdir / "config.toml").write_text(
        text.replace("[env]\n", '[env]\nTOOL_FORMAT = "xml"\n', 1)
    )
    cfg = setup_config_from_cli(workspace=ws, logdir=logdir, model=OPENAI)
    assert cfg.chat is not None and cfg.chat.tool_format == "xml"
    assert _saved(logdir)["tool_format"] == "xml"


def test_tool_format_env_does_not_override_saved_format_without_model_switch(
    tmp_path, monkeypatch
):
    ws, logdir = _start(tmp_path, ANTHROPIC)
    monkeypatch.setenv("TOOL_FORMAT", "xml")
    cfg = setup_config_from_cli(workspace=ws, logdir=logdir)
    assert cfg.chat is not None and cfg.chat.tool_format == "markdown"


def test_new_conversation_is_not_flagged_as_model_switch(tmp_path):
    ws = tmp_path / "ws"
    ws.mkdir()
    logdir = tmp_path / "logs" / "new"
    cfg = setup_config_from_cli(workspace=ws, logdir=logdir, model=OPENAI)
    assert cfg.chat is not None and cfg.chat.tool_format == "tool"
    # A new conversation has nothing to replace: no -m resume is recorded.
    assert cfg._cli_resume_model_changed is None


def test_resume_model_flag_distinguishes_switch_alias_and_absent_model(tmp_path):
    ws, logdir = _start(tmp_path, ANTHROPIC)
    assert (
        setup_config_from_cli(workspace=ws, logdir=logdir)._cli_resume_model_changed
        is None
    )
    same = setup_config_from_cli(workspace=ws, logdir=logdir, model=ANTHROPIC)
    assert same._cli_resume_model_changed is False
    other = setup_config_from_cli(workspace=ws, logdir=logdir, model=OPENAI)
    assert other._cli_resume_model_changed is True


def test_resume_with_alias_of_saved_model_keeps_explicit_saved_format(tmp_path):
    # An alias spelling of the saved model is not a switch, so an explicitly
    # chosen non-default format must survive (it would reset to "tool" if the
    # raw strings were compared).
    ws, logdir = _start(tmp_path, OPENAI)
    saved = ChatConfig.from_logdir(logdir)
    saved.tool_format = "markdown"
    saved.save()
    cfg = setup_config_from_cli(workspace=ws, logdir=logdir, model="gpt-4o")
    assert cfg._cli_resume_model_changed is False
    assert cfg.chat is not None and cfg.chat.tool_format == "markdown"


# --- replacement system prompt on resume (end to end through the CLI) ---


def _run_cli(
    tmp_path: Path,
    *args: str,
    extra_env: dict[str, str] | None = None,
    tools: str | None = "save,read",
    interactive: bool = False,
) -> subprocess.CompletedProcess[str]:
    workspace = tmp_path / "ws"
    workspace.mkdir(exist_ok=True)
    env = {
        **os.environ,
        "HOME": str(tmp_path / "home"),
        "XDG_DATA_HOME": str(tmp_path / "data"),
        "XDG_CONFIG_HOME": str(tmp_path / "config"),
        "XDG_STATE_HOME": str(tmp_path / "state"),
        "GPTME_LOGS_HOME": str(tmp_path / "logs"),
    }
    for k in (
        "MODEL",
        "TOOL_FORMAT",
        "TOOL_ALLOWLIST",
        "AGENT_PROFILE",
        "NO_WORKSPACE",
        "CONTEXT",
    ):
        env.pop(f"GPTME_{k}", None)
        env.pop(k, None)
    env.update(extra_env or {})
    with contextlib.ExitStack() as stack:
        stdin = subprocess.DEVNULL
        if interactive:
            import pty

            master, slave = pty.openpty()
            stack.callback(os.close, master)
            stack.callback(os.close, slave)
            stdin = slave
            # The CLI otherwise disables interaction in all pytest children.
            env.pop("PYTEST_CURRENT_TEST", None)
        return subprocess.run(
            [
                sys.executable,
                "-m",
                "gptme",
                *([] if interactive else ["-n"]),
                "-w",
                str(workspace),
                *(["--tools", tools] if tools else []),
                "--name",
                "resume-fmt",
                *args,
                *(["-", "/exit"] if interactive else []),
            ],
            env=env,
            stdin=stdin,
            capture_output=True,
            text=True,
            check=False,
            timeout=120,
        )


def _log_rows(tmp_path: Path) -> list[dict]:
    path = tmp_path / "logs" / "resume-fmt" / "conversation.jsonl"
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def _generations(rows: list[dict]) -> list[str]:
    gens: list[str] = []
    for row in rows:
        gen = (row.get("metadata") or {}).get("prompt_generation")
        if gen and gen not in gens:
            gens.append(gen)
    return gens


def test_cli_resume_with_different_model_appends_replacement_prompt(tmp_path):
    # Offline mock models: both default to markdown, but the model differs, and
    # /model appends a replacement prompt on any model switch.
    first = _run_cli(tmp_path, "-m", "mock/echo", "hi")
    assert first.returncode == 0, first.stderr
    before = _log_rows(tmp_path)
    assert _generations(before) == []

    second = _run_cli(tmp_path, "-m", "mock/static", "hi again")
    assert second.returncode == 0, second.stderr
    rows = _log_rows(tmp_path)
    gens = _generations(rows)
    assert len(gens) == 1, second.stderr
    replacement = [
        r for r in rows if (r.get("metadata") or {}).get("prompt_generation") == gens[0]
    ]
    assert all(r["role"] == "system" for r in replacement)
    # The replacement is appended after the existing history, not prepended.
    assert rows.index(replacement[0]) >= len(before)
    # The replacement names the new model.
    text = "\n".join(r["content"] for r in replacement)
    assert "mock/static" in text

    # Resuming again with the same (now saved) model appends nothing new.
    third = _run_cli(tmp_path, "-m", "mock/static", "once more")
    assert third.returncode == 0, third.stderr
    assert _generations(_log_rows(tmp_path)) == gens


def test_cli_resume_retry_after_failed_startup_still_appends_replacement(tmp_path):
    # Startup saved the new model to config.toml, then failed before the
    # replacement prompt was appended. Retrying the same command must not see
    # "model == saved model" and skip the replacement.
    first = _run_cli(tmp_path, "-m", "mock/echo", "hi")
    assert first.returncode == 0, first.stderr
    config_path = tmp_path / "logs" / "resume-fmt" / "config.toml"
    config_path.write_text(config_path.read_text().replace("mock/echo", "mock/static"))
    assert _generations(_log_rows(tmp_path)) == []

    retry = _run_cli(tmp_path, "-m", "mock/static", "hi again")
    assert retry.returncode == 0, retry.stderr
    rows = _log_rows(tmp_path)
    assert len(_generations(rows)) == 1, retry.stderr


def test_cli_resume_with_unchanged_model_keeps_prompt(tmp_path):
    first = _run_cli(tmp_path, "-m", "mock/echo", "hi")
    assert first.returncode == 0, first.stderr
    before = _log_rows(tmp_path)

    for args in (["-m", "mock/echo"], []):
        res = _run_cli(tmp_path, *args, "again")
        assert res.returncode == 0, res.stderr
        rows = _log_rows(tmp_path)
        assert _generations(rows) == []
        assert [r for r in rows if r["role"] == "system"] == [
            r for r in before if r["role"] == "system"
        ]


@pytest.mark.slow
@pytest.mark.parametrize("var", ["MODEL", "GPTME_MODEL"])
def test_cli_resume_keeps_saved_model_over_env_model(tmp_path, var):
    first = _run_cli(tmp_path, "-m", "mock/echo", "hi")
    assert first.returncode == 0, first.stderr
    logdir = tmp_path / "logs" / "resume-fmt"

    second = _run_cli(tmp_path, "again", extra_env={var: "mock/static"})
    assert second.returncode == 0, second.stderr
    assert _saved(logdir)["model"] == "mock/echo"
    assert _generations(_log_rows(tmp_path)) == []

    # -m still switches, whatever the variable says.
    third = _run_cli(
        tmp_path, "-m", "mock/static", "once more", extra_env={var: "mock/echo"}
    )
    assert third.returncode == 0, third.stderr
    assert _saved(logdir)["model"] == "mock/static"


@pytest.mark.slow
@pytest.mark.parametrize("var", ["MODEL", "GPTME_MODEL"])
def test_cli_new_conversation_uses_env_model(tmp_path, var):
    res = _run_cli(tmp_path, "hi", extra_env={var: "mock/echo"})
    assert res.returncode == 0, res.stderr
    assert _saved(tmp_path / "logs" / "resume-fmt")["model"] == "mock/echo"


@pytest.mark.parametrize("var", ["TOOL_FORMAT", "GPTME_TOOL_FORMAT"])
def test_cli_env_tool_format_is_for_new_conversations(tmp_path, var):
    logdir = tmp_path / "logs" / "resume-fmt"
    first = _run_cli(tmp_path, "-m", "mock/echo", "hi", extra_env={var: "xml"})
    assert first.returncode == 0, first.stderr
    assert _saved(logdir)["tool_format"] == "xml"

    second = _run_cli(tmp_path, "again", extra_env={var: "tool"})
    assert second.returncode == 0, second.stderr
    assert _saved(logdir)["tool_format"] == "xml"
    # The model isn't told to use another format either.
    assert _generations(_log_rows(tmp_path)) == []

    # --tool-format still switches, whatever the variable says.
    third = _run_cli(
        tmp_path, "--tool-format", "tool", "more", extra_env={var: "markdown"}
    )
    assert third.returncode == 0, third.stderr
    assert _saved(logdir)["tool_format"] == "tool"


@pytest.mark.parametrize(
    ("env", "flags"),
    [
        ({"GPTME_TOOL_ALLOWLIST": "read"}, ["--tools", "read"]),
        ({"GPTME_AGENT_PROFILE": "explorer"}, ["--agent-profile", "explorer"]),
    ],
    ids=["allowlist", "profile"],
)
def test_cli_env_tools_limit_one_resume_only(tmp_path, env, flags):
    call = "run:\n```shell\necho ran > ran.txt\n```"
    ran = tmp_path / "ws" / "ran.txt"
    logdir = tmp_path / "logs" / "resume-fmt"

    def run(*args, **kwargs):
        res = _run_cli(tmp_path, *args, **kwargs)
        assert res.returncode == 0, res.stderr
        return _saved(logdir).get("tools")

    saved = run("-m", "mock/echo", "hi", tools=None)
    # The variable limits this run: the echoed shell call isn't executed. The
    # conversation's own tools stay.
    assert run(call, extra_env=env, tools=None) == saved
    assert not ran.exists()
    assert run(call, tools=None) == saved
    assert ran.exists()

    # The flag still changes them for good.
    changed = run(*flags, "more", tools=None)
    assert "read" in changed
    assert "shell" not in changed


@pytest.mark.slow
@pytest.mark.parametrize(
    ("profile_tools", "tools", "read_only", "expected"),
    [
        ([], None, False, set()),
        ([], "+", False, set()),
        ([], "-", False, set()),
        ([], "+read", False, {"read"}),
        ([], "none", False, set()),
        (["read"], "+", False, {"read"}),
        (["read"], "-", False, {"read"}),
        (["read"], "-read", False, set()),
        (["read"], "-complete", False, {"read"}),
        (["read-only"], "+", False, {"read"}),
        (["read-only"], "-", False, {"read"}),
        (["read-only"], "+todo", False, {"read", "todo"}),
        (["read-only"], "-read", False, set()),
        ([], "+shell", True, set()),
        (["read-only"], "+shell", True, {"read"}),
    ],
)
def test_cli_profile_file_relative_tools_survive_restart(
    tmp_path: Path,
    profile_tools: list[str],
    tools: str | None,
    read_only: bool,
    expected: set[str],
) -> None:
    """Parse a real profile, run the CLI, and restart from its saved selection."""
    profiles = tmp_path / "config" / "gptme" / "profiles"
    profiles.mkdir(parents=True)
    (profiles / "custom.toml").write_text(
        'name = "custom"\ndescription = "CLI regression"\n'
        f"tools = {json.dumps(profile_tools)}\n"
        f"[behavior]\nread_only = {str(read_only).lower()}\n"
    )
    # The mock model echoes this tool call. Neither a no-tools selection nor a
    # read-only profile may run it, even after restarting the conversation.
    prompt = "run:\n```shell\necho ran > ran.txt\n```"
    first = _run_cli(
        tmp_path, "-m", "mock/echo", "--agent-profile", "custom", prompt, tools=tools
    )
    if tools == "-":
        # Unlike a bare '+', Click rejects '-' before resolving any profile.
        assert first.returncode == 2, first.stderr
        assert "invalid choice: -" in first.stderr
        assert not (tmp_path / "logs" / "resume-fmt").exists()
        return
    assert first.returncode == 0, first.stderr
    logdir = tmp_path / "logs" / "resume-fmt"
    saved = _saved(logdir)
    assert saved["agent_profile"] == "custom"
    # Persist the requested boundary, before mode adjustments or read-only
    # filtering. A bare sign retains the profile's preset provenance.
    expected_saved = (
        {"read-only"}
        if profile_tools == ["read-only"] and tools in ("+", "-")
        else expected | ({"shell"} if tools == "+shell" else set())
    )
    assert set(saved["tools"]) == expected_saved
    system = "\n".join(
        r["content"] for r in _log_rows(tmp_path) if r["role"] == "system"
    )
    for tool in ("read", "todo", "shell", "save"):
        assert (f"## {tool}\n" in system) == (tool in expected)
    assert not (tmp_path / "ws" / "ran.txt").exists()

    resumed = _run_cli(tmp_path, prompt, tools=None)
    assert resumed.returncode == 0, resumed.stderr
    assert _saved(logdir)["tools"] == saved["tools"]
    assert not (tmp_path / "ws" / "ran.txt").exists()


@pytest.mark.slow
@pytest.mark.parametrize(
    ("profile_tools", "tools"),
    [
        (["read", "r*"], "-read"),
        (["read", "[r]ead"], "-read"),
        (["read", "hint:read-only"], "-read"),
        (["+read", "+r*"], "-read"),
        (["-read"], "+r*"),
    ],
)
def test_cli_profile_rejects_overlapping_exclusion_before_startup(
    tmp_path: Path, profile_tools: list[str], tools: str
) -> None:
    """An unappliable subtraction must fail before starting a conversation."""
    profiles = tmp_path / "config" / "gptme" / "profiles"
    profiles.mkdir(parents=True)
    (profiles / "custom.toml").write_text(
        'name = "custom"\ndescription = "Exclusion regression"\n'
        f"tools = {json.dumps(profile_tools)}\n"
    )
    result = _run_cli(
        tmp_path, "-m", "mock/echo", "--agent-profile", "custom", "hi", tools=tools
    )
    assert result.returncode == 2, result.stderr
    assert "Cannot exclude read" in result.stderr
    assert "selector" in result.stderr
    assert not (tmp_path / "logs" / "resume-fmt").exists()


@pytest.mark.slow
@pytest.mark.parametrize(
    "tools", [None, "+", "+chats", "+watch", "-shell", "-complete"]
)
def test_cli_profile_without_tools_keeps_default_relative_selection(
    tmp_path: Path, tools: str | None
) -> None:
    """An omitted tools key uses the same relative selection as no profile."""
    profiles = tmp_path / "profile" / "config" / "gptme" / "profiles"
    profiles.mkdir(parents=True)
    (profiles / "custom.toml").write_text(
        'name = "custom"\ndescription = "Prompt-only profile"\n'
        'system_prompt = "Keep answers short."\n'
    )
    baseline = tmp_path / "baseline"
    baseline.mkdir()
    selections = []
    for root, args in (
        (baseline, []),
        (tmp_path / "profile", ["--agent-profile", "custom"]),
    ):
        first = _run_cli(root, "-m", "mock/echo", *args, "hi", tools=tools)
        assert first.returncode == 0, first.stderr
        logdir = root / "logs" / "resume-fmt"
        saved = _saved(logdir)
        selections.append(saved.get("tools"))
        if args:
            assert saved["agent_profile"] == "custom"
        system = "\n".join(
            row["content"] for row in _log_rows(root) if row["role"] == "system"
        )
        assert "## chats\n" in system
        assert ("## watch\n" in system) == (tools == "+watch")
        assert ("## shell\n" in system) == (tools != "-shell")
        assert ("## complete\n" in system) == (tools != "-complete")
        # Execute the affected tool path again after restart without re-supplying
        # either the profile or --tools, rather than only inspecting config.
        call = "run:\n```shell\necho ran > ran.txt\n```"
        resumed = _run_cli(root, call, tools=None)
        assert resumed.returncode == 0, resumed.stderr
        assert _saved(logdir).get("tools") == saved.get("tools")
        assert (root / "ws" / "ran.txt").exists() == (tools != "-shell")
    assert selections[0] == selections[1]
    if tools and tools != "+":
        assert selections[1] == [tools]


@pytest.mark.slow
def test_cli_saved_profile_relative_override_keeps_default_base(tmp_path: Path) -> None:
    """Without a repeated profile flag, --tools retains its default-based contract."""
    profiles = tmp_path / "config" / "gptme" / "profiles"
    profiles.mkdir(parents=True)
    (profiles / "custom.toml").write_text(
        'name = "custom"\ndescription = "Resume contract"\ntools = ["read"]\n'
    )
    first = _run_cli(
        tmp_path, "-m", "mock/echo", "--agent-profile", "custom", "hi", tools=None
    )
    assert first.returncode == 0, first.stderr
    logdir = tmp_path / "logs" / "resume-fmt"
    assert _saved(logdir)["tools"] == ["read"]
    resumed = _run_cli(tmp_path, "again", tools="+todo")
    assert resumed.returncode == 0, resumed.stderr
    assert _saved(logdir)["tools"] == ["+todo"]
    assert _saved(logdir)["agent_profile"] == "custom"


def test_cli_tools_added_to_an_env_profile_are_for_one_resume(tmp_path):
    """The profile from the variable is not saved, so neither are its tools."""
    logdir = tmp_path / "logs" / "resume-fmt"
    first = _run_cli(tmp_path, "-m", "mock/echo", "hi", tools="-browser")
    assert first.returncode == 0, first.stderr
    saved = _saved(logdir)["tools"]

    call = "run:\n```shell\necho ran > ran.txt\n```"
    env = {"GPTME_AGENT_PROFILE": "explorer"}
    second = _run_cli(tmp_path, call, extra_env=env, tools="+todo")
    assert second.returncode == 0, second.stderr
    assert not (tmp_path / "ws" / "ran.txt").exists()
    assert _saved(logdir)["tools"] == saved

    # With the flag, the profile and its tools become the conversation's own.
    third = _run_cli(tmp_path, "--agent-profile", "explorer", "more", tools="+todo")
    assert third.returncode == 0, third.stderr
    assert {"read", "chats", "todo"} <= set(_saved(logdir)["tools"])


def test_cli_env_relative_tools_do_not_replace_a_saved_relative_selection(tmp_path):
    """GPTME_TOOL_ALLOWLIST=+x limits one resume; the saved ``-x`` stays as written."""
    logdir = tmp_path / "logs" / "resume-fmt"
    first = _run_cli(tmp_path, "-m", "mock/echo", "hi", tools="-browser")
    assert first.returncode == 0, first.stderr
    saved = _saved(logdir)["tools"]
    assert saved == ["-browser"]

    second = _run_cli(
        tmp_path, "again", extra_env={"GPTME_TOOL_ALLOWLIST": "+read"}, tools=None
    )
    assert second.returncode == 0, second.stderr
    assert _saved(logdir)["tools"] == saved


def test_cli_env_profile_prompt_is_for_one_resume_only(tmp_path):
    """The profile's instructions from GPTME_AGENT_PROFILE are saved with the
    run's scope, so a later run does not send them; --agent-profile is for good."""

    def profile_rows():
        return [
            r
            for r in _log_rows(tmp_path)
            if str(r.get("content", "")).startswith("# Agent Profile: explorer")
        ]

    first = _run_cli(tmp_path, "-m", "mock/echo", "hi")
    assert first.returncode == 0, first.stderr
    second = _run_cli(tmp_path, "two", extra_env={"GPTME_AGENT_PROFILE": "explorer"})
    assert second.returncode == 0, second.stderr
    (row,) = profile_rows()
    assert row["metadata"]["run_scope"]

    third = _run_cli(tmp_path, "three", "--agent-profile", "explorer")
    assert third.returncode == 0, third.stderr
    assert "run_scope" not in profile_rows()[-1]["metadata"]


def test_cli_plain_tool_allowlist_is_still_saved_on_resume(tmp_path):
    """TOOL_ALLOWLIST, unlike GPTME_TOOL_ALLOWLIST, fills in unset saved tools."""
    logdir = tmp_path / "logs" / "resume-fmt"
    first = _run_cli(tmp_path, "-m", "mock/echo", "hi", tools=None)
    assert first.returncode == 0, first.stderr
    assert _saved(logdir).get("tools") is None

    env = {"TOOL_ALLOWLIST": "read"}
    second = _run_cli(tmp_path, "again", extra_env=env, tools=None)
    assert second.returncode == 0, second.stderr
    assert _saved(logdir)["tools"] == ["read"]


# --- replacement prompt arguments and resume-only recognition ---


def _stamped_log(model: str, tool_format: str):
    from gptme.message import Message

    return [
        Message(
            "system",
            "startup",
            pinned=True,
            hide=True,
            metadata={"prompt_model": model, "prompt_tool_format": tool_format},
        )
    ]


@pytest.mark.parametrize("reload_during_init", [False, True])
def test_replacement_uses_this_runs_prompt_choices_and_mode(
    tmp_path, monkeypatch, reload_during_init
):
    import gptme.commands.llm as llm_module
    from gptme.commands.resume_prompt import (
        ResumePromptArgs,
        append_cli_resume_prompt,
        context_selection,
    )

    ws, logdir = _start(tmp_path, ANTHROPIC)
    # -n resume of a conversation: this run is headless, the saved one was not.
    cfg = setup_config_from_cli(
        workspace=ws, logdir=logdir, model=OPENAI, interactive=False
    )
    assert cfg.chat is not None
    assert _saved(logdir).get("interactive", True) is True
    cfg._cli_resume_prompt = ResumePromptArgs(
        "custom-system", *context_selection(("a.md,b.md",), False)
    )
    if reload_during_init:
        reload_config()
        assert get_config()._cli_resume_model_changed is True

    seen: dict = {}

    def fake_replacement(chat_config, **kwargs):
        seen["interactive"] = chat_config.interactive
        seen.update(kwargs)
        return []

    monkeypatch.setattr(llm_module, "_replacement_prompt", fake_replacement)

    class Manager:
        log = _stamped_log(ANTHROPIC, "markdown")

        def append(self, msg):
            raise AssertionError("fake replacement returns no messages")

    append_cli_resume_prompt(Manager(), model=OPENAI, tool_format="tool")
    assert seen["interactive"] is False
    assert seen["system_prompt"] == "custom-system"
    assert seen["context_mode"] == "selective"
    assert seen["context_include"] == ["a.md", "b.md"]
    assert seen["tool_format"] == "tool"


def test_tui_resume_writes_prompt_to_reloaded_config(tmp_path, monkeypatch):
    pytest.importorskip("textual")
    from click.testing import CliRunner

    from gptme.commands.resume_prompt import ResumePromptArgs
    from gptme.tui import main as tui
    from gptme.tui.app import GptmeApp

    ws, logdir = _start(tmp_path, ANTHROPIC)
    (logdir / "conversation.jsonl").write_text('{"role":"user","content":"hello"}\n')
    monkeypatch.setattr(tui, "get_logs_dir", lambda: logdir.parent)
    monkeypatch.setattr(tui, "init", lambda *args, **kwargs: reload_config())
    monkeypatch.setattr(tui, "set_output_format", lambda *args: None)
    monkeypatch.setattr(tui, "init_logging", lambda *args: None)
    monkeypatch.setattr(GptmeApp, "run", lambda self: None)
    # Skip session-end cleanup: it installs process-wide SIGINT handlers and a
    # shutdown hook that would leak into the rest of the pytest run.
    monkeypatch.setattr(tui, "_quiet_sigint_during_shutdown", contextlib.nullcontext)
    monkeypatch.setattr(tui, "_finish_session", lambda *args: None)
    used = []
    monkeypatch.setattr(
        tui,
        "append_cli_resume_prompt",
        lambda *a, **kw: used.append(get_config()._cli_resume_prompt),
    )

    result = CliRunner().invoke(
        tui.main, ["--name", logdir.name, "--workspace", str(ws), "-m", OPENAI]
    )
    assert result.exit_code == 0, result.exception
    assert used == [ResumePromptArgs()]


def test_context_selection_matches_cli_flags():
    from gptme.commands.resume_prompt import context_selection

    assert context_selection((), False) == (None, None)
    assert context_selection((), True) == ("selective", [])
    assert context_selection(("a,b", "c"), False) == ("selective", ["a", "b", "c"])


def test_no_replacement_when_stamped_prompt_already_matches(tmp_path, monkeypatch):
    import gptme.commands.llm as llm_module
    from gptme.commands.resume_prompt import (
        ResumePromptArgs,
        append_cli_resume_prompt,
    )

    ws, logdir = _start(tmp_path, ANTHROPIC)
    cfg = setup_config_from_cli(workspace=ws, logdir=logdir, model=OPENAI)
    cfg._cli_resume_prompt = ResumePromptArgs()

    def boom(*args, **kwargs):
        raise AssertionError("prompt already targets the requested model/format")

    monkeypatch.setattr(llm_module, "_replacement_prompt", boom)

    class Manager:
        log = _stamped_log(OPENAI, "tool")

    append_cli_resume_prompt(Manager(), model=OPENAI, tool_format="tool")


def test_trailing_replacement_prompt_does_not_decide_whether_to_prompt():
    from gptme.chat import _should_prompt_for_input
    from gptme.logmanager import Log
    from gptme.message import Message

    def replacement():
        return Message(
            "system",
            "replacement",
            hide=True,
            pinned=True,
            metadata={"prompt_generation": "g1"},
        )

    startup = Message("system", "startup", hide=True, pinned=True)
    # Unanswered user turn: crash recovery must still auto-generate.
    unanswered = Log([startup, Message("user", "do it"), replacement()])
    assert _should_prompt_for_input(unanswered) is False
    # Interrupted turn (trailing tool result): still auto-continues.
    tool_result = Message("system", "result", call_id="c1")
    interrupted = Log(
        [
            startup,
            Message("user", "do it"),
            Message("assistant", "x"),
            tool_result,
            replacement(),
        ]
    )
    assert _should_prompt_for_input(interrupted) is False
    # Completed assistant turn: ask for input, no unsolicited generation.
    completed = Log(
        [startup, Message("user", "hi"), Message("assistant", "hello"), replacement()]
    )
    assert _should_prompt_for_input(completed) is True


def _replacement_text(tmp_path: Path) -> str:
    rows = _log_rows(tmp_path)
    gens = _generations(rows)
    assert len(gens) == 1
    return "\n".join(
        r["content"]
        for r in rows
        if (r.get("metadata") or {}).get("prompt_generation") == gens[0]
    )


@pytest.mark.slow
def test_model_switch_keeps_the_base_prompt_next_to_the_servers_added_one(tmp_path):
    # The server adds the conversation's system_prompt to the gptme prompt as an
    # unpinned message. A model switch must keep both, and send the text once.
    first = _run_cli(tmp_path, "-m", "mock/echo", "hi")
    assert first.returncode == 0, first.stderr
    conversation = tmp_path / "logs" / "resume-fmt"
    config_path = conversation / "config.toml"
    config_path.write_text(
        config_path.read_text().replace(
            "[chat]", '[chat]\nsystem_prompt = "Always answer in French."', 1
        )
    )
    log = conversation / "conversation.jsonl"
    rows = _log_rows(tmp_path)
    at = next(i for i, row in enumerate(rows) if row["role"] == "user")
    added = {"role": "system", "content": "Always answer in French."}
    rows.insert(at, {**added, "timestamp": rows[at]["timestamp"]})
    log.write_text("".join(json.dumps(row) + "\n" for row in rows))

    for switch in (
        ["-m", "mock/static"],
        ["/tools load shell", "-"],
        ["/model mock/echo", "-"],
    ):
        switched = _run_cli(tmp_path, *switch, "again")
        assert switched.returncode == 0, switched.stderr
        context = _provider_context(tmp_path)
        assert "You are gptme" in context
        assert context.count("Always answer in French.") == 1
        # Check the stored log too, not only the active provider generation.
        assert (
            sum(
                row["role"] == "system" and row["content"] == added["content"]
                for row in _log_rows(tmp_path)
            )
            == 1
        )
        if switch[0] == "/tools load shell":
            assert "shell" in _saved(conversation)["tools"]
        elif switch[0] == "/model mock/echo":
            assert _saved(conversation)["model"] == "mock/echo"


@pytest.mark.slow
def test_model_switch_keeps_explicit_system_equal_to_server_text(tmp_path):
    first = _run_cli(tmp_path, "-m", "mock/echo", "hi")
    assert first.returncode == 0, first.stderr
    config = tmp_path / "logs" / "resume-fmt" / "config.toml"
    config.write_text(
        config.read_text().replace(
            "[chat]", '[chat]\nsystem_prompt = "Always answer in French."', 1
        )
    )
    explicit = _run_cli(
        tmp_path, "-m", "mock/static", "--system", "Always answer in French.", "again"
    )
    assert explicit.returncode == 0, explicit.stderr
    assert "You are gptme" not in _provider_context(tmp_path)
    assert _provider_context(tmp_path).count("Always answer in French.") == 1

    switched = _run_cli(tmp_path, "/model mock/echo", "-", "more")
    assert switched.returncode == 0, switched.stderr
    # The equal text is still an explicit CLI replacement, not a legacy server
    # prompt incorrectly stamped as --system by an older replacement function.
    assert "You are gptme" not in _provider_context(tmp_path)
    assert _provider_context(tmp_path).count("Always answer in French.") == 1


@pytest.mark.parametrize("source", [None, "cli"])
def test_saved_prompt_args_distinguishes_legacy_server_text(source):
    from gptme.commands.resume_prompt import ResumePromptArgs, saved_prompt_args
    from gptme.message import Message

    text = "Always answer in French."
    args = {
        "system_prompt": text,
        "context_mode": "selective",
        "context_include": [],
    }
    if source:
        args["source"] = source
    message = Message("system", text, metadata={"prompt_args": args})
    assert saved_prompt_args([message], chat_system_prompt=text) == ResumePromptArgs(
        text if source else None, "selective", []
    )


@pytest.mark.parametrize(
    ("stamped_model", "saved_system", "replaced"),
    [
        (OPENAI, None, True),
        (OPENAI, "full-noexamples", False),
        (ANTHROPIC, "full-noexamples", True),
    ],
)
def test_explicit_full_noexamples_takes_effect_without_a_warning(
    tmp_path, monkeypatch, caplog, stamped_model, saved_system, replaced
):
    import gptme.commands.llm as llm_module
    from gptme.commands.resume_prompt import (
        ResumePromptArgs,
        append_cli_resume_prompt,
        stamp_prompt_args,
    )

    ws, logdir = _start(tmp_path, ANTHROPIC)
    cfg = setup_config_from_cli(workspace=ws, logdir=logdir, model=OPENAI)
    cfg._cli_resume_prompt = ResumePromptArgs("full-noexamples")
    calls = []

    def replacement_prompt(*args, **kwargs):
        calls.append(kwargs)
        return []

    monkeypatch.setattr(llm_module, "_replacement_prompt", replacement_prompt)

    class Manager:
        log = stamp_prompt_args(
            _stamped_log(stamped_model, "tool"), ResumePromptArgs(saved_system)
        )

    append_cli_resume_prompt(Manager(), model=OPENAI, tool_format="tool")
    assert "has no effect" not in caplog.text
    assert len(calls) == (1 if replaced else 0)
    if replaced:
        assert calls[0]["system_prompt"] == "full-noexamples"
    # A nested chat() in this process must not apply it again.
    assert get_config()._cli_resume_prompt is None


def test_full_noexamples_from_gptme_toml_warns_when_the_prompt_is_kept(
    tmp_path, caplog
):
    from gptme.commands.resume_prompt import (
        ResumePromptArgs,
        append_cli_resume_prompt,
    )
    from gptme.config import ProjectConfig

    ws, logdir = _start(tmp_path, ANTHROPIC)
    cfg = setup_config_from_cli(workspace=ws, logdir=logdir, model=OPENAI)
    # main() sets GPTME_NO_EXAMPLES for this too, though no --system was given.
    cfg.project = ProjectConfig(system="full-noexamples")
    cfg._cli_resume_prompt = ResumePromptArgs()

    class Manager:
        log = _stamped_log(ANTHROPIC, "tool")

    append_cli_resume_prompt(Manager(), model=ANTHROPIC, tool_format="tool")
    assert "full-noexamples has no effect" in caplog.text


def test_cli_resume_without_model_flag_catches_up_after_failed_startup(tmp_path):
    # A failed `-m` start leaves config.toml on the new model with the old
    # prompt in the log. The printed resume hint carries no -m, and must still
    # replace the stale prompt.
    first = _run_cli(tmp_path, "-m", "mock/echo", "hi")
    assert first.returncode == 0, first.stderr
    config_path = tmp_path / "logs" / "resume-fmt" / "config.toml"
    config_path.write_text(config_path.read_text().replace("mock/echo", "mock/static"))
    assert _generations(_log_rows(tmp_path)) == []

    hint = _run_cli(tmp_path, "hi again")
    assert hint.returncode == 0, hint.stderr
    assert "mock/static" in _replacement_text(tmp_path)

    # And it is a one-off: the next plain resume appends nothing further.
    again = _run_cli(tmp_path, "once more")
    assert again.returncode == 0, again.stderr
    assert len(_generations(_log_rows(tmp_path))) == 1


def _newest_prompt_is_marked_no_workspace(tmp_path: Path) -> bool:
    prompts = [
        row["metadata"]
        for row in _log_rows(tmp_path)
        if (row.get("metadata") or {}).get("prompt_tool_format")
    ]
    return prompts[-1].get("no_workspace", False)


def _provider_context(tmp_path: Path) -> str:
    """What the model sees: the log with superseded prompt generations dropped."""
    from gptme.logmanager import Log, prepare_messages

    path = tmp_path / "logs" / "resume-fmt" / "conversation.jsonl"
    return "\n".join(m.content for m in prepare_messages(Log.read_jsonl(path).messages))


@pytest.mark.parametrize("switch", [["-m", "mock/static"], ["/model mock/static", "-"]])
def test_model_switch_keeps_explicit_prompt_choices(tmp_path, switch):
    ws = tmp_path / "ws"
    ws.mkdir()
    (ws / "AGENTS.md").write_text("WORKSPACE-MARKER\n")
    choices = ["--no-workspace", "--system", "CUSTOM-MARKER be brief"]
    first = _run_cli(tmp_path, *choices, "-m", "mock/echo", "hi")
    assert first.returncode == 0, first.stderr

    second = _run_cli(tmp_path, *switch, "again")
    assert second.returncode == 0, second.stderr
    assert len(_generations(_log_rows(tmp_path))) == 1
    assert _newest_prompt_is_marked_no_workspace(tmp_path)
    context = _provider_context(tmp_path)
    assert "CUSTOM-MARKER" in context
    assert "WORKSPACE-MARKER" not in context

    # The replacement carries the choices on to the next switch.
    third = _run_cli(tmp_path, "-m", "mock/echo", "back")
    assert third.returncode == 0, third.stderr
    assert len(_generations(_log_rows(tmp_path))) == 2
    context = _provider_context(tmp_path)
    assert "CUSTOM-MARKER" in context
    assert "WORKSPACE-MARKER" not in context


def test_system_flag_on_a_resume_replaces_the_prompt_once(tmp_path):
    ws = tmp_path / "ws"
    ws.mkdir()
    (ws / "AGENTS.md").write_text("WORKSPACE-MARKER\n")
    first = _run_cli(tmp_path, "--no-workspace", "-m", "mock/echo", "hi")
    assert first.returncode == 0, first.stderr
    assert "You are gptme" in _provider_context(tmp_path)

    # The environment doesn't change a resumed conversation for good.
    env = {"GPTME_PROMPT_SYSTEM": "Always answer in French."}
    res = _run_cli(tmp_path, "again", extra_env=env)
    assert res.returncode == 0, res.stderr
    assert _generations(_log_rows(tmp_path)) == []

    # No -m. The second run repeats the flag, the third leaves it out: both keep it.
    french = ["--system", "Always answer in French."]
    for args in (french, french, []):
        res = _run_cli(tmp_path, *args, "again")
        assert res.returncode == 0, res.stderr
        assert len(_generations(_log_rows(tmp_path))) == 1
        context = _provider_context(tmp_path)
        assert context.count("Always answer in French.") == 1
        assert "You are gptme" not in context
        assert "WORKSPACE-MARKER" not in context

    # And back to the default prompt.
    back = _run_cli(tmp_path, "--system", "full", "again")
    assert back.returncode == 0, back.stderr
    context = _provider_context(tmp_path)
    assert "You are gptme" in context
    assert "Always answer in French." not in context


@pytest.mark.parametrize(
    ("saved_system", "flag", "replaced"),
    [
        ("short", "short", False),
        ("short", "full", True),
        ("short", None, False),
        # Never recorded. gptme.toml says "short" now, but may not have then.
        (None, "short", True),
        (None, None, False),
    ],
)
def test_system_flag_is_compared_with_the_recorded_one(
    tmp_path, monkeypatch, saved_system, flag, replaced
):
    import gptme.commands.llm as llm_module
    from gptme.commands.resume_prompt import (
        ResumePromptArgs,
        append_cli_resume_prompt,
        stamp_prompt_args,
    )
    from gptme.config import ProjectConfig

    ws, logdir = _start(tmp_path, ANTHROPIC)
    cfg = setup_config_from_cli(workspace=ws, logdir=logdir)
    cfg.project = ProjectConfig(system="short")
    cfg._cli_resume_prompt = ResumePromptArgs(flag)
    calls = []

    def replacement_prompt(*args, **kwargs):
        calls.append(kwargs)
        return []

    monkeypatch.setattr(llm_module, "_replacement_prompt", replacement_prompt)

    class Manager:
        log = stamp_prompt_args(
            _stamped_log(ANTHROPIC, "markdown"), ResumePromptArgs(saved_system)
        )

    append_cli_resume_prompt(Manager(), model=None, tool_format="markdown")
    assert [c["system_prompt"] for c in calls] == ([flag] if replaced else [])


def test_tools_flag_on_a_resume_tells_the_model_once(tmp_path):
    first = _run_cli(tmp_path, "-m", "mock/echo", "hi", tools="read")
    assert first.returncode == 0, first.stderr
    assert "# save" not in _provider_context(tmp_path)

    # Repeating the choice, or resuming without it, adds no further prompt.
    for tools in ("read,save", "read,save", None):
        res = _run_cli(tmp_path, "again", tools=tools)
        assert res.returncode == 0, res.stderr
        assert "# save" in _provider_context(tmp_path)
        assert len(_generations(_log_rows(tmp_path))) == 1

    # These tools are for one run, so a prompt about them would stay too long.
    res = _run_cli(
        tmp_path, "again", tools="+todo", extra_env={"GPTME_AGENT_PROFILE": "explorer"}
    )
    assert res.returncode == 0, res.stderr
    assert len(_generations(_log_rows(tmp_path))) == 1

    # A profile brings its own tools, and its text is sent once.
    res = _run_cli(tmp_path, "--agent-profile", "explorer", "again", tools=None)
    assert res.returncode == 0, res.stderr
    context = _provider_context(tmp_path)
    assert "# save" not in context
    assert context.count("# Agent Profile: explorer") == 1


def test_prompt_stamped_without_a_model_is_not_stale():
    # The server stamps an empty model when none is configured.
    from gptme.commands.resume_prompt import _prompt_is_stale

    log = _stamped_log("", "markdown")
    assert not _prompt_is_stale(log, ANTHROPIC, "markdown", fallback=True)
    assert _prompt_is_stale(log, ANTHROPIC, "tool", fallback=False)


@pytest.mark.parametrize("reload_during_init", [False, True])
def test_unstamped_log_keeps_its_prompt_unless_the_format_changed(
    tmp_path, monkeypatch, reload_during_init
):
    import gptme.commands.llm as llm_module
    from gptme.commands.resume_prompt import (
        ResumePromptArgs,
        append_cli_resume_prompt,
    )
    from gptme.message import Message

    calls: list[str] = []

    def replacement_prompt(*args, tool_format, **kwargs):
        calls.append(tool_format)
        return []

    monkeypatch.setattr(llm_module, "_replacement_prompt", replacement_prompt)

    class Manager:
        log = [Message("system", "old custom prompt", pinned=True, hide=True)]

    for new_model, tool_format, expected in (
        ("anthropic/claude-opus-4-20250514", "markdown", []),
        (OPENAI, "tool", ["tool"]),
    ):
        ws, logdir = _start(tmp_path, ANTHROPIC)
        cfg = setup_config_from_cli(workspace=ws, logdir=logdir, model=new_model)
        assert cfg.chat is not None and cfg.chat.tool_format == tool_format
        cfg._cli_resume_prompt = ResumePromptArgs()
        if reload_during_init:
            reload_config()
        append_cli_resume_prompt(Manager(), model=new_model, tool_format=tool_format)
        assert calls == expected
        (logdir / "config.toml").unlink()


@pytest.mark.parametrize(
    ("saved_model", "used"),
    [("mock/echo", "markdown"), (None, "markdown"), (OPENAI, "tool")],
)
def test_defaulted_saved_format_is_resolved_before_comparing(
    tmp_path, saved_model, used
):
    # The server saves no tool format when it used the default. That is not a
    # format change, so an unstamped prompt must not be replaced for it.
    ws, logdir = tmp_path / "ws", tmp_path / "log"
    ws.mkdir()
    logdir.mkdir()
    model_line = f'model = "{saved_model}"\n' if saved_model else ""
    (logdir / "config.toml").write_text(f"[chat]\n{model_line}")
    cfg = setup_config_from_cli(workspace=ws, logdir=logdir, model="mock/static")
    assert cfg._cli_resume_saved_format == used


@pytest.mark.parametrize("bad_model", ["openai/gpt-4o", "no-such-provider/model"])
def test_failed_model_switch_leaves_the_conversation_as_it_was(tmp_path, bad_model):
    # No key for it, or a typo: the switch never happened, so the conversation
    # stays usable, and a retry still sees a switch.
    first = _run_cli(tmp_path, "-m", "mock/echo", "hi")
    assert first.returncode == 0, first.stderr
    logdir = tmp_path / "logs" / "resume-fmt"
    # A conversation from before prompts were stamped with their format.
    rows = [{**row, "metadata": None} for row in _log_rows(tmp_path)]
    (logdir / "conversation.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in rows)
    )
    before = _saved(logdir)

    failed = _run_cli(tmp_path, "-m", bad_model, "again")
    assert failed.returncode != 0
    assert _generations(_log_rows(tmp_path)) == []
    assert _saved(logdir) == before

    if bad_model == "openai/gpt-4o":
        # The key works now as far as startup can tell; the request still fails.
        env = {"OPENAI_API_KEY": "x", "OPENAI_BASE_URL": "http://127.0.0.1:9/v1"}
        _run_cli(tmp_path, "-m", bad_model, "again", extra_env=env)
        assert len(_generations(_log_rows(tmp_path))) == 1
        assert _saved(logdir)["model"] == bad_model
        assert _saved(logdir)["tool_format"] == "tool"
    else:
        plain = _run_cli(tmp_path, "still here")
        assert plain.returncode == 0, plain.stderr


@pytest.mark.parametrize("switched_since", [False, True])
def test_undo_restores_only_our_own_unfinished_switch(tmp_path, switched_since):
    from gptme.commands.resume_prompt import undo_unfinished_model_switch

    ws, logdir = _start(tmp_path, ANTHROPIC)
    (logdir / "conversation.jsonl").write_text("{}\n")
    setup_config_from_cli(workspace=ws, logdir=logdir, model=OPENAI)
    assert (_saved(logdir)["model"], _saved(logdir)["tool_format"]) == (OPENAI, "tool")
    if switched_since:
        other = ChatConfig.from_logdir(logdir)
        other.model = "mock/echo"
        other.save()
    reload_config()  # init() may reload before it fails

    undo_unfinished_model_switch()
    assert _saved(logdir)["model"] == ("mock/echo" if switched_since else ANTHROPIC)
    if not switched_since:
        assert _saved(logdir)["tool_format"] == "markdown"


def test_first_start_that_works_on_another_model_keeps_that_model(tmp_path):
    # The first start failed before anything was logged. The retry on a model
    # that works must stay on it, not go back to the one that never did.
    failed = _run_cli(tmp_path, "-m", "openai/gpt-4o", "hi")
    assert failed.returncode != 0
    logdir = tmp_path / "logs" / "resume-fmt"
    # A headless run logs the error; an interactive one leaves the log empty.
    (logdir / "conversation.jsonl").write_text("")
    assert _saved(logdir)["model"] == "openai/gpt-4o"

    retry = _run_cli(tmp_path, "-m", "mock/echo", "hi")
    assert retry.returncode == 0, retry.stderr
    assert _saved(logdir)["model"] == "mock/echo"


# --- -w and --agent-path on resume (gptme/gptme#8205) ---


def _place_dirs(tmp_path: Path) -> tuple[Path, Path]:
    ws = tmp_path / "ws"
    ws.mkdir(exist_ok=True)
    (ws / "AGENTS.md").write_text("WORKSPACE-A\n")
    other = tmp_path / "other"
    other.mkdir()
    (other / "AGENTS.md").write_text("WORKSPACE-B\n")
    return ws, other


@pytest.mark.parametrize("flag", ["-w", "--agent-path"])
def test_cli_resume_elsewhere_gives_the_model_its_instructions(tmp_path, flag):
    _, other = _place_dirs(tmp_path)
    first = _run_cli(tmp_path, "-m", "mock/echo", "hi")
    assert first.returncode == 0, first.stderr
    assert "WORKSPACE-B" not in _provider_context(tmp_path)

    second = _run_cli(tmp_path, flag, str(other), "again")
    assert second.returncode == 0, second.stderr
    context = _provider_context(tmp_path)
    assert "WORKSPACE-B" in context
    # -w leaves the old project; an agent works on in the same workspace.
    assert ("WORKSPACE-A" in context) == (flag == "--agent-path")
    gens = _generations(_log_rows(tmp_path))
    assert len(gens) == 1, second.stderr

    # The same place again needs no new prompt.
    third = _run_cli(tmp_path, flag, str(other), "once more")
    assert third.returncode == 0, third.stderr
    assert _generations(_log_rows(tmp_path)) == gens


def test_cli_resume_elsewhere_replaces_a_prompt_from_before_the_stamp(tmp_path):
    _, other = _place_dirs(tmp_path)
    first = _run_cli(tmp_path, "-m", "mock/echo", "hi")
    assert first.returncode == 0, first.stderr
    path = tmp_path / "logs" / "resume-fmt" / "conversation.jsonl"
    rows = _log_rows(tmp_path)
    for row in rows:
        for key in ("prompt_workspace", "prompt_agent"):
            (row.get("metadata") or {}).pop(key, None)
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))

    same = _run_cli(tmp_path, "again")
    assert same.returncode == 0, same.stderr
    assert _generations(_log_rows(tmp_path)) == []

    moved = _run_cli(tmp_path, "-w", str(other), "once more")
    assert moved.returncode == 0, moved.stderr
    assert len(_generations(_log_rows(tmp_path))) == 1
    assert "WORKSPACE-B" in _provider_context(tmp_path)


def test_cli_resume_elsewhere_keeps_a_custom_system_nobody_recorded(tmp_path):
    _, other = _place_dirs(tmp_path)
    first = _run_cli(tmp_path, "-m", "mock/echo", "--system", "MY-OWN-PROMPT", "hi")
    assert first.returncode == 0, first.stderr
    path = tmp_path / "logs" / "resume-fmt" / "conversation.jsonl"
    # A conversation from before prompts were stamped at all.
    rows = [{**row, "metadata": None} for row in _log_rows(tmp_path)]
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))

    # The helper normally passes --tools; an explicit tool choice now replaces
    # an unstamped prompt, independently of moving the workspace. Keep saved tools.
    moved = _run_cli(tmp_path, "-w", str(other), "again", tools=None)
    assert moved.returncode == 0, moved.stderr
    assert "MY-OWN-PROMPT" in _provider_context(tmp_path)
    assert _generations(_log_rows(tmp_path)) == []
    assert "--system full" in " ".join((moved.stdout + moved.stderr).split())

    # What the warning says works, although the new workspace is saved by now.
    asked = _run_cli(
        tmp_path, "-w", str(other), "--system", "full", "once more", tools=None
    )
    assert asked.returncode == 0, asked.stderr
    assert "WORKSPACE-B" in _provider_context(tmp_path)
    assert "MY-OWN-PROMPT" not in _provider_context(tmp_path)


@pytest.mark.parametrize(
    ("stamp", "workspace", "agent", "fallback", "elsewhere"),
    [
        ({"prompt_workspace": "ws", "prompt_agent": None}, "ws", None, True, False),
        ({"prompt_workspace": "ws", "prompt_agent": None}, "other", None, False, True),
        ({"prompt_workspace": "ws", "prompt_agent": "ag"}, "ws", "ag", False, False),
        ({"prompt_workspace": "ws", "prompt_agent": "ag"}, "ws", "new", False, True),
        ({"prompt_workspace": "ws", "prompt_agent": "ag"}, "ws", None, False, True),
        # No agent in the prompt, but the conversation has one now.
        ({"prompt_workspace": "ws", "prompt_agent": None}, "ws", "ag", False, True),
        # Made by a frontend without a workspace: the saved config decides.
        ({"prompt_workspace": None, "prompt_agent": None}, "other", None, False, False),
        ({"prompt_workspace": None, "prompt_agent": None}, "other", None, True, True),
        # ... also when the conversation has an agent the prompt doesn't name.
        ({"prompt_workspace": None, "prompt_agent": None}, "ws", "ag", False, False),
        ({"prompt_workspace": None, "prompt_agent": None}, "ws", "ag", True, True),
        # From before the stamp: whatever the saved config says.
        ({}, "other", None, True, True),
        ({}, "other", None, False, False),
    ],
)
def test_prompt_is_elsewhere(tmp_path, stamp, workspace, agent, fallback, elsewhere):
    from gptme.commands.resume_prompt import _prompt_is_elsewhere
    from gptme.message import Message, MessageMetadata

    def path(name: str | None) -> Path | None:
        return tmp_path / name if name else None

    meta = {k: (str(tmp_path.resolve() / v) if v else v) for k, v in stamp.items()}
    metadata = cast("MessageMetadata", {**meta, "prompt_tool_format": "markdown"})
    log = [Message("system", "startup", metadata=metadata)]
    result = _prompt_is_elsewhere(log, path(workspace), path(agent), fallback=fallback)
    assert result == elsewhere


# --- --no-workspace, --context and --agent-profile on resume ---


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


_TUI_WITHOUT_A_SCREEN = """
import contextlib
from gptme.tui import main as tui
from gptme.tui.app import GptmeApp
GptmeApp.run = lambda self, **kwargs: None
tui._quiet_sigint_during_shutdown = contextlib.nullcontext
tui._finish_session = lambda *args: None
tui.main()
"""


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
