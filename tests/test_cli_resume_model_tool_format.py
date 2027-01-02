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


@pytest.mark.slow
@pytest.mark.parametrize("exclude_complete", [False, True])
@pytest.mark.parametrize("override", ["read", "-complete"])
@pytest.mark.parametrize("source", ["tools", "profile"])
def test_cli_run_only_tools_preserve_complete_intent(
    tmp_path: Path, exclude_complete: bool, override: str, source: str
) -> None:
    """An environment-limited restart cannot change the next plain restart."""
    logdir = tmp_path / "logs" / "resume-fmt"
    first = _run_cli(
        tmp_path,
        "-m",
        "mock/echo",
        "hi",
        tools="-complete" if exclude_complete else "+read",
        extra_env={"TOOL_ALLOWLIST": "read,save"},
    )
    assert first.returncode == 0, first.stderr
    saved = _saved(logdir)
    assert saved.get("exclude_complete", False) == exclude_complete

    env = {"GPTME_TOOL_ALLOWLIST": override}
    if source == "profile":
        profiles = tmp_path / "config" / "gptme" / "profiles"
        profiles.mkdir(parents=True, exist_ok=True)
        (profiles / "run-only.toml").write_text(
            'name = "run-only"\ndescription = "CLI regression"\n'
            f"tools = {json.dumps([override])}\n"
        )
        env = {"GPTME_AGENT_PROFILE": "run-only"}
    call = "run:\nDone.\n```complete\n\n```"
    second = _run_cli(tmp_path, call, tools=None, extra_env=env)
    assert second.returncode == 0, second.stderr
    assert _saved(logdir)["tools"] == saved["tools"]
    assert _saved(logdir).get("exclude_complete", False) == exclude_complete
    # Run-only selectors do not rewrite the saved system prompt. Exercise the
    # loaded tool rather than mistaking that historical prompt for this run.
    completed = sum(
        row["role"] == "system"
        and row["content"] == "Task complete. Autonomous session finished."
        for row in _log_rows(tmp_path)
    )
    assert completed == int(override != "-complete")

    third = _run_cli(tmp_path, call, tools=None)
    assert third.returncode == 0, third.stderr
    assert _saved(logdir).get("exclude_complete", False) == exclude_complete
    assert sum(
        row["role"] == "system"
        and row["content"] == "Task complete. Autonomous session finished."
        for row in _log_rows(tmp_path)
    ) == completed + int(not exclude_complete)


@pytest.mark.slow
@pytest.mark.parametrize(
    "source",
    [
        "profile",
        "profile-with-flag",
        "env-profile",
        "env-profile-with-flag",
        "environment",
    ],
)
def test_cli_nonflag_relative_tools_keep_their_own_base(
    tmp_path: Path, source: str
) -> None:
    """Profile and Click-env selectors stay default-relative, not config-relative."""
    profiles = tmp_path / "config" / "gptme" / "profiles"
    profiles.mkdir(parents=True)
    (profiles / "custom.toml").write_text(
        'name = "custom"\ndescription = "CLI regression"\ntools = ["-shell"]\n'
    )
    env = {"TOOL_ALLOWLIST": "read,save"}
    args: list[str]
    if source == "environment":
        env["GPTME_TOOL_ALLOWLIST"] = "-shell"
        args = []
    elif source.startswith("env-profile"):
        env["GPTME_AGENT_PROFILE"] = "custom"
        args = []
    else:
        args = ["--agent-profile", "custom"]
    first = _run_cli(
        tmp_path,
        "-m",
        "mock/echo",
        *args,
        "hi",
        extra_env=env,
        tools="+read" if source.endswith("with-flag") else None,
    )
    assert first.returncode == 0, first.stderr
    saved = _saved(tmp_path / "logs" / "resume-fmt")
    assert saved["tools"] == [
        "-shell,+read" if source.endswith("with-flag") else "-shell"
    ]
    system = "\n".join(
        row["content"] for row in _log_rows(tmp_path) if row["role"] == "system"
    )
    assert "## shell\n" not in system
    assert "## patch\n" in system

    # The sizing path must use the same source/base as a real run. Adding an
    # unrelated configured list must not change this profile/env tool count.
    counts = []
    for stats_env in (env, {k: v for k, v in env.items() if k != "TOOL_ALLOWLIST"}):
        stats = _run_cli(
            tmp_path,
            "-m",
            "mock/echo",
            *args,
            "--show-prompt-stats",
            extra_env=stats_env,
            tools="+read" if source.endswith("with-flag") else None,
        )
        assert stats.returncode == 0, stats.stderr
        counts.append(int(stats.stdout.split("tools=")[1].split(",")[0]))
    assert counts[0] == counts[1]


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


# --- --no-workspace and --context on resume, and --tools in the TUI ---


def test_cli_resume_applies_no_workspace_and_context(tmp_path):
    ws = tmp_path / "ws"
    ws.mkdir()
    (ws / "AGENTS.md").write_text("WORKSPACE-MARKER\n")
    first = _run_cli(tmp_path, "-m", "mock/echo", "hi")
    assert first.returncode == 0, first.stderr
    assert "WORKSPACE-MARKER" in _provider_context(tmp_path)

    # The environment never changes a resumed conversation for good.
    env = _run_cli(tmp_path, "again", extra_env={"GPTME_NO_WORKSPACE": "1"})
    assert env.returncode == 0, env.stderr
    assert _generations(_log_rows(tmp_path)) == []

    without = _run_cli(tmp_path, "--no-workspace", "again")
    assert without.returncode == 0, without.stderr
    assert "WORKSPACE-MARKER" not in _provider_context(tmp_path)
    assert _newest_prompt_is_marked_no_workspace(tmp_path)

    # It stays that way, and repeating the flag changes nothing.
    for args in ([], ["--no-workspace"]):
        same = _run_cli(tmp_path, *args, "again")
        assert same.returncode == 0, same.stderr
        assert len(_generations(_log_rows(tmp_path))) == 1

    back = _run_cli(tmp_path, "--context", "files", "again")
    assert back.returncode == 0, back.stderr
    assert "WORKSPACE-MARKER" in _provider_context(tmp_path)


def test_context_regression_ignores_inherited_no_workspace(tmp_path, monkeypatch):
    """`_run_cli` isolates the parent's GPTME_NO_WORKSPACE.

    The control passes the variable to the CLI on purpose and must lose the
    workspace files; the polluted-parent run must keep them.
    """
    monkeypatch.setenv("GPTME_NO_WORKSPACE", "1")

    def start(name: str, **kwargs) -> str:
        root = tmp_path / name
        (root / "ws").mkdir(parents=True)
        (root / "ws" / "AGENTS.md").write_text("WORKSPACE-MARKER\n")
        first = _run_cli(root, "-m", "mock/echo", "hi", **kwargs)
        assert first.returncode == 0, first.stderr
        return _provider_context(root)

    assert "WORKSPACE-MARKER" in start("inherited")
    assert "WORKSPACE-MARKER" not in start(
        "passed", extra_env={"GPTME_NO_WORKSPACE": "1"}
    )


_TUI_WITHOUT_A_SCREEN = """
import contextlib
from gptme.tui import main as tui
from gptme.tui.app import GptmeApp
GptmeApp.run = lambda self, **kwargs: None
tui._quiet_sigint_during_shutdown = contextlib.nullcontext
tui._finish_session = lambda *args: None
tui.main()
"""


def test_tui_resume_tells_the_model_about_tools(tmp_path):
    """gptme-tui loaded and saved ``--tools``, but the prompt kept the old ones."""
    pytest.importorskip("textual")
    first = _run_cli(tmp_path, "-m", "mock/echo", "hi")
    assert first.returncode == 0, first.stderr
    env = {
        **os.environ,
        "HOME": str(tmp_path / "home"),
        "XDG_CONFIG_HOME": str(tmp_path / "config"),
        "XDG_STATE_HOME": str(tmp_path / "state"),
        "GPTME_LOGS_HOME": str(tmp_path / "logs"),
    }
    args = ["--name", "resume-fmt", "--tools", "read", "-m", "mock/echo"]
    for _ in range(2):  # the same tools again need no new prompt
        # Its own process: the tools this test run has loaded would be added.
        result = subprocess.run(
            [sys.executable, "-c", _TUI_WITHOUT_A_SCREEN, *args],
            env=env,
            cwd=tmp_path / "ws",
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            check=False,
            timeout=120,
        )
        assert result.returncode == 0, result.stderr
        assert len(_generations(_log_rows(tmp_path))) == 1
    context = _provider_context(tmp_path)
    assert "## read" in context
    assert "## save" not in context


def test_model_switch_ignores_no_workspace_from_the_environment(tmp_path):
    """GPTME_NO_WORKSPACE must not reshape a prompt replaced for another reason."""
    ws = tmp_path / "ws"
    ws.mkdir()
    (ws / "AGENTS.md").write_text("WORKSPACE-MARKER\n")
    first = _run_cli(tmp_path, "-m", "mock/echo", "hi")
    assert first.returncode == 0, first.stderr

    switched = _run_cli(
        tmp_path, "-m", "mock/static", "again", extra_env={"GPTME_NO_WORKSPACE": "1"}
    )
    assert switched.returncode == 0, switched.stderr
    assert len(_generations(_log_rows(tmp_path))) == 1
    assert "WORKSPACE-MARKER" in _provider_context(tmp_path)
