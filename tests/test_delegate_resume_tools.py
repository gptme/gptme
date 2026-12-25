"""``--delegate`` / ``GPTME_DELEGATE`` must not widen a resumed conversation's tools.

Drives the real ``setup_config_from_cli`` the way ``main`` does.
"""

import os
import subprocess
import sys

import pytest

from gptme.config import setup_config_from_cli
from gptme.tools import clear_tools, init_tools
from gptme.util import delegate as d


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
            "GPTME_CONTEXT_LENGTH",
            d.DELEGATE_ENV,
            d.MAX_CONCURRENT_ENV,
            "GPTME_SUBAGENT_AGENT_ID",
        ):
            monkeypatch.delenv(k, raising=False)
    monkeypatch.setattr(d, "_project_max_concurrent", lambda: None)
    clear_tools()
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
        clear_tools()
        _config_var.reset(token)
        os.chdir(cwd)


def _setup(ws, logdir, cli_tools):
    """What `main` does with the CLI `-t` value."""
    return setup_config_from_cli(
        workspace=ws,
        logdir=logdir,
        model="openai/gpt-4o",
        tool_allowlist=cli_tools,
    )


def test_resume_keeps_saved_restriction_under_ambient_gptme_delegate(
    tmp_path, monkeypatch
):
    ws = tmp_path / "ws"
    ws.mkdir()
    logdir = tmp_path / "logs" / "conv"

    # gptme -t shell,read --name conv "..."  (no delegation yet)
    first = _setup(ws, logdir, "shell,read")
    assert first.chat is not None and first.chat.tools == ["shell", "read"]

    # export GPTME_DELEGATE=3; gptme --resume --name conv
    monkeypatch.setenv(d.DELEGATE_ENV, "3")
    resumed = _setup(ws, logdir, None)
    assert resumed.chat is not None
    assert resumed.chat.tools == ["shell", "read"]


def _write_transcript(logdir):
    """What the first run leaves behind once it has a message."""
    (logdir / "conversation.jsonl").write_text('{"role": "user"}\n')


def test_new_conversation_gets_default_tools_plus_subagent(tmp_path, monkeypatch):
    monkeypatch.setenv(d.DELEGATE_ENV, "3")
    cfg = _setup(tmp_path, tmp_path / "logs" / "fresh", None)

    assert cfg.chat is not None and cfg.chat.tools is None
    assert {"subagent", "shell"} <= {t.name for t in init_tools(cfg.chat.tools)}


def test_resume_without_the_flag_keeps_subagent_unrestricted(tmp_path, monkeypatch):
    """The saved prompt still says to delegate, so the tool stays (#6442)."""
    logdir = tmp_path / "logs" / "conv"
    monkeypatch.setenv(d.DELEGATE_ENV, "3")
    _setup(tmp_path, logdir, None)
    _write_transcript(logdir)
    monkeypatch.delenv(d.DELEGATE_ENV)
    clear_tools()

    resumed = _setup(tmp_path, logdir, None)

    assert resumed.chat is not None and resumed.chat.tools is None
    assert "subagent" in {t.name for t in init_tools(resumed.chat.tools)}


def test_resume_with_the_flag_does_not_add_subagent(tmp_path, monkeypatch):
    """A one-off ``--delegate`` on a resume only caps; it must not persist the tool."""
    logdir = tmp_path / "logs" / "conv"
    _setup(tmp_path, logdir, None)
    _write_transcript(logdir)
    monkeypatch.setenv(d.DELEGATE_ENV, "3")
    resumed = _setup(tmp_path, logdir, None)
    assert resumed.chat is not None and resumed.chat.delegate is False
    clear_tools()
    assert "subagent" not in {t.name for t in init_tools(resumed.chat.tools)}


def test_retry_after_a_startup_that_died_before_the_transcript(tmp_path, monkeypatch):
    """config.toml saved, no conversation.jsonl yet: still a new conversation."""
    logdir = tmp_path / "logs" / "conv"
    _setup(tmp_path, logdir, None)
    clear_tools()
    monkeypatch.setenv(d.DELEGATE_ENV, "3")
    retried = _setup(tmp_path, logdir, None)
    assert retried.chat is not None and retried.chat.delegate is True
    clear_tools()
    assert "subagent" in {t.name for t in init_tools(retried.chat.tools)}


def _run_cli(*args, **env):
    """Run the real CLI offline; return its output with line wraps undone."""
    out = subprocess.run(
        [sys.executable, "-m", "gptme", "-n", "-m", "mock/echo", *args],
        env={**os.environ, **env},
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        timeout=60,
        check=True,
    ).stdout
    return " ".join(out.split())


def test_resume_says_the_prompt_is_not_added(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("GPTME_LOGS_HOME", str(tmp_path / "logs"))
    _run_cli("--name", "plain", "hello")
    out = _run_cli("--name", "plain", "--delegate", "3", "again")
    assert "only caps subagent concurrency on an existing conversation" in out
    out = _run_cli("--name", "fresh", "--delegate", "3", "hello")
    assert "only caps subagent concurrency" not in out
    # A conversation that started with --delegate keeps its tool: nothing to warn about.
    out = _run_cli("--name", "fresh", "--delegate", "3", "again")
    assert "only caps subagent concurrency" not in out


def test_delegated_functions_exist_in_ipython(tmp_path, monkeypatch):
    """The section tells the model to call these, so they must be callable."""
    pytest.importorskip("IPython")
    monkeypatch.chdir(tmp_path)
    call = "/ipython print(subagent_parallel.__name__ * 2)"
    out = _run_cli("--delegate", "3", call)
    assert "subagent_parallelsubagent_parallel" in out


def test_cli_says_when_tool_allowlist_turns_delegation_off(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    out = _run_cli("--delegate", "3", "hi", TOOL_ALLOWLIST="shell")
    assert "Delegation is off" in out


def test_cli_flag_does_not_reach_nested_commands(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    out = _run_cli("--delegate", "3", "/shell echo cap=${GPTME_DELEGATE:-unset}")
    assert "cap=unset" in out
