"""``--delegate`` / ``GPTME_DELEGATE`` must not widen a resumed conversation's tools.

Drives the real ``setup_config_from_cli`` the way ``main`` does: the CLI value
is whatever ``delegate_tool_allowlist`` returns for an unset ``-t``.
"""

import os
import re
import subprocess
import sys

import pytest

from gptme.config import setup_config_from_cli
from gptme.logmanager import LogManager
from gptme.logmanager.manager import _hoist_resume_msgs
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
    """What `main` does: run the CLI `-t` value through the delegate hook."""
    return setup_config_from_cli(
        workspace=ws,
        logdir=logdir,
        model="openai/gpt-4o",
        tool_allowlist=d.delegate_tool_allowlist(cli_tools),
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
    monkeypatch.delenv(d.DELEGATE_ENV)
    clear_tools()

    resumed = _setup(tmp_path, logdir, None)

    assert resumed.chat is not None and resumed.chat.tools is None
    assert "subagent" in {t.name for t in init_tools(resumed.chat.tools)}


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


def test_resume_with_delegate_steers_the_model_once(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("GPTME_LOGS_HOME", str(tmp_path / "logs"))

    def _sections(name):
        """Subagent caps the model is told, in the order it reads them."""
        log = LogManager.load(tmp_path / "logs" / name, lock=False).log
        text = "\n".join(m.content for m in _hoist_resume_msgs(list(log)))
        return re.findall(r"Delegation is on, with up to (\d+)", text)

    monkeypatch.setenv("GPTME_SUBAGENT_MAX_CONCURRENT", "3")
    _run_cli("--name", "plain", "hello")
    assert _sections("plain") == []
    _run_cli("--name", "plain", "--delegate", "again")
    assert _sections("plain") == ["3"]
    _run_cli("--name", "plain", "--delegate", "once more")
    assert _sections("plain") == ["3"]
    monkeypatch.setenv("GPTME_SUBAGENT_MAX_CONCURRENT", "2")
    _run_cli("--name", "plain", "--delegate", "new cap")
    assert _sections("plain") == ["2"]

    # Started with delegation: the saved prompt has the instructions.
    _run_cli("--name", "steered", "--delegate", "hello")
    _run_cli("--name", "steered", "--delegate", "again")
    assert _sections("steered") == ["2"]


def test_delegated_functions_exist_in_ipython(tmp_path, monkeypatch):
    """The section tells the model to call these, so they must be callable."""
    pytest.importorskip("IPython")
    monkeypatch.chdir(tmp_path)
    call = "/ipython print(subagent_parallel.__name__ * 2)"
    for args in ([], ["-t", "+vent"]):
        out = _run_cli("--delegate", *args, call)
        assert "subagent_parallelsubagent_parallel" in out


def test_cli_says_when_tool_allowlist_turns_delegation_off(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    out = _run_cli("--delegate", "hi", TOOL_ALLOWLIST="shell")
    assert "Delegation is off" in out


def test_additive_tool_allowlist_keeps_delegation_on(tmp_path, monkeypatch):
    """TOOL_ALLOWLIST=+x only adds a tool, exactly like -t +x."""
    monkeypatch.chdir(tmp_path)
    out = _run_cli("--delegate", "/tools", TOOL_ALLOWLIST="+browser")
    assert "Delegation is off" not in out
    assert "subagent" in out


def test_cli_flag_does_not_reach_nested_commands(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    out = _run_cli("--delegate", "/shell echo cap=${GPTME_DELEGATE:-unset}")
    assert "cap=unset" in out
