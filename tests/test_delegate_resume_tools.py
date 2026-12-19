"""``--delegate`` / ``GPTME_DELEGATE`` must not widen a resumed conversation's tools.

Drives the real ``setup_config_from_cli`` the way ``main`` does: the CLI value
is whatever ``delegate_tool_allowlist`` returns for an unset ``-t``.
"""

import os

import pytest

from gptme.config import setup_config_from_cli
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
    ws = tmp_path / "ws"
    ws.mkdir()
    monkeypatch.setenv(d.DELEGATE_ENV, "3")

    cfg = _setup(ws, tmp_path / "logs" / "fresh", None)

    assert cfg.chat is not None and cfg.chat.tools is not None
    assert "subagent" in cfg.chat.tools
    assert "shell" in cfg.chat.tools  # the default set is kept
