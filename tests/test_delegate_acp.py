"""Plain ``--delegate`` must not turn on the ACP allowlist guard.

The guard refuses ``use_acp=True`` next to an operator tool restriction. Plain
``--delegate`` adds ``subagent`` to the defaults and restricts nothing, while a
list the user chose is a restriction even when it names exactly those tools.
"""

import importlib

import pytest

from gptme.config import setup_config_from_cli
from gptme.tools import (
    clear_tools,
    get_session_allowlist,
    get_toolchain,
    has_tool,
    init_tools,
    set_session_allowlist,
)
from gptme.tools.subagent import subagent
from gptme.tools.subagent.api import _subagents, _subagents_lock
from gptme.util import delegate as d

subagent_execution = importlib.import_module("gptme.tools.subagent.execution")


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    monkeypatch.delenv(d.DELEGATE_ENV, raising=False)
    monkeypatch.delenv("GPTME_SUBAGENT_AGENT_ID", raising=False)
    monkeypatch.delenv("TOOL_ALLOWLIST", raising=False)
    monkeypatch.setattr(d, "_project_max_concurrent", lambda: None)
    clear_tools()
    with _subagents_lock:
        _subagents.clear()
    yield
    clear_tools()
    with _subagents_lock:
        _subagents.clear()


def _stub_acp(monkeypatch, tmp_path):
    cli_main = importlib.import_module("gptme.cli.main")
    llm_models = importlib.import_module("gptme.llm.models")
    profiles = importlib.import_module("gptme.profiles")
    import gptme.acp.client as acp_client

    monkeypatch.setattr(cli_main, "get_logdir", lambda name: tmp_path / name)
    monkeypatch.setattr(llm_models, "get_default_model", lambda: None)
    monkeypatch.setattr(profiles, "get_profile", lambda _: None)
    monkeypatch.setattr(subagent_execution, "_cleanup_isolation", lambda sa: None)

    class Client:
        def __init__(self, *args, **kwargs):
            self.last_session_id = None

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return None

        async def run(self, prompt, cwd=None):
            raise RuntimeError("stub")

    monkeypatch.setattr(acp_client, "GptmeAcpClient", Client)


def _start(monkeypatch, tmp_path, tools=None, interactive=True):
    """Set up tools as ``main`` does for ``gptme --delegate [-t tools]``."""
    monkeypatch.setenv(d.DELEGATE_ENV, "3")
    config = setup_config_from_cli(
        workspace=tmp_path,
        logdir=tmp_path / "conv",
        model="openai/gpt-4o",
        tool_allowlist=d.delegate_tool_allowlist(tools),
        interactive=interactive,
    )
    assert config.chat
    init_tools(config.chat.tools)
    assert has_tool("subagent")


@pytest.mark.parametrize("interactive", [True, False])
def test_acp_worker_starts_under_plain_delegate(monkeypatch, tmp_path, interactive):
    _start(monkeypatch, tmp_path, interactive=interactive)
    assert get_session_allowlist() is None
    _stub_acp(monkeypatch, tmp_path)
    subagent("acp-delegate", "task", use_acp=True)
    with _subagents_lock:
        sa = next(s for s in _subagents if s.agent_id == "acp-delegate")
    assert sa.thread is not None
    sa.thread.join(timeout=2)
    assert not sa.thread.is_alive()


def test_acp_still_refused_under_a_real_restriction(monkeypatch, tmp_path):
    _stub_acp(monkeypatch, tmp_path)
    monkeypatch.setenv(d.DELEGATE_ENV, "3")
    set_session_allowlist(["read", "subagent"])
    with pytest.raises(ValueError, match="ACP cannot enforce"):
        subagent("acp-restricted", "task", use_acp=True)


def test_chosen_list_equal_to_the_defaults_stays_a_restriction(monkeypatch, tmp_path):
    """Listing the defaults plus ``subagent`` by hand must still bind children."""
    chosen = [*(t.name for t in get_toolchain(None)), "subagent"]
    _start(monkeypatch, tmp_path, ",".join(chosen))
    assert get_session_allowlist() == chosen
    granted = subagent_execution._capture_subprocess_tools(
        "computer-use", get_session_allowlist()
    )
    assert "computer" not in granted.split(",")
