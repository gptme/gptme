"""Plain ``--delegate`` must not turn on the ACP allowlist guard.

The guard refuses ``use_acp=True`` next to an operator tool restriction. The
allowlist ``--delegate`` installs is the default toolset plus ``subagent``, which
restricts nothing the user did not have, so ACP workers must keep working.
"""

import importlib

import pytest

from gptme.tools import set_session_allowlist
from gptme.tools.subagent import subagent
from gptme.tools.subagent.api import _subagents, _subagents_lock
from gptme.util import delegate as d

subagent_execution = importlib.import_module("gptme.tools.subagent.execution")


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    monkeypatch.delenv(d.DELEGATE_ENV, raising=False)
    monkeypatch.delenv("GPTME_SUBAGENT_AGENT_ID", raising=False)
    monkeypatch.setattr(d, "_project_max_concurrent", lambda: None)
    with _subagents_lock:
        _subagents.clear()
    yield
    set_session_allowlist(None)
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


def _install_delegate_allowlist(monkeypatch) -> list[str]:
    """The allowlist `main` ends up with for plain ``--delegate`` (no ``-t``)."""
    monkeypatch.setenv(d.DELEGATE_ENV, "3")
    assert d.delegate_tool_allowlist(None) is None  # nothing chose the tools
    tools = d.default_tools_with_subagent()
    assert tools is not None and "subagent" in tools
    set_session_allowlist(tools)
    return tools


def test_acp_worker_starts_under_plain_delegate(monkeypatch, tmp_path):
    _stub_acp(monkeypatch, tmp_path)
    _install_delegate_allowlist(monkeypatch)
    subagent("acp-delegate", "task", use_acp=True)  # raised ValueError before the fix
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


def test_default_allowlist_matcher(monkeypatch):
    assert not d.is_delegation_default_allowlist(None)
    assert not d.is_delegation_default_allowlist(["shell"])
    assert d.default_tools_with_subagent() is None  # delegation off
    tools = _install_delegate_allowlist(monkeypatch)
    assert d.is_delegation_default_allowlist(tools)
    assert not d.is_delegation_default_allowlist(["shell", "subagent"])
    monkeypatch.delenv(d.DELEGATE_ENV)
    assert not d.is_delegation_default_allowlist(tools)


def test_acp_worker_starts_under_plain_delegate_non_interactive(monkeypatch, tmp_path):
    """A non-interactive run appends ``complete`` to the delegate allowlist."""
    _stub_acp(monkeypatch, tmp_path)
    tools = _install_delegate_allowlist(monkeypatch)
    set_session_allowlist([*tools, "complete"])
    subagent("acp-delegate-ni", "task", use_acp=True)
    with _subagents_lock:
        sa = next(s for s in _subagents if s.agent_id == "acp-delegate-ni")
    assert sa.thread is not None
    sa.thread.join(timeout=2)
    assert not sa.thread.is_alive()


def test_delegate_allowlist_is_not_a_subagent_boundary(monkeypatch):
    """Profile subagents keep off-by-default tools under plain ``--delegate``.

    The session allowlist is the operator boundary subagents are intersected
    with; defaults-plus-subagent must not narrow a ``computer-use`` child.
    """
    from gptme.tools import clear_tools, get_session_allowlist, has_tool, init_tools

    monkeypatch.setenv(d.DELEGATE_ENV, "2")
    allowlist = d.default_tools_with_subagent()
    assert allowlist is not None
    clear_tools()
    try:
        init_tools(allowlist)
        assert has_tool("subagent")
        assert get_session_allowlist() is None
        # A list the user chose stays the boundary.
        clear_tools()
        init_tools(["read", "subagent"])
        assert get_session_allowlist() == ["read", "subagent"]
    finally:
        clear_tools()
