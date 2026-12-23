"""Subprocess-mode subagents inherit the parent's ``--allow-hosts`` (#6730).

The child is a fresh ``gptme`` process, so an allowlist given only on the
parent's command line (or in its chat config) must be forwarded as a flag.
"""

import importlib
import threading
from contextvars import copy_context
from unittest.mock import MagicMock

import pytest

from gptme.tools import _url_safety
from gptme.tools.subagent import api
from gptme.tools.subagent import execution as subagent_execution
from gptme.tools.subagent.types import _subagents, _subagents_lock


@pytest.fixture()
def captured_cmd(monkeypatch):
    import subprocess

    captured: dict = {}

    class _FakePopen:
        def __init__(self, *args, **kwargs):
            captured["cmd"] = list(args[0])
            raise RuntimeError("stop before spawn")

    monkeypatch.setattr(subprocess, "Popen", _FakePopen)
    return captured


@pytest.mark.parametrize(
    ("hosts", "expected"),
    [
        (
            ["docs.python.org", "*.example.com"],
            "--allow-hosts=docs.python.org,*.example.com",
        ),
        # An empty allowlist blocks every host; "" round-trips through
        # parse_allow_hosts as [], not as None (unrestricted).
        ([], "--allow-hosts="),
    ],
)
def test_subprocess_cmd_forwards_allow_hosts(captured_cmd, tmp_path, hosts, expected):
    logdir = tmp_path / "child"
    logdir.mkdir()
    with pytest.raises(RuntimeError, match="stop before spawn"):
        subagent_execution._run_subagent_subprocess(
            prompt="task",
            logdir=logdir,
            model=None,
            workspace=tmp_path,
            parent_allow_hosts=hosts,
        )
    flags = [a for a in captured_cmd["cmd"] if a.startswith("--allow-hosts")]
    assert flags == [expected]
    assert _url_safety.parse_allow_hosts(expected.split("=", 1)[1]) == hosts


def test_subprocess_cmd_unrestricted_parent_adds_no_flag(captured_cmd, tmp_path):
    logdir = tmp_path / "child"
    logdir.mkdir()
    with pytest.raises(RuntimeError, match="stop before spawn"):
        subagent_execution._run_subagent_subprocess(
            prompt="task", logdir=logdir, model=None, workspace=tmp_path
        )
    assert not any(a.startswith("--allow-hosts") for a in captured_cmd["cmd"])


def test_subagent_captures_allow_hosts_before_launcher_thread(tmp_path, monkeypatch):
    """The launcher thread has a fresh context; the parent must capture the list."""
    monkeypatch.setattr(api, "get_session_allowlist", lambda: None)
    monkeypatch.setattr(
        importlib.import_module("gptme.cli.main"),
        "get_logdir",
        lambda name: tmp_path / name,
    )
    monkeypatch.setattr(
        importlib.import_module("gptme.llm.models"), "get_default_model", lambda: None
    )
    captured = []

    def launch(**kwargs):
        # What the launcher thread itself would read: the gap being fixed.
        captured.append((kwargs["parent_allow_hosts"], _url_safety._get_allow_hosts()))
        return MagicMock()

    monkeypatch.setattr(api._exec, "_run_subagent_subprocess", launch)
    monkeypatch.setattr(api._exec, "_monitor_subprocess", lambda *a: None)

    def run_parent():
        _url_safety.set_session_allow_hosts(["docs.python.org"])
        api.subagent("hosts-child", "task", use_subprocess=True)

    try:
        # Run the parent in its own context so the allowlist does not leak
        # into other tests through this thread's ContextVar.
        copy_context().run(run_parent)
        child = next(s for s in reversed(_subagents) if s.agent_id == "hosts-child")
        assert isinstance(child.thread, threading.Thread)
        child.thread.join(timeout=10)
        assert captured == [(["docs.python.org"], None)]
    finally:
        with _subagents_lock:
            _subagents[:] = [s for s in _subagents if s.agent_id != "hosts-child"]
