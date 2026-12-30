"""Subprocess-mode subagents inherit the parent's ``--allow-hosts`` (#6730).

The child is a fresh ``gptme`` process, so an allowlist given only on the
parent's command line (or in its chat config) must be forwarded as a flag.
"""

import importlib
import threading
import time
from contextvars import copy_context
from unittest.mock import MagicMock

import pytest

from gptme.tools import _url_safety
from gptme.tools.subagent import api
from gptme.tools.subagent import execution as subagent_execution
from gptme.tools.subagent.types import ReturnType, _subagents, _subagents_lock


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
            prompt="task",
            logdir=logdir,
            model=None,
            workspace=tmp_path,
            parent_allow_hosts=None,
        )
    assert not any(a.startswith("--allow-hosts") for a in captured_cmd["cmd"])


def test_subagent_captures_allow_hosts_before_launcher_thread(tmp_path, monkeypatch):
    """The parent captures the list; the launcher thread must not rely on its context."""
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
        captured.append(kwargs["parent_allow_hosts"])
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
        assert captured == [["docs.python.org"]]
    finally:
        with _subagents_lock:
            _subagents[:] = [s for s in _subagents if s.agent_id != "hosts-child"]


@pytest.mark.parametrize(
    ("a", "b", "expected"),
    [
        (None, None, None),
        (None, ["a.com"], ["a.com"]),
        (["a.com"], None, ["a.com"]),
        (["a.com", "b.com"], ["b.com", "c.com"], ["b.com"]),
        (["*.example.com"], ["docs.example.com", "other.org"], ["docs.example.com"]),
        (["docs.example.com"], ["*.example.com"], ["docs.example.com"]),
        (["a.com"], [], []),
        (["a.com"], ["b.com"], []),
    ],
)
def test_intersect_allow_hosts(a, b, expected):
    assert _url_safety._intersect_allow_hosts(a, b) == expected


def test_planner_subprocess_executor_forwards_allow_hosts(tmp_path, monkeypatch):
    """A role="verify" planner subtask runs as a subprocess from a fresh thread."""
    monkeypatch.setattr(api, "get_session_allowlist", lambda: None)
    monkeypatch.setattr(
        importlib.import_module("gptme.cli.main"),
        "get_logdir",
        lambda name: tmp_path / name,
    )
    monkeypatch.setattr(
        importlib.import_module("gptme.llm.models"), "get_default_model", lambda: None
    )
    seen: list = []

    def launch(**kwargs):
        seen.append(kwargs.get("parent_allow_hosts", "MISSING"))
        return MagicMock()

    monkeypatch.setattr(subagent_execution, "_run_subagent_subprocess", launch)
    monkeypatch.setattr(subagent_execution, "_monitor_subprocess", lambda *a: None)

    def run_parent():
        _url_safety.set_session_allow_hosts(["docs.python.org"])
        api.subagent(
            "hosts-planner",
            "plan",
            mode="planner",
            subtasks=[{"id": "v", "description": "check it", "role": "verify"}],
            use_subprocess=False,
        )

    try:
        copy_context().run(run_parent)
        deadline = time.time() + 10
        while not seen and time.time() < deadline:
            time.sleep(0.05)
        assert seen == [["docs.python.org"]]
    finally:
        with _subagents_lock:
            _subagents[:] = [
                s for s in _subagents if not s.agent_id.startswith("hosts-planner")
            ]


@pytest.mark.parametrize(
    ("saved", "current", "expected"),
    [
        # Continuation from a context where the ContextVar is unset must not
        # lose the original restriction.
        (["docs.python.org"], None, ["docs.python.org"]),
        # A narrower current restriction still applies.
        (None, ["a.com"], ["a.com"]),
        # The continuation cannot widen the saved list.
        (["a.com"], ["a.com", "b.com"], ["a.com"]),
    ],
)
def test_continue_keeps_saved_allow_hosts(
    tmp_path, monkeypatch, saved, current, expected
):
    from gptme.tools.subagent.types import Subagent

    child = Subagent(
        "hosts-continue",
        "task",
        None,
        tmp_path,
        None,
        execution_mode="subprocess",
        parent_allow_hosts=saved,
    )
    monkeypatch.setattr(api, "_find_subagent", lambda *a, **kw: child)
    monkeypatch.setattr(Subagent, "continuation_blocker", lambda *a, **kw: None)
    monkeypatch.setattr(api, "get_session_allowlist", lambda: None)
    captured = []

    def launch(**kwargs):
        captured.append(kwargs["parent_allow_hosts"])
        return MagicMock()

    monkeypatch.setattr(api._exec, "_run_subagent_subprocess", launch)
    monkeypatch.setattr(api._exec, "_monitor_subprocess", lambda *a: None)
    with _subagents_lock:
        _subagents.append(child)

    def run_parent():
        _url_safety.set_session_allow_hosts(current)
        api.subagent_continue("hosts-continue", "continue")

    try:
        copy_context().run(run_parent)
        continued = next(
            s for s in reversed(_subagents) if s.agent_id == "hosts-continue"
        )
        assert continued.thread is not None
        continued.thread.join(timeout=10)
        assert captured == [expected]
        assert continued.parent_allow_hosts == expected
    finally:
        with _subagents_lock:
            _subagents[:] = [s for s in _subagents if s.agent_id != "hosts-continue"]


@pytest.mark.parametrize("hosts", [["docs.python.org"], []])
def test_subagent_acp_rejects_parent_allow_hosts(tmp_path, monkeypatch, hosts):
    """ACP cannot enforce --allow-hosts, so launching an ACP child must fail closed."""
    monkeypatch.setattr(api, "get_session_allowlist", lambda: None)
    monkeypatch.setattr(
        importlib.import_module("gptme.cli.main"),
        "get_logdir",
        lambda name: tmp_path / name,
    )
    monkeypatch.setattr(
        importlib.import_module("gptme.llm.models"), "get_default_model", lambda: None
    )

    def run_parent():
        _url_safety.set_session_allow_hosts(hosts)
        with pytest.raises(
            ValueError, match="ACP cannot enforce the parent host allowlist"
        ):
            api.subagent("hosts-acp", "task", use_acp=True)

    # A refused call must not drop the outcome of an earlier run with this ID.
    earlier = ReturnType("timeout", "ran out of time")
    monkeypatch.setitem(api._subagent_results, "hosts-acp", earlier)
    try:
        copy_context().run(run_parent)
        assert api._subagent_results.get("hosts-acp") is earlier
    finally:
        with _subagents_lock:
            _subagents[:] = [s for s in _subagents if s.agent_id != "hosts-acp"]


@pytest.mark.parametrize(
    ("saved", "current"),
    [
        (None, ["docs.python.org"]),
        (None, []),
        (["docs.python.org"], None),
    ],
)
def test_subagent_continue_acp_rejects_parent_allow_hosts(
    tmp_path, monkeypatch, saved, current
):
    """Continuing an ACP subagent must also fail closed when a host allowlist applies."""
    from gptme.tools.subagent.types import Subagent

    child = Subagent(
        "hosts-acp-continue",
        "task",
        None,
        tmp_path,
        None,
        use_acp=True,
        execution_mode="acp",
        parent_allow_hosts=saved,
    )
    monkeypatch.setattr(api, "_find_subagent", lambda *a, **kw: child)
    monkeypatch.setattr(Subagent, "continuation_blocker", lambda *a, **kw: None)
    monkeypatch.setattr(api, "get_session_allowlist", lambda: None)
    with _subagents_lock:
        _subagents.append(child)

    def run_parent():
        _url_safety.set_session_allow_hosts(current)
        with pytest.raises(
            ValueError, match="ACP cannot enforce the parent host allowlist"
        ):
            api.subagent_continue("hosts-acp-continue", "continue")

    try:
        copy_context().run(run_parent)
    finally:
        with _subagents_lock:
            _subagents[:] = [
                s for s in _subagents if s.agent_id != "hosts-acp-continue"
            ]
