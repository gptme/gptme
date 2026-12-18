"""aw_watcher_agent heartbeats follow the call's real outcome.

Runs real ``ToolUse.execute`` calls with stub tools through the real hook
registry: a call denied at TOOL_EXECUTE_PRE must not leave a start entry, and a
tool-reported failure (``tool_status: failed``, e.g. a shell timeout) must not
be reported as ``success``.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from gptme.hooks import (
    HookRegistry,
    HookType,
    get_registry,
    register_hook,
    set_registry,
)
from gptme.hooks import aw_watcher_agent as aw
from gptme.hooks.server_confirm import current_session_id
from gptme.message import Message
from gptme.tools.base import ToolSpec, ToolUse


def _ok(code, args, kwargs):
    yield Message("system", "ran")


def _failed(code, args, kwargs):
    yield Message("system", "Command timed out", metadata={"tool_status": "failed"})


SPECS = {
    name: ToolSpec(name=name, desc="", execute=fn, block_types=[name])
    for name, fn in (("okay", _ok), ("timeout", _failed))
}


@pytest.fixture
def heartbeats(monkeypatch):
    monkeypatch.setenv("GPTME_AW_WATCHER_AGENT", "1")
    monkeypatch.setattr("gptme.tools.get_tool", SPECS.get)
    calls: list[list[str]] = []
    monkeypatch.setattr(aw, "_run_aw", calls.append)
    monkeypatch.setattr(aw, "get_default_model", lambda: None, raising=False)
    token = current_session_id.set("sess-1")
    aw_token = aw._tool_start_times_var.set(None)
    old = get_registry()
    set_registry(HookRegistry())
    aw.register()
    try:
        yield calls
    finally:
        set_registry(old)
        aw._tool_start_times_var.reset(aw_token)
        current_session_id.reset(token)


def _run(tool: str) -> None:
    list(ToolUse(tool, [], "x", call_id="c1").execute(workspace=Path.cwd()))


def _status(calls: list[list[str]]) -> list[str]:
    return [a[a.index("--status") + 1] for a in calls if "emit-activity" in a]


def test_success_reported_as_success(heartbeats):
    _run("okay")
    assert _status(heartbeats) == ["success"]


def test_tool_reported_failure_is_not_success(heartbeats):
    _run("timeout")
    assert _status(heartbeats) == ["error"]


def test_denied_call_leaves_no_start_entry(heartbeats):
    def deny(data):
        data.deny("policy")
        return
        yield

    register_hook("test.deny", HookType.TOOL_EXECUTE_PRE, deny, priority=500)
    _run("okay")
    assert _status(heartbeats) == []
    assert not (aw._tool_start_times_var.get() or {})
