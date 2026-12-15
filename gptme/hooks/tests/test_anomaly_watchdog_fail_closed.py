"""anomaly_watchdog block mode fails closed when a check raises.

The hook registry logs and skips a raising hook, so an exception inside the
watchdog used to let the very call it should judge run unexamined.
"""

from __future__ import annotations

import pytest

from ...tools.base import ToolUse
from .. import (
    HookRegistry,
    HookType,
    anomaly_watchdog,
    get_registry,
    set_registry,
    trigger_hook,
)
from ..types import ToolExecutePreData


@pytest.fixture
def registry(monkeypatch):
    from ...logmanager import LogManager

    monkeypatch.setattr(LogManager, "get_current_log", classmethod(lambda cls: None))
    monkeypatch.setenv("GPTME_ANOMALY_WATCHDOG", "block")
    old = get_registry()
    set_registry(HookRegistry())
    anomaly_watchdog.register()
    yield
    set_registry(old)


def _pre(tool_use, workspace):
    data = ToolExecutePreData(workspace=workspace, tool_use=tool_use)
    list(trigger_hook(HookType.TOOL_EXECUTE_PRE, data))
    return data


def test_raising_check_denies_in_block_mode(registry, tmp_path, monkeypatch):
    def boom(*_args):
        raise RuntimeError("unexpected input")

    monkeypatch.setattr(anomaly_watchdog, "_check_scope_escape", boom)
    data = _pre(
        ToolUse("save", None, None, {"path": "/etc/x", "content": "x"}), tmp_path
    )
    assert data.denied


def test_unresolvable_outside_path_denies(registry, tmp_path):
    # A NUL byte makes Path.resolve() raise inside the scope check.
    tu = ToolUse("save", None, None, {"path": "/etc/a\x00b", "content": "x"})
    assert _pre(tu, tmp_path).denied


def test_whitespace_browser_content_is_not_an_error(registry, tmp_path):
    assert not _pre(ToolUse("browser", None, "  \n \n"), tmp_path).denied
