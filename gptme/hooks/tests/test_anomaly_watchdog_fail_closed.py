"""anomaly_watchdog block mode fails closed when a check raises.

The hook registry logs and skips a raising hook, so an exception inside the
watchdog used to let the very call it should judge run unexamined.
"""

from __future__ import annotations

import inspect
import os
from types import SimpleNamespace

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
    from ... import config
    from ...logmanager import LogManager

    monkeypatch.setattr(LogManager, "get_current_log", classmethod(lambda cls: None))
    monkeypatch.setattr(config, "get_config", lambda: SimpleNamespace())
    monkeypatch.setenv("GPTME_ANOMALY_WATCHDOG", "block")
    monkeypatch.setenv("GPTME_ANOMALY_ALLOWED_DIRS", "")
    monkeypatch.setenv("GPTME_ANOMALY_ALLOWED_HOSTS", "")
    monkeypatch.delenv("GPTME_ANOMALY_WRITE_LIMIT", raising=False)
    monkeypatch.delenv("GPTME_ANOMALY_WRITE_WINDOW", raising=False)
    monkeypatch.setattr(anomaly_watchdog, "_write_times_by_session", {})
    old = get_registry()
    set_registry(HookRegistry())
    try:
        anomaly_watchdog.register()
        yield
    finally:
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
    # The denial names the cause so the model can correct the call.
    assert "RuntimeError" in data.denials[0]
    assert "'unexpected input'" in data.denials[0]


def test_unresolvable_inside_path_denies(registry, tmp_path):
    # Inside the workspace, scope_escape cannot mask a broken error handler.
    tu = ToolUse("save", None, None, {"path": str(tmp_path / "a\x00b"), "content": "x"})
    data = _pre(tu, tmp_path)
    assert data.denied
    assert "check failed (fail closed)" in data.denials[0]


def test_registry_ignores_user_config(monkeypatch):
    from ... import config

    monkeypatch.delenv("GPTME_ANOMALY_WRITE_LIMIT", raising=False)
    user_config = SimpleNamespace(
        user=SimpleNamespace(plugin={"anomaly_watchdog": {"write_limit": 73}}),
        project=None,
    )
    monkeypatch.setattr(config, "get_config", lambda: user_config)
    # Exercise fixture setup/teardown with a real config-to-env mapping.
    with monkeypatch.context() as isolated:
        setup = inspect.unwrap(registry)(isolated)
        try:
            next(setup)
            assert "GPTME_ANOMALY_WRITE_LIMIT" not in os.environ
        finally:
            setup.close()
    assert "GPTME_ANOMALY_WRITE_LIMIT" not in os.environ


@pytest.mark.parametrize("tool", ["browser", "browser.read_url", "read_web"])
@pytest.mark.parametrize("mode", ["block", "warn"])
@pytest.mark.parametrize("transport", ["kwargs", "args", "content"])
def test_url_parse_error_is_reported(
    registry, tmp_path, monkeypatch, tool, mode, transport
):
    monkeypatch.setenv("GPTME_ANOMALY_WATCHDOG", mode)
    url = "http://[invalid/"
    tu = ToolUse(
        tool,
        [url] if transport == "args" else None,
        url if transport == "content" else None,
        {"url": url} if transport == "kwargs" else None,
    )
    data = ToolExecutePreData(workspace=tmp_path, tool_use=tu)
    messages = list(trigger_hook(HookType.TOOL_EXECUTE_PRE, data))
    assert data.denied == (mode == "block")
    if mode == "block":
        assert "check failed (fail closed)" in data.denials[0]
        assert not messages
    else:
        assert len(messages) == 1
        assert "check failed (reported only, call allowed)" in messages[0].content
        assert "fail closed" not in messages[0].content


def test_whitespace_browser_content_is_not_an_error(registry, tmp_path):
    assert not _pre(ToolUse("browser", None, "  \n \n"), tmp_path).denied


def test_non_str_path_denial_names_the_error(registry, tmp_path):
    # An MCP call with a non-str ``path`` raises in Path(); the denial must say
    # why, not just report a reasonless policy block.
    tu = ToolUse("save", None, None, {"path": 123, "content": "x"})  # type: ignore[dict-item]
    data = _pre(tu, tmp_path)
    assert data.denied
    assert "check failed (fail closed): TypeError" in data.denials[0]
