"""Subagents inherit the parent session's confirmation mode (#6729)."""

import subprocess
import threading
from pathlib import Path

import pytest

import gptme.chat as gptme_chat
from gptme.config import ChatConfig
from gptme.executor import prepare_execution_environment
from gptme.hooks import HookType, clear_hooks, get_hooks, init_hooks, register_hook
from gptme.hooks.confirm import (
    SUBAGENT_FAIL_CLOSED_HOOK,
    SUBAGENT_REQUIRE_CONFIRMATION_ENV,
    ConfirmationResult,
    get_confirmation,
    record_chat_confirmation_mode,
    register_subagent_fail_closed_confirm,
    session_requires_confirmation,
    set_session_requires_confirmation,
    subagent_thread,
)
from gptme.tools import init_tools
from gptme.tools.base import ToolUse
from gptme.tools.subagent import execution as subagent_execution


class _Stop(Exception):
    pass


@pytest.fixture(autouse=True)
def _reset_mode():
    set_session_requires_confirmation(False)
    yield
    set_session_requires_confirmation(False)


def _run_parent_then_thread_subagent(
    monkeypatch,
    tmp_path: Path,
    *,
    interactive: bool,
    no_confirm: bool,
    call: ToolUse,
) -> dict:
    """Run the real parent chat() and then a real thread-mode subagent.

    Both sessions stop at SESSION_START, right after hooks are set up, and the
    confirmation decision for the given call is recorded there.
    """
    ws = tmp_path
    (ws / "log").mkdir()
    (ws / "child").mkdir()
    results: dict = {}
    real_trigger = gptme_chat.trigger_hook

    def probe(hook_type, *args, **kwargs):
        if hook_type == HookType.SESSION_START:
            name = threading.current_thread().name
            results[name] = (
                [h.name for h in get_hooks(HookType.TOOL_CONFIRM)],
                get_confirmation(call, workspace=ws),
            )
            raise _Stop
        return real_trigger(hook_type, *args, **kwargs)

    monkeypatch.setattr(gptme_chat, "trigger_hook", probe)
    monkeypatch.chdir(ws)
    cfg = ChatConfig(tools=["shell", "save", "read", "subagent"])
    prepare_execution_environment(workspace=ws, tools=cfg.tools, chat_config=cfg)
    init_tools(cfg.tools)

    try:
        gptme_chat.chat(
            [],
            [],
            logdir=ws / "log",
            workspace=ws,
            model=None,
            interactive=interactive,
            no_confirm=no_confirm,
            tool_format="markdown",
        )
    except _Stop:
        pass

    def run_child():
        try:
            subagent_execution._create_subagent_thread(
                "task",
                ws / "child",
                None,
                "full",
                None,
                ws,
                parent_tool_allowlist=cfg.tools,
            )
        except _Stop:
            pass

    t = threading.Thread(target=run_child, name="subagent")
    t.start()
    t.join()
    return results


SHELL_CALL = ToolUse("shell", [], "touch /tmp/gptme_6729_marker")


def test_interactive_parent_thread_subagent_fails_closed(monkeypatch, tmp_path):
    results = _run_parent_then_thread_subagent(
        monkeypatch, tmp_path, interactive=True, no_confirm=False, call=SHELL_CALL
    )
    # Under pytest init() may already have run non-interactively, so the parent
    # registry is not asserted here; the recorded mode drives the child.
    child_hooks, child_result = results["subagent"]
    assert SUBAGENT_FAIL_CLOSED_HOOK in child_hooks
    assert "guardrails" in child_hooks
    assert "shell.allowlist" in child_hooks
    assert "cli_confirm" not in child_hooks
    assert child_result.action.name == "SKIP"
    assert "requires confirmation" in (child_result.message or "")
    # The parent's registry is not affected by the child thread.
    assert SUBAGENT_FAIL_CLOSED_HOOK not in [
        h.name for h in get_hooks(HookType.TOOL_CONFIRM)
    ]


def test_interactive_parent_thread_subagent_allows_allowlisted_shell(
    monkeypatch, tmp_path
):
    results = _run_parent_then_thread_subagent(
        monkeypatch,
        tmp_path,
        interactive=True,
        no_confirm=False,
        call=ToolUse("shell", [], "ls -la"),
    )
    child_hooks, child_result = results["subagent"]
    assert SUBAGENT_FAIL_CLOSED_HOOK in child_hooks
    assert child_result.action.name == "CONFIRM"


def test_interactive_parent_thread_subagent_allows_readonly_tools(
    monkeypatch, tmp_path
):
    results = _run_parent_then_thread_subagent(
        monkeypatch,
        tmp_path,
        interactive=True,
        no_confirm=False,
        call=ToolUse("read", ["README.md"], None),
    )
    child_hooks, child_result = results["subagent"]
    assert SUBAGENT_FAIL_CLOSED_HOOK in child_hooks
    assert child_result.action.name == "CONFIRM"


def test_autonomous_parent_thread_subagent_auto_confirms(monkeypatch, tmp_path):
    results = _run_parent_then_thread_subagent(
        monkeypatch, tmp_path, interactive=False, no_confirm=True, call=SHELL_CALL
    )
    child_hooks, child_result = results["subagent"]
    assert SUBAGENT_FAIL_CLOSED_HOOK not in child_hooks
    assert child_result.action.name == "CONFIRM"


def test_interactive_parent_with_no_confirm_subagent_auto_confirms(
    monkeypatch, tmp_path
):
    results = _run_parent_then_thread_subagent(
        monkeypatch, tmp_path, interactive=True, no_confirm=True, call=SHELL_CALL
    )
    assert "cli_confirm" not in results["MainThread"][0]
    child_hooks, child_result = results["subagent"]
    assert SUBAGENT_FAIL_CLOSED_HOOK not in child_hooks
    assert child_result.action.name == "CONFIRM"


@pytest.fixture()
def captured_subprocess(monkeypatch):
    captured: dict = {}

    class _FakePopen:
        def __init__(self, *args, **kwargs):
            captured["cmd"] = list(args[0])
            captured["env"] = dict(kwargs.get("env") or {})
            raise RuntimeError("stop before spawn")

    monkeypatch.setattr(subprocess, "Popen", _FakePopen)
    return captured


def _launch(tmp_path: Path, name: str) -> None:
    logdir = tmp_path / name
    logdir.mkdir()
    with pytest.raises(RuntimeError, match="stop before spawn"):
        subagent_execution._run_subagent_subprocess(
            prompt="task", logdir=logdir, model=None, workspace=tmp_path
        )


def test_subprocess_subagent_respects_interactive_parent(captured_subprocess, tmp_path):
    set_session_requires_confirmation(True)
    _launch(tmp_path, "subagent-confirm")
    cmd = captured_subprocess["cmd"]
    assert "--no-confirm" not in cmd
    assert "-n" in cmd  # still non-interactive: never waits on stdin
    assert "--name=subagent-confirm" in cmd
    assert captured_subprocess["env"][SUBAGENT_REQUIRE_CONFIRMATION_ENV] == "1"


def test_subprocess_subagent_autonomous_parent_unchanged(
    captured_subprocess, tmp_path, monkeypatch
):
    # A stale marker in this process's environment must not leak to the child.
    monkeypatch.setenv(SUBAGENT_REQUIRE_CONFIRMATION_ENV, "1")
    set_session_requires_confirmation(False)
    _launch(tmp_path, "subagent-auto")
    cmd = captured_subprocess["cmd"]
    assert "--no-confirm" in cmd
    assert "-n" in cmd
    assert SUBAGENT_REQUIRE_CONFIRMATION_ENV not in captured_subprocess["env"]


def test_subprocess_child_registers_fail_closed_hook(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("GPTME_SUBAGENT_AGENT_ID", "child")
    monkeypatch.setenv(SUBAGENT_REQUIRE_CONFIRMATION_ENV, "1")
    clear_hooks()
    init_hooks(interactive=False, no_confirm=True)
    names = [h.name for h in get_hooks(HookType.TOOL_CONFIRM)]
    assert SUBAGENT_FAIL_CLOSED_HOOK in names
    assert get_confirmation(SHELL_CALL, workspace=tmp_path).action.name == "SKIP"
    # Read-only builtin tools are confirmed like at the CLI prompt.
    assert (
        get_confirmation(
            ToolUse("vision", ["README.md"], None), workspace=tmp_path
        ).action.name
        == "CONFIRM"
    )


def test_subprocess_child_without_marker_auto_confirms(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("GPTME_SUBAGENT_AGENT_ID", "child")
    monkeypatch.delenv(SUBAGENT_REQUIRE_CONFIRMATION_ENV, raising=False)
    clear_hooks()
    init_hooks(interactive=False, no_confirm=True)
    names = [h.name for h in get_hooks(HookType.TOOL_CONFIRM)]
    assert SUBAGENT_FAIL_CLOSED_HOOK not in names
    assert get_confirmation(SHELL_CALL, workspace=tmp_path).action.name == "CONFIRM"


def test_marker_ignored_outside_managed_subprocess(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("GPTME_SUBAGENT_AGENT_ID", raising=False)
    monkeypatch.setenv(SUBAGENT_REQUIRE_CONFIRMATION_ENV, "1")
    clear_hooks()
    init_hooks(interactive=False, no_confirm=True)
    names = [h.name for h in get_hooks(HookType.TOOL_CONFIRM)]
    assert SUBAGENT_FAIL_CLOSED_HOOK not in names


def test_nested_subagent_keeps_fail_closed_mode(monkeypatch):
    """A thread subagent's own chat() must not reset the parent's mode."""
    set_session_requires_confirmation(True)
    with subagent_thread():
        record_chat_confirmation_mode(interactive=False, no_confirm=True)
        assert session_requires_confirmation()
        with subagent_thread():
            record_chat_confirmation_mode(interactive=False, no_confirm=True)
        assert session_requires_confirmation()
    # A later top-level autonomous session does reset it.
    monkeypatch.delenv("GPTME_SUBAGENT_AGENT_ID", raising=False)
    record_chat_confirmation_mode(interactive=False, no_confirm=True)
    assert not session_requires_confirmation()


def test_subprocess_child_chat_takes_mode_from_environment(monkeypatch):
    monkeypatch.setenv("GPTME_SUBAGENT_AGENT_ID", "child")
    monkeypatch.setenv(SUBAGENT_REQUIRE_CONFIRMATION_ENV, "1")
    # -n forces the child non-interactive, which implies no_confirm.
    record_chat_confirmation_mode(interactive=False, no_confirm=True)
    assert session_requires_confirmation()
    monkeypatch.delenv(SUBAGENT_REQUIRE_CONFIRMATION_ENV)
    record_chat_confirmation_mode(interactive=False, no_confirm=True)
    assert not session_requires_confirmation()


def test_fail_closed_hook_runs_after_approving_hooks(tmp_path):
    """Hooks that approve a call are consulted before the fail-closed hook."""

    def approve(tool_use, preview=None, workspace=None):
        if tool_use.tool == "shell" and tool_use.content == "make test":
            return ConfirmationResult.confirm()
        return None

    register_hook("test.approver", HookType.TOOL_CONFIRM, approve, 10)
    register_subagent_fail_closed_confirm()
    assert (
        get_confirmation(
            ToolUse("shell", [], "make test"), workspace=tmp_path
        ).action.name
        == "CONFIRM"
    )
    assert (
        get_confirmation(
            ToolUse("shell", [], "rm -rf build"), workspace=tmp_path
        ).action.name
        == "SKIP"
    )
