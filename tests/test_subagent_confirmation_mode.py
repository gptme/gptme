"""Subagents inherit the parent session's confirmation mode (#6729)."""

import importlib
import shutil
import subprocess
import sys
import threading
from pathlib import Path

import pytest

from gptme.config import ChatConfig
from gptme.executor import prepare_execution_environment
from gptme.hooks import (
    HookType,
    clear_hooks,
    get_hooks,
    get_registry,
    init_hooks,
    register_hook,
)
from gptme.hooks.confirm import (
    SUBAGENT_FAIL_CLOSED_HOOK,
    SUBAGENT_REQUIRE_CONFIRMATION_ENV,
    ConfirmAction,
    ConfirmationResult,
    get_confirmation,
    record_chat_confirmation_mode,
    register_subagent_fail_closed_confirm,
    reset_auto_confirm,
    session_requires_confirmation,
    set_auto_confirm,
    set_confirmation_waived,
    set_session_requires_confirmation,
    subagent_fail_closed_confirm,
    subagent_thread,
)
from gptme.tools import init_tools
from gptme.tools.base import ToolUse
from gptme.tools.subagent import execution as subagent_execution

# gptme lazily exports the chat() function under the name of this module.
gptme_chat = importlib.import_module("gptme.chat")


class _Stop(Exception):
    pass


@pytest.fixture(autouse=True)
def _reset_mode(monkeypatch):
    # Start clean and restore exact values, including ContextVar defaults, so
    # neither inherited approvals nor this module's mode affect another test.
    from contextvars import ContextVar

    from gptme import init as gptme_init
    from gptme.hooks import HookRegistry, set_registry

    confirm_mod = importlib.import_module("gptme.hooks.confirm")
    registry = get_registry()
    set_registry(HookRegistry())
    for name in ("_context_requires_confirmation", "_context_is_server"):
        monkeypatch.setattr(confirm_mod, name, ContextVar(name, default=None))
    monkeypatch.setattr(
        confirm_mod, "_confirmation_waived", ContextVar("waived", default=False)
    )
    monkeypatch.setattr(confirm_mod, "_session_requires_confirmation", False)
    monkeypatch.setattr(confirm_mod, "_session_is_server", False)
    monkeypatch.setattr(
        confirm_mod, "_auto_override", ContextVar("auto_override", default=None)
    )
    monkeypatch.setattr(gptme_init, "_init_done", gptme_init._init_done)
    try:
        yield
    finally:
        set_registry(registry)


def _isolate_startup(monkeypatch) -> None:
    """Keep init() off the machine's credentials, config and stdin.

    Starts from a fresh init state and stubs the startup steps that read user
    config, ask for project trust or an API key, or discover plugins. Tool and
    hook registration still run for real.
    """
    from gptme import init as gptme_init

    monkeypatch.setattr(gptme_init, "_init_done", False)
    monkeypatch.setattr(gptme_init, "load_user_dotenv", lambda: None)
    monkeypatch.setattr(gptme_init, "_check_project_trust", lambda *a, **k: True)
    monkeypatch.setattr(gptme_init, "_init_plugins", lambda: None)
    monkeypatch.setattr(gptme_init, "init_model", lambda *a, **k: None)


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
    _isolate_startup(monkeypatch)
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
                parent_allow_hosts=None,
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
            prompt="task",
            logdir=logdir,
            model=None,
            workspace=tmp_path,
            parent_allow_hosts=None,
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


@pytest.mark.parametrize("native", [False, True])
def test_fail_closed_hook_runs_after_approving_hooks(tmp_path, native):
    """Hooks that approve a call are consulted before the fail-closed hook."""

    def approve(tool_use, preview=None, workspace=None):
        command = (tool_use.kwargs or {}).get("command", tool_use.content)
        if tool_use.tool == "shell" and command == "make test":
            return ConfirmationResult.confirm()
        return None

    def call(command):
        return ToolUse(
            "shell",
            [],
            None if native else command,
            kwargs={"command": command} if native else None,
        )

    register_hook("test.approver", HookType.TOOL_CONFIRM, approve, 10)
    register_subagent_fail_closed_confirm()
    assert (
        get_confirmation(call("make test"), workspace=tmp_path).action.name == "CONFIRM"
    )
    assert (
        get_confirmation(call("rm -rf build"), workspace=tmp_path).action.name == "SKIP"
    )


def _run_init_then_thread_subagent(
    monkeypatch,
    tmp_path: Path,
    *,
    interactive: bool,
    no_confirm: bool,
    call: ToolUse,
    server: bool = False,
) -> dict:
    """Like a TUI session: init() directly, then step(), never chat()."""
    from gptme.init import init

    ws = tmp_path
    (ws / "child").mkdir()
    monkeypatch.chdir(ws)
    _isolate_startup(monkeypatch)
    tools = ["shell", "save", "read", "subagent"]
    cfg = ChatConfig(tools=tools)
    prepare_execution_environment(workspace=ws, tools=tools, chat_config=cfg)
    init(None, interactive, tools, "markdown", no_confirm=no_confirm, server=server)

    results: dict = {}

    def run_child():
        try:
            subagent_execution._create_subagent_thread(
                "task",
                ws / "child",
                None,
                "full",
                None,
                ws,
                parent_tool_allowlist=tools,
                parent_allow_hosts=None,
            )
        except BaseException as e:  # record failures instead of hanging
            results["error"] = e

    # Stop the child at SESSION_START and record its confirmation decision.
    real_trigger = gptme_chat.trigger_hook

    def probe(hook_type, *args, **kwargs):
        if hook_type == HookType.SESSION_START:
            results["subagent"] = (
                [h.name for h in get_hooks(HookType.TOOL_CONFIRM)],
                get_confirmation(call, workspace=ws),
            )
            raise _Stop
        return real_trigger(hook_type, *args, **kwargs)

    monkeypatch.setattr(gptme_chat, "trigger_hook", probe)
    t = threading.Thread(target=run_child, name="subagent")
    t.start()
    t.join()
    return results


def test_tui_style_init_interactive_subagent_fails_closed(monkeypatch, tmp_path):
    results = _run_init_then_thread_subagent(
        monkeypatch, tmp_path, interactive=True, no_confirm=False, call=SHELL_CALL
    )
    assert "error" not in results or isinstance(results["error"], _Stop)
    child_hooks, child_result = results["subagent"]
    assert SUBAGENT_FAIL_CLOSED_HOOK in child_hooks
    assert child_result.action.name == "SKIP"


def test_tui_style_init_no_confirm_subagent_auto_confirms(monkeypatch, tmp_path):
    results = _run_init_then_thread_subagent(
        monkeypatch, tmp_path, interactive=True, no_confirm=True, call=SHELL_CALL
    )
    child_hooks, child_result = results["subagent"]
    assert SUBAGENT_FAIL_CLOSED_HOOK not in child_hooks
    assert child_result.action.name == "CONFIRM"


def test_init_records_mode_on_reentry(monkeypatch):
    """init() records the mode even when it returns early (_init_done)."""
    from gptme import init as gptme_init

    monkeypatch.delenv("GPTME_SUBAGENT_AGENT_ID", raising=False)
    monkeypatch.setattr(gptme_init, "_init_done", True)
    gptme_init.init(None, True, None, "markdown", no_confirm=False)
    assert session_requires_confirmation()
    gptme_init.init(None, True, None, "markdown", no_confirm=True)
    assert not session_requires_confirmation()


def test_chat_py_stays_under_line_limit():
    chat_py = Path(gptme_chat.__file__ or "")
    assert len(chat_py.read_text(encoding="utf-8").splitlines()) < 2000


def _skip_with(result: ConfirmationResult):
    def fake(*args, **kwargs):
        return result

    return fake


def test_ipython_skip_preserves_confirmation_message(monkeypatch):
    from gptme.constants import DECLINED_CONTENT
    from gptme.tools import python as python_tool

    reason = "Skipped ipython: this call requires confirmation"
    monkeypatch.setattr(
        python_tool, "get_confirmation", _skip_with(ConfirmationResult.skip(reason))
    )
    msgs = list(python_tool.execute_python("print(1)", [], None))
    assert [m.content for m in msgs] == [reason, DECLINED_CONTENT]


GENERIC_SKIPS = [
    ConfirmationResult.skip(),  # default message "Operation skipped"
    ConfirmationResult.skip("Declined by user"),  # boolean False hook return
    ConfirmationResult(action=ConfirmAction.SKIP, message=None),
    ConfirmationResult.skip("Execution declined by user"),
]


@pytest.mark.parametrize("result", GENERIC_SKIPS)
def test_ipython_generic_decline_is_unchanged(monkeypatch, result):
    from gptme.constants import DECLINED_CONTENT
    from gptme.tools import python as python_tool

    monkeypatch.setattr(python_tool, "get_confirmation", _skip_with(result))
    msgs = list(python_tool.execute_python("print(1)", [], None))
    assert [m.content for m in msgs] == [DECLINED_CONTENT]


def _direct_tool():
    from gptme.tools._direct_call import make_direct_call_tool
    from gptme.tools.base import ToolFunction, ToolSpec

    def fetch(url: str) -> str:
        """Fetch a page."""
        return url

    return make_direct_call_tool(
        ToolSpec(
            name="webby6729",
            desc="function-only",
            functions=[ToolFunction.from_callable(fetch)],
        )
    )


def test_direct_call_skip_preserves_confirmation_message(monkeypatch):
    from gptme.constants import DECLINED_CONTENT
    from gptme.tools import _direct_call

    reason = "Skipped webby6729: this call requires confirmation"
    monkeypatch.setattr(
        _direct_call, "get_confirmation", _skip_with(ConfirmationResult.skip(reason))
    )
    tool = _direct_tool()
    assert tool.execute is not None
    msgs = list(tool.execute('fetch("u")', [], None))
    assert [m.content for m in msgs] == [reason, DECLINED_CONTENT]


@pytest.mark.parametrize("result", GENERIC_SKIPS)
def test_direct_call_generic_decline_is_unchanged(monkeypatch, result):
    from gptme.constants import DECLINED_CONTENT
    from gptme.tools import _direct_call

    monkeypatch.setattr(_direct_call, "get_confirmation", _skip_with(result))
    tool = _direct_tool()
    assert tool.execute is not None
    msgs = list(tool.execute('fetch("u")', [], None))
    assert [m.content for m in msgs] == [DECLINED_CONTENT]


@pytest.mark.parametrize(
    "call",
    [
        ToolUse("shell", [], "touch made-by-child"),
        ToolUse("save", ["made-by-child"], "hi"),
        ToolUse("append", ["made-by-child"], "hi"),
        pytest.param(
            ToolUse("tmux", [], "new-session 'touch made-by-child'"),
            marks=pytest.mark.skipif(not shutil.which("tmux"), reason="needs tmux"),
        ),
    ],
    ids=lambda call: call.tool,
)
def test_skipped_call_tells_the_child_why_and_lets_it_go_on(
    monkeypatch, tmp_path, call
):
    from gptme.constants import DECLINED_CONTENT

    monkeypatch.chdir(tmp_path)
    init_tools([call.tool])
    clear_hooks()
    register_subagent_fail_closed_confirm()

    contents = [msg.content for msg in call.execute()]

    assert any("requires confirmation" in content for content in contents)
    # The chat loop ends the turn on exactly this message.
    assert DECLINED_CONTENT not in contents
    assert not (tmp_path / "made-by-child").exists()


def test_server_style_init_confirming_subagent_fails_closed(monkeypatch, tmp_path):
    """A server/WebUI session with confirmation on: subagents fail closed."""
    results = _run_init_then_thread_subagent(
        monkeypatch,
        tmp_path,
        interactive=False,
        no_confirm=False,
        server=True,
        call=SHELL_CALL,
    )
    assert "error" not in results or isinstance(results["error"], _Stop)
    child_hooks, child_result = results["subagent"]
    assert SUBAGENT_FAIL_CLOSED_HOOK in child_hooks
    assert child_result.action.name == "SKIP"


def test_server_style_init_no_confirm_subagent_auto_confirms(monkeypatch, tmp_path):
    results = _run_init_then_thread_subagent(
        monkeypatch,
        tmp_path,
        interactive=False,
        no_confirm=True,
        server=True,
        call=SHELL_CALL,
    )
    child_hooks, child_result = results["subagent"]
    assert SUBAGENT_FAIL_CLOSED_HOOK not in child_hooks
    assert child_result.action.name == "CONFIRM"


def test_server_confirming_session_propagates_to_subprocess(
    captured_subprocess, tmp_path, monkeypatch
):
    from gptme import init as gptme_init

    _isolate_startup(monkeypatch)
    monkeypatch.delenv("GPTME_SUBAGENT_AGENT_ID", raising=False)
    gptme_init.init(None, False, None, "markdown", no_confirm=False, server=True)
    assert session_requires_confirmation()
    _launch(tmp_path, "subagent-server")
    assert "--no-confirm" not in captured_subprocess["cmd"]
    assert captured_subprocess["env"][SUBAGENT_REQUIRE_CONFIRMATION_ENV] == "server"


def _probe_session_start(monkeypatch, results: dict, call: ToolUse, ws: Path) -> None:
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


_REAL_THREAD_START = threading.Thread.start


def _deferred_threads(monkeypatch) -> list[threading.Thread]:
    """Hold subagent threads until the test starts them."""
    pending: list[threading.Thread] = []
    monkeypatch.setattr(threading.Thread, "start", lambda self: pending.append(self))
    return pending


def _run_deferred(pending: list[threading.Thread]) -> None:
    threads = list(pending)
    pending.clear()
    for t in threads:
        _REAL_THREAD_START(t)
    for t in threads:
        t.join(30)


def _setup_session(monkeypatch, tmp_path: Path) -> None:

    monkeypatch.chdir(tmp_path)
    _isolate_startup(monkeypatch)
    tools = ["shell", "save", "read", "subagent"]
    cfg = ChatConfig(tools=tools)
    prepare_execution_environment(workspace=tmp_path, tools=tools, chat_config=cfg)


def test_concurrent_sessions_keep_their_own_confirmation_mode(monkeypatch, tmp_path):
    """An autonomous session's init() must not downgrade a confirming session."""
    from gptme.init import init
    from gptme.tools.subagent import api as subagent_api

    _setup_session(monkeypatch, tmp_path)
    monkeypatch.delenv("GPTME_SUBAGENT_AGENT_ID", raising=False)
    results: dict = {}
    _probe_session_start(monkeypatch, results, SHELL_CALL, tmp_path)

    a_ready, b_done = threading.Event(), threading.Event()
    errors: list = []

    def session_a():
        try:
            init(None, True, None, "markdown", no_confirm=False)
            assert session_requires_confirmation()
            a_ready.set()
            assert b_done.wait(10)
            # B recorded an autonomous mode in between.
            assert session_requires_confirmation()
            pending = _deferred_threads(monkeypatch)
            subagent_api._spawn_subagent("conc-a", "task", use_subprocess=False)
            _run_deferred(pending)
        except BaseException as e:
            errors.append(e)
            a_ready.set()
            b_done.set()

    def session_b():
        try:
            assert a_ready.wait(10)
            init(None, False, None, "markdown", no_confirm=True)
            assert not session_requires_confirmation()
        except BaseException as e:
            errors.append(e)
        finally:
            b_done.set()

    ta = threading.Thread(target=session_a, name="session-a")
    tb = threading.Thread(target=session_b, name="session-b")
    ta.start()
    tb.start()
    ta.join(30)
    tb.join(30)
    assert not errors, errors
    child = [v for k, v in results.items() if k not in ("session-a", "session-b")]
    assert child, results
    child_hooks, child_result = child[0]
    assert SUBAGENT_FAIL_CLOSED_HOOK in child_hooks
    assert child_result.action.name == "SKIP"


def test_thread_subagent_captures_mode_at_spawn(monkeypatch, tmp_path):
    """Flipping the mode after spawn, before the child runs, has no effect."""
    from gptme.init import init
    from gptme.tools.subagent import api as subagent_api

    _setup_session(monkeypatch, tmp_path)
    monkeypatch.delenv("GPTME_SUBAGENT_AGENT_ID", raising=False)
    results: dict = {}
    _probe_session_start(monkeypatch, results, SHELL_CALL, tmp_path)
    init(None, True, None, "markdown", no_confirm=False)
    pending = _deferred_threads(monkeypatch)
    subagent_api._spawn_subagent("eager-thread", "task", use_subprocess=False)
    assert pending
    set_session_requires_confirmation(False)
    _run_deferred(pending)
    assert len(results) == 1, results
    child_hooks, child_result = next(iter(results.values()))
    assert SUBAGENT_FAIL_CLOSED_HOOK in child_hooks
    assert child_result.action.name == "SKIP"


def test_subprocess_subagent_captures_mode_at_spawn(
    monkeypatch, tmp_path, captured_subprocess
):
    from gptme.init import init
    from gptme.tools.subagent import api as subagent_api

    _setup_session(monkeypatch, tmp_path)
    monkeypatch.delenv("GPTME_SUBAGENT_AGENT_ID", raising=False)
    init(None, True, None, "markdown", no_confirm=False)
    pending = _deferred_threads(monkeypatch)
    subagent_api._spawn_subagent("eager-sub", "task", use_subprocess=True)
    assert pending
    set_session_requires_confirmation(False)
    _run_deferred(pending)
    assert "cmd" in captured_subprocess, "subprocess was not launched"
    assert "--no-confirm" not in captured_subprocess["cmd"]
    assert captured_subprocess["env"][SUBAGENT_REQUIRE_CONFIRMATION_ENV] == "1"


@pytest.fixture
def _clean_approvals():
    reset_auto_confirm()
    set_confirmation_waived(False)
    yield
    reset_auto_confirm()
    set_confirmation_waived(False)


@pytest.mark.parametrize(
    ("answer", "still_asks"),
    [("y", True), ("a 3", True), ("a", False)],
)
def test_only_an_unlimited_cli_approval_reaches_subagents(
    monkeypatch, tmp_path, captured_subprocess, _clean_approvals, answer, still_asks
):
    """Approving one call, or the next N, is not a free pass for a subagent."""
    from gptme.hooks import cli_confirm

    set_session_requires_confirmation(True)
    monkeypatch.setattr(cli_confirm, "prompt_alert", lambda _prompt: answer)
    assert cli_confirm.cli_confirm_hook(SHELL_CALL).action.name == "CONFIRM"
    assert session_requires_confirmation() is still_asks
    _launch(tmp_path, "subagent-approved")
    assert ("--no-confirm" in captured_subprocess["cmd"]) is not still_asks


def test_nested_thread_subagent_inherits_an_unlimited_approval(
    monkeypatch, tmp_path, _clean_approvals
):
    """A grandchild reads the child's context, not the process-wide fallback."""
    from gptme.tools.subagent import api as subagent_api

    _setup_session(monkeypatch, tmp_path)
    monkeypatch.delenv("GPTME_SUBAGENT_AGENT_ID", raising=False)
    seen: list[bool] = []
    real_trigger = gptme_chat.trigger_hook

    def probe(hook_type, *args, **kwargs):
        if hook_type == HookType.SESSION_START:
            seen.append(session_requires_confirmation())
            raise _Stop
        return real_trigger(hook_type, *args, **kwargs)

    monkeypatch.setattr(gptme_chat, "trigger_hook", probe)
    set_session_requires_confirmation(True)
    set_auto_confirm(None)
    pending = _deferred_threads(monkeypatch)
    subagent_api._spawn_subagent("approved-child", "task", use_subprocess=False)
    _run_deferred(pending)
    assert seen == [False]


def test_tui_always_answer_reaches_subagents(_clean_approvals):
    """The TUI keeps its own auto-confirm flag; the hook must publish it."""
    pytest.importorskip("textual")
    from types import SimpleNamespace

    from gptme.tui.app import GptmeApp

    set_session_requires_confirmation(True)
    app = SimpleNamespace(auto_confirm=True)
    result = GptmeApp._tui_confirm_hook(app, SHELL_CALL)  # type: ignore[arg-type]
    assert result.action == ConfirmAction.CONFIRM
    assert not session_requires_confirmation()


def test_python_refusal_lets_the_subagent_go_on(monkeypatch):
    """DECLINED_CONTENT would end the child before its model reads the reason."""
    from gptme.tools import _direct_call
    from gptme.tools import python as python_tool

    refusal = subagent_fail_closed_confirm(ToolUse("ipython", [], "print(1)"))
    monkeypatch.setattr(python_tool, "get_confirmation", _skip_with(refusal))
    monkeypatch.setattr(_direct_call, "get_confirmation", _skip_with(refusal))
    direct = _direct_tool()
    assert direct.execute is not None
    for msgs in (
        list(python_tool.execute_python("print(1)", [], None)),
        list(direct.execute('fetch("u")', [], None)),
    ):
        assert [m.content for m in msgs] == [refusal.message]
        assert "requires confirmation" in msgs[0].content


def test_confirmation_waived_resets_after_context(_clean_approvals):
    """confirmation_waived() does not leak past the tool call it wraps."""
    confirm_mod = importlib.import_module("gptme.hooks.confirm")
    set_session_requires_confirmation(True)
    assert session_requires_confirmation() is True

    with confirm_mod.confirmation_waived(True):
        assert session_requires_confirmation() is False
    assert session_requires_confirmation() is True

    with pytest.raises(RuntimeError), confirm_mod.confirmation_waived(True):
        assert session_requires_confirmation() is False
        raise RuntimeError("boom")
    assert session_requires_confirmation() is True


def test_server_subagent_denies_out_of_workspace_read(
    monkeypatch, tmp_path, _clean_approvals
):
    """Confirming server subagents enforce assess_tool_risk() on read (#6729)."""
    from gptme.hooks import HookType, clear_hooks, trigger_hook
    from gptme.hooks.types import ToolExecutePreData
    from gptme.tools import init_tools

    init_tools(["read"])

    confirm_mod = importlib.import_module("gptme.hooks.confirm")
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    inside = workspace / "ok.txt"
    inside.write_text("inside")
    outside = tmp_path / "secret.txt"
    outside.write_text("outside")
    monkeypatch.chdir(workspace)  # as in a subprocess child

    clear_hooks()
    confirm_mod.record_chat_confirmation_mode(
        interactive=False, no_confirm=False, server=True
    )
    assert confirm_mod.session_requires_confirmation() is True
    assert confirm_mod.session_uses_server_read_checks() is True

    confirm_mod.register_subagent_fail_closed_confirm(server_read_checks=True)

    # Read inside workspace is allowed.
    inside_data = ToolExecutePreData(
        tool_use=ToolUse("read", [str(inside)], ""),
        workspace=workspace,
    )
    list(trigger_hook(HookType.TOOL_EXECUTE_PRE, inside_data))
    assert not inside_data.denied

    # Read outside workspace is denied.
    outside_data = ToolExecutePreData(
        tool_use=ToolUse("read", [str(outside)], ""),
        workspace=workspace,
    )
    list(trigger_hook(HookType.TOOL_EXECUTE_PRE, outside_data))
    assert outside_data.denied
    assert any("requires confirmation" in r for r in outside_data.denials)

    # Subprocess propagation carries "server" in GPTME_SUBAGENT_REQUIRE_CONFIRMATION.
    monkeypatch.setenv("GPTME_SUBAGENT_AGENT_ID", "child-1")
    monkeypatch.setenv(confirm_mod.SUBAGENT_REQUIRE_CONFIRMATION_ENV, "server")
    confirm_mod.record_chat_confirmation_mode(
        interactive=False, no_confirm=True, server=False
    )
    assert confirm_mod.session_requires_confirmation() is True
    assert confirm_mod.session_uses_server_read_checks() is True


def test_server_subagent_denies_allowlisted_shell_outside_workspace(
    monkeypatch, tmp_path, _clean_approvals
):
    """An allowlisted ``cat ../secret.txt`` is not run where the web UI asks (#7359)."""
    from gptme.hooks import HookType, clear_hooks, trigger_hook
    from gptme.hooks.types import ToolExecutePreData
    from gptme.tools import init_tools

    init_tools(["shell"])
    confirm_mod = importlib.import_module("gptme.hooks.confirm")
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    (workspace / "ok.txt").write_text("inside")
    (tmp_path / "secret.txt").write_text("outside")
    monkeypatch.chdir(workspace)
    clear_hooks()
    confirm_mod.register_subagent_fail_closed_confirm(server_read_checks=True)

    def denials(cmd: str) -> list[str]:
        data = ToolExecutePreData(
            tool_use=ToolUse("shell", [], cmd), workspace=workspace
        )
        list(trigger_hook(HookType.TOOL_EXECUTE_PRE, data))
        return data.denials

    assert not denials("cat ok.txt")
    assert any("requires confirmation" in r for r in denials("cat ../secret.txt"))
    assert denials(f"cat {tmp_path / 'secret.txt'}")
    assert denials("ls ..")

    # A command that stays inside is refused for another reason: say so, and how
    # to get it run, rather than blaming a path.
    (reason,) = denials("touch notes.txt")
    assert "before running it" in reason
    assert "--no-confirm" in reason
    assert "outside" not in reason


@pytest.mark.parametrize(
    "broken",
    [
        "gptme.server.risk_approval.assess_tool_risk",
        "gptme.util.workspace.current_workspace",
        "gptme.util.workspace.get_session_workspace",
        "import",
    ],
)
def test_server_subagent_read_is_denied_when_its_check_fails(
    monkeypatch, tmp_path, _clean_approvals, broken
):
    """The hook runner swallows exceptions, so the hook itself must deny."""
    from gptme.hooks import HookType, clear_hooks, trigger_hook
    from gptme.hooks.types import ToolExecutePreData
    from gptme.tools import init_tools

    init_tools(["read"])
    confirm_mod = importlib.import_module("gptme.hooks.confirm")
    inside = tmp_path / "ok.txt"
    inside.write_text("inside")
    monkeypatch.chdir(tmp_path)
    clear_hooks()
    confirm_mod.register_subagent_fail_closed_confirm(server_read_checks=True)

    def denials() -> list[str]:
        # Without a workspace, so that every lookup in the check is reached.
        data = ToolExecutePreData(tool_use=ToolUse("read", [str(inside)], ""))
        list(trigger_hook(HookType.TOOL_EXECUTE_PRE, data))
        return data.denials

    assert not denials()  # allowed while the check works

    def fail(*args, **kwargs):
        raise RuntimeError("check is broken")

    if broken == "import":
        monkeypatch.setitem(sys.modules, "gptme.server.risk_approval", None)
    else:
        monkeypatch.setattr(broken, fail)
    assert any("failed" in reason for reason in denials())


@pytest.mark.slow
def test_server_subagent_read_check_without_server_extras(tmp_path):
    """The subprocess child needs the read policy, not Flask's server runtime."""
    code = """
import importlib.abc
import sys
from pathlib import Path

class NoFlask(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname == "flask" or fullname.startswith("flask."):
            raise ModuleNotFoundError("server extras deliberately unavailable")

sys.meta_path.insert(0, NoFlask())
from gptme.hooks.confirm import subagent_server_read_pre_hook
from gptme.hooks.types import ToolExecutePreData
from gptme.tools import init_tools
from gptme.tools.base import ToolUse

root = Path(sys.argv[1])
workspace = root / "workspace"
workspace.mkdir()
inside = workspace / "ok.txt"
inside.write_text("inside")
outside = root / "secret.txt"
outside.write_text("outside")
from gptme.util.workspace import set_workspace_cwd
set_workspace_cwd(str(workspace))
init_tools(["read"], include_mcp=False)
for path, denied in ((inside, False), (outside, True)):
    data = ToolExecutePreData(tool_use=ToolUse("read", [str(path)], ""), workspace=workspace)
    list(subagent_server_read_pre_hook(data))
    assert data.denied is denied, data.denials
assert "flask" not in sys.modules
"""
    result = subprocess.run(
        [sys.executable, "-c", code, str(tmp_path)],
        check=False,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.parametrize("pass_workspace", [True, False])
def test_server_subagent_read_check_follows_the_session_directory(
    monkeypatch, tmp_path, _clean_approvals, pass_workspace
):
    """Relative reads are judged where ``read`` opens them, not in the server's cwd."""
    from contextvars import copy_context

    from gptme.hooks.types import ToolExecutePreData
    from gptme.tools import init_tools
    from gptme.util import workspace as workspace_mod

    init_tools(["read"])
    confirm_mod = importlib.import_module("gptme.hooks.confirm")
    workspace = tmp_path / "workspace"
    elsewhere = tmp_path / "elsewhere"
    for directory in (workspace, elsewhere):
        directory.mkdir()
        (directory / "notes.txt").write_text("notes")
    monkeypatch.chdir(elsewhere)

    def denied(path: str) -> bool:
        data = ToolExecutePreData(
            tool_use=ToolUse("read", [path], ""),
            workspace=workspace if pass_workspace else None,
        )
        list(confirm_mod.subagent_server_read_pre_hook(data))
        return data.denied

    def check() -> None:
        workspace_mod.set_workspace_cwd(str(workspace))
        assert not denied("notes.txt")
        assert not denied(str(workspace / "notes.txt"))
        assert denied(str(elsewhere / "notes.txt"))
        # The child's shell has left the workspace: the same name is now outside.
        workspace_mod._promoted_next_cwd.set(str(elsewhere))
        assert denied("notes.txt")

    copy_context().run(check)


def test_server_subagent_works_in_the_directory_its_parent_gave_it(
    tmp_path, _clean_approvals
):
    """The child's log folder has a workspace of its own; that is not the root."""
    from contextvars import copy_context

    from gptme.hooks.types import ToolExecutePreData
    from gptme.tools import init_tools
    from gptme.util import workspace as workspace_mod

    init_tools(["read", "shell"])
    confirm_mod = importlib.import_module("gptme.hooks.confirm")
    project = tmp_path / "project"
    log_workspace = tmp_path / "logs" / "subagent-x" / "workspace"
    for directory in (project, log_workspace):
        directory.mkdir(parents=True)
    (project / "in.txt").write_text("inside")
    (tmp_path / "secret.txt").write_text("outside")

    def denied(tool: str, call: str) -> bool:
        tool_use = (
            ToolUse("read", [call], "") if tool == "read" else ToolUse(tool, [], call)
        )
        data = ToolExecutePreData(tool_use=tool_use, workspace=log_workspace)
        list(confirm_mod.subagent_server_read_pre_hook(data))
        return data.denied

    def check() -> None:
        workspace_mod.set_workspace_cwd(str(project))
        for command in ("pwd", "ls", "cat in.txt"):
            assert not denied("shell", command), command
        assert not denied("read", "in.txt")
        assert denied("shell", "cat ../secret.txt")
        assert denied("read", "../secret.txt")
        # Moving the shell must not move the root with it.
        workspace_mod._promoted_next_cwd.set(str(tmp_path))
        assert denied("shell", "cat secret.txt")
        assert denied("read", "secret.txt")

    copy_context().run(check)
