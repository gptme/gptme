"""Thread-mode subagents must inherit the parent session's --allow-hosts.

Regression for gptme/gptme#6730: ``chat()`` stores the host allowlist in a
ContextVar whose default is None (unrestricted). A ``threading.Thread`` starts
with a fresh context, and ``_create_subagent_thread`` did not re-apply the
parent restriction, so ``_validate_url_scheme`` allowed excluded hosts.
"""

import threading
from contextvars import copy_context
from dataclasses import replace
from importlib import import_module
from pathlib import Path
from typing import Any

import pytest

from gptme.config import ChatConfig, Config, get_config, set_config
from gptme.tools._url_safety import (
    _get_allow_hosts,
    _validate_url_scheme,
    set_session_allow_hosts,
)
from gptme.tools.subagent import _subagents, api, execution, subagent
from gptme.tools.subagent.types import Subagent

BLOCKED_URL = "https://evil.example.test/"
ALLOWED_URL = "https://github.com/gptme/gptme"


def _patch_child_offline(monkeypatch: pytest.MonkeyPatch) -> None:
    """Skip model/prompt/tool setup so the child reaches chat() quickly."""
    monkeypatch.setattr(
        import_module("gptme.executor"),
        "prepare_execution_environment",
        lambda **kwargs: None,
    )
    monkeypatch.setattr(
        import_module("gptme.prompts"), "get_prompt", lambda *a, **kw: []
    )
    monkeypatch.setattr(execution, "_ensure_subagent_signal_tools_loaded", lambda: None)
    monkeypatch.setattr(execution, "get_tools", lambda: [])
    monkeypatch.setattr(execution, "_load_agent_memory", lambda profile: (None, None))


def _install_chat_observer(
    monkeypatch: pytest.MonkeyPatch, seen: dict[str, Any]
) -> None:
    """Stand in for chat() and apply the same allow_hosts line chat() does.

    A mocked chat() that only reads ``_get_allow_hosts()`` would hide a
    ChatConfig clobber: the real ``chat()`` re-applies
    ``get_config().chat.allow_hosts`` at startup.
    """

    def fake_chat(*args: Any, **kwargs: Any) -> None:
        chat_config = get_config().chat
        if chat_config is not None:
            set_session_allow_hosts(chat_config.allow_hosts)
        seen["hosts"] = _get_allow_hosts()
        chat = get_config().chat
        seen["config_hosts"] = None if chat is None else chat.allow_hosts
        seen["captured"] = execution._capture_parent_allow_hosts()
        try:
            _validate_url_scheme(BLOCKED_URL)
            seen["blocked_raised"] = False
        except ValueError:
            seen["blocked_raised"] = True
        try:
            _validate_url_scheme(ALLOWED_URL)
            seen["allowed_raised"] = False
        except ValueError:
            seen["allowed_raised"] = True

    monkeypatch.setattr(import_module("gptme.chat"), "chat", fake_chat)


def _wait_for_new_subagents(initial_count: int, timeout: float = 30.0) -> None:
    for sa in _subagents[initial_count:]:
        if sa.thread is not None:
            sa.thread.join(timeout=timeout)
            assert not sa.thread.is_alive(), (
                f"subagent {sa.agent_id!r} thread still alive after {timeout}s join"
            )


def _spawn_thread_subagent(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    agent_id: str,
    *,
    patch_prepare: bool = True,
) -> dict[str, Any]:
    if patch_prepare:
        _patch_child_offline(monkeypatch)
    else:
        monkeypatch.setattr(
            import_module("gptme.prompts"), "get_prompt", lambda *a, **kw: []
        )
        monkeypatch.setattr(
            execution, "_ensure_subagent_signal_tools_loaded", lambda: None
        )
        monkeypatch.setattr(execution, "get_tools", lambda: [])
        monkeypatch.setattr(
            execution, "_load_agent_memory", lambda profile: (None, None)
        )
    seen: dict[str, Any] = {}
    _install_chat_observer(monkeypatch, seen)
    monkeypatch.setenv("GPTME_LOGS_HOME", str(tmp_path / "logs"))
    workspace = tmp_path / "ws"
    workspace.mkdir()
    monkeypatch.chdir(workspace)
    initial = len(_subagents)
    subagent(agent_id=agent_id, prompt="work", workdir=str(workspace))
    _wait_for_new_subagents(initial)
    assert "hosts" in seen, "child chat() never ran"
    return seen


def _run_create_subagent_thread(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    parent_allow_hosts: list[str] | None,
) -> dict[str, Any]:
    """Call ``_create_subagent_thread`` on a real Thread, as production does."""
    _patch_child_offline(monkeypatch)
    seen: dict[str, Any] = {}
    _install_chat_observer(monkeypatch, seen)
    logdir = tmp_path / "child-log"
    logdir.mkdir()
    errors: list[BaseException] = []

    def run() -> None:
        try:
            execution._create_subagent_thread(
                prompt="work",
                logdir=logdir,
                model="mock/echo",
                context_mode="full",
                context_include=None,
                workspace=tmp_path,
                parent_allow_hosts=parent_allow_hosts,
            )
        except BaseException as exc:
            errors.append(exc)

    thread = threading.Thread(target=run)
    thread.start()
    thread.join(30)
    assert not thread.is_alive()
    if errors:
        raise errors[0]
    assert "hosts" in seen, "child chat() never ran"
    return seen


def test_thread_subagent_enforces_parent_allow_hosts(tmp_path, monkeypatch):
    """Restricted parent: blocked host is rejected, allowed host is permitted."""
    set_session_allow_hosts(["github.com"])
    seen = _spawn_thread_subagent(
        monkeypatch, tmp_path, agent_id="allow-hosts-restricted"
    )

    assert seen["hosts"] == ["github.com"]
    assert seen["captured"] == ["github.com"]
    assert seen["blocked_raised"] is True
    assert seen["allowed_raised"] is False


def test_thread_subagent_permits_allowed_host(tmp_path, monkeypatch):
    set_session_allow_hosts(["github.com", "example.com"])
    seen = _spawn_thread_subagent(monkeypatch, tmp_path, agent_id="allow-hosts-allowed")

    assert seen["hosts"] == ["github.com", "example.com"]
    assert seen["blocked_raised"] is True
    assert seen["allowed_raised"] is False


def test_thread_subagent_unrestricted_parent_stays_unrestricted(tmp_path, monkeypatch):
    set_session_allow_hosts(None)
    seen = _spawn_thread_subagent(
        monkeypatch, tmp_path, agent_id="allow-hosts-unrestricted"
    )

    assert seen["hosts"] is None
    assert seen["captured"] is None
    assert seen["blocked_raised"] is False
    assert seen["allowed_raised"] is False


def test_thread_subagent_empty_allowlist_blocks_every_host(tmp_path, monkeypatch):
    set_session_allow_hosts([])
    seen = _spawn_thread_subagent(monkeypatch, tmp_path, agent_id="allow-hosts-empty")

    assert seen["hosts"] == []
    assert seen["blocked_raised"] is True
    assert seen["allowed_raised"] is True


def test_thread_subagent_falls_back_to_chat_config_allow_hosts(tmp_path, monkeypatch):
    """When the ContextVar is still default None, inherit chat_config.allow_hosts."""
    set_session_allow_hosts(None)
    set_config(replace(get_config(), chat=ChatConfig(allow_hosts=["github.com"])))
    assert _get_allow_hosts() is None

    seen = _spawn_thread_subagent(
        monkeypatch, tmp_path, agent_id="allow-hosts-chat-config"
    )

    assert seen["hosts"] == ["github.com"]
    assert seen["blocked_raised"] is True
    assert seen["allowed_raised"] is False


def test_thread_subagent_survives_chat_config_clobber(tmp_path, monkeypatch):
    """chat() re-applies ChatConfig.allow_hosts; a None chat config must not wipe."""

    def prepare(**kwargs: Any) -> tuple[Config, list[Any]]:
        config = Config(
            chat=ChatConfig(allow_hosts=None, workspace=kwargs["workspace"])
        )
        set_config(config)
        return config, []

    monkeypatch.setattr(
        import_module("gptme.executor"), "prepare_execution_environment", prepare
    )
    set_session_allow_hosts(["github.com"])
    seen = _spawn_thread_subagent(
        monkeypatch,
        tmp_path,
        agent_id="allow-hosts-clobber",
        patch_prepare=False,
    )

    assert seen["hosts"] == ["github.com"]
    assert seen["config_hosts"] == ["github.com"]
    assert seen["blocked_raised"] is True
    assert seen["allowed_raised"] is False


def test_create_subagent_thread_applies_parent_allow_hosts(tmp_path, monkeypatch):
    """Direct child-thread entry with the captured list (no subagent() wrapper)."""
    set_session_allow_hosts(["github.com"])
    seen = _run_create_subagent_thread(
        monkeypatch, tmp_path, parent_allow_hosts=["github.com"]
    )

    assert seen["hosts"] == ["github.com"]
    assert seen["blocked_raised"] is True
    assert seen["allowed_raised"] is False


def test_create_subagent_thread_none_parent_stays_unrestricted(tmp_path, monkeypatch):
    set_session_allow_hosts(["github.com"])
    seen = _run_create_subagent_thread(monkeypatch, tmp_path, parent_allow_hosts=None)

    # Explicit None is unrestricted; the child's fresh context must not pick up
    # the parent's ContextVar (that var lives in a different context).
    assert seen["hosts"] is None
    assert seen["blocked_raised"] is False


def test_create_subagent_thread_requires_parent_allow_hosts():
    """Omitting parent_allow_hosts is a TypeError, not an unrestricted child."""
    with pytest.raises(TypeError, match="parent_allow_hosts"):
        execution._create_subagent_thread(  # type: ignore[call-arg]
            prompt="work",
            logdir=Path("."),
            model="mock/echo",
            context_mode="full",
            context_include=None,
            workspace=Path("."),
        )


def test_run_subagent_subprocess_requires_parent_allow_hosts():
    """Omitting parent_allow_hosts is a TypeError, not an unrestricted child."""
    with pytest.raises(TypeError, match="parent_allow_hosts"):
        execution._run_subagent_subprocess("task", Path("."), "mock/echo", Path("."))  # type: ignore[call-arg]


def test_nested_thread_subagent_inherits_allow_hosts(tmp_path, monkeypatch):
    """A child that itself spawns a thread-mode subagent keeps the restriction."""
    _patch_child_offline(monkeypatch)
    monkeypatch.setenv("GPTME_LOGS_HOME", str(tmp_path / "logs"))
    workspace = tmp_path / "ws"
    workspace.mkdir()
    monkeypatch.chdir(workspace)

    nested: dict[str, Any] = {}
    inner_log = tmp_path / "nested-log"
    inner_log.mkdir()

    def outer_chat(*args: Any, **kwargs: Any) -> None:
        chat_config = get_config().chat
        if chat_config is not None:
            set_session_allow_hosts(chat_config.allow_hosts)

        def inner_chat(*a: Any, **kw: Any) -> None:
            nested["hosts"] = _get_allow_hosts()
            try:
                _validate_url_scheme(BLOCKED_URL)
                nested["blocked_raised"] = False
            except ValueError:
                nested["blocked_raised"] = True

        monkeypatch.setattr(import_module("gptme.chat"), "chat", inner_chat)
        errors: list[BaseException] = []
        nested_allow_hosts = execution._capture_parent_allow_hosts()

        def run_inner() -> None:
            try:
                execution._create_subagent_thread(
                    prompt="nested",
                    logdir=inner_log,
                    model="mock/echo",
                    context_mode="full",
                    context_include=None,
                    workspace=workspace,
                    parent_allow_hosts=nested_allow_hosts,
                )
            except BaseException as exc:
                errors.append(exc)

        thread = threading.Thread(target=run_inner)
        thread.start()
        thread.join(30)
        assert not thread.is_alive()
        if errors:
            raise errors[0]

    monkeypatch.setattr(import_module("gptme.chat"), "chat", outer_chat)
    set_session_allow_hosts(["github.com"])
    initial = len(_subagents)
    subagent(agent_id="allow-hosts-outer", prompt="work", workdir=str(workspace))
    _wait_for_new_subagents(initial)

    assert nested.get("hosts") == ["github.com"]
    assert nested.get("blocked_raised") is True


def test_allow_hosts_cli_args_matches_cli_parser():
    """Subprocess argv must match ``--allow-hosts`` comma-separated parsing."""
    from gptme.tools._url_safety import parse_allow_hosts

    assert execution._allow_hosts_cli_args(None) == []
    assert execution._allow_hosts_cli_args([]) == ["--allow-hosts="]
    assert execution._allow_hosts_cli_args(["github.com"]) == [
        "--allow-hosts=github.com",
    ]
    assert execution._allow_hosts_cli_args(["github.com", "example.com"]) == [
        "--allow-hosts=github.com,example.com",
    ]
    assert parse_allow_hosts("github.com,example.com") == [
        "github.com",
        "example.com",
    ]
    assert parse_allow_hosts("") == []


def test_run_subagent_subprocess_includes_allow_hosts(tmp_path, monkeypatch):
    """Child gptme command forwards the parent ``--allow-hosts`` list."""
    from unittest.mock import MagicMock

    popen = MagicMock()
    monkeypatch.setattr(execution.subprocess, "Popen", popen)
    monkeypatch.setattr(execution, "_load_agent_memory", lambda profile: ("", None))
    logdir = tmp_path / "subagent-allow-hosts"
    logdir.mkdir()

    execution._run_subagent_subprocess(
        "task",
        logdir,
        "mock/echo",
        tmp_path,
        parent_allow_hosts=["github.com", "example.com"],
    )

    command = popen.call_args.args[0]
    flags = [a for a in command if a.startswith("--allow-hosts")]
    assert flags == ["--allow-hosts=github.com,example.com"]


def test_run_subagent_subprocess_omits_allow_hosts_when_unrestricted(
    tmp_path, monkeypatch
):
    from unittest.mock import MagicMock

    popen = MagicMock()
    monkeypatch.setattr(execution.subprocess, "Popen", popen)
    monkeypatch.setattr(execution, "_load_agent_memory", lambda profile: ("", None))
    logdir = tmp_path / "subagent-unrestricted"
    logdir.mkdir()

    execution._run_subagent_subprocess(
        "task", logdir, "mock/echo", tmp_path, parent_allow_hosts=None
    )

    command = popen.call_args.args[0]
    assert not any(a.startswith("--allow-hosts") for a in command)


def test_run_subagent_subprocess_forwards_empty_allowlist(tmp_path, monkeypatch):
    from unittest.mock import MagicMock

    popen = MagicMock()
    monkeypatch.setattr(execution.subprocess, "Popen", popen)
    monkeypatch.setattr(execution, "_load_agent_memory", lambda profile: ("", None))
    logdir = tmp_path / "subagent-empty-allow"
    logdir.mkdir()

    execution._run_subagent_subprocess(
        "task", logdir, "mock/echo", tmp_path, parent_allow_hosts=[]
    )

    command = popen.call_args.args[0]
    flags = [a for a in command if a.startswith("--allow-hosts")]
    assert flags == ["--allow-hosts="]


@pytest.mark.parametrize("planner", [False, True], ids=["direct", "planner"])
def test_continued_thread_subagent_keeps_parent_allow_hosts(
    tmp_path, monkeypatch, planner
):
    """Continuing from an unrestricted session must not lift the restriction."""
    launched: list[Any] = []
    monkeypatch.setattr(
        execution,
        "_create_subagent_thread",
        lambda *a, **kw: launched.append(kw["parent_allow_hosts"]),
    )
    monkeypatch.setattr(
        import_module("gptme.cli.main"), "get_logdir", lambda name: tmp_path / name
    )
    monkeypatch.setattr(api, "get_session_allowlist", lambda: None)
    monkeypatch.setattr(execution, "get_session_allowlist", lambda: None)
    monkeypatch.setattr(Subagent, "continuation_blocker", lambda *a, **kw: None)
    before = len(_subagents)

    def start() -> None:
        set_session_allow_hosts(["github.com"])
        if planner:
            subtasks: list[Any] = [{"id": "e", "description": "look it up"}]
            subagent("hosts-kept", "plan", mode="planner", subtasks=subtasks)
        else:
            subagent("hosts-kept", "look it up")

    def continue_unrestricted() -> None:
        set_session_allow_hosts(None)
        api.subagent_continue(child.agent_id, "go on")

    try:
        copy_context().run(start)
        _wait_for_new_subagents(before)
        child = _subagents[-1]
        assert child.execution_mode == "thread"
        assert child.parent_allow_hosts == ["github.com"]

        copy_context().run(continue_unrestricted)
        _wait_for_new_subagents(before)
        assert launched == [["github.com"], ["github.com"]]
    finally:
        del _subagents[before:]
