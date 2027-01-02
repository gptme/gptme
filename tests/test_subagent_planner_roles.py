"""Regression tests for planner subtask role -> execution-mode forwarding.

Covers the behavior added in PR #2881 (forward subprocess/isolated defaults from
planner subtask roles): ``_run_planner`` must dispatch each subtask through the
backend its ``role`` resolves to, independently per subtask.

- role="verify"    -> subprocess + isolated  (sandboxed validation)
- role="explore"   -> thread mode            (read-only analysis)
- role="implement" -> thread mode            (full capability)
- no role          -> thread mode, no isolation

The role->defaults resolution itself is unit-tested in
``test_subagent_unit.py::TestResolveRoleDefaults``. These tests cover the
*integration*: that the planner actually routes to the resolved backend, which
``resolve_role_defaults`` coverage alone does not exercise.

The executor backends (subprocess spawn, thread run, worktree creation,
subprocess monitor) are mocked so no real process/thread/worktree is created;
sequential mode is used so every executor joins before ``_run_planner`` returns.
"""

from unittest.mock import MagicMock

import pytest

import gptme.cli.main as cli_main
import gptme.tools.subagent.execution as execution
import gptme.util.git_worktree as git_worktree
from gptme.llm.request_cancel import RequestAborted
from gptme.logmanager import LogManager
from gptme.message import Message
from gptme.tools.subagent.api import subagent
from gptme.tools.subagent.concurrency import _reset_slot_sem
from gptme.tools.subagent.types import (
    ReturnType,
    Subagent,
    SubtaskDef,
    _subagent_results,
    _subagent_results_lock,
    _subagents,
    _subagents_lock,
    set_subagent_result_if_absent,
)


@pytest.fixture
def planner_env(monkeypatch, tmp_path):
    """Mock executor backends and clear global subagent state.

    Returns a dict of the backend mocks so tests can assert dispatch routing.
    """
    _reset_slot_sem()
    with _subagents_lock:
        _subagents.clear()
    with _subagent_results_lock:
        _subagent_results.clear()

    # Cheap logdir, no real LLM lookups.
    monkeypatch.setattr(cli_main, "get_logdir", lambda name: tmp_path / name)

    # Backend mocks: assert which path each subtask takes without doing real work.
    subprocess_spawn = MagicMock(
        name="_run_subagent_subprocess", return_value=MagicMock()
    )
    create_thread = MagicMock(name="_create_subagent_thread")
    monitor = MagicMock(name="_monitor_subprocess")
    monkeypatch.setattr(execution, "_run_subagent_subprocess", subprocess_spawn)
    monkeypatch.setattr(execution, "_create_subagent_thread", create_thread)
    monkeypatch.setattr(execution, "_monitor_subprocess", monitor)

    # Isolation: pretend we're in a git repo and hand back a path without
    # actually creating a worktree on disk.
    monkeypatch.setattr(git_worktree, "get_git_root", lambda ws: tmp_path)
    monkeypatch.setattr(
        git_worktree,
        "create_worktree",
        lambda root, branch_name: tmp_path / branch_name,
    )

    yield {
        "subprocess_spawn": subprocess_spawn,
        "create_thread": create_thread,
        "monitor": monitor,
    }

    with _subagents_lock:
        _subagents.clear()
    with _subagent_results_lock:
        _subagent_results.clear()


def _subtask(task_id: str, role: str | None = None) -> SubtaskDef:
    st: SubtaskDef = {"id": task_id, "description": f"do {task_id}"}
    if role is not None:
        st["role"] = role  # type: ignore[typeddict-item]
    return st


def _registered():
    """Snapshot of currently-registered subagents."""
    with _subagents_lock:
        return list(_subagents)


def test_verify_role_dispatches_subprocess_isolated(planner_env):
    """role="verify" runs the executor in subprocess + isolated mode."""
    execution._run_planner(
        "planner-v",
        "ctx",
        [_subtask("t1", role="verify")],
        execution_mode="sequential",
    )

    planner_env["subprocess_spawn"].assert_called_once()
    planner_env["create_thread"].assert_not_called()
    planner_env["monitor"].assert_called_once()

    sa = next(s for s in _registered() if s.agent_id == "planner-v-t1")
    assert sa.execution_mode == "subprocess"
    assert sa.isolated is True
    assert sa.profile == "verifier"


def test_explore_role_dispatches_thread(planner_env):
    """role="explore" stays in thread mode (no subprocess, no isolation)."""
    execution._run_planner(
        "planner-e",
        "ctx",
        [_subtask("t1", role="explore")],
        execution_mode="sequential",
    )

    planner_env["create_thread"].assert_called_once()
    planner_env["subprocess_spawn"].assert_not_called()

    sa = next(s for s in _registered() if s.agent_id == "planner-e-t1")
    assert sa.execution_mode == "thread"
    assert sa.isolated is False
    assert sa.profile == "explorer"


def test_implement_role_dispatches_thread(planner_env):
    """role="implement" stays in thread mode (no subprocess, no isolation)."""
    execution._run_planner(
        "planner-i",
        "ctx",
        [_subtask("t1", role="implement")],
        execution_mode="sequential",
    )

    planner_env["create_thread"].assert_called_once()
    planner_env["subprocess_spawn"].assert_not_called()

    sa = next(s for s in _registered() if s.agent_id == "planner-i-t1")
    assert sa.execution_mode == "thread"
    assert sa.isolated is False
    assert sa.profile == "developer"


def test_no_role_defaults_to_thread(planner_env):
    """A subtask with no role uses thread mode and no isolation (base default)."""
    execution._run_planner(
        "planner-n",
        "ctx",
        [_subtask("t1")],
        execution_mode="sequential",
    )

    planner_env["create_thread"].assert_called_once()
    planner_env["subprocess_spawn"].assert_not_called()

    sa = next(s for s in _registered() if s.agent_id == "planner-n-t1")
    assert sa.execution_mode == "thread"
    assert sa.isolated is False


def test_mixed_roles_routed_independently(planner_env):
    """Each subtask is routed to its own backend within one planner run."""
    execution._run_planner(
        "planner-m",
        "ctx",
        [
            _subtask("verify-step", role="verify"),
            _subtask("explore-step", role="explore"),
        ],
        execution_mode="sequential",
    )

    # One subprocess executor (verify) and one thread executor (explore).
    planner_env["subprocess_spawn"].assert_called_once()
    planner_env["create_thread"].assert_called_once()

    by_id = {s.agent_id: s for s in _registered()}
    assert by_id["planner-m-verify-step"].execution_mode == "subprocess"
    assert by_id["planner-m-verify-step"].isolated is True
    assert by_id["planner-m-explore-step"].execution_mode == "thread"
    assert by_id["planner-m-explore-step"].isolated is False


@pytest.fixture
def notices(planner_env, monkeypatch):
    """The announcements made by thread executors that answer "All good"."""

    def answer(logdir, **kwargs):
        log = LogManager(logdir=logdir, lock=False)
        log.append(Message("user", "do it"))
        log.append(Message("assistant", "```complete\nAll good\n```"))
        log.write()

    planner_env["create_thread"].side_effect = answer
    notify = MagicMock(name="notify_completion")
    monkeypatch.setattr(execution, "notify_completion", notify)
    return notify


def _run_thread_subtask():
    execution._run_planner("p", "ctx", [_subtask("a")], execution_mode="sequential")
    (sa,) = _registered()
    assert sa.thread is not None
    sa.thread.join(5)
    return sa


def _announcements(notices):
    return [
        (*c.args[:2], c.args[2].splitlines()[0], c.kwargs["run"])
        for c in notices.call_args_list
    ]


def test_finished_thread_subtask_is_saved_and_announced(notices):
    sa = _run_thread_subtask()

    assert _announcements(notices) == [("p-a", "success", "All good", sa)]
    saved = _subagent_results["p-a"]
    assert saved.status == "success"
    # Without a saved result the duration keeps growing after the end.
    assert saved.duration_s is not None and saved.duration_s >= 0
    assert sa.status().duration_s == saved.duration_s


def test_thread_subtask_names_the_branch_that_was_kept(notices, monkeypatch):
    monkeypatch.setattr(execution, "_cleanup_isolation", lambda sa: "kept-branch")
    _run_thread_subtask()

    assert "kept-branch" in notices.call_args.args[2]
    assert "kept-branch" in str(_subagent_results["p-a"].result)


def test_thread_subtask_is_announced_when_cleanup_fails(notices, monkeypatch):
    monkeypatch.setattr(
        execution, "_cleanup_isolation", MagicMock(side_effect=OSError("busy"))
    )
    sa = _run_thread_subtask()

    assert _announcements(notices) == [("p-a", "success", "All good", sa)]


def test_thread_subtask_is_announced_when_its_log_is_unreadable(notices, monkeypatch):
    monkeypatch.setattr(Subagent, "_read_log", MagicMock(side_effect=OSError("disk")))
    sa = _run_thread_subtask()

    message = "Task completed (check log for details)"
    assert _announcements(notices) == [("p-a", "success", message, sa)]
    assert _subagent_results["p-a"].result == message


def test_cancelled_thread_subtask_is_not_announced_again(
    planner_env, notices, monkeypatch
):
    def cancelled_while_running(**kwargs):
        (sa,) = _registered()
        set_subagent_result_if_absent(
            "p-a", ReturnType("cancelled", "Stopped"), attempt=sa
        )

    planner_env["create_thread"].side_effect = cancelled_while_running
    monkeypatch.setattr(execution, "_cleanup_isolation", lambda sa: "kept-branch")
    _run_thread_subtask()

    notices.assert_not_called()
    saved = _subagent_results["p-a"]
    assert saved.status == "cancelled"
    assert str(saved.result).count("Changes preserved") == 1


@pytest.mark.parametrize("unreadable_log", [False, True])
@pytest.mark.parametrize("cancelled", [False, True])
def test_interrupted_thread_subtask_keeps_its_branch(
    planner_env, notices, monkeypatch, cancelled, unreadable_log
):
    def interrupted(**kwargs):
        (sa,) = _registered()
        if cancelled:
            set_subagent_result_if_absent(
                "p-a", ReturnType("cancelled", "Stopped"), attempt=sa
            )
            raise RequestAborted
        raise RuntimeError("executor failed")

    planner_env["create_thread"].side_effect = interrupted
    monkeypatch.setattr(execution, "_cleanup_isolation", lambda sa: "kept-branch")
    if unreadable_log:
        monkeypatch.setattr(
            Subagent, "_read_log", MagicMock(side_effect=OSError("disk"))
        )
    _run_thread_subtask()

    saved = _subagent_results["p-a"]
    assert saved.status == ("cancelled" if cancelled else "failure")
    assert "kept-branch" in str(saved.result)
    assert notices.call_count == (0 if cancelled else 1)


@pytest.mark.parametrize("planner_role", [None, "explore", "verify"])
@pytest.mark.parametrize("parent_isolated", [None, False, True, "worktree"])
@pytest.mark.parametrize("role", [None, "general", "explore", "implement", "verify"])
def test_explicit_planner_isolation_overrides_subtask_role(
    planner_env, tmp_path, role, parent_isolated, planner_role
) -> None:
    """Explicit isolation wins; omitted isolation retains per-role defaults."""
    subagent(
        "planner-role-isolation",
        "ctx",
        mode="planner",
        subtasks=[_subtask("t1", role=role)],
        execution_mode="sequential",
        isolated=None if parent_isolated == "worktree" else parent_isolated,
        isolation="worktree" if parent_isolated == "worktree" else None,
        role=planner_role,
        retain_worktree=parent_isolated in (True, "worktree"),
        retention_deadline=1.0,
        workdir=tmp_path,
    )

    sa = next(s for s in _registered() if s.agent_id == "planner-role-isolation-t1")
    expected_isolated = (
        role == "verify" if parent_isolated is None else bool(parent_isolated)
    )
    assert sa.isolated is expected_isolated
    assert sa.retain_worktree is (parent_isolated in (True, "worktree"))
    assert sa.retention_deadline == 1.0
    assert sa.workdir != tmp_path if expected_isolated else sa.workdir == tmp_path
    assert sa.execution_mode == ("subprocess" if role == "verify" else "thread")


@pytest.mark.parametrize("planner_role", [None, "explore", "verify"])
@pytest.mark.parametrize("parent_use_subprocess", [None, False, True])
@pytest.mark.parametrize("role", [None, "general", "explore", "implement", "verify"])
def test_explicit_planner_use_subprocess_overrides_subtask_role(
    planner_env, role, parent_use_subprocess, planner_role
) -> None:
    """Explicit use_subprocess wins; omitted use_subprocess keeps role defaults."""
    subagent(
        "planner-role-subprocess",
        "ctx",
        mode="planner",
        subtasks=[_subtask("t1", role=role)],
        execution_mode="sequential",
        use_subprocess=parent_use_subprocess,
        role=planner_role,
    )

    sa = next(s for s in _registered() if s.agent_id == "planner-role-subprocess-t1")
    expected_subprocess = (
        role == "verify" if parent_use_subprocess is None else parent_use_subprocess
    )
    assert sa.execution_mode == ("subprocess" if expected_subprocess else "thread")
    assert planner_env["subprocess_spawn"].call_count == int(expected_subprocess)
    assert planner_env["create_thread"].call_count == int(not expected_subprocess)
    # Isolation still follows only the role when the caller leaves it unset.
    assert sa.isolated is (role == "verify")


@pytest.mark.parametrize("role", [None, "verify"])
def test_planner_subprocess_executor_gets_caller_timeout(planner_env, role) -> None:
    """A subprocess executor is killed after the caller's timeout, not the default."""
    subagent(
        "planner-timeout",
        "ctx",
        mode="planner",
        subtasks=[_subtask("t1", role=role)],
        execution_mode="sequential",
        use_subprocess=True,
        timeout=60,
    )

    sa = next(s for s in _registered() if s.agent_id == "planner-timeout-t1")
    assert sa.execution_mode == "subprocess"
    assert sa.timeout == 60


@pytest.mark.parametrize("execution_mode", ["parallel", "sequential"])
@pytest.mark.parametrize("use_subprocess", [None, True])
def test_planner_tool_refusal_does_not_launch_earlier_children(
    planner_env, monkeypatch, tmp_path, execution_mode, use_subprocess
) -> None:
    """A later child's invalid tool selection refuses the whole plan before launch."""
    tool_file = tmp_path / "planner_tools.py"
    tool_file.write_text(
        "from gptme.tools.base import ToolSpec\n"
        'read = ToolSpec(name="read", desc="read")\n'
        'write = ToolSpec(name="write", desc="write")\n'
    )
    monkeypatch.setattr(execution, "get_session_allowlist", lambda: [str(tool_file)])
    create_worktree = MagicMock()
    monkeypatch.setattr(git_worktree, "create_worktree", create_worktree)
    # The unrestricted first child is valid on either backend. The second
    # child's profile permits read but not write from the same tool file.
    restricted_role = "verify" if use_subprocess is None else "explore"
    with pytest.raises(ValueError, match="only part of tool file"):
        subagent(
            "planner-refused",
            "ctx",
            mode="planner",
            subtasks=[_subtask("first"), _subtask("second", role=restricted_role)],
            execution_mode=execution_mode,
            use_subprocess=use_subprocess,
            isolated=True,
            workdir=tmp_path,
        )

    planner_env["subprocess_spawn"].assert_not_called()
    planner_env["create_thread"].assert_not_called()
    create_worktree.assert_not_called()
    assert [s.agent_id for s in _registered()] == ["planner-refused"]
    # Parallel planners have a real status monitor, even when dispatch refuses.
    planner = _registered()[0]
    assert planner.thread is not None
    planner.thread.join(timeout=5)
    assert not planner.thread.is_alive()
    with _subagent_results_lock:
        result = _subagent_results["planner-refused"]
    assert result.status == "failure"
    assert isinstance(result.result, str)
    assert "only part of tool file" in result.result


@pytest.mark.parametrize("output_schema", [None, {"answer": str}])
def test_planner_warns_that_output_schema_is_ignored(
    planner_env, caplog, output_schema
) -> None:
    """Planner mode does not check results against output_schema, so it says so."""
    with caplog.at_level("WARNING", logger="gptme.tools.subagent.api"):
        subagent(
            "planner-schema",
            "ctx",
            mode="planner",
            subtasks=[_subtask("t1")],
            execution_mode="sequential",
            output_schema=output_schema,
        )

    warned = [r for r in caplog.records if "output_schema" in r.getMessage()]
    assert len(warned) == (0 if output_schema is None else 1)


@pytest.mark.parametrize("role", [None, "verify"])
@pytest.mark.parametrize("status", ["success", "failure", "timeout", "cancelled"])
def test_new_planner_child_drops_prior_attempt_result(
    planner_env, role, status
) -> None:
    """Both backends discard a previous terminal outcome before launching."""
    child_id = "repeat-planner-t"
    with _subagent_results_lock:
        _subagent_results[child_id] = ReturnType(status, "previous attempt")

    def assert_no_stale_result(*args, **kwargs):
        with _subagent_results_lock:
            assert child_id not in _subagent_results

    planner_env["subprocess_spawn"].side_effect = assert_no_stale_result
    planner_env["create_thread"].side_effect = assert_no_stale_result
    subagent(
        "repeat-planner",
        "ctx",
        mode="planner",
        subtasks=[_subtask("t", role=role)],
        execution_mode="sequential",
        isolated=True,
    )

    backend = "subprocess_spawn" if role == "verify" else "create_thread"
    planner_env[backend].assert_called_once()


def test_verify_role_subprocess_max_time_times_out(planner_env) -> None:
    """Planner max_time stops a slow role=verify subprocess executor."""
    import threading

    from gptme.tools.subagent import subagent_status, subagent_wait

    release = threading.Event()
    before_threads = set(threading.enumerate())
    proc = MagicMock()
    proc.poll.return_value = None
    proc.pid = 999999
    proc.terminate.side_effect = release.set
    planner_env["subprocess_spawn"].return_value = proc
    planner_env["monitor"].side_effect = lambda _sa: release.wait(10)

    try:
        subagent(
            "slow-verify-planner",
            "ctx",
            max_time=0.15,
            mode="planner",
            subtasks=[_subtask("v1", role="verify")],
        )
        assert subagent_wait("slow-verify-planner", timeout=3)["status"] == "timeout"
        planner = next(s for s in _registered() if s.agent_id == "slow-verify-planner")
        assert planner.thread is not None
        planner.thread.join(timeout=5)
        assert subagent_status("slow-verify-planner-v1")["status"] == "cancelled"
        assert proc.terminate.called
    finally:
        release.set()
        for sa in _registered():
            if sa.thread is not None:
                sa.thread.join(timeout=5)
        for t in set(threading.enumerate()) - before_threads:
            if t.is_alive():
                t.join(timeout=5)


def test_verify_role_subprocess_max_time_cancels_on_completion(planner_env) -> None:
    """A fast role=verify subprocess executor cancels its planner watchdog timer."""
    import threading

    from gptme.tools.subagent import subagent_wait

    before_threads = set(threading.enumerate())
    planner_env["monitor"].side_effect = lambda sa: set_subagent_result_if_absent(
        sa.agent_id, ReturnType("success", "verified"), attempt=sa
    )
    try:
        subagent(
            "fast-verify-planner",
            "ctx",
            max_time=30.0,
            mode="planner",
            execution_mode="sequential",
            subtasks=[_subtask("v1", role="verify")],
        )
        assert subagent_wait("fast-verify-planner", timeout=3)["status"] == "success"
        planner = next(s for s in _registered() if s.agent_id == "fast-verify-planner")
        assert planner.thread is not None
        planner.thread.join(timeout=5)
        for t in set(threading.enumerate()) - before_threads:
            if t.is_alive():
                t.join(timeout=1)
            assert not t.is_alive()
    finally:
        for t in set(threading.enumerate()) - before_threads:
            if t.is_alive():
                t.join(timeout=5)
