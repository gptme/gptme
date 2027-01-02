"""The planner's ID represents its exact executor runs, not a missing log."""

import importlib
import threading
from pathlib import Path
from typing import Literal
from unittest.mock import MagicMock

import pytest

from gptme.tools.subagent import (
    subagent,
    subagent_cancel,
    subagent_list,
    subagent_status,
    subagent_steer,
    subagent_wait,
)
from gptme.tools.subagent.types import (
    ReturnType,
    Status,
    Subagent,
    _subagent_results,
    _subagent_results_lock,
    _subagents,
    _subagents_lock,
    set_subagent_result_if_absent,
)


def hold_time_limit(monkeypatch, until: threading.Event) -> None:
    """Let a planner's time run out only after ``until``.

    gptme starts no child once the time is up, so on a busy computer a short
    limit could end the planner before the child that the test waits for.
    """
    api = importlib.import_module("gptme.tools.subagent.api")
    time_out = api._timeout_subagent

    def time_out_later(*args):
        until.wait(10)
        time_out(*args)

    monkeypatch.setattr(api, "_timeout_subagent", time_out_later)


@pytest.mark.parametrize(
    "terminal",
    ["success", "failure", "cancelled", "clarification_needed", "blocked_external"],
)
@pytest.mark.parametrize(
    "parent_stop", [None, "cancelled", pytest.param("timeout", marks=pytest.mark.slow)]
)
def test_planner_tracks_executor_runs(
    monkeypatch, tmp_path: Path, terminal: Status, parent_stop: Status | None
):
    cli = importlib.import_module("gptme.cli.main")
    execution = importlib.import_module("gptme.tools.subagent.execution")
    models = importlib.import_module("gptme.llm.models")
    profiles = importlib.import_module("gptme.profiles")
    monkeypatch.setattr(cli, "get_logdir", lambda name: tmp_path / name)
    monkeypatch.setattr(models, "get_default_model", lambda: None)
    monkeypatch.setattr(profiles, "get_profile", lambda _: None)
    release = threading.Event()
    started = threading.Event()
    stopped = threading.Event()
    seen_running = threading.Event()
    hold_time_limit(monkeypatch, seen_running)
    agent_id = f"planner-{terminal}"

    def executor(**kwargs):
        if kwargs["agent_id"].endswith("-b"):
            from gptme.tools.complete import SessionCompleteException
            from gptme.tools.subagent.hooks import _subagent_control_hook

            manager = MagicMock(logdir=kwargs["logdir"])
            started.set()
            while not release.wait(0.01):
                try:
                    list(_subagent_control_hook(manager))
                except SessionCompleteException:
                    stopped.set()
                    return
        set_subagent_result_if_absent(
            kwargs["agent_id"],
            ReturnType(
                terminal if kwargs["agent_id"].endswith("-b") else "success",
                "executor report" * 250,
            ),
        )

    monkeypatch.setattr(execution, "_create_subagent_thread", executor)
    try:
        subagent(
            agent_id,
            "context",
            mode="planner",
            max_time=1 if parent_stop == "timeout" else None,
            subtasks=[
                {"id": "a", "description": "do A"},
                {"id": "b", "description": "do B"},
            ],
        )
        assert started.wait(2)
        assert subagent_status(agent_id)["status"] == "running"
        with pytest.raises(ValueError, match="closed its prompt queue"):
            subagent_steer(agent_id, "change direction")
        seen_running.set()
        if parent_stop != "timeout":
            assert subagent_wait(agent_id, timeout=0)["status"] == "running"
            assert (
                next(row for row in subagent_list() if row["agent_id"] == agent_id)[
                    "status"
                ]
                == "running"
            )
        if parent_stop == "cancelled":
            subagent_cancel(agent_id)
        if parent_stop is not None:
            assert subagent_wait(agent_id, timeout=3)["status"] == parent_stop
            assert stopped.wait(2)
            assert subagent_status(f"{agent_id}-b")["status"] == "cancelled"
        release.set()
        with _subagents_lock:
            planner = next(sa for sa in _subagents if sa.agent_id == agent_id)
        assert planner.thread is not None
        planner.thread.join(2)
        assert not planner.thread.is_alive()
        if parent_stop is None:
            assert planner.queued_notice is not None
            assert planner.queued_notice[1:3] == (
                agent_id,
                "success" if terminal == "success" else "failure",
            )
            # A long first report must not hide a later child's failure/status.
            assert planner.queued_notice[3].splitlines()[:2] == [
                f"{agent_id}-a: success",
                f"{agent_id}-b: {terminal}",
            ]
        compact = subagent_wait(agent_id, timeout=5)
        if parent_stop is None:
            assert compact["result"].splitlines()[:2] == [
                f"{agent_id}-a: success",
                f"{agent_id}-b: {terminal}",
            ]
            assert "max_result_chars=0" in compact["result"]
        result = subagent_wait(agent_id, timeout=5, max_result_chars=0)
        expected = parent_stop or ("success" if terminal == "success" else "failure")
        assert result["status"] == expected
        if parent_stop is None:
            assert "executor report" in result["result"]
            assert f"{agent_id}-a: success" in result["result"]
            assert f"{agent_id}-b: {terminal}" in result["result"]
        from gptme.tools.subagent.persistence import (
            load_subagent_meta,
            load_subagent_outcome,
        )

        assert planner.queued_notice is None
        restored = load_subagent_meta(planner.logdir)
        assert restored is not None
        outcome = load_subagent_outcome(restored)
        assert outcome is not None
        assert outcome.status == expected
    finally:
        release.set()
        with _subagents_lock:
            runs = [sa for sa in _subagents if sa.agent_id.startswith(agent_id)]
        for run in runs:
            if run.thread:
                run.thread.join(6)
        with _subagents_lock:
            _subagents[:] = [sa for sa in _subagents if sa not in runs]
        with _subagent_results_lock:
            for run in runs:
                _subagent_results.pop(run.agent_id, None)


@pytest.mark.parametrize(
    "scenario",
    ["sequential_cancel", "sequential_timeout", "dispatch_error", "poll_error"],
)
def test_planner_stops_children_during_dispatch(
    monkeypatch, tmp_path: Path, scenario: str
):
    execution = importlib.import_module("gptme.tools.subagent.execution")
    monkeypatch.setattr(
        importlib.import_module("gptme.cli.main"),
        "get_logdir",
        lambda name: tmp_path / name,
    )
    monkeypatch.setattr(
        importlib.import_module("gptme.llm.models"), "get_default_model", lambda: None
    )
    monkeypatch.setattr(
        importlib.import_module("gptme.profiles"), "get_profile", lambda _: None
    )
    started = threading.Event()
    stopped = threading.Event()
    release = threading.Event()
    hold_time_limit(monkeypatch, started)
    launched: list[str] = []
    errors: list[BaseException] = []
    agent_id = "dispatch"

    def executor(**kwargs):
        from gptme.tools.complete import SessionCompleteException
        from gptme.tools.subagent.hooks import _subagent_control_hook

        launched.append(kwargs["agent_id"])
        manager = MagicMock(logdir=kwargs["logdir"])
        started.set()
        while not release.wait(0.01):
            try:
                list(_subagent_control_hook(manager))
            except SessionCompleteException:
                stopped.set()
                return

    persist = execution.persist_subagent_meta

    def persist_child(sa):
        if scenario in ("dispatch_error", "poll_error") and sa.agent_id.endswith("-b"):
            assert started.wait(2)
            if scenario == "dispatch_error":
                raise RuntimeError("second dispatch failed")
        persist(sa)

    monkeypatch.setattr(execution, "_create_subagent_thread", executor)
    monkeypatch.setattr(execution, "persist_subagent_meta", persist_child)
    if scenario == "poll_error":
        # The second child is registered but queued behind the running first.
        slot = threading.Semaphore(1)
        monkeypatch.setattr(execution, "get_slot_sem", lambda: slot)
    original_status = Subagent.status
    poll_failed = threading.Event()

    def status(sa, **kwargs):
        if (
            scenario == "poll_error"
            and sa.agent_id == "dispatch-a"
            and not poll_failed.is_set()
        ):
            poll_failed.set()
            raise OSError("child status unavailable")
        return original_status(sa, **kwargs)

    monkeypatch.setattr(Subagent, "status", status)

    def dispatch():
        try:
            subagent(
                agent_id,
                "context",
                mode="planner",
                execution_mode="parallel"
                if scenario in ("dispatch_error", "poll_error")
                else "sequential",
                max_time=0.25 if scenario == "sequential_timeout" else None,
                subtasks=[
                    {"id": "a", "description": "A"},
                    {"id": "b", "description": "B"},
                ],
            )
        except BaseException as error:
            errors.append(error)

    caller = threading.Thread(target=dispatch)
    caller.start()
    try:
        assert started.wait(2)
        if scenario == "sequential_cancel":
            subagent_cancel(agent_id)
        assert stopped.wait(2)
        caller.join(2)
        assert not caller.is_alive()
        with _subagents_lock:
            planner = next(sa for sa in _subagents if sa.agent_id == agent_id)
        assert planner.thread is not None
        planner.thread.join(2)
        assert not planner.thread.is_alive()
        assert launched == ["dispatch-a"]
        assert subagent_status("dispatch-a")["status"] == "cancelled"
        if scenario == "poll_error":
            assert subagent_status("dispatch-b")["status"] == "cancelled"
        expected = {
            "sequential_cancel": "cancelled",
            "sequential_timeout": "timeout",
            "dispatch_error": "failure",
            "poll_error": "failure",
        }[scenario]
        assert subagent_wait(agent_id, timeout=2)["status"] == expected
        assert [str(error) for error in errors] == (
            ["second dispatch failed"] if scenario == "dispatch_error" else []
        )
    finally:
        release.set()
        caller.join(3)
        with _subagents_lock:
            runs = [sa for sa in _subagents if sa.agent_id.startswith(agent_id)]
        for run in runs:
            if run.thread and run.thread.ident is not None:
                run.thread.join(3)
        with _subagents_lock:
            _subagents[:] = [sa for sa in _subagents if sa not in runs]
        with _subagent_results_lock:
            for run in runs:
                _subagent_results.pop(run.agent_id, None)


@pytest.mark.parametrize("parallel", [False, True])
def test_planner_is_running_when_published(monkeypatch, tmp_path: Path, parallel):
    """UI/status polling during metadata persistence must not see a dead run."""
    cli = importlib.import_module("gptme.cli.main")
    api = importlib.import_module("gptme.tools.subagent.api")
    execution = importlib.import_module("gptme.tools.subagent.execution")
    models = importlib.import_module("gptme.llm.models")
    profiles = importlib.import_module("gptme.profiles")
    monkeypatch.setattr(cli, "get_logdir", lambda name: tmp_path / name)
    monkeypatch.setattr(models, "get_default_model", lambda: None)
    monkeypatch.setattr(profiles, "get_profile", lambda _: None)
    from gptme.logmanager import LogManager

    monkeypatch.setattr(
        LogManager,
        "get_current_log",
        lambda: MagicMock(logdir=tmp_path / "parent", current_branch="main"),
    )
    agent_id = f"planner-published-{parallel}"
    observed = []
    executed = threading.Event()
    persist = api.persist_subagent_meta

    def poll_while_persisting(sa):
        if sa.agent_id == agent_id:
            observed.append(subagent_status(agent_id)["status"])
            observed.append(
                next(row for row in subagent_list() if row["agent_id"] == agent_id)[
                    "status"
                ]
            )
            observed.append(
                next(
                    row
                    for row in api.subagent_snapshots(sa.parent_logdir)
                    if row.agent_id == agent_id
                ).status
            )
        persist(sa)

    def executor(**kwargs):
        executed.set()
        set_subagent_result_if_absent(
            kwargs["agent_id"], ReturnType("success", "executed")
        )

    monkeypatch.setattr(api, "persist_subagent_meta", poll_while_persisting)
    monkeypatch.setattr(execution, "_create_subagent_thread", executor)
    try:
        subagent(
            agent_id,
            "context",
            mode="planner",
            execution_mode="parallel" if parallel else "sequential",
            subtasks=[{"id": "a", "description": "do A"}],
        )
        assert observed == ["running", "running", "running"]
        assert executed.wait(2)
        assert subagent_wait(agent_id, timeout=3)["status"] == "success"
    finally:
        with _subagents_lock:
            runs = [sa for sa in _subagents if sa.agent_id.startswith(agent_id)]
        for run in runs:
            if run.thread:
                run.thread.join(3)
        with _subagents_lock:
            _subagents[:] = [sa for sa in _subagents if sa not in runs]
        with _subagent_results_lock:
            for run in runs:
                _subagent_results.pop(run.agent_id, None)


def test_planner_keyboard_interrupt_cancels_launched_child(monkeypatch, tmp_path: Path):
    """Ctrl+C in sequential dispatch retains the public Stop contract."""
    from gptme.tools.complete import SessionCompleteException
    from gptme.tools.subagent.hooks import _subagent_control_hook
    from gptme.tools.subagent.stop import STOPPED_BY_USER, stop_turn_subagents

    cli = importlib.import_module("gptme.cli.main")
    execution = importlib.import_module("gptme.tools.subagent.execution")
    models = importlib.import_module("gptme.llm.models")
    profiles = importlib.import_module("gptme.profiles")
    monkeypatch.setattr(cli, "get_logdir", lambda name: tmp_path / name)
    monkeypatch.setattr(models, "get_default_model", lambda: None)
    monkeypatch.setattr(profiles, "get_profile", lambda _: None)
    from gptme.logmanager import LogManager

    monkeypatch.setattr(
        LogManager,
        "get_current_log",
        lambda: MagicMock(logdir=tmp_path / "parent", current_branch="main"),
    )
    agent_id = "planner-interrupted"
    started = threading.Event()
    stopped = threading.Event()
    release = threading.Event()

    def executor(**kwargs):
        manager = MagicMock(logdir=kwargs["logdir"])
        started.set()
        while not release.wait(0.01):
            try:
                list(_subagent_control_hook(manager))
            except SessionCompleteException:
                stopped.set()
                return

    def interrupt_wait(thread):
        assert started.wait(2)
        raise KeyboardInterrupt

    monkeypatch.setattr(execution, "_create_subagent_thread", executor)
    monkeypatch.setattr(execution, "_wait_while_alive", interrupt_wait)
    try:
        with pytest.raises(KeyboardInterrupt):
            subagent(
                agent_id,
                "context",
                mode="planner",
                execution_mode="sequential",
                subtasks=[
                    {"id": "a", "description": "do A"},
                    {"id": "b", "description": "must not launch"},
                ],
            )
        stop_turn_subagents(
            MagicMock(logdir=tmp_path / "parent", current_branch="main"), 0
        )
        result = subagent_status(agent_id)
        assert result["status"] == "cancelled"
        assert result["result"] == STOPPED_BY_USER
        assert stopped.wait(2)
        assert subagent_status(f"{agent_id}-a")["status"] == "cancelled"
        with _subagents_lock:
            planner = next(sa for sa in _subagents if sa.agent_id == agent_id)
            assert not any(sa.agent_id == f"{agent_id}-b" for sa in _subagents)
        assert planner.thread is not None
        planner.thread.join(3)
        assert not planner.thread.is_alive()
        assert planner.queued_notice is None
    finally:
        release.set()
        with _subagents_lock:
            runs = [sa for sa in _subagents if sa.agent_id.startswith(agent_id)]
        for run in runs:
            if run.thread:
                run.thread.join(3)
        with _subagents_lock:
            _subagents[:] = [sa for sa in _subagents if sa not in runs]
        with _subagent_results_lock:
            for run in runs:
                _subagent_results.pop(run.agent_id, None)


@pytest.mark.parametrize("execution_mode", ["sequential", "parallel"])
def test_planner_interrupt_at_monitor_start_completes_dispatch(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    execution_mode: Literal["sequential", "parallel"],
) -> None:
    """Ctrl+C after monitor startup must cancel and release its dispatch wait."""
    from gptme.tools.subagent.stop import STOPPED_BY_USER

    cli = importlib.import_module("gptme.cli.main")
    planner_module = importlib.import_module("gptme.tools.subagent.planner")
    models = importlib.import_module("gptme.llm.models")
    profiles = importlib.import_module("gptme.profiles")
    monkeypatch.setattr(cli, "get_logdir", lambda name: tmp_path / name)
    monkeypatch.setattr(models, "get_default_model", lambda: None)
    monkeypatch.setattr(profiles, "get_profile", lambda _: None)
    agent_id = f"planner-monitor-start-{execution_mode}"
    entered = threading.Event()
    dispatch_events: list[threading.Event] = []
    original_monitor = planner_module.monitor_planner
    original_start = threading.Thread.start

    def monitor(
        planner: Subagent,
        dispatched: threading.Event,
        children: list[Subagent],
        timer: threading.Timer | None,
    ) -> None:
        dispatch_events.append(dispatched)
        entered.set()
        original_monitor(planner, dispatched, children, timer)

    def interrupt_after_start(thread: threading.Thread) -> None:
        original_start(thread)
        # The caller already holds the registry lock during monitor startup.
        is_monitor = any(
            sa.agent_id == agent_id and sa.thread is thread for sa in _subagents
        )
        if is_monitor:
            assert entered.wait(2)
            raise KeyboardInterrupt

    monkeypatch.setattr(planner_module, "monitor_planner", monitor)
    monkeypatch.setattr(threading.Thread, "start", interrupt_after_start)
    try:
        with pytest.raises(KeyboardInterrupt):
            subagent(
                agent_id,
                "context",
                mode="planner",
                execution_mode=execution_mode,
                subtasks=[{"id": "a", "description": "must not launch"}],
            )
        with _subagents_lock:
            planner = next(sa for sa in _subagents if sa.agent_id == agent_id)
            assert not any(sa.agent_id == f"{agent_id}-a" for sa in _subagents)
        assert planner.thread is not None
        planner.thread.join(2)
        assert not planner.thread.is_alive()
        assert subagent_status(agent_id)["status"] == "cancelled"
        assert subagent_status(agent_id)["result"] == STOPPED_BY_USER
        assert planner.queued_notice is None
        assert dispatch_events[0].is_set()
    finally:
        # Release the old implementation's stranded monitor even on RED.
        for dispatched in dispatch_events:
            dispatched.set()
        with _subagents_lock:
            runs = [sa for sa in _subagents if sa.agent_id == agent_id]
        for run in runs:
            if run.thread:
                run.thread.join(3)
        with _subagents_lock:
            _subagents[:] = [sa for sa in _subagents if sa not in runs]
        with _subagent_results_lock:
            _subagent_results.pop(agent_id, None)


@pytest.mark.slow
@pytest.mark.parametrize("use_subprocess", [False, True])
@pytest.mark.parametrize("execution_mode", ["sequential", "parallel"])
def test_planner_interrupt_at_child_start_keeps_cancellation_ownership(
    monkeypatch,
    tmp_path: Path,
    use_subprocess: bool,
    execution_mode: Literal["sequential", "parallel"],
):
    """An interrupt after Thread.start cannot strand a launched executor."""
    import subprocess
    import sys

    from gptme.tools.complete import SessionCompleteException
    from gptme.tools.subagent.hooks import _subagent_control_hook
    from gptme.tools.subagent.stop import STOPPED_BY_USER
    from gptme.tools.subagent.types import SubtaskDef

    cli = importlib.import_module("gptme.cli.main")
    execution = importlib.import_module("gptme.tools.subagent.execution")
    models = importlib.import_module("gptme.llm.models")
    profiles = importlib.import_module("gptme.profiles")
    monkeypatch.setattr(cli, "get_logdir", lambda name: tmp_path / name)
    monkeypatch.setattr(models, "get_default_model", lambda: None)
    monkeypatch.setattr(profiles, "get_profile", lambda _: None)
    agent_id = f"planner-start-{use_subprocess}-{execution_mode}"
    started = threading.Event()
    stopped = threading.Event()
    release = threading.Event()
    processes = []

    def executor(**kwargs):
        manager = MagicMock(logdir=kwargs["logdir"])
        started.set()
        while not release.wait(0.01):
            try:
                list(_subagent_control_hook(manager))
            except SessionCompleteException:
                stopped.set()
                return

    def launch_process(**kwargs):
        process = subprocess.Popen(
            [sys.executable, "-c", "import time; time.sleep(60)"],
            cwd=kwargs["workspace"],
            start_new_session=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        processes.append(process)
        started.set()
        return process

    original_start = threading.Thread.start

    def interrupt_after_start(thread):
        target = getattr(thread, "_target", None)
        is_executor = getattr(target, "__name__", "") in (
            "run_executor",
            "_run_executor_subprocess",
        )
        original_start(thread)
        if is_executor:
            assert started.wait(2)
            raise KeyboardInterrupt

    monkeypatch.setattr(execution, "_create_subagent_thread", executor)
    monkeypatch.setattr(execution, "_run_subagent_subprocess", launch_process)
    monkeypatch.setattr(threading.Thread, "start", interrupt_after_start)
    subtask: SubtaskDef = {"id": "a", "description": "do A"}
    if use_subprocess:
        subtask["role"] = "verify"
    try:
        with pytest.raises(KeyboardInterrupt):
            subagent(
                agent_id,
                "context",
                mode="planner",
                execution_mode=execution_mode,
                workdir=tmp_path,
                subtasks=[subtask],
            )
        with _subagents_lock:
            planner = next(sa for sa in _subagents if sa.agent_id == agent_id)
            child = next(sa for sa in _subagents if sa.agent_id == f"{agent_id}-a")
        assert planner.thread is not None
        planner.thread.join(3)
        assert not planner.thread.is_alive()
        assert subagent_status(agent_id)["status"] == "cancelled"
        assert subagent_status(agent_id)["result"] == STOPPED_BY_USER
        assert subagent_status(child.agent_id)["status"] == "cancelled"
        if use_subprocess:
            assert len(processes) == 1
            assert processes[0].poll() is not None
        else:
            assert stopped.wait(2)
        assert child.thread is not None
        child.thread.join(3)
        assert not child.thread.is_alive()
    finally:
        release.set()
        for process in processes:
            if process.poll() is None:
                process.terminate()
            process.wait(timeout=5)
        with _subagents_lock:
            runs = [sa for sa in _subagents if sa.agent_id.startswith(agent_id)]
        for run in runs:
            if run.thread:
                run.thread.join(5)
        with _subagents_lock:
            _subagents[:] = [sa for sa in _subagents if sa not in runs]
        with _subagent_results_lock:
            for run in runs:
                _subagent_results.pop(run.agent_id, None)


def test_same_planner_id_in_two_conversations_keeps_both_outcomes(
    monkeypatch, tmp_path: Path
):
    """After a restart each conversation finds its own planner, not the other's."""
    from gptme.logmanager import LogManager
    from gptme.tools.subagent.persistence import (
        load_subagent_by_id,
        load_subagent_outcome,
    )

    execution = importlib.import_module("gptme.tools.subagent.execution")
    for module, name, value in [
        ("gptme.cli.main", "get_logdir", lambda name: tmp_path / name),
        ("gptme.llm.models", "get_default_model", lambda: None),
        ("gptme.profiles", "get_profile", lambda _: None),
    ]:
        monkeypatch.setattr(importlib.import_module(module), name, value)
    parents = {"first": tmp_path / "first", "second": tmp_path / "second"}
    current = "first"

    def executor(**kwargs):
        set_subagent_result_if_absent(
            kwargs["agent_id"], ReturnType("success", f"report for {current}")
        )

    monkeypatch.setattr(execution, "_create_subagent_thread", executor)
    try:
        for current, parent in parents.items():
            monkeypatch.setattr(
                LogManager,
                "get_current_log",
                lambda parent=parent: MagicMock(logdir=parent, current_branch="main"),
            )
            subagent(
                "shared",
                "context",
                mode="planner",
                subtasks=[{"id": current, "description": "work"}],
            )
            assert subagent_wait("shared", timeout=5)["status"] == "success"

        for name, parent in parents.items():
            restored = load_subagent_by_id("shared", tmp_path, owner=parent)
            assert restored is not None
            outcome = load_subagent_outcome(restored)
            assert outcome is not None
            assert outcome.result is not None
            assert f"report for {name}" in outcome.result
    finally:
        with _subagents_lock:
            runs = [sa for sa in _subagents if sa.agent_id.startswith("shared")]
        for run in runs:
            if run.thread:
                run.thread.join(6)
        with _subagents_lock:
            _subagents[:] = [sa for sa in _subagents if sa not in runs]
        with _subagent_results_lock:
            for run in runs:
                _subagent_results.pop(run.agent_id, None)


@pytest.mark.slow
@pytest.mark.parametrize("timed_out", [False, True])
def test_planner_waits_for_subprocess_outcome_publication(
    monkeypatch, tmp_path, timed_out
):
    """An exited process is not final until its monitor publishes cleanup/timeout."""
    import subprocess
    import sys

    from gptme.logmanager import Log
    from gptme.message import Message

    execution = importlib.import_module("gptme.tools.subagent.execution")
    for module, name, value in [
        ("gptme.cli.main", "get_logdir", lambda name: tmp_path / name),
        ("gptme.llm.models", "get_default_model", lambda: None),
        ("gptme.profiles", "get_profile", lambda _: None),
    ]:
        monkeypatch.setattr(importlib.import_module(module), name, value)
    cleanup_entered = threading.Event()
    release_cleanup = threading.Event()
    processes = []
    agent_id = "planner-publication"

    def launch_process(**kwargs):
        logdir = kwargs["logdir"]
        Log(
            [
                Message("user", "task"),
                Message("assistant", "transcript answer"),
                Message("system", "Task complete"),
            ]
        ).write_jsonl(logdir / "conversation.jsonl")
        with _subagents_lock:
            child = next(sa for sa in _subagents if sa.agent_id == f"{agent_id}-a")
        object.__setattr__(child, "timeout", 0.1 if timed_out else 5)
        process = subprocess.Popen(
            [
                sys.executable,
                "-c",
                "import time; time.sleep(60)" if timed_out else "pass",
            ],
            cwd=kwargs["workspace"],
            start_new_session=True,
        )
        processes.append(process)
        return process

    def cleanup(sa):
        assert sa.process is not None and sa.process.poll() is not None
        cleanup_entered.set()
        assert release_cleanup.wait(5)
        return "preserved-executor-branch"

    monkeypatch.setattr(execution, "_run_subagent_subprocess", launch_process)
    monkeypatch.setattr(execution, "_cleanup_isolation", cleanup)
    try:
        subagent(
            agent_id,
            "context",
            mode="planner",
            workdir=tmp_path,
            subtasks=[{"id": "a", "description": "verify", "role": "verify"}],
        )
        assert cleanup_entered.wait(3)
        # Poll through several monitor ticks with an exited process but no outcome.
        assert subagent_wait(agent_id, timeout=1)["status"] == "running"
        release_cleanup.set()
        result = subagent_wait(agent_id, timeout=5, max_result_chars=0)
        assert result["status"] == ("failure" if timed_out else "success")
        assert (
            f"{agent_id}-a: {'timeout' if timed_out else 'success'}" in result["result"]
        )
        assert "preserved-executor-branch" in result["result"]
        if timed_out:
            assert "Process killed after" in result["result"]
    finally:
        release_cleanup.set()
        for process in processes:
            if process.poll() is None:
                process.terminate()
            process.wait(timeout=5)
        with _subagents_lock:
            runs = [sa for sa in _subagents if sa.agent_id.startswith(agent_id)]
        for run in runs:
            if run.thread:
                run.thread.join(5)
        with _subagents_lock:
            _subagents[:] = [sa for sa in _subagents if sa not in runs]
        with _subagent_results_lock:
            for run in runs:
                _subagent_results.pop(run.agent_id, None)
