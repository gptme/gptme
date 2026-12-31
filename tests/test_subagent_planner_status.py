"""The planner's ID represents its exact executor runs, not a missing log."""

import importlib
import threading
from pathlib import Path

import pytest

from gptme.tools.subagent import (
    subagent,
    subagent_cancel,
    subagent_list,
    subagent_status,
    subagent_wait,
)
from gptme.tools.subagent.types import (
    ReturnType,
    Status,
    _subagent_results,
    _subagent_results_lock,
    _subagents,
    _subagents_lock,
)


@pytest.mark.parametrize("terminal", ["success", "failure", "cancelled"])
@pytest.mark.parametrize("parent_stop", [None, "cancelled", "timeout"])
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
    agent_id = f"planner-{terminal}"

    def executor(**kwargs):
        if kwargs["agent_id"].endswith("-b"):
            started.set()
            assert release.wait(5)
        with _subagent_results_lock:
            _subagent_results[kwargs["agent_id"]] = ReturnType(
                terminal if kwargs["agent_id"].endswith("-b") else "success",
                "executor report",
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
        release.set()
        result = subagent_wait(agent_id, timeout=5)
        assert result["status"] == (parent_stop or terminal)
        if parent_stop is None:
            assert "executor report" in result["result"]
            assert f"{agent_id}-a: success" in result["result"]
            assert f"{agent_id}-b: {terminal}" in result["result"]
        from gptme.tools.subagent.persistence import (
            load_subagent_meta,
            load_subagent_outcome,
        )

        with _subagents_lock:
            planner = next(sa for sa in _subagents if sa.agent_id == agent_id)
        assert planner.thread is not None
        planner.thread.join(2)
        assert not planner.thread.is_alive()
        restored = load_subagent_meta(tmp_path / f"subagent-{agent_id}")
        assert restored is not None
        outcome = load_subagent_outcome(restored)
        assert outcome is not None
        assert outcome.status == (parent_stop or terminal)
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
