"""Tests for GET /api/v2/conversations/<id>/subagents."""

import threading
import time
from datetime import datetime
from pathlib import Path
from uuid import uuid4

import pytest

pytest.importorskip(
    "flask", reason="flask not installed, install server extras (-E server)"
)

from flask.testing import FlaskClient  # fmt: skip

from gptme.dirs import get_logs_dir  # fmt: skip
from gptme.server.subagents_api import MAX_RESULT_CHARS  # fmt: skip
from gptme.tools.subagent import Subagent  # fmt: skip
from gptme.tools.subagent.persistence import (  # fmt: skip
    persist_subagent_meta,
    persist_subagent_outcome,
)
from gptme.tools.subagent.types import (  # fmt: skip
    ReturnType,
    _completion_queue,
    _subagent_results,
    _subagent_results_lock,
    _subagents,
    _subagents_lock,
)

pytestmark = [pytest.mark.timeout(10)]


@pytest.fixture(autouse=True)
def _isolated_registry(monkeypatch):
    monkeypatch.setattr(
        "gptme.tools.subagent.api._maybe_rehydrate_registry", lambda: None
    )
    with _subagents_lock, _subagent_results_lock:
        saved = list(_subagents), dict(_subagent_results)
        _subagents.clear()
        _subagent_results.clear()
    yield
    with _subagents_lock, _subagent_results_lock:
        _subagents[:] = saved[0]
        _subagent_results.clear()
        _subagent_results.update(saved[1])


@pytest.fixture
def conv(client: FlaskClient) -> str:
    name = f"test-subagents-{uuid4().hex[:8]}"
    resp = client.put(f"/api/v2/conversations/{name}", json={"prompt": "Test."})
    assert resp.status_code == 200
    return name


def _spawn(
    parent: str,
    agent_id: str,
    logdir: Path,
    *,
    thread: threading.Thread | None = None,
    branch: str = "main",
    started_at: float | None = None,
) -> Subagent:
    sa = Subagent(
        agent_id=agent_id,
        prompt=f"task for {agent_id}",
        thread=thread,
        logdir=logdir,
        model=None,
        parent_logdir=get_logs_dir() / parent,
        parent_branch=branch,
        started_at=started_at or time.time(),
    )
    with _subagents_lock:
        _subagents.append(sa)
    persist_subagent_meta(sa)
    return sa


def _get(client: FlaskClient, conv: str, query: str = "") -> list[dict]:
    resp = client.get(f"/api/v2/conversations/{conv}/subagents{query}")
    assert resp.status_code == 200
    return resp.get_json()["subagents"]


def test_no_subagents_and_missing_conversation(client: FlaskClient, conv: str):
    assert _get(client, conv) == []
    assert client.get("/api/v2/conversations/nope/subagents").status_code == 404


def test_running_run_reports_elapsed_and_progress(
    client: FlaskClient, conv: str, tmp_path
):
    gate = threading.Event()
    thread = threading.Thread(target=gate.wait, daemon=True)
    thread.start()
    try:
        sa = _spawn(
            conv, "live", tmp_path / "live", thread=thread, started_at=time.time() - 30
        )
        object.__setattr__(sa, "latest_progress", "reading the docs")
        [run] = _get(client, conv)
    finally:
        gate.set()
        thread.join(timeout=2)
    assert run["status"] == "running"
    assert run["elapsed_s"] >= 30
    # Naive local time like message timestamps, so clients can order both.
    started = datetime.fromisoformat(run["started_at"])
    assert started.tzinfo is None
    assert started.timestamp() == pytest.approx(sa.started_at, abs=0.001)
    assert run["progress"] == "reading the docs"
    assert run["prompt_preview"] == "task for live"
    assert run["result"] is None
    # Outside the logs directory, so it is not a conversation the UI can open.
    assert run["conversation_id"] is None


def test_reused_agent_id_keeps_each_runs_own_outcome(
    client: FlaskClient, conv: str, tmp_path
):
    first = _spawn(conv, "dup", tmp_path / "run1", started_at=100.0)
    persist_subagent_outcome(
        first, ReturnType("failure", "no network", duration_s=12.5, tool_uses=3)
    )
    second = _spawn(conv, "dup", tmp_path / "run2", started_at=200.0)
    result = ReturnType("success", {"answer": 42}, duration_s=7.0)
    persist_subagent_outcome(second, result)
    with _subagent_results_lock:
        _subagent_results["dup"] = result

    runs = _get(client, conv)
    assert [(r["status"], r["elapsed_s"], r["tool_uses"]) for r in runs] == [
        ("failure", 12.5, 3),
        ("success", 7.0, None),
    ]
    assert runs[0]["result"] == "no network"
    assert '"answer": 42' in runs[1]["result"]


def test_run_without_a_recorded_outcome_is_unknown_not_failed(
    client: FlaskClient, conv: str, tmp_path
):
    _spawn(conv, "elsewhere", tmp_path / "elsewhere", started_at=100.0)
    [run] = _get(client, conv)
    assert run["status"] == "unknown"
    assert run["elapsed_s"] is None


def test_scoped_to_conversation_and_branch(client: FlaskClient, conv: str, tmp_path):
    _spawn(conv, "main-run", tmp_path / "a")
    _spawn(conv, "side-run", tmp_path / "b", branch="side")
    _spawn("another-conversation", "stranger", tmp_path / "c")
    assert {r["agent_id"] for r in _get(client, conv)} == {"main-run", "side-run"}
    assert [r["agent_id"] for r in _get(client, conv, "?branch=side")] == ["side-run"]


def test_long_result_is_truncated_and_child_conversation_linked(
    client: FlaskClient, conv: str
):
    child = get_logs_dir() / f"subagent-long-{uuid4().hex[:4]}"
    child.mkdir(parents=True)
    (child / "conversation.jsonl").write_text("")
    sa = _spawn(conv, "long", child)
    persist_subagent_outcome(sa, ReturnType("success", "x" * (MAX_RESULT_CHARS + 1)))
    [run] = _get(client, conv)
    assert len(run["result"]) == MAX_RESULT_CHARS
    assert run["result_truncated"] is True
    assert run["conversation_id"] == child.name


def test_child_conversation_is_linked_through_a_symlinked_logs_dir(
    client: FlaskClient, conv: str, tmp_path
):
    link = tmp_path / "logs-link"
    link.symlink_to(get_logs_dir(), target_is_directory=True)
    name = f"subagent-linked-{uuid4().hex[:4]}"
    (get_logs_dir() / name).mkdir(parents=True)
    (get_logs_dir() / name / "conversation.jsonl").write_text("")
    # The child's logdir is built from the unresolved path.
    _spawn(conv, "linked", link / name)
    [run] = _get(client, conv)
    assert run["conversation_id"] == name


def test_reading_does_not_consume_completion_notices(
    client: FlaskClient, conv: str, tmp_path
):
    _spawn(conv, "a", tmp_path / "a")
    before = _completion_queue.qsize()
    parent = (get_logs_dir() / conv).resolve()
    _completion_queue.put((parent, "a", "success", "done", "main"))
    try:
        _get(client, conv)
        assert _completion_queue.qsize() == before + 1
    finally:
        with _completion_queue.mutex:
            _completion_queue.queue.pop()
