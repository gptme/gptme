"""A subagent's result reaches its parent once, and without a wasted turn.

The children here run the real ``chat()`` loop in a real thread; only the model
reply is scripted.
"""

import importlib
import json
import threading
import time
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace

import pytest

import gptme.llm.llm_mock as llm_mock
import gptme.tools.subagent.execution as execution
import gptme.tools.subagent.hooks as hooks
from gptme.message import Message
from gptme.tools import init_tools
from gptme.tools.base import set_tool_format
from gptme.tools.subagent import (
    subagent,
    subagent_batch,
    subagent_continue,
    subagent_parallel,
    subagent_pipeline,
    subagent_status,
    subagent_wait,
    subagent_wait_any,
)
from gptme.tools.subagent.persistence import _subagent_to_dict
from gptme.tools.subagent.types import (
    ReturnType,
    Subagent,
    _completion_queue,
    _subagent_results,
    _subagents,
    set_subagent_result_if_absent,
)


@pytest.fixture(autouse=True)
def clean_state():
    def reset():
        _subagents.clear()
        _subagent_results.clear()
        _completion_queue.queue.clear()

    reset()
    yield
    for sa in list(_subagents):
        if sa.thread is not None and sa.thread.ident is not None:
            sa.thread.join(10)
    reset()


@pytest.fixture
def replies(monkeypatch, tmp_path) -> list[str]:
    """Script the children's replies. Returns the list of replies still unused."""
    script: list[str] = []

    monkeypatch.setattr(llm_mock, "_generate", lambda *a: script.pop(0))
    # `gptme.chat` can also be the function the package exports.
    chat_module = importlib.import_module("gptme.chat")
    monkeypatch.setattr(chat_module, "_start_auto_naming_thread", lambda *a, **k: None)
    monkeypatch.setenv("GPTME_LOGS_HOME", str(tmp_path / "logs"))
    monkeypatch.setenv("GPTME_NO_EXAMPLES", "1")
    workspace = tmp_path / "ws"
    workspace.mkdir()
    monkeypatch.chdir(workspace)
    init_tools(["shell", "subagent"])
    set_tool_format("markdown")
    return script


def _join(agent_id: str) -> None:
    """Wait until the run, including its notification, is over."""
    sa = next(s for s in reversed(_subagents) if s.agent_id == agent_id)
    assert sa.thread is not None
    sa.thread.join(20)
    assert not sa.thread.is_alive()


def _notices() -> list[str]:
    parents = {sa.parent_logdir for sa in _subagents} | {None}
    return [
        message.content
        for parent in parents
        for message in hooks._subagent_completion_hook(
            SimpleNamespace(logdir=parent)  # type: ignore[arg-type]
        )
    ]


def _spawn(agent_id: str, **kwargs) -> None:
    subagent(agent_id, "What is 12 * 12?", model="mock/echo", **kwargs)


# -- a plain-text answer ends the child ------------------------------------


def test_text_answer_is_the_result_without_an_extra_turn(replies):
    replies += ["144", "```complete\nextra turn\n```"]
    _spawn("calc")
    result = subagent_wait("calc", timeout=20)
    assert result["status"] == "success"
    assert result["result"].startswith("144\n")
    assert replies == ["```complete\nextra turn\n```"]


def test_schema_run_still_needs_complete(replies):
    replies += ["144", '```complete\n{"n": 144}\n```']
    _spawn("calc", output_schema={"n": int})
    result = subagent_wait("calc", timeout=20)
    assert (result["status"], result["result"]) == ("success", {"n": 144})
    assert replies == []


def test_continue_after_a_text_answer(replies):
    replies += ["144", "169"]
    _spawn("calc")
    assert subagent_wait("calc", timeout=20)["result"].startswith("144\n")
    _join("calc")
    subagent_continue("calc", "And 13 * 13?")
    assert subagent_wait("calc", timeout=20)["result"].startswith("169\n")


def test_clarify_still_asks_the_parent(replies):
    replies += ["```clarify\nWhich base?\n```"]
    _spawn("calc")
    result = subagent_wait("calc", timeout=20)
    assert (result["status"], result["result"]) == (
        "clarification_needed",
        "Which base?",
    )


def test_text_without_an_accepted_stop_is_not_an_answer(tmp_path):
    """A child that broke off after some text did not finish."""
    from gptme.logmanager import LogManager

    log = LogManager(logdir=tmp_path / "child", lock=False)
    log.append(Message("user", "task"))
    log.append(Message("assistant", "Let me look at the files first."))
    log.write(sync=True)
    sa = Subagent("child", "task", None, tmp_path / "child", None)
    assert sa._read_log().status == "failure"


@pytest.mark.parametrize(
    ("kwargs", "expected"),
    [
        ({}, True),
        ({"output_schema": "mod:Model"}, False),
        ({"output_schema_dict": {"n": int}}, False),
        ({"resume": True, "stop_on_answer": False}, False),
    ],
)
def test_subprocess_child_gets_the_flag(monkeypatch, tmp_path, kwargs, expected):
    seen: list[list[str]] = []

    def popen(cmd, **_):
        seen.append(cmd)
        return SimpleNamespace(pid=1)

    monkeypatch.setattr(execution.subprocess, "Popen", popen)
    logdir = tmp_path / "subagent-x"
    logdir.mkdir()
    execution._run_subagent_subprocess(
        "task", logdir, None, tmp_path, parent_allow_hosts=None, **kwargs
    )
    assert ("--stop-on-answer" in seen[0]) is expected


# -- a result the parent has read is not announced again -------------------

READS: dict[str, Callable[[], object]] = {
    "wait": lambda: subagent_wait("a", timeout=20),
    "status": lambda: subagent_status("a"),
    "wait_any": lambda: subagent_wait_any(["a"], timeout=20),
}


@pytest.mark.parametrize("read", READS)
def test_read_result_is_not_announced(replies, read):
    replies += ["144"]
    _spawn("a")
    _join("a")
    READS[read]()
    assert _notices() == []


def test_unread_result_is_announced_once(replies):
    replies += ["144"]
    _spawn("a")
    _join("a")
    notices = _notices()
    assert len(notices) == 1
    assert "144" in notices[0]
    assert _notices() == []


def test_batches_do_not_announce_what_they_return(replies):
    replies += ["1"] * 7
    subagent_batch([("a", "x"), ("b", "x")], model="mock/echo").wait_all(timeout=20)
    subagent_parallel([("c", "x"), ("d", "x")], timeout=20, model="mock/echo")
    subagent_parallel([("e", "x")], timeout=20, max_concurrent=1, model="mock/echo")
    subagent_pipeline(
        [("f", "x")],
        lambda p, _: p,
        lambda p, previous: previous,
        timeout=20,
        model="mock/echo",
    )
    for sa in list(_subagents):
        _join(sa.agent_id)
    assert replies == []
    assert _notices() == []


@pytest.mark.parametrize("collect", ["wait_any", "wait_all"])
def test_collecting_the_loser_later_delivers_it(replies, collect):
    """The first wait_any() stored b's result without returning it."""
    replies += ["1", "2"]
    job = subagent_batch([("b", "x"), ("a", "x")], model="mock/echo")
    first, _ = job.wait_any(timeout=20)
    _join("a")
    _join("b")
    other = {"a": "b", "b": "a"}[first]
    deadline = time.monotonic() + 10
    while other not in job.results and time.monotonic() < deadline:
        time.sleep(0.01)
    job.results.pop(first)  # so that wait_any() returns the stored one
    if collect == "wait_any":
        assert job.wait_any(timeout=20)[0] == other
    else:
        assert set(job.wait_all(timeout=20)) == {"a", "b"}
    assert _notices() == []


def test_stored_batch_result_does_not_silence_a_continuation(replies):
    replies += ["144", "169"]
    job = subagent_batch([("a", "x")], model="mock/echo")
    job.wait_all(timeout=20)
    _join("a")
    subagent_continue("a", "And 13 * 13?")
    _join("a")
    assert "144" in job.wait_all(timeout=20)["a"]["result"]
    notices = _notices()
    assert len(notices) == 1
    assert "169" in notices[0]


def test_loser_of_a_race_is_still_announced(replies, monkeypatch):
    """wait_any() returns one result. The parent has not seen the other."""
    release = threading.Event()
    real = execution._create_subagent_thread

    def slow_b(**kwargs):
        if kwargs["agent_id"] == "b":
            release.wait(20)
        return real(**kwargs)

    monkeypatch.setattr(execution, "_create_subagent_thread", slow_b)
    replies += ["1", "2"]
    _spawn("a")
    _spawn("b")
    assert subagent_wait_any(["a", "b"], timeout=20)[0] == "a"
    release.set()
    _join("a")
    _join("b")
    notices = _notices()
    assert len(notices) == 1
    assert "'b'" in notices[0]


def test_continuation_is_announced_after_the_first_result_was_read(replies):
    replies += ["144", "169"]
    _spawn("a")
    subagent_wait("a", timeout=20)
    _join("a")
    subagent_continue("a", "And 13 * 13?")
    _join("a")
    notices = _notices()
    assert len(notices) == 1
    assert "169" in notices[0]


@pytest.mark.parametrize("queued_first", [True, False])
def test_read_and_notice_in_either_order(tmp_path, monkeypatch, queued_first):
    """The outcome is published before its notice, so a read can fall in between."""
    cues: list[str] = []
    monkeypatch.setattr(hooks, "_play_completion_cue", cues.append)
    parent = tmp_path / "parent"
    run = Subagent("a", "x", None, tmp_path / "a", None, parent_logdir=parent)
    _subagents.append(run)
    set_subagent_result_if_absent("a", ReturnType("success", "144"), attempt=run)

    def notify():
        hooks.notify_completion("a", "success", "144", parent_logdir=parent, run=run)

    if queued_first:
        notify()
    subagent_status("a")
    if not queued_first:
        notify()
    subagent_status("a")
    assert _notices() == []
    assert cues == ["success"]


def test_placeholder_does_not_hide_the_real_outcome(tmp_path):
    """A batch deadline is not the run's own result."""
    from gptme.tools.subagent.batch import _mark_delivered

    run = Subagent("a", "x", None, Path(tmp_path / "a"), None)
    _subagents.append(run)
    set_subagent_result_if_absent("a", ReturnType("success", "144"), attempt=run)
    _mark_delivered(run, "timeout")
    assert not run.result_delivered


def test_task_that_never_started_leaves_an_older_run_alone(tmp_path):
    """Both runs are called "a". The batch may only collect the one it spawned."""
    old = Subagent("a", "x", None, tmp_path / "a", None)
    _subagents.append(old)
    set_subagent_result_if_absent("a", ReturnType("timeout", "too slow"), attempt=old)
    hooks.notify_completion("a", "timeout", "too slow", run=old)
    result = subagent_parallel([("a", "x")], timeout=0, max_concurrent=1)
    assert result[0]["status"] == "timeout"
    assert len(_notices()) == 1


def test_run_with_a_queued_notice_can_be_persisted(tmp_path):
    run = Subagent("a", "x", None, tmp_path / "a", None, parent_logdir=tmp_path)
    _subagents.append(run)
    hooks.notify_completion("a", "success", "144", parent_logdir=tmp_path, run=run)
    assert run.queued_notice is not None
    json.dumps(_subagent_to_dict(run))
