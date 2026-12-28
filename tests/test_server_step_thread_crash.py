"""A step thread that crashes before step() cleans up must release its reservation."""

import threading
import time
from typing import Any, cast
from uuid import uuid4

import pytest

pytest.importorskip("flask")

from gptme.logmanager import LogManager
from gptme.server import session_step
from gptme.server.session_models import SessionManager


def _capture_new_threads(seen: set[threading.Thread]) -> list[threading.Thread]:
    """Return (and remember) the worker threads spawned since ``seen``."""
    new = [t for t in threading.enumerate() if t not in seen]
    seen.update(new)
    return new


@pytest.mark.filterwarnings("ignore::pytest.PytestUnhandledThreadExceptionWarning")
@pytest.mark.parametrize("persistence_fails", [False, True])
def test_step_thread_crash_releases_generating(
    client, tmp_path, monkeypatch, persistence_fails
):
    name = f"test-step-crash-{uuid4().hex}"
    result = client.put(
        f"/api/v2/conversations/{name}",
        json={
            "prompt": "Be helpful.",
            "config": {"chat": {"workspace": str(tmp_path)}},
        },
    )
    assert result.status_code == 200
    session = SessionManager.get_session(result.get_json()["session_id"])
    assert session is not None

    def crash(*args, **kwargs):
        # e.g. record_runtime_selection() on a bare provider name, which runs
        # before step()'s own try/finally
        raise ValueError("not enough values to unpack (expected 2, got 1)")

    monkeypatch.setattr(session_step, "step", crash)
    if persistence_fails:

        def fail_persistence(*args, **kwargs):
            raise OSError("conversation storage unavailable")

        monkeypatch.setattr(session_step, "_persist_generation_error", fail_persistence)
    woken: list[str] = []
    monkeypatch.setattr(
        SessionManager,
        "retry_deferred_watch_wakes",
        classmethod(lambda cls, conv_id: woken.append(conv_id)),
    )
    drained: list[str] = []

    def record_drain(conv_id: str) -> bool:
        drained.append(conv_id)
        return False

    monkeypatch.setattr(session_step, "_drain_pending_tool_continuations", record_drain)
    session.checkpoint_needs_continuation = True
    first_event = session.events_count
    seen = set(threading.enumerate())
    workers: list[threading.Thread] = []
    try:
        assert session_step._start_step_thread(name, session, "anthropic", tmp_path)
        workers.extend(_capture_new_threads(seen))
        deadline = time.monotonic() + 5
        while not woken and time.monotonic() < deadline:
            time.sleep(0.02)

        # The release happens in one step_lock section; read under it.
        with session.step_lock:
            assert not session.generating
            assert session.generating_since is None
            assert session.last_error and "unpack" in session.last_error
            assert session.checkpoint_needs_continuation is False
            events, _ = session.read_events(first_event)
        types = [e["type"] for e in events if e["type"] in ("error", "step_complete")]
        assert types == ["error", "step_complete"]
        assert woken == [name]
        # A queued tool reply goes before deferred wakes, as on normal release.
        assert drained == [name]
        reloaded = LogManager.load(name, lock=False)
        persisted_error = any(
            message.role == "system"
            and message.content
            == "Error: not enough values to unpack (expected 2, got 1)"
            for message in reloaded.log.messages
        )
        assert persisted_error is not persistence_fails
        # The conversation accepts new work again instead of answering 409.
        response = client.post(
            f"/api/v2/conversations/{name}",
            json={"role": "user", "content": "still there?"},
        )
        assert response.status_code == 200
    finally:
        for worker in workers:
            worker.join(5)
            assert not worker.is_alive()
        SessionManager.remove_session(session.id)


@pytest.mark.parametrize("replacement_backend", ["inprocess", "acp"])
def test_step_thread_raise_after_release_keeps_new_reservation(
    client, tmp_path, monkeypatch, replacement_backend
):
    """step() can release, then re-raise (STEP_PRE SessionCompleteException).

    A non-reserved caller (in-process or ACP) that reserves in that gap must
    not have its reservation cleared by the first thread's crash handler, which would
    report a clean stop as a failure and admit a second concurrent step.
    """
    from gptme.tools.complete import SessionCompleteException

    name = f"test-step-reraise-{uuid4().hex}"
    result = client.put(
        f"/api/v2/conversations/{name}",
        json={
            "prompt": "Be helpful.",
            "config": {"chat": {"workspace": str(tmp_path)}},
        },
    )
    assert result.status_code == 200
    session = SessionManager.get_session(result.get_json()["session_id"])
    assert session is not None

    second_started = threading.Event()
    finish_second = threading.Event()
    handler_done = threading.Event()
    calls: list[int | None] = []

    def fake_step(*args, step_seq=None, **kwargs):
        calls.append(step_seq)
        if len(calls) == 1:
            # Mirror step()'s STEP_PRE SessionCompleteException branch:
            # release under step_lock, emit step_complete, then re-raise.
            with session.step_lock:
                session.generating = False
                session.generating_since = None
                SessionManager.add_event(name, {"type": "step_complete"})
            # A replacement worker reserves through either backend's
            # non-reserved path before the crash handler takes step_lock.
            if replacement_backend == "acp":
                assert session_step._start_acp_step_thread(name, session, tmp_path)
            else:
                assert session_step._start_step_thread(
                    name, session, "anthropic", tmp_path
                )
            assert second_started.wait(5)
            raise SessionCompleteException("budget exhausted")
        second_started.set()
        finish_second.wait(5)
        with session.step_lock:
            if session.step_seq == step_seq:
                session.generating = False
                session.generating_since = None
                SessionManager.add_event(name, {"type": "step_complete"})

    def excepthook(args):
        if isinstance(args.exc_value, SessionCompleteException):
            handler_done.set()

    async def fake_acp_step(*args, **kwargs):
        fake_step(*args, **kwargs)

    monkeypatch.setattr(session_step, "step", fake_step)
    monkeypatch.setattr(session_step, "_acp_step", fake_acp_step)
    monkeypatch.setattr(threading, "excepthook", excepthook)
    monkeypatch.setattr(
        SessionManager,
        "retry_deferred_watch_wakes",
        classmethod(lambda cls, conv_id: None),
    )
    first_event = session.events_count
    seen = set(threading.enumerate())
    workers: list[threading.Thread] = []
    try:
        assert session_step._start_step_thread(name, session, "anthropic", tmp_path)
        workers.extend(_capture_new_threads(seen))
        assert handler_done.wait(5)
        # The second worker (spawned by the first, from inside fake_step) is
        # still running: it blocks on finish_second.
        workers.extend(_capture_new_threads(seen))

        with session.step_lock:
            # The second step's reservation survives the first thread's crash.
            assert session.generating
            assert session.last_error is None
            events, _ = session.read_events(first_event)
        types = [e["type"] for e in events if e["type"] in ("error", "step_complete")]
        assert types == ["step_complete"]
        # The two reservations hold distinct epochs.
        assert len(calls) == 2 and calls[0] != calls[1]
    finally:
        finish_second.set()
        # remove_session() does not join the workers; GPTME_STRICT_THREAD_LEAKS=1
        # would otherwise fail the test after its assertions.
        for worker in workers:
            worker.join(5)
            assert not worker.is_alive()
        SessionManager.remove_session(session.id)


@pytest.mark.filterwarnings("ignore::pytest.PytestUnhandledThreadExceptionWarning")
def test_step_thread_crash_empty_error_reports_failed(client, tmp_path, monkeypatch):
    """A bare ``RuntimeError()`` stringifies to "".

    The release path must fall back to a non-empty message so ``last_error``
    stays truthy (A2A reports FAILED, not COMPLETED/SUBMITTED) and webui SSE
    clients receive a non-empty error event.
    """
    from gptme.server import a2a_api

    name = f"test-step-crash-empty-{uuid4().hex}"
    result = client.put(
        f"/api/v2/conversations/{name}",
        json={
            "prompt": "Be helpful.",
            "config": {"chat": {"workspace": str(tmp_path)}},
        },
    )
    assert result.status_code == 200
    session = SessionManager.get_session(result.get_json()["session_id"])
    assert session is not None

    def crash(*args, **kwargs):
        raise RuntimeError  # bare: str(exc) == ""

    monkeypatch.setattr(session_step, "step", crash)
    woken: list[str] = []
    monkeypatch.setattr(
        SessionManager,
        "retry_deferred_watch_wakes",
        classmethod(lambda cls, conv_id: woken.append(conv_id)),
    )
    # Mark the conversation as A2A-created so _task_from_conversation can read it.
    a2a_api._write_origin_marker(name)
    first_event = session.events_count
    seen = set(threading.enumerate())
    workers: list[threading.Thread] = []
    try:
        assert session_step._start_step_thread(name, session, "anthropic", tmp_path)
        workers.extend(_capture_new_threads(seen))
        deadline = time.monotonic() + 5
        while not woken and time.monotonic() < deadline:
            time.sleep(0.02)

        with session.step_lock:
            assert not session.generating
            assert session.last_error == "Generation failed"
            events, _ = session.read_events(first_event)
        error_events = [e for e in events if e.get("type") == "error"]
        assert error_events
        # read_events() is typed as a union of event TypedDicts; the error
        # event's payload is not expressible in that union.
        assert cast("dict[str, Any]", error_events[-1])["error"] == "Generation failed"

        task = a2a_api._task_from_conversation(name)
        assert task["status"]["state"] == "TASK_STATE_FAILED"
    finally:
        for worker in workers:
            worker.join(5)
            assert not worker.is_alive()
        SessionManager.remove_session(session.id)


@pytest.mark.filterwarnings("ignore::pytest.PytestUnhandledThreadExceptionWarning")
@pytest.mark.parametrize("persistence_fails", [False, True])
def test_crash_publishes_error_early_but_completes_after_persistence(
    client, tmp_path, monkeypatch, persistence_fails
):
    """A2A sees the error early; queued steps wait for storage cleanup to finish."""
    name = f"test-crash-slow-storage-{uuid4().hex}"
    result = client.put(
        f"/api/v2/conversations/{name}",
        json={"prompt": "test", "config": {"chat": {"workspace": str(tmp_path)}}},
    )
    session = SessionManager.get_session(result.get_json()["session_id"])
    assert session is not None
    persisting = threading.Event()
    release = threading.Event()
    finished = threading.Event()

    def crash(*args, **kwargs):
        raise ValueError("setup failed")

    def slow_persist(*args, **kwargs):
        persisting.set()
        assert release.wait(5)
        if persistence_fails:
            raise OSError("conversation storage unavailable")

    monkeypatch.setattr(session_step, "step", crash)
    monkeypatch.setattr(session_step, "_persist_generation_error", slow_persist)
    monkeypatch.setattr(threading, "excepthook", lambda args: finished.set())
    first_event = session.events_count
    seen = set(threading.enumerate())
    workers: list[threading.Thread] = []
    try:
        assert session_step._start_step_thread(name, session, "anthropic", tmp_path)
        assert persisting.wait(5)
        workers.extend(_capture_new_threads(seen))
        events, _ = session.read_events(first_event)
        assert [
            e["type"] for e in events if e["type"] in ("error", "step_complete")
        ] == ["error"]
        # The error is observable without step_lock, but completion must not
        # advertise admission while persistence still holds the writer locks.
        assert session.generating
        release.set()
        assert finished.wait(5)
        with session.step_lock:
            assert not session.generating
            assert session.generating_since is None
            events, _ = session.read_events(first_event)
        assert [
            e["type"] for e in events if e["type"] in ("error", "step_complete")
        ] == ["error", "step_complete"]
        # This is the write the UI queues behind step_complete. It no longer
        # waits behind the crash handler's transcript persistence.
        response = client.post(
            f"/api/v2/conversations/{name}",
            json={"role": "user", "content": "queued follow-up"},
        )
        assert response.status_code == 200
    finally:
        release.set()
        assert finished.wait(5)
        for worker in workers:
            worker.join(5)
            assert not worker.is_alive()
        SessionManager.remove_session(session.id)


@pytest.mark.parametrize(
    ("saved", "sent"),
    [
        ("claude-sonnet-5-5", "anthropic/claude-sonnet-5-5"),
        ("openai-subscription", None),  # the provider's recommended model
        ("openai/gpt-6-astra", "openai/gpt-6-astra"),
    ],
)
def test_step_runs_a_model_saved_without_its_provider(
    client, tmp_path, monkeypatch, saved, sent
):
    """`gptme -m NAME` saves NAME as typed; the web chat must be able to go on."""
    from gptme.llm.models import get_recommended_model
    from gptme.model_attestation import get_selection_trace

    sent = sent or f"{saved}/{get_recommended_model(saved)}"
    monkeypatch.chdir(tmp_path)
    name = f"test-step-bare-model-{uuid4().hex}"
    result = client.put(
        f"/api/v2/conversations/{name}",
        json={
            "prompt": "Be helpful.",
            "messages": [{"role": "user", "content": "hi"}],
            "config": {"chat": {"workspace": str(tmp_path), "model": saved}},
        },
    )
    assert result.status_code == 200
    session = SessionManager.get_session(result.get_json()["session_id"])
    assert session is not None
    models: list[str] = []

    def reply(messages, model, *args, **kwargs):
        models.append(model)
        return iter(["Hello."])

    monkeypatch.setattr(session_step, "_stream", reply)
    monkeypatch.setattr(session_step, "_try_auto_name_and_notify", lambda *a, **k: None)
    session.step_seq = 1
    session.generating = True
    try:
        session_step.step(name, session, saved, tmp_path, step_seq=1)
        assert models == [sent]
        trace = get_selection_trace()
        assert trace and trace.selection
        assert trace.selection.requested_model == saved
        assert trace.selection.resolved_model == sent
        assert LogManager.load(name, lock=False).log.messages[-1].content == "Hello."
    finally:
        SessionManager.remove_session(session.id)
