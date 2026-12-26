"""Peer ingress uses real task logs and durable admission, never billable work."""

import json
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

import pytest

from gptme.message import Message

pytest.importorskip(
    "flask", reason="flask not installed, install server extras (-E server)"
)

from gptme.server import a2a_api as api
from gptme.server.session_models import (
    PendingToolContinuation,
    SessionManager,
    ToolExecution,
)
from gptme.tools import ToolUse


def send(text="hello", task_id=None):
    message = {"role": "ROLE_USER", "parts": [{"text": text}]}
    if task_id:
        message["taskId"] = task_id
    return {
        "jsonrpc": "2.0",
        "id": 1,
        "method": "SendMessage",
        "params": {"message": message},
    }


def get(task_id):
    return {"jsonrpc": "2.0", "id": 2, "method": "GetTask", "params": {"id": task_id}}


def headers(grant):
    return {"X-A2A-Peer-Grant-Id": grant, "X-A2A-Peer-Label": "test peer"}


def owner_headers():
    return {"X-A2A-Owner": "1"}


def complete(session):
    from gptme.hooks import current_session_id

    token = current_session_id.set(session.id)
    try:
        SessionManager.add_event(session.conversation_id, {"type": "step_complete"})
    finally:
        current_session_id.reset(token)


@pytest.fixture
def peers(client, monkeypatch, tmp_path):
    monkeypatch.setenv("GPTME_LOGS_HOME", str(tmp_path))
    monkeypatch.setenv("GPTME_A2A_TRUST_PEER_HEADERS", "true")
    monkeypatch.setenv("GPTME_A2A_MAX_ACTIVE_TASKS_PER_GRANT", "1")
    monkeypatch.setenv("GPTME_A2A_BLOCKING_TIMEOUT", "0")
    monkeypatch.setattr(api, "get_prompt", lambda **kw: [Message("system", "test")])
    monkeypatch.setattr(api, "_resolve_model", lambda config: "openai/gpt-4o-mini")
    starts = []

    def start(**kw):
        starts.append(kw["conversation_id"])
        kw["session"].generating = True
        kw["session"].generating_branch = "main"
        return True

    monkeypatch.setattr(api, "_start_step_thread", start)
    yield client, starts, tmp_path
    for task_id in starts:
        SessionManager.remove_all_sessions_for_conversation(task_id)


def test_peer_ownership_and_resume_denial(peers):
    client, starts, root = peers
    task = client.post("/api/a2a", json=send(), headers=headers("grant-a")).get_json()[
        "result"
    ]["task"]
    marker = json.loads((root / task["id"] / api.A2A_ORIGIN_MARKER).read_text())
    assert marker["peer_grant_id"] == "grant-a"
    before = (root / task["id"] / "conversation.jsonl").read_bytes()
    for payload in (get(task["id"]), send("forbidden", task["id"])):
        denied = client.post(
            "/api/a2a", json=payload, headers=headers("grant-b")
        ).get_json()
        assert denied["error"]["code"] == api.A2A_TASK_NOT_FOUND
    assert (root / task["id"] / "conversation.jsonl").read_bytes() == before
    assert len(starts) == 1
    assert (
        "result"
        in client.post(
            "/api/a2a", json=get(task["id"]), headers=headers("grant-a")
        ).get_json()
    )
    assert (
        "result"
        in client.post(
            "/api/a2a", json=get(task["id"]), headers=owner_headers()
        ).get_json()
    )  # owner


def test_timeout_keeps_slot_and_other_grant_is_independent(peers):
    client, starts, _ = peers
    first = client.post("/api/a2a", json=send(), headers=headers("grant-a")).get_json()
    assert first["result"]["task"]["status"]["state"] == "TASK_STATE_WORKING"
    refused = client.post(
        "/api/a2a", json=send(), headers=headers("grant-a")
    ).get_json()
    assert refused["error"]["data"][0]["reason"] == "PEER_TASK_LIMIT"
    assert (
        "result"
        in client.post("/api/a2a", json=send(), headers=headers("grant-b")).get_json()
    )
    assert len(starts) == 2


def test_peer_cap_is_atomic(peers):
    client, starts, _ = peers
    app = client.application
    barrier = Barrier(2)

    def request():
        with app.test_client() as other:
            barrier.wait(timeout=5)
            return other.post(
                "/api/a2a", json=send(), headers=headers("grant-a")
            ).get_json()

    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(lambda _: request(), range(2)))
    assert sum("result" in item for item in results) == 1
    assert len(starts) == 1


def test_pending_approval_retains_slot_then_terminal_releases(peers):
    from gptme.logmanager import LogManager
    from gptme.server.a2a_reservations import PeerTaskStore

    client, starts, root = peers
    task = client.post("/api/a2a", json=send(), headers=headers("grant-a")).get_json()[
        "result"
    ]["task"]
    task_id = task["id"]
    session = SessionManager.get_sessions_for_conversation(task_id)[0]
    session.generating = False
    session.pending_tools["approval"] = ToolExecution(
        "approval", ToolUse("shell", [], "pwd")
    )
    complete(session)
    assert PeerTaskStore(root).is_active(task_id)
    session.pending_tools.clear()
    manager = LogManager.load(task_id, lock=False)
    manager.append(Message("assistant", "done"))
    manager.write()
    complete(session)
    assert not PeerTaskStore(root).is_active(task_id)
    assert (
        "result"
        in client.post("/api/a2a", json=send(), headers=headers("grant-a")).get_json()
    )
    # Terminal resume must reacquire, and cannot bypass the other task's slot.
    refused = client.post(
        "/api/a2a", json=send("resume", task_id), headers=headers("grant-a")
    ).get_json()
    assert refused["error"]["data"][0]["reason"] == "PEER_TASK_LIMIT"
    assert len(starts) == 2


def test_restart_unknown_task_stays_reserved(peers):
    from gptme.server.a2a_reservations import PeerTaskStore

    client, _, root = peers
    task = client.post("/api/a2a", json=send(), headers=headers("grant-a")).get_json()[
        "result"
    ]["task"]
    SessionManager.remove_all_sessions_for_conversation(task["id"])
    assert PeerTaskStore(root).is_active(task["id"])
    fetched = client.post(
        "/api/a2a", json=get(task["id"]), headers=headers("grant-a")
    ).get_json()
    assert fetched["result"]["task"]["status"]["state"] == "TASK_STATE_WORKING"
    refused = client.post(
        "/api/a2a", json=send(), headers=headers("grant-a")
    ).get_json()
    assert "error" in refused


def test_failed_start_releases_slot(peers, monkeypatch):
    from gptme.server.a2a_reservations import PeerTaskStore

    client, _, root = peers
    attempted = []

    def fail_start(**kw):
        attempted.append(kw["conversation_id"])
        raise RuntimeError("failed start")

    monkeypatch.setattr(api, "_start_step_thread", fail_start)
    assert (
        "error"
        in client.post("/api/a2a", json=send(), headers=headers("grant-a")).get_json()
    )
    from gptme.server import a2a_peers

    assert len(attempted) == 1
    task_id = attempted[0]
    assert (root / task_id / api.A2A_ORIGIN_MARKER).is_file()
    store = PeerTaskStore(root)
    assert store.owner(task_id) == "grant-a"
    assert not store.is_active(task_id)
    assert task_id not in a2a_peers._workers
    assert task_id not in a2a_peers._completions
    assert task_id not in a2a_peers._acquisitions


def test_peer_headers_are_opt_in(peers, monkeypatch):
    client, _, root = peers
    monkeypatch.delenv("GPTME_A2A_TRUST_PEER_HEADERS")
    task = client.post("/api/a2a", json=send(), headers=headers("spoofed")).get_json()[
        "result"
    ]["task"]
    marker = json.loads((root / task["id"] / api.A2A_ORIGIN_MARKER).read_text())
    assert marker.get("peer_grant_id") is None


def test_active_followup_reuses_slot_without_second_worker(peers):
    client, starts, _ = peers
    task = client.post("/api/a2a", json=send(), headers=headers("grant-a")).get_json()[
        "result"
    ]["task"]
    response = client.post(
        "/api/a2a", json=send("followup", task["id"]), headers=headers("grant-a")
    ).get_json()
    assert "result" in response
    assert len(starts) == 1


def test_owner_task_is_not_reachable_by_peer(peers):
    client, _, _ = peers
    task = client.post("/api/a2a", json=send(), headers=owner_headers()).get_json()[
        "result"
    ]["task"]
    assert (
        "error"
        in client.post(
            "/api/a2a", json=get(task["id"]), headers=headers("grant-a")
        ).get_json()
    )


def test_missing_or_corrupt_peer_ledger_fails_closed(peers):
    client, _, root = peers
    task = client.post("/api/a2a", json=send(), headers=headers("grant-a")).get_json()[
        "result"
    ]["task"]
    (root / "a2a-reservations.sqlite3").unlink()
    for payload in (get(task["id"]), send("resume", task["id"])):
        assert (
            "error"
            in client.post(
                "/api/a2a", json=payload, headers=headers("grant-a")
            ).get_json()
        )


@pytest.mark.parametrize("operation", ["new", "get", "resume"])
def test_invalid_peer_identity_is_not_an_owner_fallback(peers, caplog, operation):
    client, starts, root = peers
    task = client.post("/api/a2a", json=send(), headers=headers("grant-a")).get_json()[
        "result"
    ]["task"]
    log_path = root / task["id"] / "conversation.jsonl"
    before = log_path.read_bytes()
    payload = {
        "new": send(),
        "get": get(task["id"]),
        "resume": send("forbidden", task["id"]),
    }[operation]
    caplog.clear()
    response = client.post(
        "/api/a2a", json=payload, headers=headers("bad, grant")
    ).get_json()
    assert response["error"]["code"] == api.JSONRPC_INVALID_PARAMS
    assert response["id"] == payload["id"]
    assert not any(record.exc_info for record in caplog.records)
    assert log_path.read_bytes() == before
    assert len(starts) == 1
    assert len(list(root.glob("*/a2a_origin.json"))) == 1


def test_mounted_card_integration(peers, monkeypatch):
    client, _, _ = peers
    monkeypatch.setenv("GPTME_TRUST_PROXY_HEADERS", "true")
    response = client.get(
        "/.well-known/agent-card.json",
        base_url="https://fleet.test",
        headers={"X-Forwarded-Prefix": "/api/v1/instances/instance-1"},
    )
    assert (
        response.get_json()["supportedInterfaces"][0]["url"]
        == "https://fleet.test/api/v1/instances/instance-1/api/a2a"
    )
    bad = client.get(
        "/.well-known/agent-card.json",
        headers={"X-Forwarded-Prefix": "//attacker.test"},
    )
    assert bad.status_code == 400


def test_pending_continuation_does_not_free_slot(peers):
    from gptme.server.a2a_reservations import PeerTaskStore

    client, _, root = peers
    task = client.post("/api/a2a", json=send(), headers=headers("grant-a")).get_json()[
        "result"
    ]["task"]
    session = SessionManager.get_sessions_for_conversation(task["id"])[0]
    session.generating = False
    SessionManager._pending_continuations[task["id"]]["main"] = PendingToolContinuation(
        session, "openai/gpt-4o-mini", root, "main", session.step_seq
    )
    try:
        complete(session)
        assert PeerTaskStore(root).is_active(task["id"])
    finally:
        SessionManager._pending_continuations.pop(task["id"], None)


def test_terminal_resume_reacquires_and_completed_restart_stays_terminal(peers):
    from gptme.logmanager import LogManager
    from gptme.server.a2a_reservations import PeerTaskStore

    client, starts, root = peers
    task = client.post("/api/a2a", json=send(), headers=headers("grant-a")).get_json()[
        "result"
    ]["task"]
    task_id = task["id"]
    session = SessionManager.get_sessions_for_conversation(task_id)[0]
    session.generating = False
    manager = LogManager.load(task_id, lock=False)
    manager.append(Message("assistant", "done"))
    manager.write()
    complete(session)
    assert not PeerTaskStore(root).is_active(task_id)
    SessionManager.remove_all_sessions_for_conversation(task_id)
    fetched = client.post(
        "/api/a2a", json=get(task_id), headers=headers("grant-a")
    ).get_json()
    assert fetched["result"]["task"]["status"]["state"] == "TASK_STATE_COMPLETED"
    assert (
        "result"
        in client.post(
            "/api/a2a", json=send("again", task_id), headers=headers("grant-a")
        ).get_json()
    )
    assert PeerTaskStore(root).is_active(task_id)
    assert len(starts) == 2


def test_restart_cannot_be_bypassed_by_unrelated_ui_session(peers):
    client, starts, _ = peers
    task = client.post("/api/a2a", json=send(), headers=headers("grant-a")).get_json()[
        "result"
    ]["task"]
    task_id = task["id"]
    SessionManager.remove_all_sessions_for_conversation(task_id)
    SessionManager.create_session(task_id)
    denied = client.post(
        "/api/a2a", json=send("resume", task_id), headers=headers("grant-a")
    ).get_json()
    assert denied["error"]["data"][0]["reason"] == "TASK_BUSY"
    assert len(starts) == 1


def test_contended_completion_reconciles_on_get(peers):
    from threading import Event, Thread

    from gptme.server.a2a_reservations import PeerTaskStore

    client, _, root = peers
    task = client.post("/api/a2a", json=send(), headers=headers("grant-a")).get_json()[
        "result"
    ]["task"]
    task_id = task["id"]
    session = SessionManager.get_sessions_for_conversation(task_id)[0]
    session.generating = False
    ready, release = Event(), Event()

    def hold():
        with SessionManager.conversation_lock(task_id):
            ready.set()
            release.wait(5)

    worker = Thread(target=hold)
    worker.start()
    try:
        assert ready.wait(5)
        complete(session)
        assert PeerTaskStore(root).is_active(task_id)
    finally:
        release.set()
        worker.join(5)
    # Idle cleanup can evict the worker before a caller retries admission.
    from datetime import datetime, timedelta, timezone

    session.last_activity = datetime.now(tz=timezone.utc) - timedelta(hours=2)
    SessionManager.clean_inactive_sessions()
    assert session not in SessionManager.get_sessions_for_conversation(task_id)
    # The next admission must recover the recorded completion without requiring
    # the caller to poll or resume the old task first.
    response = client.post(
        "/api/a2a", json=send(), headers=headers("grant-a")
    ).get_json()
    assert "result" in response
    assert not PeerTaskStore(root).is_active(task_id)


def test_cleanup_then_other_session_completion_keeps_peer_slot(peers):
    from datetime import datetime, timedelta, timezone

    from gptme.hooks import current_session_id
    from gptme.server.a2a_reservations import PeerTaskStore

    client, starts, root = peers
    task_id = client.post(
        "/api/a2a", json=send(), headers=headers("grant-a")
    ).get_json()["result"]["task"]["id"]
    worker = SessionManager.get_sessions_for_conversation(task_id)[0]
    worker.generating_since = datetime.now(tz=timezone.utc) - timedelta(hours=2)
    SessionManager.clean_inactive_sessions()
    assert not worker.generating
    assert worker not in SessionManager.get_sessions_for_conversation(task_id)
    viewer = SessionManager.create_session(task_id)
    token = current_session_id.set(viewer.id)
    try:
        SessionManager.add_event(task_id, {"type": "step_complete"})
    finally:
        current_session_id.reset(token)
    assert PeerTaskStore(root).is_active(task_id)
    refused = client.post(
        "/api/a2a", json=send(), headers=headers("grant-a")
    ).get_json()
    assert refused["error"]["data"][0]["reason"] == "PEER_TASK_LIMIT"
    assert len(starts) == 1
    # Only the original worker's terminal publisher can now release its slot.
    token = current_session_id.set(worker.id)
    try:
        SessionManager.add_event(task_id, {"type": "step_complete"})
    finally:
        current_session_id.reset(token)
    assert not PeerTaskStore(root).is_active(task_id)


def test_other_session_completion_cannot_release_removed_generating_peer(peers):
    from gptme.server.a2a_reservations import PeerTaskStore

    client, starts, root = peers
    task_id = client.post(
        "/api/a2a", json=send(), headers=headers("grant-a")
    ).get_json()["result"]["task"]["id"]
    worker = SessionManager.get_sessions_for_conversation(task_id)[0]
    SessionManager.remove_session(worker.id)
    assert worker.generating
    viewer = SessionManager.create_session(task_id)
    assert not viewer.generating
    # An owner turn on the replacement session publishes a conversation-wide
    # event. It is not proof that the removed peer worker has stopped.
    SessionManager.add_event(task_id, {"type": "step_complete"})
    assert PeerTaskStore(root).is_active(task_id)
    refused = client.post(
        "/api/a2a", json=send(), headers=headers("grant-a")
    ).get_json()
    assert refused["error"]["data"][0]["reason"] == "PEER_TASK_LIMIT"
    assert len(starts) == 1
    worker.generating = False
    complete(worker)
    assert not PeerTaskStore(root).is_active(task_id)


def test_timeout_never_fabricates_terminal_evidence(peers):
    from gptme.server import a2a_peers
    from gptme.server.a2a_reservations import PeerTaskStore

    client, _, root = peers
    task = client.post("/api/a2a", json=send(), headers=headers("grant-a")).get_json()[
        "result"
    ]["task"]
    task_id = task["id"]
    assert task_id not in a2a_peers._completions
    session = SessionManager.get_sessions_for_conversation(task_id)[0]
    # The stale-session sweep can clear this flag without proving a worker
    # stopped. No real completion was published, so capacity must stay held.
    session.generating = False
    client.post("/api/a2a", json=get(task_id), headers=headers("grant-a"))
    assert PeerTaskStore(root).is_active(task_id)
    assert (
        "error"
        in client.post("/api/a2a", json=send(), headers=headers("grant-a")).get_json()
    )
    assert (
        "error"
        in client.post(
            "/api/a2a", json=send("resume", task_id), headers=headers("grant-a")
        ).get_json()
    )


def test_terminal_resume_during_owner_generation_does_not_reserve_or_append(peers):
    from gptme.server.a2a_reservations import PeerTaskStore

    client, starts, root = peers
    task_id = client.post(
        "/api/a2a", json=send(), headers=headers("grant-a")
    ).get_json()["result"]["task"]["id"]
    session = SessionManager.get_sessions_for_conversation(task_id)[0]
    session.generating = False
    complete(session)
    store = PeerTaskStore(root)
    assert not store.is_active(task_id)
    generation = store.generation(task_id)
    # The owner starts a new turn independently after the peer turn completed.
    session.generating = True
    log_path = root / task_id / "conversation.jsonl"
    before = log_path.read_bytes()
    response = client.post(
        "/api/a2a", json=send("peer followup", task_id), headers=headers("grant-a")
    ).get_json()
    assert response["error"]["data"][0]["reason"] == "TASK_BUSY"
    assert not store.is_active(task_id)
    assert store.generation(task_id) == generation
    assert log_path.read_bytes() == before
    assert (
        "result"
        in client.post("/api/a2a", json=send(), headers=headers("grant-a")).get_json()
    )
    assert len(starts) == 2


def test_peer_approval_survives_idle_cleanup_until_owner_finishes(peers):
    from datetime import datetime, timedelta, timezone

    from gptme.server.a2a_reservations import PeerTaskStore

    client, _, root = peers
    task_id = client.post(
        "/api/a2a", json=send(), headers=headers("grant-a")
    ).get_json()["result"]["task"]["id"]
    session = SessionManager.get_sessions_for_conversation(task_id)[0]
    session.generating = False
    session.pending_tools["approval"] = ToolExecution(
        "approval", ToolUse("shell", [], "pwd")
    )
    complete(session)
    session.last_activity = datetime.now(tz=timezone.utc) - timedelta(hours=2)
    SessionManager.clean_inactive_sessions()
    assert session in SessionManager.get_sessions_for_conversation(task_id)
    assert session.pending_tools
    assert PeerTaskStore(root).is_active(task_id)
    # Approval is owner-controlled: no peer endpoint silently executes tools.
    session.pending_tools.clear()
    complete(session)
    assert not PeerTaskStore(root).is_active(task_id)
    assert (
        "result"
        in client.post("/api/a2a", json=send(), headers=headers("grant-a")).get_json()
    )


@pytest.mark.parametrize(
    "damage", ["missing-ledger", "invalid-marker", "corrupt-ledger"]
)
def test_owner_retains_normal_api_access_when_a2a_ownership_is_invalid(peers, damage):
    client, starts, root = peers
    task_id = client.post(
        "/api/a2a", json=send(), headers=headers("grant-a")
    ).get_json()["result"]["task"]["id"]
    log_path = root / task_id / "conversation.jsonl"
    before = log_path.read_bytes()
    if damage == "missing-ledger":
        (root / "a2a-reservations.sqlite3").unlink()
    elif damage == "corrupt-ledger":
        (root / "a2a-reservations.sqlite3").write_bytes(b"not a SQLite database")
    else:
        (root / task_id / api.A2A_ORIGIN_MARKER).write_text("{}")
    identities: tuple[dict[str, str], ...] = (
        owner_headers(),
        headers("grant-a"),
        headers("grant-b"),
    )
    for identity in identities:
        for payload in (get(task_id), send("resume", task_id)):
            response = client.post(
                "/api/a2a", json=payload, headers=identity
            ).get_json()
            assert response["error"]["code"] == api.A2A_TASK_NOT_FOUND
    assert client.get(f"/api/v2/conversations/{task_id}").status_code == 200
    assert log_path.read_bytes() == before
    assert len(starts) == 1


@pytest.mark.parametrize("limit", ["abc", "2.5", "0", "-1"])
def test_invalid_peer_limit_fails_closed_before_creating_task(
    peers, monkeypatch, limit
):
    client, starts, root = peers
    monkeypatch.setenv("GPTME_A2A_MAX_ACTIVE_TASKS_PER_GRANT", limit)
    response = client.post(
        "/api/a2a", json=send(), headers=headers("grant-a")
    ).get_json()
    assert response["error"]["code"] == api.JSONRPC_INTERNAL_ERROR
    assert not starts
    assert not list(root.glob("*/a2a_origin.json"))


def test_approval_followup_cannot_replace_worker_with_newer_viewer(peers):
    from gptme.server import a2a_peers

    client, starts, root = peers
    task_id = client.post(
        "/api/a2a", json=send(), headers=headers("grant-a")
    ).get_json()["result"]["task"]["id"]
    worker = SessionManager.get_sessions_for_conversation(task_id)[0]
    worker.generating = False
    worker.pending_tools["approval"] = ToolExecution(
        "approval", ToolUse("shell", [], "pwd")
    )
    complete(worker)
    SessionManager.create_session(task_id)
    log_path = root / task_id / "conversation.jsonl"
    before = log_path.read_bytes()
    response = client.post(
        "/api/a2a", json=send("followup", task_id), headers=headers("grant-a")
    ).get_json()
    assert response["error"]["data"][0]["reason"] == "TASK_BUSY"
    assert a2a_peers._workers[task_id] is worker
    assert a2a_peers.awaiting_approval(worker)
    assert log_path.read_bytes() == before
    assert len(starts) == 1


def test_owner_marker_cannot_contradict_peer_ledger(peers):
    client, starts, root = peers
    task_id = client.post(
        "/api/a2a", json=send(), headers=headers("grant-a")
    ).get_json()["result"]["task"]["id"]
    (root / task_id / api.A2A_ORIGIN_MARKER).write_text('{"a2a_origin": true}')
    for payload in (get(task_id), send("resume", task_id)):
        response = client.post(
            "/api/a2a", json=payload, headers=owner_headers()
        ).get_json()
        assert response["error"]["code"] == api.A2A_TASK_NOT_FOUND
    assert len(starts) == 1


def test_rejected_new_tasks_do_not_allocate_conversation_locks(peers):
    client, starts, _ = peers
    client.post("/api/a2a", json=send(), headers=headers("grant-a"))
    before = set(SessionManager._conversation_locks)
    for _ in range(5):
        response = client.post(
            "/api/a2a", json=send(), headers=headers("grant-a")
        ).get_json()
        assert response["error"]["data"][0]["reason"] == "PEER_TASK_LIMIT"
    assert set(SessionManager._conversation_locks) == before
    assert len(starts) == 1


@pytest.mark.parametrize("operation", ["new", "get", "resume"])
def test_missing_identity_is_not_an_owner_fallback(peers, operation):
    client, starts, root = peers
    task_id = client.post(
        "/api/a2a", json=send(), headers=headers("grant-a")
    ).get_json()["result"]["task"]["id"]
    log_path = root / task_id / "conversation.jsonl"
    before = log_path.read_bytes()
    payload = {
        "new": send(),
        "get": get(task_id),
        "resume": send("forbidden", task_id),
    }[operation]
    response = client.post("/api/a2a", json=payload).get_json()
    assert response["error"]["code"] == api.JSONRPC_INVALID_PARAMS
    assert response["id"] == payload["id"]
    assert log_path.read_bytes() == before
    assert len(starts) == 1
    assert len(list(root.glob("*/a2a_origin.json"))) == 1


@pytest.mark.parametrize(
    "identity",
    [
        {"X-A2A-Owner": "wrong"},
        {"X-A2A-Owner": ""},
        {"X-A2A-Peer-Grant-Id": "grant-a", "X-A2A-Owner": "1"},
    ],
)
def test_invalid_or_conflicting_a2a_identity_is_rejected(peers, identity):
    client, starts, root = peers
    response = client.post("/api/a2a", json=send(), headers=identity).get_json()
    assert response["error"]["code"] == api.JSONRPC_INVALID_PARAMS
    assert starts == []
    assert not list(root.glob("*/a2a_origin.json"))


def test_owner_token_credential_replaces_default_marker(peers, monkeypatch):
    client, starts, root = peers
    monkeypatch.setenv("GPTME_A2A_OWNER_TOKEN", "opaque-owner-secret")
    refused = client.post("/api/a2a", json=send(), headers=owner_headers()).get_json()
    assert refused["error"]["code"] == api.JSONRPC_INVALID_PARAMS
    assert starts == []
    response = client.post(
        "/api/a2a",
        json=send(),
        headers={"X-A2A-Owner": "opaque-owner-secret"},
    ).get_json()
    assert "result" in response
    task_id = response["result"]["task"]["id"]
    marker = json.loads((root / task_id / api.A2A_ORIGIN_MARKER).read_text())
    assert marker.get("peer_grant_id") is None
    assert len(starts) == 1


@pytest.mark.parametrize("trust_peers", [False, True])
@pytest.mark.parametrize("operation", ["get", "resume"])
def test_locked_ledger_does_not_block_get_task(
    peers, monkeypatch, trust_peers, operation
):
    import sqlite3

    from gptme.server import a2a_reservations

    client, starts, root = peers
    task_id = client.post(
        "/api/a2a", json=send(), headers=headers("grant-a")
    ).get_json()["result"]["task"]["id"]
    before = (root / task_id / "conversation.jsonl").read_bytes()
    if not trust_peers:
        monkeypatch.delenv("GPTME_A2A_TRUST_PEER_HEADERS")
    identity = owner_headers() if trust_peers else {}
    # Exercise real SQLite contention without waiting the production 5 seconds.
    connect = sqlite3.connect

    def quick_connect(*args, **kwargs):
        kwargs["timeout"] = 0.01
        return connect(*args, **kwargs)

    with connect(root / "a2a-reservations.sqlite3") as writer:
        writer.execute("BEGIN IMMEDIATE")
        with monkeypatch.context() as patch:
            patch.setattr(a2a_reservations.sqlite3, "connect", quick_connect)
            payload = get(task_id) if operation == "get" else send("resume", task_id)
            response = client.post(
                "/api/a2a", json=payload, headers=identity
            ).get_json()
        if operation == "get":
            # Read-only GetTask must not contend for SQLite's write lock.
            assert response["id"] == payload["id"]
            assert response["result"]["task"]["id"] == task_id
        else:
            # Resuming still needs a write transaction and fails closed.
            assert response["error"]["code"] == api.JSONRPC_INTERNAL_ERROR
            assert response["id"] == payload["id"]
        assert (root / task_id / "conversation.jsonl").read_bytes() == before
        assert len(starts) == 1
    assert (
        "result"
        in client.post("/api/a2a", json=get(task_id), headers=identity).get_json()
    )


def test_docs_require_route_restriction_and_owner_marker():
    from pathlib import Path

    docs = (Path(__file__).resolve().parents[1] / "docs" / "server.rst").read_text(
        encoding="utf-8"
    )
    text = " ".join(docs.split())
    assert "route peer traffic only to ``/api/a2a`` and ``/.well-known/*``" in text
    assert "``/api/v2/*``" in text
    assert "approving its own tools" in text
    assert "X-A2A-Owner" in text
    assert "gptme-server a2a-repair" in text


def test_owner_a2a_resume_preserves_peer_task_accounting(peers):
    from gptme.logmanager import LogManager
    from gptme.server.a2a_reservations import PeerTaskStore

    client, starts, root = peers
    task_id = client.post(
        "/api/a2a", json=send(), headers=headers("grant-a")
    ).get_json()["result"]["task"]["id"]
    session = SessionManager.get_sessions_for_conversation(task_id)[0]
    session.generating = False
    manager = LogManager.load(task_id, lock=False)
    manager.append(Message("assistant", "done"))
    manager.write()
    complete(session)
    store = PeerTaskStore(root)
    assert not store.is_active(task_id)
    other_id = client.post(
        "/api/a2a", json=send(), headers=headers("grant-a")
    ).get_json()["result"]["task"]["id"]
    before = (root / task_id / "conversation.jsonl").read_bytes()
    response = client.post(
        "/api/a2a", json=send("owner resume", task_id), headers=owner_headers()
    ).get_json()
    assert response["error"]["data"][0]["reason"] == "PEER_TASK_LIMIT"
    assert not store.is_active(task_id)
    assert (root / task_id / "conversation.jsonl").read_bytes() == before
    assert len(starts) == 2
    other = SessionManager.get_sessions_for_conversation(other_id)[0]
    other.generating = False
    complete(other)
    assert (
        "result"
        in client.post(
            "/api/a2a", json=send("owner resume", task_id), headers=owner_headers()
        ).get_json()
    )
    assert store.owner(task_id) == "grant-a"
    assert store.is_active(task_id)
    assert len(starts) == 3


def test_corrupt_ledger_rejects_new_owner_task_before_dispatch(peers, monkeypatch):
    client, starts, root = peers
    monkeypatch.delenv("GPTME_A2A_TRUST_PEER_HEADERS")
    (root / "a2a-reservations.sqlite3").write_bytes(b"not a SQLite database")
    response = client.post("/api/a2a", json=send()).get_json()
    assert "error" in response
    assert starts == []
    assert list(root.glob("*/a2a_origin.json")) == []


@pytest.mark.slow
def test_werkzeug_drops_underscore_peer_headers(monkeypatch):
    """Pin Werkzeug's underscore-header filtering (gptme/gptme-cloud#1662).

    The Flask test client bypasses the socket-to-WSGI environ mapping, so use
    a real Werkzeug server. This tests that dependency's behaviour only, not
    gptme's startup path or production middleware. Switching production to a
    different WSGI server requires a separate check of its header handling.
    """
    import http.client
    import threading

    from flask import Flask
    from werkzeug.serving import make_server

    from gptme.server import a2a_peers

    monkeypatch.setenv("GPTME_A2A_TRUST_PEER_HEADERS", "1")
    app = Flask(__name__)
    app.add_url_rule("/peer", "peer", lambda: repr(a2a_peers.request_peer()))
    server = make_server("127.0.0.1", 0, app)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:

        def peer(headers: dict[str, str]) -> str:
            conn = http.client.HTTPConnection("127.0.0.1", server.server_port)
            conn.request("GET", "/peer", headers=headers)
            body = conn.getresponse().read().decode()
            conn.close()
            return body

        assert peer({"X-A2A-Peer-Grant-Id": "spoofed-grant"}) == "'spoofed-grant'"
        assert peer({"X-A2A-Owner": "1"}) == "None"
        assert (
            peer({"X_A2A_Peer_Grant_Id": "spoofed-grant", "X-A2A-Owner": "1"}) == "None"
        )
        assert (
            peer({"x_a2a_peer_grant_id": "spoofed-grant", "X-A2A-Owner": "1"}) == "None"
        )
    finally:
        server.shutdown()
        thread.join(timeout=5)
