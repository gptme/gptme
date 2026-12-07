"""Saved per-conversation tool approval policy (gptme/gptme#5695).

"Accept for this session" must survive later turns, reconnects and server
restarts until revoked, while every other conversation keeps asking. Turn and
count grants stay ephemeral.
"""

import random
import sys
import time
import unittest.mock
from collections.abc import Iterator
from pathlib import Path

import pytest

pytest.importorskip("flask", reason="flask not installed; install -E server")

import requests
from flask.testing import FlaskClient

from gptme.config import ChatConfig
from gptme.dirs import get_logs_dir
from gptme.tools import ToolUse

AUTH = {"Authorization": "Bearer test-token-for-server-thread"}


def _create(client: FlaskClient, chat: dict | None = None) -> str:
    conversation_id = f"test-approval-{random.randint(0, 10**9)}"
    body: dict = {"prompt": "You are an AI assistant for testing."}
    if chat is not None:
        body["config"] = {"chat": chat}
    resp = client.put(f"/api/v2/conversations/{conversation_id}", json=body)
    assert resp.status_code == 200, resp.get_json()
    return conversation_id


def _policy(client: FlaskClient, conversation_id: str):
    resp = client.get(f"/api/v2/conversations/{conversation_id}/config")
    assert resp.status_code == 200
    return resp.get_json()["chat"].get("approval_policy")


def _set(client: FlaskClient, conversation_id: str, policy):
    return client.put(
        f"/api/v2/conversations/{conversation_id}/approval-policy",
        json={"policy": policy},
    )


def test_policy_endpoint_saves_and_validates(client: FlaskClient):
    conversation_id = _create(client)
    assert _policy(client, conversation_id) is None

    for bad in (True, 1, "always", None):
        resp = _set(client, conversation_id, bad)
        assert resp.status_code == 400, bad
    assert _policy(client, conversation_id) is None

    resp = _set(client, conversation_id, "session")
    assert resp.status_code == 200
    assert resp.get_json()["approval_policy"] == "session"
    assert _policy(client, conversation_id) == "session"

    resp = _set(client, conversation_id, "ask")
    assert resp.status_code == 200
    assert _policy(client, conversation_id) == "ask"

    assert _set(client, "test-approval-missing", "session").status_code == 404


@pytest.mark.parametrize("policy", ["ask", "session"])
def test_missing_conversation_policy_does_not_allocate_lock(
    client: FlaskClient, policy: str
) -> None:
    from gptme.server.session_models import SessionManager

    conversation_id = f"test-approval-missing-{random.randint(0, 10**9)}"
    before = dict(SessionManager._conversation_locks)

    resp = _set(client, conversation_id, policy)

    assert resp.status_code == 404
    assert SessionManager._conversation_locks == before
    assert not (get_logs_dir() / conversation_id).exists()


def test_config_patch_and_creation_cannot_grant_or_revoke(client: FlaskClient):
    # Creation copying a config must not carry consent into the new chat.
    created = _create(client, {"workspace": "@log", "approval_policy": "session"})
    assert _policy(client, created) is None

    conversation_id = _create(client)
    assert _set(client, conversation_id, "session").status_code == 200
    # A settings form echoing a stale value neither revokes nor re-grants.
    resp = client.patch(
        f"/api/v2/conversations/{conversation_id}/config",
        json={"chat": {"approval_policy": "ask"}},
    )
    assert resp.status_code == 200
    assert _policy(client, conversation_id) == "session"


def test_fork_resets_policy(client: FlaskClient):
    conversation_id = _create(client)
    client.post(
        f"/api/v2/conversations/{conversation_id}",
        json={"role": "user", "content": "hi"},
    )
    assert _set(client, conversation_id, "session").status_code == 200
    log = client.get(f"/api/v2/conversations/{conversation_id}").get_json()["log"]
    resp = client.post(
        f"/api/v2/conversations/{conversation_id}/fork?after_message={len(log) - 1}"
    )
    assert resp.status_code == 200
    fork_id = resp.get_json()["conversation_id"]
    assert _policy(client, fork_id) is None
    assert _policy(client, conversation_id) == "session"


def test_saved_policy_fails_closed(tmp_path: Path, monkeypatch):
    from gptme.server import approval_policy

    monkeypatch.setattr(approval_policy, "get_logs_dir", lambda: tmp_path)
    assert approval_policy.saved_approval_policy("absent") == "ask"
    (tmp_path / "bad").mkdir()
    (tmp_path / "bad" / "config.toml").write_text("not = [valid")
    assert approval_policy.saved_approval_policy("bad") == "ask"
    (tmp_path / "odd").mkdir()
    (tmp_path / "odd" / "config.toml").write_text('[chat]\napproval_policy = "yes"\n')
    assert approval_policy.saved_approval_policy("odd") == "ask"
    (tmp_path / "ok").mkdir()
    (tmp_path / "ok" / "config.toml").write_text(
        '[chat]\napproval_policy = "session"\n'
    )
    assert approval_policy.saved_approval_policy("ok") == "session"


def test_chat_config_rejects_unknown_policy():
    with pytest.raises(ValueError, match="approval_policy"):
        ChatConfig.from_dict({"chat": {"approval_policy": "always"}})
    assert (
        ChatConfig.from_dict({"chat": {"approval_policy": "session"}}).approval_policy
        == "session"
    )


def test_revocation_only_withdraws_unstarted_policy_approvals():
    from gptme.server.approval_policy import (
        SOURCE_SESSION_POLICY,
        SOURCE_TURN,
        revoke_policy_approvals,
    )
    from gptme.server.session_models import SessionManager, ToolExecution

    conversation_id = f"test-approval-revoke-{random.randint(0, 10**9)}"
    session = SessionManager.create_session(conversation_id)
    try:

        def add(tool_id: str, source: str | None) -> ToolExecution:
            tool = ToolExecution(
                tool_id=tool_id,
                tooluse=ToolUse("shell", [], "true"),
                auto_confirm=source is not None,
                approval_source=source,
            )
            session.pending_tools[tool_id] = tool
            return tool

        queued = add("queued", SOURCE_SESSION_POLICY)
        running = add("running", SOURCE_SESSION_POLICY)
        session._executing_tools.add("running")
        turn = add("turn", SOURCE_TURN)

        revoked = revoke_policy_approvals(conversation_id)

        assert revoked == [queued]
        assert not queued.auto_confirm and queued.approval_source is None
        assert queued.to_pending_dict()["approval_source"] is None
        assert running.auto_confirm
        assert turn.auto_confirm and turn.approval_source == SOURCE_TURN
    finally:
        SessionManager.remove_session(session.id)


def _shell(command: str) -> ToolUse:
    return ToolUse(tool="shell", args=[], content=command)


def _wait_until(predicate, timeout: float = 10.0) -> bool:
    deadline = time.time() + timeout
    while time.time() < deadline:
        if predicate():
            return True
        time.sleep(0.1)
    return False


def _post_user_and_step(port: int, conversation_id: str, session_id: str, text: str):
    base = f"http://localhost:{port}/api/v2/conversations/{conversation_id}"
    requests.post(base, json={"role": "user", "content": text}, headers=AUTH)
    # No auto_confirm: the client default must not reset the saved policy.
    resp = requests.post(
        f"{base}/step",
        json={"session_id": session_id, "model": "openai/mock-model"},
        headers=AUTH,
    )
    assert resp.status_code == 200, resp.text


def _idle(conversation_id: str) -> bool:
    from gptme.server.session_models import SessionManager

    return not SessionManager.conversation_generating(
        conversation_id
    ) and not SessionManager.conversation_executing_tools(conversation_id)


@pytest.mark.slow
@pytest.mark.timeout(60)
def test_session_policy_survives_turns_and_stays_isolated(
    init_, setup_conversation, mock_generation, tmp_path
):
    """The bug in #5695: Accept all reset on the next user turn."""
    from gptme.server.session_models import SessionManager

    port, conversation_id, session_id = setup_conversation
    resp = requests.put(
        f"http://localhost:{port}/api/v2/conversations/{conversation_id}/approval-policy",
        json={"policy": "session"},
        headers=AUTH,
    )
    assert resp.status_code == 200

    first, second = tmp_path / "turn1", tmp_path / "turn2"
    mock_stream = mock_generation(
        [
            "Turn one.\n\n" + _shell(f"touch {first}").to_output("markdown"),
            "Done one.",
            "Turn two.\n\n" + _shell(f"touch {second}").to_output("markdown"),
            "Done two.",
        ]
    )
    with (
        unittest.mock.patch("gptme.server.session_step._stream", mock_stream),
        unittest.mock.patch(
            "gptme.server.session_step._try_auto_name_and_notify", return_value=None
        ),
    ):
        _post_user_and_step(port, conversation_id, session_id, "first")
        assert _wait_until(first.exists), "turn 1 tool waited for approval"
        assert _wait_until(lambda: _idle(conversation_id))

        _post_user_and_step(port, conversation_id, session_id, "second")
        assert _wait_until(second.exists), "turn 2 tool waited for approval"
        assert _wait_until(lambda: _idle(conversation_id))

    # Another conversation on the same server still asks.
    other_id = f"test-approval-other-{random.randint(0, 10**9)}"
    resp = requests.put(
        f"http://localhost:{port}/api/v2/conversations/{other_id}",
        json={"prompt": "testing", "config": {"chat": {"workspace": "@log"}}},
        headers=AUTH,
    )
    other_session = resp.json()["session_id"]
    third = tmp_path / "other"
    mock_stream = mock_generation(
        ["Other.\n\n" + _shell(f"touch {third}").to_output("markdown")]
    )
    with (
        unittest.mock.patch("gptme.server.session_step._stream", mock_stream),
        unittest.mock.patch(
            "gptme.server.session_step._try_auto_name_and_notify", return_value=None
        ),
    ):
        _post_user_and_step(port, other_id, other_session, "other")

        def pending():
            return [
                tool
                for s in SessionManager.get_sessions_for_conversation(other_id)
                for tool in s.pending_tools.values()
            ]

        assert _wait_until(lambda: bool(pending()))
        assert [(t.auto_confirm, t.approval_source) for t in pending()] == [
            (False, None)
        ]
        time.sleep(0.5)
        assert not third.exists()


@pytest.mark.slow
@pytest.mark.timeout(60)
def test_revocation_during_chain_stops_next_tool(
    init_, setup_conversation, mock_generation, tmp_path
):
    """A tool that revokes the policy mid-batch leaves the next tool pending."""
    from gptme.server.session_models import SessionManager

    port, conversation_id, session_id = setup_conversation
    url = f"http://localhost:{port}/api/v2/conversations/{conversation_id}/approval-policy"
    assert (
        requests.put(url, json={"policy": "session"}, headers=AUTH).status_code == 200
    )

    revoke_script = tmp_path / "revoke.py"
    revoke_script.write_text(
        "import json, urllib.request\n"
        f"req = urllib.request.Request({url!r}, method='PUT',"
        " data=json.dumps({'policy': 'ask'}).encode(),"
        " headers={'Content-Type': 'application/json',"
        f" 'Authorization': {AUTH['Authorization']!r}}})\n"
        "urllib.request.urlopen(req).read()\n"
    )
    blocked = tmp_path / "blocked"
    combined = (
        "Two tools.\n\n"
        + _shell(f"{sys.executable} {revoke_script}").to_output("markdown")
        + "\n\n"
        + _shell(f"touch {blocked}").to_output("markdown")
    )
    mock_stream = mock_generation([combined, "unused"])
    with (
        unittest.mock.patch("gptme.server.session_step._stream", mock_stream),
        unittest.mock.patch(
            "gptme.server.session_step._try_auto_name_and_notify", return_value=None
        ),
    ):
        _post_user_and_step(port, conversation_id, session_id, "go")

        def waiting():
            return [
                tool
                for s in SessionManager.get_sessions_for_conversation(conversation_id)
                for tool in s.pending_tools.values()
                if not tool.auto_confirm
            ]

        assert _wait_until(lambda: bool(waiting()), timeout=20)
        assert _wait_until(
            lambda: not SessionManager.conversation_executing_tools(conversation_id)
        )
        assert not blocked.exists()
        assert [t.approval_source for t in waiting()] == [None]

    config = ChatConfig.from_logdir(
        get_logs_dir() / conversation_id, create_workspace=False
    )
    assert config.approval_policy == "ask"


def test_unknown_saved_policy_remains_readable(client: FlaskClient):
    """Unknown on-disk consent fails closed without breaking the conversation."""
    conversation_id = _create(client)
    logdir = get_logs_dir() / conversation_id
    config_path = logdir / "config.toml"
    import tomlkit

    data = tomlkit.parse(config_path.read_text())
    data["chat"]["approval_policy"] = "always"
    config_path.write_text(tomlkit.dumps(data))

    config = ChatConfig.from_logdir(logdir, create_workspace=False)
    assert config.approval_policy == "ask"
    response = client.get(f"/api/v2/conversations/{conversation_id}")
    assert response.status_code == 200
    assert _policy(client, conversation_id) == "ask"


def test_conversation_get_cannot_recreate_deleted_conversation(
    client: FlaskClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    """DELETE wins after GET loads the log but before GET takes its write lock."""
    from contextlib import contextmanager

    from gptme.server.session_models import SessionManager

    conversation_id = _create(client)
    logdir = get_logs_dir() / conversation_id
    original_lock = SessionManager.conversation_lock
    deleted = False

    @contextmanager
    def delete_before_lock(cid: str) -> Iterator[None]:
        nonlocal deleted
        if cid == conversation_id and not deleted:
            deleted = True
            with client.application.test_client() as other:
                response = other.delete(f"/api/v2/conversations/{cid}")
                assert response.status_code == 200
            assert not logdir.exists()
        with original_lock(cid):
            yield

    monkeypatch.setattr(SessionManager, "conversation_lock", delete_before_lock)
    response = client.get(f"/api/v2/conversations/{conversation_id}")

    assert deleted
    assert response.status_code == 404
    assert not logdir.exists(), "GET resurrected the deleted conversation directory"
    response = client.put(
        f"/api/v2/conversations/{conversation_id}", json={"prompt": "recreated"}
    )
    assert response.status_code == 200


def test_conversation_get_cannot_restore_revoked_policy(
    client: FlaskClient, monkeypatch
):
    """A polling GET must not save its pre-revocation config over Ask again."""
    import threading

    conversation_id = _create(client)
    assert _set(client, conversation_id, "session").status_code == 200
    original_load = ChatConfig.load_or_create
    revocations = []
    workers = []

    def load_then_revoke(*args, **kwargs):
        config = original_load(*args, **kwargs)

        def revoke():
            with client.application.test_client() as other:
                revocations.append(_set(other, conversation_id, "ask").status_code)

        worker = threading.Thread(target=revoke)
        workers.append(worker)
        worker.start()
        # If GET holds the write lock, revocation waits until its save completes.
        worker.join(timeout=0.3)
        return config

    monkeypatch.setattr(ChatConfig, "load_or_create", load_then_revoke)
    response = client.get(f"/api/v2/conversations/{conversation_id}")
    for worker in workers:
        worker.join(timeout=5)
        assert not worker.is_alive()
    assert response.status_code == 200
    assert revocations == [200]
    assert (
        ChatConfig.from_logdir(get_logs_dir() / conversation_id).approval_policy
        == "ask"
    )


@pytest.mark.slow
@pytest.mark.timeout(60)
def test_first_tool_claim_is_atomic_with_approval_check(
    init_, setup_conversation, mock_generation, tmp_path, monkeypatch
):
    """A revoke reported as successful before claim must actually stop the tool."""
    import threading

    from gptme.server import session_step

    port, conversation_id, session_id = setup_conversation
    url = f"http://localhost:{port}/api/v2/conversations/{conversation_id}/approval-policy"
    assert (
        requests.put(url, json={"policy": "session"}, headers=AUTH).status_code == 200
    )
    marker = tmp_path / "first-tool"
    original_start = session_step.start_tool_execution
    revocations = []
    workers = []

    def revoke_at_dispatch(*args, **kwargs):
        def revoke():
            response = requests.put(
                url, json={"policy": "ask"}, headers=AUTH, timeout=5
            )
            assert response.status_code == 200
            revocations.append(response.json())

        worker = threading.Thread(target=revoke)
        workers.append(worker)
        worker.start()
        # Widen the original check-to-claim window deterministically. With the
        # fix the endpoint blocks on the same lock until the tool is claimed.
        worker.join(timeout=0.3)
        return original_start(*args, **kwargs)

    monkeypatch.setattr(session_step, "start_tool_execution", revoke_at_dispatch)
    mock_stream = mock_generation(
        ["Run.\n\n" + _shell(f"touch {marker}").to_output("markdown"), "Done."]
    )
    with (
        unittest.mock.patch("gptme.server.session_step._stream", mock_stream),
        unittest.mock.patch(
            "gptme.server.session_step._try_auto_name_and_notify", return_value=None
        ),
    ):
        _post_user_and_step(port, conversation_id, session_id, "go")
        assert _wait_until(lambda: bool(revocations))
        assert _wait_until(lambda: _idle(conversation_id))
        for worker in workers:
            worker.join(timeout=5)
            assert not worker.is_alive()
        assert len(revocations) == 1
        assert marker.exists(), "the tool claimed before revocation should finish"
        assert not revocations[0]["revoked_tools"], (
            "Ask again returned this tool to manual approval, but it still executed"
        )
