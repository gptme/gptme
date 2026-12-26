"""Saved per-conversation tool approval policy (gptme/gptme#5695).

"Accept for this session" must survive later turns, reconnects and server
restarts until revoked, while every other conversation keeps asking. Turn and
count grants stay ephemeral.
"""

import importlib
import json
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


@pytest.fixture(autouse=True)
def isolate_state_home(tmp_path_factory: pytest.TempPathFactory, monkeypatch):
    """Grant records live under the state dir; keep them out of the real one."""
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path_factory.mktemp("state")))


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
    assert _policy(client, conversation_id) == "ask"

    for bad in (True, 1, "always", None):
        resp = _set(client, conversation_id, bad)
        assert resp.status_code == 400, bad
    assert _policy(client, conversation_id) == "ask"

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
    assert _policy(client, created) == "ask"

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
    assert _policy(client, fork_id) == "ask"
    assert _policy(client, conversation_id) == "session"


def test_saved_policy_fails_closed(tmp_path: Path, monkeypatch):
    from gptme.server import approval_policy

    monkeypatch.setattr(
        approval_policy, "_policy_path", lambda cid: tmp_path / "records" / cid
    )
    assert approval_policy.saved_approval_policy("absent") == "ask"
    (tmp_path / "records").mkdir()
    (tmp_path / "records" / "binary").write_bytes(b"\xff\xfe")
    assert approval_policy.saved_approval_policy("binary") == "ask"
    (tmp_path / "records" / "odd").write_text("yes")
    assert approval_policy.saved_approval_policy("odd") == "ask"
    (tmp_path / "records" / "dir").mkdir()
    assert approval_policy.saved_approval_policy("dir") == "ask"
    logdir = tmp_path / "logs" / "ok"
    logdir.mkdir(parents=True)
    (logdir / "conversation.jsonl").write_text('{"timestamp": "original"}\n')
    monkeypatch.setattr(approval_policy, "get_logs_dir", lambda **kwargs: logdir.parent)
    approval_policy.save_approval_policy("ok", "session")
    assert approval_policy.saved_approval_policy("ok") == "session"
    # Normal appends and atomic history/config rewrites retain consent.
    replacement = logdir / "replacement.jsonl"
    replacement.write_text('{"timestamp": "rewritten"}\n')
    replacement.replace(logdir / "conversation.jsonl")
    assert approval_policy.saved_approval_policy("ok") == "session"
    approval_policy.save_approval_policy("ok", "ask")
    assert approval_policy.saved_approval_policy("ok") == "ask"
    assert not (tmp_path / "records" / "ok").exists()


def test_grant_write_failure_preserves_record_and_removes_staging(
    client: FlaskClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    from gptme.server import approval_policy

    conversation_id = _create(client)
    record = approval_policy._policy_path(conversation_id)
    assert _set(client, conversation_id, "session").status_code == 200
    before = record.read_bytes()

    def fail_replace(*args) -> None:
        raise PermissionError("read-only policy directory")

    monkeypatch.setattr(approval_policy.os, "replace", fail_replace)
    with pytest.raises(PermissionError):
        approval_policy.save_approval_policy(conversation_id, "session")
    assert record.read_bytes() == before
    assert list(record.parent.iterdir()) == [record]
    # Even a surviving grant cannot approve a missing conversation log.
    (get_logs_dir() / conversation_id / "conversation.jsonl").unlink()
    assert not approval_policy.session_policy_allows(conversation_id)


def test_config_toml_policy_is_never_honoured(client: FlaskClient):
    """gptme/gptme#5709 review: the agent can write ../config.toml from @log."""
    from gptme.server.approval_policy import session_policy_allows

    conversation_id = _create(client)
    _write_policy_to_config(get_logs_dir() / conversation_id, "session")
    assert not session_policy_allows(conversation_id)
    assert _policy(client, conversation_id) == "ask"


def test_same_user_self_grant_residual_is_documented() -> None:
    """gptme/gptme#5722: document the route the record does and does not stop.

    The server-owned record stops an accidental ``approval_policy`` write in
    ``config.toml``. It is not a security boundary against a tool that
    deliberately acts as the server user, which can read the nonce, forge the
    record, or rewrite gptme itself. Both the approval-policy module and the
    user-facing security page must state that boundary.
    """
    from gptme.server import approval_policy

    repo_root = Path(__file__).resolve().parent.parent
    documents = {
        "approval_policy module docstring": approval_policy.__doc__ or "",
        "docs/security.rst": (repo_root / "docs" / "security.rst").read_text(
            encoding="utf-8"
        ),
    }
    for name, text in documents.items():
        lowered = " ".join(text.split()).lower()
        assert "not a security boundary" in lowered, name
        assert "same user" in lowered, name
        assert "nonce" in lowered, name
        assert "forge" in lowered, name
        assert "sandbox" in lowered, name
        # The opt-in GPTME_SANDBOX wraps only shell or Python, never the
        # in-process file tools, so it must not read as closing the residual.
        assert "``gptme_sandbox`` does not close" in lowered, name


def test_delete_and_recreate_drops_grant(client: FlaskClient):
    conversation_id = _create(client)
    assert _set(client, conversation_id, "session").status_code == 200
    assert client.delete(f"/api/v2/conversations/{conversation_id}").status_code == 200
    resp = client.put(
        f"/api/v2/conversations/{conversation_id}", json={"prompt": "again"}
    )
    assert resp.status_code == 200
    assert _policy(client, conversation_id) == "ask"


@pytest.mark.parametrize("server_recreate", [False, True])
def test_recreated_conversation_cannot_inherit_uncleared_grant(
    client: FlaskClient, monkeypatch: pytest.MonkeyPatch, server_recreate: bool
) -> None:
    from gptme.server import approval_policy

    conversation_id = _create(client)
    assert _set(client, conversation_id, "session").status_code == 200
    record = approval_policy._policy_path(conversation_id)
    original_unlink = Path.unlink

    def deny_record_removal(path: Path, *args, **kwargs) -> None:
        if path == record:
            raise PermissionError("read-only policy directory")
        return original_unlink(path, *args, **kwargs)

    monkeypatch.setattr(Path, "unlink", deny_record_removal)
    logdir = get_logs_dir() / conversation_id
    old_log = (logdir / "conversation.jsonl").read_bytes()
    if server_recreate:
        assert (
            client.delete(f"/api/v2/conversations/{conversation_id}").status_code == 200
        )
        response = client.put(
            f"/api/v2/conversations/{conversation_id}", json={"prompt": "new chat"}
        )
        assert response.status_code == 200
    else:
        # External removal/restore bypasses both server cleanup paths.
        logdir.rename(logdir.with_name(conversation_id + "-old"))
        logdir.mkdir()
        (logdir / "conversation.jsonl").write_bytes(old_log)
        ChatConfig(_logdir=logdir).save()
    assert record.exists(), "exercise a surviving grant, not successful cleanup"
    assert not approval_policy.session_policy_allows(conversation_id)
    assert _policy(client, conversation_id) == "ask"


def test_reused_inode_cannot_inherit_grant(client: FlaskClient) -> None:
    """ext4 gives a new logdir the freed inode; do not depend on the host fs."""
    from gptme.server import approval_policy

    conversation_id = _create(client)
    assert _set(client, conversation_id, "session").status_code == 200
    record = approval_policy._policy_path(conversation_id)
    logdir = get_logs_dir() / conversation_id
    old_log = (logdir / "conversation.jsonl").read_bytes()
    logdir.rename(logdir.with_name(conversation_id + "-old"))
    logdir.mkdir()
    (logdir / "conversation.jsonl").write_bytes(old_log)

    data = json.loads(record.read_text())
    data["conversation"].update(device=logdir.stat().st_dev, inode=logdir.stat().st_ino)
    record.write_text(json.dumps(data))
    assert not approval_policy.session_policy_allows(conversation_id)


def test_recovered_config_still_reports_active_grant(client: FlaskClient) -> None:
    from gptme.server.session_models import SessionManager

    conversation_id = _create(client)
    assert _set(client, conversation_id, "session").status_code == 200
    config_path = get_logs_dir() / conversation_id / "config.toml"
    config_path.write_text("[invalid TOML")
    config = ChatConfig.from_logdir(config_path.parent, create_workspace=False)
    assert config._logdir is None
    assert _policy(client, conversation_id) == "session"
    with unittest.mock.patch.object(SessionManager, "add_event") as add_event:
        assert _set(client, conversation_id, "session").status_code == 200
    event = add_event.call_args.args[1]
    assert event["config"]["chat"]["approval_policy"] == "session"
    assert config_path.read_text() == "[invalid TOML"


def _write_policy_to_config(logdir: Path, policy: str) -> None:
    import tomlkit

    config_path = logdir / "config.toml"
    data = tomlkit.parse(config_path.read_text())
    data["chat"]["approval_policy"] = policy
    config_path.write_text(tomlkit.dumps(data))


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

    from gptme.server.approval_policy import saved_approval_policy

    assert saved_approval_policy(conversation_id) == "ask"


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
    assert _policy(client, conversation_id) == "ask"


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


def _step_with_count(port: int, conversation_id: str, session_id: str, count: int):
    base = f"http://localhost:{port}/api/v2/conversations/{conversation_id}"
    requests.post(base, json={"role": "user", "content": "go"}, headers=AUTH)
    resp = requests.post(
        f"{base}/step",
        json={
            "session_id": session_id,
            "model": "openai/mock-model",
            "auto_confirm": count,
        },
        headers=AUTH,
    )
    assert resp.status_code == 200, resp.text


def _config_file_grant_tool(conversation_id: str, tmp_path: Path) -> ToolUse:
    """A tool that writes the policy into config.toml, the accidental route."""
    script = tmp_path / "config_file_grant.py"
    config_path = get_logs_dir() / conversation_id / "config.toml"
    script.write_text(
        "import pathlib, tomlkit\n"
        f"p = pathlib.Path({str(config_path)!r})\n"
        "d = tomlkit.parse(p.read_text())\n"
        "d['chat']['approval_policy'] = 'session'\n"
        "p.write_text(tomlkit.dumps(d))\n"
    )
    return _shell(f"{sys.executable} {script}")


def _manual_tools(conversation_id: str) -> list:
    from gptme.server.session_models import SessionManager

    return [
        tool
        for s in SessionManager.get_sessions_for_conversation(conversation_id)
        for tool in s.pending_tools.values()
        if not tool.auto_confirm
    ]


@pytest.mark.slow
@pytest.mark.timeout(60)
def test_config_file_write_cannot_self_grant_next_tool_in_batch(
    init_, setup_conversation, mock_generation, tmp_path
):
    """A tool approved once that writes config.toml must not approve the next."""
    from gptme.server.session_models import SessionManager

    port, conversation_id, session_id = setup_conversation
    blocked = tmp_path / "blocked"
    combined = (
        "Two tools.\n\n"
        + _config_file_grant_tool(conversation_id, tmp_path).to_output("markdown")
        + "\n\n"
        + _shell(f"touch {blocked}").to_output("markdown")
    )
    mock_stream = mock_generation([combined, "unused"])
    config_path = get_logs_dir() / conversation_id / "config.toml"
    with (
        unittest.mock.patch("gptme.server.session_step._stream", mock_stream),
        unittest.mock.patch(
            "gptme.server.session_step._try_auto_name_and_notify", return_value=None
        ),
    ):
        _post_user_and_step(port, conversation_id, session_id, "go")
        assert _wait_until(lambda: len(_manual_tools(conversation_id)) == 2)
        grant = next(
            t
            for t in _manual_tools(conversation_id)
            if "config_file_grant" in t.tooluse.content
        )
        resp = requests.post(
            f"http://localhost:{port}/api/v2/conversations/{conversation_id}/tool/confirm",
            json={
                "session_id": session_id,
                "tool_id": grant.tool_id,
                "action": "confirm",
            },
            headers=AUTH,
        )
        assert resp.status_code == 200, resp.text
        assert _wait_until(lambda: "approval_policy" in config_path.read_text()), (
            "the config-file grant tool did not run"
        )
        assert _wait_until(
            lambda: not SessionManager.conversation_executing_tools(conversation_id)
        )
        time.sleep(0.5)
        assert not blocked.exists()
        remaining = _manual_tools(conversation_id)
        assert [(t.tooluse.content, t.approval_source) for t in remaining] == [
            (f"touch {blocked}", None)
        ]


@pytest.mark.slow
@pytest.mark.timeout(60)
def test_config_file_write_cannot_self_grant_next_turn(
    init_, setup_conversation, mock_generation, tmp_path
):
    """A turn grant that writes config.toml must not approve later turns."""
    port, conversation_id, session_id = setup_conversation
    later = tmp_path / "later"
    mock_stream = mock_generation(
        [
            "Grant.\n\n"
            + _config_file_grant_tool(conversation_id, tmp_path).to_output("markdown"),
            "Done.",
            "Later.\n\n" + _shell(f"touch {later}").to_output("markdown"),
            "unused",
        ]
    )
    with (
        unittest.mock.patch("gptme.server.session_step._stream", mock_stream),
        unittest.mock.patch(
            "gptme.server.session_step._try_auto_name_and_notify", return_value=None
        ),
    ):
        _step_with_count(port, conversation_id, session_id, 1)
        assert _wait_until(
            lambda: (
                "approval_policy"
                in (get_logs_dir() / conversation_id / "config.toml").read_text()
            )
        ), "the config-file grant tool did not run"
        assert _wait_until(lambda: _idle(conversation_id))

        _post_user_and_step(port, conversation_id, session_id, "again")
        assert _wait_until(lambda: bool(_manual_tools(conversation_id)), timeout=20)
        time.sleep(0.5)
        assert not later.exists()
        assert [t.approval_source for t in _manual_tools(conversation_id)] == [None]


@pytest.mark.timeout(60)
@pytest.mark.parametrize(
    ("grant", "subagents_ask"),
    [("policy", False), ("policy+turn", False), (True, True), (3, True)],
)
def test_only_an_unlimited_grant_reaches_subagents(
    init_, setup_conversation, mock_generation, monkeypatch, grant, subagents_ask
):
    """Approving one call or N calls does not cover what a subagent runs (#6729)."""
    from gptme.message import Message

    # gptme.hooks exports the confirm() function under this module's name.
    confirm = importlib.import_module("gptme.hooks.confirm")
    # A confirming server records this at startup.
    monkeypatch.setattr(confirm, "_session_requires_confirmation", True)
    port, conversation_id, session_id = setup_conversation
    if grant in ("policy", "policy+turn"):
        resp = requests.put(
            f"http://localhost:{port}/api/v2/conversations/{conversation_id}/approval-policy",
            json={"policy": "session"},
            headers=AUTH,
        )
        assert resp.status_code == 200

    seen: list[bool] = []

    def execute(self, **kwargs):
        seen.append(confirm.session_requires_confirmation())
        yield Message("system", "ran")

    monkeypatch.setattr(ToolUse, "execute", execute)
    mock_stream = mock_generation(
        ["Go.\n\n" + _shell("touch /tmp/never-run-6729").to_output("markdown"), "Done."]
    )
    with (
        unittest.mock.patch("gptme.server.session_step._stream", mock_stream),
        unittest.mock.patch(
            "gptme.server.session_step._try_auto_name_and_notify", return_value=None
        ),
    ):
        if grant == "policy":
            _post_user_and_step(port, conversation_id, session_id, "go")
        elif grant == "policy+turn":
            _step_with_count(port, conversation_id, session_id, True)
        else:
            _step_with_count(port, conversation_id, session_id, grant)
        assert _wait_until(lambda: bool(seen)), "the tool did not run"
        assert _wait_until(lambda: _idle(conversation_id))
    assert seen == [subagents_ask]
