"""DELETE must remove a conversation's sessions while it holds the conversation lock.

Regression for gptme/gptme#5913: the removal ran after the lock was released, so
a PUT recreating the same id in that gap got a session that the DELETE then
removed (``/step`` with it returned 404).
"""

import random
import threading
import unittest.mock

import pytest

pytest.importorskip("flask", reason="flask not installed; install -E server")

from flask.testing import FlaskClient

from gptme.server.api_v2_sessions import SessionManager


def _create(client: FlaskClient) -> tuple[str, str]:
    conversation_id = f"test-delete-lock-{random.randint(0, 10**9)}"
    resp = client.put(
        f"/api/v2/conversations/{conversation_id}",
        json={"prompt": "You are an AI assistant for testing."},
    )
    assert resp.status_code == 200, resp.get_json()
    return conversation_id, resp.get_json()["session_id"]


def test_delete_removes_sessions_under_conversation_lock(client: FlaskClient):
    conversation_id, session_id = _create(client)
    lock = SessionManager.conversation_lock(conversation_id)
    original = SessionManager.remove_all_sessions_for_conversation
    held: list[bool] = []

    def probe_lock(conv_id: str) -> None:
        # A recreating PUT runs on another thread; it must not get the lock here.
        got: list[bool] = []
        other = threading.Thread(target=lambda: got.append(lock.acquire(False)))
        other.start()
        other.join()
        if got[0]:
            lock.release()
        held.append(not got[0])
        original(conv_id)

    with unittest.mock.patch.object(
        SessionManager, "remove_all_sessions_for_conversation", probe_lock
    ):
        resp = client.delete(f"/api/v2/conversations/{conversation_id}")

    assert resp.status_code == 200, resp.get_json()
    assert held == [True]
    assert SessionManager.get_session(session_id) is None
