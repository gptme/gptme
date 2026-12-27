"""What one tab or device changes must reach the others that show the conversation."""

import json
import random
import threading
import time

import pytest

pytest.importorskip(
    "flask", reason="flask not installed, install server extras (-E server)"
)

from flask.testing import FlaskClient

from gptme.server.session_models import SessionManager


def _create(client: FlaskClient) -> tuple[str, str]:
    conversation_id = f"test-other-device-{random.randint(0, 10**9)}"
    resp = client.put(
        f"/api/v2/conversations/{conversation_id}",
        json={"prompt": "You are an AI assistant for testing."},
    )
    assert resp.status_code == 200, resp.get_json()
    return conversation_id, resp.get_json()["session_id"]


def _watch(client: FlaskClient, conversation_id: str):
    """Open the event stream as a second device and return its event iterator."""
    resp = client.get(f"/api/v2/conversations/{conversation_id}/events")
    assert resp.status_code == 200

    def events():
        for chunk in resp.response:
            text = chunk.decode() if isinstance(chunk, bytes) else chunk
            yield json.loads(text.removeprefix("data: "))

    stream = events()
    assert next(stream)["type"] == "connected"
    return stream


class _Reader:
    """Wait on the stream like an open page: the change comes while it waits."""

    def __init__(self, stream):
        self._found: dict | None = None

        def read() -> None:
            self._found = next((e for e in stream if e["type"] != "ping"), None)

        self._thread = threading.Thread(target=read, daemon=True)
        self._thread.start()
        time.sleep(0.5)

    def next_real(self) -> dict | None:
        """The next event that is no ping; None when the stream just ended."""
        # An idle stream looks up by itself every 15 s; that is too late.
        self._thread.join(timeout=5)
        assert not self._thread.is_alive(), "nothing reached the other device in 5 s"
        return self._found


def test_rename_reaches_the_other_device(client: FlaskClient):
    conversation_id, _ = _create(client)
    other = _Reader(_watch(client, conversation_id))
    resp = client.patch(
        f"/api/v2/conversations/{conversation_id}/config",
        json={"chat": {"name": "Holiday plans"}},
    )
    assert resp.status_code == 200, resp.get_json()
    event = other.next_real()
    assert event is not None
    assert event["type"] == "config_changed"
    assert event["config"]["chat"]["name"] == "Holiday plans"
    assert event["changed_fields"] == ["name"]  # not an inferred workspace


def test_refused_change_is_not_announced(client: FlaskClient):
    conversation_id, session_id = _create(client)
    session = SessionManager.get_session(session_id)
    assert session is not None
    before = session.events_count
    resp = client.patch(
        f"/api/v2/conversations/{conversation_id}/config",
        json={"chat": {"name": "x", "model": 5}},
    )
    assert resp.status_code == 400
    assert session.events_count == before


def test_delete_reaches_the_other_device(client: FlaskClient):
    conversation_id, _ = _create(client)
    other = _Reader(_watch(client, conversation_id))
    resp = client.delete(f"/api/v2/conversations/{conversation_id}")
    assert resp.status_code == 200, resp.get_json()
    assert other.next_real() == {"type": "conversation_deleted"}


def test_evicted_session_is_not_called_deleted(client: FlaskClient):
    conversation_id, session_id = _create(client)
    other = _Reader(_watch(client, conversation_id))
    SessionManager.remove_all_sessions_for_conversation(conversation_id)
    assert other.next_real() is None
