"""Tests for the Server-Sent Events (SSE) stream functionality in the V2 API."""

from __future__ import annotations

import json
import threading
import unittest.mock
import uuid
from typing import TYPE_CHECKING

import pytest
import requests

# Skip if flask not installed
pytest.importorskip(
    "flask", reason="flask not installed, install server extras (-E server)"
)


if TYPE_CHECKING:
    from collections.abc import Iterator

    from flask.testing import FlaskClient


@pytest.mark.timeout(20)
def test_event_stream(event_listener, wait_for_event, auth_headers):
    """Test the event stream endpoint."""
    port = event_listener["port"]
    conversation_id = event_listener["conversation_id"]

    # Subscribe before publishing: the stream starts after its connected snapshot,
    # so messages posted before that handshake need not be replayed as events.
    assert wait_for_event(event_listener, "connected")

    # Send a message to trigger an event
    resp = requests.post(
        f"http://localhost:{port}/api/v2/conversations/{conversation_id}",
        json={"role": "user", "content": "Test message"},
        headers=auth_headers,
    )

    assert resp.status_code == 200

    # Wait for the event published after the subscription was established.
    assert wait_for_event(event_listener, "message_added")

    # Verify message content
    resp = requests.get(
        f"http://localhost:{port}/api/v2/conversations/{conversation_id}",
        headers=auth_headers,
    )
    assert resp.status_code == 200
    messages = resp.json()["log"]

    # Find the user message
    user_messages = [m for m in messages if m["role"] == "user"]
    assert len(user_messages) == 1
    assert user_messages[0]["content"] == "Test message"


def _sse_frames(lines: Iterator[bytes]) -> Iterator[dict]:
    for line in lines:
        if line.startswith(b"data: "):
            yield json.loads(line[6:])


@pytest.mark.parametrize("missed", ["tokens", "old_edit"])
def test_event_stream_resumes(
    server_thread: int,
    auth_headers: dict[str, str],
    monkeypatch: pytest.MonkeyPatch,
    missed: str,
) -> None:
    from gptme.server.session_models import SessionManager

    conversation_id = f"test-sse-resume-{uuid.uuid4().hex}"
    url = f"http://localhost:{server_thread}/api/v2/conversations/{conversation_id}"
    created = requests.put(
        url,
        headers=auth_headers,
        json={
            "prompt": "none",
            "messages": [
                {"role": "user", "content": f"message {i}"} for i in range(55)
            ],
        },
        timeout=5,
    )
    assert created.status_code == 200, created.text
    session_id = created.json()["session_id"]
    session = SessionManager.get_session(session_id)
    assert session is not None
    params = {"session_id": session_id}

    with requests.get(
        f"{url}/events", params=params, headers=auth_headers, stream=True, timeout=5
    ) as response:
        frames = _sse_frames(response.iter_lines())
        connected = next(frames)
        assert connected["type"] == "connected"
        # The initial event index can also be inferred on older servers.
        cursor = connected.get("event_cursor", f"{session_id}:{session.events_count}")
        if missed == "tokens":
            monkeypatch.setattr(session, "generating", True)
            SessionManager.add_event(
                conversation_id, {"type": "generation_progress", "token": "Hel"}
            )
            first = next(frame for frame in frames if frame["type"] != "ping")
            assert first["token"] == "Hel"
            cursor = first.get("event_cursor", f"{session_id}:{session.events_count}")

    if missed == "tokens":
        for token in ("lo", " world"):
            SessionManager.add_event(
                conversation_id, {"type": "generation_progress", "token": token}
            )
    else:
        history = requests.get(url, headers=auth_headers, timeout=5).json()["log"]
        index = next(
            i for i, msg in enumerate(history) if msg["content"] == "message 0"
        )
        edited = requests.patch(
            f"{url}/messages/{index}",
            json={"content": "edited during outage"},
            headers=auth_headers,
            timeout=5,
        )
        assert edited.status_code == 200, edited.text
        window = requests.get(
            url, params={"limit": 50}, headers=auth_headers, timeout=5
        ).json()
        assert all(msg["content"] != "edited during outage" for msg in window["log"])

    with requests.get(
        f"{url}/events",
        params={**params, "cursor": cursor},
        headers=auth_headers,
        stream=True,
        timeout=5,
    ) as response:
        frames = _sse_frames(response.iter_lines())
        first = next(frames)
        if missed == "tokens":
            assert first.get("token") == "lo", "first missed token was not replayed"
            assert next(frames)["token"] == " world"
        else:
            assert first["type"] == "conversation_edited", "old edit was not replayed"
            assert first["branches"]["main"][index]["content"] == "edited during outage"
        connected = next(frames)
        assert connected["type"] == "connected"
        assert connected["resumed"] is True
        assert connected["generating"] == (missed == "tokens")
        assert next(frames)["type"] == "ping"
        SessionManager.add_event(
            conversation_id, {"type": "generation_progress", "token": "!"}
        )
        live = next(frame for frame in frames if frame["type"] != "ping")
        assert live["token"] == "!"
        assert live["event_cursor"] != connected["event_cursor"]


@pytest.mark.parametrize(
    "invalid", ["trimmed", "future", "foreign", "expired", "malformed"]
)
def test_event_stream_rejects_stale_cursor(
    client: FlaskClient, monkeypatch: pytest.MonkeyPatch, invalid: str
) -> None:
    from gptme.server.session_models import SessionManager

    conversation_id = f"test-sse-stale-{uuid.uuid4().hex}"
    url = f"/api/v2/conversations/{conversation_id}"
    created = client.put(url, json={})
    assert created.status_code == 200
    session_id = created.get_json()["session_id"]
    session = SessionManager.get_session(session_id)
    assert session is not None
    monkeypatch.setattr(session, "_MAX_EVENTS", 2)
    monkeypatch.setattr(session, "_KEEP_EVENTS", 1)
    for token in ("one", "two", "three"):
        SessionManager.add_event(
            conversation_id, {"type": "generation_progress", "token": token}
        )
    cursor = {
        "trimmed": f"{session_id}:0",
        "future": f"{session_id}:{session.events_count + 1}",
        "foreign": "different-session:0",
        "expired": f"{session_id}:0",
        "malformed": f"{session_id}:xyz",
    }[invalid]
    requested_session = "expired-session" if invalid == "expired" else session_id
    response = client.get(
        f"{url}/events",
        query_string={"session_id": requested_session, "cursor": cursor},
        buffered=False,
    )
    try:
        frames = _sse_frames(response.iter_encoded())
        connected = next(frames)
        assert connected["type"] == "connected"
        assert connected["resumed"] is False
        assert next(frames)["type"] == "ping"
        current_session = SessionManager.get_session(connected["session_id"])
        assert current_session is not None
        assert (current_session is session) == (invalid != "expired")
        assert (
            connected["event_cursor"]
            == f"{current_session.id}:{current_session.events_count}"
        )
    finally:
        response.close()


@pytest.mark.parametrize("cursor_aware", [True, False])
def test_event_stream_trim_while_connected(
    client: FlaskClient, monkeypatch: pytest.MonkeyPatch, cursor_aware: bool
) -> None:
    from gptme.server.session_models import SessionManager

    conversation_id = f"test-sse-trim-{uuid.uuid4().hex}"
    url = f"/api/v2/conversations/{conversation_id}"
    created = client.put(url, json={})
    assert created.status_code == 200
    session_id = created.get_json()["session_id"]
    session = SessionManager.get_session(session_id)
    assert session is not None
    monkeypatch.setattr(session, "_MAX_EVENTS", 2)
    monkeypatch.setattr(session, "_KEEP_EVENTS", 1)
    params = {"session_id": session_id}
    if cursor_aware:
        params["cursor"] = ""
    response = client.get(f"{url}/events", query_string=params, buffered=False)
    try:
        frames = _sse_frames(response.iter_encoded())
        connected = next(frames)
        next(frames)  # Initial ping.
        for token in ("one", "two", "three"):
            SessionManager.add_event(
                conversation_id, {"type": "generation_progress", "token": token}
            )
        if cursor_aware:
            assert next(frames, None) is None
        else:
            last = next(frames)
            assert last["token"] == "three"
            assert last["event_cursor"] == f"{session_id}:{session.events_count}"
    finally:
        response.close()

    if cursor_aware:
        # At the exact boundary the remaining event can be replayed.
        _, previous_index = connected["event_cursor"].split(":")
        params["cursor"] = f"{session_id}:{int(previous_index) + 2}"
        response = client.get(f"{url}/events", query_string=params, buffered=False)
        try:
            frames = _sse_frames(response.iter_encoded())
            last = next(frames)
            assert last["token"] == "three"
            connected = next(frames)
            assert connected["resumed"] is True
        finally:
            response.close()


@pytest.mark.xfail(reason="Flaky test")
@pytest.mark.timeout(20)
@pytest.mark.slow
@pytest.mark.requires_api
def test_event_stream_with_generation(event_listener, wait_for_event, auth_headers):
    """Test that the event stream receives generation events."""
    port = event_listener["port"]
    conversation_id = event_listener["conversation_id"]
    session_id = event_listener["session_id"]

    # Add a user message
    requests.post(
        f"http://localhost:{port}/api/v2/conversations/{conversation_id}",
        json={"role": "user", "content": "Say hello"},
        headers=auth_headers,
    )

    # Use a real model
    requests.post(
        f"http://localhost:{port}/api/v2/conversations/{conversation_id}/step",
        json={"session_id": session_id},
        headers=auth_headers,
    )

    # Wait for events
    assert wait_for_event(event_listener, "generation_started")
    assert wait_for_event(event_listener, "generation_progress")
    assert wait_for_event(event_listener, "generation_complete")

    # Verify the response
    resp = requests.get(
        f"http://localhost:{port}/api/v2/conversations/{conversation_id}",
        headers=auth_headers,
    )
    assert resp.status_code == 200
    messages = resp.json()["log"]

    # Find the assistant's response
    assistant_messages = [m for m in messages if m["role"] == "assistant"]
    assert len(assistant_messages) == 1
    assert len(assistant_messages[0]["content"]) > 0


@pytest.mark.timeout(10)
def test_generation_complete_before_auto_naming(
    setup_conversation, event_listener, mock_generation, wait_for_event, auth_headers
):
    """generation_complete must be emitted before _try_auto_name_and_notify runs.

    Regression test for #2081: auto-naming was called synchronously BEFORE
    generation_complete, blocking SSE delivery for 4+ seconds (LLM naming call).

    This test uses a deadlock to detect the regression:
    - The auto-naming mock blocks until generation_complete is received by the SSE client.
    - If auto-naming runs BEFORE generation_complete (the regression): deadlock → timeout → FAIL.
    - If auto-naming runs AFTER generation_complete (correct order): gate opens → PASS.
    """
    port, conversation_id, session_id = setup_conversation

    requests.post(
        f"http://localhost:{port}/api/v2/conversations/{conversation_id}",
        json={"role": "user", "content": "Hello"},
        headers=auth_headers,
    )

    mock_stream = mock_generation(["Hello!"])
    generation_complete_gate = threading.Event()
    auto_name_finished = threading.Event()

    def gated_auto_name(*args, **kwargs):
        # If called BEFORE generation_complete: blocks here until gate opens,
        # preventing generation_complete from being emitted → wait_for_event
        # times out → assertion fails.
        # If called AFTER generation_complete (correct): gate already open → immediate return.
        try:
            generation_complete_gate.wait(timeout=6)
        finally:
            auto_name_finished.set()

    with (
        unittest.mock.patch("gptme.server.session_step._stream", mock_stream),
        unittest.mock.patch(
            "gptme.server.session_step._try_auto_name_and_notify",
            side_effect=gated_auto_name,
        ) as auto_name_mock,
    ):
        requests.post(
            f"http://localhost:{port}/api/v2/conversations/{conversation_id}/step",
            json={"session_id": session_id, "model": "openai/mock-model"},
            headers=auth_headers,
        )

        assert wait_for_event(event_listener, "generation_complete", timeout=5), (
            "generation_complete not received within 5s — "
            "_try_auto_name_and_notify may be blocking it (regression of #2081)"
        )
        generation_complete_gate.set()

        # Keep the patch installed until the background step reaches and exits
        # auto-naming. This avoids racing patch teardown against a slow worker.
        assert auto_name_finished.wait(timeout=2), "auto-naming did not finish"
        auto_name_mock.assert_called_once()


@pytest.mark.timeout(20)
def test_tool_asks_for_approval_while_the_title_is_generated(
    setup_conversation, event_listener, mock_generation, wait_for_event, auth_headers
):
    """The approval must not wait for the title, which takes an LLM call."""
    port, conversation_id, session_id = setup_conversation
    url = f"http://localhost:{port}/api/v2/conversations/{conversation_id}"
    requests.post(
        url, json={"role": "user", "content": "Create a file"}, headers=auth_headers
    )
    naming, title_ready = threading.Event(), threading.Event()

    def slow_title(*args, **kwargs):
        naming.set()
        title_ready.wait(timeout=15)

    with (
        unittest.mock.patch(
            "gptme.server.session_step._stream",
            # Not a read-only command: those run without asking, and the step
            # after them could outlive the patches.
            mock_generation(["```shell\ntouch new-file\n```"]),
        ),
        unittest.mock.patch(
            "gptme.util.auto_naming.try_auto_name", side_effect=slow_title
        ),
    ):
        requests.post(
            f"{url}/step",
            json={"session_id": session_id, "model": "openai/mock-model"},
            headers=auth_headers,
        )
        try:
            assert naming.wait(timeout=8), "auto-naming did not start"
            assert wait_for_event(event_listener, "tool_pending", timeout=5), (
                "the tool waits for the title"
            )
            pending = next(
                e
                for e in list(event_listener["events"].queue)
                if e["type"] == "tool_pending"
            )
            assert not pending["auto_confirm"]
        finally:
            title_ready.set()
