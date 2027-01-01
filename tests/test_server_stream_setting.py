"""A conversation with streaming off keeps it off after a tool."""

import json
import time
import uuid
from unittest.mock import patch

import pytest

pytest.importorskip("flask", reason="flask not installed; install -E server")

from gptme.message import Message
from gptme.server import pending_approvals
from gptme.server.session_models import SessionManager


def _wait(condition, timeout=15.0) -> bool:
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if condition():
            return True
        time.sleep(0.02)
    return False


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("action", ["confirm", "skip", "auto", "rerun"])
def test_continuation_keeps_the_stream_setting(client, tmp_path, action, stream):
    cid = f"stream-{uuid.uuid4().hex[:8]}"
    url = f"/api/v2/conversations/{cid}"
    call = f"Run:\n\n```shell\ntouch {tmp_path / 'm'}\n```\n"
    messages = [{"role": "user", "content": "go"}]
    if action == "rerun":
        messages.append({"role": "assistant", "content": call})
    r = client.put(
        url,
        json={
            "prompt": "Test",
            "messages": messages,
            "config": {
                "chat": {
                    "model": "local/test",
                    "tool_format": "markdown",
                    "tools": ["shell"],
                    "stream": stream,
                }
            },
        },
    )
    assert r.status_code == 200, r.json
    session_id = r.json["session_id"]
    session = SessionManager.get_session(session_id)
    assert session
    used = []

    def reply(kind: str) -> str:
        used.append(kind)
        return call if len(used) == 1 and action != "rerun" else "All done."

    def post(path: str, **body):
        r = client.post(f"{url}/{path}", json={"session_id": session_id, **body})
        assert r.status_code == 200, r.json

    replies = 1 if action == "rerun" else 2
    with (
        patch(
            "gptme.server.session_step._chat_complete",
            side_effect=lambda *a, **k: (reply("complete"), None),
        ),
        patch(
            "gptme.server.session_step._stream",
            side_effect=lambda *a, **k: iter([reply("stream")]),
        ),
        patch("gptme.server.session_step._try_auto_name_and_notify"),
    ):
        # Like the web UI: no "stream" in the request, so the saved setting counts
        if action == "auto":
            post("step", auto_confirm=True)
        else:
            post("rerun" if action == "rerun" else "step")
            assert _wait(lambda: not session.generating)
            (tool_id,) = session.pending_tools
            decision = "skip" if action == "skip" else "confirm"
            post("tool/confirm", tool_id=tool_id, action=decision)
        assert _wait(lambda: len(used) == replies and not session.generating), used

    assert set(used) == {"stream" if stream else "complete"}


@pytest.mark.parametrize(
    ("change", "expected"),
    [
        ("setting", ["stream", "complete"]),
        ("setting after a wake", ["stream", "complete"]),
        ("old record", ["complete", "complete"]),
        ("request", ["stream", "stream"]),
    ],
)
def test_waiting_call_follows_the_current_setting(client, tmp_path, change, expected):
    """The saved setting counts when the call is approved, unless the step chose."""
    cid = f"stream-{uuid.uuid4().hex[:8]}"
    url = f"/api/v2/conversations/{cid}"
    call = f"Run:\n\n```shell\ntouch {tmp_path / 'm'}\n```\n"
    chat = {
        "model": "local/test",
        "tool_format": "markdown",
        "tools": ["shell"],
        "stream": change.startswith("setting"),
        "watch_autowake": True,
    }
    r = client.put(
        url,
        json={
            "prompt": "Test",
            "messages": [{"role": "user", "content": "go"}],
            "config": {"chat": chat},
        },
    )
    session_id = r.json["session_id"]
    session = SessionManager.get_session(session_id)
    assert session
    used = []

    def reply(kind: str) -> str:
        used.append(kind)
        return call if len(used) == 1 else "All done."

    with (
        patch(
            "gptme.server.session_step._chat_complete",
            side_effect=lambda *a, **k: (reply("complete"), None),
        ),
        patch(
            "gptme.server.session_step._stream",
            side_effect=lambda *a, **k: iter([reply("stream")]),
        ),
        patch("gptme.server.session_step._try_auto_name_and_notify"),
    ):
        if change == "setting after a wake":
            wake = Message("user", "A watched file changed")
            assert SessionManager.request_watch_wake(cid, wake)
        else:
            body = {"stream": True} if change == "request" else {}
            r = client.post(f"{url}/step", json={"session_id": session_id, **body})
            assert r.status_code == 200, r.json
        assert _wait(lambda: not session.generating)
        if change.startswith("setting"):
            r = client.patch(f"{url}/config", json={"chat": {**chat, "stream": False}})
            assert r.status_code == 200, r.json
        elif change == "old record":
            # Written by a server from before the record had "stream"
            path = pending_approvals._record_path(cid)
            record = json.loads(path.read_text())
            for waiting in record["calls"]:
                del waiting["stream"]
            session.pending_tools.clear()
            path.write_text(json.dumps(record))
            pending_approvals.restore_pending_approvals(cid, session)
        (tool_id,) = session.pending_tools
        r = client.post(
            f"{url}/tool/confirm",
            json={"session_id": session_id, "tool_id": tool_id, "action": "confirm"},
        )
        assert r.status_code == 200, r.json
        assert _wait(lambda: len(used) == 2 and not session.generating), used

    assert used == expected
