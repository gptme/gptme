"""Times of messages carry a UTC offset when they leave the server.

``Message`` stamps naive local time. A browser reads a time without an offset as
its own local time, so on a server in UTC a new message was "1h ago" in Stockholm.
"""

import json
import time
from datetime import datetime

import pytest

pytest.importorskip("flask")

from gptme.logmanager import LogManager
from gptme.message import Message
from gptme.server.api_v2_common import msg2dict
from gptme.server.artifacts_api import derive_artifacts
from gptme.server.file_history_api import _turns

# Naive, as datetime.now() is.
WRITTEN = datetime.fromisoformat("2026-07-01T12:00:00.123456")
SENT = "2026-07-01T12:00:00.123456+05:30"


@pytest.fixture
def conversation(tmp_path, monkeypatch):
    """One turn, written by a server that runs in India."""
    if not hasattr(time, "tzset"):
        pytest.skip("time.tzset() not available on this platform")
    monkeypatch.setenv("GPTME_LOGS_HOME", str(tmp_path / "logs"))
    monkeypatch.setenv("TZ", "Asia/Kolkata")
    time.tzset()
    manager = LogManager([], logdir=tmp_path / "logs" / "conv")
    manager.append(Message("user", "write it", timestamp=WRITTEN))
    manager.append(
        Message(
            "assistant",
            "```save a.txt\nhi\n```",
            timestamp=WRITTEN,
            metadata={"artifacts": [{"source_type": "inline", "title": "t"}]},
        )
    )
    yield manager
    monkeypatch.undo()
    time.tzset()


def test_loaded_conversation(client, conversation):
    data = client.get("/api/v2/conversations/conv").get_json()
    assert {m["timestamp"] for m in data["log"]} == {SENT}
    assert {m["timestamp"] for m in data["branches"]["main"]} == {SENT}


def test_live_message_equals_the_loaded_one(client, conversation, tmp_path):
    """The web UI matches messages of the event stream and of the log by time."""
    loaded = client.get("/api/v2/conversations/conv").get_json()["log"][0]
    live = msg2dict(conversation.log[0], tmp_path)
    assert live["timestamp"] == loaded["timestamp"] == SENT


def test_reconnect_names_the_same_prompt(client, conversation):
    response = client.get("/api/v2/conversations/conv/events", buffered=False)
    try:
        event = json.loads(
            next(response.iter_encoded()).decode().removeprefix("data: ")
        )
    finally:
        response.close()
    assert event["latest_user_timestamp"] == SENT


def test_artifacts(conversation):
    artifacts = derive_artifacts(conversation)
    assert {a.source.type for a in artifacts} == {"inline", "workspace"}
    assert {a.created_at for a in artifacts} == {SENT}


def test_file_changes(conversation):
    assert [sent for _, sent in _turns(conversation)] == [SENT]


def test_the_file_keeps_what_it_had(conversation):
    rows = conversation.logfile.read_text().splitlines()
    assert json.loads(rows[0])["timestamp"] == WRITTEN.isoformat()


def test_repeated_hour_is_the_same_live_and_loaded(conversation, monkeypatch, tmp_path):
    """``datetime.now()`` marks the second pass with ``fold``; the file loses it."""
    monkeypatch.setenv("TZ", "Europe/Stockholm")
    time.tzset()
    second_pass = datetime.fromisoformat("2026-10-25T02:30:00").replace(fold=1)
    live = Message("user", "hi", timestamp=second_pass)
    conversation.append(live)
    loaded = LogManager.load("conv", lock=False).log[-1]
    assert loaded.content == "hi"
    assert (
        msg2dict(live, tmp_path)["timestamp"] == msg2dict(loaded, tmp_path)["timestamp"]
    )


def test_an_offset_that_is_there_stays(tmp_path):
    aware = datetime.fromisoformat("2026-07-01T12:00:00+00:00")
    sent = msg2dict(Message("user", "hi", timestamp=aware), tmp_path)
    assert sent["timestamp"] == "2026-07-01T12:00:00+00:00"
