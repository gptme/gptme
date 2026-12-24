"""GET /api/v2/sessions reports what LogManager and ChatConfig would."""

from __future__ import annotations

from collections import defaultdict

import pytest

pytest.importorskip(
    "flask", reason="flask not installed, install server extras (-E server)"
)

from gptme.config import ChatConfig
from gptme.dirs import get_logs_dir
from gptme.logmanager import LogManager
from gptme.message import Message
from gptme.server.session_models import SessionManager


@pytest.fixture(autouse=True)
def fresh_sessions(monkeypatch):
    monkeypatch.setattr(SessionManager, "_sessions", {})
    monkeypatch.setattr(SessionManager, "_conversation_sessions", defaultdict(set))


def _conversation(name: str, model: str | None = "openai/gpt-4o") -> LogManager:
    logdir = get_logs_dir() / name
    manager = LogManager.load(
        logdir,
        initial_msgs=[Message("user", f"line one\nline two {i}") for i in range(5)],
        create=True,
        lock=False,
    )
    manager.write()
    if model:
        ChatConfig(_logdir=logdir, model=model, workspace=logdir).save()
    SessionManager.create_session(name)
    return manager


def _rows(client) -> dict[str, tuple[int, str | None]]:
    response = client.get("/api/v2/sessions")
    assert response.status_code == 200
    return {
        row["conversation_id"]: (row["message_count"], row["model"])
        for row in response.get_json()
    }


def _loaded(name: str) -> tuple[int, str | None]:
    log = LogManager.load(name, lock=False).log
    config = ChatConfig.load_or_create(get_logs_dir() / name)
    return len(log.messages), config.model


def test_matches_a_full_load(client):
    _conversation("plain")
    branched = _conversation("branched", model="anthropic/claude-sonnet-4-5")
    branched.branch("alt")
    branched.append(Message("user", "only on alt"))

    rows = _rows(client)

    assert rows == {name: _loaded(name) for name in ("plain", "branched")}
    assert rows["plain"] == (5, "openai/gpt-4o")


def test_active_compacted_view_is_counted_instead_of_the_transcript(client):
    manager = _conversation("compacted")
    manager.create_view("compacted-001", [Message("system", "summary")])
    manager.switch_view("compacted-001")

    assert _rows(client)["compacted"] == _loaded("compacted")
    assert _rows(client)["compacted"][0] == 1


def test_count_follows_appends_and_rewrites(client):
    manager = _conversation("growing")
    assert _rows(client)["growing"][0] == 5
    manager.append(Message("assistant", "reply"))
    assert _rows(client)["growing"][0] == 6
    manager.undo(2, quiet=True)
    assert _rows(client)["growing"] == _loaded("growing")
    assert _rows(client)["growing"][0] == 4


def test_missing_transcript_and_missing_config(client):
    _conversation("no-config", model=None)
    SessionManager.create_session("no-transcript")

    assert _rows(client) == {"no-config": (5, None), "no-transcript": (0, None)}
    # Listing sessions is a read: it must not create a workspace.
    assert not (get_logs_dir() / "no-config" / "workspace").exists()


def test_does_not_parse_the_transcript(client, monkeypatch):
    _conversation("plain")

    def fail(*args, **kwargs):
        raise AssertionError("transcript was parsed")

    monkeypatch.setattr(LogManager, "load", fail)
    assert _rows(client)["plain"] == (5, "openai/gpt-4o")
