"""Slash commands in the web chat act on the conversation, not on the server."""

import os
import time
import uuid
from pathlib import Path

import pytest

pytest.importorskip("flask", reason="flask not installed, install server extras")

from gptme.server.session_models import SessionManager

LIST = "/api/v2/conversations?limit=50&paginated=1&detail=false"


@pytest.fixture
def dirs(tmp_path, monkeypatch):
    server, project = tmp_path / "server", tmp_path / "project"
    for d in (server, project):
        (d / "sub").mkdir(parents=True)
        (d / "marker").write_text(d.name)
        (d / "sub" / "marker").write_text(f"{d.name}-sub")
    monkeypatch.chdir(server)  # where `gptme-server` was started
    monkeypatch.setenv("GPTME_SHELL_MEMORY_GUARD", "0")
    return server, project


@pytest.fixture
def chat(client, dirs):
    """Create a conversation in the project folder and return its URL and session."""

    def create(workspace: Path = dirs[1]) -> tuple[str, str]:
        url = f"/api/v2/conversations/cmd-{uuid.uuid4().hex[:8]}"
        response = client.put(
            url,
            json={
                "messages": [{"role": "user", "content": "hello"}],
                "config": {"chat": {"name": "Old", "workspace": str(workspace)}},
            },
        )
        assert response.status_code == 200, response.get_json()
        return url, response.get_json()["session_id"]

    return create


def _send(client, url: str, text: str, **extra) -> str:
    response = client.post(url, json={"role": "user", "content": text, **extra})
    assert response.status_code == 200, response.get_json()
    return client.get(url).get_json()["log"][-1]["content"]


def _rows(client) -> dict[str, dict]:
    return {c["id"]: c for c in client.get(LIST).get_json()["conversations"]}


@pytest.mark.parametrize("extra", [{}, {"tools": ["shell"]}])
def test_shell_command_runs_in_the_workspace(client, chat, dirs, extra):
    url, _ = chat()
    server, project = dirs
    assert "project" in _send(client, url, "/shell cat marker", **extra)
    _send(client, url, "/shell echo x > made.txt", **extra)
    assert (project / "made.txt").exists()
    assert not (server / "made.txt").exists()


def test_cd_holds_for_the_next_command_and_the_model(client, chat, dirs, monkeypatch):
    url, session_id = chat()
    _send(client, url, "/shell cd sub")
    assert Path.cwd() == dirs[0], "the server itself moved"
    assert "project-sub" in _send(client, url, "/shell cat marker")

    replies = iter(["```shell\ncat marker\n```"])

    def stream(messages, model, tools=None, **kwargs):
        yield from next(replies, "done")

    monkeypatch.setattr("gptme.server.session_step._stream", stream)
    _send(client, url, "go")
    before = len(client.get(url).get_json()["log"])
    response = client.post(
        f"{url}/step",
        json={"session_id": session_id, "model": "openai/gpt-4o", "auto_confirm": True},
    )
    assert response.status_code == 200, response.get_json()
    end = time.time() + 20
    while time.time() < end:
        new = client.get(url).get_json()["log"][before:]
        if any(m["role"] == "system" and "project-sub" in m["content"] for m in new):
            break
        time.sleep(0.1)
    else:
        pytest.fail(f"the model's call did not start in sub: {new}")


def test_one_conversations_directory_does_not_reach_another(client, chat, dirs):
    first, _ = chat()
    second, _ = chat(dirs[1] / "sub")
    _send(client, first, "/shell cat marker")
    assert "project-sub" in _send(client, second, "/shell cat marker")
    out = _send(client, first, "/shell cat marker")
    assert "project" in out
    assert "project-sub" not in out


def test_rename_and_fork_show_in_the_list_at_once(client, chat, monkeypatch):
    url, _ = chat()
    conversation_id = os.path.basename(url)
    assert _rows(client)[conversation_id]["name"] == "Old"
    events: list[dict] = []
    monkeypatch.setattr(
        SessionManager, "add_event", lambda _id, event, *a, **k: events.append(event)
    )

    _send(client, url, "/rename New name")
    assert _rows(client)[conversation_id]["name"] == "New name"
    (changed,) = [e for e in events if e["type"] == "config_changed"]
    assert changed["changed_fields"] == ["name"]
    assert changed["config"]["chat"]["name"] == "New name"

    events.clear()
    fork = f"fork-{uuid.uuid4().hex[:8]}"
    _send(client, url, f"/fork {fork}")
    assert fork in _rows(client)
    assert not [e for e in events if e["type"] == "config_changed"]
