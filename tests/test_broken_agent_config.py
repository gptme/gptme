"""A typo in one agent's or project's gptme.toml stays that agent's problem."""

import json

import pytest

from gptme.config import ChatConfig, get_project_config
from gptme.config.project import _warn_unreadable_agent, get_agent_config

BROKEN = '[agent]\nname = "Bob\n'  # no closing quote


@pytest.fixture(autouse=True)
def _reset_warnings():
    _warn_unreadable_agent.cache_clear()


@pytest.fixture
def logs(tmp_path, monkeypatch):
    """Two saved conversations; the agent of the second has a broken config."""
    monkeypatch.setenv("GPTME_LOGS_HOME", str(tmp_path / "logs"))
    agent = tmp_path / "agent"
    agent.mkdir()
    (agent / "gptme.toml").write_text(BROKEN)
    msg = {"role": "user", "content": "hi", "timestamp": "2026-12-31T00:00:00+00:00"}
    for name in ("plain", "with-agent"):
        logdir = tmp_path / "logs" / name
        logdir.mkdir(parents=True)
        (logdir / "conversation.jsonl").write_text(json.dumps(msg) + "\n")
    config = f"[chat]\nagent = {json.dumps(str(agent))}\n"
    (tmp_path / "logs" / "with-agent" / "config.toml").write_text(config)
    return tmp_path / "logs"


@pytest.mark.parametrize("detail", [True, False])
def test_conversation_list_survives_a_broken_agent_config(logs, detail, caplog):
    from gptme.logmanager.conversations import get_conversations

    for _ in range(2):
        convs = {c.id: c for c in get_conversations(detail=detail)}
    assert set(convs) == {"plain", "with-agent"}
    assert convs["with-agent"].agent_name is None
    assert convs["with-agent"].agent_path
    warnings = [r for r in caplog.records if "Agent name" in r.getMessage()]
    assert len(warnings) == 1  # the list is polled
    assert "gptme.toml" in warnings[0].getMessage()


def test_server_routes_survive_a_broken_agent_config(logs, monkeypatch):
    pytest.importorskip("flask")
    monkeypatch.setenv("GPTME_DISABLE_AUTH", "true")
    from gptme.server.app import create_app

    client = create_app().test_client()
    listed = client.get("/api/v2/conversations")
    assert listed.status_code == 200
    assert {c["id"] for c in listed.get_json()} == {"plain", "with-agent"}
    agents = client.get("/api/v2/agents")
    assert agents.status_code == 200
    assert [a["name"] for a in agents.get_json()] == ["agent"]  # its folder name
    assert client.get("/api/v2/conversations/with-agent").status_code == 200
    avatar = client.get(
        "/api/v2/agents/avatar", query_string={"path": agents.get_json()[0]["path"]}
    )
    assert avatar.status_code == 404


def test_agent_config_comes_back_when_the_file_is_repaired(logs):
    chat = ChatConfig.from_logdir(logs / "with-agent")
    assert chat.agent is not None
    assert chat.agent_config is None
    (chat.agent / "gptme.toml").write_text(BROKEN.rstrip() + '"\n')
    assert chat.agent_config is not None
    assert chat.agent_config.name == "Bob"


def test_detect_workspaces_skips_a_broken_neighbour(tmp_path, caplog):
    from gptme.agent.workspace import detect_workspaces

    for name, text in {"good": '[agent]\nname = "good"\n', "other": BROKEN}.items():
        (tmp_path / name).mkdir()
        (tmp_path / name / "gptme.toml").write_text(text)
    assert [w.name for w in detect_workspaces([tmp_path])] == ["good"]
    assert "other" in caplog.text

    # also when the folder being searched is the broken one
    (tmp_path / "gptme.toml").write_text(BROKEN)
    assert [w.name for w in detect_workspaces([tmp_path])] == ["good"]


def test_selector_that_is_not_a_table_names_the_file_and_the_setting(tmp_path):
    (tmp_path / "gptme.toml").write_text('[context]\nselector = "hybrid"\n')
    with pytest.raises(ValueError, match=r"gptme\.toml: context\.selector must be"):
        get_project_config(tmp_path)
    assert get_agent_config(tmp_path) is None
