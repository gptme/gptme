"""``GPTME_AGENT_WORKSPACE`` under ``[env]`` in the user's config adds the agent's memories."""

from pathlib import Path

import pytest

from gptme.config import Config, ProjectConfig, UserConfig, set_config
from gptme.memory import resolve_roots


@pytest.fixture
def agent(tmp_path, monkeypatch) -> Path:
    monkeypatch.delenv("GPTME_AGENT_WORKSPACE", raising=False)
    monkeypatch.delenv("GPTME_MEMORY_DIRS", raising=False)
    brain = tmp_path / "brain"
    (brain / "memory").mkdir(parents=True)
    set_config(Config(user=UserConfig(env={"GPTME_AGENT_WORKSPACE": str(brain)})))
    return brain


@pytest.fixture
def workspace(tmp_path) -> Path:
    ws = tmp_path / "ws"
    ws.mkdir()
    return ws


def agent_roots(workspace: Path) -> list[Path]:
    return [r.path for r in resolve_roots(workspace) if r.scope == "agent"]


def test_user_config_sets_the_agent_root(agent, workspace):
    assert agent_roots(workspace) == [agent / "memory"]


def test_environment_wins_over_the_config(agent, workspace, tmp_path, monkeypatch):
    other = tmp_path / "other"
    (other / "memory").mkdir(parents=True)
    monkeypatch.setenv("GPTME_AGENT_WORKSPACE", str(other))
    assert agent_roots(workspace) == [other / "memory"]


def test_empty_environment_variable_turns_it_off(agent, workspace, monkeypatch):
    monkeypatch.setenv("GPTME_AGENT_WORKSPACE", "")
    assert agent_roots(workspace) == []


@pytest.mark.parametrize("subfolder", ["", "src"])
def test_another_agents_workspace_is_skipped(agent, workspace, subfolder):
    (workspace / "gptme.toml").write_text('[agent]\nname = "Other"\n')
    (workspace / "src").mkdir()
    assert agent_roots(workspace / subfolder) == []


def test_own_workspace_keeps_it_in_subfolders(agent):
    (agent / "gptme.toml").write_text('[agent]\nname = "Mine"\n')
    (agent / "src").mkdir()
    assert agent_roots(agent / "src") == [agent / "memory"]


def test_another_agent_inside_the_own_workspace_is_skipped(agent):
    (agent / "gptme.toml").write_text('[agent]\nname = "Mine"\n')
    other = agent / "projects" / "other"
    other.mkdir(parents=True)
    (other / "gptme.toml").write_text('[agent]\nname = "Other"\n')
    assert agent_roots(other) == []


def test_unreadable_project_config_is_skipped(agent, workspace):
    (workspace / "gptme.toml").write_text("[agent\n")
    assert agent_roots(workspace) == []


def test_ordinary_project_config_keeps_it(agent, workspace):
    (workspace / "gptme.toml").write_text('files = ["README.md"]\n')
    assert agent_roots(workspace) == [agent / "memory"]


def test_project_config_cannot_set_it(agent, workspace):
    set_config(
        Config(
            user=UserConfig(),
            project=ProjectConfig(env={"GPTME_AGENT_WORKSPACE": str(agent)}),
        )
    )
    assert agent_roots(workspace) == []


def test_explicit_env_mapping_ignores_the_config(agent, workspace):
    assert "agent" not in {r.scope for r in resolve_roots(workspace, env={})}
