"""Partial agent overrides must reach the template merge through the real API."""

import subprocess
from pathlib import Path

import pytest
import tomlkit

pytest.importorskip("flask")

from flask.testing import FlaskClient


@pytest.mark.slow
@pytest.mark.parametrize("template_has_agent", [True, False])
@pytest.mark.parametrize(
    "agent_override", [{"avatar": "face.png"}, {}, {"name": None, "avatar": "face.png"}]
)
def test_create_agent_with_partial_config(
    client: FlaskClient,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    template_has_agent: bool,
    agent_override: dict,
) -> None:
    template = tmp_path / "template"
    template.mkdir()
    config = "[prompt]\nfiles = []\n"
    if template_has_agent:
        config += '[agent]\nname = "TemplateAgent"\ncolor = "blue"\n'
    (template / "gptme.toml").write_text(config)
    scripts = template / "scripts"
    scripts.mkdir()
    fork = scripts / "fork.sh"
    fork.write_text('#!/bin/sh\nset -eu\nmkdir "$1"\ncp gptme.toml "$1/gptme.toml"\n')
    fork.chmod(0o755)
    subprocess.run(["git", "init", "-b", "template", str(template)], check=True)
    subprocess.run(
        ["git", "-C", str(template), "add", "gptme.toml", "scripts/fork.sh"], check=True
    )
    subprocess.run(
        [
            "git",
            "-C",
            str(template),
            "-c",
            "user.name=Bob",
            "-c",
            "user.email=bob@superuserlabs.org",
            "commit",
            "-m",
            "template",
        ],
        check=True,
    )
    monkeypatch.setattr(
        "gptme.server.api_v2_agents.INITIAL_WORKING_DIRECTORY", tmp_path
    )
    # Conversation prompting is unrelated to parsing/merging the workspace config.
    monkeypatch.setattr(
        "gptme.server.api_v2_agents.init_conversation",
        lambda workspace: "test-conversation",
    )
    response = client.put(
        "/api/v2/agents",
        json={
            "name": "CreatedAgent",
            "template_repo": str(template),
            "template_branch": "template",
            "project_config": {"agent": agent_override},
        },
    )
    assert response.status_code == 200, response.get_json()
    saved = tomlkit.parse((tmp_path / "createdagent" / "gptme.toml").read_text())
    assert saved["agent"]["name"] == (
        "TemplateAgent" if template_has_agent else "CreatedAgent"
    )
    if "avatar" in agent_override:
        assert saved["agent"]["avatar"] == "face.png"
    if template_has_agent:
        assert saved["agent"]["color"] == "blue"
