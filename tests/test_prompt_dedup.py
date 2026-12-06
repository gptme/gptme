"""Regression tests for gptme/gptme#5197 items 2, 7, and 8."""

from pathlib import Path
from types import SimpleNamespace

from gptme.prompts import get_prompt


def _message_mentions(msgs, needle: str) -> int:
    """Count messages that list or attach ``needle``."""
    return sum(
        1
        for msg in msgs
        if needle in msg.content or any(needle in str(path) for path in msg.files)
    )


def test_prompt_workspace_same_target_symlink_embedded_once(
    tmp_path, monkeypatch, requires_symlinks
):
    """CLAUDE.md -> AGENTS.md is listed and embedded once."""
    from gptme.prompts import _loaded_agent_files_var, prompt_workspace

    home = tmp_path / "home"
    project = home / "proj"
    project.mkdir(parents=True)
    (project / "AGENTS.md").write_text("# once\n")
    (project / "CLAUDE.md").symlink_to("AGENTS.md")

    monkeypatch.setattr("gptme.prompts.workspace.Path.home", lambda: home)
    monkeypatch.setattr(
        "gptme.prompts.workspace.config_path",
        str(home / ".config" / "gptme" / "config.toml"),
    )
    monkeypatch.setattr(
        "gptme.prompts.workspace.get_config",
        lambda: SimpleNamespace(user=SimpleNamespace(prompt=SimpleNamespace(files=[]))),
    )

    token = _loaded_agent_files_var.set(set())
    try:
        msgs = list(
            prompt_workspace(
                project,
                include_user_context=True,
                include_runtime_context=False,
            )
        )
    finally:
        _loaded_agent_files_var.reset(token)

    content = "\n".join(msg.content for msg in msgs)
    assert content.count("# once") == 1
    assert "CLAUDE.md" not in content


def test_get_prompt_user_context_loaded_once_with_separate_agent_path(
    tmp_path, monkeypatch
):
    """User-level files are not copied into both Agent Config and Project Workspace."""
    from gptme.prompts import _loaded_agent_files_var

    home = tmp_path / "home"
    config_dir = home / ".config" / "gptme"
    agent = home / "agent"
    project = home / "project"
    config_dir.mkdir(parents=True)
    agent.mkdir()
    project.mkdir()
    user_agents = config_dir / "AGENTS.md"
    user_agents.write_text("# user-config-agents\n")
    home_agents = home / "AGENTS.md"
    home_agents.write_text("# home-agents\n")
    notes = home / "notes.md"
    notes.write_text("# user-notes\n")
    (agent / "AGENTS.md").write_text("# agent-agents\n")
    (project / "AGENTS.md").write_text("# project-agents\n")

    monkeypatch.setattr("gptme.prompts.workspace.Path.home", lambda: home)
    monkeypatch.setattr(
        "gptme.prompts.workspace.config_path", str(config_dir / "config.toml")
    )
    monkeypatch.setattr(
        "gptme.prompts.workspace.get_config",
        lambda: SimpleNamespace(
            user=SimpleNamespace(prompt=SimpleNamespace(files=[str(notes)]))
        ),
    )

    token = _loaded_agent_files_var.set(set())
    try:
        msgs = get_prompt(
            [],
            prompt="full",
            workspace=project,
            agent_path=agent,
            include_user_context=True,
            include_examples=False,
        )
    finally:
        _loaded_agent_files_var.reset(token)

    content = "\n".join(msg.content for msg in msgs)
    assert content.count("# agent-agents") == 1
    assert content.count("# project-agents") == 1
    assert _message_mentions(msgs, str(user_agents.resolve())) == 1
    assert _message_mentions(msgs, str(notes.resolve())) == 1
    assert _message_mentions(msgs, str(home_agents.resolve())) == 1


def test_get_prompt_agent_exclude_does_not_drop_project_user_file(
    tmp_path, monkeypatch
):
    """An agent-config exclude must not hide a user file from the project."""
    from gptme.prompts import _loaded_agent_files_var

    home = tmp_path / "home"
    config_dir = home / ".config" / "gptme"
    agent = home / "agent"
    project = home / "project"
    config_dir.mkdir(parents=True)
    agent.mkdir()
    project.mkdir()
    notes = home / "notes.md"
    notes.write_text("# user-notes\n")
    (agent / "AGENTS.md").write_text("# agent-agents\n")
    (project / "AGENTS.md").write_text("# project-agents\n")
    (agent / "gptme.toml").write_text(
        """
[prompt]
exclude = ["notes.md"]
"""
    )

    monkeypatch.setattr("gptme.prompts.workspace.Path.home", lambda: home)
    monkeypatch.setattr(
        "gptme.prompts.workspace.config_path", str(config_dir / "config.toml")
    )
    monkeypatch.setattr(
        "gptme.prompts.workspace.get_config",
        lambda: SimpleNamespace(
            user=SimpleNamespace(prompt=SimpleNamespace(files=[str(notes)]))
        ),
    )

    token = _loaded_agent_files_var.set(set())
    try:
        msgs = get_prompt(
            [],
            prompt="full",
            workspace=project,
            agent_path=agent,
            include_user_context=True,
            include_examples=False,
        )
    finally:
        _loaded_agent_files_var.reset(token)

    assert _message_mentions(msgs, str(notes.resolve())) == 1


def test_get_prompt_dot_agent_path_is_same_workspace(tmp_path, monkeypatch):
    """``--agent-path .`` is the cwd workspace, not a second copy."""
    from gptme.prompts import _loaded_agent_files_var

    workspace = tmp_path / "proj"
    workspace.mkdir()
    (workspace / "README.md").write_text("# Project\n")
    monkeypatch.chdir(workspace)

    token = _loaded_agent_files_var.set(set())
    try:
        msgs = get_prompt(
            [],
            prompt="full",
            workspace=Path.cwd(),
            agent_path=Path("."),
            include_user_context=False,
            include_examples=False,
        )
    finally:
        _loaded_agent_files_var.reset(token)

    headings = [
        msg.content.splitlines()[0]
        for msg in msgs
        if msg.content.startswith("# Agent Config")
        or msg.content.startswith("# Project Workspace")
    ]
    assert "# Agent Config" in headings
    assert "# Project Workspace" not in headings
    readmes = [
        str(path)
        for msg in msgs
        for path in msg.files
        if Path(str(path)).name == "README.md"
    ]
    assert len(readmes) == 1
