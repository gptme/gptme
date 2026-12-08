"""Regression tests for gptme/gptme#5197 items 2, 7, and 8."""

from pathlib import Path
from types import SimpleNamespace

import pytest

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


@pytest.mark.parametrize("context_source", ["user", "agent"])
def test_get_prompt_project_instruction_precedes_earlier_context_attachment(
    tmp_path, monkeypatch, requires_symlinks, context_source
):
    """A context attachment must not consume a later project's instruction target."""
    from gptme.prompts import _loaded_agent_files_var
    from gptme.prompts.workspace import _HASH_PREFIX, _content_hash

    home = tmp_path / "home"
    agent = home / "agent"
    project = home / "project"
    agent.mkdir(parents=True)
    project.mkdir()
    rules = agent / "rules.md"
    rules.write_text("# project directive, not selected context\n")
    (project / "AGENTS.md").symlink_to(rules)
    if context_source == "agent":
        (agent / "gptme.toml").write_text('[prompt]\nfiles = ["rules.md"]\n')
    # Explicit user consent makes this external instruction symlink loadable.
    monkeypatch.setattr("gptme.prompts.workspace.Path.home", lambda: home)
    monkeypatch.setattr(
        "gptme.prompts.workspace.config_path",
        str(home / ".config" / "gptme" / "config.toml"),
    )
    monkeypatch.setattr(
        "gptme.prompts.workspace.get_config",
        lambda: SimpleNamespace(
            user=SimpleNamespace(prompt=SimpleNamespace(files=[str(rules)]))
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
        loaded = _loaded_agent_files_var.get()
        assert loaded is not None
        assert str(rules.resolve()) in loaded
        assert f"{_HASH_PREFIX}{_content_hash(rules.read_text())}" in loaded
    finally:
        _loaded_agent_files_var.reset(token)

    instructions = [msg for msg in msgs if "## Agent Instructions" in msg.content]
    assert sum(rules.read_text() in msg.content for msg in instructions) == 1
    assert not any(rules in msg.files for msg in msgs)
    assert any(
        msg.metadata
        and str(rules.resolve()) in msg.metadata.get("startup_agent_instructions", {})
        for msg in instructions
    )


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


@pytest.mark.parametrize("separate_agent", [False, True])
@pytest.mark.parametrize("exclude_instructions", [False, True])
def test_prompt_workspace_dedup_preserves_discovered_agent_roots(
    tmp_path, monkeypatch, requires_symlinks, separate_agent, exclude_instructions
):
    """Deduped instruction aliases still identify each selected agent root."""
    from gptme.prompts import _loaded_agent_files_var, prompt_workspace

    home = tmp_path / "home"
    parent = home / "parent"
    child = parent / "child"
    child.mkdir(parents=True)
    # Both instruction locations are trusted inside the same checkout.
    (parent / ".git").mkdir()
    for root in (parent, child):
        (root / "gptme.toml").write_text(f'[agent]\nname = "{root.name}"\n')
    (parent / "AGENTS.md").write_text("# shared agent rules\n")
    (child / "AGENTS.md").symlink_to(parent / "AGENTS.md")
    if exclude_instructions:
        with (child / "gptme.toml").open("a") as config:
            config.write('[prompt]\nexclude = ["AGENTS.md"]\n')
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
        if separate_agent:
            msgs = get_prompt(
                [],
                prompt="full",
                workspace=child,
                agent_path=parent,
                include_examples=False,
            )
        else:
            msgs = list(prompt_workspace(child, include_runtime_context=False))
    finally:
        _loaded_agent_files_var.reset(token)

    assert sum("# shared agent rules" in msg.content for msg in msgs) == 1
    roots = {
        root
        for msg in msgs
        for root in (msg.metadata or {}).get("startup_agent_roots", [])
    }
    assert roots == {str(parent.resolve()), str(child.resolve())}


def test_get_prompt_dedup_preserves_explicit_context_roots(
    tmp_path, monkeypatch, requires_symlinks
):
    """Explicit context aliases retain identity even without automatic discovery."""
    from gptme.prompts import _loaded_agent_files_var

    home = tmp_path / "home"
    parent = home / "parent"
    child = parent / "child"
    child.mkdir(parents=True)
    rules = child / "rules.md"
    rules.write_text("# explicitly selected shared rules\n")
    for root in (parent, child):
        (root / "gptme.toml").write_text(
            f'[agent]\nname = "{root.name}"\n[prompt]\nfiles = ["AGENTS.md"]\n'
        )
        (root / "AGENTS.md").symlink_to(rules)
    monkeypatch.setattr("gptme.prompts.workspace.Path.home", lambda: home)

    token = _loaded_agent_files_var.set(set())
    try:
        msgs = get_prompt(
            [],
            prompt="full",
            workspace=child,
            agent_path=parent,
            include_user_context=False,
            include_examples=False,
        )
    finally:
        _loaded_agent_files_var.reset(token)

    assert sum(len(msg.files) for msg in msgs) == 1
    roots = {
        root
        for msg in msgs
        for root in (msg.metadata or {}).get("startup_agent_roots", [])
    }
    assert roots == {str(parent.resolve()), str(child.resolve())}


def test_prompt_workspace_captures_non_utf8_user_agent_file(tmp_path, monkeypatch):
    """A non-UTF-8 user-level AGENTS.md still records its path and content hash.

    Server mode rebuilds the loaded set from ``startup_agent_instructions``; a
    strict decode skipped the capture, so the file was injected again later.
    """
    from gptme.prompts import _loaded_agent_files_var, prompt_workspace
    from gptme.prompts.workspace import _HASH_PREFIX
    from gptme.util.context_dedup import _content_hash

    home = tmp_path / "home"
    config_dir = home / ".config" / "gptme"
    project = home / "proj"
    config_dir.mkdir(parents=True)
    project.mkdir()
    user_agents = config_dir / "AGENTS.md"
    raw = "# r\xe9gles\n".encode("latin-1")
    user_agents.write_bytes(raw)

    monkeypatch.setattr("gptme.prompts.workspace.Path.home", lambda: home)
    monkeypatch.setattr(
        "gptme.prompts.workspace.config_path", str(config_dir / "config.toml")
    )
    monkeypatch.setattr(
        "gptme.prompts.workspace.get_config",
        lambda: SimpleNamespace(user=SimpleNamespace(prompt=SimpleNamespace(files=[]))),
    )

    loaded: set[str] = set()
    token = _loaded_agent_files_var.set(loaded)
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

    # Same decoding as read_agent_file and the agents_md_inject hook.
    expected = _content_hash(raw.decode("utf-8", errors="backslashreplace"))
    assert f"{_HASH_PREFIX}{expected}" in loaded
    sources = [
        msg.metadata.get("startup_agent_instructions")
        for msg in msgs
        if msg.metadata and msg.metadata.get("startup_agent_instructions")
    ]
    assert sources == [{str(user_agents.resolve()): expected}]
    # Neither attachment reader can decode it, so it is embedded escaped
    # instead of attached by path (where it would never reach the model).
    instructions = [
        m for m in msgs if m.metadata and "startup_agent_instructions" in m.metadata
    ]
    assert "# r\\xe9gles" in instructions[0].content
    assert user_agents not in instructions[0].files
