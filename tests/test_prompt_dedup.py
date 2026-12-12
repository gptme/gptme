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


@pytest.mark.parametrize("encoding", ["utf-8", "cp1252", "latin-1"])
def test_prompt_workspace_captures_non_utf8_user_agent_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, encoding: str
) -> None:
    """A legacy user-level AGENTS.md records its locale-decoded content hash.

    Server mode rebuilds the loaded set from ``startup_agent_instructions``; a
    strict decode skipped the capture, so the file was injected again later.
    """
    import os

    from gptme.hooks.agents_md_inject import (
        _derive_loaded_files_from_log,
        inject_agent_instruction_files,
    )
    from gptme.logmanager import Log
    from gptme.prompts import _loaded_agent_files_var, prompt_workspace
    from gptme.prompts.workspace import _HASH_PREFIX, read_agent_file
    from gptme.util.context_dedup import _content_hash

    home = tmp_path / "home"
    config_dir = home / ".config" / "gptme"
    project = home / "proj"
    config_dir.mkdir(parents=True)
    project.mkdir()
    user_agents = config_dir / "AGENTS.md"
    # UTF-8 text plus a byte undefined in both UTF-8 and cp1252. Latin-1
    # decodes every byte and must keep the existing attachment path.
    raw = b"# r\xc3\xa9gles \x81\n"
    user_agents.write_bytes(raw)
    copy = project / "AGENTS.md"

    # Simulate the default encoding at both real reader boundaries, without
    # depending on installed locales or changing the process-wide locale.
    original_read_text = Path.read_text
    original_fdopen = os.fdopen
    locale_encoding = encoding

    def locale_read_text(path, encoding=None, errors=None, **kwargs):
        if path == user_agents and encoding is None:
            encoding = locale_encoding
        return original_read_text(path, encoding=encoding, errors=errors, **kwargs)

    def locale_fdopen(fd, mode="r", buffering=-1, encoding=None, **kwargs):
        if "b" not in mode and encoding is None:
            encoding = locale_encoding
        return original_fdopen(fd, mode, buffering, encoding=encoding, **kwargs)

    monkeypatch.setattr(Path, "read_text", locale_read_text)
    monkeypatch.setattr(os, "fdopen", locale_fdopen)
    monkeypatch.setattr(
        "gptme.prompts.workspace.locale.getpreferredencoding",
        lambda do_setlocale=True: locale_encoding,
    )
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
        loaded = _loaded_agent_files_var.get()
        assert loaded is not None
    finally:
        _loaded_agent_files_var.reset(token)

    # Same decoding as read_agent_file and the agents_md_inject hook. The raw
    # bytes are not valid UTF-8, so every reader falls back to the locale codec.
    captured = raw.decode(encoding, errors="backslashreplace")
    expected = _content_hash(captured)
    assert f"{_HASH_PREFIX}{expected}" in loaded
    sources = [
        msg.metadata.get("startup_agent_instructions")
        for msg in msgs
        if msg.metadata and msg.metadata.get("startup_agent_instructions")
    ]
    assert sources == [{str(user_agents.resolve()): expected}]
    instructions = [
        m for m in msgs if m.metadata and "startup_agent_instructions" in m.metadata
    ]
    if encoding == "latin-1":
        assert user_agents in instructions[0].files
    else:
        # An undecodable file is embedded escaped rather than attached by path.
        assert captured in instructions[0].content
        assert user_agents not in instructions[0].files

    # An identical file encountered later must use the same text/hash, including
    # after server mode rebuilds the loaded set from startup metadata.
    copy.write_bytes(raw)
    assert read_agent_file(copy) == captured
    restored = _derive_loaded_files_from_log(Log(messages=msgs))
    assert f"{_HASH_PREFIX}{expected}" in restored
    token = _loaded_agent_files_var.set(restored)
    try:
        assert (
            list(inject_agent_instruction_files(None, [copy], workspace=project)) == []
        )
        assert str(copy.resolve()) in restored
    finally:
        _loaded_agent_files_var.reset(token)


def test_prompt_workspace_reads_utf8_agent_files_utf8_first(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Valid UTF-8 instructions are not escaped on a non-UTF-8 locale (gptme#5984).

    ``Path.read_text()`` and text-mode ``fdopen`` use the locale codec, so on a
    C/POSIX locale ``café`` became ``caf\\xc3\\xa9`` in both the user-level file
    and tree-walk files. Decode UTF-8 first, as the attachment reader does.
    """
    import os

    from gptme.prompts import _loaded_agent_files_var, prompt_workspace
    from gptme.prompts.workspace import _HASH_PREFIX, read_agent_file
    from gptme.util.context_dedup import _content_hash

    home = tmp_path / "home"
    config_dir = home / ".config" / "gptme"
    project = home / "proj"
    config_dir.mkdir(parents=True)
    project.mkdir()
    user_rules = "Always greet the user in French: caf\u00e9\n"
    project_rules = "Ship with na\u00efve confidence\r\n"
    user_agents = config_dir / "AGENTS.md"
    user_agents.write_bytes(user_rules.encode("utf-8"))
    project_agents = project / "AGENTS.md"
    project_agents.write_bytes(project_rules.encode("utf-8"))

    # Simulate an ASCII (LC_ALL=C) default encoding at every reader boundary.
    original_read_text = Path.read_text
    original_fdopen = os.fdopen

    def locale_read_text(path, encoding=None, errors=None, **kwargs):
        return original_read_text(
            path, encoding=encoding or "ascii", errors=errors, **kwargs
        )

    def locale_fdopen(fd, mode="r", buffering=-1, encoding=None, **kwargs):
        if "b" not in mode and encoding is None:
            encoding = "ascii"
        return original_fdopen(fd, mode, buffering, encoding=encoding, **kwargs)

    monkeypatch.setattr(Path, "read_text", locale_read_text)
    monkeypatch.setattr(os, "fdopen", locale_fdopen)
    monkeypatch.setattr(
        "gptme.prompts.workspace.locale.getpreferredencoding",
        lambda do_setlocale=True: "ascii",
    )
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
        loaded = _loaded_agent_files_var.get()
        assert loaded is not None
    finally:
        _loaded_agent_files_var.reset(token)

    instructions = [
        m for m in msgs if m.metadata and "startup_agent_instructions" in m.metadata
    ]
    assert len(instructions) == 1
    content = instructions[0].content
    assert "\\x" not in content
    # The decodable user-level file stays an attachment; the attachment reader
    # is UTF-8 first too, so its hash is of the same UTF-8 text.
    assert user_agents in instructions[0].files
    # Tree-walk files are captured at load, with newlines normalized as before.
    expected_project = project_rules.replace("\r\n", "\n")
    assert expected_project in content
    assert read_agent_file(project_agents) == expected_project
    assert instructions[0].metadata is not None
    assert instructions[0].metadata["startup_agent_instructions"] == {
        str(user_agents.resolve()): _content_hash(user_rules),
        str(project_agents.resolve()): _content_hash(expected_project),
    }
    assert {
        f"{_HASH_PREFIX}{_content_hash(user_rules)}",
        f"{_HASH_PREFIX}{_content_hash(expected_project)}",
    } <= loaded


def test_prompt_workspace_unreadable_user_agent_file_keeps_other_instructions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An I/O error reading a user-level file must not abort startup.

    The file is read once as bytes and decoded in memory, so a decode failure
    can no longer be followed by a second, failing read.
    """
    from gptme.prompts import _loaded_agent_files_var, prompt_workspace
    from gptme.util.context_dedup import _content_hash

    home = tmp_path / "home"
    config_dir = home / ".config" / "gptme"
    project = home / "proj"
    config_dir.mkdir(parents=True)
    project.mkdir()
    user_agents = config_dir / "AGENTS.md"
    user_agents.write_bytes(b"# broken \x81\n")
    project_agents = project / "AGENTS.md"
    project_rules = "# Project instructions survive\n"
    project_agents.write_text(project_rules)

    original_read_bytes = Path.read_bytes
    reads: list[Path] = []

    def failing_read_bytes(path):
        if path == user_agents:
            reads.append(path)
            raise PermissionError("user instruction file became unreadable")
        return original_read_bytes(path)

    monkeypatch.setattr(Path, "read_bytes", failing_read_bytes)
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
        loaded = _loaded_agent_files_var.get()
        assert loaded is not None
    finally:
        _loaded_agent_files_var.reset(token)

    assert reads == [user_agents]
    instructions = [
        msg for msg in msgs if (msg.metadata or {}).get("startup_agent_instructions")
    ]
    assert len(instructions) == 1
    assert project_rules in instructions[0].content
    assert instructions[0].metadata is not None
    assert instructions[0].metadata["startup_agent_instructions"] == {
        str(project_agents.resolve()): _content_hash(project_rules)
    }
    assert {item for item in loaded if item.startswith("ch:")} == {
        f"ch:{_content_hash(project_rules)}"
    }


@pytest.mark.parametrize("entrypoint", ["get_prompt", "prompt_workspace"])
def test_loaded_agent_files_do_not_leak_across_conversations(
    tmp_path, monkeypatch, entrypoint
):
    """A copied context must not mutate another conversation's loaded-file set.

    ContextVars copy their binding, not the mutable set they point at. A
    server step thread (``copy_context()``) or a reused worker thread used to
    add the second conversation's files to the first conversation's set, so
    the first conversation could skip those files later (gptme#5982).
    """
    import contextvars

    from gptme.prompts import _loaded_agent_files_var, get_prompt, prompt_workspace

    home = tmp_path / "home"
    ws_a = home / "conversation-a"
    ws_b = home / "conversation-b"
    ws_a.mkdir(parents=True)
    ws_b.mkdir()
    (ws_a / "AGENTS.md").write_text("# marker-a\n")
    (ws_b / "AGENTS.md").write_text("# marker-b\n")
    monkeypatch.setattr("gptme.prompts.workspace.Path.home", lambda: home)
    monkeypatch.setattr(
        "gptme.prompts.workspace.config_path",
        str(home / ".config" / "gptme" / "config.toml"),
    )
    monkeypatch.setattr(
        "gptme.prompts.workspace.get_config",
        lambda: SimpleNamespace(user=SimpleNamespace(prompt=SimpleNamespace(files=[]))),
    )

    def load(workspace: Path):
        if entrypoint == "get_prompt":
            return get_prompt(
                [],
                prompt="short",
                interactive=False,
                workspace=workspace,
                include_user_context=True,
            )
        return list(
            prompt_workspace(
                workspace,
                include_user_context=True,
                include_runtime_context=False,
            )
        )

    token = _loaded_agent_files_var.set(None)
    try:
        load(ws_a)
        set_a = _loaded_agent_files_var.get()
        assert set_a is not None
        assert str((ws_a / "AGENTS.md").resolve()) in set_a

        ctx = contextvars.copy_context()

        def run_b():
            messages = load(ws_b)
            return _loaded_agent_files_var.get(), messages

        loaded_b, messages_b = ctx.run(run_b)

        assert loaded_b is not set_a
        assert str((ws_b / "AGENTS.md").resolve()) not in set_a
        assert str((ws_b / "AGENTS.md").resolve()) in loaded_b
        assert any("marker-b" in msg.content for msg in messages_b)
    finally:
        _loaded_agent_files_var.reset(token)
