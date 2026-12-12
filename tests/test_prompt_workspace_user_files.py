"""Regression tests for user-level agent files in workspace prompts."""

import os
from pathlib import Path
from types import SimpleNamespace

import pytest


def _user_config_workspace(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    from gptme.prompts import prompt_workspace

    workspace = tmp_path / "workspace"
    workspace.mkdir()
    (workspace / "README.md").write_text("# Local README")
    config_dir = tmp_path / "config"
    config_dir.mkdir()
    cfg = SimpleNamespace(user=SimpleNamespace(prompt=SimpleNamespace(files=[])))
    monkeypatch.setattr("pathlib.Path.home", lambda: tmp_path)
    monkeypatch.setattr(
        "gptme.prompts.workspace.config_path", str(config_dir / "config.toml")
    )
    monkeypatch.setattr("gptme.prompts.workspace.get_config", lambda: cfg)
    return prompt_workspace, workspace, config_dir


@pytest.mark.timeout(5)
def test_prompt_workspace_ignores_user_level_fifo(tmp_path, monkeypatch):
    """A FIFO under a user-level agent filename must not block prompt assembly."""
    if not hasattr(os, "mkfifo"):
        pytest.skip("POSIX FIFOs only")

    prompt_workspace, workspace, config_dir = _user_config_workspace(
        tmp_path, monkeypatch
    )
    fifo = config_dir / "AGENTS.md"
    os.mkfifo(fifo)
    valid = config_dir / "CLAUDE.md"
    valid.write_text("# Valid user rules")

    msgs = list(
        prompt_workspace(
            workspace, include_user_context=True, include_runtime_context=False
        )
    )

    files = [str(f) for msg in msgs for f in msg.files]
    assert str(fifo.resolve()) not in files
    assert str(valid.resolve()) in files


def test_prompt_workspace_ignores_user_level_directory(tmp_path, monkeypatch):
    """A directory under a user-level agent filename must not be listed or read."""
    prompt_workspace, workspace, config_dir = _user_config_workspace(
        tmp_path, monkeypatch
    )
    directory = config_dir / "AGENTS.md"
    directory.mkdir()
    valid = config_dir / "CLAUDE.md"
    valid.write_text("# Valid user rules")

    msgs = list(
        prompt_workspace(
            workspace, include_user_context=True, include_runtime_context=False
        )
    )

    files = [str(f) for msg in msgs for f in msg.files]
    assert str(directory.resolve()) not in files
    assert str(valid.resolve()) in files
