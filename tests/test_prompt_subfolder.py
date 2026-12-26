"""Starting in a subfolder of a project: say which settings are not loaded."""

import logging
from pathlib import Path

import pytest

from gptme.config import ChatConfig, get_config
from gptme.config import project as project_module
from gptme.prompts import templates
from gptme.prompts.templates import prompt_gptme, prompt_project
from gptme.util.workspace import workspace_scope


@pytest.fixture
def repo(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setattr(templates, "_subfolder_logged", set())
    monkeypatch.setattr(project_module, "_config_logged_workspaces", set())
    root = tmp_path / "my books"
    (root / "invoices").mkdir(parents=True)
    (root / ".git").mkdir()
    (root / "gptme.toml").write_text('prompt = "a small bakery"\nfiles = ["a.md"]\n')
    monkeypatch.setattr(templates, "get_project_git_dir", lambda: root)
    monkeypatch.setattr(
        "gptme.prompts.workspace._trusted_checkout", lambda _: (root.resolve(), 0)
    )
    monkeypatch.setattr("gptme.prompts.workspace._has_foreign_config", lambda *_: False)
    return root


def _start(directory: Path, caplog: pytest.LogCaptureFixture) -> tuple[str, str]:
    """Prompt text and log of a start in ``directory``."""
    caplog.clear()
    with workspace_scope(directory), caplog.at_level(logging.INFO):
        # Same order as a real start: prompt_gptme() reads the config first
        messages = [*prompt_gptme(False), *prompt_project()]
    prompt = "\n".join(m.content for m in messages)
    return prompt, caplog.text


def test_subfolder_says_what_is_not_loaded(repo, caplog, monkeypatch):
    monkeypatch.setattr(templates.platform, "system", lambda: "Linux")
    prompt, log = _start(repo / "invoices", caplog)
    assert "a small bakery" in prompt
    assert "Using project configuration" not in log
    assert "subfolder of" in log
    assert f"gptme -w '{repo}'" in log  # quoted: the path has a space

    # Once per folder, not on every prompt
    assert "subfolder of" not in _start(repo / "invoices", caplog)[1]


@pytest.mark.parametrize("name", ["my books", "R&D"])
def test_command_is_quoted_for_windows(repo, caplog, monkeypatch, name):
    """cmd.exe takes single quotes as part of the path, and splits at a bare "&"."""
    root = repo.rename(repo.with_name(name))
    monkeypatch.setattr(templates.platform, "system", lambda: "Windows")
    with workspace_scope(root / "invoices"), caplog.at_level(logging.INFO):
        templates._get_prompt_config(root)
    assert f'gptme -w "{root}"' in caplog.text


def test_windows_drive_root_does_not_escape_the_closing_quote(monkeypatch):
    monkeypatch.setattr(templates.platform, "system", lambda: "Windows")
    assert templates._quote_path("D:\\") == r'"D:\\"'


def test_project_root_is_announced_as_before(repo, caplog):
    prompt, log = _start(repo, caplog)
    assert "a small bakery" in prompt
    assert "Using project configuration" in log
    assert "subfolder of" not in log


def test_repository_without_config_says_nothing(repo, caplog):
    (repo / "gptme.toml").unlink()
    assert "subfolder of" not in _start(repo / "invoices", caplog)[1]


def test_subfolder_with_its_own_config(repo, caplog):
    """Its own config is used, except for the prompt, which is still the root's."""
    (repo / "invoices" / "gptme.toml").write_text('prompt = "only invoices"\n')
    prompt, log = _start(repo / "invoices", caplog)
    assert "a small bakery" in prompt
    assert "Using project configuration" not in log
    assert "only invoices" not in prompt
    assert "has its own gptme.toml" in log
    # Its config may well name the root's lessons
    assert "not loaded" not in log


@pytest.mark.parametrize("option", ["prompt", "base_prompt"])
def test_own_prompt_is_ignored_without_a_root_config(repo, caplog, option):
    """The root has no config, but the prompt options are still looked up there."""
    (repo / "gptme.toml").unlink()
    own = repo / "invoices" / "gptme.toml"
    own.write_text(f'{option} = "only invoices"\n')
    prompt, log = _start(repo / "invoices", caplog)
    assert "only invoices" not in prompt
    assert "are not used" in log
    assert "are not used" not in _start(repo / "invoices", caplog)[1]  # once


def test_own_config_without_a_prompt_loses_nothing(repo, caplog):
    (repo / "gptme.toml").unlink()
    (repo / "invoices" / "gptme.toml").write_text('files = ["a.md"]\n')
    assert "are not used" not in _start(repo / "invoices", caplog)[1]


def test_agent_path_loads_the_root(repo, caplog, monkeypatch):
    """--agent-path ROOT loads the root's files, so nothing is missing."""
    monkeypatch.setattr(get_config(), "chat", ChatConfig(agent=repo))
    log = _start(repo / "invoices", caplog)[1]
    assert "Using project configuration" in log
    assert "subfolder of" not in log
