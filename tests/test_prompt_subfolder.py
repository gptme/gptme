"""Starting in a subfolder of a project: say which settings are not loaded."""

import logging
from pathlib import Path

import pytest

from gptme.config import project as project_module
from gptme.prompts import templates
from gptme.prompts.templates import prompt_project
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
        prompt = "\n".join(m.content for m in prompt_project())
    return prompt, caplog.text


def test_subfolder_says_what_is_not_loaded(repo, caplog):
    prompt, log = _start(repo / "invoices", caplog)
    assert "a small bakery" in prompt
    assert "Using project configuration" not in log
    assert "subfolder of" in log
    assert f"gptme -w '{repo}'" in log  # quoted: the path has a space

    # Once per folder, not on every prompt
    assert "subfolder of" not in _start(repo / "invoices", caplog)[1]


def test_project_root_is_announced_as_before(repo, caplog):
    prompt, log = _start(repo, caplog)
    assert "a small bakery" in prompt
    assert "Using project configuration" in log
    assert "subfolder of" not in log


@pytest.mark.parametrize("own_config", [True, False])
def test_nothing_to_say(repo, caplog, own_config):
    """A subfolder with its own gptme.toml, or a repository without one."""
    if own_config:
        (repo / "invoices" / "gptme.toml").write_text("files = []\n")
    else:
        (repo / "gptme.toml").unlink()
    assert "subfolder of" not in _start(repo / "invoices", caplog)[1]
