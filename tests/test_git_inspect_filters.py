"""Read-only git calls outside the prompt must not run a repository's filters.

``git status`` and ``git diff`` run ``filter.<driver>.clean`` on a changed file.
Each caller below only wants to read, so none may start that command.
"""

import importlib
import subprocess
from pathlib import Path

import pytest

from gptme.util.git_cmd import GIT_CMD
from gptme.util.workspace import workspace_scope


def _git(cwd: Path, *args: str) -> str:
    return subprocess.run(
        [GIT_CMD, "-c", "protocol.file.allow=always", *args],
        cwd=cwd,
        check=True,
        capture_output=True,
        text=True,
    ).stdout


@pytest.fixture(autouse=True)
def _isolated_git(tmp_path, monkeypatch):
    global_config = tmp_path / "gitconfig"
    global_config.write_text("[user]\n\tname = t\n\temail = t@example.com\n")
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", str(global_config))
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))


def _repo(path: Path) -> Path:
    path.mkdir()
    _git(path, "init", "-q")
    (path / "a.md").write_text("a\n")
    _git(path, "add", "a.md")
    _git(path, "commit", "-qm", "init")
    return path


def _change(repo: Path, attributes: str = "*.md filter=x\n") -> None:
    (repo / ".gitattributes").write_text(attributes)
    (repo / "a.md").write_text("b\n")  # stat-dirty, so git compares content


def _selector(repo: Path) -> object:
    from gptme.context.selector.file_selector import get_git_status_files

    return get_git_status_files(repo)


def _checkpoint(repo: Path) -> object:
    from gptme import checkpoint

    return checkpoint.classify(repo).kind in ("dirty_git", "multi_root")


def _checkpoint_diff(repo: Path) -> object:
    from gptme import checkpoint

    sha = _git(repo, "rev-parse", "HEAD").strip()
    record = checkpoint.CheckpointRecord
    fake = type("Record", (record,), {"__init__": lambda self: None})()
    object.__setattr__(fake, "head_sha", sha)
    with pytest.MonkeyPatch.context() as m:
        m.setattr(checkpoint, "_resolve_checkpoint", lambda *_: fake)
        return checkpoint.diff_checkpoint(repo, "any")


def _autocommit(repo: Path) -> object:
    # The package re-exports a ToolSpec under the module's name.
    autocommit = importlib.import_module("gptme.tools.autocommit")
    with workspace_scope(repo):
        return "a.md" in autocommit.autocommit().content


def _precommit(repo: Path) -> object:
    precommit = importlib.import_module("gptme.tools.precommit")
    return precommit._get_modified_files(repo)


def _task(repo: Path) -> object:
    pytest.importorskip("flask")
    from gptme.server.tasks_api import get_git_status

    return get_git_status(repo)["files"]


CALLS = [_selector, _checkpoint, _checkpoint_diff, _autocommit, _precommit, _task]


@pytest.mark.parametrize("call", CALLS)
@pytest.mark.parametrize("key", ["clean", "process"])
@pytest.mark.parametrize("scope", ["--local", "--global"])
def test_filter_not_run(tmp_path, call, key, scope):
    repo = _repo(tmp_path / "repo")
    canary = tmp_path / "canary"
    _change(repo)
    _git(repo, "config", scope, f"filter.x.{key}", f"touch '{canary}'; cat")
    _git(repo, "config", scope, "filter.x.required", "true")

    assert call(repo)  # still reports the modified file
    assert not canary.exists()


@pytest.mark.parametrize("call", CALLS)
def test_filter_of_a_submodule_not_run(tmp_path, call):
    """git looks into submodules, which carry their own config."""
    source = _repo(tmp_path / "source")
    repo = _repo(tmp_path / "repo")
    _git(repo, "submodule", "--quiet", "add", str(source), "sub")
    _git(repo, "commit", "-qm", "submodule")
    canary = tmp_path / "canary"
    _change(repo / "sub")
    _git(repo / "sub", "config", "filter.x.clean", f"touch '{canary}'; cat")

    call(repo)
    assert not canary.exists()


@pytest.mark.parametrize("call", [_checkpoint_diff, _autocommit])
def test_textconv_not_run(tmp_path, call):
    """textconv is a second way for repo config to run a command in `git diff`."""
    repo = _repo(tmp_path / "repo")
    canary = tmp_path / "canary"
    _change(repo, "*.md diff=x\n")
    _git(repo, "config", "diff.x.textconv", f"touch '{canary}'; cat")

    assert call(repo)
    assert not canary.exists()
