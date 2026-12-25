"""``gptme-util trust``: a "yes" to a project's gptme.toml can be taken back."""

import os
from pathlib import Path

import pytest
from click.testing import CliRunner

from gptme.cli.util import main
from gptme.config import trust
from gptme.config.project import get_project_config


@pytest.fixture
def project(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setattr(trust, "_launcher_trusts_all", False)
    monkeypatch.setattr(trust, "_trust_db_path", lambda: tmp_path / "trust.toml")
    path = tmp_path / "project"
    path.mkdir()
    (path / "gptme.toml").write_text(
        'context_cmd = "echo hi"\n[mcp]\nenabled = true\n'
        '[[mcp.servers]]\nname = "notes"\ncommand = "notes-server"\n'
    )
    return path


def _run(*args: str):
    return CliRunner().invoke(main, ["trust", *args])


def _load(project: Path):
    config = get_project_config(project, quiet=True)
    assert config is not None
    return config


def test_revoke_withholds_the_projects_servers_again(project, monkeypatch):
    # An approval from before MCP servers were covered must not take over.
    assert trust._record(
        trust.compute_shell_hash("echo hi", []), approved=True, workspace=project
    )
    monkeypatch.setattr(trust, "_can_prompt", lambda interactive: True)
    monkeypatch.setattr(trust, "_prompt_user", lambda *args, **kwargs: True)
    assert trust.check_project_trust(_load(project), project)
    monkeypatch.setattr(trust, "_can_prompt", lambda interactive: False)
    approved = _load(project)
    assert approved.mcp is not None
    assert [server.name for server in approved.mcp.servers] == ["notes"]
    assert "project" in _run("list").output

    monkeypatch.chdir(project)
    result = _run("revoke")

    assert result.exit_code == 0, result.output
    assert "no longer approved" in result.output
    assert _load(project).mcp is None
    # also for the session that cached the "yes", and for the shell commands
    assert not trust.check_project_trust(_load(project), project)
    assert not trust.check_project_shell_trust("echo hi", [], project)
    assert _run("list").output == "No approved projects\n"


def test_revoke_leaves_other_projects_alone(project, tmp_path):
    other = tmp_path / "other"
    for path in (project, other):
        assert trust._record("sha256:x", approved=True, workspace=path)
    assert _run("revoke", str(other)).exit_code == 0
    assert trust.approved_workspaces() == [str(project)]


def test_revoke_without_an_approval_says_so(project):
    result = _run("revoke", str(project))
    assert result.exit_code == 1
    assert "Nothing is approved" in result.output


def test_revoke_in_an_unapproved_subdirectory_names_the_approved_parent(project):
    sub = project / "sub"
    sub.mkdir()
    assert trust._record("sha256:x", approved=True, workspace=project)
    result = _run("revoke", str(sub))
    assert result.exit_code == 1
    assert f"{project} is approved: revoke that one" in result.output
    assert trust.approved_workspaces() == [str(project)]


def test_revoke_reports_a_failed_save(project, monkeypatch):
    assert trust._record("sha256:x", approved=True, workspace=project)
    monkeypatch.setattr(trust, "_save_db", lambda *args, **kwargs: False)
    result = _run("revoke", str(project))
    assert result.exit_code == 1
    assert "may still be approved" in result.output


def test_revoke_names_a_parent_that_is_still_approved(project):
    sub = project / "sub"
    for path in (project, sub):
        assert trust._record("sha256:x", approved=True, workspace=path)
    result = _run("revoke", str(sub))
    assert result.exit_code == 0
    assert f"{project} is still approved" in result.output
    assert trust.approved_workspaces() == [str(project)]
    assert "still approved" not in _run("revoke", str(project)).output


def test_prompt_names_the_directory_to_revoke(
    tmp_path, monkeypatch: pytest.MonkeyPatch, capsys
):
    # The approval belongs to the repository root, also when started below it.
    root = tmp_path / ("long-name-" * 12) / "my repo"
    (root / "sub").mkdir(parents=True)
    monkeypatch.chdir(root / "sub")
    monkeypatch.setattr("builtins.input", lambda: "n")
    assert not trust._prompt_user(["echo hi"], root)
    quote = '"' if os.name == "nt" else "'"
    command = f"gptme-util trust revoke {quote}{root}{quote}"
    assert command in capsys.readouterr().err
