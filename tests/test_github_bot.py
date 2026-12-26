"""Regression tests for scripts/github_bot.py."""

import importlib.util
import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest


def _load_github_bot_module():
    module_path = Path(__file__).resolve().parents[1] / "scripts" / "github_bot.py"
    spec = importlib.util.spec_from_file_location("test_github_bot_module", module_path)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


github_bot = _load_github_bot_module()


def test_post_resolve_failure_comment_marks_handled_failure(
    monkeypatch, tmp_path: Path
):
    env_file = tmp_path / "github_env"
    monkeypatch.setenv("GITHUB_ENV", str(env_file))

    calls: list[list[str]] = []

    def fake_run_command(
        cmd: list[str],
        check: bool = True,
        capture: bool = False,
        cwd: str | None = None,
    ):
        assert check is True
        assert capture is False
        assert cwd is None
        calls.append(cmd)
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(github_bot, "run_command", fake_run_command)

    github_bot.post_resolve_failure_comment(
        "gptme/gptme",
        2445,
        "The gptme run failed or timed out.",
        token="dummy",
    )

    assert calls == [
        [
            "gh",
            "issue",
            "comment",
            "2445",
            "--repo",
            "gptme/gptme",
            "--body",
            "🤖 **gptme-bot** was unable to resolve this issue. The gptme run failed or timed out.",
        ]
    ]
    assert env_file.read_text(encoding="utf-8") == "GPTME_BOT_HANDLED_FAILURE=1\n"


def test_run_gptme_attaches_the_issue(tmp_path: Path, monkeypatch) -> None:
    from gptme.message import Message
    from gptme.util.context import include_paths

    monkeypatch.delenv("GPTME_AUTO_INCLUDE_PATHS", raising=False)
    monkeypatch.delenv("GPTME_DISABLE_PATH_INCLUDE", raising=False)
    monkeypatch.delenv("GPTME_FRESH", raising=False)
    (tmp_path / "gh-issue.md").write_text("The parser drops the last line.\n")
    commands: list[list[str]] = []

    def run(cmd: list[str], **kwargs):
        commands.append(cmd)
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(github_bot.subprocess, "run", run)
    assert github_bot.run_gptme("Fix it", str(tmp_path), str(tmp_path), "m")

    # gptme joins its prompt arguments like this
    prompt = "\n\n".join(commands[0][commands[0].index("Fix it") :])
    assert "drops the last line" in include_paths(Message("user", prompt)).content


def test_commit_and_push_refuses_default_branch(monkeypatch, tmp_path: Path):
    calls: list[list[str]] = []

    def fake_run_command(
        cmd: list[str],
        check: bool = True,
        capture: bool = False,
        cwd: str | None = None,
    ):
        calls.append(cmd)
        if cmd[:3] == ["git", "symbolic-ref", "--short"]:
            return SimpleNamespace(returncode=0, stdout="origin/master\n")
        return SimpleNamespace(returncode=1, stdout="")

    monkeypatch.setattr(github_bot, "run_command", fake_run_command)

    with pytest.raises(ValueError, match="default"):
        github_bot.commit_and_push(
            repository="gptme/gptme",
            issue_number=123,
            command="fix typo",
            workspace=str(tmp_path),
            branch_name="master",
            model="anthropic/claude-sonnet-4-20250514",
            is_pr=True,
            dry_run=False,
        )

    assert not any(c[:2] == ["git", "push"] for c in calls)


def test_prepare_pr_branch_refuses_fork_pr_on_make_changes(monkeypatch):
    def fake_run_command(
        cmd: list[str],
        check: bool = True,
        capture: bool = False,
        cwd: str | None = None,
    ):
        if cmd[:3] == ["gh", "pr", "view"]:
            return SimpleNamespace(
                returncode=0,
                stdout=json.dumps(
                    {
                        "headRefName": "master",
                        "baseRefName": "master",
                        "isCrossRepository": True,
                    }
                ),
            )
        raise AssertionError(f"Unexpected command: {cmd}")

    monkeypatch.setattr(github_bot, "run_command", fake_run_command)

    with pytest.raises(ValueError, match="fork"):
        github_bot.prepare_pr_branch("gptme/gptme", 42, "make_changes")


def test_prepare_pr_branch_refuses_default_branch_on_same_repo_pr(monkeypatch):
    def fake_run_command(
        cmd: list[str],
        check: bool = True,
        capture: bool = False,
        cwd: str | None = None,
    ):
        if cmd[:3] == ["gh", "pr", "view"]:
            return SimpleNamespace(
                returncode=0,
                stdout=json.dumps(
                    {
                        "headRefName": "master",
                        "baseRefName": "release",
                        "isCrossRepository": False,
                    }
                ),
            )
        if cmd[:3] == ["git", "symbolic-ref", "--short"]:
            return SimpleNamespace(returncode=0, stdout="origin/master\n")
        raise AssertionError(f"Unexpected command: {cmd}")

    monkeypatch.setattr(github_bot, "run_command", fake_run_command)

    with pytest.raises(ValueError, match="default"):
        github_bot.prepare_pr_branch("gptme/gptme", 43, "make_changes")


def test_prepare_pr_branch_stops_on_fetch_failure(monkeypatch):
    def fake_run_command(
        cmd: list[str],
        check: bool = True,
        capture: bool = False,
        cwd: str | None = None,
    ):
        if cmd[:3] == ["gh", "pr", "view"]:
            return SimpleNamespace(
                returncode=0,
                stdout=json.dumps(
                    {
                        "headRefName": "feat/demo",
                        "baseRefName": "master",
                        "isCrossRepository": False,
                    }
                ),
            )
        if cmd[:3] == ["git", "symbolic-ref", "--short"]:
            return SimpleNamespace(returncode=0, stdout="origin/master\n")
        if cmd[:2] == ["git", "fetch"]:
            assert check is True
            raise subprocess.CalledProcessError(128, cmd)
        raise AssertionError(f"Unexpected command: {cmd}")

    monkeypatch.setattr(github_bot, "run_command", fake_run_command)

    with pytest.raises(subprocess.CalledProcessError):
        github_bot.prepare_pr_branch("gptme/gptme", 44, "make_changes")


def test_prepare_pr_branch_valid_same_repo_pr(monkeypatch):
    calls: list[tuple[list[str], bool]] = []

    def fake_run_command(
        cmd: list[str],
        check: bool = True,
        capture: bool = False,
        cwd: str | None = None,
    ):
        calls.append((cmd, check))
        if cmd[:3] == ["gh", "pr", "view"]:
            return SimpleNamespace(
                returncode=0,
                stdout=json.dumps(
                    {
                        "headRefName": "feat/demo",
                        "baseRefName": "master",
                        "isCrossRepository": False,
                    }
                ),
            )
        if cmd[:3] == ["git", "symbolic-ref", "--short"]:
            return SimpleNamespace(returncode=0, stdout="origin/master\n")
        return SimpleNamespace(returncode=0, stdout="")

    monkeypatch.setattr(github_bot, "run_command", fake_run_command)

    branch = github_bot.prepare_pr_branch("gptme/gptme", 45, "make_changes")
    assert branch == "feat/demo"
    assert (["git", "fetch", "origin", "refs/heads/feat/demo"], True) in calls
    assert (["git", "checkout", "-B", "feat/demo", "FETCH_HEAD"], True) in calls


def test_fork_pr_files_stay_out_of_the_workspace(monkeypatch, tmp_path: Path):
    """gptme takes AGENTS.md and gptme.toml of its workspace as instructions."""

    def git(cwd: Path, *args: str) -> str:
        settings = (
            "user.name=t",
            "user.email=t@example.com",
            "core.hooksPath=/dev/null",
        )
        flags = [arg for setting in settings for arg in ("-c", setting)]
        return subprocess.run(
            ["git", *flags, *args], cwd=cwd, check=True, capture_output=True, text=True
        ).stdout

    origin, clone = tmp_path / "origin", tmp_path / "clone"
    origin.mkdir()
    git(origin, "init", "-q", "-b", "master")
    git(origin, "commit", "-q", "--allow-empty", "-m", "base")
    git(tmp_path, "clone", "-q", str(origin), str(clone))
    (origin / "AGENTS.md").write_text("from the fork\n")
    git(origin, "add", "AGENTS.md")
    git(origin, "commit", "-q", "-m", "fork")
    git(origin, "update-ref", "refs/pull/46/head", "HEAD")

    run_command = github_bot.run_command

    def fake_run_command(cmd: list[str], **kwargs):
        if cmd[0] != "gh":
            return run_command(cmd, **kwargs)
        info = {
            "headRefName": "master",
            "baseRefName": "master",
            "isCrossRepository": True,
        }
        return SimpleNamespace(returncode=0, stdout=json.dumps(info))

    monkeypatch.setattr(github_bot, "run_command", fake_run_command)
    monkeypatch.chdir(clone)

    assert github_bot.prepare_pr_branch("gptme/gptme", 46, "answer_question") == ""
    assert not (clone / "AGENTS.md").exists()
    # The fork's version can still be read with git.
    assert git(clone, "show", "FETCH_HEAD:AGENTS.md") == "from the fork\n"
