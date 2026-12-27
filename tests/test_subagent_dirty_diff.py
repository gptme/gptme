"""context_window=0 children do not get the dirty-tree diff (gptme/gptme#6641)."""

import subprocess
from importlib import import_module
from pathlib import Path

import pytest

from gptme.hooks import dirty_diff
from gptme.message import Message
from gptme.tools.subagent import execution


@pytest.fixture
def dirty_repo(tmp_path: Path) -> Path:
    repo = tmp_path / "repo"
    repo.mkdir()

    def git(*args: str) -> None:
        subprocess.run(["git", *args], cwd=repo, check=True, capture_output=True)

    git("init", "-q", "-b", "test-branch")
    git("config", "user.email", "bob@superuserlabs.org")
    git("config", "user.name", "Test")
    git("config", "commit.gpgsign", "false")
    (repo / "file.txt").write_text("original\n")
    git("add", "file.txt")
    git("commit", "-q", "-m", "initial")
    (repo / "file.txt").write_text("changed\n")
    return repo


@pytest.fixture
def requests(monkeypatch) -> list[list[Message]]:
    """Capture each LLM request of the child, answering with plain text."""
    captured: list[list[Message]] = []

    def reply(messages, *args, **kwargs):
        captured.append(list(messages))
        return Message("assistant", "done")

    chat_module = import_module("gptme.chat")
    monkeypatch.setattr(chat_module, "reply", reply)
    # Auto-naming would call the provider from a background thread.
    monkeypatch.setattr(chat_module, "maybe_start_auto_naming", lambda *a, **k: None)
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    return captured


def _has_diff(messages: list[Message]) -> bool:
    return any(dirty_diff._INJECT_SENTINEL in m.content for m in messages)


@pytest.fixture
def git_calls(monkeypatch) -> list[tuple[str, ...]]:
    """Record the git commands the hook runs."""
    calls: list[tuple[str, ...]] = []
    capture = dirty_diff._git_capture_bounded

    def spy(workspace, *args, **kwargs):
        calls.append(args)
        return capture(workspace, *args, **kwargs)

    monkeypatch.setattr(dirty_diff, "_git_capture_bounded", spy)
    return calls


@pytest.mark.timeout(60)
@pytest.mark.parametrize(
    ("profile", "expect_diff"),
    [("explorer", False), ("verifier", False), ("developer", True)],
)
def test_child_first_request(
    tmp_path, dirty_repo, requests, git_calls, profile: str, expect_diff: bool
):
    context_window = execution._lean_context_window(profile, None, "full")

    def run(prompt: str, resume: bool) -> None:
        execution._create_subagent_thread(
            prompt,
            tmp_path / "log",
            "openai/gpt-4o-mini",
            "full",
            None,
            dirty_repo,
            profile_name=profile,
            context_window=context_window,
            resume=resume,
            parent_allow_hosts=None,
        )

    run("look around", resume=False)
    assert _has_diff(requests[0]) is expect_diff

    # subagent_continue rebuilds no startup context: the log has to remember.
    first_run = len(requests)
    run("look again", resume=True)
    assert _has_diff(requests[first_run]) is expect_diff
    # Lean children must not pay for git either, on spawn or resume.
    assert bool(git_calls) is expect_diff


@pytest.mark.timeout(60)
@pytest.mark.parametrize("no_workspace", [True, False])
def test_cli_no_workspace(
    tmp_path, dirty_repo, requests, monkeypatch, no_workspace: bool
):
    """Subprocess-mode children get context_window=0 as ``--no-workspace``."""
    from click.testing import CliRunner

    from gptme.cli.main import main

    monkeypatch.chdir(dirty_repo)
    args = ["-n", "--no-confirm", "--model", "openai/gpt-4o-mini"]
    if no_workspace:
        args.append("--no-workspace")
    result = CliRunner().invoke(main, [*args, "look around"])

    assert requests, result.output
    assert _has_diff(requests[0]) is not no_workspace
