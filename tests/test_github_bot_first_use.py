"""What a first user of the bot action hits (docs/bot.md)."""

import importlib.util
import json
import re
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

_path = Path(__file__).resolve().parents[1] / "scripts" / "github_bot.py"
_spec = importlib.util.spec_from_file_location("github_bot_first_use", _path)
assert _spec is not None and _spec.loader is not None
github_bot = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = github_bot
_spec.loader.exec_module(github_bot)

PROMPT = "Respond with ONLY 'make_changes' or 'respond'. Command: What is this?"


def _jsonl(*messages: tuple[str, str]) -> str:
    return "\n".join(json.dumps({"role": r, "content": c}) for r, c in messages)


@pytest.mark.parametrize(
    ("answer", "expected"),
    [
        ("respond", "respond"),
        ("make_changes", "make_changes"),
        ("<thinking>make_changes or respond?</thinking>\nrespond", "respond"),
        ("<think>\nnot respond\n</think>\n\nmake_changes", "make_changes"),
        ("make_changes (update the corresponding tests)", "make_changes"),
        ("respond\n\nA question, no make_changes needed.", "respond"),
        ("make_changes, not just respond", "make_changes"),
        ("I am not sure", "respond"),
    ],
)
def test_action_type_comes_from_the_reply_not_the_prompt(
    monkeypatch, answer: str, expected: str
):
    output = _jsonl(("user", PROMPT), ("assistant", answer))
    monkeypatch.setattr(
        github_bot,
        "run_command",
        lambda *_a, **_k: SimpleNamespace(stdout=output, returncode=0),
    )

    assert github_bot.determine_action_type("What is this?", "m") == expected


def test_reply_is_posted_from_outside_the_workspace(monkeypatch, tmp_path):
    context_dir = tmp_path / "context"
    workspace = tmp_path / "workspace"
    context_dir.mkdir()
    workspace.mkdir()
    # an earlier version of the bot committed its reply
    stale = workspace / "response.md"
    stale.write_text("old answer")
    posted: list[str] = []

    def fake_gptme(cmd, cwd, **_kwargs):
        assert Path(cwd) == workspace
        path = re.search(r"Write the response to '(.+?)'", cmd[-1])
        assert path is not None
        (Path(cwd) / path[1]).write_text("new answer")
        return SimpleNamespace(returncode=0)

    def fake_run_command(cmd, **_kwargs):
        if cmd[:3] == ["gh", "issue", "comment"]:
            posted.append(
                Path(cmd[cmd.index("--body-file") + 1]).read_text(encoding="utf-8")
            )
        return SimpleNamespace(returncode=0, stdout="")

    monkeypatch.setenv("GITHUB_TOKEN", "x")
    monkeypatch.setenv("GITHUB_REPOSITORY", "o/r")
    monkeypatch.setenv("ALLOWLIST", "maintainer")
    monkeypatch.delenv("GITHUB_EVENT_PATH", raising=False)
    monkeypatch.delenv("DRY_RUN", raising=False)
    monkeypatch.setattr(github_bot.subprocess, "run", fake_gptme)
    monkeypatch.setattr(github_bot, "run_command", fake_run_command)
    monkeypatch.setattr(
        github_bot, "get_context", lambda *_a: {"dir": str(context_dir)}
    )
    monkeypatch.setattr(
        "sys.argv",
        ["bot", "--issue", "1", "--author", "maintainer", "--comment-body"]
        + ["@gptme What is this?", "--workspace", str(workspace)],
    )

    assert github_bot.main() == 0
    assert posted == ["new answer"]
    assert stale.read_text() == "old answer"


def test_failed_pr_create_says_where_the_changes_are(monkeypatch, tmp_path):
    env_file = tmp_path / "github_env"
    monkeypatch.setenv("GITHUB_ENV", str(env_file))
    monkeypatch.delenv("GITHUB_SERVER_URL", raising=False)
    comments: list[str] = []

    def fake_run_command(cmd, check=True, capture=False, cwd=None):
        if cmd[:3] == ["gh", "pr", "create"]:
            return SimpleNamespace(
                returncode=1,
                stdout="",
                stderr="GitHub Actions is not permitted to create or approve pull requests",
            )
        if cmd[:3] == ["gh", "issue", "comment"]:
            comments.append(cmd[-1])
        # `git diff --staged --quiet` exits 1 when there is something to commit
        return SimpleNamespace(returncode=1 if "--quiet" in cmd else 0, stdout="")

    monkeypatch.setattr(github_bot, "run_command", fake_run_command)

    with pytest.raises(SystemExit):
        github_bot.commit_and_push(
            "o/r", 2, "fix", str(tmp_path), "gptme/bot-changes-2-7", "m", is_pr=False
        )

    assert len(comments) == 1
    assert "https://github.com/o/r/compare/gptme/bot-changes-2-7" in comments[0]
    assert "Allow GitHub Actions to create" in comments[0]
    assert "GPTME_BOT_HANDLED_FAILURE=1" in env_file.read_text()


def test_stranger_is_told_why_nothing_ran(monkeypatch):
    comments: list[str] = []
    monkeypatch.setenv("GITHUB_TOKEN", "x")
    monkeypatch.setenv("GITHUB_REPOSITORY", "o/r")
    monkeypatch.setenv("ALLOWLIST", "maintainer")
    monkeypatch.delenv("GITHUB_EVENT_PATH", raising=False)
    monkeypatch.delenv("GITHUB_ENV", raising=False)
    monkeypatch.delenv("DRY_RUN", raising=False)
    monkeypatch.setattr(
        github_bot, "run_command", lambda cmd, **_k: comments.append(cmd[-1])
    )
    monkeypatch.setattr(
        "sys.argv",
        ["bot", "--issue", "1", "--author", "stranger", "--comment-body", "@gptme hi"],
    )

    assert github_bot.main() == 1
    assert len(comments) == 1
    assert "`stranger` is not on this bot's `allowlist`" in comments[0]
