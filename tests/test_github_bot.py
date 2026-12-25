"""Regression tests for scripts/github_bot.py."""

import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace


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
