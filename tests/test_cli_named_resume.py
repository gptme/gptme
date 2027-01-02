"""--name opening an existing conversation is reported, not silent (gptme/gptme#6383)."""

import json
import logging
import os
import subprocess
import sys
from pathlib import Path

import click
import pytest

from gptme.cli.named_resume import ensure_new_conversation, warn_named_resume
from gptme.tools import init_tools


def _write_log(logdir: Path, assistant_content: str) -> None:
    logdir.mkdir(parents=True)
    rows = [
        {"role": "user", "content": "make a file", "timestamp": "2026-01-01T00:00:00"},
        {
            "role": "assistant",
            "content": assistant_content,
            "timestamp": "2026-01-01T00:00:01",
        },
    ]
    (logdir / "conversation.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in rows)
    )


@pytest.mark.parametrize("present", [False, True], ids=["missing", "present"])
def test_warns_when_saved_file_is_missing(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, present: bool
) -> None:
    init_tools(["save"])
    workspace = tmp_path / "ws"
    workspace.mkdir()
    if present:
        (workspace / "hello.py").write_text("print(1)\n")
    logdir = tmp_path / "logs" / "conv"
    _write_log(logdir, "Saving it.\n```save hello.py\nprint(1)\n```\n")

    with caplog.at_level(logging.INFO):
        warn_named_resume(logdir, workspace, prompt_given=True)

    assert "Resuming existing conversation 'conv' (2 messages" in caplog.text
    assert ("missing from" in caplog.text) is not present
    if not present:
        assert "hello.py" in caplog.text


def test_resume_after_the_workspace_was_moved(tmp_path: Path) -> None:
    """Say how to continue elsewhere, and leave the conversation as it was."""
    env = {
        k: v
        for k, v in os.environ.items()
        if not k.endswith(("MODEL", "TOOL_FORMAT", "TOOL_ALLOWLIST", "AGENT_PROFILE"))
    }
    env["GPTME_LOGS_HOME"] = str(tmp_path / "logs")
    for name in ("HOME", "XDG_CONFIG_HOME", "XDG_DATA_HOME", "XDG_STATE_HOME"):
        env[name] = str(tmp_path / name)

    def run(*args: str) -> subprocess.CompletedProcess[str]:
        cmd = [sys.executable, "-m", "gptme", "-n", "--name", "conv", *args]
        return subprocess.run(
            cmd,
            env=env,
            cwd=tmp_path,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            check=False,
            timeout=120,
        )

    (tmp_path / "old").mkdir()
    first = run("-m", "mock/echo", "--tools", "read", "-w", "old", "hi")
    assert first.returncode == 0, first.stderr
    (tmp_path / "old").rename(tmp_path / "new")
    logdir = tmp_path / "logs" / "conv"
    log = (logdir / "conversation.jsonl").read_text()

    failed = run("-m", "mock/other", "again")
    output = failed.stdout + failed.stderr
    assert failed.returncode == 1
    assert "-w DIR" in output
    assert "Fatal error" not in output
    assert (logdir / "conversation.jsonl").read_text() == log
    assert 'model = "mock/echo"' in (logdir / "config.toml").read_text()

    moved = run("-w", "new", "again")
    assert moved.returncode == 0, moved.stderr


def test_ensure_new_conversation_claims_logdir_atomically(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """--new must not lose the race when the logdir appears after the check."""
    logdir = tmp_path / "logs" / "conv"
    logdir.mkdir(parents=True)
    # Simulate a concurrent run creating the directory between the exists()
    # check and the claim: before the atomic mkdir this was a silent share.
    real_exists = Path.exists
    monkeypatch.setattr(
        Path, "exists", lambda self: False if self == logdir else real_exists(self)
    )
    with pytest.raises(click.UsageError, match="already exists and --new"):
        ensure_new_conversation(logdir, new=True)
    monkeypatch.undo()

    fresh = tmp_path / "logs" / "fresh"
    assert ensure_new_conversation(fresh, new=True) is False
    assert fresh.is_dir()

    # Without --new nothing is claimed or refused, and the caller learns
    # whether it existed so an aborted run only removes what it created.
    assert ensure_new_conversation(logdir, new=False) is True


def test_warn_never_raises_on_missing_transcript(tmp_path: Path) -> None:
    """A logdir without conversation.jsonl is diagnostic input, not a crash."""
    logdir = tmp_path / "logs" / "conv"
    logdir.mkdir(parents=True)
    workspace = tmp_path / "ws"
    workspace.mkdir()
    warn_named_resume(logdir, workspace, prompt_given=True)


def _run(tmp_path: Path, *args: str) -> subprocess.CompletedProcess[str]:
    workspace = tmp_path / "ws"
    workspace.mkdir(exist_ok=True)
    env = {
        **os.environ,
        "HOME": str(tmp_path),
        "XDG_DATA_HOME": str(tmp_path / "data"),
        "XDG_CONFIG_HOME": str(tmp_path / "config"),
        "XDG_STATE_HOME": str(tmp_path / "state"),
        # Inherited from the harness otherwise, which sends these runs into a
        # shared live logdir.
        "GPTME_LOGS_HOME": str(tmp_path / "logs"),
    }
    cmd = ["-n", "-m", "mock/echo", "-w", str(workspace), "--tools", "complete"]
    return subprocess.run(
        [sys.executable, "-m", "gptme", *cmd, "--name", "named-run", *args, "hi"],
        env=env,
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        check=False,
        timeout=60,
    )


def test_cli_reports_resume_and_new_refuses(tmp_path: Path) -> None:
    first = _run(tmp_path)
    assert first.returncode == 0, first.stderr
    assert "Resuming existing conversation" not in first.stderr

    second = _run(tmp_path)
    assert second.returncode == 0, second.stderr
    assert "Resuming existing conversation 'named-run'" in second.stderr

    refused = _run(tmp_path, "--new")
    assert refused.returncode == 2, refused.stderr
    assert "already exists and --new was given" in refused.stderr

    fresh = _run(tmp_path, "--new", "--name", "other-run")
    assert fresh.returncode == 0, fresh.stderr

    # --new must not be silently overridden by an inherited --resume.
    both = _run(tmp_path, "--resume", "--new")
    assert both.returncode == 2, both.stderr
    assert "--new cannot be combined with --resume" in both.stderr


def test_cli_survives_logdir_without_transcript(tmp_path: Path) -> None:
    """The resume notice must not abort a conversation that would still open."""
    first = _run(tmp_path)
    assert first.returncode == 0, first.stderr

    logdir = tmp_path / "logs" / "named-run"
    assert logdir.is_dir(), sorted(tmp_path.rglob("named-run"))
    for path in logdir.rglob("*.jsonl"):
        path.unlink()

    second = _run(tmp_path)
    assert second.returncode == 0, second.stderr
    assert "Traceback" not in second.stderr
