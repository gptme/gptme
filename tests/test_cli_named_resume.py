"""--name opening an existing conversation is reported, not silent (gptme/gptme#6383)."""

import json
import logging
import os
import subprocess
import sys
from pathlib import Path

import pytest

from gptme.cli.named_resume import warn_named_resume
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


def test_warns_when_workspace_is_gone(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    logdir = tmp_path / "logs" / "conv"
    _write_log(logdir, "hi")
    with caplog.at_level(logging.INFO):
        warn_named_resume(logdir, tmp_path / "gone", prompt_given=False)
    assert "no longer exists" in caplog.text


def _run(tmp_path: Path, *args: str) -> subprocess.CompletedProcess[str]:
    workspace = tmp_path / "ws"
    workspace.mkdir(exist_ok=True)
    env = {
        **os.environ,
        "HOME": str(tmp_path),
        "XDG_DATA_HOME": str(tmp_path / "data"),
        "XDG_CONFIG_HOME": str(tmp_path / "config"),
        "XDG_STATE_HOME": str(tmp_path / "state"),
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
