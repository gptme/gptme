"""After /fork, leaving gptme points at the fork, not at the original."""

import importlib
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

import gptme.cli.main as cli


def test_goodbye_names_the_fork(tmp_path: Path):
    env = {
        **os.environ,
        "HOME": str(tmp_path),
        "XDG_CONFIG_HOME": str(tmp_path / "config"),
        "XDG_DATA_HOME": str(tmp_path / "data"),
        "XDG_STATE_HOME": str(tmp_path / "state"),
        "OPENAI_API_KEY": "unused",
        "MODEL": "openai/gpt-4o-mini",
    }
    env.pop("GPTME_LOGS_HOME", None)
    result = subprocess.run(
        [sys.executable, "-m", "gptme", "--name", "orig", "-n", "/fork copy"],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=60,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert "Forked conversation to" in result.stdout
    assert "resume with: gptme --name copy)" in result.stdout


def test_fatal_error_after_fork_is_saved_in_the_fork(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    from click.testing import CliRunner

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("MODEL", "openai/gpt-4o-mini")
    monkeypatch.setenv("OPENAI_API_KEY", "unused")
    monkeypatch.setenv("GPTME_LOGS_HOME", str(tmp_path / "logs"))
    monkeypatch.setattr(cli.atexit, "register", lambda handler: handler)

    def fail(*args, **kwargs):
        raise RuntimeError("provider is down")

    # ``gptme.chat`` is also a function, so a dotted path would find that.
    monkeypatch.setattr(importlib.import_module("gptme.chat"), "step", fail)
    result = CliRunner().invoke(
        cli.main, ["--name", "orig", "-n", "/fork copy", "-", "hello"]
    )
    assert result.exit_code != 0

    def errors(name: str) -> int:
        log = tmp_path / "logs" / name / "conversation.jsonl"
        contents = [json.loads(line)["content"] for line in log.open(encoding="utf-8")]
        return sum("provider is down" in content for content in contents)

    assert errors("copy") == 1
    assert errors("orig") == 0
