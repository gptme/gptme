"""After /fork, leaving gptme points at the fork, not at the original."""

import json
import os
import subprocess
import sys
from pathlib import Path

# ``gptme.chat`` is also a function, so the module has to be imported by name.
FAILING_MODEL_CALL = """
import importlib

def fail(*args, **kwargs):
    raise RuntimeError("provider is down")

importlib.import_module("gptme.chat").step = fail
importlib.import_module("gptme.cli.main").main()
"""


def _run(tmp_path: Path, *args: str) -> subprocess.CompletedProcess[str]:
    """Run Python away from the user's own configuration and conversations."""
    env = {
        **os.environ,
        "HOME": str(tmp_path),
        "XDG_CONFIG_HOME": str(tmp_path / "config"),
        "XDG_DATA_HOME": str(tmp_path / "data"),
        "XDG_STATE_HOME": str(tmp_path / "state"),
        "GPTME_LOGS_HOME": str(tmp_path / "logs"),
        "OPENAI_API_KEY": "unused",
        "MODEL": "openai/gpt-4o-mini",
    }
    return subprocess.run(
        [sys.executable, *args],
        cwd=tmp_path,
        env=env,
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=60,
        check=False,
    )


def test_goodbye_names_the_fork(tmp_path: Path):
    result = _run(tmp_path, "-m", "gptme", "--name", "orig", "-n", "/fork copy")
    assert result.returncode == 0, result.stderr
    assert "Forked conversation to" in result.stdout
    assert "resume with: gptme --name copy)" in result.stdout


def test_fatal_error_after_fork_is_saved_in_the_fork(tmp_path: Path):
    result = _run(
        tmp_path,
        *("-c", FAILING_MODEL_CALL),
        *("--name", "orig", "-n", "/fork copy", "-", "hello"),
    )
    assert result.returncode != 0

    def errors(name: str) -> int:
        log = tmp_path / "logs" / name / "conversation.jsonl"
        contents = [
            json.loads(line)["content"]
            for line in log.read_text(encoding="utf-8").splitlines()
        ]
        return sum("provider is down" in content for content in contents)

    assert errors("copy") == 1
    assert errors("orig") == 0
