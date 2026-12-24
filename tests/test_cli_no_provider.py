"""What a new user sees when gptme runs before any provider is set up."""

import os
import subprocess
import sys
from pathlib import Path


def run_without_provider(tmp_path: Path, *args: str) -> subprocess.CompletedProcess:
    # A bare environment: the developer's own keys and config must not leak in.
    home = tmp_path / "home"
    home.mkdir()
    env = {
        key: os.environ[key]
        for key in ("PATH", "SYSTEMROOT", "PYTHONPATH", "TEMP", "TMP")
        if key in os.environ
    }
    env |= {"HOME": str(home), "USERPROFILE": str(home), "PYTHONUTF8": "1"}
    return subprocess.run(
        [sys.executable, "-m", "gptme", *args, "hello"],
        cwd=tmp_path,
        env=env,
        check=False,
        stdin=subprocess.DEVNULL,
        capture_output=True,
        encoding="utf-8",
        timeout=120,
    )


def test_missing_provider_prints_setup_steps_not_a_crash(tmp_path: Path):
    result = run_without_provider(tmp_path, "--non-interactive")
    output = result.stdout + result.stderr

    assert result.returncode == 1, output
    assert output.count("No provider configured") == 1
    assert "gptme-onboard" in output
    assert "Fatal error occurred" not in output
    assert "init.py" not in output
    # The prompt was not saved, so there is no conversation to go back to.
    assert "resume with" not in output


def test_missing_provider_keeps_the_traceback_with_verbose(tmp_path: Path):
    result = run_without_provider(tmp_path, "--non-interactive", "--verbose")
    output = result.stdout + result.stderr

    assert result.returncode == 1, output
    assert "Fatal error occurred" in output
    assert "Traceback" in output
