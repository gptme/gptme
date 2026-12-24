"""scripts/smoke_first_tool_call.sh must pass on a working gptme and fail on one
that starts, prints the prompt and exits 0 without running the tools."""

import os
import subprocess
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).parent.parent / "scripts" / "smoke_first_tool_call.sh"

pytestmark = pytest.mark.skipif(
    sys.platform == "win32", reason="puts a POSIX gptme wrapper on PATH"
)


def run_smoke(tmp_path: Path, gptme_body: str) -> subprocess.CompletedProcess[str]:
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir(exist_ok=True)
    wrapper = bin_dir / "gptme"
    wrapper.write_text(f"#!/bin/sh\n{gptme_body}\n")
    wrapper.chmod(0o755)
    return subprocess.run(
        ["bash", str(SCRIPT)],
        env={**os.environ, "PATH": f"{bin_dir}{os.pathsep}{os.environ['PATH']}"},
        check=False,
        capture_output=True,
        text=True,
        timeout=120,
    )


def test_passes_when_the_tools_run(tmp_path: Path, monkeypatch):
    outside = tmp_path / "outside"
    for name in ("XDG_CONFIG_HOME", "XDG_DATA_HOME", "XDG_STATE_HOME"):
        monkeypatch.setenv(name, str(outside / name))
    monkeypatch.setenv("GPTME_LOGS_HOME", str(outside / "logs"))

    result = run_smoke(tmp_path, f'exec "{sys.executable}" -m gptme "$@"')
    assert result.returncode == 0, result.stdout + result.stderr
    assert "OK: save and shell ran" in result.stdout
    assert not outside.exists(), "the run used the caller's own directories"


@pytest.mark.parametrize(
    ("body", "reason"),
    [
        # Repeats the prompt, as a model reply without tool execution would.
        ('printf "%s\\n" "$@"', "save tool did not write"),
        # What streaming does: only the first tool block runs.
        ('printf "%s\\n" "$@"; echo saved > hello.txt', "shell tool did not run"),
        ("echo x > hello.txt; echo x > result.txt", "expected 'saved-"),
        ('[ "$1" = --version ] || exit 3', "exited with an error"),
    ],
)
def test_fails_when_the_tools_did_not_run(tmp_path: Path, body: str, reason: str):
    result = run_smoke(tmp_path, body)
    assert result.returncode != 0
    assert reason in result.stderr


@pytest.mark.parametrize("works", [True, False])
def test_failed_cleanup_does_not_change_the_result(tmp_path: Path, works: bool):
    (tmp_path / "bin").mkdir()
    rm = tmp_path / "bin" / "rm"
    rm.write_text("#!/bin/sh\nexit 1\n")
    rm.chmod(0o755)
    body = f'exec "{sys.executable}" -m gptme "$@"' if works else "true"
    result = run_smoke(tmp_path, body)
    assert (result.returncode == 0) == works, result.stdout + result.stderr
