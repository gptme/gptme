"""Tests for the script that installs gptme in a Terminal-Bench container."""

import shutil
import subprocess
from pathlib import Path

import pytest

import gptme.eval.tbench

SETUP = Path(gptme.eval.tbench.__file__).parent / "setup.sh"


@pytest.mark.skipif(shutil.which("bash") is None, reason="needs bash")
def test_failed_install_is_reported_and_leaves_the_shell_usable(tmp_path):
    """Run it the way terminal-bench does, with a download that fails."""
    bash = shutil.which("bash")
    assert bash
    # Only these commands are on PATH, so nothing on this machine is changed.
    (tmp_path / "bash").symlink_to(bash)
    for name, code in {"apt-get": 1, "python3": 0, "ln": 0, "gptme": 0}.items():
        stub = tmp_path / name
        stub.write_text(f"#!{bash}\nexit {code}\n")
        stub.chmod(0o755)

    script = (
        f"source '{SETUP}' || echo 'INSTALL_FAIL_STATUS'\n"
        "apt-get\n"  # a command that fails afterwards must not end the shell
        "echo 'still here'\n"
    )
    result = subprocess.run(
        [bash, "--noprofile", "--norc"],
        input=script,
        env={"PATH": str(tmp_path)},
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )
    assert result.stdout.splitlines() == ["INSTALL_FAIL_STATUS", "still here"]
