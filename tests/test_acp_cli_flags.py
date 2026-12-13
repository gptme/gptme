"""ACP informational flags must exit before capturing the JSON-RPC transport."""

import importlib.metadata
import subprocess
import sys
from pathlib import Path

import pytest

pytest.importorskip("acp")


@pytest.mark.slow
@pytest.mark.parametrize("entrypoint", ["module", "console"])
@pytest.mark.parametrize("stdin", [subprocess.DEVNULL, subprocess.PIPE])
@pytest.mark.parametrize("flag", ["--help", "-h", "--version"])
def test_info_flags_exit_without_starting_agent(
    entrypoint: str, stdin: int, flag: str
) -> None:
    command = (
        [sys.executable, "-m", "gptme.acp"]
        if entrypoint == "module"
        else [str(Path(sys.executable).with_name("gptme-acp"))]
    )
    with subprocess.Popen(
        [*command, flag],
        stdin=stdin,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    ) as process:
        try:
            # Keep PIPE stdin open: help must not wait for JSON-RPC input or EOF.
            process.wait(timeout=10)
            stdout, stderr = process.communicate(timeout=5)
        finally:
            if process.poll() is None:
                process.kill()
                process.communicate()

    assert process.returncode == 0, stderr
    assert "Starting gptme ACP agent" not in stderr
    if flag == "--version":
        version = importlib.metadata.version("gptme")
        assert stdout == f"gptme-acp (gptme {version})\n"
    else:
        assert "usage: gptme-acp" in stdout
        assert "GPTME_LOG_LEVEL" in stdout
        assert "GPTME_ACP_LOG_PROTOCOL" in stdout


def test_info_flag_handler_preserves_unknown_arguments() -> None:
    from gptme.acp.__main__ import _handle_info_flags

    assert _handle_info_flags([]) is None
    assert _handle_info_flags(["--stdio", "--foo"]) is None
