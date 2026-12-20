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


@pytest.mark.slow
@pytest.mark.skipif(sys.platform == "win32", reason="POSIX closed file descriptors")
@pytest.mark.parametrize("flag", ["--help", "-h", "--version"])
@pytest.mark.parametrize("close_stderr", [False, True])
def test_info_flags_with_closed_stdout(
    tmp_path: Path, flag: str, close_stderr: bool
) -> None:
    # Close descriptors before exec: Python then initializes sys.stdout as None.
    launcher = (
        "import os, sys; os.close(1); "
        + ("os.close(2); " if close_stderr else "")
        + "os.execv(sys.executable, [sys.executable, '-m', 'gptme.acp', sys.argv[1]])"
    )
    process = subprocess.run(
        [sys.executable, "-c", launcher, flag],
        cwd=tmp_path,
        stdin=subprocess.DEVNULL,
        capture_output=True,
        check=False,
        text=True,
        timeout=10,
    )
    assert process.returncode == 0, process.stderr
    assert process.stdout == ""
    if close_stderr:
        assert process.stderr == ""
    else:
        expected = (
            f"gptme-acp (gptme {importlib.metadata.version('gptme')})\n"
            if flag == "--version"
            else "usage: gptme-acp"
        )
        assert process.stderr.startswith(expected)
        assert "Traceback" not in process.stderr


@pytest.mark.parametrize("flag", ["--help", "-h", "--version"])
def test_main_info_flags_skip_transport_capture(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], flag: str
) -> None:
    from gptme.acp import __main__ as cli

    def unexpected_capture() -> None:
        pytest.fail("Informational flags must not capture the JSON-RPC transport")

    monkeypatch.setattr(sys, "argv", ["gptme-acp", flag])
    monkeypatch.setattr(cli, "capture_stdio_transport", unexpected_capture)
    assert cli.main() == 0
    captured = capsys.readouterr()
    assert captured.out.startswith(
        "gptme-acp (gptme " if flag == "--version" else "usage: gptme-acp"
    )
    assert captured.err == ""


@pytest.mark.parametrize("installed", [True, False])
def test_version_handler_with_optional_package_metadata(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], installed: bool
) -> None:
    from gptme.acp.__main__ import _handle_info_flags

    def version(distribution: str) -> str:
        assert distribution == "gptme"
        if not installed:
            raise importlib.metadata.PackageNotFoundError(distribution)
        return "1.2.3"

    monkeypatch.setattr(importlib.metadata, "version", version)
    assert _handle_info_flags(["--version"]) == 0
    captured = capsys.readouterr()
    expected = "1.2.3" if installed else "unknown"
    assert captured.out == f"gptme-acp (gptme {expected})\n"
    assert captured.err == ""


def test_info_flag_handler_preserves_unknown_arguments() -> None:
    from gptme.acp.__main__ import _handle_info_flags

    assert _handle_info_flags([]) is None
    assert _handle_info_flags(["--stdio", "--foo"]) is None
