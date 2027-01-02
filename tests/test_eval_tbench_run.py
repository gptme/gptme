"""Tests for the ``gptme-eval-tbench`` wrapper around ``tb run``."""

import shutil
import subprocess
from unittest.mock import patch

import pytest
from click.testing import CliRunner

from gptme.eval.tbench import INSTALL_COMMANDS
from gptme.eval.tbench.run import main

ARGS = [
    "--model",
    "anthropic/claude-haiku-4-5",
    "--task",
    "hello-world",
    "--task",
    "broken-python",
    "--n-trials",
    "3",
    "--output-dir",
    "out",
    "--verbose",
]


def _tb_command(args: list[str]) -> list[str]:
    """The ``tb`` command that the wrapper runs for ``args``."""
    with (
        patch("gptme.eval.tbench.run.shutil.which", return_value="/usr/bin/tb"),
        patch("gptme.eval.tbench.run.subprocess.run") as run,
    ):
        run.return_value = subprocess.CompletedProcess(args=[], returncode=0)
        result = CliRunner().invoke(main, args)
    assert result.exit_code == 0, result.output
    run.assert_called_once()
    return run.call_args.args[0]


def test_options_are_passed_under_the_names_tb_uses():
    cmd = _tb_command(ARGS)
    assert cmd[:2] == ["tb", "run"]
    options = list(zip(cmd[2::2], cmd[3::2], strict=True))
    assert options == [
        ("--dataset", "terminal-bench-core==0.1.1"),
        ("--agent-import-path", "gptme.eval.tbench.agent:GptmeAgent"),
        ("--model", "anthropic/claude-haiku-4-5"),
        ("--n-attempts", "3"),
        ("--output-path", "out"),
        ("--task-id", "hello-world"),
        ("--task-id", "broken-python"),
        ("--log-level", "debug"),
    ]


def test_missing_tb_prints_the_install_hint():
    with patch("gptme.eval.tbench.run.shutil.which", return_value=None):
        result = CliRunner().invoke(main, ["--task", "hello-world"])
    assert result.exit_code == 1
    for command in INSTALL_COMMANDS:
        assert command in result.output


def test_help_gives_the_same_install_commands():
    result = CliRunner().invoke(main, ["--help"])
    for command in INSTALL_COMMANDS:
        assert command in result.output


@pytest.mark.slow
def test_installed_tb_accepts_the_options():
    """Unknown options are an error even with ``--help``, which starts no run."""
    if shutil.which("tb") is None:
        pytest.skip("terminal-bench is not installed")
    if subprocess.run(["tb", "--help"], capture_output=True, check=False).returncode:
        pytest.skip("the installed terminal-bench does not start")
    result = subprocess.run(
        [*_tb_command(ARGS), "--help"], capture_output=True, text=True, check=False
    )
    assert result.returncode == 0, result.stdout + result.stderr
