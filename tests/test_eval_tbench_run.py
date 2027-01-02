"""Tests for the ``gptme-eval-tbench`` wrapper around ``tb run``."""

import ast
import importlib.metadata
import subprocess
from unittest.mock import patch

import pytest
from click.testing import CliRunner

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
    assert "pip install 'gptme[eval]'" in result.output


def _flags_of_tb_run() -> set[str]:
    """The options of ``tb run`` in the installed terminal-bench.

    Read from its source, because ``tb`` itself doesn't start with the litellm and
    mcp versions in our lock file (#8372).
    """
    try:
        files = importlib.metadata.files("terminal-bench") or []
    except importlib.metadata.PackageNotFoundError:
        pytest.skip("terminal-bench is not installed")
    [runs] = [f for f in files if f.as_posix() == "terminal_bench/cli/tb/runs.py"]
    [create] = [
        node
        for node in ast.parse(runs.read_text(encoding="utf-8")).body
        if isinstance(node, ast.FunctionDef) and node.name == "create"
    ]
    flags: set[str] = set()
    for param in create.args.args:
        assert param.annotation
        # Option("-m", "--model", ...): names given there replace the parameter's own.
        named = {
            name
            for call in ast.walk(param.annotation)
            if isinstance(call, ast.Call)
            for arg in call.args
            if isinstance(arg, ast.Constant) and isinstance(arg.value, str)
            for name in arg.value.split("/")
        }
        flags |= named or {"--" + param.arg.replace("_", "-")}
    return flags


def test_installed_tb_has_the_options():
    flags = _flags_of_tb_run()
    passed = set(_tb_command(ARGS)[2::2])
    assert passed <= flags, f"tb run has no {sorted(passed - flags)}"
