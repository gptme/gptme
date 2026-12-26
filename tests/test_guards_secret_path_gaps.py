"""Everyday credential reads that ``secret-path`` used to let through (gptme#5803)."""

from pathlib import Path

import pytest

from gptme.guards import check


@pytest.fixture
def tree(tmp_path: Path) -> Path:
    (tmp_path / ".env").write_text(
        'FIRST=1\nPRIVATE_KEY="-----BEGIN\nSECOND_SECRET \\"\nTHIRD_SECRET\n-----END"\n'
        "PLAIN=2\nnot a value\n"
    )
    (tmp_path / "config.local.toml").write_text("key = 'v'\n")
    (tmp_path / "app.py").write_text("def foo(): pass\n")
    return tmp_path


@pytest.mark.parametrize(
    "command",
    [
        "cat config.local.toml",
        "head ./config.local.toml",
        "bash -c 'cat .env'",
        'sh -c "head -5 .env"',
        "sudo bash -lc 'cat .env'",
        "bash -c \"sh -c 'cat .env'\"",
        # Lines of a multiline value have no `=` of their own.
        "grep -rn SECOND_SECRET .",
        "grep -rn THIRD_SECRET .",
        "bash -c 'grep -rn SECOND_SECRET .'",
    ],
)
def test_denied(tree: Path, command: str) -> None:
    decision = check(command, cwd=tree, env={})
    assert (decision.action, decision.rule) == ("deny", "secret-path")


@pytest.mark.parametrize(
    "command",
    [
        # A project with a .env can still be searched.
        "grep -rn foo .",
        "grep -rn 'def foo' .",
        "grep -rn 'not a value' .",
        "find . -name '*.py' -exec grep -l foo {} \\;",
        "bash -c 'grep -rn foo .'",
        "bash -c 'cat app.py'",
        "bash script.sh",
        "git add config.local.toml.example",
    ],
)
def test_allowed(tree: Path, command: str) -> None:
    assert check(command, cwd=tree, env={}).action == "allow"


@pytest.mark.parametrize(
    "command",
    [
        "cat /proc/cpuinfo | grep 'model name' | head -1",
        "head -3 /proc/meminfo; cat /proc/loadavg",
        "grep MemAvailable </proc/meminfo",
        "cat /proc/pressure/cpu /proc/pressure/io",
    ],
)
def test_machine_statistics_in_proc_are_not_secret(
    command: str, tmp_path: Path
) -> None:
    assert check(command, cwd=tmp_path, env={}).action == "allow"


@pytest.mark.parametrize(
    "command",
    [
        "cat /proc/self/environ",
        "cat /proc/meminfo /proc/1/environ",
        "cat /proc/{meminfo,self/environ}",
        "cat /proc/meminfo/../self/environ",
        "cat /proc/*",
        "cat /proc/m*",
        "cat /proc/kcore",
        "cd /proc && cat self/environ",
    ],
)
def test_other_proc_files_stay_secret(command: str, tmp_path: Path) -> None:
    assert check(command, cwd=tmp_path, env={}).action == "deny"
