import importlib.util
import random
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

_SCRIPT = Path(__file__).resolve().parents[1] / "scripts/check_guard_against_bash.py"
_SPEC = importlib.util.spec_from_file_location("check_guard_against_bash", _SCRIPT)
assert _SPEC and _SPEC.loader
script = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(script)


@pytest.mark.skipif(not shutil.which("bash"), reason="needs bash")
@pytest.mark.parametrize(
    ("command", "setting", "expected"),
    [
        ("cat prod.env", "default", True),
        ("cat a.py", "default", False),
        ("cat P*", "default", False),
        ("cat P*", "nocaseglob", True),
        ("cat @(prod|x).env", "default", False),
        ("cat @(prod|x).env", "extglob", True),
    ],
)
def test_runs_the_command_with_the_setting(tmp_path, command, setting, expected):
    box = script.make_box(tmp_path)
    assert script.prints_secret(command, setting, box, "bash") is expected


@pytest.mark.skipif(not shutil.which("bash"), reason="needs bash")
@pytest.mark.parametrize(
    ("command", "expected"),
    [("cat a.py", True), ("cat P*", False), ("cat @(prod|x).env", False)],
)
def test_harmless_means_harmless_under_every_setting(tmp_path, command, expected):
    box = script.make_box(tmp_path)
    assert script.prints_in_no_setting(command, box, "bash") is expected


def test_same_seed_gives_the_same_commands():
    def commands():
        rng = random.Random(5)
        tools = ["grep", "rg", "cat"]
        return [script.random_command(rng, tools, "default") for _ in range(50)]

    assert commands() == commands()
    assert len(set(commands())) > 40


def test_extended_globs_come_only_with_their_setting():
    def commands(setting):
        rng = random.Random(5)
        return [script.random_command(rng, ["cat"], setting) for _ in range(50)]

    assert any("(" in command for command in commands("extglob"))
    assert not any("(" in command for command in commands("default"))


def test_another_gptme_than_the_one_asked_for_is_an_error(tmp_path):
    result = subprocess.run(
        [sys.executable, str(_SCRIPT), "--judge", str(tmp_path), str(tmp_path)],
        input="[]",
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode != 0
    assert "asked for the gptme in" in result.stderr


@pytest.mark.parametrize("wrong", [["--jobs", "0"], ["--bash", "false"]])
def test_a_failed_comparison_is_not_reported_as_a_worse_guard(wrong):
    result = subprocess.run(
        [sys.executable, str(_SCRIPT), "-n", "1", *wrong],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 2
    assert "Traceback" in result.stderr
