import importlib.util
import random
import shutil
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
    ],
)
def test_runs_the_command_with_the_setting(tmp_path, command, setting, expected):
    box = script.make_box(tmp_path)
    assert script.prints_secret(command, setting, box, "bash") is expected


def test_same_seed_gives_the_same_commands():
    def commands():
        rng = random.Random(5)
        return [script.random_command(rng, ["grep", "rg", "cat"]) for _ in range(50)]

    assert commands() == commands()
    assert len(set(commands())) > 40
