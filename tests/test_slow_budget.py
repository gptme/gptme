"""Tests for the unmarked-slow-test report in ``tests/slow_budget.py`` (#5622)."""

import os
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest
import slow_budget

TESTS_DIR = Path(__file__).parent

SAMPLE_TESTS = textwrap.dedent(
    """
    import time

    import pytest


    def test_fast():
        pass


    def test_unmarked_slow():
        time.sleep(0.3)


    @pytest.mark.slow
    def test_marked_slow():
        time.sleep(0.3)
    """
)


def _run(tmp_path: Path, budget: str | None) -> subprocess.CompletedProcess:
    (tmp_path / "test_sample.py").write_text(SAMPLE_TESTS)
    (tmp_path / "pytest.ini").write_text("[pytest]\nmarkers =\n    slow: slow test\n")
    env = {**os.environ, "PYTHONPATH": str(TESTS_DIR)}
    env.pop("GPTME_UNMARKED_SLOW_SECONDS", None)
    if budget is not None:
        env["GPTME_UNMARKED_SLOW_SECONDS"] = budget
    return subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "test_sample.py",
            "-p",
            "slow_budget",
            "-p",
            "no:cacheprovider",
            "-p",
            "no:xdist",
            "-p",
            "no:randomly",
            "-q",
        ],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
        env=env,
    )


@pytest.mark.slow  # spawns a pytest subprocess
def test_lists_only_unmarked_tests_over_budget(tmp_path):
    result = _run(tmp_path, "0.2")
    assert result.returncode == 0, result.stdout + result.stderr
    assert "tests over 0.2s not marked slow" in result.stdout
    assert "test_sample.py::test_unmarked_slow" in result.stdout
    assert "test_marked_slow" not in result.stdout
    assert "test_fast" not in result.stdout
    assert "1 test(s) without @pytest.mark.slow" in result.stdout


@pytest.mark.slow  # spawns a pytest subprocess
def test_report_is_off_without_budget(tmp_path):
    result = _run(tmp_path, None)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "not marked slow" not in result.stdout


@pytest.mark.parametrize(
    ("raw", "expected"),
    [(None, 0.0), ("", 0.0), ("0", 0.0), ("-1", 0.0), ("nope", 0.0), ("1.5", 1.5)],
)
def test_threshold_parsing(monkeypatch, raw, expected):
    if raw is None:
        monkeypatch.delenv(slow_budget.ENV_VAR, raising=False)
    else:
        monkeypatch.setenv(slow_budget.ENV_VAR, raw)
    assert slow_budget.threshold() == expected
