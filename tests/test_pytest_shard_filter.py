"""Tests for scripts/pytest_shard_filter.py."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _run_pytest(
    cwd: Path,
    args: list[str],
    *,
    extra_env: dict[str, str] | None = None,
) -> subprocess.CompletedProcess[str]:
    env = {**os.environ, "PYTEST_ADDOPTS": ""}
    existing = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{ROOT}{os.pathsep}{existing}" if existing else str(ROOT)
    if extra_env:
        env.update(extra_env)
    return subprocess.run(
        [sys.executable, "-m", "pytest", *args],
        cwd=cwd,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )


def _create_mini_repo(tmp_path: Path) -> Path:
    (tmp_path / "tests").mkdir()
    (tmp_path / "tests" / "conftest.py").write_text(
        "import pytest\n\n@pytest.fixture\ndef marker_value():\n    return 'from-conftest'\n",
        encoding="utf-8",
    )
    (tmp_path / "tests" / "test_alpha.py").write_text(
        "def test_a(marker_value):\n    assert marker_value == 'from-conftest'\n",
        encoding="utf-8",
    )
    (tmp_path / "tests" / "test_beta.py").write_text(
        "def test_b():\n    assert True\n",
        encoding="utf-8",
    )
    (tmp_path / "pkg" / "sub").mkdir(parents=True)
    (tmp_path / "pkg" / "sub" / "test_nested.py").write_text(
        "def test_nested():\n    assert True\n",
        encoding="utf-8",
    )
    # Unrelated directory with a syntax-broken file: pruning must skip it cleanly.
    (tmp_path / "pkg" / "ignored").mkdir(parents=True)
    (tmp_path / "pkg" / "ignored" / "test_broken.py").write_text(
        "def broken(:\n",
        encoding="utf-8",
    )
    return tmp_path


def test_shard_filter_collects_exact_listed_files_and_prunes_dirs(
    tmp_path: Path,
) -> None:
    repo = _create_mini_repo(tmp_path)
    shard_file = repo / "shard.txt"
    shard_file.write_text(
        "tests/test_alpha.py\npkg/sub/test_nested.py\n",
        encoding="utf-8",
    )

    res = _run_pytest(
        repo,
        [
            "-p",
            "scripts.pytest_shard_filter",
            f"--shard-file={shard_file}",
            "-q",
            "--no-cov",
            "tests",
            "pkg",
        ],
    )
    assert res.returncode == 0, res.stdout + res.stderr
    assert "2 passed" in res.stdout


def test_shard_filter_works_with_xdist(tmp_path: Path) -> None:
    repo = _create_mini_repo(tmp_path)
    shard_file = repo / "shard.txt"
    shard_file.write_text(
        "tests/test_alpha.py\ntests/test_beta.py\npkg/sub/test_nested.py\n",
        encoding="utf-8",
    )

    res = _run_pytest(
        repo,
        [
            "-p",
            "scripts.pytest_shard_filter",
            f"--shard-file={shard_file}",
            "-n",
            "2",
            "-q",
            "--no-cov",
            "tests",
            "pkg",
        ],
    )
    assert res.returncode == 0, res.stdout + res.stderr
    assert "3 passed" in res.stdout


def test_shard_filter_fails_closed_on_missing_entry(tmp_path: Path) -> None:
    repo = _create_mini_repo(tmp_path)
    shard_file = repo / "shard.txt"
    shard_file.write_text("tests/test_does_not_exist.py\n", encoding="utf-8")

    res = _run_pytest(
        repo,
        [
            "-p",
            "scripts.pytest_shard_filter",
            f"--shard-file={shard_file}",
            "--collect-only",
            "tests",
        ],
    )
    assert res.returncode == 4
    assert "does not exist" in res.stderr


def test_shard_filter_fails_closed_on_empty_or_missing_file(tmp_path: Path) -> None:
    repo = _create_mini_repo(tmp_path)
    empty = repo / "empty.txt"
    empty.write_text("# comment only\n\n", encoding="utf-8")

    res_empty = _run_pytest(
        repo,
        [
            "-p",
            "scripts.pytest_shard_filter",
            f"--shard-file={empty}",
            "--collect-only",
            "tests",
        ],
    )
    assert res_empty.returncode == 4
    assert "contains no test files" in res_empty.stderr

    res_missing = _run_pytest(
        repo,
        [
            "-p",
            "scripts.pytest_shard_filter",
            f"--shard-file={repo / 'nope.txt'}",
            "--collect-only",
            "tests",
        ],
    )
    assert res_missing.returncode == 4
    assert "not found" in res_missing.stderr


def test_shard_filter_fails_closed_on_a_file_it_never_reaches(tmp_path: Path) -> None:
    repo = _create_mini_repo(tmp_path)
    (repo / "tests" / "helper.py").write_text("def test_x(): pass\n", encoding="utf-8")
    (repo / "tests" / "test_skips_itself.py").write_text(
        "import pytest\n\npytest.importorskip('no_such_module')\n", encoding="utf-8"
    )
    shard_file = repo / "shard.txt"
    args = ["-p", "scripts.pytest_shard_filter", f"--shard-file={shard_file}"]
    args += ["-q", "--no-cov", "tests"]
    listed = "tests/test_alpha.py\ntests/test_skips_itself.py\n"

    shard_file.write_text(listed, encoding="utf-8")
    res = _run_pytest(repo, args)
    assert res.returncode == 0, res.stdout + res.stderr

    # Outside the roots, and a name that pytest doesn't collect from a directory.
    for unreached in ("pkg/sub/test_nested.py", "tests/helper.py"):
        shard_file.write_text(f"{listed}{unreached}\n", encoding="utf-8")
        for workers in ([], ["-n", "2"]):
            res = _run_pytest(repo, [*args, *workers])
            assert res.returncode == 4, res.stdout + res.stderr
            assert "were not collected" in res.stdout + res.stderr
            assert Path(unreached).name in res.stdout + res.stderr


def test_make_test_dry_run_with_shard_file() -> None:
    env = {
        k: v
        for k, v in os.environ.items()
        if k
        not in {
            "MAKEFLAGS",
            "MFLAGS",
            "MAKEOVERRIDES",
            "PYTEST_SHARD_FILE",
            "PYTEST_TARGETS",
        }
    }
    plain = subprocess.run(
        ["make", "--dry-run", "test"],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    assert "pytest_shard_filter" not in plain.stdout

    sharded = subprocess.run(
        ["make", "--dry-run", "test", "PYTEST_SHARD_FILE=shard-files.txt"],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    assert (
        "-p scripts.pytest_shard_filter --shard-file=shard-files.txt" in sharded.stdout
    )
    # Every process started by a test would inherit it.
    assert "PYTHONPATH" not in sharded.stdout
