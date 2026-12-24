"""Tests for scripts/ci_affected_tests.py (PR test selection, gptme/gptme#7033)."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

_SCRIPTS = Path(__file__).resolve().parent.parent / "scripts"
sys.path.insert(0, str(_SCRIPTS))
_SPEC = importlib.util.spec_from_file_location(
    "ci_affected_tests", _SCRIPTS / "ci_affected_tests.py"
)
assert _SPEC is not None and _SPEC.loader is not None
cat = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(cat)


def _write(root: Path, rel: str, text: str = "") -> None:
    path = root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)


@pytest.fixture
def repo(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """gptme.a <- gptme.b <- gptme.c; tests at distances 1, 2 and 3 from a."""
    _write(tmp_path, "gptme/__init__.py")
    _write(tmp_path, "gptme/pkg/__init__.py")
    _write(tmp_path, "gptme/pkg/a.py", "X = 1\n")
    _write(tmp_path, "gptme/pkg/b.py", "from . import a\n")
    _write(tmp_path, "gptme/c.py", "from gptme.pkg.b import thing\n")
    _write(tmp_path, "gptme/other.py", "")
    _write(tmp_path, "tests/test_a.py", "from gptme.pkg import a\n")
    _write(tmp_path, "tests/test_b.py", "import gptme.pkg.b\n")
    _write(tmp_path, "tests/test_c.py", "from gptme.c import y\n")
    _write(tmp_path, "tests/test_other.py", "from gptme import other\n")
    _write(
        tmp_path,
        "tests/test_docs.py",
        'LESSONS = ROOT / "docs/lessons"\nWF = "release.yml"\n',
    )
    monkeypatch.chdir(tmp_path)
    return tmp_path


def test_two_import_hops_are_selected_three_are_not(repo: Path) -> None:
    selected, reasons = cat.select(["gptme/pkg/a.py"], repo)
    assert selected == ["tests/test_a.py", "tests/test_b.py"]
    assert "tests/test_b.py: imports gptme.pkg.b, which imports gptme.pkg.a" in reasons


def test_changed_test_file_is_selected(repo: Path) -> None:
    selected, _ = cat.select(["tests/test_other.py"], repo)
    assert selected == ["tests/test_other.py"]


@pytest.mark.parametrize(
    "changed", ["docs/lessons/tools/shell.md", ".github/workflows/release.yml"]
)
def test_tests_naming_a_changed_file_or_its_directory(repo: Path, changed: str) -> None:
    selected, reasons = cat.select([changed], repo)
    assert selected == ["tests/test_docs.py"]
    assert reasons[0].startswith("tests/test_docs.py: names ")


@pytest.mark.parametrize(
    "changed",
    [
        "tests/conftest.py",
        "gptme/tools/conftest.py",
        "pyproject.toml",
        "uv.lock",
        "Makefile",
        ".github/workflows/test.yml",
        "gptme/__init__.py",
        "scripts/ci_shard_tests.py",
    ],
)
def test_changes_that_reach_every_test_run_all(repo: Path, changed: str) -> None:
    selected, reasons = cat.select(["gptme/other.py", changed], repo)
    assert selected is None
    assert changed in reasons[0]


def test_unrelated_change_selects_nothing(repo: Path) -> None:
    assert cat.select(["docs/changelog.rst"], repo)[0] == []


def test_failure_prints_all(
    repo: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def boom(*a: object, **k: object) -> None:
        raise RuntimeError("no base")

    monkeypatch.setattr(cat, "changed_files", boom)
    assert cat.main(["--base", "HEAD^1"]) == 0
    out = capsys.readouterr()
    assert out.out == "ALL\n"
    assert "running all" in out.err


def test_main_prints_paths_and_reasons(
    repo: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert cat.main(["--changed", "gptme/c.py"]) == 0
    out = capsys.readouterr()
    assert out.out == "tests/test_c.py\n"
    assert "tests/test_c.py: imports gptme.c" in out.err
