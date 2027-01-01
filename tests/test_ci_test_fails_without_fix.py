"""Tests for scripts/ci_test_fails_without_fix.py (gptme/gptme#8162)."""

from __future__ import annotations

import importlib.util
import subprocess
import sys
from pathlib import Path

import pytest

_SCRIPT = (
    Path(__file__).resolve().parent.parent / "scripts" / "ci_test_fails_without_fix.py"
)
_SPEC = importlib.util.spec_from_file_location("ci_test_fails_without_fix", _SCRIPT)
assert _SPEC is not None and _SPEC.loader is not None
fw = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = fw  # dataclasses look their module up there
_SPEC.loader.exec_module(fw)

BUGGY = "def add(a, b):\n    return a - b\n"
FIXED = "def add(a, b):\n    return a + b\n"
CATCHES = "def test_add():\n    from calc import add\n\n    assert add(2, 2) == 4\n"


def _git(root: Path, *args: str) -> None:
    # No hooks: a developer's global commit hooks must not refuse the test repo.
    cmd = ["git", "-c", "core.hooksPath=/dev/null", *args]
    subprocess.run(cmd, cwd=root, check=True, capture_output=True)


def _write(root: Path, files: dict[str, str | None]) -> None:
    for rel, text in files.items():
        path = root / rel
        if text is None:
            path.unlink()
            continue
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)


@pytest.fixture
def repo(tmp_path: Path):
    """A repo with ``base`` at the buggy commit; call it with the PR's files."""
    root = tmp_path / "repo"
    root.mkdir()
    _git(root, "init", "-q", "-b", "master")
    _git(root, "config", "user.email", "t@example.com")
    _git(root, "config", "user.name", "t")
    _git(root, "config", "commit.gpgsign", "false")
    _write(
        root,
        {
            ".gitignore": "__pycache__/\n",
            "calc.py": BUGGY,
            "tests/test_other.py": "def test_x():\n    pass\n",
        },
    )
    _git(root, "add", "-A")
    _git(root, "commit", "-q", "-m", "base")
    _git(root, "branch", "base")

    def make_pr(files: dict[str, str | None]) -> Path:
        _write(root, files)
        _git(root, "add", "-A")
        _git(root, "commit", "-q", "-m", "pr")
        return root

    return make_pr


def _check(root: Path):
    return fw.check(root, "base", pytest_args=[], timeout=120)


def test_verified_and_files_put_back(repo) -> None:
    root = repo({"calc.py": FIXED, "tests/test_calc.py": CATCHES})
    before = (root / "calc.py").stat().st_mtime_ns

    result = _check(root)

    assert result.verdict == fw.VERIFIED
    assert result.reverted == ["calc.py"]
    assert result.tests == ["tests/test_calc.py"]
    assert result.without_fix is not None
    assert result.without_fix.failed == ["tests.test_calc::test_add"]
    # The fix is back, with its old mtime, and git sees no change.
    assert (root / "calc.py").read_text() == FIXED
    assert (root / "calc.py").stat().st_mtime_ns == before
    status = subprocess.run(
        ["git", "status", "--porcelain"],
        cwd=root,
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    assert status == ""
    report = fw.render(result)
    assert "Verified" in report
    assert "`tests.test_calc::test_add` (added by this PR)" in report


@pytest.mark.slow
def test_not_caught_when_test_passes_without_fix(repo) -> None:
    weak = "def test_add():\n    from calc import add\n\n    assert add(2, 0) == 2\n"
    root = repo({"calc.py": FIXED, "tests/test_calc.py": weak})

    result = _check(root)

    assert result.verdict == fw.NOT_CAUGHT
    assert fw.EXIT_CODES[result.verdict] == 1
    assert "prove nothing" in fw.render(result)


def test_tests_that_skip_without_the_fix_prove_nothing_either_way(repo) -> None:
    skips = (
        "import calc\nimport pytest\n\n\n"
        "@pytest.mark.skipif(calc.add(2, 2) != 4, reason='no fix')\n"
        "def test_add():\n    pass\n"
    )
    root = repo({"calc.py": FIXED, "tests/test_calc.py": skips})

    result = _check(root)

    assert result.verdict == fw.INCONCLUSIVE
    assert "skipped" in result.note


@pytest.mark.skipif(sys.platform == "win32", reason="links need a privilege there")
def test_a_changed_link_is_not_taken_out_and_the_report_says_so(repo) -> None:
    root = repo({"old.py": BUGGY, "new.py": FIXED})
    (root / "link.py").symlink_to("old.py")
    _git(root, "add", "-A")
    _git(root, "commit", "-q", "-m", "link")
    _git(root, "branch", "-f", "base", "HEAD")
    (root / "link.py").unlink()
    (root / "link.py").symlink_to("new.py")
    repo({"tests/test_calc.py": CATCHES.replace("calc", "link")})

    result = _check(root)

    assert result.verdict == fw.INCONCLUSIVE
    assert "`link.py`" in result.note


@pytest.mark.slow
def test_fix_broken_skips_the_run_without_fix(repo) -> None:
    wrong = "def test_add():\n    from calc import add\n\n    assert add(2, 2) == 5\n"
    root = repo({"calc.py": FIXED, "tests/test_calc.py": wrong})

    result = _check(root)

    assert result.verdict == fw.FIX_BROKEN
    assert result.without_fix is None


def test_a_test_file_that_does_not_load_with_the_fix(repo) -> None:
    root = repo({"calc.py": FIXED, "tests/test_calc.py": "import no_such_module\n"})

    result = _check(root)

    assert result.verdict == fw.FIX_BROKEN
    assert "doesn't load" in fw.render(result)


def test_pytest_that_could_not_start_says_nothing_about_the_fix(repo) -> None:
    root = repo({"calc.py": FIXED, "tests/test_calc.py": CATCHES})

    result = fw.check(root, "base", pytest_args=["--no-such-option"], timeout=120)

    assert result.verdict == fw.INCONCLUSIVE
    assert result.note == "pytest exited 4 with the fix."


@pytest.mark.slow
def test_fix_in_a_new_file_is_removed_then_restored(repo) -> None:
    test = (
        "def test_mul():\n    from calc_mul import mul\n\n    assert mul(2, 3) == 6\n"
    )
    root = repo(
        {
            "pkg/calc_mul.py": "def mul(a, b):\n    return a * b\n",
            "tests/test_mul.py": test.replace("calc_mul", "pkg.calc_mul"),
        }
    )

    result = _check(root)

    # Without the fix the import fails inside the test: a real failure.
    assert result.verdict == fw.VERIFIED
    assert (root / "pkg" / "calc_mul.py").is_file()


@pytest.mark.slow
def test_top_level_import_of_new_name_cannot_import(repo) -> None:
    test = "from calc import mul\n\n\ndef test_mul():\n    assert mul(2, 3) == 6\n"
    root = repo(
        {
            "calc.py": BUGGY + "\n\ndef mul(a, b):\n    return a * b\n",
            "tests/test_mul.py": test,
        }
    )

    result = _check(root)

    assert result.verdict == fw.CANNOT_IMPORT
    assert "Import it inside the test" in fw.render(result)


@pytest.fixture
def no_pytest(monkeypatch):
    monkeypatch.setattr(fw, "run_pytest", lambda *a, **k: pytest.fail("ran pytest"))


@pytest.mark.usefixtures("no_pytest")
def test_no_changed_test_file_is_not_run(repo) -> None:
    result = _check(repo({"calc.py": FIXED}))
    assert result.verdict == fw.NO_TESTS
    assert "no test file" in result.note


@pytest.mark.usefixtures("no_pytest")
def test_tests_only_change_is_not_run(repo) -> None:
    result = _check(repo({"tests/test_other.py": "def test_x():\n    assert 1\n"}))
    assert result.verdict == fw.NO_TESTS
    assert "only tests" in result.note


def test_paths_in_a_tests_directory_count_as_tests() -> None:
    assert fw.is_test_file("tests/test_a.py")
    assert fw.is_test_file("gptme/tools/tests/test_b.py")
    assert fw.is_test_path("tests/data/fixture.json")
    assert not fw.is_test_file("tests/conftest.py")
    assert not fw.is_test_path("gptme/test_utils.py")
    assert not fw.is_test_path("tests")


@pytest.mark.slow
def test_a_timeout_names_the_test_that_hung(repo) -> None:
    hangs = (
        "def test_quick():\n    pass\n\n"
        "def test_hangs():\n    import time\n\n    time.sleep(60)\n"
    )
    root = repo({"calc.py": FIXED, "tests/test_calc.py": hangs})

    result = fw.check(root, "base", pytest_args=[], timeout=8)

    assert result.verdict == fw.INCONCLUSIVE
    assert result.head is not None
    assert result.head.tail.splitlines()[-1].startswith(
        "tests/test_calc.py::test_hangs"
    )
    report = fw.render(result)
    assert "timed out" in report
    assert "pytest output with the fix" in report


def test_files_are_put_back_when_the_run_is_interrupted(repo, monkeypatch) -> None:
    root = repo({"old.py": "OLD = 1\n"})
    _git(root, "branch", "-f", "base", "HEAD")
    repo(
        {
            "calc.py": FIXED,
            "old.py": None,
            "extra/deep/new.py": "X = 1\n",
            "tests/test_calc.py": CATCHES,
        }
    )
    seen: dict[str, object] = {}

    def fake_run(root_: Path, files, extra, timeout, *, fresh: bool):
        if not fresh:  # the run with the fix passes
            return fw.Run(0, 0.1, passed=1)
        seen["calc"] = (root / "calc.py").read_text()
        seen["old"] = (root / "old.py").read_text()
        seen["new"] = (root / "extra" / "deep" / "new.py").exists()
        raise KeyboardInterrupt

    monkeypatch.setattr(fw, "run_pytest", fake_run)
    with pytest.raises(KeyboardInterrupt):
        _check(root)

    # During the run: the base versions, the PR's new file gone.
    assert seen == {"calc": BUGGY, "old": "OLD = 1\n", "new": False}
    # Afterwards: exactly the PR's tree again.
    assert (root / "calc.py").read_text() == FIXED
    assert not (root / "old.py").exists()
    assert (root / "extra" / "deep" / "new.py").read_text() == "X = 1\n"
    status = subprocess.run(
        ["git", "status", "--porcelain", "--ignored"],
        cwd=root,
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    assert status == ""
