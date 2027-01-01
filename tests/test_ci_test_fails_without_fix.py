"""Tests for scripts/ci_test_fails_without_fix.py (gptme/gptme#8162)."""

from __future__ import annotations

import importlib.util
import os
import py_compile
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest
import yaml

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
    if sys.platform == "win32":
        pytest.skip("the script is POSIX only")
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


def _workflow_step() -> dict:
    workflow = yaml.safe_load(
        (_SCRIPT.parent.parent / ".github/workflows/test.yml").read_text()
    )
    return next(
        step
        for step in workflow["jobs"]["test-no-api-shard"]["steps"]
        if step.get("name") == "Check the changed tests fail without the fix (PRs)"
    )


def test_workflow_selects_the_last_shard_without_a_numeric_ternary() -> None:
    # The matrix contains consecutive numbers starting at one. Selecting its
    # last entry needs no &&/|| pseudo-ternary or special case for 1/2/4 shards.
    assert _workflow_step()["if"].split(" && ", 1)[0] == (
        "matrix.shard == strategy.job-total"
    )


def test_workflow_reserves_job_time_for_the_advisory_check() -> None:
    workflow = yaml.safe_load(
        (_SCRIPT.parent.parent / ".github/workflows/test.yml").read_text()
    )
    job = workflow["jobs"]["test-no-api-shard"]
    step = _workflow_step()
    # The existing 30 minutes cover setup, the main shard, slow tests and perf.
    # With 1/2 shards those share a job with the entire advisory step; its time
    # must be additional, since continue-on-error cannot catch a job timeout.
    pr_budget = 30 + step["timeout-minutes"]
    assert job["timeout-minutes"] == (
        "${{ github.event_name == 'pull_request' && " + str(pr_budget) + " || 30 }}"
    )
    assert step["continue-on-error"] is True


@pytest.mark.slow
@pytest.mark.parametrize("fetch_fails", [False, True])
def test_workflow_shell_on_a_shallow_merge(repo, tmp_path, fetch_fails) -> None:
    root = repo(
        {
            "calc.py": FIXED,
            "tests/test_calc.py": CATCHES,
            "scripts/ci_test_fails_without_fix.py": _SCRIPT.read_text(),
        }
    )
    _git(root, "branch", "pr")
    _git(root, "checkout", "-q", "-B", "master", "base")
    _write(root, {"base_advanced.txt": "a later base commit\n"})
    _git(root, "add", "base_advanced.txt")
    _git(root, "commit", "-q", "-m", "advance base")
    _git(root, "merge", "--no-ff", "-m", "PR merge", "pr")
    checkout = tmp_path / "checkout"
    _git(tmp_path, "clone", "--depth=1", root.as_uri(), str(checkout))
    assert (checkout / ".git/shallow").is_file()
    assert (
        subprocess.run(
            ["git", "rev-parse", "--verify", "HEAD^1"],
            cwd=checkout,
            capture_output=True,
            check=False,
        ).returncode
        != 0
    )
    sha = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=checkout, text=True
    ).strip()
    if fetch_fails:
        _git(checkout, "remote", "set-url", "origin", str(tmp_path / "missing"))
    summary = tmp_path / "summary.md"
    env = dict(os.environ)
    env.update(
        GITHUB_SHA=sha,
        GITHUB_STEP_SUMMARY=str(summary),
        # uv uses the interpreter running this test, not a downloaded Python.
        VIRTUAL_ENV=sys.prefix,
        UV_OFFLINE="1",
    )
    proc = subprocess.run(
        [
            "bash",
            "--noprofile",
            "--norc",
            "-e",
            "-o",
            "pipefail",
            "-c",
            _workflow_step()["run"],
        ],
        cwd=checkout,
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert proc.returncode == (2 if fetch_fails else 0), proc.stdout + proc.stderr
    report = summary.read_text()
    if fetch_fails:
        assert "Inconclusive" in report
        assert "fetch" in report
    else:
        assert "Verified:" in report
        assert "tests.test_calc::test_add" in report
        assert "1 passed" in report and "1 failed" in report
        assert subprocess.check_output(
            ["git", "merge-base", "HEAD^1", "HEAD"], cwd=checkout
        ) == subprocess.check_output(["git", "rev-parse", "HEAD^1"], cwd=checkout)
    assert (checkout / "calc.py").read_text() == FIXED
    assert (
        subprocess.check_output(["git", "status", "--porcelain"], cwd=checkout) == b""
    )


@pytest.mark.slow
def test_renamed_tests_are_run_and_renamed_source_is_put_back(repo) -> None:
    root = repo({"tests/test_calc.py": CATCHES})
    _git(root, "branch", "-f", "base", "HEAD")
    _git(root, "mv", "tests/test_calc.py", "tests/test_renamed.py")
    _git(root, "mv", "calc.py", "renamed.py")
    repo(
        {
            "renamed.py": FIXED,
            "tests/test_renamed.py": CATCHES.replace("from calc", "from renamed"),
        }
    )

    result = _check(root)

    assert result.verdict == fw.VERIFIED
    assert result.tests == ["tests/test_renamed.py"]
    assert result.reverted == ["calc.py", "renamed.py"]
    assert result.without_fix.failed == ["tests.test_renamed::test_add"]
    assert not (root / "calc.py").exists()
    assert (root / "renamed.py").read_text() == FIXED
    assert subprocess.check_output(["git", "status", "--porcelain"], cwd=root) == b""


@pytest.mark.slow
def test_not_caught_when_test_passes_without_fix(repo) -> None:
    weak = "def test_add():\n    from calc import add\n\n    assert add(2, 0) == 2\n"
    root = repo({"calc.py": FIXED, "tests/test_calc.py": weak})

    result = _check(root)

    assert result.verdict == fw.NOT_CAUGHT
    assert fw.EXIT_CODES[result.verdict] == 1
    assert "prove nothing" in fw.render(result)


def test_a_dependency_change_is_not_called_unproven(repo) -> None:
    root = repo({"uv.lock": "new\n", "tests/test_dep.py": "def test_d():\n    pass\n"})
    result = _check(root)
    assert result.verdict == fw.INCONCLUSIVE
    assert "installed packages" in result.note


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


def test_a_link_left_dangling_is_not_taken_for_the_bug(repo) -> None:
    # A plain rename: the same test passes on the base, where link.py -> old.py.
    root = repo({"old.py": FIXED})
    (root / "link.py").symlink_to("old.py")
    _git(root, "add", "-A")
    _git(root, "commit", "-q", "-m", "link")
    _git(root, "branch", "-f", "base", "HEAD")
    (root / "link.py").unlink()
    (root / "link.py").symlink_to("new.py")
    test = CATCHES.replace("calc", "link")
    repo({"old.py": None, "new.py": FIXED, "tests/test_calc.py": test})

    result = _check(root)

    assert result.verdict == fw.INCONCLUSIVE
    assert "`link.py`" in result.note


def test_stale_bytecode_does_not_hide_the_fix(repo) -> None:
    buggy, fixed = (f"def add(a, b):\n    return a {op} b\n" for op in "-+")
    root = repo({"calc.py": fixed, "tests/test_calc.py": CATCHES})
    # Bytecode of the old version that passes Python's check: same size, same mtime.
    stat = (root / "calc.py").stat()
    (root / "calc.py").write_text(buggy)
    os.utime(root / "calc.py", ns=(stat.st_atime_ns, stat.st_mtime_ns))
    py_compile.compile(str(root / "calc.py"))
    (root / "calc.py").write_text(fixed)
    os.utime(root / "calc.py", ns=(stat.st_atime_ns, stat.st_mtime_ns))

    assert _check(root).verdict == fw.VERIFIED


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


@pytest.mark.slow
def test_a_file_that_does_not_load_does_not_hide_a_test_that_catches(repo) -> None:
    new = "from calc import mul\n\n\ndef test_mul():\n    assert mul(2, 3) == 6\n"
    root = repo(
        {
            "calc.py": FIXED + "\n\ndef mul(a, b):\n    return a * b\n",
            "tests/test_calc.py": CATCHES,
            "tests/test_mul.py": new,
        }
    )
    result = _check(root)
    assert result.verdict == fw.VERIFIED
    assert result.caught == ["tests.test_calc::test_add"]
    assert result.without_fix.collection_errors == ["tests.test_mul"]


def test_an_old_test_with_an_edited_def_line_is_not_called_new(repo) -> None:
    root = repo({"tests/test_calc.py": CATCHES.replace("== 4", "== 0")})
    _git(root, "branch", "-f", "base")
    edited = CATCHES.replace("test_add()", "test_add(tmp_path)")
    result = _check(repo({"calc.py": FIXED, "tests/test_calc.py": edited}))
    assert result.caught == ["tests.test_calc::test_add"]
    assert "(added by this PR)" not in fw.render(result)


def test_a_new_test_is_not_credited_for_its_namesake_in_another_file(repo) -> None:
    root = repo({"tests/test_old.py": CATCHES.replace("== 4", "== 0")})
    _git(root, "branch", "-f", "base")
    files = {
        "calc.py": FIXED,
        "tests/test_old.py": CATCHES,
        "tests/test_weak.py": "def test_add():\n    pass\n",
    }
    result = _check(repo(files))
    report = fw.render(result)
    assert result.caught == ["tests.test_old::test_add"]
    assert "(added by this PR)" not in report
    assert "None of the tests this PR adds is among them" in report


def test_interrupted_collection_without_fix_is_inconclusive(repo) -> None:
    # The same pytest collection hook runs in both subprocesses. Only base's
    # source makes it interrupt, without emitting a JUnit collection error.
    root = repo(
        {
            "calc.py": FIXED,
            "tests/test_calc.py": CATCHES,
            "tests/conftest.py": (
                "import calc\n\n"
                "def pytest_collection_modifyitems(items):\n"
                "    if calc.add(2, 2) != 4:\n"
                "        raise KeyboardInterrupt('interrupted by plugin')\n"
            ),
        }
    )

    result = _check(root)

    assert result.head.exit_code == 0
    assert result.without_fix.exit_code == 2
    assert result.without_fix.collection_errors == []
    assert result.verdict == fw.INCONCLUSIVE
    assert fw.EXIT_CODES[result.verdict] == 2
    assert result.note == "pytest exited 2 without the fix."
    assert (root / "calc.py").read_text() == FIXED


@pytest.mark.slow
def test_file_replaced_by_directory_is_left_and_reported(repo) -> None:
    root = repo({"widget": "base file\n"})
    _git(root, "branch", "-f", "base", "HEAD")
    (root / "widget").unlink()
    root = repo(
        {
            "widget/data.txt": "PR data\n",
            "tests/test_widget.py": "def test_widget():\n    pass\n",
        }
    )

    result = _check(root)

    assert result.verdict == fw.INCONCLUSIVE
    assert "`widget`" in result.note
    assert (root / "widget/data.txt").read_text() == "PR data\n"
    assert subprocess.check_output(["git", "status", "--porcelain"], cwd=root) == b""


@pytest.mark.slow
@pytest.mark.parametrize("behavior_fails", [False, True])
def test_collection_errors_stay_separate_from_test_failures(
    repo, behavior_fails
) -> None:
    root = repo(
        {
            "calc.py": FIXED + "\nNEW = True\n",
            "tests/test_calc.py": CATCHES
            if behavior_fails
            else CATCHES.replace("add(2, 2) == 4", "add(2, 0) == 2"),
            "tests/test_new.py": (
                "from calc import NEW\n\n"
                "class TestNew:\n"
                "    def test_new(self):\n"
                "        assert NEW\n"
            ),
        }
    )

    result = fw.check(root, "base", pytest_args=[], timeout=120)

    assert len(result.head.passed) == 2
    assert result.without_fix.collection_errors == ["tests.test_new"]
    assert result.without_fix.failed == (
        ["tests.test_calc::test_add"] if behavior_fails else []
    )
    assert result.verdict == (fw.VERIFIED if behavior_fails else fw.CANNOT_IMPORT)


@pytest.mark.slow
def test_a_fix_across_two_interdependent_modules_goes_back_together(repo) -> None:
    # Reverting only one of two modules that use each other would make the run
    # without the fix fail on the halved revert instead of on the bug.
    root = repo(
        {
            "pkg/__init__.py": "",
            "pkg/core.py": "def base():\n    return 1\n",
            "pkg/wrap.py": (
                "from pkg.core import base\n\n\ndef value():\n    return base()\n"
            ),
        }
    )
    _git(root, "branch", "-f", "base", "HEAD")
    fixed_wrap = "from pkg.core import base\n\n\ndef value():\n    return base() * 10\n"
    repo(
        {
            "pkg/core.py": "def base():\n    return 2\n",
            "pkg/wrap.py": fixed_wrap,
            "tests/test_wrap.py": (
                "from pkg.wrap import value\n\n\ndef test_value():\n"
                "    assert value() == 20\n"
            ),
        }
    )

    result = _check(root)

    assert result.verdict == fw.VERIFIED
    assert result.reverted == ["pkg/core.py", "pkg/wrap.py"]
    assert result.without_fix is not None
    # A real assertion failure at base, not an ImportError from a half revert.
    assert result.without_fix.failed == ["tests.test_wrap::test_value"]
    assert result.without_fix.collection_errors == []
    report = fw.render(result)
    assert "Verified" in report
    # Both modules are back as the PR wrote them, and the checkout is clean.
    assert (root / "pkg" / "wrap.py").read_text() == fixed_wrap
    status = subprocess.run(
        ["git", "status", "--porcelain"],
        cwd=root,
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    assert status == ""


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


def test_a_test_skipped_with_the_fix_is_no_witness(repo) -> None:
    # Another test passes with the fix, but the one that fails without it never
    # ran there: no test has been shown to go from red to green.
    tests = (
        "import calc\nimport pytest\n\n\n"
        "def test_other():\n    pass\n\n\n"
        "@pytest.mark.skipif(calc.add(2, 2) == 4, reason='fixed')\n"
        "def test_regression():\n    assert calc.add(2, 2) == 4\n"
    )
    root = repo({"calc.py": FIXED, "tests/test_calc.py": tests})

    result = _check(root)

    assert result.head.passed == ["tests.test_calc::test_other"]
    assert result.without_fix.failed == ["tests.test_calc::test_regression"]
    assert result.verdict == fw.INCONCLUSIVE
    assert "`tests.test_calc::test_regression`" in result.note


def test_an_assertion_message_is_not_a_collection_error(repo) -> None:
    worded = CATCHES.replace("== 4", "== 4, 'collection failure'")
    result = _check(repo({"calc.py": FIXED, "tests/test_calc.py": worded}))

    assert result.verdict == fw.VERIFIED
    assert result.caught == ["tests.test_calc::test_add"]


@pytest.mark.parametrize(
    "leftover", ["made.mkdir()", "made.symlink_to('other.txt')"], ids=["dir", "link"]
)
def test_what_a_test_leaves_where_a_file_was_taken_out_is_replaced(
    repo, leftover
) -> None:
    test = (
        "import pathlib\n\n\ndef test_made():\n"
        "    made = pathlib.Path('a_made.py')\n"
        "    if not made.exists():\n"
        f"        {leftover}\n"
        "        raise AssertionError\n"
    )
    root = repo({"other.txt": "other\n"})
    _git(root, "branch", "-f", "base", "HEAD")
    repo({"a_made.py": "X = 1\n", "calc.py": FIXED, "tests/test_made.py": test})

    result = _check(root)

    assert result.verdict == fw.VERIFIED
    assert (root / "a_made.py").read_text() == "X = 1\n"
    assert (root / "calc.py").read_text() == FIXED
    assert (root / "other.txt").read_text() == "other\n"
    assert subprocess.check_output(["git", "status", "--porcelain"], cwd=root) == b""


@pytest.mark.usefixtures("no_pytest")
def test_windows_is_refused_before_anything_runs(monkeypatch, capsys) -> None:
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(fw, "_git", lambda *a: pytest.fail("touched the repo"))

    with pytest.raises(SystemExit) as exc:
        fw.main([])

    assert exc.value.code == 2
    assert "POSIX" in capsys.readouterr().err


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

    def fake_run(root_: Path, files, extra, timeout):
        if (root / "calc.py").read_text() == FIXED:  # the run with the fix passes
            return fw.Run(0, 0.1, passed=["tests.test_calc::test_add"])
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


@pytest.mark.slow
@pytest.mark.parametrize("base_executable", [False, True])
def test_base_executable_mode_is_used_then_pr_mode_restored(
    repo, base_executable
) -> None:
    root = repo({"helper.sh": "#!/bin/sh\nexit 0\n"})
    helper = root / "helper.sh"
    helper.chmod(0o755 if base_executable else 0o644)
    _git(root, "add", "helper.sh")
    _git(root, "commit", "--allow-empty", "-qm", "base mode")
    _git(root, "branch", "-f", "base", "HEAD")
    helper.chmod(0o644 if base_executable else 0o755)
    root = repo(
        {
            "tests/test_mode.py": (
                "import subprocess, pytest\n\n"
                "def test_mode():\n"
                + (
                    "    with pytest.raises(PermissionError):\n"
                    "        subprocess.run(['./helper.sh'], check=True)\n"
                    if base_executable
                    else "    subprocess.run(['./helper.sh'], check=True)\n"
                )
            ),
        }
    )

    result = _check(root)

    assert result.verdict == fw.VERIFIED
    assert result.without_fix.failed == ["tests.test_mode::test_mode"]
    assert os.access(helper, os.X_OK) is not base_executable
    assert subprocess.check_output(["git", "status", "--porcelain"], cwd=root) == b""


@pytest.mark.slow
def test_directory_replaced_by_file_is_left_and_reported(repo) -> None:
    root = repo({"pkg/value.py": "VALUE = 1\n"})
    _git(root, "branch", "-f", "base", "HEAD")
    (root / "pkg/value.py").unlink()
    (root / "pkg").rmdir()
    root = repo(
        {
            "pkg": "PR file\n",
            "tests/test_pkg.py": "def test_pkg():\n    pass\n",
        }
    )

    result = _check(root)

    assert result.verdict == fw.INCONCLUSIVE
    assert "`pkg`" in result.note
    assert "`pkg/value.py`" in result.note
    assert (root / "pkg").read_text() == "PR file\n"
    assert subprocess.check_output(["git", "status", "--porcelain"], cwd=root) == b""


@pytest.mark.slow
@pytest.mark.parametrize("hang_with_fix", [False, True])
def test_timeout_stops_child_process_before_restoring_source(
    repo, hang_with_fix
) -> None:
    child = (
        "import pathlib, time; "
        "f = pathlib.Path('heartbeat').open('a'); "
        "exec('while True:\\n f.write(\".\"); f.flush(); time.sleep(0.05)')"
    )
    root = repo(
        {
            "calc.py": FIXED,
            "tests/test_child.py": (
                "import pathlib, subprocess, sys, time\n"
                "from calc import add\n\n"
                "def test_child():\n"
                f"    if (add(2, 2) == 4) is {hang_with_fix}:\n"
                f"        p = subprocess.Popen([sys.executable, '-c', {child!r}])\n"
                "        pathlib.Path('child.pid').write_text(str(p.pid))\n"
                "        time.sleep(60)\n"
            ),
        }
    )
    try:
        result = fw.check(root, "base", pytest_args=[], timeout=5)
        heartbeat = root / "heartbeat"
        assert heartbeat.exists(), "child never started, so cleanup wasn't tested"
        size = heartbeat.stat().st_size
        time.sleep(0.3)
        assert heartbeat.stat().st_size == size, "child survived pytest timeout"
        assert result.verdict == fw.INCONCLUSIVE
        run = result.head if hang_with_fix else result.without_fix
        assert run.exit_code is None
        assert "tests/test_child.py::test_child" in run.tail
        assert (root / "calc.py").read_text() == FIXED
    finally:
        # Also stop the orphan when exercising this test against the old helper.
        pid_file = root / "child.pid"
        if pid_file.exists():
            try:
                os.kill(int(pid_file.read_text()), signal.SIGKILL)
            except ProcessLookupError:
                pass


@pytest.mark.slow
@pytest.mark.parametrize("during_first_run", [True, False])
def test_sigterm_stops_the_tests_and_puts_files_back(repo, during_first_run) -> None:
    # The test itself writes the heartbeat: pytest has its own session, so it
    # would go on after the script if the script died without killing it.
    root = repo(
        {
            "calc.py": FIXED,
            "tests/test_calc.py": (
                "import os, pathlib, time\n"
                "from calc import add\n\n"
                "def test_add():\n"
                f"    if (add(2, 2) == 4) is {during_first_run}:\n"
                "        pathlib.Path('pytest.pid').write_text(str(os.getpid()))\n"
                "        for _ in range(600):\n"
                "            with open('heartbeat', 'a') as f:\n"
                "                f.write('.')\n"
                "            time.sleep(0.05)\n"
            ),
        }
    )
    heartbeat = root / "heartbeat"
    proc = subprocess.Popen(
        [sys.executable, str(_SCRIPT), "--base", "base", "--timeout", "60"],
        cwd=root,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        deadline = time.monotonic() + 45
        while not heartbeat.exists() and time.monotonic() < deadline:
            time.sleep(0.05)
        assert heartbeat.exists(), "the test never started"
        assert (root / "calc.py").read_text() == (FIXED if during_first_run else BUGGY)
        proc.send_signal(signal.SIGTERM)
        _, err = proc.communicate(timeout=20)
        size = heartbeat.stat().st_size
        time.sleep(0.3)
        assert heartbeat.stat().st_size == size, "pytest outlived the script"
        assert proc.returncode == 130, err
        assert "Interrupted" in err
        assert (root / "calc.py").read_text() == FIXED
    finally:
        proc.kill()
        pid_file = root / "pytest.pid"
        if pid_file.exists():
            try:
                os.kill(int(pid_file.read_text()), signal.SIGKILL)
            except ProcessLookupError:
                pass


def test_a_signal_while_files_are_put_back_waits(repo, monkeypatch) -> None:
    root = repo({"a.py": "A = 1\n", "b.py": "B = 1\n"})
    _git(root, "branch", "-f", "base", "HEAD")
    repo({"a.py": "A = 2\n", "b.py": "B = 2\n", "tests/test_calc.py": CATCHES})
    put_back = fw.Reverted._put_back
    handler = signal.getsignal(signal.SIGTERM)  # another test may have set one

    def signalled(self) -> None:
        os.kill(os.getpid(), signal.SIGTERM)
        put_back(self)

    monkeypatch.setattr(fw.Reverted, "_put_back", signalled)
    monkeypatch.setattr(fw, "run_pytest", lambda *a, **k: fw.Run(0, 0.1, passed=["t"]))
    with pytest.raises(KeyboardInterrupt):
        _check(root)

    assert (root / "a.py").read_text() == "A = 2\n"
    assert (root / "b.py").read_text() == "B = 2\n"
    assert signal.getsignal(signal.SIGTERM) == handler
