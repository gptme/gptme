"""Tests for scripts/ci_affected_tests.py (PR test selection, gptme/gptme#7033)."""

from __future__ import annotations

import importlib.util
import json
import os
import subprocess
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


def test_changed_package_init_counts_for_every_import_below_it(repo: Path) -> None:
    # test_c.py reaches gptme/pkg/__init__.py only through gptme.c -> gptme.pkg.b.
    selected, reasons = cat.select(["gptme/pkg/__init__.py"], repo)
    assert selected == ["tests/test_a.py", "tests/test_b.py", "tests/test_c.py"]
    assert "tests/test_c.py: imports gptme.c, which imports gptme.pkg" in reasons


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


def test_helper_loaded_by_conftest_runs_all(repo: Path) -> None:
    _write(repo, "tests/thread_leak.py")
    _write(repo, "tests/conftest.py", "from thread_leak import snapshot\n")
    selected, reasons = cat.select(["tests/thread_leak.py"], repo)
    assert selected is None
    assert reasons == ["tests.thread_leak: loaded by tests/conftest.py, running all"]


def test_helper_behind_a_helper_of_conftest_runs_all(repo: Path) -> None:
    _write(repo, "tests/conftest.py", "from thread_leak import snapshot\n")
    _write(repo, "tests/thread_leak.py", "from slow_budget import budget\n")
    _write(repo, "tests/slow_budget.py")
    selected, reasons = cat.select(["tests/slow_budget.py"], repo)
    assert selected is None
    assert "tests/conftest.py" in reasons[0]


def test_package_of_a_module_conftest_loads_runs_all(repo: Path) -> None:
    # `from gptme.pkg.a import X` runs gptme/pkg/__init__.py too (gptme/gptme#7086).
    _write(repo, "tests/conftest.py", "from gptme.pkg.a import X\n")
    selected, reasons = cat.select(["gptme/pkg/__init__.py"], repo)
    assert selected is None
    assert reasons == ["gptme.pkg: loaded by tests/conftest.py, running all"]


def test_module_at_the_top_of_conftest_runs_all_one_in_a_fixture_does_not(
    repo: Path,
) -> None:
    _write(
        repo,
        "tests/conftest.py",
        "from gptme.pkg import a\n\ndef fixture():\n    from gptme import other\n",
    )
    selected, reasons = cat.select(["gptme/pkg/a.py"], repo)
    assert selected is None
    assert reasons == ["gptme.pkg.a: loaded by tests/conftest.py, running all"]
    assert cat.select(["gptme/other.py"], repo)[0] == ["tests/test_other.py"]


def test_change_no_test_can_be_found_for_runs_all(repo: Path) -> None:
    _write(repo, "gptme/pkg/__main__.py")
    _write(repo, "tests/shots/idle.svg")
    for changed in ("gptme/pkg/__main__.py", "tests/shots/idle.svg"):
        selected, reasons = cat.select([changed, "tests/test_a.py"], repo)
        assert selected is None
        assert reasons == [f"{changed}: no test found for it, running all"]


@pytest.mark.parametrize(
    "changed", ["docs/howto/new.md", "scripts/no_test_names_me.py"]
)
def test_tests_that_join_the_folder_onto_the_root_are_selected(
    repo: Path, changed: str
) -> None:
    folder = changed.split("/")[0]
    _write(repo, "tests/test_joins.py", f'sys.path.insert(0, ROOT / "{folder}")\n')
    assert cat.select([changed], repo)[0] == ["tests/test_joins.py"]
    (repo / "tests/test_joins.py").unlink()
    assert cat.select([changed], repo)[0] is None


@pytest.mark.parametrize(
    "source",
    [
        'subprocess.run([sys.executable, "-m",\n    "gptme", "hi"])\n',
        'subprocess.run([sys.executable, "-m" , "gptme", "hi"])\n',
        'cmd = f"env {env} {sys.executable} -m gptme.tui.main -m mock/echo"\n',
        'await spawn(sys.executable, "-m", "gptme.acp", cwd=ws)\n',
    ],
    ids=["argv", "argv-space-before-comma", "command-line", "positional-args"],
)
def test_tests_that_start_gptme_are_selected_for_any_module(
    repo: Path, source: str
) -> None:
    # No import leads from such a test to what it runs (gptme/gptme#7086).
    _write(repo, "tests/test_cli.py", source)
    selected, reasons = cat.select(["gptme/other.py"], repo)
    assert selected == ["tests/test_cli.py", "tests/test_other.py"]
    assert "tests/test_cli.py: starts gptme in a subprocess" in reasons
    # A changed test runs nothing but itself, and a module that no other test
    # reaches still runs all of them.
    assert cat.select(["tests/test_a.py"], repo)[0] == ["tests/test_a.py"]
    _write(repo, "gptme/alone.py")
    assert cat.select(["gptme/alone.py"], repo)[0] is None


def test_a_test_that_only_quotes_a_gptme_command_is_not_selected(repo: Path) -> None:
    # Fixture text is a string constant, not a command the test runs.
    _write(
        repo,
        "tests/test_quotes.py",
        'FIXTURE = \'subprocess.run([sys.executable, "-m", "gptme"])\'\n'
        'LINE = "{sys.executable} -m gptme.tui.main"\n',
    )
    selected, _ = cat.select(["gptme/other.py"], repo)
    assert selected == ["tests/test_other.py"]


def test_deleted_test_file_selects_nothing(repo: Path) -> None:
    assert cat.select(["tests/test_gone.py"], repo)[0] == []


def test_test_data_reaches_tests_through_the_helper_that_reads_it(repo: Path) -> None:
    _write(repo, "tests/replies.py", 'DATA = HERE / "replies.json"\n')
    _write(repo, "tests/test_reply.py", "from replies import DATA\n")
    assert cat.select(["tests/samples/replies.json"], repo)[0] == [
        "tests/test_reply.py"
    ]
    _write(repo, "tests/conftest.py", 'DATA = HERE / "replies.json"\n')
    assert cat.select(["tests/samples/replies.json"], repo)[0] is None


def test_data_file_counts_for_the_modules_that_name_it(repo: Path) -> None:
    _write(repo, "gptme/pkg/a.py", 'PAGE = DIR / "page.html"\n')
    selected, _ = cat.select(["gptme/pkg/static/page.html"], repo)
    assert selected == ["tests/test_a.py", "tests/test_b.py"]
    assert cat.select(["gptme/pkg/static/unknown.html"], repo)[0] is None


def test_other_helper_selects_the_tests_that_import_it(repo: Path) -> None:
    _write(repo, "tests/streams.py")
    _write(repo, "tests/test_upload.py", "from streams import record\n")
    assert cat.select(["tests/streams.py"], repo)[0] == ["tests/test_upload.py"]


def test_deleted_module_selects_its_importers(repo: Path) -> None:
    (repo / "gptme/pkg/a.py").unlink()
    selected, _ = cat.select(["gptme/pkg/a.py"], repo)
    assert selected == ["tests/test_a.py", "tests/test_b.py"]


def test_unrelated_change_selects_nothing(repo: Path) -> None:
    assert cat.select(["webui/src/App.tsx"], repo)[0] == []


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


@pytest.mark.parametrize(
    ("test", "nothing"),
    [
        ("@pytest.mark.slow\ndef test_x(): pass", True),
        ("pytest.importorskip('no_such_module')", True),
        ("def test_x(): pass", False),
        ("def test_x(): assert 0", False),
        ("import no_such_module", False),
        ("def test_x(): pytest.skip('no key')", False),
    ],
)
def test_ran_nothing_tells_an_empty_run_from_a_failure(
    tmp_path: Path, test: str, nothing: bool
) -> None:
    _write(tmp_path, "test_x.py", f"import pytest\n{test}\n")
    _write(tmp_path, "pytest.ini", "[pytest]\nmarkers = slow\n")
    junit = tmp_path / "junit.xml"
    subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "-m", "not slow", f"--junitxml={junit}"],
        cwd=tmp_path,
        env={**os.environ, "PYTEST_ADDOPTS": ""},
        capture_output=True,
        check=False,
    )
    assert cat.main(["--ran-nothing", str(junit)]) == (0 if nothing else 1)


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        ('cmd = f"{shlex.quote(sys.executable)} -m gptme --help"', True),
        ('cmd = f"{python} -m gptme"', True),
        ('cmd = f"{executable} -m gptme.server"', True),
        ('cmd = f"echo {x}"', False),
    ],
)
def test_starts_gptme_fstring_any_interpreter(source: str, expected: bool) -> None:
    assert cat.starts_gptme(source) is expected


def test_select_from_touch_map_hits_always_unmapped_and_listed() -> None:
    touch_map = {
        "version": 1,
        "commit": "0" * 40,
        "tests": {
            "tests/test_a.py": {"touched": ["gptme/pkg/a.py"], "listed": []},
            "tests/test_b.py": {"touched": ["gptme/pkg/b.py"], "listed": ["docs"]},
            "tests/test_always.py": "always",
            "tests/test_other.py": {"touched": ["gptme/other.py"], "listed": []},
        },
    }
    tests = [
        "tests/test_a.py",
        "tests/test_b.py",
        "tests/test_always.py",
        "tests/test_new.py",
        "tests/test_other.py",
    ]
    before = {"gptme/pkg/a.py", "gptme/pkg/b.py", "gptme/other.py"}
    after = before | {"docs/new.md"}
    res = cat.select_from_touch_map(
        touch_map, ["gptme/pkg/a.py", "docs/new.md"], before, after, tests
    )
    assert res is not None
    selected, reasons = res
    assert selected == [
        "tests/test_a.py",
        "tests/test_always.py",
        "tests/test_b.py",
        "tests/test_new.py",
    ]
    assert "tests/test_a.py: touches gptme/pkg/a.py" in reasons
    assert "tests/test_b.py: lists the directory of docs/new.md" in reasons
    assert "tests/test_always.py: always runs" in reasons
    assert "tests/test_new.py: not in the map" in reasons


@pytest.mark.slow
@pytest.mark.parametrize("root", cat.TESTED_ROOTS)
@pytest.mark.parametrize("change", ["modified", "added", "deleted"])
@pytest.mark.parametrize("suffix", ["py", "txt"])
def test_cli_touch_map_uncovered_file_runs_all(
    repo: Path, root: str, change: str, suffix: str
) -> None:
    # Use the workflow's --base/--touch-map/--touch-map-ref invocation, with a
    # real diff. A mapped change and an always-test must not hide an uncovered one.
    uncovered = f"{root}uncovered.{suffix}"
    if change != "added":
        _write(repo, uncovered, "before\n")
    subprocess.run(["git", "init", "-q", "-b", "test-fixture", str(repo)], check=True)
    for key, value in (("user.name", "Bob"), ("user.email", "bob@superuserlabs.org")):
        subprocess.run(["git", "config", key, value], cwd=repo, check=True)
    subprocess.run(["git", "add", "."], cwd=repo, check=True)
    subprocess.run(["git", "commit", "-qm", "base"], cwd=repo, check=True)
    if change == "deleted":
        (repo / uncovered).unlink()
    else:
        _write(repo, uncovered, "after\n")
    _write(repo, "gptme/other.py", "CHANGED = True\n")
    subprocess.run(["git", "add", "."], cwd=repo, check=True)
    subprocess.run(["git", "commit", "-qm", "change"], cwd=repo, check=True)
    touch_tests: dict[str, object] = {
        test: {"touched": [test], "listed": []}
        for test in cat.discover_test_files(cat.DEFAULT_ROOTS)
    }
    touch_tests["tests/test_b.py"] = "always"
    touch_tests["tests/test_other.py"] = {"touched": ["gptme/other.py"], "listed": []}
    touch_map = {"version": 1, "commit": "HEAD^1", "tests": touch_tests}
    map_path = repo / "map.json"
    map_path.write_text(json.dumps(touch_map))
    for extra in ([], ["--touch-map", str(map_path), "--touch-map-ref", "FETCH_HEAD"]):
        result = subprocess.run(
            [
                sys.executable,
                str(_SCRIPTS / "ci_affected_tests.py"),
                "--base",
                "HEAD^1",
                *extra,
            ],
            cwd=repo,
            capture_output=True,
            text=True,
            check=True,
        )
        assert result.stdout == "ALL\n", result.stderr
        assert uncovered in result.stderr
        assert "running all" in result.stderr


@pytest.mark.parametrize("entry", [{"touched": [], "listed": []}, "always", None])
def test_touch_map_uncovered_module_runs_all_even_with_no_recorded_tests(
    entry: object,
) -> None:
    touch_map = {"version": 1, "tests": {"tests/test_a.py": entry}}
    result = cat.select_from_touch_map(
        touch_map, ["gptme/foo.py"], set(), set(), ["tests/test_a.py"]
    )
    assert result == (None, ["gptme/foo.py: no test found for it, running all"])


def test_touch_map_listed_new_directory_covers_added_file_not_modified_file() -> None:
    touch_map = {
        "version": 1,
        "tests": {"tests/test_docs.py": {"touched": [], "listed": ["docs"]}},
    }
    before = {"docs/old.md"}
    after = before | {"docs/new/page.md"}
    result = cat.select_from_touch_map(
        touch_map, ["docs/new/page.md"], before, after, ["tests/test_docs.py"]
    )
    assert result is not None and result[0] == ["tests/test_docs.py"]
    # A hit for one new directory does not cover an existing sibling's contents.
    result = cat.select_from_touch_map(
        touch_map,
        ["docs/old.md", "docs/new/page.md"],
        before,
        after,
        ["tests/test_docs.py"],
    )
    assert result == (None, ["docs/old.md: no test found for it, running all"])


def test_touch_map_changed_test_and_unrelated_paths_keep_selective_behavior() -> None:
    touch_map = {"version": 1, "tests": {"tests/test_a.py": {"touched": []}}}
    result = cat.select_from_touch_map(
        touch_map,
        ["tests/test_a.py", "tests/test_gone.py", "webui/src/App.tsx"],
        set(),
        set(),
        ["tests/test_a.py"],
    )
    assert result == (["tests/test_a.py"], ["tests/test_a.py: changed itself"])


def test_select_from_touch_map_full_run_path_returns_all() -> None:
    touch_map = {"version": 1, "commit": "0" * 40, "tests": {}}
    res = cat.select_from_touch_map(
        touch_map, ["tests/conftest.py"], set(), set(), ["tests/test_a.py"]
    )
    assert res is not None
    selected, reasons = res
    assert selected is None
    assert "tests/conftest.py" in reasons[0]


def test_select_from_touch_map_invalid_returns_none() -> None:
    assert cat.select_from_touch_map({"version": 99}, [], set(), set(), []) is None
    assert cat.select_from_touch_map("not-a-dict", [], set(), set(), []) is None


def test_touch_map_too_old_uses_fallback_ref_in_shallow_clone(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fake_ts(ref: str, _cwd: Path) -> int:
        if ref == "HEAD":
            return 1_000_000
        if ref == "FETCH_HEAD":
            return 1_000_000 - 3600
        raise subprocess.CalledProcessError(128, ["git"])

    monkeypatch.setattr(cat, "_commit_timestamp", fake_ts)
    tmap = {"version": 1, "commit": "deadbeef" * 5}
    assert cat.touch_map_too_old(tmap, "HEAD", tmp_path) is True
    assert (
        cat.touch_map_too_old(tmap, "HEAD", tmp_path, fallback_ref="FETCH_HEAD")
        is False
    )


def test_cli_falls_back_to_static_when_touch_map_missing(
    repo: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr(cat, "changed_files", lambda _base: ["gptme/c.py"])
    missing = tmp_path / "nope.json"
    assert cat.main(["--base", "HEAD^1", "--touch-map", str(missing)]) == 0
    out = capsys.readouterr()
    assert out.out == "tests/test_c.py\n"
    assert "falling back to static selection" in out.err
