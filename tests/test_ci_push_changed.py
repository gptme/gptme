"""Tests for scripts/ci_push_changed.py and CI pipeline deduplication invariants."""

from __future__ import annotations

import importlib.util
import subprocess
import sys
from pathlib import Path
from unittest.mock import patch

import pytest
import yaml

ROOT = Path(__file__).resolve().parent.parent
_SCRIPT_PATH = ROOT / "scripts" / "ci_push_changed.py"
_SPEC = importlib.util.spec_from_file_location("ci_push_changed", _SCRIPT_PATH)
assert _SPEC is not None and _SPEC.loader is not None
ci_push_changed = importlib.util.module_from_spec(_SPEC)
sys.modules["ci_push_changed"] = ci_push_changed
_SPEC.loader.exec_module(ci_push_changed)


@pytest.mark.parametrize(
    ("path", "patterns", "expected"),
    [
        ("webui/src/App.tsx", ["webui/**"], True),
        ("webui/package.json", ["webui/**"], True),
        ("gptme/cli/main.py", ["webui/**", "gptme/server/**"], False),
        ("gptme/server/api_v2.py", ["webui/**", "gptme/server/**"], True),
        ("media/chime.wav", ["media/chime.wav"], True),
        ("media/other.wav", ["media/chime.wav"], False),
        ("tests/fixtures/a.txt", ["**", "!tests/**", "tests/fixtures/**"], True),
        ("tests/test_cli.py", ["**", "!tests/**", "tests/fixtures/**"], False),
        ("docs/index.rst", ["**", "!webui/**", "!tests/**"], True),
        ("README.md", ["**/*.md"], True),
        ("docs/guide.md", ["**/*.md"], True),
        ("a/b", ["a/**/b"], True),
        ("a/x/y/b", ["a/**/b"], True),
        ("a/x/c", ["a/**/b"], False),
        ("webui/src/a\nb.ts", ["webui/**"], True),
        ("media/chime.wav\n", ["media/chime.wav"], False),
    ],
)
def test_path_matches_github_glob_semantics(
    path: str, patterns: list[str], expected: bool
) -> None:
    assert ci_push_changed.path_matches(path, patterns) is expected


def _git(cwd: Path, *args: str) -> str:
    return subprocess.check_output(
        ["git", "-c", "core.hooksPath=/dev/null", "-c", "commit.gpgsign=false", *args],
        cwd=cwd,
        text=True,
    ).strip()


def _init_repo(tmp_path: Path) -> Path:
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init")
    _git(repo, "config", "user.email", "test@example.com")
    _git(repo, "config", "user.name", "Test")
    return repo


def test_should_run_skips_unchanged_and_recovers_after_earlier_failure(
    tmp_path: Path,
) -> None:
    repo = _init_repo(tmp_path)
    (repo / "webui").mkdir()
    (repo / "docs").mkdir()

    (repo / "webui" / "app.ts").write_text("v1\n")
    _git(repo, "add", ".")
    _git(repo, "commit", "-m", "c1: green webui")
    c1 = _git(repo, "rev-parse", "HEAD")

    (repo / "docs" / "a.rst").write_text("doc1\n")
    _git(repo, "add", ".")
    _git(repo, "commit", "-m", "c2: docs only")
    c2 = _git(repo, "rev-parse", "HEAD")

    # No webui changes between c1 (last green) and c2 -> skip
    changed, _ = ci_push_changed.should_run(
        repo="gptme/gptme",
        workflow="webui.yml",
        head_sha=c2,
        patterns=["webui/**", "gptme/server/**"],
        base_sha=c1,
        cwd=str(repo),
    )
    assert changed is False

    # c3 breaks webui (push run fails -> last green stays at c1)
    (repo / "webui" / "app.ts").write_text("v2-broken\n")
    _git(repo, "add", ".")
    _git(repo, "commit", "-m", "c3: broken webui")

    # c4 is docs-only after c3: diff against c1 (last green) STILL sees webui/app.ts!
    (repo / "docs" / "b.rst").write_text("doc2\n")
    _git(repo, "add", ".")
    _git(repo, "commit", "-m", "c4: docs after broken webui")
    c4 = _git(repo, "rev-parse", "HEAD")

    changed, _ = ci_push_changed.should_run(
        repo="gptme/gptme",
        workflow="webui.yml",
        head_sha=c4,
        patterns=["webui/**", "gptme/server/**"],
        base_sha=c1,
        cwd=str(repo),
    )
    assert changed is True

    # c5 reverts c3 back to c1's webui tree: even though git diff c1..c5 is
    # empty, c3 may have deployed before failing e2e, so the rollback must run.
    (repo / "webui" / "app.ts").write_text("v1\n")
    _git(repo, "add", ".")
    _git(repo, "commit", "-m", "c5: revert broken webui")
    c5 = _git(repo, "rev-parse", "HEAD")

    changed, _ = ci_push_changed.should_run(
        repo="gptme/gptme",
        workflow="webui.yml",
        head_sha=c5,
        patterns=["webui/**", "gptme/server/**"],
        base_sha=c1,
        cwd=str(repo),
    )
    assert changed is True


def test_should_run_detects_rename_out_and_non_ascii_paths(tmp_path: Path) -> None:
    repo = _init_repo(tmp_path)
    (repo / "webui" / "src").mkdir(parents=True)
    (repo / "archive").mkdir()

    (repo / "webui" / "src" / "App.tsx").write_text("export const App = () => null;\n")
    _git(repo, "add", ".")
    _git(repo, "commit", "-m", "c1: initial webui")
    c1 = _git(repo, "rev-parse", "HEAD")

    # Pure rename out of webui/ must still match webui/** (--no-renames).
    _git(repo, "mv", "webui/src/App.tsx", "archive/App.tsx")
    _git(repo, "commit", "-m", "c2: move App.tsx out of webui")
    c2 = _git(repo, "rev-parse", "HEAD")

    changed, _ = ci_push_changed.should_run(
        repo="gptme/gptme",
        workflow="webui.yml",
        head_sha=c2,
        patterns=["webui/**"],
        base_sha=c1,
        cwd=str(repo),
    )
    assert changed is True

    # Non-ASCII filename under webui/ must not be C-quoted (-z).
    (repo / "webui" / "src" / "café.ts").write_text("export const x = 1;\n")
    _git(repo, "add", ".")
    _git(repo, "commit", "-m", "c3: add non-ascii webui file")
    c3 = _git(repo, "rev-parse", "HEAD")

    changed, _ = ci_push_changed.should_run(
        repo="gptme/gptme",
        workflow="webui.yml",
        head_sha=c3,
        patterns=["webui/**"],
        base_sha=c2,
        cwd=str(repo),
    )
    assert changed is True


def test_should_run_fails_open_when_baseline_missing_or_api_errors(
    tmp_path: Path,
) -> None:
    repo = _init_repo(tmp_path)
    (repo / "README.md").write_text("hi\n")
    _git(repo, "add", ".")
    _git(repo, "commit", "-m", "init")
    head = _git(repo, "rev-parse", "HEAD")

    with patch.object(ci_push_changed, "last_green_push_sha", return_value=None):
        changed, reason = ci_push_changed.should_run(
            repo="gptme/gptme",
            workflow="webui.yml",
            head_sha=head,
            patterns=["webui/**"],
            cwd=str(repo),
        )
    assert changed is True
    assert "failing open" in reason

    changed, reason = ci_push_changed.should_run(
        repo="gptme/gptme",
        workflow="webui.yml",
        head_sha=head,
        patterns=["webui/**"],
        base_sha="deadbeef" * 5,
        cwd=str(repo),
    )
    assert changed is True
    assert "failing open" in reason


def test_lint_workflow_drops_redundant_master_push_trigger() -> None:
    wf = yaml.safe_load((ROOT / ".github/workflows/lint.yml").read_text())
    triggers = wf[True]
    assert "push" not in triggers
    assert "merge_group" in triggers
    assert "pull_request" in triggers
    assert "workflow_dispatch" in triggers


def test_webui_workflow_has_push_gate_and_single_tsc() -> None:
    wf = yaml.safe_load((ROOT / ".github/workflows/webui.yml").read_text())
    assert "push-gate" in wf["jobs"]
    assert wf["jobs"]["push-gate"]["if"] == "github.event_name == 'push'"
    assert "push-gate" in wf["jobs"]["build"]["needs"]

    build_steps = {
        s.get("name"): s.get("run", "") for s in wf["jobs"]["build"]["steps"]
    }
    assert build_steps["Type check"].strip() == "npm run typecheck"
    assert build_steps["Lint"].strip() == "npx eslint ."
    assert build_steps["Build"].strip() == "npx vite build"

    # Guard against package.json drift: lint and build must add nothing beyond
    # the typecheck command already run in the Type check step.
    import json

    pkg_scripts = json.loads((ROOT / "webui/package.json").read_text())["scripts"]
    tc = pkg_scripts["typecheck"].strip()
    assert pkg_scripts["lint"].strip() == f"eslint . && {tc}"
    assert pkg_scripts["build"].strip() == f"{tc} && vite build"

    # e2e must bypass skipped-ancestor propagation from push-gate on PRs.
    e2e_if = wf["jobs"]["e2e"]["if"]
    assert "always()" in e2e_if
    assert "needs.build.result == 'success'" in e2e_if


def test_build_workflow_caches_webui_dist_outside_tags() -> None:
    wf = yaml.safe_load((ROOT / ".github/workflows/build.yml").read_text())
    pyinst_steps = wf["jobs"]["build-pyinstaller"]["steps"]
    cache_step = next(s for s in pyinst_steps if s.get("id") == "webui-dist-cache")
    assert cache_step["with"]["path"] == "webui/dist"
    assert "hashFiles('webui/**')" in cache_step["with"]["key"]
    assert "refs/tags/" in cache_step["if"]

    # Release signing job must always build fresh without restoring PR/push caches.
    release_steps = wf["jobs"]["release-macos-server"]["steps"]
    assert not any(s.get("id") == "webui-dist-cache" for s in release_steps)
