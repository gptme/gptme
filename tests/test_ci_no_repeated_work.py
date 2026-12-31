"""Work that CI jobs leave out must still be covered somewhere else."""

from __future__ import annotations

import json
import os
import shutil
import stat
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parent.parent


def test_lint_runs_in_the_merge_queue_not_again_on_master() -> None:
    wf = yaml.safe_load((ROOT / ".github/workflows/lint.yml").read_text())
    triggers = wf[True]
    assert "push" not in triggers
    assert {"merge_group", "pull_request", "workflow_dispatch"} <= set(triggers)


def test_webui_build_runs_tsc_once() -> None:
    wf = yaml.safe_load((ROOT / ".github/workflows/webui.yml").read_text())
    steps = {s.get("name"): s.get("run", "") for s in wf["jobs"]["build"]["steps"]}
    assert steps["Type check"].strip() == "npm run typecheck"
    assert steps["Lint"].strip() == "npx eslint ."
    assert steps["Build"].strip() == "npx vite build"

    # The npm scripts must hold nothing else that these steps would miss.
    scripts = json.loads((ROOT / "webui/package.json").read_text())["scripts"]
    typecheck = scripts["typecheck"].strip()
    assert scripts["lint"].strip() == f"eslint . && {typecheck}"
    assert scripts["build"].strip() == f"{typecheck} && vite build"


def test_built_webui_is_cached_by_its_inputs_and_never_for_releases() -> None:
    wf = yaml.safe_load((ROOT / ".github/workflows/build.yml").read_text())
    steps = wf["jobs"]["build-pyinstaller"]["steps"]
    cache = next(s for s in steps if s.get("id") == "webui-dist-cache")
    assert cache["with"]["path"] == "webui/dist"
    assert "hashFiles('webui/**', 'media/chime.wav')" in cache["with"]["key"]
    assert "refs/tags/" in cache["if"]

    release_steps = wf["jobs"]["release-macos-server"]["steps"]
    assert not any(s.get("id") == "webui-dist-cache" for s in release_steps)


def _install_stub_gh(
    tmp_path: Path, responses: dict[str, list[dict[str, object]]]
) -> tuple[Path, Path]:
    """Create a stub `gh` binary returning canned run lists and logging cancel POSTs."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    cancelled_log = tmp_path / "cancelled.txt"
    responses_path = tmp_path / "responses.json"
    responses_path.write_text(json.dumps(responses))

    gh_script = bin_dir / "gh"
    gh_script.write_text(
        f"""#!{sys.executable}
import json, sys
args = sys.argv[1:]
responses = json.loads(open({str(responses_path)!r}).read())
if args[:3] == ["api", "-X", "POST"]:
    with open({str(cancelled_log)!r}, "a") as fh:
        fh.write(args[3] + "\\n")
    sys.exit(0)
if args[:1] == ["api"]:
    endpoint = args[1]
    if endpoint in responses:
        print(json.dumps({{"workflow_runs": responses[endpoint]}}))
        sys.exit(0)
sys.exit(1)
"""
    )
    gh_script.chmod(gh_script.stat().st_mode | stat.S_IXUSR)
    return bin_dir, cancelled_log


def test_merge_group_shards_fail_fast_only_in_merge_group() -> None:
    wf = yaml.safe_load((ROOT / ".github/workflows/test.yml").read_text())
    expected = "${{ github.event_name == 'merge_group' }}"
    assert wf["jobs"]["test-no-api-shard"]["strategy"]["fail-fast"] == expected
    assert wf["jobs"]["test-minimal-shard"]["strategy"]["fail-fast"] == expected


@pytest.mark.skipif(
    not (shutil.which("bash") and shutil.which("jq")),
    reason="requires bash and jq",
)
def test_merge_group_cancels_only_older_superseded_runs_for_same_pr(
    tmp_path: Path,
) -> None:
    wf = yaml.safe_load((ROOT / ".github/workflows/test.yml").read_text())
    changes = wf["jobs"]["changes"]
    assert changes["permissions"]["actions"] == "write"
    step = next(
        s
        for s in changes["steps"]
        if s.get("name") == "Cancel superseded merge_group Test runs"
    )
    assert step["if"] == "github.event_name == 'merge_group'"
    assert step["continue-on-error"] is True

    responses = {
        "repos/gptme/gptme/actions/workflows/test.yml/runs?event=merge_group&status=in_progress&per_page=100": [
            {
                "id": 1001,
                "run_number": 500,
                "head_branch": "gh-readonly-queue/master/pr-77-oldsha1",
                "head_sha": "sha_old_1",
            },
            {
                # Different PR whose number starts with 77 — must NOT match.
                "id": 1002,
                "run_number": 501,
                "head_branch": "gh-readonly-queue/master/pr-774-other",
                "head_sha": "sha_774",
            },
            {
                # Newer run racing ahead — must NOT be cancelled.
                "id": 1005,
                "run_number": 506,
                "head_branch": "gh-readonly-queue/master/pr-77-newersha",
                "head_sha": "sha_newer",
            },
            {
                # Same head SHA (e.g. re-run) — must NOT be cancelled.
                "id": 1003,
                "run_number": 503,
                "head_branch": "gh-readonly-queue/master/pr-77-cursha",
                "head_sha": "sha_current",
            },
            {
                # Current run itself — must NOT be cancelled.
                "id": 1004,
                "run_number": 505,
                "head_branch": "gh-readonly-queue/master/pr-77-cursha",
                "head_sha": "sha_current",
            },
        ],
        "repos/gptme/gptme/actions/workflows/test.yml/runs?event=merge_group&status=queued&per_page=100": [
            {
                "id": 1000,
                "run_number": 499,
                "head_branch": "gh-readonly-queue/master/pr-77-oldsha0",
                "head_sha": "sha_old_0",
            },
        ],
    }
    bin_dir, cancelled_log = _install_stub_gh(tmp_path, responses)
    env = {
        **os.environ,
        "PATH": f"{bin_dir}:{os.environ['PATH']}",
        "REPO": "gptme/gptme",
        "REF_NAME": "gh-readonly-queue/master/pr-77-cursha",
        "CURRENT_RUN_ID": "1004",
        "CURRENT_RUN_NUMBER": "505",
        "CURRENT_SHA": "sha_current",
    }
    proc = subprocess.run(
        ["bash", "-euo", "pipefail", "-c", step["run"]],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    assert "Cancelled 2 superseded merge_group Test run(s)." in proc.stdout
    assert cancelled_log.read_text().splitlines() == [
        "repos/gptme/gptme/actions/runs/1001/cancel",
        "repos/gptme/gptme/actions/runs/1000/cancel",
    ]

    # Non-matching ref is a clean no-op.
    cancelled_log.unlink()
    env_noop = {**env, "REF_NAME": "master"}
    subprocess.run(
        ["bash", "-euo", "pipefail", "-c", step["run"]],
        env=env_noop,
        capture_output=True,
        text=True,
        check=True,
    )
    assert not cancelled_log.exists()

    # Transient API failure on one status query still cancels matching runs in the other.
    partial_dir = tmp_path / "partial"
    partial_dir.mkdir()
    bin_partial, partial_log = _install_stub_gh(
        partial_dir,
        {
            "repos/gptme/gptme/actions/workflows/test.yml/runs?event=merge_group&status=queued&per_page=100": [
                {
                    "id": 1009,
                    "run_number": 498,
                    "head_branch": "gh-readonly-queue/master/pr-77-oldsha9",
                    "head_sha": "sha_old_9",
                },
            ],
        },
    )
    env_partial = {**env, "PATH": f"{bin_partial}:{os.environ['PATH']}"}
    subprocess.run(
        ["bash", "-euo", "pipefail", "-c", step["run"]],
        env=env_partial,
        capture_output=True,
        text=True,
        check=True,
    )
    assert partial_log.read_text().splitlines() == [
        "repos/gptme/gptme/actions/runs/1009/cancel",
    ]


@pytest.mark.skipif(
    not (shutil.which("bash") and shutil.which("jq")),
    reason="requires bash and jq",
)
def test_lint_failure_in_merge_group_cancels_matching_sha_test_run(
    tmp_path: Path,
) -> None:
    wf = yaml.safe_load((ROOT / ".github/workflows/lint.yml").read_text())
    job = wf["jobs"]["cancel-doomed-tests"]
    assert set(job["needs"]) == {"pre-commit", "zizmor", "typecheck"}
    assert job["if"] == "failure() && github.event_name == 'merge_group'"
    assert job["continue-on-error"] is True
    assert job["permissions"] == {"actions": "write"}

    step = job["steps"][0]
    responses = {
        "repos/gptme/gptme/actions/workflows/test.yml/runs?event=merge_group&status=in_progress&per_page=100": [
            {"id": 2001, "head_sha": "deadbeef"},
            {"id": 2002, "head_sha": "other_sha"},
        ],
        "repos/gptme/gptme/actions/workflows/test.yml/runs?event=merge_group&status=queued&per_page=100": [
            {"id": 2003, "head_sha": "deadbeef"},
        ],
    }
    bin_dir, cancelled_log = _install_stub_gh(tmp_path, responses)
    env = {
        **os.environ,
        "PATH": f"{bin_dir}:{os.environ['PATH']}",
        "REPO": "gptme/gptme",
        "HEAD_SHA": "deadbeef",
    }
    proc = subprocess.run(
        ["bash", "-euo", "pipefail", "-c", step["run"]],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    assert "Cancelled 2 doomed merge_group Test run(s)." in proc.stdout
    assert cancelled_log.read_text().splitlines() == [
        "repos/gptme/gptme/actions/runs/2001/cancel",
        "repos/gptme/gptme/actions/runs/2003/cancel",
    ]


def test_webui_master_changes_pathspecs_cover_pull_request_paths() -> None:
    """Master change detection covers pull_request.paths, plus all of gptme/."""
    wf = yaml.safe_load((ROOT / ".github/workflows/webui.yml").read_text())
    pr_paths = wf[True]["pull_request"]["paths"]
    expected_pathspecs = [p[:-2] if p.endswith("/**") else p for p in pr_paths]
    # e2e runs the whole package, but PRs outside gptme/server/ don't start it.
    expected_pathspecs[expected_pathspecs.index("gptme/server/")] = "gptme/"

    changes = wf["jobs"]["changes"]
    assert changes["if"] == "github.event_name == 'push'"
    assert changes["permissions"] == {"contents": "read", "actions": "read"}

    build = wf["jobs"]["build"]
    assert build["needs"] == "changes"
    assert (
        build["if"]
        == "${{ !cancelled() && needs.changes.result != 'failure' && needs.changes.outputs.run != 'false' }}"
    )

    # Without a status function, GitHub adds success(), which is false whenever
    # `changes` was skipped, so e2e would silently never run on PRs.
    e2e = wf["jobs"]["e2e"]
    assert e2e["needs"] == "build"
    assert (
        e2e["if"]
        == "${{ !cancelled() && needs.build.result == 'success' && (github.event_name != 'pull_request' || github.event.pull_request.draft == false) }}"
    )
    # deploy keeps the implicit success(): `changes` always runs on push.
    assert "github.event_name == 'push'" in wf["jobs"]["deploy"]["if"]

    step = next(s for s in changes["steps"] if s.get("id") == "check")
    assert step["working-directory"] == "."
    script = step["run"]
    # Extract the pathspecs listed after `git diff --quiet "$base_sha" "$HEAD_SHA" --`.
    after = script.split('git diff --quiet "$base_sha" "$HEAD_SHA" --', 1)[1]
    before_then = after.split("\nthen", 1)[0]
    actual_pathspecs = [
        tok.strip() for tok in before_then.replace("\\", " ").split() if tok.strip()
    ]
    assert actual_pathspecs == expected_pathspecs


@pytest.mark.skipif(
    not (shutil.which("bash") and shutil.which("jq") and shutil.which("git")),
    reason="requires bash, jq, and git",
)
def test_webui_master_changes_gate_behavior(tmp_path: Path) -> None:
    """Execute webui.yml's master change-detection step verbatim against a real git repo."""
    wf = yaml.safe_load((ROOT / ".github/workflows/webui.yml").read_text())
    step = next(s for s in wf["jobs"]["changes"]["steps"] if s.get("id") == "check")
    script = step["run"]

    repo_dir = tmp_path / "repo"
    repo_dir.mkdir()

    clean_env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    git_env = {
        **clean_env,
        "GIT_CONFIG_NOSYSTEM": "1",
        "GIT_CONFIG_GLOBAL": "/dev/null",
        "GIT_AUTHOR_NAME": "CI",
        "GIT_AUTHOR_EMAIL": "ci@example.com",
        "GIT_COMMITTER_NAME": "CI",
        "GIT_COMMITTER_EMAIL": "ci@example.com",
    }

    def git(*args: str) -> str:
        return subprocess.run(
            ["git", *args],
            cwd=repo_dir,
            env=git_env,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()

    git("init", "-b", "master")

    def commit_file(rel: str, content: str, msg: str) -> str:
        target = repo_dir / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content)
        git("add", rel)
        git("commit", "--no-verify", "-m", msg)
        return git("rev-parse", "HEAD")

    c1 = commit_file("webui/src/App.tsx", "v1\n", "initial webui")
    c2 = commit_file("tests/test_shell.py", "v1\n", "unrelated test change")
    c3 = commit_file("gptme/tools/shell.py", "v1\n", "package change outside server")
    c4 = commit_file("docs/index.rst", "v1\n", "docs only after package change")

    def run_gate(
        case_name: str, head_sha: str, runs: list[dict[str, object]] | None
    ) -> str:
        case_dir = tmp_path / case_name
        case_dir.mkdir()
        endpoint = "repos/gptme/gptme/actions/workflows/webui.yml/runs?branch=master&event=push&status=completed&per_page=20"
        responses = {} if runs is None else {endpoint: runs}
        bin_dir, _ = _install_stub_gh(case_dir, responses)
        gh_out = case_dir / "github_output.txt"
        gh_out.write_text("")
        env = {
            **clean_env,
            "GIT_CONFIG_NOSYSTEM": "1",
            "GIT_CONFIG_GLOBAL": "/dev/null",
            "PATH": f"{bin_dir}:{os.environ['PATH']}",
            "HEAD_SHA": head_sha,
            "CURRENT_RUN_ID": "9999",
            "REPO": "gptme/gptme",
            "REF_NAME": "master",
            "GITHUB_OUTPUT": str(gh_out),
        }
        subprocess.run(
            ["bash", "-euo", "pipefail", "-c", script],
            cwd=repo_dir,
            env=env,
            capture_output=True,
            text=True,
            check=True,
        )
        lines = dict(
            line.split("=", 1)
            for line in gh_out.read_text().splitlines()
            if "=" in line
        )
        return lines["run"]

    # 1. Unchanged WebUI/gptme inputs since last green run (ignoring cancelled intermediate) -> skip.
    assert (
        run_gate(
            "skip_unchanged",
            c2,
            [
                {"id": 9999, "conclusion": "success", "head_sha": c2},
                {"id": 5002, "conclusion": "cancelled", "head_sha": c2},
                {"id": 5001, "conclusion": "success", "head_sha": c1},
            ],
        )
        == "false"
    )

    # 2. Intermediate package change across a cancelled run -> must run even on docs-only HEAD.
    assert (
        run_gate(
            "detect_across_cancelled",
            c4,
            [
                {"id": 6002, "conclusion": "cancelled", "head_sha": c3},
                {"id": 6001, "conclusion": "success", "head_sha": c2},
            ],
        )
        == "true"
    )

    # 3. Last non-cancelled run failed -> must run even when HEAD changed only unrelated files.
    assert (
        run_gate(
            "fail_open_after_failure",
            c2,
            [
                {"id": 7002, "conclusion": "cancelled", "head_sha": c2},
                {"id": 7001, "conclusion": "failure", "head_sha": c1},
            ],
        )
        == "true"
    )

    # 4. GitHub API error -> fail open.
    assert run_gate("fail_open_api_error", c2, None) == "true"

    # 5. Unknown/non-ancestor baseline SHA -> fail open.
    assert (
        run_gate(
            "fail_open_unknown_sha",
            c2,
            [{"id": 8001, "conclusion": "success", "head_sha": "0" * 40}],
        )
        == "true"
    )

    # 6. All returned runs were cancelled -> fail open.
    assert (
        run_gate(
            "fail_open_all_cancelled",
            c2,
            [{"id": 9001, "conclusion": "cancelled", "head_sha": c1}],
        )
        == "true"
    )
