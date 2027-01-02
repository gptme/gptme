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


@pytest.mark.skipif(not shutil.which("bash"), reason="requires bash")
def test_lint_typecheck_uses_incremental_mypy_on_pr_and_queue_and_warms_master_cache(
    tmp_path: Path,
) -> None:
    """PR and merge_group run incremental `make typecheck`; schedule warms master cache."""
    wf = yaml.safe_load((ROOT / ".github/workflows/lint.yml").read_text())
    triggers = wf[True]
    assert "push" not in triggers
    assert "schedule" in triggers
    assert wf["jobs"]["pre-commit"]["if"] == "github.event_name != 'schedule'"
    assert wf["jobs"]["zizmor"]["if"] == "github.event_name != 'schedule'"

    steps = wf["jobs"]["typecheck"]["steps"]
    cache_save = next(s for s in steps if s.get("name") == "Cache mypy")
    cache_restore = next(
        s for s in steps if s.get("name") == "Restore mypy cache (merge_group)"
    )
    assert cache_save["uses"] == "actions/cache@v6"
    assert "github.event_name != 'merge_group'" in cache_save["if"]
    assert cache_restore["uses"] == "actions/cache/restore@v6"
    assert "github.event_name == 'merge_group'" in cache_restore["if"]

    codecov = next(
        s for s in steps if s.get("name") == "Upload type coverage to Codecov"
    )
    assert "github.event_name == 'schedule'" in codecov["if"]
    assert "github.event_name == 'workflow_dispatch'" in codecov["if"]

    step = next(s for s in steps if s.get("name") == "Typecheck and check OpenAPI spec")
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    invoked = tmp_path / "make.log"
    stub_make = bin_dir / "make"
    stub_make.write_text(f'#!/bin/sh\necho "$*" >> {str(invoked)!r}\nexit 0\n')
    stub_make.chmod(stub_make.stat().st_mode | stat.S_IXUSR)

    clean_env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    for event_name, expected_target in (
        ("pull_request", "typecheck"),
        ("merge_group", "typecheck"),
        ("schedule", "typecheck-coverage"),
        ("workflow_dispatch", "typecheck-coverage"),
    ):
        if invoked.exists():
            invoked.unlink()
        env = {
            **clean_env,
            "PATH": f"{bin_dir}:{os.environ['PATH']}",
            "EVENT_NAME": event_name,
        }
        subprocess.run(
            ["bash", "-euo", "pipefail", "-c", step["run"]],
            cwd=tmp_path,
            env=env,
            capture_output=True,
            text=True,
            check=True,
        )
        targets = set(invoked.read_text().splitlines())
        assert targets == {"check-openapi", expected_target}, (event_name, targets)
