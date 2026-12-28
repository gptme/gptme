"""Which commit a scheduled dev release is made from (offline `gh`, real git)."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts/release_pick_source.py"

FAKE_GH = """#!/usr/bin/env python3
import json, os, subprocess, sys
data = json.load(open(os.environ["FAKE_GH_DATA"]))
url = sys.argv[2]
if "/check-runs" in url:
    checks = data["checks"][url.split("/commits/")[1].split("/")[0]]
    if checks == "error":
        sys.exit("gh: API rate limit exceeded")
    payload = {"check_runs": [
        {"app": {"slug": app}, "name": name, "conclusion": conclusion,
         "check_suite": {"id": suite}}
        for name, conclusion, app, suite in checks]}
elif "actions/runs?head_sha=" in url:
    payload = {"workflow_runs": [
        {"check_suite_id": suite, "name": name, "event": event}
        for suite, (name, event) in enumerate(data["runs"])]}
else:
    assert "workflows/test.yml/runs?event=schedule" in url, url
    payload = {"workflow_runs": data["nightlies"]}
query = sys.argv[sys.argv.index("--jq") + 1]
sys.exit(subprocess.run(
    ["jq", "-r", query], input=json.dumps(payload), text=True).returncode)
"""


# Workflow runs on every commit; a check belongs to one of them by index.
RUNS = [
    ("Lint", "push"),
    ("Test", "merge_group"),
    ("Test", "schedule"),
    ("Test", "workflow_dispatch"),
    ("Model Freshness", "schedule"),
]


def check(
    conclusion: str | None,
    name: str = "Lint",
    app: str = "github-actions",
    run: tuple[str, str] = ("Lint", "push"),
) -> list:
    return [name, conclusion, app, RUNS.index(run)]


GREEN = [check("success"), check("skipped", "Docker")]
# What a macOS job looks like that never got a runner.
CANCELLED = [check("success"), check("cancelled", "PyInstaller on macos-latest")]
RUNNING = [check("success"), check(None, "WebUI")]
FAILED = [check("failure"), check("cancelled", "PyInstaller on macos-latest")]


# Commits are c0 (oldest) to c4 (HEAD); the nightly ran on c1.
@pytest.mark.parametrize(
    ("checks", "expected"),
    [
        pytest.param({}, "c4", id="green-head"),
        pytest.param({"c4": RUNNING}, "c3", id="head-running"),
        pytest.param({"c4": RUNNING, "c3": CANCELLED}, "c2", id="no-runner"),
        pytest.param({"c4": []}, "c3", id="checks-not-started"),
        pytest.param({"c4": FAILED}, "c4", id="red-head-blocks"),
        pytest.param({"c4": RUNNING, "c3": FAILED}, "c4", id="red-parent-blocks"),
        pytest.param(
            {"c4": RUNNING, "c3": RUNNING, "c2": RUNNING}, "c1", id="nightly-commit"
        ),
        pytest.param(
            {"c4": RUNNING, "c3": RUNNING, "c2": RUNNING, "c1": RUNNING},
            "c4",
            id="never-before-the-nightly",
        ),
        pytest.param({"c4": RUNNING, "c3": "error"}, "c4", id="api-error"),
        pytest.param(
            {"c4": [*GREEN, check("failure", "API tests with some/model")]},
            "c4",
            id="api-tests-ignored",
        ),
        pytest.param(
            {"c4": RUNNING, "c3": [*GREEN, check("failure", "bot", "other-app")]},
            "c3",
            id="other-apps-ignored",
        ),
        # The pre-flight does not count these either.
        pytest.param(
            {
                "c4": RUNNING,
                "c3": [*GREEN, check("failure", run=("Model Freshness", "schedule"))],
            },
            "c3",
            id="other-scheduled-workflow-ignored",
        ),
        *(
            pytest.param(
                {"c4": RUNNING, "c3": [*GREEN, check("failure", run=("Test", event))]},
                "c4",
                id=f"red-{event}-test-blocks",
            )
            for event in ("merge_group", "schedule", "workflow_dispatch")
        ),
    ],
)
def test_pick(tmp_path: Path, checks: dict, expected: str) -> None:
    assert pick(tmp_path, checks, [("c1", "completed", 1)]) == expected


@pytest.mark.parametrize(
    ("nightlies", "expected"),
    [
        pytest.param([], "c4", id="none"),
        # First attempt still running: the older nightly is the newest result.
        pytest.param(
            [("c4", "in_progress", 1), ("c1", "completed", 1)], "c2", id="running"
        ),
        # A re-run in progress stays selected, as in the pre-flight.
        pytest.param(
            [("c3", "in_progress", 2), ("c1", "completed", 1)], "c4", id="re-run"
        ),
    ],
)
def test_nightly_selection(tmp_path: Path, nightlies: list, expected: str) -> None:
    checks = {"c4": RUNNING, "c3": RUNNING}
    assert pick(tmp_path, checks, nightlies) == expected


def pick(tmp_path: Path, checks: dict, nightlies: list) -> str:
    def git(*args: str) -> str:
        config = ["user.name=t", "user.email=t@example.com", "commit.gpgsign=false"]
        flags = [arg for item in config for arg in ("-c", item)]
        return subprocess.check_output(
            ["git", *flags, *args], cwd=tmp_path, text=True
        ).strip()

    git("init", "-q")
    shas = {}
    for name in ("c0", "c1", "c2", "c3", "c4"):
        git("commit", "-q", "--allow-empty", "--no-verify", "-m", name)
        shas[name] = git("rev-parse", "HEAD")

    data = tmp_path / "data.json"
    data.write_text(
        json.dumps(
            {
                "checks": {sha: checks.get(name, GREEN) for name, sha in shas.items()},
                "runs": RUNS,
                "nightlies": [
                    {"head_sha": shas[name], "status": status, "run_attempt": attempt}
                    for name, status, attempt in nightlies
                ],
            }
        )
    )
    fake_gh = tmp_path / "gh"
    fake_gh.write_text(FAKE_GH)
    fake_gh.chmod(0o755)
    result = subprocess.run(
        [sys.executable, str(SCRIPT), shas["c4"]],
        cwd=tmp_path,
        env={
            **os.environ,
            "PATH": f"{tmp_path}:{os.environ['PATH']}",
            "GH_REPO": "gptme/gptme",
            "FAKE_GH_DATA": str(data),
        },
        capture_output=True,
        text=True,
        check=True,
    )
    return {sha: name for name, sha in shas.items()}[result.stdout.strip()]


def test_only_a_scheduled_run_picks_and_the_preflight_judges_it() -> None:
    workflow = (ROOT / ".github/workflows/release.yml").read_text()
    step = workflow.split("      - name: Pick the commit", 1)[1]
    step = step.split("      - name: Resolve release source", 1)[0]
    assert "if: github.event_name == 'schedule'" in step
    assert "SOURCE_REF: ${{ inputs.source_ref || steps.pick.outputs.sha }}" in workflow
