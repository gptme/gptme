"""The downloads snapshot is rebuilt after a release's assets are uploaded.

gptme.org/downloads/ is prerendered with the releases known at docs build time.
A build that ran before a new release (or its installers) existed keeps serving
the previous complete stable: isComplete() cannot see a release that is missing
from the built page entirely (gptme/gptme#6395). Each upload workflow
therefore dispatches the docs workflow on master when its release jobs end.
"""

from pathlib import Path

import pytest
import yaml

WORKFLOWS = Path(__file__).resolve().parents[1] / ".github/workflows"
TAG_CONDITION = "(startsWith(github.ref, 'refs/tags/v') || inputs.tag != '')"


def _load(name: str) -> dict:
    return yaml.safe_load((WORKFLOWS / name).read_text())


def _uploads_release_assets(job: dict) -> bool:
    return any(
        "gh release upload" in step.get("run", "") for step in job["steps"]
    ) or any("releaseId" in step.get("with", {}) for step in job["steps"])


@pytest.mark.parametrize("workflow", ["tauri.yml", "build.yml"])
def test_refresh_waits_for_every_upload_job(workflow: str) -> None:
    jobs = _load(workflow)["jobs"]
    uploaders = {name for name, job in jobs.items() if _uploads_release_assets(job)}
    assert uploaders, f"no release upload jobs found in {workflow}"

    refresh = jobs["refresh-downloads"]
    assert set(refresh["needs"]) == uploaders
    # Runs after failed uploads too (a partial upload is still newer than the
    # snapshot), but only for release runs, never for PRs or plain pushes.
    condition = " ".join(refresh["if"].split())
    assert condition.startswith("!cancelled() &&")
    assert TAG_CONDITION in condition
    assert refresh["permissions"] == {"actions": "write"}

    (step,) = refresh["steps"]
    # The production deploy always builds master, never the dispatching ref.
    assert step["run"].strip() == "gh workflow run docs.yml --ref master"
    assert "${{" not in step["run"]


def test_docs_dispatch_deploys_master() -> None:
    docs = _load("docs.yml")
    assert "workflow_dispatch" in docs[True]
    assert docs["jobs"]["deploy"]["if"] == "github.ref == 'refs/heads/master'"
    build_site = next(
        s for s in docs["jobs"]["build"]["steps"] if s.get("run") == "make site"
    )
    assert "GITHUB_TOKEN" in build_site["env"]
