"""Verify the macOS recovery route in the published workflow."""

import json
import subprocess
from pathlib import Path

import pytest
import yaml

WORKFLOW = Path(__file__).resolve().parents[1] / ".github/workflows/tauri.yml"


def test_macos_recovery_routes_only_to_macos() -> None:
    workflow = yaml.safe_load(WORKFLOW.read_text())
    inputs = workflow[True]["workflow_dispatch"]["inputs"]
    assert inputs["macos_only"]["default"] is False
    jobs = workflow["jobs"]
    for job, key, expected in (
        ("build", "include", [{"platform": "macos-latest", "args": "--bundles app"}]),
        ("build-sidecar", "os", ["macos-latest"]),
        (
            "release",
            "include",
            [{"platform": "macos-latest", "args": "--target aarch64-apple-darwin"}],
        ),
    ):
        expr = jobs[job]["strategy"]["matrix"][key]
        prefix = "${{ fromJson(inputs.macos_only && '"
        assert expr.startswith(prefix)
        assert json.loads(expr[len(prefix) :].split("'", 1)[0]) == expected
    for job in ("build-android", "release-android"):
        assert "!inputs.macos_only" in jobs[job]["if"]
    for job in ("build", "build-sidecar"):
        assert "validate-macos-recovery" in jobs[job]["needs"]
        assert "needs.validate-macos-recovery.result == 'success'" in jobs[job]["if"]
    assert "needs.build-sidecar.result == 'success'" in jobs["release"]["if"]


@pytest.mark.parametrize(
    ("ref", "tag", "valid"),
    [
        ("refs/heads/master", "v0.39.0", True),
        ("refs/heads/master", "v0.39.0.dev20261202", True),
        ("refs/heads/master", "", False),
        ("refs/heads/master", "master", False),
        ("refs/heads/feature", "v0.39.0", False),
    ],
)
def test_macos_recovery_validates_dispatch(ref: str, tag: str, valid: bool) -> None:
    workflow = yaml.safe_load(WORKFLOW.read_text())
    script = workflow["jobs"]["validate-macos-recovery"]["steps"][0]["run"]
    result = subprocess.run(
        ["bash", "-c", script], env={"GITHUB_REF": ref, "TAG": tag}, check=False
    )
    assert (result.returncode == 0) is valid
