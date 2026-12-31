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


def test_release_jobs_do_not_require_the_desktop_build_matrix() -> None:
    """A starved macOS `build` leg must not skip Linux, Windows or Android.

    `build` is a matrix. GitHub ANDs its cells, so one cancelled macos-latest
    runner makes needs.build.result != 'success' and used to skip every
    publisher, including platforms whose own build passed.
    """
    jobs = yaml.safe_load(WORKFLOW.read_text())["jobs"]
    for name in ("release", "release-android"):
        job = jobs[name]
        assert "needs.build.result" not in job["if"]
        assert "build" not in job["needs"]
    assert jobs["release"]["needs"] == ["lint", "test", "build-sidecar"]
    assert jobs["release-android"]["needs"] == ["lint", "test", "build-android"]
    linux_verify = next(
        step
        for step in jobs["build"]["steps"]
        if isinstance(step, dict)
        and step.get("name") == "Verify packaged Linux callback dispatch"
    )
    assert (
        ".workflow-actions/tauri/scripts/verify-linux-callback.sh"
        in linux_verify["run"]
    )
    workflow_actions = next(
        step
        for step in jobs["build"]["steps"]
        if isinstance(step, dict) and step.get("name") == "Check out workflow actions"
    )
    sparse = workflow_actions["with"]["sparse-checkout"]
    assert "tauri/scripts" in sparse
    assert workflow_actions["with"]["ref"] == "${{ github.workflow_sha }}"
    release_script = (
        Path(__file__).resolve().parents[1] / "tauri/scripts/release-appimage.sh"
    )
    assert "verify-linux-callback.sh" in release_script.read_text()


def test_linux_callback_check_runs_only_on_the_linux_release_leg() -> None:
    """The verifier hangs off tauriScript, so macOS/Windows legs never run it.

    release-appimage.sh is the only caller in the release job, and the matrix
    sets tauriScript to it for ubuntu-24.04 alone (empty string elsewhere,
    which makes tauri-action use its default build). The verifier ships in the
    same tree as release-appimage.sh, so a tag that has one has the other.
    """
    root = Path(__file__).resolve().parents[1]
    steps = yaml.safe_load(WORKFLOW.read_text())["jobs"]["release"]["steps"]
    script_steps = [s for s in steps if "tauriScript" in (s.get("with") or {})]
    # Real expressions from the workflow, not a paraphrase. The signed macOS
    # step has its own dmg-notarizing script, which never runs the verifier.
    assert [s["with"]["tauriScript"] for s in script_steps] == [
        "bash ../.workflow-actions/tauri/scripts/release-macos.sh",
        "${{ matrix.platform == 'ubuntu-24.04' && 'bash scripts/release-appimage.sh' || '' }}",
    ]
    assert (
        "verify-linux-callback"
        not in (root / "tauri/scripts/release-macos.sh").read_text()
    )
    # No release step invokes the verifier directly; only the Linux script does.
    assert not [s for s in steps if "verify-linux-callback" in s.get("run", "")]
    assert (
        "verify-linux-callback.sh"
        in (root / "tauri/scripts/release-appimage.sh").read_text()
    )
    assert (root / "tauri/scripts/verify-linux-callback.sh").is_file()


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
