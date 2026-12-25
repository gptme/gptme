"""The standalone macOS gptme-server is published only once signed and notarized.

The PyInstaller build carries only the linker's ad-hoc signature, so a copy
downloaded in a browser is refused by Gatekeeper (gptme/gptme#7213). The build
leg must not publish it; release-macos-server signs it with the Developer ID,
runs it again, notarizes it and only then uploads it.
"""

from pathlib import Path

import yaml

WORKFLOWS = Path(__file__).resolve().parents[1] / ".github/workflows"
TAG_CONDITION = "(startsWith(github.ref, 'refs/tags/v') || inputs.tag != '')"


def _jobs() -> dict:
    return yaml.safe_load((WORKFLOWS / "build.yml").read_text())["jobs"]


def _step_index(steps: list[dict], needle: str) -> int:
    (index,) = [i for i, s in enumerate(steps) if needle in s.get("run", "")]
    return index


def test_build_leg_does_not_publish_macos_binary() -> None:
    steps = _jobs()["build-pyinstaller"]["steps"]
    (upload,) = [s for s in steps if "gh release upload" in s.get("run", "")]
    condition = " ".join(upload["if"].split())
    assert TAG_CONDITION in condition
    assert "runner.os != 'macOS'" in condition


def test_macos_server_is_signed_and_notarized_before_upload() -> None:
    job = _jobs()["release-macos-server"]
    assert job["needs"] == ["build-pyinstaller"]
    assert job["runs-on"].startswith("macos")
    assert TAG_CONDITION in " ".join(job["if"].split())
    # The only environment whose secrets hold the Developer ID certificate.
    assert job["environment"] == "tauri-autoupdater-signing"
    assert "APPLE_CERTIFICATE" in job["env"]["HAS_APPLE_SIGNING"]

    steps = job["steps"]
    # Missing secrets stop the job before anything can be uploaded.
    gate = steps[0]
    assert gate["if"] == "env.HAS_APPLE_SIGNING != 'true'"
    assert "exit 1" in gate["run"]

    sign = _step_index(steps, "codesign --force")
    sign_run = steps[sign]["run"]
    for flag in (
        "--options runtime",
        "--timestamp",
        "--entitlements tauri/entitlements.plist",
        '--sign "$APPLE_SIGNING_IDENTITY"',
    ):
        assert flag in sign_run
    assert "Authority=Developer ID Application" in sign_run

    retest = _step_index(steps, "smoke_frozen_server.py")
    notarize = _step_index(steps, "notarytool submit")
    assert '"Accepted"' in steps[notarize]["run"]
    upload = _step_index(steps, "gh release upload")
    assert sign < retest < notarize < upload
    # Same asset name the build leg used to publish and the downloads page lists.
    assert "gptme-server-bin-${VERSION}-${OS_SUFFIX}.tar.gz" in steps[upload]["run"]
