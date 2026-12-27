"""The standalone macOS gptme-server is published only once signed and notarized.

An ad-hoc signed binary downloaded in a browser is refused by Gatekeeper
(gptme/gptme#7213). On releases, build-pyinstaller builds no macOS binary and
publishes none; release-macos-server builds it with PyInstaller signing every
bundled library with the Developer ID, runs it, notarizes it and only then
uploads it.
"""

from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
WORKFLOWS = ROOT / ".github/workflows"
TAG_CONDITION = "(startsWith(github.ref, 'refs/tags/v') || inputs.tag != '')"


def _jobs(workflow: str = "build.yml") -> dict:
    return yaml.safe_load((WORKFLOWS / workflow).read_text())["jobs"]


def _step_index(steps: list[dict], needle: str) -> int:
    (index,) = [
        i
        for i, s in enumerate(steps)
        if needle in s.get("run", "") or needle == s.get("name")
    ]
    return index


def test_build_leg_does_not_build_or_publish_macos_on_releases() -> None:
    job = _jobs()["build-pyinstaller"]
    matrix = job["strategy"]["matrix"]["os"]
    # Releases (a tag input or a tag ref) take the Ubuntu-only branch.
    assert "inputs.tag != ''" in matrix
    assert "startsWith(github.ref, 'refs/tags/v')" in matrix
    assert "&& '[\"ubuntu-latest\"]' ||" in matrix

    (upload,) = [s for s in job["steps"] if "gh release upload" in s.get("run", "")]
    condition = " ".join(upload["if"].split())
    assert TAG_CONDITION in condition
    assert "runner.os != 'macOS'" in condition


def test_spec_takes_signing_identity_from_environment() -> None:
    spec = (ROOT / "scripts/pyinstaller/gptme-server.spec").read_text()
    assert "codesign_identity=os.environ.get('GPTME_CODESIGN_IDENTITY') or None" in spec
    assert (
        "entitlements_file=os.environ.get('GPTME_CODESIGN_ENTITLEMENTS') or None"
        in spec
    )


def test_macos_server_is_signed_and_notarized_before_upload() -> None:
    job = _jobs()["release-macos-server"]
    assert job["runs-on"].startswith("macos")
    assert job["if"] == TAG_CONDITION.strip("()")
    # The only environment whose secrets hold the Developer ID certificate.
    assert job["environment"] == "tauri-autoupdater-signing"
    assert "APPLE_CERTIFICATE" in job["env"]["HAS_APPLE_SIGNING"]

    steps = job["steps"]
    # Missing secrets stop the job before anything is built or uploaded.
    gate = steps[0]
    assert gate["if"] == "env.HAS_APPLE_SIGNING != 'true'"
    assert "exit 1" in gate["run"]

    # Only a published release's tag is built and signed, never a ref named
    # in a dispatch input.
    tag = _step_index(steps, "Resolve release tag")
    assert "^v[0-9]" in steps[tag]["run"]
    assert 'gh release view "$TAG"' in steps[tag]["run"]
    checkout = next(
        i
        for i, s in enumerate(steps)
        if s.get("uses", "").startswith("actions/checkout")
    )
    assert steps[checkout]["with"]["ref"] == "refs/tags/${{ steps.tag.outputs.tag }}"
    assert tag < checkout

    keychain = _step_index(steps, "Import Apple Developer certificate")
    build = _step_index(steps, "make build-server-exe")
    assert steps[build]["env"]["GPTME_CODESIGN_IDENTITY"] == (
        "${{ env.APPLE_SIGNING_IDENTITY }}"
    )
    assert steps[build]["env"]["GPTME_CODESIGN_ENTITLEMENTS"] == (
        "tauri/entitlements.plist"
    )
    lock = _step_index(steps, "security lock-keychain build.keychain || true")
    assert steps[lock]["if"] == "always()"

    verify = _step_index(steps, "Verify signature")
    assert "Authority=Developer ID Application" in steps[verify]["run"]
    assert "(runtime)" in steps[verify]["run"]
    retest = _step_index(
        steps, "python3 scripts/smoke_frozen_server.py dist/gptme-server"
    )
    notarize = _step_index(steps, "Notarize executable")
    assert '"Accepted"' in steps[notarize]["run"]
    upload = _step_index(steps, "Upload to GitHub release")
    assert keychain < build < lock < verify < retest < notarize < upload
    # Same asset name the build leg used to publish and the downloads page lists.
    assert "gptme-server-bin-${VERSION}-${OS_SUFFIX}.tar.gz" in steps[upload]["run"]


def test_desktop_app_server_is_built_with_signed_libraries() -> None:
    """The copy inside gptme.app needs the same signing as the standalone one.

    The release job signs only the finished file, which left every packed
    library ad hoc signed in the released apps up to v0.41.1.
    """
    job = _jobs("tauri.yml")["build-sidecar"]
    # Releases only, and only the macOS leg may read the signing secrets.
    assert TAG_CONDITION in " ".join(job["if"].split())
    assert job["environment"] == (
        "${{ matrix.os == 'macos-latest' && 'tauri-autoupdater-signing' || '' }}"
    )
    assert "matrix.os == 'macos-latest' &&" in job["env"]["HAS_APPLE_SIGNING"]

    steps = job["steps"]
    install = _step_index(steps, "Install dependencies")
    keychain = _step_index(steps, "Import Apple Developer certificate (macOS)")
    build = _step_index(steps, "make build-server-exe")
    lock = _step_index(steps, "Lock signing keychain")
    verify = _step_index(steps, "Verify library signatures (macOS)")
    upload = _step_index(steps, "Upload sidecar artifact")
    assert install < keychain < build < lock < verify < upload

    for i in (keychain, verify):
        assert steps[i]["if"] == "env.HAS_APPLE_SIGNING == 'true'"
    assert 'gh release view "$TAG"' in steps[keychain]["run"]
    assert steps[build]["env"]["GPTME_CODESIGN_IDENTITY"] == (
        "${{ env.APPLE_SIGNING_IDENTITY }}"
    )
    assert (
        "tauri/entitlements.plist" in steps[build]["env"]["GPTME_CODESIGN_ENTITLEMENTS"]
    )
    assert "always()" in steps[lock]["if"]
