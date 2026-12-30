"""The macOS .dmg must be notarized and stapled before tauri-action uploads it.

Tauri notarizes the .app it bundles but not the .dmg around it (#7698).
"""

import json
import os
import subprocess
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "tauri/scripts/release-macos.sh"
WORKFLOW = ROOT / ".github/workflows/tauri.yml"
DMG = (
    "src-tauri/target/aarch64-apple-darwin/release/bundle/dmg/gptme_0.41.2_aarch64.dmg"
)


def _stub(path: Path, body: str) -> None:
    path.write_text("#!/bin/bash\nset -eu\n" + body, encoding="utf-8")
    path.chmod(0o755)


@pytest.mark.parametrize(
    "failure",
    [
        "",
        "missing-credentials",
        "build",
        "no-dmg",
        "two-dmgs",
        "rejected",
        "timeout",
        "submit-error",
        "staple",
        "spctl",
    ],
)
def test_release_macos_notarizes_dmg_before_upload(
    tmp_path: Path, failure: str
) -> None:
    project = tmp_path / "tauri"
    (project / "src-tauri").mkdir(parents=True)
    # A dmg left over from an earlier build must not be the one notarized.
    stale = project / DMG.replace("0.41.2", "0.41.1")
    stale.parent.mkdir(parents=True)
    stale.write_text("stale", encoding="utf-8")
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    _stub(
        bin_dir / "npm",
        'echo "tauri ${*:4}" >> "$LEDGER"\n'
        '[[ "$1 $2 $3 $4" == "run tauri -- build" ]]\n'
        '[[ "${*:5}" == "--target aarch64-apple-darwin" ]]\n'
        '[[ "$FAILURE" != build ]]\n'
        f'if [[ "$FAILURE" != no-dmg ]]; then mkdir -p "$(dirname {DMG})"; printf signed > {DMG}; fi\n'
        'if [[ "$FAILURE" == two-dmgs ]]; then mkdir -p src-tauri/target/release/bundle/dmg; '
        "printf x > src-tauri/target/release/bundle/dmg/other.dmg; fi\n",
    )
    accepted = json.dumps({"id": "sub-1", "status": "Accepted"})
    rejected = json.dumps({"id": "sub-1", "status": "Invalid"})
    in_progress = json.dumps({"id": "sub-1", "status": "In Progress"})
    _stub(
        bin_dir / "xcrun",
        'echo "$*" >> "$LEDGER"\n'
        'case "$1 $2" in\n'
        '"notarytool submit")\n'
        f'  [[ "$3" == {DMG} ]]\n'
        '  [[ " $* " == *" --apple-id id@example.com --password app-pw --team-id TEAM "* ]]\n'
        '  [[ " $* " == *" --wait "* ]]\n'
        '  if [[ "$FAILURE" == submit-error ]]; then echo boom >&2; exit 1; fi\n'
        f"  if [[ \"$FAILURE\" == rejected ]]; then echo '{rejected}'; exit 0; fi\n"
        f"  if [[ \"$FAILURE\" == timeout ]]; then echo '{in_progress}'; exit 1; fi\n"
        f"  echo '{accepted}' ;;\n"
        '"notarytool log") [[ "$3" == sub-1 ]] ;;\n'
        '"stapler staple")\n'
        '  [[ "$FAILURE" != staple ]]\n'
        '  printf stapled >> "$3" ;;\n'
        '"stapler validate")\n'
        '  [[ "$(cat "$3")" == signedstapled ]] ;;\n'
        "*) exit 99 ;;\n"
        "esac\n",
    )
    _stub(
        bin_dir / "spctl",
        'echo "spctl ${@: -1}" >> "$LEDGER"\n[[ "$FAILURE" != spctl ]]\n',
    )
    ledger = tmp_path / "ledger"
    env = {
        **os.environ,
        "PATH": f"{bin_dir}:{os.environ['PATH']}",
        "LEDGER": str(ledger),
        "FAILURE": failure,
        "APPLE_ID": "id@example.com",
        "APPLE_PASSWORD": "" if failure == "missing-credentials" else "app-pw",
        "APPLE_TEAM_ID": "TEAM",
    }
    result = subprocess.run(
        ["bash", str(SCRIPT), "build", "--target", "aarch64-apple-darwin"],
        cwd=project,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    events = (
        [e.split()[0:2] for e in ledger.read_text().splitlines()]
        if ledger.exists()
        else []
    )
    build = ["tauri", "build"]
    full = [
        build,
        ["notarytool", "submit"],
        ["stapler", "staple"],
        ["stapler", "validate"],
        ["spctl", DMG],
    ]
    if not failure:
        assert result.returncode == 0, result.stderr
        assert events == full
        assert (project / DMG).read_text() == "signedstapled"
        assert not stale.exists()
        return
    assert result.returncode != 0
    expected = {
        "missing-credentials": [],
        "build": [build],
        "no-dmg": [build],
        "two-dmgs": [build],
        # A rejected submission fetches the log and never staples.
        "rejected": [build, ["notarytool", "submit"], ["notarytool", "log"]],
        # --wait --timeout leaves the multi-word status "In Progress".
        "timeout": [build, ["notarytool", "submit"], ["notarytool", "log"]],
        "submit-error": [build, ["notarytool", "submit"]],
        "staple": full[:3],
        "spctl": full,
    }
    assert events == expected[failure]
    if failure in ("rejected", "timeout"):
        # The log fetch gets the submission id, the error the whole status.
        lines = ledger.read_text().splitlines()
        assert lines[-1].startswith("notarytool log sub-1 --apple-id"), lines[-1]
        status = "Invalid" if failure == "rejected" else "In Progress"
        assert f"ended with status {status}\n" in result.stderr


def test_signed_macos_release_runs_the_workflow_copy_of_the_script() -> None:
    steps = yaml.safe_load(WORKFLOW.read_text())["jobs"]["release"]["steps"]
    signed = next(
        s for s in steps if s.get("name") == "Build and publish release (signed macOS)"
    )
    # The workflow's copy, so re-dispatching a tag cut before the script
    # existed still notarizes; the action runs tauriScript from projectPath.
    assert signed["with"]["projectPath"] == "tauri"
    assert (
        signed["with"]["tauriScript"]
        == "bash ../.workflow-actions/tauri/scripts/release-macos.sh"
    )
    for var in ("APPLE_ID", "APPLE_PASSWORD", "APPLE_TEAM_ID"):
        assert var in signed["env"]
    checkout = next(s for s in steps if s.get("name") == "Check out workflow actions")
    assert checkout["with"]["path"] == ".workflow-actions"
    assert checkout["with"]["ref"] == "${{ github.workflow_sha }}"
    assert "tauri/scripts" in checkout["with"]["sparse-checkout"]
