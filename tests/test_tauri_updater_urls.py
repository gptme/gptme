"""latest.json must not send the desktop updater through api.github.com (#7195).

Anonymous downloads from REST asset URLs count against GitHub's 60 calls per
hour per IP and fail with 403 once a shared address has spent them.
"""

import json
import subprocess
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).parent.parent
SCRIPT = ROOT / "tauri/scripts/rewrite-updater-urls.py"
WORKFLOW = ROOT / ".github/workflows/tauri.yml"
REPO = "gptme/gptme"
API = f"https://api.github.com/repos/{REPO}/releases/assets"
DOWNLOAD = f"https://github.com/{REPO}/releases/download/v0.40.1"

# Taken from the published v0.40.1 release.
ASSETS = [
    (938724546, "gptme_0.40.1_amd64.AppImage"),
    (938722810, "gptme_0.40.1_amd64.deb"),
    (938957216, "gptme_0.40.1_aarch64.app.tar.gz"),
    (938724999, "gptme_0.40.1_amd64.AppImage.sig"),
    (938960000, "latest.json"),
]


def write_inputs(tmp_path: Path, platforms: dict[str, str]) -> tuple[Path, Path]:
    manifest = tmp_path / "latest.json"
    manifest.write_text(
        json.dumps(
            {
                "version": "0.40.1",
                "platforms": {
                    name: {"signature": f"sig-{name}", "url": url}
                    for name, url in platforms.items()
                },
            },
            indent=2,
        )
    )
    assets = tmp_path / "assets.jsonl"
    assets.write_text(
        "".join(
            json.dumps({"id": i, "name": n, "browser_download_url": f"{DOWNLOAD}/{n}"})
            + "\n"
            for i, n in ASSETS
        )
    )
    return manifest, assets


def run(manifest: Path, assets: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(SCRIPT), REPO, str(manifest), str(assets)],
        capture_output=True,
        text=True,
        check=False,
    )


def test_rewrites_api_urls_to_download_urls(tmp_path: Path) -> None:
    manifest, assets = write_inputs(
        tmp_path,
        {
            "linux-x86_64": f"{API}/938724546",
            "linux-x86_64-appimage": f"{API}/938724546",
            "linux-x86_64-deb": f"{API}/938722810",
            "darwin-aarch64": f"{API}/938957216",
        },
    )
    result = run(manifest, assets)
    assert result.returncode == 0, result.stderr
    assert result.stdout == "changed=true\n"
    data = json.loads(manifest.read_text())
    assert {k: v["url"] for k, v in data["platforms"].items()} == {
        "linux-x86_64": f"{DOWNLOAD}/gptme_0.40.1_amd64.AppImage",
        "linux-x86_64-appimage": f"{DOWNLOAD}/gptme_0.40.1_amd64.AppImage",
        "linux-x86_64-deb": f"{DOWNLOAD}/gptme_0.40.1_amd64.deb",
        "darwin-aarch64": f"{DOWNLOAD}/gptme_0.40.1_aarch64.app.tar.gz",
    }
    # Signatures cover the bytes, not the URL: they must stay untouched.
    assert data["platforms"]["linux-x86_64-deb"]["signature"] == "sig-linux-x86_64-deb"
    assert data["version"] == "0.40.1"


def test_second_run_changes_nothing(tmp_path: Path) -> None:
    """A macOS recovery run re-merges latest.json; already rewritten entries stay."""
    manifest, assets = write_inputs(
        tmp_path,
        {
            "linux-x86_64-deb": f"{DOWNLOAD}/gptme_0.40.1_amd64.deb",
            "darwin-aarch64": f"{API}/938957216",
        },
    )
    assert run(manifest, assets).stdout == "changed=true\n"
    before = manifest.read_text()
    result = run(manifest, assets)
    assert result.returncode == 0, result.stderr
    assert result.stdout == "changed=false\n"
    assert manifest.read_text() == before


def test_deleted_asset_is_an_error_not_a_guess(tmp_path: Path) -> None:
    """#4458: the manifest named an asset id the release no longer had."""
    manifest, assets = write_inputs(tmp_path, {"linux-x86_64": f"{API}/645357722"})
    before = manifest.read_text()
    result = run(manifest, assets)
    assert result.returncode == 1
    assert "645357722" in result.stderr
    assert manifest.read_text() == before


def test_url_outside_the_release_is_an_error(tmp_path: Path) -> None:
    manifest, assets = write_inputs(
        tmp_path,
        {
            "linux-x86_64": "https://api.github.com/repos/other/repo/releases/assets/938724546",
            "linux-x86_64-deb": f"{API}/938722810",
        },
    )
    before = manifest.read_text()
    result = run(manifest, assets)
    assert result.returncode == 1
    assert "linux-x86_64" in result.stderr
    assert manifest.read_text() == before


def test_workflow_rewrites_after_every_release_leg() -> None:
    jobs = yaml.safe_load(WORKFLOW.read_text())["jobs"]
    job = jobs["updater-urls"]
    assert job["needs"] == ["release"]
    # Runs after a partly failed release too, but not when nothing was released.
    assert "!cancelled()" in job["if"]
    assert "needs.release.result != 'skipped'" in job["if"]
    assert job["permissions"] == {"contents": "write"}
    checkout = job["steps"][0]
    assert checkout["with"]["ref"] == "${{ github.workflow_sha }}"
    assert checkout["with"]["sparse-checkout"] == "tauri/scripts"
    run_script = job["steps"][1]["run"]
    assert "tauri/scripts/rewrite-updater-urls.py" in run_script
    assert SCRIPT.exists()
    # Verify before publishing, then confirm the public copy is the new one.
    assert run_script.index("curl -fsSIL") < run_script.index("gh release upload")
    assert 'gh release upload "$TAG" "$1" --clobber' in run_script


def test_workflow_serializes_runs_that_publish_to_one_tag() -> None:
    workflow = yaml.safe_load(WORKFLOW.read_text())
    group = workflow["concurrency"]["group"]
    # A recovery dispatch for a tag must queue behind the run publishing it,
    # not overlap and overwrite its latest.json with a stale copy.
    assert "format('release-{0}', inputs.tag)" in group
    # A dispatch on `--ref v0.40.1` with no `tag` input publishes to the same
    # release as `-f tag=v0.40.1`, so it must land in the same group.
    assert "format('release-{0}', github.ref_name)" in group
    assert group.index("inputs.tag") < group.index("github.ref_name")
    assert group.index("github.ref_name") < group.index("github.run_id")
    assert workflow["concurrency"]["cancel-in-progress"] == (
        "${{ github.event_name == 'pull_request' }}"
    )


def test_macos_recovery_run_does_not_share_a_group_with_the_run_that_starts_it() -> (
    None
):
    workflow = yaml.safe_load(WORKFLOW.read_text())
    group = workflow["concurrency"]["group"]
    # `finish-release` dispatches `-f tag=TAG -f macos_only=true` and keeps
    # polling in its own run; in one `release-<tag>` group the retry could not
    # start before the run waiting for it had ended.
    assert (
        "inputs.macos_only && inputs.tag != '' && format('release-macos-{0}'" in group
    )
    assert group.index("release-macos-") < group.index(
        "format('release-{0}', inputs.tag)"
    )
    # The group must not be the plain release group for a macos_only run.
    assert "format('release-macos-{0}', inputs.tag)" in group
    # finish-release still waits for updater-urls, so the retry only starts once
    # latest.json has been written for the last time.
    assert "updater-urls" in workflow["jobs"]["finish-release"]["needs"]


def test_failed_upload_restores_the_original_manifest() -> None:
    job = yaml.safe_load(WORKFLOW.read_text())["jobs"]["updater-urls"]
    run_script = job["steps"][1]["run"]
    # --clobber deletes before it uploads; the original must be kept and put back.
    assert run_script.index(
        'cp "$dir/latest.json" "$dir/orig/latest.json"'
    ) < run_script.index("rewrite-updater-urls.py")
    assert run_script.index('upload "$dir/latest.json"') < run_script.index(
        'upload "$dir/orig/latest.json"'
    )
    assert "for attempt in 1 2 3" in run_script
