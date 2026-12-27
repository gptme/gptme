"""Point latest.json at github.com download URLs instead of REST API asset URLs.

tauri-action writes each updater URL as
https://api.github.com/repos/OWNER/REPO/releases/assets/ID. An anonymous
download from that address counts against GitHub's 60 REST calls per hour per
IP, so behind a shared address (office, VPN, carrier NAT) the updater fails
with 403 (gptme/gptme#7195). The asset's browser_download_url is served
without that limit.

Each URL is resolved by asset id, so it names the file the release holds now.
An id the release no longer has (a deleted or replaced asset, see
gptme/gptme#4458) is an error rather than a guess. The minisign signature
covers the file's bytes, not its URL, so signatures stay valid.

Usage: rewrite-updater-urls.py OWNER/REPO LATEST_JSON ASSETS_JSONL
ASSETS_JSONL holds one {"id", "name", "browser_download_url"} object per line,
as printed by:
  gh api --paginate repos/OWNER/REPO/releases/ID/assets --jq '.[] | {id, name, browser_download_url}'
Prints changed=true or changed=false for $GITHUB_OUTPUT.
"""

import json
import re
import sys
from pathlib import Path


def rewrite(manifest: dict, assets: list[dict], repo: str) -> list[str]:
    """Rewrite manifest URLs in place. Return one line per changed platform."""
    by_id = {int(asset["id"]): asset for asset in assets}
    download_prefix = f"https://github.com/{repo}/releases/download/"
    current = {
        asset["browser_download_url"]
        for asset in assets
        if asset["browser_download_url"].startswith(download_prefix)
    }
    api_url = re.compile(
        rf"https://api\.github\.com/repos/{re.escape(repo)}/releases/assets/(\d+)"
    )
    changes = []
    for platform, entry in manifest.get("platforms", {}).items():
        url = entry["url"]
        if url in current:
            continue
        match = api_url.fullmatch(url)
        if not match:
            raise ValueError(f"{platform}: not an asset of this release: {url}")
        asset = by_id.get(int(match.group(1)))
        if asset is None:
            raise ValueError(f"{platform}: release has no asset {match.group(1)}")
        new_url = asset["browser_download_url"]
        if not new_url.startswith(download_prefix):
            raise ValueError(f"{platform}: unexpected download URL: {new_url}")
        entry["url"] = new_url
        changes.append(f"{platform}: {url} -> {new_url}")
    return changes


def main(argv: list[str]) -> int:
    if len(argv) != 4:
        print(__doc__, file=sys.stderr)
        return 2
    repo, manifest_path, assets_path = argv[1], Path(argv[2]), Path(argv[3])
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assets = [
        json.loads(line)
        for line in assets_path.read_text(encoding="utf-8").splitlines()
        if line
    ]
    try:
        changes = rewrite(manifest, assets, repo)
    except ValueError as e:
        print(f"::error::{e}", file=sys.stderr)
        return 1
    for change in changes:
        print(change, file=sys.stderr)
    if changes:
        manifest_path.write_text(
            json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
        )
    print(f"changed={'true' if changes else 'false'}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
