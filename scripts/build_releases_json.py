#!/usr/bin/env python3
"""Write a trimmed GitHub releases JSON for gptme.org/downloads/.

The downloads page used to fetch api.github.com/repos/gptme/gptme/releases
from every visitor's browser: ~300 KB on the wire (1.7 MB raw, mostly asset
metadata and release notes), and GitHub allows 60 unauthenticated API
requests per hour per IP.
This script runs at site build time instead and keeps only the fields
site/downloads.html reads, in the same order and shape as the API response,
so the page logic is unchanged.

Usage:
    python3 scripts/build_releases_json.py OUT.json            # fetch from the API
    python3 scripts/build_releases_json.py OUT.json --input api.json   # trim a saved response

Uses GITHUB_TOKEN (or GH_TOKEN) if set, otherwise unauthenticated. If the
fetch fails it prints a warning and exits 0 without writing OUT, unless
--strict is given; the page then falls back to the live API.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import urllib.request
from pathlib import Path

ASSET_FIELDS = ("name", "browser_download_url", "size")


def trim(releases: list[dict]) -> list[dict]:
    """Keep the fields site/downloads.html uses. Drafts are dropped: the page
    skips them, and with a token the API returns drafts whose asset URLs are
    not public."""
    return [
        {
            "tag_name": r["tag_name"],
            "prerelease": bool(r["prerelease"]),
            "draft": False,
            "published_at": r["published_at"],
            "assets": [{k: a[k] for k in ASSET_FIELDS} for a in r.get("assets", [])],
        }
        for r in releases
        if not r.get("draft")
    ]


def fetch(repo: str, per_page: int, timeout: float) -> list[dict]:
    url = f"https://api.github.com/repos/{repo}/releases?per_page={per_page}"
    headers = {
        "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28",
        "User-Agent": "gptme-site-build",
    }
    token = os.environ.get("GITHUB_TOKEN") or os.environ.get("GH_TOKEN")
    if token:
        headers["Authorization"] = f"Bearer {token}"
    req = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(req, timeout=timeout) as res:
        data = json.load(res)
    if not isinstance(data, list):
        raise ValueError(f"unexpected API response: {str(data)[:200]}")
    return data


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("out", type=Path)
    p.add_argument("--repo", default="gptme/gptme")
    # Same page size the downloads page used: the dev pick (newest prerelease
    # with desktop assets) can be several releases back.
    p.add_argument("--per-page", type=int, default=30)
    p.add_argument(
        "--input", type=Path, help="trim a saved API response instead of fetching"
    )
    p.add_argument("--timeout", type=float, default=30)
    p.add_argument("--strict", action="store_true", help="exit 1 if the fetch fails")
    args = p.parse_args()

    try:
        if args.input:
            releases = json.loads(args.input.read_text())
        else:
            releases = fetch(args.repo, args.per_page, args.timeout)
    except Exception as e:  # network, HTTP 403 rate limit, bad JSON
        print(
            f"warning: could not get releases ({e}); {args.out} not written, "
            "the downloads page will fall back to the GitHub API",
            file=sys.stderr,
        )
        return 1 if args.strict else 0

    trimmed = trim(releases)
    if not trimmed:
        print("warning: no published releases; not writing", args.out, file=sys.stderr)
        return 1 if args.strict else 0
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(trimmed, separators=(",", ":")) + "\n")
    print(f"wrote {args.out}: {len(trimmed)} releases, {args.out.stat().st_size} bytes")
    return 0


if __name__ == "__main__":
    sys.exit(main())
