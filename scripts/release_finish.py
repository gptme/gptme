#!/usr/bin/env python3
"""Mark a gptme release "latest" once its installers are there.

publish_release.sh creates a stable release with ``--latest=false``. GitHub
would otherwise point /releases/latest (the desktop updater's ``latest.json``,
the download links in the README and docs) at it before the files exist. The
last job of tauri.yml runs this script:

* every file of the fixed list is there -> ``gh release edit TAG --latest``
* macOS is missing (a Mac job that got no machine) -> start the recovery run
  ``tauri.yml -f macos_only=true`` again, at most ``--max-attempts`` times
* something is still missing after ``--max-wait-hours`` -> the release becomes
  latest with what there is (a late Mac must not hold back everybody else), the
  run fails and an issue names what is missing, so a person hears about it

A recovery run (``--no-wait``) only promotes or retries; the original run is the
one that waits until the deadline.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import time
from datetime import datetime, timezone
from typing import TYPE_CHECKING, NamedTuple

if TYPE_CHECKING:
    from collections.abc import Callable

# What a complete release carries per system. The Linux server tarballs and the
# PyPI wheels come from build.yml and release.yml and are not part of this list.
REQUIRED_ASSETS: dict[str, list[str]] = {
    "Linux": ["_amd64.AppImage", "_amd64.deb"],
    "Windows": ["_x64-setup.exe"],
    "macOS": ["_aarch64.dmg", "_aarch64.app.tar.gz"],
    "Android": ["_universal.apk"],
}
# The systems the updater reads from latest.json (Android updates elsewhere).
MANIFEST_PLATFORMS: dict[str, str] = {
    "Linux": "linux-x86_64",
    "Windows": "windows-x86_64",
    "macOS": "darwin-aarch64",
}
MANIFEST = "latest.json"


def missing_files(asset_names: set[str], manifest: dict | None) -> dict[str, list[str]]:
    """Per system, the files of the fixed list that are not on the release.

    Matched by suffix: the version in a file name differs between releases
    (a dev tag is 0.39.1.dev1 for Android and 0.39.1-dev.1 for the desktop app).
    """
    out: dict[str, list[str]] = {}
    for system, suffixes in REQUIRED_ASSETS.items():
        gone = [
            f"gptme_*{suffix}"
            for suffix in suffixes
            if not any(
                n.startswith("gptme_") and n.endswith(suffix) for n in asset_names
            )
        ]
        platform = MANIFEST_PLATFORMS.get(system)
        if platform:
            if manifest is None:
                gone.append(f"{MANIFEST} (missing)")
            elif platform not in (manifest.get("platforms") or {}):
                gone.append(f"{MANIFEST}: {platform}")
        if gone:
            out[system] = gone
    return out


def _version_key(tag: str) -> tuple[int, int, int] | None:
    m = re.fullmatch(r"v(\d+)\.(\d+)\.(\d+)", tag)
    return (int(m[1]), int(m[2]), int(m[3])) if m else None


def newer_stable_is_latest(tag: str, latest_tag: str | None) -> bool:
    """True if another stable release that is newer than TAG already is latest."""
    mine, other = _version_key(tag), _version_key(latest_tag or "")
    return bool(mine and other and other > mine)


def run_gh(*args: str, check: bool = True) -> str:
    result = subprocess.run(
        ["gh", *args], capture_output=True, text=True, check=False, timeout=120
    )
    if check and result.returncode != 0:
        raise RuntimeError(f"gh {' '.join(args)}: {result.stderr.strip()}")
    return result.stdout


def read_release(tag: str, gh: Callable[..., str]) -> dict:
    return json.loads(
        gh("release", "view", tag, "--json", "assets,isPrerelease,isDraft,createdAt")
    )


def read_manifest(tag: str, gh: Callable[..., str]) -> dict | None:
    try:
        return json.loads(gh("release", "download", tag, "-p", MANIFEST, "-O", "-"))
    except (RuntimeError, ValueError):
        return None


class Snapshot(NamedTuple):
    rel: dict
    miss: dict[str, list[str]]
    age: float  # hours since the release was created
    # latest.json exists and names at least one desktop system: the updater can
    # read it. Without that, making the release latest breaks every updater.
    updater_ok: bool


def snapshot(tag: str, gh: Callable[..., str]) -> Snapshot:
    """The release, what it still lacks, and its age in hours."""
    rel = read_release(tag, gh)
    names = {a["name"] for a in rel["assets"]}
    manifest = read_manifest(tag, gh) if MANIFEST in names else None
    miss = missing_files(names, manifest)
    created = datetime.fromisoformat(rel["createdAt"].replace("Z", "+00:00"))
    age = (datetime.now(timezone.utc) - created).total_seconds() / 3600
    platforms = (manifest or {}).get("platforms") or {}
    updater_ok = any(p in platforms for p in MANIFEST_PLATFORMS.values())
    return Snapshot(rel, miss, age, updater_ok)


def format_missing(miss: dict[str, list[str]]) -> str:
    return "; ".join(f"{s}: {', '.join(f)}" for s, f in miss.items())


def mark_latest(tag: str, rel: dict, gh: Callable[..., str]) -> str:
    if rel["isPrerelease"] or rel["isDraft"]:
        return "prerelease or draft: never latest"
    try:
        current = json.loads(gh("release", "view", "--json", "tagName")).get("tagName")
    except (RuntimeError, ValueError):
        current = None  # no latest release yet
    if newer_stable_is_latest(tag, current):
        return f"{current} is newer and already latest: left as it is"
    gh("release", "edit", tag, "--latest")
    return "marked latest"


def retry_macos(tag: str, attempt: int, gh: Callable[..., str]) -> bool:
    """Start the macOS recovery run; True if GitHub returned a run URL."""
    try:
        out = gh(
            "workflow",
            "run",
            "tauri.yml",
            "--ref",
            "master",
            "-f",
            f"tag={tag}",
            "-f",
            "macos_only=true",
            "-f",
            f"macos_attempt={attempt}",
        )
    except RuntimeError as exc:
        print(f"::warning::macOS retry {attempt} was not started: {exc}")
        return False
    return "/actions/runs/" in out


def open_issue(
    tag: str, miss: dict[str, list[str]], promoted: bool, gh: Callable[..., str]
) -> None:
    title = (
        f"Release {tag} was made latest without all of its files"
        if promoted
        else f"Release {tag} is not latest: its files are missing"
    )
    outcome = (
        "so it was made latest with what there is"
        if promoted
        else "and latest.json names no desktop system, so it was NOT made latest "
        "(the previous release stays latest)"
    )
    try:
        found = json.loads(
            gh(
                "issue",
                "list",
                "--state",
                "open",
                "--search",
                f'"{title}" in:title',
                "--json",
                "number",
            )
        )
        if found:
            return
        gh(
            "issue",
            "create",
            "--title",
            title,
            "--body",
            f"{tag} stayed incomplete past the wait limit, {outcome}.\n\n"
            f"Missing: {format_missing(miss)}\n\n"
            "A missing macOS installer is repaired with `gh workflow run tauri.yml "
            f"--ref master -f tag={tag} -f macos_only=true`. When everything is "
            f"there: `gh release edit {tag} --latest`.",
        )
    except RuntimeError as exc:
        print(f"::warning::could not open the issue: {exc}")


def finish(
    tag: str,
    *,
    gh: Callable[..., str] = run_gh,
    attempt: int = 0,
    max_attempts: int = 5,
    max_wait_hours: float = 3.0,
    checks_passed: bool = False,
    wait: bool = True,
    poll_seconds: float = 300.0,
    sleep: Callable[[float], None] = time.sleep,
) -> int:
    snap = snapshot(tag, gh)
    if not snap.miss:
        print(f"{tag}: every file is there; {mark_latest(tag, snap.rel, gh)}")
        return 0
    print(f"{tag}: missing after {snap.age:.1f} h: {format_missing(snap.miss)}")
    if not checks_passed:
        # Lint or test failed, so the installers were never going to come.
        print("lint or test failed: the release stays as it is, not latest")
        return 0

    # A late Mac is repaired by a run of its own; this job keeps waiting for it.
    if "macOS" in snap.miss and attempt < max_attempts and snap.age < max_wait_hours:
        started = retry_macos(tag, attempt + 1, gh)
        print(
            f"macOS retry {attempt + 1}/{max_attempts}: "
            f"{'started' if started else 'not started'}"
        )
    if not wait or snap.rel["isPrerelease"] or snap.rel["isDraft"]:
        return 0  # a prerelease is never latest: nothing to wait for

    while snap.age < max_wait_hours:
        sleep(poll_seconds)
        snap = snapshot(tag, gh)
        if not snap.miss:
            print(f"{tag}: every file is there; {mark_latest(tag, snap.rel, gh)}")
            return 0

    lacks = format_missing(snap.miss)
    if snap.updater_ok:
        outcome = f"{mark_latest(tag, snap.rel, gh)} without them"
    else:
        outcome = "left as it is: latest.json names no desktop system"
    print(f"::error::{tag} still lacks {lacks} after {max_wait_hours:g} h; {outcome}")
    open_issue(tag, snap.miss, snap.updater_ok, gh)
    return 1


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("tag")
    ap.add_argument(
        "--attempt",
        type=int,
        default=0,
        help="which macOS recovery run this is (0 = the original run)",
    )
    ap.add_argument("--max-attempts", type=int, default=5)
    ap.add_argument("--max-wait-hours", type=float, default=3.0)
    ap.add_argument(
        "--checks-passed",
        action="store_true",
        help="lint and test passed: retry a missing Mac and wait for the rest",
    )
    ap.add_argument(
        "--no-wait",
        action="store_true",
        help="do not wait for the rest (recovery runs)",
    )
    args = ap.parse_args(argv)
    return finish(
        args.tag,
        attempt=args.attempt,
        max_attempts=args.max_attempts,
        max_wait_hours=args.max_wait_hours,
        checks_passed=args.checks_passed,
        wait=not args.no_wait,
    )


if __name__ == "__main__":
    sys.exit(main())
