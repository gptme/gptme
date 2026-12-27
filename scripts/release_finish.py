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
    try:
        result = subprocess.run(
            ["gh", *args], capture_output=True, text=True, check=False, timeout=120
        )
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError(
            f"gh {' '.join(args)}: timed out after {exc.timeout} s"
        ) from exc
    if check and result.returncode != 0:
        raise RuntimeError(f"gh {' '.join(args)}: {result.stderr.strip()}")
    return result.stdout


def read_release(tag: str, gh: Callable[..., str]) -> dict:
    return json.loads(
        gh(
            "release",
            "view",
            tag,
            "--json",
            "assets,isPrerelease,isDraft,createdAt,publishedAt",
        )
    )


def read_manifest(tag: str, gh: Callable[..., str]) -> dict | None:
    """latest.json as the release carries it; None if it is not valid JSON.

    A failed download (HTTP error, rate limit, timeout) raises instead: reading
    it as "no latest.json" would report a good release as unusable.
    """
    try:
        return json.loads(gh("release", "download", tag, "-p", MANIFEST, "-O", "-"))
    except ValueError:
        return None


class Snapshot(NamedTuple):
    rel: dict
    miss: dict[str, list[str]]
    age: float  # hours since the release was published
    # latest.json exists and names at least one desktop system: the updater can
    # read it. Without that, making the release latest breaks every updater.
    updater_ok: bool


def snapshot(tag: str, gh: Callable[..., str]) -> Snapshot:
    """The release, what it still lacks, and its age in hours."""
    rel = read_release(tag, gh)
    names = {a["name"] for a in rel["assets"]}
    manifest = read_manifest(tag, gh) if MANIFEST in names else None
    miss = missing_files(names, manifest)
    # createdAt is the date of the tagged commit, not of the release: tagging an
    # old commit would start the age at hours and give up at once. publishedAt
    # is empty for a draft; createdAt is the best that is left there.
    stamp = rel.get("publishedAt") or rel["createdAt"]
    created = datetime.fromisoformat(stamp.replace("Z", "+00:00"))
    age = (datetime.now(timezone.utc) - created).total_seconds() / 3600
    platforms = (manifest or {}).get("platforms") or {}
    updater_ok = any(p in platforms for p in MANIFEST_PLATFORMS.values())
    return Snapshot(rel, miss, age, updater_ok)


def format_missing(miss: dict[str, list[str]]) -> str:
    return "; ".join(f"{s}: {', '.join(f)}" for s, f in miss.items())


class PromoteFailed(RuntimeError):
    """gh could not tell what is latest or could not change it, after retries."""

    snap: Snapshot | None = None  # the reading the promotion was decided on


MARKED = "marked latest"

# What `gh release view` says when the repository has no latest release at all.
_NO_LATEST = ("release not found", "no releases found")


def latest_tag(gh: Callable[..., str]) -> str | None:
    """The tag that is latest now; None only when there is genuinely none.

    Any other failure (rate limit, timeout, a body that is not JSON) must not
    read as "no latest release", or an older release could take latest over a
    newer one because of a transient error.
    """
    try:
        return json.loads(gh("release", "view", "--json", "tagName")).get("tagName")
    except RuntimeError as exc:
        if any(m in str(exc).lower() for m in _NO_LATEST):
            return None
        raise
    except ValueError as exc:
        raise RuntimeError(f"latest release is not readable: {exc}") from exc


def mark_latest(
    tag: str,
    rel: dict,
    gh: Callable[..., str],
    *,
    sleep: Callable[[float], None] = time.sleep,
    tries: int = 3,
    pause_seconds: float = 30.0,
) -> str:
    if rel["isPrerelease"] or rel["isDraft"]:
        return "prerelease or draft: never latest"
    last: RuntimeError | None = None
    for i in range(tries):
        if i:
            sleep(pause_seconds)
        try:
            current = latest_tag(gh)
            if newer_stable_is_latest(tag, current):
                return f"{current} is newer and already latest: left as it is"
            gh("release", "edit", tag, "--latest")
            return MARKED
        except RuntimeError as exc:
            print(f"::warning::marking {tag} latest, try {i + 1}/{tries}: {exc}")
            last = exc
    raise PromoteFailed(f"{tag} could not be marked latest: {last}")


def promote(
    tag: str, snap: Snapshot, gh: Callable[..., str], sleep: Callable[[float], None]
) -> str:
    """mark_latest on a reading; a failure carries that reading to the issue."""
    try:
        return mark_latest(tag, snap.rel, gh, sleep=sleep)
    except PromoteFailed as exc:
        exc.snap = snap
        raise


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
    tag: str,
    miss: dict[str, list[str]],
    outcome: str,
    gh: Callable[..., str],
    *,
    title_tail: str,
    lead: str = "stayed incomplete past the wait limit",
) -> None:
    """One issue per release: a rerun with a new outcome comments on it."""
    title = f"Release {tag} {title_tail}"
    missing = f"Missing: {format_missing(miss)}\n\n" if miss else ""
    body = (
        f"{tag} {lead}, {outcome}.\n\n"
        f"{missing}"
        "A missing macOS installer is repaired with `gh workflow run tauri.yml "
        f"--ref master -f tag={tag} -f macos_only=true`. When everything is "
        f"there: `gh release edit {tag} --latest`."
    )
    try:
        found = json.loads(
            gh(
                "issue",
                "list",
                "--state",
                "open",
                "--search",
                f'"Release {tag}" in:title',
                "--json",
                "number,title",
            )
        )
        # Search is fuzzy (v0.40.1 also finds v0.40.10): keep this tag's own.
        mine = [
            i for i in found if str(i.get("title", "")).startswith(f"Release {tag} ")
        ]
        if not mine:
            gh("issue", "create", "--title", title, "--body", body)
        elif all(i["title"] != title for i in mine):
            # The outcome changed since the issue was opened (e.g. it was not
            # latest, then a rerun promoted it): say so on the same issue.
            gh("issue", "comment", str(mine[0]["number"]), "--body", body)
    except (RuntimeError, ValueError, KeyError) as exc:
        print(f"::warning::could not open the issue: {exc}")


LEFT_ALONE = "latest.json names no desktop system, so it was NOT made latest (the previous release stays latest)"


def give_up(
    tag: str,
    snap: Snapshot,
    max_wait_hours: float,
    gh: Callable[..., str],
    sleep: Callable[[float], None],
) -> int:
    lacks = format_missing(snap.miss)
    if snap.updater_ok:
        marked = promote(tag, snap, gh, sleep)
        outcome = f"{marked} without them"
        if marked == MARKED:
            issue_outcome = "so it was made latest with what there is"
            title_tail = "was made latest without all of its files"
        else:  # a newer stable release is latest: this one was not touched
            issue_outcome = f"and it was not made latest ({marked})"
            title_tail = "is not latest: its files are missing"
    else:
        outcome = "left as it is: latest.json names no desktop system"
        issue_outcome = f"and {LEFT_ALONE}"
        title_tail = "is not latest: its files are missing"
    print(f"::error::{tag} still lacks {lacks} after {max_wait_hours:g} h; {outcome}")
    open_issue(tag, snap.miss, issue_outcome, gh, title_tail=title_tail)
    return 1


READ_ERRORS = (RuntimeError, ValueError, KeyError)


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
    snap: Snapshot | None = None
    try:
        snap = _first_snapshot(tag, gh, sleep)
        return _finish(
            tag, snap, gh, attempt, max_attempts, max_wait_hours, checks_passed,
            wait, poll_seconds, sleep,
        )  # fmt: skip
    except PromoteFailed as exc:
        # The release is complete (or past its deadline) but gh would not take
        # the edit: the previous release stays latest, so a person must hear.
        print(f"::error::{exc}")
        # The reading the promotion was decided on, not the first one: files
        # may have arrived since, and the issue must not list them as missing.
        seen = exc.snap or snap
        miss = seen.miss if seen else {}
        open_issue(
            tag,
            miss,
            f"and gh could not make it latest ({exc})",
            gh,
            title_tail="is not latest: the release job could not mark it",
            lead="stayed incomplete past the wait limit" if miss else "is complete",
        )
        return 1
    except READ_ERRORS as exc:
        print(f"::error::{tag}: the release could not be read: {exc}")
        open_issue(
            tag,
            {},
            f"and the release job could not read it ({exc})",
            gh,
            title_tail="is not latest: the release job could not read it",
            lead="could not be checked",
        )
        return 1
    except Exception as exc:  # last resort: a crash must leave a trace
        print(f"::error::{tag}: the release job crashed: {type(exc).__name__}: {exc}")
        open_issue(
            tag,
            {},
            f"and the release job crashed ({type(exc).__name__}: {exc})",
            gh,
            title_tail="is not latest: the release job crashed",
            lead="could not be checked",
        )
        return 1


def _first_snapshot(
    tag: str, gh: Callable[..., str], sleep: Callable[[float], None]
) -> Snapshot:
    for i in range(3):
        try:
            return snapshot(tag, gh)
        except READ_ERRORS as exc:
            print(f"::warning::reading {tag}, try {i + 1}/3: {exc}")
            if i == 2:
                raise
            sleep(30.0)
    raise AssertionError("unreachable")


def _finish(
    tag: str,
    snap: Snapshot,
    gh: Callable[..., str],
    attempt: int,
    max_attempts: int,
    max_wait_hours: float,
    checks_passed: bool,
    wait: bool,
    poll_seconds: float,
    sleep: Callable[[float], None],
) -> int:
    if not snap.miss:
        print(f"{tag}: every file is there; {promote(tag, snap, gh, sleep)}")
        return 0
    print(f"{tag}: missing after {snap.age:.1f} h: {format_missing(snap.miss)}")
    if not checks_passed:
        # Lint or test failed, so the installers were never going to come. A
        # stable release was created "not latest", so it stays that way until
        # a person acts: say so (a prerelease is never latest, nothing to say).
        print("lint or test failed: the release stays as it is, not latest")
        if snap.rel["isPrerelease"] or snap.rel["isDraft"]:
            return 0
        print(
            f"::error::{tag} lacks {format_missing(snap.miss)} and lint or test failed"
        )
        open_issue(
            tag,
            snap.miss,
            "and lint or test failed, so the job did not wait for them: "
            "it stays not latest and the previous release stays latest",
            gh,
            title_tail="is not latest: lint or test failed",
            lead="is incomplete",
        )
        return 1

    # A late Mac is repaired by a run of its own; this job keeps waiting for it.
    if "macOS" in snap.miss and attempt < max_attempts and snap.age < max_wait_hours:
        started = retry_macos(tag, attempt + 1, gh)
        print(
            f"macOS retry {attempt + 1}/{max_attempts}: "
            f"{'started' if started else 'not started'}"
        )
    if not wait or snap.rel["isPrerelease"] or snap.rel["isDraft"]:
        return 0  # a prerelease is never latest: nothing to wait for

    stale = False  # the last poll failed: snap is an older reading
    while snap.age < max_wait_hours:
        asked = time.monotonic()
        sleep(poll_seconds)
        try:
            snap = snapshot(tag, gh)
        except READ_ERRORS as exc:
            # One API blip must not end a three-hour wait: keep the last
            # reading, count the time, ask again.
            print(f"::warning::reading {tag} failed, will ask again: {exc}")
            # Count the real time the sleep and the failed call took (a
            # timeout alone is 120 s), or the deadline slips past the job limit.
            spent = max(time.monotonic() - asked, poll_seconds)
            snap = snap._replace(age=snap.age + spent / 3600)
            stale = True
            continue
        stale = False
        if not snap.miss:
            print(f"{tag}: every file is there; {promote(tag, snap, gh, sleep)}")
            return 0

    if stale:
        # The deadline came by counting failed polls: decide on a fresh reading
        # if there is one (the files may have arrived since the last good one).
        try:
            snap = snapshot(tag, gh)
        except READ_ERRORS as exc:
            print(f"::warning::last reading of {tag} failed too: {exc}")
        else:
            if not snap.miss:
                print(f"{tag}: every file is there; {promote(tag, snap, gh, sleep)}")
                return 0
    return give_up(tag, snap, max_wait_hours, gh, sleep)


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
