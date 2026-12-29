#!/usr/bin/env python3
"""Check whether relevant files changed since the last green master push run.

Used by push-triggered workflows that cannot use ``on.push.paths`` directly
because ``release.yml`` inspects CI status on the release commit itself: a
path-filtered workflow creates no run on a later docs-only commit, which would
hide an earlier failure on master. Comparing ``HEAD`` against the last
*successful* push run on ``master`` preserves fail-closed release safety (an
unfixed failure keeps the baseline before the failing commit, so later pushes
re-run until green) while letting unchanged pushes skip heavy jobs.

Fails open (``changed=true``) on any API error, missing baseline, or git error.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Sequence


def _compile_glob(pattern: str) -> re.Pattern[str]:
    """Compile a GitHub Actions ``paths``-style glob into a regex."""
    i = 0
    n = len(pattern)
    out: list[str] = [r"\A"]
    while i < n:
        if pattern[i : i + 4] == "/**/":
            out.append("(?:/.*/|/)")
            i += 4
        elif pattern[i : i + 3] == "/**" and i + 3 == n:
            out.append("(?:/.*)?")
            i += 3
        elif pattern[i : i + 3] == "**/":
            out.append("(?:.*/)?")
            i += 3
        elif pattern[i : i + 2] == "**":
            out.append(".*")
            i += 2
        elif pattern[i] == "*":
            out.append("[^/]*")
            i += 1
        elif pattern[i] == "?":
            out.append("[^/]")
            i += 1
        else:
            out.append(re.escape(pattern[i]))
            i += 1
    out.append(r"\Z")
    return re.compile("".join(out), re.DOTALL)


def path_matches(path: str, patterns: Sequence[str]) -> bool:
    """Return True if *path* matches *patterns* (ordered, ``!`` negates)."""
    matched = False
    for raw in patterns:
        neg = raw.startswith("!")
        pat = raw[1:] if neg else raw
        if _compile_glob(pat).match(path):
            matched = not neg
    return matched


def any_path_matches(paths: Sequence[str], patterns: Sequence[str]) -> bool:
    """Return True if any path in *paths* matches *patterns*."""
    return any(path_matches(p, patterns) for p in paths)


def last_green_push_sha(
    repo: str, workflow: str, *, branch: str = "master", exclude_sha: str = ""
) -> str | None:
    """Return the newest successful push run SHA for *workflow* on *branch*."""
    endpoint = (
        f"repos/{repo}/actions/workflows/{workflow}/runs"
        f"?branch={branch}&event=push&status=success&per_page=10"
    )
    res = subprocess.run(
        ["gh", "api", endpoint],
        capture_output=True,
        text=True,
        check=False,
    )
    if res.returncode != 0:
        return None
    try:
        data = json.loads(res.stdout)
    except json.JSONDecodeError:
        return None
    for run in data.get("workflow_runs", []):
        sha = run.get("head_sha")
        if isinstance(sha, str) and sha and sha != exclude_sha:
            return sha
    return None


def changed_files_between(
    base_sha: str, head_sha: str, *, cwd: str | None = None
) -> list[str] | None:
    """Return files touched by any commit in ``base_sha..head_sha``, or None on error.

    Walking commits rather than diffing endpoints ensures a revert (``A -> B -> A``)
    still reports the watched paths touched by ``B`` so a rollback deployment runs
    when ``B`` deployed before failing a sibling job.
    """
    for ref in (base_sha, head_sha):
        chk = subprocess.run(
            ["git", "cat-file", "-e", f"{ref}^{{commit}}"],
            cwd=cwd,
            capture_output=True,
            text=True,
            check=False,
        )
        if chk.returncode != 0:
            return None
    anc = subprocess.run(
        ["git", "merge-base", "--is-ancestor", base_sha, head_sha],
        cwd=cwd,
        capture_output=True,
        text=True,
        check=False,
    )
    if anc.returncode != 0:
        return None
    # Disable rename detection so moving a watched file out of a watched path
    # still reports the deleted source path, -m includes merge commits, and -z
    # ensures non-ASCII or special characters are never C-quoted by Git.
    res = subprocess.run(
        [
            "git",
            "log",
            "-m",
            "--no-renames",
            "--name-only",
            "-z",
            "--format=",
            f"{base_sha}..{head_sha}",
        ],
        cwd=cwd,
        capture_output=True,
        text=True,
        check=False,
    )
    if res.returncode != 0:
        return None
    return [p for p in res.stdout.split("\0") if p]


def should_run(
    *,
    repo: str,
    workflow: str,
    head_sha: str,
    patterns: Sequence[str],
    branch: str = "master",
    base_sha: str | None = None,
    cwd: str | None = None,
) -> tuple[bool, str]:
    """Return ``(changed, reason)``. Fails open to ``True`` on any uncertainty."""
    resolved_base = (
        base_sha
        if base_sha is not None
        else last_green_push_sha(repo, workflow, branch=branch, exclude_sha=head_sha)
    )
    if not resolved_base:
        return True, "no previous green push run found; failing open"
    files = changed_files_between(resolved_base, head_sha, cwd=cwd)
    if files is None:
        return (
            True,
            f"git diff unavailable for {resolved_base[:12]}..{head_sha[:12]}; failing open",
        )
    if any_path_matches(files, patterns):
        return (
            True,
            f"matching changes since {resolved_base[:12]} ({len(files)} file(s) changed)",
        )
    return (
        False,
        f"no matching changes since green push {resolved_base[:12]} ({len(files)} file(s) changed)",
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Emit changed=true|false for master push runs against the last green push."
    )
    parser.add_argument(
        "--workflow", required=True, help="Workflow filename (e.g. webui.yml)."
    )
    parser.add_argument("--repo", required=True, help="Repository (owner/name).")
    parser.add_argument("--head", required=True, help="Current commit SHA.")
    parser.add_argument(
        "--branch", default="master", help="Target branch (default: master)."
    )
    parser.add_argument(
        "--base", default=None, help="Explicit baseline SHA (skips API query)."
    )
    parser.add_argument(
        "--path",
        action="append",
        dest="paths",
        required=True,
        help="GitHub Actions-style glob pattern (repeatable; prefix with ! to negate).",
    )
    args = parser.parse_args(argv)

    changed, reason = should_run(
        repo=args.repo,
        workflow=args.workflow,
        head_sha=args.head,
        patterns=args.paths,
        branch=args.branch,
        base_sha=args.base,
    )
    print(reason, file=sys.stderr)
    print(f"changed={'true' if changed else 'false'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
