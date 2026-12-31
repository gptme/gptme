#!/usr/bin/env python3
"""Pick the commit a scheduled dev release is made from.

The pre-flight in release.yml judges one commit. On a busy master the newest one
often has checks that are still running, or a job GitHub cancelled because no
runner was free, and the scheduled release was then skipped. This picks the
newest commit whose checks are done and green instead.

It only looks past commits without a verdict:

- a failed check stops the search, so a red master still blocks the release;
- the search ends at the commit of the newest nightly Test run: before that
  commit an older nightly would count, which could hide what this one found.

Prints the chosen commit. When there is none, or GitHub cannot be read, that is
HEAD, and the pre-flight decides about it as before. The pre-flight judges the
chosen commit in full either way.

Usage: GH_REPO=owner/repo release_pick_source.py HEAD_SHA
"""

import os
import re
import subprocess
import sys

MAX_COMMITS = 30
DONE = {"success", "skipped", "neutral"}
UNFINISHED = {"pending", "cancelled"}
# The same checks the pre-flight leaves out.
IGNORED = re.compile(
    r"API tests|^Dependency Advisory Scan$"
    r"|^(Pre-flight checks|Create release|Publish release)$"
)


def log(message: str) -> None:
    print(message, file=sys.stderr)


def run(*args: str) -> str:
    return subprocess.run(
        args, check=True, stdout=subprocess.PIPE, text=True
    ).stdout.strip()


def newest_nightly(repo: str, head: str) -> str | None:
    """Commit of the newest nightly Test run on `head` or an ancestor.

    Selects runs like the pre-flight: a re-run in progress counts.
    """
    shas = run(
        "gh",
        "api",
        f"repos/{repo}/actions/workflows/test.yml/runs?event=schedule&per_page=50",
        "--jq",
        '.workflow_runs[] | select(.status == "completed" or .run_attempt > 1)'
        " | .head_sha",
    ).split()
    for sha in shas:
        ancestor = subprocess.run(
            ["git", "merge-base", "--is-ancestor", sha, head],
            check=False,
            stderr=subprocess.DEVNULL,
        )
        if ancestor.returncode == 0:
            return sha
    return None


def verdict(repo: str, sha: str) -> str:
    """'green', 'unfinished' or 'failed' for the checks on `sha`."""
    # The runs the pre-flight counts. Other scheduled workflows also land on
    # whatever commit is newest, and say nothing about that commit.
    suites = set(
        run(
            "gh",
            "api",
            f"repos/{repo}/actions/runs?head_sha={sha}&per_page=100",
            "--paginate",
            "--jq",
            '.workflow_runs[] | select(.event == "push" or .event == "merge_group"'
            ' or (.name == "Test" and'
            ' (.event == "schedule" or .event == "workflow_dispatch")))'
            " | .check_suite_id",
        ).split()
    )
    lines = run(
        "gh",
        "api",
        f"repos/{repo}/commits/{sha}/check-runs?per_page=100",
        "--paginate",
        "--jq",
        '.check_runs[] | select(.app.slug == "github-actions")'
        ' | "\\(.check_suite.id) \\(.conclusion // "pending") \\(.name)"',
    ).splitlines()
    checks = [
        (result, name)
        for suite, result, name in (line.split(" ", 2) for line in lines)
        if suite in suites
    ]
    conclusions = {result for result, name in checks if not IGNORED.search(name)}
    if conclusions - DONE - UNFINISHED:
        return "failed"
    if conclusions & UNFINISHED or "success" not in conclusions:
        return "unfinished"
    return "green"


def pick(repo: str, head: str) -> str:
    nightly = newest_nightly(repo, head)
    if nightly is None:
        log("No nightly Test run found: staying on HEAD.")
        return head
    newer = run(
        "git", "rev-list", "--first-parent", f"--max-count={MAX_COMMITS}",
        f"{nightly}..{head}",
    ).split()  # fmt: skip
    for sha in [*newer, nightly][:MAX_COMMITS]:
        result = verdict(repo, sha)
        log(f"{sha}: {result}")
        if result == "green":
            return sha
        if result == "failed":
            break
    log("No newer commit with finished, green checks: staying on HEAD.")
    return head


def main() -> None:
    head = sys.argv[1]
    try:
        chosen = pick(os.environ["GH_REPO"], head)
    except subprocess.CalledProcessError as e:
        log(f"Could not read the checks ({e}): staying on HEAD.")
        chosen = head
    print(chosen)


if __name__ == "__main__":
    main()
