#!/usr/bin/env python3
"""
GitHub Bot for gptme - A standalone script to handle @gptme commands in GitHub issues/PRs.

This script can be run locally for testing or in CI via Docker container.
It processes GitHub issue/PR comments that start with @gptme and executes the command.
It can also be triggered by issue labels to automatically attempt to resolve issues.

Modes:
    comment (default): Triggered by issue/PR comments containing @gptme
    resolve:           Triggered by adding a label (e.g. "bot:resolve") to an issue.
                       Automatically tries to fix the issue and opens a draft PR.

Environment Variables:
    GITHUB_TOKEN: GitHub personal access token (required)
    GITHUB_REPOSITORY: Repository in owner/repo format (required)
    GITHUB_EVENT_PATH: Path to GitHub event JSON (optional, for CI)
    OPENAI_API_KEY: OpenAI API key (optional)
    ANTHROPIC_API_KEY: Anthropic API key (optional)
    MODEL: Model to use (default: anthropic/claude-sonnet-4-6)
    ALLOWLIST: Comma-separated list of GitHub usernames allowed to trigger the bot
    DRY_RUN: If set, don't make changes (for testing)
    RESOLVE_LABEL: Label name that triggers resolve mode (default: bot:resolve)

Usage:
    # Local testing with an issue comment
    GITHUB_TOKEN=xxx GITHUB_REPOSITORY=gptme/gptme ./scripts/github_bot.py \
        --issue 123 --comment-body "@gptme What is this project about?"

    # Local testing with a PR comment
    GITHUB_TOKEN=xxx GITHUB_REPOSITORY=gptme/gptme ./scripts/github_bot.py \
        --pr 456 --comment-body "@gptme Fix the typo in README"

    # Resolve mode: auto-fix an issue (as if label was added)
    GITHUB_TOKEN=xxx GITHUB_REPOSITORY=gptme/gptme ./scripts/github_bot.py \
        --mode resolve --issue 123

    # In CI (reads from GITHUB_EVENT_PATH)
    ./scripts/github_bot.py
"""

import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path


@dataclass
class GitHubEvent:
    """Represents a GitHub webhook event."""

    issue_number: int
    comment_body: str
    comment_id: int
    comment_author: str
    is_pull_request: bool
    repository: str
    # Populated in resolve mode
    issue_title: str = ""
    issue_body: str = ""
    resolve_mode: bool = False


def get_env(name: str, default: str | None = None, required: bool = False) -> str:
    """Get environment variable with optional default and required check."""
    value = os.environ.get(name, default)
    if required and not value:
        print(f"Error: {name} environment variable is required", file=sys.stderr)
        sys.exit(1)
    return value or ""


def set_github_env(name: str, value: str) -> None:
    """Expose state to subsequent GitHub Actions steps when available."""
    github_env = os.environ.get("GITHUB_ENV")
    if not github_env:
        return
    with Path(github_env).open("a", encoding="utf-8") as f:
        f.write(f"{name}={value}\n")


def run_command(
    cmd: list[str],
    check: bool = True,
    capture: bool = False,
    cwd: str | None = None,
) -> subprocess.CompletedProcess:
    """Run a shell command with error handling and logging."""
    cmd_str = " ".join(cmd)
    print(f"[CMD] {cmd_str}")
    try:
        result = subprocess.run(
            cmd,
            check=check,
            capture_output=capture,
            text=True,
            cwd=cwd,
        )
        if capture and result.returncode != 0:
            print(f"[WARN] Command returned non-zero: {result.returncode}")
            if result.stderr:
                print(f"[STDERR] {result.stderr[:500]}")
        return result
    except subprocess.CalledProcessError as e:
        print(f"[ERROR] Command failed: {cmd_str}")
        if e.stderr:
            print(f"[STDERR] {e.stderr[:500]}")
        raise


def parse_event_from_file(event_path: str) -> GitHubEvent:
    """Parse GitHub event from webhook JSON file."""
    with open(event_path, encoding="utf-8") as f:
        event = json.load(f)

    issue = event.get("issue", {})
    comment = event.get("comment", {})

    return GitHubEvent(
        issue_number=issue.get("number", 0),
        comment_body=comment.get("body", ""),
        comment_id=comment.get("id", 0),
        comment_author=comment.get("user", {}).get("login", ""),
        is_pull_request=issue.get("pull_request") is not None,
        repository=event.get("repository", {}).get("full_name", ""),
    )


def parse_label_event_from_file(event_path: str) -> GitHubEvent:
    """Parse GitHub label event from webhook JSON file (for resolve mode)."""
    with open(event_path, encoding="utf-8") as f:
        event = json.load(f)

    issue = event.get("issue", {})
    sender = event.get("sender", {})

    return GitHubEvent(
        issue_number=issue.get("number", 0),
        comment_body="",
        comment_id=0,
        comment_author=sender.get("login", ""),
        is_pull_request=False,
        repository=event.get("repository", {}).get("full_name", ""),
        issue_title=issue.get("title", ""),
        issue_body=issue.get("body", "") or "",
        resolve_mode=True,
    )


def parse_event_from_args(args: argparse.Namespace) -> GitHubEvent:
    """Create GitHubEvent from command line arguments."""
    return GitHubEvent(
        issue_number=args.issue or args.pr or 0,
        comment_body=args.comment_body or "",
        comment_id=args.comment_id or 0,
        comment_author=args.author or "local-test",
        is_pull_request=args.pr is not None,
        repository=get_env("GITHUB_REPOSITORY", required=True),
    )


def detect_gptme_command(comment_body: str) -> str | None:
    """Extract @gptme command from comment body."""
    if comment_body.startswith("@gptme "):
        return comment_body[7:].strip()
    return None


def generate_resolve_command(
    issue_title: str, issue_body: str, issue_number: int
) -> str:
    """Generate a resolve command from issue metadata."""
    body_excerpt = issue_body[:2000].strip() if issue_body else "(no description)"
    return (
        f"Please fix issue #{issue_number}: {issue_title}\n\n"
        f"Issue description:\n{body_excerpt}\n\n"
        "Analyze the issue, make the necessary code changes, and ensure tests pass. "
        "Focus on a minimal, correct fix without scope creep."
    )


def post_resolve_start_comment(
    repository: str, issue_number: int, token: str, dry_run: bool = False
) -> None:
    """Post a comment indicating the resolver is working on the issue."""
    if dry_run:
        print(f"[DRY RUN] Would post resolve-start comment on issue {issue_number}")
        return
    message = (
        "🤖 **gptme-bot** is working on resolving this issue. "
        "A draft PR will be opened when changes are ready."
    )
    run_command(
        [
            "gh",
            "issue",
            "comment",
            str(issue_number),
            "--repo",
            repository,
            "--body",
            message,
        ]
    )


def post_resolve_failure_comment(
    repository: str,
    issue_number: int,
    reason: str,
    token: str,
    dry_run: bool = False,
) -> None:
    """Post a comment indicating the resolver could not resolve the issue."""
    if dry_run:
        print(f"[DRY RUN] Would post resolve-failure comment on issue {issue_number}")
        return
    message = f"🤖 **gptme-bot** was unable to resolve this issue. {reason}"
    run_command(
        [
            "gh",
            "issue",
            "comment",
            str(issue_number),
            "--repo",
            repository,
            "--body",
            message,
        ]
    )
    # Tell the composite action its generic fallback comment is no longer needed.
    set_github_env("GPTME_BOT_HANDLED_FAILURE", "1")


def post_pr_create_failure(
    repository: str, issue_number: int, branch_name: str, error: str
) -> None:
    """Tell the user where the pushed changes are when `gh pr create` fails."""
    server = os.environ.get("GITHUB_SERVER_URL", "https://github.com")
    message = (
        f"The changes are pushed to `{branch_name}`, but I could not open the pull "
        f"request. Open it here: {server}/{repository}/compare/{branch_name}?expand=1"
    )
    if "not permitted to create" in error:
        message += (
            "\n\nTo let the bot open pull requests, turn on *Settings → Actions → "
            "General → Allow GitHub Actions to create and approve pull requests*."
        )
    run_command(
        [
            "gh",
            "issue",
            "comment",
            str(issue_number),
            "--repo",
            repository,
            "--body",
            message,
        ]
    )
    set_github_env("GPTME_BOT_HANDLED_FAILURE", "1")


def check_allowlist(author: str, allowlist: str) -> bool:
    """Check if the comment author is on the allowlist."""
    allowed_users = [u.strip() for u in allowlist.split(",")]
    return author in allowed_users


def post_not_allowed_comment(
    repository: str, issue_number: int, author: str, dry_run: bool = False
) -> None:
    """Say why nothing ran, instead of the action's generic apology."""
    if dry_run:
        print(f"[DRY RUN] Would post not-allowed comment on issue {issue_number}")
        return
    run_command(
        [
            "gh",
            "issue",
            "comment",
            str(issue_number),
            "--repo",
            repository,
            "--body",
            f"`{author}` is not on this bot's `allowlist`, so nothing was run. "
            "The list is set in the workflow file.",
        ]
    )
    set_github_env("GPTME_BOT_HANDLED_FAILURE", "1")


def react_to_comment(
    repository: str, comment_id: int, token: str, dry_run: bool = False
) -> None:
    """Add a +1 reaction to the comment."""
    if dry_run:
        print(f"[DRY RUN] Would react to comment {comment_id}")
        return

    run_command(
        [
            "gh",
            "api",
            f"/repos/{repository}/issues/comments/{comment_id}/reactions",
            "-X",
            "POST",
            "-f",
            "content=+1",
        ]
    )


# Maximum context sizes to prevent token limit issues
MAX_CONTEXT_CHARS = 50000  # ~12.5k tokens
MAX_DIFF_CHARS = 30000  # Diffs can be large, limit separately
MAX_COMMENT_CHARS = 20000  # Comments can accumulate


def truncate_content(content: str, max_chars: int, label: str = "content") -> str:
    """Truncate content to max_chars with a notice if truncated."""
    if len(content) <= max_chars:
        return content
    truncated = content[:max_chars]
    # Try to truncate at a newline for cleaner output
    last_newline = truncated.rfind("\n", max_chars - 500, max_chars)
    if last_newline > max_chars - 500:
        truncated = truncated[:last_newline]
    return f"{truncated}\n\n[... {label} truncated, {len(content) - len(truncated)} chars omitted ...]"


def get_context(
    repository: str, issue_number: int, is_pr: bool, token: str
) -> dict[str, str]:
    """Get context from the issue or PR with size limits to prevent token overflow."""
    context = {}
    ctx_dir = tempfile.mkdtemp()

    if is_pr:
        # Get PR details
        result = run_command(
            ["gh", "pr", "view", str(issue_number), "--repo", repository],
            capture=True,
        )
        context["pr"] = truncate_content(result.stdout, MAX_CONTEXT_CHARS, "PR details")

        # Get PR comments
        result = run_command(
            ["gh", "pr", "view", str(issue_number), "--repo", repository, "-c"],
            capture=True,
        )
        context["comments"] = truncate_content(
            result.stdout, MAX_COMMENT_CHARS, "comments"
        )

        # Get PR diff (often the largest, limit more aggressively)
        result = run_command(
            ["gh", "pr", "diff", str(issue_number), "--repo", repository],
            capture=True,
        )
        context["diff"] = truncate_content(result.stdout, MAX_DIFF_CHARS, "diff")

        # Get PR checks
        result = run_command(
            ["gh", "pr", "checks", str(issue_number), "--repo", repository],
            capture=True,
            check=False,
        )
        context["checks"] = result.stdout  # Checks are usually small
    else:
        # Get issue details
        result = run_command(
            ["gh", "issue", "view", str(issue_number), "--repo", repository],
            capture=True,
        )
        context["issue"] = truncate_content(
            result.stdout, MAX_CONTEXT_CHARS, "issue details"
        )

        # Get issue comments
        result = run_command(
            ["gh", "issue", "view", str(issue_number), "--repo", repository, "-c"],
            capture=True,
        )
        context["comments"] = truncate_content(
            result.stdout, MAX_COMMENT_CHARS, "comments"
        )

    # Write context files
    for name, content in context.items():
        path = Path(ctx_dir) / f"gh-{name}.md"
        path.write_text(content, encoding="utf-8")

    return {"dir": ctx_dir, **context}


def determine_action_type(command: str, model: str) -> str:
    """Determine if the command requires changes or just a response.

    Only the model's reply is read: gptme's normal output repeats the prompt,
    which contains both answers.
    """
    result = run_command(
        [
            "gptme",
            "--non-interactive",
            "--model",
            model,
            "--tools",
            "none",
            "--stop-on-answer",
            "--output-format",
            "json",
            f"Determine if this command requires changes to be made or just a response. Respond with ONLY 'make_changes' or 'respond'. Command: {command}",
        ],
        capture=True,
    )

    # Thinking may name both, and so may a reason after the answer. The answer is
    # the first one outside the thinking, as a whole word ("corresponding").
    answer = re.sub(
        r"<think[^>]*>.*?</think[^>]*>",
        "",
        first_assistant_message(result.stdout).lower(),
        flags=re.DOTALL,
    )
    named = re.search(r"\b(?:make_changes|respond)\b", answer)
    return named[0] if named else "respond"


def first_assistant_message(output: str) -> str:
    """Return the first assistant message of `gptme --output-format json`."""
    for line in output.splitlines():
        try:
            message = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(message, dict) and message.get("role") == "assistant":
            return str(message.get("content", ""))
    return ""


def run_gptme(
    command: str,
    context_dir: str,
    workspace: str,
    model: str,
    timeout: int = 120,
    write_response: bool = True,
) -> bool:
    """Run gptme with the given command and context."""
    # Build the context file list
    context_files = list(Path(context_dir).glob("gh-*.md"))
    # `@` attaches a file. gptme ignores it inside tags such as <system>...</system>.
    context_args = [f"@{f}" for f in context_files]

    cmd = [
        "gptme",
        "--non-interactive",
        "--model",
        model,
        command,
        "The project has been cloned to the current directory.",
        "Here is the context:",
        *context_args,
    ]
    if write_response:
        # outside the workspace, so it is never committed and never stale
        response_file = Path(context_dir) / "response.md"
        cmd += [
            "-",
            f"Write the response to '{response_file}', it will be posted as a comment.",
        ]

    try:
        result = subprocess.run(
            cmd,
            cwd=workspace,
            timeout=timeout,
            check=False,
        )
        return result.returncode == 0
    except subprocess.TimeoutExpired:
        print("gptme timed out", file=sys.stderr)
        return False


def post_response(
    repository: str, issue_number: int, response_dir: str, dry_run: bool = False
) -> None:
    """Post the response.md as a comment."""
    response_file = Path(response_dir) / "response.md"
    if not response_file.exists():
        print("No response.md generated")
        return

    if dry_run:
        print(
            f"[DRY RUN] Would post response:\n{response_file.read_text(encoding='utf-8')}"
        )
        return

    run_command(
        [
            "gh",
            "issue",
            "comment",
            str(issue_number),
            "--repo",
            repository,
            "--body-file",
            str(response_file),
        ]
    )


def get_default_branch(repository: str) -> str | None:
    """Return the repository's default branch name, or None if unavailable."""
    result = run_command(
        ["git", "symbolic-ref", "--short", "refs/remotes/origin/HEAD"],
        check=False,
        capture=True,
    )
    if result.returncode == 0:
        ref = str(result.stdout).strip()
        if ref.startswith("origin/"):
            return ref.removeprefix("origin/")
        if ref:
            return ref

    result = run_command(
        [
            "gh",
            "repo",
            "view",
            repository,
            "--json",
            "defaultBranchRef",
            "-q",
            ".defaultBranchRef.name",
        ],
        check=False,
        capture=True,
    )
    if result.returncode == 0:
        default_name = str(result.stdout).strip()
        if default_name:
            return default_name
    return None


def _is_protected_default_branch(branch_name: str, repository: str) -> bool:
    default_branch = get_default_branch(repository)
    if default_branch is not None:
        return branch_name == default_branch
    return branch_name in {"main", "master"}


def prepare_pr_branch(repository: str, pr_number: int, action_type: str) -> str:
    """Validate and check out the PR branch safely.

    Refuses fork (cross-repository) PRs when making changes and leaves their files
    out of the workspace otherwise, never targets the default or base branch, and
    fails loudly if git fetch/checkout fails.
    """
    result = run_command(
        [
            "gh",
            "pr",
            "view",
            str(pr_number),
            "--repo",
            repository,
            "--json",
            "headRefName,baseRefName,isCrossRepository",
        ],
        capture=True,
    )
    pr_info = json.loads(result.stdout)
    head_ref = (pr_info.get("headRefName") or "").strip()
    base_ref = (pr_info.get("baseRefName") or "").strip()
    is_cross_repo = bool(pr_info.get("isCrossRepository"))

    if is_cross_repo:
        if action_type == "make_changes":
            raise ValueError(
                f"Refusing to push changes to fork PR #{pr_number}: "
                "cross-repository PRs are not supported"
            )
        # Only fetched, so that git can show it. Checked out, the fork's AGENTS.md and
        # gptme.toml would instruct a run that holds this repository's token.
        run_command(["git", "fetch", "origin", f"pull/{pr_number}/head"], check=True)
        return ""

    if not head_ref:
        raise ValueError(f"PR #{pr_number} has an empty headRefName")

    if head_ref == base_ref or _is_protected_default_branch(head_ref, repository):
        raise ValueError(
            f"Refusing to target default or base branch {head_ref!r} for PR #{pr_number}"
        )

    run_command(["git", "fetch", "origin", f"refs/heads/{head_ref}"], check=True)
    run_command(["git", "checkout", "-B", head_ref, "FETCH_HEAD"], check=True)
    return head_ref


def commit_and_push(
    repository: str,
    issue_number: int,
    command: str,
    workspace: str,
    branch_name: str,
    model: str,
    is_pr: bool,
    dry_run: bool = False,
    draft: bool = False,
) -> bool:
    """Commit changes and push to the branch. Returns True if changes were pushed, False if nothing to commit."""
    if not branch_name or _is_protected_default_branch(branch_name, repository):
        raise ValueError(
            f"Refusing to push to default or empty branch: {branch_name!r}"
        )

    # Stage all changes
    run_command(["git", "add", "-A"], check=False)

    # Check if there are changes
    result = run_command(
        ["git", "diff", "--staged", "--quiet"],
        check=False,
    )
    if result.returncode == 0:
        print("No changes to commit")
        return False

    if dry_run:
        print("[DRY RUN] Would commit and push changes")
        run_command(["git", "diff", "--staged", "--stat"])
        return True

    # Generate commit message using gptme
    run_command(
        [
            "gptme",
            "--non-interactive",
            "--model",
            model,
            "Run 'git diff --staged' to inspect what has changed.",
            "-",
            "Write a commit message for it to 'message.txt'. Use conventional commits style.",
        ],
        capture=True,
        check=False,
    )

    message_file = Path(workspace) / "message.txt"
    if message_file.exists():
        commit_msg = message_file.read_text(encoding="utf-8").strip()
    else:
        commit_msg = f"feat: changes from gptme bot\n\n`gptme '{command}'`"

    # Configure git
    run_command(["git", "config", "user.name", "gptme-bot"])
    run_command(["git", "config", "user.email", "gptme-bot@superuserlabs.org"])

    # Commit
    run_command(["git", "commit", "-m", commit_msg])

    # Push — use explicit refspec to avoid push.default=upstream trap
    run_command(["git", "push", "-u", "origin", f"{branch_name}:{branch_name}"])

    # Create PR or comment
    if is_pr:
        run_command(
            [
                "gh",
                "pr",
                "comment",
                str(issue_number),
                "--repo",
                repository,
                "--body",
                "Changes have been pushed to this pull request.",
            ]
        )
    else:
        pr_cmd = [
            "gh",
            "pr",
            "create",
            "--title",
            commit_msg.split("\n")[0],
            "--body",
            f"Closes #{issue_number}\n\nChanges from `gptme '{command[:200]}'`",
            "--repo",
            repository,
        ]
        if draft:
            pr_cmd.append("--draft")
        result = run_command(pr_cmd, capture=True, check=False)
        if result.returncode != 0:
            post_pr_create_failure(repository, issue_number, branch_name, result.stderr)
            sys.exit(1)
        pr_url = result.stdout.strip()
        run_command(
            [
                "gh",
                "issue",
                "comment",
                str(issue_number),
                "--repo",
                repository,
                "--body",
                f"A pull request has been created: {pr_url}",
            ]
        )
    return True


def validate_workspace(workspace: str) -> bool:
    """Validate that workspace is a git repository."""
    git_dir = Path(workspace) / ".git"
    if not git_dir.exists():
        print(f"[WARN] Workspace {workspace} is not a git repository")
        print("[HINT] Clone the repository first or specify --workspace")
        return False
    return True


def main() -> int:
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description="GitHub Bot for gptme - handles @gptme commands in GitHub issues/PRs",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Local testing with an issue comment (dry run)
  GITHUB_TOKEN=xxx GITHUB_REPOSITORY=owner/repo \\
    ./github_bot.py --issue 123 --comment-body "@gptme What is this?" --dry-run

  # Local testing with a PR comment
  GITHUB_TOKEN=xxx GITHUB_REPOSITORY=owner/repo \\
    ./github_bot.py --pr 456 --comment-body "@gptme Fix the typo" --workspace /path/to/repo

  # Resolve mode: auto-fix an issue (as if bot:resolve label was added)
  GITHUB_TOKEN=xxx GITHUB_REPOSITORY=owner/repo \\
    ./github_bot.py --mode resolve --issue 123 --workspace /path/to/repo --dry-run

  # In CI (reads from GITHUB_EVENT_PATH automatically)
  ./github_bot.py
""",
    )
    parser.add_argument("--issue", type=int, help="Issue number to process")
    parser.add_argument("--pr", type=int, help="PR number to process")
    parser.add_argument("--comment-body", help="Comment body (for local testing)")
    parser.add_argument("--comment-id", type=int, help="Comment ID (for local testing)")
    parser.add_argument("--author", help="Comment author (for local testing)")
    parser.add_argument("--dry-run", action="store_true", help="Don't make changes")
    parser.add_argument(
        "--mode",
        choices=["comment", "resolve"],
        default="comment",
        help="Bot mode: 'comment' (default) processes @gptme comments; "
        "'resolve' auto-fixes an issue triggered by a label",
    )
    parser.add_argument(
        "--workspace",
        help="Workspace directory (must be a git clone of the repository)",
        default=".",
    )
    args = parser.parse_args()

    # Get configuration from environment
    token = get_env("GITHUB_TOKEN", required=True)
    model = get_env("MODEL", "anthropic/claude-sonnet-4-6")
    allowlist = get_env("ALLOWLIST", "ErikBjare")
    dry_run = args.dry_run or bool(os.environ.get("DRY_RUN"))
    resolve_label = get_env("RESOLVE_LABEL", "bot:resolve")

    # Set GITHUB_TOKEN for gh CLI
    os.environ["GITHUB_TOKEN"] = token

    mode = args.mode
    event_path = os.environ.get("GITHUB_EVENT_PATH")

    # ── RESOLVE MODE ─────────────────────────────────────────────────────────
    if mode == "resolve":
        if event_path and not args.issue:
            event = parse_label_event_from_file(event_path)
        elif args.issue:
            # Local testing: fetch issue title/body via gh CLI
            result = run_command(
                [
                    "gh",
                    "issue",
                    "view",
                    str(args.issue),
                    "--repo",
                    get_env("GITHUB_REPOSITORY", required=True),
                    "--json",
                    "title,body",
                ],
                capture=True,
            )
            data = json.loads(result.stdout)
            event = GitHubEvent(
                issue_number=args.issue,
                comment_body="",
                comment_id=0,
                comment_author=args.author or "local-test",
                is_pull_request=False,
                repository=get_env("GITHUB_REPOSITORY", required=True),
                issue_title=data.get("title", ""),
                issue_body=data.get("body", "") or "",
                resolve_mode=True,
            )
        else:
            print("Error in resolve mode: provide GITHUB_EVENT_PATH or --issue")
            return 1

        # Check allowlist (label-adder must be trusted)
        if not check_allowlist(event.comment_author, allowlist):
            print(
                f"User {event.comment_author} is not on the allowlist for resolve mode"
            )
            return 1

        command = generate_resolve_command(
            event.issue_title, event.issue_body, event.issue_number
        )
        print(f"Resolve mode: fixing issue #{event.issue_number}: {event.issue_title}")

        # Validate workspace (resolve mode always makes changes)
        workspace = args.workspace
        if not validate_workspace(workspace):
            print("[ERROR] resolve mode requires a valid git workspace (--workspace)")
            return 1

        branch_name = (
            f"gptme/resolve-{event.issue_number}-{resolve_label.replace(':', '-')}"
        )
        result = run_command(["git", "checkout", "-b", branch_name], check=False)
        if result.returncode != 0:
            print(f"[ERROR] Failed to create branch {branch_name!r}", file=sys.stderr)
            return 1

        # Notify issue that we're working on it
        post_resolve_start_comment(event.repository, event.issue_number, token, dry_run)

        # Get context and run gptme
        context = get_context(event.repository, event.issue_number, False, token)
        print(f"Context directory: {context['dir']}")

        # Allow up to 14 minutes — the resolve workflow has a 15-minute job timeout
        # write_response=False: resolve mode makes code changes, not response.md files
        success = run_gptme(
            command, context["dir"], workspace, model, timeout=840, write_response=False
        )
        if not success:
            print("gptme execution failed in resolve mode")
            # Still push the branch so the failed attempt is preserved
            run_command(
                ["git", "push", "-u", "origin", f"{branch_name}:{branch_name}"],
                check=False,
            )
            post_resolve_failure_comment(
                event.repository,
                event.issue_number,
                "The gptme run failed or timed out. The in-progress branch has been pushed for inspection.",
                token,
                dry_run,
            )
            return 1

        changed = commit_and_push(
            event.repository,
            event.issue_number,
            command,
            workspace,
            branch_name,
            model,
            is_pr=False,
            dry_run=dry_run,
            draft=True,
        )
        if not changed:
            post_resolve_failure_comment(
                event.repository,
                event.issue_number,
                "No file changes were produced. The issue may need manual attention.",
                token,
                dry_run,
            )
        return 0

    # ── COMMENT MODE (default) ────────────────────────────────────────────────
    if event_path and not args.comment_body:
        event = parse_event_from_file(event_path)
    elif args.comment_body:
        event = parse_event_from_args(args)
    else:
        print("Error: Either GITHUB_EVENT_PATH or --comment-body required")
        return 1

    # Detect command — use temp var so mypy sees narrowing to str before assignment
    _cmd = detect_gptme_command(event.comment_body)
    if not _cmd:
        print("No @gptme command found in comment")
        return 0
    command = _cmd

    print(f"Detected command: {command}")

    # Check allowlist
    if not check_allowlist(event.comment_author, allowlist):
        print(f"User {event.comment_author} is not on the allowlist")
        post_not_allowed_comment(
            event.repository, event.issue_number, event.comment_author, dry_run
        )
        return 1

    # React to comment
    react_to_comment(event.repository, event.comment_id, token, dry_run)

    # Get context
    context = get_context(
        event.repository, event.issue_number, event.is_pull_request, token
    )
    print(f"Context directory: {context['dir']}")

    # Determine action type
    action_type = determine_action_type(command, model)
    print(f"Action type: {action_type}")

    # Validate and set up workspace
    workspace = args.workspace
    if action_type == "make_changes" and not validate_workspace(workspace):
        print("[ERROR] Cannot make changes without a valid git workspace")
        return 1

    branch_name = f"gptme/bot-changes-{event.issue_number}-{event.comment_id}"

    if event.is_pull_request:
        try:
            branch_name = prepare_pr_branch(
                event.repository, event.issue_number, action_type
            )
        except (ValueError, subprocess.CalledProcessError, json.JSONDecodeError) as exc:
            print(f"[ERROR] {exc}")
            return 1
    elif action_type == "make_changes":
        try:
            run_command(["git", "checkout", "-b", branch_name], check=True)
        except subprocess.CalledProcessError as exc:
            print(f"[ERROR] Failed to create branch {branch_name}: {exc}")
            return 1

    # Run gptme
    success = run_gptme(command, context["dir"], workspace, model)
    if not success:
        print("gptme execution failed")
        return 1

    # Post response
    post_response(event.repository, event.issue_number, context["dir"], dry_run)

    # Commit and push if making changes
    if action_type == "make_changes":
        commit_and_push(
            event.repository,
            event.issue_number,
            command,
            workspace,
            branch_name,
            model,
            event.is_pull_request,
            dry_run,
        )

    return 0


if __name__ == "__main__":
    sys.exit(main())
