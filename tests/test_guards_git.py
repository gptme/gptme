"""Tests for the git safety rules (ported from gptme-contrib)."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from gptme.guards import check, git
from gptme.guards.adapters import respond


def _reason(*args, **kwargs) -> str | None:
    found = git.detect(*args, **kwargs)
    return found[1] if found else None


guard = SimpleNamespace(
    detect=_reason,
    is_shared_checkout=git.is_shared_checkout,
    shares_stash_stack=git.shares_stash_stack,
    autostash_enabled=git.autostash_enabled,
    UNKNOWN_DIR=git.UNKNOWN_DIR,
    evaluate_hook=lambda payload: respond("claude", payload),
    subprocess=subprocess,
)

SHARED = Path("/repo/shared")
OTHER = Path("/repo/other")


def detect(
    command: str,
    cwd: Path = SHARED,
    *,
    worktrees: bool = False,
):
    return guard.detect(
        command,
        cwd,
        shared_checkout=lambda p: SHARED in (p, *p.parents),
        stash_stack_shared=lambda p: worktrees,
        autostash=lambda p, sub: False,
    )


@pytest.mark.parametrize(
    "command",
    [
        "git stash",
        "git stash -u",
        "git stash push -m wip",
        "git stash pop",
        "git reset --hard",
        "git reset --hard origin/master",
        "git reset",
        "git reset HEAD",
        "git reset -- .",
        "git reset origin/master",
        "git reset 1a2b3c4d",
        "git reset -q HEAD~2",
        "git reset file.py",  # ambiguous: could be a commit; use `reset -- file.py`
        "git pull --rebase --autostash",
        "git rebase origin/master --autostash",
        "git clean -fd",
        "git clean -df",
        "git clean -f",
        "git clean -fx",
        "git clean -fX",
        "git clean --force",
        "git add -u",
        "git add --update",
        "git add -- .",
        "git add -Av",
        "git add -uv",
        "git add -vA",
        'git add "."',
        "git add --chmod=+x -A",
        "git add -v --ignore-errors .",
        "git checkout -- .",
        "git checkout .",
        "git checkout HEAD -- .",
        "git checkout origin/master -- .",
        'git restore -- "."',
        "git checkout -- '.'",
        'git reset -- "."',
        "git stash; git status",
        "git stash&&git status",
        "git stash|cat",
        "git status # inspect first\ngit reset --hard",
        "git merge --autostash feature",
        "git reset HEAD --",
        "git reset -q HEAD~1 --",
        "if true; then git reset --hard; fi",
        "while true; do git stash; done",
        "! git add -A",
        "{ git clean -fd; }",
        "git -c rebase.autoStash=true pull",
        "git -c rebase.autostash pull --rebase",
        "git add -A >/dev/null 2>&1",
        "cat <<'EOF' > note.txt\nharmless\nEOF\ngit reset --hard",
        "git checkout main .",
        "git reset --keep origin/master",
        "git reset --merge HEAD~1",
        "git checkout -f",
        "git checkout -f main",
        "git checkout --force other-branch",
        "git switch --discard-changes main",
        "git restore .",
        "git restore --staged .",
        "git add -A",
        "git add --all",
        "git add .",
        "git commit -a -m wip",
        "git commit -am wip",
        "git status && git stash",
        "echo hi; git add -A && git commit -m x",
        # Global options before the subcommand must not hide it.
        "git -c core.pager=cat stash",
        "git --no-pager reset --hard",
        "git -c color.ui=never add -A",
        "git --git-dir=.git --work-tree=. clean -fd",
        "git --no-pager -c x=y -p restore .",
        "git restore -- .",
        "git restore --staged -- .",
        "git restore --source=HEAD~1 --worktree -- .",
        "git restore -s HEAD .",
    ],
)
def test_shared_checkout_denies_tree_wide_operations(command):
    reason = detect(command)
    assert reason is not None and "shared checkout" in reason


@pytest.mark.parametrize(
    "command",
    [
        "git status",
        "git stash list",
        "git stash show -p",
        "git add path/to/file.py",
        "git add ./file.py docs/x.md",
        "git commit -m 'fix: thing' -- path/to/file.py",
        "git commit --amend --no-edit",
        "git reset -- path/to/file.py",
        "git reset HEAD path/to/file.py",
        "git reset origin/master -- path/to/file.py",
        "git reset --soft HEAD~1",
        "git pull --ff-only",
        "git restore path/to/file.py",
        "git restore -- path/to/file.py",
        "git restore --staged -- ./file.py",
        "git checkout -- path/to/file.py",
        "git checkout feature-branch",
        "git checkout -b new-branch",
        "git switch main",
        "git checkout ./file.py",
        "git clean -n",
        "git stash apply 1a2b3c4d",
        'git stash apply "$sha"',
        "sha=$(git stash create)",
        "git clean -nd",
        "git add -u path/to/file.py",
        "git add --chmod=+x script.sh",
        "git add -- path/to/file.py",
        "git add -v path/to/file.py",
        "git add -uv path/to/file.py",
        "git add -p",
        'git commit -m "document -a behavior" -- docs/usage.md',
        "git commit -m 'fix: -a and --all in docs' -- README.md",
        "git commit -F msg.txt -- a.py",
        # Text that only mentions destructive commands is not a command.
        "cat > notes.md <<'EOF'\nnever run git stash or git reset --hard here\nEOF",
        "git commit -F - -- a.py <<'EOF'\nfix: stop using git add -A\nEOF",
        'git commit -m "first line\n\nnot git add -A" -- a.py',
        "# git reset --hard would be bad\ngit status",
        "git merge --no-autostash feature",
        "git -c rebase.autoStash=false pull --rebase",
        "git log > out.txt 2>&1",
        "git reset HEAD -- path/to/file.py",
        "if git diff --quiet; then git status; fi",
        "git log --oneline -5",
        "git --no-pager log -1",
        "git -c core.pager=cat diff",
    ],
)
def test_shared_checkout_allows_scoped_operations(command):
    assert detect(command) is None


def test_unmarked_repo_is_not_guarded():
    assert detect("git reset --hard", cwd=OTHER) is None
    assert detect("git add -A", cwd=OTHER) is None


def _repo_with_history(tmp_path: Path) -> Path:
    repo = tmp_path / "repo"
    repo.mkdir()
    _git("init", "-q", "-b", "main", cwd=repo)
    _git(
        "-c",
        "user.email=t@t",
        "-c",
        "user.name=t",
        "commit",
        "-q",
        "--allow-empty",
        "-m",
        "init",
        cwd=repo,
    )
    return repo


def test_commit_dash_n_is_no_verify_not_dry_run():
    assert detect("git commit -n -a -m x", cwd=SHARED) is not None


@pytest.mark.parametrize(
    "command", ["git add -n .", "git add --dry-run -A", "git commit --dry-run -a"]
)
def test_dry_run_add_is_allowed(command):
    assert detect(command, cwd=SHARED) is None


def test_git_dash_c_targets_the_named_repo():
    assert detect(f"git -C {SHARED} reset --hard", cwd=OTHER) is not None
    assert detect(f"git -C {OTHER} reset --hard", cwd=SHARED) is None
    assert detect(f"git --no-pager -C {SHARED} stash", cwd=OTHER) is not None
    # Repeated -C chain, as in git: /repo then shared.
    assert detect("git -C /repo -C shared add -A", cwd=OTHER) is not None


def test_quoted_option_paths_with_spaces(tmp_path):
    spaced = (tmp_path / "My Repos" / "shared").resolve()

    def check(command: str):
        return guard.detect(
            command,
            OTHER,
            shared_checkout=lambda p: spaced in (p, *p.parents),
            stash_stack_shared=lambda p: False,
        )

    assert check(f'git -C "{spaced}" reset --hard') is not None
    assert check(f"git -C '{spaced}' clean -fd") is not None
    assert check(f'git --work-tree="{spaced}" add -A') is not None
    assert check(f'git -C "{spaced}" status') is None
    assert detect(f'git -C "{SHARED}" reset --hard', cwd=OTHER) is not None


def test_git_dir_option_targets_that_repo():
    assert detect(f"git --git-dir={SHARED}/.git stash drop", cwd=OTHER) is not None
    assert detect(f"git --git-dir {SHARED}/.git reset --hard", cwd=OTHER) is not None
    assert detect(f"git --git-dir={OTHER}/.git reset --hard", cwd=SHARED) is not None


@pytest.mark.parametrize(
    "command",
    [
        "true || cd /repo/other && git reset --hard",
        "[ -d .git ] || cd /repo/other && git reset --hard",
        "if false; then cd /repo/other && git status; fi; git reset --hard",
        "cd /repo/other && (make); git reset --hard",
        "cd /repo/other && (make) || git reset --hard",
        "(false) && export GIT_DIR=/repo/other/.git; git reset --hard",
    ],
)
def test_skipped_cd_and_subshell_separators_keep_the_shared_target(
    command: str,
) -> None:
    assert detect(command, SHARED) is not None


@pytest.mark.parametrize(
    "command",
    [
        "git commit -m wip .",
        "git commit -m wip -- .",
        "git commit -m wip :/",
        "git commit --only -m wip .",
        "git commit --include -m wip .",
    ],
)
def test_whole_tree_commit_pathspec_is_broad(command: str) -> None:
    assert detect(command, SHARED) is not None
    assert detect(command, OTHER) is None
    assert (
        detect(
            command.replace("git commit", "git commit --dry-run", 1),
            SHARED,
        )
        is None
    )


def test_commit_parent_pathspec_is_broad_from_a_subdirectory(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    (repo / ".git").mkdir(parents=True)
    sub = repo / "src"
    sub.mkdir()
    assert (
        git.detect(
            "git commit -m wip -- ..",
            sub,
            shared_checkout=lambda p: True,
            stash_stack_shared=lambda p: False,
            autostash=lambda p, subcommand: False,
        )
        is not None
    )


@pytest.mark.parametrize(
    "branches",
    [
        "if false; then :; elif true; then :; fi",
        "if false; then :; elif false; then :; elif true; then :; else :; fi",
        "if true; then if false; then :; elif true; then :; fi; fi",
    ],
)
def test_finished_elif_chain_does_not_taint_later_cd(branches: str) -> None:
    assert detect(f"{branches}; cd /repo/other && git reset --hard", SHARED) is None


def test_failed_cd_then_semicolon_checks_cwd_too():
    # If the cd fails, `git status` is skipped but the reset still runs in cwd.
    assert (
        detect("cd /does-not-exist && git status; git reset --hard", cwd=SHARED)
        is not None
    )
    assert detect(f"cd {OTHER} && git status && git reset --hard", cwd=SHARED) is None


def test_git_dir_environment_and_wrappers_are_followed():
    for command in (
        f"GIT_DIR={SHARED}/.git GIT_WORK_TREE={SHARED} git reset --hard",
        f"env GIT_DIR={SHARED}/.git git reset --hard",
        f"GIT_WORK_TREE={SHARED} git clean -fd",
    ):
        assert detect(command, cwd=OTHER) is not None, command
    for command in (
        "timeout 10 git reset --hard",
        "nice git stash",
        "nice -n 5 git add -A",
        "stdbuf -oL git add -A",
        "sudo -u me git clean -fd",
        "env -u PAGER git reset --hard",
    ):
        assert detect(command, cwd=SHARED) is not None, command
    assert detect("timeout 10 git status", cwd=SHARED) is None
    assert detect(f"GIT_DIR={OTHER}/.git git reset --hard", cwd=OTHER) is None


def test_work_tree_option_targets_that_tree():
    assert detect(f"git --work-tree={SHARED} clean -fd", cwd=OTHER) is not None
    assert detect(f"git --work-tree {SHARED} reset --hard", cwd=OTHER) is not None
    # --work-tree does not change the repository: from inside the shared
    # checkout its index is still the one reset.
    assert detect(f"git --work-tree={OTHER} reset HEAD", cwd=SHARED) is not None
    assert detect("git --work-tree=/tmp stash drop", cwd=SHARED) is not None
    assert (
        detect(f"git --git-dir={OTHER}/.git --work-tree={OTHER} reset", cwd=SHARED)
        is None
    )


def test_chained_relative_cds_resolve_in_order(tmp_path):
    srv = tmp_path / "srv"
    (srv / "shared").mkdir(parents=True)
    unmarked = tmp_path / "unmarked"
    unmarked.mkdir()
    marked = (srv / "shared").resolve()

    def check(command: str):
        return guard.detect(
            command,
            unmarked,
            shared_checkout=lambda p: marked in (p, *p.parents),
            stash_stack_shared=lambda p: False,
        )

    assert check(f"cd {srv} && cd shared && git reset --hard") is not None
    assert check(f"pushd {srv} && cd shared && git add -A") is not None
    assert check(f"cd {srv} && cd .. && git reset --hard") is None


def test_untokenizable_destructive_command_fails_closed_where_guarded():
    for command in ("git merge --autostash feature 'oops", 'git reset --hard "x'):
        reason = detect(command, cwd=SHARED)
        assert reason is not None and "could not be tokenized" in reason
        assert detect(command, cwd=OTHER, worktrees=True) is not None
        # An unmarked repo without linked worktrees keeps its contract.
        assert detect(command, cwd=OTHER) is None
    assert detect("echo 'unbalanced", cwd=SHARED) is None


def test_autostash_enabled_in_config_is_caught():
    def check(command: str, enabled: bool):
        return guard.detect(
            command,
            SHARED,
            shared_checkout=lambda p: True,
            stash_stack_shared=lambda p: False,
            autostash=lambda p, sub: enabled,
        )

    assert check("git pull --rebase", True) is not None
    assert check("git merge feature", True) is not None
    assert check("git pull --rebase", False) is None
    assert check("git pull --no-autostash", True) is None


def test_predicates_fail_closed_when_git_is_unavailable(tmp_path, monkeypatch):
    repo = tmp_path / "repo"
    (repo / ".git").mkdir(parents=True)

    def boom(*args, **kwargs):
        raise OSError("git not found")

    monkeypatch.setattr(guard.subprocess, "run", boom)
    assert guard.is_shared_checkout(repo) is True
    assert guard.autostash_enabled(repo, "pull") is True
    assert guard.is_shared_checkout(tmp_path / "not-a-repo-x") is False


def test_cd_inside_a_subshell_does_not_leak():
    # The cd happens in a subshell; `git add -A` runs in the shared cwd.
    assert detect(f"(cd {OTHER} && make) && git add -A", cwd=SHARED) is not None
    assert detect(f"(cd {OTHER}) && git reset --hard", cwd=SHARED) is not None
    assert detect(f"x=$(cd {OTHER} && pwd) && git stash", cwd=SHARED) is not None
    # Inside the subshell the cd applies.
    assert detect(f"(cd {SHARED} && git reset --hard)", cwd=OTHER) is not None
    assert detect(f"(cd {OTHER} && git reset --hard)", cwd=SHARED) is None


def test_several_cds_check_every_target():
    # cwd unmarked; a later cd lands in the shared checkout.
    assert detect(f"cd /tmp && cd {SHARED} && git reset --hard", cwd=OTHER) is not None
    assert detect(f"cd {OTHER} && cd {SHARED}; git add -A", cwd=OTHER) is not None
    assert detect(f"cd /tmp && cd {OTHER} && git reset --hard", cwd=OTHER) is None


def test_cd_inside_a_quoted_argument_is_not_a_directory_change():
    assert detect(f'git stash push -m "cd {SHARED}"', cwd=OTHER) is None
    assert detect(f"git commit -am 'cd {SHARED}'", cwd=OTHER) is None
    # A quoted cd target still counts.
    assert detect(f'cd "{SHARED}" && git add -A', cwd=OTHER) is not None


def test_unresolvable_directories_fail_closed_where_guarded():
    for command in (
        'cd "$WORKTREE" && git reset --hard',
        'cd /tmp && cd "$SHARED" && git reset --hard',
        'git -C "$REPO" clean -fd',
        "cd `pwd` && git add -A",
    ):
        reason = detect(command, cwd=SHARED)
        assert reason is not None and "literal path" in reason, command
        # An unmarked repo keeps its contract: common `cd "$X"` idioms work.
        assert detect(command, cwd=OTHER) is None, command
    # Harmless commands in an unknown directory stay allowed.
    assert detect('cd "$WORKTREE" && git status', cwd=SHARED) is None
    assert detect('git -C "$REPO" log -1', cwd=SHARED) is None


def test_subshell_pushd_does_not_change_parent_directory_stack() -> None:
    assert (
        detect("pushd /repo/other && (pushd /tmp) && popd && git reset --hard", SHARED)
        is not None
    )


def test_pushd_popd_return_to_the_previous_directory():
    assert (
        detect(f"pushd {OTHER} && make && popd && git add -A", cwd=SHARED) is not None
    )
    assert detect(f"pushd {SHARED} && popd && git add -A", cwd=OTHER) is None
    assert (
        detect("pushd build && make && popd && git commit -am wip", cwd=OTHER) is None
    )


def test_popd_that_may_be_skipped_keeps_the_current_directory():
    # `false && popd` skips the popd, so the shell stays in the pushd target.
    assert (
        detect(f"pushd {SHARED} && true; false && popd; git reset --hard", cwd=OTHER)
        is not None
    )
    assert (
        detect(f"pushd {SHARED} && true; false || popd; git reset --hard", cwd=OTHER)
        is not None
    )
    assert detect(f"pushd {SHARED}; popd; git reset --hard", cwd=OTHER) is None


def test_commit_dash_s_does_not_swallow_the_next_option():
    assert detect("git commit -S -a -m wip", cwd=SHARED) is not None
    assert detect("git commit -S --all -m x", cwd=SHARED) is not None
    assert detect("git commit -Skey123 -m x -- a.py", cwd=SHARED) is None
    assert detect("git commit -uall -m x -- a.py", cwd=SHARED) is None


def test_paths_resolving_to_the_repo_root_are_whole_tree(tmp_path):
    root = tmp_path / "repo"
    (root / ".git").mkdir(parents=True)
    (root / "src").mkdir()

    def check(command: str, cwd: Path):
        return guard.detect(
            command,
            cwd,
            shared_checkout=lambda p: True,
            stash_stack_shared=lambda p: False,
            autostash=lambda p, sub: False,
        )

    for command in (
        "git checkout -- ..",
        "git restore ..",
        "git add ..",
        "git reset -- ..",
    ):
        assert check(command, root / "src") is not None, command
    assert check(f"git restore {root}", root / "src") is not None
    assert check("git restore ./.", root) is not None
    assert check("git restore ../src/a.py", root / "src") is None


def test_cd_with_semicolon_checks_both_directories():
    # `cd X; cmd` runs cmd in X, or in cwd if the cd fails: check both.
    assert detect(f"cd {SHARED}; git reset --hard", cwd=OTHER) is not None
    assert detect(f"cd {OTHER}; git reset --hard", cwd=SHARED) is not None
    assert detect(f"cd {SHARED}\ngit add -A", cwd=OTHER) is not None
    assert detect(f"cd {OTHER}; git reset --hard", cwd=OTHER) is None


def test_single_leading_cd_moves_the_target():
    assert detect(f"cd {OTHER} && git reset --hard", cwd=SHARED) is None
    assert detect(f"cd {SHARED} && git add -A", cwd=OTHER) is not None
    # Two cds could hop back into the shared tree: keep the original cwd.
    assert (
        detect(f"cd {OTHER} && cd {SHARED} && git reset --hard", cwd=SHARED) is not None
    )


def test_stash_stack_rule_in_repos_with_linked_worktrees():
    reason = detect("git stash push -m wip", cwd=OTHER, worktrees=True)
    assert reason is not None and "worktrees share one stash stack" in reason
    for allowed in (
        "git stash list",
        "git stash show",
        "sha=$(git stash create)",
        "git stash apply $sha",
        "git stash apply 1a2b3c4d",
    ):
        assert detect(allowed, cwd=OTHER, worktrees=True) is None, allowed
    assert detect("git stash push", cwd=OTHER, worktrees=False) is None


def _git(*args: str, cwd: Path) -> None:
    subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True)


def test_real_repo_predicates(tmp_path, monkeypatch):
    # The guard reads real git config: keep the developer's global/system out.
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", os.devnull)
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")
    main = tmp_path / "main"
    main.mkdir()
    _git("init", "-q", cwd=main)
    _git(
        "-c",
        "user.email=t@t",
        "-c",
        "user.name=t",
        "commit",
        "-q",
        "--allow-empty",
        "-m",
        "init",
        cwd=main,
    )
    assert guard.is_shared_checkout(main) is False
    assert guard.shares_stash_stack(main) is False
    _git("config", "safety.sharedCheckout", "true", cwd=main)
    assert guard.is_shared_checkout(main) is True
    _git("worktree", "add", "-q", str(tmp_path / "wt"), cwd=main)
    assert guard.shares_stash_stack(main) is True
    assert guard.shares_stash_stack(tmp_path / "wt") is True
    meta = main / ".git" / "worktrees"
    linked = next(p for p in meta.iterdir() if p.is_dir())
    assert guard.shares_stash_stack(linked) is True
    assert (
        git.detect(
            f"git --git-dir={linked} stash clear",
            tmp_path,
            shared_checkout=lambda p: False,
            stash_stack_shared=git.shares_stash_stack,
            autostash=lambda p, sub: False,
        )
        is not None
    )
    assert guard.detect("git add -A", main) is not None
    _git("config", "rebase.autoStash", "true", cwd=main)
    assert guard.detect("git pull --rebase", main) is not None
    _git("config", "rebase.autoStash", "false", cwd=main)
    assert guard.detect("git pull --rebase", main) is None


_HOOK = [sys.executable, "-m", "gptme.guards", "check", "--format", "claude"]


def test_hook_output_and_non_bash_passthrough(tmp_path, monkeypatch):
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", os.devnull)
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")
    main = tmp_path / "main"
    main.mkdir()
    _git("init", "-q", cwd=main)
    _git("config", "safety.sharedCheckout", "true", cwd=main)

    def run(payload: dict) -> str:
        return subprocess.run(
            _HOOK,
            input=json.dumps(payload),
            capture_output=True,
            text=True,
            check=True,
        ).stdout

    denied = json.loads(
        run(
            {
                "tool_name": "Bash",
                "tool_input": {"command": "git stash -u"},
                "cwd": str(main),
            }
        )
    )
    assert denied["hookSpecificOutput"]["permissionDecision"] == "deny"
    assert (
        run(
            {
                "tool_name": "Bash",
                "tool_input": {"command": "git status"},
                "cwd": str(main),
            }
        )
        == ""
    )
    assert run({"tool_name": "Read", "tool_input": {"file_path": "x"}}) == ""
    # Garbage in must never break the Bash tool.
    assert (
        subprocess.run(
            _HOOK,
            input="not json",
            capture_output=True,
            text=True,
            check=False,
        ).returncode
        == 0
    )


def test_unknown_dir_reached_from_a_guarded_repo_fails_closed():
    """`cd <shared> && cd "$SUB"` from an unmarked cwd may still be inside the
    shared checkout, so it fails closed like a `cd "$SUB"` from inside it."""
    for command in (
        f'cd {SHARED} && cd "$SUB" && git reset --hard',
        f'git -C {SHARED} -C "$SUB" reset --hard',
    ):
        reason = detect(command, cwd=OTHER)
        assert reason is not None and "literal path" in reason, command
    assert detect(f'cd {OTHER}/x && cd "$SUB" && git reset --hard', cwd=OTHER) is None


@pytest.mark.parametrize(
    "command",
    [
        "git -C $(git rev-parse --show-toplevel) reset --hard",
        "git -C `git rev-parse --show-toplevel` clean -fd",
        'echo "$(git stash)"',
        "echo `git stash pop`",
        "x=$(git reset --hard); echo $x",
    ],
)
def test_command_substitution_is_one_word_and_its_command_is_checked(command):
    assert detect(command, cwd=SHARED) is not None


def test_heredoc_commit_message_in_a_substitution_is_text():
    command = (
        "git commit -m \"$(cat <<'EOF'\nfix: thing\n\n"
        '1) never git reset --hard or git stash here\n2) unbalanced (\nEOF\n)" '
        "-- a.py && git push"
    )
    assert detect(command, cwd=SHARED) is None


def test_arithmetic_shift_does_not_hide_broad_staging_in_an_ordinary_repo():
    # `<< (2)` is a shift, not a heredoc header: tokenizing must not fail, or
    # the broad-staging rule is skipped for the rest of the line.
    command = "echo $((1 << (2))); git add -A"
    assert detect(command, cwd=SHARED) is not None


def test_add_all_with_pathspecs_is_scoped():
    assert detect("git add -A src/my_feature/", cwd=SHARED) is None
    assert detect("git add --all -- docs/x.md", cwd=SHARED) is None
    assert detect("git add -A", cwd=SHARED) is not None
    assert detect("git add -A .", cwd=SHARED) is not None


def test_not_yet_created_directory_uses_its_parent_repo(tmp_path, monkeypatch):
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", os.devnull)
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")
    repo = tmp_path / "repo"
    repo.mkdir()
    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    assert guard.is_shared_checkout(repo / "sub") is False
    subprocess.run(
        ["git", "-C", str(repo), "config", "safety.sharedCheckout", "true"], check=True
    )
    assert guard.is_shared_checkout(repo / "sub" / "deeper") is True


@pytest.mark.parametrize(
    "command",
    [
        "/usr/bin/env git reset --hard",
        "setsid git stash",
        "echo | xargs git clean -f",
        "env -C /repo/shared git reset --hard",
        "env --chdir=/repo/shared git reset --hard",
        "timeout 5 sudo -D /repo/shared git clean -f",
        "git restore --pathspec-from-file=paths",
        "git checkout --pathspec-from-file paths",
        "git reset --pathspec-from=-",
    ],
)
def test_wrappers_and_pathspec_files_are_followed(command):
    cwd = OTHER if "/repo/shared" in command else SHARED
    assert detect(command, cwd)


@pytest.mark.parametrize(
    "command",
    ["git add --pathspec-from-file=p", "git commit --pathspec-from-file=p"],
)
def test_staging_from_a_pathspec_file_is_broad(command):
    assert detect(command, SHARED)


@pytest.mark.parametrize("name", ["GIT_DIR", "GIT_WORK_TREE"])
def test_inherited_repo_environment_selects_the_checkout(name):
    found = git.detect(
        "git restore .",
        OTHER,
        env={name: str(SHARED)},
        shared_checkout=lambda p: SHARED in (p, *p.parents),
        stash_stack_shared=lambda p: False,
        autostash=lambda p, sub: False,
    )
    assert found


@pytest.mark.parametrize(
    "command",
    [
        "git -C/repo/shared reset --hard",
        "git -C/repo -Cshared reset --hard",
        "(export GIT_DIR=/repo/other/.git); git reset --hard",
        "(export GIT_WORK_TREE=/repo/other); git restore .",
        "git restore ':(top)**'",
        "git checkout -- ':(top,glob)**'",
        "git reset HEAD -- ':(top)*'",
    ],
)
def test_review_git_target_and_pathspec_regressions(command: str) -> None:
    cwd = OTHER if command.startswith("git -C") else SHARED
    assert detect(command, cwd)


@pytest.mark.parametrize("option", ["--u", "--up", "--upd", "--upda", "--updat"])
def test_abbreviated_update_is_broad(option: str) -> None:
    assert detect(f"git add {option}", SHARED)
    assert detect(f"git add {option} owned.py", SHARED) is None


@pytest.mark.parametrize(
    "command",
    [
        'git add -A "$PATHS"',
        "git clean --for -d",
        "git checkout --for",
        "git switch --discard feature",
    ],
)
def test_unverifiable_paths_and_abbreviated_force_are_guarded(command: str) -> None:
    assert detect(command)


def test_failed_cd_classifies_paths_against_every_possible_repo(tmp_path: Path) -> None:
    root = tmp_path / "repo"
    (root / ".git").mkdir(parents=True)
    sub = root / "src"
    sub.mkdir()
    found = git.detect(
        f"cd {tmp_path / 'missing'}; git restore ..",
        sub,
        shared_checkout=lambda p: p == sub,
        stash_stack_shared=lambda p: False,
        autostash=lambda p, subcommand: False,
    )
    assert found


@pytest.mark.parametrize(
    "command",
    [
        "sudo -u git git reset --hard",
        "sudo --user=git git reset --hard",
        "sudo -ugit git clean -f",
        "doas -u git git stash",
    ],
)
def test_wrapper_option_value_named_git_is_not_the_command(command):
    # The wrapper's option value is `git`; the wrapped command is the next one.
    assert detect(command, SHARED) is not None


def test_wrapper_chdir_value_ending_in_git_is_followed():
    assert detect("env -C /repo/shared/git git clean -f", OTHER) is not None
    assert detect("env -C /repo/shared git clean -f", OTHER) is not None


@pytest.mark.parametrize(
    "command",
    [
        "env -u GIT_DIR git reset --hard",
        "env --unset=GIT_DIR git reset --hard",
        "env -uGIT_DIR git reset --hard",
        "env -i git reset --hard",
        "env -iu GIT_DIR git reset --hard",
        "env --ignore-environment git reset --hard",
        "env - git reset --hard",
        "unset GIT_DIR; git reset --hard",
        "unset -v GIT_DIR && git reset --hard",
        "export -n GIT_DIR; git reset --hard",
        'unset "$name"; git reset --hard',
        'unset -v "$a" "$b" && git reset --hard',
    ],
)
def test_removed_repo_variables_no_longer_select_the_repository(command):
    # Inherited GIT_DIR points at an unmarked repo, but the command drops it,
    # so git runs on the shared checkout it was started in.
    found = git.detect(
        command,
        SHARED,
        env={"GIT_DIR": f"{OTHER}/.git"},
        shared_checkout=lambda p: SHARED in (p, *p.parents),
        stash_stack_shared=lambda p: False,
        autostash=lambda p, sub: False,
    )
    assert found, command


def test_unset_of_a_variable_name_after_a_literal_export_fails_closed():
    # "$a"/"$b" may hold GIT_DIR/GIT_WORK_TREE: bash would drop the export and
    # reset the shared checkout the command started in.
    exported = f"export GIT_DIR={OTHER}/.git GIT_WORK_TREE={OTHER}; "
    assert detect(exported + 'unset "$a" "$b"; git reset --hard') is not None
    assert detect(exported + "unset GIT_DIR GIT_WORK_TREE; git reset --hard")


def test_inherited_repo_variable_still_applies_when_not_removed():
    found = git.detect(
        "env -u PAGER git reset --hard",
        SHARED,
        env={"GIT_DIR": f"{OTHER}/.git", "GIT_WORK_TREE": str(OTHER)},
        shared_checkout=lambda p: SHARED in (p, *p.parents),
        stash_stack_shared=lambda p: False,
        autostash=lambda p, sub: False,
    )
    assert found is None
    # Removed in a subshell only: the outer command keeps the variable.
    found = git.detect(
        "(unset GIT_DIR); git reset --hard",
        SHARED,
        env={"GIT_DIR": f"{OTHER}/.git", "GIT_WORK_TREE": str(OTHER)},
        shared_checkout=lambda p: SHARED in (p, *p.parents),
        stash_stack_shared=lambda p: False,
        autostash=lambda p, sub: False,
    )
    assert found is None


@pytest.mark.parametrize(
    "command",
    [
        "git commit -m '--pathspec-from-file support' -- owned.py",
        "git commit -m 'add --pathspec-from-file=x' owned.py",
        "git add -- --pathspec-from-file",
    ],
)
def test_pathspec_from_file_text_outside_options_is_not_broad(command):
    assert detect(command, SHARED) is None


def test_unexported_assignment_does_not_reach_git():
    assert detect("GIT_DIR=/repo/shared/.git; git reset --hard", OTHER) is None


def test_attached_config_value_is_read():
    found = git.detect(
        "git -crebase.autoStash=true pull --rebase",
        SHARED,
        shared_checkout=lambda p: SHARED in (p, *p.parents),
        stash_stack_shared=lambda p: False,
        autostash=lambda p, sub: False,
    )
    assert found


@pytest.mark.parametrize("command", ["git add --al", "git add --a"])
def test_add_all_abbreviation_is_broad(command):
    assert detect(command, SHARED) is not None


def test_pathspec_from_file_as_an_option_value_is_not_broad():
    assert (
        detect(
            "git commit -m '--pathspec-from-file=x' -- owned.py",
            SHARED,
        )
        is None
    )
    assert detect("git commit --pathspec-from-file=p", SHARED)


def test_unset_f_does_not_drop_an_inherited_repo_variable():
    found = guard.detect(
        "unset -f GIT_DIR; git reset --hard",
        SHARED,
        env={"GIT_DIR": "/repo/other/.git"},
        shared_checkout=lambda p: SHARED in (p, *p.parents),
        stash_stack_shared=lambda p: False,
        autostash=lambda p, sub: False,
    )
    assert found is not None


@pytest.mark.parametrize(
    "command",
    [
        "true | cd /repo/other && git reset --hard",
        "echo x | cd /repo/other; git reset --hard",
        "true | cd /repo/other && git -C . reset --hard",
    ],
)
def test_cd_in_a_pipeline_leaves_the_parent_directory(command):
    """Bash runs the cd in a pipeline subshell; the reset still hits SHARED."""
    assert detect(command, SHARED) is not None, command


def test_cd_outside_a_pipeline_still_moves_the_directory():
    assert detect("cd /repo/other && git reset --hard", SHARED) is None


def test_unconditional_export_still_moves_the_repository():
    assert (
        detect("export GIT_DIR=/repo/other/.git; git reset --hard", SHARED) is not None
    )


@pytest.mark.parametrize(
    "command", ["git restore '**'", "git checkout -- '*/**'", "git add './**'"]
)
def test_all_wildcard_pathspecs_are_whole_tree(command):
    assert detect(command, SHARED) is not None, command


def test_partial_wildcard_pathspec_is_not_whole_tree():
    assert detect("git restore '*.py'", SHARED) is None


@pytest.mark.parametrize(
    "ref",
    [
        "stash",
        "refs/stash",
        "refs/stash@{0}",
        "stash@{1}",
        "2",
        "stash^0",
        "refs/stash~0",
        "'stash@{1}^{commit}'",
    ],
)
def test_symbolic_stash_stack_refs_are_stack_writes(ref):
    assert detect(f"git stash apply {ref}", OTHER, worktrees=True) is not None


def test_stash_apply_of_a_commit_is_allowed():
    assert detect("git stash apply 1a2b3c4d", OTHER, worktrees=True) is None


def test_unverifiable_pull_fails_closed_unless_autostash_is_off():
    def run(command, *, autostash_on=True):
        return git.detect(
            command,
            SHARED,
            shared_checkout=lambda p: SHARED in (p, *p.parents),
            stash_stack_shared=lambda p: False,
            autostash=lambda p, sub: autostash_on,
        )

    assert run("false && export GIT_DIR=/x; git pull --rebase") is not None
    assert run('cd "$X" && git pull --rebase') is not None
    assert run("false && export GIT_DIR=/x; git pull --no-autostash") is None


def test_autostash_disabled_by_command_config_skips_the_config_query():
    def run(command):
        return git.detect(
            command,
            SHARED,
            shared_checkout=lambda p: SHARED in (p, *p.parents),
            stash_stack_shared=lambda p: False,
            autostash=lambda p, sub: True,
        )

    assert run("git -c rebase.autoStash=false pull --rebase") is None
    assert run("git -c rebase.autoStash=false rebase origin/master") is None
    # Only the rebase key is disabled; a merging pull still reads merge.autoStash.
    assert run("git -c rebase.autoStash=false pull") is not None
    assert run("git -c rebase.autoStash=false pull --rebase --no-rebase") is not None
    assert run("git pull --rebase") is not None
    # Last-option-wins for --no-autostash --autostash.
    assert run("git merge --no-autostash --autostash feature") is not None
    assert run("git merge --autostash --no-autostash feature") is None


def test_pipeline_export_does_not_escape_subshell() -> None:
    def run(cmd: str):
        return guard.detect(
            cmd,
            SHARED,
            shared_checkout=lambda p: SHARED in (p, *p.parents),
            stash_stack_shared=lambda p: False,
            autostash=lambda p, sub: False,
        )

    assert run("export GIT_DIR=/repo/other/.git | cat; git reset --hard") is not None
    assert (
        run("false && GIT_DIR=/repo/other/.git; export GIT_DIR; git reset --hard")
        is not None
    )


def test_scoped_git_add_variable_allowed_without_broad_flag() -> None:
    assert (
        guard.detect(
            'git add "$f"',
            SHARED,
            shared_checkout=lambda p: False,
            stash_stack_shared=lambda p: False,
            autostash=lambda p, sub: False,
        )
        is None
    )


@pytest.mark.parametrize("block", ["if true; then", "while false; do"])
def test_conditional_directory_growth_is_bounded(block: str, monkeypatch) -> None:
    original = git._resolve
    calls = 0

    def counted(path: str, base: Path) -> Path:
        nonlocal calls
        calls += 1
        assert calls <= 256, "directory-state expansion must stay bounded"
        return original(path, base)

    monkeypatch.setattr(git, "_resolve", counted)
    chain = " && ".join(f"cd d{i}" for i in range(20))
    end = "fi" if block.startswith("if") else "done"
    command = f"{block} {chain} && git status; {end}"
    assert detect(command, OTHER) is None
    # An overflow is uncertainty, not permission to discard possible targets.
    assert detect(command + "; git reset --hard", SHARED) is not None


@pytest.mark.parametrize("option", ["--mess", "--auth", "--dat", "--trail"])
@pytest.mark.parametrize("value", ['"$msg"', "'.'", "'--pathspec-from-file=x'"])
def test_abbreviated_commit_option_values_are_not_paths(option, value) -> None:
    assert detect(f"git commit {option} {value} -- owned.py", SHARED) is None
    assert detect(f"git commit {option} {value} -- .", SHARED) is not None


def test_separate_git_dir_marker_recognized(tmp_path: Path) -> None:
    from gptme.guards.git import _git_dir_marker

    meta = tmp_path / "metadata" / "repo"
    (meta / "objects").mkdir(parents=True)
    (meta / "HEAD").write_text("ref: refs/heads/master\n")
    assert _git_dir_marker(meta) == meta


@pytest.mark.parametrize("skipped", ["X=1", "env -S 'ls -la'"])
def test_failed_cd_fallback_survives_a_commandless_segment(skipped: str) -> None:
    assert detect(f"cd /repo/other && {skipped}; git reset --hard") is not None


@pytest.mark.parametrize(
    "command",
    [
        "git stage -A",
        "git stage .",
        "git stage -u",
        "git --attr-source HEAD reset --hard",
        "git --attr-source=HEAD reset --hard",
    ],
)
def test_stage_alias_and_attr_source_do_not_bypass(command: str) -> None:
    assert detect(command, SHARED)


@pytest.mark.parametrize(
    "command",
    [
        'git commit -m fix -- "$f"',
        "git commit -m msg $(git diff --name-only)",
        'git checkout "$BRANCH"',
        'git checkout -- "$f"',
        'git restore "$f"',
        'git reset -- "$f"',
        'git add "$f"',
    ],
)
def test_variable_path_is_not_the_whole_tree(command: str) -> None:
    assert detect(command, SHARED) is None
    assert detect(command, OTHER) is None


@pytest.mark.parametrize(
    "command",
    [
        'export PATH="$HOME/bin:$PATH"; git reset --hard',
        "source .venv/bin/activate && git reset --hard",
        "set -euo pipefail; git reset --hard",
        "(export GIT_DIR=/repo/shared/.git); git reset --hard",
    ],
)
def test_unrelated_shell_state_stays_verifiable(command: str) -> None:
    assert detect(command, OTHER) is None


def test_long_untokenizable_command_is_checked_quickly() -> None:
    started = time.monotonic()
    assert detect("git " * 20000 + "'", SHARED) is None
    assert time.monotonic() - started < 2


@pytest.mark.parametrize(
    "command", ['cd "$WT" && git reset --hard', 'git -C "$WT" clean -f']
)
def test_unknown_dir_from_an_unmarked_repo_with_worktrees(command: str) -> None:
    # Only stash writes are guarded there, so `cd "$WT"` idioms keep working.
    assert detect(command, OTHER, worktrees=True) is None
    assert detect('cd "$WT" && git stash', OTHER, worktrees=True)
    assert detect(command, SHARED)


@pytest.mark.parametrize(
    "command",
    [
        "git rebase --autostas origin/master",
        "git pull --autost",
        "GIT_COMMON_DIR=/repo/shared/.git git stash clear",
        "export GIT_COMMON_DIR=/repo/shared/.git; git stash clear",
    ],
)
def test_abbreviated_autostash_and_common_dir_are_guarded(command: str) -> None:
    assert detect(command, SHARED, worktrees=True)


@pytest.mark.parametrize("sub", ["merge -m --no-autostash", "rebase -x --no-autostash"])
def test_an_option_value_is_not_an_autostash_opt_out(sub: str) -> None:
    found = git.detect(
        f"git {sub} feature",
        SHARED,
        shared_checkout=lambda p: True,
        stash_stack_shared=lambda p: False,
        autostash=lambda p, subcommand: True,
    )
    assert found is not None


def test_separate_git_dir_with_linked_worktrees_shares_the_stash(tmp_path, monkeypatch):
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", os.devnull)
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")
    main = tmp_path / "main"
    meta = tmp_path / "meta"
    _git("init", "-q", f"--separate-git-dir={meta}", str(main), cwd=tmp_path)
    assert guard.shares_stash_stack(main) is False
    _git(
        "-c",
        "user.email=t@t",
        "-c",
        "user.name=t",
        "commit",
        "-q",
        "--allow-empty",
        "-m",
        "init",
        cwd=main,
    )
    _git("worktree", "add", "-q", str(tmp_path / "linked"), cwd=main)
    assert guard.shares_stash_stack(main) is True


# --- broad staging: the opt-out and the exemption --------------------------


def _repo(path: Path, *, commit: bool = True) -> Path:
    subprocess.run(["git", "init", "-q", str(path)], check=True)
    if commit:
        _git(
            "-c",
            "user.name=t",
            "-c",
            "user.email=t@example.com",
            "commit",
            "-q",
            "--allow-empty",
            "-m",
            "init",
            cwd=path,
        )
    return path


BROAD = [
    "git add -A",
    "git add -u",
    "git add .",
    "git add --all src/",
    "git commit -a -m x",
    "git commit -am x && git add -A",
]


@pytest.fixture
def isolated_git_config(monkeypatch):
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", "/dev/null")
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")


@pytest.mark.parametrize("command", BROAD)
def test_broad_staging_opt_out(tmp_path, isolated_git_config, command):
    repo = _repo(tmp_path / "repo")
    refused = check(command, cwd=repo)
    assert refused.rule == "shell-denylist"
    assert "safety.allowBroadStaging true" in refused.reason
    _git("config", "safety.allowBroadStaging", "true", cwd=repo)
    assert check(command, cwd=repo).action == "allow"


@pytest.mark.parametrize("command", BROAD[:-1])
def test_repo_without_commits_may_stage_broadly(tmp_path, isolated_git_config, command):
    repo = _repo(tmp_path / "repo", commit=False)
    assert check(command, cwd=repo).action == "allow"


@pytest.mark.parametrize("seen", ['echo "$(git add -A)"', "bash -c 'git add -A'"])
def test_an_add_in_quotes_does_not_make_up_for_a_hidden_one(
    tmp_path, isolated_git_config, seen
):
    """`find -exec` hides its command, which stages in the repository with commits."""
    fresh = _repo(tmp_path / "fresh", commit=False)
    committed = _repo(tmp_path / "committed")
    assert check(seen, cwd=fresh).action == "allow"
    command = f"{seen}; find {committed} -maxdepth 0 -execdir git add -A \\;"
    assert check(command, cwd=fresh).rule == "shell-denylist"


@pytest.mark.parametrize(
    "command",
    [
        "echo 'now git add -A here'; git add -A",
        "git add . && git commit -m 'stop using git add . here'",
        'git add -A && git commit -m "document git add -A usage"',
        "git add . && git commit -F - <<'EOF'\nuse git add . less\nEOF",
        "git add . && git commit -F - <<EOF\nuse git add . less\nEOF",
    ],
)
def test_opt_out_holds_when_plain_text_names_the_command(
    tmp_path, isolated_git_config, command
):
    repo = _repo(tmp_path / "repo")
    assert check(command, cwd=repo).rule == "shell-denylist"
    _git("config", "safety.allowBroadStaging", "true", cwd=repo)
    assert check(command, cwd=repo).action == "allow"


@pytest.mark.parametrize(
    "seen",
    [
        "bash <<'EOF'\ngit add -A\nEOF",
        'echo "$(echo "a"; git add -A; echo "b")"',
        """echo "$(echo "it's $(git add -A) ")" '""" + "'",
        "cat <<EOF\n$(git add -A)\nEOF",
        "cat <<'A' <<B\nx\nA\n$(git add -A)\nB",
    ],
)
def test_an_add_that_runs_does_not_make_up_for_a_hidden_one(
    tmp_path, isolated_git_config, seen
):
    fresh = _repo(tmp_path / "fresh", commit=False)
    committed = _repo(tmp_path / "committed")
    command = f"{seen}\nfind {committed} -maxdepth 0 -execdir git add -A \\;"
    assert check(command, cwd=fresh).rule == "shell-denylist"


@pytest.mark.parametrize(
    ("command", "refused"),
    [
        ("git add -u -N", True),
        ("git add -uN", True),
        ("git add -N -u", True),
        ("find . -maxdepth 0 -execdir git add -u \\;", True),
        ("git add -u -n", False),
        ("git add -un", False),
        ("git add -N new.py", False),
    ],
)
def test_only_a_dry_run_or_a_path_excuses_add_update(
    tmp_path, isolated_git_config, command, refused
):
    repo = _repo(tmp_path / "repo")
    assert (check(command, cwd=repo).rule == "shell-denylist") is refused


def test_first_add_in_the_command_that_creates_the_repo(tmp_path, isolated_git_config):
    command = "mkdir new && cd new && git init && git add . && git commit -m x"
    assert check(command, cwd=tmp_path).action == "allow"


@pytest.mark.parametrize(
    "command",
    [
        "git init && git add . && git commit -m x && touch y && git add -A",
        "git init new && cd new && git add . && git commit -m x && cd src && git add .",
        "git init new && git -C new commit --allow-empty -m x && cd new && git add .",
        "git init && git pull /src master && git add -A",
        'git init && git add . && git -C "$X" commit -m x && git add -A',
        "cd empty && git add . && git commit -m x && git add -A",
        "cd empty && git commit -am x && git add -A",
        "cd empty/src && git add . && git commit -m x && cd .. && git add -A",
    ],
)
def test_the_first_commit_ends_the_exemption(tmp_path, isolated_git_config, command):
    (_repo(tmp_path / "empty", commit=False) / "src").mkdir()
    assert check(command, cwd=tmp_path).rule == "shell-denylist"
    # The user's own opt-out still counts, also for a repository made just now.
    config = tmp_path / "gitconfig"
    config.write_text("[safety]\n\tallowBroadStaging = true\n")
    env = {**os.environ, "GIT_CONFIG_GLOBAL": str(config)}
    if "$X" not in command:
        assert check(command, cwd=tmp_path, env=env).action == "allow"


def test_a_commit_in_a_new_nested_repository_counts(tmp_path, isolated_git_config):
    parent = _repo(tmp_path / "parent", commit=False)
    (parent / "src").mkdir()
    command = "git init src && cd src && git commit --allow-empty -m x; git add -A"
    assert check(command, cwd=parent).rule == "shell-denylist"


def test_a_commit_elsewhere_leaves_the_exemption(tmp_path, isolated_git_config):
    _repo(tmp_path / "done")
    (_repo(tmp_path / "empty", commit=False) / "src").mkdir()
    nested = (
        "cd empty && git init src && cd src && git add . && git commit -m x"
        " && cd .. && git add README"
    )
    assert check(f"{nested} && git add -A", cwd=tmp_path).action == "allow"
    command = (
        "git -C done commit --allow-empty -m x && git init new && cd new && git add ."
    )
    assert check(command, cwd=tmp_path).action == "allow"


def test_queries_use_the_environment_the_command_gets(tmp_path, isolated_git_config):
    repo = _repo(tmp_path / "repo")

    def env(key: str) -> dict[str, str]:
        return {
            **os.environ,
            "GIT_CONFIG_COUNT": "1",
            "GIT_CONFIG_KEY_0": key,
            "GIT_CONFIG_VALUE_0": "true",
        }

    shared = env("safety.sharedCheckout")
    assert check("git restore .", cwd=repo).action == "allow"
    assert check("git restore .", cwd=repo, env=shared).rule == "git-shared-checkout"
    opted_out = env("safety.allowBroadStaging")
    assert check("git add -A", cwd=repo).action == "deny"
    assert check("git add -A", cwd=repo, env=opted_out).action == "allow"
    _git("config", "safety.sharedCheckout", "true", cwd=repo)
    assert check("git rebase x", cwd=repo).action == "allow"
    autostash = env("rebase.autoStash")
    assert check("git rebase x", cwd=repo, env=autostash).rule == "git-shared-checkout"


@pytest.mark.parametrize(
    "command",
    [
        "mkdir sub && cd sub && git init && git add . && git commit -m x",
        "cd existing_dir && git init && git add -A",
        "git init sub && cd sub && git add .",
    ],
)
def test_nested_git_init_inside_committed_repo_is_exempt(
    tmp_path, isolated_git_config, command
):
    parent = _repo(tmp_path / "parent")
    (parent / "existing_dir").mkdir()
    assert check(command, cwd=parent).action == "allow"


@pytest.mark.parametrize(
    "command",
    [
        "true || git init; git add -A",
        "true || git init && git add -A",
        "true || (echo x && git init) && git add -A",
        "false && git init || git add -A",
        "false && git init\ngit add -A",
        "if false; then git init; fi; git add -A",
        "! git init && git add -A",
        "git init | cat && git add -A",
        "git init & git add -A",
        "f() { git init && true; } && git add -A",
        "git init && cd nested && git add -A",
    ],
)
def test_init_that_may_not_have_run_exempts_nothing(
    tmp_path, isolated_git_config, command
):
    parent = _repo(tmp_path / "parent")
    (parent / "src").mkdir()
    _repo(parent / "src" / "nested")
    assert check(command, cwd=parent / "src").action == "deny"


@pytest.mark.parametrize(
    "command",
    [
        "GIT_DIR={git_dir} git init && GIT_DIR={git_dir} git add -A",
        "git --git-dir={git_dir} init && git --git-dir={git_dir} add -A",
    ],
)
def test_reinit_through_git_dir_is_not_exempt(tmp_path, isolated_git_config, command):
    git_dir = _repo(tmp_path / "repo") / ".git"
    outside = tmp_path / "outside"
    outside.mkdir()
    assert check(command.format(git_dir=git_dir), cwd=outside).action == "deny"
    inherited = check(
        "git init && git add -A", cwd=outside, env={"GIT_DIR": str(git_dir)}
    )
    assert inherited.action == "deny"


def test_reinit_existing_committed_repo_is_not_exempt(tmp_path, isolated_git_config):
    repo = _repo(tmp_path / "repo")
    assert check("git init && git add .", cwd=repo).action == "deny"


def test_nested_git_clone_inside_exempt_parent_is_not_exempt(
    tmp_path, isolated_git_config
):
    parent = _repo(tmp_path / "parent", commit=False)
    assert (
        check(
            "git clone https://example.com/r.git sub && cd sub && git add .", cwd=parent
        ).action
        == "deny"
    )


@pytest.mark.parametrize(
    "command",
    [
        "git init new && git clone /src new/sub && cd new/sub && git add .",
        "git clone /src empty && cd empty && git add .",
    ],
)
def test_a_clone_does_not_inherit_an_exemption(tmp_path, isolated_git_config, command):
    """The clone has commits, whatever its directory looks like before it runs."""
    (tmp_path / "empty").mkdir()
    assert check(command, cwd=tmp_path).action == "deny"


def test_a_clone_leaves_other_exempt_repositories_alone(tmp_path, isolated_git_config):
    _repo(tmp_path / "open", commit=False)
    for command in (
        "git clone /src other && cd open && git add .",
        "git clone /src other && git init new && cd new && git add .",
    ):
        assert check(command, cwd=tmp_path).action == "allow"


@pytest.mark.parametrize(
    "command",
    [
        "cd {closed} && git add -A",
        "git add -A; cd {closed} && git add -A",
        "cd {closed}; git commit -am x",
        'cd "$X" && git add -A',
        "git add -A && find . -exec git add -A ;",
        "git -C . add -A && find . -execdir git add -A ;",
        "git add -A && git reset --hard",
    ],
)
def test_exemption_covers_only_the_exempt_repo(tmp_path, isolated_git_config, command):
    open_repo = _repo(tmp_path / "open", commit=False)
    closed = _repo(tmp_path / "closed")
    command = command.format(closed=closed)
    assert check(command, cwd=open_repo).action == "deny"


def test_exempt_repo_allows_each_way_to_call_git(tmp_path, isolated_git_config):
    repo = _repo(tmp_path / "open", commit=False)
    for command in ("env A=1 git add -A", "A=1 git add -A", "git -C . add -A"):
        assert check(f"{command} && git add .", cwd=repo).action == "allow"


def test_opt_out_does_not_open_a_shared_checkout(tmp_path, isolated_git_config):
    repo = _repo(tmp_path / "repo")
    _git("config", "safety.allowBroadStaging", "true", cwd=repo)
    _git("config", "safety.sharedCheckout", "true", cwd=repo)
    assert check("git add -A", cwd=repo).rule == "git-shared-checkout"


def test_named_git_dir_decides_the_stash_stack(tmp_path, isolated_git_config):
    linked = _repo(tmp_path / "linked")
    _git("worktree", "add", "-q", str(tmp_path / "wt"), "-b", "wt", cwd=linked)
    plain = _repo(tmp_path / "plain")
    assert check(f"git --git-dir={plain}/.git stash", cwd=linked).action == "allow"
    assert check(f"git --git-dir={linked}/.git stash", cwd=plain).action == "deny"


@pytest.mark.parametrize(
    "command",
    [
        "git pull --rebase",
        "git -c merge.autostash pull --rebase",
    ],
)
def test_pull_rebase_ignores_merge_autostash(tmp_path, isolated_git_config, command):
    repo = _repo(tmp_path / "repo")
    _git("config", "safety.sharedCheckout", "true", cwd=repo)
    _git("config", "merge.autoStash", "true", cwd=repo)
    assert check(command, cwd=repo).action == "allow"
    assert check("git pull --no-rebase", cwd=repo).action == "deny"


@pytest.mark.parametrize("value", ["false", "no", "off", "0", "00", "False", "OFF", ""])
def test_pull_with_a_false_rebase_value_is_a_merge(
    tmp_path, isolated_git_config, value
):
    """Git merges for each of these, so ``merge.autoStash`` applies."""
    repo = _repo(tmp_path / "repo")
    _git("config", "safety.sharedCheckout", "true", cwd=repo)
    _git("config", "merge.autoStash", "true", cwd=repo)
    assert check(f"git pull --rebase={value}", cwd=repo).action == "deny"


@pytest.mark.parametrize(
    ("command", "action"),
    [
        ("cd link && cd .. && git restore .", "deny"),
        ("cd link/.. && git restore .", "deny"),
        ("pushd link && cd .. && git restore .", "deny"),
        ("cd link && git restore .", "allow"),
        ("cd link && git -C .. restore .", "allow"),
        ("cd -P link && cd .. && git restore .", "allow"),
    ],
)
def test_cd_follows_the_shell_through_a_symlink(
    tmp_path, isolated_git_config, command, action
):
    """``cd ..`` goes back over the link; ``git -C ..`` goes to the real parent."""
    shared, other = _repo(tmp_path / "shared"), _repo(tmp_path / "other")
    _git("config", "safety.sharedCheckout", "true", cwd=shared)
    (other / "child").mkdir()
    (shared / "link").symlink_to(other / "child")
    assert check(command, cwd=shared).action == action


@pytest.mark.parametrize(
    ("command", "denied"),
    [
        ("pushd {other} && pushd && git restore .", True),
        ("pushd {other} && pushd && pushd && git restore .", False),
        ("pushd {other} && pushd +1 && git restore .", True),
        ("pushd {other} && popd +1 && git restore .", True),
        ("pushd {other} && git restore .", False),
    ],
)
def test_pushd_without_a_directory_swaps(
    tmp_path, isolated_git_config, command, denied
):
    shared, other = _repo(tmp_path / "shared"), _repo(tmp_path / "other")
    _git("config", "safety.sharedCheckout", "true", cwd=shared)
    action = check(command.format(other=other), cwd=shared).action
    assert action == ("deny" if denied else "allow")


def test_no_repository_is_no_exemption(tmp_path, isolated_git_config):
    repo = _repo(tmp_path / "repo")
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    command = f"export GIT_DIR={repo}/.git; git add -A"
    assert check(command, cwd=elsewhere).action == "deny"
    assert check("git init && git add -A", cwd=elsewhere).action == "allow"


def test_init_shared_takes_no_separate_value(tmp_path, isolated_git_config):
    """``--shared child`` creates ``child``; the parent keeps its history."""
    repo = _repo(tmp_path / "repo")
    (repo / "src").mkdir()
    command = "git init --shared child && git add -A"
    assert check(command, cwd=repo / "src").action == "deny"
