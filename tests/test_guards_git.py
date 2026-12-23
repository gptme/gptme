"""Tests for the git safety rules (ported from gptme-contrib)."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from gptme.guards import git
from gptme.guards.adapters import respond


def _reason(*args, **kwargs) -> str | None:
    found = git.detect(*args, **kwargs)
    return found[1] if found else None


guard = SimpleNamespace(
    detect=_reason,
    is_shared_checkout=git.is_shared_checkout,
    shares_stash_stack=git.shares_stash_stack,
    broad_staging_guarded=git.broad_staging_guarded,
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
    broad_staging: bool = False,
):
    return guard.detect(
        command,
        cwd,
        shared_checkout=lambda p: SHARED in (p, *p.parents),
        stash_stack_shared=lambda p: worktrees,
        autostash=lambda p, sub: False,
        broad_staging=lambda p: broad_staging,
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
        "git -c merge.autostash pull --rebase",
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


@pytest.mark.parametrize(
    "command",
    ["git add -A", "git add .", "git add --all", "git add -u", "git commit -am wip"],
)
def test_broad_staging_is_denied_in_any_repo(command):
    reason = detect(command, cwd=OTHER, broad_staging=True)
    assert reason is not None and "stages everything" in reason
    # Whole-tree rules other than staging stay scoped to shared checkouts.
    assert detect("git reset --hard", cwd=OTHER, broad_staging=True) is None
    assert detect("git add src/a.py", cwd=OTHER, broad_staging=True) is None
    assert detect("git commit -m x -- src/a.py", cwd=OTHER, broad_staging=True) is None


def test_broad_staging_in_an_unknown_dir_fails_closed_from_a_repo():
    reason = detect('cd "$X" && git add -A', cwd=OTHER, broad_staging=True)
    assert reason is not None and "cannot tell" in reason
    assert detect('cd "$X" && git add -A', cwd=OTHER) is None


def test_broad_staging_predicate(tmp_path, monkeypatch):
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", os.devnull)
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")
    assert guard.broad_staging_guarded(tmp_path) is False  # not a repo
    repo = tmp_path / "repo"
    repo.mkdir()
    _git("init", "-q", cwd=repo)
    # No commits yet: `git init && git add .` is the initial import.
    assert guard.broad_staging_guarded(repo) is False
    assert guard.detect("git add .", repo) is None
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
    assert guard.broad_staging_guarded(repo) is True
    assert guard.broad_staging_guarded(repo / "not-yet-created") is True
    assert guard.detect("git add -A", repo) is not None
    _git("config", "safety.allowBroadStaging", "true", cwd=repo)
    assert guard.broad_staging_guarded(repo) is False
    assert guard.detect("git add -A", repo) is None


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


def test_orphan_branch_in_a_repo_with_history_is_guarded(tmp_path, monkeypatch):
    # HEAD is unborn, but the repo has history: not an initial import.
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", os.devnull)
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")
    repo = _repo_with_history(tmp_path)
    _git("checkout", "-q", "--orphan", "x", cwd=repo)
    assert guard.broad_staging_guarded(repo) is True


def test_corrupt_ref_fails_closed(tmp_path, monkeypatch):
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", os.devnull)
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")
    repo = _repo_with_history(tmp_path)
    (repo / ".git" / "refs" / "heads" / "main").write_text("")
    assert guard.broad_staging_guarded(repo) is True


@pytest.mark.parametrize(
    "command",
    [
        "git init && git add -A",
        "git init; git add -u",
        "git init && git commit -a -m x",
        "git init --help && git add -A",
    ],
)
@pytest.mark.parametrize("shared", [False, True])
def test_git_init_in_an_existing_repo_is_not_fresh(
    tmp_path, monkeypatch, command, shared
):
    # Re-initializing an existing repo must not switch the rule off.
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", os.devnull)
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")
    repo = _repo_with_history(tmp_path)
    if shared:
        _git("config", "safety.sharedCheckout", "true", cwd=repo)
    assert guard.detect(command, repo) is not None


@pytest.mark.parametrize(
    "command",
    [
        "git rev-parse --git-dir || git init; git add -A",
        "git status || git init; git commit -am x",
        "if ! git rev-parse; then git init; fi; git add -A",
        "git init --separate-git-dir=../.git && git add -A",
        "git init && git add -A",
    ],
)
def test_init_in_an_existing_subdir_of_a_repo_is_not_fresh(
    tmp_path, monkeypatch, command
):
    # The init may never run, and then the add stages the outer repo.
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", os.devnull)
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")
    repo = _repo_with_history(tmp_path)
    sub = repo / "sub"
    sub.mkdir()
    assert guard.detect(command, sub) is not None


def test_git_init_of_a_new_dir_from_a_real_repo_is_fresh(tmp_path, monkeypatch):
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", os.devnull)
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")
    repo = _repo_with_history(tmp_path)
    new = tmp_path / "new"
    assert (
        guard.detect(f"mkdir {new} && cd {new} && git init && git add .", repo) is None
    )
    assert guard.detect(f"git init {new} && git -C {new} add -A", repo) is None
    # A nested repo created by this same command, inside the outer one.
    nested = repo / "nested"
    assert (
        guard.detect(f"mkdir {nested} && cd {nested} && git init && git add -A", repo)
        is None
    )


def test_commit_dash_n_is_no_verify_not_dry_run():
    assert detect("git commit -n -a -m x", cwd=OTHER, broad_staging=True) is not None


def test_deny_message_does_not_advertise_the_opt_out():
    reason = detect("git add -A", cwd=OTHER, broad_staging=True)
    assert reason is not None and "allowBroadStaging" not in reason


@pytest.mark.parametrize(
    "command", ["git add -n .", "git add --dry-run -A", "git commit --dry-run -a"]
)
def test_dry_run_add_is_allowed(command):
    assert detect(command, cwd=OTHER, broad_staging=True) is None


def test_git_init_in_the_same_command_allows_the_initial_import():
    new = OTHER / "new"
    assert (
        detect(
            f"mkdir {new} && cd {new} && git init && git add .",
            cwd=OTHER,
            broad_staging=True,
        )
        is None
    )
    assert (
        detect(
            f"git init {new} && cd {new} && git add -A", cwd=OTHER, broad_staging=True
        )
        is None
    )
    # With `;` the add may run in the starting repo too (if the cd failed).
    assert (
        detect(f"cd {new}; git init; git add .", cwd=OTHER, broad_staging=True)
        is not None
    )
    # A fresh repo elsewhere doesn't exempt this one.
    assert (
        detect(f"git init {new} && git add -A", cwd=OTHER, broad_staging=True)
        is not None
    )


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
    assert detect(command, OTHER, broad_staging=True) is not None
    assert detect(command, OTHER) is None
    assert (
        detect(
            command.replace("git commit", "git commit --dry-run", 1),
            OTHER,
            broad_staging=True,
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
            shared_checkout=lambda p: False,
            stash_stack_shared=lambda p: False,
            broad_staging=lambda p: True,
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
def test_finished_elif_chain_does_not_taint_later_export(branches: str) -> None:
    assert (
        detect(
            f"{branches}; export GIT_DIR=/repo/other/.git; "
            "export GIT_WORK_TREE=/repo/other; git reset --hard",
            SHARED,
        )
        is None
    )


def test_initial_import_exemption_ends_after_commit(
    tmp_path: Path, monkeypatch
) -> None:
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", os.devnull)
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")
    new = tmp_path / "new"
    command = (
        f"git init {new} && git -C {new} commit --allow-empty -m init"
        f" && git -C {new} add -A"
    )
    assert git.detect(command, tmp_path) is not None
    assert git.detect(f"git init {new} && git -C {new} add -A", tmp_path) is None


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
        f"export GIT_DIR={SHARED}/.git; git stash",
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
            broad_staging=lambda p: False,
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
    assert detect(command, cwd=OTHER, broad_staging=True) is not None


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
    assert detect(command, OTHER, broad_staging=True)


@pytest.mark.parametrize("name", ["GIT_DIR", "GIT_WORK_TREE"])
def test_inherited_repo_environment_selects_the_checkout(name):
    found = git.detect(
        "git restore .",
        OTHER,
        env={name: str(SHARED)},
        shared_checkout=lambda p: SHARED in (p, *p.parents),
        stash_stack_shared=lambda p: False,
        autostash=lambda p, sub: False,
        broad_staging=lambda p: False,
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
    assert detect(f"git add {option}", OTHER, broad_staging=True)
    assert detect(f"git add {option} owned.py", OTHER, broad_staging=True) is None


@pytest.mark.parametrize(
    "command",
    [
        'git add -A "$PATHS"',
        'git restore "$PATHS"',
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
        broad_staging=lambda p: False,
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
        broad_staging=lambda p: False,
    )
    assert found, command


def test_unset_of_a_variable_name_after_a_literal_export_fails_closed():
    # "$a"/"$b" may hold GIT_DIR/GIT_WORK_TREE: bash would drop the export and
    # reset the shared checkout the command started in.
    exported = f"export GIT_DIR={OTHER}/.git GIT_WORK_TREE={OTHER}; "
    assert detect(exported + 'unset "$a" "$b"; git reset --hard') is not None
    assert detect(exported + "unset GIT_DIR GIT_WORK_TREE; git reset --hard")
    assert detect(exported + "git reset --hard") is None


def test_inherited_repo_variable_still_applies_when_not_removed():
    found = git.detect(
        "env -u PAGER git reset --hard",
        SHARED,
        env={"GIT_DIR": f"{OTHER}/.git", "GIT_WORK_TREE": str(OTHER)},
        shared_checkout=lambda p: SHARED in (p, *p.parents),
        stash_stack_shared=lambda p: False,
        autostash=lambda p, sub: False,
        broad_staging=lambda p: False,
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
        broad_staging=lambda p: False,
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
    assert detect(command, OTHER, broad_staging=True) is None


@pytest.mark.parametrize(
    "command",
    [
        "GIT_DIR=/repo/shared/.git; export GIT_DIR; git reset --hard",
        "GIT_DIR=/repo/shared/.git && export GIT_DIR && git stash",
        "export GIT_DIR=$REPO; git reset --hard",
        'export GIT_DIR="$(pwd)/.git"; git stash',
    ],
)
def test_name_only_or_unresolvable_export_is_unverifiable(command):
    reason = detect(command, OTHER)
    assert reason is not None, command
    assert "cannot tell which repository" in reason


def test_assignment_of_an_exported_repo_var_is_unverifiable():
    # Once GIT_DIR is exported, `GIT_DIR=x;` updates it in bash. Do not
    # guess; a later destructive git is denied.
    reason = detect(
        "export GIT_DIR=/repo/other/.git; GIT_DIR=/repo/shared/.git; git reset --hard",
        OTHER,
    )
    assert reason is not None
    assert "cannot tell which repository" in reason
    inherited = git.detect(
        "GIT_DIR=/repo/shared/.git; git reset --hard",
        OTHER,
        env={"GIT_DIR": "/repo/other/.git"},
        shared_checkout=lambda p: SHARED in (p, *p.parents),
        stash_stack_shared=lambda p: False,
        autostash=lambda p, sub: False,
        broad_staging=lambda p: False,
    )
    assert inherited is not None
    assert "cannot tell which repository" in inherited[1]


def test_unexported_assignment_does_not_reach_git():
    assert detect("GIT_DIR=/repo/shared/.git; git reset --hard", OTHER) is None


def test_attached_config_value_is_read():
    found = git.detect(
        "git -crebase.autoStash=true pull --rebase",
        SHARED,
        shared_checkout=lambda p: SHARED in (p, *p.parents),
        stash_stack_shared=lambda p: False,
        autostash=lambda p, sub: False,
        broad_staging=lambda p: False,
    )
    assert found


@pytest.mark.parametrize("command", ["git add --al", "git add --a"])
def test_add_all_abbreviation_is_broad(command):
    assert detect(command, OTHER, broad_staging=True) is not None


def test_pathspec_from_file_as_an_option_value_is_not_broad():
    assert (
        detect(
            "git commit -m '--pathspec-from-file=x' -- owned.py",
            OTHER,
            broad_staging=True,
        )
        is None
    )
    assert detect("git commit --pathspec-from-file=p", OTHER, broad_staging=True)


@pytest.mark.parametrize(
    "command",
    [
        "false && export GIT_DIR=/repo/other/.git; git reset --hard",
        "true || export GIT_DIR=/repo/other/.git; git reset --hard",
        "if false; then export GIT_DIR=/repo/other/.git; fi; git reset --hard",
        "if false; then echo skipped; export GIT_DIR=/repo/other/.git; fi; git reset --hard",
        "export GIT_DIR=/repo/other/.git | cat; git reset --hard",
        "export GIT_DIR=/repo/other/.git & git reset --hard",
    ],
)
def test_conditional_or_pipeline_export_is_unverifiable(command):
    reason = detect(command, SHARED)
    assert reason is not None, command
    assert "cannot tell which repository" in reason


@pytest.mark.parametrize(
    "command",
    [
        "export -f GIT_DIR=/repo/other/.git GIT_WORK_TREE=/repo/other; git reset --hard",
        "export -p GIT_DIR=/repo/other/.git; git reset --hard",
        "unset -f GIT_DIR; git reset --hard",
    ],
)
def test_function_or_print_flags_do_not_model_repo_variables(command):
    """`export -f` / `unset -f` act on functions, so the guard cannot follow them."""
    reason = detect(command, SHARED)
    assert reason is not None, command
    assert "cannot tell which repository" in reason


def test_unset_f_does_not_drop_an_inherited_repo_variable():
    found = guard.detect(
        "unset -f GIT_DIR; git reset --hard",
        SHARED,
        env={"GIT_DIR": "/repo/other/.git"},
        shared_checkout=lambda p: SHARED in (p, *p.parents),
        stash_stack_shared=lambda p: False,
        autostash=lambda p, sub: False,
        broad_staging=lambda p: False,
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
            broad_staging=lambda p: False,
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
            broad_staging=lambda p: False,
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
            broad_staging=lambda p: False,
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
            broad_staging=lambda p: True,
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


@pytest.mark.parametrize("enabled", [False, True])
def test_in_command_commit_respects_global_broad_staging_setting(
    tmp_path: Path, monkeypatch, enabled: bool
) -> None:
    config = tmp_path / "gitconfig"
    config.write_text(f"[safety]\nallowBroadStaging = {str(enabled).lower()}\n")
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", str(config))
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")
    new = tmp_path / "new"
    command = (
        f"git init {new} && git -C {new} commit --allow-empty -m init"
        f" && git -C {new} add -A"
    )
    assert (git.detect(command, tmp_path) is None) is enabled


@pytest.mark.parametrize("wrapper", ["sudo", "doas"])
def test_privilege_wrapper_repo_environment_is_unverifiable(wrapper: str) -> None:
    found = git.detect(
        f"export GIT_DIR={OTHER}/.git; export GIT_WORK_TREE={OTHER}; {wrapper} git restore .",
        SHARED,
        shared_checkout=lambda p: p == SHARED,
        stash_stack_shared=lambda p: False,
        broad_staging=lambda p: False,
    )
    assert found is not None


def test_separate_git_dir_marker_recognized(tmp_path: Path) -> None:
    from gptme.guards.git import _git_dir_marker

    meta = tmp_path / "metadata" / "repo"
    (meta / "objects").mkdir(parents=True)
    (meta / "HEAD").write_text("ref: refs/heads/master\n")
    assert _git_dir_marker(meta) == meta


@pytest.mark.parametrize(
    "command",
    [
        "env -S 'GIT_DIR=/repo/shared/.git git reset --hard'",
        "env -S 'git reset --hard'",
        "env -iS'git reset --hard'",
        "env -S git reset --hard",
        "env --split-string='git reset --hard'",
        "env --split 'git reset --hard'",
        "sudo env -S 'git reset --hard'",
        "env -S 'g\"i\"t reset --hard'",
    ],
)
def test_env_split_string_running_git_is_unverifiable(command: str) -> None:
    found = git.detect(command, OTHER, shared_checkout=lambda p: p == SHARED)
    assert found is not None
    assert found[0] == git.UNPARSED


@pytest.mark.parametrize(
    "command",
    [
        "env -S 'ls -la'",
        "env -u S git status",
        "env -uSSH_AUTH_SOCK git status",
        "env git commit -S -m wip owned.py",
    ],
)
def test_env_split_string_check_allows_other_commands(command: str) -> None:
    assert detect(command) is None


@pytest.mark.parametrize("skipped", ["X=1", "env -S 'ls -la'"])
def test_failed_cd_fallback_survives_a_commandless_segment(skipped: str) -> None:
    assert detect(f"cd /repo/other && {skipped}; git reset --hard") is not None
