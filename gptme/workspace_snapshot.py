"""Side-git workspace snapshots for opt-in auto-rollback.

Provides cheap pre/post-tool snapshots without touching the user's ``.git``.
Storage is an XDG-located shadow git repo per workspace fingerprint:

    $XDG_STATE_HOME/gptme/workspace-snapshots/<fingerprint>.git

Each snapshot is a commit in the shadow repo; restore is
``git read-tree --reset -u <tree>`` which makes the working tree match the
snapshot exactly (reverts modifications, removes files added since).

This module ports the validated side-git prototype from Bob (see
``bob/scripts/workspace-snapshot.py`` and idea #217) into reusable form.
The hook integration lives in :mod:`gptme.hooks.auto_snapshots`.
"""

from __future__ import annotations

import logging
import os
import re
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

from .checkpoint import decoded, in_the_way, repo_fingerprint
from .dirs import get_state_dir
from .util.git_cmd import GIT_CMD

logger = logging.getLogger(__name__)

SNAPSHOTS_SUBDIR = "workspace-snapshots"
SNAPSHOT_REF = "refs/heads/snapshots"
_NO_COMMIT_RE = re.compile(
    r"^error: '(.+)/' does not have a commit checked out$", re.MULTILINE
)
DEFAULT_MAX_SNAPSHOTS = 50

# Repository routing belongs to the shadow, not the invoking user's Git session.
# Keep configuration and author/date overrides: pruning intentionally uses them.
_REPOSITORY_ENV = frozenset(
    {
        "GIT_DIR",
        "GIT_WORK_TREE",
        "GIT_COMMON_DIR",
        "GIT_INDEX_FILE",
        "GIT_OBJECT_DIRECTORY",
        "GIT_ALTERNATE_OBJECT_DIRECTORIES",
        "GIT_NAMESPACE",
        "GIT_IMPLICIT_WORK_TREE",
        "GIT_PREFIX",
        "GIT_GRAFT_FILE",
        "GIT_SHALLOW_FILE",
        "GIT_REPLACE_REF_BASE",
        "GIT_NO_REPLACE_OBJECTS",
    }
)


@dataclass
class Shadow:
    """Shadow git repo bound to a workspace tree."""

    workspace: Path
    git_dir: Path

    @classmethod
    def for_workspace(cls, workspace: Path) -> Shadow:
        wp = Path(workspace).resolve()
        fp = repo_fingerprint(wp)
        git_dir = get_state_dir() / SNAPSHOTS_SUBDIR / f"{fp}.git"
        return cls(workspace=wp, git_dir=git_dir)

    def env(self, overrides: dict[str, str] | None = None) -> dict[str, str]:
        """Preserve intended config/identity, but never caller repository routing."""
        e = os.environ.copy()
        if overrides:
            e.update(overrides)
        for name in _REPOSITORY_ENV:
            e.pop(name, None)
        e["GIT_DIR"] = str(self.git_dir)
        e["GIT_WORK_TREE"] = str(self.workspace)
        return e

    def run(
        self,
        *args: str,
        check: bool = True,
        capture: bool = True,
        env: dict[str, str] | None = None,
        errors: str = "backslashreplace",
        paths: list[str] | None = None,
    ) -> subprocess.CompletedProcess:
        """Run git in the shadow repository.

        Git prints paths, and a name in the workspace does not have to be valid
        UTF-8. ``errors`` escapes such a name instead of raising, so one of them
        cannot break a snapshot; a caller that parses names back out of the
        output passes ``surrogateescape`` to keep their bytes intact. ``paths``
        go to git's input, as there can be too many for a command line.
        """
        run_env = self.env(env)
        # Git prints and reads paths in the filesystem encoding (UTF-8 on Windows),
        # which the locale's code page is not.
        encoding = sys.getfilesystemencoding()
        raw = subprocess.run(
            [GIT_CMD, *args],
            env=run_env,
            cwd=self.workspace,
            check=False,
            capture_output=capture,
            input=(
                None if paths is None else "\0".join(paths).encode(encoding, errors)
            ),
        )
        proc = decoded(raw, encoding, errors)
        if check:
            proc.check_returncode()
        return proc

    def stage_all(self) -> None:
        """Stage the whole workspace (``git add -A``).

        Git refuses a folder that is a repository without commits, for example
        after ``git init new-project``, and then stages nothing at all. It reads
        the folder like any other once the index has an entry below it, so add a
        placeholder there. ``git add -A`` drops it again, as no such file exists.

        Files of the folder that are staged here stay in the index, so later
        snapshots keep saving it after its first commit too. A folder that was
        empty until that commit has no such entry: git then records only the
        commit, see :meth:`separate_repos`.
        """
        placeholders: list[str] = []
        try:
            while True:
                # The refusal names the folder, so keep its bytes to seed it below.
                result = self.run(
                    "add",
                    "-A",
                    check=False,
                    env={"LC_ALL": "C"},
                    errors="surrogateescape",
                )
                if result.returncode == 0:
                    return
                refused = {
                    f"{folder}/.gptme-snapshot-placeholder"
                    for folder in _NO_COMMIT_RE.findall(result.stderr)
                }.difference(placeholders)
                if not refused:
                    # Not a repository without commits: git failed for some other
                    # reason, so report it instead of seeding and retrying.
                    raise subprocess.CalledProcessError(
                        result.returncode, result.args, result.stdout, result.stderr
                    )
                # Any blob will do. HEAD is a file every platform can read.
                head = str(self.git_dir / "HEAD")
                blob = self.run(
                    "hash-object", "-w", "--no-filters", head
                ).stdout.strip()
                for path in sorted(refused):
                    self.run(
                        *("update-index", "--add", "--cacheinfo"),
                        f"100644,{blob},{path}",
                    )
                    placeholders.append(path)
        except subprocess.CalledProcessError:
            # The index must not keep files that never existed.
            if placeholders:
                self.run(
                    *("update-index", "--force-remove", "--", *placeholders),
                    check=False,
                )
            raise

    def _missing_from_index(self, tree: str) -> list[str]:
        """Files that ``tree`` has and the index has not."""
        listing = self.run(
            *("diff", "--cached", "--no-renames", "--name-only", "-z"),
            *("--diff-filter=D", tree),
            errors="surrogateescape",
        ).stdout
        return [name for name in listing.split("\0") if name]

    def _run_for(self, paths: list[str], *args: str) -> None:
        """Run a git command for exactly ``paths``."""
        if paths:
            self.run(
                *("--literal-pathspecs", *args),
                *("--pathspec-from-file=-", "--pathspec-file-nul"),
                errors="surrogateescape",
                paths=paths,
            )

    def stage_overwritten(self, tree: str) -> list[str]:
        """Stage the ignored files that checking out ``tree`` would overwrite.

        ``git add -A`` leaves them out, and ``read-tree -u`` replaces them
        without a word. ``tree`` can have such a file from before it was ignored.

        Returns their names, for :meth:`unstage`. Raises ``ValueError`` if such a
        file can't be saved.
        """
        found = {
            in_the_way(self.workspace, name) for name in self._missing_from_index(tree)
        }
        names = {path for path in found if path}
        folders = {
            path
            for path in names
            if (full := self.workspace / path).is_dir() and not full.is_symlink()
        }
        if folders:
            # ``tree`` has a file there, so everything in the folder goes. Snapshots
            # never save some of it, such as .venv, and no repository (name ends
            # with a slash).
            others = ("--literal-pathspecs", "ls-files", "--others", "-z")
            exclude = f"--exclude-from={self.git_dir / 'info' / 'exclude'}"
            ordered = sorted(folders)
            for args in ([], ["--ignored", exclude]):
                for start in range(0, len(ordered), 200):  # a command line has a limit
                    listing = self.run(
                        *(*others, *args, "--", *ordered[start : start + 200]),
                        errors="surrogateescape",
                    ).stdout
                    for name in listing.split("\0"):
                        if name and (args or name.endswith("/")):
                            raise ValueError(f"{name} is in the way and can't be saved")
        paths = sorted(names)
        self._run_for(paths, "add", "-f")
        return paths

    def unstage(self, paths: list[str]) -> None:
        """Take ``paths`` out of the index; git saves them from then on otherwise."""
        try:
            self._run_for(paths, *("rm", "-r", "-f", "-q", "--cached"))
        except subprocess.CalledProcessError as exc:
            logger.warning("cannot take ignored files out of the index: %s", exc.stderr)

    def keep_ignored(self, previous: str) -> None:
        """Put back files of ``previous`` that the restored rules ignore.

        The restored snapshot left them out for that, so it can't tell that they
        are new; ``read-tree -u`` removed them as if they were.
        """
        gone = [
            name
            for name in self._missing_from_index(previous)
            if in_the_way(self.workspace, name) is None
        ]
        # Exits with 1 if none of them is ignored.
        ignored = self.run(
            *("check-ignore", "--no-index", "-z", "--stdin"),
            check=False,
            errors="surrogateescape",
            paths=gone,
        )
        if ignored.returncode > 1:
            ignored.check_returncode()
        self._run_for(
            [name for name in ignored.stdout.split("\0") if name],
            *("restore", f"--source={previous}", "--worktree"),
        )

    def ignored_entries(self) -> set[str]:
        """Files in the index that the workspace's rules ignore.

        Git keeps saving a file it already tracks, even after it is ignored.
        """
        listing = self.run(
            *("ls-files", "--cached", "--ignored", "--exclude-standard", "-z"),
            errors="surrogateescape",
        ).stdout
        return {name for name in listing.split("\0") if name}

    def removed_since(self, previous: str) -> list[str]:
        """Files of ``previous`` that the restore after it removed."""
        return [
            name
            for name in self._missing_from_index(previous)
            if not self._still_there(name)
        ]

    def _still_there(self, name: str) -> bool:
        """A file is there; a folder of the snapshot in its place does not count."""
        path = self.workspace / name
        return os.path.lexists(path) and (path.is_symlink() or not path.is_dir())

    def separate_repos(self) -> list[str]:
        """Folders whose files are not saved, as they are repositories themselves.

        These had commits when first staged. A snapshot records which commit they
        are at, not the files in them.
        """
        listing = self.run("ls-files", "--stage", "-z").stdout
        return [
            entry.split("\t", 1)[1]
            for entry in listing.split("\0")
            if entry.startswith("160000 ")
        ]

    def initialized(self) -> bool:
        return (self.git_dir / "HEAD").exists()


PRE_RESTORE_LABEL = "pre-restore-to-"


_EXCLUDE_RULES = (
    # No leading slash on any rule — matches at any depth in nested monorepos.
    # Leading / would anchor to the shadow-repo root only, missing subdirs.
    ".git/\n"
    ".venv/\n"
    "__pycache__/\n"
    "*.pyc\n"
    "node_modules/\n"
    ".mypy_cache/\n"
    ".ruff_cache/\n"
    ".pytest_cache/\n"
)


# A restored file has to have the bytes it had. This file outranks the workspace's own
# .gitattributes, and ``-text`` also switches off core.autocrlf, which Git for Windows
# sets: a shell script with LF line ends came back with CRLF and did not run any more.
# ``-filter`` is for filters that drop something for good, such as nbstripout, which
# takes the outputs out of a notebook.
_ATTRIBUTE_RULES = "* -text -ident -working-tree-encoding -filter\n"


def _excludes_for(workspace: Path) -> str:
    """Exclude rules for the shadow repo — keep snapshots cheap."""
    del workspace  # rules are workspace-agnostic for v1
    return _EXCLUDE_RULES


def init_shadow(workspace: Path) -> Shadow:
    """Initialize a shadow snapshot repo for ``workspace``. Idempotent."""
    shadow = Shadow.for_workspace(workspace)
    if shadow.initialized():
        return shadow

    shadow.git_dir.mkdir(parents=True, exist_ok=True)
    # Bare initialization has no working tree. Subsequent operations bind the
    # workspace explicitly through Shadow.env().
    init_env = shadow.env()
    init_env.pop("GIT_WORK_TREE")
    subprocess.run(
        [GIT_CMD, "init", "--quiet", "--bare", str(shadow.git_dir)],
        env=init_env,
        check=True,
    )
    # GIT_CONFIG selects a config write target and conflicts with --local.
    # Preserve it for ordinary reads, but bind initialization writes locally.
    config_env = shadow.env()
    config_env.pop("GIT_CONFIG", None)
    subprocess.run(
        [
            GIT_CMD,
            "--git-dir",
            str(shadow.git_dir),
            "config",
            "--local",
            "core.bare",
            "false",
        ],
        env=config_env,
        check=True,
    )
    subprocess.run(
        [
            GIT_CMD,
            "--git-dir",
            str(shadow.git_dir),
            "config",
            "--local",
            "user.email",
            "snapshot@gptme.local",
        ],
        env=config_env,
        check=True,
    )
    subprocess.run(
        [
            GIT_CMD,
            "--git-dir",
            str(shadow.git_dir),
            "config",
            "--local",
            "user.name",
            "gptme-workspace-snapshot",
        ],
        env=config_env,
        check=True,
    )
    # Distinct branch name so user-installed hooks targeting master/main
    # cannot fire on our internal snapshots.
    subprocess.run(
        [
            GIT_CMD,
            "--git-dir",
            str(shadow.git_dir),
            "symbolic-ref",
            "HEAD",
            SNAPSHOT_REF,
        ],
        env=shadow.env(),
        check=True,
    )
    excludes = shadow.git_dir / "info" / "exclude"
    excludes.parent.mkdir(parents=True, exist_ok=True)
    excludes.write_text(_excludes_for(workspace), encoding="utf-8")
    # Only for a new shadow repo. Snapshots in an older one were converted when they were
    # saved, and need the same rules to be converted back.
    (excludes.parent / "attributes").write_text(_ATTRIBUTE_RULES, encoding="utf-8")

    # Take an initial snapshot so `restore` always has a target.
    snapshot(shadow, label="initial")
    return shadow


def snapshot(
    shadow: Shadow,
    label: str = "snapshot",
    stage: bool = True,
    n_msgs: int | None = None,
) -> str | None:
    """Create a snapshot. Returns short SHA, or ``None`` on failure.

    When *n_msgs* is provided it is embedded in the commit message so that
    :func:`get_snapshot_n_msgs` can later reconstruct the conversation size at
    snapshot time for the ``/snapshot diff`` conversation-summary feature.
    """
    if not shadow.initialized():
        return None
    if stage:
        try:
            shadow.stage_all()
        except subprocess.CalledProcessError as exc:
            logger.warning("snapshot: cannot read the workspace: %s", exc.stderr)
            return None
    # The blank line keeps n_msgs out of the subject that git log prints.
    commit_msg = label if n_msgs is None else f"{label}\n\nn_msgs={n_msgs}"
    # Allow empty so consecutive identical snapshots still record a ref.
    # Bypass user hooks: internal bookkeeping, not a social commit.
    result = shadow.run(
        "commit",
        "--allow-empty",
        "--no-verify",
        "--no-gpg-sign",
        "-m",
        commit_msg,
        check=False,
    )
    if result.returncode != 0:
        logger.debug("snapshot commit failed: %s", result.stderr)
        return None
    sha = shadow.run("rev-parse", "--short", "HEAD").stdout.strip()
    return sha


def get_snapshot_n_msgs(shadow: Shadow, sha: str) -> int | None:
    """Return the conversation message count embedded in a snapshot, or ``None``."""
    result = shadow.run("log", "--format=%B", "-1", sha, check=False)
    if result.returncode != 0:
        return None
    for line in result.stdout.splitlines()[1:]:
        if line.startswith("n_msgs="):
            try:
                return int(line.split("=", 1)[1].strip())
            except ValueError:
                pass
    return None


def list_snapshots(shadow: Shadow, limit: int = 20) -> list[tuple[str, str]]:
    """Return list of ``(short_sha, label)`` tuples, newest first."""
    return [(e["sha"], e["label"]) for e in list_snapshots_rich(shadow, limit)]


def list_snapshots_rich(shadow: Shadow, limit: int = 20) -> list[dict]:
    """Return rich snapshot metadata for CLI display.

    Each entry has: ``sha``, ``label``, ``timestamp`` (unix int), ``n_msgs`` (int|None).
    Entries are ordered newest first.
    """
    if not shadow.initialized():
        return []
    # Use ASCII unit-separator (0x1f) to delimit fields and record-separator
    # (0x1e) to delimit entries, so labels with tabs/newlines are safe.
    # Use %B (full raw body) rather than %s so the first line is the clean
    # label, unaffected by git joining lines when there's no blank-line separator.
    result = shadow.run(
        "log",
        "--pretty=format:%h%x1f%ct%x1f%B%x1e",
        "--no-decorate",
        f"-{limit}",
        check=False,
    )
    if result.returncode != 0 or not result.stdout:
        return []
    out: list[dict] = []
    for record in result.stdout.split("\x1e"):
        record = record.strip()
        if not record:
            continue
        parts = record.split("\x1f", 2)
        if len(parts) < 3:
            continue
        sha = parts[0].strip()
        try:
            ts: int | None = int(parts[1].strip())
        except ValueError:
            ts = None
        lines = parts[2].splitlines()
        label = lines[0].strip() if lines else ""
        n_msgs: int | None = None
        for line in lines[1:]:
            if line.startswith("n_msgs="):
                try:
                    n_msgs = int(line.split("=", 1)[1].strip())
                except ValueError:
                    pass
                break
        out.append({"sha": sha, "label": label, "timestamp": ts, "n_msgs": n_msgs})
    return out


def _git_date_env(timestamp: int) -> dict[str, str]:
    git_date = f"{timestamp} +0000"
    return {
        "GIT_AUTHOR_DATE": git_date,
        "GIT_COMMITTER_DATE": git_date,
    }


def _rebuild_snapshot_chain(
    shadow: Shadow, entries: list[tuple[str, str, int]]
) -> str | None:
    """Replay kept snapshot commits while preserving their original timestamps."""
    if not entries:
        return None

    entries.reverse()
    first_tree, first_msg, first_ts = entries[0]
    res = shadow.run(
        "commit-tree",
        first_tree,
        "-m",
        first_msg,
        check=False,
        env=_git_date_env(first_ts),
    )
    if res.returncode != 0:
        return None
    parent = res.stdout.strip()
    for tree, msg, ts in entries[1:]:
        res = shadow.run(
            "commit-tree",
            tree,
            "-p",
            parent,
            "-m",
            msg,
            check=False,
            env=_git_date_env(ts),
        )
        if res.returncode != 0:
            return None
        parent = res.stdout.strip()
    return parent


def restore(shadow: Shadow, snapshot_id: str) -> str | None:
    """Restore the workspace tree from ``snapshot_id``.

    Returns the short SHA of the snapshot that undoes it, or ``None`` on failure.

    Takes a safety snapshot of current state first so restore is reversible.
    Uses ``read-tree --reset -u`` which makes the working tree exactly match
    the snapshot — reverts modifications, removes files added since. Files that
    the snapshot's own rules ignore are kept: it never recorded them.

    HEAD is intentionally NOT moved; snapshots remain a linear audit log.
    """
    if not shadow.initialized():
        return None
    tree = shadow.run("rev-parse", "--verify", f"{snapshot_id}^{{tree}}", check=False)
    if tree.returncode != 0:
        logger.warning("restore: cannot resolve tree for %s", snapshot_id)
        return None
    target = tree.stdout.strip()
    try:
        label = shadow.run("log", "-1", "--format=%s", snapshot_id).stdout
        undoing = label.startswith(PRE_RESTORE_LABEL)
        shadow.stage_all()
        tracked = shadow.ignored_entries()
        ignored = shadow.stage_overwritten(target)
    except (subprocess.CalledProcessError, ValueError) as exc:
        logger.warning(
            "restore: cannot save the workspace first: %s",
            getattr(exc, "stderr", None) or exc,
        )
        return None
    safety_sha = snapshot(
        shadow, label=f"{PRE_RESTORE_LABEL}{snapshot_id}", stage=False
    )
    if safety_sha is None:
        logger.warning(
            "restore: safety pre-restore snapshot failed; aborting to protect working tree"
        )
        shadow.unstage(ignored)
        return None
    result = shadow.run("read-tree", "--reset", "-u", target, check=False)
    if result.returncode != 0:
        logger.warning("restore read-tree failed: %s", result.stderr)
        shadow.unstage(ignored)
        return None
    try:
        shadow.keep_ignored(safety_sha)
    except subprocess.CalledProcessError as exc:
        # They are in the safety snapshot, and the command names them as removed.
        logger.warning("restore: cannot put ignored files back: %s", exc.stderr)
    try:
        # Also when the files could not be put back: later snapshots must not save them.
        if undoing:
            # The copy from before a restore has files that were only added to save
            # them, and git would save them in every snapshot after going back to
            # it. Those that were tracked all along stay, as do all of any other
            # snapshot: git saves its ignored files like any tracked file.
            shadow.unstage(sorted(shadow.ignored_entries() - tracked))
    except subprocess.CalledProcessError as exc:
        logger.warning("restore: cannot unstage ignored files: %s", exc.stderr)
    return safety_sha


def prune(
    shadow: Shadow, keep: int = DEFAULT_MAX_SNAPSHOTS, dry_run: bool = False
) -> int:
    """Keep newest ``keep`` snapshots; drop the rest. Returns dropped count.

    Implementation: collect the ``keep`` newest (tree, message) pairs, replay
    them as a fresh orphan chain, and point SNAPSHOT_REF at the new tip.
    Older commits become unreachable and ``git gc`` can reclaim them.

    When ``dry_run=True``, compute and return the would-be dropped count
    without modifying the snapshot history.
    """
    if not shadow.initialized() or keep <= 0:
        return 0
    count = shadow.run("rev-list", "--count", SNAPSHOT_REF, check=False)
    if count.returncode != 0:
        return 0
    try:
        total = int(count.stdout.strip())
    except ValueError:
        return 0
    if total <= keep:
        return 0
    to_drop = total - keep
    if dry_run:
        return to_drop
    # Collect (tree, full body) for the ``keep`` newest commits in one pass.
    # Use ASCII control characters as record/field separators so commit bodies
    # can still contain ordinary newlines.
    log_output = shadow.run(
        "log",
        "--format=%H%x1f%T%x1f%ct%x1f%B%x1e",
        f"-{keep}",
        SNAPSHOT_REF,
        check=False,
    )
    if log_output.returncode != 0 or not log_output.stdout.strip():
        return 0
    entries: list[tuple[str, str, int]] = []
    for record in log_output.stdout.split("\x1e"):
        record = record.strip()
        if not record:
            continue
        parts = record.split("\x1f", 3)
        if len(parts) != 4:
            continue
        _, tree, ts_str, body = parts
        tree = tree.strip()
        body = body.strip()
        try:
            ts = int(ts_str.strip())
        except ValueError:
            continue
        if tree and body:
            entries.append((tree, body, ts))
    if not entries:
        return 0
    parent = _rebuild_snapshot_chain(shadow, entries)
    if parent is None:
        return 0
    # Point the ref at the new tip.
    reset = shadow.run("update-ref", SNAPSHOT_REF, parent, check=False)
    if reset.returncode != 0:
        return 0
    return to_drop


def prune_by_age(shadow: Shadow, days: int = 30, dry_run: bool = False) -> int:
    """Drop snapshots older than ``days`` days. Returns dropped count.

    Always keeps at least one snapshot (the most recent) regardless of age.
    Implementation mirrors :func:`prune`: collect entries to keep, replay as a
    fresh orphan chain, and point SNAPSHOT_REF at the new tip.

    When ``dry_run=True``, compute and return the would-be dropped count
    without modifying the snapshot history.
    """
    if not shadow.initialized() or days <= 0:
        return 0
    cutoff = int(time.time()) - days * 86400
    total = shadow.run("rev-list", "--count", SNAPSHOT_REF, check=False)
    if total.returncode != 0:
        return 0
    try:
        total_count = int(total.stdout.strip())
    except ValueError:
        return 0
    recent = shadow.run(
        "rev-list",
        "--count",
        f"--since=@{cutoff}",
        SNAPSHOT_REF,
        check=False,
    )
    if recent.returncode != 0:
        return 0
    try:
        keep_count = int(recent.stdout.strip())
    except ValueError:
        return 0
    keep_count = keep_count or 1
    to_drop = total_count - keep_count
    if to_drop <= 0:
        return 0
    if dry_run:
        return to_drop
    # Fetch only the survivors we need to replay.
    log_output = shadow.run(
        "log",
        f"-{keep_count}",
        "--format=%H%x1f%T%x1f%ct%x1f%B%x1e",
        SNAPSHOT_REF,
        check=False,
    )
    if log_output.returncode != 0 or not log_output.stdout.strip():
        return 0
    all_entries: list[tuple[str, str, int]] = []  # (tree, body, timestamp)
    for record in log_output.stdout.split("\x1e"):
        record = record.strip()
        if not record:
            continue
        parts = record.split("\x1f", 3)
        if len(parts) != 4:
            continue
        _, tree, ts_str, body = parts
        tree = tree.strip()
        body = body.strip()
        try:
            ts = int(ts_str.strip())
        except ValueError:
            continue
        if tree and body:
            all_entries.append((tree, body, ts))
    if len(all_entries) != keep_count:
        return 0
    parent = _rebuild_snapshot_chain(shadow, all_entries)
    if parent is None:
        return 0
    reset = shadow.run("update-ref", SNAPSHOT_REF, parent, check=False)
    if reset.returncode != 0:
        return 0
    return to_drop


def tree_hash(shadow: Shadow, stage: bool = True) -> str | None:
    """Return the tree hash of the current workspace state (no commit)."""
    if not shadow.initialized():
        return None
    if stage:
        shadow.stage_all()
    res = shadow.run("write-tree", check=False)
    if res.returncode != 0:
        return None
    return res.stdout.strip() or None
