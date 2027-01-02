"""Git worktree utilities for subagent isolation.

Creates temporary git worktrees so subagents can work on isolated copies
of the repository without interfering with the parent's working directory.
"""

import hashlib
import logging
import os
import re
import shutil
import stat
import subprocess
import uuid
from pathlib import Path

from .git_cmd import GIT_CMD, git_inspect_cmd, git_inspect_env

logger = logging.getLogger(__name__)

# Default base directory for worktrees
DEFAULT_WORKTREE_BASE = Path("/tmp/gptme-worktrees")


def has_changes(worktree_path: Path) -> bool:
    """Return True if the worktree has local changes vs the repository HEAD.

    Checks both uncommitted file modifications and commits that were made
    inside the worktree branch since it was created.

    Args:
        worktree_path: Path to the worktree to inspect.

    Returns:
        True if changed or inspection cannot establish cleanliness. False only
        for a clean worktree with a known branch-creation baseline. This does
        not change cleanup's directory-removal policy or recover dirty files.
    """
    # 1. Uncommitted changes (staged or unstaged)
    if has_uncommitted_changes(worktree_path):
        return True
    try:
        # 2. Committed changes: find commits in the worktree branch that are
        # not reachable from the commit the branch was created at (initial
        # entry in the branch's reflog).
        #
        # git reflog show <branch> lists entries newest-first; the last entry
        # is the creation point. If HEAD != that initial SHA, commits exist.
        branch_r = subprocess.run(
            [*git_inspect_cmd(), "rev-parse", "--abbrev-ref", "HEAD"],
            cwd=worktree_path,
            capture_output=True,
            text=True,
            check=False,
            timeout=10,
            env=git_inspect_env(),
        )
        if branch_r.returncode != 0:
            return True

        branch = branch_r.stdout.removesuffix("\n")
        if (
            not branch
            or branch == "HEAD"
            or branch.startswith("-")
            or any(char.isspace() or ord(char) < 32 for char in branch)
        ):
            # Detached, missing or malformed branch: no known creation point.
            return True

        reflog_r = subprocess.run(
            [*git_inspect_cmd(), "reflog", "show", "--format=%H", branch],
            cwd=worktree_path,
            capture_output=True,
            text=True,
            check=False,
            timeout=10,
            env=git_inspect_env(),
        )
        if reflog_r.returncode != 0:
            return True
        shas = reflog_r.stdout.splitlines()
        if not shas or any(
            re.fullmatch(r"(?:[0-9a-f]{40}|[0-9a-f]{64})", sha) is None for sha in shas
        ):
            return True
        creation_sha = shas[-1]  # oldest reflog entry = creation point
        ahead_r = subprocess.run(
            [*git_inspect_cmd(), "rev-list", "--count", f"{creation_sha}..HEAD"],
            cwd=worktree_path,
            capture_output=True,
            text=True,
            check=False,
            timeout=10,
            env=git_inspect_env(),
        )
        if ahead_r.returncode != 0:
            return True
        count = ahead_r.stdout.removesuffix("\n")
        if re.fullmatch(r"[0-9]+", count) is None:
            return True
        return count.lstrip("0") != ""
    except (subprocess.TimeoutExpired, FileNotFoundError, OSError):
        # On error, assume changes exist (safe default: don't lose modified work)
        return True


def _has_files(directory: Path) -> bool:
    try:
        return any(directory.iterdir())
    except FileNotFoundError:
        return False  # left out by a sparse checkout


def _submodules_have_files(worktree_path: Path) -> bool:
    """Return True if a submodule has files in it, or when git can't tell."""
    index = subprocess.run(
        [*git_inspect_cmd(), "ls-files", "--stage", "-z"],
        env=git_inspect_env(),
        cwd=worktree_path,
        capture_output=True,
        encoding="utf-8",
        errors="surrogateescape",
        check=False,
        timeout=10,
    )
    # Mode 160000 is a submodule.  `git worktree add` leaves it empty.
    return index.returncode != 0 or any(
        _has_files(worktree_path / entry.split("\t", 1)[1])
        for entry in index.stdout.split("\0")
        if entry.startswith("160000 ")
    )


# git-lfs keeps a pointer like this in the index, and the file's content in the
# worktree. Pointers are at most 1024 bytes (git-lfs docs/spec.md).
_LFS_POINTER_MAX = 1024
_LFS_VERSION = b"version https://git-lfs.github.com/spec/v1"


def _lfs_pointer(blob: bytes) -> tuple[str, int] | None:
    """Return the sha256 and size a git-lfs pointer names, None for other blobs."""
    if not blob.endswith(b"\n"):
        return None
    lines = blob[:-1].split(b"\n")
    if lines[0] != _LFS_VERSION:
        return None
    fields = dict(line.partition(b" ")[::2] for line in lines[1:])
    oid = re.fullmatch(rb"sha256:([0-9a-f]{64})", fields.get(b"oid", b""))
    size = re.fullmatch(rb"[0-9]+", fields.get(b"size", b""))
    if oid is None or size is None:
        return None
    return oid.group(1).decode(), int(size.group(0))


def _matches_lfs_pointer(path: Path, mode: str, pointer: tuple[str, int]) -> bool:
    oid, size = pointer
    try:
        st = path.lstat()
        if (
            not stat.S_ISREG(st.st_mode)
            or st.st_size != size
            or bool(st.st_mode & stat.S_IXUSR) != (mode == "100755")
        ):
            return False
        digest = hashlib.sha256()
        with path.open("rb") as f:
            while chunk := f.read(1 << 20):
                digest.update(chunk)
    except OSError:
        return False
    return digest.hexdigest() == oid


def _paths_still_filtered_by_lfs(worktree_path: Path, names: set[str]) -> set[str]:
    """Return the names whose working-tree attributes still set ``filter=lfs``.

    ``git lfs untrack`` and an edit of ``.gitattributes`` drop that attribute
    while the worktree file still matches the old pointer. The file is then a
    real change, and the next commit has to store its bytes.
    """
    if not names:
        return set()
    out = subprocess.run(
        [
            *git_inspect_cmd(worktree_path),
            "check-attr",
            "-z",
            "--stdin",
            "filter",
        ],
        env=git_inspect_env(),
        cwd=worktree_path,
        input="\0".join(sorted(names)) + "\0",
        capture_output=True,
        encoding="utf-8",
        errors="surrogateescape",
        check=True,
        timeout=30,
    ).stdout
    parts = out.split("\0")
    return {parts[i] for i in range(0, len(parts) - 2, 3) if parts[i + 2] == "lfs"}


def _unchanged_lfs_files(worktree_path: Path, names: list[str]) -> set[str]:
    """Return those of *names* whose file is the content their index pointer names.

    ``git status`` runs with every filter off (see :func:`git_inspect_cmd`). When
    it can't tell a file is unchanged from its stat data, for example when the
    file was checked out in the same second the index was written, it compares
    the file with the index blob. For git-lfs that blob is a pointer, so each
    such file looks modified. Instead of running the filter, this checks the
    file's size and sha256 against the pointer. A path counts only while its
    attributes still set ``filter=lfs``; otherwise the bytes are a real change.
    """

    def git(*args: str, stdin: bytes | None = None) -> bytes:
        return subprocess.run(
            [*git_inspect_cmd(), *args],
            env=git_inspect_env(),
            cwd=worktree_path,
            input=stdin,
            capture_output=True,
            check=True,
            timeout=30,
        ).stdout

    wanted = set(names)
    index: dict[str, tuple[str, str]] = {}  # name: (mode, blob)
    for entry in os.fsdecode(git("ls-files", "--stage", "-z")).split("\0"):
        info, _, name = entry.partition("\t")
        mode, blob, stage = (info.split(" ") + ["", "", ""])[:3]
        if name in wanted and stage == "0" and mode in ("100644", "100755"):
            index[name] = (mode, blob)
    if not index:
        return set()
    blobs = sorted({blob for _, blob in index.values()})
    small = []
    for line in git("cat-file", "--batch-check", stdin="\n".join(blobs).encode())[
        :-1
    ].split(b"\n"):
        blob, kind, size = (line.decode().split(" ") + ["", ""])[:3]
        if kind == "blob" and size.isdigit() and int(size) <= _LFS_POINTER_MAX:
            small.append(blob)
    if not small:
        return set()
    out = git("cat-file", "--batch", stdin="\n".join(small).encode())
    pointers: dict[str, tuple[str, int]] = {}
    while out:
        header, _, out = out.partition(b"\n")
        blob, _, size = header.decode().split(" ")
        content, out = out[: int(size)], out[int(size) + 1 :]
        if pointer := _lfs_pointer(content):
            pointers[blob] = pointer
    matched = {
        name
        for name, (mode, blob) in index.items()
        if blob in pointers
        and _matches_lfs_pointer(worktree_path / name, mode, pointers[blob])
    }
    return matched & _paths_still_filtered_by_lfs(worktree_path, matched)


def _status_entries(worktree_path: Path) -> list[str]:
    """Return ``git status -z`` entries (``XY path``) for uncommitted files.

    Leaves out a git-lfs file that only looks modified because the filters are
    off (see :func:`_unchanged_lfs_files`). Raises when git fails.
    """
    status = subprocess.run(
        [
            *git_inspect_cmd(worktree_path),
            "status",
            "--porcelain",
            "-z",
            "--no-renames",
            "--untracked-files=all",
            "--ignore-submodules=dirty",
        ],
        env=git_inspect_env(),
        cwd=worktree_path,
        capture_output=True,
        encoding="utf-8",
        errors="surrogateescape",
        check=False,
        timeout=10,
    )
    if status.returncode != 0:
        raise subprocess.CalledProcessError(status.returncode, status.args)
    entries = [entry for entry in status.stdout.split("\0") if entry]
    modified = [entry[3:] for entry in entries if entry[1:2] == "M"]
    if not modified:
        return entries
    try:
        unchanged = _unchanged_lfs_files(worktree_path, modified)
    except (subprocess.SubprocessError, OSError, UnicodeError, ValueError) as e:
        logger.debug(f"Could not compare git-lfs files in {worktree_path}: {e}")
        unchanged = set()  # count them as changed: nothing is lost
    result = []
    for entry in entries:
        if entry[3:] in unchanged and entry[1:2] == "M":
            if entry[0] == " ":
                continue
            entry = f"{entry[0]}  {entry[3:]}"  # only the staged change is real
        result.append(entry)
    return result


def has_uncommitted_changes(worktree_path: Path) -> bool:
    """Return True if the worktree has staged/unstaged/untracked files.

    Unlike :func:`has_changes` this ignores commits: committed work survives
    removal of the directory on the preserved branch, uncommitted files do not.
    Errs towards True when git cannot answer, and for every worktree with files
    in a submodule: git is not allowed to look in there (see git_inspect_cmd).
    """
    try:
        if _status_entries(worktree_path):
            return True
        return _submodules_have_files(worktree_path)
    except (subprocess.SubprocessError, OSError):
        return True


# Subjects of the commits commit_leftovers makes, and what each one holds.
_SAVED_STAGED = "Staged work of a subagent, saved by gptme"
_SAVED_WORKING = "Uncommitted work of a subagent, saved by gptme"
_SAVED_WHAT = {_SAVED_STAGED: "staged files", _SAVED_WORKING: "working files"}

# Files git keeps in the worktree's admin directory while an operation waits.
_OPERATIONS = (
    # A rebase can pause inside a merge or pick; name the enclosing operation.
    ("rebase-merge", "rebase"),
    ("rebase-apply/applying", "am"),
    ("rebase-apply", "rebase"),
    ("MERGE_HEAD", "merge"),
    ("CHERRY_PICK_HEAD", "cherry-pick"),
    ("REVERT_HEAD", "revert"),
    # A series of picks or reverts, between two of its commits.
    ("sequencer", "cherry-pick"),
)


def _admin_dir(worktree_path: Path) -> Path:
    return _worktree_branch_marker(worktree_path).parent


def _next_step(todo: Path) -> str:
    try:
        return next(
            iter(todo.read_text(encoding="utf-8", errors="replace").split()), ""
        )
    except OSError:
        return ""


def unfinished_operation(worktree_path: Path) -> tuple[str, str, str] | None:
    """Return the merge, cherry-pick, revert or rebase that waits in the worktree.

    As (name, command that finishes it, command that undoes it); None if there
    is none. It waits even when its conflicts are resolved, or it had none
    (``git merge --no-commit``). Raises when git can't locate the admin directory.
    """
    admin = _admin_dir(worktree_path)
    operation = next((op for name, op in _OPERATIONS if (admin / name).exists()), None)
    if operation is None:
        return None
    if (
        operation == "cherry-pick"
        and _next_step(admin / "sequencer" / "todo") == "revert"
    ):
        operation = "revert"
    finish = "git commit" if operation == "merge" else f"git {operation} --continue"
    return operation, finish, f"git {operation} --abort"


def describe_kept_worktree(worktree_path: Path) -> str:
    """Explain what cleanup left in a worktree it kept, for the parent agent.

    Names an operation that waits there, and commits :func:`commit_leftovers`
    already made before saving the rest failed. Returns '' when there is neither,
    or when the path is not a git worktree.
    """
    if not (worktree_path / ".git").exists():
        return ""  # a plain folder: an enclosing repository is not its state
    lines = []
    try:
        operation = unfinished_operation(worktree_path)
        if operation:
            name, finish, undo = operation
            lines.append(
                f"A {name} is still in progress there; gptme left it unfinished. "
                f"Finish it with `{finish}` or undo it with `{undo}` in that folder."
            )
        log = subprocess.run(
            [*git_inspect_cmd(), "log", "-z", "-n", "2", "--format=%h %s", "HEAD"],
            env=git_inspect_env(),
            cwd=worktree_path,
            capture_output=True,
            encoding="utf-8",
            errors="surrogateescape",
            check=False,
            timeout=10,
        )
        saved = []
        for entry in log.stdout.split("\0") if log.returncode == 0 else []:
            sha, _, subject = entry.strip("\n").partition(" ")
            if subject not in _SAVED_WHAT:
                break
            saved.append(f"{sha} ({_SAVED_WHAT[subject]})")
        if saved:
            # The ownership marker can name the old branch during a rebase.
            # Attribute the log's commits to the actual HEAD, not that marker.
            head_ref = subprocess.run(
                [*git_inspect_cmd(), "symbolic-ref", "--quiet", "HEAD"],
                env=git_inspect_env(),
                cwd=worktree_path,
                capture_output=True,
                encoding="utf-8",
                errors="surrogateescape",
                check=False,
                timeout=10,
            )
            location = "at this retained worktree's HEAD"
            if head_ref.returncode == 0:
                branch = head_ref.stdout.strip().removeprefix("refs/heads/")
                location = f"to branch {branch!r}"
            lines.append(
                f"gptme already committed part of the work {location}: "
                f"{', '.join(reversed(saved))}. Any remaining uncommitted work "
                "is only in this folder, in its working files and index."
            )
    except (subprocess.SubprocessError, OSError) as e:
        logger.debug(f"Could not describe {worktree_path}: {e}")
    return "\n".join(lines)


def commit_leftovers(worktree_path: Path) -> bool:
    """Commit uncommitted files to the branch gptme created for the worktree.

    Removing the directory keeps only what that branch has. Returns False if
    something would still be lost, for example because another branch is checked
    out, git has no name and email to commit with, a submodule has files, a
    merge, cherry-pick or revert is unfinished, or a file needs a filter such as
    git-lfs. :func:`describe_kept_worktree` explains a folder this keeps.
    """

    def git(*args: str, stdin: str | None = None) -> str:
        # The subagent could change the repository's config, so none of the
        # programs named there may run here.
        return subprocess.run(
            [*git_inspect_cmd(worktree_path), *args],
            env=git_inspect_env(),
            cwd=worktree_path,
            input=stdin,
            capture_output=True,
            encoding="utf-8",
            errors="surrogateescape",
            check=True,
            timeout=60,
        ).stdout

    try:
        branch = _owned_branch(worktree_path)
        head = git("symbolic-ref", "--quiet", "HEAD").strip()
        # `git add` runs `git status` in a submodule, under its own config.
        # The marker's first line is the branch. A later line is the opening
        # commit, and must not become part of the name.
        if (
            not branch
            or head != f"refs/heads/{branch}"
            or _submodules_have_files(worktree_path)
        ):
            return False
        # Committing would complete the operation the subagent left unfinished.
        if unfinished_operation(worktree_path):
            return False

        def names_of(status: list[str]) -> str:
            return "".join(f"{entry[3:]}\0" for entry in status)

        def blocked(status: list[str]) -> bool:
            # An unfinished merge: `git add` would call its conflicts resolved.
            # A nested repository: a commit would name it and leave its files out.
            # A filter such as git-lfs: filters are off, so the file would be
            # stored whole.
            if any(
                "U" in entry[:2] or entry[:2] in ("AA", "DD") or entry.endswith("/")
                for entry in status
            ):
                return True
            payload = names_of(status)
            if not payload:
                return False
            attributes = git("check-attr", "-z", "--stdin", "filter", stdin=payload)
            return bool(set(attributes.split("\0")[2::3]) - {"unspecified", "unset"})

        entries = _status_entries(worktree_path)
        if blocked(entries):
            return False
        names = names_of(entries)
        if not names:
            return not has_uncommitted_changes(worktree_path)
        # Save the existing index before restaging: a partially staged file may
        # contain a version that no longer exists in the working tree.
        if git("diff", "--cached", "--name-only", "-z"):
            git(
                "commit",
                "--quiet",
                "--no-verify",
                "--no-gpg-sign",
                "-m",
                _SAVED_STAGED,
            )
            # That commit can remove a path (`git rm`). Adding the old list
            # then fails, and anything still uncommitted is left in the folder.
            entries = _status_entries(worktree_path)
            if blocked(entries):
                return False
            names = names_of(entries)
        # Only these names: `git add -A` would also stage a git-lfs file that
        # merely looks modified, whole, as the filters are off.
        if names:
            git(
                "--literal-pathspecs",
                "add",
                "-A",
                "--pathspec-from-file=-",
                "--pathspec-file-nul",
                stdin=names,
            )
        if git("diff", "--cached", "--name-only", "-z"):
            git(
                "commit",
                "--quiet",
                "--no-verify",
                "--no-gpg-sign",
                "-m",
                _SAVED_WORKING,
            )
    except (subprocess.SubprocessError, OSError) as e:
        logger.warning(
            f"Could not commit what is left in {worktree_path}: "
            f"{getattr(e, 'stderr', None) or e}"
        )
        return False
    return not has_uncommitted_changes(worktree_path)


def worktree_is_clean(worktree_path: Path) -> bool:
    """Return True when the worktree has no uncommitted changes and no local commits.

    This is the inverse of :func:`has_changes` and is used as a GC safety
    check: if a retained worktree is clean it is safe to delete; if it has
    changes the caller should publish or discard them first.
    """
    return not has_changes(worktree_path)


def get_git_root(path: Path | None = None) -> Path | None:
    """Find the git repository root from the given path.

    Args:
        path: Directory to search from. Defaults to cwd.

    Returns:
        Path to git repo root, or None if not in a git repo.
    """
    try:
        result = subprocess.run(
            [*git_inspect_cmd(), "rev-parse", "--show-toplevel"],
            check=False,
            capture_output=True,
            text=True,
            cwd=path or Path.cwd(),
            timeout=10,
            env=git_inspect_env(),
        )
        if result.returncode == 0:
            return Path(result.stdout.strip())
    except (subprocess.TimeoutExpired, FileNotFoundError, OSError):
        pass
    return None


def _worktree_branch_marker(worktree_path: Path) -> Path:
    """Locate gptme's ownership marker in the worktree's Git admin directory."""
    result = subprocess.run(
        [*git_inspect_cmd(), "rev-parse", "--absolute-git-dir"],
        cwd=worktree_path,
        capture_output=True,
        text=True,
        check=True,
        timeout=10,
        env=git_inspect_env(),
    )
    return Path(result.stdout.strip()) / "gptme-created-branch"


def create_worktree(
    repo_path: Path,
    branch_name: str | None = None,
    worktree_base: Path | None = None,
) -> Path:
    """Create a git worktree for isolated subagent execution.

    Args:
        repo_path: Path to the git repository root.
        branch_name: Branch name for the worktree. Auto-generated if None.
        worktree_base: Base directory for worktrees. Uses DEFAULT_WORKTREE_BASE if None.

    Returns:
        Path to the created worktree directory.

    Raises:
        subprocess.CalledProcessError: If git worktree creation fails.
        FileNotFoundError: If git is not available.
    """
    if worktree_base is None:
        worktree_base = DEFAULT_WORKTREE_BASE

    if branch_name is None:
        branch_name = f"subagent-{uuid.uuid4().hex[:8]}"

    worktree_path = worktree_base / branch_name
    worktree_base.mkdir(parents=True, exist_ok=True)

    # Create worktree with a new branch based on HEAD
    subprocess.run(
        [GIT_CMD, "worktree", "add", str(worktree_path), "-b", branch_name],
        cwd=repo_path,
        capture_output=True,
        text=True,
        check=True,
        timeout=30,
    )

    try:
        marker = _worktree_branch_marker(worktree_path)
        # The second line is the commit this worktree was opened on. Cleanup
        # compares against it. The primary worktree's HEAD is a different
        # commit when this was called from another worktree. The branch name
        # is still recorded when that commit cannot be read.
        body = branch_name
        try:
            opened = subprocess.run(
                [*git_inspect_cmd(), "rev-parse", "--verify", "HEAD^{commit}"],
                cwd=worktree_path,
                capture_output=True,
                text=True,
                check=True,
                timeout=10,
                env=git_inspect_env(),
            ).stdout.strip()
            if opened:
                body = f"{branch_name}\n{opened}\n"
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired, OSError):
            pass
        marker.write_text(body, encoding="utf-8")
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired, OSError) as e:
        logger.warning(f"Could not record worktree branch ownership: {e}")

    logger.info(f"Created git worktree at {worktree_path} (branch: {branch_name})")
    return worktree_path


def _marker_lines(worktree_path: Path) -> list[str]:
    return (
        _worktree_branch_marker(worktree_path).read_text(encoding="utf-8").splitlines()
    )


def _owned_branch(worktree_path: Path) -> str | None:
    """Branch gptme created, the first line of the ownership marker."""
    lines = _marker_lines(worktree_path)
    name = lines[0].strip() if lines else ""
    return name or None


def _opening_commit(worktree_path: Path) -> str | None:
    """The commit this worktree was created from, if the marker recorded one.

    The first line is the branch name. A marker written before the opening
    commit was recorded has no second line.
    """
    try:
        lines = _marker_lines(worktree_path)
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired, OSError):
        return None
    if len(lines) < 2 or not lines[1].strip():
        return None
    return lines[1].strip()


def _branch_with_work(worktree_path: Path, owned: str) -> str | None:
    """Return the branch that holds what was committed in the worktree.

    Usually that is *owned*, the branch gptme created. A subagent can also check
    out a branch of its own, rename the one it got, or commit on a detached HEAD.
    No branch holds the commits of a detached HEAD, and removing the worktree
    would lose them, so they are put on *owned*, or on a new branch beside it
    when *owned* has other commits. A branch the subagent only looked at isn't
    its work.

    Returns None if there are no commits to keep. Raises when git fails.
    """

    def git(*args: str, ok: tuple[int, ...] = (0,)) -> subprocess.CompletedProcess:
        result = subprocess.run(
            [*git_inspect_cmd(), *args],
            env=git_inspect_env(),
            cwd=worktree_path,
            capture_output=True,
            encoding="utf-8",
            errors="surrogateescape",
            check=False,
            timeout=10,
        )
        if result.returncode not in ok:
            raise subprocess.CalledProcessError(
                result.returncode, result.args, stderr=result.stderr
            )
        return result

    def contains(commit: str, ancestor: str) -> bool:
        args = ("merge-base", "--is-ancestor", ancestor, commit)
        return git(*args, ok=(0, 1)).returncode == 0

    # A recreated branch's reflog starts at the new tip, and deleting HEAD's
    # log makes `git reflog HEAD` show that same line. Neither is the commit
    # this worktree was opened on, and neither is the primary worktree's HEAD
    # when the caller was another worktree. The marker records that commit.
    # An older marker has no second line: fall back to has_changes.
    opened = _opening_commit(worktree_path)

    def already_here(commit: str) -> bool:
        if not opened:
            return True
        return contains(opened, commit)

    def commits_left_behind() -> str | None:
        """A branch checked out here that holds a commit made here.

        Going back to the opening branch, or on to another one, leaves those
        commits where they are. A commit no branch contains, such as one an
        amend or a rebase replaced, is not given a new branch.
        """
        made: list[str] = []
        seen: list[str] = []
        reflog = git("reflog", "show", "--format=%H %gs", "HEAD").stdout.splitlines()
        for move in reflog:
            sha, _, subject = move.partition(" ")
            if subject.startswith("checkout:"):
                rest = subject.removeprefix("checkout: moving from ")
                left, _, right = rest.partition(" to ")
                for name in (left.strip(), right.strip()):
                    if name and name != "HEAD" and name not in seen:
                        seen.append(name)
                continue
            if sha and sha not in made and not already_here(sha):
                made.append(sha)
        if not made:
            return None
        for name in seen:
            ref = f"refs/heads/{name}"
            tip = git("rev-parse", "--verify", "--quiet", ref, ok=(0, 1)).stdout.strip()
            if not tip or already_here(tip):
                continue
            if any(contains(tip, sha) for sha in made):
                return name
        return None

    owned_ref = f"refs/heads/{owned}"
    head_ref = git("symbolic-ref", "--quiet", "HEAD", ok=(0, 1)).stdout.strip()
    head = git("rev-parse", "--verify", "HEAD^{commit}").stdout.strip()
    if head_ref == owned_ref:
        if has_changes(worktree_path) or not already_here(head):
            return owned
        # A detached commit that was then checked out away from is only in the
        # HEAD reflog, where an amend also leaves the commit it replaced.
        return commits_left_behind()
    tip = git("rev-parse", "--verify", "--quiet", owned_ref, ok=(0, 1)).stdout.strip()
    # A renamed branch takes its reflog along. Without one, assume commits.
    start_ref = owned_ref if tip else head_ref
    log = (
        git("reflog", "show", "--format=%H", start_ref).stdout.split()
        if start_ref
        else []
    )
    on_owned = (
        owned if tip and (not log or log[-1] != tip or not already_here(tip)) else None
    )

    # How HEAD got to this commit: only by checkouts means nothing was made there.
    moves = git("reflog", "show", "--format=%H %gs", "HEAD").stdout.splitlines()
    subjects = [move.partition(" ")[2] for move in moves if move.startswith(head)]
    only_visited = bool(subjects) and all(
        subject.startswith("checkout:") for subject in subjects
    )
    if only_visited or (log and log[-1] == head and already_here(head)):
        return on_owned or commits_left_behind()
    holder = head_ref or (
        # Only branches: a tag or stash keeps the commits, but nobody is told of it.
        git(
            "for-each-ref",
            "--count=1",
            f"--contains={head}",
            "--format=%(refname)",
            "refs/heads",
        ).stdout.strip()
    )
    if holder:
        # Two branches with work: both stay, and the one gptme made is named.
        if on_owned and not contains(head, tip):
            return on_owned
        return holder.removeprefix("refs/heads/")
    target = owned if not tip or contains(head, tip) else f"{owned}-detached"
    git("update-ref", f"refs/heads/{target}", head, tip if target == owned else "")
    return target


def _is_merged(repo_path: Path, branch: str | None, into: str) -> bool:
    """Return True if *into* has every commit of *branch*."""
    try:
        result = subprocess.run(
            [
                *git_inspect_cmd(),
                "merge-base",
                "--is-ancestor",
                f"refs/heads/{branch}",
                f"refs/heads/{into}",
            ],
            env=git_inspect_env(),
            cwd=repo_path,
            capture_output=True,
            check=False,
            timeout=10,
        )
    except (subprocess.SubprocessError, OSError):
        return False
    return result.returncode == 0


def cleanup_worktree(
    worktree_path: Path,
    repo_path: Path | None = None,
    keep_branch_if_changed: bool = False,
) -> str | None:
    """Clean up a git worktree and its associated branch.

    Attempts git worktree remove first, falls back to directory removal.
    Attempts to delete the branch recorded when gptme created the worktree,
    since ``git worktree remove`` only removes the working tree, not the branch.

    Args:
        worktree_path: Path to the worktree to remove.
        repo_path: Path to the main repository. If None, attempts to find it.
        keep_branch_if_changed: When True, preserve the branch if the worktree
            has local changes or commits. The working-tree directory is still
            removed; only the branch ref is kept so the caller can inspect or
            merge the changes later.

    Returns:
        The branch that holds the work when ``keep_branch_if_changed=True`` and
        the worktree had changes; ``None`` otherwise. It can be another branch
        than the one gptme created, see :func:`_branch_with_work`.
        If git can't say, nothing is removed and the worktree's path is returned.
    """
    if not worktree_path.exists():
        logger.debug(f"Worktree already removed: {worktree_path}")
        return None

    # Read ownership before removing the worktree. Neither the directory
    # basename nor the current HEAD identifies the branch gptme created.
    branch_name: str | None = None
    try:
        branch_name = _owned_branch(worktree_path)
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired, OSError) as e:
        logger.debug(
            f"Worktree branch ownership unavailable; leaving branch refs alone: {e}"
        )

    # Try to find repo_path if not given
    if repo_path is None:
        try:
            common = subprocess.run(
                [*git_inspect_cmd(), "rev-parse", "--git-common-dir"],
                cwd=worktree_path,
                capture_output=True,
                text=True,
                check=True,
                timeout=10,
                env=git_inspect_env(),
            ).stdout.strip()
            common_path = (worktree_path / common).resolve()
            repo_path = (
                common_path.parent if common_path.name == ".git" else common_path
            )
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired, OSError):
            repo_path = get_git_root(worktree_path)

    # Smart cleanup: preserve the branch that holds the work. Only the branch ref
    # is kept; the directory goes unless git can't tell.
    preserved_branch: str | None = None
    if branch_name and keep_branch_if_changed:
        try:
            preserved_branch = _branch_with_work(worktree_path, branch_name)
        except (subprocess.SubprocessError, OSError) as e:
            logger.warning(
                f"Keeping {worktree_path}: no branch is sure to hold it: {e}"
            )
            return str(worktree_path)
    if preserved_branch:
        logger.info(
            f"Worktree {worktree_path} has changes — preserving branch "
            f"{preserved_branch!r} for inspection/merge. Directory will still be removed."
        )

    # Try git worktree remove (clean approach)
    if repo_path:
        try:
            subprocess.run(
                [GIT_CMD, "worktree", "remove", "--force", str(worktree_path)],
                cwd=repo_path,
                capture_output=True,
                text=True,
                check=True,
                timeout=30,
            )
            logger.info(f"Removed git worktree: {worktree_path}")
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as e:
            logger.warning(f"git worktree remove failed: {e}")
            # Fallback: remove directory manually
            try:
                shutil.rmtree(worktree_path)
                logger.info(f"Removed worktree directory (fallback): {worktree_path}")
            except OSError as e2:
                logger.warning(f"Failed to remove worktree directory: {e2}")

        if preserved_branch and (
            preserved_branch == branch_name
            or not _is_merged(repo_path, branch_name, preserved_branch)
        ):
            # Keep the branch — skip deletion so changes remain accessible.
            return preserved_branch

        # Delete the branch that was created for this worktree.
        # git worktree remove only removes the working tree, not the branch.
        # Without ownership metadata, leave legacy or external branch refs alone.
        if branch_name is not None:
            try:
                result = subprocess.run(
                    [GIT_CMD, "branch", "-D", "--", branch_name],
                    cwd=repo_path,
                    capture_output=True,
                    text=True,
                    check=False,
                    timeout=10,
                )
                if result.returncode == 0:
                    logger.info(f"Deleted worktree branch: {branch_name}")
                else:
                    logger.debug(
                        f"Could not delete branch {branch_name!r}: {result.stderr.strip()}"
                    )
            except (subprocess.TimeoutExpired, OSError) as e:
                logger.debug(f"Branch deletion skipped for {branch_name!r}: {e}")

        # Prune stale worktree entries
        try:
            subprocess.run(
                [GIT_CMD, "worktree", "prune"],
                check=False,
                cwd=repo_path,
                capture_output=True,
                text=True,
                timeout=10,
            )
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired, OSError):
            pass
    else:
        # No repo_path — just remove the directory
        try:
            shutil.rmtree(worktree_path)
            logger.info(f"Removed worktree directory (no repo): {worktree_path}")
        except OSError as e:
            logger.warning(f"Failed to remove worktree directory: {e}")

    return preserved_branch
