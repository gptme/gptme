"""Workspace checkpoint primitives for ``gptme checkpoint``.

Lightweight, Git-backed recovery markers for single-root Git workspaces:
record the current ``HEAD``, list previous checkpoints, diff against them,
and restore by ``git reset --hard <head>``.

This is **not** conversation backtracking (see gptme/gptme#523) — it is purely
about recovering filesystem state when an agent run touches more than the user
expected. The implementation is conservative on purpose:

- ``clean_git`` workspaces are checkpointed and restored without ceremony.
- ``dirty_git`` workspaces require explicit ``--include-dirty``.
- ``non_git`` and ``multi_root`` workspaces are refused entirely in this MVP.
- ``inspection_failed`` is always refused, including with ``--include-dirty``.

Storage lives in ``$XDG_STATE_HOME/gptme/checkpoints/<fingerprint>.jsonl``
(via :func:`gptme.dirs.get_state_dir`) so user repos stay clean — no
``.gptme/`` directory written into the working tree.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import os
import re
import subprocess
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

from .dirs import get_state_dir
from .util.git_cmd import GIT_CMD, git_inspect_cmd, git_inspect_env

BackendKind = Literal[
    "clean_git", "dirty_git", "non_git", "no_commits", "multi_root", "inspection_failed"
]

CHECKPOINTS_SUBDIR = "checkpoints"

# ``create --include-dirty`` allows a dirty workspace, but a later restore can only
# bring back what was committed.
_HEAD_ONLY_NOTE = (
    "Only the last commit is recorded. Uncommitted changes are not saved: "
    "commit them, or a restore cannot bring them back."
)


class CheckpointError(Exception):
    """Checkpoint operation refused or failed."""


@dataclasses.dataclass(frozen=True)
class BackendDecision:
    """Result of inspecting a path for checkpoint backend applicability."""

    kind: BackendKind
    workspace: Path
    repo_root: Path | None
    head_sha: str | None
    dirty_tracked: int
    untracked: int
    worktree_count: int
    submodule_count: int
    reason: str

    def safe_to_create(self) -> bool:
        return self.kind == "clean_git"

    def safe_to_restore(self) -> bool:
        return self.kind == "clean_git"


@dataclasses.dataclass(frozen=True)
class CheckpointRecord:
    """A single checkpoint entry in the ledger."""

    session_id: str
    timestamp: str  # ISO 8601 with timezone
    head_sha: str
    workspace: str  # resolved absolute path

    def to_json(self) -> str:
        return json.dumps(dataclasses.asdict(self), ensure_ascii=False)


def decoded(
    proc: subprocess.CompletedProcess[bytes], encoding: str, errors: str
) -> subprocess.CompletedProcess[str]:
    """Text of a finished process, with every ``\\r`` in it kept.

    ``text=True`` turns a carriage return into a newline, which changes a file
    name that has one and that is read back from a ``-z`` listing.
    """

    def text(data: bytes | None) -> str | None:
        return None if data is None else data.decode(encoding, errors)

    return subprocess.CompletedProcess(
        proc.args, proc.returncode, text(proc.stdout), text(proc.stderr)
    )


def _git(repo: Path, *args: str, errors: str = "strict") -> str:
    """Inspect Git state; unsuccessful queries must never look like empty results."""
    prefix = git_inspect_cmd(repo if args[0] == "status" else None)
    raw = subprocess.run(
        [*prefix, *args],
        cwd=str(repo),
        capture_output=True,
        check=False,
        timeout=30,
        # Stable discovery diagnostics; inspection must not refresh the index.
        env={**git_inspect_env(), "LC_ALL": "C", "GIT_OPTIONAL_LOCKS": "0"},
    )
    # The output can be a path. Git prints paths in the filesystem encoding,
    # which on Windows is UTF-8 and not the locale's code page. Decoding is
    # strict: classify() refuses a path that cannot be written to the ledger.
    proc = decoded(raw, sys.getfilesystemencoding(), errors)
    proc.check_returncode()
    return proc.stdout.rstrip("\n")


def _find_repo_root(path: Path) -> Path | None:
    if not path.exists():
        return None
    try:
        out = _git(path, "rev-parse", "--show-toplevel")
    except subprocess.CalledProcessError as exc:
        # Git gives the same discovery error for an ordinary directory and some
        # damaged repositories. Only the former is positively non-Git.
        if not exc.stderr.startswith("fatal: not a git repository"):
            raise
        if os.environ.get("GIT_DIR"):
            raise
        for parent in (path, *path.parents):
            try:
                (parent / ".git").lstat()
            except FileNotFoundError:
                continue
            raise exc
        return None
    root = Path(out)
    if not out or not root.is_absolute() or not root.is_dir():
        raise CheckpointError("git rev-parse returned an invalid repository root")
    return root


def _has_no_commits(repo: Path) -> bool:
    """Whether HEAD names a branch without commits in a repository without refs."""
    try:
        return bool(_git(repo, "symbolic-ref", "-q", "HEAD")) and not _git(
            repo, "for-each-ref", "--count=1"
        )
    except subprocess.CalledProcessError:
        return False


def _count_worktrees(repo: Path) -> int:
    out = _git(repo, "worktree", "list", "--porcelain")
    count = sum(1 for line in out.splitlines() if line.startswith("worktree "))
    if count == 0:
        raise CheckpointError("git worktree list returned no worktrees")
    return count


def _count_submodules(repo: Path) -> int:
    out = _git(repo, "submodule", "status")
    if not out:
        return 0
    return sum(1 for line in out.splitlines() if line.strip())


def _porcelain_counts(repo: Path) -> tuple[int, int]:
    # Submodules: classify() already counts them, so git need not look inside.
    out = _git(repo, "status", "--porcelain", "--ignore-submodules=dirty")
    if not out:
        return (0, 0)
    dirty = 0
    untracked = 0
    for line in out.splitlines():
        if not line:
            continue
        code = line[:2]
        if code == "??":
            untracked += 1
        else:
            dirty += 1
    return (dirty, untracked)


def classify(path: str | Path) -> BackendDecision:
    """Classify a workspace path into a checkpoint backend kind.

    Pure inspection: never mutates the workspace. Always returns a populated
    :class:`BackendDecision` so callers can render a clear explanation rather
    than guessing.
    """
    workspace = Path(path).expanduser().resolve()

    try:
        return _classify(workspace)
    except (OSError, subprocess.SubprocessError, UnicodeError, CheckpointError) as exc:
        if isinstance(exc, subprocess.CalledProcessError):
            detail = f"{' '.join(exc.cmd)}: {exc.stderr.strip() or str(exc)}"
        else:
            detail = str(exc)
        return BackendDecision(
            kind="inspection_failed",
            workspace=workspace,
            repo_root=None,
            head_sha=None,
            dirty_tracked=0,
            untracked=0,
            worktree_count=0,
            submodule_count=0,
            reason=(
                f"git inspection failed: {detail}. "
                "Check Git availability and repository metadata before retrying."
            ),
        )


def _classify(workspace: Path) -> BackendDecision:
    repo = _find_repo_root(workspace)
    if repo is None:
        return BackendDecision(
            kind="non_git",
            workspace=workspace,
            repo_root=None,
            head_sha=None,
            dirty_tracked=0,
            untracked=0,
            worktree_count=0,
            submodule_count=0,
            reason="not inside a git repository",
        )

    try:
        head = _git(repo, "rev-parse", "--verify", "HEAD^{commit}")
    except subprocess.CalledProcessError:
        if not _has_no_commits(repo):
            raise
        return BackendDecision(
            kind="no_commits",
            workspace=workspace,
            repo_root=repo,
            head_sha=None,
            dirty_tracked=0,
            untracked=0,
            worktree_count=0,
            submodule_count=0,
            reason="the repository has no commits yet; make a first commit",
        )
    if not re.fullmatch(r"[0-9a-f]{40}|[0-9a-f]{64}", head):
        raise CheckpointError("git rev-parse returned a missing or malformed HEAD")
    dirty_tracked, untracked = _porcelain_counts(repo)
    worktrees = _count_worktrees(repo)
    submodules = _count_submodules(repo)

    if worktrees > 1 or submodules > 0:
        bits = []
        if worktrees > 1:
            bits.append(f"{worktrees} worktrees")
        if submodules > 0:
            bits.append(f"{submodules} submodules")
        return BackendDecision(
            kind="multi_root",
            workspace=workspace,
            repo_root=repo,
            head_sha=head,
            dirty_tracked=dirty_tracked,
            untracked=untracked,
            worktree_count=worktrees,
            submodule_count=submodules,
            reason="multi-root layout: " + ", ".join(bits),
        )

    if dirty_tracked > 0 or untracked > 0:
        return BackendDecision(
            kind="dirty_git",
            workspace=workspace,
            repo_root=repo,
            head_sha=head,
            dirty_tracked=dirty_tracked,
            untracked=untracked,
            worktree_count=worktrees,
            submodule_count=submodules,
            reason=(
                f"dirty repository: {dirty_tracked} tracked changes, "
                f"{untracked} untracked"
            ),
        )

    return BackendDecision(
        kind="clean_git",
        workspace=workspace,
        repo_root=repo,
        head_sha=head,
        dirty_tracked=0,
        untracked=0,
        worktree_count=worktrees,
        submodule_count=submodules,
        reason="clean single-root git repository",
    )


def repo_fingerprint(repo_root: str | Path) -> str:
    """Stable, compact fingerprint for an absolute repo path.

    Uses the realpath bytes so symlink chains map to the same checkpoint
    file. If the repo is later moved, the fingerprint changes — that is
    deliberate; checkpoints are recovery artifacts, not durable history.
    """
    real = os.path.realpath(str(repo_root))
    return hashlib.sha256(real.encode("utf-8")).hexdigest()[:16]


def get_ledger_path(repo_root: str | Path) -> Path:
    """Return the JSONL ledger path for a repo, under XDG state dir."""
    fp = repo_fingerprint(repo_root)
    return get_state_dir() / CHECKPOINTS_SUBDIR / f"{fp}.jsonl"


def _last_line(path: Path) -> str | None:
    if not path.exists():
        return None
    with open(path, "rb") as f:
        f.seek(0, 2)
        size = f.tell()
        if size == 0:
            return None
        chunk_size = min(size, 4096)
        f.seek(max(0, size - chunk_size))
        tail = f.read().decode("utf-8", errors="replace")
        lines = tail.strip().splitlines()
        return lines[-1] if lines else None


def create_checkpoint(
    workspace: str | Path,
    *,
    session_id: str | None = None,
    include_dirty: bool = False,
) -> tuple[CheckpointRecord | None, str | None]:
    """Create a checkpoint and append it to the XDG ledger.

    Returns a 2-tuple ``(record, existing_sha)``:

    - ``(CheckpointRecord, None)`` — new checkpoint written to the ledger.
    - ``(None, sha)`` — already at the same HEAD; ``sha`` is the HEAD for display.

    Raises:
        CheckpointError: workspace kind is not checkpointable
        OSError: ledger write failed
    """
    decision = classify(workspace)

    if decision.kind == "clean_git":
        pass
    elif decision.kind == "dirty_git" and include_dirty:
        pass
    elif decision.kind == "dirty_git":
        raise CheckpointError(
            f"cannot create checkpoint in {decision.kind} workspace: "
            f"{decision.reason} "
            "(commit your changes first, or pass --include-dirty to record the "
            "last commit without them)"
        )
    else:
        raise CheckpointError(
            f"cannot create checkpoint in {decision.kind} workspace: {decision.reason}"
        )

    if decision.repo_root is None or decision.head_sha is None:
        raise CheckpointError("workspace has no repo root or HEAD")

    record = CheckpointRecord(
        session_id=session_id or uuid.uuid4().hex[:12],
        timestamp=datetime.now(timezone.utc).isoformat(),
        head_sha=decision.head_sha,
        workspace=str(decision.workspace.resolve()),
    )

    ledger_path = get_ledger_path(decision.repo_root)
    ledger_path.parent.mkdir(parents=True, exist_ok=True)

    if ledger_path.exists():
        try:
            last_line = _last_line(ledger_path)
            if last_line:
                last = json.loads(last_line)
                if last.get("head_sha") == record.head_sha:
                    return None, record.head_sha
        except (json.JSONDecodeError, OSError):
            pass

    with open(ledger_path, "a", encoding="utf-8") as f:
        f.write(record.to_json() + "\n")

    return record, None


def uncommitted_note(workspace: str | Path) -> str:
    """Say that a checkpoint leaves out uncommitted changes, or ``""`` if none."""
    return _HEAD_ONLY_NOTE if classify(workspace).kind == "dirty_git" else ""


def list_checkpoints(repo_root: str | Path) -> list[CheckpointRecord]:
    """Read all checkpoint records for a repo. Empty list if no ledger."""
    ledger_path = get_ledger_path(repo_root)
    if not ledger_path.exists():
        return []

    records: list[CheckpointRecord] = []
    with open(ledger_path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                data = json.loads(line)
                records.append(
                    CheckpointRecord(
                        session_id=data["session_id"],
                        timestamp=data["timestamp"],
                        head_sha=data["head_sha"],
                        workspace=data["workspace"],
                    )
                )
            except (json.JSONDecodeError, KeyError, TypeError):
                continue
    return records


_MIN_SHA_PREFIX = 4


def _resolve_checkpoint(repo_root: Path, identifier: str) -> CheckpointRecord:
    """Resolve a 1-based index or SHA prefix to a :class:`CheckpointRecord`."""
    records = list_checkpoints(repo_root)
    if not records:
        raise CheckpointError("no checkpoints found for this repo")

    # Pure ASCII decimal integers are unambiguously 1-based indices (SHA prefixes are hex).
    # isdigit() accepts non-ASCII digits like ² and ३; restrict to [0-9].
    if identifier.isascii() and identifier.isdecimal():
        idx = int(identifier)
        if 1 <= idx <= len(records):
            return records[idx - 1]
        raise CheckpointError(f"checkpoint index {idx} out of range (1-{len(records)})")

    # Every SHA starts with "", so an empty (e.g. unset ``$ID``) or very short
    # prefix would silently select a checkpoint and reset HEAD. Require at
    # least git's minimum abbreviation length for hex prefixes.
    if len(identifier) < _MIN_SHA_PREFIX and all(
        c in "0123456789abcdefABCDEF" for c in identifier
    ):
        raise CheckpointError(
            f"checkpoint SHA prefix {identifier!r} is too short "
            f"(use an index 1-{len(records)} or at least "
            f"{_MIN_SHA_PREFIX} hex characters)"
        )

    matches = [r for r in records if r.head_sha.startswith(identifier)]
    # Returning to a commit and checkpointing again records it twice. Both rows
    # name the same commit, so only different commits are ambiguous.
    if len({r.head_sha for r in matches}) == 1:
        return matches[-1]
    if matches:
        raise CheckpointError(f"ambiguous checkpoint SHA prefix {identifier!r}")

    raise CheckpointError(
        f"checkpoint {identifier!r} not found "
        f"(use an index 1-{len(records)} or SHA prefix)"
    )


def restore_checkpoint(
    workspace: str | Path,
    identifier: str,
    *,
    include_dirty: bool = False,
) -> str:
    """Restore working tree to a checkpointed HEAD via ``git reset --hard``.

    Refuses ``dirty_git`` without ``include_dirty``; refuses ``non_git`` and
    ``multi_root`` unconditionally. Returns a human-readable confirmation.

    Raises:
        CheckpointError: workspace not safe, checkpoint not found, or git failed
    """
    decision = classify(workspace)

    if decision.kind == "clean_git":
        pass
    elif decision.kind == "dirty_git" and include_dirty:
        pass
    elif decision.kind == "dirty_git":
        message = (
            "workspace has uncommitted changes — it is not safe to restore "
            "a checkpoint without --include-dirty. Commit or stash your "
            "changes first, or pass --include-dirty to discard them."
        )
        untracked = _untracked_names(decision.repo_root) if decision.repo_root else None
        if untracked is None:
            message += (
                "\nThat also deletes any untracked files; they could not be listed."
            )
        # A name that ends in "/" is a repository of its own, which is kept.
        elif doomed := [name for name in untracked if not name.endswith("/")]:
            message += f"\nThat also deletes untracked files: {name_list(doomed)}"
        if decision.repo_root and _ignore_rules_differ(decision.repo_root, identifier):
            message += (
                "\nThe checkpoint has other .gitignore rules, so files that are "
                "ignored now can be deleted too."
            )
        raise CheckpointError(message)
    else:
        raise CheckpointError(
            f"cannot restore checkpoint in {decision.kind} workspace: {decision.reason}"
        )

    if decision.repo_root is None:
        raise CheckpointError("workspace has no repo root")

    record = _resolve_checkpoint(decision.repo_root, identifier)
    current_sha = decision.head_sha or "?"

    if record.head_sha == current_sha and decision.kind == "clean_git":
        return f"Already at checkpoint {record.head_sha[:12]} — nothing to restore."

    if not include_dirty:
        try:
            overwritten = _overwritten_names(decision.repo_root, record.head_sha)
        except (subprocess.SubprocessError, UnicodeError, OSError) as exc:
            raise CheckpointError(
                f"cannot tell which files a restore would overwrite: {exc}"
            ) from exc
        if overwritten:
            raise CheckpointError(
                "the checkpoint has older versions of files that git ignores now, "
                f"and would overwrite them: {name_list(overwritten)}\n"
                "Move them away first, or pass --include-dirty to discard them."
            )

    result = subprocess.run(
        [GIT_CMD, "reset", "--hard", record.head_sha],
        check=False,
        cwd=decision.repo_root,
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        raise CheckpointError(
            f"git reset --hard failed: {result.stderr.strip() or 'unknown error'}"
        )

    deleted_note = ""
    if include_dirty:
        # git reset --hard does not remove untracked files; clean them up so the
        # workspace is truly restored to the checkpointed state.
        # List them only now: the checkpoint may have other ignore rules than the
        # commit we came from, and git clean follows the checkpoint's.
        untracked = _untracked_names(decision.repo_root)
        clean = subprocess.run(
            [GIT_CMD, "clean", "-fd"],
            check=False,
            cwd=decision.repo_root,
            capture_output=True,
            text=True,
        )
        if untracked is None:
            deleted_note = "\n  Deleted any untracked files; they could not be listed"
        elif deleted := [
            name for name in untracked if not os.path.lexists(decision.repo_root / name)
        ]:
            deleted_note = f"\n  Deleted untracked files: {name_list(deleted)}"
        if clean.returncode != 0:
            # It can have deleted some files before it failed.
            raise CheckpointError(
                f"git clean -fd failed: {clean.stderr.strip() or 'unknown error'}"
                f"{deleted_note}"
            )

    return (
        f"Restored to checkpoint {record.head_sha[:12]} "
        f"(session={record.session_id})\n"
        f"  Reset HEAD from {current_sha[:12]} -> {record.head_sha[:12]}"
        f"{deleted_note}"
    )


def _ignore_rules_differ(repo: Path, identifier: str) -> bool:
    """Whether restoring the checkpoint changes a ``.gitignore``."""
    try:
        sha = _resolve_checkpoint(repo, identifier).head_sha
        return bool(
            _git(repo, "diff", "--name-only", sha, "--", ":(glob)**/.gitignore")
        )
    except CheckpointError:
        return False  # no such checkpoint, so nothing would be restored
    except (subprocess.SubprocessError, UnicodeError, OSError):
        return True  # can't tell, so warn


def in_the_way(workspace: Path, name: str) -> str | None:
    """What exists where ``name`` goes: itself, or a file named like a folder of it."""
    path = workspace
    for part in name.split("/"):
        path = path / part
        if not os.path.lexists(path):
            return None
        if path.is_symlink() or not path.is_dir():
            break
    return path.relative_to(workspace).as_posix()


def _overwritten_names(repo: Path, sha: str) -> list[str]:
    """Ignored or untracked files that a reset to ``sha`` overwrites.

    ``sha`` can have such a file from before it was ignored. Git calls the
    working tree clean then, and ``git reset --hard`` replaces it all the same.
    """
    gone = _git(
        *(repo, "diff", "--cached", "--no-renames", "--name-only", "-z"),
        *("--diff-filter=D", sha),
        errors="surrogateescape",
    ).split("\0")
    found = sorted({path for name in gone if name and (path := in_the_way(repo, name))})
    names: list[str] = []
    for start in range(0, len(found), 200):  # a command line has a limit
        part = found[start : start + 200]
        listing = _git(
            *(repo, "--literal-pathspecs", "ls-files", "-z", "--others", "--"),
            *part,
            errors="surrogateescape",
        )
        names += [name for name in listing.split("\0") if name]
    return names


def _untracked_names(repo: Path) -> list[str] | None:
    """Files that are neither tracked nor ignored, or ``None`` if git can't say."""
    try:
        # -z: without it git quotes names such as "café.py"
        listing = _git(repo, "ls-files", "-z", "--others", "--exclude-standard")
    except (subprocess.SubprocessError, UnicodeError, OSError):
        return None
    return [name for name in listing.split("\0") if name]


def name_list(names: list[str], limit: int = 10) -> str:
    """Join file names for a message, without control characters."""
    shown = [
        "".join(char if char.isprintable() else "?" for char in name)
        for name in names[:limit]
    ]
    more = f" and {len(names) - limit} more" if len(names) > limit else ""
    return ", ".join(shown) + more


def untracked_note(workspace: str | Path) -> str:
    """Name the files :func:`diff_checkpoint` leaves out, or return ``""``.

    ``git diff`` does not show untracked files. A checkpoint doesn't record which
    ones existed, so this can't say whether they are new since then.
    """
    try:
        repo = _find_repo_root(Path(workspace).expanduser().resolve())
    except (subprocess.SubprocessError, UnicodeError, OSError):
        names = None
    else:
        if repo is None:
            return ""
        names = _untracked_names(repo)
    if names is None:
        # The diff itself is fine, so don't fail over a note about it
        return "Untracked files are not in the diff and could not be listed."
    return f"Untracked files, not in the diff: {name_list(names)}" if names else ""


def diff_checkpoint(workspace: str | Path, identifier: str) -> str:
    """Return ``git diff`` output between current HEAD and a checkpoint HEAD."""
    decision = classify(workspace)
    if decision.repo_root is None:
        raise CheckpointError(
            f"cannot diff checkpoint in {decision.kind} workspace: {decision.reason}"
        )
    record = _resolve_checkpoint(decision.repo_root, identifier)

    result = subprocess.run(
        [
            *git_inspect_cmd(decision.repo_root),
            "diff",
            "--no-ext-diff",
            "--no-textconv",
            "--ignore-submodules=dirty",
            record.head_sha,
        ],
        check=False,
        cwd=decision.repo_root,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        env=git_inspect_env(),
    )
    if result.returncode != 0:
        raise CheckpointError(
            f"git diff failed: {result.stderr.strip() or 'unknown error'}"
        )
    return result.stdout
