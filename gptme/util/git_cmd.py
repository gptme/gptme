"""Resolved Git executable path for internal subprocess calls.

Using an absolute path prevents CWD-based executable hijacking on native
Windows, where CreateProcess searches the current directory before PATH
when given a bare executable name.
"""

import logging
import os
import re
import shutil
import subprocess
import sys
import time

logger = logging.getLogger(__name__)

# Bound once so callers' tests that patch ``subprocess.run`` to script their
# own git calls do not also intercept the filter-driver enumeration below.
_run = subprocess.run


def _resolve_git_cmd() -> str:
    """Resolve git to a safe absolute path.

    On Windows, PATH entries of '' or '.' both map to the process CWD; if such
    an entry appears before a real git installation shutil.which() would return
    an absolute path that still points into the current directory.  The bare
    'git' fallback re-introduces CreateProcess CWD lookup.  Both are mitigated
    here by stripping CWD from the candidate directories before searching.
    """
    if sys.platform == "win32":
        cwd = os.path.normcase(os.path.abspath(os.getcwd()))
        safe_dirs = [
            d
            for d in os.get_exec_path()
            if os.path.normcase(os.path.abspath(d or ".")) != cwd
        ]
        resolved = shutil.which("git", path=os.pathsep.join(safe_dirs))
        if resolved is not None:
            return resolved
        # git not found in any safe PATH directory — callers that run on
        # Windows without a standard git installation accept the residual risk.
        return "git"
    return shutil.which("git") or "git"


GIT_CMD: str = _resolve_git_cmd()

# Repository-local execution sinks that fire during index refresh:
# core.fsmonitor (FS event hook), core.sshCommand (used by some transports
# during ls-files), diff.external (external diff tool), core.hooksPath
# (pre-commit / post-checkout hooks).  Setting them to empty / /dev/null
# suppresses execution without affecting the output of read-only commands.
# diff.submodule=diff makes git run a nested ``git diff`` in each submodule
# without passing on --no-ext-diff, so a diff.<driver>.command from the
# submodule's config would run; "short" (git's default) starts no nested diff.
_INSPECT_SAFE_FLAGS: list[str] = [
    "-c",
    "core.fsmonitor=",
    "-c",
    "core.sshCommand=cat",
    "-c",
    "diff.external=",
    "-c",
    "core.hooksPath=/dev/null",
    "-c",
    "diff.submodule=short",
]

# Filter driver keys that name a program (clean/smudge/process) or make a
# missing program fatal (required).  Unlike the fixed keys above, a driver's
# config key embeds its user-chosen name (``filter.<driver>.clean``), so the
# overrides are built per call from the drivers that are actually configured.
_FILTER_DRIVER_KEYS: tuple[str, ...] = ("clean", "smudge", "process", "required")

# An option git does not know: git rejects it (exit 129) before reading the
# index, so nothing runs.  Used when the filter drivers cannot be enumerated or
# cannot be overridden with ``-c``; callers already treat a failed git call as
# "no information".
_REFUSE_FLAG = "--gptme-refused-unsuppressible-filter-driver"


# Total time allowed for finding the filter drivers of a repository and all its
# submodules, in seconds.
_ENUMERATION_TIMEOUT = 5

# Repository-specific variables git clears before running a command in a
# submodule: ``git rev-parse --local-env-vars`` without GIT_CONFIG_PARAMETERS and
# GIT_CONFIG_COUNT, which it passes on (they carry the ``-c`` overrides).
_LOCAL_REPO_ENV: tuple[str, ...] = (
    "GIT_ALTERNATE_OBJECT_DIRECTORIES",
    "GIT_COMMON_DIR",
    "GIT_CONFIG",
    "GIT_DIR",
    "GIT_GRAFT_FILE",
    "GIT_IMPLICIT_WORK_TREE",
    "GIT_INDEX_FILE",
    "GIT_INTERNAL_SUPER_PREFIX",
    "GIT_NO_REPLACE_OBJECTS",
    "GIT_OBJECT_DIRECTORY",
    "GIT_PREFIX",
    "GIT_REPLACE_REF_BASE",
    "GIT_SHALLOW_FILE",
    "GIT_WORK_TREE",
)

# A submodule entry in ``git ls-files --stage -z`` output (mode 160000).
_GITLINK_RE = re.compile(rb"(?:\A|\0)160000 [0-9a-f]+ [0-3]\t([^\0]+)")


class _EnumerationError(Exception):
    """The filter drivers of a repository could not be listed."""


def _query(
    args: list[str],
    cwd: str | os.PathLike[str] | None,
    env: dict[str, str] | None,
    deadline: float,
    ok: tuple[int, ...] = (0,),
) -> bytes:
    """Run a git command that never executes a filter and return its stdout."""
    result = _run(
        [GIT_CMD, *_INSPECT_SAFE_FLAGS, *args],
        cwd=cwd,
        env=env,
        capture_output=True,
        timeout=max(deadline - time.monotonic(), 0.001),
        check=False,
    )
    if result.returncode not in ok:
        raise _EnumerationError(f"git {args[0]} exited {result.returncode} in {cwd}")
    return result.stdout


def _configured_drivers(
    cwd: str | os.PathLike[str] | None, env: dict[str, str] | None, deadline: float
) -> list[str]:
    """List the filter drivers that git's config defines when run in *cwd*."""
    # Exit code 1 means that no key matched.
    out = _query(
        ["config", "-z", "--name-only", "--get-regexp", r"^filter\."],
        cwd,
        env,
        deadline,
        ok=(0, 1),
    )
    drivers: list[str] = []
    for raw in out.split(b"\0"):
        # git prints the section and key lowercased; the driver keeps its case.
        # os.fsdecode round-trips non-UTF-8 names back to the same argv bytes.
        name = os.fsdecode(raw)
        if not name.lower().startswith("filter.") or name.count(".") < 2:
            continue
        drivers.append(name[len("filter.") :].rsplit(".", 1)[0])
    return drivers


def _checked_out_submodules(
    cwd: str | os.PathLike[str] | None, env: dict[str, str] | None, deadline: float
) -> list[str]:
    """List the submodule directories that git enters when run in *cwd*.

    Read from the index, as git does: ``.gitmodules`` may omit a submodule that
    git still enters.  One without a ``.git`` is not checked out and is skipped.
    """
    index = _query(
        ["ls-files", "--stage", "-z", "--full-name", "--", ":/"], cwd, env, deadline
    )
    paths = [os.fsdecode(path) for path in _GITLINK_RE.findall(index)]
    if not paths:
        return []
    # Not *cwd*: it may be a subdirectory, and core.worktree can point elsewhere.
    top = os.fsdecode(_query(["rev-parse", "--show-toplevel"], cwd, env, deadline))
    top = top.removesuffix("\n")
    submodules = (os.path.join(top, path) for path in dict.fromkeys(paths))
    return [sub for sub in submodules if os.path.lexists(os.path.join(sub, ".git"))]


def _all_filter_drivers(repo: str | os.PathLike[str] | None) -> list[str]:
    """List the filter drivers of *repo* and, recursively, of its submodules.

    ``git status`` and ``git diff`` run ``git status`` inside every checked-out
    submodule.  That child obeys the submodule's own config, which can define
    drivers the superproject does not have.
    """
    deadline = time.monotonic() + _ENUMERATION_TIMEOUT
    drivers = _configured_drivers(repo, None, deadline)
    # Git runs the child in the submodule with exactly this environment, which
    # also stops discovery from falling back to the superproject.
    env = {k: v for k, v in os.environ.items() if k not in _LOCAL_REPO_ENV}
    env["GIT_DIR"] = ".git"
    pending = _checked_out_submodules(repo, None, deadline)
    seen: set[str] = set()
    while pending:
        submodule = os.path.realpath(pending.pop())
        if submodule in seen:
            continue
        seen.add(submodule)
        drivers += _configured_drivers(submodule, env, deadline)
        pending += _checked_out_submodules(submodule, env, deadline)
    return list(dict.fromkeys(drivers))


def _filter_driver_flags(repo: str | os.PathLike[str] | None) -> list[str] | None:
    """Build ``-c`` overrides that disable every filter driver visible from *repo*.

    Returns ``None`` when the drivers cannot be enumerated or one cannot be
    disabled with ``-c``, so the caller must refuse to run git.

    ``git diff`` and ``git status`` run ``filter.<driver>.clean``/``process`` on
    a modified file whose ``.gitattributes`` entry names that driver.  A session
    that can only write files (``save``/``patch``, no ``shell``) could define a
    driver in ``.git/config``, ``~/.gitconfig`` or a submodule's config and have
    gptme's own read-only git calls run it (gptme#6794).  All scopes are
    enumerated, including ``include.path`` files, because every one of them is
    writable by such a session.  The ``-c`` overrides also reach the git
    processes that git starts inside submodules.
    """
    if repo is not None and not os.path.isdir(repo):
        # The inspection call itself cannot run either, and raises the error
        # the caller already handles.
        return []
    try:
        drivers = _all_filter_drivers(repo)
    except FileNotFoundError:
        if shutil.which(GIT_CMD) is None:
            return []  # git is missing: as above, nothing can run
        return None  # a submodule disappeared while it was being read
    except (OSError, subprocess.TimeoutExpired, _EnumerationError) as e:
        logger.debug("listing git filter drivers failed in %s: %s", repo, e)
        return None

    flags: list[str] = []
    for driver in drivers:
        if "=" in driver:
            # -c splits at the first "=", so it would set a different key and
            # leave this driver active.  No legitimate driver needs "=".
            logger.warning(
                "refusing git inspection: filter driver %r cannot be disabled",
                driver,
            )
            return None
        for key in _FILTER_DRIVER_KEYS:
            flags += ["-c", f"filter.{driver}.{key}="]
    return flags


def git_inspect_cmd(repo: str | os.PathLike[str] | None = None) -> list[str]:
    """Return a git invocation prefix that strips repo-local execution sinks.

    Use this instead of ``[GIT_CMD]`` for read-only context-gathering calls
    (``git status``, ``git diff --name-only``, ``git ls-files``).  Write paths
    and trusted-workspace hooks (commit, push) should keep using ``GIT_CMD``
    directly so legitimate user hooks are not suppressed.

    *repo* must be the directory the git command will run in (its ``cwd`` or
    ``-C`` argument; ``None`` for the process cwd): the configured filter
    drivers are read from there and from every checked-out submodule.  A driver
    configured after this call returns is not covered, so build the prefix
    immediately before running git.

    Every filter driver is disabled, including trusted ones such as git-lfs, so
    a modified file under such a driver may show as a content change.

    Defends against the GitSpawn class of attack (Manifold Security, 2026-09-01):
    a repository delivered as a directory (zip, USB, shared folder) may carry a
    ``.git/config`` that sets ``core.fsmonitor`` or similar to an attacker
    payload; index-refresh triggered by ``git status`` executes that payload
    before any approval prompt.
    """
    driver_flags = _filter_driver_flags(repo)
    if driver_flags is None:
        return [GIT_CMD, *_INSPECT_SAFE_FLAGS, _REFUSE_FLAG]
    return [GIT_CMD, *_INSPECT_SAFE_FLAGS, *driver_flags]
