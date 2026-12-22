"""Resolved Git executable path for internal subprocess calls.

Using an absolute path prevents CWD-based executable hijacking on native
Windows, where CreateProcess searches the current directory before PATH
when given a bare executable name.
"""

import logging
import os
import shutil
import subprocess
import sys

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
_INSPECT_SAFE_FLAGS: list[str] = [
    "-c",
    "core.fsmonitor=",
    "-c",
    "core.sshCommand=cat",
    "-c",
    "diff.external=",
    "-c",
    "core.hooksPath=/dev/null",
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


def _filter_driver_flags(repo: str | os.PathLike[str] | None) -> list[str] | None:
    """Build ``-c`` overrides that disable every filter driver visible from *repo*.

    Returns ``None`` when the drivers cannot be enumerated or one cannot be
    disabled with ``-c``, so the caller must refuse to run git.

    ``git diff`` and ``git status`` run ``filter.<driver>.clean``/``process`` on
    a modified file whose ``.gitattributes`` entry names that driver.  A session
    that can only write files (``save``/``patch``, no ``shell``) could define a
    driver in ``.git/config`` or ``~/.gitconfig`` and have gptme's own read-only
    git calls run it (gptme#6794).  All scopes are enumerated, including
    ``include.path`` files, because every one of them is writable by such a
    session.
    """
    try:
        result = _run(
            [
                GIT_CMD,
                *_INSPECT_SAFE_FLAGS,
                "config",
                "-z",
                "--name-only",
                "--get-regexp",
                r"^filter\.",
            ],
            cwd=repo,
            capture_output=True,
            timeout=5,
            check=False,
        )
    except (FileNotFoundError, NotADirectoryError):
        # git or the directory is missing: the inspection call itself cannot
        # run either, and raises the same error the caller already handles.
        return []
    except (OSError, subprocess.TimeoutExpired) as e:
        logger.debug("git config filter enumeration failed in %s: %s", repo, e)
        return None
    if result.returncode == 1:  # no filter.* keys configured
        return []
    if result.returncode != 0:
        logger.debug(
            "git config filter enumeration exited %d in %s", result.returncode, repo
        )
        return None

    drivers: list[str] = []
    for raw in result.stdout.split(b"\0"):
        # git prints the section and key lowercased; the driver keeps its case.
        # os.fsdecode round-trips non-UTF-8 names back to the same argv bytes.
        name = os.fsdecode(raw)
        if not name.lower().startswith("filter.") or name.count(".") < 2:
            continue
        driver = name[len("filter.") :].rsplit(".", 1)[0]
        if driver not in drivers:
            drivers.append(driver)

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
    drivers are read from there.  A driver configured after this call returns
    is not covered, so build the prefix immediately before running git.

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
