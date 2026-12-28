"""Resolved Git executable path for internal subprocess calls.

Using an absolute path prevents CWD-based executable hijacking on native
Windows, where CreateProcess searches the current directory before PATH
when given a bare executable name.
"""

import functools
import logging
import os
import secrets
import shutil
import subprocess
import sys

logger = logging.getLogger(__name__)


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


# Matches no transport a config could name. A fixed value would not do: git runs
# a transport it doesn't know as `git remote-<name>`, which an alias can define.
_NO_PROTOCOL = f"none-{secrets.token_hex(16)}"


def git_inspect_env() -> dict[str, str]:
    """Return the environment for a call that starts with :func:`git_inspect_cmd`.

    In a partial clone git fetches a missing object as soon as it needs it, also
    during ``git diff`` or ``git log``, and the repository's config chooses the
    program for that (``remote.<name>.uploadpack``, ``remote.<name>.vcs``).
    ``-c`` flags can't prevent it: ``protocol.<name>.allow`` in the repository
    wins over ``protocol.allow``, for any name. With the fetch off, git fails on
    the missing object, which callers already treat as "no information".
    """
    return {
        **os.environ,
        "GIT_NO_LAZY_FETCH": "1",
        # For git versions that don't know GIT_NO_LAZY_FETCH.
        "GIT_ALLOW_PROTOCOL": _NO_PROTOCOL,
    }


GIT_CMD: str = _resolve_git_cmd()

# Repository-local execution sinks that fire during index refresh:
# core.fsmonitor (FS event hook), core.sshCommand (used by some transports
# during ls-files), diff.external (external diff tool), core.hooksPath
# (pre-commit / post-checkout hooks), log.showSignature (gpg.program, for every
# signed commit that log or reflog prints).  Setting them to empty / /dev/null
# suppresses execution without affecting the output of read-only commands.
# diff.submodule=diff and status.submoduleSummary make git run commands inside
# submodules, under each submodule's own config.  Both are off by default.
_INSPECT_SAFE_FLAGS: list[str] = [
    "-c",
    "log.showSignature=false",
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
    "-c",
    "status.submoduleSummary=false",
]

# An option git does not know: git exits with an error before it opens the
# repository, which callers already treat as "no information".
_REFUSE_FLAG = "--gptme-refused-filter-driver"

_LOOKUP_TIMEOUT = 2  # seconds


@functools.cache  # the same calls are made on every turn
def _warn_refused(repo: str, reason: str) -> None:
    logger.warning("Skipping git status and diff in %s: %s", repo, reason)


def _filter_driver_flags(repo: str | os.PathLike[str]) -> list[str]:
    """Return the flags that switch off every filter driver configured for *repo*.

    ``git status`` and ``git diff`` run ``filter.<driver>.clean`` (or ``process``)
    on a changed file whose attributes name that driver.  A session with ``save``
    but no ``shell`` can write all of that, in any config scope or included file
    (gptme#6794), so every ``filter.*`` setting is blanked.  When that is not
    possible, the returned flag makes git refuse the command.
    """
    # GIT_CONFIG would make `git config`, and no other command, read that file only.
    env = {k: v for k, v in os.environ.items() if k != "GIT_CONFIG"}
    try:
        result = subprocess.run(
            [GIT_CMD, "config", "-z", "--name-only", "--get-regexp", r"^filter\."],
            cwd=repo,
            env=env,
            capture_output=True,
            timeout=_LOOKUP_TIMEOUT,
            check=False,
        )
        settings = os.fsdecode(result.stdout).split("\0")[:-1]
    except FileNotFoundError:
        return [_REFUSE_FLAG]  # no git or no such directory: the call fails anyway
    except (OSError, UnicodeError, subprocess.TimeoutExpired) as e:
        reason = f"cannot list the git filter drivers: {e}"
    else:
        if result.returncode not in (0, 1):  # 1: nothing matched
            error = result.stderr.decode(errors="replace").strip()
            reason = f"cannot list the git filter drivers: {error}"
        elif any("=" in name for name in settings):
            # -c splits at the first "=", so it would leave this driver on.
            reason = "cannot switch off a git filter driver with '=' in its name"
        else:
            return [arg for name in settings for arg in ("-c", f"{name}=")]
    _warn_refused(os.path.abspath(repo), reason)
    return [_REFUSE_FLAG]


def git_inspect_cmd(repo: str | os.PathLike[str] | None = None) -> list[str]:
    """Return a git invocation prefix that strips repo-local execution sinks.

    Use this instead of ``[GIT_CMD]`` for read-only context-gathering calls
    (``git status``, ``git diff --name-only``, ``git ls-files``).  Write paths
    and trusted-workspace hooks (commit, push) should keep using ``GIT_CMD``
    directly so legitimate user hooks are not suppressed.

    ``status`` and ``diff`` compare file contents, so they need two more things:

    - *repo*, the directory git will run in.  The filter drivers configured there
      are looked up now and switched off, trusted ones such as git-lfs included.
    - The option ``--ignore-submodules=dirty``.  Without it git runs ``git status``
      in every checked-out submodule, with the submodule's own filter drivers.
      A config setting is not enough: ``submodule.<name>.ignore`` overrides it.

    Defends against the GitSpawn class of attack (Manifold Security, 2026-09-01):
    a repository delivered as a directory (zip, USB, shared folder) may carry a
    ``.git/config`` that sets ``core.fsmonitor`` or similar to an attacker
    payload; index-refresh triggered by ``git status`` executes that payload
    before any approval prompt.

    Always run it with ``env=git_inspect_env()``: a flag can't stop everything.
    """
    flags = [] if repo is None else _filter_driver_flags(repo)
    return [GIT_CMD, *_INSPECT_SAFE_FLAGS, *flags]
