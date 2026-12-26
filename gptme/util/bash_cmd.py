"""Find the bash that the shell tool runs.

On native Windows a bare ``bash`` usually starts ``System32\\bash.exe``, the
WSL launcher: CreateProcess searches System32 before PATH. Without a WSL
distribution that program exits at once, so every shell command failed even
with Git for Windows installed. Git's installer also leaves ``bash.exe`` off
PATH by default, so it is located from ``git.exe`` as well.
"""

import os
import shutil
import sys
from pathlib import Path

from .git_cmd import _resolve_git_cmd
from .win_bash import installed_bash


def _is_wsl_launcher(directory: str) -> bool:  # pragma: no cover - Windows only
    """Whether bash in this PATH directory would be the WSL launcher."""
    path = os.path.normcase(os.path.abspath(directory))
    system_root = os.path.normcase(os.environ.get("SystemRoot", r"C:\Windows"))
    return path.startswith(system_root + os.sep) or path.endswith(
        os.path.normcase(r"\Microsoft\WindowsApps")
    )


def _find_windows_bash() -> str | None:  # pragma: no cover - Windows only
    cwd = os.path.normcase(os.path.abspath(os.getcwd()))
    dirs = [
        d
        for d in os.get_exec_path()
        # As in git_cmd: never pick up a binary from the working directory. A
        # relative entry (``bin``, ``.``) resolves against it, so skip those.
        if d and os.path.isabs(d) and os.path.normcase(os.path.abspath(d)) != cwd
    ]
    # Not shutil.which(): on Windows it searches the cwd first for a bare name,
    # whatever ``path`` it is given.
    for directory in dirs:
        candidate = os.path.join(directory, "bash.exe")
        if not _is_wsl_launcher(directory) and os.path.isfile(candidate):
            return candidate

    # git.exe is in <Git>\cmd, <Git>\bin or <Git>\mingw64\bin.
    roots = [*Path(_resolve_git_cmd()).parents][1:3]
    for variable, subdir in (
        ("ProgramFiles", "Git"),
        ("LOCALAPPDATA", r"Programs\Git"),
    ):
        if base := os.environ.get(variable):
            roots.append(Path(base) / subdir)
    for root in roots:
        # bin\bash.exe also puts Git's Unix tools on PATH; usr\bin does not.
        candidate = str(root / "bin" / "bash.exe")
        if root.is_absolute() and os.path.isfile(candidate):
            return candidate

    if bash := installed_bash():
        return bash

    # Not the WSL launcher, even with a distribution installed: it reports
    # directories as /mnt/c/..., which the shell tool cannot use.
    return None


def find_bash() -> str | None:
    """Return the path of the bash to run, or None when there is none."""
    if sys.platform == "win32":  # pragma: no cover - Windows only
        return _find_windows_bash()
    return shutil.which("bash")


def bash_cmd() -> str:
    """Return the argv[0] that starts bash."""
    if sys.platform != "win32":
        return "bash"
    return _windows_bash_cmd()  # pragma: no cover - Windows only


def _windows_bash_cmd() -> str:  # pragma: no cover - Windows only
    """Return Git Bash's path, or raise when Windows has no bash to run."""
    if bash := _find_windows_bash():
        return bash
    # Never a bare "bash": CreateProcess would search the working directory.
    raise RuntimeError(
        "The shell tool needs bash, and none was found. Install Git for Windows"
        " (https://git-scm.com/download/win), which includes it."
    )
