"""Bounded, private collection of the variables supported by background jobs."""

import os
import re
import shlex
import tempfile
import uuid
from pathlib import Path
from typing import TYPE_CHECKING

from ..util.workspace import get_sandbox_root

if TYPE_CHECKING:
    from .shell import ShellSession

# Bash runtime state and the shell tool's helpers belong to the new process.
# Ordinary scalars and arrays may retain export/integer/case attributes, but not
# readonly or nameref attributes: those can prevent later declarations/cleanup.
_SPECIAL = frozenset(
    b"_ DIRSTACK EPOCHREALTIME EPOCHSECONDS EUID FUNCNAME GROUPS HISTCMD LINENO "
    b"OPTARG OPTIND PIPESTATUS PPID PWD RANDOM SECONDS SHELLOPTS SHLVL SRANDOM UID".split()
)
_DECLARATION = re.compile(rb"declare -([aAxilnrtu-]+) ([a-zA-Z_][a-zA-Z_0-9]*)(?:=|$)")


def collect_variables(shell: "ShellSession", limit: int) -> bytes | None:
    """Collect outside stdout, with file and memory limits in a child shell.

    The private directory is in the system temp folder. A sandboxed shell has a
    /tmp of its own, so there it is under the pinned workspace instead. If that is
    not possible, return None rather than relax the sandbox.
    No command substitution ever buffers the dump in Bash, and Python reads at
    most limit+1 bytes. Collection failure leaves the foreground shell alone.
    """
    marker = uuid.uuid4().hex.encode()
    try:
        with tempfile.TemporaryDirectory(
            prefix=".gptme-shell-state-",
            dir=get_sandbox_root() if shell._shell_wrapped else None,
        ) as directory:
            # Before the dump exists: the temp folder can be in a repository too.
            (Path(directory) / ".gitignore").write_text("*\n", encoding="utf-8")
            path = Path(directory) / "variables"
            # Bash -f uses 1024-byte blocks. Leave room for the completion mark;
            # the Python check enforces the exact byte limit below. -v bounds
            # even a single enormous value while Bash quotes it for declare -p.
            # Limits apply only to the subshell, never the persistent shell.
            shell.run(
                "(builtin set +vx; builtin umask 077; builtin ulimit -c 0 && "
                "builtin ulimit -v 65536 && "
                f"builtin ulimit -f {limit // 1024 + 1} && "
                "{ builtin declare -p && "
                f"builtin printf '%s\\n' {marker.decode()}; "
                f"}} > {shlex.quote(str(path))}) 2>/dev/null; "
                'builtin : "${__gptme_last_arg:-}"',
                output=False,
            )
            with path.open("rb") as stream:
                state = stream.read(limit + 1)
    except OSError:
        return None
    if len(state) > limit or not state.endswith(b"\n" + marker + b"\n"):
        return None
    lines = state[: -len(marker) - 2].split(b"\n")
    supported = []
    for line in lines:
        match = _DECLARATION.match(line)
        if not match:
            return None
        flags, name = match.groups()
        if (
            name in _SPECIAL
            or name.startswith((b"BASH", b"__gptme_"))
            or b"r" in flags
            or b"n" in flags
        ):
            continue
        supported.append(line)
    # PWD is assignable/unsettable, so it is not evidence of the shell's cwd.
    cwd = b"".join(f"\\x{byte:02x}".encode() for byte in os.fsencode(shell.get_cwd()))
    supported.append(b"declare -- PWD=$'" + cwd + b"'")
    result = b"\n".join(supported) + b"\n"
    return result if len(result) <= limit else None


def checked_restore(state: bytes) -> bytes:
    """Check every declaration's exit status, not just the final eval command."""
    failure = (
        b' || { builtin printf "gptme: could not restore the foreground variables, '
        b'so the command did not run\\n" >&2; builtin exit 1; }\n'
    )
    lines = state.split(b"\n")
    if lines and not lines[-1]:
        lines.pop()
    if not lines or any(not _DECLARATION.match(line) for line in lines):
        raise RuntimeError("Invalid foreground variable snapshot")
    reset = (
        b"for __gptme_name in $(builtin compgen -v); do case $__gptme_name in "
        + b"|".join(sorted(_SPECIAL))
        + b'|BASH*) continue;; esac; builtin unset "$__gptme_name"'
        + failure
        + b"done;\n"
    )
    return reset + b"".join(line + failure for line in lines)
