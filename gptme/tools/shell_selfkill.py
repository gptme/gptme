"""Refuse a Bash ``kill`` aimed at gptme itself.

In a PID namespace gptme can be PID 2 (or any small number), so a model that
means "stop job 2" and types ``kill 2`` signals its own harness. Naming the job
controls differently does not prevent that whole class, so the shell tool
refuses a ``kill`` that statically targets gptme, one of its ancestors, or PID 1.

Only literal PIDs are checked: ``kill $PID``, ``xargs kill`` and indirect forms
are not resolved. ``pkill`` and ``killall`` are already denylisted by
``shell_validation``.
"""

from __future__ import annotations

import os
import re
import subprocess
import sys
from pathlib import Path

# kill options that take a value, so the value is not mistaken for a target.
_KILL_VALUE_OPTS = frozenset({"-s", "-n", "--signal"})
# Listing modes: their arguments are signal numbers or names, never targets.
_KILL_LIST_OPTS = frozenset({"-l", "-L", "--list", "--table"})


def _proc_ppid(pid: int) -> int | None:
    try:
        stat = Path(f"/proc/{pid}/stat").read_text()
    except OSError:
        return None
    # comm may contain spaces/parens; the ppid is the 2nd field after the last ')'.
    try:
        return int(stat.rsplit(")", 1)[1].split()[1])
    except (IndexError, ValueError):
        return None


def _ps_ppid(pid: int) -> int | None:
    """Parent PID via ``ps``, for platforms without ``/proc`` (macOS, BSD)."""
    try:
        out = subprocess.run(
            ["ps", "-o", "ppid=", "-p", str(pid)],
            capture_output=True,
            text=True,
            timeout=2,
            check=False,
        ).stdout
        return int(out.strip())
    except (OSError, subprocess.SubprocessError, ValueError):
        return None


def protected_pids() -> set[int]:
    """gptme's own PID, its ancestors, and PID 1."""
    pids = {1, os.getpid()}
    pid = os.getppid()
    on_linux = sys.platform.startswith("linux")
    while pid > 1 and pid not in pids:
        pids.add(pid)
        parent = _proc_ppid(pid) if on_linux else _ps_ppid(pid)
        if parent is None:
            break
        pid = parent
    return pids


def _kill_targets(args: list[str]) -> list[str]:
    targets: list[str] = []
    skip = False
    in_targets = False
    have_signal = False
    for arg in args:
        if in_targets:
            targets.append(arg)
        elif skip:
            skip = False
        elif arg == "--":
            in_targets = True
        elif arg in _KILL_LIST_OPTS:
            # `kill -l 9 2` prints signal names for every number: no signal is sent.
            return []
        elif arg.startswith("-") and len(arg) > 1:
            if have_signal and re.fullmatch(r"-\d+", arg):
                # `kill -9 -1`: the signal is already given, so this is a group.
                in_targets = True
                targets.append(arg)
                continue
            have_signal = True
            skip = arg in _KILL_VALUE_OPTS
        else:
            in_targets = True
            targets.append(arg)
    return targets


# Words that run the next word as a command without changing which program it is,
# mapped to the options that take a separate value (`sudo -u root kill 2`).
_WRAPPERS: dict[str, frozenset[str]] = {
    "command": frozenset(),
    "builtin": frozenset(),
    "exec": frozenset({"-a"}),
    "sudo": frozenset(
        {"-u", "-g", "-h", "-p", "-C", "-D", "-R", "-T", "-U", "-a", "-c", "-r", "-t"}
        | {"--user", "--group", "--host", "--prompt", "--close-from", "--chdir"}
        | {"--chroot", "--role", "--type", "--command-timeout", "--other-user"}
        | {"--auth-type", "--login-class"}
    ),
    "nohup": frozenset(),
    "env": frozenset({"-u", "-C", "-S", "--unset", "--chdir", "--split-string"}),
    "time": frozenset({"-f", "-o", "--format", "--output"}),
    "nice": frozenset({"-n", "--adjustment"}),
    "timeout": frozenset({"-s", "-k", "--signal", "--kill-after"}),
}
# Wrappers whose first non-option word is a value (`timeout 5 kill 2`).
_WRAPPER_POSITIONAL = frozenset({"timeout"})


# Argument node types. Expansions are kept (as their unresolved source text) so
# they still occupy an argument position: dropping `$(printf TERM)` from
# `kill -s $(printf TERM) 2` would make `2` look like the signal.
_WORD_NODE_TYPES = frozenset(
    {
        "command_name",
        "word",
        "string",
        "raw_string",
        "ansi_c_string",
        "number",
        "concatenation",
        "simple_expansion",
        "expansion",
        "command_substitution",
        "arithmetic_expansion",
        "process_substitution",
    }
)


def _is_kill_word(word: str) -> bool:
    """``kill``, ``/bin/kill`` and ``/usr/bin/kill`` all run kill."""
    return word == "kill" or word.endswith("/kill")


def _takes_next_word(option: str, valued: frozenset[str]) -> bool:
    """Whether ``option`` consumes the following word as its value.

    A grouped short option keeps its value letter last (``sudo -Ec staff``,
    ``env -iu FOO``), so the next word is the value. If any text follows the
    first value-taking letter the value is attached (``-uroot``, ``-cstaff``)
    and the next word is the command, not a value.
    """
    if option in valued:
        return True
    if not option.startswith("-") or option.startswith("--"):
        return False
    for pos, letter in enumerate(option[1:], start=1):
        if f"-{letter}" in valued:
            return pos == len(option) - 1
    return False


def _strip_wrappers(words: list[str]) -> list[str]:
    """Drop leading ``command``/``sudo``/``timeout``... with their options and values."""
    while words and os.path.basename(words[0]) in _WRAPPERS:
        wrapper = os.path.basename(words[0])
        valued = _WRAPPERS[wrapper]
        words = words[1:]
        while words and (words[0].startswith("-") or "=" in words[0]):
            takes_value = _takes_next_word(words[0], valued)
            words = words[1:]
            if takes_value and words:
                words = words[1:]
        if wrapper in _WRAPPER_POSITIONAL and words:
            words = words[1:]
    return words


def _signal_zero(args: list[str]) -> bool:
    """``kill -0`` and ``kill -s 0`` only test whether a process exists.

    The signal can only sit in the first slot: in ``kill -9 -0 2`` the signal is
    already ``-9``, so ``-0`` is a process group target, and ``kill -- -0 2``
    starts with ``--``. Anything later is a target, never a signal.
    """
    if not args:
        return False
    if args[0] == "-0":
        return True
    return args[0] in ("-s", "-n", "--signal") and args[1:2] == ["0"]


def _unquote(text: str) -> str:
    if text.startswith(("$'", '$"')):
        text = text[1:]  # `$'2'` and `$"2"` expand to the plain text `2`
    if len(text) >= 2 and text[0] == text[-1] and text[0] in "'\"":
        return text[1:-1]
    return text


def _job_stop_hint() -> str:
    from .shell_background import jobs_controls_reachable

    if jobs_controls_reachable():
        return (
            "To stop a managed background job use `job_stop(N)` from the jobs "
            "tool: job IDs are not PIDs."
        )
    return (
        "Managed background job IDs are not PIDs, and no job controls are "
        "reachable in this session, so a managed job cannot be stopped from here."
    )


def find_self_kill(cmd: str) -> str | None:
    """Return a refusal message if ``cmd`` runs a ``kill`` that hits gptme."""
    if "kill" not in cmd:
        return None
    from .shell import _parse_bash

    protected = protected_pids()
    stack = [_parse_bash(cmd.encode())]
    while stack:
        node = stack.pop()
        if node.type == "command":
            words = [
                _unquote(c.text.decode())
                for c in node.named_children
                if c.text is not None and c.type in _WORD_NODE_TYPES
            ]
            words = _strip_wrappers(words)
            if words and _is_kill_word(words[0]):
                args = words[1:]
                for target in [] if _signal_zero(args) else _kill_targets(args):
                    if re.fullmatch(r"-?\d+", target) and abs(int(target)) in protected:
                        pid = abs(int(target))
                        what = (
                            "PID 1"
                            if pid == 1
                            else f"PID {pid} (gptme or an ancestor of it)"
                        )
                        return (
                            f"Not run: `kill {' '.join(args)}` would signal {what}, "
                            "which would kill gptme itself. No part of this script was "
                            f"run.\n\n{_job_stop_hint()}"
                        )
        stack.extend(reversed(node.children))
    return None
