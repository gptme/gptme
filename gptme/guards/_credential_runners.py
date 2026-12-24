"""Option tables for exec runners the credential-output guard unwraps.

Tracers and privilege setters that run their operand (gptme#5595). Each table
was classified against the real binary (strace 6.8, util-linux 2.39 setpriv)
by whether ``--OPT /bin/true`` consumed the word. An option missing here makes
the wrapper unresolvable, so the guard refuses the command (as for every other
runner); a newer release's option needs adding to the table.
"""

import re
from collections.abc import Callable


def _long_table(flags: str = "", values: str = "") -> tuple[frozenset[str], ...]:
    """(options that never take the next word, options that do)."""
    return (
        frozenset(f"--{name}" for name in f"help version {flags}".split()),
        frozenset(f"--{name}" for name in values.split()),
    )


# Short options that take the next word; every other letter is a flag.
RUNNER_VALUES: dict[str, set[str]] = {
    "strace": {
        *("-a", "-b", "-e", "-E", "-I", "-o", "-O", "-p", "-P", "-s", "-S"),
        *("-u", "-U", "-X"),
    },
    "setpriv": set(),
}
# `setpriv -d` prints its state and runs nothing.
RUNNER_NO_RUN: dict[str, set[str]] = {"setpriv": {"d"}}
# Optional values (`--quiet=all`, `--decode-fds=SET`) attach only: flags here.
RUNNER_LONG = {
    "strace": _long_table(
        "absolute-timestamps daemonize debug decode-fds failed-only follow-forks "
        "instruction-pointer kill-on-exit no-abbrev output-append-mode "
        "output-separately quiet relative-timestamps seccomp-bpf stack-trace "
        "strings-in-hex successful-only summary summary-only summary-wall-clock "
        "syscall-number syscall-times tips",
        "abbrev argv0 attach columns const-print-style decode-pids detach-on env "
        "fault inject interruptible kvm output raw read signal "
        "stack-trace-frame-limit status string-limit summary-columns "
        "summary-sort-by summary-syscall-overhead syscall-limit trace trace-fds "
        "trace-path user verbose write",
    ),
    "setpriv": _long_table(
        "dump nnp no-new-privs clear-groups keep-groups init-groups reset-env",
        "ambient-caps inh-caps bounding-set ruid euid rgid egid reuid regid "
        "groups securebits pdeathsig selinux-label apparmor-profile",
    ),
}


# bubblewrap: the number of words each option consumes after itself. `--args`
# is left out because it reads further options, and the command, from a file.
BWRAP_OPTION_WORDS = {
    f"--{name}": count
    for count, names in enumerate(
        (
            "help version unshare-all share-net unshare-user unshare-user-try "
            "unshare-ipc unshare-pid unshare-net unshare-uts unshare-cgroup "
            "unshare-cgroup-try disable-userns assert-userns-disabled clearenv "
            "new-session die-with-parent as-pid-1",
            "argv0 userns userns2 pidns uid gid hostname chdir unsetenv lock-file "
            "sync-fd remount-ro exec-label file-label proc dev tmpfs mqueue dir "
            "seccomp add-seccomp-fd block-fd userns-block-fd info-fd json-status-fd "
            "cap-add cap-drop perms size overlay-src tmp-overlay ro-overlay",
            "bind bind-try dev-bind dev-bind-try ro-bind ro-bind-try bind-fd "
            "ro-bind-fd file bind-data ro-bind-data symlink setenv chmod",
            "overlay",
        )
    )
    for name in names.split()
}


def strace_long_name(word: str) -> str | None:
    """The full name of strace's `--opt[=value]`, resolved as getopt_long does.

    `--en=x` and `--e=x` are `--env=x`; None for an unknown or ambiguous option.
    """
    name = word.partition("=")[0]
    known = RUNNER_LONG["strace"][0] | RUNNER_LONG["strace"][1]
    if name in known:
        return name
    matches = [option for option in known if option.startswith(name)]
    return matches[0] if len(matches) == 1 else None


def strace_env_value(word: str) -> str:
    """The `VAR=x` of strace's `-E VAR=x`, `-EVAR=x`, `-fEVAR=x`, `--env=VAR=x`."""
    word = word.lstrip("$")  # shlex leaves the `$` of `$'...'` quoting
    if attached := re.match(r"-[A-Za-z]*?E(.*)", word):
        word = attached.group(1).lstrip("$")
    elif word.startswith("--") and "=" in word and strace_long_name(word) == "--env":
        word = word.partition("=")[2].lstrip("$")
    return word


def strace_output_commands(
    words: list[str], command_index: Callable[[str, list[str]], int | None]
) -> list[str]:
    """Shell commands that strace's ``-o`` / ``--output`` would run (``|cmd``, ``!cmd``).

    strace hands such an output name to ``sh -c`` and pipes the trace into it.
    The caller's unwrapping drops the option, so it is read from the raw words,
    wherever strace sits behind other wrappers. A word named strace that is
    data can only add a check of the command it carries.
    """
    commands: list[str] = []
    for k, word in enumerate(words):
        if word.rsplit("/", 1)[-1] != "strace":
            continue
        args = words[k + 1 :]
        end = command_index("strace", args)
        if end is not None and end < 0:
            continue  # unresolvable options: the caller refuses them
        options = args if end is None else args[:end]
        for i, option in enumerate(options):
            following = options[i + 1] if i + 1 < len(options) else ""
            value = ""
            if option.startswith("--"):
                _, equals, attached = option.partition("=")
                if strace_long_name(option) == "--output":
                    value = attached if equals else following
            elif option.startswith("-"):
                for pos, letter in enumerate(option[1:], start=1):
                    if f"-{letter}" in RUNNER_VALUES["strace"]:
                        if letter == "o":
                            value = option[pos + 1 :] or following
                        break
            # shlex keeps the `$` of `$'|env'`; bash drops it before strace sees it.
            if value.startswith("$") and "\\" in value:
                commands.append("printenv")  # escapes can spell `|`; do not guess
            value = value.lstrip("$")
            if value[:1] in {"|", "!"}:
                commands.append(value[1:])
    return commands


# Sets that contain execve, so `abbrev=SET` keeps its envp abbreviated
# (measured with strace 6.8; `?` only silences an unknown name).
_ABBREV_EXECVE_SETS = frozenset(
    {"all", "execve", "process", "%process", "file", "%file"}
)


def _abbreviates_exec(value: str) -> bool:
    """Whether strace's ``abbrev=SET`` still abbreviates every execve envp.

    A set without execve (`none`, `open`, `execveat`, `%creds`) leaves the exec
    calls unabbreviated, and their envp is printed in full. A negated set
    abbreviates execve only when it leaves execve out (`!open` does, `!execve`
    and `!all` do not); that needs every name resolved, so it is refused.
    """
    if value.startswith("!"):
        return False
    return any(
        name.removeprefix("?") in _ABBREV_EXECVE_SETS for name in value.split(",")
    )


def _strace_options_print_env(args: list[str], end: int | None) -> bool:
    """Whether strace's options (``args[:end]``) print the envp of every execve.

    `-v`, `--no-abbrev` and `-e abbrev=SET` / `--abbrev=SET` without `all` do
    (verified against strace 6.8; `-e verbose=` does not affect envp).
    """
    if end is not None and end < 0:
        return False  # unresolvable options: the caller refuses them
    options = args if end is None else args[:end]
    if end is not None and end < len(args) and args[end].lstrip("$").startswith("-"):
        return True  # `$'-v'`: bash unquotes an option that looks like a command
    if any("$" in word and "\\" in word for word in options):
        # `$'-\x76'`, `-e $'\x61=none'`, `-e a$'\x3d'none`: escapes can spell
        # any option or value; do not guess.
        return True
    i = 0
    while i < len(options):
        # shlex keeps the `$` of `$'...'` quoting; bash drops it.
        word = options[i].lstrip("$")
        following = options[i + 1].lstrip("$") if i + 1 < len(options) else ""
        i += 1
        qualifier = ""
        if word.startswith("--"):
            name, equals, attached = word.partition("=")
            long_name = strace_long_name(name)
            if long_name == "--no-abbrev":
                return True
            if long_name in RUNNER_LONG["strace"][1] and not equals:
                i += 1  # the value is the next word
            if long_name == "--abbrev":
                qualifier = "abbrev=" + (attached if equals else following)
        elif word.startswith("-"):
            for pos, letter in enumerate(word[1:], start=1):
                if letter == "v":
                    return True
                if f"-{letter}" in RUNNER_VALUES["strace"]:
                    value = word[pos + 1 :]
                    if not value:
                        value, i = following, i + 1
                    if letter == "e":
                        qualifier = value
                    break
        name, equals, value = qualifier.lstrip("$").partition("=")
        if equals and name in {"abbrev", "a"} and not _abbreviates_exec(value):
            return True
    return False


def strace_prints_env(words: list[str]) -> bool:
    """Whether a strace in this command prints the traced envp (`strace -v cmd`).

    Walks the runners the guard unwraps, so `sudo strace -v true` and
    `find . -exec strace -v true \\;` count and `grep strace -v log` does not.
    """
    from ._credential_output import _find_exec_commands, _unwrap
    from ._credential_output import _wrapper_command_index as command_index

    def prints(words: list[str]) -> bool:
        if words[0].rsplit("/", 1)[-1] != "strace":
            return False
        end = command_index("strace", words[1:])
        return _strace_options_print_env(words[1:], end)

    inner = _unwrap(words, prints)
    if not inner:
        return False
    if prints(inner):
        return True
    if inner[0].rsplit("/", 1)[-1] == "find":
        return any(strace_prints_env(a) for a in _find_exec_commands(inner[1:]))
    return False
