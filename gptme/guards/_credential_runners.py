"""Option tables for exec runners the credential-output guard unwraps.

Tracers and privilege setters that run their operand (gptme#5595). Each table
was classified against the real binary (strace 6.8, util-linux 2.39 setpriv)
by whether ``--OPT /bin/true`` consumed the word. An option missing here makes
the wrapper unresolvable, which keeps the guard's previous behaviour.
"""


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
