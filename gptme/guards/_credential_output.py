"""Recognize obvious shell credential dumps without inspecting credential values.

This is a bounded policy, not a shell sandbox: dynamic command names, eval,
arbitrary programs and expansion obfuscation can bypass it. Parse command
positions so quoted documentation and ordinary heredoc data are not commands.
"""

import posixpath
import re
import shlex
from collections.abc import Callable
from functools import partial
from pathlib import PurePosixPath
from typing import TYPE_CHECKING

from ._credential_budget import budgeted_reading
from ._credential_captured_stdin import (
    _herestring_offsets,
    _names_new_descriptor,
    captured_redirect_reason,
    captured_stdin_reason,
    hoisted_operands,
    last_command_piped,
)
from ._credential_shells import (
    CSH_SHELLS,
    csh_options,
    csh_set_prints,
    csh_statement_args_at,
    fish_binds_trace,
    fish_builtin_traces,
    fish_command_words,
    fish_set_prints,
)
from ._credential_sudo import without_sudo_assignments
from ._credential_words import _glued_descriptors, _hoisted_words, _split_words

if TYPE_CHECKING:
    from tree_sitter import Node

_SHELLS = {
    *("bash", "sh", "dash", "zsh", "ksh", "ash", "rbash", "mksh", "yash", "posh"),
    *("csh", "tcsh", "fish"),
}
_TRACE_ENV = ("BASH_XTRACEFD=", "fish_trace=")
# su/runuser -s is only unwrapped for shells whose language this policy can
# inspect. csh/tcsh/fish have their own option and variable-dump spellings, so
# keep the historical refusal instead of checking them as another shell.
_SU_SHELLS = frozenset({"bash", "sh", "dash", "zsh", "ksh"})
# Literal variable names. printenv of named operands prints only those values,
# so it follows the same secret-name rule as echo "$NAME"; compgen -e (names
# only) is not a value dump.
_IDENTIFIER = re.compile(r"[A-Za-z_][A-Za-z_0-9]*")
_SECRET_NAME = re.compile(
    r"(?:^|_)(?:KEY|TOKEN|SECRET|PASSWORD|PASSWD|CREDENTIALS?)(?:_|$)",
    re.IGNORECASE,
)
_ASSIGNMENT = re.compile(r"^[A-Za-z_][A-Za-z_0-9]*=")
# GNU timeout DURATION: a number (`.5`, `0.5`, `5`, `+5`) with optional unit
# suffixes (`5s`, `.5s`, `1h30m`), or the unbounded spellings `inf`/`infinity`.
# It never begins with another letter.
_TIMEOUT_DURATION = re.compile(r"(?:\+?[.0-9][0-9A-Za-z.]*|inf(?:inity)?)")
_REASON = "Credential output blocked: set -x, env and the like can show secrets."
_BUDGET_REASON = (
    "Credential output blocked: this command has too many nested shells to "
    "check. Split it into smaller commands."
)
_UNKNOWN_OPTION_REASON = (
    "Credential output blocked: cannot tell what a command runner would run "
    "(unknown option or ambiguous long option). Spell the option out."
)
_UNSPLITTABLE_REASON = (
    "Credential output blocked: cannot split this command into words, so what "
    "it runs cannot be checked. Use plain quoting."
)
_UNPARSED_REASON = (
    "Credential output blocked: cannot tell what su/runuser/watch/parallel would "
    "run (unrecognized option or shell). Use a simpler invocation."
)
_SHELL_OPTION_REASON = (
    "Credential output blocked: cannot tell what the shell would run "
    "(unknown or ambiguous option). Use a simpler invocation."
)
_STDIN_SHELL_REASON = (
    "Credential output blocked: a shell reading its commands from a pipe runs "
    "code that cannot be checked. Pass the command with -c or use a script file."
)
_RUNNER_INPUT_REASON = (
    "Credential output blocked: a command runner would use piped input as "
    "shell code or a command name. Keep the command fixed and pass data as "
    "separate arguments."
)
# Spellings of "the file this process already has on stdin".
_STDIN_PATHS = frozenset({"/dev/stdin", "/dev/fd/0", "/proc/self/fd/0"})


# An explicit stdin descriptor on a redirect (`0<<EOF`, `00<<<x`, `00< f`).
_STDIN_DESCRIPTOR = re.compile(rb"(?<![^\s;|&()])0+(?=<)")
# Assignments before a heredoc that precedes its command (`X=1 <<EOF bash`):
# tree-sitter then reads the command as part of the redirect.
_ASSIGNMENTS_BEFORE_HEREDOC = re.compile(
    rb"((?:^|[;|&({\n]|\b(?:then|do|else)\b)[ \t]*)"
    rb"(?:[A-Za-z_]\w*\+?="
    rb"(?:'[^']*'|\"[^\"]*\"|\$\([^()]*\)|[^\s;|&()<>'\"])*[ \t]+)+"
    rb"(?=<<)"
)


def _is_stdin_path(path: str) -> bool:
    """True for any lexical spelling of stdin (`/dev//stdin`, `/dev/./fd/0`)."""
    if not path.startswith("/"):
        return False
    return posixpath.normpath("/" + path.lstrip("/")) in _STDIN_PATHS


# Expansions and globs: the shell decides at run time which file this names.
_DYNAMIC_PATH = re.compile(r"[$`*?\[{]")


# Wrappers that run their operand as a command. Each maps option words that
# take a separate value; any other option word is a flag. Options that make the
# wrapper not run its operand (``command -v``, ``sudo -l``) stop the unwrap.
# su, runuser, watch and parallel are parsed strictly instead (see below).
_WRAPPER_VALUE_OPTIONS: dict[str, set[str]] = {
    "command": set(),
    "builtin": set(),
    "exec": {"-a"},
    # -a (BSD auth type) and -c (login class) exist only on BSD-auth builds.
    "sudo": {
        *("-a", "-C", "-c", "-D", "-g", "-h", "-p", "-R", "-r", "-T", "-t"),
        *("-U", "-u"),
    },
    # GNU time: -f/--format and -o/--output take a value.
    "time": {"-f", "-o"},
    "nohup": set(),
    "nice": {"-n"},
    "timeout": {"-s", "-k"},
    "xargs": {"-a", "-d", "-E", "-I", "-L", "-n", "-P", "-s"},
    # Runners that exec their operand: priority/affinity/locking/privilege
    # wrappers.
    "stdbuf": {"-i", "-o", "-e"},
    "setsid": set(),
    "chrt": {"-T", "-P", "-D"},
    "ionice": {"-c", "-n", "-P", "-u"},
    "taskset": {"-c"},
    "flock": {"-w", "-E"},
    "doas": {"-a", "-u", "-C"},
    # `busybox APPLET ...` runs the applet (`busybox sh`, `busybox env`).
    "busybox": set(),
    # util-linux `unshare [options] [program]`: only -R/-w/-S/-G/-l take a value
    # (namespace flags such as `-m` take theirs attached).
    "unshare": {"-R", "-w", "-S", "-G", "-l"},
    # coreutils `chroot [options] NEWROOT [command]`: long options only.
    "chroot": set(),
    # Fake-root and sandbox runners. firejail's long values are attached only,
    # and bwrap's long options take up to three words (`_BWRAP_OPTION_WORDS`).
    "fakeroot": {"-l", "-f", "-i", "-s", "-b"},
    "fakechroot": {"-l", "-d", "-e", "-c", "-b"},
    "proot": {"-r", "-b", "-m", "-q", "-w", "-v", "-k", "-i", "-R", "-S"},
    "firejail": set(),
    "bwrap": set(),
}
# Wrappers that start `$SHELL` when given no command: with a pipe on stdin that
# shell runs whatever the pipe carries.
_DEFAULT_SHELL_WRAPPERS = {
    *("unshare", "chroot", "fakeroot", "fakechroot", "proot", "firejail"),
}
# Positional words a wrapper takes before the command (`chrt 10 cmd`,
# `taskset 0x1 cmd`, `flock lockfile cmd`).
_WRAPPER_POSITIONALS = {"chrt": 1, "taskset": 1, "flock": 1, "chroot": 1}
# Wrappers whose `-c`/`--command` operand is a shell command string
# (`script -qc env /dev/null`, `flock -c env lock`). They unwrap to
# `sh -c STRING` so the nested-shell check covers the string.
_STRING_WRAPPERS = {"script", "flock"}
# `sudo -k`/`-K` only clear cached credentials; they still run a following
# command, so they are flags rather than no-run options. With no command the
# unwrap yields nothing and `sudo -k` stays allowed.
# Wrappers whose every short option is known. Any other letter is an invalid
# option: util-linux unshare's namespace options take a file only in long form
# (`--mount=FILE`), so `unshare -m/run/l env` is an error, not `-m` plus `-l`.
_WRAPPER_SHORT_OPTIONS = {"unshare": frozenset("fhVmuinpCTUrRwSGcl")}
_WRAPPER_NO_RUN_FLAGS: dict[str, set[str]] = {
    "command": {"v", "V"},
    "sudo": {"e", "l", "v", "V"},
    "chrt": {"p", "m"},
    "ionice": {"p", "P", "u"},
}


def _long_table(flags: str = "", values: str = "") -> tuple[frozenset[str], ...]:
    """(options that never take the next word, options that do)."""
    return (
        frozenset(f"--{name}" for name in f"help version {flags}".split()),
        frozenset(f"--{name}" for name in values.split()),
    )


# Every long option of each wrapper. An optional value (`xargs --max-lines=5`,
# `sudo --preserve-env=PATH`) is attached only, so those count as flags.
_WRAPPER_LONG_OPTIONS = {
    "command": _long_table(),
    "builtin": _long_table(),
    "exec": _long_table(),
    "nohup": _long_table(),
    "doas": _long_table(),
    "sudo": _long_table(
        "askpass background bell preserve-env edit set-home login remove-timestamp "
        "reset-timestamp list non-interactive no-update preserve-groups stdin shell "
        "validate",
        "auth-type close-from login-class chdir group host prompt chroot role type "
        "command-timeout other-user user",
    ),
    "time": _long_table("append portability quiet verbose", "format output"),
    "nice": _long_table(values="adjustment"),
    "timeout": _long_table("preserve-status foreground verbose", "kill-after signal"),
    "xargs": _long_table(
        "null eof replace max-lines open-tty interactive no-run-if-empty "
        "show-limits verbose exit",
        "arg-file delimiter max-args max-procs max-chars process-slot-var",
    ),
    "stdbuf": _long_table(values="input output error"),
    "setsid": _long_table("ctty fork wait"),
    "chrt": _long_table(
        "pid batch deadline fifo idle other rr reset-on-fork all-tasks max verbose",
        "sched-runtime sched-period sched-deadline",
    ),
    "ionice": _long_table("ignore", "class classdata pid pgid uid"),
    # `--cpu-list` is followed by the list, which the unwrap skips as its value.
    "taskset": _long_table("all-tasks pid", "cpu-list"),
    "flock": _long_table(
        "shared exclusive unlock nonblock nonblocking nb close command no-fork verbose",
        "timeout wait conflict-exit-code",
    ),
    "busybox": _long_table("list list-full install"),
    "unshare": _long_table(
        "mount uts ipc net pid user cgroup time fork map-root-user map-current-user "
        "map-auto kill-child mount-proc keep-caps",
        "map-user map-group map-users map-groups propagation setgroups root wd "
        "setuid setgid monotonic boottime load-interp",
    ),
    "chroot": _long_table("skip-chdir", "groups userspec"),
    "fakeroot": _long_table("unknown-is-real", "lib faked fd-base"),
    "fakechroot": _long_table(
        "use-system-libs", "lib elfloader environment config-dir bindir"
    ),
}
# Wrappers whose long options never take the next word (`--rootfs=/x`).
_ATTACHED_LONG_WRAPPERS = {"proot", "firejail"}
# bubblewrap: the number of words each option consumes after itself. `--args`
# is left out because it reads further options, and the command, from a file.
_BWRAP_OPTION_WORDS = {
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


def _long_option(name: str, word: str) -> tuple[str, bool] | None:
    """Resolve `--opt[=value]` the way getopt_long does.

    Returns the full option name and whether it consumes the next word, or None
    for an unknown or ambiguous option.
    """
    flags, values = _WRAPPER_LONG_OPTIONS[name]
    option, equals, _ = word.partition("=")
    if option not in flags | values:
        matches = [known for known in flags | values if known.startswith(option)]
        if len(matches) != 1:
            return None
        option = matches[0]
    return option, option in values and not equals


# `_wrapper_command_index` result for an option it cannot resolve.
_UNKNOWN_OPTION = -1


def _bwrap_command_index(args: list[str], start: int = 0) -> int:
    """`_wrapper_command_index` for bwrap, whose options are exact long names."""
    i = max(0, min(start, len(args)))
    while i < len(args):
        arg = args[i]
        if arg == "--":
            return i + 1
        if not arg.startswith("-") or arg == "-":
            break
        if arg not in _BWRAP_OPTION_WORDS:
            return _UNKNOWN_OPTION
        i += 1 + _BWRAP_OPTION_WORDS[arg]
    return i


def _wrapper_command_index(name: str, args: list[str], start: int = 0) -> int | None:
    """Index of the first word after a wrapper's options, scanning from `start`.

    None means the options stop the wrapper from running a command;
    `_UNKNOWN_OPTION` means the command cannot be located.
    """
    if name == "bwrap":
        return _bwrap_command_index(args, start)
    value_options = _WRAPPER_VALUE_OPTIONS[name]
    no_run = _WRAPPER_NO_RUN_FLAGS.get(name, set())
    i = max(0, min(start, len(args)))
    while i < len(args):
        arg = args[i]
        if arg == "--":
            return i + 1
        if not arg.startswith("-") or arg == "-":
            break
        if name == "nice" and re.fullmatch(r"-[+-]?[0-9]+", arg):
            i += 1  # legacy adjustment: `-5`, `--10`, or `-+5`
            continue
        if arg.startswith("--"):
            if name in _ATTACHED_LONG_WRAPPERS:
                i += 1
                continue
            resolved = _long_option(name, arg)
            if resolved is None:
                return _UNKNOWN_OPTION
            i += 2 if resolved[1] else 1
            continue

        # Walk the cluster: the first value-taking letter ends it, taking the
        # rest of the word (`sudo -uroot`) or, if last, the next word.
        step = 1
        for pos, letter in enumerate(arg[1:], start=1):
            if letter in no_run:
                return None
            if letter not in _WRAPPER_SHORT_OPTIONS.get(name, letter):
                return _UNKNOWN_OPTION
            if name == "xargs" and letter in "eil":
                break  # optional value consumes the rest of the word, if any
            if f"-{letter}" in value_options:
                if pos == len(arg) - 1:
                    step = 2
                break
        i += step
    return i


def _unwrap_wrapper(name: str, args: list[str]) -> list[str] | None:
    """Return the command a wrapper runs, or None if it cannot be determined."""
    i = _wrapper_command_index(name, args)
    if i is None or i == _UNKNOWN_OPTION:
        return None
    positionals = _WRAPPER_POSITIONALS.get(name, 0)
    if name == "taskset" and any(
        (word.startswith("--c") and "--cpu-list".startswith(word.partition("=")[0]))
        or (word.startswith("-") and not word.startswith("--") and "c" in word)
        for word in args[:i]
    ):
        positionals = 0  # `taskset -c 0 cmd` has a CPU list, not a mask
    rest = args[i + positionals :]
    if name == "timeout" and rest and _TIMEOUT_DURATION.fullmatch(rest[0]):
        # DURATION is required and always starts with a number (`5`, `0.5s`,
        # `.5s`, `1h30m`). Without one timeout rejects the invocation, so keep
        # the command word rather than dropping it as a duration.
        rest = rest[1:]
    return rest or None


def _parse_options(
    args: list[str],
    *,
    short_flags: str,
    short_values: str,
    long_flags: frozenset[str],
    long_values: frozenset[str],
    abbreviate: bool,
    permute: bool,
    short_optional: str = "",
    long_optional: frozenset[str] = frozenset(),
) -> tuple[list[tuple[str, str]], list[str]] | None:
    """Split argv into (options, operands), or None for anything not listed.

    An option missing from the tables may or may not take the next word, so the
    command cannot be located: callers refuse instead of guessing. With
    ``permute`` options may follow operands (GNU getopt); otherwise the first
    operand ends them.
    """
    options: list[tuple[str, str]] = []
    operands: list[str] = []
    long_known = long_flags | long_values | long_optional
    i = 0
    while i < len(args):
        arg = args[i]
        if arg == "--":
            return options, operands + args[i + 1 :]
        if arg == "-" or not arg.startswith("-"):
            if not permute:
                return options, args[i:]
            operands.append(arg)
            i += 1
            continue
        i += 1
        if arg.startswith("--"):
            option, equals, value = arg.partition("=")
            if option not in long_known:
                matches = [known for known in long_known if known.startswith(option)]
                if not abbreviate or len(matches) != 1:
                    return None
                option = matches[0]
            if option in long_values and not equals:
                if i == len(args):
                    return None
                value = args[i]
                i += 1
            options.append((option, value))
            continue
        for pos, letter in enumerate(arg[1:], start=1):
            attached = arg[pos + 1 :]
            if letter in short_values:
                if not attached:
                    if i == len(args):
                        return None
                    attached = args[i]
                    i += 1
                options.append((f"-{letter}", attached))
                break
            if letter in short_optional:
                options.append((f"-{letter}", attached))
                break
            if letter not in short_flags:
                return None
            options.append((f"-{letter}", ""))
    return options, operands


_SU_LONG_FLAGS = frozenset(
    "--fast --login --preserve-environment --pty --no-pty --help --version".split()
)
_SU_LONG_VALUES = frozenset(
    "--command --session-command --group --supp-group --shell "
    "--whitelist-environment".split()
)


def _unwrap_su(args: list[str], *, runuser: bool) -> list[str] | None:
    """Return what su/runuser runs, or None if that cannot be determined."""
    command = _read_su(args, runuser=runuser, permute=True)
    # POSIXLY_CORRECT ends su's options at the user, so a later `-c` is the
    # shell's. It can be set anywhere in the environment: check both readings.
    posix = _read_su(args, runuser=runuser, permute=False)
    if command is None or posix is None:
        return None
    if command == posix or not posix:
        return command
    if not command:
        return posix
    return ["sh", "-c", f"{shlex.join(command)}\n{shlex.join(posix)}"]


def _read_su(args: list[str], *, runuser: bool, permute: bool) -> list[str] | None:
    """Return what su/runuser runs under one option-parsing mode."""
    parsed = _parse_options(
        args,
        short_flags="flmpPThV",
        short_values="cgGswu" if runuser else "cgGsw",
        long_flags=_SU_LONG_FLAGS,
        long_values=_SU_LONG_VALUES | ({"--user"} if runuser else set()),
        abbreviate=True,
        permute=permute,
    )
    if parsed is None:
        return None
    options, operands = parsed
    shell = "sh"
    command = None
    direct = False
    for option, value in options:
        if option in {"-s", "--shell"}:
            shell = value
        elif option in {"-c", "--command", "--session-command"}:
            command = value
        elif option in {"-u", "--user"}:
            direct = True
    if PurePosixPath(shell).name not in _SU_SHELLS:
        # An unknown shell runs code this policy cannot read (`-s /usr/bin/env`).
        return None
    if command is not None:
        return [shell, "-c", command]
    if {option for option, _ in options} & {"-h", "-V", "--help", "--version"}:
        return []
    if direct:
        return operands  # `runuser -u USER cmd` runs the argv itself
    if operands[:1] == ["-"]:
        operands = operands[1:]
    # The first operand is the user; later words are arguments to the shell.
    return [shell, *operands[1:]]


_WATCH_LONG_FLAGS = frozenset(
    "--beep --color --no-color --errexit --follow --chgexit --precise --no-rerun "
    "--no-title --no-wrap --no-linewrap --exec --help --version".split()
)
_WATCH_LONG_VALUES = frozenset("--interval --equexit --shotsdir".split())


def _unwrap_watch(args: list[str]) -> list[str] | None:
    """Return what watch runs, or None if that cannot be determined."""
    parsed = _parse_options(
        args,
        short_flags="bcCefgprtwxhv",
        short_values="nqs",
        short_optional="d",
        long_flags=_WATCH_LONG_FLAGS,
        long_values=_WATCH_LONG_VALUES,
        long_optional=frozenset({"--differences"}),
        abbreviate=True,
        permute=False,
    )
    if parsed is None:
        return None
    options, command = parsed
    names = {option for option, _ in options}
    if names & {"-h", "-v", "--help", "--version"} or not command:
        return []
    if names & {"-x", "--exec"}:
        return command
    # Default watch joins its argv and runs it through a shell.
    return ["sh", "-c", " ".join(command)]


# GNU parallel's option set is large; this lists the common ones. Anything else
# (including `--arg-sep`, which moves the input separator, and `--header`, which
# adds named replacement strings) is refused.
_PARALLEL_LONG_FLAGS = frozenset(
    "--bar --eta --progress --dry-run --dryrun --keep-order --keeporder --ungroup "
    "--group --line-buffer --linebuffer --lb --will-cite --no-notice --verbose "
    "--null --quote --no-run-if-empty --xargs --pipe --spreadstdin --pipepart "
    "--pipe-part --link --tag --silent --interactive --exit --shuf --resume "
    "--resume-failed --retry-failed --tty --tmux --round-robin --files --cat "
    "--fifo --compress --noswap --plain --show-limits --bg --fg --wait "
    "--semaphore --cleanup --nonall --onall --help --version".split()
)
_PARALLEL_LONG_VALUES = frozenset(
    "--jobs --max-procs --max-args --max-replace-args --arg-file --sshlogin "
    "--sshloginfile --slf --max-lines --delimiter --max-chars --colsep --delay "
    "--timeout --retries --halt --halt-on-error --joblog --results --res "
    "--workdir --wd --tmpdir --tempdir --env --block --block-size --nice --load "
    "--memfree --memsuspend --tagstring --return --transferfile --tf "
    "--basefile --bf --trc --termseq --recstart --recend --profile --trim "
    "--id --semaphorename --semaphoretimeout".split()
)
_PARALLEL_SOURCES = frozenset({":::", "::::", ":::+", "::::+"})
# `{}`, `{.}`, `{/}`, `{//}`, `{/.}`, `{#}`, `{%}` and positional `{2}`, `{-1.}`.
_PARALLEL_REPLACEMENT = r"\{(?:#|%|-?\d*(?://|/\.|/|\.)?)\}"


def _runs_arguments() -> set[str]:
    """Names of commands that execute (some of) their arguments."""
    return {"eval", "env", "find", *_SHELLS, *_WRAPPER_VALUE_OPTIONS} | {
        *_STRING_WRAPPERS,
        *_STRICT_WRAPPERS,
    }


def _names(text: str) -> set[str]:
    """Basenames of the words in a template, however they are quoted."""
    unquoted = re.sub(r"[\"'\\$]", "", text)
    return {PurePosixPath(word).name for word in re.split(r"[\s;|&()`]+", unquoted)}


def _parallel_parts(
    args: list[str],
) -> tuple[list[tuple[str, str]], list[str], list[str]] | None:
    """Split GNU parallel's argv into (options, template, input sources)."""
    parsed = _parse_options(
        args,
        short_flags="0kuqrmXtpxvhV",
        short_values="jnNaSLPIdsECJ",
        short_optional="iel",
        long_flags=_PARALLEL_LONG_FLAGS,
        long_values=_PARALLEL_LONG_VALUES,
        abbreviate=False,
        permute=False,
    )
    if parsed is None:
        return None
    options, words = parsed
    start = next(
        (i for i, word in enumerate(words) if word in _PARALLEL_SOURCES), len(words)
    )
    return options, words[:start], words[start:]


def _parallel_runs_inputs(text: str, placeholders: re.Pattern[str]) -> bool:
    """Whether a template can execute inputs, inspecting command positions only."""
    from ._bash_parse import _parse_bash

    # Substitute a valid shell word so `{}` and custom replacements parse as
    # command names. With no replacement, parallel appends inputs to the job;
    # this also exposes an executable after an assignment-only template.
    marker = "GPTME_PARALLEL_INPUT"
    script, count = placeholders.subn(marker, text)
    if not count:
        script += f" {marker}"
    root = _parse_bash(script.encode())
    if root.has_error:
        return True
    pending = [root]
    while pending:
        node = pending.pop()
        if node.type in {"command", "declaration_command"}:
            words = _split_words(node)  # skips leading shell assignments
            if words is None:
                return True  # cannot tell what it runs: assume the worst
            if words and (marker in words[0] or _names(words[0]) & _runs_arguments()):
                return True
        pending.extend(node.named_children)
    return False


def _unwrap_parallel(args: list[str]) -> list[str] | None:
    """Return what GNU parallel runs, or None if that cannot be determined."""
    parts = _parallel_parts(args)
    if parts is None:
        return None
    options, template, sources = parts
    # Without --plain, $PARALLEL and profile/config files can change even the
    # input separator. The command line alone then cannot describe the jobs.
    if not any(option == "--plain" for option, _ in options):
        return None
    replacement = "{}"
    for option, value in options:
        if option in {"-h", "-V", "--help", "--version"}:
            return []
        if option in {"-I", "-i"} and value:
            replacement = value
    separators = [word for word in sources if word in _PARALLEL_SOURCES]
    # `-q` keeps the template's word boundaries; otherwise parallel joins them.
    quote = any(option in {"-q", "--quote"} for option, _ in options)
    text = " ".join(template)
    placeholders = re.compile(f"{re.escape(replacement)}|{_PARALLEL_REPLACEMENT}")
    runs_inputs = _parallel_runs_inputs(
        shlex.join(template) if quote else text, placeholders
    )
    # We model one input word per job, not batches, columns or Cartesian/linked
    # sources. Those modes are safe for ordinary data consumers, but not runners whose
    # executable/script can be assembled from several input words.
    source_count = sum(option in {"-a", "--arg-file"} for option, _ in options)
    file_source = False
    for word in sources:
        if word in _PARALLEL_SOURCES:
            file_source = word.startswith("::::")
            if not file_source:
                source_count += 1
        elif file_source:
            # Each file after one `::::` is a distinct source, not one batch.
            source_count += 1
    grouped = source_count > 1 or any(
        option
        in {
            "-n",
            "-N",
            "-X",
            "-m",
            "-L",
            "-l",
            "--xargs",
            "--max-args",
            "--max-replace-args",
            "--max-lines",
            "-C",
            "--colsep",
        }
        for option, _ in options
    )
    if grouped and runs_inputs:
        return None
    inputs: list[str] = []  # literal inputs; `::::` operands name files
    literal = False
    for word in sources:
        if word in _PARALLEL_SOURCES:
            literal = word in {":::", ":::+"}
        elif literal:
            inputs.append(word)
    if not template or template[0].startswith(("{", replacement)):
        # The inputs are the commands.
        if template not in ([], [replacement]) and (
            template[0] != replacement or separators != [":::"]
        ):
            return None
        if not sources:
            return ["sh"]  # stdin supplies them
        if all(word.startswith("::::") for word in separators):
            return []  # files supply them; scripts are not inspected
        if separators != [":::"]:
            return None  # combined sources: the command cannot be told
        text = " ".join(template) or replacement
        return ["sh", "-c", "\n".join(text.replace(replacement, w) for w in inputs)]

    if "{=" in text:
        return None  # a Perl expression computes the replacement

    # Columns and transforms (`{2}`, `{.}`) are not modelled. That is harmless
    # for data, but not where the template can run the result as a command. A
    # runner counts anywhere here: an unknown wrapper (`unshare env {.}`) can
    # put it behind the command word.
    reshaped = any(option in {"-C", "--colsep"} for option, _ in options) or any(
        match not in {"{}", replacement} for match in placeholders.findall(text)
    )
    if (
        reshaped
        and placeholders.search(text)
        and (runs_inputs or _names(text) & _runs_arguments())
    ):
        return None

    def line(word: str) -> str:
        """The command for one input: substituted, or appended to the template."""
        if quote:
            argv = [placeholders.sub(lambda _: word, part) for part in template]
            return shlex.join(argv if argv != template else [*template, word])
        quoted = shlex.quote(word)
        substituted, count = placeholders.subn(lambda _: quoted, text)
        return substituted if count else f"{text} {quoted}"

    # Check the template alone, and with each input (`parallel bash -c ::: env`).
    alone = shlex.join(template) if quote else text
    return ["sh", "-c", "\n".join([alone, *map(line, inputs)])]


# Wrappers whose options must all be understood: None means refuse.
_STRICT_WRAPPERS: dict[str, Callable[[list[str]], list[str] | None]] = {
    "su": partial(_unwrap_su, runuser=False),
    "runuser": partial(_unwrap_su, runuser=True),
    "watch": _unwrap_watch,
    "parallel": _unwrap_parallel,
}
# Every command name `_unwrap` may strip.
_WRAPPER_NAMES = {*_WRAPPER_VALUE_OPTIONS, *_STRICT_WRAPPERS, *_STRING_WRAPPERS, "env"}


_COMMAND_STRING_FLAG = re.compile(r"-[A-Za-z]*?c(.*)", re.DOTALL)


def _command_string(args: list[str], *, wrapper: str) -> str | None:
    """Return the operand of a `-c`/`--command` option, if one is present."""
    lock_seen = False
    skip_value = False
    for index, arg in enumerate(args):
        if skip_value:
            skip_value = False
            continue
        if arg == "--":
            return None
        if wrapper == "flock" and not arg.startswith("-"):
            if lock_seen:
                # The child command starts here; its options are not flock's.
                return None
            lock_seen = True
            continue
        option, equals, value = arg.partition("=")
        # getopt accepts abbreviations: `--c` is unique for script, and flock
        # needs `--com` to tell `--command` from `--conflict-exit-code`.
        shortest = len("--com" if wrapper == "flock" else "--c")
        if len(option) >= shortest and "--command".startswith(option):
            if equals:
                return value
            return args[index + 1] if index + 1 < len(args) else None
        if not arg.startswith("--") and (match := _COMMAND_STRING_FLAG.fullmatch(arg)):
            if attached := match.group(1):
                return attached
            return args[index + 1] if index + 1 < len(args) else None
        if wrapper == "flock":
            if arg.startswith("--"):
                resolved = _long_option(wrapper, arg)
                skip_value = resolved is not None and resolved[1]
            else:
                skip_value = arg in {"-w", "-E"}
    return None


# Consume primary operands before recognizing another action. A pattern such
# as `-name -exec` is data, not the beginning of an execution action.
_FIND_VALUE_PRIMARIES = set(
    "-D -files0-from -maxdepth -mindepth -regextype -name -iname -path -ipath "
    "-wholename -iwholename -regex -iregex -lname -ilname -type -xtype -fstype "
    "-uid -gid -user -group -perm -size -links -inum -samefile "
    "-amin -atime -anewer -cmin -ctime -cnewer -mmin -mtime -newer -used "
    "-printf -fprintf -fprint -fprint0 -fls -context -Bmin -Btime -Bnewer -flags".split()
)
_FIND_EXEC_ACTIONS = {"-exec", "-execdir", "-ok", "-okdir"}
# Actions that disclose their own operands. `-ok`/`-okdir` prompt before asking:
# GNU names the command, BSD and bfs show its whole argv.
_FIND_PRINTING_ACTIONS = set(
    "-ok -okdir -printf -fprintf -fprint -fprint0 -fls".split()
)
# Name tests: find does not repeat these operands, but what it prints afterwards
# depends on what they matched.
_FIND_PATTERN_PRIMARIES = set(
    "-name -iname -path -ipath -wholename -iwholename -lname -ilname".split()
)


def _find_action_ranges(args: list[str]) -> list[tuple[str, int, int]]:
    """Return primary operands and execution argv without mistaking data for actions."""
    spans: list[tuple[str, int, int]] = []
    index = 0
    while index < len(args):
        action = args[index]
        if action in _FIND_EXEC_ACTIONS:
            start = index = index + 1
            while index < len(args):
                if args[index] == ";" or (
                    args[index] == "+"
                    and index > start
                    and args[index - 1] == "{}"
                    and action in {"-exec", "-execdir"}
                ):
                    break
                index += 1
            if start < index:
                spans.append((action, start, index))
        elif action in _FIND_VALUE_PRIMARIES or re.fullmatch(
            r"-newer[aBcm][aBcmt]", action
        ):
            start = index + 1
            index = min(index + (2 if action == "-fprintf" else 1), len(args))
            spans.append((action, start, min(index + 1, len(args))))
        index += 1
    return spans


def _find_exec_commands(args: list[str]) -> list[list[str]]:
    """Return the command of every `find -exec ... ;` (or `+`) action."""
    commands: list[list[str]] = []
    index = 0
    while index < len(args):
        if args[index] in {"-exec", "-execdir", "-ok", "-okdir"}:
            command: list[str] = []
            index += 1
            while index < len(args) and args[index] not in {";", "+"}:
                command.append(args[index])
                index += 1
            if command:
                commands.append(command)
        index += 1
    return commands


def _find_output_positions(args: list[str]) -> list[int]:
    """Return the argv positions of the actions through which `find` prints."""
    spans = _find_action_ranges(args)
    covered = {index for _, start, end in spans for index in range(start, end)}
    bare = {i: word for i, word in enumerate(args) if i not in covered}
    positions = [i for i, w in bare.items() if w in {"-print", "-print0", "-ls"}]
    acts = bool(positions) or "-delete" in bare.values()
    for primary, start, end in spans:
        if primary in _FIND_PRINTING_ACTIONS:
            positions.append(start)
        elif primary in _FIND_EXEC_ACTIONS:
            action = _unwrap(args[start:end], keep_find=True)
            name = PurePosixPath(action[0]).name if action else ""
            verbose = {"--version", "--help"}.intersection(action[1:])
            quiet = name == "find" or (name in {"true", "false"} and not verbose)
            prints = name in {"echo", "printf"} or not quiet
            if prints or (name == "find" and _find_output_positions(action[1:])):
                positions.append(start)
        else:
            continue
        acts = True
    if positions:
        # Once something prints, where find stops or what it skips or removes
        # changes the output too: the last name shown before `-quit` is a match.
        first = min(positions)
        positions += [
            i
            for i, w in bare.items()
            if i > first and w in {"-quit", "-prune", "-delete"}
        ]
    # With no action of its own, find prints every match.
    return positions if acts else [len(args)]


def _unwrap(
    words: list[str],
    until: Callable[[list[str]], bool] | None = None,
    *,
    keep_find: bool = False,
) -> list[str]:
    """Unwrap command/builtin/exec/sudo/env and other runner prefixes.

    ``until`` stops early, at the first command position it accepts.
    """
    while words and not (until and until(words)):
        name, args = PurePosixPath(words[0]).name, words[1:]
        if (
            name in _STRING_WRAPPERS
            and (script := _command_string(args, wrapper=name)) is not None
        ):
            return ["sh", "-c", script]
        if name in _STRICT_WRAPPERS:
            inner = _STRICT_WRAPPERS[name](args)
            if inner is None:
                return words  # `_command_reason` refuses it
            words = inner
            continue
        if name == "find":
            if keep_find:
                return words
            actions = _find_exec_commands(args)
            if len(actions) == 1:
                words = actions[0]
                continue
            # Several actions all run: stop here so the caller checks each one
            # (`find . -exec true \; -exec env \;`), rather than keeping the first.
            return words
        if name in _WRAPPER_VALUE_OPTIONS:
            inner = _unwrap_wrapper(name, args)
            if inner is None:
                return words
            words = inner
        elif name == "env":
            i = 0
            options = True
            while i < len(args):
                arg = args[i]
                if options and arg == "--":
                    options = False
                    i += 1
                elif options and arg in {"-u", "--unset", "-C", "--chdir"}:
                    i += 2
                elif options and (
                    arg in {"-i", "--ignore-environment", "-0", "--null"}
                    or arg.startswith(("--unset=", "--chdir="))
                    or (arg.startswith(("-u", "-C")) and len(arg) > 2)
                ):
                    i += 1
                elif _ASSIGNMENT.match(arg):
                    i += 1
                else:
                    break
            if not args[i:]:
                return ["env"]  # no utility: environment dump
            if args[i].startswith("-"):
                return words  # unsupported env option; do not guess operands
            words = args[i:]
        else:
            return words
    return words


def _trace_env_operand(words: list[str]) -> bool:
    """True when a trace assignment is an operand ahead of the launched command.

    Only words before the unwrapped command count: `grep 'fish_trace=' f` and
    `git commit -m 'BASH_XTRACEFD=2 is refused'` pass the same text as data.
    """

    def traced(operands: list[str]) -> bool:
        # shlex leaves a `$` ahead of ANSI-C / locale-quoted words (`$'fish_trace=1'`).
        return any(w.lstrip("$").startswith(_TRACE_ENV) for w in operands)

    if not words:
        return False
    if PurePosixPath(words[0]).name == "find":
        return any(_trace_env_operand(a) for a in _find_exec_commands(words[1:]))
    inner = _unwrap(words)
    if inner != words:
        cut = len(words) - len(inner)
        if not inner or words[cut:] != inner:
            return traced(words)  # no command left, or a rewritten one
        return traced(words[:cut]) or _trace_env_operand(inner)
    # sudo/doas leave `VAR=value` operands in front of the command they run.
    n = 0
    while n < len(words) and "=" in words[n]:  # env takes `a-b=1` too
        n += 1
    if n:
        return traced(words[:n]) or _trace_env_operand(words[n:])
    # A wrapper option `_unwrap` does not model (`env -v`) leaves the words as
    # they were: the operands cannot be told from the command, so read them all.
    name = PurePosixPath(words[0]).name
    return (
        name == "env" or name in _STRICT_WRAPPERS or name in _WRAPPER_VALUE_OPTIONS
    ) and traced(words)


def _is_xtrace_name(option: str) -> bool:
    """True for an option name enabling tracing in bash or zsh.

    zsh matches option names case-insensitively and ignores underscores
    (`X_TRACE`); bash rejects such spellings, so treating them as xtrace
    refuses nothing bash would run.
    """
    return option.replace("_", "").replace("-", "").lower() == "xtrace"


def _enables_xtrace(option: str, sign: str) -> bool:
    """True when ``set <sign>o <option>`` turns tracing on.

    ``set -o xtrace`` enables it directly. zsh also accepts a ``no`` prefix on
    any option name, so ``set +o noxtrace`` unsets NO_XTRACE and enables
    tracing, mirroring ``unsetopt noxtrace``. bash rejects ``noxtrace``, so
    treating that spelling as xtrace refuses nothing bash would run.
    """
    normalized = option.replace("_", "").replace("-", "").lower()
    return normalized == ("xtrace" if sign == "-" else "noxtrace")


def _is_stdin_operand(word: str) -> bool:
    """True when a script operand is, or could expand to, stdin."""
    if word.startswith(("/dev/", "/proc/")) and _DYNAMIC_PATH.search(word):
        return True
    # shlex preserves the `$` in ANSI-C quoted operands (`$'/dev/stdin'`).
    # Conservatively recognize that spelling too; do not evaluate expansions.
    if word.startswith("$") and "\\" in word:
        return True  # ANSI-C escapes can compute a stdin path; do not guess.
    return _is_stdin_path(word) or _is_stdin_path(word.removeprefix("$"))


_FISH_LONG_FLAGS, _FISH_LONG_VALUES = _long_table(
    "private interactive login no-config no-execute print-rusage-self print-debug-categories",
    "command init-command profile profile-startup debug debug-output debug-stack-frames features",
)


def _fish_options(args: list[str]) -> tuple[list[str], bool | None]:
    """Return Fish's init and batch commands and whether it reads stdin as code.

    Fish uses getopt with a leading '+' (stop at the first operand). Its
    command and init-command options may both occur more than once.
    """
    parsed = _parse_options(
        args,
        short_flags="hPilNnv",
        short_values="cCpdfDo",
        long_flags=_FISH_LONG_FLAGS,
        long_values=_FISH_LONG_VALUES,
        abbreviate=True,
        permute=False,
    )
    if parsed is None:
        return [], None
    options, operands = parsed
    startup: list[str] = []
    commands: list[str] = []
    has_batch = False
    for option, value in options:
        if option in {"-v", "--version", "--print-debug-categories"}:
            return [], False
        if option in {"-h", "--help"}:
            has_batch = True  # Fish runs its help command after startup commands.
        elif option in {"-C", "--init-command"}:
            startup.append(value)
        elif option in {"-c", "--command"}:
            commands.append(value)
            has_batch = True
    reads_stdin = not has_batch and (
        not operands or _is_stdin_operand(operands[0]) or operands[0] == "-"
    )
    return [*startup, *commands], reads_stdin


def _shell_options(name: str, args: list[str]) -> tuple[bool, list[str], bool | None]:
    """Return tracing, literal scripts, and whether stdin supplies code.

    A None stdin decision indicates the invocation cannot be parsed safely.
    """
    if name == "fish":
        scripts, reads_stdin = _fish_options(args)
        return False, scripts, reads_stdin
    if name in CSH_SHELLS:
        return csh_options(args, _is_stdin_operand)
    i = 0
    command_string = False
    stdin_mode = False
    while i < len(args):
        arg = args[i]
        if arg == "--":
            i += 1
            break
        if arg == "-":
            i += 1  # End options; a following operand is still a script path.
            break
        if not arg.startswith(("-", "+")):
            break
        if arg in {"--rcfile", "--init-file"}:
            i += 2
            continue
        if arg.startswith("--"):
            # zsh accepts long option names (`zsh --xtrace`).
            if _is_xtrace_name(arg[2:]):
                return True, [], False
            i += 1
            continue
        letters = arg[1:]
        # `-o NAME` may sit inside a cluster (`set -eo xtrace`, `bash -oc NAME`).
        # bash takes the *next word* as the option name even when the cluster
        # has an attached remainder: `bash -oc pipefail 'printenv'` sets both
        # pipefail and -c, with `printenv` as the script. So always consume the
        # next word, and keep the attached remainder as an extra candidate only
        # for the conservative tracing check.
        consumed = 0
        for pos, letter in enumerate(letters):
            if letter not in "oO":
                continue
            attached = letters[pos + 1 :]
            candidates = [attached] if attached else []
            next_index = i + consumed + 1
            if next_index < len(args):
                candidates.append(args[next_index])
            consumed += 1
            if letter == "o" and any(
                _enables_xtrace(value, arg[0]) for value in candidates if value
            ):
                return True, [], False
        if arg.startswith("-"):
            if "x" in letters:
                return True, [], False
            command_string |= "c" in letters
        if "s" in letters:
            stdin_mode = arg.startswith("-")
        i += 1 + consumed
    scripts = [args[i]] if command_string and i < len(args) else []
    # `i` passes the end when `-o` has no name (`set -o`).
    reads_stdin = stdin_mode or i >= len(args) or _is_stdin_operand(args[i])
    return False, scripts, not command_string and reads_stdin


def _runs_stdin_as_code(words: list[str]) -> bool:
    """True when the unwrapped command starts a shell that takes code from stdin."""
    name, args = PurePosixPath(words[0]).name, words[1:]
    if args in [["--help"], ["--version"]]:
        return False
    if name in _SHELLS:
        return _shell_options(name, args)[2] is True
    if words[0] in {"source", "."}:  # `PurePosixPath(".").name` is empty
        return bool(args) and _is_stdin_operand(args[0])
    if name in {"sudo", "doas"}:
        # Still wrapped, so there is no command: `-s`/`-i` start a shell.
        shell_flags = {"s", "i"} if name == "sudo" else {"s"}
        wanted = False
        for arg in args:
            if arg.startswith("--") and len(arg) > 2:
                resolved = _long_option(name, arg)
                wanted |= resolved is not None and resolved[0] in {"--shell", "--login"}
            if not arg.startswith("-") or arg.startswith("--"):
                continue
            for letter in arg[1:]:
                if letter in _WRAPPER_NO_RUN_FLAGS.get(name, set()):
                    return False
                if f"-{letter}" in _WRAPPER_VALUE_OPTIONS[name]:
                    break
                wanted |= letter in shell_flags
        return wanted
    if name == "script":
        # Without `-c` (unwrapped earlier) script starts an interactive shell.
        # Operands after `--` name the transcript file, not a child command.
        options = args[: args.index("--")] if "--" in args else args
        return not {"-h", "-V", "--help", "--version"} & set(options)
    if name in _DEFAULT_SHELL_WRAPPERS:
        # No command left after the options: the wrapper starts `$SHELL`.
        index = _wrapper_command_index(name, args)
        return (
            index not in {None, _UNKNOWN_OPTION} and _unwrap_wrapper(name, args) is None
        )
    return False


def _reads_arg_file(args: list[str]) -> bool:
    """True when xargs takes its arguments from a file, leaving stdin alone."""
    skip_value = False
    for arg in args:
        if skip_value:
            skip_value = False
            continue
        if arg == "--" or not arg.startswith("-") or arg == "-":
            return False  # the command starts; its options are not xargs'
        if arg.startswith("--"):
            resolved = _long_option("xargs", arg)
            if resolved is None:
                return False  # refused as an unknown option
            if resolved[0] == "--arg-file":
                return True
            skip_value = resolved[1]
            continue
        for pos, letter in enumerate(arg[1:], start=1):
            if letter == "a":
                return True
            if letter in "eil":
                break  # optional value, attached only
            if f"-{letter}" in _WRAPPER_VALUE_OPTIONS["xargs"]:
                skip_value = pos == len(arg) - 1
                break
    return False


def _takes_pipe(words: list[str]) -> bool:
    """True for a command that turns the pipe into arguments of what it runs.

    xargs does so unless it reads an argument file, and so does `parallel
    TEMPLATE`. `parallel --pipe` forwards the pipe, and `parallel` without a
    template runs the lines as commands.
    """
    name, args = PurePosixPath(words[0]).name, words[1:]
    if name == "xargs":
        return not _reads_arg_file(args)
    if name == "parallel":
        parts = _parallel_parts(args)
        if parts is None:
            return False
        options, template, _ = parts
        forwards = {"--pipe", "--spreadstdin", "--pipepart", "--pipe-part"}
        if {option for option, _ in options} & forwards:
            return False
        # Use the same command-input decision as the unwrapper, including
        # custom `-I`/`-i` replacement strings, not just `{}`.
        return bool(template) and _unwrap_parallel(args) != ["sh"]
    return False


def _xargs_single_arg(value: str) -> bool:
    """Whether a GNU xargs max-args value is the numeric value one."""
    return re.fullmatch(r"[ \t\n\r\v\f]*\+?0*1", value) is not None


def _xargs_replacement(options: list[str]) -> str | None:
    """The effective GNU xargs replacement string, if replacement mode wins."""
    replacement = None
    i = 0
    while i < len(options):
        arg = options[i]
        i += 1
        if arg.startswith("--"):
            resolved = _long_option("xargs", arg)
            if resolved is None:
                continue
            name, takes_next = resolved
            value = arg.partition("=")[2]
            if takes_next and i < len(options):
                value = options[i]
                i += 1
            if name == "--replace":
                replacement = value or "{}"
            elif name == "--max-lines" or (
                name == "--max-args" and not _xargs_single_arg(value)
            ):
                replacement = None
            continue
        for pos, letter in enumerate(arg[1:], start=1):
            attached = arg[pos + 1 :]
            if letter == "i":
                replacement = attached or "{}"
                break
            if letter == "l":
                replacement = None
                break  # optional value consumes the rest of the word, if any
            if letter == "e":
                break  # optional EOF string does not change the mode
            if f"-{letter}" in _WRAPPER_VALUE_OPTIONS["xargs"]:
                if not attached and i < len(options):
                    attached = options[i]
                    i += 1
                if letter == "I":
                    replacement = attached or None
                elif letter == "L" or (
                    letter == "n" and not _xargs_single_arg(attached)
                ):
                    replacement = None
                break
    return replacement


_RUNNER_INPUT_MARKER = "GPTME_RUNNER_INPUT"
_RUNNER_INPUT_PATTERN = re.compile(_RUNNER_INPUT_MARKER)


def _runner_input_is_code(words: list[str], input_word: re.Pattern[str]) -> bool:
    """Check command names and code-bearing operands, not normal arguments."""
    # Stop before unwrapping a command name that itself comes from the input.
    words = _unwrap(words, until=lambda cmd: bool(input_word.search(cmd[0])))
    if not words:
        return False
    if input_word.search(words[0]):
        return True
    name, args = PurePosixPath(words[0]).name, words[1:]
    if name == "eval":
        return any(input_word.search(arg) for arg in args)
    if name in _SHELLS:
        _, scripts, stdin_code = _shell_options(name, args)
        if stdin_code is None:
            return any(input_word.search(arg) for arg in args)
        # The runner substitutes into these words before the child shell
        # parses them. A fixed prefix in that source does not make it data.
        return any(input_word.search(script) for script in scripts)
    return False


def _parallel_stdin_is_code(
    template: list[str], options: list[tuple[str, str]], placeholder: re.Pattern[str]
) -> bool:
    """Parallel may interpret a joined template, not just a single argv."""
    from ._bash_parse import _parse_bash

    if not template:
        return True
    pattern = placeholder
    if not any(placeholder.search(word) for word in template):
        template = [*template, _RUNNER_INPUT_MARKER]
        pattern = _RUNNER_INPUT_PATTERN
    if _runner_input_is_code(template, pattern):
        return True
    if any(option in {"-q", "--quote"} for option, _ in options):
        return False  # this invocation preserves argv boundaries

    # Inspect command positions inside compound templates too. Replace the
    # placeholder with a stand-in so the parser sees a normal shell word.
    source = pattern.sub(_RUNNER_INPUT_MARKER, " ".join(template))
    root = _parse_bash(source.encode())
    if root.has_error:
        return True
    pending = [root]
    while pending:
        node = pending.pop()
        if node.type in {"command", "declaration_command"} and (
            (words := _split_words(node)) is None
            or _runner_input_is_code(words, _RUNNER_INPUT_PATTERN)
        ):
            return True
        pending.extend(node.named_children)
    return False


def _stdin_names_command(words: list[str]) -> bool:
    """True when a runner passes stdin into a command name or shell source."""
    command = _unwrap(words, until=_takes_pipe)
    if not command or not _takes_pipe(command):
        return False
    name, args = PurePosixPath(command[0]).name, command[1:]
    if name == "xargs":
        index = _wrapper_command_index("xargs", args)
        if index is None or index == _UNKNOWN_OPTION:
            return False
        inner = args[index:]
        if not inner:
            return False  # xargs defaults to echo
        replacement = _xargs_replacement(args[:index])
        if replacement is None:
            inner = [*inner, _RUNNER_INPUT_MARKER]
        else:
            if inner[0].startswith(replacement):
                return True  # keep rejecting a replacement as an executable
            # GNU xargs substitutes in arguments, not the initial executable.
            # A wrapper can make one of those arguments a new command name.
            inner = [
                inner[0],
                *(arg.replace(replacement, _RUNNER_INPUT_MARKER) for arg in inner[1:]),
            ]
        return _runner_input_is_code(inner, _RUNNER_INPUT_PATTERN)

    parts = _parallel_parts(args)
    if parts is None or parts[2]:
        return False  # not parseable, or literal/file sources replace stdin
    options, template, _ = parts
    if any(option in {"-a", "--arg-file"} for option, _ in options):
        return False
    replacement = "{}"
    for option, value in options:
        if option in {"-I", "-i"} and value:
            replacement = value
    pattern = re.compile(f"{re.escape(replacement)}|{_PARALLEL_REPLACEMENT}")
    return _parallel_stdin_is_code(template, options, pattern)


def _keeps_stdin(words: list[str]) -> bool:
    """False when a runner in front of the shell gives it something else to read.

    Only command positions count: in `exec -a xargs bash` the word `xargs` is
    the name bash is given.
    """
    command = _unwrap(words, until=_takes_pipe)
    return not (command and _takes_pipe(command))


def _unquoted(node: "Node") -> str:
    """A redirect target as the shell reads it: `"/dev/stdin"` is `/dev/stdin`."""
    text = (node.text or b"").decode()
    try:
        # `$'…'` and `$"…"` are quotes too; shlex would keep their `$`.
        return "".join(shlex.split(re.sub(r"\$(?=[\"'])", "", text)))
    except ValueError:
        return text


def _stdin_after(redirects: list["Node"], piped: bool) -> bool:
    """Whether stdin still carries unchecked code once `redirects` apply.

    A file, heredoc or here-string replaces the pipe (the latter two are
    inspected as code elsewhere). `< <(cmd)` is a pipe of its own.
    """
    for redirect in redirects:
        descriptor = next(
            (c.text for c in redirect.children if c.type == "file_descriptor"), None
        )
        if descriptor is not None and descriptor.strip(b"0"):
            continue
        if descriptor is None and _names_new_descriptor(redirect):
            continue  # `{fd}<file` opens a new descriptor; stdin is untouched
        if redirect.type in {"heredoc_redirect", "herestring_redirect"}:
            piped = False
        elif redirect.type == "file_redirect" and any(
            c.type in {"<", "<>"} for c in redirect.children
        ):
            targets = [
                c
                for c in redirect.named_children
                if c.type not in {"file_descriptor", "ERROR"}
            ]
            if not targets:
                continue
            target = targets[0]
            if target.type == "process_substitution":
                piped = True
            else:
                path = _unquoted(target)
                # An expanded or globbed target may name stdin again.
                if not (_DYNAMIC_PATH.search(path) or _is_stdin_path(path)):
                    piped = False
    return piped


def _last_command(node: "Node") -> "Node":
    """The command a redirect hoisted over a pipeline, list or negation owns."""
    while node.type in {"pipeline", "list", "negated_command"} and node.named_children:
        node = node.named_children[-1]
    return node


def _child_stdin(node: "Node", piped: bool) -> list[tuple["Node", bool]]:
    """Pair each child with whether its stdin is a pipe."""
    children = node.named_children
    if node.type == "pipeline":
        # `cat <<EOF | bash` parses the pipeline inside the heredoc redirect,
        # without its left-hand side: every element there reads a pipe.
        hoisted = node.parent is not None and node.parent.type == "heredoc_redirect"
        return [(c, piped or hoisted or i > 0) for i, c in enumerate(children)]
    if node.type == "process_substitution" and node.children[0].type == ">(":
        piped = True
    return [(c, piped) for c in children]


def _plain_name(name: str) -> bool:
    """A literal variable name that does not look like a secret."""
    return bool(_IDENTIFIER.fullmatch(name)) and not _SECRET_NAME.search(name)


def _command_reason(
    words: list[str], depth: int, shell: str, piped: bool = False
) -> str | None:
    if not words:
        return None
    name, args = PurePosixPath(words[0]).name, words[1:]
    if name in _STRICT_WRAPPERS and _STRICT_WRAPPERS[name](args) is None:
        return _UNPARSED_REASON
    if (
        name in _WRAPPER_VALUE_OPTIONS
        and _wrapper_command_index(name, args) == _UNKNOWN_OPTION
    ):
        return _UNKNOWN_OPTION_REASON
    if piped and _runs_stdin_as_code(words):
        return _STDIN_SHELL_REASON
    if name == "find":
        # `_unwrap` leaves a find with several actions intact: every action runs.
        for action in _find_exec_commands(args):
            if reason := _command_reason(_unwrap(action), depth, shell, piped):
                return reason
        return None
    if name == "env":
        return None if args in [["--help"], ["--version"]] else _REASON
    if name == "printenv":
        if args in [["--help"], ["--version"]]:
            return None
        operands = args[:]
        while operands and operands[0] in {"-0", "--null"}:
            operands.pop(0)
        if operands and operands[0] == "--":
            operands.pop(0)
        return (
            None
            if operands
            and all(
                _IDENTIFIER.fullmatch(arg) and not _SECRET_NAME.search(arg)
                for arg in operands
            )
            else _REASON
        )
    if name == "set" and shell == "fish":
        return _REASON if fish_set_prints(args, _plain_name) else None
    if shell == "fish" and fish_builtin_traces(name, args):
        return _REASON
    if shell in CSH_SHELLS and name in {"set", "setenv", "@"}:
        return _REASON if csh_set_prints(name, args) else None
    if name == "set" and not args:
        return _REASON
    if name == "eval" and args:
        # eval joins its operands and runs the result as shell code.
        return credential_output_reason(
            " ".join(args), depth + 1, shell=shell, piped=piped
        )
    if name in {"typeset", "declare"} and depth == 0:
        # Top-level text (a tmux pane, a user's shell) may run under zsh,
        # where `typeset`/`declare` are the same builtin: `NAME` prints the
        # value and `-F` lists floating-point parameters. Inside an explicit
        # `bash -c` the shell is known.
        shell = "zsh"
    if name in {"export", "declare", "typeset", "readonly"}:
        # `-p` prints values; bash also prints for `+p` (`declare +p NAME`
        # dumps `declare -x NAME="value"`), so both signs count.
        if any(arg.startswith(("-", "+")) and "p" in arg[1:] for arg in args):
            return _REASON
        if shell == "zsh" and name != "export":
            # Zsh prints existing named parameters without -p, and -m lists
            # pattern matches. Assignments do not print the previous value;
            # named -x only sets the export attribute (unlike -p or -m).
            flags = ""
            for arg in args:
                # A standalone sign ends option parsing. Later -x is an
                # operand, so it cannot enable the named-export exception.
                if arg in {"-", "+", "--"} or not arg.startswith(("-", "+")):
                    break
                if arg.startswith("-"):
                    flags += arg[1:]
                elif "m" in arg[1:]:
                    # `+m` forces the matching parameters to be printed even
                    # inside a function, like pattern mode with `-m`. The
                    # operands are patterns, so a secret name may be hidden
                    # behind a wildcard; mark pattern printing for the check
                    # below.
                    flags += "m"
                elif "p" in arg[1:]:
                    # Zsh's +p prints values too, including after -x.
                    return _REASON
            if any(
                not arg.startswith(("-", "+"))
                and not _ASSIGNMENT.match(arg)
                and ("m" in flags or (flags != "x" and _SECRET_NAME.search(arg)))
                for arg in args
            ):
                return _REASON
        # With no name operand these print variables, whatever the options:
        # `export -n`, `declare -g` and `declare +x` dump like `export -p`.
        # Only function listings are exempt. `-F` is one in bash alone; zsh
        # and ksh use it for floating-point variables, and `sh` may be either.
        # A lone `+` ends options in zsh; elsewhere it is an (invalid) name.
        if all(
            arg.startswith(("-", "+")) and (arg != "+" or shell == "zsh")
            for arg in args
        ):
            listing = {"f", "F"} if shell == "bash" else {"f"}
            if not any(arg.startswith("-") and listing & set(arg) for arg in args):
                return _REASON
    if name in {"setopt", "unsetopt"}:
        # zsh: `setopt xtrace` is `set -x`; `unsetopt noxtrace` is too.
        enable = "xtrace" if name == "setopt" else "noxtrace"
        for arg in args:
            normalized = arg.replace("_", "").replace("-", "").lower()
            if normalized == enable:
                return _REASON
    if name == "shopt":
        # `shopt -o -s xtrace` / `shopt -os xtrace` is `set -x`.
        flags = "".join(arg[1:] for arg in args if arg.startswith("-"))
        if "o" in flags and "s" in flags and "xtrace" in args:
            return _REASON
    if name == "set" or name in _SHELLS:
        xtrace, scripts, stdin_code = _shell_options(name, args)
        if xtrace:
            return _REASON
        if stdin_code is None:
            return _SHELL_OPTION_REASON
        if name in _SHELLS:
            for script in scripts:
                if reason := credential_output_reason(
                    script, depth + 1, shell=name, piped=piped
                ):
                    return reason
    return None


def _prints_secret_expansion(arguments: list["Node"]) -> bool:
    pending = list(arguments)
    while pending:
        child = pending.pop()
        # Substitutions execute their own commands; the main traversal checks
        # those separately. Assignments and redirects are not printed argv.
        if child.type == "command_substitution":
            continue
        if child.type == "variable_name" and _SECRET_NAME.search(
            (child.text or b"").decode()
        ):
            parent_text = (child.parent.text or b"") if child.parent else b""
            # Length/presence diagnostics do not print the value. Continue
            # visiting children so ${TOKEN:+$OTHER_TOKEN} still gets checked.
            suffix = parent_text[len(child.text or b"") + 2 :]
            if not parent_text.startswith(b"${#") and not suffix.startswith(
                (b":+", b"+")
            ):
                return True
        pending.extend(child.named_children)
    return False


# Quoted and escaped text, which bash neither brace-expands nor word-splits.
_QUOTED_TEXT = re.compile(
    r'''\\.|\$'(?:\\.|[^'\\])*'|'[^']*'|"(?:\\.|[^"\\])*"''', re.DOTALL
)
# `"$@"`, `"${name[@]}"` and indirect `"${!name}"` can be many words even quoted.
_QUOTED_MULTI_WORD = re.compile(r"\$@|\$\{(?:!|[^}]*@)")


def _may_split(node: "Node") -> bool:
    """True when bash can turn this one source word into several argv words."""
    text = (node.text or b"").decode()
    if _QUOTED_MULTI_WORD.search(text):
        return True
    bare = _QUOTED_TEXT.sub("q", text)
    # Globs expand to file names: `?` or `[+]` can become `;` or `+` and end an
    # action early.
    if any(char in bare for char in "$`*?["):
        return True
    bare = bare.replace("{}", "")
    return "{" in bare and ("," in bare or ".." in bare)


def _find_print_arguments(args: list[str], arguments: list["Node"]) -> list["Node"]:
    spans = _find_action_ranges(args)
    # Wrappers can remove a prefix; the find operands still form a suffix of
    # the outer argv. If the AST and lexer disagree, retain the broad check.
    operands = arguments[-len(args) :]
    try:
        if len(operands) != len(args) or any(
            shlex.split((node.text or b"").decode()) != [word]
            for node, word in zip(operands, args, strict=True)
        ):
            return arguments
    except ValueError:
        return arguments
    # Wrappers repeat their own operands in diagnostics (`env -C`, `nice -n`),
    # so a secret anywhere in the stripped prefix keeps the broad check.
    if _prints_secret_expansion(arguments[: -len(operands)]):
        return arguments
    # An expanding word (`-name {x,-o,-printf,"$KEY"}`) can add actions or move
    # operands between them, so none of the spans below can be trusted.
    if any(_may_split(node) for node in operands):
        return arguments
    # Starting paths can appear in both output and diagnostics. Unclassified
    # words may also be repeated in syntax errors. Only exclude known spans,
    # then put back operands that find itself can disclose (including errors).
    covered = {index for _, start, end in spans for index in range(start, end)}
    printed = [node for index, node in enumerate(operands) if index not in covered]
    last_output = max(_find_output_positions(args), default=-1)
    for primary, start, end in spans:
        if primary in _FIND_PATTERN_PRIMARIES:
            # Which names (or how many lines) appear afterwards reveals the
            # pattern: planted files or `*a*`, `*ab*` recover it piece by piece.
            if start < last_output:
                printed.extend(operands[start:end])
        elif primary not in _FIND_EXEC_ACTIONS:
            # Numeric, identity, reference-file and regex operands can all be
            # quoted in error messages, even with no printing action.
            printed.extend(operands[start:end])
        elif primary in _FIND_PRINTING_ACTIONS:
            printed.extend(operands[start:end])
        elif primary in _FIND_EXEC_ACTIONS:
            words = args[start:end]
            action = _unwrap(words, keep_find=True)
            name = PurePosixPath(action[0]).name if action else ""
            # Wrapper operands and the command word show up in diagnostics. A
            # rewritten or still-wrapped command has no safe prefix to pick.
            head = len(words) - len(action) + 1
            if (
                words[head - 1 :] != action
                or name in _WRAPPER_NAMES
                or any(PurePosixPath(w).name in _STRICT_WRAPPERS for w in words[:head])
            ):
                head = len(words)
            if _prints_secret_expansion(operands[start : start + head]):
                return arguments
            if name in {"echo", "printf"}:
                printed.extend(operands[start:end])
            elif name == "find":
                # Preserve argv/AST alignment through wrappers and recurse into
                # every nested action, without scanning nonprinting predicates.
                printed.extend(_find_print_arguments(action[1:], operands[start:end]))
    return printed


def _find_action_command_reason(
    args: list[str], depth: int, shell: str, piped: bool
) -> str | None:
    """Check `find` actions as its grammar splits them, past data like `-name -exec`."""
    for action, start, end in _find_action_ranges(args):
        if action not in _FIND_EXEC_ACTIONS:
            continue
        command = _unwrap(args[start:end], keep_find=True)
        if command and PurePosixPath(command[0]).name == "find":
            reason = _find_action_command_reason(command[1:], depth, shell, piped)
        else:
            reason = _command_reason(command, depth, shell, piped)
        if reason:
            return reason
    return None


def _find_reason(
    arguments: list["Node"], raw_words: list[str], depth: int, shell: str, piped: bool
) -> str | None:
    """Extra `find` checks on top of the whole-command scan: they only add refusals."""
    words = _unwrap(raw_words, keep_find=True)
    if not words or PurePosixPath(words[0]).name != "find":
        return None
    if reason := _find_action_command_reason(words[1:], depth, shell, piped):
        return reason
    if _prints_secret_expansion(_find_print_arguments(words[1:], arguments)):
        return _REASON
    return None


def _plain_template(template: list[str]) -> bool:
    """True when a parallel template is one ordinary command with data inputs."""
    text = " ".join(template)
    if not re.match(r"[\w./+-]+(\s|$)", text) or re.search(r"[;&|`()\n]", text):
        return False  # a replacement, assignment or second command
    return not _names(text) & _runs_arguments()


def _parallel_may_print(words: list[str]) -> bool:
    """True when `parallel` may hand its expanded inputs to echo/printf.

    The outer shell expands `parallel echo ::: "$API_KEY"` before parallel
    runs, which the rebuilt (quoted) command line no longer shows.
    """
    for index, word in enumerate(words):
        if PurePosixPath(word).name == "parallel":
            parts = _parallel_parts(words[index + 1 :])
            if parts is not None and _plain_template(parts[1]):
                words = [word, *parts[1]]  # the inputs are only its data
            break
    names = _names(" ".join(words))
    return "parallel" in names and bool({"echo", "printf"} & names)


def _herestring_reason(node: "Node", words: list[str], depth: int) -> str | None:
    """Check shell code fed to a shell through a here-string (`bash <<< 'env'`)."""
    if not words or PurePosixPath(words[0]).name not in _SHELLS:
        return None
    shell = PurePosixPath(words[0]).name
    # Rebuild argv from the name and argument fields (node.text also carries
    # the redirect), then unwrap wrappers so `sudo bash -s <<< env` is read as
    # bash's own options rather than sudo's.
    raw: list[str] = []
    name = node.child_by_field_name("name")
    if name is not None:
        try:
            raw.extend(shlex.split((name.text or b"").decode()))
        except ValueError:
            return None
    glued = _glued_descriptors(node)
    for child in node.children_by_field_name("argument"):
        if (child.start_byte, child.end_byte) in glued:
            continue
        try:
            raw.extend(shlex.split((child.text or b"").decode()))
        except ValueError:
            return None
    unwrapped = _unwrap(raw)
    if not unwrapped or PurePosixPath(unwrapped[0]).name != shell:
        return None
    # A here-string is shell code only when stdin supplies the code. With `-c`
    # or a script operand it is ordinary stdin data, like a heredoc there.
    if not _shell_options(shell, unwrapped[1:])[2]:
        return None
    for child in node.named_children:
        if child.type != "herestring_redirect":
            continue
        for value in child.named_children:
            text = (value.text or b"").decode()
            try:
                code = " ".join(shlex.split(text))
            except ValueError:
                code = text
            if reason := credential_output_reason(code, depth + 1, shell=shell):
                return reason
    return None


def _herestring_raw_reason(node: "Node", depth: int, shell: str) -> str | None:
    """Detect here-string shell code when the parser dropped the `<<<` operator.

    Only called for a redirected_statement whose body is a shell reading stdin,
    so a real `<<<` in the statement text feeds that shell. Recover the operand
    from the raw text because tree-sitter-bash loses it after another redirect.

    Bash applies the last stdin redirection when a statement has several, so the
    operand that actually feeds the shell is the one after the LAST `<<<` outside
    a quoted word, comment or heredoc body. Using the first let
    `bash <<< : 2>&1 <<< printenv` parse as `:` with a here-string argument, so
    `printenv` never reached command position and the dump passed.
    """
    offsets = _herestring_offsets(node)
    if not offsets:
        return None
    text, idx = offsets[-1]
    operand = text[idx + 3 :].decode().strip()
    try:
        parts = shlex.split(operand)
    except ValueError:
        parts = operand.split()
    if not parts:
        return None
    return credential_output_reason(" ".join(parts), depth + 1, shell=shell)


@budgeted_reading(_BUDGET_REASON)
def credential_output_reason(
    command: str, depth: int = 0, shell: str = "bash", piped: bool = False
) -> str | None:
    """Return a static refusal reason, never matched source or variable values.

    Covers literal shell options, env/printenv, shell state dumps, sensitive
    variable expansions passed to echo/printf, nested command substitutions,
    shell -c and shell-fed heredocs. A shell taking its code from a pipe is
    refused. Does not resolve sourced files or scripts. `piped` says the whole
    command already reads a pipe.
    """
    if depth > 8 or (shell == "fish" and fish_binds_trace(command)):
        # Too deep to be a real command (refuse rather than let `bash -c` x10
        # around `env` pass), or fish tracing the bash parser cannot see.
        return _REASON
    # Already a shell runtime dependency; load lazily to preserve CLI startup.
    from ._bash_parse import _parse_bash

    # tree-sitter misreads some redirect spellings (`bash 0<<EOF`,
    # `X=1 00<<EOF bash`), so also check the script without the descriptor and
    # the assignments. Both are checked, so this can only add refusals.
    source = command.encode()
    plain = _ASSIGNMENTS_BEFORE_HEREDOC.sub(rb"\1", _STDIN_DESCRIPTOR.sub(b"", source))
    plain = re.sub(rb"\bcase\b", b"_case", plain) if shell == "fish" else plain
    if plain != source:
        if reason := credential_output_reason(plain.decode(), depth + 1, shell, piped):
            return reason
    root = _parse_bash(source)
    plain = without_sudo_assignments(root, source, _wrapper_command_index)
    if plain != source:
        # The stripped reading is an alternative parse of this same command,
        # not a deeper one: dropping a `VAR=value` operand adds no nesting, so
        # charging it to the depth budget would refuse benign `sudo A=1 sh -c`
        # chains at half the nesting the guard allows.
        if reason := credential_output_reason(plain.decode(), depth, shell, piped):
            return reason
    pending = [(root, piped)]
    # Statements whose redirect tree-sitter hoisted above the command it feeds.
    redirected: dict[tuple[int, int, str], list[Node]] = {}
    # tree-sitter Node wrappers are ephemeral, so identity is by span.
    # Commands whose own here-string was overridden by a later one: only that
    # check is skipped, never their arguments (`--rcfile "$(printenv)"` runs).
    herestring_overridden: set[tuple[int, int, str]] = set()
    while pending:
        node, piped = pending.pop()
        redirects = redirected.get((node.start_byte, node.end_byte, node.type), [])
        # A command can contain early redirects while its parent holds later
        # ones. Apply their combined source order once, not parent-first.
        if redirects and node.type not in {"command", "declaration_command"}:
            piped = _stdin_after(redirects, piped)
        if node.type == "variable_assignment":
            name = node.child_by_field_name("name")
            if name and name.text in {b"BASH_XTRACEFD", b"fish_trace"}:
                return _REASON
        if node.type in {"command", "declaration_command"}:
            node_words = _split_words(node)
            if node_words is None:
                # Not `[]`: an empty command would pass unchecked.
                return _UNSPLITTABLE_REASON
            raw_words = [*node_words, *_hoisted_words(redirects)]
            argv = node.children_by_field_name("argument") + hoisted_operands(redirects)
            if shell == "fish":
                glued = source[node.end_byte : node.end_byte + 1] == b"("
                raw_words = fish_command_words(raw_words, _ASSIGNMENT, glued)
            words = _unwrap(raw_words)
            if _trace_env_operand(raw_words):
                return _REASON
            # A later statement-level here-string overrides this command's
            # captured operand; the raw recovery below judges that one.
            span = (node.start_byte, node.end_byte, node.type)
            overridden = span in herestring_overridden
            if (
                piped
                and not overridden
                and (reason := captured_stdin_reason(node, redirects))
            ):
                return reason
            ordered_redirects = sorted(
                [*node.named_children, *redirects], key=lambda child: child.start_byte
            )
            stdin_piped = _stdin_after(ordered_redirects, piped)
            if stdin_piped and _stdin_names_command(raw_words):
                return _RUNNER_INPUT_REASON
            feeds_code = stdin_piped and _keeps_stdin(raw_words)
            # tree-sitter-bash ends the command at a csh `( list )` or a `<` in
            # a backquoted value, so csh set/@ re-read the whole statement.
            csh_args = None
            if shell in CSH_SHELLS and raw_words[:1] in (["set"], ["@"]):
                csh_args = csh_statement_args_at(source, node.start_byte)
            if csh_args and csh_args[:1] == raw_words[:1]:
                if csh_set_prints(csh_args[0], csh_args[1:]):
                    return _REASON
            elif reason := _command_reason(words, depth, shell, feeds_code):
                return reason
            # A find with several actions stays one `find` word; each action is
            # a command of its own, so `-exec echo "$API_KEY" \\; -exec true \\;`
            # still prints the value.
            actions = (
                [_unwrap(action) for action in _find_exec_commands(words[1:])]
                if words and PurePosixPath(words[0]).name == "find"
                else [words]
            )
            if any(
                action and PurePosixPath(action[0]).name in {"echo", "printf"}
                for action in actions
            ) or _parallel_may_print(raw_words):
                if _prints_secret_expansion(argv):
                    return _REASON
            if reason := _find_reason(argv, raw_words, depth, shell, feeds_code):
                return reason
            span = (node.start_byte, node.end_byte, node.type)
            if span not in herestring_overridden:
                if reason := _herestring_reason(node, words, depth):
                    return reason
        if node.type == "redirected_statement":
            body = node.child_by_field_name("body")
            body_piped = piped or (body is not None and last_command_piped(body))
            redirect_nodes = [
                c for c in node.named_children if c.type.endswith("_redirect")
            ]
            if body is not None:
                body = _last_command(body)
                redirected[(body.start_byte, body.end_byte, body.type)] = redirect_nodes
            body_words = _split_words(body) if body else []
            if body_words is None:
                # Fail closed: a body that will not split cannot be told from
                # a shell, so check the feed it reads as if it were one.
                body_words = ["bash"]
            raw_words = [*body_words, *_hoisted_words(redirect_nodes)]
            words = _unwrap(raw_words)
            if body_piped and (
                reason := captured_redirect_reason(node, raw_words, body_piped)
            ):
                return reason
            if words and PurePosixPath(words[0]).name in _SHELLS:
                child_shell = PurePosixPath(words[0]).name
                _, _, stdin_code = _shell_options(child_shell, words[1:])
                if stdin_code:
                    if reason := captured_redirect_reason(node, words, body_piped):
                        return reason
                    # A child shell only governs its own code. Reassigning the
                    # enclosing `shell` would re-check earlier siblings under
                    # the wrong shell: `zsh -c 'typeset TOKEN; bash <<EOF...'`
                    # must still apply zsh's named-value printing rule.
                    for redirect in node.named_children:
                        for child in redirect.named_children:
                            if child.type == "heredoc_body":
                                if reason := credential_output_reason(
                                    (child.text or b"").decode(),
                                    depth + 1,
                                    shell=child_shell,
                                ):
                                    return reason
                    # Several here-strings feeding one shell: bash applies the
                    # last, so an earlier operand the parser did surface is
                    # overridden and must not decide on its own. Let the raw
                    # recovery below judge the last operand instead.
                    if len(_herestring_offsets(node)) > 1 and body is not None:
                        herestring_overridden.add(
                            (body.start_byte, body.end_byte, body.type)
                        )
                    # tree-sitter-bash drops the `<<<` operator when it follows
                    # another redirect: `bash 2>&1 <<< env` parses as an ERROR
                    # plus a plain file_redirect, so the here-string never
                    # appears as a herestring_redirect node. Recover the operand
                    # from the raw statement text instead.
                    if reason := _herestring_raw_reason(node, depth, shell=child_shell):
                        return reason
        pending.extend(_child_stdin(node, piped))
    return None
