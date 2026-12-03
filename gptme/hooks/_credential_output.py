"""Recognize obvious shell credential dumps without inspecting credential values.

This is a bounded policy, not a shell sandbox: dynamic command names, eval,
arbitrary programs and expansion obfuscation can bypass it. Parse command
positions so quoted documentation and ordinary heredoc data are not commands.
"""

import posixpath
import re
import shlex
from collections.abc import Callable
from functools import cache, partial
from pathlib import PurePosixPath
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from tree_sitter import Node

# Shells whose options `_shell_options` models. su and runuser accept only these
# as a place to run a checked `-c` script (`fish --command`, `yash --cmdline`).
_PARSED_SHELLS = {"bash", "sh", "dash", "zsh", "ksh"}
_SHELLS = _PARSED_SHELLS | {
    "ash",
    "rbash",
    "mksh",
    "yash",
    "posh",
    "csh",
    "tcsh",
    "fish",
}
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
_REASON = "Credential output blocked: shell tracing or variable-value dump."
_UNKNOWN_OPTION_REASON = (
    "Credential output blocked: cannot tell what a command runner would run "
    "(unknown or ambiguous long option). Spell the option out."
)
_UNPARSED_REASON = (
    "Credential output blocked: cannot tell what su/runuser/watch/parallel would "
    "run (unrecognized option or shell). Use a simpler invocation."
)
_STDIN_SHELL_REASON = (
    "Credential output blocked: a shell reading its commands from a pipe runs "
    "code that cannot be checked. Pass the command with -c or use a script file."
)
# Spellings of "the file this process already has on stdin".
_PROC = r"/proc/(?:self|thread-self|\d+)(?:/task/\d+)?"
_STDIN_PATH = re.compile(rf"(?:{_PROC}/root)*(?:/dev/stdin|/dev/fd/0|{_PROC}/fd/0)")

# Runners with no option table here. A shell among their arguments that would
# read stdin is refused. Remote and container runners (ssh, docker) are not
# listed.
_OPAQUE_RUNNERS = frozenset(
    "chronic chroot fakeroot ltrace nsenter numactl prlimit setpriv strace "
    "systemd-run unbuffer unshare".split()
)


_REDIRECT_WORDS = frozenset(
    {"<<<", "<<", "<<-", "<", ">", ">>", "<>", ">|", "&>", "&>>", ">&", "<&"}
)


# An explicit stdin descriptor on a redirect (`0<<EOF`, `00<<<x`, `00< f`).
_STDIN_DESCRIPTOR = re.compile(rb"(?<![^\s;|&()])0+(?=<)")
# `{fd}<&0` opens a new descriptor, never stdin, but parses as an argument.
_VARIABLE_DESCRIPTOR = re.compile(
    r"(?<![^\s;|&()])\{[A-Za-z_]\w*\}(?:<&|>&|<>|>>|<(?![<(])|>(?!\())[ \t]*[^\s;|&()<>]+"
)
# Assignments before a heredoc that precedes its command (`X=1 <<EOF bash`). Looser
# about values than `_LEADING_PREFIX` (`X=${A:-${B}}`), so both are tried.
_ASSIGNMENTS_BEFORE_HEREDOC = re.compile(
    r"((?:^|[;|&({\n]|\b(?:then|do|else)\b)[ \t]*)"
    r"(?:[A-Za-z_]\w*\+?="
    r"(?:'[^']*'|\"[^\"]*\"|\$\([^()]*\)|[^\s;|&()<>'\"])*[ \t]+)+"
    r"(?=<<)"
)
# Assignments and redirections written before their command (`X=1 <<EOF bash`,
# `a[0]=1 < /dev/stdin bash`, `time {fd}<&0 bash`): tree-sitter reads the command
# as part of the redirect. Each shell word alternative starts differently, so
# the repetition cannot backtrack exponentially.
_WORD_PART = (
    r"(?:'[^']*'|\$'(?:\\[\s\S]|[^'\\])*'|\"(?:\\[\s\S]|[^\"\\])*\""
    r"|\$\(\((?:[^()]|\([^()]*\))*\)\)|\$\([^()]*\)|\$\{[^{}]*\}"
    r"|\$(?![({'])|`[^`]*`|\\[\s\S]|[^\s;|&()<>'\"`$\\])"
)
_PREFIX_ASSIGNMENT = rf"[A-Za-z_]\w*(?:\[[^\]\n]*\])?\+?={_WORD_PART}*"
_REDIRECT = (
    r"(?:\{[A-Za-z_]\w*\}|\d+)?(?:<<<|<<-?|<&|>&|<>|>>|>\||&>>?|<(?!\()|>(?!\())"
    rf"[ \t]*{_WORD_PART}+"
)
_COMMAND_START = (
    r"(?:^|[;\n]|(?<!>)\||(?<![<>])&(?!>)|\(|\{(?=\s)"
    r"|\b(?:then|do|else|if|elif|while|until)\b)[ \t]*"
)
_LEADING_PREFIX = re.compile(
    rf"(?P<start>{_COMMAND_START})"
    r"(?:(?:!|time(?:[ \t]+-p)?)[ \t]+)*"
    rf"(?P<prefix>(?:(?:{_PREFIX_ASSIGNMENT}|{_REDIRECT})[ \t]+)+)"
    # A number touching a redirect is its descriptor (`bash 2>&1`), not a word.
    rf"(?P<command>(?!#){_WORD_PART}+(?:[ \t]+(?!#|[0-9]+[<>]){_WORD_PART}+)*)"
)
_PREFIX_ITEM = re.compile(rf"(?P<assignment>{_PREFIX_ASSIGNMENT})|{_REDIRECT}")


def _move_prefix(match: re.Match[str]) -> str:
    """`X=1 <&0 bash -s` as `bash -s <&0`, which the parser reads correctly."""
    redirects = [
        item[0]
        for item in _PREFIX_ITEM.finditer(match["prefix"])
        if not item["assignment"]
    ]
    if not redirects:
        return match[0]  # plain assignments parse correctly
    return match["start"] + " ".join([match["command"], *redirects])


def _command_words_only(words: list[str]) -> list[str]:
    """Drop redirection operators and their operands from a command's words.

    `_words` shlex-splits the whole node, so `bash <<< :` yields `["bash",
    "<<<", ":"]` and the here-string operand looks like a script operand. A
    shell only reads stdin when nothing after its options is a script, so the
    redirect tokens must not count as one.
    """
    for index, word in enumerate(words):
        if word in _REDIRECT_WORDS:
            return words[:index]
    return words


def _glued_descriptors(node: "Node") -> list[tuple[int, int]]:
    """Spans of descriptors that tree-sitter parsed as arguments.

    `bash 0< f` gives `bash` an argument `0`, which would look like a script
    (and `env 0< f` like a command). The shell runs `bash` with no argument.
    """
    numbers = [c for c in node.children if c.type == "number"]
    if not numbers:
        return []
    root = node
    while root.parent is not None:
        root = root.parent
    source = root.text or b""
    return [
        (c.start_byte, c.end_byte)
        for c in numbers
        if source[c.end_byte - root.start_byte : c.end_byte - root.start_byte + 1]
        in {b"<", b">"}
    ]


def _is_stdin_path(path: str) -> bool:
    """True for any lexical spelling of stdin (`/dev//stdin`, `/dev/./fd/0`)."""
    # Remove dot/empty components before recognizing the symlink, but preserve
    # `..`: collapsing it before `/dev/fd` would change the kernel's meaning.
    absolute = path.startswith("/")
    path = ("/" if absolute else "") + "/".join(
        part for part in path.split("/") if part not in {"", "."}
    )
    if not path.startswith(("/", "../")):
        return False
    # `/dev/fd` links to `/proc/self/fd`, which matters for a `..` after it.
    path = re.sub(r"^/+dev/+fd(?=/)", "/proc/self/fd", path)
    # Enough `../` reaches the root from any working directory.
    path = re.sub(r"^(?:\.\./+)+", "/", path)
    return bool(_STDIN_PATH.fullmatch(posixpath.normpath("/" + path.lstrip("/"))))


# Expansions and globs: the shell decides at run time which file this names.
_DYNAMIC_PATH = re.compile(r"[$`*?\[{]")


def _words(node: "Node") -> list[str]:
    """Read literal argv after leading assignment nodes, preserving quoted args."""
    text = node.text or b""
    # Last first, so earlier offsets stay valid.
    for start, end in reversed(_glued_descriptors(node)):
        text = text[: start - node.start_byte] + text[end - node.start_byte :]
    name = node.child_by_field_name("name")
    if name is not None:
        text = text[name.start_byte - node.start_byte :]
    try:
        return shlex.split(text.decode())
    except ValueError:
        return []


# Wrappers that run their operand as a command. Each maps option words that
# take a separate value; any other option word is a flag. Options that make the
# wrapper not run its operand (``command -v``, ``sudo -l``) stop the unwrap.
# su, runuser, watch and parallel are parsed strictly instead (see below).
_WRAPPER_VALUE_OPTIONS: dict[str, set[str]] = {
    "command": set(),
    "builtin": set(),
    "exec": {"-a"},
    "sudo": {"-C", "-D", "-g", "-h", "-p", "-R", "-r", "-T", "-t", "-U", "-u"},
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
    "doas": {"-u", "-C"},
    "busybox": set(),
}
# Positional words a wrapper takes before the command (`chrt 10 cmd`,
# `taskset 0x1 cmd`, `flock lockfile cmd`).
_WRAPPER_POSITIONALS = {"chrt": 1, "taskset": 1, "flock": 1}
# Wrappers whose `-c`/`--command` operand is a shell command string
# (`script -qc env /dev/null`, `flock -c env lock`). They unwrap to
# `sh -c STRING` so the nested-shell check covers the string.
_STRING_WRAPPERS = {"script", "flock"}
# `sudo -k`/`-K` only clear cached credentials; they still run a following
# command, so they are flags rather than no-run options. With no command the
# unwrap yields nothing and `sudo -k` stays allowed.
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
    "busybox": _long_table("list list-full install"),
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
        "pid batch deadline ext fifo idle other rr reset-on-fork all-tasks max verbose",
        "sched-runtime sched-period sched-deadline",
    ),
    "ionice": _long_table("ignore", "class classdata pid pgid uid"),
    # `--cpu-list` is followed by the list, which the unwrap skips as its value.
    "taskset": _long_table("all-tasks pid", "cpu-list"),
    "flock": _long_table(
        "shared exclusive unlock nonblock nonblocking nb close command no-fork verbose "
        "fcntl",
        "timeout wait conflict-exit-code start length",
    ),
}


def _long_option(name: str, word: str) -> tuple[str, bool] | None:
    """Resolve `--opt[=value]` the way getopt_long does.

    Returns the full option name and whether it consumes the next word, or None
    for an unknown or ambiguous option.
    """
    flags, values = _WRAPPER_LONG_OPTIONS[name]
    option, equals, _ = word.partition("=")
    if option not in flags | values:
        matches = sorted(
            (known for known in flags | values if known.startswith(option)), key=len
        )
        # Aliases that extend each other (`--nonblock`, `--nonblocking`) agree.
        if not matches or not all(known.startswith(matches[0]) for known in matches):
            return None
        option = matches[0]
    return option, option in values and not equals


# `_wrapper_command_index` result for an option it cannot resolve.
_UNKNOWN_OPTION = -1


def _wrapper_command_index(name: str, args: list[str]) -> int | None:
    """Index of the first word after a wrapper's options.

    None means the options stop the wrapper from running a command;
    `_UNKNOWN_OPTION` means the command cannot be located.
    """
    value_options = _WRAPPER_VALUE_OPTIONS[name]
    no_run = _WRAPPER_NO_RUN_FLAGS.get(name, set())
    i = 0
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
    if PurePosixPath(shell).name not in _PARSED_SHELLS:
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
    from ..tools.shell import _parse_bash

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
            words = _words(node)  # skips leading shell assignments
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


def _unwrap(
    words: list[str], until: Callable[[list[str]], bool] | None = None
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


def _captures_stdin(text: str) -> bool:
    """Find stdin-reading cats in substitution bodies using the shell parser.

    Separators and non-stdin redirects do not stop a capture reading its pipe.
    Reuse the main walk's redirect policy rather than a second textual grammar.
    """
    from ..tools.shell import _parse_bash

    pending = [(_parse_bash(text.encode()), True, False)]
    while pending:
        node, piped, captured = pending.pop()
        if node.type in {"command_substitution", "process_substitution"}:
            if node.children[0].type == ">(":
                continue  # Its output is not captured as code.
            captured = True
            # Bash's `$(<file)` shortcut has a redirect but no cat command.
            if not any(c.type == "command" for c in node.named_children):
                for redirect in node.named_children:
                    if redirect.type == "file_redirect":
                        target = redirect.child_by_field_name("destination")
                        if target is not None and _is_stdin_operand(_unquoted(target)):
                            return True
        if node.type == "redirected_statement":
            piped = _stdin_after(list(node.named_children), piped)
        if captured and node.type == "command":
            name = node.child_by_field_name("name")
            if name is not None:
                piped = _stdin_after(list(node.named_children), piped)
                glued = _glued_descriptors(node)
                args = [
                    _unquoted(c)
                    for c in node.children_by_field_name("argument")
                    if (c.start_byte, c.end_byte) not in glued
                ]
                words = _unwrap([_unquoted(name), *args])
                if not words or PurePosixPath(words[0]).name != "cat":
                    pending.extend(
                        (c, fed, captured) for c, fed in _child_stdin(node, piped)
                    )
                    continue
                args = words[1:]
                files = []
                options = True
                for arg in args:
                    if options and arg == "--":
                        options = False
                    elif options and arg.startswith("-") and arg != "-":
                        continue
                    else:
                        files.append(arg)
                if any(_is_stdin_operand(f) for f in files) or (
                    piped and (not files or "-" in files)
                ):
                    return True
        pending.extend((c, fed, captured) for c, fed in _child_stdin(node, piped))
    return False


def _shell_options(args: list[str]) -> tuple[bool, str | None, bool]:
    """Return xtrace enabled, -c script, and whether stdin supplies shell code."""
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
                return True, None, False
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
                return True, None, False
        if arg.startswith("-"):
            if "x" in letters:
                return True, None, False
            command_string |= "c" in letters
        if "s" in letters:
            stdin_mode = arg.startswith("-")
        i += 1 + consumed
    script = args[i] if command_string and i < len(args) else None
    # `i` passes the end when `-o` has no name (`set -o`).
    reads_stdin = stdin_mode or i >= len(args) or _is_stdin_operand(args[i])
    return False, script, not command_string and reads_stdin


def _runs_stdin_as_code(words: list[str]) -> bool:
    """True when the unwrapped command starts a shell that takes code from stdin."""
    name, args = PurePosixPath(words[0]).name, words[1:]
    if args in [["--help"], ["--version"]]:
        return False
    if name in _SHELLS:
        return _shell_options(args)[2]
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
    # A pipe saved on another descriptor can come back (`3<&0 </dev/null <&3`).
    saved = piped or any(
        c.type == "process_substitution" for r in redirects for c in r.named_children
    )
    for redirect in redirects:
        descriptor = next(
            (c.text for c in redirect.children if c.type == "file_descriptor"), None
        )
        if descriptor is not None and descriptor.strip(b"0"):
            continue
        if redirect.type in {"heredoc_redirect", "herestring_redirect"}:
            piped = False
        elif redirect.type == "file_redirect" and any(
            c.type == "<&" for c in redirect.children
        ):
            targets = [
                c for c in redirect.named_children if c.type != "file_descriptor"
            ]
            target_fd = _unquoted(targets[-1]).removesuffix("-") if targets else ""
            if target_fd.isdecimal() and target_fd != "0":
                piped = saved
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


_SIMPLE_COMMANDS = frozenset(
    {
        "command",
        "declaration_command",
        "unset_command",
        "variable_assignment",
        "variable_assignments",
    }
)


def _last_command(node: "Node") -> "Node":
    """The command a redirect hoisted over a pipeline or list really belongs to."""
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


def _runs_captured_stdin(words: list[str]) -> bool:
    """True when stdin is captured and run: `eval "$(cat)"`, `. <(cat)`, `$(cat)`.

    Variable indirection (`read c; eval "$c"`) is dynamic code, which this
    bounded policy does not follow.
    """
    if words[0] == "eval":  # joins and re-parses, so captured text anywhere runs
        return _captures_stdin(" ".join(words[1:]))
    if PurePosixPath(words[0]).name in _SHELLS:
        _, script, _ = _shell_options(words[1:])
        if script is not None and script.startswith(("$(", "`")):
            # Inspect before another shlex pass loses newlines inside captures.
            return _captures_stdin(script)
    if words[0] in {"source", "."}:
        words = words[1:]
    text = " ".join(words)
    return text.startswith(("$(", "<(", "`")) and _captures_stdin(text)


def _opaque_runner_shell(words: list[str]) -> bool:
    """True when an unparsed runner is handed a shell that would read stdin."""
    if PurePosixPath(words[0]).name not in _OPAQUE_RUNNERS:
        return False
    return any(
        PurePosixPath(word).name in _SHELLS and _runs_stdin_as_code(words[index:])
        for index, word in enumerate(words)
        if index
    )


def _stdin_code_shell(words: list[str], depth: int, shell: str) -> str | None:
    """The shell dialect that would run this command's stdin as code, if any.

    Covers more than shells: `sudo -s`, `script`, `bash -c bash`.
    """
    command = _unwrap(words)
    if not command:
        return None
    if _command_reason(command, depth, shell, piped=True) != _STDIN_SHELL_REASON:
        return None
    name = PurePosixPath(command[0]).name
    return name if name in _SHELLS and _runs_stdin_as_code(command) else "zsh"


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
    if piped and (
        _runs_stdin_as_code(words)
        or _runs_captured_stdin(words)
        or _opaque_runner_shell(words)
    ):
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
    if name == "set" and shell == "fish":
        # Named `set -x` exports; without names the same flags list values.
        return None if any(not arg.startswith("-") for arg in args) else _REASON
    if name == "set" or name in _SHELLS:
        xtrace, script, _ = _shell_options(args)
        if xtrace:
            return _REASON
        if script and name in _SHELLS:
            return credential_output_reason(script, depth + 1, shell=name, piped=piped)
    return None


def _prints_secret_expansion(node: "Node") -> bool:
    pending = list(node.children_by_field_name("argument"))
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


def _herestring_reason(node: "Node", depth: int) -> str | None:
    """Check shell code fed to a shell through a here-string (`bash <<< 'env'`)."""
    # Rebuild argv from the name and argument fields (node.text also carries
    # the redirect), so `sudo bash -s <<< env` is read as bash's own options.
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
    # A here-string is shell code only when stdin supplies the code. With `-c`
    # or a script operand it is ordinary stdin data, like a heredoc there.
    shell = _stdin_code_shell(raw, depth, "bash")
    if shell is None:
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


_QUOTED_WORD_NODES = frozenset(
    {"heredoc_body", "comment", "string", "raw_string", "ansi_c_string"}
)


def _herestring_offsets(node: "Node") -> list[tuple[bytes, int]]:
    """Return (text, offset) for every `<<<` that is real redirect syntax.

    A `<<<` inside a comment, a heredoc body or a quoted word is not redirect
    syntax: `bash <<'EOF'\\n# <<< bash -x\\nEOF` runs only a comment, and in
    `bash --rcfile 'a<<<b' 2>&1 <<< env` the first `<<<` is part of a quoted
    argument, not the operator that feeds `env`.
    """
    text = node.text or b""
    excluded: list[tuple[int, int]] = []
    pending = list(node.named_children)
    while pending:
        child = pending.pop()
        # Any quoted-word node can contain a literal `<<<` that is not the
        # redirect operator: `string`/`raw_string` (`"…"`, `'…'`) and
        # `ansi_c_string` (`$'…'`). Missing the ANSI-C spelling let
        # `bash --rcfile $'a<<<b' 2>&1 <<< printenv` hide the real operator.
        # Match the node types explicitly: a substring test also matches
        # `herestring_redirect`, which hid the first real operator in
        # `bash <<< printenv 2>&1 <<< 'echo MARKER'`.
        if child.type in _QUOTED_WORD_NODES:
            excluded.append(
                (child.start_byte - node.start_byte, child.end_byte - node.start_byte)
            )
        pending.extend(child.named_children)
    offsets: list[tuple[bytes, int]] = []
    search_from = 0
    while True:
        index = text.find(b"<<<", search_from)
        if index < 0:
            return offsets
        if not any(start <= index < end for start, end in excluded):
            offsets.append((text, index))
        search_from = index + 3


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


def _fed_code_reason(node: "Node", body: "Node", depth: int, shell: str) -> str | None:
    """Check heredocs and here-strings on a statement whose stdin is run as code.

    `body` may be any command or compound statement: `sudo -s <<EOF`,
    `{ bash; } <<EOF`.
    """
    heredocs = [
        child
        for redirect in node.named_children
        if redirect.type == "heredoc_redirect"
        for child in redirect.named_children
        if child.type == "heredoc_body"
    ]
    fed = [(child.text or b"").decode() for child in heredocs]
    # Read here-strings from the text: the parser drops `<<<` after `{ …; }`.
    for source, index in _herestring_offsets(node):
        if index >= body.end_byte - node.start_byte:
            operand = source[index + 3 :].decode().strip()
            try:
                fed.append(" ".join(shlex.split(operand)))
            except ValueError:
                fed.append(operand)
    if not fed:
        return None
    text = (body.text or b"").decode()
    # This is the same body the main walk checks, not another shell layer.
    # Use the per-call cache directly: depth zero must not clear it mid-walk.
    if _checked(text, depth, shell, True) != _STDIN_SHELL_REASON:
        return None
    words = _unwrap(_command_words_only(_words(body)))
    name = PurePosixPath(words[0]).name if words else ""
    # Only a direct stdin-reading shell establishes the payload's dialect.
    # A group or `bash -c zsh` may hand stdin to zsh: use its conservative
    # named-value rule rather than assume the intermediate runner consumes it.
    child_shell = name if name in _SHELLS and _runs_stdin_as_code(words) else "zsh"
    for code in fed:
        if reason := credential_output_reason(code, depth + 1, shell=child_shell):
            return reason
    return None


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
    if depth:
        return _checked(command, depth, shell, piped)
    try:
        return _checked(command, depth, shell, piped)
    finally:
        _checked.cache_clear()  # commands can hold secrets: keep none


# Nested groups reach the same text along many paths (`{ { :; } <<<a; } <<<a`);
# without the cache the number of parses grows exponentially.
@cache
def _checked(command: str, depth: int, shell: str, piped: bool) -> str | None:
    if depth > 8:
        # Nesting this deep is not a real command: refuse rather than let
        # `bash -c` x10 around `env` pass unchecked.
        return _REASON
    # Already a shell runtime dependency; load lazily to preserve CLI startup.
    from ..tools.shell import _parse_bash

    # tree-sitter misreads some redirect spellings (`bash 0<<EOF`,
    # `X=1 00<<EOF bash`), so also check the script without the descriptor, and
    # then with prefixes moved behind their command. Every spelling is checked,
    # so this can only add refusals.
    source = command.encode()
    plain = _STDIN_DESCRIPTOR.sub(b"", source).decode()
    spellings = [plain, _ASSIGNMENTS_BEFORE_HEREDOC.sub(r"\1", plain)]
    if plain == command:
        spellings.append(
            _LEADING_PREFIX.sub(_move_prefix, _VARIABLE_DESCRIPTOR.sub("", plain))
        )
    for spelling in dict.fromkeys(spellings):
        if spelling == command:
            continue
        if reason := credential_output_reason(spelling, depth + 1, shell, piped):
            return reason
    root = _parse_bash(source)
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
        # A simple command expands its words before applying its redirections,
        # so substitutions in them may still read the outer stdin.
        outer = piped and node.type in _SIMPLE_COMMANDS
        # A command can contain early redirects while its parent holds later
        # ones. Apply their combined source order once, not parent-first.
        if redirects and node.type not in {"command", "declaration_command"}:
            piped = _stdin_after(redirects, piped)
        if redirects and outer:
            # Words after a redirect parse as part of it.
            pending.extend((redirect, True) for redirect in redirects)
        if node.type == "variable_assignment":
            name = node.child_by_field_name("name")
            if name and name.text == b"BASH_XTRACEFD":
                return _REASON
        if node.type in {"command", "declaration_command"}:
            raw_words = _command_words_only(_words(node))
            # env assignments are words rather than variable_assignment nodes.
            if raw_words and PurePosixPath(raw_words[0]).name == "env":
                if any(arg.startswith("BASH_XTRACEFD=") for arg in raw_words[1:]):
                    return _REASON
            words = _unwrap(raw_words)
            ordered_redirects = sorted(
                [*node.named_children, *redirects], key=lambda child: child.start_byte
            )
            feeds_code = _stdin_after(ordered_redirects, piped) and _keeps_stdin(
                raw_words
            )
            if outer and words and _runs_captured_stdin(words):
                return _STDIN_SHELL_REASON
            if reason := _command_reason(words, depth, shell, feeds_code):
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
                if _prints_secret_expansion(node):
                    return _REASON
            span = (node.start_byte, node.end_byte, node.type)
            if span not in herestring_overridden:
                if reason := _herestring_reason(node, depth):
                    return reason
        if node.type == "redirected_statement":
            body = node.child_by_field_name("body")
            if body is not None:
                body = _last_command(body)
                redirected[(body.start_byte, body.end_byte, body.type)] = [
                    c for c in node.named_children if c.type.endswith("_redirect")
                ]
            if body is not None:
                if reason := _fed_code_reason(node, body, depth, shell):
                    return reason
            words = _unwrap(_command_words_only(_words(body))) if body else []
            if words and PurePosixPath(words[0]).name in _SHELLS:
                _, _, stdin_code = _shell_options(words[1:])
                if stdin_code:
                    # A child shell only governs its own code. Reassigning the
                    # enclosing `shell` would re-check earlier siblings under
                    # the wrong shell: `zsh -c 'typeset TOKEN; bash <<EOF...'`
                    # must still apply zsh's named-value printing rule.
                    child_shell = PurePosixPath(words[0]).name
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
        pending.extend(_child_stdin(node, piped or outer))
    return None
