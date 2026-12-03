"""Recognize obvious shell credential dumps without inspecting credential values.

This is a bounded policy, not a shell sandbox: dynamic command names, eval,
arbitrary programs and expansion obfuscation can bypass it. Parse command
positions so quoted documentation and ordinary heredoc data are not commands.
"""

import re
import shlex
from collections.abc import Callable
from functools import partial
from pathlib import PurePosixPath
from typing import TYPE_CHECKING

from ..codeblock import _decode_ansi_c_quote

if TYPE_CHECKING:
    from tree_sitter import Node

_SHELLS = {"bash", "sh", "dash", "zsh", "ksh"}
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
_UNPARSED_REASON = (
    "Credential output blocked: cannot tell what su/runuser/watch/parallel would "
    "run (unrecognized option or shell). Use a simpler invocation."
)


_ANY_POSITIVE_POSITIONAL = "*"  # Widened state, not a concrete argument index.


class _SecretWord(str):
    """An argv word containing a value expansion, kept intact by wrapper slices."""


def _word_source(node: "Node") -> str:
    """Convert ANSI-C quoting to a form shlex can read, including word parts."""
    if node.type in {"command_name", "concatenation"}:
        return "".join(_word_source(child) for child in node.named_children)
    source = (node.text or b"").decode(errors="replace")
    if node.type == "ansi_c_string":
        return shlex.quote(_decode_ansi_c_quote(source[2:-1]))
    return source


def _words(node: "Node", secret_positionals: frozenset[str] = frozenset()) -> list[str]:
    """Read argv without assignments or redirect operands."""
    name = node.child_by_field_name("name")
    try:
        if name is None or node.type == "declaration_command":
            return shlex.split((node.text or b"").decode(errors="replace"))
        arguments = node.children_by_field_name("argument")
        for container in (node, node.parent):
            if container is None:
                continue
            if container != node and container.child_by_field_name("body") != node:
                continue
            # Bash permits arguments after redirections. tree-sitter puts
            # those words in extra destination fields after the actual target.
            for redirect in container.children_by_field_name("redirect"):
                if redirect.type == "file_redirect":
                    arguments.extend(redirect.children_by_field_name("destination")[1:])
        words: list[str] = []
        for word in [name, *sorted(arguments, key=lambda arg: arg.start_byte)]:
            source = _word_source(word)
            parts = shlex.split(source)
            # A dynamic expression may look like several words to shlex.
            value = parts[0] if len(parts) == 1 else source
            words.append(
                _SecretWord(value)
                if _has_secret_expansion(word, secret_positionals)
                else value
            )
        return words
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
# Long options taking a separate value word; `--opt=value` is always one word
# and any other long option is a flag. Missing a value-taking option makes its
# value look like the command, so a bypass hides behind the value word.
_WRAPPER_LONG_VALUE = {
    # sudo
    "--user",
    "--group",
    "--chdir",
    "--chroot",
    "--prompt",
    "--close-from",
    "--role",
    "--type",
    "--host",
    "--other-user",
    "--command-timeout",
    # nice
    "--adjustment",
    # timeout
    "--signal",
    "--kill-after",
    # time
    "--format",
    "--output",
    # xargs
    "--arg-file",
    "--delimiter",
    "--max-args",
    "--max-procs",
    "--max-chars",
    "--max-lines",
    "--process-slot-var",
    # taskset / ionice / flock / stdbuf
    "--cpu-list",
    "--class",
    "--classdata",
    "--timeout",
    "--conflict-exit-code",
    "--input",
    "--error",
}


def _unwrap_wrapper(name: str, args: list[str]) -> list[str] | None:
    """Return the command a wrapper runs, or None if it cannot be determined."""
    value_options = _WRAPPER_VALUE_OPTIONS[name]
    no_run = _WRAPPER_NO_RUN_FLAGS.get(name, set())
    i = 0
    while i < len(args):
        arg = args[i]
        if arg == "--":
            i += 1
            break
        if not arg.startswith("-") or arg == "-":
            break
        if arg.startswith("--"):
            i += 2 if arg in _WRAPPER_LONG_VALUE else 1
            continue
        if name == "nice" and arg[1:].isdigit():
            i += 1  # legacy `nice -5 cmd`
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
    positionals = _WRAPPER_POSITIONALS.get(name, 0)
    if name == "taskset" and any(
        word == "--cpu-list"
        or word.startswith("--cpu-list=")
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
    if PurePosixPath(shell).name not in _SHELLS:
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
        # getopt accepts abbreviations; `--com` is unambiguous for both tools.
        if option.startswith("--com") and "--command".startswith(option):
            if equals:
                return value
            return args[index + 1] if index + 1 < len(args) else None
        if not arg.startswith("--") and (match := _COMMAND_STRING_FLAG.fullmatch(arg)):
            if attached := match.group(1):
                return attached
            return args[index + 1] if index + 1 < len(args) else None
        if wrapper == "flock":
            skip_value = arg in {"-w", "-E", "--timeout", "--conflict-exit-code"}
    return None


_FIND_VALUE_PRIMARIES = frozenset(
    """
    -amin -anewer -atime -Bmin -Bnewer -Btime -cmin -cnewer -ctime -f -flags
    -fls -fprint -fprint0 -fstype -gid -group -ilname -iname -inum -ipath
    -iregex -iwholename -links -lname -maxdepth -mindepth -mmin -mtime -name
    -newer -path -perm -printf -regex -samefile -size -type
    -uid -used -user -wholename -xtype
    """.split()
)


def _find_exec_commands(args: list[str]) -> list[list[str]]:
    """Return the command of every `find -exec ... ;` (or `+`) action."""
    commands: list[list[str]] = []
    index = 0
    while index < len(args):
        primary = args[index]
        if primary in _FIND_VALUE_PRIMARIES or re.fullmatch(
            r"-newer[aBcm][aBcmt]", primary
        ):
            index += 1  # The operand can itself be spelled "-exec".
        elif primary == "-fprintf":
            index += 2  # File and format.
        elif primary in {"-exec", "-execdir", "-ok", "-okdir"}:
            command: list[str] = []
            index += 1
            while index < len(args):
                if args[index] == ";" or (
                    args[index] == "+" and command and command[-1] == "{}"
                ):
                    break
                command.append(args[index])
                index += 1
            if command:
                commands.append(command)
        index += 1
    return commands


def _unwrap(words: list[str]) -> list[str]:
    """Unwrap command/builtin/exec/sudo/env and other runner prefixes."""
    while words:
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


def _shell_options(args: list[str]) -> tuple[bool, int | None, bool]:
    """Return xtrace enabled, -c script index, and whether stdin supplies code."""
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
    script = i if command_string and i < len(args) else None
    return False, script, not command_string and (stdin_mode or i == len(args))


def _command_reason(words: list[str], depth: int, shell: str) -> str | None:
    if not words:
        return None
    name, args = PurePosixPath(words[0]).name, words[1:]
    if name in _STRICT_WRAPPERS and _STRICT_WRAPPERS[name](args) is None:
        return _UNPARSED_REASON
    if name == "find":
        # `_unwrap` leaves a find with several actions intact: every action runs.
        for action in _find_exec_commands(args):
            if reason := _command_reason(_unwrap(action), depth, shell):
                return reason
        return None
    if name in {"echo", "printf"} and any(isinstance(arg, _SecretWord) for arg in args):
        return _REASON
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
        return credential_output_reason(" ".join(args), depth + 1, shell=shell)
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
        xtrace, script_index, _ = _shell_options(args)
        if xtrace:
            return _REASON
        if script_index is not None and name in _SHELLS:
            # The first word after the script is $0, followed by $1, $2, etc.
            secret_positionals = frozenset(
                str(index)
                for index, arg in enumerate(args[script_index + 1 :])
                if isinstance(arg, _SecretWord)
            )
            return credential_output_reason(
                args[script_index],
                depth + 1,
                shell=name,
                _secret_positionals=secret_positionals,
            )
    return None


def _set_may_replace_positionals(args: list[str]) -> bool:
    """Recognize option-only forms of set; treat unfamiliar forms conservatively."""
    words = iter(args)
    for word in words:
        if word in {"-o", "+o"}:
            option = next(words, "")
            if not option or _IDENTIFIER.fullmatch(option):
                continue
        elif re.fullmatch(r"[-+][abCefhmnuvx]+", word):
            continue
        return True  # An operand, '--', or options we do not model.
    return False


def _widen_secret_positionals(
    root: "Node", secret_positionals: frozenset[str]
) -> frozenset[str]:
    """Do not retain exact indexes if a shell may modify its arguments."""
    if not secret_positionals:
        return secret_positionals

    # This is a syntax walk, not a shell interpreter. Conservatively widen
    # for the whole script, including for mutations on conditional paths.
    pending = [root]
    while pending:
        node = pending.pop()
        if node.type == "command":
            words = _words(node)
            # Only builtins dispatched in this shell can change its arguments.
            while words and words[0] in {"builtin", "command"}:
                words = _unwrap_wrapper(words[0], words[1:]) or []
            if words:
                name = words[0]
                if (name == "shift" and secret_positionals - {"0"}) or (
                    name == "set" and _set_may_replace_positionals(words[1:])
                ):
                    # The builtins can change $1 onward, but leave $0 alone.
                    return secret_positionals | {_ANY_POSITIVE_POSITIONAL}
        pending.extend(node.named_children)
    return secret_positionals


def _has_secret_expansion(node: "Node", secret_positionals: frozenset[str]) -> bool:
    pending = [node]
    while pending:
        child = pending.pop()
        # Substitutions execute their own commands; the main traversal checks
        # those separately. Assignments and redirects are not printed argv.
        if child.type == "command_substitution":
            continue
        if child.type in {"variable_name", "special_variable_name"}:
            name = (child.text or b"").decode(errors="replace")
            if not (
                _SECRET_NAME.search(name)
                or name in secret_positionals
                or (
                    _ANY_POSITIVE_POSITIONAL in secret_positionals
                    and name.isdecimal()
                    and name != "0"
                )
                or (name in {"@", "*"} and secret_positionals - {"0"})
            ):
                continue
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


def _herestring_reason(node: "Node", words: list[str], depth: int) -> str | None:
    """Check shell code fed to a shell through a here-string (`bash <<< 'env'`)."""
    if not words or PurePosixPath(words[0]).name not in _SHELLS:
        return None
    shell = PurePosixPath(words[0]).name
    # A here-string is shell code only when stdin supplies the code. With `-c`
    # or a script operand it is ordinary stdin data, like a heredoc there.
    if not _shell_options(words[1:])[2]:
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


def credential_output_reason(
    command: str,
    depth: int = 0,
    shell: str = "bash",
    *,
    _secret_positionals: frozenset[str] = frozenset(),
) -> str | None:
    """Return a static refusal reason, never matched source or variable values.

    Covers literal shell options, env/printenv, shell state dumps, sensitive
    variable expansions passed to echo/printf, nested command substitutions,
    shell -c and shell-fed heredocs. Does not resolve sourced files or scripts.
    """
    if depth > 8:
        # Nesting this deep is not a real command: refuse rather than let
        # `bash -c` x10 around `env` pass unchecked.
        return _REASON
    # Already a shell runtime dependency; load lazily to preserve CLI startup.
    from ..tools.shell import _parse_bash

    root = _parse_bash(command.encode(errors="surrogateescape"))
    _secret_positionals = _widen_secret_positionals(root, _secret_positionals)
    pending = [root]
    # tree-sitter Node wrappers are ephemeral, so identity is by span.
    # Commands whose own here-string was overridden by a later one: only that
    # check is skipped, never their arguments (`--rcfile "$(printenv)"` runs).
    herestring_overridden: set[tuple[int, int, str]] = set()
    while pending:
        node = pending.pop()
        if node.type == "variable_assignment":
            name = node.child_by_field_name("name")
            if name and name.text == b"BASH_XTRACEFD":
                return _REASON
        if node.type in {"command", "declaration_command"}:
            raw_words = _words(node, _secret_positionals)
            # env assignments are words rather than variable_assignment nodes.
            if raw_words and PurePosixPath(raw_words[0]).name == "env":
                if any(arg.startswith("BASH_XTRACEFD=") for arg in raw_words[1:]):
                    return _REASON
            words = _unwrap(raw_words)
            if reason := _command_reason(words, depth, shell):
                return reason
            if any(
                isinstance(arg, _SecretWord) for arg in raw_words[1:]
            ) and _parallel_may_print(raw_words):
                return _REASON
            span = (node.start_byte, node.end_byte, node.type)
            if span not in herestring_overridden:
                if reason := _herestring_reason(node, words, depth):
                    return reason
        if node.type == "redirected_statement":
            body = node.child_by_field_name("body")
            words = _unwrap(_words(body, _secret_positionals)) if body else []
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
        pending.extend(node.named_children)
    return None
