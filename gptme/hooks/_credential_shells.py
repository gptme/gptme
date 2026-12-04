"""csh/tcsh and fish rules for the credential-output guard.

These shells spell tracing and variable dumps differently from bash: fish's
`set -gx NAME value` only exports, while its bare `set --export` dumps the
environment; tcsh prints it with a bare `setenv`. `_credential_output` calls
these for code it already knows runs under one of them.
"""

import re
from collections.abc import Callable

CSH_SHELLS = frozenset({"csh", "tcsh"})


def csh_options(
    args: list[str], is_stdin_operand: Callable[[str], bool]
) -> tuple[bool, list[str], bool | None]:
    """Return tracing, `-c` scripts, and whether stdin supplies code.

    Follows tcsh's own argument loop (sh.c): options are read from every
    leading word that starts with `-`, including words after the `-c` string
    (`tcsh -c CMD -x`). `-c`, `-i`, `-s` and `-t` stop the first remaining
    operand from naming a script: without `-c` the commands then come from
    stdin (`echo env | tcsh -i x`). `-x`/`-X` echo each command after
    substitution, which prints variable values. An unknown letter makes the
    shell exit, and is reported as an unparseable (None) stdin decision.
    """
    if args[:1] in [["--help"], ["--version"]]:
        return False, [], False
    scripts: list[str] = []
    xtrace = nofile = False
    i = 0
    while i < len(args) and args[i].startswith("-"):
        letters = args[i][1:]
        i += 1
        for letter in letters:
            if letter == "c":
                if i == len(args):
                    return xtrace, scripts, False  # tcsh exits at once
                scripts.append(args[i])
                i += 1
                nofile = True
            elif letter in "ist":
                nofile = True
            elif letter in "xX":
                xtrace = True
            elif letter not in "bdefFlmnqvV":
                return False, [], None
        if "b" in letters:
            break  # -b ends option processing
    if xtrace:
        return True, [], False
    reads_stdin = not scripts and (
        nofile or i >= len(args) or is_stdin_operand(args[i])
    )
    return False, scripts, reads_stdin


# fish `set` options (`+:LSUaefghlnpqux`) and their long spellings.
_FISH_SET_LONG = {
    "--append": "a",
    "--prepend": "p",
    "--erase": "e",
    "--query": "q",
    "--show": "S",
    "--long": "L",
    "--local": "l",
    "--function": "f",
    "--global": "g",
    "--universal": "U",
    "--export": "x",
    "--unexport": "u",
    "--names": "n",
    "--path": "",
    "--unpath": "",
    "--help": "h",
}


def fish_set_prints(args: list[str], plain_name: Callable[[str], bool]) -> bool:
    """True when fish `set` may print values or turn on tracing.

    Scope and export flags select variables; they do not trace. Without a
    name `set` lists the selected variables with their values (`set --export`
    is `env`), and `-S`/`--show` prints the values it names unless each is a
    ``plain_name``. Naming `fish_trace` traces expanded commands.
    """
    flags: set[str] = set()
    i = 0
    while i < len(args):
        arg = args[i]
        if arg == "--":
            i += 1
            break
        if not arg.startswith("-") or arg == "-":
            break
        i += 1
        if arg.startswith("--"):
            matches = [o for o in _FISH_SET_LONG if o.startswith(arg)]
            if arg in _FISH_SET_LONG:
                matches = [arg]
            if len(matches) != 1:
                return True  # unknown or ambiguous: cannot tell what prints
            flags.add(_FISH_SET_LONG[matches[0]])
        elif set(arg[1:]) <= set("LSUaefghlnpqux"):
            flags.update(arg[1:])
        else:
            return True
    names = args[i:]
    if flags & {"e", "q", "h"}:
        return False
    if "S" in flags:
        return not names or not all(map(plain_name, names))
    if not names:
        return "n" not in flags
    return _may_name_fish_trace(names[0])


def _may_name_fish_trace(word: str) -> bool:
    # A computed name (`$n`, `(echo fish_trace)`) may resolve to fish_trace.
    # An index may be computed: `PATH[(count $PATH)]` still names PATH.
    name = word.partition("[")[0]
    return "$" in name or "(" in name or _may_name_trace_variable(word, "fish_trace")


def _may_name_trace_variable(word: str, variable: str) -> bool:
    # shlex preserves brace expressions but loses their quoting. Do not try
    # to emulate shell expansion: an ambiguous assignment name may trace.
    return "{" in word or word.partition("[")[0] == variable


def fish_read_traces(args: list[str]) -> bool:
    """`read` can also enable fish_trace, including with multiple names."""
    value_options = {
        "--delimiter",
        "--nchars",
        "--prompt",
        "--prompt-str",
        "--right-prompt",
        "--command",
    }
    i = 0
    while i < len(args):
        arg = args[i]
        if arg == "--":
            i += 1
            break
        if not arg.startswith("-") or arg == "-":
            break
        i += 1
        if arg.startswith("--"):
            option, equals, _ = arg.partition("=")
            if option in value_options and not equals:
                i += 1
        else:
            for j, letter in enumerate(arg[1:], 2):
                if letter in "dnpPRc":
                    if j == len(arg):
                        i += 1
                    break
    return any(map(_may_name_fish_trace, args[i:]))


# fish keywords that run the command following them (`or not env`).
_FISH_PREFIXES = frozenset("! and begin else if not or while".split())


def fish_command_words(
    words: list[str], assignment: re.Pattern[str], glued: bool
) -> list[str]:
    """Drop fish keywords, and then assignments, before the command they run.

    The bash parser ends a command at a substitution glued to a word
    (`set -g fish_(echo trace) 1`). ``glued`` marks that cut on the last word
    of a `set` or `read`, so the name stays recognisably computed.
    """
    i = 0
    while i < len(words) and words[i] in _FISH_PREFIXES:
        i += 1
    while i and i < len(words) and assignment.match(words[i]):
        i += 1
    words = words[i:]
    if glued and {"set", "read"} & set(words[:-1]):
        words[-1] += "("
    return words


def csh_set_prints(name: str, args: list[str]) -> bool:
    """True for csh/tcsh `set`/`setenv` that list values or set `echo`.

    Bare `set` (or `set -r`) and bare `setenv` list variables with values;
    `set echo` echoes each command after substitution.
    """
    if name == "setenv":
        return not args
    if name == "@":
        # Arithmetic assignment also creates echo; ++/-- need no equals sign.
        return not args or _may_name_trace_variable(
            args[0].rstrip("+-").partition("=")[0], "echo"
        )
    words = args[:]
    while words and words[0] in {"-r", "-f", "-l"}:
        words.pop(0)
    if not words:
        return True
    i = 0
    while i < len(words):
        variable = words[i].partition("=")[0]
        if _may_name_trace_variable(variable, "echo"):
            return True
        # `name = value` consumes a separate value, but `name= value`
        # assigns an empty string and then starts another assignment.
        if i + 1 < len(words) and words[i + 1] == "=":
            i += 3
        else:
            i += 1
    return False
