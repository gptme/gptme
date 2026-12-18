"""csh/tcsh and fish rules for the credential-output guard.

These shells spell tracing and variable dumps differently from bash: fish's
`set -gx NAME value` only exports, while its bare `set --export` dumps the
environment; tcsh prints it with a bare `setenv`. `_credential_output` calls
these for code it already knows runs under one of them.
"""

import re
import shlex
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


def fish_export_traces(args: list[str]) -> bool:
    """fish's bundled `export` function (`set -gx`) can name `fish_trace`.

    `export NAME=VALUE` splits at the first `=`; only the name matters. A
    computed word may expand to `fish_trace=1`, so it counts as a name too.
    Bare `export` lists the exported variables with values.
    """
    if not args:
        return True
    return any(_may_name_fish_trace(arg.partition("=")[0]) for arg in args)


def fish_setenv_prints(args: list[str]) -> bool:
    """fish's bundled `setenv` runs `env` without arguments, else sets NAME."""
    return not args or _may_name_fish_trace(args[0])


# Do not require `in` immediately after this token: a computed variable name
# can contain spaces (`for fish_(echo trace) in ...`). Its opening `(` is
# enough to refuse it conservatively without parsing the substitution.
_FISH_FOR = re.compile(r"\bfor\s+(\S+)")
# A quoted description can contain command separators; only unquoted ones
# end the header. Keep escapes intact for the conservative name check below.
_FISH_FUNCTION = re.compile(
    r"\bfunction\b((?:[^;\n\"'\\]|\"(?:\\.|[^\"\\])*\"|'(?:\\.|[^'\\])*'|\\.)*)"
)
# `export (echo fish_trace)=1`: the bash parser reads `export` as a
# declaration and drops a substitution that starts a name. `NAME=(...)` is a
# value, so a name part (no `=`) must precede the `(`.
# Stay on one command: `[ \t]` (not `\s`) keeps the match from crossing a
# newline, and `&|` end it at `&&`/`||`/`|`, so a later `(date)` substitution
# is not read as part of the name.
_FISH_EXPORT_COMPUTED = re.compile(
    r"\bexport[ \t]+(?:[^\s;()&|]+[ \t]+)*[^\s=;()&|]*\("
)
# fish decodes `\xHH`, `\uHHHH`, `\UHHHHHHHH` and octal escapes in an
# unquoted word, but shlex does not (`fish_\x74race` reads as `fish_x74race`).
# A name word holding one may spell `fish_trace`; refuse it for every command
# that binds a name. Over-matching a value only adds a refusal.
_FISH_ESCAPED_NAME = re.compile(
    r"\b(?:set|setenv|export|read)(?:[ \t]+-\S*)*[ \t]+[^\s;|&-][^\s;|&]*\\[xXuU0-7]"
)


def fish_binds_trace(source: str) -> bool:
    """True for fish forms the bash parser cannot read that may start tracing.

    A `for` variable or `function -a` argument binds a name the way `set` does
    (`for fish_trace in 1; ...; end`, `function f -a fish_trace; ...; end; f
    1`), and `export` followed by a computed name is lost by the parser. Scan
    the text: a mention inside an argument only adds a refusal.

    The scan is a regex, not a fish parser, so it fails closed over variants:
    fish unquotes keywords (`'for'`, `f\\or`, `"function"`), and a quote inside
    a comment (`# function "`) must not swallow a later header. Each variant
    can only add a refusal.
    """
    # fish removes a backslash-newline continuation: it can join two halves
    # of a word (`func\<newline>tion`) or separate words (`-a \<newline>name`).
    # Scan both readings; each can only add a refusal.
    variants = set()
    for joiner in ("", " "):
        joined = re.sub(r"\\\n", joiner, source)
        variants |= {joined, re.sub(r"#[^\n]*", "", joined)}
    variants |= {re.sub(r"[\"'\\]", "", text) for text in variants}
    return any(map(_fish_binds_trace_scan, variants))


def _fish_binds_trace_scan(source: str) -> bool:
    for match in _FISH_FOR.finditer(source):
        raw_name = match.group(1)
        # Unlike command words, these regex captures still contain quotes.
        # fish also decodes escapes (e.g. fish_\x74race); shlex does not.
        if "\\" in raw_name:
            return True
        try:
            names = shlex.split(raw_name)
        except ValueError:
            # An unbalanced quote means the capture ran into surrounding
            # text (`echo "ready for launch"` captures `launch"`). Judge the
            # name without its quotes; the quote-stripped variant covers the rest.
            names = [re.sub(r"[\"']", "", raw_name)]
        if any(map(_may_name_fish_trace, names)):
            return True
    if _FISH_EXPORT_COMPUTED.search(source) or _FISH_ESCAPED_NAME.search(source):
        return True
    headers = [m.group(1) for m in _FISH_FUNCTION.finditer(source)]
    headers += _fish_function_headers(source)
    return any(map(_fish_header_binds_trace, headers))


def _skip_fish_quote(source: str, i: int) -> int:
    """Index after the quoted string opening at ``source[i]`` (or the end)."""
    quote = source[i]
    i += 1
    while i < len(source) and source[i] != quote:
        i += 2 if source[i] == "\\" else 1
    return i + 1


def _fish_function_headers(source: str) -> list[str]:
    """Headers of unquoted `function` words, tracking quotes and comments.

    The regex above can pair a stray quote in an earlier string
    (`echo "function's"`) with a later one and swallow the real header. This
    walk keeps quote state, so a `function` word in a string or comment is
    skipped and the header ends at the first unquoted `;` or newline.
    """
    headers: list[str] = []
    i = 0
    word_start = True
    while i < len(source):
        c = source[i]
        if c == "\\":
            i += 2
            word_start = False
        elif c in "'\"":
            i = _skip_fish_quote(source, i)
            word_start = False
        elif c == "#" and word_start:
            end = source.find("\n", i)
            i = len(source) if end < 0 else end
        elif c.isspace() or c in ";|&()":
            i += 1
            word_start = True
        elif word_start and re.match(r"function(?![^\s;|&()'\"\\])", source[i:]):
            j = i = i + len("function")
            while j < len(source) and source[j] not in ";\n":
                if source[j] in "'\"":
                    j = _skip_fish_quote(source, j)
                else:
                    j += 2 if source[j] == "\\" else 1
            headers.append(source[i : min(j, len(source))])
            i = j
            word_start = True
        else:
            i += 1
            word_start = False
    return headers


def _fish_header_binds_trace(header: str) -> bool:
    try:
        words = shlex.split(header)
    except ValueError:
        words = header.split()
    # Normalize attached option arguments before checking the binding.
    # fish accepts both `--argument-names=NAME` (also abbreviated) and
    # `-aNAME`; otherwise the name stays hidden in an option token.
    normalized: list[str] = []
    for word in words:
        option, equals, value = word.partition("=")
        if (
            equals
            and option.startswith("--")
            and len(option) > 2
            and "--argument-names".startswith(option)
        ):
            normalized.extend([option, value])
        elif word.startswith("-") and not word.startswith("--") and "a" in word[1:-1]:
            # Short flags cluster (`-Safish_trace` is `-S -a fish_trace`):
            # everything after the first `a` is its attached argument.
            head, _, rest = word.partition("a")
            normalized.extend([head + "a", rest])
        else:
            normalized.append(word)
    words = normalized
    # `-a` and its long spelling take every following word as a name;
    # short flags may be combined (`-da`) and long ones abbreviated.
    names_arguments = any(
        (
            word.startswith("--")
            and len(word) > 2
            and "--argument-names".startswith(word)
        )
        or (not word.startswith("--") and word.startswith("-") and "a" in word)
        for word in words
    )
    return names_arguments and (
        "\\" in header
        or any(_may_name_fish_trace(w) for w in words if not w.startswith("-"))
    )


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
    if glued and {"set", "read", "export", "setenv"} & set(words[:-1]):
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
