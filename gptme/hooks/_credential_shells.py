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


# Words that leave a csh `@` expression waiting for another operand. File
# inquiries (`-e FILE`) are matched separately.
_CSH_EXPR_PREFIX = frozenset("( ! ~ -".split())
# File inquiries that take a filename: the single-letter tests (`-e`, `-f`)
# and the permission test, which tcsh spells `-Pmode`, `-Pmode:` and `-P:`.
# (`-A:`, `-M:`, `-C:`, `-U:` and `-G:` are rejected by tcsh 6.24, so they
# never reach a later assignment.)
_CSH_FILE_TEST = re.compile(r"-[A-Za-z]+|-P[0-7]*:?")
_CSH_EXPR_BINARY = frozenset(
    "+ - * / % << >> < > <= >= == != =~ !~ & ^ | && ||".split()
)
# A `@` target: the name, an optional index, then the operator and maybe a
# glued value (`x=1`, `x[2]++`, `echo+=1`).
_CSH_LET_TARGET = re.compile(r"([^-+*/%^|&<>=!~\[]*)(\[[^\]]*\])?(.*)", re.DOTALL)


_UNESCAPED_BACKQUOTE = re.compile(r"(?<!\\)`")


def _csh_join_backquotes(words: list[str]) -> list[str]:
    """Merge the words of one backquoted command into a single word.

    shlex splits `` `ls $dir` `` into `` `ls `` and `` $dir` ``; the second would
    read as a `$`-computed target. A backquote with no closing partner is left
    alone, so a quoted lone backquote cannot hide the words after it.
    """
    joined: list[str] = []
    i = 0
    while i < len(words):
        count = len(_UNESCAPED_BACKQUOTE.findall(words[i]))
        end = i
        while count % 2 and end + 1 < len(words):
            end += 1
            count += len(_UNESCAPED_BACKQUOTE.findall(words[end]))
        if count % 2:
            end = i
        joined.append(" ".join(words[i : end + 1]))
        i = end + 1
    return joined


def _csh_may_name_echo(name: str) -> bool:
    # A computed name (`set $x`, `@ $x = 1`) may resolve to echo; a computed
    # index (`set list[$i] = 1`) still names the array.
    return "$" in name.partition("[")[0] or _may_name_trace_variable(name, "echo")


def _csh_expr_prefix(word: str) -> bool:
    # A prefix operator or file inquiry (`-e`, `-P22`) leaves the operand owed.
    return word in _CSH_EXPR_PREFIX or bool(_CSH_FILE_TEST.fullmatch(word))


def csh_let_targets(args: list[str]) -> list[str]:
    """Return every variable a csh/tcsh `@` assigns.

    `@` (sh.set.c dolet) loops: after each assignment's expression, the next
    unconsumed word starts another assignment (`@ x = 1 echo = 1`). An
    expression ends at a word that cannot continue it, so a word is a target
    when it follows a completed operand rather than an operator.
    """
    targets: list[str] = []
    state = "target"
    in_command = False
    for word in _csh_join_backquotes(args):
        # `{ command }` is one operand (its exit status): tcsh skips to the
        # FIRST `}` word, without nesting (sh.exp.c exp6).
        if in_command:
            if word == "}":
                in_command = False
                state = "after_operand"
            continue
        if state == "operand" and word == "{":
            in_command = True
            continue
        if state == "after_operand":
            if word in _CSH_EXPR_BINARY:
                state = "operand"
                continue
            if word == ")":
                continue
            state = "target"
        if state == "operand":
            if _csh_expr_prefix(word):
                continue
            state = "after_operand"
            continue
        if state == "target":
            match = _CSH_LET_TARGET.fullmatch(word)
            assert match  # the pattern matches any string
            targets.append(match.group(1))
            rest = match.group(3)
            if not rest:
                state = "operator"
                continue
        else:  # operator
            rest = word
        if rest.startswith(("++", "--")):
            state = "target"
            continue
        # `=`, `+=`, ... either alone or with the value glued on. dolet puts a
        # glued value back as the first expression word, so a glued prefix
        # operator (`x=-e /etc`, `x=! 0`, `x={ true }`) still needs an operand.
        value = rest.partition("=")[2]
        if value == "{":
            in_command = True
        elif value and not _csh_expr_prefix(value):
            state = "after_operand"
            continue
        state = "operand"
    return targets


def csh_set_prints(name: str, args: list[str]) -> bool:
    """True for csh/tcsh `set`/`setenv`/`@` that list values or set `echo`.

    Bare `set` (or `set -r`), bare `setenv` and bare `@` list variables with
    values; `set echo` echoes each command after substitution. `setenv` only
    sets an environment variable, never the `echo` shell variable. A computed
    target (`set $x`) is refused: it is not resolved statically. A backquoted
    target (`set` with a backquoted `echo echo`) is not handled: tcsh 6.24 and
    bsd-csh both reject it with "Variable name must begin with a letter".
    """
    if name == "setenv":
        return not args
    if name == "@":
        return not args or any(map(_csh_may_name_echo, csh_let_targets(args)))
    words = _csh_join_backquotes(args)
    while words and words[0] in {"-r", "-f", "-l"}:
        words.pop(0)
    if not words:
        return True
    i = 0
    while i < len(words):
        variable = words[i].partition("=")[0]
        if _csh_may_name_echo(variable):
            return True
        # `name = value` consumes a separate value, but `name= value`
        # assigns an empty string and then starts another assignment. Either
        # spelling takes a `( list )` value up to its closing parenthesis.
        empty = words[i].endswith("=")
        i += 1
        spaced = not empty and words[i : i + 1] == ["="]
        i += spaced
        if (empty or spaced) and words[i : i + 1] == ["("]:
            while i < len(words) and words[i] != ")":
                i += 1
            i += 1
        elif spaced:
            i += 1
    return False


_CSH_OPERATOR = re.compile(r"[;&|<>\n]+=?")


def csh_statement_args(text: str) -> list[str] | None:
    """Split one csh statement from the start of ``text`` into its words.

    See `_csh_split`; None for an unclosed quote.
    """
    return _csh_split(text)[0]


def csh_statement_args_at(source: bytes, start: int) -> list[str] | None:
    """`csh_statement_args` for the statement at ``source[start:]``.

    Decodes a growing window instead of the whole tail: a script of many
    `set` lines would otherwise re-decode the rest of itself once per line.
    """
    size = 4096
    while True:
        end = start + size
        words, closed = _csh_split(source[start:end].decode(errors="replace"))
        # A statement that ends inside the window ends the same way with more
        # text after it; one that reaches the window edge may not have ended.
        if closed or end >= len(source):
            return words
        size *= 4


def _csh_split(text: str) -> tuple[list[str] | None, bool]:
    """Split one csh statement from the start of ``text`` into its words.

    The bool says whether a separator or comment ended it, rather than the end
    of ``text``.

    The bash parser reads a csh list value as a subshell and ends the command
    at `(`, hiding later assignments (`set x = (a b) echo`). This tokenizes
    up to the first statement separator outside parentheses instead, keeping
    `(`, `)` and the operators between them as words: inside parentheses csh
    keeps `<`, `&&` and even `;` (`@ a = ( $i < 3 && $j )`), as tcsh 6.24 and
    bsd-csh both do. Quotes are removed, but quoted or escaped parentheses keep
    a backslash so a scalar value cannot become a list delimiter. Backquotes
    are kept; a word-initial `#` starts a comment. None for an unclosed quote.
    """
    words: list[str] = []
    # Pieces of the current word, joined in flush(): `str +=` in a closure is
    # quadratic on a long value.
    word: list[str] | None = None
    depth = 0
    quote = ""
    closed = False
    # A redirect outside parentheses takes only its filename (`set x = (a)
    # > /dev/null echo` still sets echo): drop the next word, keep the rest.
    redirect = False

    def flush() -> None:
        nonlocal word, redirect
        if word is not None:
            if not redirect:
                words.append("".join(word))
            redirect = False
            word = None

    i = 0
    while i < len(text):
        char = text[i]
        i += 1
        if quote:
            if char != quote or char == "`":
                # A quoted backquote stays inside its one word; escape it so the
                # first pass's pairing of backquotes across words ignores it.
                escape = char in "()" or (char == "`" and quote != "`")
                word = word or []
                if escape:
                    word.append("\\")
                word.append(char)
            if char == quote:
                quote = ""
        elif char == "\\" and text[i : i + 1] == "\n":
            # A backslash-newline is a blank, not part of a word.
            i += 1
            flush()
        elif char == "\\":
            escaped = text[i : i + 1]
            word = word or []
            if escaped in ("(", ")", "`"):
                word.append("\\")
            word.append(escaped)
            i += 1
        elif char == "#" and word is None:
            # A comment (`set x = 1 # echo`) ends the statement in tcsh -c too.
            closed = True
            break
        elif char in "'\"`":
            quote = char
            word = word or []
            if char == "`":
                word.append("`")
        elif char == "<" and word is not None and word[-1:] == ["$"]:
            # `$<` reads a line from stdin; it is a word, not a redirect, also
            # glued to a name (`set x=$<`).
            word.append(char)
        elif char in " \t\r" or char in "()" or char in ";&|<>\n":
            flush()
            if char in "()":
                depth = max(depth + (1 if char == "(" else -1), 0)
                words.append(char)
            elif char not in " \t\r":
                operator = _CSH_OPERATOR.match(text, i - 1)
                assert operator  # it matches at least `char`
                i = operator.end()
                if depth:
                    words.append(operator.group())
                elif char in "<>":
                    # `>!` and `>>&!` override noclobber; `!` is not a word.
                    i += text[i : i + 1] == "!"
                    redirect = True
                else:
                    return words, True
        else:
            word = word or []
            word.append(char)
    if quote:
        return None, False
    flush()
    return words, closed
