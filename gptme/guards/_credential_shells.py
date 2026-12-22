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
    # A computed name (`$n`, `(echo fish_trace)`) may resolve to fish_trace, and
    # so may a wildcard (`fish_tr*` expands to a file named `fish_trace=1`).
    # An index may be computed: `PATH[(count $PATH)]` still names PATH.
    # fish drops a backslash-newline from an unquoted word, so
    # `fish_\\<newline>trace` names fish_trace. shlex keeps the newline and
    # loses the backslash. A variable name never holds whitespace or a
    # backslash, so refuse both.
    name = word.partition("[")[0]
    return (
        any(c in name for c in "$(*?\\")
        or any(c.isspace() for c in name)
        or _may_name_trace_variable(word, "fish_trace")
    )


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
    Bare `export` lists the exported variables with values. It passes
    option-like arguments straight to `set -gx`, so an option after a name
    (`export FOO=1 -x`) lists every exported variable too: refuse any word
    that starts with `-`.
    """
    if not args:
        return True
    # An empty name (`export =-x`) is no name: fish passes the whole word on
    # to `set -gx`, which reads it as an option.
    return any(
        arg.startswith("-")
        or not (name := arg.partition("=")[0])
        or _may_name_fish_trace(name)
        for arg in args
    )


def fish_builtin_traces(name: str, args: list[str]) -> bool:
    """Whether a fish read/export/setenv call can trace or print a value."""
    if name == "read":
        return fish_read_traces(args)
    if name == "export":
        return fish_export_traces(args)
    return name == "setenv" and fish_setenv_prints(args)


def fish_setenv_prints(args: list[str]) -> bool:
    """fish's bundled `setenv` runs `env` without arguments, else sets NAME.

    A leading-dash first argument (`setenv -S API_KEY`) is not a name: recent
    fish rejects it, older fish hands it to `set -gx` as an option.
    """
    return not args or args[0].startswith("-") or _may_name_fish_trace(args[0])


# Do not require `in` immediately after this token: a computed variable name
# can contain spaces (`for fish_(echo trace) in ...`). Its opening `(` is
# enough to refuse it conservatively without parsing the substitution.
# The capture sits in a lookahead so a match consumes only `for` and its
# whitespace: an unquoted word `for` (`echo for` + newline + the real loop)
# must not swallow the keyword that follows it as its "name".
_FISH_FOR = re.compile(r"\bfor\s+(?=(\S+))")
# A quoted description can contain command separators; only unquoted ones
# end the header. Keep escapes intact for the conservative name check below.
_FISH_FUNCTION = re.compile(
    r"\bfunction\b((?:[^;\n\"'\\]|\"(?:\\.|[^\"\\])*\"|'(?:\\.|[^'\\])*'|\\.)*)"
)
_FISH_EXPORT = re.compile(r"\bexport[ \t]+")
_FISH_FUNCTION_WORD = re.compile(r"function(?![^\s;|&()'\"\\])")
# fish decodes `\xHH`, `\uHHHH`, `\UHHHHHHHH` and octal escapes in an unquoted
# word (and in any keyword made only of letters, digits, quotes and
# backslashes), but shlex does not: `fish_\x74race`, `f\x6fr`, `s\x65t`,
# `-\x61` and `--\x61rgument-names` all read differently to us than to fish.
# Rather than patch each construct, refuse any such escape outside a quoted
# string. fish decodes none of them inside quotes, so a quoted value
# (`printf 'a\x41'`) stays allowed. Over-matching only adds a refusal.
# An escaped quote or backslash outside a string is a literal in fish and must
# not open one, so consume it first.
_FISH_QUOTED = re.compile(r"\\[\"'\\]|\"(?:\\.|[^\"\\])*\"|'(?:\\.|[^'\\])*'")
_FISH_NUMERIC_ESCAPE = re.compile(r"\\[xXuU0-7]")


def _fish_single_quote_escapes_quote(text: str) -> bool:
    """A single-quoted fish string holding `\\'`: shlex ends it there, fish doesn't.

    fish keeps reading after `\\'` inside single quotes, so a name word like
    `'x\\'='` is one word to fish but splits differently under POSIX rules.
    Every word-based check then reads a different command than fish runs.
    Refuse the construct rather than model fish word splitting; a legitimate
    script almost never needs an escaped quote inside single quotes.
    """
    for m in _FISH_QUOTED.finditer(text):
        quoted = m.group(0)
        inner = quoted[1:-1]
        if quoted.startswith("'") and "\\'" in inner:
            return True
        # fish 3.4+ runs `$(...)` inside double quotes, and a literal
        # apostrophe before it would mis-pair a recursive quote scan. Any `\'`
        # in such a string is refused instead.
        if quoted.startswith('"') and "$(" in inner and "\\'" in inner:
            return True
    return False


def _strip_fish_quoted(match: re.Match[str]) -> str:
    # fish 3.4+ runs `$(...)` inside double quotes in the same process, so
    # keep such a string visible: a numeric escape in it names a command word.
    text = match.group(0)
    return text if text.startswith('"') and "$(" in text else ""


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
    if any(map(_fish_single_quote_escapes_quote, variants)):
        return True
    # An unbalanced quote leaves its text unstripped, which only adds a refusal.
    if any(
        _FISH_NUMERIC_ESCAPE.search(_FISH_QUOTED.sub(_strip_fish_quoted, text))
        for text in variants
    ):
        return True
    variants |= {re.sub(r"[\"'\\]", "", text) for text in variants}
    return any(map(_fish_binds_trace_scan, variants))


# `fish_trace=1 begin; true $API_KEY; end`: fish applies a leading `NAME=VALUE`
# to the command that follows, and tree-sitter drops it from the command words.
# Only a literal name can prefix-assign, so match the literal. A mention inside
# an argument (`echo fish_trace=1`) only adds a refusal.
_FISH_TRACE_ASSIGNMENT = re.compile(r"\bfish_trace=")


def _fish_binds_trace_scan(source: str) -> bool:
    if _FISH_TRACE_ASSIGNMENT.search(source):
        return True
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
    if _fish_export_names_computed(source):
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


def _fish_export_names_computed(source: str) -> bool:
    """Whether an `export` word starts its name with a `(` substitution.

    `export (echo fish_trace)=1`: the bash parser reads `export` as a
    declaration and drops a substitution that starts a name. `NAME=(...)` is a
    value, so only a `(` outside any earlier value's own parentheses and before
    that word's `=` counts. An earlier value may hold parentheses, even nested
    ones (`A=(echo 1)`, `A='('`, `PATH=(dirname (which python))`), so track
    depth and quotes. The command ends at an unquoted `;`, `&`, `|` or newline
    at depth zero, so a later `(date)` substitution is not read as a name.
    """
    pos = 0
    inner: list[int] = []  # `export` words found inside a substitution
    budget = 4 * len(source) + 4096  # nested exports can still rewalk the tail
    while True:
        if inner:
            i = inner.pop()
        elif m := _FISH_EXPORT.search(source, pos):
            i = pos = m.end()
        else:
            return False
        start, depth, in_value = i, 0, False
        while i < len(source):
            c = source[i]
            if c in "'\"":
                j = _skip_fish_quote(source, i)
                if depth:
                    inner.extend(mm.end() for mm in _FISH_EXPORT.finditer(source, i, j))
                i = j
                continue
            if c == "\\":
                i += 2
                continue
            if depth == 0:
                if c in ";&|\n":
                    break
                if c in " \t":
                    in_value = False
                elif c == "=":
                    in_value = True
                elif c == "(" and not in_value:
                    return True
            elif c == "e" and (mm := _FISH_EXPORT.match(source, i)):
                inner.append(mm.end())
            if c == "(":
                depth += 1
            elif c == ")":
                depth = max(0, depth - 1)
            i += 1
        # An `export` word at depth zero was already read by this walk with the
        # same state a fresh walk starts in, so a run of them is linear. One
        # inside a substitution is its own command: walk it from `inner`.
        pos = max(pos, i)
        budget -= i - start
        if budget < 0:
            return True  # fail closed on pathological nesting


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
        elif word_start and _FISH_FUNCTION_WORD.match(source, i):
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
        or any(
            _may_name_fish_trace(w)
            # A description may hold whitespace; fish_binds_trace already
            # joins continuations before it extracts the header.
            for w in words
            if not w.startswith("-") and not any(c.isspace() for c in w)
        )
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


# `$1`, `${1}`, and the head of `${1:-x}`; the modifier is read by `_substitute`.
# zsh `$argv` / `${argv[2]}` is the whole positional list, read like `$@`.
_POSITIONAL = re.compile(r"\$(?:\{([0-9]+|[@*]|argv\b)|([0-9@*]|argv\b))")
# Every variable an operand names, including one nested in a default:
# `${UNSET:-$API_KEY}` yields both names. `${NAME:+word}` is a presence check
# that prints `word`, not the value, so the braced form skips it (as
# `_prints_secret_expansion` does); a name nested in `word` still matches.
_VARIABLE = re.compile(r"\$(?:\{([A-Za-z_]\w*)(?!\w|:?\+)|([A-Za-z_]\w*))")


# A script that renumbers or rebinds its positionals: `shift; echo "$1"`,
# `set -- "$2"; echo "$1"`, `set "$2"` (any non-option word), zsh `argv=(...)`, or
# a function whose body reads the positionals of its own call (`f() { echo "$1"; }`).
# `command`, `builtin` and `eval` in front of the builtin do not hide it.
# A loop that iterates them (`for a; do echo "$a"; done`) has no reference to
# rewrite and stays unchecked. Only a command counts: `echo shift` prints a
# word, it rebinds nothing, and `set -e` only changes an option.
_REBINDS = re.compile(
    r"(?:^|[;&|({!\n]|\b(?:then|do|else|if|elif|while|until|command|builtin|eval)\s)\s*"
    r"(?:shift\b|set(?:\s+[-+][A-Za-z]+)*\s+(?:--?(?=\s|$|;)|[^\s;&|+-]))"
    r"|\bargv\s*=|\(\s*\)\s*[{(]|\bfunction\s+\w"
)


def _braced_end(script: str, i: int) -> int:
    """Index of the `}` that closes a `${` whose body starts at `i`.

    A backslash, a quoted string and a nested `${` hide their braces: in
    `${1#\\{}` and `${1:-"{"}` the `{` is text, so counting raw braces would
    run past the real `}` and swallow the commands after it. Returns
    `len(script)` when nothing closes it.
    """
    while i < len(script):
        char = script[i]
        if char == "\\":
            i += 2
        elif char == "'":
            close = script.find("'", i + 1)
            i = len(script) if close < 0 else close + 1
        elif char == '"':
            i = _quoted_end(script, i + 1)
        elif script.startswith("${", i):
            i = _braced_end(script, i + 2) + 1
        elif char == "}":
            return i
        else:
            i += 1
    return len(script)


def _quoted_end(script: str, i: int) -> int:
    """Index just after the `"` that closes a double-quoted string starting at `i`."""
    while i < len(script):
        if script[i] == "\\":
            i += 2
        elif script[i] == '"':
            return i + 1
        elif script.startswith("${", i):
            i = _braced_end(script, i + 2) + 1
        else:
            i += 1
    return len(script)


def _substitute(script: str, operands: list[str], any_operand: bool = False) -> str:
    """Put the operands in for every positional reference in `script`.

    `${1:-x}` keeps reading through its modifier: the variables named in it are
    kept too, so `${1:-$2}` and `${1:+$1}` see the operands nested in it. Only
    the names survive, never the modifier text: `${1#p}` must not become a
    `#p` comment that hides the rest of the line. `${1:+word}` only prints
    `word`, so the value itself is left out. With
    `any_operand`, every reference but `$0` stands for all the operands: a
    script that renumbers its positionals no longer reads them by position.
    """
    out: list[str] = []
    pos = 0
    while match := _POSITIONAL.search(script, pos):
        out.append(script[pos : match.start()])
        ref = match.group(1) or match.group(2)
        end, rest = match.end(), ""
        if match.group(1):  # braced: the modifier runs to the matching `}`
            end = _braced_end(script, match.end())
            rest = script[match.end() : end]
            end += 1
        if any_operand and ref != "0" or ref in {"@", "*", "argv"}:
            value = " ".join(operands[1:])
        else:
            value = operands[int(ref)] if int(ref) < len(operands) else ""
        if rest.startswith((":+", "+")):
            value = ""
        if rest:
            nested = _substitute(rest, operands, any_operand)
            names = " ".join(
                f"${{{m.group(1) or m.group(2)}}}" for m in _VARIABLE.finditer(nested)
            )
            value = f"{value} {names}"
        out.append(value)
        pos = end
    out.append(script[pos:])
    return "".join(out)


def positional_scripts(
    name: str,
    args: list[str],
    shell_options: Callable[[str, list[str]], tuple[bool, list[str], bool | None]],
) -> list[str]:
    """`sh -c 'echo "$1"' _ "$API_KEY"`: the -c script with its operands put in.

    The script is the first word `shell_options` reads as one, so an option
    value spelled like the script (`--rcfile S -c S`) cannot shift the operands.
    Each operand is reduced to the variable expansions it contains, so only a
    variable the outer shell passes in reaches the script, and literal operand
    text cannot add commands. Names go in as `${NAME}` so a suffix in the script
    (`"$1suffix"`) cannot turn the name into a different variable. The result is
    checked as well as the script, so this only adds refusals.
    """
    if name == "fish" or name in CSH_SHELLS:
        return []
    for start in range(len(args)):
        if shell_options(name, args[: start + 1])[1]:
            break
    else:
        return []
    script, words = args[start], args[start + 1 :]
    operands = [
        " ".join(f"${{{m.group(1) or m.group(2)}}}" for m in _VARIABLE.finditer(word))
        or "x"
        for word in words
    ]
    if not any("$" in operand for operand in operands):
        return []

    scripts = [_substitute(script, operands)]
    if _REBINDS.search(script):
        scripts.append(_substitute(script, operands, any_operand=True))
    return scripts
