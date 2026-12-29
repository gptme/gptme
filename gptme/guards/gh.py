"""Rule for gh text arguments that shell quoting mangles.

Ported from gptme-contrib's ``gh-body-quoting-guard.py``. A gh command is denied
when a word would be expanded by the shell, when it uses syntax the strict
tokenizer does not model, when gh runs behind a wrapper, or when a text flag has
no value. Single-quoted text and ``--body-file`` stay allowed, and so is a command
whose gh calls all only read, however it is written. Reasons never echo the
command, since it may carry sensitive text.
"""

from __future__ import annotations

import re

from .shell import (
    WRAPPERS,
    Word,
    simple_commands,
    split_pipelines,
    strip_wrappers,
    tokenize,
)

# A standalone ``gh`` word, not part of a longer name (``ghost``, ``gh-cli``).
GH_MARKER = re.compile(r"(?<![\w.\-])gh(?![\w.\-])")
_ASSIGNMENT_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*=")


_TEXT_FLAG_RE = re.compile(r"--(?:body|comment|title|notes)(?![\w-])")


def _has_unquoted_dollar_quote(command: str) -> bool:
    """True if ``$'`` or ``$"`` opens a word outside any quotes.

    Those forms (ANSI-C and locale quoting) can spell a command name, as in
    ``$'\\x67\\x68'``. A ``$`` that ends a quoted regex such as ``'passed$'``
    sits inside quotes and is not evidence.
    """
    quote = ""
    i = 0
    while i < len(command):
        ch = command[i]
        if quote == "'":
            quote = "" if ch == "'" else quote
        elif ch == "\\":
            i += 1
        elif quote == '"':
            quote = "" if ch == '"' else quote
        elif ch in "'\"":
            quote = ch
        elif ch == "#" and (i == 0 or command[i - 1] in " \t\n;&|()"):
            # A comment: its quotes are text, and bash ignores it.
            end = command.find("\n", i)
            if end < 0:
                break
            i = end
        elif ch == "$" and command[i + 1 : i + 2] in ("'", '"'):
            return True
        i += 1
    return False


def _computed_command_with_text_flag(command: str) -> bool:
    """True if a text flag is passed to a command whose name is substituted.

    Flags that only appear in data (a heredoc, a commit message) or on a
    command with a literal name say nothing about gh.
    """
    tokens = tokenize(command)
    if tokens is None:
        return _TEXT_FLAG_RE.search(command) is not None
    for argv in simple_commands(tokens):
        args = strip_wrappers(argv)
        if args and ("$" in args[0] or "`" in args[0]):
            if any(
                _TEXT_FLAG_RE.match(arg) for arg in args[1:]
            ) or _has_unquoted_dollar_quote(command):
                return True
    return False


def _could_mention_gh(command: str) -> bool:
    # Conservative relevance screen: fragments can spell the executable as
    # g"h", g''h or g\\h. This is not shell decoding; false positives are
    # intentional when the tokenizer cannot classify the actual command.
    # ANSI-C and locale quotes can encode the executable's characters, but
    # their presence in an argument (or a regex ending in $ before a quote)
    # is not gh evidence. The computed-command check below inspects the head.
    # Unsupported substitutions can also construct the executable itself.
    # A gh-style long text flag is sufficient relevance evidence in that case;
    # refuse rather than interpret nested programs to recover their output.
    # Short flags alone are not evidence: -n/-f/-t/-b/-F are common on unrelated
    # commands, including commands with redirections and substitutions.
    if _computed_command_with_text_flag(command):
        return True
    normalized = command.replace("\\\n", "").translate(str.maketrans("", "", "'\"\\"))
    return GH_MARKER.search(normalized) is not None


_TEXT_LONG = frozenset({"--body", "--comment", "--title", "--notes"})
_TEXT_SHORT = frozenset({"-b", "-t", "-n"})
_API_FIELD_LONG = frozenset({"--field", "--raw-field"})
_API_FIELD_SHORT = frozenset({"-f", "-F"})
_API_TEXT_KEYS = frozenset({"body", "title", "message"})
# Values of these long options are data, not another option to interpret.
_VALUE_LONG = frozenset(
    {
        "--template", "--json", "--jq", "--repo", "--body-file", "--description",
        "--label", "--add-label", "--remove-label", "--assignee", "--add-assignee",
        "--remove-assignee", "--reviewer", "--add-reviewer", "--remove-reviewer",
        "--milestone", "--project", "--add-project", "--remove-project", "--base",
        "--head", "--state", "--search", "--limit", "--author", "--app",
        "--mention", "--target", "--homepage", "--add-topic", "--remove-topic",
        "--visibility", "--default-branch", "--notes-file", "--notes-start-tag",
        "--discussion-category", "--reason", "--duplicate-of", "--subject",
        "--match-head-commit", "--author-email", "--branch", "--commit",
        "--workflow", "--event", "--status", "--user", "--hostname", "--method",
        "--header", "--input", "--preview", "--cache",
    }
)  # fmt: skip

# Short spellings that consume a value, per ``gh <command> <subcommand>``. Kept
# per subcommand because several shorts are booleans elsewhere: ``gh pr create
# -m`` is --milestone (value), while ``gh pr merge -m`` is --merge (boolean), so
# a blanket short-option set would swallow the word after a boolean flag.
_VALUE_SHORT: dict[tuple[str, str], frozenset[str]] = {
    ("pr", "create"): frozenset({"-F", "-a", "-B", "-H", "-l", "-m", "-p", "-r", "-T"}),
    ("pr", "edit"): frozenset({"-F", "-a", "-B", "-H", "-l", "-m", "-p", "-r", "-T"}),
    ("pr", "list"): frozenset({"-A", "-B", "-H", "-L", "-S", "-a", "-l", "-m", "-p", "-r", "-s"}),
    ("pr", "comment"): frozenset({"-F"}),
    ("pr", "review"): frozenset({"-F"}),
    ("issue", "create"): frozenset({"-F", "-a", "-l", "-m", "-p", "-T"}),
    ("issue", "edit"): frozenset({"-F", "-a", "-l", "-m", "-p", "-T"}),
    ("issue", "comment"): frozenset({"-F"}),
    ("issue", "list"): frozenset({"-A", "-L", "-S", "-a", "-l", "-m", "-p", "-s"}),
    ("release", "create"): frozenset({"-F", "-n", "-T"}),
    ("release", "edit"): frozenset({"-F", "-n", "-T"}),
}  # fmt: skip

# Programs and shell keywords that run their arguments as a command: every
# wrapper the tokenizer can see through, plus shells and shell keywords.
_TRANSPARENT = frozenset(WRAPPERS) | frozenset(
    {
        "sh", "bash", "zsh", "dash", "ksh",
        "if", "then", "elif", "else", "while", "until", "do", "for", "case",
        "select", "function", "coproc", "!", "{", "}", "[[",
    },
)  # fmt: skip

UNSUPPORTED_REASON = (
    "Blocked: this gh command uses shell syntax the guard cannot verify "
    "(substitution, variable or glob expansion, grouping, redirection, or "
    "unbalanced quoting). Pass the text as a single-quoted literal, or write "
    "it to a file and use --body-file FILE."
)
MALFORMED_REASON = (
    "Blocked: a gh text flag (--body, --title, --notes, -b, -t, -n) or a gh api "
    "text field (body, title, message) is missing its value. Give it a value, "
    "or use --body-file FILE."
)
WRAPPER_REASON = (
    "Blocked: gh runs behind a wrapper, assignment or keyword the guard does not "
    "interpret. Run gh as its own command, with its text as a single-quoted "
    "literal or a --body-file FILE."
)

# gh calls that only read. They carry no text to GitHub, so shell expansion,
# loops and wrappers around them cannot mangle a post. ``gh`` must be followed
# directly by one of these; any other spelling gets the strict check.
_READ_ONLY_CALL = re.compile(
    r"[ \t]+(?:(?:-R|--repo)[ \t=][^\s;&|()]+[ \t]+)?"
    r"(?:(?:pr|issue|run|release|repo|workflow|label|cache)[ \t]+"
    r"(?:view|list|checks|diff|status|watch|download)|auth[ \t]+status"
    r"|search[ \t]+(?:code|commits|issues|prs|repos)|(?P<api>api))(?![\w-])"
)
_API_METHOD = re.compile(r"(?<!\S)(?:-[A-Za-z]*X|--method)[\s=]*(?!GET(?!\w))[^\s=]")
_API_INPUT = re.compile(r"(?<!\S)--input(?![\w-])")
# A request field: ``-f key=value``, a computed one (``-f "$FIELD"``), or a text
# key without its value.
_API_FIELD = re.compile(
    r"(?<!\S)(?:-[A-Za-z]*[fF]|--field|--raw-field)[\s=]*"
    r"(?:[\w\[\].-]+=|[$`]|(?:body|title|message)(?!\w)|$)"
)
# Words of a post, whatever program they are given to: ``$GH pr comment`` next to
# a visible read does not look like gh.
_POST_WORDS = re.compile(
    r"(?<![\w-])(?:pr|issue|release|discussion)[ \t]+"
    r"(?:comment|create|edit|review|close|reopen|merge)(?![\w-])"
    r"|(?<!\S)(?:-[A-Za-z]*[fF]|--field|--raw-field)[\s=]*(?:body|title|message)="
)
_API_READ_VALUE_OPTIONS = frozenset(
    {
        "-H", "-X", "-f", "-F", "-p", "-q", "-t", "--cache", "--field", "--header",
        "--hostname", "--jq", "--method", "--preview", "--raw-field", "--template",
    }
)  # fmt: skip
# gh commands that can send text or key material to GitHub: a program named by an
# expansion and followed by one of them is treated as gh. Commands that only read
# or send no text stay out, because most share their name with a subcommand of
# other tools (`$UV run pytest`, `$PIP cache purge`, `$CLOUD auth login`).
_GH_OBJECTS = frozenset(
    {
        "agent-task",
        "agent-tasks",
        "api",
        "codespace",
        "cs",
        "discussion",
        "gpg-key",
        "ssh-key",
        "secret",
        "variable",
        "gist",
        "issue",
        "label",
        "pr",
        "project",
        "release",
        "repo",
        "workflow",
    }
)
_SUBSTITUTION = re.compile(r"\$\([^()]*\)")
_LEADING_ASSIGNMENT = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*=")
_SHELL_KEYWORDS = frozenset(
    {
        "if",
        "then",
        "else",
        "elif",
        "fi",
        "do",
        "done",
        "while",
        "until",
        "for",
        "in",
        "case",
        "esac",
        "time",
        "!",
        "{",
        "}",
    }
)
_COMMAND_WRAPPERS = frozenset(
    {
        "ash",
        "bash",
        "builtin",
        "chrt",
        "command",
        "csh",
        "dash",
        "doas",
        "env",
        "eval",
        "exec",
        "find",
        "fish",
        "flock",
        "ionice",
        "ksh",
        "nice",
        "nohup",
        "parallel",
        "runuser",
        "script",
        "setsid",
        "sh",
        "ssh",
        "stdbuf",
        "su",
        "sudo",
        "taskset",
        "tcsh",
        "timeout",
        "watch",
        "xargs",
        "zsh",
    }
)


def _may_compute_gh(text: str) -> bool:
    """Whether a program named by an expansion gets the arguments of gh.

    ``$GH pr $VERB``, ``g$()h -R o/r issue ...``. The visible calls say nothing
    about such a one, so a read next to it must not vouch for it.
    """
    # Do not erase a computed invocation when collapsing its substitution.
    if re.search(r"\$\([ \t\n]*[$`]", text):
        return True
    for _ in range(3):  # innermost first, for nested substitutions
        text = _SUBSTITUTION.sub("$", text)
    for segment in re.split(r"[\n;|&()]", text):
        computed = option = False  # only options since a computed word
        saw_head = False
        for word in segment.split():
            word = word.lstrip("`")  # starts a program, like `$(`
            base = word.rsplit("/", 1)[-1]
            if base == "gh":
                break  # a visible call, which _only_reads judges itself
            if not saw_head:
                if word in _SHELL_KEYWORDS or _LEADING_ASSIGNMENT.match(word):
                    continue
                saw_head = True
                if (
                    "$" not in word
                    and "`" not in word
                    and "{" not in word
                    and base not in _COMMAND_WRAPPERS
                ):
                    break  # plain non-wrapper program; its args cannot be gh
            if computed and (word in _GH_OBJECTS or ("{" in word and "}" in word)):
                return True
            if "$" in word or "`" in word:
                if computed:
                    # The object/subcommand can be computed too; a visible read
                    # cannot vouch for a second invocation we cannot identify.
                    return True
                computed, option = True, False
            elif word.startswith("-"):
                option = True
            elif option:
                option = False  # its value
            else:
                computed = False
    return False


def _may_hide_api_flags(command: str) -> bool:
    """Whether an argument of a ``gh api`` call is only an expansion.

    ``gh api URL $ARGS`` posts if ``$ARGS`` holds ``-f body=...``. A computed
    endpoint can also hold options: its quoting is lost by this tokenizer, so
    leave it to the ordinary parser. An option's value is not read as flags.
    """
    tokens = tokenize(command)
    if tokens is None:
        return True
    for argv in simple_commands(tokens):
        value = api = False
        for i, word in enumerate(argv):
            if not api:
                api = word == "api" and "gh" in [w.rsplit("/", 1)[-1] for w in argv[:i]]
                # A quoted script: `bash -c 'gh api ...'`. A substitution reads
                # as itself, and its command is already in the list.
                if re.search(r"gh\s+api", word) and word not in (tokenize(word) or []):
                    if _may_hide_api_flags(word):
                        return True
            elif value:
                # An unquoted value can word-split into additional API flags.
                # This tokenizer does not retain quoting; defer dynamic values.
                if "$" in word or "`" in word:
                    return True
                value = False
            elif word.startswith("-"):
                value = word in _API_READ_VALUE_OPTIONS
            elif "$" in word or "`" in word:
                return True
    return False


# `gh api "repos/o/r/commits/$SHA/check-runs"` where a program can stand. The
# words before gh are the ones that leave its arguments alone. A variable takes
# its whole name (`(?!\w)`): read in more than one way, a few of them hang the hook.
_QUOTED_ENDPOINT_CALL = re.compile(
    r"[ \t]*(?:(?:if|then|elif|else|while|until|do|!|\{|time)[ \t]+"
    r"|timeout[ \t]+\d+[smh]?[ \t]+|[A-Za-z_]\w*=[\w./:-]*[ \t]+)*"
    r"gh[ \t]+api[ \t]+(?:(?:--paginate|--slurp|--silent|--include|-i"
    r"|--allow-escape-sequences|(?:-H|--header)[ \t]+(?:\"[\w /.:;+-]+\"|'[\w /.:;+-]+'))[ \t]+)*"
    r"(\"[A-Za-z/](?:[\w/.?=&%:,+~{}<>-]|\$[A-Za-z_]\w*(?!\w)|\$\d|\$\{[A-Za-z_]\w*\})*\")"
    r"(?=[\s;|&)]|$)"
)
_CASE_WORD = re.compile(r"(?<![\w./~-])case(?=\s)")


def _settle_quoted_endpoints(command: str) -> str:
    """*command* with the variables of double-quoted ``gh api`` endpoints removed.

    Inside double quotes a variable cannot split, and after a literal first
    letter it cannot start an option, so such an endpoint is always one plain
    argument. Quotes are followed from the start of the command; syntax that
    this does not follow leaves the command as it is, which is the strict answer.
    """
    if re.search(r"\w\\\n\w", command):  # a keyword can span two lines
        return command
    out: list[str] = []
    quoted = [False]  # one entry per open `(`; True inside double quotes
    i, starts = 0, True  # whether a program can start here
    while i < len(command):
        char = command[i]
        if not quoted[-1] and starts:
            call = _QUOTED_ENDPOINT_CALL.match(command, i)
            if call:
                out.append(command[i : call.start(1)])
                out.append(call[1].replace("$", "x"))
                i, starts = call.end(), False
                continue
        step = 1
        if char == "\\":
            step, starts = 2, False
        elif char == "`" or (
            char == "$" and re.match(r"\$\{(?!\w+\})", command[i : i + 80])
        ):
            return command
        elif char == '"':
            quoted[-1], starts = not quoted[-1], False
        elif command.startswith("$(", i):
            quoted.append(False)
            step, starts = 2, True
        elif quoted[-1]:
            pass
        elif char == "'":
            end = command.find("'", i + 1)
            if end < 0 or command[i - 1 : i] == "$":
                return command
            step, starts = end + 1 - i, False
        elif (
            command.startswith("<<", i)
            or (char == "#" and (i == 0 or command[i - 1] in " \t\n;|&()"))
            or _CASE_WORD.match(command, i)
        ):
            return command
        elif char == "(":
            quoted.append(False)
            starts = True
        elif char == ")":
            if len(quoted) == 1:
                return command
            quoted.pop()
            starts = False
        else:
            starts = char in ";|&\n"
        out.append(command[i : i + step])
        i += step
    return "".join(out) if quoted == [False] else command


def _only_reads(command: str) -> bool:
    """True when every gh call in *command* is visibly a read.

    Works on raw text so that it also covers syntax the tokenizer rejects. The
    API checks look at the whole command, not one call: a flag of another
    program can only make the answer stricter.
    """
    if _computed_command_with_text_flag(command):
        return False
    text = command.replace("\\\n", "").translate(str.maketrans("", "", "'\"\\"))
    calls = list(GH_MARKER.finditer(text))
    if not calls or _POST_WORDS.search(text) or _may_compute_gh(text):
        return False
    for call in calls:
        read = _READ_ONLY_CALL.match(text, call.end())
        if read is None:
            return False
        if read["api"] is None:
            continue
        if _API_METHOD.search(text) or _API_INPUT.search(text):
            return False
        if _may_hide_api_flags(_settle_quoted_endpoints(command)):
            return False
        # Fields turn a REST call into a POST. GraphQL query text may be held in
        # a variable or a file, so absence of "mutation" in this command proves
        # nothing. Leave every field-bearing request to the ordinary parser.
        if _API_FIELD.search(text):
            return False
    return True


def _basename(word: Word) -> str:
    return word.value.rsplit("/", 1)[-1]


def _is_assignment(word: Word) -> bool:
    first = word.fragments[0] if word.fragments else None
    return (
        first is not None
        and first.kind == "unquoted"
        and bool(_ASSIGNMENT_RE.match(first.text))
    )


def _mentions_gh(word: Word) -> bool:
    return _basename(word) == "gh" or GH_MARKER.search(word.value) is not None


def _match_flag(
    arg: str, long_names: frozenset[str], short_names: frozenset[str]
) -> tuple[bool, str | None]:
    """Return (is this flag, inline value). ``None`` means the value is the next word."""
    if arg.startswith("--"):
        name, eq, value = arg.partition("=")
        if name in long_names:
            return True, (value if eq else None)
        return False, None
    if len(arg) > 2 and arg[:2] in short_names:
        rest = arg[2:]
        return True, (rest.removeprefix("="))
    if arg in short_names:
        return True, None
    return False, None


def _gh_reason(
    words: tuple[Word, ...], redirect_targets: tuple[Word, ...] = ()
) -> str | None:
    """Judge one gh invocation (``words[0]`` is the gh executable)."""
    if any(word.dynamic for word in words) or any(
        word.dynamic for word in redirect_targets
    ):
        return UNSUPPORTED_REASON
    args = [word.value for word in words[1:]]
    subcommand: str | None = None
    sub: str | None = None
    api = False
    i = 0
    while i < len(args):
        arg = args[i]
        if arg == "--":
            break
        if subcommand is None:
            if arg in ("-R", "--repo"):
                i += 2  # global repo selector takes a value
                continue
            if not arg.startswith("-"):
                subcommand = arg
                api = arg == "api"
                i += 1
                continue
        elif sub is None and not arg.startswith("-"):
            sub = arg
            i += 1
            continue
        # These options consume data, which must not be reinterpreted as a
        # text flag (for example --template '--body'). Active expansion has
        # already been rejected across every word above.
        value_short = (
            _VALUE_SHORT.get((subcommand, sub), frozenset())
            if subcommand and sub
            else frozenset()
        )
        if arg in _VALUE_LONG or arg in value_short or arg in {"-q", "-R"}:
            i += 2
            continue
        # Short flags and --comment have subcommand-specific meanings.
        # All dynamic words are already refused, so only check value arity
        # where this spelling is actually a text argument.
        if arg == "--comment" and subcommand == "pr" and "review" in args[:i]:
            i += 1
            continue
        if arg == "-n" and subcommand != "release":
            i += 1
            continue
        if arg == "-t" and subcommand == "auth":
            i += 1  # `gh auth status -t` is --show-token, a boolean
            continue
        matched, inline = _match_flag(arg, _TEXT_LONG, _TEXT_SHORT)
        if matched:
            if inline is None:
                if i + 1 >= len(args):
                    return MALFORMED_REASON
                i += 1
        elif api:
            matched, spec = _match_flag(arg, _API_FIELD_LONG, _API_FIELD_SHORT)
            if matched:
                if spec is None:
                    if i + 1 >= len(args):
                        return MALFORMED_REASON
                    i += 1
                    spec = args[i]
                key, eq, _ = spec.partition("=")
                if key in _API_TEXT_KEYS and not eq:
                    return MALFORMED_REASON
        i += 1
    return None


def _command_is_lookup(words: tuple[Word, ...]) -> bool:
    """True for ``command -v ...`` / ``command -V ...`` (lookup, not exec)."""
    for word in words[1:]:
        if word.dynamic or word.value == "--":
            return False
        if not word.value.startswith("-") or word.value == "-":
            return False
        if "v" in word.value[1:] or "V" in word.value[1:]:
            return True
    return False


_SUDO_VALUE_OPTS = frozenset({"-u", "-g", "-C", "-h", "-p", "-r", "-t", "-U"})


def _sudo_runs_other_program(words: tuple[Word, ...]) -> bool:
    """True when ``sudo``/``doas`` clearly invokes a non-gh, non-wrapper program."""
    i = 1
    while i < len(words):
        word = words[i]
        if word.dynamic:
            return False
        if word.value == "--":
            i += 1
            break
        if word.value.startswith("--") and word.value != "--":
            if "=" not in word.value:
                # `--user root`: whether the option takes a separate value
                # depends on sudo's version, so the program can't be located.
                return False
            i += 1
            continue
        if word.value.startswith("-") and word.value != "-":
            # In a cluster (`-Eu root`) a value option consumes the rest of the
            # word, or the next word when it ends the cluster.
            flags = word.value[1:]
            cut = next(
                (k for k, ch in enumerate(flags) if f"-{ch}" in _SUDO_VALUE_OPTS), None
            )
            i += 2 if cut is not None and cut == len(flags) - 1 else 1
            continue
        break
    if i >= len(words):
        return False
    target = words[i]
    if target.dynamic:
        return False
    base = _basename(target)
    return base != "gh" and base not in _TRANSPARENT


def _dynamic_gh_object(args: tuple[Word, ...]) -> bool:
    """Whether *args* after a dynamic head looks like a gh object with arguments.

    Skips only gh's own top-level ``-R``/``--repo`` flags so other programs'
    flags (``$PYTHON -m pytest -k api``, ``$CC -o repo repo.c``) and bare
    single-word targets (``$MAKE release``) do not trigger false denials.
    """
    i = 0
    while i < len(args):
        val = args[i].value
        if val in ("-R", "--repo"):
            i += 2
            continue
        if val.startswith(("--repo=", "-R")):
            i += 1
            continue
        if val.startswith("-"):
            return False
        return (val in _GH_OBJECTS or ("{" in val and "}" in val)) and i + 1 < len(args)
    return False


def _segment_reason(
    words: tuple[Word, ...],
    redirect_targets: tuple[Word, ...] = (),
    *,
    gh_context: bool = False,
) -> str | None:
    """Judge one simple command (words separated by operators)."""
    lead = 0
    while lead < len(words) and _is_assignment(words[lead]):
        lead += 1
    if lead == len(words):
        return None
    head = words[lead]
    head_base = _basename(head)
    if head_base == "gh":
        return WRAPPER_REASON if lead else _gh_reason(words[lead:], redirect_targets)
    # A redirection target is a filename, not an invocation, so a literal target
    # naming gh (``env > gh``) is not a signal. A *dynamic* target (``> gh*``,
    # ``> $OUT``) is content this guard cannot read, so it is treated like an
    # unverifiable word: with a wrapper or dynamic head, fail closed.
    if gh_context and head.dynamic and _dynamic_gh_object(words[lead + 1 :]):
        return WRAPPER_REASON
    if not any(_mentions_gh(word) for word in words) and not any(
        word.dynamic and _mentions_gh(word) for word in redirect_targets
    ):
        return None
    if not lead and not head.dynamic:
        if head_base == "command" and _command_is_lookup(words[lead:]):
            return None
        if head_base in ("sudo", "doas") and _sudo_runs_other_program(words[lead:]):
            return None
    if head.dynamic or head_base in _TRANSPARENT:
        return WRAPPER_REASON
    return None


def _only_data_sinks(
    stages: tuple[tuple[Word, ...], ...],
    redirect_targets: tuple[tuple[Word, ...], ...],
) -> bool:
    """Quoted stdin is data only for known consumers, never arbitrary gh commands."""
    for words, targets in zip(stages, redirect_targets, strict=True):
        if any(word.dynamic for word in words) or any(word.dynamic for word in targets):
            return False
        first = _basename(words[0])
        if first in {"cat", "tee"}:
            continue
        if first == "gh":
            args = [word.value for word in words[1:]]
            while args:
                if args[0] in ("-R", "--repo"):
                    args = args[2:]
                elif args[0].startswith("--repo=") or args[0].startswith("-R"):
                    args = args[1:]
                else:
                    break
            if args and (
                args[0] == "api"
                or (
                    len(args) >= 2
                    and args[0] in {"pr", "issue", "release"}
                    and args[1] in {"create", "edit", "comment", "review", "merge"}
                )
            ):
                continue
        return False
    return True


def evaluate(command: str) -> str | None:
    """Return a generic deny reason for *command*, or None to allow it."""
    if _only_reads(command):
        return None

    try:
        pipelines = split_pipelines(command, redirects=True, heredocs=True)
    except Exception:
        # Unsupported syntax, or a tokenizer fault. Fail closed only where a gh
        # executable could be involved; other commands are out of scope.
        return UNSUPPORTED_REASON if _could_mention_gh(command) else None
    for pipeline in pipelines:
        for words, targets in zip(
            pipeline.stages, pipeline.redirect_targets, strict=True
        ):
            reason = _segment_reason(
                words, targets, gh_context=bool(GH_MARKER.search(command))
            )
            if reason is not None:
                return reason
        bodies = [body for stage in pipeline.heredoc_bodies for body in stage]
        if any(_could_mention_gh(body) for body in bodies) and not _only_data_sinks(
            pipeline.stages, pipeline.redirect_targets
        ):
            return WRAPPER_REASON
    return None
