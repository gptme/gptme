"""Rule: ask before running code fetched or decoded by the same command.

``curl … | bash`` is on the denylist, but the same payload passes when a
substitution delivers it: ``bash -c "$(curl …)"``, ``eval "$(… | base64 -d)"``,
``bash <(curl …)`` or ``python3 -c "exec(urlopen(…).read())"``. The code never
appears in the command, so nobody reviewing it can see what will run.

Out of scope: here-strings, a variable holding the download
(``x=$(curl …); eval "$x"``), programs nested in another ``-c`` string, and a
download run by a later command. Package installs are not judged either.
"""

from __future__ import annotations

import os
import re
from typing import TYPE_CHECKING

from .shell import (
    _SHELLS,
    Op,
    _substitution_end,
    simple_commands,
    strip_wrappers,
    tokenize,
)

if TYPE_CHECKING:
    from collections.abc import Sequence

RULE = "remote-exec"

REASON = (
    "This runs code that the command itself downloads or decodes, so the code "
    "cannot be reviewed first. Save it to a file, read the file, then run it."
)

_SHELL_VALUE_OPTIONS = frozenset({"--rcfile", "--init-file"})
_PYTHON = re.compile(r"python[\d.]*")
_PYTHON_EXEC = re.compile(r"\b(?:exec|eval)\s*\(")
_PYTHON_FETCH = re.compile(r"\burlopen\b|\b(?:requests|httpx)\.get\b|\bb64decode\b")


def _is_source(argv: Sequence[str]) -> bool:
    """True if *argv* prints downloaded or base64-decoded data."""
    args = strip_wrappers(argv)
    if not args:
        return False
    name = os.path.basename(args[0])
    if name in ("curl", "wget"):
        return True
    if name == "base64":
        return any(
            (a.startswith("--d") and "--decode".startswith(a))
            or re.fullmatch(r"-i*[dD][di]*", a)
            for a in args[1:]
        )
    return False


def _fetches(command: str) -> bool:
    """True if *command*, a substitution's body, prints fetched or decoded data."""
    return any(map(_is_source, simple_commands(tokenize(command) or [])))


def _starts_with_fetch(word: str) -> bool:
    """True if *word* starts with a substitution that prints a download."""
    word = word.lstrip(" \t\n\"'")
    if not word.startswith(("$(", "`")):
        return False
    end = _substitution_end(word, 0)
    if end is None:
        return False
    return _fetches(word[1 if word[0] == "`" else 2 : end - 1])


def _is_fetched_program(program: str) -> bool:
    """True if a command of the shell text *program* is the output of a fetch.

    Only a command's leading word names what to run: ``echo $(curl …)`` prints
    the download. Every command position counts, not only the first, so
    ``true; $(curl …)`` and ``set -e && $(curl …)`` are caught too.
    """
    tokens = tokenize(program)
    if tokens is None:
        return _starts_with_fetch(program)
    return any(
        _starts_with_fetch(args[0])
        for argv in simple_commands(tokens)
        if (args := strip_wrappers(argv))
    )


def _python_runs_fetched_code(program: str) -> bool:
    """True if an ``exec(…)``/``eval(…)`` argument holds a download or decode.

    Parentheses inside string literals count too, which can only shift where the
    argument appears to end.
    """
    pos = 0
    while call := _PYTHON_EXEC.search(program, pos):
        depth, pos = 1, call.end()
        while depth and pos < len(program):
            depth += (program[pos] == "(") - (program[pos] == ")")
            pos += 1
        if _PYTHON_FETCH.search(program, call.end(), pos):
            return True
    return False


def _shell_operand(args: Sequence[str]) -> tuple[str | None, bool]:
    """A shell's first operand and whether ``-c`` makes it the program."""
    inline = False
    i = 0
    while i < len(args) and args[i][:1] in ("-", "+") and len(args[i]) > 1:
        opt = args[i]
        i += 1
        if opt == "--":
            break
        if opt.startswith("--"):
            i += opt in _SHELL_VALUE_OPTIONS
            continue
        inline = inline or (opt[0] == "-" and "c" in opt)
        i += opt[-1] in "oO"  # -o pipefail, -euo pipefail
    return (args[i] if i < len(args) else None), inline


def _python_inline_program(args: Sequence[str]) -> str:
    """The program of ``python -c``, or an empty string."""
    i = 0
    while i < len(args) and re.match(r"-[A-Za-z]|--", args[i]):
        opt = args[i]
        i += 1
        if opt.startswith("--"):
            i += opt == "--check-hash-based-pycs"
            continue
        # A short option taking a value uses up its word, or else the next one.
        value = re.search(r"[cmWX]", opt)
        if value is None:
            continue
        attached = opt[value.end() :]
        if value.group() == "c":
            return attached or (args[i] if i < len(args) else "")
        if value.group() == "m":
            break
        i += not attached
    return ""


def _runs_fetched_code(argv: Sequence[str]) -> bool:
    args = strip_wrappers(argv)
    if not args:
        return False
    name = os.path.basename(args[0])
    if name == "eval":
        return _is_fetched_program(
            " ".join(args[2:] if args[1:2] == ["--"] else args[1:])
        )
    if name in _SHELLS:
        operand, inline = _shell_operand(args[1:])
        return inline and operand is not None and _is_fetched_program(operand)
    if _PYTHON.fullmatch(name):
        return _python_runs_fetched_code(_python_inline_program(args[1:]))
    return False


def _reads_process_substitution(argv: Sequence[str]) -> bool:
    """True if a file right after *argv* would be run as a script."""
    args = strip_wrappers(argv)
    if not args:
        return False
    name = os.path.basename(args[0])
    if name in ("source", "."):
        return args[1:] in ([], ["--"])
    if name in _SHELLS:
        operand, inline = _shell_operand(args[1:])
        return operand is None and not inline
    return False


def _runs_process_substitution(tokens: Sequence[str]) -> bool:
    """True for ``bash <(curl …)``: words directly followed by ``(``."""
    argv: list[str] = []
    run_as_script: list[bool] = []  # one entry per open parenthesis
    depth = 0  # how many of them are True
    for token in [*tokens, Op(";")]:
        if not isinstance(token, Op):
            argv.append(token)
            continue
        if depth and _is_source(argv):
            return True
        if token == "(":
            run_as_script.append(_reads_process_substitution(argv))
            depth += run_as_script[-1]
        elif token == ")" and run_as_script:
            depth -= run_as_script.pop()
        argv = []
    return False


def detect(command: str) -> str | None:
    """The reason to ask about *command*, or None."""
    tokens = tokenize(command)
    if tokens is None:
        return None
    if any(map(_runs_fetched_code, simple_commands(tokens))):
        return REASON
    return REASON if _runs_process_substitution(tokens) else None
