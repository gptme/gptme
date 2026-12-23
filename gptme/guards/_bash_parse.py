"""Lazy tree-sitter bash parser for ``gptme.guards`` and ``gptme.tools``.

Kept in ``gptme.guards`` so guard rules can parse bash without importing
``gptme.tools``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from tree_sitter import Node


def _parse_bash(source: bytes) -> Node:
    """Parse lazily so shell grammar loading does not affect CLI startup."""
    import tree_sitter_bash
    from tree_sitter import Language, Parser

    return Parser(Language(tree_sitter_bash.language())).parse(source).root_node


def _split_lines(cmd: str) -> list[str]:
    """Split a command block on newlines that actually separate commands.

    ``shlex`` treats newlines as ordinary whitespace, so a multi-command block
    would otherwise collapse into a single segment and later commands would be
    validated against the *first* binary's flag table. That is exploitable
    wherever two binaries give the same flag different meanings — ``find -o``
    is a harmless OR operator, ``sort -o`` overwrites a file.

    Newlines inside quotes are data, and a backslash-newline is a line
    continuation, so neither splits. Shell comments run to the newline, so
    quotes and continuations inside them cannot affect the following line.
    """
    parts: list[str] = []
    buf: list[str] = []
    in_single = in_double = in_comment = False
    # An escaped space or operator is part of the word, so a ``#`` after it
    # is literal: ``cat x\\ # secret`` reads ``secret``.
    prev_escaped = False
    i = 0
    while i < len(cmd):
        char = cmd[i]
        if char == "\n" and in_comment:
            parts.append("".join(buf))
            buf = []
            in_comment = False
            i += 1
            continue
        if in_comment:
            i += 1
            continue
        if char == "\\" and not in_single and i + 1 < len(cmd):
            if cmd[i + 1] == "\n":
                # Line continuation — drop both, the logical line continues.
                i += 2
                continue
            buf.append(char)
            buf.append(cmd[i + 1])
            prev_escaped = True
            i += 2
            continue
        if char == "'" and not in_double:
            in_single = not in_single
        elif char == '"' and not in_single:
            in_double = not in_double
        elif (
            char == "#"
            and not in_single
            and not in_double
            and not prev_escaped
            and (not buf or buf[-1].isspace() or buf[-1] in ";&|")
        ):
            # Comments are inert data. Drop their contents so tokens that look
            # like flags cannot force an unnecessary confirmation prompt.
            in_comment = True
            i += 1
            continue

        prev_escaped = False
        if char == "\n" and not in_single and not in_double:
            parts.append("".join(buf))
            buf = []
        else:
            buf.append(char)
        i += 1
    parts.append("".join(buf))
    return [part for part in parts if part.strip()]
