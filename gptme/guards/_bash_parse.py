"""Lazy tree-sitter bash parser for ``gptme.guards`` and ``gptme.tools``.

Kept in ``gptme.guards`` so guard rules can parse bash without importing
``gptme.tools``.
"""

from __future__ import annotations

import re
from typing import TYPE_CHECKING

from ._shell_heredoc import _BASH_BLANKS

if TYPE_CHECKING:
    from tree_sitter import Node


def _parse_bash(source: bytes) -> Node:
    """Parse lazily so shell grammar loading does not affect CLI startup."""
    import tree_sitter_bash
    from tree_sitter import Language, Parser

    return Parser(Language(tree_sitter_bash.language())).parse(source).root_node


# A descriptor glued to the front of a redirect (`2>&-`, `{fd}<&-`), and the byte
# that ends the word before it. A backslash-newline can stand anywhere between.
# A backtick ends it too: a command starts there. Where it only closes a
# substitution the digit is blanked wrongly, which is safe: every check also
# reads the original.
_GLUED_DESCRIPTOR = re.compile(
    rb"[\s;|&(`](?P<fd>(?:\\\n)*(?:(?:\d(?:\\\n)*)+|"
    rb"\{[A-Za-z_]\w*(?:\[[^\]\s]*\])?\}(?:\\\n)*))\Z"
)

# What a descriptor is made of, and how far back one can reach.
_DESCRIPTOR_BYTES = frozenset(
    b"0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ_{}\\"
)


def _word_start(source: bytes, operator: int) -> int:
    """Where the word that ends at `operator` starts, reading no further back.

    A backslash-newline is part of the word. Reading only this far keeps the
    scan linear however many redirects the command holds.
    """
    i = operator
    while i > 0:
        if source[i - 1] == ord("]"):
            # `{x[a;b]}`: an index holds anything but `]` and whitespace.
            j = i - 2
            while j >= 0 and source[j] not in b"[] \t\n\r\f\v":
                j -= 1
            if j < 0 or source[j] != ord("["):
                break
            i = j
        elif source[i - 1] in _DESCRIPTOR_BYTES or (
            source[i - 1] == 10 and i > 1 and source[i - 2] == 92
        ):
            i -= 1
        else:
            break
    return i


def _waits_for_target(source: bytes, end: int) -> bool:
    """Whether `source` before `end` is an operator that still waits for its
    target: the `2` of `>&2<&-` is that."""
    while end > 0 and (
        source[end - 1] in b" \t\n\r\f\v"
        or (source[end - 1] == 92 and end < len(source) and source[end] == 10)
    ):
        end -= 1
    return end >= 2 and source[end - 2 : end] in {b"<&", b">&", b"<|", b">|"}


def _redirect_start(source: bytes, operator: int) -> int:
    """Where the redirect at `operator` starts, with its descriptor if it has one.

    The digits must be a word of their own: `a\\ 2<&-` has the argument `a 2`,
    and the `2` of `>&2<&-` is the target of the redirect before it.
    """
    # Bash variable names have no length limit: read back to the word's start,
    # plus the separator before it.
    first = _word_start(source, operator)
    before = (b"" if first else b"\n") + source[max(first - 1, 0) : operator]
    match = _GLUED_DESCRIPTOR.search(before)
    if match is None:
        return operator
    start = operator - len(match["fd"])
    if _waits_for_target(source, start):
        return operator
    digits = match["fd"].replace(b"\\\n", b"")
    number = digits.lstrip(b"0")
    if digits.isdigit() and (
        len(number) > 10 or (len(number) == 10 and number > b"2147483647")
    ):
        return operator  # too large for a descriptor, so bash reads a word
    separator = start - 1
    escapes = separator
    while escapes > 0 and source[escapes - 1] == ord("\\"):
        escapes -= 1
    return operator if (separator - escapes) % 2 else start


def without_closes(source: bytes) -> bytes:
    """`source` with every `<&-` and `>&-` blanked out, at the same length.

    Closing a descriptor takes no operand, but tree-sitter reads one word after
    it as a destination and drops the rest from the command, as an ERROR node or
    as a command of its own (`cat <&- a.txt *`). Blanks leave those words as
    ordinary arguments and keep every byte offset.

    Check the original as well: a word blanked by mistake must not go unseen.
    """
    while b"<&-" in source or b">&-" in source:
        blanked = bytearray(source)
        pending = [_parse_bash(source)]
        while pending:
            node = pending.pop()
            pending.extend(node.children)
            if node.type not in {"<&-", ">&-"} or node.start_byte == node.end_byte:
                continue
            start = _redirect_start(source, node.start_byte)
            blanked[start : node.end_byte] = b" " * (node.end_byte - start)
        if blanked == source:
            break
        # An unread part of the script can hold another one, so look again.
        source = bytes(blanked)
    return source


def parse_readings(source: bytes) -> list[Node]:
    """The parse of `source`, and that of `without_closes` if it differs."""
    return [_parse_bash(s) for s in dict.fromkeys([source, without_closes(source)])]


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
            and (not buf or buf[-1] in _BASH_BLANKS + ";&|")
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
