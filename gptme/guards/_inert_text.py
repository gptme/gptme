"""Blank the parts of a shell command that bash never tokenizes.

``shlex`` pairs quotes over the whole command, but an apostrophe in a comment or
a heredoc body is not a quote to bash. Two of them hide everything in between.
"""

from __future__ import annotations

import re
from bisect import bisect_left

from ._shell_heredoc import _heredoc_delimiter

_ANSI_C = re.compile(r"\$'(?:\\.|[^'\\])*'", re.DOTALL)
_SINGLE = re.compile(r"'[^']*'")
_DOUBLE = re.compile(r'"(?:\\.|[^"\\])*"', re.DOTALL)
_PLAIN = re.compile(r"[^\s\\'\"$#<;&|()]+")
_LEXER_CHARS = re.compile(r"['\"\\]")


def _spaces(text: str) -> str:
    return re.sub(r"[^\n]", " ", text)


def _body(text: str, literal: bool) -> str:
    # An unquoted delimiter leaves substitutions in the body live, so keep the
    # text and drop only what would confuse the lexer.
    if not literal and ("$(" in text or "`" in text):
        return _LEXER_CHARS.sub(" ", text)
    return _spaces(text)


def blank_inert_text(cmd: str) -> str:
    """Return ``cmd`` with comments and heredoc bodies blanked.

    Returns ``cmd`` itself when they hold no quote or backslash, since the lexer
    already reads such a command correctly. Newlines are kept.

    This is an approximation: a comment inside a quoted ``"$(...)"`` is left
    alone, and a heredoc whose delimiter or terminator is not recognised keeps
    its body. Scan the result in addition to the command as written, never
    instead of it.
    """
    if not ("#" in cmd or "<<" in cmd) or not _LEXER_CHARS.search(cmd):
        return cmd

    # Start offsets of each distinct line, for finding heredoc terminators.
    lines: dict[str, list[int]] = {}
    offset = 0
    for line in cmd.split("\n"):
        lines.setdefault(line, []).append(offset)
        offset += len(line) + 1
    tabbed: dict[str, list[int]] = {}
    for line, starts in lines.items():
        tabbed.setdefault(line.lstrip("\t"), []).extend(starts)
    for starts in tabbed.values():
        starts.sort()

    out: list[str] = []
    pending: list[tuple[str, bool, bool]] = []  # delimiter, literal body, <<-
    changed = False
    word_start = True
    i = 0
    while i < len(cmd):
        char = cmd[i]
        end = i + 1
        if char == "\\":
            end = min(i + 2, len(cmd))
            # A continued newline is deleted, so it does not start or end a word.
            word_start = word_start and cmd[i:end] == "\\\n"
        elif char in "'\"$":
            pattern = {"'": _SINGLE, '"': _DOUBLE, "$": _ANSI_C}[char]
            if match := pattern.match(cmd, i):
                end = match.end()
            elif char != "$":
                break  # unterminated quote: the rest is not modelled
            word_start = False
        elif char == "#" and word_start:
            newline = cmd.find("\n", i)
            end = newline if newline != -1 else len(cmd)
            changed = changed or bool(_LEXER_CHARS.search(cmd, i, end))
            out.append(" " * (end - i))
            i = end
            continue
        elif cmd.startswith("<<<", i):
            end = i + 3
            word_start = True
        elif cmd.startswith("<<", i):
            end = i + 2
            strip_tabs = cmd.startswith("-", end)
            end += strip_tabs
            while cmd[end : end + 1] in (" ", "\t"):
                end += 1
            if word := _heredoc_delimiter(cmd, end):
                delimiter, end, literal = word
                pending.append((delimiter, literal, strip_tabs))
            word_start = False
        elif char == "\n":
            out.append(char)
            i = end
            for delimiter, literal, strip_tabs in pending:
                starts = (tabbed if strip_tabs else lines).get(delimiter, [])
                at = bisect_left(starts, i)
                if at == len(starts):
                    continue  # no terminator: `$((1<<X))`, or a cut-off command
                body = cmd[i : starts[at]]
                changed = changed or bool(_LEXER_CHARS.search(body))
                out.append(_body(body, literal))
                terminator_end = cmd.find("\n", starts[at])
                i = terminator_end + 1 if terminator_end != -1 else len(cmd)
                out.append(cmd[starts[at] : i])
            pending.clear()
            word_start = True
            continue
        elif char.isspace() or char in ";&|()<":
            word_start = True
        else:
            match = _PLAIN.match(cmd, i)
            end = match.end() if match else end
            word_start = False
        out.append(cmd[i:end])
        i = end
    out.append(cmd[i:])
    return "".join(out) if changed else cmd
