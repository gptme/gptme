"""Snapshot-anchored file editing inspired by oh-my-pi's Hashline format.

Provides the ``hashline_edit`` tool: a two-call editing cycle where the
``read`` tool populates a snapshot store with a file-level 4-byte SHA-256 tag,
and ``hashline_edit`` verifies that tag before applying line-range operations.

Workflow
--------
1. ``read <path>`` — returns the file with a ``[PATH#TAG]`` header on the first
   line of the code block body.  The snapshot is stored in-memory.
2. ``hashline_edit <path>`` — the code block body must begin with
   ``[PATH#TAG]`` matching the tag seen in step 1, then list one or more
   ``PUT``/``CUT`` operations.

Edit syntax
-----------
::

    [PATH#TAG]
    PUT N.=M:       — replace lines N through M (inclusive) with new content
    +new line 1
    +new line 2
    PUT <N:         — insert the new content BEFORE line N
    +new line
    PUT >N:         — insert the new content AFTER line N
    +new line
    PUT N*:         — replace the syntactic block starting at line N
    +new content
    CUT N.=M        — delete lines N through M (no content block follows)
    CUT N.=M @r    — delete and save to named register r
    PUT >N @r       — paste register r content AFTER line N (no content block)
    PUT <N @r       — paste register r content BEFORE line N (no content block)
    PUT N.=M: @r    — replace lines N–M with register r content (no content block)

Content lines are prefixed with ``+``.  An operation's content block ends at
the next operation header or end-of-input.  Register-paste operations have no
content block.

If the live file's hash no longer matches the stored snapshot tag the entire
edit is rejected with a clear error — no silent corruption.
"""

from __future__ import annotations

import functools
import re
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Literal

from ..message import Message
from ..util.context import md_codeblock
from ..util.file_write import write_text_preserving_original
from ..util.git_cmd import GIT_CMD
from ..util.text_encoding import keep_bom
from ..util.workspace import check_not_conversation_config, resolve_in_workspace
from ._hashline_snapshot import lookup_snapshot, store_snapshot
from .base import (
    Parameter,
    ToolSpec,
    ToolUse,
    file_newline,
    read_text_lf,
)

if TYPE_CHECKING:
    from collections.abc import Generator

# ---------------------------------------------------------------------------
# Operation dataclasses
# ---------------------------------------------------------------------------

OperationKind = Literal[
    "replace", "insert_before", "insert_after", "delete", "block_replace"
]


@dataclass
class HashlineOp:
    """A single parsed edit operation."""

    kind: OperationKind
    start: int  # 1-indexed, inclusive
    end: int  # 1-indexed, inclusive (== start for insert ops)
    text: str | None  # None for delete or for register-read ops (resolved before apply)
    register_name: str | None = None  # for CUT @name (capture) or PUT @name (paste)
    resolved_register_lines: list[str] | None = None
    # Original line terminators of resolved_register_lines (parallel list).
    resolved_register_endings: list[str | None] | None = None
    # Parsed ``+`` content lines. ``text`` joins these with "\n", which cannot
    # distinguish "no lines" from "one blank line"; the list can.
    text_lines: list[str] | None = None


# ---------------------------------------------------------------------------
# Parser
# ---------------------------------------------------------------------------

# PUT N.=M:   replace lines N–M
_RE_PUT_RANGE = re.compile(r"^PUT\s+(\d+)\.=(\d+):\s*$")
# PUT N*:     replace the syntactic block starting at line N
_RE_PUT_BLOCK = re.compile(r"^PUT\s+(\d+)\*:\s*$")
# PUT <N:     insert before line N
_RE_PUT_BEFORE = re.compile(r"^PUT\s+<(\d+):\s*$")
# PUT >N:     insert after line N
_RE_PUT_AFTER = re.compile(r"^PUT\s+>(\d+):\s*$")
# CUT N.=M    delete lines N–M (no colon, no content block)
_RE_CUT_RANGE = re.compile(r"^CUT\s+(\d+)\.=(\d+)\s*$")
# CUT N.=M @name  delete lines N–M and save to named register
_RE_CUT_RANGE_REG = re.compile(r"^CUT\s+(\d+)\.=(\d+)\s+@(\w+)\s*$")
# PUT <N @name    insert register @name content before line N (no inline content)
_RE_PUT_BEFORE_REG = re.compile(r"^PUT\s+<(\d+)\s+@(\w+)\s*$")
# PUT >N @name    insert register @name content after line N (no inline content)
_RE_PUT_AFTER_REG = re.compile(r"^PUT\s+>(\d+)\s+@(\w+)\s*$")
# PUT N.=M: @name replace lines N–M with register @name content (no inline content)
_RE_PUT_RANGE_REG = re.compile(r"^PUT\s+(\d+)\.=(\d+):\s+@(\w+)\s*$")
# Header line [PATH#TAG]
_RE_HEADER = re.compile(r"^\[(.+)#([0-9A-Fa-f]{8})\]\s*$")


class ParseError(Exception):
    pass


def _parse_operations(code: str) -> tuple[str, str, list[HashlineOp]]:
    """Parse a hashline_edit code block.

    Returns (path, tag, operations).

    Raises :class:`ParseError` on any syntax problem.
    """
    if not code:
        raise ParseError("Empty edit block")
    # Split on "\n" only: content lines may legitimately contain characters such
    # as "\f" or "\x85" that str.splitlines() would treat as line breaks. CRLF
    # block endings are normalized first so "+" lines don't keep a stray "\r";
    # lone carriage returns inside content are kept.
    lines = code.replace("\r\n", "\n").split("\n")

    # First line must be [PATH#TAG]
    m = _RE_HEADER.match(lines[0].strip())
    if not m:
        raise ParseError(
            f"First line must be a snapshot header like [path#A1B2C3D4], got: {lines[0]!r}"
        )
    path = m.group(1)
    tag = m.group(2).upper()

    ops: list[HashlineOp] = []
    i = 1
    while i < len(lines):
        line = lines[i]

        # Register-capture: CUT N.=M @name — delete and save to named register
        if m := _RE_CUT_RANGE_REG.match(line):
            start, end, reg = int(m.group(1)), int(m.group(2)), m.group(3)
            if start > end:
                raise ParseError(f"CUT range start {start} > end {end}")
            ops.append(
                HashlineOp(
                    kind="delete", start=start, end=end, text=None, register_name=reg
                )
            )
            i += 1
            continue

        if m := _RE_CUT_RANGE.match(line):
            start, end = int(m.group(1)), int(m.group(2))
            if start > end:
                raise ParseError(f"CUT range start {start} > end {end}")
            ops.append(HashlineOp(kind="delete", start=start, end=end, text=None))
            i += 1
            continue

        # Register-paste: PUT N.=M: @name — replace with register content
        if m := _RE_PUT_RANGE_REG.match(line):
            start, end, reg = int(m.group(1)), int(m.group(2)), m.group(3)
            if start > end:
                raise ParseError(f"PUT range start {start} > end {end}")
            ops.append(
                HashlineOp(
                    kind="replace", start=start, end=end, text=None, register_name=reg
                )
            )
            i += 1
            continue

        if m := _RE_PUT_RANGE.match(line):
            start, end = int(m.group(1)), int(m.group(2))
            if start > end:
                raise ParseError(f"PUT range start {start} > end {end}")
            i, text_lines = _collect_content(lines, i + 1)
            ops.append(
                HashlineOp(
                    kind="replace",
                    start=start,
                    end=end,
                    text="\n".join(text_lines),
                    text_lines=text_lines,
                )
            )
            continue

        # Register-paste: PUT <N @name — insert register content before line N
        if m := _RE_PUT_BEFORE_REG.match(line):
            n, reg = int(m.group(1)), m.group(2)
            ops.append(
                HashlineOp(
                    kind="insert_before", start=n, end=n, text=None, register_name=reg
                )
            )
            i += 1
            continue

        if m := _RE_PUT_BEFORE.match(line):
            n = int(m.group(1))
            i, text_lines = _collect_content(lines, i + 1)
            ops.append(
                HashlineOp(
                    kind="insert_before",
                    start=n,
                    end=n,
                    text="\n".join(text_lines),
                    text_lines=text_lines,
                )
            )
            continue

        # Register-paste: PUT >N @name — insert register content after line N
        if m := _RE_PUT_AFTER_REG.match(line):
            n, reg = int(m.group(1)), m.group(2)
            ops.append(
                HashlineOp(
                    kind="insert_after", start=n, end=n, text=None, register_name=reg
                )
            )
            i += 1
            continue

        if m := _RE_PUT_AFTER.match(line):
            n = int(m.group(1))
            i, text_lines = _collect_content(lines, i + 1)
            ops.append(
                HashlineOp(
                    kind="insert_after",
                    start=n,
                    end=n,
                    text="\n".join(text_lines),
                    text_lines=text_lines,
                )
            )
            continue

        if m := _RE_PUT_BLOCK.match(line):
            n = int(m.group(1))
            i, text_lines = _collect_content(lines, i + 1)
            # end=-1 is a sentinel; resolved against live file in _apply_operations
            ops.append(
                HashlineOp(
                    kind="block_replace",
                    start=n,
                    end=-1,
                    text="\n".join(text_lines),
                    text_lines=text_lines,
                )
            )
            continue

        if line.strip() == "" or line.strip().startswith("#"):
            i += 1
            continue

        raise ParseError(f"Unrecognized operation line: {line!r}")

    return path, tag, ops


def _is_op_header(line: str) -> bool:
    return bool(
        _RE_PUT_RANGE.match(line)
        or _RE_PUT_BLOCK.match(line)
        or _RE_PUT_BEFORE.match(line)
        or _RE_PUT_AFTER.match(line)
        or _RE_CUT_RANGE.match(line)
        or _RE_CUT_RANGE_REG.match(line)
        or _RE_PUT_BEFORE_REG.match(line)
        or _RE_PUT_AFTER_REG.match(line)
        or _RE_PUT_RANGE_REG.match(line)
    )


def _collect_content(lines: list[str], start_idx: int) -> tuple[int, list[str]]:
    """Collect ``+``-prefixed content lines starting at *start_idx*.

    Returns (next_index, collected_lines).
    """
    content_lines: list[str] = []
    i = start_idx
    while i < len(lines):
        line = lines[i]
        if line.startswith("+"):
            content_lines.append(line[1:])
            i += 1
        elif line.strip() == "":
            i += 1
            break
        elif _is_op_header(line):
            break
        else:
            raise ParseError(
                f"Expected '+'-prefixed content line or next operation, got: {line!r}"
            )
    return i, content_lines


# ---------------------------------------------------------------------------
# Block resolution
# ---------------------------------------------------------------------------


_RE_CONTINUATION_CLAUSE = re.compile(r"^(elif|else|except|finally)\b")
_RE_PYTHON_COMPOUND_HEADER = re.compile(
    r"^(?:async\s+)?(?:def|class|if|for|while|with|try)\b"
)


# A Rust item header. In Rust a `'` starts a character literal or a lifetime, never a
# string, so its lines need their own reading of quotes.
_RE_RUST_ITEM = re.compile(
    r"\s*(?:pub(?:\([^)]*\))?\s+)?(?:(?:default|const|async|unsafe|extern(?:\s+\"[^\"]*\")?)\s+)*"
    r"(?:fn\s+\w+\s*[<(]|impl\s*<|impl\s+[A-Za-z_]|trait\s+\w+\s*[<:{]"
    r"|(?:struct|enum|union)\s+\w+\s*<\s*'[A-Za-z_]\w*\s*[,:>])"
)
_RE_RUST_LIFETIME = re.compile(r"'[A-Za-z_]\w*(?!['\w])")
# `trait X {` is valid Rust, PHP and Scala; only the Rust one is followed by `fn`.
_RE_TRAIT_HEADER = re.compile(r"\btrait\s+\w+")
# A header whose `{` opens a code block: `f() {`, `() => {`, `class A {`. A Python
# dict or set (`x = {`, `return {`) does not match: there `//` is a division.
_RE_C_BLOCK_HEADER = re.compile(
    r"(?:\)|=>|(?<!\breturn)(?<!\byield)(?<!\bin)(?<!\bis)(?<!\bor)(?<!\band)(?<!\bnot)"
    # `yield from {`, `assert {` and `a if b else {`, but not `} else {`
    r"(?<!\bfrom)(?<!\bif)(?<!\bassert)(?<![^\s}]\selse)(?<=\w))\s*\{$"
)
# Outside Rust, `//` starts a comment only at the start of a word: not in a
# shell's `${path//a/b}` or in `https://`.
_RE_C_LINE_COMMENT = re.compile(r"(?<![^\s;{}(),}])//")
# A `# comment` line: the file is shell or Python, where `//` is code (in a shell
# function it is often jq's `//`). `#include`, `#[derive]`, `#![allow]` and `#field`
# are not one.
_RE_HASH_COMMENT_LINE = re.compile(r"\s*#(?:\s|$)")
# A shebang names the interpreter, which says how the file comments. `node` and
# friends read `//`, so a Node script's `#!/usr/bin/env node` must not make the
# whole file look like shell (gptme#7786).
# The kernel only accepts an absolute interpreter path, which also keeps Rust's
# `#![allow(...)]` inner attribute out of this.
_RE_SHEBANG_LINE = re.compile(r"\s*#!\s*(/\S+)(?:\s+(.*))?$")
_NON_HASH_INTERPRETERS = frozenset({"node", "nodejs", "deno", "bun"})
# A Rust `fn` declaration. Every Rust file that holds a trait has one; PHP writes
# `function`, Scala `def`, so this is what tells a Rust trait from theirs.
_RE_RUST_FN_DECL = re.compile(r"\bfn\s+\w+\s*[<(]")
# A quote can only open a lifetime after one of these: `&'a`, `Vec<'a>`, `<'a, 'b>`,
# `where 'a: 'b`, `Box<dyn T + 'a>`, and the loop labels `break 'outer` /
# `continue 'outer`. An opening paren, bracket or `=` is how PHP and Scala write a
# string, so there the quote stays a string (gptme#7786).
_RE_RUST_LIFETIME_PRECEDER = re.compile(
    r"(?:[&<,:+=]|\b(?:where|for|impl|dyn|break|continue))\s*$"
)
# A raw string opener: `r"`, `r#"`, `br##"`. The scanner only needs the terminator,
# because the `r` and the `#`s before the quote were already read as code.
_RE_RUST_RAW_PREFIX = re.compile(r"[bBcC]?[rR](#*)$")


def _has_hash_comments(lines: list[str]) -> bool:
    """True when *lines* write ``#`` comments rather than only a C-style shebang."""
    for line in lines:
        if _RE_HASH_COMMENT_LINE.match(line):
            return True
        shebang = _RE_SHEBANG_LINE.match(line)
        if shebang is None:
            continue
        args = [shebang.group(1), *(shebang.group(2) or "").split()]
        if args[0].rsplit("/", 1)[-1] == "env":
            # `env` forwards to the real interpreter; skip its flags (`-S`).
            args = [a for a in args[1:] if not a.startswith("-")]
        if not args or args[0].rsplit("/", 1)[-1] not in _NON_HASH_INTERPRETERS:
            return True
    return False


def _starts_rust_lifetime(line: str, i: int) -> bool:
    """True when the ``'`` at *i* reads as a lifetime, not a quoted string.

    A closed single-quoted span such as ``'Saving user'`` already fails the
    lifetime pattern, but ``'Saving user'`` looks like a lifetime up to its first
    space, so PHP's ``write('Saving user')`` was read as one. What follows the
    quote is also where they differ: a lifetime follows ``&``, ``<``, ``,``,
    ``:``, ``+`` or ``=`` (or the ``break``/``continue`` of a loop label), while
    a string follows an operator or a word. A label declaration ends in ``:``
    and can start an expression after any token, including ``{`` and ``=>``.
    """
    lifetime = _RE_RUST_LIFETIME.match(line, i)
    if lifetime and line[lifetime.end() :].lstrip().startswith(":"):
        return True
    j = i - 1
    while j >= 0 and line[j] in " \t":
        j -= 1
    if j < 0:
        return True  # at line start `'x` can only be a lifetime: `'x'` closes
    return bool(_RE_RUST_LIFETIME_PRECEDER.search(line[: j + 1]))


def _rust_raw_terminator(line: str, i: int) -> str | None:
    """Return the encoded terminator of the raw string opened at *i*, else None."""
    raw = _RE_RUST_RAW_PREFIX.search(line[:i])
    if raw is None:
        return None
    before = line[raw.start() - 1] if raw.start() > 0 else ""
    if before.isalnum() or before == "_":
        return None  # `placeholder"` is an identifier followed by a string
    return 'r"' + raw.group(1)


_RE_ANGLE_BRACE_OPEN = re.compile(r"<\s*\{")
_RE_ANGLE_BRACE_CLOSE = re.compile(r"\}\s*>")


def _scan_line(
    line: str,
    open_quote: str | None = None,
    *,
    c_comments: bool = False,
    rust: bool = False,
    code: list[str] | None = None,
) -> tuple[int, str | None]:
    """Scan *line*, returning ``(net bracket depth, triple-quote left open)``.

    *open_quote* is the triple-quote delimiter (``'''`` or ``\"\"\"``) left open by
    a previous line, or ``None`` when the line starts outside a string.  The
    returned delimiter is the one still open at end of line, so callers can carry
    multi-line string state across lines instead of re-deciding per line.
    Brackets and ``#`` comments inside strings are ignored.

    *c_comments* also ends the line at a ``//`` comment. *rust* skips lifetimes
    (``&'a str``), which would otherwise open a string that swallows the brackets
    after them, reads ``#`` as code (``#[derive(..)]``) and lets a ``"`` string or
    a ``/* */`` comment go on over several lines. Nested Rust block comments
    carry one ``*/`` per open level in the returned delimiter. When supplied,
    *code* collects characters outside strings and comments, using the same
    lexical state as the bracket scan.
    """
    depth = 0
    triple: str | None = open_quote  # multi-line string; persists across lines
    single: str | None = None  # single-quoted string; cannot span lines
    escaped = False
    i = 0
    n = len(line)
    while i < n:
        ch = line[i]
        if escaped:
            escaped = False
            i += 1
            continue
        if triple is not None:
            if triple.startswith("*/"):
                # Rust comments nest, even when the inner one crosses lines.
                if line.startswith("/*", i):
                    triple += "*/"
                    i += 2
                elif line.startswith("*/", i):
                    triple = triple[2:] or None
                    i += 2
                else:
                    i += 1
                continue
            if triple.startswith("r"):
                # Rust raw string: no escapes, the terminator ends it.
                terminator = triple[1:]
                if line.startswith(terminator, i):
                    i += len(terminator)
                    triple = None
                else:
                    i += 1
                continue
            if ch == "\\":
                escaped = True
                i += 1
            elif line.startswith(triple, i):
                i += len(triple)
                triple = None
            else:
                i += 1
            continue
        if single is not None:
            if ch == "\\":
                escaped = True
            elif ch == single:
                single = None
            i += 1
            continue
        if ch == "#" and not rust:
            break
        # Rust has no `//` operator, so there the comment starts wherever it is
        # (`let x = foo// {`). The lookbehind stays for the C/JS-and-shell case,
        # where `${path//a/b}` is code in a shell function (gptme#7786).
        if (
            c_comments
            and line.startswith("//", i)
            and (rust or _RE_C_LINE_COMMENT.match(line, i))
        ):
            break
        if (
            rust
            and ch == "'"
            and _starts_rust_lifetime(line, i)
            and (lifetime := _RE_RUST_LIFETIME.match(line, i))
        ):
            i = lifetime.end()
            continue
        if rust and line.startswith("/*", i):
            triple = "*/"
            i += 2
            continue
        if rust and ch == '"':
            triple = _rust_raw_terminator(line, i) or ch
            i += 1
            continue
        if ch in {"'", '"'}:
            if line.startswith(ch * 3, i):
                triple = ch * 3
                i += 3
            else:
                single = ch
                i += 1
            continue
        if code is not None:
            code.append(ch)
        if ch in "([{":
            depth += 1
        elif ch in ")]}":
            depth -= 1
        i += 1
    return depth, triple


_RE_C_NOISE = re.compile(
    r"\"(?:\\.|[^\"\\])*\""  # double-quoted string
    r"|//.*"  # line comment
    r"|/\*.*?\*/"  # single-line block comment
)
_RE_C_SINGLE_QUOTED = re.compile(r"'(?:\\.|[^'\\])*'")
# Noise in a span of several lines. Strings stay on one line; a block comment may
# cross lines, but only counts as one when it closes, so a lone `/*` is code.
_RE_C_SPAN_NOISE = re.compile(
    r"\"(?:\\.|[^\"\\\n])*\""  # double-quoted string
    # One character between quotes, such as `'{'`. A Rust lifetime never closes
    # with a quote, so this cannot eat code between two lifetimes.
    r"|'(?:\\.|[^'\\\n])'"
    # Single-quoted string. Not after `&` or `<`, where Rust writes lifetimes, and
    # never across a brace, so two other lifetimes cannot swallow one.
    r"|(?<![&<])'(?:\\.|[^'\\\n{}])*'"
    r"|`(?:\\.|[^`\\\n])*`"  # single-line template literal
    r"|//.*"  # line comment
    r"|/\*.*?\*/"  # single-line block comment
    # Multi-line block comment. The opener must start its line or follow one of
    # `{;(),=` (spaces optional between). After an operator (`+ & | ? : } ] ! < > ^ % ~`),
    # a number, or `return`/`else` it needs at least one space or tab before it, because
    # those same characters end shell words: `${dir}/*`, `~/*` and `tmp1/*` are globs,
    # while `x = a + /*` is a comment. Shell globs such as `dir/*` or `ls /*` do not
    # start one, even when a later line holds a `*/` glob. Lexically a shell word and
    # a C identifier look alike, so a comment after an identifier (`int x /*`) and an
    # argument after a number (`du -d 1 /*`) are the price of that guard.
    r"|(?:(?<![^\n{;(),=])[ \t]*"
    r"|(?:(?<=[+&|?:}\]!<>^%~0-9])|(?<=\breturn)|(?<=\belse))[ \t]+)"
    r"/\*(?s:.*?)\*/"
)


def _strip_c_noise(line: str, *, single_quotes: bool = False) -> str:
    """Drop strings and comments from *line*, read as C-style code.

    Single-quoted spans are dropped only on request, and only when the line has
    an even number of unescaped ``'``: a JS string such as ``'done)'`` pairs up,
    but Rust lifetimes (``fn f<'a>(&'a self)``) pair up too and would eat a ``(``
    while keeping its ``)``. Brace-only callers therefore leave them alone.
    """
    text = _RE_C_NOISE.sub("", line)
    if single_quotes and len(re.findall(r"(?<!\\)'", text)) % 2 == 0:
        text = _RE_C_SINGLE_QUOTED.sub("", text)
    return text


def _c_bracket_delta(line: str) -> int:
    """Net bracket depth change of *line* read as C-style code.

    Strings and comments are dropped first (single-quoted spans too), so a ``}``
    inside a comment or a ``//`` inside ``"https://"`` neither counts nor cuts
    the line. Unlike :func:`_scan_line` this never carries state across lines;
    it only sizes the clause that follows a ``}`` (``} else if (``).
    """
    text = _strip_c_noise(line, single_quotes=True)
    return sum(text.count(c) for c in "([{") - sum(text.count(c) for c in ")]}")


def _code_lines(lines: list[str]) -> list[str]:
    """*lines* without strings and comments, one entry per input line."""
    return _RE_C_SPAN_NOISE.sub(
        lambda m: "\n" * m.group().count("\n"), "\n".join(lines)
    ).split("\n")


def _opens_c_brace(code: str) -> bool:
    """True when the line of code leaves a ``{`` open."""
    return code.count("{") > code.count("}")


def _closes_header_brace(code: list[str]) -> bool:
    """True when *code* (header through the current line) net-closes the header's ``{``.

    Counts braces only, over the whole span, so an inner block's ``}`` leaves the
    header's own brace open. Parentheses and quote pairing are what the
    Python-oriented scan gets wrong, and a bare ``)`` line (a Rust
    ``) -> &'a str`` header continuation) closes no brace.
    """
    text = "\n".join(code)
    return "}" in code[-1] and text.count("{") <= text.count("}")


def _resolve_block_end(file_lines: list[str], start: int) -> int:
    """Return the 1-indexed last line of the syntactic block starting at *start*.

    Uses an indent-tracking heuristic: the block header is at *start*; the block
    body is the contiguous sequence of non-blank lines with strictly greater
    indentation.  The block ends at the last such line (blank lines inside the body
    are absorbed).  If no body follows, the block is just the header line itself.

    A multi-line header delimited by brackets or by a triple-quoted string is
    consumed before indentation scanning begins, and triple-quoted string state
    is carried across body lines so a left-aligned string body doesn't terminate
    the block early. A same-indentation continuation clause
    (``elif``/``else``/``except``/``finally``) is treated as part of the same compound statement: its header
    and body are absorbed too, so the resolved range covers the whole
    ``if``/``try`` statement rather than stopping at the first clause. A
    comment line does not end the block by itself — it is skipped while
    scanning for a following continuation clause, so a comment placed between
    e.g. an ``if`` body and its ``else`` doesn't strand the ``else`` outside
    the resolved range.

    Raises :class:`ValueError` when *start* is out of range, or when the block
    cannot be delimited because a bracket or triple-quoted string opened by the
    block is never closed before end of file.
    """
    total = len(file_lines)
    if start < 1 or start > total:
        raise ValueError(
            f"Block start line {start} out of range (file has {total} lines)"
        )

    header = file_lines[start - 1]
    header_indent = len(header) - len(header.lstrip())
    python_compound = bool(_RE_PYTHON_COMPOUND_HEADER.match(header.lstrip()))
    hash_comments = _has_hash_comments(file_lines)
    rust = (
        bool(_RE_RUST_ITEM.match(header))
        # A Rust item header is decisive: a `# ` line elsewhere does not make the
        # file Python, since a raw string or a macro body can hold one
        # (gptme#7786).
        # `trait X {` is also PHP and Scala. Both write `function`/`def`, so a
        # Rust `fn` somewhere in the file is what makes this a Rust trait
        # (gptme#7786).
        and (
            not _RE_TRAIT_HEADER.search(_strip_c_noise(header))
            or any(map(_RE_RUST_FN_DECL.search, file_lines))
        )
    )
    c_comments = rust or (
        not hash_comments
        # The word-boundary lookbehinds must not depend on whitespace width.
        and bool(_RE_C_BLOCK_HEADER.search(" ".join(_strip_c_noise(header).split())))
    )
    scan = functools.partial(_scan_line, c_comments=c_comments, rust=rust)
    rust_code: list[str] = []
    bracket_depth, open_quote = scan(header, code=rust_code)
    # Raw text first: a `//` inside a single-quoted string would cut the stripped one.
    header_opens_brace = header.rstrip().endswith("{") or _strip_c_noise(
        header
    ).rstrip().endswith("{")

    # Stripped to the end of the file so that a comment's closing `*/` is seen.
    code = _code_lines(file_lines[start - 1 :])

    square_depth = [0]
    angle_depth = [0]

    def ends_rust_signature(text: str, depth: int) -> bool:
        """True when *text* opens/closes the body's braces, or ends with ``;``.

        The line has to *end* with the brace: a signature may hold balanced ones
        in a const-generic expression (``fn f() -> [u8; {N}]``), and those do not
        open the body. A closing brace also ends a complete one-line item.
        A semicolon only ends the item outside brackets, not inside ``[T; N]``.
        """
        # Called once per line: track `[` and `<{` so a brace inside an unfinished
        # type (`[u8; {` ... `}]`, `W<{` ... `}>`) is not the body's. Only the
        # `<{`/`}>` pair counts as an angle bracket: a bare `<` may be the
        # comparison in an inline body (`fn f() -> bool { 1 < 2 }`).
        square_depth[0] += text.count("[") - text.count("]")
        angle_depth[0] = max(
            0,
            angle_depth[0]
            + len(_RE_ANGLE_BRACE_OPEN.findall(text))
            - len(_RE_ANGLE_BRACE_CLOSE.findall(text)),
        )
        stripped = text.rstrip()
        if stripped.endswith(("{", "}")):
            return square_depth[0] <= 0 and angle_depth[0] <= 0
        return depth == 0 and stripped.endswith(";")

    # A Rust signature may go on after its brackets close: `) -> T`, `where` and
    # the `{` have lines of their own, at the header's indent.
    in_signature = rust and not ends_rust_signature("".join(rust_code), bracket_depth)
    if rust and not in_signature and bracket_depth <= 0 and open_quote is None:
        return start  # `fn f();` or `fn f() {}`
    end = start
    i = start  # file_lines[start] is the line AFTER the header (0-indexed)
    # Set once the bracket scan reached depth 0 on a line that genuinely closes
    # more brackets than it opens (so `};` and `stmt; }` count): that brace is the
    # header's own, so a later same-indent `}` belongs to an enclosing scope (e.g.
    # an unindented C++ namespace body). A `}` inside a comment, or a balanced
    # `{ ... }` the Python-oriented scan miscounted, does not count.
    scan_closed_header = False
    while i < total:
        line = file_lines[i]
        if bracket_depth > 0 or open_quote is not None or in_signature:
            # Inside a multi-line header or a multi-line string: consume the line
            # verbatim, indentation carries no meaning here.
            rust_code.clear()
            delta, open_quote = scan(line, open_quote, code=rust_code)
            bracket_depth += delta
            in_signature = in_signature and not ends_rust_signature(
                "".join(rust_code), bracket_depth
            )
            # A later clause's `{` may follow a multi-line condition.
            if _opens_c_brace(code[i - start + 1]):
                scan_closed_header = False
            if (
                bracket_depth <= 0
                and open_quote is None
                and _closes_header_brace(code[: i - start + 2])
            ):
                scan_closed_header = True
            end = i + 1
            i += 1
            if rust and not in_signature and bracket_depth <= 0 and open_quote is None:
                break  # a Rust item ends where its brackets close
            continue
        if not line.strip():
            i += 1
            continue  # blank lines are absorbed; decide at the next non-blank line
        indent = len(line) - len(line.lstrip())
        if indent > header_indent:
            end = i + 1  # 1-indexed
            # A body line may open a triple-quoted string whose content is
            # left-aligned; track it so those lines stay inside the block.
            _, open_quote = scan(line)
            i += 1
        elif line.lstrip().startswith("#"):
            i += 1  # comments may separate continuation clauses
        elif (
            header_opens_brace
            and not scan_closed_header
            and not code[i - start + 1].strip()
            and not any(
                c.startswith(header[:header_indent] + "}")
                for c in code[1 : i - start + 1]
            )
        ):
            # A line of a multi-line `/* ... */` comment before any `}` at the
            # header's indent: code commented out there does not end the block.
            # After such a `}` it does, or the indented lines of the next
            # function's doc comment would join this block. Braces are not counted
            # here: one inside a quoted string can keep the count open. Not once the
            # bracket scan closed the header on a body line (`work(); }`).
            i += 1
        elif (
            python_compound
            and indent == header_indent
            and _RE_CONTINUATION_CLAUSE.match(line.lstrip())
        ):
            end = i + 1  # absorb the continuation clause header itself
            # Continuation headers can span lines just like the initial header.
            # Carry their lexical state into the same scan/EOF guard above.
            bracket_depth, open_quote = scan(line)
            # A clause that opens its own brace gets its own closing `}`. A
            # brace-less one does not: a later `}` belongs to an enclosing scope.
            if _opens_c_brace(code[i - start + 1]):
                scan_closed_header = False
            i += 1
        elif (
            not scan_closed_header
            and indent == header_indent
            and header_opens_brace
            and line.lstrip().startswith("}")
        ):
            # The closing brace of a brace header whose bracket count the
            # Python-oriented scan got wrong, e.g. Rust lifetimes or a `}` in
            # a `//` comment (gptme#6160). Leaving it out strands an orphan `}`.
            end = i + 1
            # `} else {` / `} else if (` opens the next clause: scan what follows
            # the `}` so its body (and any multi-line header) is consumed too. A
            # bare `}` closes the header's brace; an `else` may still follow.
            bracket_depth, open_quote = _c_bracket_delta(line.lstrip()[1:]), None
            scan_closed_header = bracket_depth <= 0
            i += 1
        else:
            break  # same or lower indent, not a continuation clause: block is complete

    if bracket_depth > 0 or open_quote is not None or in_signature:
        # Never closed before EOF — without this guard the scan absorbs the rest
        # of the file and the replace would silently truncate it.
        unterminated = "string" if open_quote is not None else "bracket"
        raise ValueError(
            f"Block at line {start} has an unterminated {unterminated} — cannot "
            "determine where it ends; use an explicit range (PUT N.=M:) instead"
        )

    return end


# ---------------------------------------------------------------------------
# Apply
# ---------------------------------------------------------------------------


def _apply_operations(content: str, ops: list[HashlineOp]) -> str:
    """Apply *ops* to *content*, resolving all line references before mutating.

    Line numbers reference the ORIGINAL content.  Operations are applied
    bottom-up so earlier line numbers remain valid after later insertions/deletions.

    Register operations are resolved in two passes:
    1. Pre-scan: capture lines for all ``CUT @name`` ops (using ORIGINAL lines).
    2. Resolve: attach the captured lines to matching register PUT operations.

    Raises :class:`ValueError` on out-of-range line references, incompatible
    overlapping mutations, or a missing register.
    """
    if content.startswith("\ufeff"):
        # The byte order mark belongs to the file, not to its first line, which an
        # operation can replace, move or put another line before.
        return keep_bom(content, _apply_operations(content[1:], ops))
    # Line boundaries match str.splitlines() (and therefore the read tool's line
    # numbers), but every original line keeps its own terminator. Rejoining with
    # "\n" would turn untouched "\f", "\v", "\x85", lone "\r", ... into newlines.
    file_lines, original_endings = _split_keep_endings(content)
    total = len(file_lines)
    final_ending = original_endings[-1] if original_endings else ""
    # None marks a line without an original terminator (new content).
    endings: list[str | None] = list(original_endings)

    # Resolve block_replace ops to concrete replace ranges before validation/sorting
    step1: list[HashlineOp] = []
    for op in ops:
        if op.kind == "block_replace":
            end = _resolve_block_end(file_lines, op.start)
            step1.append(
                HashlineOp(
                    kind="replace",
                    start=op.start,
                    end=end,
                    text=op.text,
                    text_lines=op.text_lines,
                )
            )
        else:
            step1.append(op)
    ops = step1

    # Pre-scan: capture register content from CUT @name ops (original line numbers)
    registers: dict[str, list[str]] = {}
    register_endings: dict[str, list[str | None]] = {}
    register_sources: dict[str, HashlineOp] = {}
    for op in ops:
        if op.kind == "delete" and op.register_name:
            if op.register_name in registers:
                raise ValueError(
                    f"Register @{op.register_name} is captured more than once; "
                    "use a unique register name for each CUT"
                )
            s, e = op.start - 1, op.end  # 0-indexed slice
            registers[op.register_name] = file_lines[s:e]
            register_endings[op.register_name] = endings[s:e]
            register_sources[op.register_name] = op

    # Resolve register-read ops by attaching the original captured line list.
    step2: list[HashlineOp] = []
    for op in ops:
        if op.register_name and op.text is None and op.kind != "delete":
            reg = op.register_name
            if reg not in registers:
                raise ValueError(
                    f"Register @{reg} is not defined — "
                    f"add a 'CUT N.=M @{reg}' operation earlier in the same edit block"
                )
            source = register_sources[reg]
            if op.start <= source.end and source.start <= op.end:
                raise ValueError(
                    f"Register @{reg} PUT lines {op.start}-{op.end} overlap "
                    f"its CUT lines {source.start}-{source.end}; use a destination "
                    "outside the captured range"
                )
            step2.append(
                HashlineOp(
                    kind=op.kind,
                    start=op.start,
                    end=op.end,
                    text=None,
                    resolved_register_lines=registers[reg],
                    resolved_register_endings=register_endings[reg],
                )
            )
        else:
            step2.append(op)
    ops = step2

    # A register paste that shares its start coordinate with another operation
    # has order-dependent semantics on the mutable line list. Ordinary insertions
    # are handled separately below; retain the stricter register contract.
    for register_put in (op for op in ops if op.resolved_register_lines is not None):
        if any(
            other is not register_put and other.start == register_put.start
            for other in ops
        ):
            raise ValueError(
                f"Multiple operations start at line {register_put.start}; "
                "use distinct destination coordinates"
            )

    # A register paste destination must survive every other mutation, not just
    # the CUT that supplied its content. Otherwise bottom-up application can
    # insert content inside a range that a later operation deletes or replaces.
    for original_op, resolved_op in zip(step1, ops, strict=True):
        if not (
            original_op.register_name
            and original_op.text is None
            and original_op.kind != "delete"
        ):
            continue
        for other in ops:
            if other is resolved_op:
                continue
            if resolved_op.start <= other.end and other.start <= resolved_op.end:
                raise ValueError(
                    f"Register @{original_op.register_name} PUT lines "
                    f"{resolved_op.start}-{resolved_op.end} overlap "
                    f"{other.kind} lines {other.start}-{other.end}; use a "
                    "destination outside other mutation ranges"
                )

    for op in ops:
        # Allow PUT <1 on empty files
        if total == 0 and op.kind == "insert_before" and op.start == 1:
            continue
        if op.start < 1 or op.start > total:
            raise ValueError(f"Line {op.start} out of range (file has {total} lines)")
        if op.end < 1 or op.end > total:
            raise ValueError(f"Line {op.end} out of range (file has {total} lines)")

    # All ranges are now concrete ORIGINAL coordinates, including block extents.
    # Destructive ranges cannot intersect. Insertions use a gap between original
    # lines: the outer boundaries survive, but a gap inside a range does not.
    mutations = [op for op in ops if op.kind in ("replace", "delete")]
    for i, mutation in enumerate(mutations):
        for other in mutations[i + 1 :]:
            if mutation.start <= other.end and other.start <= mutation.end:
                raise ValueError(
                    f"Mutation lines {mutation.start}-{mutation.end} overlap "
                    f"{other.kind} lines {other.start}-{other.end}; "
                    "use non-overlapping original ranges"
                )
        for insertion in ops:
            if insertion.kind not in ("insert_before", "insert_after"):
                continue
            gap = (
                insertion.start - 1
                if insertion.kind == "insert_before"
                else insertion.start
            )
            if mutation.start - 1 < gap < mutation.end:
                raise ValueError(
                    f"{insertion.kind} at line {insertion.start} overlaps "
                    f"{mutation.kind} lines {mutation.start}-{mutation.end}; "
                    "insert outside the range or at an outer boundary"
                )

    # At the same original line, insert AFTER first, mutate second, and insert
    # BEFORE last. This preserves both outer boundaries even when replacement
    # changes the line count. Stable sorting retains same-kind insertion order.
    priority = {"insert_after": 1, "replace": 0, "delete": 0, "insert_before": -1}
    for op in sorted(ops, key=lambda o: (o.start, priority[o.kind]), reverse=True):
        s = op.start - 1  # convert to 0-indexed
        e = op.end  # exclusive end for slicing

        if op.kind == "delete":
            del file_lines[s:e]
            del endings[s:e]
            continue

        new_endings: list[str | None]
        if op.resolved_register_lines is not None:
            new_lines = op.resolved_register_lines
            new_endings = list(
                op.resolved_register_endings
                if op.resolved_register_endings is not None
                else [None] * len(new_lines)
            )
        else:
            if op.text_lines is not None:
                new_lines = op.text_lines
            else:
                new_lines = op.text.split("\n") if op.text else []
            new_endings = [None] * len(new_lines)
        if op.kind == "replace":
            replaced_endings = endings[s:e]
            file_lines[s:e] = new_lines
            endings[s:e] = new_endings
            # New content inherits the terminator of the line it replaces. Without
            # this, replacing the last of a CR/FF-terminated run would substitute
            # "\n" at join time and silently change the file's physical structure
            # (e.g. turning a lone "\r" inside a string literal into "\n").
            if (
                new_lines
                and new_lines[-1] != ""
                and new_endings[-1] is None
                and replaced_endings
            ):
                endings[s + len(new_lines) - 1] = replaced_endings[-1]
        elif op.kind == "insert_before":
            file_lines[s:s] = new_lines
            endings[s:s] = new_endings
        elif op.kind == "insert_after":
            file_lines[e:e] = new_lines
            endings[e:e] = new_endings

    if not file_lines:
        # Deleting every line (including a file whose only line is blank) leaves
        # no content at all, not a lone newline.
        return ""
    parts: list[str] = []
    last = len(file_lines) - 1
    for idx, (line, ending) in enumerate(zip(file_lines, endings, strict=True)):
        if idx == last:
            # An originally unterminated file stays unterminated. Otherwise a
            # surviving or moved line keeps its own separator ("a\fb\n" minus
            # "b" is "a\f"); new content takes the file's final terminator.
            parts.append(line + (ending or final_ending if final_ending else ""))
        else:
            # New lines, and an unterminated last line that is no longer last,
            # get "\n".
            parts.append(line + (ending or "\n"))
    # Adjacent CR and LF from distinct logical lines become one CRLF break.
    # Reject rather than rewrite an untouched separator or lose a blank line
    # in the LF representation of the edited file.
    if any(
        left.endswith("\r") and right.startswith("\n")
        for left, right in zip(parts, parts[1:])
    ):
        raise ValueError(
            "Edit would collapse separate line endings into CRLF; "
            "include the preceding line in the replacement with explicit line breaks"
        )
    return "".join(parts)


def _split_keep_endings(content: str) -> tuple[list[str], list[str]]:
    """Split like ``str.splitlines()``, returning bodies and their terminators.

    The terminator of an unterminated last line is ``""``.
    """
    bodies: list[str] = []
    endings: list[str] = []
    for raw in content.splitlines(keepends=True):
        body = raw.splitlines()[0]
        bodies.append(body)
        endings.append(raw[len(body) :])
    return bodies, endings


# ---------------------------------------------------------------------------
# Tool implementation
# ---------------------------------------------------------------------------

instructions = """
Use after ``read`` to apply precise, safe line edits without re-reading the full file.
The tag from ``read`` anchors your edits to the exact version you saw — any external
change to the file on disk is detected and rejected before a single byte is written.

Prefer this tool over ``patch`` when you have exact line numbers and want to avoid
repeating large context blocks.  You can chain multiple operations in one call;
line numbers always reference the version ``read`` showed you.

### Workflow

1. Call ``read <path>`` — the output starts with ``[PATH#TAG]`` on the first line
   inside the code block.  Remember this TAG.
2. Write a ``hashline_edit <path>`` block beginning with the same ``[PATH#TAG]``
   header, followed by one or more operations.

### Recovery from rejection

If the file changed between ``read`` and your edit, you will see:
  ``hashline_edit: file has changed since snapshot was captured…``
Re-read the file with ``read`` to get a new tag and restate your operations.

### Operations

| Syntax            | Effect                                           |
|-------------------|--------------------------------------------------|
| ``PUT N.=M:``     | Replace lines N through M with new lines         |
| ``PUT N*:``       | Replace the syntactic block at line N            |
| ``PUT <N:``       | Insert new lines BEFORE line N                   |
| ``PUT >N:``       | Insert new lines AFTER line N                    |
| ``CUT N.=M``      | Delete lines N through M                         |
| ``CUT N.=M @r``   | Delete lines N–M and save to register *r*        |
| ``PUT N.=M: @r``  | Replace lines N–M with content of register *r*   |
| ``PUT <N @r``     | Insert register *r* content BEFORE line N        |
| ``PUT >N @r``     | Insert register *r* content AFTER line N         |

``PUT N*:`` replaces a whole indented construct — point it at the ``def``,
``class``, ``if``, ``for``, ``while``, or ``try`` line and the system finds the
closing line for you, including any ``elif``/``else``/``except``/``finally``
clauses attached to that same statement.  Use it instead of ``PUT N.=M:`` when
you want to replace an entire function/block and don't want to count lines by
hand.

Point N at the actual header line (e.g. the ``def`` line, not a decorator or a
comment above it) — the block is resolved from that line's indentation.
Constructs the heuristic can't reliably reproduce: blocks that mix tabs and
spaces, or a header followed by a same-indentation line that is *not* a
continuation clause (e.g. a one-line ``if x: y`` body) — for those, fall back to
``PUT N.=M:`` with an explicit line range.

**Registers** avoid reproducing unchanged content when moving or copying exact
lines within one edit call, reducing tokens and transcription mistakes.
``CUT N.=M @r`` captures deleted lines into register *r* (a short word), then
``PUT >N @r`` or ``PUT <N @r`` pastes them. Registers are resolved from the
original file state, so a cut at line 5 and a paste at line 20 work correctly
regardless of apply order. The PUT destination must be outside the CUT range.

New content lines are prefixed with ``+``.  An empty line ends a content block.
CUT (with or without a register) has no content block.  Register-paste operations
(``PUT ... @r``) also have no content block.  Line numbers reference the version
shown by ``read``.

Destructive ranges (PUT replacements and CUT deletions, including resolved block
replacements) must not overlap; even a shared endpoint is rejected before
confirmation or writing. Ordinary insertions may sit at either outer boundary:
``PUT <N:`` before a range starting at N, or ``PUT >M:`` after a range ending at M.
Insertions strictly inside a destructive range are rejected. Boundary insertion
placement does not depend on operation order. Multiple same-kind insertions at
one coordinate retain their existing bottom-up application order. Register PUTs
retain the stricter destination checks described above.

### Example

```
[greet.py#A1B2C3D4]
PUT 2.=3:
+    print(f"Hi, {name}")
CUT 4.=4
PUT >5:
+    return name
```

### Register example (move a function to the bottom)

```
[module.py#A1B2C3D4]
CUT 3.=10 @fn
PUT >40 @fn
```
""".strip()

instructions_format = {
    "markdown": "Use a code block with language tag: `hashline_edit <path>`",
    # Compact self-contained summary for the tools-API schema: the base
    # instructions (~3.6k chars with the full syntax table) exceed OpenAI's
    # 1024-char description cap and would be truncated mid-sentence.
    "tool": (
        "Apply snapshot-anchored line edits to a file after read() showed "
        "it with a [PATH#TAG] header. The edit block must start with that "
        "exact header, then one or more operations (line numbers refer to "
        "the read version):\n"
        "PUT N.=M: — replace lines N-M; new content follows as + prefixed lines\n"
        "PUT <N: / PUT >N: — insert + content before/after line N\n"
        "PUT N*: — replace the whole indented block starting at line N (def/class/if/...)\n"
        "CUT N.=M — delete lines N-M\n"
        "Registers: CUT N.=M @r saves the deleted lines; PUT >N @r / PUT <N @r / "
        "PUT N.=M: @r pastes them elsewhere (no content block).\n"
        "An empty line ends each content block. If the file changed since "
        "read, the edit is rejected (3-way merge may recover); re-read to "
        "get a fresh tag."
    ),
}


def examples(tool_format) -> str:
    edit_body = """\
[greet.py#A1B2C3D4]
PUT 2.=3:
+    print(f"Hi, {name}")
"""
    return f"""
> User: update greet.py to use an f-string
> Assistant: First, read the file:
{ToolUse("read", ["greet.py"], "").to_output(tool_format)}
> System: ```greet.py
> [greet.py#A1B2C3D4]
>    1\\tdef greet(name):
>    2\\t    msg = "Hello, " + name
>    3\\t    print(msg)
> ```
> Assistant:
{ToolUse("hashline_edit", ["greet.py"], edit_body).to_output(tool_format)}
> System: hashline_edit applied to `greet.py` (1 operation)
""".strip()


def _path_from_args(
    args: list[str] | None, kwargs: dict[str, str] | None
) -> Path | None:
    if args:
        return Path(" ".join(args)).expanduser()
    if kwargs and kwargs.get("path"):
        return Path(kwargs["path"]).expanduser()
    return None


def _try_3way_merge(
    snapshot_content: str,
    ops: list[HashlineOp],
    live_content: str,
) -> tuple[str, bool]:
    """3-way merge recovery when the live file changed since the snapshot.

    Applies *ops* to *snapshot_content* (our side), then merges the result with
    *live_content* using *snapshot_content* as the common ancestor (base).  This
    preserves both the model's intended edits and any concurrent external changes
    to the file.

    Returns ``(merged_text, had_conflicts)``.  On a clean merge
    ``had_conflicts`` is False and ``merged_text`` is ready to write.  When
    conflicts remain the text contains standard conflict markers and
    ``had_conflicts`` is True.

    Raises :class:`ValueError` if the edit cannot be applied to the snapshot
    (forwarded from :func:`_apply_operations`) or if ``git`` is unavailable.
    """
    # Apply the edit to the snapshot — this is "our" side of the merge.
    ours = _apply_operations(snapshot_content, ops)

    # Write three temp files expected by git merge-file.
    # Paths are initialised to None so the finally always has valid names to
    # attempt unlinking — even if a write raises before the name is captured.
    ours_path = base_path = theirs_path = None
    try:
        with (
            tempfile.NamedTemporaryFile(
                mode="w",
                suffix=".ours",
                delete=False,
                encoding="utf-8",
                newline="",
            ) as f_ours,
            tempfile.NamedTemporaryFile(
                mode="w",
                suffix=".base",
                delete=False,
                encoding="utf-8",
                newline="",
            ) as f_base,
            tempfile.NamedTemporaryFile(
                mode="w",
                suffix=".theirs",
                delete=False,
                encoding="utf-8",
                newline="",
            ) as f_theirs,
        ):
            # Capture paths before writes so the finally block can clean up even
            # if a write raises (e.g. OSError: disk full, UnicodeEncodeError).
            ours_path = f_ours.name
            base_path = f_base.name
            theirs_path = f_theirs.name
            f_ours.write(ours)
            f_base.write(snapshot_content)
            f_theirs.write(live_content)

        # -p sends output to stdout; return code 0 = no conflicts, 1-127 = conflict
        # count.  Codes > 127 (e.g. 128/255) indicate git operational errors.
        result = subprocess.run(
            [
                GIT_CMD,
                "merge-file",
                "-p",
                "-L",
                "your edit (via hashline_edit)",
                "-L",
                "original snapshot",
                "-L",
                "current file",
                ours_path,
                base_path,
                theirs_path,
            ],
            # Bytes, not text=True: universal-newline decoding would turn lone
            # carriage returns in untouched lines into line feeds.
            capture_output=True,
            check=False,
        )
        merged = result.stdout.decode("utf-8")
        stderr = result.stderr.decode("utf-8", errors="replace")
        had_conflicts = 0 < result.returncode <= 127
        if (
            result.returncode < 0
            or result.returncode > 127
            or (result.returncode != 0 and not merged.strip())
        ):
            # returncode < 0   → process killed by signal (OOM, SIGKILL, etc.)
            # returncode > 127 → git operational error.
            # returncode 1-127 with empty stdout → nothing to show, treat as error.
            # returncode 1-127 with non-empty stdout → real conflict (markers present);
            # git may write warnings to stderr even for genuine conflicts, so
            # stderr presence alone is NOT a reliable indicator of operational failure.
            raise ValueError(
                f"git merge-file failed (exit {result.returncode}): "
                + (stderr.strip() or "no diagnostic available")
            )
        return merged, had_conflicts
    except FileNotFoundError as e:
        raise ValueError(
            "git not found — cannot attempt 3-way merge recovery; "
            "call `read` again to get a fresh snapshot"
        ) from e
    except OSError as e:
        raise ValueError(f"3-way merge failed: {e}") from e
    finally:
        for p in [ours_path, base_path, theirs_path]:
            if p is not None:
                try:
                    Path(p).unlink(missing_ok=True)
                except OSError:
                    pass  # best-effort cleanup; never let cleanup suppress the real result


def execute_hashline_edit(
    code: str | None,
    args: list[str] | None,
    kwargs: dict[str, str] | None,
) -> Generator[Message, None, None]:
    path = _path_from_args(args, kwargs)
    if path is None:
        yield Message("system", "hashline_edit: no path provided")
        return

    if code is None and kwargs:
        code = kwargs.get("edit")
    # Trim leading whitespace/blank lines and trailing line breaks, but keep
    # trailing spaces on the final content line: they may be significant (e.g.
    # Markdown hard line breaks or string literals).
    body = (code or "").lstrip()
    if body:
        body = body.rstrip("\r\n")
    if not body.strip():
        yield Message("system", "hashline_edit: empty edit block")
        return

    # Parse the edit block
    try:
        _parsed_path, tag, ops = _parse_operations(body)
    except ParseError as e:
        yield Message("system", f"hashline_edit parse error: {e}")
        return

    if not ops:
        yield Message("system", "hashline_edit: no operations found in edit block")
        return

    # Resolve and read the actual file
    resolved = resolve_in_workspace(path)
    try:
        check_not_conversation_config(resolved)
    except ValueError as e:
        yield Message("system", f"hashline_edit: {e}")
        return
    if not resolved.exists():
        yield Message("system", f"hashline_edit: file not found: {resolved}")
        return
    if not resolved.is_file():
        yield Message("system", f"hashline_edit: not a file: {resolved}")
        return

    try:
        live_content = read_text_lf(resolved)
    except (UnicodeDecodeError, PermissionError, OSError) as e:
        yield Message("system", f"hashline_edit: cannot read file: {e}")
        return

    # Verify snapshot tag against the stored snapshot
    tag_matched, snapshot_content = lookup_snapshot(str(resolved), tag)
    if not tag_matched:
        # Check if we've seen the file at all (vs wrong tag)
        from ._hashline_snapshot import get_stored_tag

        stored = get_stored_tag(str(resolved))
        if stored is None:
            msg = (
                f"hashline_edit: no snapshot found for {resolved}. "
                "Call `read` first to capture a snapshot."
            )
        else:
            msg = (
                f"hashline_edit: tag mismatch for {resolved}. "
                f"Edit block has #{tag} but current snapshot is #{stored}. "
                "The file may have changed — call `read` again to get a fresh tag."
            )
        yield Message("system", msg)
        return

    # Verify the live file hasn't changed since the snapshot was captured.
    # Compare full content (not just truncated tag) to be collision-proof: a
    # 4-byte SHA-256 prefix could collide on different content, letting a stale
    # edit silently overwrite the wrong lines.
    assert snapshot_content is not None
    merge_recovered = False
    if live_content != snapshot_content:
        # Phase 2: attempt 3-way merge recovery so concurrent external changes
        # are preserved rather than forcing an unconditional re-read.
        # Limitation: merge is purely textual — semantic interactions between
        # the model's edit and an external change on different lines are not
        # detected.  The confirmation dialog below lets the user inspect the
        # merged preview before it is written; this is the primary mitigation.
        try:
            updated, had_conflicts = _try_3way_merge(
                snapshot_content, ops, live_content
            )
        except ValueError as e:
            yield Message("system", f"hashline_edit: {e}")
            return
        if had_conflicts:
            yield Message(
                "system",
                f"hashline_edit: file has changed since snapshot was captured for {resolved}. "
                "Automatic 3-way merge produced conflicts:\n\n"
                f"{md_codeblock('', updated)}\n\n"
                "Resolve the conflicts manually, then call `read` to capture a fresh snapshot.",
            )
            return
        merge_recovered = True
    else:
        # Apply operations normally — file is unchanged since snapshot.
        try:
            updated = _apply_operations(live_content, ops)
        except ValueError as e:
            yield Message("system", f"hashline_edit: {e}")
            return

    # Ask for confirmation before writing (matches sibling tools' safety model)
    from ..hooks import ConfirmAction, get_confirmation
    from ..hooks.confirm import declined_message

    confirm_result = get_confirmation(
        preview=updated,
        default_confirm=True,
    )
    if confirm_result.action == ConfirmAction.SKIP:
        yield declined_message(confirm_result)
        return

    # Use content edited by the user during confirmation (if any)
    if (
        confirm_result.action == ConfirmAction.EDIT
        and confirm_result.edited_content is not None
    ):
        edited = confirm_result.edited_content
        if "\r\n" in updated:
            # A CRLF-only edit of a mixed preview is ambiguous: its CRs could
            # be editor separators rather than file content. Do not double them.
            edited_lines = edited.split("\n")[:-1]
            if (
                edited != updated
                and edited_lines
                and all(line.endswith("\r") for line in edited_lines)
            ):
                yield Message(
                    "system",
                    "hashline_edit: edited preview uses ambiguous CRLF line endings; "
                    "no changes written. Retry with the preview's original line endings.",
                )
                return
            updated = edited
        else:
            updated = edited.replace("\r\n", "\n")

    # Re-read before every write: ordinary and merge-recovered targets can both
    # change while confirmation is open, including when the user edits the preview.
    try:
        post_confirm_content = read_text_lf(resolved)
    except (UnicodeDecodeError, PermissionError, OSError) as e:
        yield Message("system", f"hashline_edit: cannot re-read file before write: {e}")
        return
    if post_confirm_content != live_content:
        yield Message(
            "system",
            f"hashline_edit: file changed again during confirmation for {resolved}. "
            "Call `read` to get a fresh snapshot and retry.",
        )
        return

    # Write via the shared atomic writer (stage beside the target, then
    # os.replace), keeping the file's line endings. Like patch/save, it refuses
    # hard-linked targets instead of silently splitting them from their aliases.
    # Expand LF to the target ending without stripping content CRs.
    try:
        newline = file_newline(resolved)
        write_text_preserving_original(resolved, updated, newline=newline)
    except (UnicodeEncodeError, ValueError, OSError) as e:
        yield Message("system", f"hashline_edit: write failed: {e}")
        return

    # Update snapshot for the new content
    store_snapshot(str(resolved), updated)

    n = len(ops)
    suffix = " (recovered via 3-way merge)" if merge_recovered else ""
    yield Message(
        "system",
        f"hashline_edit applied to `{resolved}` ({n} operation{'s' if n != 1 else ''}){suffix}",
    )


tool = ToolSpec(
    name="hashline_edit",
    desc="Apply snapshot-anchored line-range edits to a file (use after `read`)",
    instructions=instructions,
    instructions_format=instructions_format,
    examples=examples,
    execute=execute_hashline_edit,
    block_types=["hashline_edit"],
    disabled_by_default=True,
    requires_tools=["read"],  # snapshot tags come from the read tool
    parameters=[
        Parameter(
            name="path",
            type="string",
            description="Path of the file to edit.",
            required=True,
        ),
        Parameter(
            name="edit",
            type="string",
            description=(
                "Edit block beginning with [PATH#TAG] then PUT/CUT operations. "
                "Content lines are prefixed with +."
            ),
            required=True,
        ),
    ],
    hints=frozenset({"file-ops", "destructive"}),
)

__doc__ = tool.get_doc(__doc__)
