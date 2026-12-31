"""Where a syntactic block ends, for ``hashline_edit``'s ``PUT N*``.

``resolve_block_end`` takes the lines of a file and a start line and returns the
block's last line. It works on indentation, brackets and quotes for Python, Rust,
shell and C-like code, and reads no files.
"""

from __future__ import annotations

import functools
import re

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


def resolve_block_end(file_lines: list[str], start: int) -> int:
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
