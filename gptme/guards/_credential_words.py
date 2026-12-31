"""Split a parsed command into argv words, as bash would read them."""

import re
import shlex
from typing import TYPE_CHECKING

from ._credential_captured_stdin import (
    _command_redirects,
    _redirect_spans,
    hoisted_operands,
)

if TYPE_CHECKING:
    from tree_sitter import Node

# `{fd}` before a redirect operator: bash allocates a descriptor for it, and
# tree-sitter reads it as an argument (`bash {fd}<&0`).
_FD_NAME = re.compile(rb"\{[A-Za-z_]\w*\}")


def _glued_descriptors(node: "Node") -> list[tuple[int, int]]:
    """Spans of descriptors that tree-sitter parsed as arguments.

    `bash 0< f` gives `bash` an argument `0`, which would look like a script
    (and `env 0< f` like a command). The shell runs `bash` with no argument.
    """
    numbers = [
        c
        for c in node.children
        if c.type == "number"
        or (c.type == "concatenation" and _FD_NAME.fullmatch(c.text or b""))
    ]
    if not numbers:
        return []
    root = node
    while root.parent is not None:
        root = root.parent
    source = root.text or b""
    return [
        (c.start_byte, c.end_byte)
        for c in numbers
        if source[c.end_byte - root.start_byte : c.end_byte - root.start_byte + 1]
        in {b"<", b">"}
    ]


def _hoisted_words(redirects: list["Node"]) -> list[str] | None:
    """Argv words tree-sitter folded into a hoisted redirect (`bash 2>&1 -c env`).

    Returns None when any hoisted operand cannot be normalized or split so
    callers fail closed instead of inspecting raw quoted source text.
    """
    words: list[str] = []
    for operand in hoisted_operands(redirects):
        # One operand does not show whether a secret name follows it.
        split = _split_node(operand, fold=False)
        if split is None:
            return None
        words.extend(split)
    return words


def argument_word(node: "Node") -> str:
    """The first word of `node`'s source, read as `_split_words` reads it.

    Callers that key a table by an argument's raw text and look it up with a
    word from `_split_words` need both spelled alike: plain `shlex.split` keeps
    the backslash in `".e\\<newline>nv"` that `_split_words` drops. Raises
    `ValueError`/`IndexError` as `shlex.split(...)[0]` does.
    """
    split = _split_node(node)
    if split is None:
        raise ValueError("unsplittable argument word")
    return split[0]


def _words(node: "Node") -> list[str]:
    """Read literal argv after leading assignment nodes, preserving quoted args."""
    return _split_words(node) or []


def _apply_edits(full: bytes, start: int, edits: list[tuple[int, int, bytes]]) -> bytes:
    text = full
    # Last first, so earlier offsets stay valid.
    for span_start, span_end, replacement in sorted(edits, reverse=True):
        text = text[: span_start - start] + replacement + text[span_end - start :]
    return text


_ASSIGNED = re.compile(rb"[A-Za-z_]\w*=")
_IDENTIFIER = re.compile(r"[A-Za-z_]\w*")
_SECRET_NAME = re.compile(
    r"(?:^|_)(?:KEY|TOKEN|SECRET|PASSWORD|PASSWD|CREDENTIALS?)(?:_|$)",
    re.IGNORECASE,
)
# Commands that normally print one name or path. Unquoted output can still
# split on IFS (a directory or TMPDIR with spaces, or a custom IFS), so
# `_split_words` only folds these when no trailing word is a secret name that
# an injected `printenv` could dump.
_ONE_WORD_OUTPUT = re.compile(
    rb"(?:\$\(|`)\s*(?:mktemp(?:[ \t]+[\w./=-]+)*|pwd(?:[ \t]+-[LP])?|nproc"
    rb"|git[ \t]+rev-parse[ \t]+(?:--show-toplevel|(?:--short[ \t]+)?HEAD))\s*[)`]"
)


def _assigned_substitutions(arguments: "list[Node]") -> list[tuple[int, int]]:
    """Spans of unquoted `$(mktemp -d)` and the like in `NAME=value` arguments.

    shlex would split `HOME=$(mktemp -d)` at the space, and `env` would then seem
    to have an option `-d)` and no command. Only commands that normally print one
    name or path qualify; other output is left for shlex to split as before. The
    commands inside are checked on their own, as nodes of the same tree.
    """
    return [
        (part.start_byte, part.end_byte)
        for argument in arguments
        if argument.type == "concatenation" and _ASSIGNED.match(argument.text or b"")
        for part in argument.children
        if part.type == "command_substitution"
        and _ONE_WORD_OUTPUT.fullmatch(part.text or b"")
    ]


def _has_secret_identifier(words: list[str]) -> bool:
    """True when any non-assignment argument is a secret-named variable."""
    return any(
        _IDENTIFIER.fullmatch(word) and _SECRET_NAME.search(word) for word in words[1:]
    )


def _redirect_has_secret_identifier(node: "Node") -> bool:
    """`_has_secret_identifier` for the arguments of command `node` that
    tree-sitter put into a redirect after it (`env A=$(pwd) 2>&1 GITHUB_TOKEN`)."""
    statement = node.parent
    # The redirect can belong to a pipeline, list or `!` that ends with `node`.
    while statement is not None and statement.type != "redirected_statement":
        if statement.end_byte != node.end_byte:
            return False
        statement = statement.parent
    if statement is None:
        return False
    hoisted = _hoisted_words(_command_redirects(statement))
    return hoisted is None or _has_secret_identifier(["", *hoisted])


class SplitWord(str):
    """The first of the `span` words into which shlex splits a word at the spaces of
    an unquoted substitution or expansion: `A=$(date -d now)`, `${x:-a b}`.

    The text alone doesn't show it: the quoted `'$('` is a word of its own.
    """

    span: int = 1


# Around such a substitution while shlex splits. Bash source can't have a NUL.
_OPEN, _CLOSE = "\0<", "\0>"
_EXPANSIONS = {
    "command_substitution",
    "process_substitution",
    "arithmetic_expansion",
    "expansion",
}


def _substitution_marks(
    node: "Node", removed: list[tuple[int, int]], start: int
) -> list[tuple[int, int, bytes]]:
    """Edits that mark the outermost unquoted `_EXPANSIONS` inside `node`."""
    edits = []
    pending = [node]
    while pending:
        cur = pending.pop()
        if cur.type in {"string", "raw_string", "ansi_c_string", "heredoc_body"}:
            continue
        if cur.type in _EXPANSIONS:
            if _in_scope(cur, start, removed):
                edits.append((cur.start_byte, cur.start_byte, _OPEN.encode()))
                edits.append((cur.end_byte, cur.end_byte, _CLOSE.encode()))
            continue
        pending.extend(cur.children)
    return edits


def _split_marked(text: str) -> list[str]:
    """`shlex.split`, with a `SplitWord` where a marked substitution was split."""
    words: list[str] = []
    first = depth = 0
    for index, marked in enumerate(shlex.split(text)):
        if depth == 0:
            first = index
        depth += marked.count(_OPEN) - marked.count(_CLOSE)
        words.append(marked.replace(_OPEN, "").replace(_CLOSE, ""))
        if depth == 0 and index > first:
            word = SplitWord(words[first])
            word.span = index + 1 - first
            words[first] = word
    return words


def _split_node(node: "Node", fold: bool = True) -> list[str] | None:
    """Split a single AST node into normalized shell words, or None if unsplittable.

    `fold` reads `NAME=$(pwd)` as one word (see `_assigned_substitutions`).
    """
    if b"\0" in (node.text or b""):
        return None
    values = _assigned_substitutions([node]) if fold else []
    try:
        edits = _word_normalizer_edits(node, values, node.start_byte)
    except _UnsplittableWord:
        return None
    edits += _substitution_marks(node, values, node.start_byte)
    edits += [(s, e, b"$()") for s, e in values]
    text = _apply_edits(node.text or b"", node.start_byte, edits)
    try:
        return _split_marked(text.decode())
    except ValueError:
        return None


def _split_words(node: "Node") -> list[str] | None:
    """`_words`, but None when the text will not split (`$'a\\'b'`)."""
    # Slice from the name first: a redirect can precede it (`<<<env bash`).
    name = node.child_by_field_name("name")
    start = name.start_byte if name is not None else node.start_byte
    full = (node.text or b"")[start - node.start_byte :]
    if b"\0" in full:
        return None
    removed = [
        span
        for span in _glued_descriptors(node) + _redirect_spans(node)
        if span[1] > start
    ]
    values = _assigned_substitutions(node.children)
    # shlex does not decode ANSI-C `$'...'` escapes (or treat `\\'` as literal),
    # keeps `\\$`/`\\` inside `"..."`, and keeps a leading `$` on locale `$"..."`.
    # Normalize all of them before splitting.
    try:
        edits = _word_normalizer_edits(node, removed + values, start)
    except _UnsplittableWord:
        return None
    edits += _substitution_marks(node, removed + values, start)
    edits += [(s, e, b"") for s, e in removed]
    edits += [(s, e, b"$()") for s, e in values]
    text = _apply_edits(full, start, edits)
    try:
        words = _split_marked(text.decode())
    except ValueError:
        return None
    if values and (
        _has_secret_identifier(words) or _redirect_has_secret_identifier(node)
    ):
        return None
    return words


# Inside double quotes bash drops a backslash before `$`, a backtick, `"`, `\`
# and a newline (the newline goes too). POSIX shlex handles `"` and `\` but
# keeps the backslash before the others.
_DQ_DROP_BACKSLASH = frozenset(b"$`")


def double_quote_edits(
    node: "Node", removed: list[tuple[int, int]], start: int
) -> list[tuple[int, int, bytes]]:
    """Edits that remove the backslashes bash removes inside `"..."` in `node`.

    shlex keeps `\\$` in `"echo \\$KEY"`, so a nested `-c` script would read
    an escaped dollar where bash hands the inner shell `echo $KEY`. Removing a
    backslash can only reveal an expansion, never hide one, so this fails
    closed for shells (csh) where the backslash would not escape at all.
    Spans are filtered as in `ansi_c_edits`.
    """
    edits = []
    for content in _double_quoted_contents(node):
        if content.start_byte < start:
            continue
        if any(s <= content.start_byte and content.end_byte <= e for s, e in removed):
            continue
        text = content.text or b""
        i = 0
        while i < len(text) - 1:
            if text[i] != ord("\\"):
                i += 1
                continue
            at = content.start_byte + i
            if text[i + 1] == ord("\n"):
                edits.append((at, at + 2, b""))
            elif text[i + 1] in _DQ_DROP_BACKSLASH:
                edits.append((at, at + 1, b""))
            i += 2
    return edits


def _double_quoted_contents(node: "Node") -> list["Node"]:
    """The literal text runs of every `"..."` string inside `node`."""
    found, pending = [], list(node.children)
    while pending:
        child = pending.pop()
        parent = child.parent
        if child.type == "string_content" and parent and parent.type == "string":
            found.append(child)
        pending.extend(child.children)
    return found


_ANSI_C_ESCAPES = {
    "a": "\a", "b": "\b", "e": "\x1b", "E": "\x1b", "f": "\f", "n": "\n",
    "r": "\r", "t": "\t", "v": "\v", "\\": "\\", "'": "'", '"': '"', "?": "?",
}  # fmt: skip
_ANSI_C_ESCAPE = re.compile(
    r"\\(?:x([0-9A-Fa-f]{1,2})|u([0-9A-Fa-f]{1,4})|U([0-9A-Fa-f]{1,8})|([0-7]{1,3})|c(\\\\|.)|(.))",
    re.DOTALL,
)


class _UnsplittableWord(ValueError):
    """A `$'..'` word whose bash decoding we refuse to emulate (fail closed)."""


def _decode_ansi_c(body: str) -> str:
    """The text bash makes of `$'body'`, e.g. `\\'` is a quote character.

    Bash keeps the result as a C string: it stops at the first NUL, whether
    that came from `\\x00`, `\\0`, `\\u0000` or `\\c@`.
    """

    def one(m: "re.Match[str]") -> str:
        hex_, u4, u8, octal, control, other = m.groups()
        if control is not None:
            if not control.isascii():
                # Bash masks only the first UTF-8 byte; `ord() & 0x1F` would mask
                # the whole code point and can fake a NUL. Refuse, don't emulate.
                raise _UnsplittableWord(m.group(0))
            return "\x7f" if control == "?" else chr(ord(control[0]) & 0x1F)
        if other is not None:
            return _ANSI_C_ESCAPES.get(other, m.group(0))
        try:
            if hex_:
                return chr(int(hex_, 16))
            if u4 or u8:
                point = int(u4 or u8, 16)
                # Lone surrogates are not UTF-8; `chr(0xD800).encode()` raises.
                # Leave the escape unchanged so data args like `$'\uD800'` split.
                if 0xD800 <= point <= 0xDFFF:
                    return m.group(0)
                return chr(point)
            return chr(int(octal, 8) & 0xFF)
        except (ValueError, OverflowError):
            return m.group(0)

    return _ANSI_C_ESCAPE.sub(one, body).split("\0", 1)[0]


def _in_scope(child: "Node", start: int, removed: list[tuple[int, int]]) -> bool:
    return child.start_byte >= start and not any(
        s <= child.start_byte and child.end_byte <= e for s, e in removed
    )


def _word_normalizer_edits(
    node: "Node", removed: list[tuple[int, int]], start: int
) -> list[tuple[int, int, bytes]]:
    """Edits that normalize bash quoting inside `node`.

    Combines `double_quote_edits` (dropping backslashes bash removes inside
    `"..."`) with decoding `$'...'` ANSI-C strings and dropping the leading `$`
    before `$"..."` locale strings. Spans inside `removed` (redirects dropped
    from argv) and anything before `start` (the command name) are left alone:
    `split` slices from `start`, so earlier edits would get a negative offset.
    Quoted strings and heredoc bodies are not descended into so literal `$'...'`
    text and nested substitutions inside double quotes stay intact.
    """
    edits = double_quote_edits(node, removed, start)
    pending = [node]
    while pending:
        cur = pending.pop()
        if cur.type == "ansi_c_string":
            if _in_scope(cur, start, removed):
                body = (cur.text or b"")[2:-1].decode(errors="replace")
                quoted = shlex.quote(_decode_ansi_c(body)).encode(
                    errors="surrogatepass"
                )
                edits.append((cur.start_byte, cur.end_byte, quoted))
            continue
        if cur.type in {"string", "raw_string", "heredoc_body"}:
            continue
        children = cur.children
        for idx, child in enumerate(children):
            if child.type == "$" and idx + 1 < len(children):
                nxt = children[idx + 1]
                if (
                    _in_scope(child, start, removed)
                    and child.end_byte == nxt.start_byte
                    and (nxt.text or b"").startswith(b'"')
                ):
                    edits.append((child.start_byte, child.end_byte, b""))
            else:
                pending.append(child)
    return edits
