"""Split a parsed command into argv words, as bash would read them."""

import re
import shlex
from typing import TYPE_CHECKING

from ._credential_captured_stdin import _redirect_spans, hoisted_operands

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


def _hoisted_words(redirects: list["Node"]) -> list[str]:
    """Argv words tree-sitter folded into a hoisted redirect (`bash 2>&1 -c env`)."""
    text = b" ".join(c.text or b"" for c in hoisted_operands(redirects)).decode()
    try:
        return shlex.split(text)
    except ValueError:
        return text.split()


def _words(node: "Node") -> list[str]:
    """Read literal argv after leading assignment nodes, preserving quoted args."""
    return _split_words(node) or []


def _split_words(node: "Node") -> list[str] | None:
    """`_words`, but None when the text will not split (`$'a\\'b'`)."""
    # Slice from the name first: a redirect can precede it (`<<<env bash`).
    name = node.child_by_field_name("name")
    start = name.start_byte if name is not None else node.start_byte
    full = (node.text or b"")[start - node.start_byte :]
    removed = [
        span
        for span in _glued_descriptors(node) + _redirect_spans(node)
        if span[1] > start
    ]

    def split(edits: list[tuple[int, int, bytes]]) -> list[str] | None:
        text = full
        # Last first, so earlier offsets stay valid.
        for span_start, span_end, replacement in sorted(edits, reverse=True):
            text = text[: span_start - start] + replacement + text[span_end - start :]
        try:
            return shlex.split(text.decode())
        except ValueError:
            return None

    # shlex does not know `$'...'`, where `\\'` is a quote character rather
    # than a terminator, and it leaves the `$` and the escapes in place when
    # the string happens to split. Spell each one out as the plain word bash
    # makes of it first; with no `$'...'` word this is the same as a plain
    # split.
    try:
        ansi_edits = ansi_c_edits(node, removed, start)
    except _UnsplittableWord:
        return None
    if ansi_edits:
        return split([(s, e, b"") for s, e in removed] + ansi_edits)
    return split([(s, e, b"") for s, e in removed])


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
                return chr(int(u4 or u8, 16))
            return chr(int(octal, 8) & 0xFF)
        except (ValueError, OverflowError):
            return m.group(0)

    return _ANSI_C_ESCAPE.sub(one, body).split("\0", 1)[0]


def _ansi_c_nodes(node: "Node") -> list["Node"]:
    found, pending = [], list(node.children)
    while pending:
        child = pending.pop()
        if child.type == "ansi_c_string":
            found.append(child)
        else:
            pending.extend(child.children)
    return found


def ansi_c_edits(
    node: "Node", removed: list[tuple[int, int]], start: int
) -> list[tuple[int, int, bytes]]:
    """Edits that replace each `$'...'` in `node` with the word bash makes of it.

    Spans inside `removed` (redirects dropped from the argv) are left alone, and
    so is anything before `start` (the command name): `split` slices from there,
    so a `$'..'` in a leading assignment would get a negative offset.
    """
    edits = []
    for ansi in _ansi_c_nodes(node):
        if ansi.start_byte < start:
            continue
        if any(s <= ansi.start_byte and ansi.end_byte <= e for s, e in removed):
            continue
        body = (ansi.text or b"")[2:-1].decode(errors="replace")
        quoted = shlex.quote(_decode_ansi_c(body)).encode(errors="surrogatepass")
        edits.append((ansi.start_byte, ansi.end_byte, quoted))
    return edits
