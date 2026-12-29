"""Bash brace expansion of a command's words, before anything else reads them.

Bash expands ``{a,b}`` first and by text alone, so the result is a command that the
other checks can read: ``grep --include=*.{py,env}`` has two filters, and in
``grep --exclude {a,b} src`` the ``b`` is the pattern.
"""

import re
from itertools import product
from typing import Any

from ._bash_parse import parse_readings
from ._credential_captured_stdin import hoisted_operands

# Words that one command block may expand to. More than that is not judged.
_WORD_LIMIT = 1024
# A longer range is judged by its two ends: `{1..5000}` names no secret by itself.
_RANGE_LIMIT = 64
# Braces inside a substitution inside braces need another pass.
_PASSES = 3
_RANGE = re.compile(r"(-?\d+|[A-Za-z])\.\.(-?\d+|[A-Za-z])(?:\.\.(-?\d+))?", re.ASCII)
# Text in which bash expands no braces: escaped, quoted or a substitution's.
_OPAQUE = re.compile(
    r"""\\.|\$?"(?:\\.|[^"\\])*"|\$'(?:\\.|[^'\\])*'|'[^']*'|`(?:\\.|[^`\\])*`""",
    re.DOTALL,
)


class TooManyWords(ValueError):
    """The braces expand to more words than are judged."""


def _pieces(word: str) -> list[str]:
    """Split *word* into single characters and opaque pieces."""
    pieces: list[str] = []
    index = 0
    while index < len(word):
        if match := _OPAQUE.match(word, index):
            end = match.end()
        elif word.startswith(("${", "$("), index):
            opening = word[index + 1]
            closing = {"{": "}", "(": ")"}[opening]
            depth, end = 1, index + 2
            while end < len(word) and depth:
                if match := _OPAQUE.match(word, end):
                    end = match.end()
                    continue
                depth += {opening: 1, closing: -1}.get(word[end], 0)
                end += 1
        else:
            end = index + 1
        pieces.append(word[index:end])
        index = end
    return pieces


def _range(body: str) -> list[str] | None:
    """The values of ``1..5``, ``a..e`` or ``01..10..3``, or None for other text."""
    match = _RANGE.fullmatch(body)
    if match is None or match[1].isalpha() != match[2].isalpha():
        return None
    letters = match[1].isalpha()
    first, last = (ord(v) if letters else int(v) for v in match.group(1, 2))
    step = abs(int(match[3] or 1)) or 1
    values = (
        range(first, last + 1, step) if first <= last else range(first, last - 1, -step)
    )
    chosen = list(values) if len(values) <= _RANGE_LIMIT else [values[0], values[-1]]
    if letters:
        return [chr(v) for v in chosen]
    padded = any(re.match(r"-?0\d", v) for v in match.group(1, 2))
    width = max(map(len, match.group(1, 2))) if padded else 0
    return [f"{v:0{width}d}" for v in chosen]


def _alternatives(pieces: list[str], start: int) -> tuple[list[str], int] | None:
    """The expanded alternatives of the group opening at *start*, and its end."""
    depth = 0
    cuts = [start]
    for index in range(start, len(pieces)):
        if pieces[index] == "{":
            depth += 1
        elif pieces[index] == "," and depth == 1:
            cuts.append(index)
        elif pieces[index] == "}":
            depth -= 1
            if depth == 0:
                break
    else:
        return None
    if len(cuts) == 1:
        values = _range("".join(pieces[start + 1 : index]))
        return (values, index) if values else None
    ends = [*cuts[1:], index]
    found: list[str] = []
    for cut, end in zip(cuts, ends, strict=True):
        found.extend(_expand_pieces(pieces[cut + 1 : end]))
    return found, index


def _expand_pieces(pieces: list[str]) -> list[str]:
    factors: list[list[str]] = []
    index = 0
    total = 1
    while index < len(pieces):
        group = _alternatives(pieces, index) if pieces[index] == "{" else None
        values, index = group or ([pieces[index]], index)
        index += 1
        factors.append(values)
        total *= len(values)
        if total > _WORD_LIMIT:
            raise TooManyWords
    return ["".join(parts) for parts in product(*factors)]


def expand_word(word: str) -> list[str]:
    """The words, still quoted, that bash makes of *word* by brace expansion."""
    if "{" not in word:
        return [word]
    # An empty alternative that stands alone (`{a,}`) is no word at all.
    return [w for w in _expand_pieces(_pieces(word)) if w]


def _command_words(root: Any) -> list[Any]:
    words: list[Any] = []
    pending = [root]
    while pending:
        node = pending.pop()
        pending.extend(node.named_children)
        if node.type == "command":
            words.extend(node.children_by_field_name("name"))
            words.extend(node.children_by_field_name("argument"))
        elif node.type.endswith("_redirect"):
            words.extend(hoisted_operands([node]))
    return words


def expand_braces(source: bytes) -> bytes:
    """*source* with the braces in its commands' words expanded.

    Raises :class:`TooManyWords` if that gives more words than are judged.
    """
    for _ in range(_PASSES):
        if b"{" not in source:
            return source
        edits: dict[int, tuple[int, bytes]] = {}
        total = 0
        for root in parse_readings(source):
            # Both readings have the same byte offsets, see without_closes().
            for node in _command_words(root):
                raw = node.text or b""
                word = raw.decode(errors="surrogateescape")
                expanded = expand_word(word)
                if expanded != [word]:
                    total += len(expanded)
                    text = " ".join(expanded).encode(errors="surrogateescape")
                    edits[node.start_byte] = (node.end_byte, text)
        if total > _WORD_LIMIT:
            raise TooManyWords
        if not edits:
            return source
        out, position = b"", 0
        for start, (end, text) in sorted(edits.items()):
            if start < position:  # inside a word that was just replaced
                continue
            out += source[position:start] + text
            position = end
        source = out + source[position:]
    return source
