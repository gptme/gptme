"""Bash brace expansion of a command's words, before anything else reads them.

Bash expands ``{a,b}`` first and by text alone, so the result is a command that the
other checks can read: ``grep --include=*.{py,env}`` has two filters, and in
``grep --exclude {a,b} src`` the ``b`` is the pattern.
"""

import re
from itertools import groupby, product
from typing import Any

from ._bash_parse import parse_readings
from ._credential_captured_stdin import hoisted_operands

# Words that the braces of one script may add. A command beyond that is not expanded.
_WORD_LIMIT = 1024
# A longer range is judged by its two ends: `{1..5000}` names no secret by itself.
_RANGE_LIMIT = 64
# Braces inside a substitution inside braces need another pass.
_PASSES = 3
_RANGE = re.compile(r"(-?\d+|[A-Za-z])\.\.(-?\d+|[A-Za-z])(?:\.\.(-?\d+))?", re.ASCII)
# bash leaves a range alone when a number in it needs more than 64 bits.
_INT64 = range(-(2**63), 2**63)
# Words that are plain arguments when they come out of braces, but not when the
# expanded text is read again: `echo {x,#}; cat a` has no comment in it.
_SPECIAL = re.compile(
    r"#.*|[0-9]+|!|[{}]|\[\[|\]\]|if|then|elif|else|fi|for|while|until|do|done|case|"
    r"esac|in|select|function|time|coproc",
    re.DOTALL,
)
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
    # int() refuses very long numbers. Leading zeros don't count.
    if any(len(v.lstrip("-0")) > 19 for v in match.groups("")):
        return None
    first, last = (ord(v) if letters else int(v) for v in match.group(1, 2))
    step = int(match[3] or 1)
    if any(v not in _INT64 for v in (first, last, step)):
        return None
    step = abs(step) or 1
    values = (
        range(first, last + 1, step) if first <= last else range(first, last - 1, -step)
    )
    # Not len(values), which fails for more than 2**63 values.
    few = abs(last - first) // step < _RANGE_LIMIT
    chosen = list(values) if few else [values[0], values[-1]]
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


def _word_groups(root: Any) -> list[tuple[Any, list[Any]]]:
    """Each command with its words, and each redirect with those it holds."""
    groups: list[tuple[Any, list[Any]]] = []
    pending = [root]
    while pending:
        node = pending.pop()
        pending.extend(node.named_children)
        if node.type == "command":
            names = node.children_by_field_name("name")
            groups.append((node, [*names, *node.children_by_field_name("argument")]))
        elif node.type == "command_name" and node.parent.type != "command":
            groups.append((node, [node]))  # all there is of `{cat,a}`
        elif node.type.endswith("_redirect"):
            groups.append((node, hoisted_operands([node])))
    return groups


def _expand_words(source: bytes, nodes: list[Any]) -> dict[int, tuple[int, list[str]]]:
    """The words that braces change, as start -> (end, what they expand to)."""
    spans: list[tuple[int, int]] = []
    for node in sorted(nodes, key=lambda n: n.start_byte):
        start = node.start_byte
        if node.type == "command_name":
            # tree-sitter reads the brace that starts `{cat,a}` as a block's.
            while source[start - 1 : start] == b"{":
                start -= 1
        if spans and spans[-1][1] == start:
            # One word that tree-sitter took apart, as in `{a,b}\,c`.
            start = spans.pop()[0]
        spans.append((start, node.end_byte))
    found: dict[int, tuple[int, list[str]]] = {}
    for start, end in spans:
        if b"{" not in source[start:end]:
            continue
        # A stray brace makes one node of `} {a,b}`, with the space in it.
        text = source[start:end].decode(errors="surrogateescape")
        for blank, group in groupby(_pieces(text), key=str.isspace):
            word = "".join(group)
            end = start + len(word.encode(errors="surrogateescape"))
            if not blank and (expanded := expand_word(word)) != [word]:
                found[start] = (end, expanded)
            start = end
    return found


def expand_braces(source: bytes) -> tuple[bytes, set[bytes]]:
    """*source* with the braces in its commands' words expanded.

    Also returns the text of every command and redirect left as written, because
    its braces expand to more words than are judged.
    """
    unjudged: set[bytes] = set()
    for _ in range(_PASSES):
        if b"{" not in source:
            break
        edits: dict[int, tuple[int, list[str]]] = {}
        total = 0
        for root in parse_readings(source):
            # Both readings have the same byte offsets, see without_closes().
            for node, words in _word_groups(root):
                try:
                    changed = _expand_words(source, words)
                except (TooManyWords, RecursionError):
                    unjudged.add(node.text or b"")
                    continue
                added = sum(len(w) for at, (_, w) in changed.items() if at not in edits)
                if total + added > _WORD_LIMIT:
                    unjudged.add(node.text or b"")
                    continue
                total += added
                edits.update(changed)
        if not edits:
            break
        out, position = b"", 0
        for start, (end, expanded) in sorted(edits.items()):
            if start < position:  # inside a word that was just replaced
                continue
            text = " ".join("\\" + w if _SPECIAL.fullmatch(w) else w for w in expanded)
            out += source[position:start] + text.encode(errors="surrogateescape")
            position = end
        source = out + source[position:]
    return source, unjudged
