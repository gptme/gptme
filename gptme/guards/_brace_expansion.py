"""Bash brace expansion of a command's words, before anything else reads them.

Bash expands ``{a,b}`` first and by text alone, so the result is a command that the
other checks can read: ``grep --include=*.{py,env}`` has two filters, and in
``grep --exclude {a,b} src`` the ``b`` is the pattern.
"""

import re
import shlex
from itertools import groupby, product
from typing import Any

from ._bash_parse import parse_readings
from ._credential_captured_stdin import hoisted_operands

# Words that the braces of one script may add. A command beyond that is not expanded.
_WORD_LIMIT = 1024
# Characters that one word may become: a long substitution is copied with each word.
_SIZE_LIMIT = 2**18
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


# Quotes and escapes that open something and never close it. The words of a command
# have none, until a range such as `{Z..a}` makes a backslash or a backtick.
_STRAY = frozenset("\\`'\"")
_BACKTICKS = re.compile(r"\\.|`((?:\\.|[^`\\])*)`|`", re.DOTALL)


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
    # Any of them can be a link to a secret file, so none is left out.
    # Not len(values), which fails for more than 2**63 values.
    if abs(last - first) // step >= _WORD_LIMIT:
        raise TooManyWords
    if letters:
        return [chr(v) for v in values]
    padded = any(re.match(r"-?0\d", v) for v in match.group(1, 2))
    width = max(map(len, match.group(1, 2))) if padded else 0
    return [f"{v:0{width}d}" for v in values]


def _alternatives(pieces: list[str], start: int) -> tuple[list[str], int] | None:
    """The expanded alternatives of the group opening at *start*, and its end."""
    depth = 0
    cuts = [start]
    dots = False
    for index in range(start, len(pieces)):
        if pieces[index] == "{":
            depth += 1
        elif pieces[index] == "}" and depth > 1:
            depth -= 1
        elif pieces[index] == "}" and (dots or len(cuts) > 1):
            break
        # Without a comma or ".." before it, that brace is text: `{x},y}` is `x} y`.
        elif pieces[index] == "," and depth == 1:
            cuts.append(index)
        elif pieces[index : index + 2] == [".", "."] and depth == 1:
            dots |= pieces[index + 2 : index + 3] != ["}"]
    else:
        return None
    body = "".join(pieces[start + 1 : index])
    # Any comma makes it a list, also one in quotes or in braces of its own:
    # `{a..{b,c}}` is `a..b a..c`.
    if len(cuts) == 1 and "," not in re.sub(r"\\.", "", body, flags=re.DOTALL):
        # What is no range stays as it is, with the braces in it.
        return _range(body) or ["{" + body + "}"], index
    ends = [*cuts[1:], index]
    found: list[str] = []
    for cut, end in zip(cuts, ends, strict=True):
        found.extend(_expand_pieces(pieces[cut + 1 : end]))
    return found, index


def _expand_pieces(pieces: list[str]) -> list[str]:
    factors: list[list[str]] = []
    index = 0
    total = 1
    begins = True  # nothing before it, or only a group
    while index < len(pieces):
        group = None
        # `{}` is text there, but `q{},a}` is `q} qa`.
        if pieces[index] == "{" and not (begins and pieces[index + 1 :][:1] == ["}"]):
            group = _alternatives(pieces, index)
        begins = group is not None
        values, index = group or ([pieces[index]], index)
        index += 1
        factors.append(values)
        total *= len(values)
        if total > _WORD_LIMIT:
            raise TooManyWords
    if total > 1 and total * sum(map(len, pieces)) > _SIZE_LIMIT:
        raise TooManyWords
    return ["".join(parts) for parts in product(*factors)]


def expand_word(word: str) -> list[str]:
    """The words, still quoted, that bash makes of *word* by brace expansion."""
    if "{" not in word:
        return [word]
    pieces = _pieces(word)
    # An empty alternative that stands alone (`{a,}`) is no word at all.
    words = [w for w in _expand_pieces(pieces) if w]
    # Text that was read wrong, such as `"$(echo '"')"`, is left as it is.
    return words if _STRAY.intersection(pieces) else [_close(w, pieces) for w in words]


def _close(word: str, written: list[str]) -> str:
    """*word* with nothing left open that would take in the words after it.

    Bash has already split the words. So a quote that opens here ends with the word, a
    space stays in it, a backslash at its end is nothing and a backtick there is a
    character. Otherwise a backslash escapes and a pair of backticks runs a command,
    which can have quotes of its own open. *written* is the word before expansion.
    """
    pieces = _pieces(word)
    closed = ""
    for index, piece in enumerate(pieces):
        if piece == "'":
            closed += "".join(pieces[index:]) + piece
            break
        if piece == '"':
            rest = "".join(pieces[index:])
            if pieces[-1] == "\\":
                rest = rest[:-1]
            closed += _BACKTICKS.sub(_as_script, rest) + piece
            break
        if piece[0] == "`" and piece not in written:
            closed += _BACKTICKS.sub(_as_script, piece)
        elif piece != "\\":  # a stray one is the last piece
            closed += "\\" + piece if piece.isspace() else piece
    return closed or "''"


def _as_script(match: re.Match[str]) -> str:
    """A pair of backticks as a script of its own, and a single one as a character."""
    if match[1] is None:
        return match[0] if match[0] != "`" else "\\`"
    script = re.sub(r"\\([\\$`])", r"\1", match[1])
    return f"$(bash -c {shlex.quote(script)})"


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
    its braces expand to more words than are judged or are nested too deep.
    """
    unjudged: set[bytes] = set()
    for left in range(_PASSES, -1, -1):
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
                if changed and not left:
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
