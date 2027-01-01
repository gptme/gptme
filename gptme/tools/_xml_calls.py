"""Read ``<tool-use>`` calls from the text of a message, with their content as written.

An HTML or XML parser is the wrong tool for the content of a call. Models rarely
escape it, so ``<h1>`` in a saved page is taken for markup and dropped, ``<<EOF``
becomes ``<`` and ``&copy=2`` in a URL becomes ``©=2``.
"""

from __future__ import annotations

import re
from html import unescape
from typing import TYPE_CHECKING, NamedTuple

if TYPE_CHECKING:
    from collections.abc import Generator

# Blocks at the top level of a message. What stands inside one belongs to it.
_BLOCK = re.compile(
    r"<!--.*?-->|<!\[CDATA\[.*?\]\]>"
    # A CDATA section may hold a closing tag, so it is skipped as a whole. Atomic,
    # so that a block that never closes does not backtrack through every ]]>.
    r"|<tool-use>(?P<tool_use>(?:(?><!\[CDATA\[.*?\]\]>)|(?!<!\[CDATA\[.*?\]\]>).)*?)</tool-use>"
    r"|(?P<function_calls><function_calls>.*?</function_calls>)",
    re.DOTALL,
)
_OPEN_TAG = re.compile(
    r"""\s*(?P<tag><(?P<name>[A-Za-z][\w.-]*)"""
    r"""(?P<attrs>(?:\s+[\w-]+\s*=\s*(?:"[^"]*"|'[^']*'))*)\s*(?P<empty>/?)>)"""
)
_ATTR_VALUE = re.compile(r"""=\s*(?:"([^"]*)"|'([^']*)')""")
_CDATA = re.compile(r"<!\[CDATA\[((?:(?!\]\]>).)*)\]\]>", re.DOTALL)
# What gptme and models escape in a call. Others, like &nbsp;, are content.
_ESCAPED = re.compile(r"&(?:amp|lt|gt|quot|apos|#\d+|#[xX][0-9a-fA-F]+);")


class XmlCall(NamedTuple):
    tool: str
    args: list[str]
    content: str
    start: int


def _decode(text: str) -> str:
    return _ESCAPED.sub(lambda m: unescape(m.group()), text)


def trim_content(text: str) -> str:
    """Drop the layout around the content of a call, but keep its indentation.

    The first line of an appended method is as indented as the rest of it: a plain
    ``strip()`` would move that line, and the method, out of its class. A single
    space between the tag and text on the same line separates them.
    """
    if "\n" not in text:
        return text.strip()
    lines = text.rstrip().split("\n")
    if re.match(r" \S", lines[0]):
        lines[0] = lines[0][1:]
    while lines and not lines[0].strip():
        del lines[0]
    return "\n".join(lines)


def _read_calls(body: str, offset: int) -> list[XmlCall] | None:
    """The calls in a ``<tool-use>`` body, or None if it isn't a row of closed tags."""
    calls = []
    pos = 0
    while body[pos:].strip():
        tag = _OPEN_TAG.match(body, pos)
        if tag is None:
            return None
        pos = tag.end()
        content = ""
        if not tag["empty"]:
            # The content may hold the same closing tag: the call ends at the one
            # that another call or the end of the block follows.
            close = re.compile(rf"</{re.escape(tag['name'])}\s*>(?=\s*(?:<[A-Za-z]|$))")
            end = close.search(body, pos)
            if end is None:
                return None
            content = body[pos : end.start()]
            # A closing tag can't occur in escaped content, so this was written as
            # is, and an &lt; in it is meant: a page that shows a code sample.
            if cdata := _CDATA.fullmatch(content.strip()):
                content = cdata[1]
            elif not re.search(r"</[A-Za-z]", content):
                content = _decode(content)
            content = trim_content(content)
            pos = end.end()
        args = [_decode(a or b) for a, b in _ATTR_VALUE.findall(tag["attrs"])]
        calls.append(XmlCall(tag["name"], args, content, offset + tag.start("tag")))
    return calls


def iter_xml_blocks(
    message: str,
) -> Generator[tuple[int, str, list[XmlCall] | None], None, None]:
    """``(start, text, calls)`` for each block of calls in ``message``.

    ``calls`` is None for a block that only a lenient parser can read: a malformed
    one, or ``<function_calls>``, where tags in the body name the parameters.
    """
    for block in _BLOCK.finditer(message):
        if block["tool_use"] is not None:
            calls = _read_calls(block["tool_use"], block.start("tool_use"))
            yield block.start(), block.group(), calls
        elif block["function_calls"]:
            yield block.start(), block.group(), None
