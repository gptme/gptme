"""Turn a web page's HTML into the Markdown the assistant reads."""

import re
from typing import Any
from urllib.parse import urljoin

from bs4 import BeautifulSoup, Declaration, ProcessingInstruction
from markdownify import ATX, MarkdownConverter


class _Converter(MarkdownConverter):
    def convert_pre(self, el: Any, text: str, parent_tags: set[str]) -> str:
        if parent_tags & {"td", "th"}:
            # Keep the indentation: code viewers put each line in a cell of its own.
            return _inline_code(text.strip("\n"))
        # Code that contains a fence needs a longer one around it.
        fence = "`" * max([3, *(len(run) + 1 for run in re.findall("`{3,}", text))])
        code = text.strip("\n")
        return f"\n\n{fence}{_code_language(el)}\n{code}\n{fence}\n\n" if code else ""

    # A bare | would end the cell, also inside code. Tables in Markdown want it as \|.
    def convert_td(self, el: Any, text: str, parent_tags: set[str]) -> str:
        return super().convert_td(el, text.replace("|", r"\|"), parent_tags)  # type: ignore[misc]

    def convert_th(self, el: Any, text: str, parent_tags: set[str]) -> str:
        return super().convert_th(el, text.replace("|", r"\|"), parent_tags)  # type: ignore[misc]


def _inline_code(code: str) -> str:
    """One line of code for a table cell, where a fence would become part of the code."""
    if not code.strip():
        return ""
    # Backticks inside need a longer run around them, and a space at the edges.
    ticks = "`" * (1 + max(map(len, re.findall("`+", code)), default=0))
    pad = " " if "`" in (code[0], code[-1]) else ""
    return f" {ticks}{pad}{code}{pad}{ticks} "


def _code_language(pre: Any) -> str:
    for tag in (pre, *pre.select("code")):
        for name in tag.get("class", []):
            # Anything but a plain name, like a backtick, could break the fence.
            if match := re.fullmatch(r"language-([\w+#.-]+)", name):
                return match[1]
    return ""


_TABLE_PARTS = {"caption", "thead", "tbody", "tfoot", "tr", "td", "th"}


def _unwrap_layout_tables(soup: BeautifulSoup) -> None:
    """Turn tables that can't be Markdown tables into plain blocks.

    A table with tables inside arranges the page; it doesn't hold data. And a cell
    is one line in Markdown, which would destroy code of several lines.
    """
    # One walk, parents first: nested tables must not be searched again and again.
    table_of: dict[int, Any] = {}  # the table each tag is in
    in_code: set[int] = set()
    parts = []
    layout = {}
    for tag in soup.find_all(True):
        parent: Any = tag.parent  # never None: the soup itself is not in the list
        table = parent if parent.name == "table" else table_of.get(id(parent))
        table_of[id(tag)] = table
        if id(parent) in in_code:
            in_code.add(id(tag))
        elif tag.name == "pre":
            in_code.add(id(tag))
            if table is not None and (
                "\n" in tag.get_text().strip("\n") or tag.find("br")
            ):
                layout[id(table)] = table
        if table is not None and tag.name == "table":
            layout[id(table)] = table
        elif table is not None and tag.name in _TABLE_PARTS:
            parts.append((tag, table))
    for tag, table in parts:
        if id(table) in layout:
            tag.name = "div"
    for table in layout.values():
        table.name = "div"


def convert(html: str, base_url: str = "") -> str:
    """Convert HTML to Markdown, keeping code literal and dropping presentation.

    With ``base_url``, links are made absolute so that they can be followed.
    """
    soup = BeautifulSoup(html, "html.parser")
    if base_url:
        for link in soup.select("a[href]"):
            href = str(link["href"])
            if not href.startswith("#"):
                try:
                    link["href"] = urljoin(base_url, href)
                except ValueError:
                    pass  # a broken link stays as written
    for image in soup.select('img[src^="data:" i]'):
        image.decompose()
    # The <?xml ...?> in front of an inline icon is not text.
    for node in soup.find_all(
        string=lambda s: isinstance(s, (Declaration, ProcessingInstruction))
    ):
        node.extract()

    _unwrap_layout_tables(soup)

    try:
        return _Converter(
            heading_style=ATX,
            # For reading, not for rendering: leave snake_case and 2*3 as they are.
            escape_asterisks=False,
            escape_underscores=False,
        ).convert_soup(soup)
    except RecursionError:
        # Tags nested hundreds of levels deep. The text is still worth having.
        return soup.get_text("\n", strip=True)
