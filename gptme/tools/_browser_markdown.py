"""Turn a web page's HTML into the Markdown the assistant reads."""

import re
from typing import Any

from bs4 import BeautifulSoup
from markdownify import ATX, MarkdownConverter


class _Converter(MarkdownConverter):
    def convert_pre(self, el: Any, text: str, parent_tags: set[str]) -> str:
        # Code that contains a fence needs a longer one around it.
        fence = "`" * max([3, *(len(run) + 1 for run in re.findall("`{3,}", text))])
        code = text.strip("\n")
        return f"\n\n{fence}{_code_language(el)}\n{code}\n{fence}\n\n" if code else ""


def _code_language(pre: Any) -> str:
    for tag in (pre, *pre.select("code")):
        for name in tag.get("class", []):
            if name.startswith("language-"):
                return name.removeprefix("language-")
    return ""


def convert(html: str) -> str:
    """Convert HTML to Markdown, keeping code literal and dropping presentation."""
    soup = BeautifulSoup(html, "html.parser")
    for image in soup.select('img[src^="data:" i]'):
        image.decompose()

    # A table with tables inside arranges the page; it doesn't hold data.
    for table in soup.select("table:has(table)"):
        cells = table.select("caption, thead, tbody, tfoot, tr, td, th")
        for part in [c for c in cells if c.find_parent("table") is table]:
            part.name = "div"
        table.name = "div"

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
