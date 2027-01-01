"""When to tell the model that ``convert`` can read past a shown document."""

import re
import shutil

from ..tools import has_tool

# A PDF reader writes this as its last line when it stops before the last page.
_PAGES_STOPPED = re.compile(r"\[\.\.\. pages \d+-\d+ not read: .* was reached\]")


def _pages_stopped_at(text: str) -> str | None:
    """That last line, if this extraction stopped before the last page."""
    line = text.rstrip("\n").rsplit("\n", 1)[-1]
    return line if _PAGES_STOPPED.fullmatch(line) else None


def _with_rest_hint(block: str) -> str:
    """Point at ``convert`` when it can read past what this block shows.

    The length cap used to delete the page-limit line and then append its own
    note, so the hint fired with no ``pdftotext`` and ``convert`` stopped on
    the same pages. With the line kept, the hint waits for ``pdftotext``. A
    document read to the end and then cut for length still gets the hint:
    ``convert`` writes that whole extraction.
    """
    end = block[-400:]
    if _PAGES_STOPPED.search(end):
        more = shutil.which("pdftotext") is not None
    else:
        more = "[Content truncated from " in end
    if not more or not has_tool("convert"):
        return block
    return block + (
        "\n\nThis is only the beginning. For the rest, call the `convert` tool "
        "with a temporary `.txt` file as `output_path`, and search that file."
    )
