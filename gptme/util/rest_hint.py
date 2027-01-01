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

    Cut for length: ``convert`` writes the whole extraction. Stopped at the page
    or time limit: it reads on only with ``pdftotext``. With both and without
    ``pdftotext`` it still has more than is shown here, but not the last pages.
    """
    end = block[-400:]
    cut = "[Content truncated from " in end
    stopped = _PAGES_STOPPED.search(end) is not None
    reads_on = stopped and shutil.which("pdftotext") is not None
    if not (cut or reads_on) or not has_tool("convert"):
        return block
    rest = (
        "the rest of the pages that were read"
        if stopped and not reads_on
        else "the rest"
    )
    return block + (
        f"\n\nThis is only the beginning. For {rest}, call the `convert` tool "
        "with a temporary `.txt` file as `output_path`, and search that file."
    )
