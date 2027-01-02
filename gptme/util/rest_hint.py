"""When to tell the model that ``convert`` can read past a shown document."""

import re
import shutil

from ..tools import has_tool

# A reader writes one of these as its last line when it stops before the end.
_STOPPED = re.compile(
    r"\[\.\.\. (?:pages \d+-\d+ not read: .* was reached"
    r"|stopped after \d+ cells|text truncated)\]"
)


def _stopped_at(text: str) -> str | None:
    """That last line, if the reader stopped before the end of the document."""
    line = text.rstrip("\n").rsplit("\n", 1)[-1]
    return line if _STOPPED.fullmatch(line) else None


def _convert_reads_on(suffix: str) -> bool:
    """Whether ``convert`` gets past the point where the reader stopped."""
    if suffix == ".pdf":
        return shutil.which("pdftotext") is not None
    # Its Word converter has no such limit; the others use the same reader.
    return suffix == ".docx"


def _with_rest_hint(block: str, suffix: str) -> str:
    """Point at ``convert`` when it has more than this block shows.

    Cut for length: ``convert`` writes the whole extraction. Stopped by the
    reader: only some converters read on. With both, and one that doesn't, it
    still has more than is shown here, but not the end of the document.
    """
    end = block[-400:]
    cut = "[Content truncated from " in end
    stopped = _STOPPED.search(end)
    reads_on = stopped is not None and _convert_reads_on(suffix.lower())
    if not (cut or reads_on) or not has_tool("convert"):
        return block
    rest = "the rest"
    if stopped and not reads_on:
        what = "pages that were" if "pages " in stopped[0] else "text that was"
        rest = f"the rest of the {what} read"
    return block + (
        f"\n\nThis is only the beginning. For {rest}, call the `convert` tool "
        "with a temporary `.txt` file as `output_path`, and search that file."
    )
