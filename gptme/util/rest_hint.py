"""When to tell the model that ``convert`` can read past a shown document."""

import re
import shutil
from pathlib import Path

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


def _convert_reads_on(path: Path) -> bool:
    """Whether ``convert`` gets past the point where the reader stopped."""
    from ..tools.convert import _reads_built_in  # fmt: skip

    suffix = path.suffix.lower()
    if suffix == ".pdf":
        return shutil.which("pdftotext") is not None
    # Its Word converter has no such limit, nor has LibreOffice; the others use
    # the same reader.
    return suffix == ".docx" or not _reads_built_in(path)


def _convert_refuses(path: Path) -> bool:
    """Whether ``convert`` turns the file down for its unpacked size."""
    from ..tools.convert import _package_size_error  # fmt: skip

    return _package_size_error(path) is not None


def _with_rest_hint(block: str, path: Path, *, name_path: bool = False) -> str:
    """Point at ``convert`` when it has more than this block shows.

    Cut for length: ``convert`` writes the whole extraction. Stopped by the
    reader: only some converters read on. With both, and one that doesn't, it
    still has more than is shown here, but not the end of the document. A file
    it refuses gets no hint, whatever was cut. ``name_path`` says which file to
    convert, for a block whose label names another one.
    """
    end = block[-400:]
    cut = "[Content truncated from " in end
    stopped = _STOPPED.search(end)
    reads_on = stopped is not None and _convert_reads_on(path)
    if not (cut or reads_on) or not has_tool("convert"):
        return block
    if _convert_refuses(path):
        return block
    rest = "the rest"
    if stopped and not reads_on:
        what = "pages that were" if "pages " in stopped[0] else "text that was"
        rest = f"the rest of the {what} read"
    source = f"`{path}` as `input_path` and " if name_path else ""
    return block + (
        f"\n\nThis is only the beginning. For {rest}, call the `convert` tool "
        f"with {source}a temporary `.txt` file as `output_path`, and search that file."
    )
