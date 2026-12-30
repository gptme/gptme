"""Notice when a command drops pictures or charts from an Excel file.

Libraries that load a workbook and save it again leave out what they don't
know, without an error: openpyxl drops text boxes and shapes, pictures unless
Pillow is installed, and macros unless told to keep them. The command succeeds
and the model reports success, while the user's logo is gone.
"""

import re
import tempfile
import zipfile
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

_EXT = re.compile(r"\.xls[xm](?![\w.-])", re.IGNORECASE)
# cp, mv or git replace a file on purpose; a program that edits it does not.
_EDITOR = re.compile(r"\bpython|\.py\b|openpyxl|soffice|libreoffice", re.IGNORECASE)
_CD = re.compile(r"""\bcd\s+(?:'([^'\n]+)'|"([^"\n]+)"|((?:\\ |[^\s'";&|])+))""")
_ENDS_WORD = frozenset(" \t\r\n'\"`=(),;|&<>")

_CHART = re.compile(r"xl/charts/chart[^/]*\.xml")
# The .vml ones hold the pictures of page headers and footers.
_DRAWING = re.compile(r"xl/drawings/(?:drawing[^/]*\.xml|vmlDrawing[^/]*\.vml)")
_PICTURE = re.compile(rb"<(?:(?:\w+:)?pic|v:imagedata)[\s>]")
_SHAPE = re.compile(rb"<(?:\w+:)?sp[\s>]")

_MAX_NAMES = 20
_MAX_NAME_LENGTH = 500
_MAX_TOTAL_BYTES = 40 * 1024 * 1024
_MAX_DRAWING_BYTES = 10 * 1024 * 1024


@dataclass
class Workbook:
    data: bytes
    parts: dict[str, int]


def _without_fallbacks(xml: bytes) -> bytes:
    """Leave out what older programs show instead of a newer chart or shape."""
    return b"".join(
        piece.partition(b"<mc:Fallback")[0] for piece in xml.split(b"</mc:Fallback>")
    )


def _count_parts(path: Path) -> dict[str, int] | None:
    """What a person would miss in the file, or None if it can't be read."""
    try:
        with zipfile.ZipFile(path) as zf:
            names = zf.namelist()
            drawings = [name for name in names if _DRAWING.fullmatch(name)]
            if sum(zf.getinfo(n).file_size for n in drawings) > _MAX_DRAWING_BYTES:
                return None
            xml = [_without_fallbacks(zf.read(name)) for name in drawings]
    except Exception:  # damaged or encrypted zips fail in many ways
        return None
    return {
        "picture": sum(len(_PICTURE.findall(x)) for x in xml),
        "chart": sum(bool(_CHART.fullmatch(name)) for name in names),
        "shape or text box": sum(len(_SHAPE.findall(x)) for x in xml),
        "macro project": sum(name == "xl/vbaProject.bin" for name in names),
    }


def _names_in(command: str) -> Iterator[str]:
    """File names ending in .xlsx or .xlsm, quoted or not.

    Walks back from each ending, so that a long command costs next to nothing.
    """
    for match in _EXT.finditer(command):
        end = match.end()
        earliest = max(0, match.start() - _MAX_NAME_LENGTH)
        quote = command[end : end + 1]
        if quote and quote in "'\"":
            start = command.rfind(quote, earliest, end) + 1
            name = command[start:end]
            if start and "\n" not in name:
                yield name
            # It may also be the last word of a quoted command: go on.
        start = match.start()
        while start > earliest and (
            command[start - 1] not in _ENDS_WORD or command[start - 2 : start] == "\\ "
        ):
            start -= 1
        yield command[start:end]


def _path(name: str) -> Path:
    name = re.sub(r"^\$(?:PWD|\{PWD\})/", "", name).replace("\\ ", " ")
    try:
        return Path(name).expanduser()
    except RuntimeError:  # no such ~user
        return Path(name)


def workbooks_in(command: str, cwd: Path) -> dict[Path, Workbook]:
    """The Excel files a command is about to work on, as they are now."""
    found: dict[Path, Workbook] = {}
    if not _EXT.search(command) or not _EDITOR.search(command):
        return found
    folders = [cwd]
    for match in _CD.finditer(command):
        name = next(group for group in match.groups() if group)
        folders.append(folders[-1] / _path(name))
        if len(folders) == _MAX_NAMES:
            break
    total = 0
    seen: set[str] = set()
    for name in _names_in(command):
        if name in seen:
            continue
        seen.add(name)
        if len(seen) > _MAX_NAMES:
            break
        for folder in folders:
            try:
                path = (folder / _path(name)).resolve()
                if path in found or not path.is_file():
                    continue
                total += path.stat().st_size
                if total > _MAX_TOTAL_BYTES:
                    return found
                parts = _count_parts(path)
                if parts and any(parts.values()):
                    found[path] = Workbook(path.read_bytes(), parts)
            except (OSError, RuntimeError, ValueError):
                continue
    return found


def lost_parts_note(before: dict[Path, Workbook]) -> str:
    """Say what is gone from the files, and where they are as they were."""
    notes = []
    for path, old in before.items():
        parts = _count_parts(path)
        if parts is None:
            continue
        lost = [
            f"{count - parts[kind]} of {count} {kind}{'' if count == 1 else 's'}"
            for kind, count in old.parts.items()
            if parts[kind] < count
        ]
        if not lost:
            continue
        try:
            copy = Path(tempfile.mkdtemp(prefix="gptme-workbook-")) / path.name
            copy.write_bytes(old.data)
            kept = f" The file as it was before: `{copy}`."
        except OSError:
            kept = ""
        notes.append(f"`{path}` lost {', '.join(lost)}.{kept}")
    if not notes:
        return ""
    return (
        "Warning: after this command, content is missing from an Excel file.\n"
        + "\n".join(notes)
        + "\nLibraries such as openpyxl drop what they don't know when they save. "
        "Unless this was intended, start again from the earlier file and change "
        "only the needed XML inside the zip, or tell the user what is missing."
    )
