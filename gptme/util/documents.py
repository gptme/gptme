"""Turn office documents (PDF, Word, Excel, PowerPoint, OpenDocument) into text.

One function, :func:`document_to_text`, used by the ``read`` tool and for files
attached to or named in a prompt. Word, Excel, PowerPoint and OpenDocument files
are zip archives of XML, read with the standard library. PDF needs ``pypdf``.

Files come from strangers, so reading is bounded: the unpacked size of the XML
parts, the number of pages and cells, and the length of the text. XML with a
DOCTYPE is refused, so no entity can expand or point outside the file. A broken
or password-protected file ends in one :class:`DocumentError` with a sentence
the model can repeat to the user.
"""

from __future__ import annotations

import re
import time
import zipfile
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import TYPE_CHECKING
from xml.etree import ElementTree as ET

if TYPE_CHECKING:
    from pathlib import Path

DOCUMENT_SUFFIXES = frozenset(
    {".pdf", ".docx", ".xlsx", ".xlsm", ".pptx", ".odt", ".ods", ".odp"}
)

MAX_PART_BYTES = 50 * 1024 * 1024  # unpacked size of one XML part
MAX_TOTAL_BYTES = 200 * 1024 * 1024  # unpacked size of all parts read
MAX_PAGES = 500
MAX_CELLS = 200_000
MAX_CHARS = 2_000_000
MAX_PDF_SECONDS = 30.0  # checked between pages; one hostile page can still take longer


class DocumentError(Exception):
    """A document could not be read; the message is meant for the user."""


@dataclass
class DocumentText:
    text: str
    summary: str  # e.g. "3 pages", "2 sheets"
    truncated: bool = False


def is_document(path: Path) -> bool:
    return path.suffix.lower() in DOCUMENT_SUFFIXES


def document_to_text(path: Path, *, formulas: bool = False) -> DocumentText:
    """Extract the text of an office document.

    Raises :class:`DocumentError` for broken, encrypted or oversized files.
    """
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        return _pdf(path)
    try:
        with zipfile.ZipFile(path) as zf:
            reader = _ZipReader(zf)
            if suffix == ".docx":
                return _docx(reader)
            if suffix in (".xlsx", ".xlsm"):
                return _xlsx(reader, formulas=formulas)
            if suffix == ".pptx":
                return _pptx(reader)
            if suffix in (".odt", ".ods", ".odp"):
                return _odf(reader)
    except DocumentError:
        raise
    except zipfile.BadZipFile:
        raise DocumentError(
            f"{path.name} is not a valid {suffix[1:].upper()} file (it may be "
            "damaged, or password-protected, which saves it in another format)."
        ) from None
    except KeyError as e:
        raise DocumentError(f"{path.name} is missing a required part: {e}") from None
    except Exception as e:
        # Malformed input can fail anywhere (a non-numeric style id, a corrupt
        # deflate stream); the caller needs one sentence, not a traceback.
        raise DocumentError(
            f"{path.name} is damaged and could not be read ({type(e).__name__})."
        ) from None
    raise DocumentError(f"Unsupported document type: {suffix}")


# --- zip/XML helpers ---------------------------------------------------------


class _ZipReader:
    def __init__(self, zf: zipfile.ZipFile):
        self.zf = zf
        self.total = 0

    def names(self) -> list[str]:
        return self.zf.namelist()

    def has(self, name: str) -> bool:
        return name in self.zf.NameToInfo

    def xml(self, name: str) -> ET.Element:
        info = self.zf.getinfo(name)
        if info.flag_bits & 0x1:
            raise DocumentError("The document is password-protected.")
        if info.file_size > MAX_PART_BYTES:
            raise DocumentError(
                f"The document is too large to read ({name} unpacks to "
                f"{info.file_size // (1024 * 1024)} MB)."
            )
        with self.zf.open(info) as f:
            # file_size comes from the archive and can lie: read one byte past it
            data = f.read(MAX_PART_BYTES + 1)
        self.total += len(data)
        if len(data) > MAX_PART_BYTES or self.total > MAX_TOTAL_BYTES:
            raise DocumentError("The document is too large to read.")
        if b"<!DOCTYPE" in data[:4096].upper() or b"<!ENTITY" in data.upper():
            raise DocumentError("The document contains XML entity declarations.")
        try:
            return ET.fromstring(data)
        except ET.ParseError as e:
            raise DocumentError(f"The document is damaged ({name}: {e}).") from None


def _local(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


def _attr(el: ET.Element, name: str) -> str | None:
    for k, v in el.attrib.items():
        if _local(k) == name:
            return v
    return None


def _texts(el: ET.Element, tag: str = "t") -> str:
    return "".join(t.text or "" for t in el.iter() if _local(t.tag) == tag)


class _Out:
    def __init__(self) -> None:
        self.parts: list[str] = []
        self.chars = 0
        self.truncated = False

    def add(self, line: str) -> bool:
        if self.truncated:
            return False
        if self.chars + len(line) > MAX_CHARS:
            self.truncated = True
            self.parts.append("[... text truncated]")
            return False
        self.parts.append(line)
        self.chars += len(line) + 1
        return True

    def text(self) -> str:
        return "\n".join(self.parts).strip() + "\n"


def _n(count: int, word: str) -> str:
    return f"{count} {word}{'' if count == 1 else 's'}"


def _md_row(cells: list[str]) -> str:
    return (
        "| "
        + " | ".join(c.replace("|", "\\|").replace("\n", " ") for c in cells)
        + " |"
    )


# --- PDF ---------------------------------------------------------------------


def _pdf(path: Path) -> DocumentText:
    try:
        import pypdf  # fmt: skip
        from pypdf.errors import PdfReadError  # fmt: skip
    except ImportError:
        raise DocumentError(
            "Reading PDF files needs the pypdf package (pip install pypdf)."
        ) from None
    try:
        reader = pypdf.PdfReader(path)
        if reader.is_encrypted:
            # Many PDFs are "encrypted" with an empty user password and open
            # without asking; only a real password stops here.
            try:
                opened = bool(reader.decrypt(""))
            except Exception:
                opened = False
            if not opened:
                raise DocumentError(f"{path.name} is password-protected.")
        pages = reader.pages
        n = len(pages)
        out = _Out()
        with_text = 0
        deadline = time.monotonic() + MAX_PDF_SECONDS
        for i, page in enumerate(pages):
            if i >= MAX_PAGES or time.monotonic() > deadline:
                reason = "the page limit" if i >= MAX_PAGES else "the time limit"
                out.add(f"[... pages {i + 1}-{n} not read: {reason} was reached]")
                out.truncated = True
                break
            text = (page.extract_text() or "").strip()
            if text:
                with_text += 1
            if not out.add(f"--- Page {i + 1} of {n} ---\n{text}\n"):
                break
    except DocumentError:
        raise
    except (PdfReadError, OSError) as e:
        raise DocumentError(f"{path.name} is not a readable PDF ({e}).") from None
    except Exception as e:
        raise DocumentError(
            f"{path.name} is damaged and could not be read ({type(e).__name__})."
        ) from None
    summary = _n(n, "page")
    if n and not with_text and not out.truncated:
        # A scan: say so, instead of an empty answer the model fills in itself.
        return DocumentText(
            text=(
                f"{path.name} has {summary} but no text layer: it is probably a "
                "scan. Its text cannot be read without OCR.\n"
            ),
            summary=f"{summary}, no text (scanned?)",
        )
    if with_text < n:
        summary += f", {n - with_text} without text"
    return DocumentText(out.text(), summary, out.truncated)


# --- Word --------------------------------------------------------------------


def _docx(r: _ZipReader) -> DocumentText:
    root = r.xml("word/document.xml")
    body = next((c for c in root if _local(c.tag) == "body"), root)
    out = _Out()
    paragraphs = tables = 0
    for el in body:
        tag = _local(el.tag)
        if tag == "p":
            line = _docx_paragraph(el)
            if line:
                paragraphs += 1
                if not out.add(line + "\n"):
                    break
        elif tag == "tbl":
            tables += 1
            rows = _docx_table_rows(el)
            for i, row in enumerate(rows):
                out.add(_md_row(row))
                if i == 0:
                    out.add(_md_row(["---"] * len(row)))
            out.add("")
    summary = _n(paragraphs, "paragraph") + (
        f", {_n(tables, 'table')}" if tables else ""
    )
    return DocumentText(out.text(), summary, out.truncated)


def _docx_prop(el: ET.Element, parent: str, name: str) -> ET.Element | None:
    """The ``<w:name>`` inside ``el``'s own ``<w:parent>`` (tcPr, trPr), if any."""
    for child in el:
        if _local(child.tag) == parent:
            for prop in child:
                if _local(prop.tag) == name:
                    return prop
    return None


def _docx_int(el: ET.Element | None, cap: int = 64) -> int:
    if el is None:
        return 0
    try:
        return max(0, min(int(_attr(el, "val") or 1), cap))
    except ValueError:
        return 1


def _docx_table_rows(tbl: ET.Element) -> list[list[str]]:
    """Table rows on the grid: a merged cell fills every column it spans.

    Markdown has no spans, so a horizontally merged cell (gridSpan) repeats its
    text, a vertically merged one (vMerge continue) repeats the cell above, and
    skipped grid columns (gridBefore/gridAfter) are empty. Otherwise a merged
    header shifts every value after it into the wrong column.
    """
    rows: list[list[str]] = []
    for tr in tbl:
        if _local(tr.tag) != "tr":
            continue
        cells = [""] * _docx_int(_docx_prop(tr, "trPr", "gridBefore"))
        for tc in tr:
            if _local(tc.tag) != "tc":
                continue
            span = _docx_int(_docx_prop(tc, "tcPr", "gridSpan")) or 1
            vmerge = _docx_prop(tc, "tcPr", "vMerge")
            col = len(cells)
            if (
                vmerge is not None
                and _attr(vmerge, "val") in (None, "continue")
                and rows
            ):
                above = rows[-1][col : col + span]
                cells.extend(above + [""] * (span - len(above)))
            else:
                text = " ".join(
                    t for p in tc if _local(p.tag) == "p" and (t := _texts(p).strip())
                )
                cells.extend([text] * span)
        cells.extend([""] * _docx_int(_docx_prop(tr, "trPr", "gridAfter")))
        rows.append(cells)
    width = max(map(len, rows), default=0)
    for cells in rows:
        cells.extend([""] * (width - len(cells)))
    return rows


def _docx_paragraph(p: ET.Element) -> str:
    text = _texts(p)
    if not text.strip():
        return ""
    style = ""
    is_list = False
    for el in p.iter():
        name = _local(el.tag)
        if name == "pStyle":
            style = _attr(el, "val") or ""
        elif name == "numPr":
            is_list = True
    m = re.match(r"(?i)heading\s*(\d)", style)
    if m:
        return "#" * min(int(m.group(1)), 6) + " " + text
    if style.lower() == "title":
        return "# " + text
    if is_list or style.lower().startswith("list"):
        return "- " + text
    return text


# --- Excel -------------------------------------------------------------------

# Built-in number formats that show a date or time.
_DATE_FMT_IDS = {14, 15, 16, 17, 18, 19, 20, 21, 22, 45, 46, 47}


def _is_date_format(code: str) -> bool:
    code = re.sub(r'"[^"]*"|\[[^\]]*\]|\\.', "", code).lower()
    return bool(re.search(r"[dmyhs]", code)) and "general" not in code


def _xlsx(r: _ZipReader, *, formulas: bool) -> DocumentText:
    wb = r.xml("xl/workbook.xml")
    date1904 = any(
        _local(e.tag) == "workbookPr" and _attr(e, "date1904") in ("1", "true")
        for e in wb.iter()
    )
    rels: dict[str, str] = {}
    if r.has("xl/_rels/workbook.xml.rels"):
        for rel in r.xml("xl/_rels/workbook.xml.rels"):
            target = rel.get("Target", "")
            target = target.lstrip("/") if target.startswith("/") else "xl/" + target
            rels[rel.get("Id", "")] = target
    sheets = [
        (s.get("name", "?"), rels.get(_attr(s, "id") or "", ""))
        for s in wb.iter()
        if _local(s.tag) == "sheet"
    ]

    shared: list[str] = []
    if r.has("xl/sharedStrings.xml"):
        shared = [
            _texts(si) for si in r.xml("xl/sharedStrings.xml") if _local(si.tag) == "si"
        ]

    date_styles: set[int] = set()
    if r.has("xl/styles.xml"):
        styles = r.xml("xl/styles.xml")
        custom = {
            int(nf.get("numFmtId", "-1")): nf.get("formatCode", "")
            for nf in styles.iter()
            if _local(nf.tag) == "numFmt"
        }
        xfs = next((e for e in styles.iter() if _local(e.tag) == "cellXfs"), None)
        for i, xf in enumerate(xfs if xfs is not None else []):
            fid = int(xf.get("numFmtId", "0"))
            if fid in _DATE_FMT_IDS or (fid in custom and _is_date_format(custom[fid])):
                date_styles.add(i)

    out = _Out()
    cells = 0
    for n, (name, target) in enumerate(sheets, 1):
        out.add(f"## Sheet {n} of {len(sheets)}: {name}\n")
        if not target or not r.has(target):
            out.add("(sheet data missing)\n")
            continue
        for row in r.xml(target).iter():
            if _local(row.tag) != "row":
                continue
            values: list[str] = []
            for c in row:
                if _local(c.tag) != "c":
                    continue
                cells += 1
                if cells > MAX_CELLS:
                    break
                col = _column_index(c.get("r", ""))
                while col is not None and len(values) < col:
                    values.append("")
                values.append(
                    _cell_value(c, shared, date_styles, date1904, formulas=formulas)
                )
            if cells > MAX_CELLS:
                out.add(f"[... stopped after {MAX_CELLS} cells]")
                out.truncated = True
                break
            if any(v for v in values) and not out.add(_md_row(values)):
                break
        out.add("")
        if out.truncated:
            break
    summary = _n(len(sheets), "sheet")
    return DocumentText(out.text(), summary, out.truncated)


_MAX_COLUMNS = 16384  # Excel's last column, XFD


def _column_index(ref: str) -> int | None:
    m = re.match(r"([A-Z]+)", ref)
    if not m:
        return None
    n = 0
    for ch in m.group(1):
        n = n * 26 + ord(ch) - 64
        if n > _MAX_COLUMNS:  # past XFD: a forged reference, not a real column
            return None
    return n - 1


def _cell_value(
    c: ET.Element,
    shared: list[str],
    date_styles: set[int],
    date1904: bool,
    *,
    formulas: bool,
) -> str:
    kind = c.get("t", "n")
    v = next((e.text or "" for e in c if _local(e.tag) == "v"), "")
    f = next((e.text for e in c if _local(e.tag) == "f"), None)
    if kind == "s":
        value = shared[int(v)] if v.isdigit() and int(v) < len(shared) else ""
    elif kind == "inlineStr":
        value = _texts(c)
    elif kind == "b":
        value = "TRUE" if v == "1" else "FALSE"
    elif kind == "n" and v and int(c.get("s", "0") or 0) in date_styles:
        value = _serial_to_date(v, date1904)
    else:
        value = v
    if formulas and f:
        value = f"{value} (={f})" if value else f"={f}"
    return value


def _serial_to_date(v: str, date1904: bool) -> str:
    try:
        serial = float(v)
    except ValueError:
        return v
    # Spreadsheet serials have no time zone; UTC only keeps the arithmetic naive-free.
    base = (
        datetime(1904, 1, 1, tzinfo=timezone.utc)
        if date1904
        else datetime(1899, 12, 30, tzinfo=timezone.utc)
    )
    try:
        d = base + timedelta(days=serial)
    except OverflowError:
        return v
    if serial == int(serial):
        return d.date().isoformat()
    if serial < 1:
        return d.strftime("%H:%M:%S")
    return d.strftime("%Y-%m-%d %H:%M:%S")


# --- PowerPoint --------------------------------------------------------------


def _pptx_slide_order(r: _ZipReader) -> list[str] | None:
    """Slide parts in presentation order (``p:sldIdLst``); None without one."""
    if not (r.has("ppt/presentation.xml") and r.has("ppt/_rels/presentation.xml.rels")):
        return None
    rels = {
        rel.get("Id", ""): "ppt/"
        + rel.get("Target", "").lstrip("/").removeprefix("ppt/")
        for rel in r.xml("ppt/_rels/presentation.xml.rels")
    }
    # sldId carries a plain ``id`` too; the relationship is the namespaced one.
    order = [
        rels.get(next((v for k, v in e.attrib.items() if k.endswith("}id")), ""), "")
        for e in r.xml("ppt/presentation.xml").iter()
        if _local(e.tag) == "sldId"
    ]
    return [n for n in order if r.has(n)] or None


def _pptx(r: _ZipReader) -> DocumentText:
    # Part numbers don't follow moved or deleted slides; the presentation's own
    # list does, and leaves out orphaned parts.
    slides = _pptx_slide_order(r) or sorted(
        (n for n in r.names() if re.fullmatch(r"ppt/slides/slide\d+\.xml", n)),
        key=lambda n: int(re.findall(r"\d+", n)[-1]),
    )
    out = _Out()
    for i, name in enumerate(slides, 1):
        out.add(f"--- Slide {i} of {len(slides)} ---")
        for p in r.xml(name).iter():
            if _local(p.tag) == "p":
                text = _texts(p)
                if text.strip():
                    out.add(text)
        out.add("")
        if out.truncated:
            break
    summary = _n(len(slides), "slide")
    return DocumentText(out.text(), summary, out.truncated)


# --- OpenDocument ------------------------------------------------------------


def _odf(r: _ZipReader) -> DocumentText:
    root = r.xml("content.xml")
    out = _Out()
    tables = 0
    cells = 0

    def text_of(el: ET.Element) -> str:
        return "".join(el.itertext())

    def walk(el: ET.Element) -> None:
        nonlocal tables, cells
        for child in el:
            if out.truncated:
                return
            tag = _local(child.tag)
            if tag == "h":
                level = int(_attr(child, "outline-level") or 1)
                out.add("#" * min(level, 6) + " " + text_of(child))
            elif tag == "p":
                if text_of(child).strip():
                    out.add(text_of(child))
            elif tag == "table":
                tables += 1
                out.add(f"## {_attr(child, 'name') or f'Table {tables}'}\n")
                for row in child.iter():
                    if _local(row.tag) != "table-row":
                        continue
                    values = []
                    for cell in row:
                        if _local(cell.tag) != "table-cell":
                            continue
                        cells += 1
                        repeat = min(
                            int(_attr(cell, "number-columns-repeated") or 1), 50
                        )
                        value = (
                            _attr(cell, "date-value")
                            or text_of(cell)
                            or _attr(cell, "value")
                            or ""
                        )
                        values.extend([value] * repeat)
                    if cells > MAX_CELLS:
                        out.add(f"[... stopped after {MAX_CELLS} cells]")
                        out.truncated = True
                        return
                    while values and not values[-1]:
                        values.pop()
                    if values:
                        out.add(_md_row(values))
                out.add("")
            else:
                walk(child)

    walk(root)
    summary = _n(tables, "table") if tables else _n(len(out.parts), "paragraph")
    return DocumentText(out.text(), summary, out.truncated)
