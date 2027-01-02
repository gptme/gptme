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

import atexit
import contextlib
import logging
import posixpath
import re
import shutil
import tempfile
import time
import zipfile
from collections import deque
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from functools import lru_cache
from itertools import islice
from pathlib import Path
from typing import TYPE_CHECKING, Any, TypeAlias, TypeVar
from xml.etree import ElementTree as ET
from xml.parsers import expat

from .docx_numbers import (
    _DOCX_LEVEL,
    _DOCX_NUMBER,
    _DOCX_SKIP,
    _attr,
    _docx_int,
    _docx_live,
    _docx_num_pr,
    _docx_numberer,
    _docx_on,
    _docx_prop,
    _local,
    _one_line,
)
from .images import on_white
from .odt_marks import (
    odf_comment,
    ods_comments,
    odt_link_addresses,
    odt_mark_links,
    odt_mark_struck,
    odt_numberer,
    odt_take_comments,
    odt_take_notes,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator

    import pypdf

T = TypeVar("T")

logger = logging.getLogger(__name__)

DOCUMENT_SUFFIXES = frozenset(
    {".pdf", ".docx", ".xlsx", ".xlsm", ".pptx", ".odt", ".ods", ".odp"}
)

MAX_PART_BYTES = 50 * 1024 * 1024  # unpacked size of one XML part
MAX_TOTAL_BYTES = 200 * 1024 * 1024  # unpacked size of all parts read
MAX_PAGES = 500
MAX_CELLS = 200_000
MAX_CHARS = 2_000_000
MAX_FORM_FIELDS = 5_000  # per page
MAX_FORM_VALUE = 10_000  # characters kept of one field's value or label
MAX_FORM_CHARS = 200_000  # characters of form values kept per page
MAX_SCAN_IMAGES = 10  # pictures of scanned pages given to the model
MAX_SCAN_PIXELS = 100_000_000
MAX_PDF_SECONDS = 30.0  # checked between pages; one hostile page can still take longer


class DocumentError(Exception):
    """A document could not be read; the message is meant for the user."""


@dataclass(frozen=True)
class DocumentText:
    text: str
    summary: str  # e.g. "3 pages", "2 sheets"
    truncated: bool = False
    scanned: bool = False  # a PDF without text: see pdf_page_images()


def attached_scan_note(path: Path, doc: DocumentText) -> str:
    """What a tool says of a scanned PDF it attaches to its message.

    Attaching makes ``embed_attached_file_content`` add the extracted text (and
    the page pictures), so the message must not carry the text as well.
    """
    return f"{path.name} is a scanned PDF ({doc.summary}); its text follows as an attachment."


def is_document(path: Path) -> bool:
    return path.suffix.lower() in DOCUMENT_SUFFIXES


def document_to_text(path: Path, *, formulas: bool = False) -> DocumentText:
    """Extract the text of an office document.

    Raises :class:`DocumentError` for broken, encrypted or oversized files.
    """
    try:
        info = path.stat()
        return _document_to_text(path, formulas, info.st_mtime_ns, info.st_size)
    except OSError as e:
        raise DocumentError(
            f"{path.name} cannot be opened ({e.strerror or e})."
        ) from None


# Attachments are put into the prompt again at every step of a conversation.
@lru_cache(maxsize=32)
def _document_to_text(
    path: Path, formulas: bool, _mtime_ns: int, _size: int
) -> DocumentText:
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        return _pdf(path)
    if suffix == ".docx":
        return _read_zip(path, _docx)
    if suffix in (".xlsx", ".xlsm"):
        return _read_zip(path, lambda r: _xlsx(r, formulas=formulas))
    if suffix == ".pptx":
        return _read_zip(path, _pptx)
    if suffix in (".odt", ".ods", ".odp"):
        return _read_zip(path, _odf)
    raise DocumentError(f"Unsupported document type: {suffix}")


def _read_zip(path: Path, extract: Callable[[_ZipReader], T]) -> T:
    """Run ``extract`` on a zip document; any failure is one ``DocumentError``."""
    try:
        with zipfile.ZipFile(path) as zf:
            return extract(_ZipReader(zf))
    except (DocumentError, OSError):
        raise
    except zipfile.BadZipFile:
        raise DocumentError(
            f"{path.name} is not a valid {path.suffix[1:].upper()} file (it may be "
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


# --- zip/XML helpers ---------------------------------------------------------


class _ZipReader:
    def __init__(self, zf: zipfile.ZipFile):
        self.zf = zf
        self.total = 0

    def names(self) -> list[str]:
        return self.zf.namelist()

    def has(self, name: str) -> bool:
        return name in self.zf.NameToInfo

    def raw(self, name: str) -> bytes:
        info = self.zf.getinfo(name)
        if info.flag_bits & 0x1:
            raise DocumentError("The document is password-protected.")
        if info.file_size > MAX_PART_BYTES:
            raise DocumentError(
                f"The document is too large to read ({name} unpacks to "
                f"{info.file_size // (1024 * 1024)} MB)."
            )
        if self.total + info.file_size > MAX_TOTAL_BYTES:
            raise DocumentError("The document is too large to read.")
        # Counted before it is unpacked, so that a damaged part counts as well.
        self.total += info.file_size
        with self.zf.open(info) as f:
            # file_size comes from the archive and can lie: unpack no more than that
            return f.read(info.file_size)

    def xml(self, name: str) -> ET.Element:
        data = self.raw(name)
        try:
            _refuse_doctype(data)
            root = ET.fromstring(data)
            # These annotations belong to this reader, never to the saved file.
            # Clear on ingestion, including notes, headers and damaged-list fallbacks.
            for element in root.iter():
                for key in (_DOCX_NUMBER, _DOCX_LEVEL, _DOCX_NOTE_MARK):
                    element.attrib.pop(key, None)
            return root
        except (ET.ParseError, expat.ExpatError) as e:
            raise DocumentError(f"The document is damaged ({name}: {e}).") from None


def _refuse_doctype(data: bytes) -> None:
    """Refuse XML that declares a DOCTYPE, the only place entities can come from.

    The parser finds it, not a byte search, so the encoding makes no difference.
    A DOCTYPE stands before the first element, so parsing stops there.
    """

    class _Root(Exception):
        pass

    def on_doctype(*_: object) -> None:
        raise DocumentError("The document contains XML entity declarations.")

    def on_element(*_: object) -> None:
        raise _Root

    parser = expat.ParserCreate()
    parser.StartDoctypeDeclHandler = on_doctype
    parser.StartElementHandler = on_element
    try:
        parser.Parse(data, True)
    except _Root:
        pass


def _texts(el: ET.Element) -> str:
    """The text of a string item, without the phonetic guides (furigana)."""
    if _local(el.tag) == "t":
        return el.text or ""
    return "".join(_texts(child) for child in el if _local(child.tag) != "rPh")


class _Out:
    def __init__(self, scale: int = 1) -> None:
        self.parts: list[str] = []
        self.chars = 0
        self.truncated = False
        self.omitted = False  # a part was too large to show, the rest goes on
        self.scale = scale  # 10 for a tenth of the size limit

    def add_row(self, cells: list[str]) -> bool:
        # Measured before the cells are joined: a tiny file can repeat one long
        # text in every cell of a row.
        size = sum(map(len, cells))
        limit = MAX_CHARS // self.scale
        return self.add(_md_row(cells) if self.chars + size <= limit else "", size)

    def add(self, line: str, size: int = 0) -> bool:
        if self.truncated:
            return False
        if self.chars + max(size, len(line)) > MAX_CHARS // self.scale:
            self.truncated = True
            self.parts.append("[... text truncated]")
            return False
        self.parts.append(line)
        self.chars += len(line) + 1
        return True

    def text(self) -> str:
        return "\n".join(self.parts).strip() + "\n"


def _chosen_item(items: list[str], *choices: str | None) -> str:
    """What a drop-down list shows: the first choice that is in it, or the first item."""
    by_number = {str(i): item for i, item in enumerate(items)}
    return next((by_number[c] for c in choices if c in by_number), "".join(items[:1]))


def _n(count: int, word: str) -> str:
    return f"{count} {word}{'' if count == 1 else 's'}"


def _md_row(cells: list[str]) -> str:
    return (
        "| "
        + " | ".join(c.replace("|", "\\|").replace("\n", " ") for c in cells)
        + " |"
    )


# --- PDF ---------------------------------------------------------------------


def _open_pdf(path: Path) -> pypdf.PdfReader:
    try:
        import pypdf  # fmt: skip
    except ImportError:
        raise DocumentError(
            "Reading PDF files needs the pypdf package (pip install pypdf)."
        ) from None
    # It warns about every flaw it can repair, which would fill the terminal.
    logging.getLogger("pypdf").setLevel(logging.ERROR)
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
    return reader


def _form_values(page: pypdf.PageObject, has_text: bool) -> str:
    """What was typed or ticked in the form fields of a page.

    A PDF keeps these beside the page's text, so ``extract_text`` gives an empty
    form. Fields that were left empty are only counted. A file can point
    thousands of widgets at one huge value, so every value is cut short and the
    page stops at ``MAX_FORM_CHARS``.
    """
    from pypdf.generic import StreamObject, create_string_object

    filled: list[str] = []
    fields = 0
    size = 0
    cut = False
    annotations = page["/Annots"] if "/Annots" in page else None
    if not isinstance(annotations, list):
        return ""
    for ref in islice(annotations, MAX_FORM_FIELDS):
        widget = ref.get_object()
        if not hasattr(widget, "get") or widget.get("/Subtype") != "/Widget":
            continue
        # A widget takes what it does not say itself from its parents.
        found: dict[str, Any] = {}
        node, depth = widget, 0
        while hasattr(node, "get") and depth < 20:
            for key in ("/FT", "/Ff", "/V", "/T", "/TU"):
                if key not in found and node.get(key) is not None:
                    found[key] = node[key].get_object()
            node, depth = node.get("/Parent"), depth + 1
            node = node.get_object() if node is not None else None
        kind, flags = found.get("/FT"), int(found.get("/Ff") or 0)
        value = found.get("/V")
        if kind == "/Btn":
            if flags & 0x10000:  # a push button holds nothing
                continue
            state = str(widget.get("/AS") or value or "/Off")
            text = "" if state == "/Off" else "ticked"
            if text and flags & 0x8000:  # one of several radio buttons
                text = state.lstrip("/")
        elif kind in ("/Tx", "/Ch"):
            if flags & 0x2000 and kind == "/Tx":  # a password
                value = "(hidden)" if value else ""
            truncated = False
            if isinstance(value, StreamObject):  # how a long text may be stored
                raw_bytes = value.get_data()
                if len(raw_bytes) > MAX_FORM_VALUE:
                    truncated = True
                value = create_string_object(raw_bytes[:MAX_FORM_VALUE])
            values = value if isinstance(value, list) else [value]
            if len(values) > 100:
                truncated = True
            parts = []
            for v in values[:100]:
                if isinstance(v, str):
                    if len(v) > MAX_FORM_VALUE:
                        truncated = True
                    parts.append(v[:MAX_FORM_VALUE])
            joined = ", ".join(parts).strip()
            if len(joined) > MAX_FORM_VALUE:
                truncated = True
            text = joined[:MAX_FORM_VALUE]
            if truncated and text:
                text = f"{text} [... truncated]"
        else:  # a signature
            continue
        fields += 1
        if text:
            label = found.get("/TU") or found.get("/T") or "field"
            line = f"{' '.join(str(label)[:200].split())}: {text}"
            size += len(line) + 1
            if size > MAX_FORM_CHARS:
                cut = True
                break
            filled.append(line)
    if cut:
        filled.append("[... more form values not shown]")
    if filled:
        return "[Filled in on this page's form]\n" + "\n".join(filled)
    if fields and has_text:
        return f"[{_n(fields, 'form field')} on this page, none filled in]"
    return ""


def _read_pdf_pages(path: Path) -> tuple[list[tuple[str, str]], int, str]:
    """(text layer, form values) of each page, the page count, why it stopped."""
    pages: list[tuple[str, str]] = []
    chars = 0
    deadline = time.monotonic() + MAX_PDF_SECONDS
    try:
        reader = _open_pdf(path)
        total = len(reader.pages)
        for page in reader.pages:
            if len(pages) >= MAX_PAGES:
                return pages, total, "the page limit"
            if time.monotonic() > deadline:
                return pages, total, "the time limit"
            if chars > MAX_CHARS:
                return pages, total, "the size limit"
            text = (page.extract_text() or "").strip()
            try:
                form = _form_values(page, bool(text))
            except Exception:
                # A broken form must not cost the reader the text of the page.
                form = "[The form fields on this page could not be read]"
            pages.append((text, form))
            chars += len(text) + len(form)
    except (DocumentError, OSError):
        raise
    except Exception as e:
        # pypdf raises almost anything on a damaged file.
        raise DocumentError(
            f"{path.name} is damaged and could not be read ({type(e).__name__}: {e})."
        ) from None
    return pages, total, ""


def read_pdf(path: Path) -> tuple[list[str], int, str]:
    """Text of each page, the number of pages, and why it stopped early ("")."""
    pages, total, stopped = _read_pdf_pages(path)
    return [f"{text}\n\n{form}".strip() for text, form in pages], total, stopped


def _pdf(path: Path) -> DocumentText:
    parts, n, stopped = _read_pdf_pages(path)
    summary = _n(n, "page")
    # Whether a page is a picture is decided by its text layer alone: what was
    # typed into a form on a scan does not make the scan readable.
    without_text = sum(not text for text, _ in parts)
    if parts and without_text == len(parts) and not stopped:
        # A scan: say so, instead of an empty answer the model fills in itself.
        notice = (
            f"{path.name} has {summary} but no text layer: it is probably a "
            "scan, so there is no text to extract.\n"
        )
        out = _Out()
        out.add(notice.rstrip("\n"))
        for i, (_, form) in enumerate(parts, 1):
            if form and not out.add(f"--- Page {i} of {n} ---\n{form}"):
                break
        return DocumentText(
            text=out.text() if len(out.parts) > 1 else notice,
            summary=f"{summary}, no text (scanned?)",
            scanned=True,
        )
    out = _Out()
    for i, (text, form) in enumerate(parts, 1):
        body = f"{text}\n\n{form}".strip()
        if not out.add(f"--- Page {i} of {n} ---\n{body}\n"):
            break
    if stopped and not out.truncated:
        out.add(f"[... pages {len(parts) + 1}-{n} not read: {stopped} was reached]")
    if without_text:
        summary += f", {without_text} without text"
    return DocumentText(out.text(), summary, out.truncated or bool(stopped))


def is_scanned_pdf(path: Path) -> bool:
    if path.suffix.lower() != ".pdf":
        return False
    try:
        return document_to_text(path).scanned
    except DocumentError:
        return False


def pdf_page_images(path: Path) -> list[Path]:
    """The pictures on the pages of a scanned PDF, for a model that can see.

    At most ``MAX_SCAN_IMAGES``, as JPEG files that live as long as the process.
    Empty if there are none or they cannot be decoded.
    """
    try:
        info = path.stat()
    except OSError:
        return []
    return _pdf_page_images(path, info.st_mtime_ns, info.st_size)


@lru_cache(maxsize=32)
def _pdf_page_images(path: Path, _mtime_ns: int, _size: int) -> list[Path]:
    images: list[Path] = []
    folder = Path(tempfile.mkdtemp(prefix="gptme-scan-"))
    atexit.register(shutil.rmtree, folder, ignore_errors=True)
    deadline = time.monotonic() + MAX_PDF_SECONDS
    try:
        for number, page in enumerate(_open_pdf(path).pages, 1):
            for picture in page.images:
                if len(images) >= MAX_SCAN_IMAGES or time.monotonic() > deadline:
                    return images
                image = picture.image
                # Skip logos and lines, and what would need gigabytes.
                if image is None or not (
                    10_000 < image.width * image.height < MAX_SCAN_PIXELS
                ):
                    continue
                if page.rotation:
                    image = image.rotate(-page.rotation, expand=True)
                image = (
                    on_white(image)
                    if image.has_transparency_data
                    else image.convert("RGB")
                )
                image.thumbnail((2000, 2000))
                target = folder / f"page-{number}-{len(images) + 1}.jpg"
                image.save(target, "JPEG", quality=85)
                images.append(target)
    except Exception as e:
        # One undecodable picture: keep the pages before it.
        logger.debug("Could not read the pictures of %s: %s", path, e)
    return images


# --- Word --------------------------------------------------------------------


@dataclass
class DocxParagraph:
    runs: list[tuple[str, bool, bool]]  # text, bold, italic
    heading: int = 0  # 1-6
    is_list: bool = False
    number: str = ""  # what Word counts and draws itself: "2.", "a)", "§ 4.1"
    level: int = 0  # how deep in the list, from 0

    @property
    def text(self) -> str:
        return "".join(text for text, _, _ in self.runs)


DocxTable = list[list[str]]


def read_docx(path: Path) -> list[DocxParagraph | DocxTable]:
    """The paragraphs and tables of a Word file, in the order of the document.

    Page headers come first, notes and page footers last. Comments, link targets
    and struck-out text are not marked: this is the text for a converted file.
    """

    def read(r: _ZipReader) -> list[DocxParagraph | DocxTable]:
        blocks = []
        cells = chars = 0
        for block, _ in _docx_blocks(r):
            if isinstance(block, list):
                cells += sum(map(len, block))
                chars += sum(len(text) for row in block for text in row)
                # Repeated cells take no memory until a caller joins them.
                if cells > MAX_CELLS or chars > 10 * MAX_CHARS:
                    raise DocumentError("The tables of the document are too large.")
            blocks.append(block)
        return blocks

    return _read_zip(path, read)


def _docx(r: _ZipReader) -> DocumentText:
    out = _Out()
    paragraphs = tables = 0
    for block, in_body in _docx_blocks(r, marks=True):
        if isinstance(block, list):
            tables += in_body
        elif block.text.strip():
            paragraphs += in_body
        _docx_add_block(out, block)
        if out.truncated:
            break
    summary = _n(paragraphs, "paragraph") + (
        f", {_n(tables, 'table')}" if tables else ""
    )
    return DocumentText(out.text(), summary, out.truncated)


def _docx_shown(block: DocxParagraph) -> str:
    """The line ``_docx_add_block`` writes, without the trailing break."""
    prefix = "#" * block.heading + " " if block.heading else ""
    if block.number:
        prefix += block.number + " "
    elif block.is_list and not prefix:
        prefix = "  " * block.level + "- "
    return prefix + block.text


def _docx_add_block(out: _Out, block: DocxParagraph | DocxTable) -> None:
    """Render a block, including the formatting charged to the output budget."""
    if isinstance(block, list):
        for i, row in enumerate(block):
            out.add_row(row)
            if i == 0:
                out.add_row(["---"] * len(row))
        out.add("")
    elif block.text.strip():
        out.add(_docx_shown(block) + "\n")


# Wrappers that Word puts around ordinary content: content controls (form fields,
# table of contents, cover page), custom XML, and accepted insertions.
_DOCX_WRAPPERS = {"sdt", "sdtContent", "customXml", "smartTag", "ins", "moveTo"}
# Takes the name of a part and those of its elements that are shown.
_Finish: TypeAlias = "Callable[[str, list[ET.Element]], None]"
# Where a reference to a note keeps the number that is shown for it.
_DOCX_NOTE_MARK = "gptme-note-mark"


def _ooxml_children(el: ET.Element) -> Iterator[ET.Element]:
    for child in el:
        if _local(child.tag) in _DOCX_WRAPPERS:
            yield from _ooxml_children(child)
        else:
            yield child


def _docx_main_part(r: _ZipReader) -> str:
    """Usually word/document.xml; some programs save word/document2.xml."""
    if r.has("_rels/.rels"):
        for rel in r.xml("_rels/.rels"):
            target = rel.get("Target", "").lstrip("/")
            if rel.get("Type", "").endswith("/officeDocument") and r.has(target):
                return target
    return "word/document.xml"


def _docx_blocks(
    r: _ZipReader, *, marks: bool = False
) -> Iterator[tuple[DocxParagraph | DocxTable, bool]]:
    """Page headers, the body, foot- and endnotes, then page footers.

    With each block, whether it belongs to the body. ``marks`` adds the reviewers'
    comments, the targets of links, and ``~~`` around struck-out text.
    """
    main = _docx_main_part(r)
    root = r.xml(main)
    body = next((c for c in root if _local(c.tag) == "body"), root)
    # Style ids are translated ("berschrift1"); the names in styles.xml are not.
    styles: dict[str, str] = {}
    style_root = None
    if r.has("word/styles.xml"):
        style_root = r.xml("word/styles.xml")
        for style in style_root:
            name = next((e for e in style if _local(e.tag) == "name"), None)
            if name is not None:
                styles[_attr(style, "styleId") or ""] = _attr(name, "val") or ""
    rels = _docx_rels(r, main)
    number = None
    numbering = next((t for kind, t in rels.values() if kind == "numbering"), None)
    if numbering is not None:
        try:
            number = _docx_numberer(r.xml(numbering), style_root)
        except DocumentError:
            pass  # damaged: the text is still worth reading, as a list without numbers

    def finish(part: str, elements: list[ET.Element]) -> None:
        """Write into the text of one part what Word draws beside or over it."""
        if number is not None:
            number(elements)
        if marks:
            for el in elements:
                _docx_mark_struck(el)
            # After the strikes, which stop at a link that gets an address: the
            # address is ours, not part of the crossed-out text.
            _docx_mark_links(elements, _docx_link_targets(r, part))

    notes = [
        *_docx_notes(r, body, rels, "footnote", "", finish),
        *_docx_notes(r, body, rels, "endnote", "e", finish),
    ]
    if marks:
        try:
            notes += _docx_comments(r, body, rels, finish)
        except DocumentError:
            note = ET.Element("comment")
            notes.append(("[The comments of this document could not be read]", note))
    finish(main, [body])
    headers, footers = _docx_headers_footers(r, body, rels, styles, finish)
    yield from ((block, False) for block in headers)
    yield from ((block, True) for block in _docx_content(body, styles))
    for mark, note in notes:
        yield from ((block, False) for block in _docx_note_blocks(mark, note, styles))
    yield from ((block, False) for block in footers)


def _docx_content(
    el: ET.Element, styles: dict[str, str]
) -> Iterator[DocxParagraph | DocxTable]:
    _docx_clear_fields_with_text(el)
    for child in _ooxml_children(el):
        tag = _local(child.tag)
        if tag == "p":
            yield _docx_paragraph(child, styles)
        elif tag == "tbl":
            yield _ooxml_table_rows(child)


def _docx_rels(r: _ZipReader, part: str) -> dict[str, tuple[str, str]]:
    """Relationship id -> (kind, part name) for the parts ``part`` refers to."""
    folder, _, name = part.rpartition("/")
    rels_part = f"{folder}/_rels/{name}.rels".lstrip("/")
    if not r.has(rels_part):
        return {}
    rels = {}
    for rel in r.xml(rels_part):
        target = rel.get("Target", "")
        if not target.startswith("/"):
            target = posixpath.join(folder, target)
        target = posixpath.normpath(target).lstrip("/")
        if r.has(target):
            kind = rel.get("Type", "").rpartition("/")[2]
            rels[rel.get("Id", "")] = (kind, target)
    return rels


def _docx_notes(
    r: _ZipReader,
    body: ET.Element,
    rels: dict[str, tuple[str, str]],
    kind: str,
    prefix: str,
    finish: _Finish,
) -> list[tuple[str, ET.Element]]:
    """The notes the body refers to, numbered in that order, as Word shows them.

    Writes the number into each reference, where ``_ooxml_text`` finds it.
    """
    part = next((target for k, target in rels.values() if k == f"{kind}s"), None)
    if part is None:
        return []
    by_id = {_attr(note, "id"): note for note in r.xml(part)}
    marks: dict[str | None, str] = {}
    for ref in _docx_live(body):
        if _local(ref.tag) == f"{kind}Reference" and _attr(ref, "id") in by_id:
            mark = marks.setdefault(_attr(ref, "id"), f"[^{prefix}{len(marks) + 1}]")
            ref.set(_DOCX_NOTE_MARK, mark)
    notes = [(mark, by_id[note_id]) for note_id, mark in marks.items()]
    finish(part, [note for _, note in notes])
    return notes


def _docx_comments(
    r: _ZipReader,
    body: ET.Element,
    rels: dict[str, tuple[str, str]],
    finish: _Finish,
) -> list[tuple[str, ET.Element]]:
    """What reviewers wrote in the margin, marked where the commented text ends."""
    found = _docx_notes(r, body, rels, "comment", "c", finish)
    resolved: set[str | None] = set()
    part = next((t for kind, t in rels.values() if kind == "commentsExtended"), None)
    if found and part is not None:
        try:
            resolved = {
                _attr(e, "paraId")
                for e in r.xml(part)
                if _attr(e, "done") in ("1", "true", "on")
            }
        except DocumentError:
            pass  # Optional status metadata must not discard readable comments.
    comments = []
    for mark, comment in found:
        author = _one_line(_attr(comment, "author") or "unknown")
        label = f"{mark}: Comment by {author[:200]}"
        # Word ties the state to the last paragraph of a comment.
        ids = [_attr(p, "paraId") for p in comment if _local(p.tag) == "p"]
        if ids and ids[-1] is not None and ids[-1] in resolved:
            label += " (resolved)"
        comments.append((label, comment))
    return comments


def _docx_link_targets(r: _ZipReader, part: str) -> dict[str, str]:
    """Relationship id -> address, for links that lead out of the document."""
    folder, _, name = part.rpartition("/")
    rels_part = f"{folder}/_rels/{name}.rels".lstrip("/")
    try:
        links = r.xml(rels_part) if r.has(rels_part) else ()
    except DocumentError:
        return {}  # the text is still worth reading without the addresses
    return {
        rel.get("Id", ""): _one_line(rel.get("Target", ""))
        for rel in links
        if rel.get("TargetMode") == "External"
        and rel.get("Type", "").endswith("/hyperlink")
    }


# Enough to see where a link leads. An endless one must not use up the room for
# the addresses of the links after it.
MAX_LINK_CHARS = 2000


def _bare_address(text: str) -> str:
    """An address without the parts that people leave out when they write it."""
    return re.sub(r"^(mailto:|https?://)?(www\.)?", "", text).rstrip("/")


def _docx_shows_address(shown: str, target: str) -> bool:
    """Whether the link text has the whole address, not one that only contains it.

    ``https://a.example.evil.test`` does not show that a link leads to ``a.example``.
    """
    words = (word.strip("()[]<>\"',;:.~") for word in shown.split())
    return _bare_address(target) in map(_bare_address, (shown, *words))


def _address_behind(shown: str, target: str) -> str:
    """What to write behind the text of a link, nothing if the text has the address."""
    if _docx_shows_address(shown, target):
        return ""
    if len(target) > MAX_LINK_CHARS:
        target = target[:MAX_LINK_CHARS] + "..."
    return f" ({target})"


def _docx_mark_links(elements: list[ET.Element], targets: dict[str, str]) -> None:
    """Write the address behind the text of each link that does not show it."""
    room = MAX_CHARS  # one long address can be used by any number of links
    for link in (link for el in elements for link in _docx_live(el)):
        if _local(link.tag) != "hyperlink":
            continue
        target = targets.get(_attr(link, "id") or "", "")
        texts = [e for e in _docx_live(link) if _local(e.tag) == "t" and e.text]
        shown = "".join(e.text or "" for e in texts).strip()
        if not shown or not target:
            continue
        address = _address_behind(shown, target)
        room -= len(address)
        if room < 0:  # the addresses alone already fill the output
            return
        texts[-1].text = f"{texts[-1].text}{address}"


# Marks between two runs that do not interrupt the text.
_DOCX_POINTS = {"proofErr", "bookmarkStart", "bookmarkEnd"}
_DOCX_POINTS |= {"commentRangeStart", "commentRangeEnd"}


def _docx_mark_struck(body: ET.Element) -> None:
    """Put ``~~`` around text that is crossed out but still in the document."""
    for parent in [body, *_docx_live(body)]:
        struck: list[ET.Element] = []
        for child in [*parent, None]:
            if child is not None and _local(child.tag) in _DOCX_POINTS:
                continue
            if (
                child is not None
                and _local(child.tag) == "r"
                and (_docx_flag(child, "strike") or _docx_flag(child, "dstrike"))
            ):
                struck += [e for e in child if _local(e.tag) == "t" and e.text]
                continue
            # Spaces stay outside: "~~ 30 days~~" is not crossed out in Markdown.
            words = [e for e in struck if (e.text or "").strip()]
            if words:
                first, last = words[0], words[-1]
                text = first.text or ""
                start = len(text) - len(text.lstrip())
                first.text = f"{text[:start]}~~{text[start:]}"
                text = last.text or ""
                end = len(text.rstrip())
                last.text = f"{text[:end]}~~{text[end:]}"
            struck = []


def _docx_note_blocks(
    mark: str, note: ET.Element, styles: dict[str, str]
) -> Iterator[DocxParagraph | DocxTable]:
    blocks = _docx_content(note, styles)
    label = DocxParagraph([(f"{mark}: " if len(note) else mark, False, False)])
    first = next(blocks, None)
    if isinstance(first, DocxParagraph):
        # Word puts a space between the number and the text.
        while first.runs and not first.runs[0][0].strip():
            first.runs.pop(0)
        if first.runs:
            text, bold, italic = first.runs[0]
            first.runs[0] = (text.lstrip(), bold, italic)
            if first.number:
                first.runs.insert(0, (first.number + " ", False, False))
            elif first.is_list and not first.heading:
                first.runs.insert(0, ("- ", False, False))
        label.runs += first.runs
        yield label
    else:
        yield label
        if first is not None:
            yield first
    yield from blocks


def _docx_headers_footers(
    r: _ZipReader,
    body: ET.Element,
    rels: dict[str, tuple[str, str]],
    styles: dict[str, str],
    finish: _Finish,
) -> tuple[list[DocxParagraph | DocxTable], list[DocxParagraph | DocxTable]]:
    """What stands at the top and the bottom of the pages, each text once.

    A file keeps the ones for the first page and for even pages after they are
    switched off, so those count only while their setting is on.
    """
    even = r.has("word/settings.xml") and any(
        _local(e.tag) == "evenAndOddHeaders" and _docx_on(e)
        for e in r.xml("word/settings.xml")
    )
    found: dict[str, list[DocxParagraph | DocxTable]] = {"header": [], "footer": []}
    seen: set[str] = set()
    chars = spent = 0
    # A section without its own first-page header takes the one before it.
    first_page: dict[str, str] = {}
    for section in _docx_sections(body):
        title_page = any(_local(e.tag) == "titlePg" and _docx_on(e) for e in section)
        parts: list[tuple[str, str]] = []
        for ref in section:
            where = _local(ref.tag).removesuffix("Reference")
            _, target = rels.get(_attr(ref, "id") or "", ("", ""))
            if where not in found or not target:
                continue
            page = _attr(ref, "type")
            if page == "first":
                first_page[where] = target
            elif page != "even" or even:
                parts.append((where, target))
        if title_page:
            parts = [*first_page.items(), *parts]
        for where, target in parts:
            if target in seen:
                continue
            seen.add(target)
            read = r.total
            root = r.xml(target)
            finish(target, [root])
            read = r.total - read
            label = DocxParagraph([(f"[Page {where}]", False, False)])
            # Count labels, separators and table markup too, exactly as _docx
            # renders them, and stop reading at the budget: one part can hold
            # more tables than there is room for.
            rendered = _Out(scale=10)
            _docx_add_block(rendered, label)
            blocks: list[DocxParagraph | DocxTable] = []
            for block in _docx_content(root, styles):
                if not (isinstance(block, list) or block.text.strip()):
                    continue
                blocks.append(block)
                _docx_add_block(rendered, block)
                if rendered.truncated:
                    break
            if not rendered.truncated:
                text = "\n".join(
                    "\t".join("\t".join(row) for row in b)
                    if isinstance(b, list)
                    else _docx_shown(b)
                    for b in blocks
                )
                # Sections often repeat a text in a part of their own.
                if not text.strip() or f"{where}:{text}" in seen:
                    # Read to see that it repeats; that is not more of the file,
                    # but only up to as much again, so that it stays bounded.
                    spent += read
                    if spent > MAX_TOTAL_BYTES:
                        raise DocumentError("The document is too large to read.")
                    r.total -= read
                    continue
                seen.add(f"{where}:{text}")
                if _docx_only_page_number(root, text):
                    continue
            # Many tiny parts must not crowd out the body text either.
            chars += rendered.chars
            if rendered.truncated or chars > MAX_CHARS // 10:
                note = "[... more page headers and footers not shown]"
                found["footer"].append(DocxParagraph([(note, False, False)]))
                return found["header"], found["footer"]
            found[where] += [label, *blocks]
    return found["header"], found["footer"]


def _docx_sections(body: ET.Element) -> Iterator[ET.Element]:
    """The section properties: in the last paragraph of each, or of the body."""
    for child in _ooxml_children(body):
        if _local(child.tag) == "sectPr":
            yield child
            continue
        section = _docx_prop(child, "pPr", "sectPr")
        if section is not None:
            yield section


def _docx_only_page_number(root: ET.Element, text: str) -> bool:
    return _is_page_number(text) and any(
        "PAGE" in (_attr(e, "instr") or e.text or "").upper()
        for e in root.iter()
        if _local(e.tag) in ("instrText", "fldSimple")
    )


def _is_page_number(text: str) -> bool:
    """``- 1 -`` or ``1 / 3``. Anything more, such as a date, is worth showing."""
    return bool(re.fullmatch(r"\W*\d{1,4}(\s*/\s*\d{1,4})?\W*", text))


def _ooxml_text(el: ET.Element) -> str:
    """Text below ``el`` with Word's tabs and line breaks."""
    parts: list[str] = []
    for child in el:
        tag = _local(child.tag)
        if tag == "t":
            parts.append(child.text or "")
        elif tag in ("tab", "ptab"):
            parts.append("\t")
        elif tag == "cr" or (
            tag == "br" and _attr(child, "type") in (None, "textWrapping")
        ):
            parts.append("\n")
        elif tag == "noBreakHyphen":
            parts.append("-")
        elif tag in ("footnoteReference", "endnoteReference", "commentReference"):
            parts.append(child.get(_DOCX_NOTE_MARK, ""))
        elif tag == "fldChar":
            parts.append(_docx_form_field(child))
        elif tag == "tbl":
            parts.append(
                "\n"
                + "\n".join(
                    "\t".join(row) for row in _ooxml_table_rows(child, nested=True)
                )
            )
        elif tag not in _DOCX_SKIP:
            text = _ooxml_text(child)
            if text and (number := child.get(_DOCX_NUMBER)):
                text = f"{number} {text}"
            # A paragraph of a text box starts on its own line.
            parts.append("\n" + text if tag == "p" and text else text)
    return "".join(parts)


def _docx_runs(el: ET.Element) -> list[tuple[str, bool, bool]]:
    """Runs of a paragraph in order, including those in links and fields."""
    runs: list[tuple[str, bool, bool]] = []
    for child in el:
        tag = _local(child.tag)
        if tag == "r":
            new = [
                (_ooxml_text(child), _docx_flag(child, "b"), _docx_flag(child, "i")),
            ]
        elif tag in _DOCX_SKIP:
            continue
        else:
            new = _docx_runs(child)
        for text, bold, italic in new:
            if text and runs and runs[-1][1:] == (bold, italic):
                runs[-1] = (runs[-1][0] + text, bold, italic)
            elif text:
                runs.append((text, bold, italic))
    return runs


def _docx_flag(run: ET.Element, name: str) -> bool:
    prop = _docx_prop(run, "rPr", name)
    return prop is not None and _docx_on(prop)


def _docx_form_field(field: ET.Element) -> str:
    """What Word draws for a check box or drop-down list of an older form.

    Word saves only the setting, no text for it as in a newer form.
    """
    box = _docx_prop(field, "ffData", "checkBox")
    if box is not None:
        settings = {_local(e.tag): e for e in box}
        state = settings.get("checked", settings.get("default"))
        return "☒" if state is not None and _docx_on(state) else "☐"
    menu = _docx_prop(field, "ffData", "ddList")
    if menu is not None:
        items = [_attr(e, "val") or "" for e in menu if _local(e.tag) == "listEntry"]
        choices = {_local(e.tag): _attr(e, "val") for e in menu}
        return _chosen_item(items, choices.get("result"), choices.get("default"))
    return ""


def _docx_clear_fields_with_text(root: ET.Element) -> None:
    """Empty the form fields that have a saved result, which is read as text."""
    open_fields: list[ET.Element] = []
    without_text: list[ET.Element] = []  # the open ones with an empty result so far
    for e in _docx_live(root):
        tag = _local(e.tag)
        if tag == "fldChar":
            kind = _attr(e, "fldCharType")
            if kind == "begin":
                open_fields.append(e)
            elif open_fields and kind == "separate":
                without_text.append(open_fields[-1])
            elif open_fields and kind == "end":
                field = open_fields.pop()
                while without_text and without_text[-1] is field:
                    without_text.pop()
        elif without_text and tag == "t" and (e.text or "").strip():
            for field in without_text:
                field.clear()
            without_text.clear()


def _ooxml_table_rows(tbl: ET.Element, nested: bool = False) -> list[list[str]]:
    """Table rows on the grid: a merged cell fills every column it spans.

    Markdown has no spans, so a horizontally merged cell (gridSpan) repeats its
    text, a vertically merged one (vMerge continue) repeats the cell above, and
    skipped grid columns (gridBefore/gridAfter) are empty. Otherwise a merged
    header shifts every value after it into the wrong column.

    Spans and padding make a table larger than its file, so both are bounded.
    A table inside a cell or text box becomes plain text and gets neither: each
    level would multiply the one below, gigabytes from a file of a few hundred bytes.
    """
    if nested:
        return [
            [
                _ooxml_text(tc).removeprefix("\n")
                for tc in _ooxml_children(tr)
                if _local(tc.tag) == "tc"
            ]
            for tr in _ooxml_children(tbl)
            if _local(tr.tag) == "tr"
        ]
    rows: list[list[str]] = []
    width = chars = 0
    for tr in _ooxml_children(tbl):
        if _local(tr.tag) != "tr":
            continue
        cells = [""] * _docx_int(_docx_prop(tr, "trPr", "gridBefore"))
        for tc in _ooxml_children(tr):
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
                filled = above + [""] * (span - len(above))
            else:
                # Each paragraph of the cell starts with a line break: drop the first.
                filled = [_ooxml_text(tc).removeprefix("\n")] * span
            cells.extend(filled)
            chars += sum(map(len, filled))
            if len(cells) > MAX_CELLS or chars > MAX_CHARS:
                break
        cells.extend([""] * _docx_int(_docx_prop(tr, "trPr", "gridAfter")))
        width = max(width, len(cells))
        if width * (len(rows) + 1) > MAX_CELLS or chars > MAX_CHARS:
            width = max(map(len, rows), default=1)
            rows.append(["[... the rest of this table is too large to show]"])
            break
        rows.append(cells)
    for cells in rows:
        cells.extend([""] * (width - len(cells)))
    return rows


def _docx_paragraph(p: ET.Element, styles: dict[str, str]) -> DocxParagraph:
    prop = _docx_prop(p, "pPr", "pStyle")
    style_id = (_attr(prop, "val") or "") if prop is not None else ""
    style = styles.get(style_id, style_id).lower()
    para = DocxParagraph(_docx_runs(p))
    if m := re.match(r"heading\s*(\d)", style):
        para.heading = min(max(int(m.group(1)), 1), 6)
    elif style == "title":
        para.heading = 1
    num_id, _ = _docx_num_pr(p)
    para.number = p.get(_DOCX_NUMBER, "")
    para.level = int(p.get(_DOCX_LEVEL, "0"))
    # numId 0 takes the paragraph out of the list its style puts it in. A level
    # that draws an empty number shows no marker in Word, so it gets no bullet.
    para.is_list = (
        num_id != "0"
        and p.get(_DOCX_NUMBER) != ""
        and (
            "list" in style
            or _DOCX_LEVEL in p.attrib
            or _docx_prop(p, "pPr", "numPr") is not None
        )
    )
    return para


# --- Excel -------------------------------------------------------------------

# Built-in number formats that show a date or time. The file has no code for them.
# 27 to 36 and 50 to 58 belong to the Chinese, Japanese and Korean versions of Excel.
_DATE_FMT_IDS = {*range(14, 23), *range(27, 37), 45, 47, *range(50, 59)}


def _date_kind(code: str) -> str:
    """ "date" for dates and times of day, "duration" for elapsed time ([h]:mm)."""
    # A quoted "[m]" can be a unit label, e.g. for metres.
    # "_x" is a gap as wide as x and "*x" fills the cell with it. An amount can have
    # its currency in such gaps: "#,##0.00\ _D_M_-".
    code = re.sub(r'"[^"]*"|[\\_*].', "", code).lower()
    if re.search(r"\[(h+|m+|s+)\]", code):
        return "duration"
    code = re.sub(r"\[[^\]]*\]", "", code)
    return "date" if re.search(r"[dmyhs]", code) and "general" not in code else ""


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
            target = posixpath.join("xl", target)
            rels[rel.get("Id", "")] = posixpath.normpath(target).lstrip("/")
    sheets = [
        (
            s.get("name", "?")
            + (" (hidden)" if s.get("state") in ("hidden", "veryHidden") else ""),
            rels.get(_attr(s, "id") or "", ""),
        )
        for s in wb.iter()
        if _local(s.tag) == "sheet"
    ]

    shared: list[str] = []
    if r.has("xl/sharedStrings.xml"):
        shared = [
            _xlsx_text(_texts(si))
            for si in r.xml("xl/sharedStrings.xml")
            if _local(si.tag) == "si"
        ]

    date_styles: dict[int, str] = {}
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
            if fid in custom:
                date_styles[i] = _date_kind(custom[fid])
            elif fid in _DATE_FMT_IDS:
                date_styles[i] = "date"
            elif fid == 46:  # [h]:mm:ss
                date_styles[i] = "duration"

    out = _Out()
    cells = 0
    people: dict[str | None, str | None] | None = None
    for n, (name, target) in enumerate(sheets, 1):
        out.add(f"## Sheet {n} of {len(sheets)}: {name}\n")
        if not target or not r.has(target):
            out.add("(sheet data missing)\n")
            continue
        comments: dict[str, list[str]] = {}
        try:
            parts = dict(_docx_rels(r, target).values())
            if people is None and "threadedComment" in parts:
                people = {}  # A damaged author part must not be retried per sheet.
                if not _office_people(r, people, "xl/persons/", "displayName"):
                    out.add("[Some comment authors could not be read]\n")
            comments, damaged = _xlsx_comments(r, parts, people or {})
        except Exception:  # as for SmartArt: the cells are still worth reading
            damaged = True
        if damaged:
            which = "Some" if comments else "The"
            out.add(f"[{which} comments of this sheet could not be read]\n")
        commented: dict[str, str] = {}
        for row in r.xml(target).iter():
            if _local(row.tag) != "row":
                continue
            values: list[str] = []
            following = 0
            for c in row:
                if _local(c.tag) != "c":
                    continue
                cells += 1
                if cells > MAX_CELLS:
                    break
                value = _cell_value(c, shared, date_styles, date1904, formulas=formulas)
                if c.get("r", "") in comments:
                    commented[c.get("r", "")] = value
                # A cell without a reference follows the one before it.
                col = _column_index(c.get("r", ""))
                if col is None:
                    col = following
                following = col + 1
                if not value:
                    continue  # padding for an empty cell costs and shows nothing
                while len(values) < col:
                    values.append("")
                values.append(value)
            if cells > MAX_CELLS:
                out.add(f"[... stopped after {MAX_CELLS} cells]")
                out.truncated = True
                break
            if any(v for v in values) and not out.add_row(values):
                break
        if comments:
            out.add("\n[Comments]")
        for ref, texts in comments.items():
            # The rows have no numbers, so say what stands in the cell.
            value = commented.get(ref, "")[:100]
            where = f"{ref} ({value})" if value else ref
            for text in texts:
                out.add(f"{where}: {text}")
        out.add("")
        if out.truncated:
            break
    summary = _n(len(sheets), "sheet")
    return DocumentText(out.text(), summary, out.truncated)


def _xlsx_comments(
    r: _ZipReader, parts: dict[str, str], people: dict[str | None, str | None]
) -> tuple[dict[str, list[str]], bool]:
    """Cell -> what people wrote about it, with who wrote it. And if any was lost.

    Newer comments have a part of their own, so one damaged part leaves the other.
    """
    comments: dict[str, list[str]] = {}
    roots: dict[str, ET.Element] = {}
    kinds = [kind for kind in ("threadedComment", "comments") if kind in parts]
    for kind in kinds:
        with contextlib.suppress(Exception):
            roots[kind] = r.xml(parts[kind])
    if "threadedComment" in roots:
        for e in roots["threadedComment"]:
            text = next((c.text or "" for c in e if _local(c.tag) == "text"), "")
            said = _said(people.get(e.get("personId")), text, e.get("done") == "1")
            comments.setdefault(e.get("ref", ""), []).append(said)
    if "comments" in roots:
        root = roots["comments"]
        authors = [e.text for e in root.iter() if _local(e.tag) == "author"]
        threaded = set(comments)
        for e in root.iter():
            # For older versions, Excel puts a copy of each thread here as well.
            if _local(e.tag) != "comment" or (ref := e.get("ref", "")) in threaded:
                continue
            i = e.get("authorId", "")
            known = i.isdecimal() and len(i) < 9 and int(i) < len(authors)
            said = _said(authors[int(i)] if known else None, _xlsx_text(_texts(e)))
            comments.setdefault(ref, []).append(said)
    return comments, len(roots) < len(kinds)


def _office_people(
    r: _ZipReader, people: dict[str | None, str | None], start: str, name: str
) -> bool:
    """Add id -> name of the people who commented. False if a part is damaged."""
    complete = True
    for part in r.names():
        if part.startswith(start) and part.endswith(".xml"):
            try:
                people.update((e.get("id"), e.get(name)) for e in r.xml(part))
            except Exception:  # the other parts still have names
                complete = False
    return complete


def _said(author: str | None, text: str, resolved: bool = False) -> str:
    """One comment. Excel often starts the text itself with the author's name."""
    text = text.strip()
    if author and not text.startswith(f"{author}:"):
        text = f"{author[:200]}: {text}"
    return text + (" (resolved)" if resolved else "")


def _xlsx_text(text: str) -> str:
    """Text without escapes like ``_x000D_``, a carriage return.

    Nothing is left of a character that shows nothing, and a space of a blank one.
    """

    def shown(m: re.Match[str]) -> str:
        char = chr(int(m[1], 16))
        if char.isprintable():
            return char
        return " " if char.isspace() and text[m.end() : m.end() + 1] != "\n" else ""

    return re.sub("_x([0-9A-Fa-f]{4})_", shown, text)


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
    date_styles: dict[int, str],
    date1904: bool,
    *,
    formulas: bool,
) -> str:
    kind = c.get("t", "n")
    v = next((e.text or "" for e in c if _local(e.tag) == "v"), "")
    formula = next((e for e in c if _local(e.tag) == "f"), None)
    if kind == "s":
        value = shared[int(v)] if v.isdigit() and int(v) < len(shared) else ""
    elif kind == "inlineStr":
        value = _xlsx_text(_texts(c))
    elif not v:
        value = ""
    elif kind == "b":
        value = "TRUE" if v == "1" else "FALSE"
    elif kind == "n":
        value = _number(v, date_styles.get(int(c.get("s", "0") or 0), ""), date1904)
    else:
        value = _xlsx_text(v)
    if formula is None:
        return value
    if not v and kind != "str":
        # Written by a program that did not calculate: never pass it off as empty.
        return f"(not calculated: ={formula.text or '...'})"
    return f"{value} (={formula.text})" if formulas and formula.text else value


def _number(v: str, kind: str, date1904: bool) -> str:
    """A number the way the sheet shows it: a date, elapsed time, or 15 digits."""
    try:
        number = float(v)
        if not kind:
            # Excel stores 0.1 + 0.2 as 0.30000000000000004 and shows 0.3
            return v if len(v) <= 15 or "E" in v.upper() else f"{number:.15g}"
        seconds = round(number * 86400)
        if kind == "duration":
            sign, seconds = "-" if seconds < 0 else "", abs(seconds)
            return f"{sign}{seconds // 3600}:{seconds // 60 % 60:02}:{seconds % 60:02}"
        # Serials have no time zone; UTC only keeps the arithmetic free of one.
        base = (
            datetime(1904, 1, 1, tzinfo=timezone.utc)
            if date1904
            else datetime(1899, 12, 30, tzinfo=timezone.utc)
        )
        # Excel's 1900 system reserves serial 60 for a nonexistent leap day.
        # The epoch above accounts for it only from March 1900 onward.
        if not date1904 and 1 <= number < 60:
            seconds += 86400
        d = base + timedelta(seconds=seconds)
    except (ValueError, OverflowError):
        return v
    if 0 <= number < 1:
        return d.strftime("%H:%M:%S")
    if seconds % 86400 == 0:
        return d.date().isoformat()
    return d.strftime("%Y-%m-%d %H:%M:%S")


# --- PowerPoint --------------------------------------------------------------


def _pptx_slide_order(r: _ZipReader) -> list[str] | None:
    """Slide parts in presentation order (``p:sldIdLst``); None without one."""
    if not (r.has("ppt/presentation.xml") and r.has("ppt/_rels/presentation.xml.rels")):
        return None
    rels = {
        rel.get("Id", ""): posixpath.normpath(
            "ppt/" + rel.get("Target", "").lstrip("/").removeprefix("ppt/")
        )
        for rel in r.xml("ppt/_rels/presentation.xml.rels")
    }
    # sldId carries a plain ``id`` too; the relationship is the namespaced one.
    order = [
        rels.get(next((v for k, v in e.attrib.items() if k.endswith("}id")), ""), "")
        for e in r.xml("ppt/presentation.xml").iter()
        if _local(e.tag) == "sldId"
    ]
    return [n for n in order if r.has(n)] or None


def _pptx_shapes(
    r: _ZipReader, el: ET.Element, out: _Out, graphics: dict[str, tuple[str, str]]
) -> None:
    for child in el:
        tag = _local(child.tag)
        if tag == "p":
            if (text := _ooxml_text(child)).strip():
                out.add(text)
        elif tag == "tbl":
            for row in _ooxml_table_rows(child):
                out.add_row(row)
        elif tag == "relIds":
            # Taken out: a graphic is read once, however often the slide names it.
            kind, part = graphics.pop(_attr(child, "dm") or "", ("", ""))
            if kind != "diagramData":
                continue
            try:
                for point in _smartart_points(r.xml(part)):
                    _pptx_shapes(r, point, out, {})
            except Exception:
                # Damage can fail anywhere (a corrupt deflate stream, a number too
                # long to convert). The rest of the deck is still worth reading.
                out.add("[A SmartArt graphic could not be read]")
        elif tag == "chart":
            kind, part = graphics.pop(_attr(child, "id") or "", ("", ""))
            if kind == "chart":
                try:
                    _add_chart(r.xml(part), out)
                except Exception:
                    out.add("[A chart could not be read]")
            elif kind == "chartEx":  # waterfall, funnel, map and the like
                out.add("[A chart of a kind that cannot be read]")
        elif tag != "Fallback":
            _pptx_shapes(r, child, out, graphics)


def _add_chart(root: ET.Element, out: _Out) -> None:
    """A chart as a table: a row for each category, a column for each series.

    Series that have other categories, as in a scatter plot, get their own table.
    """
    title = next((e for e in root.iter() if _local(e.tag) == "chart"), root)
    title_text = " ".join(
        t
        for e in title
        if _local(e.tag) == "title"
        for p in e.iter()
        if _local(p.tag) == "p" and (t := _ooxml_text(p).strip())
    )
    if not title_text:
        title_text = " ".join(
            _first_value(tx)
            for e in title
            if _local(e.tag) == "title"
            for tx in e
            if _local(tx.tag) == "tx"
        )
    out.add(f"[Chart: {title_text}]" if title_text else "[Chart]")
    date1904 = any(_local(e.tag) == "date1904" and _docx_on(e) for e in root)
    tables: list[tuple[list[dict[int, str]], list[tuple[str, dict[int, str]]]]] = []
    for ser in _chart_series(root):
        data = {
            _local(e.tag): _chart_points(e, date1904)
            for e in ser
            if _local(e.tag) in ("tx", "val", "yVal")
        }
        by_kind = {_local(e.tag): e for e in ser}
        named = by_kind.get("cat", by_kind.get("xVal"))
        categories = [] if named is None else _chart_levels(named, date1904)
        name = " ".join(data.get("tx", {}).values())
        if not tables or (any(categories) and tables[-1][0] != categories):
            tables.append((categories, []))
        tables[-1][1].append((name, data.get("val", data.get("yVal", {}))))
    for categories, series in tables:
        inner = categories[0] if categories else {}
        rows = sorted({*inner, *(i for _, values in series for i in values)})
        if len(rows) * (len(series) + len(categories[1:])) > MAX_CELLS:
            out.add("[... the data of this chart is too large to show]")
            out.omitted = True
            continue
        out.add_row(["", *(name for name, _ in series)])
        for i, label in zip(rows, _chart_labels(categories, rows)):
            if not out.add_row([label, *(v.get(i, "") for _, v in series)]):
                return


def _chart_series(el: ET.Element) -> Iterator[ET.Element]:
    """The series that are drawn. Those filtered out are kept in an ``extLst``."""
    for child in el:
        if _local(child.tag) == "ser":
            yield child
        elif _local(child.tag) != "extLst":
            yield from _chart_series(child)


def _chart_levels(el: ET.Element, date1904: bool) -> list[dict[int, str]]:
    """The categories, as position -> text. Of several levels, the inner one first."""
    levels = [_chart_points_of(e) for e in el.iter() if _local(e.tag) == "lvl"]
    return levels or [_chart_points(el, date1904)]


def _chart_labels(levels: list[dict[int, str]], rows: list[int]) -> Iterator[str]:
    """The category of each row, such as "2025 Q1" for "Q1" below "2025".

    An outer level is given only where it changes. Made one at a time, because a
    small file can put one long text above very many rows.
    """
    inner, *outer = levels or [{}]
    changes = [deque(sorted(level.items())) for level in outer]
    above = [""] * len(outer)
    for i in rows:
        for n, ahead in enumerate(changes):
            while ahead and ahead[0][0] <= i:
                above[n] = ahead.popleft()[1]
        yield " ".join(filter(None, [*above[::-1], inner[i]])) if i in inner else ""


def _chart_points(el: ET.Element, date1904: bool) -> dict[int, str]:
    """Position -> text or number, from the copy of the data kept in the chart."""
    points = _chart_points_of(el)
    if any(_local(e.tag) in ("numCache", "numLit") for e in el.iter()):
        codes = (e.text or "" for e in el.iter() if _local(e.tag) == "formatCode")
        kind = _date_kind(next(codes, ""))
        points = {i: _number(v, kind, date1904) for i, v in points.items()}
    if not points and (text := _first_value(el)):
        points = {0: text}
    return points


def _chart_points_of(el: ET.Element) -> dict[int, str]:
    return {
        int(idx): _first_value(pt)
        for pt in el.iter()
        if _local(pt.tag) == "pt" and re.fullmatch(r"\d{1,9}", idx := pt.get("idx", ""))
    }


def _first_value(el: ET.Element) -> str:
    return next((e.text or "" for e in el.iter() if _local(e.tag) == "v"), "").strip()


def _pptx_comments(
    r: _ZipReader, part: str, people: dict[str | None, str | None]
) -> Iterator[str]:
    """What reviewers wrote about a slide, in the old and the new form."""
    for e in r.xml(part).iter():
        if _local(e.tag) not in ("cm", "reply"):
            continue
        text = "\n".join(
            _ooxml_text(body).strip()
            if _local(body.tag) == "txBody"
            else body.text or ""
            for body in e
            if _local(body.tag) in ("text", "txBody")
        )
        yield _said(people.get(e.get("authorId")), text, e.get("status") == "resolved")


def _smartart_points(root: ET.Element) -> Iterator[ET.Element]:
    """The points of a SmartArt graphic, which hold its text, in the order shown."""
    points = {e.get("modelId", ""): e for e in root.iter() if _local(e.tag) == "pt"}
    below: dict[str, list[tuple[int, list[str]]]] = {}
    for e in root.iter():
        if _local(e.tag) == "cxn" and e.get("type", "parOf") == "parOf":
            order = e.get("srcOrd", "")
            # What an arrow says is before or after the point that it belongs to.
            ids = [e.get(name, "") for name in ("parTransId", "destId", "sibTransId")]
            below.setdefault(e.get("srcId", ""), []).append(
                (int(order) if order.isdecimal() else 0, ids)
            )
    todo = [i for i, e in points.items() if e.get("type") == "doc"]
    while todo:
        i = todo.pop()
        # Taken out, so that a graphic that contains itself comes to an end.
        if (point := points.pop(i, None)) is not None:
            yield point
            for _, ids in sorted(below.get(i, []), reverse=True):
                todo.extend(reversed(ids))


# What a notes page repeats besides the notes themselves: the picture of the slide
# and the header, date, footer and number of the page.
_PPTX_PAGE_PARTS = {"sldImg", "hdr", "dt", "ftr", "sldNum"}


def _pptx_notes(r: _ZipReader, rels: dict[str, tuple[str, str]]) -> ET.Element | None:
    """The speaker notes of a slide, which are in a part of their own, if any."""
    part = next(
        (target for kind, target in rels.values() if kind == "notesSlide"), None
    )
    if part is None:
        return None
    root = r.xml(part)
    for parent in list(root.iter()):
        for shape in list(parent):
            if _local(shape.tag) == "sp" and any(
                _attr(e, "type") in _PPTX_PAGE_PARTS
                for e in shape.iter()
                if _local(e.tag) == "ph"
            ):
                parent.remove(shape)
    return root if _texts(root).strip() else None


def _pptx(r: _ZipReader) -> DocumentText:
    # Part numbers don't follow moved or deleted slides; the presentation's own
    # list does, and leaves out orphaned parts.
    slides = _pptx_slide_order(r) or sorted(
        (n for n in r.names() if re.fullmatch(r"ppt/slides/slide\d+\.xml", n)),
        key=lambda n: int(re.findall(r"\d+", n)[-1]),
    )
    out = _Out()
    people: dict[str | None, str | None] | None = None
    for i, name in enumerate(slides, 1):
        root = r.xml(name)
        hidden = " (hidden)" if root.get("show") in ("0", "false") else ""
        out.add(f"--- Slide {i} of {len(slides)}{hidden} ---")
        rels = _docx_rels(r, name)
        _pptx_shapes(r, root, out, dict(rels))
        if (notes := _pptx_notes(r, rels)) is not None:
            out.add("[Speaker notes]")
            _pptx_shapes(r, notes, out, {})
        for part in [part for kind, part in rels.values() if kind == "comments"]:
            out.add("[Comments]")
            try:
                if people is None:
                    people = {}  # Cache failure too, rather than retry per slide.
                    for prefix in ("ppt/commentAuthors", "ppt/authors"):
                        if not _office_people(r, people, prefix, "name"):
                            out.add("[Some comment authors could not be read]")
                for comment in _pptx_comments(r, part, people):
                    out.add(comment)
            except Exception:  # as for SmartArt: the slides are still worth reading
                out.add("[These comments could not be read]")
        out.add("")
        if out.truncated:
            break
    summary = _n(len(slides), "slide")
    return DocumentText(out.text(), summary, out.truncated or out.omitted)


# --- OpenDocument ------------------------------------------------------------


def _odf_text(el: ET.Element) -> str:
    """Text of a paragraph or cell, with spaces, tabs and line breaks."""
    parts = [el.text or ""]
    for child in el:
        tag = _local(child.tag)
        if tag == "s":  # a run of spaces
            # Capped: a tag of 20 bytes can claim any number.
            parts.append(" " * min(_odf_int(child, "c"), 100))
        elif tag == "tab":
            parts.append("\t")
        elif tag == "line-break":
            parts.append("\n")
        elif tag == "fieldmark":
            parts.append(_odf_form_field(child))
        elif tag != "annotation":  # a comment is not part of the value
            text = _odf_text(child)
            # Paragraphs of a cell stay apart, and so do the items of a list in it.
            block = tag in ("p", "h", "list", "list-item", "list-header")
            parts.append("\n" + text if block and any(parts) else text)
        parts.append(child.tail or "")
    return "".join(parts)


def _odf_form_field(field: ET.Element) -> str:
    """The same for LibreOffice, which keeps these fields when it saves a Word form."""
    kind = (_attr(field, "type") or "").rpartition(".")[2]
    params = [(_attr(p, "name"), _attr(p, "value") or "") for p in field]
    if kind == "FORMCHECKBOX":
        return "☒" if ("Checkbox_Checked", "true") in params else "☐"
    if kind == "FORMDROPDOWN":
        items = [value for name, value in params if name == "Dropdown_ListEntry"]
        return _chosen_item(items, dict(params).get("Dropdown_Selected"))
    return ""


def _odf_int(el: ET.Element, name: str) -> int:
    return max(1, int(_attr(el, name) or 1))


def _odf_row(row: ET.Element) -> list[str]:
    """Cells on the grid: repeated and covered ones keep their columns."""
    values: list[str] = []
    gap = 0  # empty cells, added only once a value follows
    for cell in row:
        tag = _local(cell.tag)
        if tag not in ("table-cell", "covered-table-cell"):
            continue
        repeat = _odf_int(cell, "number-columns-repeated")
        value = (
            _attr(cell, "date-value") or _odf_text(cell) or _attr(cell, "value") or ""
            if tag == "table-cell"
            else ""
        )
        if not value.strip():
            gap += repeat
        elif len(values) + gap + repeat > _MAX_COLUMNS:
            raise DocumentError("The document has a table with too many columns.")
        else:
            values.extend([""] * gap + [value] * repeat)
            gap = 0
    return values


def _odf_style_of(el: ET.Element) -> tuple[str, str | None]:
    """A style name means something only with its family: a table can have the
    name of a paragraph style."""
    return ("table" if _local(el.tag) == "table" else "paragraph"), _attr(
        el, "style-name"
    )


def _odf_first_style(root: ET.Element) -> tuple[str, str | None] | None:
    """The style of the first paragraph or table of a text document."""
    for body in root:
        for text in body:
            for el in text.iter() if _local(text.tag) == "text" else ():
                if _local(el.tag) in ("p", "h", "table"):
                    return _odf_style_of(el)
    return None


def _odf_headers_footers(
    shared: ET.Element, root: ET.Element, number: Callable[[ET.Element], None]
) -> tuple[list[ET.Element], list[ET.Element]]:
    """The page headers and footers of a text document, each text once."""
    masters = {
        _attr(el, "name"): el for el in shared.iter() if _local(el.tag) == "master-page"
    }
    # The file also holds page styles that no page has. The style of a paragraph,
    # or the one it builds on, can name the page style to go on with; the pages
    # start with "Standard" unless the first paragraph does.
    styles = {
        (_attr(el, "family"), _attr(el, "name")): el
        for part in (shared, root)
        for el in part.iter()
        if _local(el.tag) == "style"
    }

    def page_style(key: tuple[str, str | None] | None) -> str | None:
        if key is None:
            return None
        family, name = key
        for _ in range(20):  # a damaged file can go round in circles
            style = styles.get((family, name))
            if style is None:
                return None
            if page := _attr(style, "master-page-name"):
                return page
            name = _attr(style, "parent-style-name")
        return None

    names = dict.fromkeys(
        _odf_style_of(el) for el in root.iter() if _local(el.tag) in ("p", "h", "table")
    )
    used = [page_style(name) for name in names]
    if page_style(_odf_first_style(root)) is None:
        used.insert(
            0, "Standard" if "Standard" in masters else next(iter(masters), None)
        )
    found: dict[str, list[ET.Element]] = {"header": [], "footer": []}
    seen: set[str | None] = {None, ""}
    i = 0
    while i < len(used):
        name = used[i]
        i += 1
        if name in seen or name not in masters:
            continue
        seen.add(name)
        used.append(_attr(masters[name], "next-style-name"))
        for part in masters[name]:
            where = _local(part.tag).split("-")[0]
            if where not in found or _attr(part, "display") == "false":
                continue
            number(part)
            text = _odf_text(part).strip()
            tags = {_local(e.tag) for e in part.iter()}  # a comment is always shown
            key = f"{where}:{text}"
            paged = "page-number" in tags and _is_page_number(text)
            if "annotation" not in tags and (key in seen or not text or paged):
                continue
            seen.add(key)
            found[where].append(part)
    return found["header"], found["footer"]


def _odf(r: _ZipReader) -> DocumentText:
    if r.has("META-INF/manifest.xml") and b"encryption-data" in r.raw(
        "META-INF/manifest.xml"
    ):
        raise DocumentError("The document is password-protected.")
    root = r.xml("content.xml")
    for el in list(root.iter()):
        for child in list(el):
            if _local(child.tag) == "tracked-changes":  # text that was deleted
                el.remove(child)
    out = _Out()
    tables = slides = cells = 0

    def walk(el: ET.Element) -> None:
        nonlocal tables, slides, cells
        for child in el:
            if out.truncated:
                return
            tag = _local(child.tag)
            if tag == "h":
                level = min(_odf_int(child, "outline-level"), 6)
                out.add("#" * level + " " + _odf_text(child))
            elif tag == "p":
                if (text := _odf_text(child)).strip():
                    out.add(text)
            elif tag == "table":
                tables += 1
                out.add(f"## {_attr(child, 'name') or f'Table {tables}'}\n")
                for row in child.iter():
                    if _local(row.tag) != "table-row" or not (values := _odf_row(row)):
                        continue
                    for _ in range(_odf_int(row, "number-rows-repeated")):
                        cells += len(values)
                        if cells > MAX_CELLS:
                            out.add(f"[... stopped after {MAX_CELLS} cells]")
                            out.truncated = True
                        if out.truncated or not out.add_row(values):
                            return
                if comments := ods_comments(child, _odf_text, _MAX_COLUMNS):
                    out.add("\n[Comments]")
                for where, said in comments:
                    out.add(f"{where}: {_said(*said)}")
                out.add("")
            elif tag == "page":
                slides += 1
                out.add(f"--- Slide {slides} ---")
                walk(child)
                notes = [e for e in child if _local(e.tag) == "annotation"]
                if notes:
                    out.add("[Comments]")
                for note in notes:
                    out.add(_said(*odf_comment(note, _odf_text)))
            elif tag == "annotation":
                continue  # shown below its slide
            elif tag == "notes" and _odf_text(child).strip():
                out.add("[Speaker notes]")
                walk(child)
            else:
                walk(child)

    # Many page styles, each with an address of its own, must not crowd out the
    # text: headers and footers share a tenth of the size limit.
    page = _Out(scale=10)

    def page_parts(label: str, parts: list[ET.Element]) -> list[str]:
        nonlocal out
        body, out, start = out, page, len(page.parts)
        try:
            for part in parts:
                if not page.add(label):
                    break
                walk(part)
        finally:
            out = body
        lines = page.parts[start:]
        if page.truncated:
            note = "[... more page headers and footers not shown]"
            if lines and lines[-1] == "[... text truncated]":
                lines[-1] = note
            elif lines:
                lines.append(note)
        return lines

    notes: list[str] = []
    header_lines: list[str] = []
    footer_lines: list[str] = []
    if any(_local(el.tag) == "text" for body in root for el in body):
        shared = r.xml("styles.xml") if r.has("styles.xml") else ET.Element("styles")
        # The styles of content.xml are not for the page parts in styles.xml, which
        # may have others with the same names.
        for part, styles in ((root, (shared, root)), (shared, (shared,))):
            links = odt_link_addresses(part, _address_behind, MAX_CHARS // 2)
            odt_mark_struck(part, *styles, marked_links=links)
            odt_mark_links(part, _address_behind, MAX_CHARS // 2, addresses=links)
        odt_numberer(shared, root)(root)
        headers, footers = _odf_headers_footers(shared, root, odt_numberer(shared))
        comments = odt_take_comments([*headers, root, *footers], _odf_text)
        notes = odt_take_notes(root, _odf_text) + comments
        header_lines = page_parts("[Page header]", headers)
        footer_lines = page_parts("[Page footer]", footers)
    for line in header_lines:
        out.add(line)
    before, tables, cells = len(out.parts), 0, 0
    walk(root)
    if slides:
        summary = _n(slides, "slide")
    elif tables:
        summary = _n(tables, "table")
    else:
        summary = _n(len(out.parts) - before, "paragraph")
    for note in notes:
        out.add(note)
    for line in footer_lines:
        out.add(line)
    return DocumentText(out.text(), summary, out.truncated)
