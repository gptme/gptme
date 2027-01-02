"""Tests for reading PDF, Word, Excel and PowerPoint files as text."""

import zipfile
import zlib
from pathlib import Path
from typing import Any

import pytest

from gptme.util import documents
from gptme.util.context import embed_attached_file_content
from gptme.util.documents import DocumentError, document_to_text

W = 'xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"'
S = 'xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"'
R = 'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships"'
A = 'xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main"'


def _zip(path: Path, parts: dict[str, str]) -> Path:
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as zf:
        for name, data in parts.items():
            zf.writestr(name, data)
    return path


def _docx(path: Path) -> Path:
    body = f"""<w:document {W}><w:body>
<w:p><w:pPr><w:pStyle w:val="Heading1"/></w:pPr><w:r><w:t>Invoice 42</w:t></w:r></w:p>
<w:p><w:r><w:t>Dear </w:t></w:r><w:r><w:t>customer,</w:t></w:r></w:p>
<w:p><w:pPr><w:numPr><w:numId w:val="1"/></w:numPr></w:pPr><w:r><w:t>first item</w:t></w:r></w:p>
<w:tbl><w:tr><w:tc><w:p><w:r><w:t>Item</w:t></w:r></w:p></w:tc><w:tc><w:p><w:r><w:t>Price</w:t></w:r></w:p></w:tc></w:tr>
<w:tr><w:tc><w:p><w:r><w:t>Tea</w:t></w:r></w:p></w:tc><w:tc><w:p><w:r><w:t>12.50</w:t></w:r></w:p></w:tc></w:tr></w:tbl>
</w:body></w:document>"""
    return _zip(path, {"word/document.xml": body})


def _xlsx(path: Path, first_sheet_target: str = "worksheets/sheet1.xml") -> Path:
    return _zip(
        path,
        {
            "xl/workbook.xml": f'<workbook {S} {R}><sheets><sheet name="Costs" sheetId="1" r:id="rId1"/>'
            f'<sheet name="Empty" sheetId="2" r:id="rId2"/></sheets></workbook>',
            "xl/_rels/workbook.xml.rels": '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
            f'<Relationship Id="rId1" Target="{first_sheet_target}"/>'
            '<Relationship Id="rId2" Target="worksheets/sheet2.xml"/></Relationships>',
            "xl/sharedStrings.xml": f"<sst {S}><si><t>Date</t></si><si><t>Amount</t></si></sst>",
            "xl/styles.xml": f'<styleSheet {S}><cellXfs count="2"><xf numFmtId="0"/><xf numFmtId="14"/></cellXfs></styleSheet>',
            "xl/worksheets/sheet1.xml": f"""<worksheet {S}><sheetData>
<row r="1"><c r="A1" t="s"><v>0</v></c><c r="B1" t="s"><v>1</v></c></row>
<row r="2"><c r="A2" s="1"><v>46295</v></c><c r="B2"><v>10</v></c></row>
<row r="3"><c r="A3" s="1"><v>46296</v></c><c r="C3"><f>SUM(B2:B2)</f><v>10</v></c></row>
</sheetData></worksheet>""",
            "xl/worksheets/sheet2.xml": f"<worksheet {S}><sheetData/></worksheet>",
        },
    )


def _minimal_pdf(path: Path, text: str | None) -> Path:
    stream = f"BT /F1 24 Tf 72 720 Td ({text}) Tj ET".encode() if text else b""
    objs = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        (
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R "
            b"/Resources << /Font << /F1 5 0 R >> >> >>"
        ),
        b"<< /Length %d >>\nstream\n" % len(stream) + stream + b"\nendstream",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]
    out = bytearray(b"%PDF-1.4\n")
    offsets = []
    for i, obj in enumerate(objs, 1):
        offsets.append(len(out))
        out += b"%d 0 obj\n" % i + obj + b"\nendobj\n"
    xref = len(out)
    out += b"xref\n0 %d\n0000000000 65535 f \n" % (len(objs) + 1)
    for off in offsets:
        out += b"%010d 00000 n \n" % off
    out += b"trailer\n<< /Size %d /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF\n" % (
        len(objs) + 1,
        xref,
    )
    path.write_bytes(bytes(out))
    return path


def test_docx_headings_lists_tables(tmp_path):
    doc = document_to_text(_docx(tmp_path / "letter.docx"))
    assert "# Invoice 42" in doc.text
    assert "Dear customer," in doc.text
    assert "- first item" in doc.text
    assert "| Item | Price |" in doc.text
    assert "| Tea | 12.50 |" in doc.text
    assert doc.summary == "3 paragraphs, 1 table"


def test_xlsx_dates_shown_as_dates_and_columns_kept(tmp_path):
    doc = document_to_text(_xlsx(tmp_path / "costs.xlsx"))
    assert "## Sheet 1 of 2: Costs" in doc.text
    assert "| Date | Amount |" in doc.text
    assert "| 2026-09-30 | 10 |" in doc.text
    assert "46295" not in doc.text
    # C3 keeps its column: an empty B3 between
    assert "| 2026-10-01 |  | 10 |" in doc.text
    assert doc.summary == "2 sheets"


@pytest.mark.parametrize(
    "target",
    [
        "./worksheets/sheet1.xml",
        "../xl/worksheets/sheet1.xml",
        "/xl/worksheets/sheet1.xml",
    ],
)
def test_xlsx_resolves_worksheet_relationship_targets(
    tmp_path: Path, target: str
) -> None:
    path = _xlsx(tmp_path / "costs.xlsx", first_sheet_target=target)
    doc = document_to_text(path)
    assert "| Date | Amount |" in doc.text
    assert "| 2026-09-30 | 10 |" in doc.text
    assert "(sheet data missing)" not in doc.text


def test_xlsx_formulas_on_request(tmp_path):
    path = _xlsx(tmp_path / "costs.xlsx")
    assert "=SUM" not in document_to_text(path).text
    assert "10 (=SUM(B2:B2))" in document_to_text(path, formulas=True).text


def test_xlsx_escaped_characters(tmp_path):
    """``_x000D_`` is how Windows line breaks are saved, ``_x005F_`` an underscore."""
    texts = [
        "12 High Street_x000D_\nLeeds",
        "one_x000D_two",
        "bell_x0007_",
        "5_x20AC_",
        "half an emoji_xD83D_",
        "log_x005F_x000D_.txt",
        "a_x00_b_x000D",
    ]
    strings = "".join(f"<si><t>{text}</t></si>" for text in texts)
    cells = "".join(f'<c t="s"><v>{i}</v></c>' for i in range(len(texts)))
    cells += "<c t='inlineStr'><is><t>x_x000D_\ny</t></is></c>"
    cells += "<c t='str'><f>A1</f><v>x_x000D_\nz</v></c>"
    path = _zip(
        tmp_path / "orders.xlsx",
        {
            "xl/workbook.xml": f'<workbook {S} {R}><sheets><sheet name="A" sheetId="1" r:id="r1"/></sheets></workbook>',
            "xl/_rels/workbook.xml.rels": '<Relationships><Relationship Id="r1" Target="worksheets/sheet1.xml"/></Relationships>',
            "xl/sharedStrings.xml": f"<sst {S}>{strings}</sst>",
            "xl/worksheets/sheet1.xml": f"<worksheet {S}><sheetData><row>{cells}</row></sheetData></worksheet>",
        },
    )
    assert (
        "| 12 High Street Leeds | one two | bell | 5€ | half an emoji "
        "| log_x000D_.txt | a_x00_b_x000D | x y | x z |\n"
    ) in document_to_text(path).text


def test_pptx_slides_in_order(tmp_path):
    def slide(t):
        return f"<p:sld {A} xmlns:p='x'><a:p><a:r><a:t>{t}</a:t></a:r></a:p></p:sld>"

    path = _zip(
        tmp_path / "deck.pptx",
        {
            "ppt/slides/slide10.xml": slide("ten"),
            "ppt/slides/slide2.xml": slide("two"),
        },
    )
    doc = document_to_text(path)
    assert doc.text.index("two") < doc.text.index("ten")
    assert "--- Slide 2 of 2 ---" in doc.text


@pytest.mark.parametrize(
    ("first_target", "second_target"),
    [
        ("slides/slide1.xml", "slides/slide7.xml"),
        ("slides/slide1.xml", "./slides/slide7.xml"),
        ("./slides/slide1.xml", "./slides/slide7.xml"),
        ("/ppt/slides/slide1.xml", "/ppt/slides/slide7.xml"),
        ("ppt/slides/slide1.xml", "ppt/slides/slide7.xml"),
    ],
)
def test_pptx_follows_the_presentation_order(
    tmp_path: Path, first_target: str, second_target: str
) -> None:
    def slide(t):
        return f"<p:sld {A} xmlns:p='x'><a:p><a:r><a:t>{t}</a:t></a:r></a:p></p:sld>"

    r = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
    path = _zip(
        tmp_path / "moved.pptx",
        {
            "ppt/presentation.xml": f"<p:presentation xmlns:p='x' xmlns:r='{r}'>"
            "<p:sldIdLst><p:sldId id='256' r:id='rId3'/><p:sldId id='257' r:id='rId2'/>"
            "</p:sldIdLst></p:presentation>",
            "ppt/_rels/presentation.xml.rels": "<Relationships>"
            f"<Relationship Id='rId2' Target='{first_target}'/>"
            f"<Relationship Id='rId3' Target='{second_target}'/></Relationships>",
            "ppt/slides/slide1.xml": slide("first part"),
            "ppt/slides/slide7.xml": slide("moved to front"),
            "ppt/slides/slide9.xml": slide("orphan"),
        },
    )
    doc = document_to_text(path)
    assert doc.text.index("moved to front") < doc.text.index("first part")
    assert "orphan" not in doc.text
    assert "--- Slide 2 of 2 ---" in doc.text


def test_pptx_speaker_notes_follow_their_slide(tmp_path):
    def shape(kind, t):
        return f"<p:sp><p:nvPr><p:ph type='{kind}'/></p:nvPr><a:p><a:r><a:t>{t}</a:t></a:r></a:p></p:sp>"

    def notes_page(t):
        parts = shape("sldImg", "") + shape("body", t) + shape("sldNum", "7")
        return f"<p:notes {A} xmlns:p='x'><p:spTree>{parts}</p:spTree></p:notes>"

    def rels(number):
        kind = "http://schemas.openxmlformats.org/officeDocument/2006/relationships/notesSlide"
        target = f"../notesSlides/notesSlide{number}.xml"
        return f"<Relationships><Relationship Id='rId2' Type='{kind}' Target='{target}'/></Relationships>"

    slides = {
        f"ppt/slides/slide{i}.xml": f"<p:sld {A} xmlns:p='x'>{shape('title', t)}</p:sld>"
        for i, t in enumerate(["Results", "No notes", "Empty notes"], 1)
    }
    # The numbers of the notes don't have to be those of the slides.
    path = _zip(
        tmp_path / "talk.pptx",
        {
            **slides,
            "ppt/slides/_rels/slide1.xml.rels": rels(9),
            "ppt/slides/_rels/slide3.xml.rels": rels(8),
            "ppt/notesSlides/notesSlide8.xml": notes_page(" "),
            "ppt/notesSlides/notesSlide9.xml": notes_page("Mention the one-off sale"),
        },
    )
    assert document_to_text(path).text == (
        "--- Slide 1 of 3 ---\nResults\n[Speaker notes]\nMention the one-off sale\n\n"
        "--- Slide 2 of 3 ---\nNo notes\n\n"
        "--- Slide 3 of 3 ---\nEmpty notes\n"
    )


def test_pptx_smartart_reads_in_the_order_shown(tmp_path):
    def point(name, text="", kind="node"):
        return f"<d:pt modelId='{name}' type='{kind}'><d:t><a:p><a:r><a:t>{text}</a:t></a:r></a:p></d:t></d:pt>"

    def link(above, below, order, arrow=""):
        return f"<d:cxn srcId='{above}' destId='{below}' srcOrd='{order}' sibTransId='{arrow}'/>"

    points = (
        point("all", kind="doc")
        + point("c", "Ship")
        + point("b1", "by hand")
        + point("a", "Pick")
        + point("b", "Pack")
        + point("ab", "then", "sibTrans")
        + point("view", "a copy for the layout", "pres")
    )
    links = (
        link("all", "c", 10)
        + link("all", "b", 2)
        + link("all", "a", 0, arrow="ab")
        + link("b", "b1", 0)
        # A broken file can go in circles.
        + link("b1", "b", 0)
        + "<d:cxn type='presOf' srcId='a' destId='view' srcOrd='0'/>"
    )
    diagram = "http://schemas.openxmlformats.org/drawingml/2006/diagram"
    kind = "http://schemas.openxmlformats.org/officeDocument/2006/relationships/diagramData"
    path = _zip(
        tmp_path / "steps.pptx",
        {
            "ppt/slides/slide1.xml": f"<p:sld {A} {R} xmlns:p='x' xmlns:d='{diagram}'>"
            "<a:p><a:r><a:t>How it works</a:t></a:r></a:p>"
            "<p:graphicFrame><a:graphic><a:graphicData><d:relIds r:dm='rId4' r:lo='rId5'/>"
            "</a:graphicData></a:graphic></p:graphicFrame>"
            "<a:p><a:r><a:t>Any questions?</a:t></a:r></a:p></p:sld>",
            "ppt/slides/_rels/slide1.xml.rels": "<Relationships>"
            f"<Relationship Id='rId4' Type='{kind}' Target='../diagrams/data3.xml'/></Relationships>",
            "ppt/diagrams/data3.xml": f"<d:dataModel {A} xmlns:d='{diagram}'>"
            f"<d:ptLst>{points}</d:ptLst><d:cxnLst>{links}</d:cxnLst></d:dataModel>",
        },
    )
    assert document_to_text(path).text == (
        "--- Slide 1 of 1 ---\nHow it works\nPick\nthen\nPack\nby hand\nShip\n"
        "Any questions?\n"
    )


def test_pptx_smartart_that_repeats_or_is_damaged(tmp_path):
    diagram = "http://schemas.openxmlformats.org/drawingml/2006/diagram"
    kind = "http://schemas.openxmlformats.org/officeDocument/2006/relationships/diagramData"
    parts = {"rId1": "good", "rId2": "cut", "rId3": "unused"}
    named = ["rId1"] * 3 + ["rId2"]
    path = _zip(
        tmp_path / "steps.pptx",
        {
            "ppt/slides/slide1.xml": f"<p:sld {A} {R} xmlns:p='x' xmlns:d='{diagram}'>"
            "<a:p><a:r><a:t>How it works</a:t></a:r></a:p>"
            + "".join(f"<d:relIds r:dm='{i}'/>" for i in named)
            + "<a:p><a:r><a:t>Any questions?</a:t></a:r></a:p></p:sld>",
            "ppt/slides/_rels/slide1.xml.rels": "<Relationships>"
            + "".join(
                f"<Relationship Id='{i}' Type='{kind}' Target='../diagrams/{name}.xml'/>"
                for i, name in parts.items()
            )
            + "</Relationships>",
            "ppt/diagrams/good.xml": f"<d:dataModel {A} xmlns:d='{diagram}'><d:ptLst>"
            "<d:pt modelId='all' type='doc'><d:t><a:p><a:r><a:t>Pick</a:t></a:r></a:p>"
            "</d:t></d:pt></d:ptLst></d:dataModel>",
            "ppt/diagrams/cut.xml": f"<d:dataModel xmlns:d='{diagram}'><d:ptLst>",
            "ppt/diagrams/unused.xml": "not XML",
        },
    )
    assert document_to_text(path).text == (
        "--- Slide 1 of 1 ---\nHow it works\nPick\n"
        "[A SmartArt graphic could not be read]\nAny questions?\n"
    )


@pytest.mark.parametrize(
    "graphic",
    [
        "<?xml version='1.0' encoding='nope'?><d:dataModel xmlns:d='d'/>",
        f"<d:dataModel xmlns:d='d'><d:cxn srcOrd='{'9' * 5000}'/></d:dataModel>",
        "<d:dataModel xmlns:d='d'><d:pt type='doc'>"
        f"{'<d:t>' * 3000}{'</d:t>' * 3000}</d:pt></d:dataModel>",
        None,
    ],
    ids=["encoding", "number", "nesting", "deflate"],
)
def test_pptx_damaged_smartart_does_not_lose_the_deck(tmp_path, graphic):
    kind = "http://schemas.openxmlformats.org/officeDocument/2006/relationships/diagramData"
    part = "ppt/diagrams/data1.xml"
    path = _zip(
        tmp_path / "steps.pptx",
        {
            "ppt/slides/slide1.xml": f"<p:sld {A} {R} xmlns:p='x' xmlns:d='d'>"
            "<a:p><a:r><a:t>How it works</a:t></a:r></a:p><d:relIds r:dm='rId1'/>"
            "<a:p><a:r><a:t>Any questions?</a:t></a:r></a:p></p:sld>",
            "ppt/slides/_rels/slide1.xml.rels": "<Relationships>"
            f"<Relationship Id='rId1' Type='{kind}' Target='../diagrams/data1.xml'/></Relationships>",
        },
    )
    with zipfile.ZipFile(path, "a", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr(part, graphic or "<d:dataModel xmlns:d='d'/>")
        start = zf.getinfo(part).header_offset + 30 + len(part)
    if graphic is None:
        data = bytearray(path.read_bytes())
        data[start] = 0xFF  # no such kind of deflate block
        path.write_bytes(data)
    assert document_to_text(path).text == (
        "--- Slide 1 of 1 ---\nHow it works\n"
        "[A SmartArt graphic could not be read]\nAny questions?\n"
    )


@pytest.mark.parametrize("damage", [None, "checksum", "size"])
def test_pptx_many_names_of_one_graphic_do_not_unpack_it_each_time(
    tmp_path, monkeypatch, damage
):
    """A file of a few KB would otherwise keep the reader busy for minutes."""
    monkeypatch.setattr(documents, "MAX_TOTAL_BYTES", 3_500_000)
    kind = "http://schemas.openxmlformats.org/officeDocument/2006/relationships/diagramData"
    part = "ppt/diagrams/data1.xml"
    graphic = (
        f"<d:dataModel {A} xmlns:d='d'><!--{' ' * 1_000_000}--><d:pt type='doc'>"
        "<a:p><a:r><a:t>Pick</a:t></a:r></a:p></d:pt></d:dataModel>"
    )
    names = [f"rId{i}" for i in range(50)]
    path = _zip(
        tmp_path / "steps.pptx",
        {
            "ppt/slides/slide1.xml": f"<p:sld {A} {R} xmlns:p='x' xmlns:d='d'>"
            + "".join(f"<d:relIds r:dm='{n}'/>" for n in names)
            + "<a:p><a:r><a:t>Any questions?</a:t></a:r></a:p></p:sld>",
            "ppt/slides/_rels/slide1.xml.rels": "<Relationships>"
            + "".join(
                f"<Relationship Id='{n}' Type='{kind}' Target='../diagrams/data1.xml'/>"
                for n in names
            )
            + "</Relationships>",
            part: graphic,
        },
    )
    if damage:
        data = bytearray(path.read_bytes())
        entry = data.rindex(b"PK\x01\x02")  # the graphic, as the archive lists it
        if damage == "checksum":
            data[entry + 16] ^= 1
        else:  # says that it has ten bytes, and the checksum of these ten
            crc = zlib.crc32(graphic[:10].encode())
            data[entry + 16 : entry + 20] = crc.to_bytes(4, "little")
            data[entry + 24 : entry + 28] = (10).to_bytes(4, "little")
        path.write_bytes(data)
    unpacked = 0

    class Counting:
        """zlib's own, but it counts what comes out."""

        def __init__(self, *args):
            self.inner = real(*args)

        def __getattr__(self, name):
            return getattr(self.inner, name)

        def decompress(self, *args):
            nonlocal unpacked
            out = self.inner.decompress(*args)
            unpacked += len(out)
            return out

    real = zlib.decompressobj
    monkeypatch.setattr(zlib, "decompressobj", Counting)
    text = document_to_text(path).text
    assert unpacked < 3_500_000
    assert text.count("Pick") == (0 if damage else 3)
    assert text.count("[A SmartArt graphic could not be read]") == (
        50 if damage else 47
    )
    assert text.endswith("Any questions?\n")


def test_pdf_text_by_page(tmp_path):
    doc = document_to_text(_minimal_pdf(tmp_path / "invoice.pdf", "Total 99 EUR"))
    assert "--- Page 1 of 1 ---" in doc.text
    assert "Total 99 EUR" in doc.text
    assert doc.summary == "1 page"


def test_pdf_time_limit_stops_between_pages(tmp_path, monkeypatch):
    from pypdf import PdfReader, PdfWriter

    src = _minimal_pdf(tmp_path / "one.pdf", "Hello")
    w = PdfWriter()
    for _ in range(3):
        w.add_page(PdfReader(src).pages[0])
    path = tmp_path / "three.pdf"
    with path.open("wb") as f:
        w.write(f)
    monkeypatch.setattr(documents, "MAX_PDF_SECONDS", -1.0)
    doc = document_to_text(path)
    assert doc.truncated
    assert "pages 1-3 not read: the time limit was reached" in doc.text


def test_pdf_scan_says_there_is_no_text(tmp_path):
    doc = document_to_text(_minimal_pdf(tmp_path / "scan.pdf", None))
    assert "no text layer" in doc.text
    assert "scanned" in doc.summary


def _form_pdf(path: Path, *fields: dict, text: str | None = "Name Amount") -> Path:
    from pypdf import PdfWriter
    from pypdf.generic import ArrayObject, DictionaryObject, NameObject

    writer = PdfWriter(clone_from=_minimal_pdf(path, text))
    refs = [
        writer._add_object(
            DictionaryObject(
                {NameObject("/Subtype"): NameObject("/Widget")}
                | {NameObject(k): v for k, v in field.items()}
            )
        )
        for field in fields
    ]
    writer.pages[0][NameObject("/Annots")] = ArrayObject(refs)
    writer.write(path)
    return path


def test_filled_pdf_form_shows_what_was_typed(tmp_path):
    """The page's text holds only the labels, so the form looked empty."""
    from pypdf.generic import (
        ArrayObject,
        DictionaryObject,
        NameObject,
        NumberObject,
        TextStringObject,
    )

    name, text = NameObject, TextStringObject
    parent = DictionaryObject(
        {name("/FT"): name("/Tx"), name("/T"): text("city"), name("/V"): text("Lund")}
    )
    src = _form_pdf(
        tmp_path / "form.pdf",
        {
            "/FT": name("/Tx"),
            "/T": text("f1"),
            "/TU": text("Your name"),
            "/V": text("Karin Berg"),
        },
        {"/FT": name("/Tx"), "/T": text("empty")},
        {"/FT": name("/Btn"), "/T": text("agree"), "/AS": name("/Yes")},
        {"/FT": name("/Btn"), "/T": text("newsletter"), "/AS": name("/Off")},
        {
            "/FT": name("/Btn"),
            "/T": text("size"),
            "/Ff": NumberObject(0x8000),
            "/AS": name("/Large"),
        },
        {"/FT": name("/Btn"), "/T": text("print"), "/Ff": NumberObject(0x10000)},
        {
            "/FT": name("/Ch"),
            "/T": text("days"),
            "/V": ArrayObject([text("Mon"), text("Tue")]),
        },
        {
            "/FT": name("/Tx"),
            "/T": text("pin"),
            "/Ff": NumberObject(0x2000),
            "/V": text("1234"),
        },
        {"/Parent": parent},
    )
    said = document_to_text(src).text
    for line in (
        "Your name: Karin Berg",
        "agree: ticked",
        "size: Large",
        "days: Mon, Tue",
        "city: Lund",
    ):
        assert line in said.splitlines()
    for word in ("newsletter", "print", "empty", "1234"):
        assert word not in said


def test_empty_pdf_form_says_so(tmp_path):
    from pypdf.generic import NameObject, TextStringObject

    src = _form_pdf(
        tmp_path / "form.pdf", {"/FT": NameObject("/Tx"), "/T": TextStringObject("a")}
    )
    assert "[1 form field on this page, none filled in]" in document_to_text(src).text


def test_password_protected_pdf(tmp_path):
    from pypdf import PdfWriter

    w = PdfWriter()
    w.add_blank_page(100, 100)
    w.encrypt("secret")
    path = tmp_path / "locked.pdf"
    with path.open("wb") as f:
        w.write(f)
    with pytest.raises(DocumentError, match="password-protected"):
        document_to_text(path)


@pytest.mark.parametrize("name", ["broken.pdf", "broken.docx", "broken.xlsx"])
def test_broken_files_end_in_one_sentence(tmp_path, name):
    path = tmp_path / name
    path.write_bytes(b"\x00garbage" * 50)
    with pytest.raises(DocumentError):
        document_to_text(path)


@pytest.mark.parametrize("name", ["a.pdf", "a.docx"])
def test_unreadable_file_is_not_called_damaged(tmp_path, monkeypatch, name):
    path = tmp_path / name
    path.write_bytes(b"x")

    def denied(*args, **kwargs):
        raise PermissionError(13, "Permission denied")

    monkeypatch.setattr("builtins.open", denied)
    monkeypatch.setattr("io.open", denied)
    with pytest.raises(DocumentError, match="cannot be opened .Permission denied"):
        document_to_text(path)


def test_zip_bomb_refused(tmp_path, monkeypatch):
    monkeypatch.setattr(documents, "MAX_PART_BYTES", 1000)
    path = _zip(
        tmp_path / "bomb.docx", {"word/document.xml": "<a>" + "x" * 5000 + "</a>"}
    )
    with pytest.raises(DocumentError, match="too large"):
        document_to_text(path)


def test_entity_declarations_refused(tmp_path):
    xml = '<?xml version="1.0"?><!DOCTYPE d [<!ENTITY x "y">]><d>&x;</d>'
    path = _zip(tmp_path / "evil.docx", {"word/document.xml": xml})
    with pytest.raises(DocumentError, match="entity"):
        document_to_text(path)


def test_cell_limit(tmp_path, monkeypatch):
    monkeypatch.setattr(documents, "MAX_CELLS", 2)
    doc = document_to_text(_xlsx(tmp_path / "costs.xlsx"))
    assert doc.truncated
    assert "stopped after 2 cells" in doc.text


def test_read_tool_extracts_document(tmp_path):
    from gptme.tools.read import _read_one

    path = _docx(tmp_path / "letter.docx")
    (msg,) = list(_read_one(path, 1, None))
    assert "Text extracted from letter.docx" in msg.content
    assert "save and patch cannot edit" in msg.content
    assert "Invoice 42" in msg.content
    assert "Cannot read binary file" not in msg.content


def test_attached_document_is_embedded(tmp_path):
    from gptme.message import Message

    path = _xlsx(tmp_path / "costs.xlsx")
    msg = embed_attached_file_content(
        Message("user", "what is the total?", files=[path])
    )
    assert "2026-09-30" in msg.content
    assert "Text extracted from costs.xlsx (2 sheets)" in msg.content
    assert msg.files == []


def _one_sheet(
    path: Path, sheet: str, styles: str | None = None, *, date1904: bool = False
) -> Path:
    workbook_properties = '<workbookPr date1904="1"/>' if date1904 else ""
    parts = {
        "xl/workbook.xml": f'<workbook {S} {R}>{workbook_properties}<sheets><sheet name="S" sheetId="1" r:id="rId1"/></sheets></workbook>',
        "xl/_rels/workbook.xml.rels": '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        '<Relationship Id="rId1" Target="worksheets/sheet1.xml"/></Relationships>',
        "xl/worksheets/sheet1.xml": f"<worksheet {S}><sheetData>{sheet}</sheetData></worksheet>",
    }
    if styles:
        parts["xl/styles.xml"] = styles
    return _zip(path, parts)


def test_forged_column_reference_is_not_padded(tmp_path):
    path = _one_sheet(
        tmp_path / "f.xlsx", '<row r="1"><c r="ZZZZZZZZZZ1"><v>7</v></c></row>'
    )
    doc = document_to_text(path)
    assert "| 7 |" in doc.text
    assert len(doc.text) < 100


def test_malformed_style_id_is_one_sentence(tmp_path):
    styles = f'<styleSheet {S}><cellXfs><xf numFmtId="abc"/></cellXfs></styleSheet>'
    path = _one_sheet(tmp_path / "m.xlsx", "", styles)
    with pytest.raises(DocumentError, match="damaged"):
        document_to_text(path)


def test_read_tool_large_document_asks_for_a_range(tmp_path, monkeypatch):
    from gptme.tools import read

    monkeypatch.setattr(read, "_MAX_READ_BYTES", 40)
    path = _docx(tmp_path / "letter.docx")
    (msg,) = list(read._read_one(path, 1, None))
    assert "too large to read whole" in msg.content
    (msg,) = list(read._read_one(path, 1, 1))
    assert "Invoice 42" in msg.content
    assert "truncated" not in msg.content


def test_read_tool_range_of_a_document_keeps_the_size_limit(tmp_path, monkeypatch):
    from gptme.tools import read

    monkeypatch.setattr(read, "_MAX_READ_BYTES", 40)
    path = _docx(tmp_path / "letter.docx")
    (msg,) = list(read._read_one(path, 1, 10_000_000))
    assert "Invoice 42" in msg.content
    assert "12.50" not in msg.content
    assert "Range truncated at 40 bytes; continue with start_line=" in msg.content

    monkeypatch.setattr(read, "_MAX_READ_BYTES", 5)
    (msg,) = list(read._read_one(path, 1, 10_000_000))
    assert "first line in the requested range exceeds" in msg.content


def test_capped_lines_count_the_padding_of_their_numbers(monkeypatch):
    """Line 10 widens the numbers of lines 1 to 9 as well."""
    from gptme.tools import read

    lines = ["x"] * 10
    shown = "\n".join(f"{n:2d}\tx" for n in range(1, 11))
    monkeypatch.setattr(read, "_MAX_READ_BYTES", len(shown))
    assert read._cap_lines(lines, 0) == (lines, False)
    monkeypatch.setattr(read, "_MAX_READ_BYTES", len(shown) - 1)
    assert read._cap_lines(lines, 0) == (lines[:9], True)


def test_xlsx_leaves_out_phonetic_guides(tmp_path):
    """Japanese Excel stores the reading of a typed word beside the word."""
    cell = (
        "<row r='1'><c r='A1' t='inlineStr'><is><r><t>東</t></r><r><t>京</t></r>"
        "<rPh sb='0' eb='2'><t>トウキョウ</t></rPh></is></c></row>"
    )
    path = _one_sheet(tmp_path / "t.xlsx", cell)
    text = document_to_text(path).text
    assert "東京" in text
    assert "トウ" not in text


def test_docx_merged_cells_keep_columns(tmp_path):
    """A header spanning two columns and a cell merged downwards keep the grid."""
    docx = pytest.importorskip("docx")
    doc = docx.Document()
    table = doc.add_table(rows=3, cols=3)
    table.cell(0, 0).merge(table.cell(0, 1)).text = "Name"
    table.cell(0, 2).text = "SEK"
    table.cell(1, 0).merge(table.cell(2, 0)).text = "Q3"
    table.cell(1, 1).text = "rent"
    table.cell(1, 2).text = "100"
    table.cell(2, 1).text = "food"
    table.cell(2, 2).text = "50"
    path = tmp_path / "merged.docx"
    doc.save(str(path))
    text = document_to_text(path).text
    assert "| Name | Name | SEK |" in text
    assert "| Q3 | rent | 100 |" in text
    assert "| Q3 | food | 50 |" in text


W = 'xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"'


def _word(path: Path, body: str, **parts: str) -> Path:
    document = f"<w:document {W}><w:body>{body}</w:body></w:document>"
    return _zip(path, {"word/document.xml": document, **parts})


def test_docx_tabs_breaks_and_cell_paragraphs_do_not_run_together(tmp_path):
    path = _word(
        tmp_path / "a.docx",
        '<w:p><w:pPr><w:tabs><w:tab w:val="left"/></w:tabs></w:pPr><w:r><w:t>Total</w:t>'
        "<w:tab/><w:t>42</w:t><w:br/><w:t>SEK</w:t></w:r></w:p>"
        "<w:tbl><w:tr><w:tc><w:p><w:r><w:t>one</w:t></w:r></w:p>"
        "<w:p><w:r><w:t>two</w:t></w:r></w:p></w:tc></w:tr></w:tbl>",
    )
    text = document_to_text(path).text
    assert text.startswith("Total\t42\nSEK\n")
    assert "| one two |" in text


def test_docx_reads_content_controls_and_skips_deleted_text(tmp_path):
    def p(text):
        return f"<w:p><w:r><w:t>{text}</w:t></w:r></w:p>"

    path = _word(
        tmp_path / "form.docx",
        f"<w:sdt><w:sdtPr/><w:sdtContent>{p('Signed by Ada')}</w:sdtContent></w:sdt>"
        "<w:tbl><w:sdt><w:sdtContent><w:tr><w:sdt><w:sdtContent><w:tc>"
        f"{p('1500')}</w:tc></w:sdtContent></w:sdt></w:tr></w:sdtContent></w:sdt></w:tbl>"
        "<w:p><w:moveFrom><w:r><w:t>moved away</w:t></w:r></w:moveFrom>"
        "<w:ins><w:r><w:t>added</w:t></w:r></w:ins></w:p>",
    )
    text = document_to_text(path).text
    assert "Signed by Ada" in text
    assert "| 1500 |" in text
    assert "added" in text
    assert "moved away" not in text


def test_docx_check_boxes_and_drop_down_lists_of_an_older_form(tmp_path):
    """Word draws them from settings: the file has no text for them."""

    def field(settings: str) -> str:
        return (
            f'<w:r><w:fldChar w:fldCharType="begin"><w:ffData>{settings}</w:ffData>'
            "</w:fldChar></w:r><w:r><w:instrText> FORM </w:instrText></w:r>"
            '<w:r><w:fldChar w:fldCharType="separate"/></w:r>'
            '<w:r><w:fldChar w:fldCharType="end"/></w:r>'
        )

    def box(settings: str) -> str:
        return field(f"<w:checkBox>{settings}</w:checkBox>")

    def menu(settings: str) -> str:
        items = "".join(f'<w:listEntry w:val="{i}"/>' for i in ("Oslo", "Lund", "Rome"))
        return field(f"<w:ddList>{settings}{items}</w:ddList>")

    path = _word(
        tmp_path / "form.docx",
        "<w:p>"
        + box('<w:default w:val="0"/><w:checked/>')
        + box('<w:default w:val="1"/><w:checked w:val="0"/>')
        + box('<w:default w:val="1"/>')
        + box("")
        + "</w:p><w:p>"
        + "<w:r><w:tab/></w:r>".join(
            [
                menu('<w:result w:val="2"/><w:default w:val="1"/>'),
                menu('<w:default w:val="1"/>'),
                menu(""),
                menu('<w:result w:val="3"/>'),  # not in the list
                field("<w:ddList/>"),
            ]
        )
        + "</w:p><w:tbl><w:tr><w:tc><w:p><w:r><w:t>Paid </w:t></w:r>"
        + box("<w:checked/>")
        + "</w:p></w:tc></w:tr></w:tbl>",
    )
    assert document_to_text(path).text == (
        "☒☐☒☐\n\nRome\tLund\tOslo\tOslo\t\n\n| Paid ☒ |\n| --- |\n"
    )


def test_docx_form_field_with_its_result_as_text(tmp_path):
    """The text is what is shown, so the setting must not repeat it."""

    def menu(result: str) -> str:
        return (
            '<w:r><w:fldChar w:fldCharType="begin"><w:ffData><w:ddList>'
            '<w:result w:val="1"/><w:listEntry w:val="Oslo"/><w:listEntry w:val="Lund"/>'
            "</w:ddList></w:ffData></w:fldChar></w:r>"
            "<w:r><w:instrText> FORMDROPDOWN </w:instrText></w:r>"
            f'<w:r><w:fldChar w:fldCharType="separate"/></w:r>{result}'
            '<w:r><w:fldChar w:fldCharType="end"/></w:r>'
        )

    def run(text: str) -> str:
        return f'<w:r><w:t xml:space="preserve">{text}</w:t></w:r>'

    saved = menu(run("Lu") + run("nd"))
    deleted = menu(f"<w:del>{run('Oslo')}</w:del>")
    path = _word(
        tmp_path / "form.docx",
        f"<w:p>{run('To ')}{saved}</w:p>"
        f"<w:p>{saved}{run('/')}{menu('')}{run('/')}{menu(run(' '))}{run('/')}{deleted}</w:p>"
        f"<w:tbl><w:tr><w:tc><w:p>{run('To ')}{saved}</w:p></w:tc></w:tr></w:tbl>",
    )
    assert document_to_text(path).text == (
        "To Lund\n\nLund/Lund/Lund /Lund\n\n| To Lund |\n| --- |\n"
    )


@pytest.mark.timeout(20)
def test_docx_many_open_form_fields(tmp_path):
    """Fields without an end must not cost a look at all of them for every text."""
    n = 60_000
    begin = '<w:r><w:fldChar w:fldCharType="begin"/></w:r>'
    separate = '<w:r><w:fldChar w:fldCharType="separate"/></w:r>'
    path = _word(
        tmp_path / "open.docx",
        f"<w:p>{(begin + separate) * n}{'<w:r><w:t>a</w:t></w:r>' * n}</w:p>",
    )
    assert document_to_text(path).text == "a" * n + "\n"


def test_docx_translated_heading_style(tmp_path):
    styles = f'<w:styles {W}><w:style w:styleId="berschrift1"><w:name w:val="heading 1"/></w:style></w:styles>'
    path = _word(
        tmp_path / "de.docx",
        '<w:p><w:pPr><w:pStyle w:val="berschrift1"/></w:pPr><w:r><w:t>Rechnung</w:t></w:r></w:p>',
        **{"word/styles.xml": styles},
    )
    assert document_to_text(path).text == "# Rechnung\n"


R = 'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships"'


def _p(text: str) -> str:
    return f"<w:p><w:r><w:t>{text}</w:t></w:r></w:p>"


def _word_with_parts(path: Path, body: str, **parts: str) -> Path:
    """``footer1="<w:p>…"`` becomes word/footer1.xml with the relationship id footer1."""
    rels = "".join(
        f'<Relationship Id="{name}" Type="http://x/{name.rstrip("0123456789")}" '
        f'Target="{name}.xml"/>'
        for name in parts
    )
    return _word(
        path,
        body,
        **{f"word/{n}.xml": f"<w:x {W}>{xml}</w:x>" for n, xml in parts.items()},
        **{"word/_rels/document.xml.rels": f"<Relationships>{rels}</Relationships>"},
    )


def _section(*refs: str, extra: str = "") -> str:
    """``"footer1:first"`` refers to the part footer1 for the first page."""
    out = ""
    for ref in refs:
        name, _, page = ref.partition(":")
        kind = name.rstrip("0123456789")
        out += f'<w:{kind}Reference {R} w:type="{page or "default"}" r:id="{name}"/>'
    return f"<w:sectPr>{out}{extra}</w:sectPr>"


def test_docx_header_footer_and_notes(tmp_path):
    """An offer has its bank account in the footer and its terms in a footnote."""

    def ref(kind, number):
        return f'<w:r><w:{kind}Reference w:id="{number}"/></w:r>'

    def note(kind, number, text):
        return (
            f'<w:{kind} w:id="{number}"><w:p><w:r><w:{kind}Ref/></w:r>'
            f"<w:r><w:t> </w:t></w:r><w:r><w:t>{text}</w:t></w:r></w:p></w:{kind}>"
        )

    path = _word_with_parts(
        tmp_path / "offer.docx",
        # Ids are not the numbers a reader sees: those follow the text.
        f"<w:p><w:r><w:t>Total 625 SEK</w:t></w:r>{ref('footnote', 7)}</w:p>"
        f"<w:tbl><w:tr><w:tc><w:p><w:r><w:t>Tea</w:t></w:r>{ref('footnote', 3)}</w:p>"
        "</w:tc></w:tr></w:tbl>"
        f"<w:p><w:del>{ref('footnote', 9)}</w:del>{ref('endnote', 2)}</w:p>"
        + _section("header1", "footer1"),
        header1=_p("Tea AB"),
        footer1=f"<w:tbl><w:tr><w:tc>{_p('IBAN')}</w:tc><w:tc>{_p('SE45 5000')}</w:tc></w:tr></w:tbl>",
        footnotes='<w:footnote w:type="separator" w:id="-1"><w:p/></w:footnote>'
        + note("footnote", 3, "Green")
        + note("footnote", 7, "Excluding VAT of 125 SEK.")
        + note("footnote", 9, "Dropped"),
        endnotes=note("endnote", 2, "Valid for 30 days."),
    )
    doc = document_to_text(path)
    assert doc.summary == "2 paragraphs, 1 table"  # those of the text itself
    assert doc.text == (
        "[Page header]\n\nTea AB\n\nTotal 625 SEK[^1]\n\n"
        "| Tea[^2] |\n| --- |\n\n[^e1]\n\n"
        "[^1]: Excluding VAT of 125 SEK.\n\n[^2]: Green\n\n[^e1]: Valid for 30 days.\n\n"
        "[Page footer]\n\n| IBAN | SE45 5000 |\n| --- | --- |\n"
    )


@pytest.mark.parametrize(("switch", "shown"), [("", False), ("<w:titlePg/>", True)])
def test_docx_first_page_footer_counts_only_while_it_is_on(tmp_path, switch, shown):
    path = _word_with_parts(
        tmp_path / "a.docx",
        _p("Hello") + _section("footer1:first", "footer2:even", extra=switch),
        footer1=_p("Old address"),
        footer2=_p("Even pages"),
    )
    text = document_to_text(path).text
    assert ("Old address" in text) is shown
    assert "Even pages" not in text


def test_docx_even_page_header(tmp_path):
    path = _word_with_parts(
        tmp_path / "a.docx",
        _p("Hello") + _section("header1:even"),
        header1=_p("Chapter 2"),
        settings="<w:evenAndOddHeaders/>",
    )
    assert "Chapter 2" in document_to_text(path).text


def test_docx_sections_repeat_a_footer_once_and_page_numbers_are_left_out(tmp_path):
    field = "<w:r><w:instrText> PAGE </w:instrText></w:r>"
    path = _word_with_parts(
        tmp_path / "a.docx",
        f"<w:p><w:pPr>{_section('footer1')}</w:pPr><w:r><w:t>One</w:t></w:r></w:p>"
        + _p("Two")
        + _section("footer2", "header1"),
        footer1=_p("Org. 556677-8899"),
        footer2=_p("Org. 556677-8899"),
        header1=f"<w:p>{field}<w:r><w:t>- 1 -</w:t></w:r></w:p>",
    )
    assert document_to_text(path).text == (
        "One\n\nTwo\n\n[Page footer]\n\nOrg. 556677-8899\n"
    )


def test_docx_mail_merge_with_the_same_letterhead_in_every_letter(
    tmp_path, monkeypatch
):
    """Word gives each letter its own copy, which is not a large document."""
    monkeypatch.setattr(documents, "MAX_CHARS", 5000)
    names = [f"header{i}" for i in range(1, 9)]
    path = _word_with_parts(
        tmp_path / "a.docx",
        "".join(f"<w:p><w:pPr>{_section(n)}</w:pPr></w:p>" for n in names),
        **{n: _p("Tea AB " + "x" * 400) for n in names},
    )
    assert document_to_text(path).text.count("Tea AB") == 1


def test_docx_copies_of_the_letterhead_are_not_more_of_the_file(tmp_path, monkeypatch):
    """Thousands of letters, each with its own copy, are read once in effect."""
    monkeypatch.setattr(documents, "MAX_TOTAL_BYTES", 15000)
    names = [f"header{i}" for i in range(1, 41)]
    path = _word_with_parts(
        tmp_path / "a.docx",
        "".join(f"<w:p><w:pPr>{_section(n)}</w:pPr></w:p>" for n in names)
        + _p("Dear Anna"),
        # Not byte for byte the same, as with a number of its own in every copy
        **{n: f'<w:p w:rsidR="{n}"><w:r><w:t>Tea AB</w:t></w:r></w:p>' for n in names},
    )
    text = document_to_text(path).text
    assert text.count("Tea AB") == 1
    assert "Dear Anna" in text


@pytest.mark.parametrize(
    ("text", "shown"),
    [
        ("1", False),
        ("- 1 -", False),
        ("1 / 3", False),
        ("1   08-123 45 67", True),
        ("- 1 -  2024-03-12", True),
        ("1 | 12.500,00", True),
    ],
)
def test_docx_only_a_bare_page_number_is_left_out(tmp_path, text, shown):
    field = "<w:r><w:instrText> PAGE </w:instrText></w:r>"
    path = _word_with_parts(
        tmp_path / "a.docx",
        _p("Hello") + _section("footer1"),
        footer1=f"<w:p>{field}<w:r><w:t>{text}</w:t></w:r></w:p>",
    )
    assert (text in document_to_text(path).text) is shown


def test_docx_huge_headers_leave_room_for_the_text(tmp_path, monkeypatch):
    """A mail merge can have another address in the header of every letter."""
    monkeypatch.setattr(documents, "MAX_CHARS", 5000)
    names = [f"header{i}" for i in range(1, 9)]
    path = _word_with_parts(
        tmp_path / "a.docx",
        "".join(f"<w:p><w:pPr>{_section(n)}</w:pPr></w:p>" for n in names)
        + _p("The text"),
        **{n: _p(n + "x" * 200) for n in names},
    )
    text = document_to_text(path).text
    assert text.count("[Page header]") == 2
    assert text.endswith("The text\n\n[... more page headers and footers not shown]\n")


@pytest.mark.parametrize("where", ["header", "footer"])
@pytest.mark.parametrize("table", [False, True])
def test_docx_page_part_budget_counts_rendered_output(
    tmp_path, monkeypatch, where, table
):
    monkeypatch.setattr(documents, "MAX_CHARS", 1000)
    names = [f"{where}{i}" for i in range(60)]
    parts = {}
    for i, name in enumerate(names):
        content = _p(str(i))
        if table:
            content = f"<w:tbl><w:tr><w:tc>{content}</w:tc></w:tr></w:tbl>"
        parts[name] = content
    path = _word_with_parts(
        tmp_path / "a.docx",
        "".join(f"<w:p><w:pPr>{_section(n)}</w:pPr></w:p>" for n in names)
        + _p("The body must survive"),
        **parts,
    )
    doc = document_to_text(path)
    assert "The body must survive" in doc.text
    assert not doc.truncated
    assert doc.text.count(f"[Page {where}]") <= 5
    assert "more page headers and footers not shown" in doc.text


def test_entity_declarations_refused_in_utf16(tmp_path):
    xml = '<?xml version="1.0" encoding="UTF-16"?><!DOCTYPE d [<!ENTITY x "y">]><d>&x;</d>'
    path = tmp_path / "evil.docx"
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr("word/document.xml", xml.encode("utf-16"))
    with pytest.raises(DocumentError, match="entity"):
        document_to_text(path)


def test_xlsx_durations_uncalculated_formulas_and_rounding(tmp_path):
    styles = (
        f'<styleSheet {S}><numFmts><numFmt numFmtId="170" formatCode="[h]:mm"/></numFmts>'
        '<cellXfs><xf numFmtId="0"/><xf numFmtId="46"/><xf numFmtId="170"/><xf numFmtId="22"/></cellXfs></styleSheet>'
    )
    path = _one_sheet(
        tmp_path / "t.xlsx",
        '<row r="1"><c r="A1" s="1"><v>2</v></c><c r="B1" s="2"><v>1.0625</v></c>'
        '<c r="C1" s="3"><v>46295.583333333336</v></c>'
        '<c r="D1"><v>0.30000000000000004</v></c><c r="E1"><f>SUM(A1:B1)</f></c></row>',
        styles,
    )
    text = document_to_text(path).text
    assert "| 48:00:00 | 25:30:00 | 2026-09-30 14:00:00 | 0.3 |" in text
    assert "(not calculated: =SUM(A1:B1))" in text


@pytest.mark.parametrize(
    ("date1904", "expected"),
    [
        (
            False,
            [
                "12:00:00",
                "1900-01-01",
                "1900-01-15",
                "1900-02-28",
                "1900-02-28 12:00:00",
                "1900-02-28",
                "1900-03-01",
            ],
        ),
        (
            True,
            [
                "12:00:00",
                "1904-01-02",
                "1904-01-16",
                "1904-02-29",
                "1904-02-29 12:00:00",
                "1904-03-01",
                "1904-03-02",
            ],
        ),
    ],
)
def test_xlsx_dates_before_excel_leap_day(
    tmp_path: Path, date1904: bool, expected: list[str]
) -> None:
    styles = f'<styleSheet {S}><cellXfs><xf numFmtId="14"/></cellXfs></styleSheet>'
    rows = "".join(
        f'<row><c s="0"><v>{value}</v></c></row>'
        for value in (0.5, 1, 15, 59, 59.5, 60, 61)
    )
    path = _one_sheet(tmp_path / "dates.xlsx", rows, styles, date1904=date1904)
    text = document_to_text(path).text
    assert [line for line in text.splitlines() if line.startswith("|")] == [
        f"| {value} |" for value in expected
    ]


def test_xlsx_quoted_units_are_not_durations(tmp_path: Path) -> None:
    styles = (
        f"<styleSheet {S}><numFmts>"
        '<numFmt numFmtId="170" formatCode="0.0&quot; [m]&quot;"/>'
        '<numFmt numFmtId="171" formatCode="[h]:mm&quot; [h]&quot;"/></numFmts>'
        '<cellXfs><xf numFmtId="170"/><xf numFmtId="171"/></cellXfs></styleSheet>'
    )
    path = _one_sheet(
        tmp_path / "units.xlsx",
        '<row><c s="0"><v>2.5</v></c><c s="1"><v>2.5</v></c></row>',
        styles,
    )
    assert "| 2.5 | 60:00:00 |" in document_to_text(path).text


def test_xlsx_dates_and_amounts_of_other_countries(tmp_path):
    """Excel in Chinese has date formats of its own. A format for amounts can have
    the letters of a date, for a gap as wide as the currency."""
    amount = (
        r"_-* #,##0.00\ _D_M_-;\-* #,##0.00\ _D_M_-;_-* &quot;-&quot;??\ _D_M_-;_-@_-"
    )
    styles = (
        f'<styleSheet {S}><numFmts><numFmt numFmtId="170" formatCode="{amount}"/></numFmts>'
        '<cellXfs><xf numFmtId="31"/><xf numFmtId="57"/><xf numFmtId="32"/><xf numFmtId="170"/></cellXfs></styleSheet>'
    )
    path = _one_sheet(
        tmp_path / "t.xlsx",
        '<row r="1"><c r="A1" s="0"><v>43831</v></c><c r="B1" s="1"><v>43831.5</v></c>'
        '<c r="C1" s="2"><v>0.75</v></c><c r="D1" s="3"><v>1234.5</v></c></row>',
        styles,
    )
    text = document_to_text(path).text
    assert "| 2020-01-01 | 2020-01-01 12:00:00 | 18:00:00 | 1234.5 |" in text


OD = (
    'xmlns:o="urn:oasis:names:tc:opendocument:xmlns:office:1.0" '
    'xmlns:t="urn:oasis:names:tc:opendocument:xmlns:table:1.0" '
    'xmlns:x="urn:oasis:names:tc:opendocument:xmlns:text:1.0"'
)


def _odf(path: Path, body: str) -> Path:
    return _zip(path, {"content.xml": f"<o:body {OD}>{body}</o:body>"})


def test_ods_keeps_the_grid(tmp_path):
    def cell(text, attrs=""):
        return f"<t:table-cell {attrs}><x:p>{text}</x:p></t:table-cell>"

    twice = cell("5", 't:number-columns-repeated="2"')
    path = _odf(
        tmp_path / "a.ods",
        '<t:table t:name="S">'
        f'<t:table-row>{cell("a")}<t:covered-table-cell/><t:table-cell t:number-columns-repeated="60"/>{cell("z")}'
        '<t:table-cell t:number-columns-repeated="16000"/></t:table-row>'
        f'<t:table-row t:number-rows-repeated="3">{twice}</t:table-row>'
        '<t:table-row t:number-rows-repeated="1000000"><t:table-cell/></t:table-row></t:table>',
    )
    lines = document_to_text(path).text.splitlines()[2:]
    assert lines[0].count("|") == 64
    assert lines[1:] == ["| 5 | 5 |"] * 3


def test_odp_speaker_notes_are_told_apart_from_the_slide(tmp_path):
    def page(text, notes):
        box = "<d:frame><d:text-box><x:p>{}</x:p></d:text-box></d:frame>"
        return (
            f"<d:page>{box.format(text)}<n:notes>{box.format(notes)}</n:notes></d:page>"
        )

    path = _odf(
        tmp_path / "a.odp",
        "<o:presentation xmlns:d='d' xmlns:n='n'>"
        f"{page('Results', 'Slow down')}{page('Next', '')}</o:presentation>",
    )
    assert document_to_text(path).text == (
        "--- Slide 1 ---\nResults\n[Speaker notes]\nSlow down\n--- Slide 2 ---\nNext\n"
    )


def test_odt_spaces_breaks_and_deleted_text(tmp_path):
    path = _odf(
        tmp_path / "a.odt",
        "<x:tracked-changes><x:p>deleted</x:p></x:tracked-changes>"
        '<x:p>a<x:s x:c="2"/>b<x:tab/>c<x:line-break/>d</x:p>',
    )
    assert document_to_text(path).text == "a  b\tc\nd\n"


def test_odt_form_fields_of_a_word_form(tmp_path):
    """As LibreOffice saves the check boxes and drop-down lists of a Word form."""

    def field(kind: str, *params: tuple[str, str]) -> str:
        inner = "".join(f'<f:param f:name="{n}" f:value="{v}"/>' for n, v in params)
        name = f"vnd.oasis.opendocument.field.{kind}"
        return f'<f:fieldmark xmlns:f="f" f:type="{name}">{inner}</f:fieldmark>'

    menu = [("Dropdown_ListEntry", "Oslo"), ("Dropdown_ListEntry", "Lund")]
    path = _odf(
        tmp_path / "form.odt",
        "<x:p>"
        + field("FORMCHECKBOX", ("Checkbox_Checked", "true"))
        + " News"
        + field("FORMCHECKBOX")
        + "</x:p><x:p>To "
        + field("FORMDROPDOWN", *menu, ("Dropdown_Selected", "1"))
        + "/"
        + field("FORMDROPDOWN", *menu)
        + ".</x:p>",
    )
    assert document_to_text(path).text == "☒ News☐\nTo Lund/Oslo.\n"


@pytest.mark.parametrize("starts_with_letter", ["", "own style", "shared style"])
def test_odt_header_footer_and_notes(tmp_path, starts_with_letter):
    def note(kind, number, text):
        return (
            f'<x:note x:note-class="{kind}"><x:note-citation>{number}</x:note-citation>'
            f"<x:note-body><x:p>{text}</x:p></x:note-body></x:note>"
        )

    s = 'xmlns:s="urn:oasis:names:tc:opendocument:xmlns:style:1.0"'
    styles = '<s:style s:family="paragraph" s:name="P1" s:master-page-name="Last"/>'
    styles += (
        '<s:style s:family="paragraph" s:name="P9" s:master-page-name="Envelope"/>'
    )
    shared = ""
    if starts_with_letter == "own style":  # then no page has the style "Standard"
        styles += (
            '<s:style s:family="paragraph" s:name="P0" s:master-page-name="Letter"/>'
        )
    elif starts_with_letter:
        styles += (
            '<s:style s:family="paragraph" s:name="P0" s:parent-style-name="Sender"/>'
        )
        shared = '<s:style s:family="paragraph" s:name="Sender" s:master-page-name="Letter"/>'
    body = (
        "<x:tracked-changes><x:p x:style-name='P9'>Deleted</x:p></x:tracked-changes>"
        f"<x:p x:style-name='P0'>Total 625{note('footnote', 1, 'Excluding VAT.')} SEK</x:p>"
        f'<x:p x:style-name="P1">End{note("endnote", "i", "Valid 30 days.")}</x:p>'
    )
    masters = (
        '<s:master-page s:name="Standard"><s:header><x:p>Tea AB</x:p></s:header>'
        "<s:footer><x:p><x:page-number>1</x:page-number></x:p></s:footer>"
        '<s:footer-first s:display="false"><x:p>Switched off</x:p></s:footer-first>'
        "</s:master-page>"
        '<s:master-page s:name="Last">'
        "<s:footer><x:p>IBAN SE45 5000</x:p></s:footer></s:master-page>"
        '<s:master-page s:name="Letter"><s:header><x:p>Letter AB</x:p></s:header></s:master-page>'
        '<s:master-page s:name="Envelope"><s:footer><x:p>Unused</x:p></s:footer></s:master-page>'
    )
    path = _zip(
        tmp_path / "offer.odt",
        {
            "content.xml": f"<o:c {OD} {s}><o:automatic-styles>{styles}</o:automatic-styles><o:body><o:text>{body}</o:text></o:body></o:c>",
            "styles.xml": f"<o:s {OD} {s}>{shared}{masters}</o:s>",
        },
    )
    doc = document_to_text(path)
    assert doc.summary == "2 paragraphs"
    header = "Letter AB" if starts_with_letter else "Tea AB"
    assert doc.text == (
        f"[Page header]\n{header}\nTotal 625[^1] SEK\nEnd[^e1]\n"
        "[^1]: Excluding VAT.\n[^e1]: Valid 30 days.\n[Page footer]\nIBAN SE45 5000\n"
    )


def test_odt_many_page_styles_leave_room_for_the_text(tmp_path, monkeypatch):
    """Page styles that lead to each other can have a long address each."""
    monkeypatch.setattr(documents, "MAX_CHARS", 5000)
    s = 'xmlns:s="urn:oasis:names:tc:opendocument:xmlns:style:1.0"'
    masters = '<s:master-page s:name="Standard" s:next-style-name="M1">'
    masters += f"<s:header><x:p>{'a' * 400}</x:p></s:header></s:master-page>"
    for i in range(1, 30):
        masters += f'<s:master-page s:name="M{i}" s:next-style-name="M{i + 1}">'
        masters += f"<s:header><x:p>{i} {'a' * 400}</x:p></s:header></s:master-page>"
    path = _zip(
        tmp_path / "a.odt",
        {
            "content.xml": f"<o:c {OD} {s}><o:body><o:text><x:p>Dear Anna</x:p></o:text></o:body></o:c>",
            "styles.xml": f"<o:s {OD} {s}>{masters}</o:s>",
        },
    )
    text = document_to_text(path).text
    assert "Dear Anna" in text
    assert "more page headers and footers not shown" in text
    assert "text truncated" not in text


def _odt_with_masters(tmp_path, styles: str, body: str, masters: str) -> Path:
    s = 'xmlns:s="urn:oasis:names:tc:opendocument:xmlns:style:1.0"'
    return _zip(
        tmp_path / "a.odt",
        {
            "content.xml": f"<o:c {OD} {s}><o:automatic-styles>{styles}</o:automatic-styles><o:body><o:text>{body}</o:text></o:body></o:c>",
            "styles.xml": f"<o:s {OD} {s}>{masters}</o:s>",
        },
    )


def test_odt_a_table_style_with_the_name_of_a_paragraph_style(tmp_path):
    styles = (
        '<s:style s:family="paragraph" s:name="Shared" s:master-page-name="Letter"/>'
        '<s:style s:family="table" s:name="Shared" s:master-page-name="Ledger"/>'
    )
    masters = (
        '<s:master-page s:name="Standard"/>'
        '<s:master-page s:name="Letter"><s:header><x:p>Letter AB</x:p></s:header></s:master-page>'
        '<s:master-page s:name="Ledger"><s:header><x:p>Ledger AB</x:p></s:header></s:master-page>'
    )
    path = _odt_with_masters(
        tmp_path, styles, "<x:p x:style-name='Shared'>Dear Anna</x:p>", masters
    )
    text = document_to_text(path).text
    assert "Letter AB" in text
    assert "Ledger AB" not in text


def test_odt_the_cells_of_a_header_are_not_taken_from_the_body(tmp_path, monkeypatch):
    monkeypatch.setattr(documents, "MAX_CELLS", 10)
    masters = (
        '<s:master-page s:name="Standard"><s:header>'
        f"<t:table>{'<t:table-row><t:table-cell><x:p>h</x:p></t:table-cell></t:table-row>' * 8}</t:table>"
        "</s:header></s:master-page>"
    )
    row = "<t:table-row><t:table-cell><x:p>b</x:p></t:table-cell></t:table-row>"
    path = _odt_with_masters(tmp_path, "", f"<t:table>{row * 8}</t:table>", masters)
    assert "stopped after" not in document_to_text(path).text


def test_docx_copies_of_the_letterhead_stay_bounded(tmp_path, monkeypatch):
    """Copies are not more of the file, but reading them all is not free."""
    monkeypatch.setattr(documents, "MAX_TOTAL_BYTES", 160000)
    names = [f"header{i}" for i in range(1, 400)]
    path = _word_with_parts(
        tmp_path / "a.docx",
        "".join(f"<w:p><w:pPr>{_section(n)}</w:pPr></w:p>" for n in names)
        + _p("Dear Anna"),
        **{
            n: f'<w:p w:rsidR="{n}{"x" * 1000}"><w:r><w:t>Tea AB</w:t></w:r></w:p>'
            for n in names
        },
    )
    with pytest.raises(documents.DocumentError, match="too large"):
        document_to_text(path)


def test_docx_a_huge_header_is_not_read_to_the_end(tmp_path, monkeypatch):
    """The budget stops the reading, not only the output."""
    monkeypatch.setattr(documents, "MAX_CHARS", 5000)
    read = []
    original = documents._docx_content

    def counting(root, styles):
        for block in original(root, styles):
            read.append(block)
            yield block

    monkeypatch.setattr(documents, "_docx_content", counting)
    path = _word_with_parts(
        tmp_path / "a.docx",
        _p("Dear Anna") + _section("header1"),
        header1=_p("x" * 100) * 2000,
    )
    text = document_to_text(path).text
    assert "Dear Anna" in text
    assert "more page headers and footers not shown" in text
    assert len(read) < 100


def _scan(path: Path, pages: int = 2) -> Path:
    from PIL import Image

    images = [Image.new("RGB", (600, 800), (i * 40, 90, 90)) for i in range(pages)]
    images[0].save(path, "PDF", save_all=True, append_images=images[1:])
    return path


@pytest.mark.parametrize("vision", [True, False])
def test_scan_reaches_a_model_that_can_see_as_pictures(tmp_path, monkeypatch, vision):
    from types import SimpleNamespace

    from PIL import Image

    from gptme.message import Message
    from gptme.util.context import include_paths

    monkeypatch.setattr(
        "gptme.llm.models.get_default_model",
        lambda: SimpleNamespace(supports_vision=vision),
    )
    monkeypatch.delenv("GPTME_DISABLE_PATH_INCLUDE", raising=False)
    monkeypatch.delenv("GPTME_FRESH", raising=False)
    path = _scan(tmp_path / "scan.pdf")
    msg = include_paths(Message("user", f"what is the total in @{path}"))
    assert msg.files == ([path] if vision else [])
    msg = embed_attached_file_content(msg)
    assert "no text layer" in msg.content
    assert ("2 page picture(s)" in msg.content) is vision
    pictures = [f for f in msg.files if isinstance(f, Path)]
    assert [f.name for f in pictures] == (
        ["page-1-1.jpg", "page-2-2.jpg"] if vision else []
    )
    for file in pictures:
        assert Image.open(file).size == (600, 800)


def test_scan_with_a_transparency_mask_is_shown_on_white(tmp_path):
    from PIL import Image
    from pypdf import PdfWriter
    from pypdf.generic import NameObject, StreamObject

    from gptme.util.documents import pdf_page_images

    path = _scan(tmp_path / "masked.pdf", pages=1)
    writer = PdfWriter(clone_from=path)
    resources: Any = writer.pages[0]["/Resources"]
    ((name, reference),) = resources["/XObject"].items()
    picture = reference.get_object()
    width, height = picture["/Width"], picture["/Height"]
    # The picture itself is black; the mask shows only its right half.
    half = width // 2
    black = StreamObject()
    black.set_data(b"\0" * (width * height))
    mask = StreamObject()
    mask.set_data((b"\0" * half + b"\xff" * (width - half)) * height)
    for stream in (black, mask):
        for key in ("/Type", "/Subtype", "/Width", "/Height"):
            stream[NameObject(key)] = picture[key]
        stream[NameObject("/ColorSpace")] = NameObject("/DeviceGray")
        stream[NameObject("/BitsPerComponent")] = type(width)(8)
    black[NameObject("/SMask")] = writer._add_object(mask)
    resources["/XObject"][name] = writer._add_object(black)
    writer.write(path)

    (shown,) = pdf_page_images(path)

    with Image.open(shown) as image:
        grey = image.convert("L")
    assert grey.getpixel((width // 4, height // 2)) == pytest.approx(255, abs=5)
    assert grey.getpixel((width * 3 // 4, height // 2)) == pytest.approx(0, abs=5)


def test_read_tool_attaches_a_scan(tmp_path):
    from gptme.tools.read import execute_read

    path = _scan(tmp_path / "scan.pdf")
    (msg,) = list(execute_read(None, None, {"path": str(path)}))
    assert "scanned PDF" in msg.content
    assert msg.files == [path]
    # The embed step adds the text once; the tool message must not carry it too.
    embedded = embed_attached_file_content(msg).content
    assert embedded.count("no text layer") == 1


def test_convert_without_output_shows_the_document(tmp_path):
    """convert is on by default, read is not."""
    from gptme.tools.convert import _execute_convert

    def show(path):
        return _execute_convert(None, None, {"input_path": str(path)})

    msg = show(_xlsx(tmp_path / "costs.xlsx"))
    assert "2026-09-30" in msg.content
    assert list(tmp_path.iterdir()) == [tmp_path / "costs.xlsx"]
    scan = _scan(tmp_path / "scan.pdf")
    shown = show(scan)
    assert shown.files == [scan]
    assert "no text layer" not in shown.content
    assert embed_attached_file_content(shown).content.count("no text layer") == 1
    (tmp_path / "a.png").write_bytes(b"x")
    assert "`output_path` is required" in show(tmp_path / "a.png").content


@pytest.mark.parametrize("output", [None, "notes.txt", "notes copy.md"])
def test_convert_on_a_text_file_says_how_to_read_it(tmp_path, monkeypatch, output):
    """GPT-4o mini repeated the call until it gave up on "not supported"."""
    from gptme.tools import convert

    monkeypatch.setattr(convert, "find_converter", lambda *a, **k: None)
    (tmp_path / "my notes.md").write_text("# Boiler\n", encoding="utf-8")
    call = {"input_path": str(tmp_path / "my notes.md")}
    if output:
        call["output_path"] = str(tmp_path / output)
    said = convert._execute_convert(None, None, call).content
    assert f"cat -- '{tmp_path / 'my notes.md'}'" in said
    assert len(list(tmp_path.iterdir())) == 1


def test_the_suggested_cat_names_the_expanded_path(tmp_path, monkeypatch):
    """Quoted, `~` is not expanded by the shell, so the command found nothing."""
    from gptme.tools import convert

    monkeypatch.setenv("HOME", str(tmp_path))
    (tmp_path / "notes.md").write_text("# Boiler\n", encoding="utf-8")
    said = convert._execute_convert(None, None, {"input_path": "~/notes.md"}).content
    assert f"cat -- {tmp_path / 'notes.md'}" in said
    assert "~" not in said


def test_convert_text_to_an_office_format_still_names_the_missing_converter(
    tmp_path, monkeypatch
):
    from gptme.tools import convert

    monkeypatch.setattr(convert, "find_converter", lambda *a, **k: None)
    (tmp_path / "a.csv").write_text("a,b\n", encoding="utf-8")
    call = {
        "input_path": str(tmp_path / "a.csv"),
        "output_path": str(tmp_path / "a.xlsx"),
    }
    said = convert._execute_convert(None, None, call).content
    assert "No converter found" in said
    assert "cat " not in said


@pytest.fixture
def only_convert_loaded():
    from gptme.tools import clear_tools, init_tools

    clear_tools()
    init_tools(["convert"])
    yield
    clear_tools()


def test_long_spreadsheet_is_shown_in_part_and_converted_whole(
    tmp_path, only_convert_loaded
):
    from gptme.tools.convert import _execute_convert

    rows = "".join(f"<row><c><v>{i}</v></c></row>" for i in range(30_000))
    path = _one_sheet(tmp_path / "long.xlsx", rows)
    msg = _execute_convert(None, None, {"input_path": str(path)})
    assert "temporary `.txt` file as `output_path`" in msg.content
    out = tmp_path / "long.txt"
    kwargs = {"input_path": str(path), "output_path": str(out)}
    msg = _execute_convert(None, None, kwargs)
    assert "| 29999 |" in out.read_text(), msg.content


def test_saved_copy_is_shown_under_the_name_of_the_file(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from gptme.logmanager import LogManager
    from gptme.message import Message
    from gptme.util.file_storage import store_file

    good, scan = _docx(tmp_path / "letter.docx"), _scan(tmp_path / "scan.pdf")
    bad = tmp_path / "bad.docx"
    bad.write_bytes(b"x")
    files = [good, scan, bad]
    hashes = {str(f): store_file(tmp_path, f)[0] for f in files}
    monkeypatch.setattr(
        LogManager, "get_current_log", lambda: SimpleNamespace(logdir=tmp_path)
    )
    msg = Message("user", "?", files=[*files], file_hashes=hashes)
    text = embed_attached_file_content(msg).content
    assert "Text extracted from letter.docx" in text
    assert "scan.pdf has 2 pages" in text
    assert "Cannot read bad.docx: bad.docx is not a valid DOCX" in text
    assert not [h for h in hashes.values() if h in text]


def test_document_is_extracted_once_until_it_changes(tmp_path):
    path = _docx(tmp_path / "letter.docx")
    first = document_to_text(path)
    assert document_to_text(path) is first
    _word(path, "<w:p><w:r><w:t>new</w:t></w:r></w:p>")
    assert document_to_text(path).text == "new\n"


def _word_table(path: Path, table: str) -> Path:
    body = f"<w:document {W}><w:body>{table}</w:body></w:document>"
    return _zip(path, {"word/document.xml": body})


def _word_cell(text: str, span: int = 1) -> str:
    return (
        f'<w:tc><w:tcPr><w:gridSpan w:val="{span}"/></w:tcPr>'
        f"<w:p><w:r><w:t>{text}</w:t></w:r></w:p></w:tc>"
    )


def test_docx_table_with_one_wide_row_is_not_padded_without_limit(tmp_path):
    """Padding every row to the widest one would need 20,000 x 10,000 cells."""
    rows = f"<w:tr>{_word_cell('x')}</w:tr>" * 20_000
    wide = f"<w:tr>{'<w:tc/>' * 10_000}</w:tr>"
    path = _word_table(tmp_path / "w.docx", f"<w:tbl>{rows}{wide}</w:tbl>")
    tables = documents.read_docx(path)
    assert len(tables) == 1
    assert isinstance(tables[0], list)
    assert sum(map(len, tables[0])) <= documents.MAX_CELLS
    assert "too large to show" in document_to_text(path).text


@pytest.mark.parametrize("side_by_side", [1, 50])
def test_docx_nested_spans_do_not_multiply(tmp_path, side_by_side):
    """Repeating merged cells in nested tables made gigabytes of a tiny file."""
    import tracemalloc

    inner = "<w:p><w:r><w:t>inner text</w:t></w:r></w:p>"
    for _ in range(3):
        inner = (
            '<w:tbl><w:tr><w:tc><w:tcPr><w:gridSpan w:val="60"/></w:tcPr>'
            f"{inner}</w:tc></w:tr></w:tbl>"
        )
    path = _word_table(
        tmp_path / "nested.docx",
        f"<w:tbl><w:tr><w:tc>{inner * side_by_side}</w:tc></w:tr></w:tbl>",
    )
    tracemalloc.start()
    try:
        text = document_to_text(path).text
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert text.count("inner text") == side_by_side
    assert peak < 5_000_000


def test_odt_runs_of_spaces_do_not_multiply(tmp_path):
    """A run of spaces is one short tag, whatever length it claims."""
    spaces = '<x:s x:c="1000000"/>' * 1000
    path = _odf(tmp_path / "spaces.odt", f"<x:p>a{spaces}b</x:p>")
    assert len(document_to_text(path).text) < 101_000


def test_docx_many_padded_tables_are_refused_by_read_docx(tmp_path):
    wide = "<w:tr>" + "<w:tc/>" * 300 + "</w:tr>"
    table = f"<w:tbl>{wide}{'<w:tr><w:tc/></w:tr>' * 300}</w:tbl>"
    path = _word_table(tmp_path / "m.docx", table * 3)
    with pytest.raises(DocumentError, match="too large"):
        documents.read_docx(path)


def test_docx_many_tables_with_spanned_text_are_refused_by_read_docx(tmp_path):
    table = f"<w:tbl><w:tr>{_word_cell('x' * 30_000, 64)}</w:tr></w:tbl>"
    path = _word_table(tmp_path / "s.docx", table * 12)
    with pytest.raises(DocumentError, match="too large"):
        documents.read_docx(path)


def test_row_that_repeats_a_long_text_is_not_built(tmp_path, monkeypatch):
    """16,000 cells that share one string: a few KB on disk, 16 GB as a line."""
    built: list[int] = []
    md_row = documents._md_row

    def count_and_build(cells):
        built.append(sum(map(len, cells)))
        return md_row(cells)

    monkeypatch.setattr(documents, "_md_row", count_and_build)
    monkeypatch.setattr(documents, "MAX_CHARS", 1000)
    text = "A" * 500

    xlsx = tmp_path / "a.xlsx"
    cell = f'<c t="inlineStr"><is><t>{text}</t></is></c>'
    _one_sheet(xlsx, f"<row>{cell * 5}</row>")

    ods = tmp_path / "a.ods"
    _zip(
        ods,
        {
            "content.xml": '<d xmlns:t="t" xmlns:x="x"><t:table><t:table-row>'
            f'<t:table-cell t:number-columns-repeated="5"><x:p>{text}</x:p>'
            "</t:table-cell></t:table-row></t:table></d>"
        },
    )
    for path in (xlsx, ods):
        doc = document_to_text(path)
        assert doc.truncated
        assert "text truncated" in doc.text
    assert not [size for size in built if size > 1000]


def _pdf_with_annotations(path: Path, build) -> str:
    from pypdf import PdfWriter
    from pypdf.generic import NameObject

    _minimal_pdf(path, "Hello")
    writer = PdfWriter(clone_from=path)
    writer.pages[0][NameObject("/Annots")] = build(writer)
    writer.write(path)
    return document_to_text(path).text


def _text_field(writer, **extra):
    from pypdf.generic import DictionaryObject, NameObject, TextStringObject

    field = DictionaryObject(
        {
            NameObject("/Subtype"): NameObject("/Widget"),
            NameObject("/FT"): NameObject("/Tx"),
            NameObject("/T"): TextStringObject("notes"),
        }
    )
    field.update({NameObject(f"/{k}"): v for k, v in extra.items()})
    return writer._add_object(field)


def test_a_broken_pdf_form_does_not_hide_the_text_of_the_page(tmp_path):
    from pypdf.generic import ArrayObject, NullObject, TextStringObject

    text = _pdf_with_annotations(tmp_path / "null.pdf", lambda w: NullObject())
    assert "Hello" in text

    text = _pdf_with_annotations(
        tmp_path / "flags.pdf",
        lambda w: ArrayObject([_text_field(w, Ff=TextStringObject("x"))]),
    )
    assert "Hello" in text
    assert "could not be read" in text


def test_a_long_pdf_form_value_kept_as_a_stream_is_shown(tmp_path):
    from pypdf.generic import ArrayObject, StreamObject

    def build(writer):
        value = StreamObject()
        value.set_data(b"a long answer")
        return ArrayObject([_text_field(writer, V=writer._add_object(value))])

    assert "notes: a long answer" in _pdf_with_annotations(tmp_path / "s.pdf", build)


def test_many_widgets_sharing_one_huge_value_stay_within_the_budget(tmp_path):
    """Every widget copied the 1 MB value it pointed at: gigabytes from a small file."""
    from pypdf.generic import ArrayObject, TextStringObject

    from gptme.util.documents import MAX_FORM_CHARS

    def build(writer):
        value = writer._add_object(TextStringObject("x" * 1_000_000))
        return ArrayObject([_text_field(writer, V=value) for _ in range(300)])

    text = _pdf_with_annotations(tmp_path / "shared.pdf", build)
    assert "Hello" in text
    assert "more form values not shown" in text
    assert len(text) < MAX_FORM_CHARS + 10_000


def test_a_filled_form_on_a_scan_keeps_the_scan_a_scan(tmp_path):
    """The typed values are not a text layer: the page pictures still go out."""
    from pypdf.generic import NameObject, TextStringObject

    src = _form_pdf(
        tmp_path / "scan-form.pdf",
        {
            "/FT": NameObject("/Tx"),
            "/T": TextStringObject("name"),
            "/V": TextStringObject("Karin Berg"),
        },
        text=None,
    )
    doc = document_to_text(src)
    assert doc.scanned
    assert documents.is_scanned_pdf(src)
    assert "no text layer" in doc.text
    assert "name: Karin Berg" in doc.text.splitlines()


def test_empty_cells_at_the_last_column_are_not_padded(tmp_path, monkeypatch):
    """A row of `<c r="XFD1"/>` was padded with 16k strings and then dropped."""
    comparisons: list[int] = []

    class Column(int):
        def __gt__(self, other):  # `len(values) < col` is asked once per pad
            comparisons.append(1)
            return int.__gt__(self, other)

    real = documents._column_index
    monkeypatch.setattr(
        documents,
        "_column_index",
        lambda ref: None if (col := real(ref)) is None else Column(col),
    )
    kept = '<row><c r="B2" t="inlineStr"><is><t>kept</t></is></c></row>'
    rows = '<row><c r="XFD1"/></row>' * 50 + kept
    doc = document_to_text(_one_sheet(tmp_path / "wide.xlsx", rows))
    assert "kept" in doc.text
    assert len(comparisons) < 10


def test_a_cell_without_a_reference_follows_the_empty_ones_before_it(tmp_path):
    rows = '<row><c r="A1"/><c r="B1"/><c t="inlineStr"><is><t>five</t></is></c></row>'
    doc = document_to_text(_one_sheet(tmp_path / "plain.xlsx", rows))
    assert "|  |  | five |" in doc.text


def test_convert_scanned_pdf_without_pdftotext_does_not_claim_to_try_it(
    tmp_path, monkeypatch
):
    from gptme.tools import convert

    avail = convert.ToolAvailability()
    avail.pypdf, avail.pdftotext = True, False
    monkeypatch.setattr(convert, "get_availability", lambda: avail)
    src = _minimal_pdf(tmp_path / "scan.pdf", None)
    result = convert.PDFToTextConverter()._convert(src, tmp_path / "out.txt")
    assert not result.success
    assert "trying pdftotext" not in (result.error or "")
    assert "pdftotext" in (result.error or "")


def test_convert_to_text_reports_a_truncated_spreadsheet(tmp_path, monkeypatch):
    from gptme.tools import convert

    monkeypatch.setattr(documents, "MAX_CELLS", 2)
    monkeypatch.setattr(convert, "get_availability", convert.ToolAvailability)
    dest = tmp_path / "out.txt"
    result = convert.DocumentToTextConverter()._convert(
        _xlsx(tmp_path / "costs.xlsx"), dest
    )
    assert result.success
    assert any("cut off" in w for w in result.warnings)
    assert "stopped after 2 cells" in dest.read_text()


def test_convert_to_text_has_no_warning_for_a_whole_spreadsheet(tmp_path, monkeypatch):
    from gptme.tools import convert

    monkeypatch.setattr(convert, "get_availability", convert.ToolAvailability)
    result = convert.DocumentToTextConverter()._convert(
        _xlsx(tmp_path / "costs.xlsx"), tmp_path / "out.txt"
    )
    assert result.success
    assert result.warnings == []


def _three_page_pdf(path: Path) -> Path:
    from pypdf import PdfReader, PdfWriter

    one = _minimal_pdf(path.with_name("one.pdf"), "Hello")
    w = PdfWriter()
    for _ in range(3):
        w.add_page(PdfReader(one).pages[0])
    with path.open("wb") as f:
        w.write(f)
    return path


def test_convert_pdf_stopped_early_finishes_with_pdftotext(tmp_path, monkeypatch):
    from unittest.mock import MagicMock

    from gptme.tools import convert

    monkeypatch.setattr(documents, "MAX_PAGES", 1)
    avail = convert.ToolAvailability()
    avail.pypdf, avail.pdftotext = True, True
    monkeypatch.setattr(convert, "get_availability", lambda: avail)

    def fake_run(cmd, **kwargs):
        Path(cmd[-1]).write_text("ALL THREE PAGES", encoding="utf-8")
        return MagicMock(returncode=0, stderr=b"")

    monkeypatch.setattr(convert.subprocess, "run", fake_run)
    dest = tmp_path / "out.txt"
    result = convert.PDFToTextConverter()._convert(
        _three_page_pdf(tmp_path / "three.pdf"), dest
    )
    assert result.success
    assert dest.read_text() == "ALL THREE PAGES"
    assert result.warnings == ["pypdf stopped early; pdftotext wrote all the text"]
    assert list(tmp_path.glob("tmp*")) == []  # staging directory is gone


def test_convert_pdf_stopped_early_keeps_pypdf_text_if_pdftotext_fails(
    tmp_path, monkeypatch
):
    from unittest.mock import MagicMock

    from gptme.tools import convert

    monkeypatch.setattr(documents, "MAX_PAGES", 1)
    avail = convert.ToolAvailability()
    avail.pypdf, avail.pdftotext = True, True
    monkeypatch.setattr(convert, "get_availability", lambda: avail)
    monkeypatch.setattr(
        convert.subprocess,
        "run",
        lambda cmd, **kw: MagicMock(returncode=1, stderr=b"boom"),
    )
    dest = tmp_path / "out.txt"
    result = convert.PDFToTextConverter()._convert(
        _three_page_pdf(tmp_path / "three.pdf"), dest
    )
    assert result.success
    assert "Hello" in dest.read_text()
    assert any("Read 1 of 3 pages" in w for w in result.warnings)
    assert any("boom" in w for w in result.warnings)


def test_documents_left_out_of_the_budget_are_named(tmp_path, monkeypatch):
    from gptme.message import Message
    from gptme.util import context
    from gptme.util.context import document_as_codeblock, include_paths

    monkeypatch.delenv("GPTME_DISABLE_PATH_INCLUDE", raising=False)
    monkeypatch.delenv("GPTME_FRESH", raising=False)
    first, second = _docx(tmp_path / "first.docx"), _docx(tmp_path / "second.docx")
    block = document_as_codeblock(first, str(first))
    monkeypatch.setattr(context, "INCLUDE_PATHS_MAX_CONTENT", len(block) + 10)
    msg = include_paths(Message("user", f"total of @{first} and @{second}?"))
    assert "Invoice 42" in msg.content
    assert "Not included" in msg.content
    assert str(second) in msg.content.split("Not included")[1]
    assert str(first) not in msg.content.split("Not included")[1]


def test_documents_within_the_budget_need_no_note(tmp_path, monkeypatch):
    from gptme.message import Message
    from gptme.util.context import include_paths

    monkeypatch.delenv("GPTME_DISABLE_PATH_INCLUDE", raising=False)
    monkeypatch.delenv("GPTME_FRESH", raising=False)
    path = _docx(tmp_path / "first.docx")
    msg = include_paths(Message("user", f"read @{path}"))
    assert "Invoice 42" in msg.content
    assert "Not included" not in msg.content
