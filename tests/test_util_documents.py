"""Tests for reading PDF, Word, Excel and PowerPoint files as text."""

import zipfile
from pathlib import Path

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


def _xlsx(path: Path) -> Path:
    return _zip(
        path,
        {
            "xl/workbook.xml": f'<workbook {S} {R}><sheets><sheet name="Costs" sheetId="1" r:id="rId1"/>'
            f'<sheet name="Empty" sheetId="2" r:id="rId2"/></sheets></workbook>',
            "xl/_rels/workbook.xml.rels": '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
            '<Relationship Id="rId1" Target="worksheets/sheet1.xml"/>'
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


def test_xlsx_formulas_on_request(tmp_path):
    path = _xlsx(tmp_path / "costs.xlsx")
    assert "=SUM" not in document_to_text(path).text
    assert "10 (=SUM(B2:B2))" in document_to_text(path, formulas=True).text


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


def test_pptx_follows_the_presentation_order(tmp_path):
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
            "<Relationship Id='rId2' Target='slides/slide1.xml'/>"
            "<Relationship Id='rId3' Target='slides/slide7.xml'/></Relationships>",
            "ppt/slides/slide1.xml": slide("first part"),
            "ppt/slides/slide7.xml": slide("moved to front"),
            "ppt/slides/slide9.xml": slide("orphan"),
        },
    )
    doc = document_to_text(path)
    assert doc.text.index("moved to front") < doc.text.index("first part")
    assert "orphan" not in doc.text
    assert "--- Slide 2 of 2 ---" in doc.text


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


def _one_sheet(path: Path, sheet: str, styles: str | None = None) -> Path:
    parts = {
        "xl/workbook.xml": f'<workbook {S} {R}><sheets><sheet name="S" sheetId="1" r:id="rId1"/></sheets></workbook>',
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

    monkeypatch.setattr(read, "_MAX_READ_BYTES", 10)
    path = _docx(tmp_path / "letter.docx")
    (msg,) = list(read._read_one(path, 1, None))
    assert "too large to read whole" in msg.content
    (msg,) = list(read._read_one(path, 1, 2))
    assert "Invoice 42" in msg.content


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
