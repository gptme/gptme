"""Charts, comments and hidden parts of PowerPoint and Excel files."""

import tracemalloc
import zipfile
from pathlib import Path

import pytest

from gptme.util import documents
from gptme.util.documents import document_to_text

_OFFICE = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
_MS = "http://schemas.microsoft.com/office"
_NS = (
    'xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main" '
    'xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" '
    'xmlns:c="http://schemas.openxmlformats.org/drawingml/2006/chart" '
    f'xmlns:r="{_OFFICE}"'
)
_S = 'xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"'


def _zip(path: Path, parts: dict[str, str]) -> Path:
    with zipfile.ZipFile(path, "w") as z:
        for name, text in parts.items():
            z.writestr(name, text)
    return path


def _rels(*rels: tuple[str, str]) -> str:
    """Relationships r1, r2, ... as (type, target)."""
    return (
        "<Relationships>"
        + "".join(
            f'<Relationship Id="r{i}" Type="{kind}" Target="{target}"/>'
            for i, (kind, target) in enumerate(rels, 1)
        )
        + "</Relationships>"
    )


def _deck(path: Path, slide: str, rels: str = "", attr: str = "", **parts: str) -> Path:
    files = {
        "ppt/slides/slide1.xml": f"<p:sld {_NS}{attr}>"
        f"<a:p><a:r><a:t>Sales</a:t></a:r></a:p>{slide}</p:sld>",
        "ppt/slides/_rels/slide1.xml.rels": rels or _rels(),
    }
    return _zip(path, files | {f"ppt/{n}.xml": xml for n, xml in parts.items()})


def _points(tag: str, *values: str, code: str = "") -> str:
    cache = "numCache" if code else "strCache"
    fmt = f"<c:formatCode>{code}</c:formatCode>" if code else ""
    pts = "".join(
        f'<c:pt idx="{i}"><c:v>{v}</c:v></c:pt>' for i, v in enumerate(values) if v
    )
    return f"<c:{tag}><c:ref><c:{cache}>{fmt}{pts}</c:{cache}></c:ref></c:{tag}>"


def _chart(*series: str, title: str = "") -> str:
    head = (
        f"<c:title><c:tx><c:rich><a:p><a:r><a:t>{title}</a:t></a:r></a:p>"
        "</c:rich></c:tx></c:title>"
        if title
        else ""
    )
    body = "".join(f"<c:ser>{s}</c:ser>" for s in series)
    return f"<c:chartSpace {_NS}><c:chart>{head}{body}</c:chart></c:chartSpace>"


def _chart_lines(tmp_path: Path, chart: str) -> list[str]:
    path = _deck(
        tmp_path / "d.pptx",
        '<c:chart r:id="r1"/>',
        _rels((f"{_OFFICE}/chart", "../charts/chart1.xml")),
        **{"charts/chart1": chart},
    )
    lines = document_to_text(path).text.splitlines()
    assert lines[:2] == ["--- Slide 1 of 1 ---", "Sales"]
    return lines[2:]


def test_chart_shows_its_numbers(tmp_path):
    days = _points("cat", "46023", "46054", "46082", code="mmm yy")
    chart = _chart(
        _points("tx", "North") + days + _points("val", "19.2", "", "3", code="0.0"),
        _points("tx", "South")
        + days
        + _points("val", "1", "2", "0.30000000000000004", code="General"),
        title="Revenue",
    )
    assert _chart_lines(tmp_path, chart) == [
        "[Chart: Revenue]",
        "|  | North | South |",
        "| 2026-01-01 | 19.2 | 1 |",
        "| 2026-02-01 |  | 2 |",
        "| 2026-03-01 | 3 | 0.3 |",
    ]


def test_chart_title_linked_to_a_cell(tmp_path: Path) -> None:
    chart = _chart(_points("cat", "Q1") + _points("val", "19.2", code="0.0")).replace(
        "<c:chart>",
        "<c:chart><c:title><c:tx><c:strRef><c:f>Sheet1!$A$1</c:f>"
        '<c:strCache><c:ptCount val="1"/><c:pt idx="0"><c:v>Revenue</c:v>'
        "</c:pt></c:strCache></c:strRef></c:tx></c:title>",
    )
    assert _chart_lines(tmp_path, chart) == [
        "[Chart: Revenue]",
        "|  |  |",
        "| Q1 | 19.2 |",
    ]


@pytest.mark.parametrize("num_parts", [1, 6])
@pytest.mark.parametrize(
    "author_part",
    ["ppt/commentAuthors.xml", "ppt/authors.xml", "xl/persons/person.xml"],
)
def test_damaged_authors_are_not_retried(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, author_part: str, num_parts: int
) -> None:
    # Scale the byte budget down: retrying this damaged part would exhaust it
    # before the last slide/sheet is read. No parser or reader is mocked.
    monkeypatch.setattr(documents, "MAX_TOTAL_BYTES", 14_000)
    parts = {author_part: "<broken" + " " * 6000}
    if author_part.startswith("ppt/"):
        for i in range(1, num_parts + 1):
            parts[f"ppt/slides/slide{i}.xml"] = (
                f"<p:sld {_NS}><a:p><a:r><a:t>Slide {i}</a:t></a:r></a:p></p:sld>"
            )
            parts[f"ppt/slides/_rels/slide{i}.xml.rels"] = _rels(
                (f"{_OFFICE}/comments", "../comments/comment1.xml")
            )
        parts["ppt/comments/comment1.xml"] = (
            f'<p:cmLst {_NS}><p:cm authorId="0"><p:text>Check this</p:text>'
            "</p:cm></p:cmLst>"
        )
        path = _zip(tmp_path / "d.pptx", parts)
        last_text = f"Slide {num_parts}"
    else:
        parts["xl/workbook.xml"] = (
            f'<workbook {_S} xmlns:r="{_OFFICE}"><sheets>'
            + "".join(
                f'<sheet name="Sheet {i}" r:id="r{i}"/>'
                for i in range(1, num_parts + 1)
            )
            + "</sheets></workbook>"
        )
        parts["xl/_rels/workbook.xml.rels"] = _rels(
            *(
                ("x/worksheet", f"worksheets/sheet{i}.xml")
                for i in range(1, num_parts + 1)
            )
        )
        for i in range(1, num_parts + 1):
            parts[f"xl/worksheets/sheet{i}.xml"] = (
                f'<worksheet {_S}><sheetData><row><c r="A1"><v>{i}</v></c>'
                "</row></sheetData></worksheet>"
            )
            parts[f"xl/worksheets/_rels/sheet{i}.xml.rels"] = _rels(
                (
                    f"{_MS}/2017/10/relationships/threadedComment",
                    "../threadedComments/comment1.xml",
                )
            )
        parts["xl/threadedComments/comment1.xml"] = (
            '<ThreadedComments><threadedComment ref="A1" personId="0">'
            "<text>Check this</text></threadedComment></ThreadedComments>"
        )
        path = _zip(tmp_path / "b.xlsx", parts)
        last_text = f"| {num_parts} |"
    text = document_to_text(path).text
    assert last_text in text
    assert "could not be read" in text
    assert text.count("Check this") == num_parts


def test_damaged_author_part_leaves_the_names_of_the_others(tmp_path: Path) -> None:
    path = _deck(
        tmp_path / "d.pptx",
        "",
        _rels((f"{_OFFICE}/comments", "../comments/comment1.xml")),
        commentAuthors='<l><a id="0" name="Ann"/></l>',
        commentAuthors2="<broken",
        **{
            "comments/comment1": f'<p:cmLst {_NS}><p:cm authorId="0">'
            "<p:text>Too long</p:text></p:cm></p:cmLst>",
        },
    )
    assert document_to_text(path).text.splitlines()[2:] == [
        "[Comments]",
        "[Some comment authors could not be read]",
        "Ann: Too long",
    ]


def test_chart_categories_are_text_and_can_have_levels(tmp_path):
    levels = (
        "<c:cat><c:multiLvlStrRef><c:multiLvlStrCache>"
        + "".join(
            "<c:lvl>"
            + "".join(f'<c:pt idx="{i}"><c:v>{v}</c:v></c:pt>' for i, v in lvl)
            + "</c:lvl>"
            for lvl in (
                [(0, "Q1"), (1, "Q2"), (2, "12345678901234567890")],
                [(0, "2025"), (2, "2026")],
            )
        )
        + "</c:multiLvlStrCache></c:multiLvlStrRef></c:cat>"
    )
    chart = _chart(levels + _points("val", "1", "2", "3", code="0"))
    assert _chart_lines(tmp_path, chart) == [
        "[Chart]",
        "|  |  |",
        "| 2025 Q1 | 1 |",
        "| 2025 Q2 | 2 |",
        "| 2026 12345678901234567890 | 3 |",
    ]


def test_sparse_chart_categories_keep_outer_changes(tmp_path: Path) -> None:
    levels = (
        "<c:cat><c:multiLvlStrRef><c:multiLvlStrCache>"
        '<c:lvl><c:pt idx="0"><c:v>Q1</c:v></c:pt>'
        '<c:pt idx="2"><c:v>Q3</c:v></c:pt></c:lvl>'
        '<c:lvl><c:pt idx="0"><c:v>2025</c:v></c:pt>'
        '<c:pt idx="1"><c:v>2026</c:v></c:pt></c:lvl>'
        "</c:multiLvlStrCache></c:multiLvlStrRef></c:cat>"
    )
    assert _chart_lines(
        tmp_path, _chart(levels + _points("val", "1", "2", "3", code="0"))
    ) == [
        "[Chart]",
        "|  |  |",
        "| 2025 Q1 | 1 |",
        "|  | 2 |",
        "| 2026 Q3 | 3 |",
    ]


def test_long_outer_category_is_not_copied_to_every_row(tmp_path: Path) -> None:
    rows = 1000
    levels = (
        "<c:cat><c:multiLvlStrRef><c:multiLvlStrCache><c:lvl>"
        + "".join(f'<c:pt idx="{i}"><c:v>Q</c:v></c:pt>' for i in range(rows))
        + f'</c:lvl><c:lvl><c:pt idx="0"><c:v>{"x" * 500_000}</c:v></c:pt></c:lvl>'
        "</c:multiLvlStrCache></c:multiLvlStrRef></c:cat>"
    )
    path = _deck(
        tmp_path / "d.pptx",
        '<c:chart r:id="r1"/>',
        _rels((f"{_OFFICE}/chart", "../charts/chart1.xml")),
        **{"charts/chart1": _chart(levels)},
    )
    tracemalloc.start()
    try:
        doc = document_to_text(path)
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert doc.truncated
    assert len(doc.text) <= documents.MAX_CHARS + 100
    assert peak < 50_000_000  # all copies together are 500 MB


def test_scatter_series_keep_their_own_x(tmp_path):
    def dots(name: str, x: str, y: str) -> str:
        return (
            _points("tx", name)
            + _points("xVal", x, code="0")
            + _points("yVal", y, code="0")
        )

    assert _chart_lines(tmp_path, _chart(dots("A", "1", "5"), dots("B", "2", "6"))) == [
        "[Chart]",
        "|  | A |",
        "| 1 | 5 |",
        "|  | B |",
        "| 2 | 6 |",
    ]


def test_series_filtered_out_of_a_chart_is_not_shown(tmp_path):
    def series(name: str) -> str:
        return (
            _points("tx", name) + _points("cat", "Q1") + _points("val", "5", code="0")
        )

    filtered = (
        "<c:extLst><c:ext><c:filteredBarSeries><c:ser>"
        + series("South")
        + "</c:ser></c:filteredBarSeries></c:ext></c:extLst>"
    )
    chart = _chart(series("North")).replace("</c:chart>", filtered + "</c:chart>")
    assert _chart_lines(tmp_path, chart) == ["[Chart]", "|  | North |", "| Q1 | 5 |"]


def test_damaged_comments_do_not_lose_the_file(tmp_path):
    deck = _deck(
        tmp_path / "d.pptx",
        "",
        _rels((f"{_OFFICE}/comments", "../comments/comment1.xml")),
        **{"comments/comment1": "<broken"},
    )
    assert document_to_text(deck).text.splitlines()[1:] == [
        "Sales",
        "[Comments]",
        "[These comments could not be read]",
    ]
    book = _zip(
        tmp_path / "b.xlsx",
        {
            "xl/workbook.xml": f'<workbook {_S} xmlns:r="{_OFFICE}"><sheets>'
            '<sheet name="Budget" r:id="r1"/></sheets></workbook>',
            "xl/_rels/workbook.xml.rels": _rels(("x/worksheet", "worksheets/s.xml")),
            "xl/worksheets/s.xml": f"<worksheet {_S}><sheetData><row>"
            '<c r="A1"><v>7</v></c></row></sheetData></worksheet>',
            "xl/worksheets/_rels/s.xml.rels": _rels(
                (f"{_OFFICE}/comments", "../comments1.xml")
            ),
            "xl/comments1.xml": "<broken",
        },
    )
    assert [line for line in document_to_text(book).text.splitlines() if line] == [
        "## Sheet 1 of 1: Budget",
        "[The comments of this sheet could not be read]",
        "| 7 |",
    ]


@pytest.mark.parametrize(
    ("damaged", "kept"),
    [
        ("comments1", "B2 (7): Bo: Newer"),
        ("threadedComments/t1", "A1: Ann: Older"),
    ],
)
def test_one_damaged_comment_format_leaves_the_other(
    tmp_path: Path, damaged: str, kept: str
) -> None:
    parts = {
        "xl/workbook.xml": f'<workbook {_S} xmlns:r="{_OFFICE}"><sheets>'
        '<sheet name="Budget" r:id="r1"/></sheets></workbook>',
        "xl/_rels/workbook.xml.rels": _rels(("x/worksheet", "worksheets/s.xml")),
        "xl/worksheets/s.xml": f"<worksheet {_S}><sheetData><row>"
        '<c r="B2"><v>7</v></c></row></sheetData></worksheet>',
        "xl/worksheets/_rels/s.xml.rels": _rels(
            (f"{_OFFICE}/comments", "../comments1.xml"),
            (
                f"{_MS}/2017/10/relationships/threadedComment",
                "../threadedComments/t1.xml",
            ),
        ),
        "xl/comments1.xml": f"<comments {_S}><authors><author>Ann</author></authors>"
        '<commentList><comment ref="A1" authorId="0"><text><t>Older</t></text>'
        "</comment></commentList></comments>",
        "xl/threadedComments/t1.xml": "<ThreadedComments>"
        '<threadedComment ref="B2" personId="{P}"><text>Newer</text></threadedComment>'
        "</ThreadedComments>",
        "xl/persons/person.xml": '<personList><person id="{P}" displayName="Bo"/>'
        "</personList>",
    }
    path = _zip(tmp_path / "b.xlsx", {**parts, f"xl/{damaged}.xml": "<broken"})
    assert [line for line in document_to_text(path).text.splitlines() if line] == [
        "## Sheet 1 of 1: Budget",
        "[Some comments of this sheet could not be read]",
        "|  | 7 |",
        "[Comments]",
        kept,
    ]


def test_damaged_worksheet_relationships_do_not_lose_cells(tmp_path: Path) -> None:
    path = _zip(
        tmp_path / "b.xlsx",
        {
            "xl/workbook.xml": f'<workbook {_S} xmlns:r="{_OFFICE}"><sheets>'
            '<sheet name="Budget" r:id="r1"/></sheets></workbook>',
            "xl/_rels/workbook.xml.rels": _rels(("x/worksheet", "worksheets/s.xml")),
            "xl/worksheets/s.xml": f"<worksheet {_S}><sheetData><row>"
            '<c r="A1"><v>7</v></c></row></sheetData></worksheet>',
            "xl/worksheets/_rels/s.xml.rels": "<broken",
        },
    )
    text = document_to_text(path).text
    assert "| 7 |" in text
    assert "comments of this sheet could not be read" in text


def test_damaged_and_newer_charts_say_so(tmp_path):
    path = _deck(
        tmp_path / "d.pptx",
        '<c:chart r:id="r1"/><c:chart r:id="r2"/><c:chart r:id="r9"/>',
        _rels(
            (f"{_OFFICE}/chart", "../charts/chart1.xml"),
            (f"{_MS}/2014/relationships/chartEx", "../charts/chartEx1.xml"),
        ),
        **{"charts/chart1": "<broken", "charts/chartEx1": "<x/>"},
    )
    assert document_to_text(path).text.splitlines()[1:] == [
        "Sales",
        "[A chart could not be read]",
        "[A chart of a kind that cannot be read]",
    ]


def test_chart_too_large_to_show_counts_as_truncated(tmp_path, monkeypatch):
    monkeypatch.setattr("gptme.util.documents.MAX_CELLS", 2)
    path = _deck(
        tmp_path / "d.pptx",
        '<c:chart r:id="r1"/><a:p><a:r><a:t>After</a:t></a:r></a:p>',
        _rels((f"{_OFFICE}/chart", "../charts/chart1.xml")),
        **{"charts/chart1": _chart(_points("val", "1", "2", "3", code="0"))},
    )
    doc = document_to_text(path)
    assert doc.text.splitlines()[1:] == [
        "Sales",
        "[Chart]",
        "[... the data of this chart is too large to show]",
        "After",
    ]
    assert doc.truncated


def test_hidden_slide_and_its_comments(tmp_path):
    path = _deck(
        tmp_path / "d.pptx",
        "",
        _rels(
            (f"{_OFFICE}/comments", "../comments/comment1.xml"),
            (f"{_MS}/2018/10/relationships/comments", "../comments/modern1.xml"),
        ),
        attr=' show="0"',
        commentAuthors='<l><a id="0" name="Ann"/></l>',
        authors='<l><a id="{B}" name="Bo"/></l>',
        **{
            "comments/comment1": f'<p:cmLst {_NS}><p:cm authorId="0">'
            "<p:text>Too long</p:text></p:cm></p:cmLst>",
            "comments/modern1": f'<p:cmLst {_NS}><p:cm authorId="{{B}}" '
            'status="resolved"><p:replyLst><p:reply authorId="{C}"><p:txBody><a:p><a:r>'
            "<a:t>Done</a:t></a:r></a:p></p:txBody></p:reply></p:replyLst><p:txBody><a:p>"
            "<a:r><a:t>Source?</a:t></a:r></a:p></p:txBody></p:cm></p:cmLst>",
        },
    )
    assert document_to_text(path).text.splitlines() == [
        "--- Slide 1 of 1 (hidden) ---",
        "Sales",
        "[Comments]",
        "Ann: Too long",
        "[Comments]",
        "Bo: Source? (resolved)",
        "Done",
    ]


def test_hidden_sheet_and_cell_comments(tmp_path):
    path = _zip(
        tmp_path / "b.xlsx",
        {
            "xl/workbook.xml": f'<workbook {_S} xmlns:r="{_OFFICE}"><sheets>'
            '<sheet name="Budget" r:id="r1"/>'
            '<sheet name="Old" state="veryHidden" r:id="r2"/></sheets></workbook>',
            "xl/_rels/workbook.xml.rels": _rels(
                ("x/worksheet", "worksheets/sheet1.xml"),
                ("x/worksheet", "worksheets/sheet2.xml"),
            ),
            "xl/worksheets/sheet1.xml": f"<worksheet {_S}><sheetData><row>"
            '<c r="B2"><v>1000</v></c><c r="C2"><v>7</v></c></row></sheetData></worksheet>',
            "xl/worksheets/sheet2.xml": f"<worksheet {_S}><sheetData/></worksheet>",
            "xl/worksheets/_rels/sheet1.xml.rels": _rels(
                (f"{_OFFICE}/comments", "../comments1.xml"),
                (
                    f"{_MS}/2017/10/relationships/threadedComment",
                    "../threadedComments/threadedComment1.xml",
                ),
            ),
            "xl/comments1.xml": f"<comments {_S}><authors><author>Ann</author>"
            "<author>tc={1}</author></authors><commentList>"
            '<comment ref="B2" authorId="0"><text><r><t>Ann:</t></r><r><t> up in May'
            "</t></r></text></comment>"
            '<comment ref="D9" authorId="0"><text><t>Add tax</t></text></comment>'
            '<comment ref="C2" authorId="1"><text><t>[Threaded comment] Your version '
            "of Excel ...</t></text></comment></commentList></comments>",
            "xl/threadedComments/threadedComment1.xml": "<ThreadedComments>"
            '<threadedComment ref="C2" personId="{P}" done="1"><text>Why 7?</text>'
            '</threadedComment><threadedComment ref="C2" personId="{Q}"><text>Seven '
            "days.</text></threadedComment></ThreadedComments>",
            "xl/persons/person.xml": '<personList><person id="{P}" displayName="Bo"/>'
            "</personList>",
        },
    )
    assert [line for line in document_to_text(path).text.splitlines() if line] == [
        "## Sheet 1 of 2: Budget",
        "|  | 1000 | 7 |",
        "[Comments]",
        "C2 (7): Bo: Why 7? (resolved)",
        "C2 (7): Seven days.",
        "B2 (1000): Ann: up in May",
        "D9: Ann: Add tax",
        "## Sheet 2 of 2: Old (hidden)",
    ]
