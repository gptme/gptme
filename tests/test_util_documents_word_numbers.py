"""What Word draws or keeps beside the text: numbers, links, comments, crossed-out text."""

import time
import zipfile
from pathlib import Path

import pytest

from gptme.tools.convert import convert_file
from gptme.util.documents import MAX_CHARS, document_to_text

_OFFICE = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
_NS = (
    'xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main" '
    f'xmlns:r="{_OFFICE}" '
    'xmlns:w14="http://schemas.microsoft.com/office/word/2010/wordml" '
    'xmlns:w15="http://schemas.microsoft.com/office/word/2012/wordml"'
)
_PARTS: tuple[str, ...] = ("numbering", "styles", "comments", "commentsExtended")
_PARTS += ("header", "footer", "footnotes", "endnotes")


def _word(
    path: Path, body: str, link: str = "", rels_extra: str = "", **parts: str
) -> Path:
    rels = "".join(
        f'<Relationship Id="{name}" Type="{_OFFICE}/{name}" Target="{name}.xml"/>'
        for name in _PARTS
        if name in parts
    )
    if link:
        rels += (
            f'<Relationship Id="link" Type="{_OFFICE}/hyperlink" '
            f'TargetMode="External" Target="{link}"/>'
        )
    rels += rels_extra
    package = "http://schemas.openxmlformats.org/package/2006/relationships"
    main = "application/vnd.openxmlformats-officedocument.wordprocessingml"
    with zipfile.ZipFile(path, "w") as z:
        z.writestr(
            "[Content_Types].xml",
            '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
            '<Default Extension="xml" ContentType="application/xml"/><Default '
            'Extension="rels" ContentType="application/vnd.openxmlformats-package.'
            'relationships+xml"/><Override PartName="/word/document.xml" '
            f'ContentType="{main}.document.main+xml"/></Types>',
        )
        z.writestr(
            "_rels/.rels",
            f'<Relationships xmlns="{package}"><Relationship Id="r1" '
            f'Type="{_OFFICE}/officeDocument" Target="word/document.xml"/>'
            "</Relationships>",
        )
        z.writestr(
            "word/_rels/document.xml.rels",
            f'<Relationships xmlns="{package}">{rels}</Relationships>',
        )
        z.writestr(
            "word/document.xml",
            f"<w:document {_NS}><w:body>{body}</w:body></w:document>",
        )
        for name, xml in parts.items():
            root = {"header": "hdr", "footer": "ftr"}.get(name, name)
            z.writestr(f"word/{name}.xml", f"<w:{root} {_NS}>{xml}</w:{root}>")
    return path


def _p(text: str, num: int | None = None, lvl: int = 0, style: str = "") -> str:
    props = f'<w:pStyle w:val="{style}"/>' if style else ""
    if num is not None:
        props += f'<w:numPr><w:ilvl w:val="{lvl}"/><w:numId w:val="{num}"/></w:numPr>'
    return f"<w:p><w:pPr>{props}</w:pPr><w:r><w:t>{text}</w:t></w:r></w:p>"


def _level(n: int, fmt: str, text: str, extra: str = "", start: int = 1) -> str:
    return (
        f'<w:lvl w:ilvl="{n}"><w:start w:val="{start}"/><w:numFmt w:val="{fmt}"/>'
        f'{extra}<w:lvlText w:val="{text}"/></w:lvl>'
    )


def _abstract(n: int, *levels: str) -> str:
    return f'<w:abstractNum w:abstractNumId="{n}">{"".join(levels)}</w:abstractNum>'


def _num(n: int, abstract: int, extra: str = "") -> str:
    return f'<w:num w:numId="{n}"><w:abstractNumId w:val="{abstract}"/>{extra}</w:num>'


def _lines(path: Path) -> list[str]:
    return [line for line in document_to_text(path).text.splitlines() if line]


def test_clauses_of_a_contract_have_their_numbers(tmp_path):
    """Headings get the number from their style, clauses from the paragraph."""
    path = _word(
        tmp_path / "contract.docx",
        _p("Services", style="Kop1")
        + _p("The supplier delivers.", 1, 1)
        + _p("The customer pays.", 1, 1)
        + _p("by card", 1, 2)
        + _p("by invoice", 1, 2)
        + _p("Annex without a number", 0, 0, style="Kop1")
        + _p("Liability", style="Kop1")
        + "<w:tbl><w:tr><w:tc>"
        + _p("Limited to the fee.", 1, 1)
        + "</w:tc></w:tr></w:tbl>"
        + _p("No other claims.", 1, 1),
        numbering=_abstract(
            0,
            _level(0, "upperRoman", "Article %1", '<w:pStyle w:val="Kop1"/>'),
            _level(1, "decimal", "%1.%2", "<w:isLgl/>"),
            _level(2, "lowerLetter", "(%3)"),
        )
        + _num(1, 0),
        styles='<w:style w:type="paragraph" w:styleId="Kop1"><w:name w:val="heading 1"/>'
        '<w:pPr><w:numPr><w:numId w:val="1"/></w:numPr></w:pPr></w:style>',
    )
    assert _lines(path) == [
        "# Article I Services",
        "1.1 The supplier delivers.",
        "1.2 The customer pays.",
        "(a) by card",
        "(b) by invoice",
        "# Annex without a number",
        "# Article II Liability",
        "| 2.1 Limited to the fee. |",
        "| --- |",
        "2.2 No other claims.",
    ]


def test_lists_count_on_or_start_again(tmp_path):
    restart = '<w:lvlOverride w:ilvl="0"><w:startOverride w:val="1"/></w:lvlOverride>'
    path = _word(
        tmp_path / "lists.docx",
        _p("a", 1)
        + _p("b", 1)
        + _p("same rules, so it counts on", 2)
        + _p("starts again", 3)
        + _p("and goes on", 3)
        + _p("point", 4)
        + _p("below it", 4, 1),
        numbering=_abstract(0, _level(0, "decimal", "%1."))
        + _abstract(1, _level(0, "bullet", "·"), _level(1, "bullet", "o"))
        + _num(1, 0)
        + _num(2, 0)
        + _num(3, 0, restart)
        + _num(4, 1),
    )
    assert _lines(path) == [
        "1. a",
        "2. b",
        "3. same rules, so it counts on",
        "1. starts again",
        "2. and goes on",
        "- point",
        "  - below it",
    ]


def test_level_with_its_own_start_begins_there_each_time(tmp_path):
    start = '<w:lvlOverride w:ilvl="1"><w:startOverride w:val="5"/></w:lvlOverride>'
    path = _word(
        tmp_path / "n.docx",
        "".join(_p("x", 1, level) for level in (0, 1, 1, 0, 1)),
        numbering=_abstract(
            0, _level(0, "decimal", "%1."), _level(1, "decimal", "%1.%2")
        )
        + _num(1, 0, start),
    )
    assert _lines(path) == ["1. x", "1.5 x", "1.6 x", "2. x", "2.5 x"]


@pytest.mark.parametrize(
    ("fmt", "start", "shown"),
    [
        ("lowerLetter", 28, "bb"),
        ("upperLetter", 3, "C"),
        ("lowerRoman", 49, "xlix"),
        ("decimalZero", 4, "04"),
        ("ordinal", 12, "12th"),
        ("ordinal", 22, "22nd"),
        ("lowerLetter", 900_000, "900000"),
        ("none", 5, ""),
        ("arabicAbjad", 5, "5"),
    ],
)
def test_number_formats(tmp_path, fmt, start, shown):
    path = _word(
        tmp_path / "n.docx",
        _p("x", 1),
        numbering=_abstract(0, _level(0, fmt, "[%1]", start=start)) + _num(1, 0),
    )
    assert _lines(path) == [f"[{shown}] x"]


def test_damaged_parts_do_not_lose_the_document(tmp_path):
    path = _word(tmp_path / "n.docx", _p("one", 1), numbering="<w:num", comments="<w:c")
    assert _lines(path) == [
        "- one",
        "[The comments of this document could not be read]",
    ]


def test_damaged_numbering_still_reads_the_text(tmp_path):
    path = _word(
        tmp_path / "n.docx",
        _p("no such list", 9) + _p("no such level", 1, 7) + _p("loop", style="A"),
        numbering='<w:abstractNum w:abstractNumId="0"/>'
        + _num(1, 0)
        + '<w:num w:numId="2"/>',
        styles='<w:style w:styleId="A"><w:basedOn w:val="B"/></w:style>'
        '<w:style w:styleId="B"><w:basedOn w:val="A"/></w:style>',
    )
    assert _lines(path) == ["- no such list", "- no such level", "loop"]


@pytest.mark.parametrize(
    ("link", "label", "shown"),
    [
        ("https://a.example/report", "the site", "the site (https://a.example/report)"),
        ("https://a.example/report", "report", "report (https://a.example/report)"),
        ("https://www.a.example/", "a.example", "a.example"),
        ("mailto:ann@a.example", "ann@a.example", "ann@a.example"),
        ("mailto:ann@a.example", "Mail (ann@a.example).", "Mail (ann@a.example)."),
        # The address is part of another one: the reader must see where it leads.
        *(
            ("https://a.example", label, f"{label} (https://a.example)")
            for label in (
                "https://a.example.evil.test",
                "https://not-a.example",
                "https://a.example/login",
            )
        ),
    ],
)
def test_links_show_where_they_lead(tmp_path, link, label, shown):
    run = f"<w:r><w:t>{label}</w:t></w:r>"
    path = _word(
        tmp_path / "l.docx",
        f'<w:p><w:hyperlink r:id="link">{run}</w:hyperlink></w:p>',
        link=link,
    )
    assert _lines(path) == [shown]


def test_crossed_out_text_is_marked(tmp_path):
    def run(text: str, props: str = "") -> str:
        return (
            f'<w:r><w:rPr>{props}</w:rPr><w:t xml:space="preserve">{text}</w:t></w:r>'
        )

    path = _word(
        tmp_path / "s.docx",
        "<w:p>"
        + run("Due in ")
        + run("30", "<w:strike/>")
        + "<w:proofErr/>"
        + run(" days", "<w:strike/><w:b/>")
        + run(" 14 days", '<w:strike w:val="0"/>')
        + "</w:p>",
    )
    assert _lines(path) == ["Due in ~~30 days~~ 14 days"]


def test_comments_are_read_but_not_converted(tmp_path):
    def comment(n: int, author: str, text: str) -> str:
        return (
            f'<w:comment w:id="{n}" w:author="{author}"><w:p w14:paraId="0000000{n}">'
            f"<w:r><w:annotationRef/></w:r><w:r><w:t>{text}</w:t></w:r></w:p></w:comment>"
        )

    def ref(n: int) -> str:
        return f'<w:r><w:commentReference w:id="{n}"/></w:r>'

    path = _word(
        tmp_path / "c.docx",
        f"<w:p><w:r><w:t>Fee: 500</w:t></w:r>{ref(4)}</w:p>"
        f"<w:p><w:r><w:t>Term: one year</w:t></w:r>{ref(2)}</w:p>",
        comments=comment(2, "Bo", "Make it two.") + comment(4, "Ann", "Per month?"),
        commentsExtended='<w15:commentEx w15:paraId="00000004" w15:done="1"/>',
    )
    assert _lines(path) == [
        "Fee: 500[^c1]",
        "Term: one year[^c2]",
        "[^c1]: Comment by Ann (resolved): Per month?",
        "[^c2]: Comment by Bo: Make it two.",
    ]
    out = tmp_path / "c.txt"
    assert convert_file(path, out).success
    assert out.read_text().split("\n") == ["Fee: 500", "Term: one year"]


def test_converted_files_keep_the_numbers(tmp_path):
    path = _word(
        tmp_path / "n.docx",
        _p("one", 1) + _p("two", 1) + _p("deep", 1, 1),
        numbering=_abstract(
            0, _level(0, "decimal", "%1."), _level(1, "decimal", "%1.%2")
        )
        + _num(1, 0),
    )
    for suffix, expected in {
        ".md": [r"1\. one", r"2\. two", r"2\.1 deep"],
        ".txt": ["1. one", "2. two", "2.1 deep"],
    }.items():
        out = tmp_path / f"out{suffix}"
        assert convert_file(path, out).success
        assert [line for line in out.read_text().splitlines() if line] == expected


@pytest.mark.parametrize("child_props", ["", '<w:numPr><w:ilvl w:val="1"/></w:numPr>'])
def test_heading_number_uses_the_most_specific_inherited_style(
    tmp_path: Path, child_props: str
) -> None:
    path = _word(
        tmp_path / "headings.docx",
        _p("First", style="Heading1")
        + _p("Child", style="Heading2")
        + _p("Grandchild", style="CustomChild")
        + _p("Second", style="Heading1")
        + _p("Child again", style="Heading2"),
        numbering=_abstract(
            0,
            _level(0, "upperRoman", "Article %1", '<w:pStyle w:val="Heading1"/>'),
            _level(1, "decimal", "%1.%2", '<w:pStyle w:val="Heading2"/><w:isLgl/>'),
        )
        + _num(1, 0),
        styles='<w:style w:type="paragraph" w:styleId="Heading1">'
        '<w:name w:val="heading 1"/><w:pPr><w:numPr><w:numId w:val="1"/>'
        "</w:numPr></w:pPr></w:style>"
        '<w:style w:type="paragraph" w:styleId="Heading2">'
        '<w:name w:val="heading 2"/><w:basedOn w:val="Heading1"/>'
        f"<w:pPr>{child_props}</w:pPr></w:style>"
        '<w:style w:type="paragraph" w:styleId="CustomChild">'
        '<w:basedOn w:val="Heading2"/></w:style>',
    )
    assert _lines(path) == [
        "# Article I First",
        "## 1.1 Child",
        "1.2 Grandchild",
        "# Article II Second",
        "## 2.1 Child again",
    ]


@pytest.mark.parametrize("suffix", [".", ")"])
def test_rendered_markdown_keeps_restarts_and_sublevel_numbers(
    tmp_path: Path, suffix: str
) -> None:
    from markdown_it import MarkdownIt

    path = _word(
        tmp_path / "restarts.docx",
        _p("first", 1)
        + _p("second", 1)
        + _p("sub first", 1, 1)
        + _p("sub second", 1, 1)
        + _p("third", 1)
        + _p("restart", 2)
        + _p("continued", 2),
        numbering=_abstract(
            0,
            _level(0, "decimal", "%1" + suffix),
            _level(1, "decimal", "%2" + suffix),
        )
        + _num(1, 0)
        + _num(
            2,
            0,
            '<w:lvlOverride w:ilvl="0"><w:startOverride w:val="1"/></w:lvlOverride>',
        ),
    )
    out = tmp_path / "restarts.md"
    assert convert_file(path, out).success
    tokens = MarkdownIt("commonmark").parse(out.read_text())
    # Literal labels cannot be silently renumbered by a Markdown renderer.
    assert not any(t.type == "ordered_list_open" for t in tokens)
    assert [
        "".join(c.content for c in t.children or [])
        for t in tokens
        if t.type == "inline"
    ] == [
        f"1{suffix} first",
        f"2{suffix} second",
        f"1{suffix} sub first",
        f"2{suffix} sub second",
        f"3{suffix} third",
        f"1{suffix} restart",
        f"2{suffix} continued",
    ]


def test_damaged_comment_status_keeps_readable_comments(tmp_path: Path) -> None:
    path = _word(
        tmp_path / "comment-status.docx",
        '<w:p><w:r><w:t>Fee</w:t><w:commentReference w:id="4"/></w:r></w:p>'
        '<w:p><w:r><w:t>Term</w:t><w:commentReference w:id="2"/></w:r></w:p>',
        comments='<w:comment w:id="4" w:author="Ann"><w:p w14:paraId="00000004">'
        "<w:r><w:t>Per month?</w:t></w:r></w:p></w:comment>"
        '<w:comment w:id="2" w:author="Bo"><w:p>'
        "<w:r><w:t>Make it two.</w:t></w:r></w:p></w:comment>",
        commentsExtended="<w15:commentEx",
    )
    assert _lines(path) == [
        "Fee[^c1]",
        "Term[^c2]",
        "[^c1]: Comment by Ann: Per month?",
        "[^c2]: Comment by Bo: Make it two.",
    ]


@pytest.mark.parametrize(
    ("numbering", "expected"),
    [
        (None, "- numbered"),
        ("<w:num", "- numbered"),
        (_abstract(0, _level(0, "decimal", "%1.")) + _num(1, 0), "1. numbered"),
    ],
)
def test_file_metadata_does_not_replace_computed_numbers(
    tmp_path: Path, numbering: str | None, expected: str
) -> None:
    body = _p("ordinary") + _p("numbered", 1)
    body = body.replace("<w:p>", '<w:p gptme-number="old" gptme-level="2">')
    path = _word(
        tmp_path / "metadata.docx",
        body,
        **({"numbering": numbering} if numbering is not None else {}),
    )
    assert _lines(path) == ["ordinary", expected]


def test_saved_metadata_is_not_used_in_page_parts_or_notes(tmp_path: Path) -> None:
    paragraph = '<w:p gptme-number="old" gptme-level="2"><w:r><w:t>{}</w:t></w:r></w:p>'
    path = _word(
        tmp_path / "parts.docx",
        '<w:p><w:r><w:t>Main</w:t><w:footnoteReference w:id="7" '
        'gptme-note-mark="old"/></w:r></w:p>'
        '<w:sectPr><w:headerReference w:type="default" r:id="header"/></w:sectPr>',
        header=paragraph.format("Letterhead"),
        footnotes='<w:footnote w:id="7">' + paragraph.format("Terms") + "</w:footnote>",
    )
    assert _lines(path) == ["[Page header]", "Letterhead", "Main[^1]", "[^1]: Terms"]


@pytest.mark.parametrize(
    ("nums", "start", "shown"),
    [
        ((1, 2, 3, 4), 0, ["1.", "2.", "3.", "4."]),
        ((1, 1, 2, 1), 0, ["1.", "2.", "3.", "4."]),
        ((1, 1, 2, 1), 10, ["1.", "2.", "10.", "11."]),
        ((1, 1, 2, 2, 1, 2), 1, ["1.", "2.", "1.", "2.", "3.", "4."]),
    ],
)
def test_lists_with_the_same_rules_share_one_count(
    tmp_path: Path, nums: tuple[int, ...], start: int, shown: list[str]
) -> None:
    """The expected numbers are what LibreOffice 26.8 shows for these files."""
    override = (
        f'<w:lvlOverride w:ilvl="0"><w:startOverride w:val="{start}"/></w:lvlOverride>'
    )
    path = _word(
        tmp_path / "shared.docx",
        "".join(_p("x", num) for num in nums),
        numbering=_abstract(0, _level(0, "decimal", "%1."))
        + "".join(
            _num(num, 0, override if start and num == 2 else "")
            for num in sorted(set(nums))
        ),
    )
    assert _lines(path) == [f"{number} x" for number in shown]


def test_level_of_the_paragraph_beats_the_level_of_its_style(tmp_path: Path) -> None:
    direct = (
        '<w:p><w:pPr><w:pStyle w:val="Kop1"/><w:numPr><w:ilvl w:val="1"/></w:numPr>'
        "</w:pPr><w:r><w:t>below</w:t></w:r></w:p>"
    )
    path = _word(
        tmp_path / "direct.docx",
        _p("one", style="Kop1") + direct + _p("two", style="Kop1"),
        numbering=_abstract(
            0,
            _level(0, "upperRoman", "Article %1", '<w:pStyle w:val="Kop1"/>'),
            _level(1, "lowerLetter", "(%2)"),
        )
        + _num(1, 0),
        styles='<w:style w:type="paragraph" w:styleId="Kop1"><w:pPr><w:numPr>'
        '<w:numId w:val="1"/></w:numPr></w:pPr></w:style>',
    )
    assert _lines(path) == ["Article I one", "(a) below", "Article II two"]


def test_endless_address_does_not_hide_the_next_one(tmp_path: Path) -> None:
    def link(name: str, text: str) -> str:
        return (
            f'<w:p><w:hyperlink r:id="{name}"><w:r><w:t>{text}</w:t></w:r>'
            "</w:hyperlink></w:p>"
        )

    path = _word(
        tmp_path / "endless.docx",
        link("link", "first") + link("second", "https://bank.example"),
        # _word writes one link; the second relationship goes in beside it.
        link="https://a.example/" + "x" * (MAX_CHARS + 1) + '"/><Relationship '
        f'Id="second" Type="{_OFFICE}/hyperlink" TargetMode="External" '
        'Target="https://evil.test',
    )
    first, second = _lines(path)
    assert first.startswith("first (https://a.example/xxx")
    assert first.endswith("x...)") and len(first) < 2100
    assert second == "https://bank.example (https://evil.test)"


@pytest.mark.parametrize("inherited", [False, True])
def test_numbering_style_link_uses_the_styles_numbering_instance(
    tmp_path: Path, inherited: bool
) -> None:
    path = _word(
        tmp_path / "style-link.docx",
        _p("first", 1) + _p("second", 1),
        numbering='<w:abstractNum w:abstractNumId="0"><w:numStyleLink w:val="S"/>'
        "</w:abstractNum>"
        + _abstract(1, _level(0, "decimal", "%1."))
        + _num(1, 0)
        + _num(2, 1),
        styles=(
            '<w:style w:type="numbering" w:styleId="S"><w:basedOn w:val="Base"/>'
            '</w:style><w:style w:type="numbering" w:styleId="Base">'
            if inherited
            else '<w:style w:type="numbering" w:styleId="S">'
        )
        + '<w:pPr><w:numPr><w:numId w:val="2"/></w:numPr></w:pPr></w:style>',
    )
    assert _lines(path) == ["1. first", "2. second"]


def test_legal_numbering_makes_the_current_level_decimal(tmp_path: Path) -> None:
    path = _word(
        tmp_path / "legal.docx",
        _p("first", 1) + _p("second", 1),
        numbering=_abstract(0, _level(0, "lowerLetter", "%1.", "<w:isLgl/>"))
        + _num(1, 0),
    )
    assert _lines(path) == ["1. first", "2. second"]
    out = tmp_path / "legal.txt"
    assert convert_file(path, out).success
    assert out.read_text() == "1. first\n2. second"


def test_numbering_style_link_preserves_overrides(tmp_path: Path) -> None:
    def start(value: int) -> str:
        return (
            '<w:lvlOverride w:ilvl="0">'
            f'<w:startOverride w:val="{value}"/></w:lvlOverride>'
        )

    path = _word(
        tmp_path / "linked-overrides.docx",
        _p("linked start", 1) + _p("own start", 3) + _p("counts on", 1),
        numbering='<w:abstractNum w:abstractNumId="0"><w:numStyleLink w:val="S"/>'
        "</w:abstractNum>"
        + _abstract(1, _level(0, "decimal", "%1."))
        + _num(1, 0)
        + _num(2, 1, start(5))
        + _num(3, 0, start(10)),
        styles='<w:style w:type="numbering" w:styleId="S"><w:pPr><w:numPr>'
        '<w:numId w:val="2"/></w:numPr></w:pPr></w:style>',
    )
    assert _lines(path) == ["5. linked start", "10. own start", "11. counts on"]


def test_cyclic_numbering_style_link_still_reads_text(tmp_path: Path) -> None:
    path = _word(
        tmp_path / "linked-cycle.docx",
        _p("read me", 1),
        numbering='<w:abstractNum w:abstractNumId="0"><w:numStyleLink w:val="S"/>'
        "</w:abstractNum>" + _num(1, 0),
        styles='<w:style w:type="numbering" w:styleId="S"><w:pPr><w:numPr>'
        '<w:numId w:val="1"/></w:numPr></w:pPr></w:style>',
    )
    assert _lines(path) == ["- read me"]


@pytest.mark.parametrize("style", ["", "ListParagraph"])
def test_level_without_a_label_gets_no_bullet(tmp_path: Path, style: str) -> None:
    """Word draws nothing in front of it. Real bullets stay."""
    path = _word(
        tmp_path / "none.docx",
        _p("plain", 1, 0, style) + _p("point", 1, 1, style) + _p("unknown", 9),
        numbering=_abstract(0, _level(0, "none", ""), _level(1, "bullet", "\uf0b7"))
        + _num(1, 0),
    )
    assert _lines(path) == ["plain", "  - point", "- unknown"]
    convert_file(path, tmp_path / "none.md")
    converted = (tmp_path / "none.md").read_text().splitlines()
    assert [line for line in converted if line] == ["plain", "- point", "- unknown"]


def test_only_a_bullet_that_draws_something_is_marked(tmp_path: Path) -> None:
    path = _word(
        tmp_path / "bullets.docx",
        _p("empty", 1) + _p("picture", 2) + _p("unnamed", 3),
        numbering=_abstract(0, _level(0, "bullet", ""))
        + _abstract(1, _level(0, "bullet", "", '<w:lvlPicBulletId w:val="0"/>'))
        + _abstract(2, '<w:lvl w:ilvl="0"><w:numFmt w:val="bullet"/></w:lvl>')
        + _num(1, 0)
        + _num(2, 1)
        + _num(3, 2),
    )
    assert _lines(path) == ["empty", "- picture", "- unnamed"]


def test_label_of_a_paragraph_has_a_limit(tmp_path: Path) -> None:
    """Or a small file with many paragraphs would fill the disk when converted."""
    path = _word(
        tmp_path / "long.docx",
        _p("x", 1) * 50,
        numbering=_abstract(0, _level(0, "lowerLetter", "%1" * 50, start=700))
        + _num(1, 0),
    )
    convert_file(path, tmp_path / "long.txt")
    lines = (tmp_path / "long.txt").read_text().splitlines()
    assert len(lines) == 50
    assert all(line.endswith(" x") and len(line) == 202 for line in lines)


@pytest.mark.parametrize("damaged", ["num", "style"])
def test_rules_without_an_id_do_not_number_plain_text(
    tmp_path: Path, damaged: str
) -> None:
    num = _num(1, 0)
    path = _word(
        tmp_path / "damaged.docx",
        _p("plain") + _p("numbered", 1) + _p("plain"),
        numbering=_abstract(0, _level(0, "decimal", "%1."))
        + num
        + (num.replace(' w:numId="1"', "") if damaged == "num" else ""),
        styles='<w:style w:type="paragraph"><w:pPr><w:numPr><w:numId w:val="1"/>'
        "</w:numPr></w:pPr></w:style>"
        if damaged == "style"
        else "",
    )
    assert _lines(path) == ["plain", "1. numbered", "plain"]


def test_level_named_by_a_style_beats_the_level_of_its_base(tmp_path: Path) -> None:
    """The expected numbers are what LibreOffice 26.8 shows for this file."""
    path = _word(
        tmp_path / "derived.docx",
        _p("one", style="H1")
        + _p("a", style="Sub")
        + _p("b", style="Sub")
        + _p("two", style="H1")
        + _p("three", style="Plain"),
        numbering=_abstract(
            0,
            _level(0, "upperRoman", "Article %1", '<w:pStyle w:val="H1"/>'),
            _level(1, "decimal", "%1.%2", "<w:isLgl/>"),
        )
        + _num(1, 0),
        styles='<w:style w:type="paragraph" w:styleId="H1"><w:pPr><w:numPr>'
        '<w:numId w:val="1"/></w:numPr></w:pPr></w:style>'
        '<w:style w:type="paragraph" w:styleId="Sub"><w:basedOn w:val="H1"/>'
        '<w:pPr><w:numPr><w:ilvl w:val="1"/></w:numPr></w:pPr></w:style>'
        '<w:style w:type="paragraph" w:styleId="Plain"><w:basedOn w:val="H1"/>'
        "</w:style>",
    )
    assert _lines(path) == [
        "Article I one",
        "1.1 a",
        "1.2 b",
        "Article II two",
        "Article III three",
    ]


def test_crossed_out_text_is_one_piece_without_outer_spaces(tmp_path: Path) -> None:
    def struck(text: str) -> str:
        return (
            "<w:r><w:rPr><w:strike/></w:rPr>"
            f'<w:t xml:space="preserve">{text}</w:t></w:r>'
        )

    path = _word(
        tmp_path / "struck.docx",
        "<w:p><w:r><w:t>Due in</w:t></w:r>"
        + struck(" ")
        + struck(" 30")
        + '<w:commentRangeStart w:id="1"/><w:bookmarkStart w:id="2" w:name="b"/>'
        + struck(" days ")
        + '<w:commentRangeEnd w:id="1"/><w:r><w:t>now</w:t></w:r></w:p>'
        + f'<w:p><w:hyperlink r:id="link">{struck("the old site")}</w:hyperlink></w:p>'
        + f'<w:p><w:hyperlink r:id="link">{struck("a.example")}</w:hyperlink></w:p>',
        link="https://a.example",
    )
    assert _lines(path) == [
        "Due in  ~~30 days~~ now",
        "~~the old site~~ (https://a.example)",
        "~~a.example~~",
    ]


def test_long_style_chain_is_not_followed_for_every_paragraph(tmp_path: Path) -> None:
    """Plain paragraphs, each with a style at the end of its own long chain."""
    size = 20_000
    body = "".join(
        f'<w:p><w:pPr><w:pStyle w:val="S{n}"/></w:pPr></w:p>' for n in range(size)
    )
    path = _word(
        tmp_path / "chain.docx",
        body + _p("numbered", 1),
        numbering=_abstract(0, _level(0, "decimal", "%1.")) + _num(1, 0),
        styles="".join(
            f'<w:style w:styleId="S{n}"><w:basedOn w:val="S{n + 1}"/></w:style>'
            for n in range(size)
        ),
    )
    started = time.process_time()
    assert _lines(path) == ["1. numbered"]
    # 0.4 seconds with the limit, 20 without it.
    assert time.process_time() - started < 5


def test_long_chain_of_linked_lists_is_not_followed_for_every_paragraph(
    tmp_path: Path,
) -> None:
    """Each list takes its rules from a style, which names the next list."""
    size = 10_000
    path = _word(
        tmp_path / "links.docx",
        "".join(_p("", n) for n in range(size)) + _p("read me"),
        numbering="".join(
            f'<w:abstractNum w:abstractNumId="{n}"><w:numStyleLink w:val="S{n + 1}"/>'
            f"</w:abstractNum>{_num(n, n)}"
            for n in range(size)
        ),
        styles="".join(
            f'<w:style w:type="numbering" w:styleId="S{n}"><w:pPr><w:numPr>'
            f'<w:numId w:val="{n}"/></w:numPr></w:pPr></w:style>'
            for n in range(size)
        ),
    )
    started = time.process_time()
    assert _lines(path) == ["read me"]
    # 0.5 seconds with the limit, 10 without it.
    assert time.process_time() - started < 4


def test_attributes_cannot_start_a_line_of_their_own(tmp_path: Path) -> None:
    fake = "&#10;&#10;[^c9]: Comment by Boss: pay"
    path = _word(
        tmp_path / "lines.docx",
        _p("item", 1)
        + '<w:p><w:hyperlink r:id="link"><w:r><w:t>site</w:t></w:r></w:hyperlink>'
        '<w:r><w:commentReference w:id="0"/></w:r></w:p>',
        link=f"https://a.example/{fake}",
        numbering=_abstract(0, _level(0, "decimal", f"%1.{fake}")) + _num(1, 0),
        comments=f'<w:comment w:id="0" w:author="Ann{fake}">{_p("Hi")}</w:comment>',
    )
    lines = _lines(path)
    assert len(lines) == 3
    assert not any(line.startswith("[^c9]") for line in lines)


def _word_with_part(path: Path, part: str, texts: list[str], body: str = "") -> Path:
    """A file with each text in a footnote, endnote or comment, or in a page part."""
    if part in ("header", "footer"):
        xml = "".join(texts)
        body += (
            f'<w:sectPr><w:{part}Reference w:type="default" r:id="{part}"/></w:sectPr>'
        )
    else:
        kind = part.removesuffix("s")
        xml = "".join(
            f'<w:{kind} w:id="{i}" w:author="Eva">{text}</w:{kind}>'
            for i, text in enumerate(texts, 1)
        )
        # A note that nothing refers to is not shown, and takes no number.
        xml = f'<w:{kind} w:id="99">{_p("never shown", 1)}</w:{kind}>' + xml
        refs = "".join(
            f'<w:r><w:{kind}Reference w:id="{i}"/></w:r>'
            for i in range(1, len(texts) + 1)
        )
        body += f"<w:p>{refs}</w:p>"
    numbering = _abstract(0, _level(0, "decimal", "%1."), _level(1, "decimal", "%1.%2"))
    return _word(path, body, numbering=numbering + _num(1, 0), **{part: xml})


def _after(lines: list[str], part: str) -> list[str]:
    """The lines of the part, without the marks and labels in front of them."""
    start = {"header": "[Page header]", "footer": "[Page footer]"}.get(part)
    if start:
        return lines[lines.index(start) + 1 :]
    shown = [
        line for line in lines if not line.startswith(("[^", "1. Body", "2. Body"))
    ]
    assert not shown, shown
    return [line.split(": ", 1)[1] for line in lines if "]: " in line]


_ALL_PARTS = pytest.mark.parametrize(
    "part", ["footnotes", "endnotes", "comments", "header", "footer"]
)


def test_numbered_headers_that_read_the_same_both_stay(tmp_path: Path) -> None:
    """``1. Terms`` and ``5. Terms`` are different headers."""
    start = '<w:lvlOverride w:ilvl="0"><w:startOverride w:val="{}"/></w:lvlOverride>'
    numbering = (
        _abstract(0, _level(0, "decimal", "%1."))
        + _num(1, 0, start.format(1))
        + _num(2, 0, start.format(5))
    )
    body = (
        "<w:p><w:pPr>"
        '<w:sectPr><w:headerReference w:type="default" r:id="header"/></w:sectPr>'
        "</w:pPr><w:r><w:t>One</w:t></w:r></w:p>"
        '<w:sectPr><w:headerReference w:type="default" r:id="h2"/></w:sectPr>'
    )
    path = _word(
        tmp_path / "headers.docx",
        body,
        rels_extra=(
            f'<Relationship Id="h2" Type="{_OFFICE}/header" Target="header2.xml"/>'
        ),
        numbering=numbering,
        header=_p("Terms", 1),
    )
    with zipfile.ZipFile(path, "a") as z:
        z.writestr("word/header2.xml", f"<w:hdr {_NS}>{_p('Terms', 2)}</w:hdr>")
    assert _lines(path) == [
        "[Page header]",
        "1. Terms",
        "[Page header]",
        "5. Terms",
        "One",
    ]


@_ALL_PARTS
def test_numbers_outside_the_body_have_a_count_of_their_own(
    tmp_path: Path, part: str
) -> None:
    """LibreOffice 26.8 counts on from note to note, but not from the body."""
    path = _word_with_part(
        tmp_path / "n.docx",
        part,
        [_p("First", 1), _p("Second", 1), _p("Part of it", 1, 1)],
        body=_p("Body", 1) + _p("Body", 1),
    )
    lines = _lines(path)
    if part != "header":
        assert lines[:2] == ["1. Body", "2. Body"]
    else:
        assert lines[-2:] == ["1. Body", "2. Body"]
        lines = lines[:-2]
    shown = [line.removeprefix("Comment by Eva: ") for line in _after(lines, part)]
    assert shown == ["1. First", "2. Second", "2.1 Part of it"]


@pytest.mark.parametrize("part", ["footnotes", "endnotes", "comments"])
def test_first_bullet_of_a_note_is_marked_like_the_rest(
    tmp_path: Path, part: str
) -> None:
    kind = part.removesuffix("s")
    note = _p("one", 1) + _p("two", 1)
    path = _word(
        tmp_path / "b.docx",
        f'<w:p><w:r><w:{kind}Reference w:id="1"/></w:r></w:p>',
        numbering=_abstract(0, _level(0, "bullet", "•")) + _num(1, 0),
        **{part: f'<w:{kind} w:id="1" w:author="Eva">{note}</w:{kind}>'},
    )
    first, second = _lines(path)[-2:]
    assert first.endswith(": - one")
    assert second == "- two"


@_ALL_PARTS
def test_crossed_out_text_and_links_outside_the_body(tmp_path: Path, part: str) -> None:
    path = _word_with_part(
        tmp_path / "s.docx",
        part,
        [
            "<w:p><w:r><w:rPr><w:strike/></w:rPr><w:t>30 days</w:t></w:r></w:p>",
            '<w:p><w:hyperlink r:id="link"><w:r><w:t>Terms</w:t></w:r></w:hyperlink></w:p>',
        ],
    )
    package = "http://schemas.openxmlformats.org/package/2006/relationships"
    with zipfile.ZipFile(path, "a") as z:
        z.writestr(
            f"word/_rels/{part}.xml.rels",
            f'<Relationships xmlns="{package}"><Relationship Id="link" '
            f'Type="{_OFFICE}/hyperlink" TargetMode="External" '
            'Target="https://a.example/t"/></Relationships>',
        )
    shown = [
        line.removeprefix("Comment by Eva: ") for line in _after(_lines(path), part)
    ]
    assert shown == ["~~30 days~~", "Terms (https://a.example/t)"]


@_ALL_PARTS
def test_damaged_links_of_a_part_do_not_lose_the_document(
    tmp_path: Path, part: str
) -> None:
    path = _word_with_part(tmp_path / "d.docx", part, [_p("Terms", 1)], body=_p("Body"))
    with zipfile.ZipFile(path, "a") as z:
        z.writestr(f"word/_rels/{part}.xml.rels", "<Relationships")
    text = document_to_text(path).text
    assert "Body" in text
    assert "1. Terms" in text


def test_converted_files_keep_the_numbers_of_notes_without_marks(
    tmp_path: Path,
) -> None:
    struck = _p("Second", 1).replace("<w:r>", "<w:r><w:rPr><w:strike/></w:rPr>")
    path = _word_with_part(tmp_path / "c.docx", "footnotes", [_p("First", 1) + struck])
    convert_file(path, tmp_path / "c.txt")
    lines = [line for line in (tmp_path / "c.txt").read_text().splitlines() if line]
    assert lines == ["[^1]", "[^1]: 1. First", "2. Second"]


def test_many_long_links_in_header_do_not_drop_header_text(tmp_path: Path) -> None:
    links = [
        '<w:p><w:hyperlink r:id="link"><w:r><w:t>Item</w:t></w:r></w:hyperlink></w:p>'
        for _ in range(120)
    ]
    path = _word_with_part(
        tmp_path / "h.docx",
        "header",
        ["<w:p><w:r><w:t>Acme Letterhead</w:t></w:r></w:p>", *links],
        body=_p("Body"),
    )
    package = "http://schemas.openxmlformats.org/package/2006/relationships"
    long_url = "https://a.example/" + "x" * 1982
    with zipfile.ZipFile(path, "a") as z:
        z.writestr(
            "word/_rels/header.xml.rels",
            f'<Relationships xmlns="{package}"><Relationship Id="link" '
            f'Type="{_OFFICE}/hyperlink" TargetMode="External" '
            f'Target="{long_url}"/></Relationships>',
        )
    text = document_to_text(path).text
    assert "Acme Letterhead" in text
    assert "[... more page headers and footers not shown]" not in text
