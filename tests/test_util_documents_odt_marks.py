"""What LibreOffice draws or keeps beside the text of an .odt file."""

import zipfile
from pathlib import Path

import pytest

from gptme.util.documents import document_to_text

_ODF = "urn:oasis:names:tc:opendocument:xmlns"
_NS = (
    f'xmlns:office="{_ODF}:office:1.0" xmlns:text="{_ODF}:text:1.0" '
    f'xmlns:style="{_ODF}:style:1.0" xmlns:table="{_ODF}:table:1.0" '
    f'xmlns:fo="{_ODF}:xsl-fo-compatible:1.0" '
    'xmlns:xlink="http://www.w3.org/1999/xlink" '
    'xmlns:dc="http://purl.org/dc/elements/1.1/" '
    'xmlns:loext="urn:org:documentfoundation:names:experimental:office:xmlns:loext:1.0"'
)


def _lines(
    tmp_path: Path, body: str, styles: str = "", shared: str = "", kind: str = "text"
) -> list[str]:
    path = tmp_path / {"text": "a.odt", "spreadsheet": "a.ods"}.get(kind, "a.odp")
    with zipfile.ZipFile(path, "w") as z:
        z.writestr(
            "content.xml",
            f"<office:document-content {_NS}><office:automatic-styles>{styles}"
            f"</office:automatic-styles><office:body><office:{kind}>{body}</office:{kind}>"
            "</office:body></office:document-content>",
        )
        z.writestr(
            "styles.xml",
            f"<office:document-styles {_NS}>{shared}</office:document-styles>",
        )
    return [line for line in document_to_text(path).text.splitlines() if line]


def _level(n: int, fmt: str, more: str = "", kind: str = "list-level") -> str:
    return (
        f"<text:{kind}-style{'-number' if kind == 'list-level' else ''} "
        f'text:level="{n}" style:num-format="{fmt}" {more}/>'
    )


def _style(*levels: str, name: str = "L") -> str:
    return f'<text:list-style style:name="{name}">{"".join(levels)}</text:list-style>'


def _list(*items: str, more: str = 'text:style-name="L"') -> str:
    """Each item is the text of a paragraph, or the XML of what the item holds."""
    inner = "".join(
        f"<text:list-item>{i if i.startswith('<') else f'<text:p>{i}</text:p>'}"
        "</text:list-item>"
        for i in items
    )
    return f"<text:list {more}>{inner}</text:list>"


_CLAUSES = _style(
    _level(1, "1", 'style:num-suffix="."'),
    _level(2, "1", 'text:display-levels="2"'),
    _level(3, "a", 'style:num-prefix="(" style:num-suffix=")"'),
)


def test_clauses_of_a_contract_have_their_numbers(tmp_path: Path) -> None:
    deep = _list("Small", more="")
    seller = "<text:p>Seller</text:p><text:p>and heirs</text:p>"
    sub = _list(seller, f"<text:p>Buyer</text:p>{deep}", more="")
    body = _list(f"<text:p>Parties</text:p>{sub}", "Price", "")
    assert _lines(tmp_path, body, _CLAUSES) == [
        "1. Parties",
        "1.1 Seller",
        "and heirs",  # only the first paragraph of an item has the number
        "1.2 Buyer",
        "(a) Small",
        "2. Price",
    ]


@pytest.mark.parametrize(
    "again",
    ['text:continue-list="sub"', 'text:continue-numbering="true"'],
)
def test_nested_list_continues_after_the_outer_item_moves_on(
    tmp_path: Path, again: str
) -> None:
    """The next outer item drops deeper counts. A nested list that continues must not."""
    levels = _style(
        _level(1, "1", 'style:num-suffix="."'),
        _level(2, "1", 'style:num-suffix="."'),
    )
    first = _list("a", "b", more='xml:id="sub"')
    body = _list(
        f"<text:p>outer one</text:p>{first}",
        f"<text:p>outer two</text:p>{_list('c', more=again)}",
    )
    assert _lines(tmp_path, body, levels) == [
        "1. outer one",
        "1. a",
        "2. b",
        "2. outer two",
        "3. c",
    ]


def test_continued_nested_list_uses_the_current_outer_number(
    tmp_path: Path,
) -> None:
    """The child count continues. The enclosing clause number is the current one."""
    levels = _style(
        _level(1, "1", 'style:num-suffix="."'),
        _level(2, "1", 'text:display-levels="2"'),
    )
    first = _list("a", "b", more='xml:id="sub"')
    again = _list("c", more='text:continue-list="sub"')
    body = _list(
        f"<text:p>outer one</text:p>{first}",
        f"<text:p>outer two</text:p>{again}",
    )
    assert _lines(tmp_path, body, levels) == [
        "1. outer one",
        "1.1 a",
        "1.2 b",
        "2. outer two",
        "2.3 c",
    ]


def test_nested_list_uses_the_paragraphs_inherited_list_style(
    tmp_path: Path,
) -> None:
    styles = (
        '<style:style style:name="Base" style:family="paragraph" '
        'style:list-style-name="L"/>'
        '<style:style style:name="Derived" style:family="paragraph" '
        'style:parent-style-name="Base"/>'
        + _style(
            _level(1, "1", 'style:num-suffix="."'),
            _level(2, "1", 'text:display-levels="2"'),
        )
    )
    inner = _list("Child", more="")
    item = f'<text:p text:style-name="Derived">Outer</text:p>{inner}'
    assert _lines(tmp_path, _list(item, more=""), styles) == ["1. Outer", "1.1 Child"]


def test_a_nested_list_does_not_take_the_outers_count(tmp_path: Path) -> None:
    sub = _list("inner", more="")
    body = _list(f"<text:p>a</text:p>{sub}", "b") + _list(
        "c", more='text:style-name="L" text:continue-numbering="true"'
    )
    assert _lines(tmp_path, body, _CLAUSES) == ["1. a", "1.1 inner", "2. b", "3. c"]


def test_paragraph_style_keeps_the_list_style_it_builds_on(tmp_path: Path) -> None:
    def styles(derived: str) -> str:
        return (
            '<style:style style:name="Base" style:family="paragraph" '
            'style:list-style-name="L"/>'
            '<style:style style:name="Derived" style:family="paragraph" '
            f'style:parent-style-name="Base" {derived}/>'
            + _style(_level(1, "1", 'style:num-suffix="."'))
            + _style(_level(1, "a", 'style:num-suffix=")"'), name="M")
        )

    item = '<text:p text:style-name="Derived">{}</text:p>'
    body = _list(item.format("Terms"), item.format("Pay"), more="")
    assert _lines(tmp_path, body, styles("")) == ["1. Terms", "2. Pay"]
    assert _lines(tmp_path, body, styles('style:list-style-name="M"')) == [
        "a) Terms",
        "b) Pay",
    ]
    mixed = (
        styles("") + '<style:style style:name="Other" style:family="paragraph" '
        'style:list-style-name="M"/>'
    )
    items = _list(
        '<text:p text:style-name="Derived">One</text:p>',
        '<text:p text:style-name="Other">Two</text:p>',
        more="",
    )
    # One list has one count. The second item keeps its own letter format.
    assert _lines(tmp_path, items, mixed) == ["1. One", "b) Two"]


def test_lists_count_on_or_start_again(tmp_path: Path) -> None:
    first = 'xml:id="one" text:style-name="L"'
    body = (
        _list("a", "b", more=first)
        + "<text:p>between</text:p>"
        + _list("c", more='text:style-name="L" text:continue-numbering="true"')
        + _list("new")
        + _list("d", more='text:style-name="L" text:continue-list="one"')
        + _list("e").replace(
            "<text:list-item>", '<text:list-item text:start-value="9">'
        )
        + _list("f", more='text:style-name="L" text:continue-list="gone"')
    )
    assert _lines(tmp_path, body, _CLAUSES) == [
        *("1. a", "2. b", "between", "3. c", "1. new", "4. d", "9. e", "1. f"),
    ]


@pytest.mark.parametrize(
    ("level", "shown"),
    [
        (_level(1, "a", 'text:start-value="27"'), "aa x"),
        (_level(1, "a", 'text:start-value="28"'), "ab x"),
        (_level(1, "a", 'text:start-value="28" style:num-letter-sync="true"'), "bb x"),
        (_level(1, "I", 'text:start-value="4" style:num-suffix="."'), "IV. x"),
        (_level(1, "1", 'loext:num-list-format="Art. %1%:"'), "Art. 1: x"),
        (_level(1, ""), "x"),
        (_level(1, "1", 'text:start-value="-5"'), "1 x"),
        (
            '<text:list-level-style-bullet text:level="1" text:bullet-char="•"/>',
            "- x",
        ),
    ],
)
def test_number_formats(tmp_path: Path, level: str, shown: str) -> None:
    assert _lines(tmp_path, _list("x"), _style(level)) == [shown]


def test_headings_count_by_the_outline(tmp_path: Path) -> None:
    def heading(text: str, level: int, more: str = "") -> str:
        return f'<text:h text:outline-level="{level}" {more}>{text}</text:h>'

    outline = "".join(
        _level(n, "1", f'text:display-levels="{n}"', "outline-level") for n in (1, 2)
    )
    body = (
        heading("Scope", 1)
        + heading("Price", 1)
        + _list("item")
        + heading("Discount", 2)
        + heading("Annex", 1, 'text:is-list-header="true"')
        + heading("Later", 1, 'text:restart-numbering="true" text:start-value="7"')
    )
    shared = f'<text:outline-style style:name="Outline">{outline}</text:outline-style>'
    assert _lines(tmp_path, body, _CLAUSES, shared) == [
        *(
            "# 1 Scope",
            "# 2 Price",
            "1. item",
            "## 2.1 Discount",
            "# Annex",
            "# 7 Later",
        ),
    ]


def test_list_in_a_cell_and_a_note(tmp_path: Path) -> None:
    """The items ran together: "firstsecond"."""
    note = (
        '<text:p>See<text:note text:note-class="footnote"><text:note-body>'
        f"{_list('first', 'second')}</text:note-body></text:note></text:p>"
    )
    cell = f"<table:table-cell>{_list('tea', 'milk')}</table:table-cell>"
    table = f"<table:table><table:table-row>{cell}</table:table-row></table:table>"
    lines = _lines(tmp_path, note + table, _CLAUSES)
    assert lines[0] == "See[^1]"
    assert "| 1. tea 2. milk |" in lines
    assert lines[-2:] == ["[^1]: 1. first", "2. second"]


@pytest.mark.parametrize("kind", ["footnote", "endnote", "comment"])
@pytest.mark.parametrize("continuation", ["continue-numbering", "continue-list"])
@pytest.mark.parametrize("inner_continues", [False, True])
def test_note_lists_do_not_change_body_continuation(
    tmp_path: Path, kind: str, continuation: str, inner_continues: bool
) -> None:
    more = 'text:style-name="L"'
    if inner_continues:
        more += ' text:continue-numbering="true"'
    inner = _list("inside", more=more)
    if kind == "comment":
        note = f"<office:annotation>{inner}</office:annotation>"
    else:
        note = (
            f'<text:note text:note-class="{kind}"><text:note-body>'
            f"{inner}</text:note-body></text:note>"
        )
    value = "true" if continuation == "continue-numbering" else "body"
    body = _list(
        "a", f"<text:p>b{note}</text:p>", more='text:style-name="L" xml:id="body"'
    ) + _list("c", more=f'text:style-name="L" text:{continuation}="{value}"')
    lines = _lines(tmp_path, body, _CLAUSES)
    marker = {"footnote": "1", "endnote": "e1", "comment": "c1"}[kind]
    assert lines[:3] == ["1. a", f"2. b[^{marker}]", "3. c"]
    assert lines[-1].endswith(": 1. inside")


def test_numbers_in_page_headers_are_their_own(tmp_path: Path) -> None:
    shared = (
        f"<office:automatic-styles>{_CLAUSES}</office:automatic-styles>"
        '<style:master-page style:name="Standard"><style:header>'
        f"{_list('Tea AB', 'Lund')}</style:header></style:master-page>"
    )
    lines = _lines(tmp_path, _list("Offer"), _CLAUSES, shared)
    assert lines == ["[Page header]", "1. Tea AB", "2. Lund", "1. Offer"]


def test_page_headers_have_their_own_styles(tmp_path: Path) -> None:
    """Both files may use a name for an automatic style of their own."""

    def styles(line: str, fmt: str) -> str:
        return (
            '<style:style style:name="T1" style:family="text"><style:text-properties '
            f'style:text-line-through-style="{line}"/></style:style>'
            + _style(_level(1, fmt, 'style:num-suffix="."'))
        )

    text = '<text:p><text:span text:style-name="T1">{}</text:span></text:p>'
    shared = (
        f"<office:automatic-styles>{styles('none', 'A')}</office:automatic-styles>"
        '<style:master-page style:name="Standard"><style:header>'
        f"{_list(text.format('Tea AB'))}</style:header></style:master-page>"
    )
    body = _list(text.format("30 days"))
    lines = _lines(tmp_path, body, styles("solid", "1"), shared)
    assert lines == ["[Page header]", "A. Tea AB", "1. ~~30 days~~"]


def test_number_that_is_saved_as_text_is_not_doubled(tmp_path: Path) -> None:
    item = "<text:p><text:number>7)</text:number>Terms</text:p>"
    assert _lines(tmp_path, _list(item), _CLAUSES) == ["7) Terms"]


def test_saved_number_beside_the_paragraph_is_not_repeated(tmp_path: Path) -> None:
    """The saved number stands in the item, beside the paragraph, in a note and a cell."""
    item = "<text:number>7)</text:number><text:p>Terms</text:p>"
    note = (
        '<text:p>See<text:note text:note-class="footnote"><text:note-body>'
        f"{_list(item)}</text:note-body></text:note></text:p>"
    )
    cell = f"<table:table-cell>{_list(item)}</table:table-cell>"
    table = f"<table:table><table:table-row>{cell}</table:table-row></table:table>"
    lines = _lines(tmp_path, note + table, _CLAUSES)
    assert lines[0] == "See[^1]"
    assert "| 7) Terms |" in lines
    assert lines[-1] == "[^1]: 7) Terms"


def test_interleaved_paragraph_list_styles_each_continue_their_own(
    tmp_path: Path,
) -> None:
    styles = (
        '<style:style style:name="PL" style:family="paragraph" '
        'style:list-style-name="L"/>'
        '<style:style style:name="PM" style:family="paragraph" '
        'style:list-style-name="M"/>'
        + _style(_level(1, "1", 'style:num-suffix="."'))
        + _style(_level(1, "1", 'style:num-suffix="."'), name="M")
    )

    def item(style: str, text: str) -> str:
        return f'<text:p text:style-name="{style}">{text}</text:p>'

    body = (
        _list(item("PL", "a"), item("PL", "b"), more="")
        + _list(item("PM", "x"), more="")
        + _list(
            item("PL", "c"),
            more='text:style-name="L" text:continue-numbering="true"',
        )
    )
    assert _lines(tmp_path, body, styles) == ["1. a", "2. b", "1. x", "3. c"]


def test_paragraph_list_style_is_what_a_later_list_continues(tmp_path: Path) -> None:
    styles = (
        '<style:style style:name="P" style:family="paragraph" '
        'style:list-style-name="L"/>' + _style(_level(1, "1", 'style:num-suffix="."'))
    )
    item = '<text:p text:style-name="P">{}</text:p>'
    body = _list(item.format("First"), more="") + _list(
        item.format("Second"),
        more='text:style-name="L" text:continue-numbering="true"',
    )
    assert _lines(tmp_path, body, styles) == ["1. First", "2. Second"]


_STRUCK = (
    '<style:style style:name="S" style:family="text"><style:text-properties '
    'style:text-line-through-style="solid" style:text-line-through-type="single"/>'
    '</style:style><style:style style:name="Bold" style:family="text"/>'
    '<style:style style:name="Kept" style:family="text"><style:text-properties '
    'style:text-line-through-style="none"/></style:style>'
    '<style:style style:name="Old" style:family="paragraph"><style:text-properties '
    'style:text-line-through-style="solid"/></style:style>'
    '<style:style style:name="Older" style:family="paragraph" '
    'style:parent-style-name="Old"/>'
    '<style:style style:name="NoLine" style:family="text"><style:text-properties '
    'style:text-line-through-type="single" style:text-line-through-style="none"/>'
    "</style:style>"
)


@pytest.mark.parametrize(
    ("paragraph", "shown"),
    [
        (
            '<text:p>Due in <text:span text:style-name="S"> 30 </text:span>'
            '<text:span text:style-name="S">days</text:span> 14 days</text:p>',
            "Due in  ~~30 days~~ 14 days",
        ),
        (
            '<text:p><text:span text:style-name="S">a<text:span text:style-name="Bold">'
            'b</text:span>c<text:span text:style-name="Kept">d</text:span></text:span>'
            "</text:p>",
            "~~abc~~d",
        ),
        ('<text:p text:style-name="Older">Void</text:p>', "~~Void~~"),
        ('<text:p>a<text:span text:style-name="S"> </text:span>b</text:p>', "a b"),
        (
            '<text:p><text:a text:style-name="S" xlink:href="https://example.com">'
            "old terms</text:a></text:p>",
            "~~old terms~~ (https://example.com)",
        ),
        (
            '<text:p><text:span text:style-name="NoLine">Kept</text:span></text:p>',
            "Kept",
        ),
        # The address of a link inside crossed-out text is where it leads, not
        # something that was deleted.
        (
            '<text:p text:style-name="Old">See <text:a xlink:href="https://x.example/t">'
            "terms</text:a> now</text:p>",
            "~~See terms~~ (https://x.example/t) ~~now~~",
        ),
        (
            '<text:p><text:span text:style-name="S">See <text:a '
            'xlink:href="https://x.example/t">terms</text:a> now</text:span></text:p>',
            "~~See terms~~ (https://x.example/t) ~~now~~",
        ),
        (
            '<text:p text:style-name="Old">See <text:a xlink:href="#Price">terms</text:a>'
            " now</text:p>",
            "~~See terms now~~",
        ),
    ],
)
def test_crossed_out_text_is_marked(tmp_path: Path, paragraph: str, shown: str) -> None:
    assert _lines(tmp_path, paragraph, _STRUCK) == [shown]


@pytest.mark.parametrize(
    ("href", "label", "shown"),
    [
        ("https://a.example/t", "the terms", "the terms (https://a.example/t)"),
        ("https://a.example/t", "a.example/t", "a.example/t"),
        ("mailto:eva@a.example", "Eva", "Eva (mailto:eva@a.example)"),
        ("#Price|outline", "Price", "Price"),
        ("../other.odt", "Annex", "Annex"),
        (
            "https://a.example/x&#10;[Page footer]",
            "x",
            "x (https://a.example/x [Page footer])",
        ),
    ],
)
def test_links_show_where_they_lead(
    tmp_path: Path, href: str, label: str, shown: str
) -> None:
    link = f'<text:a xlink:href="{href}"><text:span>{label}</text:span></text:a>'
    assert _lines(tmp_path, f"<text:p>{link}.</text:p>") == [f"{shown}."]


def test_comments_are_read(tmp_path: Path) -> None:
    def comment(name: str, text: str, more: str = "") -> str:
        return (
            f"<office:annotation {name} {more}><dc:creator>Eva</dc:creator>"
            f"<dc:date>2027-01-01</dc:date>{text}</office:annotation>"
        )

    ranged = comment('office:name="c"', "<text:p>Too</text:p><text:p>high</text:p>")
    done = comment("", "<text:p>Typo</text:p>", 'loext:resolved="true"')
    body = (
        f'<text:p>{ranged}Fee 500<office:annotation-end office:name="c"/> SEK</text:p>'
        f"<text:p>Due{done} now</text:p>"
    )
    assert _lines(tmp_path, body) == [
        "Fee 500[^c1] SEK",
        "Due[^c2] now",
        "[^c1]: Comment by Eva: Too",
        "high",
        "[^c2]: Comment by Eva (resolved): Typo",
    ]


def _said(text: str) -> str:
    return (
        "<office:annotation><dc:creator>Eva</dc:creator><dc:date>2027-01-01</dc:date>"
        f"<text:p>{text}</text:p></office:annotation>"
    )


def test_comments_in_page_headers_and_footers_are_read(tmp_path: Path) -> None:
    """Numbered in reading order: the header, the body, then the footer."""
    shared = (
        '<style:master-page style:name="Standard">'
        f"<style:header><text:p>Tea AB{_said('Check this address')}, Lund</text:p>"
        "</style:header><style:footer><text:p>"
        f"- <text:page-number>1</text:page-number> -{_said('Use roman')}"
        "</text:p></style:footer></style:master-page>"
    )
    body = f"<text:p>Fee 500{_said('Too high')}</text:p>"
    assert _lines(tmp_path, body, shared=shared) == [
        "[Page header]",
        "Tea AB[^c1], Lund",
        "Fee 500[^c2]",
        "[^c1]: Comment by Eva: Check this address",
        "[^c2]: Comment by Eva: Too high",
        # A lone page number is left out, but not one that was commented on.
        "[^c3]: Comment by Eva: Use roman",
        "[Page footer]",
        "- 1 -[^c3]",
    ]


def test_comment_on_a_repeated_page_header_is_read(tmp_path: Path) -> None:
    """The same header on a second page style is shown again for its comment."""
    styles = (
        '<style:style style:name="P2" style:family="paragraph" '
        'style:master-page-name="Second"/>'
    )

    def master(name: str, more: str = "") -> str:
        return (
            f'<style:master-page style:name="{name}"><style:header>'
            f"<text:p>Tea AB{more}</text:p></style:header></style:master-page>"
        )

    shared = master("Standard") + master("Second", _said("Old name"))
    body = '<text:p>One</text:p><text:p text:style-name="P2">Two</text:p>'
    assert _lines(tmp_path, body, styles, shared) == [
        "[Page header]",
        "Tea AB",
        "[Page header]",
        "Tea AB[^c1]",
        "One",
        "Two",
        "[^c1]: Comment by Eva: Old name",
    ]


def test_endless_addresses_leave_room_for_the_text(tmp_path: Path) -> None:
    link = f'<text:a xlink:href="https://a.example/{"y" * 3000}">t</text:a>'
    lines = _lines(tmp_path, f"<text:p>{link * 1500}</text:p><text:p>Total 5</text:p>")
    assert lines[0].count("t (https") > 100
    assert lines[1] == "Total 5"


_COMMENT = (
    "<office:annotation><dc:creator>Eva</dc:creator><dc:date>2027-01-01</dc:date>"
    "<text:p>Too high</text:p><text:p>Ask Bo</text:p></office:annotation>"
)


def test_comments_of_a_sheet_name_their_cell(tmp_path: Path) -> None:
    def cell(text: str, more: str = "", repeat: int = 1) -> str:
        columns = f'table:number-columns-repeated="{repeat}"'
        text = f"<text:p>{text}</text:p>" if text else ""
        return f"<table:table-cell {columns}>{more}{text}</table:table-cell>"

    def row(*cells: str, repeat: int = 1) -> str:
        rows = f'table:number-rows-repeated="{repeat}"'
        return f"<table:table-row {rows}>{''.join(cells)}</table:table-row>"

    table = (
        row(cell("Item"), cell("Cost"))
        + row(cell(""), repeat=3)
        + row(cell("", repeat=27), cell("500", _COMMENT))
        + row(cell("", _COMMENT))
    )
    body = f'<table:table table:name="Budget">{table}</table:table>'
    lines = _lines(tmp_path, body, kind="spreadsheet")
    assert lines[-5:] == [
        *("[Comments]", "AB5 (500): Eva: Too high", "Ask Bo"),
        *("A6: Eva: Too high", "Ask Bo"),
    ]


def test_sheet_comment_after_empty_repeated_rows_keeps_its_row(
    tmp_path: Path,
) -> None:
    """An empty repeated row is not drawn, and it still moves the next comment."""
    skipped = (
        '<table:table-row table:number-rows-repeated="1048574">'
        "<table:table-cell/></table:table-row>"
    )
    commented = (
        "<table:table-row><table:table-cell>"
        f"<text:p>Fee</text:p>{_COMMENT}</table:table-cell></table:table-row>"
    )
    body = f'<table:table table:name="Budget">{skipped}{commented}</table:table>'
    lines = _lines(tmp_path, body, kind="spreadsheet")
    assert "A1048575 (Fee): Eva: Too high" in lines


@pytest.mark.parametrize(
    "value",
    [
        "<text:p>Too</text:p><text:p>high</text:p>",
        "<text:p>Too<text:line-break/>high</text:p>",
        _list("Too", "high"),
    ],
)
def test_sheet_comment_cell_label_stays_on_one_line(tmp_path: Path, value: str) -> None:
    body = (
        '<table:table table:name="Budget"><table:table-row><table:table-cell>'
        f"{value}{_COMMENT}</table:table-cell></table:table-row></table:table>"
    )
    lines = _lines(tmp_path, body, kind="spreadsheet")
    assert lines[lines.index("[Comments]") + 1 :] == [
        "A1 (Too high): Eva: Too high",
        "Ask Bo",
    ]


def test_comment_on_a_slide_is_not_text_of_the_slide(tmp_path: Path) -> None:
    draw = 'xmlns:draw="urn:oasis:names:tc:opendocument:xmlns:drawing:1.0"'
    body = f"<draw:page {draw}>{_COMMENT}<text:p>Results</text:p></draw:page>"
    assert _lines(tmp_path, body, kind="presentation") == [
        *("--- Slide 1 ---", "Results", "[Comments]", "Eva: Too high", "Ask Bo"),
    ]


def test_comment_inside_footnote_is_kept(tmp_path: Path) -> None:
    note = (
        '<text:note text:note-class="footnote">'
        "<text:note-citation>1</text:note-citation>"
        "<text:note-body><text:p>Net"
        "<office:annotation><dc:creator>Eva</dc:creator>"
        "<text:p>Check VAT</text:p></office:annotation>"
        "</text:p></text:note-body></text:note>"
    )
    body = f"<text:p>Fee{note}</text:p>"
    assert _lines(tmp_path, body) == [
        "Fee[^1]",
        "[^1]: Net[^c1]",
        "[^c1]: Comment by Eva: Check VAT",
    ]


def test_struck_paragraph_does_not_split_around_self_showing_link(
    tmp_path: Path,
) -> None:
    body = (
        '<text:p text:style-name="Old">See '
        '<text:a xlink:href="https://a.example/t">a.example/t</text:a>'
        " now</text:p>"
    )
    assert _lines(tmp_path, body, _STRUCK) == ["~~See a.example/t now~~"]


def test_saved_sibling_number_without_list_style_keeps_space(tmp_path: Path) -> None:
    body = (
        '<text:list text:style-name="Missing"><text:list-item>'
        "<text:number>7)</text:number><text:p>Terms</text:p>"
        "</text:list-item></text:list>"
    )
    assert _lines(tmp_path, body) == ["7) Terms"]


def test_saved_sibling_number_on_empty_item_is_not_emitted(tmp_path: Path) -> None:
    body = (
        '<text:list text:style-name="Missing"><text:list-item>'
        "<text:number>7)</text:number><text:p/>"
        "</text:list-item></text:list>"
        "<text:p>After</text:p>"
    )
    assert _lines(tmp_path, body) == ["After"]


def test_many_long_links_in_odt_header_do_not_drop_header_or_footer_text(
    tmp_path: Path,
) -> None:
    url = "https://example.com/" + "a" * 2000
    links = "".join(
        f'<text:p><text:a xlink:href="{url}">Link{i}</text:a></text:p>'
        for i in range(120)
    )
    unused_links = "".join(
        f'<text:p><text:a xlink:href="{url}">Unused{i}</text:a></text:p>'
        for i in range(60)
    )
    styles = (
        "<office:master-styles>"
        '<style:master-page style:name="Unused">'
        f"<style:header>{unused_links}</style:header>"
        "</style:master-page>"
        '<style:master-page style:name="Standard">'
        f"<style:header>{links}<text:p>HeaderTail</text:p></style:header>"
        "<style:footer><text:p>FooterKeep</text:p></style:footer>"
        "</style:master-page>"
        "</office:master-styles>"
    )
    lines = _lines(tmp_path, "<text:p>Body</text:p>", shared=styles)
    assert "HeaderTail" in lines
    assert "FooterKeep" in lines
    assert "[... more page headers and footers not shown]" not in lines
