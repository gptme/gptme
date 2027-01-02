"""What LibreOffice draws or keeps beside the words of a document.

In a text document (.odt), list numbers, crossed-out text, the addresses of links and comments are not part of
the paragraphs in the file. The functions here write them into the paragraphs.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import TYPE_CHECKING, TypeAlias

from .docx_numbers import _attr, _docx_count, _local, _one_line

if TYPE_CHECKING:
    from collections.abc import Callable, Collection, Iterable, Iterator, Mapping
    from xml.etree import ElementTree as ET

_MAX_LEVEL = 10  # of a list, as in LibreOffice
_MAX_STYLE_CHAIN = 64
_FORMATS = {
    "1": "decimal",
    "a": "lowerLetter",
    "A": "upperLetter",
    "i": "lowerRoman",
    "I": "upperRoman",
    "": "none",
}


@dataclass
class _Level:
    fmt: str = "none"
    label: str = ""  # "%1%.%2%)", with the number of each level between two "%"
    start: int = 1
    sync: bool = False  # after z comes aa and then bb, not ab
    bullet: bool = False


# How far a list has counted, on each of its levels.
_Count: TypeAlias = "dict[int, int]"


def _number(el: ET.Element, name: str, default: int, cap: int = 10**6) -> int:
    value = _attr(el, name) or ""
    return min(int(value), cap) if re.fullmatch(r"[0-9]{1,9}", value) else default


def _levels(style: ET.Element) -> dict[int, _Level]:
    levels = {}
    for el in style:
        kind = _local(el.tag)
        if not kind.startswith(("list-level-style-", "outline-level-style")):
            continue
        n = _number(el, "level", 1, _MAX_LEVEL)
        level = _Level(start=_number(el, "start-value", 1))
        if kind in ("list-level-style-bullet", "list-level-style-image"):
            level.bullet = _attr(el, "bullet-char") != ""
        else:
            level.fmt = _FORMATS.get(_attr(el, "num-format") or "", "decimal")
            level.sync = _attr(el, "num-letter-sync") == "true"
            # Newer files have the whole label; older ones say how many of the levels
            # above to show as well.
            label = _attr(el, "num-list-format")
            if label is None:
                above = _number(el, "display-levels", 1, n)
                label = ".".join(f"%{i}%" for i in range(n - above + 1, n + 1))
                prefix, suffix = _attr(el, "num-prefix"), _attr(el, "num-suffix")
                label = f"{prefix or ''}{label}{suffix or ''}"
            level.label = _one_line(label[:200])
        levels[n] = level
    return levels


def _shown(n: int, level: _Level) -> str:
    if level.fmt.endswith("Letter") and not level.sync and 0 < n <= 10**6:
        text = ""
        while n:
            n, letter = divmod(n - 1, 26)
            text = chr(ord("a") + letter) + text
        return text.upper() if level.fmt == "upperLetter" else text
    return _docx_count(n, level.fmt)


def _label(n: int, levels: dict[int, _Level], count: _Count) -> str:
    level = levels[n]
    if level.fmt == "none":
        return ""

    def value(match: re.Match[str]) -> str:
        i = int(match[1])
        above = levels.get(i, _Level())
        return _shown(count.get(i, above.start), above)

    label = re.sub(r"%([0-9]{1,2})%", value, level.label)
    return label.strip()[:200]


def odt_numberer(
    *parts: ET.Element,
) -> Callable[[ET.Element], None]:
    """What counts the numbered paragraphs and headings below an element.

    Writes the number in front of each text, or "- " for a bullet. ``parts`` are the
    roots of the files that define the styles. Each call starts to count anew.
    """
    lists: dict[str | None, dict[int, _Level]] = {}
    outline: dict[int, _Level] = {}
    # A paragraph style may name its list style, or take the one it builds on.
    # None means the attribute is absent, so the parent still applies.
    paragraph_styles: dict[str | None, tuple[str | None, str | None]] = {}
    for part in parts:
        for el in part.iter():
            kind = _local(el.tag)
            if kind == "list-style":
                lists[_attr(el, "name")] = _levels(el)
            elif kind == "outline-style":
                outline = _levels(el)
            elif kind == "style" and _attr(el, "family") == "paragraph":
                paragraph_styles[_attr(el, "name")] = (
                    _attr(el, "list-style-name"),
                    _attr(el, "parent-style-name"),
                )

    def list_style_of(name: str | None) -> str | None:
        for _ in range(_MAX_STYLE_CHAIN):
            if name not in paragraph_styles:
                return None
            listed, name = paragraph_styles[name]
            if listed is not None:
                return listed or None
            if name is None:
                return None
        return None

    def draw(
        p: ET.Element,
        n: int,
        levels: dict[int, _Level],
        count: _Count,
        saved_text: str = "",
    ) -> None:
        # Some programs save the number as text too, for readers that can't count.
        saved = next((e for e in p if _local(e.tag) == "number"), None)
        if saved is not None:
            saved_text = (saved.text or "").strip() or saved_text
            saved.text = ""
        if not any(text.strip() for text in p.itertext()):
            return
        if saved_text:
            label = saved_text
        elif n not in levels:
            return
        elif levels[n].bullet:
            label = "  " * (n - 1) + "-"
        else:
            label = _label(n, levels, count)
        if label:
            p.text = f"{label} {p.text or ''}"

    def step(
        n: int, levels: dict[int, _Level], count: _Count, start: int | None
    ) -> None:
        if start is not None:
            count[n] = start
        elif n in count:
            count[n] += 1
        else:
            count[n] = levels[n].start if n in levels else 1
        for deeper in [i for i in count if i > n]:
            del count[deeper]

    def number(root: ET.Element) -> None:
        by_id: dict[str, _Count] = {}
        last: dict[str | None, _Count] = {}
        # A nested list continues at its own depth. It must not replace the
        # count a later list of the same style continues.
        at_level: dict[tuple[str | None, int], _Count] = {}
        headings: _Count = {}

        def open_list(
            el: ET.Element, n: int, inherited: str | None, parent: _Count | None
        ) -> None:
            style = _attr(el, "style-name") or inherited
            goes_on = _attr(el, "continue-list")
            if goes_on is not None:
                count = by_id.get(goes_on, {})
            elif _attr(el, "continue-numbering") == "true" and parent is None:
                count = last.get(style, {})
            elif _attr(el, "continue-numbering") == "true":
                count = at_level.get((style, n), {})
            elif parent is not None:
                # Own dict. The outer item's next step deletes deeper levels,
                # and that would restart a list that continues this one.
                count = dict(parent)
            else:
                count = {}
            if parent is not None and (
                goes_on is not None or _attr(el, "continue-numbering") == "true"
            ):
                # The saved counter still has the previous item's number.
                # The child sequence continues; the enclosing number does not.
                if count is parent:
                    count = dict(parent)
                kept = {level: value for level, value in parent.items() if level < n}
                for level in [level for level in count if level < n]:
                    del count[level]
                count.update(kept)
            if parent is None:
                last[style] = count
            else:
                at_level[(style, n)] = count
            if name := _attr(el, "id"):
                by_id[name] = count
            in_list(el, n, style, count)

        def in_list(el: ET.Element, n: int, style: str | None, count: _Count) -> None:
            for item in el:
                if _local(item.tag) not in ("list-item", "list-header"):
                    continue
                counted = _local(item.tag) == "list-header"
                # A nested list beside a paragraph uses that paragraph's list
                # style when this list does not name one. The next item does not.
                item_style = style
                if item_style is None:
                    for child in item:
                        if _local(child.tag) in ("p", "h"):
                            item_style = list_style_of(_attr(child, "style-name"))
                            break
                for child in item:
                    kind = _local(child.tag)
                    if kind == "list":
                        open_list(child, min(n + 1, _MAX_LEVEL), item_style, count)
                        continue
                    if kind in ("p", "h") and not counted:
                        # Only the first paragraph of an item has the number.
                        counted = True
                        # ODF keeps a saved number beside the paragraph. Clear it
                        # and pass its text to draw, so it gets a separator and
                        # doesn't make an empty paragraph look non-empty.
                        sibling = next(
                            (e for e in item if _local(e.tag) == "number"), None
                        )
                        saved_text = ""
                        if sibling is not None:
                            saved_text = (sibling.text or "").strip()
                            sibling.text = ""
                        name = style or list_style_of(_attr(child, "style-name"))
                        # A list with no style of its own still counts as that
                        # list style, so a later list of the same style continues.
                        if n == 1 and style is None and name:
                            last[name] = count
                        levels = lists.get(name, {})
                        start = _number(item, "start-value", -1)
                        step(n, levels, count, start if start >= 0 else None)
                        draw(child, n, levels, count, saved_text)
                    visit(child)

        def visit(el: ET.Element) -> None:
            if el is not root and _local(el.tag) in ("note", "annotation"):
                # Notes and comments have their own lists and outline counters.
                number(el)
                return
            for child in el:
                kind = _local(child.tag)
                if kind == "list":
                    open_list(child, 1, None, None)
                    continue
                if kind == "h" and _attr(child, "is-list-header") != "true":
                    n = _number(child, "outline-level", 1, _MAX_LEVEL)
                    start = None
                    if _attr(child, "restart-numbering") == "true":
                        start = _number(child, "start-value", 1)
                    step(n, outline, headings, start)
                    draw(child, n, outline, headings)
                visit(child)

        visit(root)

    return number


def odt_mark_struck(
    root: ET.Element,
    *parts: ET.Element,
    marked_links: Collection[ET.Element] | None = None,
) -> None:
    """Put ``~~`` around text that is crossed out but still in the document."""
    lines: dict[tuple[str | None, str | None], tuple[bool | None, str | None]] = {}
    for part in parts:
        for el in part.iter():
            if _local(el.tag) != "style":
                continue
            struck = None
            for props in el:
                if _local(props.tag) == "text-properties":
                    # No line when either says none, e.g. type "single" with style "none".
                    values = [
                        v
                        for name in (
                            "text-line-through-type",
                            "text-line-through-style",
                        )
                        if (v := _attr(props, name)) is not None
                    ]
                    if values:
                        struck = "none" not in values
            key = (_attr(el, "family"), _attr(el, "name"))
            lines[key] = (struck, _attr(el, "parent-style-name"))
    if not any(struck for struck, _ in lines.values()):
        return

    def is_struck(family: str, name: str | None, default: bool) -> bool:
        for _ in range(_MAX_STYLE_CHAIN):
            struck, name = lines.get((family, name), (None, None))
            if struck is not None:
                return struck
            if name is None:
                break
        return default

    def texts(
        el: ET.Element, struck: bool
    ) -> Iterator[tuple[ET.Element, str, bool | None]]:
        """Each piece of text of a paragraph: where it is kept, and if it is struck.

        None marks the end of a link that gets its address: the strike stops there,
        so the address is not part of the crossed-out text.
        """
        yield el, "text", struck
        for child in el:
            kind = _local(child.tag)
            inner = struck
            # A link can carry the text style, the same as a span.
            if kind in ("span", "a"):
                inner = is_struck("text", _attr(child, "style-name"), struck)
            # A note or a text box has paragraphs of its own.
            if kind not in ("note", "annotation", "frame", "number", "p", "h"):
                yield from texts(child, inner)
            if kind == "a" and (
                child in marked_links
                if marked_links is not None
                else _shows_address(child)
            ):
                yield child, "address", None
            yield child, "tail", struck

    for p in [e for e in root.iter() if _local(e.tag) in ("p", "h")]:
        group: list[tuple[ET.Element, str]] = []
        own = is_struck("paragraph", _attr(p, "style-name"), False)
        pieces = [*texts(p, own)]
        for el, place, struck in pieces:
            if struck is None:
                if group:
                    _strike(group)
                    group = []
                continue
            text = getattr(el, place) or ""
            if struck and text.strip():
                group.append((el, place))
            elif group and text and not struck:
                _strike(group)
                group = []
        if group:
            _strike(group)


def _strike(group: list[tuple[ET.Element, str]]) -> None:
    """Spaces stay outside: "~~ 30 days~~" is not crossed out in Markdown."""
    el, place = group[0]
    text = getattr(el, place)
    start = len(text) - len(text.lstrip())
    setattr(el, place, f"{text[:start]}~~{text[start:]}")
    el, place = group[-1]
    text = getattr(el, place)
    end = len(text.rstrip())
    setattr(el, place, f"{text[:end]}~~{text[end:]}")


def _words(el: ET.Element) -> Iterator[str]:
    """The text of an element, without the notes and comments that stand in it."""
    yield el.text or ""
    for child in el:
        if _local(child.tag) not in ("note", "annotation"):
            yield from _words(child)
        yield child.tail or ""


def _shows_address(link: ET.Element) -> bool:
    """Whether a link has text, and leads to an address rather than to a place."""
    target = _one_line(_attr(link, "href") or "")
    # "#Chapter 2" and "../other.odt" lead to a place, not to an address.
    return bool("".join(_words(link)).strip()) and bool(
        re.match(r"[A-Za-z][A-Za-z0-9+.-]+:", target)
    )


def odt_link_addresses(
    root: ET.Element, behind: Callable[[str, str], str], room: int
) -> dict[ET.Element, str]:
    """Map each link that gets a non-empty address within ``room`` to that address."""
    addresses: dict[ET.Element, str] = {}
    for link in root.iter():
        if _local(link.tag) != "a" or not _shows_address(link):
            continue
        target = _one_line(_attr(link, "href") or "")
        shown = "".join(_words(link)).strip()
        address = behind(shown, target)
        if not address:
            continue
        room -= len(address)
        if room < 0:  # the addresses alone already fill the output
            break
        addresses[link] = address
    return addresses


def odt_mark_links(
    root: ET.Element,
    behind: Callable[[str, str], str],
    room: int,
    *,
    addresses: Mapping[ET.Element, str] | None = None,
) -> None:
    """Write the address behind the text of each link that does not show it."""
    if addresses is None:
        addresses = odt_link_addresses(root, behind, room)
    for link, address in addresses.items():
        if len(link):
            link[-1].tail = (link[-1].tail or "") + address
        else:
            link.text = (link.text or "") + address


def odf_comment(
    el: ET.Element, text_of: Callable[[ET.Element], str]
) -> tuple[str | None, str, bool]:
    """Who wrote a comment, its text, and whether it is resolved."""
    said = [text_of(e) for e in el if _local(e.tag) in ("p", "list")]
    author = next((e.text for e in el if _local(e.tag) == "creator"), None)
    return author, "\n".join(said).strip(), _attr(el, "resolved") == "true"


def ods_comments(
    table: ET.Element, text_of: Callable[[ET.Element], str], max_columns: int
) -> list[tuple[str, tuple[str | None, str, bool]]]:
    """The comments of a sheet, each with its cell and what stands there."""
    comments: list[tuple[str, tuple[str | None, str, bool]]] = []
    row = 0
    for line in table.iter():
        if _local(line.tag) != "table-row":
            continue
        col = 0
        for cell in line:
            if _local(cell.tag) not in ("table-cell", "covered-table-cell"):
                continue
            found = [el for el in cell if _local(el.tag) == "annotation"]
            if found and col < max_columns:
                # Columns are letters that count like a list: Z, AA, AB.
                where = f"{_shown(col + 1, _Level(fmt='upperLetter'))}{row + 1}"
                if value := _one_line(text_of(cell).strip()[:100]):
                    where += f" ({value})"
                comments += [(where, odf_comment(el, text_of)) for el in found]
            # A repeat here is a coordinate, not a loop. The usual cap would
            # put a comment after 1,048,574 empty rows on the wrong cell.
            col += _number(cell, "number-columns-repeated", 1, 10**9)
        row += _number(line, "number-rows-repeated", 1, 10**9)
    return comments


def odt_take_comments(
    parts: Iterable[ET.Element], text_of: Callable[[ET.Element], str]
) -> list[str]:
    """Move the comments out of the text, and leave a mark where each one ends.

    The parts are numbered in the order given: page headers, body, page footers.
    """
    comments: list[str] = []
    for part in parts:
        _take_comments(part, text_of, comments)
    return comments


def _take_comments(
    root: ET.Element, text_of: Callable[[ET.Element], str], comments: list[str]
) -> None:
    # A comment ends in its own part: styles.xml and content.xml can reuse a name.
    ends = {
        _attr(e, "name"): e for e in root.iter() if _local(e.tag) == "annotation-end"
    }
    for el in [e for e in root.iter() if _local(e.tag) == "annotation"]:
        author, text, resolved = odf_comment(el, text_of)
        mark = f"[^c{len(comments) + 1}]"
        label = f"{mark}: Comment by {_one_line(author or 'unknown')[:200]}"
        if resolved:
            label += " (resolved)"
        comments.append(f"{label}: {text}")
        end = ends.get(_attr(el, "name")) if _attr(el, "name") else None
        tail = el.tail
        el.clear()
        el.tail = tail
        # No longer a comment, so that its mark counts as text of the paragraph.
        el.tag = "span"
        if end is None:
            el.text = mark
        else:
            end.text = (end.text or "") + mark


def odt_take_notes(root: ET.Element, text_of: Callable[[ET.Element], str]) -> list[str]:
    """Move foot- and endnotes out of the text they interrupt.

    A note stands inside its paragraph, right behind the word or the amount it
    belongs to. Leaves a mark like ``[^1]`` there and returns the notes.
    """
    texts: dict[str, list[str]] = {"": [], "e": []}
    for note in [el for el in root.iter() if _local(el.tag) == "note"]:
        kind = "e" if _attr(note, "note-class") == "endnote" else ""
        mark = f"[^{kind}{len(texts[kind]) + 1}]"
        body = next((e for e in note if _local(e.tag) == "note-body"), None)
        text = text_of(body).strip() if body is not None else ""
        texts[kind].append(f"{mark}: {text}")
        tail = note.tail
        note.clear()
        note.text, note.tail = mark, tail
    return texts[""] + texts["e"]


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


def odf_headers_footers(
    shared: ET.Element,
    root: ET.Element,
    prepare: Callable[[ET.Element], None],
    text_of: Callable[[ET.Element], str],
    is_page_number: Callable[[str], bool],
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
            prepare(part)
            text = text_of(part).strip()
            tags = {_local(e.tag) for e in part.iter()}  # a comment is always shown
            key = f"{where}:{text}"
            paged = "page-number" in tags and is_page_number(text)
            if "annotation" not in tags and (key in seen or not text or paged):
                continue
            seen.add(key)
            found[where].append(part)
    return found["header"], found["footer"]
