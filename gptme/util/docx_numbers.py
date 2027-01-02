"""The numbers Word draws in front of paragraphs, which a .docx has only rules for."""

from __future__ import annotations

import re
from dataclasses import dataclass
from functools import cache
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Iterator
    from xml.etree import ElementTree as ET

# Properties, deleted text, and the second copy of a text box for old versions.
_DOCX_SKIP = {"pPr", "rPr", "sdtPr", "del", "moveFrom", "Fallback"}
# Where a paragraph keeps its own number and its depth in the list.
_DOCX_NUMBER = "gptme-number"
_DOCX_LEVEL = "gptme-level"


def _local(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


def _attr(el: ET.Element, name: str) -> str | None:
    for k, v in el.attrib.items():
        if _local(k) == name:
            return v
    return None


def _docx_on(switch: ET.Element) -> bool:
    return _attr(switch, "val") not in ("0", "false", "off")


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


def _one_line(value: str) -> str:
    """An attribute without line breaks, which could look like a line of our own."""
    return re.sub(r"\s", " ", value)


def _docx_live(el: ET.Element) -> Iterator[ET.Element]:
    """Everything below ``el`` that is shown: not deleted, not a second copy."""
    for child in el:
        if _local(child.tag) not in _DOCX_SKIP:
            yield child
            yield from _docx_live(child)


@dataclass
class _DocxLevel:
    start: int = 1
    fmt: str = "decimal"
    text: str = ""
    style: str | None = None  # the paragraph style that stands for this level
    legal: bool = False  # all numbers as digits: "1.1" below "Article I"
    restart: int | None = None  # None: after any higher level


# Styles based on styles, and lists that take their rules from a style. Real files
# have a few; a made-up chain of thousands must not be followed for every style.
_MAX_STYLE_CHAIN = 64


def _docx_numberer(
    numbering: ET.Element, style_root: ET.Element | None
) -> Callable[[Iterable[ET.Element]], None]:
    """What counts numbered paragraphs, and writes into each the number Word draws.

    A file holds only the rules, so without this "see section 4.2" leads nowhere.
    Each call starts to count anew: a list in the footnotes runs on from one note to
    the next, but not from the body (checked against LibreOffice).
    """
    abstracts: dict[str | None, dict[int, _DocxLevel]] = {}
    by_style_link: dict[str | None, str | None] = {}
    links: dict[str | None, str | None] = {}
    nums: dict[str | None, tuple[str | None, dict[int, _DocxLevel], dict[int, int]]]
    nums = {}
    for el in numbering:
        props = {_local(e.tag): _attr(e, "val") for e in el}
        if _local(el.tag) == "abstractNum":
            key = _attr(el, "abstractNumId")
            abstracts[key] = _docx_levels(el)
            if "styleLink" in props:
                by_style_link[props["styleLink"]] = key
            if "numStyleLink" in props:
                links[key] = props["numStyleLink"]
        elif _local(el.tag) == "num":
            levels: dict[int, _DocxLevel] = {}
            starts: dict[int, int] = {}
            for override in el:
                if _local(override.tag) != "lvlOverride":
                    continue
                levels |= _docx_levels(override)
                for e in override:
                    if _local(e.tag) == "startOverride":
                        starts[_docx_ilvl(_attr(override, "ilvl"))] = _docx_int(
                            e, 10**6
                        )
            nums[_attr(el, "numId")] = (props.get("abstractNumId"), levels, starts)

    # style id -> (numId, ilvl), each from the style itself or the one it is based on
    based: dict[str | None, str | None] = {}
    own: dict[str | None, tuple[str | None, str | None]] = {}
    default_style = None
    for style in style_root if style_root is not None else ():
        style_id = _attr(style, "styleId")
        if style_id is None:
            continue
        based[style_id] = next(
            (_attr(e, "val") for e in style if _local(e.tag) == "basedOn"), None
        )
        own[style_id] = _docx_num_pr(style)
        if _attr(style, "type") == "paragraph" and _attr(style, "default") == "1":
            default_style = style_id

    def chain(name: str | None) -> Iterator[str | None]:
        """A style and the ones it is based on, nearest first."""
        seen: set[str | None] = set()
        while name in own and name not in seen and len(seen) < _MAX_STYLE_CHAIN:
            seen.add(name)
            yield name
            name = based[name]

    # A file can have a million paragraphs and styles, so look each thing up once.
    @cache
    def style_num(style_id: str | None) -> tuple[str | None, str | None]:
        num_id = ilvl = None
        for name in chain(style_id):
            num_id = num_id if num_id is not None else own[name][0]
            ilvl = ilvl if ilvl is not None else own[name][1]
            if num_id is not None and ilvl is not None:
                break
        return num_id, ilvl

    @cache
    def list_rules(
        num_id: str,
    ) -> tuple[str | None, dict[int, _DocxLevel], dict[int, int]]:
        """The rules a list counts by, its levels, and where it starts them."""
        abstract, overrides, starts = nums[num_id]
        linked: set[str | None] = set()
        while (
            abstract in links
            and abstract not in linked
            and len(linked) < _MAX_STYLE_CHAIN
        ):
            linked.add(abstract)
            linked_num = style_num(links[abstract])[0]
            if linked_num is not None and linked_num in nums:
                abstract, linked_overrides, linked_starts = nums[linked_num]
                overrides = linked_overrides | overrides
                starts = linked_starts | starts
            else:
                abstract = by_style_link.get(links[abstract], abstract)
        return abstract, abstracts.get(abstract, {}) | overrides, starts

    @cache
    def style_level(style_id: str | None, num_id: str) -> int:
        """The nearest style decides, by standing for a level or by naming one."""
        levels = list_rules(num_id)[1]
        for name in chain(style_id):
            stands_for = [n for n, lvl in levels.items() if lvl.style == name]
            if stands_for:
                return stands_for[0]
            if own[name][1] is not None:
                return _docx_ilvl(own[name][1])
        return 0

    def number(elements: Iterable[ET.Element]) -> None:
        counts: dict[str | None, dict[int, int]] = {}
        started: set[tuple[str | None, int]] = set()
        for p in (p for el in elements for p in _docx_live(el)):
            if _local(p.tag) != "p":
                continue
            num_id, ilvl = _docx_num_pr(p)
            prop = _docx_prop(p, "pPr", "pStyle")
            style_id = _attr(prop, "val") if prop is not None else default_style
            from_style = num_id is None and ilvl is None
            if num_id is None or ilvl is None:
                style_num_id, style_ilvl = style_num(style_id)
                num_id = num_id if num_id is not None else style_num_id
                ilvl = ilvl if ilvl is not None else style_ilvl
            if num_id is None or num_id not in nums:  # a damaged num has no id either
                continue
            abstract, levels, starts = list_rules(num_id)
            level = style_level(style_id, num_id) if from_style else _docx_ilvl(ilvl)
            rule = levels.get(level)
            if rule is None:
                continue
            # Lists with the same rules count on, unless one says where it starts.
            # Checked against LibreOffice; a new numId alone does not start again.
            count = counts.setdefault(abstract, {})
            first = level in starts and (num_id, level) not in started
            if level in count and not first:
                count[level] += 1
            else:
                started.add((num_id, level))
                count[level] = starts.get(level, rule.start)
            for n in [n for n in count if n > level]:
                restart = levels[n].restart if n in levels else None
                if restart is None or level < restart:
                    del count[n]

            p.set(_DOCX_LEVEL, str(level))
            if rule.fmt != "bullet" or not rule.text:
                p.set(_DOCX_NUMBER, _docx_label(level, levels, count))

    return number


def _docx_label(
    level: int, levels: dict[int, _DocxLevel], count: dict[int, int]
) -> str:
    """The level's own text with the counts filled in: "%1.%2" becomes "4.2"."""
    rule = levels[level]

    def value(match: re.Match[str]) -> str:
        n = int(match[1]) - 1
        lvl = levels.get(n, _DocxLevel())
        fmt = "decimal" if rule.legal else lvl.fmt
        return _docx_count(count.get(n, lvl.start), fmt)

    # Nine levels of real numbers fit. A label repeats in every paragraph, so an
    # endless one would make a small file expand without limit.
    return re.sub(r"%([1-9])", value, rule.text).strip()[:200]


def _docx_ilvl(value: str | None) -> int:
    return int(value) if value and re.fullmatch(r"[0-8]", value) else 0


def _docx_num_pr(el: ET.Element) -> tuple[str | None, str | None]:
    """numId and ilvl of a paragraph or a style, as far as it has them itself."""
    num_pr = _docx_prop(el, "pPr", "numPr")
    props = {
        _local(e.tag): _attr(e, "val") for e in (num_pr if num_pr is not None else ())
    }
    return props.get("numId"), props.get("ilvl")


def _docx_levels(el: ET.Element) -> dict[int, _DocxLevel]:
    levels = {}
    for lvl in el:
        if _local(lvl.tag) != "lvl":
            continue
        props = {_local(e.tag): e for e in lvl}
        level = _DocxLevel()
        if "start" in props:
            level.start = _docx_int(props["start"], 10**6)
        if "numFmt" in props:
            level.fmt = _attr(props["numFmt"], "val") or "decimal"
        if "lvlText" in props:
            level.text = _one_line((_attr(props["lvlText"], "val") or "")[:100])
        if "lvlPicBulletId" in props or "lvlText" not in props:
            # A picture, or a bullet that doesn't say which: still a bullet.
            level.text = level.text or ("\u2022" if level.fmt == "bullet" else "")
        if "pStyle" in props:
            level.style = _attr(props["pStyle"], "val")
        if "lvlRestart" in props:
            level.restart = _docx_int(props["lvlRestart"])
        level.legal = "isLgl" in props and _docx_on(props["isLgl"])
        levels[_docx_ilvl(_attr(lvl, "ilvl"))] = level
    return levels


def _docx_count(n: int, fmt: str) -> str:
    """``n`` the way Word writes it; digits for the formats of other scripts."""
    if fmt == "none":
        return ""
    if fmt == "decimalZero":
        return f"{n:02}"
    if fmt in ("lowerLetter", "upperLetter") and 0 < n <= 780:
        # After z comes aa, then bb.
        text = chr(ord("a") + (n - 1) % 26) * ((n - 1) // 26 + 1)
        return text.upper() if fmt == "upperLetter" else text
    if fmt in ("lowerRoman", "upperRoman") and 0 < n < 4000:
        text = ""
        for size, digits in _ROMAN:
            text += digits * (n // size)
            n %= size
        return text.upper() if fmt == "upperRoman" else text
    if fmt == "ordinal":
        last = 0 if n % 100 in (11, 12, 13) else n % 10
        return f"{n}{ {1: 'st', 2: 'nd', 3: 'rd'}.get(last, 'th') }"
    return str(n)


_ROMAN = [
    *((1000, "m"), (900, "cm"), (500, "d"), (400, "cd"), (100, "c"), (90, "xc")),
    *((50, "l"), (40, "xl"), (10, "x"), (9, "ix"), (5, "v"), (4, "iv"), (1, "i")),
]
