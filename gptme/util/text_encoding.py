"""Read text that is not UTF-8, such as a CSV from a bank or from Excel."""

from __future__ import annotations

import codecs
import re

# Never in text, but nearly always in a picture, an archive or a program.
# Tab, line breaks, form feed and escape (terminal colours) are fine.
_NOT_TEXT = re.compile(r"[\x00-\x08\x0e-\x1a\x1c-\x1f\x7f-\x9f\ufeff\ufffe\uffff]")

# UTF-8 read as Windows-1252, where nobody writes this: a capital letter and a symbol
# after a small letter, as in "CafÃ©", "Ã" and a symbol before a letter, as in
# "ZÃ¼rich", or "â" and two symbols, as in every curly quote and arrow. "Ã" and a hard
# space or a long dash can be Portuguese: "AMANHÃ—disse". Two such characters in a row
# are any other script, such as "Ð¿Ñ€" for "пр", and "ðŸ" is the start of an emoji.
_GARBLED = re.compile(
    rb"[a-z][\xc2-\xd6\xd8-\xde][\x80-\xbf]"
    rb"|\xc3[\x80-\x96\x98-\x9f\xa1-\xbf](?=[A-Za-z])"
    rb"|\xe2[\x80-\x9f\xa1-\xbf][\x80-\xbf]"
    rb"|(?:[\xc2-\xde][\x80-\xbf]|[\xe0-\xef][\x80-\xbf]{2}){2}"
    rb"|\xf0\x9f[\x80-\xbf]{2}"
)

# The other way round, Windows-1252 that happens to be valid UTF-8: the last letter of a
# word and closing quotes, dashes, dots or hard spaces. After "ß", as in "„Gruß“", that
# is only a letter or digit of N'Ko.
_SHARP_S_AND_QUOTE = re.compile(
    rb"(?<=[A-Za-z\xc0-\xde\xe0-\xfe])\xdf[\x85\x91-\x97\x9b\xa0\xab\xbb]"
)
# After other letters, as in "« été »", it can be a common Chinese character. So these
# count only where they end a quotation: the quote that opened it stands before them in
# the same line, at the start of a word or of a CSV field, and was not closed in between.
# A quote pasted from Word into a UTF-8 file is either closed already or stands somewhere
# else.
# "â" is left out: in UTF-8, the lines of a table start with it. Of the capitals only
# "É" counts, and only after two others: in UTF-8 it starts the "ɔ" of "Kɔ", and the
# rest start accents, Greek, Russian, Hebrew and more.
# Quotations can stand in each other, as in "« il dit “été” »", so an opening quote may
# also follow another one, and the inner closing quote may follow the letter directly
# (not "á": with "»" it starts "ố" and other letters of Vietnamese).
_OPEN = rb"[\x82\x84\x8b\x91\x93\xab]"
_QUOTATION = re.compile(
    b"|".join(
        rb"(?:^|(?<=[\s(;,\"])|(?<=^" + _OPEN + rb")|(?<=^" + _OPEN + rb"[ \xa0])"
        rb"|(?<=[\s(;,\"]" + _OPEN + rb")|(?<=[\s(;,\"]" + _OPEN + rb"[ \xa0]))"
        rb"%(open)b[ \xa0]?"
        rb"(?=[0-9A-Za-z\xc0-\xfe\x82\x84\x8b\x91\x93\xab])"
        rb"[^%(open)b%(close)b\r\n]*"
        rb"(?:(?<=[A-Z\xc0-\xde]{2})\xc9[\x85\x91-\x97\x9b\xa0]?"
        rb"|(?<=[a-z\xe0-\xfe])(?:[\xe0\xe1\xe3-\xef][\x85\x91-\x97\x9b\xa0]"
        rb"|[\xe0\xe3-\xef](?=%(close)b[\x85\x91-\x97\x9b\xa0\xbb])))"
        rb"%(close)b(?![0-9A-Za-z])" % {b"open": pair[:1], b"close": pair[1:]}
        # „“ “” ‚‘ ‘’ «» ‹›
        for pair in (
            b"\x84\x93",
            b"\x93\x94",
            b"\x82\x91",
            b"\x91\x92",
            b"\xab\xbb",
            b"\x8b\x9b",
        )
    )
)

_PLAIN = re.compile(r"[0-9A-Za-z]")

ENCODING_NAMES = {"utf-8": "UTF-8", "utf-16": "UTF-16", "cp1252": "Windows-1252"}


def _special(text: str) -> int:
    """How many characters are not ASCII."""
    return len(text) - len(text.encode("ascii", "ignore"))


def _only_cut_short(data: bytes, *, complete: bool) -> bool:
    """Whether the data is UTF-8 that stops in the middle of a character.

    A file that ends in "José" looks the same in Windows-1252. So if nothing was cut
    off here, one last byte is a letter, except for those that UTF-8 text is most
    often cut after: the first bytes of "é", "°" and "’".
    """
    last = data[-2:]
    if (
        complete
        and last[:-1].isascii()
        and last[-1:] not in (b"\xc2", b"\xc3", b"\xe2")
    ):
        return False
    try:
        codecs.getincrementaldecoder("utf-8")().decode(data)
    except UnicodeDecodeError:
        return False
    return True


def keep_bom(original: str, content: str) -> str:
    """Return ``content`` with the byte order mark that ``original`` starts with.

    A model sees the mark as an invisible character at best, so it leaves it out
    when it writes the first line again. Windows PowerShell 5.1 and Excel need it
    to read a file as UTF-8.
    """
    if content and original.startswith("\ufeff") and not content.startswith("\ufeff"):
        return "\ufeff" + content
    return content


def guess_text(data: bytes, *, complete: bool = True) -> tuple[str, str] | None:
    """Decode bytes that are not valid UTF-8, or return None if they aren't text.

    Returns ``(text, codec)``. Only two encodings are tried: UTF-16, which says so
    in its first two bytes, and Windows-1252, what Windows programs in Western
    Europe and America write. The second is a guess, so it is made only where it is
    likely; where this returns None, the caller treats the data as before.
    ``complete=False`` allows a character to be cut in half at the end.
    """
    if data.startswith((codecs.BOM_UTF16_LE, codecs.BOM_UTF16_BE)):
        try:
            text = codecs.getincrementaldecoder("utf-16")().decode(data, complete)
        except UnicodeDecodeError:
            return None
        # Any two bytes make some character. Real text has a space or a line break.
        if _NOT_TEXT.search(text) or not any(c.isascii() for c in text):
            return None
        return text, "utf-16"

    # The start of a PDF can be all text.
    if data.startswith(b"%PDF-"):
        return None
    # Windows-1252 has "ÿ" there, which hardly any word needs. In Windows-1251 it is
    # the Russian "я", and in binary data it is common.
    if b"\xff" in data:
        return None
    # UTF-8 with a broken byte, or cut in the middle of a character, is still UTF-8:
    # read as Windows-1252, its good characters would be garbled too. One of them is
    # enough to tell, because in Windows-1252 they are pairs such as "Ã¤".
    rest = _SHARP_S_AND_QUOTE.sub(b" ", data)
    # Without its last two bytes, a quotation no longer ends in a UTF-8 character. Without
    # the first, it is none any more, and the one around it is found the next time.
    # Nobody nests them deeper than this, and a file made to would take minutes.
    for _ in range(5):
        rest, found = _QUOTATION.subn(
            lambda quotation: b" " + quotation[0][1:-2].lstrip(b"\xa0") + b" ", rest
        )
        if not found:
            break
    if _special(rest.decode("utf-8", "ignore")) or _only_cut_short(
        data, complete=complete
    ):
        return None
    try:
        text = data.decode("cp1252")
    except UnicodeDecodeError:
        return None
    if _NOT_TEXT.search(text):
        return None
    # Russian, Greek or Japanese text consists mostly of bytes above 127. Languages
    # written with Windows-1252 use such letters now and then.
    if _special(text) > len(_PLAIN.findall(text)):
        return None
    return text, "cp1252"


def _high_bytes(data: bytes) -> int:
    return sum(byte > 127 for byte in data)


def is_garbled_utf8(text: str, start: bytes = b"") -> bool:
    """Whether text decoded as Windows-1252 is UTF-8, with "Ã¤" for every "ä".

    ``start`` is the start of the file, which was taken for Windows-1252. Real
    Windows-1252 has such pairs too, as in French "é »" with a hard space. So the
    UTF-8 characters must outnumber the bytes that are none, here and in ``start``.
    Where the pairs can't be Windows-1252, a few bytes in ``start`` say nothing.
    """
    # Five bytes mean nothing in Windows-1252. The usual one is the end of "”".
    data = b"\x9d".join(
        part.encode("cp1252", "replace") for part in text.split("\ufffd")
    )
    # "ß“" and "ß…" make letters of N'Ko, a script of West Africa: never meant here.
    characters = [
        c
        for c in data.decode("utf-8", "ignore")
        if not c.isascii() and not "\u07c0" <= c <= "\u07ff"
    ]
    others = _high_bytes(data) - sum(len(c.encode()) for c in characters)
    return len(_GARBLED.findall(data)) > others or len(
        characters
    ) > others + _high_bytes(start)


def encoding_note(codec: str, what: str = "file") -> str:
    """What the model has to know about text read with `guess_text`."""
    note = (
        f"This {what} is not UTF-8. It is shown as {ENCODING_NAMES.get(codec, codec)}"
    )
    if codec != "utf-16":
        note += ", which is a guess: if letters look wrong, it is another encoding"
    if what == "file":
        note += (
            f". To change it, use a script that opens it with encoding='{codec}', "
            "not save, append or patch"
        )
    return f"[{note}.]"
