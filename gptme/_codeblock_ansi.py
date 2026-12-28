"""Pure ANSI-C word decoding used by the fenced-shell parser."""

import re

_ANSI_C_ESCAPE = re.compile(
    r"""\\([0-7]{1,3}|x[0-9a-fA-F]{1,2}|u[0-9a-fA-F]{1,4}|U[0-9a-fA-F]{1,8}|c[\x20-\x7e]|.)"""
)
_ANSI_C_SIMPLE = dict(zip(r"""abefnrtvE\'"?""", "\a\b\x1b\f\n\r\t\v\x1b\\'\"?"))


def _decode_ansi_c_quote(value: str) -> str:
    """Decode Bash's $'...' word part without executing a shell."""
    raw = bytearray()
    pos = 0
    for match in _ANSI_C_ESCAPE.finditer(value):
        raw.extend(value[pos : match.start()].encode())
        escape = match[1]
        if escape in _ANSI_C_SIMPLE:
            raw.extend(_ANSI_C_SIMPLE[escape].encode())
        elif escape[0] in "01234567":
            raw.append(int(escape, 8) & 0xFF)
        elif escape.startswith("x") and len(escape) > 1:
            raw.append(int(escape[1:], 16))
        elif escape.startswith(("u", "U")) and len(escape) > 1:
            point = int(escape[1:], 16)
            if point <= 0x10FFFF and not 0xD800 <= point <= 0xDFFF:
                raw.extend(chr(point).encode())
            else:
                raw.extend(match[0].encode())
        elif escape.startswith("c") and len(escape) == 2:
            raw.append(127 if escape[1] == "?" else ord(escape[1]) & 31)
        else:
            raw.extend(match[0].encode())
        pos = match.end()
    raw.extend(value[pos:].encode())
    return raw.partition(b"\0")[0].decode(errors="surrogateescape")
