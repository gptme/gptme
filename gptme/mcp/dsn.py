"""Mask connection-string secrets for the MCP load preview.

The user is approving a launch, so anything that may be code stays visible.
"""

from __future__ import annotations

import re

# spaces and tabs only: a newline after the scheme starts something else, which
# is code if it is a path ("Bearer\n./evil.sh")
_AUTH_SCHEME_RE = re.compile(r"^(?:bearer|basic|token)[ \t]+", re.IGNORECASE)
# a value with any of these may be code, so the load prompt shows it as is
_CODE_CHARS_RE = re.compile(r"[(){};|&$`<>\s]")
# Secret shapes recognised in env values before the code rule. Both are narrow,
# and apply only to keys named as holding such a secret: an ordinary or code key
# is not at risk of having its value hidden by them.
# A credential field of a connection string ("...;AccountKey=x"): the whole value
# has to be ";"-separated "name=value" segments without these characters
_SHELL_CHARS_RE = re.compile(r"[|&$`()<>\r\n]")
# one segment, or an empty one, with its ";"
_SEGMENT_RE = re.compile(
    r"(?: *(?P<name>[A-Za-z0-9._][A-Za-z0-9 ._]*)=(?P<value>[^;]*))? *(?:;|\Z)"
)
# the only quoted values allowed: a shell may read anything else in quotes (a
# backslash, another quote, ";") differently than a connection string does
_PLAIN_CHARS = r"A-Za-z0-9._+/=@:!%^*~#,?\[\]-"
_PLAIN = rf"[{_PLAIN_CHARS}]*"
# a quoted passphrase has spaces; _quoted_or_braced_is_code judges its words
# (one class: a repeated "spaces, then word" group backtracks exponentially)
_PLAIN_WORDS = rf"[ {_PLAIN_CHARS}]*"
_PLAIN_QUOTED_RE = re.compile(rf""""{_PLAIN_WORDS}"|'{_PLAIN_WORDS}'""")
# no "," in braces: "{x,./evil.sh}" is a shell brace expansion
_PLAIN_IN_BRACES = _PLAIN.replace(",", "")
_PLAIN_BRACED_RE = re.compile(rf"\{{{_PLAIN_IN_BRACES}\}}")
# a word of a quoted value that makes the value look like a command line
_COMMAND_WORD_RE = re.compile(r"^-|/|\.[A-Za-z0-9]{1,4}$")


def _may_be_braced(secret: str) -> bool:
    """True if braces in ``secret`` wrap it or could be expanded by a shell.

    A lone or literal brace is an ordinary character of a generated password.
    """
    return secret.startswith("{") or (
        "{" in secret and "}" in secret and ("," in secret or ".." in secret)
    )


# a space-separated (libpq) connection string field: "host=h password=x"
# quoted/braced interiors stay plain, so "password='x;./evil.sh'" is not a pair
_KEYWORD_PAIR_RE = re.compile(
    rf"(?P<name>[A-Za-z_][A-Za-z0-9_]*)="
    rf"(?P<value>\"{_PLAIN_WORDS}\"|'{_PLAIN_WORDS}'|\{{{_PLAIN_IN_BRACES}\}}|{_PLAIN})"
)
# one field, or the blank space between two
_KEYWORD_TOKEN_RE = re.compile(rf"[ \t]+|{_KEYWORD_PAIR_RE.pattern}(?=[ \t]|\Z)")
_CONNECTION_SECRET_NAMES = frozenset(
    "password sslpassword pwd accountkey sharedaccesskey secret token "
    "pgpassword mysqlpassword".split()
)


def _may_be_code(value: str) -> bool:
    """True if ``value`` looks like an option or a command line, not a credential.

    The space after an auth scheme ("Bearer x") does not count. A quoted or
    braced path (``password="./evil.sh"``) also counts: ``_PLAIN`` includes
    ``/`` and ``.``, so those interiors are not code characters on their own.
    """
    rest = _AUTH_SCHEME_RE.sub("", value)
    if rest.startswith("-") or bool(_CODE_CHARS_RE.search(rest)):
        return True
    for m in re.finditer(r"""["']([^"']*)["']|\{([^{}]*)\}""", rest):
        inner = m[1] if m[1] is not None else m[2]
        if inner and _looks_like_script_path(inner):
            return True
    return False


def _quoted_interior(value: str) -> str | None:
    """The interior of a matching ``"..."``, ``'...'`` or ``{...}`` wrapper."""
    if len(value) < 2:
        return None
    if value[0] == value[-1] and value[0] in "\"'":
        return value[1:-1]
    if value[0] == "{" and value[-1] == "}":
        return value[1:-1]
    return None


def _looks_like_path(value: str) -> bool:
    """True for a relative or absolute path a shell would execute."""
    return value.startswith(("./", "/", "~/")) or (
        value.startswith(".") and "/" in value[1:]
    )


def _looks_like_script_path(value: str) -> bool:
    """A path that may be run: an absolute one with ``+`` or ``=`` is base64.

    About 1 in 64 random base64 secrets starts with ``/``, and ``+`` and ``=``
    never appear in a path a shell would execute from a plain quoted value.
    """
    if value.startswith("/") and ("+" in value or "=" in value):
        return False
    return _looks_like_path(value)


def _quoted_or_braced_is_code(secret: str) -> bool:
    """True if quotes/braces wrap a path or other text that may be code.

    ``_PLAIN`` includes ``/`` and ``.``, so ``password="./evil.sh"`` and
    ``password={./evil.sh}`` match a plain quoted value and would otherwise be
    masked. Brace expansion (``{x,./evil.sh}``) is not ``_PLAIN`` and is
    treated as a complex quote: the whole connection string stays visible.
    """
    interior = _quoted_interior(secret)
    if interior is None:
        return bool("{" in secret or "}" in secret)
    if not (_PLAIN_QUOTED_RE.fullmatch(secret) or _PLAIN_BRACED_RE.fullmatch(secret)):
        return True
    words = interior.split()
    if len(words) > 1:
        return any(_COMMAND_WORD_RE.search(word) for word in words)
    # do not call _may_be_code on the wrapper: "{secret}" has "{}" code chars
    return _looks_like_script_path(interior) or _may_be_code(interior)


def _mask_connection_secrets(value: str) -> str:
    """Mask the credential fields of a value that is a connection string.

    Anything else is returned as it is, as it may be code: so is any value with
    quotes other than around one plain field value. A field value with
    whitespace is not masked: "token=x ./run.sh" runs ``./run.sh``.
    """
    if _SHELL_CHARS_RE.search(value):
        return value
    if ";" not in value and any(c.isspace() for c in value.strip()):
        # Space-separated libpq fields are masked only if every word parses.
        masked = _mask_keyword_pairs(value)
        if masked is not None:
            return masked
    # Never substitute braced spans before checking for code: semicolons may
    # separate shell commands, even when the text also resembles an ODBC DSN.
    shown = []
    position = 0
    while position < len(value):
        m = _SEGMENT_RE.match(value, position)
        if m is None:
            return value
        position = m.end()
        segment = m[0]
        # whitespace is checked on the value as written: "x= ./run.sh"
        raw = (m["value"] or "").rstrip()
        secret = raw.strip()
        is_secret_field = (m["name"] or "").rstrip().lower() in _CONNECTION_SECRET_NAMES
        if is_secret_field:
            # only a credential field is hidden, so only its value can hide code
            if ('"' in secret or "'" in secret or _may_be_braced(secret)) and (
                not (
                    _PLAIN_QUOTED_RE.fullmatch(secret)
                    or _PLAIN_BRACED_RE.fullmatch(secret)
                )
                or _quoted_or_braced_is_code(secret)
            ):
                return value
        elif ('"' in secret or "'" in secret) and not _PLAIN_QUOTED_RE.fullmatch(
            secret
        ):
            return value
        if is_secret_field:
            # spaces only inside quotes: "token= ./run.sh" stays visible
            if secret and (
                not any(c.isspace() for c in raw)
                or (raw == secret and _PLAIN_QUOTED_RE.fullmatch(secret))
            ):
                start = segment.index(secret, m.start("value") - m.start())
                segment = f"{segment[:start]}***{segment[start + len(secret) :]}"
        shown.append(segment)
    return "".join(shown)


def _mask_keyword_pairs(value: str) -> str | None:
    """Mask the credential fields of a space-separated connection string.

    Only if every word is a plain ``name=value`` pair: for anything else
    ("password=x ./run.sh", which may be a command line) it returns None.
    """
    shown = []
    position = 0
    while position < len(value):
        m = _KEYWORD_TOKEN_RE.match(value, position)
        if m is None:
            return None
        position = m.end()
        word = m[0]
        if m["value"] and m["name"].lower() in _CONNECTION_SECRET_NAMES:
            # only a quoted or braced value can be shell code here: an unquoted
            # libpq field is never executed, so a path-like secret is a secret
            if _quoted_or_braced_is_code(m["value"]):
                shown.append(word)
                continue
            word = f"{m['name']}=***"
        shown.append(word)
    return "".join(shown)
