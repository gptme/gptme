#!/usr/bin/env python3
"""Reject ``.read_text()``, ``.write_text(x)`` and text-mode ``.open("w")`` calls
without ``encoding=``.

Without it Python uses the machine's locale, so a file written on one machine
can fail to load on another. Ruff's PLW1514 has the same aim, but it only
reports receivers it can infer to be a ``Path`` and misses ``self.path``,
``tmp`` and most function results. These method names need no inference.
``.open()`` is only checked when its mode is a text-mode string literal
(``.open("a")``) or absent from a call with no positional argument
(``self.path.open()``), since ``zipfile.open(name)`` and friends share the name.

Tests are not checked: their fixtures are written and read on one machine.
"""

import ast
import re
import sys
from pathlib import Path

# Positional arguments that come before ``encoding`` in each signature.
ARGS_BEFORE_ENCODING = {"read_text": 0, "write_text": 1, "open": 2}
_TEXT_MODE = re.compile(r"[rwaxt+]{1,3}")
_PATH_OPEN_KEYWORDS = {"newline", "errors", "buffering"}


def _opens_text_mode(node: ast.Call) -> bool:
    """True for ``.open("w")`` / ``.open(mode="a")``, not for ``.open(name)``."""
    # ``Path.open`` takes the mode first, so a ``mode=`` keyword beside a
    # positional argument (``zf.open(name, mode="w")``) is not a ``Path``.
    mode = node.args[0] if node.args else None
    if not node.args:
        keywords = {kw.arg: kw.value for kw in node.keywords}
        # No mode at all is the default "r", but only when every keyword is a
        # ``Path.open`` one: ``tarfile.open(fileobj=f)`` is not.
        if "mode" not in keywords and keywords.keys() <= _PATH_OPEN_KEYWORDS:
            return True
        mode = keywords.get("mode")
    return (
        isinstance(mode, ast.Constant)
        and isinstance(mode.value, str)
        and _TEXT_MODE.fullmatch(mode.value) is not None
    )


def missing_encoding(source: str) -> list[tuple[int, str]]:
    """Return (line, method) for every call that leaves the encoding out."""
    found = []
    for node in ast.walk(ast.parse(source)):
        if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)):
            continue
        name = node.func.attr
        if name == "open" and not _opens_text_mode(node):
            continue
        # More positional arguments than that means ``encoding`` was passed
        # positionally; fewer (``write_text(data=s)``) leaves it missing.
        if (
            name not in ARGS_BEFORE_ENCODING
            or len(node.args) > ARGS_BEFORE_ENCODING[name]
        ):
            continue
        # ``**kwargs`` (arg is None) may carry the encoding.
        if any(kw.arg in ("encoding", None) for kw in node.keywords):
            continue
        found.append((node.lineno, name))
    return sorted(found)


def main(argv: list[str]) -> int:
    failed = False
    for name in argv:
        for line, method in missing_encoding(Path(name).read_text(encoding="utf-8")):
            print(f'{name}:{line}: pass encoding="utf-8" to {method}()')
            failed = True
    return int(failed)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
