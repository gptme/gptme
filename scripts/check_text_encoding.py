#!/usr/bin/env python3
"""Reject ``.read_text()`` and ``.write_text(x)`` calls without ``encoding=``.

Without it Python uses the machine's locale, so a file written on one machine
can fail to load on another. Ruff's PLW1514 has the same aim, but it only
reports receivers it can infer to be a ``Path`` and misses ``self.path``,
``tmp`` and most function results. These two method names need no inference.

Tests are not checked: their fixtures are written and read on one machine.
"""

import ast
import sys
from pathlib import Path

# Positional arguments that come before ``encoding`` in each signature.
ARGS_BEFORE_ENCODING = {"read_text": 0, "write_text": 1}


def missing_encoding(source: str) -> list[tuple[int, str]]:
    """Return (line, method) for every call that leaves the encoding out."""
    found = []
    for node in ast.walk(ast.parse(source)):
        if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)):
            continue
        name = node.func.attr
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
