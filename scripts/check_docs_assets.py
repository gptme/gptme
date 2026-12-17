#!/usr/bin/env python3
"""Check the built docs don't load assets that docs/_templates/layout.html drops.

  python scripts/check_docs_assets.py docs/_build/html

Fails if a page other than search.html loads searchtools.js/language_data.js/searchindex.js while
search_as_you_type is off, or if search.html stops loading them (the search page needs them).
"""

import re
import sys
from pathlib import Path

SEARCH = ("_static/searchtools.js", "_static/language_data.js", "searchindex.js")


def scripts(html: str) -> set[str]:
    return {
        re.sub(r"^(\.\./)+", "", s.split("?")[0])
        for s in re.findall(r'<script[^>]*\bsrc="([^"]+)"', html)
    }


def main(root: Path) -> int:
    pages = sorted(root.rglob("*.html"))
    if not pages:
        print(f"no pages under {root}")
        return 1
    errors = []
    if not (root / "search.html").is_file():
        errors.append("search.html was not built")
    for p in pages:
        html = p.read_text(encoding="utf-8", errors="replace")
        if (
            "<head" not in html
            or "DOCUMENTATION_OPTIONS.search_as_you_type = true" in html
        ):
            continue  # redirect stubs; or search-as-you-type on, where the theme needs the scripts
        found = scripts(html) & set(SEARCH)
        rel = p.relative_to(root).as_posix()
        if rel == "search.html":
            if found != set(SEARCH):
                errors.append(f"search.html is missing {sorted(set(SEARCH) - found)}")
        elif found:
            errors.append(f"{rel} loads {sorted(found)}")
    for e in errors[:20]:
        print("ERROR:", e)
    if errors:
        print(f"{len(errors)} problem(s); see docs/_templates/layout.html")
        return 1
    print(f"ok: {len(pages)} pages; search scripts only on search.html")
    return 0


if __name__ == "__main__":
    sys.exit(main(Path(sys.argv[1] if len(sys.argv) > 1 else "docs/_build/html")))
