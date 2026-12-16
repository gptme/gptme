#!/usr/bin/env python3
"""Check the built docs don't load assets that docs/_templates/layout.html drops.

  python scripts/check_docs_assets.py docs/_build/html

Fails if a page other than search.html loads searchtools.js/language_data.js/searchindex.js while
search_as_you_type is off, or if search.html stops loading them (the search page needs them), or if any page loads Font Awesome's
SVG/JS kit (the theme CSS already ships the webfont icons).
"""

import re
import sys
from pathlib import Path

FONTAWESOME_JS = "_static/scripts/fontawesome.js"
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
        if "<head" not in html:
            continue  # redirect stubs
        rel = p.relative_to(root).as_posix()
        if FONTAWESOME_JS in scripts(html):
            errors.append(f"{rel} loads {FONTAWESOME_JS}")
        if "DOCUMENTATION_OPTIONS.search_as_you_type = true" in html:
            continue  # search-as-you-type on: the theme needs the search scripts everywhere
        found = scripts(html) & set(SEARCH)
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
    print(
        f"ok: {len(pages)} pages; no fontawesome.js, search scripts only on search.html"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main(Path(sys.argv[1] if len(sys.argv) > 1 else "docs/_build/html")))
