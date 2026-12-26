#!/usr/bin/env python3
"""Check that no built docs page scrolls sideways on a phone-sized viewport.

Loads every page of a built Sphinx site in headless Chromium at each width and fails
if the page itself scrolls horizontally (document scrollWidth > viewport). Overflow
inside an element's own scroll box (code blocks, wrapped tables) is fine and ignored.
For each failing page it names the outermost element(s) sticking out past the viewport.

Needs a browser, so it is not part of `make docs`/CI:

    make docs
    uv run --extra browser python scripts/check_docs_mobile_overflow.py docs/_build/html
    # no `playwright install`? point it at an installed Chrome/Chromium:
    uv run --extra browser python scripts/check_docs_mobile_overflow.py docs/_build/html \\
        --chrome /usr/bin/google-chrome --width 360 --width 390
"""

from __future__ import annotations

import argparse
import functools
import http.server
import sys
import threading
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from playwright.sync_api import Page

MERMAID_WAIT_MS = 5000

# Runs in the page: page-level overflow plus outermost culprits not clipped by a scroll box.
MEASURE_JS = """() => {
  const W = document.documentElement.clientWidth, de = document.documentElement;
  const name = el => el.tagName.toLowerCase() + (el.id ? '#' + el.id : '') +
    [...el.classList].slice(0, 2).map(c => '.' + c).join('');
  const clipped = (el, self) => {
    for (let a = self ? el : el.parentElement; a && a !== de; a = a.parentElement) {
      const cs = getComputedStyle(a);
      if (cs.position === 'fixed') return true;
      if (a !== document.body && cs.overflowX !== 'visible' && a.getBoundingClientRect().right <= W + 0.5) return true;
    }
    return getComputedStyle(el).position === 'fixed';
  };
  const outermost = el => {
    while (el.parentElement && el.parentElement !== document.body &&
           el.parentElement.getBoundingClientRect().right > W + 0.5) el = el.parentElement;
    return el;
  };
  const found = new Map();
  const add = (el, viaText) => {
    if (clipped(el, viaText)) return;
    const o = viaText && el.getBoundingClientRect().right <= W + 0.5 ? el : outermost(el);
    if (!found.has(o)) found.set(o, `${name(o.parentElement)} > ${name(o)} ` +
      `(${Math.round(o.getBoundingClientRect().width)}px) "${o.textContent.trim().replace(/\\s+/g, ' ').slice(0, 50)}"`);
  };
  for (const el of document.body.querySelectorAll('*')) {
    const r = el.getBoundingClientRect();
    if ((r.width || r.height) && r.right > W + 0.5 && r.left < W) add(el, false);
  }
  const tw = document.createTreeWalker(document.body, NodeFilter.SHOW_TEXT);
  for (let n; (n = tw.nextNode()); ) {
    if (!n.textContent.trim()) continue;
    const range = document.createRange(); range.selectNodeContents(n);
    if ([...range.getClientRects()].some(r => r.right > W + 0.5 && r.left >= 0 && r.left < W)) add(n.parentElement, true);
  }
  return { scrollWidth: de.scrollWidth, width: W, culprits: [...found.values()] };
}"""


class _QuietHandler(http.server.SimpleHTTPRequestHandler):
    def log_message(self, format: str, *args: object) -> None:
        pass


def serve(root: Path) -> http.server.ThreadingHTTPServer:
    handler = functools.partial(_QuietHandler, directory=str(root))
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server


def load(page: Page, url: str) -> str | None:
    """Open url and wait for diagrams; return why it cannot be measured, else None."""
    from playwright.sync_api import Error as PlaywrightError

    try:
        response = page.goto(url, wait_until="load")
    except PlaywrightError as e:
        return f"could not load: {str(e).splitlines()[0]}"
    if response is None or not response.ok:
        return f"HTTP {response.status if response else 'none'}, not measured"
    # sphinxcontrib-mermaid renders after `load` (from a CDN): measure the SVG, not the
    # <pre class="mermaid"> placeholder. A diagram that never renders (offline) fails the page.
    try:
        page.wait_for_function(
            "() => [...document.querySelectorAll('pre.mermaid')].every("
            "el => el.querySelector('svg') || el.hasAttribute('data-mermaid-render-failed'))",
            timeout=MERMAID_WAIT_MS,
        )
    except PlaywrightError:
        return f"a mermaid diagram did not render in {MERMAID_WAIT_MS} ms (offline?), not measured"
    return None


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("html_dir", type=Path, nargs="?", default=Path("docs/_build/html"))
    ap.add_argument(
        "--width",
        type=int,
        action="append",
        help="viewport width(s), default 360 and 390",
    )
    ap.add_argument(
        "--chrome",
        help="Chrome/Chromium executable (default: playwright's bundled Chromium)",
    )
    ap.add_argument(
        "--page",
        action="append",
        help="only check these pages (paths relative to html_dir)",
    )
    args = ap.parse_args()
    widths = args.width or [360, 390]
    root = args.html_dir.resolve()
    pages = args.page or sorted(
        p.relative_to(root).as_posix()
        for p in root.rglob("*.html")
        if not p.relative_to(root).parts[0].startswith("_")
        # redirect stubs for moved pages navigate away on load
        and 'http-equiv="refresh"'
        not in p.read_text(errors="replace", encoding="utf-8")
    )
    if not pages:
        print(f"no pages under {root}", file=sys.stderr)
        return 2

    from playwright.sync_api import sync_playwright

    server = serve(root)
    base = f"http://127.0.0.1:{server.server_address[1]}/"
    failures = 0
    with sync_playwright() as pw:
        browser = pw.chromium.launch(executable_path=args.chrome)
        for width in widths:
            page = browser.new_page(viewport={"width": width, "height": 844})
            bad = []
            for path in pages:
                problem = load(page, base + path)
                if problem:
                    # a page we could not load is not a page that passed
                    bad.append(path)
                    print(f"{width}px {path}: {problem}")
                    continue
                r = page.evaluate(MEASURE_JS)
                if r["scrollWidth"] > r["width"]:
                    bad.append(path)
                    print(f"{width}px {path}: scrollWidth {r['scrollWidth']}")
                    for c in r["culprits"][:5]:
                        print(f"    {c}")
            page.close()
            print(
                f"{width}px: {len(bad)}/{len(pages)} pages scroll sideways or could not be measured"
            )
            failures += len(bad)
        browser.close()
    server.shutdown()
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
