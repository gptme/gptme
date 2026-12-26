#!/usr/bin/env python3
"""Subset the Font Awesome 7 webfonts that pydata-sphinx-theme loads on every docs page.

pydata-sphinx-theme's CSS declares three Font Awesome faces. Chrome fetches two of them on every page,
before first paint: fa-solid-900.woff2 (115 KB, ~1,400 icons) and fa-brands-400.woff2 (110 KB, ~550
logos). The docs draw about 25 solid icons and one brand logo (GitHub). Files in html_static_path are
copied after the theme's static files, so writing subsets to docs/_static/vendor/fontawesome/webfonts/
under the theme's file names replaces them in the build, with no change to the theme CSS or conf.py.
fa-regular-400.woff2 is left alone: no page draws a regular-weight icon, so browsers never fetch it.

  # fontTools is not a docs dependency; the Makefile pins it with uv's --with (see FONTTOOLS below)
  python scripts/subset_docs_fonts.py                         # regenerate the subsets from the installed theme
  python scripts/subset_docs_fonts.py --check docs/_build/html
      # fail if a built page can draw a Font Awesome codepoint the subsets don't have (it would render
      # as an empty box), or if the subsets are stale for the installed theme or missing from the build.
"""

import argparse
import hashlib
import io
import json
import re
import sys
from pathlib import Path

FONTTOOLS = "fonttools==4.66.1 brotli==1.2.1"  # output bytes depend on these; Makefile pins the same
ROOT = Path(__file__).resolve().parent.parent
REL = "vendor/fontawesome/webfonts"
OUT = ROOT / "docs/_static" / REL
MANIFEST = (
    ROOT / "scripts/subset_docs_fonts.json"
)  # kept out of docs/_static so it isn't published
# Codepoints kept per face: everything check() finds reachable (a superset of what Chrome draws).
ICONS = {
    "fa-solid-900": {
        0x0023: "# (theme CSS puts it before search-result links; kept in case it renders in this face)",
        0xF002: "magnifying-glass (search button, search page)",
        0xF00D: "xmark (close buttons)",
        0xF010: "magnifying-glass-minus (hide search matches)",
        0xF015: "house (gptme.org icon link in the sidebar)",
        0xF019: "download (header download menu)",
        0xF03A: "list (secondary sidebar toggle)",
        0xF03B: "outdent (sidebar toggle)",
        0xF042: "circle-half-stroke (theme switch, auto)",
        0xF057: "circle-xmark (error/danger admonitions)",
        0xF05A: "circle-info (note/admonition titles)",
        0xF062: "arrow-up (back to top)",
        0xF065: "expand (fullscreen button)",
        0xF06A: "circle-exclamation (default/important admonitions)",
        0xF071: "triangle-exclamation (warning/caution titles)",
        0xF078: "chevron-down (nav expanders)",
        0xF0C9: "bars (primary sidebar toggle)",
        0xF0EB: "lightbulb (tip/hint titles)",
        0xF0F3: "bell (attention admonitions)",
        0xF104: "angle-left (previous page)",
        0xF105: "angle-right (next page)",
        0xF107: "angle-down (sphinx-book-theme 'On this page' marker)",
        0xF15B: "file (download .rst source)",
        0xF185: "sun (theme switch, light)",
        0xF186: "moon (theme switch, dark)",
        0xF1C1: "file-pdf (download .pdf)",
        0xF303: "pencil (edit this page)",
        0xF35D: "up-right-from-square (external links in the nav)",
    },
    "fa-brands-400": {0xF09B: "github (repository button, GitHub links)"},
}


def theme_fonts() -> Path:
    import pydata_sphinx_theme

    return (
        Path(pydata_sphinx_theme.__file__).parent
        / "theme/pydata_sphinx_theme/static"
        / REL
    )


def sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def unicodes(name: str) -> str:
    return ",".join(f"U+{c:04X}" for c in sorted(ICONS[name]))


def build() -> int:
    import pydata_sphinx_theme
    from fontTools import subset
    from fontTools.ttLib import TTFont

    OUT.mkdir(parents=True, exist_ok=True)
    manifest: dict = {
        "pydata_sphinx_theme": pydata_sphinx_theme.__version__,
        "fonts": {},
    }
    for name in ICONS:
        raw = (theme_fonts() / f"{name}.woff2").read_bytes()
        font = TTFont(io.BytesIO(raw))
        opts = subset.Options()
        opts.flavor = "woff2"
        opts.name_IDs = ["*"]  # keep the copyright/licence records
        opts.name_languages = ["*"]
        opts.hinting = True
        opts.notdef_outline = True
        sub = subset.Subsetter(opts)
        sub.populate(unicodes=sorted(ICONS[name]))
        sub.subset(font)
        font.recalcTimestamp = False  # deterministic output
        # Keep the full font's head bounding box, as in ActivityWatch/docs: a recalculated box can change
        # Chrome's antialiasing of the icons; with the original box the screenshots are pixel-identical.
        font.recalcBBoxes = False
        src_head = TTFont(io.BytesIO(raw))["head"]
        for k in ("xMin", "yMin", "xMax", "yMax"):
            setattr(font["head"], k, getattr(src_head, k))
        buf = io.BytesIO()
        font.save(buf)
        out = buf.getvalue()
        (OUT / f"{name}.woff2").write_bytes(out)
        manifest["fonts"][name] = {
            "unicodes": unicodes(name),
            "source_sha256": sha(raw),
            "source_bytes": len(raw),
            "subset_sha256": sha(out),
            "subset_bytes": len(out),
        }
        print(
            f"{name}.woff2: {len(raw):,} -> {len(out):,} B ({len(ICONS[name])} icons)"
        )
    MANIFEST.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return 0


def loaded_js(html_dir: Path, pages: list[Path]) -> set[Path]:
    js = set()
    for p in pages:
        for src in re.findall(
            r'<script[^>]*\bsrc="([^"?#]+)',
            p.read_text(encoding="utf-8", errors="replace"),
        ):
            f = (p.parent / src).resolve()
            if f.is_file() and html_dir.resolve() in f.parents:
                js.add(f)
    return js


def split_selectors(sel: str) -> list[str]:
    """Split a selector list on commas that are not inside parentheses."""
    out: list[str] = []
    buf: list[str] = []
    depth = 0
    for c in sel:
        if c == "(":
            depth += 1
        elif c == ")" and depth:
            depth -= 1
        elif c == "," and not depth:
            out.append("".join(buf).strip())
            buf = []
            continue
        buf.append(c)
    out.append("".join(buf).strip())
    return out


def var_refs(value: str) -> set[str]:
    """Custom-property names referenced by var() outside quoted strings."""
    value = re.sub(r"\"(?:[^\"\\]|\\.)*\"|'(?:[^'\\]|\\.)*'", "", value)
    return set(re.findall(r"var\(--([\w-]+)", value))


def reachable(html_dir: Path) -> dict[int, str]:
    """Codepoints a built page can put in a ::before/::after, from the built CSS.

    A selector counts if all its class names occur in a page's class attributes or anywhere in the JS
    those pages load (any identifier-like token, so classes added by script count). Selector lists
    split on commas outside parentheses, so a comma inside :is()/:where()/:not()/:has() stays with
    that function. Class names inside those functions are ignored, which errs towards keeping more.
    Values come from plain content: "..." and from custom properties (--fa, --pst-icon-*) used by a
    reachable content: var().
    """
    pages = [
        p
        for p in html_dir.rglob("*.html")
        if "<head" in p.read_text(encoding="utf-8", errors="replace")
    ]
    classes: set[str] = set()
    for p in pages:
        for attr in re.findall(
            r"""class=(?:"([^"]*)"|'([^']*)'|([^\s>"']+))""",
            p.read_text(encoding="utf-8", errors="replace"),
        ):
            classes |= set("".join(attr).split())
    for f in loaded_js(html_dir, pages):
        classes |= set(
            re.findall(
                r"[A-Za-z_][\w-]*", f.read_text(encoding="utf-8", errors="replace")
            )
        )

    def ok(sel: str) -> bool:
        # [attr="a.b"] values are not class names: strip them before looking for ".name"
        s = re.sub(r"\[(?:[^\]\"']|\"[^\"]*\"|'[^']*')*\]", "", sel)
        while (t := re.sub(r":(?:is|where|not|has)\([^()]*\)", "", s)) != s:
            s = t
        return all(n in classes for n in re.findall(r"\.(-?[A-Za-z_][\w-]*)", s))

    def cps(val: str) -> list[int]:
        val = (
            val.split("/")[0] if val.startswith(("var(", '"', "'")) else val
        )  # drop CSS alt text: "x" / "alt"
        out = []
        for dq, sq in re.findall(r"\"((?:[^\"\\]|\\.)*)\"|'((?:[^'\\]|\\.)*)'", val):
            q = dq or sq
            q = re.sub(r"\\([0-9a-fA-F]{1,6}) ?", lambda m: chr(int(m.group(1), 16)), q)
            out += [ord(c) for c in q.replace("\\", "")]
        return out

    css_files = set()
    for p in pages:
        for href in re.findall(
            r'<link[^>]*\bhref="([^"?#]+\.css)',
            p.read_text(encoding="utf-8", errors="replace"),
        ):
            f = (p.parent / href).resolve()
            if f.is_file():
                css_files.add(f)
    rules = []
    for f in sorted(css_files):
        css = re.sub(
            r"/\*.*?\*/",
            "",
            f.read_text(encoding="utf-8", errors="replace"),
            flags=re.DOTALL,
        )
        css = re.sub(
            r"@[\w-]+[^{};]*\{", "", css
        )  # unwrap @media/@supports/@layer blocks
        for sel, body in re.findall(r"([^{}]+)\{([^{}]*)\}", css):
            rules.append((f.name, split_selectors(sel), body))
    used_vars = {"fa"}
    for _, sels, body in rules:
        if any(ok(s) for s in sels):
            for value in re.findall(r"(?:^|;)\s*content:\s*([^;]+)", body):
                used_vars |= var_refs(value)
    while True:  # --pst-icon-admonition-note: var(--pst-icon-info-circle) and the like
        more = {
            r
            for _, sels, body in rules
            if any(ok(s) for s in sels)
            for n, v in re.findall(r"(?:^|;)\s*--([\w-]+):\s*([^;]+)", body)
            if n in used_vars
            for r in re.findall(r"var\(--([\w-]+)", v)
        } - used_vars
        if not more:
            break
        used_vars |= more
    found: dict[int, str] = {}
    for fname, sels, body in rules:
        hit = next((s for s in sels if ok(s)), None)
        if hit is None:
            continue
        decls = [
            ("content", v) for v in re.findall(r"(?:^|;)\s*content:\s*([^;]+)", body)
        ]
        decls += [
            (n, v)
            for n, v in re.findall(r"(?:^|;)\s*--([\w-]+):\s*([^;]+)", body)
            if n in used_vars
        ]
        for n, v in decls:
            for cp in cps(v):
                found.setdefault(cp, f"{fname}: {hit} {{{n}}}")
    return found


def check(html_dir: Path) -> int:
    import pydata_sphinx_theme
    from fontTools.ttLib import TTFont

    errors = []
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    if manifest["pydata_sphinx_theme"] != pydata_sphinx_theme.__version__:
        errors.append(
            f"subsets were made from pydata-sphinx-theme {manifest['pydata_sphinx_theme']}, installed is {pydata_sphinx_theme.__version__}: re-run scripts/subset_docs_fonts.py"
        )
    need = reachable(html_dir)
    for name in ICONS:
        entry = manifest["fonts"][name]
        if entry["unicodes"] != unicodes(name):
            errors.append(
                f"{name}: ICONS differs from the committed subset: re-run scripts/subset_docs_fonts.py"
            )
        raw = (theme_fonts() / f"{name}.woff2").read_bytes()
        if sha(raw) != entry["source_sha256"]:
            errors.append(
                f"{name}.woff2 in the installed theme changed: re-run scripts/subset_docs_fonts.py"
            )
        committed = OUT / f"{name}.woff2"
        if (
            not committed.is_file()
            or sha(committed.read_bytes()) != entry["subset_sha256"]
        ):
            errors.append(
                f"{committed.relative_to(ROOT)} does not match {MANIFEST.name}: re-run scripts/subset_docs_fonts.py"
            )
        built = html_dir / "_static" / REL / f"{name}.woff2"
        if not built.is_file() or sha(built.read_bytes()) != entry["subset_sha256"]:
            errors.append(
                f"{built} is not the committed subset (html_static_path override not applied?)"
            )
            continue
        full = set(TTFont(io.BytesIO(raw)).getBestCmap() or {})
        have = set(TTFont(built).getBestCmap() or {})
        for cp, where in sorted(need.items()):
            if cp in full and cp not in have:
                errors.append(
                    f"{name}: U+{cp:04X} is reachable from {where} but not in the subset: add it to ICONS"
                )
    for e in errors:
        print("ERROR:", e)
    if errors:
        return 1
    fa = sorted(cp for cp in need if 0xE000 <= cp <= 0xF8FF)
    print(
        f"ok: {len(ICONS)} Font Awesome subsets in the build; all {len(fa)} reachable icon codepoints covered ({', '.join(f'U+{c:04X}' for c in fa)})"
    )
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--check", metavar="HTML_DIR", type=Path)
    a = ap.parse_args()
    sys.exit(check(a.check) if a.check else build())
