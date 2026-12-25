"""Tests for scripts/check_docs_assets.py (search scripts only on search.html)."""

import importlib.util
from pathlib import Path

import pytest

_SCRIPT = Path(__file__).parent.parent / "scripts" / "check_docs_assets.py"
_spec = importlib.util.spec_from_file_location("check_docs_assets", _SCRIPT)
assert _spec and _spec.loader
cda = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(cda)

PLAIN = "<html><head><title>x</title></head><body></body></html>"
SEARCH = (
    "<html><head>"
    '<script src="_static/searchtools.js"></script>'
    '<script src="_static/language_data.js"></script>'
    '<script src="searchindex.js"></script>'
    "</head></html>"
)


def _build(tmp_path: Path, files: dict[str, str]) -> Path:
    for name, html in files.items():
        (tmp_path / name).write_text(html)
    return tmp_path


def test_ok_when_only_search_page_loads_scripts(tmp_path):
    root = _build(tmp_path, {"index.html": PLAIN, "search.html": SEARCH})
    assert cda.main(root) == 0


def test_fails_when_search_page_not_built(tmp_path, capsys):
    root = _build(tmp_path, {"index.html": PLAIN})
    assert cda.main(root) == 1
    assert "search.html was not built" in capsys.readouterr().out


def test_fails_when_normal_page_loads_search_scripts(tmp_path):
    root = _build(tmp_path, {"index.html": SEARCH, "search.html": SEARCH})
    assert cda.main(root) == 1


def test_fails_when_search_page_misses_scripts(tmp_path):
    root = _build(tmp_path, {"index.html": PLAIN, "search.html": PLAIN})
    assert cda.main(root) == 1


def test_fails_when_search_as_you_type_page_loads_fontawesome(tmp_path, capsys):
    # search_as_you_type needs the search scripts, but never fontawesome.js
    page = (
        "<html><head>"
        "<script>DOCUMENTATION_OPTIONS.search_as_you_type = true;</script>"
        '<script src="_static/scripts/fontawesome.js"></script>'
        "</head></html>"
    )
    root = _build(tmp_path, {"index.html": page, "search.html": SEARCH})
    assert cda.main(root) == 1
    assert "index.html loads _static/scripts/fontawesome.js" in capsys.readouterr().out


def test_ok_when_search_as_you_type_page_loads_search_scripts(tmp_path):
    page = (
        "<html><head>"
        "<script>DOCUMENTATION_OPTIONS.search_as_you_type = true;</script>"
        '<script src="_static/searchtools.js"></script>'
        "</head></html>"
    )
    root = _build(tmp_path, {"index.html": page, "search.html": SEARCH})
    assert cda.main(root) == 0


_FONTS_SCRIPT = Path(__file__).parent.parent / "scripts" / "subset_docs_fonts.py"
_fspec = importlib.util.spec_from_file_location("subset_docs_fonts", _FONTS_SCRIPT)
assert _fspec and _fspec.loader
sdf = importlib.util.module_from_spec(_fspec)
_fspec.loader.exec_module(sdf)


def _css_page(tmp_path: Path, css: str) -> Path:
    (tmp_path / "x.css").write_text(css)
    (tmp_path / "index.html").write_text(
        '<html><head><link href="x.css" rel="stylesheet"></head>'
        '<body><i class="icon"></i></body></html>'
    )
    return tmp_path


def test_reachable_reads_double_and_single_quoted_content(tmp_path):
    root = _css_page(
        tmp_path,
        ".icon::before { content: \"\\f013\"; }\n.icon::after { content: '\\f015'; }\n",
    )
    assert {0xF013, 0xF015} <= set(sdf.reachable(root))


def test_reachable_ignores_dots_inside_attribute_selector_values(tmp_path):
    root = _css_page(
        tmp_path,
        'a[href$=".pdf"]::after { content: "\\f1c1"; }\n'
        "a[href*='github.com']::before { content: \"\\f09b\"; }\n"
        '.icon[data-x="a.b"]::before { content: "\\f015"; }\n'
        '.nothere[data-x="y"]::before { content: "\\f013"; }\n',
    )
    cps = set(sdf.reachable(root))
    assert {0xF1C1, 0xF09B, 0xF015} <= cps
    assert 0xF013 not in cps  # a real class that no page uses stays unreachable


def test_reachable_single_quoted_custom_property_used_by_content(tmp_path):
    # Not --fa: reachable() seeds that name, so it would be collected without
    # the content: var() link this test is about (gptme/gptme#6452).
    decl = ".icon { --my-icon: '\\f1e0'; }\n"
    root = _css_page(tmp_path, decl + ".icon::before { content: var(--my-icon); }\n")
    assert 0xF1E0 in sdf.reachable(root)
    (tmp_path / "unlinked").mkdir()
    unlinked = _css_page(tmp_path / "unlinked", decl)
    assert 0xF1E0 not in sdf.reachable(unlinked)


def test_reachable_follows_custom_property_chains(tmp_path):
    # The --pst-icon-admonition-*: var(--pst-icon-*) shape the docs theme uses.
    root = _css_page(
        tmp_path,
        ".icon { --my-alias: var(--my-glyph); --my-glyph: '\\f1e1'; }\n"
        ".icon::before { content: var(--my-alias); }\n",
    )
    assert 0xF1E1 in sdf.reachable(root)


@pytest.mark.parametrize("content", ["var(--a, var(--b))", '" " var(--b)'])
def test_reachable_reads_every_content_var_reference(tmp_path, content):
    css = f'.icon {{ --b: "\\f013"; }}\n.icon::before {{ content: {content}; }}\n'
    root = _css_page(tmp_path, css)
    assert 0xF013 in sdf.reachable(root)


def test_reachable_ignores_var_names_inside_content_strings(tmp_path):
    root = _css_page(
        tmp_path,
        '.icon { --b: "\\f013"; }\n.icon::before { content: "var(--b)"; }\n',
    )
    assert 0xF013 not in sdf.reachable(root)


def test_reachable_does_not_split_commas_inside_not_is_where_has(tmp_path):
    # Naive sel.split(",") would cut :not(.unused-a, .unused-b) in half; both
    # fragments then fail ok() and U+F015 would be missing from the subset check.
    root = _css_page(
        tmp_path,
        'a:not(.unused-a, .unused-b)::before { content: "\\f015"; }\n'
        'span:is(.unused-a, .unused-b)::before { content: "\\f013"; }\n'
        'button:where(.unused-a, .unused-b)::before { content: "\\f002"; }\n'
        'p:has(.unused-a, .unused-b)::before { content: "\\f00d"; }\n'
        '.icon::before, a:not(.unused-a, .unused-b)::after { content: "\\f019"; }\n'
        '.unused-a, .unused-b::before { content: "\\f003"; }\n',
    )
    cps = set(sdf.reachable(root))
    assert {0xF015, 0xF013, 0xF002, 0xF00D, 0xF019} <= cps
    assert 0xF003 not in cps
