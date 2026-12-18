"""Tests for scripts/check_docs_assets.py (search scripts only on search.html)."""

import importlib.util
from pathlib import Path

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
