"""Web pages become Markdown: code stays literal, presentation goes."""

import sys
from html import escape

import pytest

pytest.importorskip("playwright")
pytest.importorskip("markdownify")

from gptme.tools._browser_playwright import html_to_markdown


@pytest.mark.parametrize("language", ["", "python"])
@pytest.mark.parametrize(
    "code",
    [
        'print("ordinary control")',
        "<div>literal example</div>",
        '::: warning\n{#literal-id}\n{style="literal"}\n::: end',
        "before\n\n\nafter",
        "![literal](data:image/png;base64,YQ==)",
        "__init__ * 2\n    indented | piped",
    ],
)
def test_code_blocks_stay_literal(code, language):
    html = f'<pre><code class="noise language-{language}">{escape(code)}\n</code></pre>'
    assert html_to_markdown(html) == f"```{language}\n{code}\n```"


def test_code_that_contains_a_fence_gets_a_longer_one():
    code = "```sh\nls\n```"
    assert html_to_markdown(f"<p>a</p><pre>{code}</pre><p>b</p>") == (
        f"a\n\n````\n{code}\n````\n\nb"
    )


def test_text_is_not_escaped():
    html = "<p>Use <code>&lt;div&gt;{.example} :::</code>, my_file_name, 2*3*4.</p>"
    assert html_to_markdown(html) == "Use `<div>{.example} :::`, my_file_name, 2*3*4."


def test_presentation_is_dropped():
    html = (
        '<div class="noise" id="wrapper"><h2 id="heading">Title</h2>'
        "<style>p {color: red}</style><script>track()</script><!-- hidden --><pre></pre>"
        '<p style="x">Ordinary <span class="noise">prose</span> '
        '<a href="https://example.test" target="_blank" class="noise">link</a></p>'
        '<img src="data:image/png;base64,YQ==" alt="embedded">'
        '<img src="https://example.test/image.png" alt="remote"></div>'
    )
    assert html_to_markdown(html) == (
        "## Title\n\nOrdinary prose [link](https://example.test)\n\n"
        "![remote](https://example.test/image.png)"
    )


def test_data_tables_and_layout_tables():
    data = "<table><tr><th>Name</th></tr><tr><td>a <b>b</b></td></tr></table>"
    markdown = "| Name |\n| --- |\n| a **b** |"
    assert html_to_markdown(data) == markdown
    # As on Hacker News: the outer table only places things on the page.
    page = f"<table><tbody><tr><td><p>Top</p></td></tr><tr><td>{data}</td></tr></tbody></table>"
    assert html_to_markdown(page) == f"Top\n\n{markdown}"


def test_deeply_nested_page_still_gives_its_text():
    depth = 3 * sys.getrecursionlimit()
    html = "<div>" * depth + "<p>Deep</p> down" + "</div>" * depth
    assert html_to_markdown(html) == "Deep\ndown"


def test_needs_no_installed_programs(monkeypatch):
    monkeypatch.setenv("PATH", "")
    assert html_to_markdown("<h1>Works</h1>") == "# Works"


def test_missing_package_says_what_to_install(monkeypatch):
    monkeypatch.delitem(sys.modules, "gptme.tools._browser_markdown", raising=False)
    monkeypatch.setitem(sys.modules, "markdownify", None)
    with pytest.raises(RuntimeError, match=r"install gptme\[browser\]"):
        html_to_markdown("<h1>Works</h1>")
