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


@pytest.mark.parametrize(
    ("name", "language"),
    [
        ("c++", "c++"),
        ("c#", "c#"),
        ("objective-c", "objective-c"),
        ("`", ""),
        ("a`b", ""),
    ],
)
def test_only_a_plain_language_name_goes_on_the_fence(name, language):
    html = f'<pre class="language-{name}">x</pre><p>after</p>'
    assert html_to_markdown(html) == f"```{language}\nx\n```\n\nafter"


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


def test_code_in_a_table_keeps_its_lines():
    code = "def f():\n    if x:\n        return 1"
    row = f"<tr><td>Example</td><td><pre>{code}</pre></td></tr>"
    assert html_to_markdown(f"<table>{row}</table>") == f"Example\n\n```\n{code}\n```"
    # One line fits in a cell, so the table stays.
    one_line = "<table><tr><th>Run</th></tr><tr><td><pre>ls</pre></td></tr></table>"
    assert html_to_markdown(one_line) == "| Run |\n| --- |\n| `ls` |"


@pytest.mark.parametrize(
    ("code", "cell"),
    [
        ("rm -rf build", "`rm -rf build`"),
        ("a | b", r"`a \| b`"),
        ("echo `date`", "`` echo `date` ``"),
        ("a `b` c", "``a `b` c``"),
        ("    return x", "`    return x`"),
        ("\tls", "`\tls`"),
    ],
)
def test_one_line_of_code_in_a_cell_has_no_language_in_it(code, cell):
    pre = f'<pre><code class="language-bash">{code}\n</code></pre>'
    table = f"<table><tr><th>Run</th></tr><tr><td>{pre}</td></tr></table>"
    assert html_to_markdown(table) == f"| Run |\n| --- |\n| {cell} |"


def test_two_code_blocks_in_a_cell_stay_apart():
    cell = "<td>Run<pre>ls</pre><pre>pwd</pre></td>"
    table = f"<table><tr><th>Do</th></tr><tr>{cell}</tr></table>"
    row = html_to_markdown(table).splitlines()[-1]
    assert row.split() == ["|", "Run", "`ls`", "`pwd`", "|"]


def test_a_pipe_in_a_cell_does_not_end_the_cell():
    row = "<tr><td><code>a | b</code></td><td>x | y</td></tr>"
    table = f"<table><tr><th>Op|Sign</th><th>Text</th></tr>{row}</table>"
    assert html_to_markdown(table).splitlines() == [
        r"| Op\|Sign | Text |",
        "| --- | --- |",
        r"| `a \| b` | x \| y |",
    ]
    # Outside of tables a pipe is an ordinary character.
    assert html_to_markdown("<p><code>a | b</code></p>") == "`a | b`"


def test_tables_nested_deeply_are_walked_once(monkeypatch):
    from bs4 import BeautifulSoup, Tag

    from gptme.tools import _browser_markdown

    depth = 2000
    soup = BeautifulSoup("<table><tr><td>" * depth + "x", "html.parser")
    monkeypatch.setattr(Tag, "select", None)  # searches below every table
    _browser_markdown._unwrap_layout_tables(soup)
    assert len(soup.find_all("table")) == 1  # the innermost holds no table


def test_deeply_nested_page_still_gives_its_text():
    depth = 3 * sys.getrecursionlimit()
    noise = "<style>p {color: red}</style><script>track()</script>"
    html = "<div>" * depth + noise + "<p>Deep</p> down" + "</div>" * depth
    assert html_to_markdown(html) == "Deep\ndown"


def test_needs_no_installed_programs(monkeypatch):
    monkeypatch.setenv("PATH", "")
    assert html_to_markdown("<h1>Works</h1>") == "# Works"


def test_missing_package_says_what_to_install(monkeypatch):
    monkeypatch.delitem(sys.modules, "gptme.tools._browser_markdown", raising=False)
    monkeypatch.setitem(sys.modules, "markdownify", None)
    with pytest.raises(RuntimeError, match=r"Install it with: .*gptme\[browser\]"):
        html_to_markdown("<h1>Works</h1>")
