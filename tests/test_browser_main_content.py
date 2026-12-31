"""Read every post when a page has several candidate content containers."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import pytest

pytest.importorskip("playwright")

from playwright.sync_api import sync_playwright  # fmt: skip

from gptme.tools._browser_playwright import _extract_main_content  # fmt: skip

if TYPE_CHECKING:
    from collections.abc import Generator

    from playwright.sync_api import Browser, Page

pytestmark = pytest.mark.slow


@pytest.fixture(scope="module")
def browser() -> Generator[Browser, None, None]:
    with sync_playwright() as playwright:
        if not Path(playwright.chromium.executable_path).exists():
            pytest.skip("Playwright Chromium is not installed")
        browser = playwright.chromium.launch(headless=True)
        try:
            yield browser
        finally:
            browser.close()


@pytest.fixture
def page(browser: Browser) -> Generator[Page, None, None]:
    page = browser.new_page()
    try:
        yield page
    finally:
        page.close()


@pytest.mark.parametrize("wrapper", ["", "main", "div class='content-body'"])
@pytest.mark.parametrize("nested", [False, True])
def test_multiple_articles_are_all_returned(
    page: Page, wrapper: str, nested: bool
) -> None:
    comment = "<article>A nested comment</article>" if nested else ""
    posts = "".join(
        f"<article class='article-content'><h2>Post {i}</h2><p>Body {i}</p>{comment}</article>"
        for i in (1, 2, 3)
    )
    if wrapper:
        posts = f"<{wrapper}>{posts}</{wrapper.split()[0]}>"
    page.set_content(
        f"<html><body><nav>Navigation noise</nav>{posts}<footer>Footer noise</footer></body></html>"
    )
    content = _extract_main_content(page)
    for i in (1, 2, 3):
        assert f"Post {i}" in content
        assert f"Body {i}" in content
    assert "Navigation noise" not in content
    assert "Footer noise" not in content


def test_body_without_content_candidates_removes_hidden_noise(page: Page) -> None:
    page.set_content(
        "<body><p>Visible body text</p>"
        "<div aria-hidden='true'>Hidden noise</div></body>"
    )
    content = _extract_main_content(page)
    assert "Visible body text" in content
    assert "Hidden noise" not in content


def test_single_article_remains_preferred_over_body(page: Page) -> None:
    page.set_content(
        "<body><p>Outside noise</p><article><h2>The article</h2>Body</article></body>"
    )
    content = _extract_main_content(page)
    assert "The article" in content
    assert "Outside noise" not in content


@pytest.mark.parametrize("delayed", [False, True])
@pytest.mark.parametrize("tag", ["article", "div class='content-body'"])
def test_nested_content_keeps_outer_container(
    page: Page, tag: str, delayed: bool
) -> None:
    closing_tag = tag.split()[0]
    post = (
        f"<{tag}><h1>The post</h1><p>Post body</p>"
        f"<section><{tag}>Nested comment</{closing_tag}></section></{closing_tag}>"
    )
    if delayed:
        page.set_content(
            "<body><p>Outside noise</p><script>setTimeout(() => {"
            f"document.body.insertAdjacentHTML('beforeend', `{post}`)"
            "}, 100)</script></body>"
        )
    else:
        page.set_content(f"<body><p>Outside noise</p>{post}</body>")
    content = _extract_main_content(page)
    assert "The post" in content
    assert "Post body" in content
    assert "Nested comment" in content
    assert "Outside noise" not in content


@pytest.mark.parametrize("delayed", [False, True])
@pytest.mark.parametrize("shared_wrapper", [False, True])
def test_later_selector_cannot_drop_another_article(
    page: Page, delayed: bool, shared_wrapper: bool
) -> None:
    posts = (
        '<article class="article-content">First post</article>'
        "<article>Last post</article>"
    )
    if shared_wrapper:
        posts = f'<div class="article-content">{posts}</div>'
    if delayed:
        page.set_content(
            "<body><p>Outside noise</p><script>setTimeout(() => {"
            f"document.body.insertAdjacentHTML('beforeend', `{posts}`)"
            "}, 100)</script></body>"
        )
    else:
        page.set_content(f"<body><p>Outside noise</p>{posts}</body>")
    content = _extract_main_content(page)
    assert "First post" in content
    assert "Last post" in content
    if shared_wrapper:
        assert "Outside noise" not in content


@pytest.mark.parametrize("tag", ["main", "div class='content-body'"])
def test_empty_sibling_does_not_disqualify_content(page: Page, tag: str) -> None:
    closing_tag = tag.split()[0]
    page.set_content(
        f"<body><p>Outside noise</p><{tag}><header><h1>The title</h1></header>"
        f"<p>Post body</p></{closing_tag}><{tag}></{closing_tag}></body>"
    )
    content = _extract_main_content(page)
    assert "The title" in content
    assert "Post body" in content
    assert "Outside noise" not in content


def test_present_articles_do_not_wait_for_spa_content(
    page: Page, monkeypatch: pytest.MonkeyPatch
) -> None:
    page.set_content(
        "<body><article>First post</article><article>Last post</article></body>"
    )
    waits: list[float] = []
    monkeypatch.setattr(page, "wait_for_timeout", waits.append)
    content = _extract_main_content(page)
    assert "First post" in content
    assert "Last post" in content
    assert not waits


def test_multiple_articles_after_spa_wait_are_all_returned(page: Page) -> None:
    page.set_content(
        "<body><script>setTimeout(() => {document.body.innerHTML = "
        "'<article>First post</article><article>Last post</article>'}, 100)</script></body>"
    )
    content = _extract_main_content(page)
    assert "First post" in content
    assert "Last post" in content


@pytest.mark.parametrize("delayed", [False, True])
def test_rejected_unique_container_remains_required(page: Page, delayed: bool) -> None:
    posts = (
        '<div class="main-content"><article>A</article><article>B</article></div>'
        '<div class="content-body">Intro C</div>'
    )
    if delayed:
        page.set_content(
            "<body><script>setTimeout(() => {"
            f"document.body.insertAdjacentHTML('beforeend', `{posts}`)"
            "}, 100)</script></body>"
        )
    else:
        page.set_content(f"<body>{posts}</body>")
    content = _extract_main_content(page)
    assert "<article>A</article>" in content
    assert "<article>B</article>" in content
    assert "Intro C" in content


@pytest.mark.parametrize("footer_class", ["", ' class="footer"'])
def test_body_fallback_preserves_article_footers(page: Page, footer_class: str) -> None:
    posts = "".join(
        f"<article><header>Post {i}</header><p>Body {i}</p>"
        f"<footer{footer_class}>Posted by Author {i} · tags · "
        f'<a href="/post-{i}">Read more {i}</a></footer></article>'
        for i in (1, 2)
    )
    page.set_content(
        f"<body><nav>Navigation noise</nav>{posts}"
        f"<footer{footer_class}>Site footer noise</footer></body>"
    )
    content = _extract_main_content(page)
    for i in (1, 2):
        assert f"Post {i}" in content
        assert f"Body {i}" in content
        assert f"Posted by Author {i}" in content
        assert f'href="/post-{i}"' in content
        assert f"Read more {i}" in content
    assert "Navigation noise" not in content
    assert "Site footer noise" not in content


@pytest.mark.parametrize("tag", ["article", 'div class="content-body"'])
@pytest.mark.parametrize("noise_ancestor", [False, True])
def test_fallback_cleanup_preserves_content_candidates(
    page: Page, tag: str, noise_ancestor: bool
) -> None:
    closing_tag = tag.split()[0]
    posts = "".join(
        f'<{tag}><header class="header">Title {i}</header><p>{i}</p>'
        f'<footer class="footer">Author {i}</footer></{closing_tag}>'
        for i in ("A", "B")
    )
    if noise_ancestor:
        posts = f'<div class="header">{posts}</div>'
    page.set_content(
        f"<body><header>Site title noise</header>{posts}"
        '<footer class="footer">Site footer noise</footer></body>'
    )
    content = _extract_main_content(page)
    for i in ("A", "B"):
        assert f"Title {i}" in content
        assert f"Author {i}" in content
    assert "Site title noise" not in content
    assert "Site footer noise" not in content
