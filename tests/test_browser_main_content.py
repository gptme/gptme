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
def test_multiple_articles_are_all_returned(page: Page, wrapper: str) -> None:
    posts = "".join(
        f"<article class='article-content'><h2>Post {i}</h2><p>Body {i}</p></article>"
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


def test_single_article_remains_preferred_over_body(page: Page) -> None:
    page.set_content(
        "<body><p>Outside noise</p><article><h2>The article</h2>Body</article></body>"
    )
    content = _extract_main_content(page)
    assert "The article" in content
    assert "Outside noise" not in content


def test_multiple_articles_after_spa_wait_are_all_returned(page: Page) -> None:
    page.set_content(
        "<body><script>setTimeout(() => {document.body.innerHTML = "
        "'<article>First post</article><article>Last post</article>'}, 100)</script></body>"
    )
    content = _extract_main_content(page)
    assert "First post" in content
    assert "Last post" in content
