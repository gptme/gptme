import atexit
import json
import logging
import os
import re
import tempfile
import time
import urllib.parse
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from time import monotonic as _monotonic
from typing import TypeVar

from playwright.sync_api import (
    Browser,
    BrowserContext,
    ElementHandle,
    Page,
    Response,
)
from playwright.sync_api import (
    TimeoutError as PlaywrightTimeoutError,
)

from ..util.install import get_extras_install_command
from ..util.workspace import current_workspace
from ._browser_format import format_snapshot as _format_snapshot
from ._browser_thread import (
    BrowserThread,
    _is_connection_error,
    get_context_options,
    set_storage_state_override,
)
from ._computer_gate import sensitive_action_gate
from ._url_safety import PdfResponse, _validate_entry_url, _validate_page_url

_browser: BrowserThread | None = None
# Console logs from each conversation's most recent page load, keyed by
# conversation. A single process-wide slot let one conversation's load replace
# another's between the ownership check and the response read in read_logs(),
# so a caller could receive another conversation's private logs.
_last_logs: dict[str | None, dict] = {}
# Bound the per-conversation map: a long-lived server would otherwise keep one
# entry per conversation it ever served.
_MAX_LOG_ENTRIES = 8
# Persistent page state for interactive browsing (open_page/click/fill/scroll)
_current_page: Page | None = None
_current_context: BrowserContext | None = None
# Conversation that owns the live interactive or CDP session. None is the CLI/test
# slot. Reuse is allowed only when this matches the caller.
_session_owner: str | None = None
# The provider owns its default context and can return the same object/state
# after a CDP reconnect. Retain this lease across BrowserThread restarts.
# A tuple distinguishes a CLI owner (None) from an unclaimed context.
_provider_context_lease: tuple[str | None] | None = None
_provider_context_retired = False
logger = logging.getLogger(__name__)
_inline_data_image = re.compile(r"!\[[^\]]*\]\(data:image[^)]*\)")


def _is_cdp_connection() -> bool:
    """Check if the active browser was connected via CDP (reuse existing window)."""
    return _browser is not None and _browser.cdp_url is not None


@dataclass
class _ManagedPage:
    """A page with optional context ownership for proper cleanup.

    For CDP connections the existing context is reused (new tab, not window),
    so ``_owned_context`` is ``None`` and ``close()`` only closes the tab.
    For launched browsers we create and own an isolated context.
    """

    page: Page
    _owned_context: BrowserContext | None = None

    def close(self) -> None:
        try:
            self.page.close()
        except Exception:
            pass
        if self._owned_context is not None:
            try:
                self._owned_context.close()
            except Exception:
                pass


# Playwright's navigation/load-state default is 30s, longer than the browser
# thread's whole-operation TIMEOUT (20s). Keep one navigation, plus the short
# best-effort network-idle wait below, inside that budget (gptme/gptme#5126).
NAVIGATION_TIMEOUT_MS = 12_000
NETWORK_IDLE_TIMEOUT_MS = 3_000
# Interactive navigation is followed only by the ARIA snapshot, so it may use
# more of the budget. It is set at the shared goto() so replacement tabs get it.
INTERACTIVE_NAVIGATION_TIMEOUT_MS = 16_000
# A navigation that timed out has used most of the budget; bound the fallback
# snapshot to what is left.
TIMED_OUT_SNAPSHOT_TIMEOUT_MS = 3_000


def _uses_provider_default_context() -> bool:
    return (
        _browser is not None
        and getattr(_browser, "cdp_use_default_context", False) is True
    )


def _owns_provider_context_lease() -> bool:
    return (
        _uses_provider_default_context()
        and not _provider_context_retired
        and _provider_context_lease == (_conversation_key(),)
    )


def _require_provider_context_owner() -> None:
    if (
        _uses_provider_default_context()
        and _provider_context_lease is not None
        and not _owns_provider_context_lease()
    ):
        raise RuntimeError(
            "The hosted CDP default context cannot be reset or shared between "
            "conversations. Start a fresh dedicated provider session and gptme "
            "process, or use a browser with isolated contexts."
        )


def _track_borrowed_page(page: Page) -> None:
    """Register a gptme tab in a borrowed context, and any popups it opens.

    Popups (``target="_blank"`` links, ``window.open``) are followed through
    ``page.on("popup")`` rather than ``context.on("page")``, so tabs the
    provider's user opens in the same context are never closed by gptme.
    """
    if _browser is None:
        return
    _browser._borrowed_pages = [
        p for p in _browser._borrowed_pages if not p.is_closed()
    ]
    _browser._borrowed_pages.append(page)
    page.on("popup", _track_borrowed_page)


def _new_page_in_context(context: BrowserContext) -> Page:
    """Open a tab and track it when gptme borrows the session context."""
    page = context.new_page()
    if (
        _browser is not None
        and context is _browser._session_context
        and not _browser._session_context_owned
    ):
        _track_borrowed_page(page)
    return page


def _create_page(browser: Browser, **context_kwargs) -> _ManagedPage:
    """Create a page, reusing the session context for CDP connections.

    CDP mode  → opens a new **tab** in a session context so that parallel gptme
    instances sharing the same local Chrome don't collide. A remote provider
    already owns a default context and may not support creating another one, so
    its context is reused instead. The shared context already carries the
    default locale/geolocation; per-call request headers are applied to the
    individual tab.
    Launched  → creates an isolated context with the given options.
    """
    global _session_owner, _provider_context_lease
    if _is_cdp_connection() and _browser is not None:
        _require_provider_context_owner()
        # One-shot reads share CDP authentication too. Check and stamp ownership
        # here so read_url() -> open_page() preserves only the caller's session.
        if not _session_belongs_to_caller():
            _close_current_page()
        ctx = _browser._session_context
        if ctx is None:
            # Explicit resets discard authentication; rebuild lazily for all
            # entry points, including read_url() without an interactive page.
            reused_remote_context = False
            if _uses_provider_default_context():
                contexts = browser.contexts
                if contexts:
                    if "storage_state" in get_context_options():
                        raise RuntimeError(
                            "Saved browser state is not supported in a hosted "
                            "CDP default context."
                        )
                    _provider_context_lease = (_conversation_key(),)
                    ctx = contexts[0]
                    reused_remote_context = True
            if ctx is None:
                ctx = browser.new_context(**get_context_options())
            _browser._session_context = ctx
            _browser._session_context_owned = not reused_remote_context
        _session_owner = _conversation_key()
        page = _new_page_in_context(ctx)
        page.set_default_navigation_timeout(NAVIGATION_TIMEOUT_MS)
        headers = context_kwargs.get("extra_http_headers")
        if headers:
            page.set_extra_http_headers(headers)
        return _ManagedPage(page=page, _owned_context=None)

    context = browser.new_context(**context_kwargs)
    page = context.new_page()
    page.set_default_navigation_timeout(NAVIGATION_TIMEOUT_MS)
    return _ManagedPage(page=page, _owned_context=context)


def _restart_browser() -> None:
    """Restart the browser by resetting the global instance"""

    global _browser, _current_page, _current_context, _session_owner
    start_time = time.time()

    # Clear persistent page globals — after a restart, old Page/BrowserContext objects
    # are dead. Resetting here ensures callers get a clear "no page open" error rather
    # than silently failing with a low-level Playwright "Target closed" error.
    _current_page = None
    _current_context = None
    _session_owner = None
    # Captured console logs belong to pages the restart closes.
    _last_logs.clear()

    if _browser is not None:
        try:
            logger.debug("Stopping old browser instance...")
            _browser.stop()
            logger.debug(f"Browser stopped in {time.time() - start_time:.2f}s")
        except Exception:
            logger.debug("Error stopping old browser instance")
        _browser = None

    logger.debug(f"Browser restart completed in {time.time() - start_time:.2f}s")


def get_browser() -> BrowserThread:
    global _browser
    if _browser is None:
        _browser = BrowserThread()
        atexit.register(_browser.stop)
    return _browser


T = TypeVar("T")


def _execute_with_retry(
    func: Callable[..., T], *args, max_retries: int = 1, **kwargs
) -> T:
    """Execute a browser function with automatic retry on connection failures"""
    last_error: Exception | None = None

    for attempt in range(max_retries + 1):
        try:
            browser = get_browser()
            return browser.execute(func, *args, **kwargs)

        except Exception as e:
            last_error = e

            if _is_connection_error(e) and attempt < max_retries:
                logger.info("Browser connection failed, restarting browser...")
                _restart_browser()
                continue
            break

    # last_error will never be None here since we only break after setting it
    assert last_error is not None
    raise last_error


# Navigation and PDF fetching share a budget below the browser thread's 20s
# TIMEOUT, leaving time to close the page and return the outside-browser fallback.
_PDF_LOAD_BUDGET = 15
_PDF_WAIT = 8


def _pdf_bytes(page: Page, url: str, deadline: float) -> bytes | None:
    """Fetch a PDF with the page's cookies and user agent; None if that fails.

    The page load itself can't be used: depending on the browser it ends in a
    download or in a PDF viewer, and the viewer doesn't hand out the file.
    """
    remaining = min(_PDF_WAIT, deadline - _monotonic())
    if remaining <= 0:
        return None
    try:
        # No redirects: only this address was checked against the allowlist.
        answer = page.context.request.get(
            url, max_redirects=0, timeout=remaining * 1000
        )
        return answer.body() if answer.ok else None
    except Exception as e:
        logger.debug("Could not fetch the PDF from the browser: %s", e)
        return None


def _load_page(browser: Browser, url: str) -> tuple[str, bool]:
    """Load a page and return its content plus whether it is Markdown.

    Raises ``PdfResponse`` when the server answered with a PDF: the browser
    shows no text for one, so the caller has to read it as a PDF.
    """
    global _last_logs

    pdf_deadline = _monotonic() + _PDF_LOAD_BUDGET
    managed = _create_page(
        browser,
        **get_context_options(),
        extra_http_headers={
            # Prefer markdown and plaintext over HTML for better LLM consumption
            # Quality values (q) indicate preference order
            "Accept": "text/markdown, text/plain, text/html;q=0.9, */*;q=0.8"
        },
    )
    page = managed.page

    logger.info(f"Loading page: {url}")

    # Always capture logs
    logs = []
    page_errors = []

    def on_console(msg):
        logs.append(
            {
                "type": msg.type,
                "text": msg.text,
                "location": f"{msg.location.get('url', 'unknown')}:{msg.location.get('lineNumber', 'unknown')}:{msg.location.get('columnNumber', 'unknown')}"
                if msg.location
                else "unknown",
            }
        )

    def on_page_error(error):
        page_errors.append(f"Page error: {error}")

    page.on("console", on_console)
    page.on("pageerror", on_page_error)

    # page.goto() raises for a download, so note the answer as it comes in.
    documents: list[Response] = []

    def on_response(response):
        request = response.request
        if request.is_navigation_request() and request.frame == page.main_frame:
            documents.append(response)

    page.on("response", on_response)

    # Navigate to the page
    nav_response = None
    try:
        nav_response = page.goto(url)
    except Exception as e:
        page_errors.append(f"Navigation error: {e}")
        # Don't re-raise, just capture the error
    else:
        try:
            _wait_for_network_idle(page)
        except Exception as e:
            page_errors.append(f"Navigation error: {e}")

    content_type = nav_response.headers.get("content-type", "") if nav_response else ""
    is_markdown = content_type.partition(";")[0].strip().lower() == "text/markdown"

    document = nav_response or (documents[-1] if documents else None)
    pdf_url = None
    if document is not None and document.ok:
        document_type = document.headers.get("content-type", "")
        if document_type.partition(";")[0].strip().lower() == "application/pdf":
            pdf_url = document.url

    try:
        # A server redirect, meta-refresh, or JS navigation can land on a host
        # outside the allowlist; re-check the live document URL (page.url, not
        # nav_response.url which only reflects the initial response) so redirected
        # content is never returned. Checked unconditionally: page.goto can
        # raise after a redirect (e.g. the final response fails), leaving
        # page.url on the redirected host with nav_response still None.
        # Raises ValueError if blocked. Runs inside this try so the finally
        # below still closes the managed page.
        owner = _conversation_key()
        try:
            # A PDF can end in a download, which leaves page.url at about:blank.
            _validate_page_url(pdf_url or page.url)
        except ValueError:
            # Keep nothing from a blocked landing page: its console output and
            # page errors can both carry internal host names or token-bearing
            # text. Drop the caller's previous entry too, so a read_logs() after
            # the failed load cannot return an older page's logs either.
            _last_logs.pop(owner, None)
            raise

        # Re-assign through a pop so the key moves to the end of the insertion
        # order: eviction below is FIFO, and a hot conversation must not be
        # retired just because it has held a key for a long time.
        _last_logs.pop(owner, None)
        _last_logs[owner] = {"logs": logs, "errors": page_errors, "url": url}
        while len(_last_logs) > _MAX_LOG_ENTRIES:
            _last_logs.pop(next(iter(_last_logs)))

        if pdf_url:
            raise PdfResponse(url, _pdf_bytes(page, pdf_url, pdf_deadline))

        # Server returned markdown directly — preserve source whitespace and skip HTML extraction
        if is_markdown:
            return page.text_content("body") or "", True
        # Otherwise extract main content HTML for html_to_markdown conversion
        return _extract_main_content(page), False
    finally:
        managed.close()


def _extract_main_content(page: Page) -> str:
    """Extract main content from a page, stripping noise like nav, sidebar, footer.

    This reduces token waste and improves LLM consumption by focusing on actual content.
    """
    # Selectors for main content areas (in priority order)
    content_selectors = [
        "main",
        "[role='main']",
        "article",
        # GitHub-specific
        ".markdown-body",
        ".blob-wrapper",
        # Generic
        ".content-body",
        "#content",
        ".main-content",
        ".article-content",
        # GitHub SPA containers
        "#repo-content-pjax-container",
        ".repository-content",
        "[data-pjax-container]",
    ]

    # Selectors for noise elements to remove when falling back to body
    noise_selectors = [
        "nav",
        "header:not(article header)",
        "footer",
        "aside",
        ".sidebar",
        ".navigation",
        ".nav",
        ".menu",
        ".header",
        ".footer",
        ".toc",
        ".table-of-contents",
        "script",
        "style",
        "noscript",
        ".clipboard-copy",
        ".share-button",
        ".social-share",
        "[aria-hidden='true']",
        # GitHub noise
        ".gh-header",
        ".repohead",
        ".file-navigation",
        ".BtnGroup",
        ".d-none",
        "[data-hide-on-error]",
    ]

    # Only a unique outermost container can stand for the page. Nested matches
    # belong to it; sibling articles or content classes must not be discarded.
    main_content = None
    found_content_selector = False
    # For SPAs, retry once if no non-empty content candidates have appeared.
    for attempt in range(2):
        if attempt:
            try:
                page.wait_for_timeout(1000)
            except Exception:
                pass
        required_content: list[ElementHandle] = []
        for selector in content_selectors:
            try:
                matches = page.query_selector_all(
                    f"{selector}:not({selector} {selector})"
                )
                matches = [match for match in matches if match.inner_text().strip()]
                if len(matches) != 1:
                    required_content.extend(matches)
                    continue
                elem = matches[0]
                # A later wrapper must contain every earlier unselected match,
                # rather than narrowing the page to just one sibling.
                if required_content and not elem.evaluate(
                    "(el, others) => others.every(other => el.contains(other))",
                    required_content,
                ):
                    required_content.append(elem)
                    continue
                main_content = elem
                found_content_selector = True
                logger.debug(f"Found main content with selector: {selector}")
                break
            except Exception:
                continue
        if found_content_selector or required_content:
            break

    if main_content is None:
        # Fall back to body
        main_content = page.query_selector("body")
        logger.debug("No main content selector found, using body")

    if main_content is None:
        return ""

    # If we found a dedicated content selector, return that directly (already clean)
    if found_content_selector:
        return main_content.inner_html()

    # Fell back to body: strip noise outside the candidate content containers.
    # Keep their descendants, as with a unique match, and their ancestors.
    for selector in noise_selectors:
        try:
            page.evaluate(
                """([selector, candidates]) => {
                    document.querySelectorAll(selector).forEach((el) => {
                        if (!candidates.some(candidate =>
                            candidate.contains(el) || el.contains(candidate))) {
                            el.remove();
                        }
                    });
                }""",
                [selector, required_content],
            )
        except Exception:
            pass
    try:
        return page.inner_html("body")
    except Exception as e:
        logger.warning(f"Error getting body after noise removal: {e}")
        return main_content.inner_html()


def read_url(url: str) -> str:
    """Read the text of a webpage and return the text in Markdown format."""
    _validate_entry_url(url)
    body_content, is_markdown = _execute_with_retry(_load_page, url)
    if is_markdown:
        text = _inline_data_image.sub("", body_content)
    else:
        text = html_to_markdown(body_content)
    if not text.strip():
        # A failed load or a download leaves an empty page; an empty answer
        # would look like a page with nothing on it.
        entry = _last_logs.get(_conversation_key())
        errors = entry["errors"] if entry and entry["url"] == url else []
        if errors:
            return f"Error: no text could be read from {url}\n" + "\n".join(errors)
    return text


def read_logs() -> str:
    """Read browser console logs from this conversation's last read URL."""
    # Read the caller's entry once: another conversation's page load replaces
    # only its own slot, and a single local snapshot keeps the ownership check
    # and the response consistent.
    entry = _last_logs.get(_conversation_key())

    if entry is None or not entry["url"]:
        return "No URL has been read yet."

    result = [f"=== Logs for {entry['url']} ==="]

    if entry["logs"]:
        result.append("\n=== Console Logs ===")
        result.extend(
            f"[{log['type'].upper()}] {log['text']} ({log['location']})"
            for log in entry["logs"]
        )

    if entry["errors"]:
        result.append("\n=== Page Errors ===")
        result.extend(entry["errors"])

    if not entry["logs"] and not entry["errors"]:
        result.append("\nNo logs or errors captured.")

    return "\n".join(result)


def _search_google(browser: Browser, query: str) -> str:
    query = urllib.parse.quote(query)
    url = f"https://www.google.com/search?q={query}&hl=en"
    # Search hits a fixed host, but it is still web access: honour the allowlist.
    _validate_entry_url(url)

    managed = _create_page(browser, **get_context_options())
    page = managed.page
    try:
        page.goto(url)
        _validate_page_url(page.url)

        els = _list_clickable_elements(page)
        for el in els:
            if "Accept all" in el.text:
                el.element.click()
                logger.debug("Accepted Google terms")
                break

        # Check for CAPTCHA/bot detection before parsing results
        body_text = page.inner_text("body")
        if "unusual traffic" in body_text.lower() or "not a robot" in body_text.lower():
            logger.error("Google CAPTCHA detected")
            return "Error: Google detected automated access and is showing a CAPTCHA. Try using 'perplexity' as the search engine instead: search(query, 'perplexity')"
        return _list_results_google(page, body_text)
    finally:
        managed.close()


def search_google(query: str) -> str:
    return _execute_with_retry(_search_google, query)


def _search_duckduckgo(browser: Browser, query: str) -> str:
    query = urllib.parse.quote_plus(query)
    url = f"https://html.duckduckgo.com/html?q={query}"
    # Search hits a fixed host, but it is still web access: honour the allowlist.
    _validate_entry_url(url)

    managed = _create_page(browser, **get_context_options())
    page = managed.page
    try:
        page.goto(url)
        _validate_page_url(page.url)
        return _list_results_duckduckgo(page)
    finally:
        managed.close()


def search_duckduckgo(query: str) -> str:
    return _execute_with_retry(_search_duckduckgo, query)


@dataclass
class Element:
    type: str
    text: str
    name: str
    href: str | None
    element: ElementHandle
    selector: str

    @classmethod
    def from_element(cls, element: ElementHandle):
        return cls(
            type=element.evaluate("el => el.type"),
            text=element.evaluate("el => el.innerText"),
            name=element.evaluate("el => el.name"),
            href=element.evaluate("el => el.href"),
            element=element,
            selector=element.evaluate(
                """el => {
                    let s = el.tagName.toLowerCase();
                    if (el.id) return s + '#' + el.id;
                    if (el.className && typeof el.className === 'string')
                        s += '.' + el.className.trim().split(/\\s+/).join('.');
                    return s;
                }"""
            ),
        )


def _list_clickable_elements(page, selector=None) -> list[Element]:
    # filter by selector
    if selector:
        selector = f"{selector} button, {selector} a"
    else:
        selector = "button, a"

    # List all clickable buttons
    clickable = page.query_selector_all(selector)
    return [Element.from_element(el) for el in clickable]


@dataclass
class SearchResult:
    title: str
    url: str
    description: str | None = None


def titleurl_to_list(results: list[SearchResult]) -> str:
    s = ""
    for i, r in enumerate(results):
        s += f"\n{i + 1}. {r.title} ({r.url})"
        if r.description:
            s += f"\n   {r.description}"
    return s.strip()


def _list_results_google(page, body_text: str | None = None) -> str:
    # fetch the results (elements with .g class)
    results = page.query_selector_all(".g")
    if not results:
        logger.error("No search results found")
        if body_text is None:
            body_text = page.inner_text("body")
        logger.debug(f"{body_text=}")
        return "Error: No search results found. Google may be blocking automated access. Try using 'perplexity' as the search engine instead: search(query, 'perplexity')"

    # list results
    hits = []
    for result in results:
        url = result.query_selector("a").evaluate("el => el.href")
        h3 = result.query_selector("h3")
        if h3:
            title = h3.inner_text()
            # desc has data-sncf attribute
            desc_el = result.query_selector("[data-sncf]")
            desc = (desc_el.inner_text().strip().split("\n")[0]) if desc_el else ""
            hits.append(SearchResult(title, url, desc))
    return titleurl_to_list(hits)


def _list_results_duckduckgo(page) -> str:
    body_text = page.inner_text("body")
    if "Unfortunately, bots use DuckDuckGo too" in body_text:
        logger.error("Blocked by DuckDuckGo bot detection")
        logger.debug(f"{body_text=}")
        return "Error: DuckDuckGo detected automated access. Try using 'perplexity' as the search engine instead: search(query, 'perplexity')"
    if "complete the following challenge" in body_text.lower():
        logger.error("DuckDuckGo showing CAPTCHA")
        return "Error: DuckDuckGo is showing a CAPTCHA challenge. Try using 'perplexity' as the search engine instead: search(query, 'perplexity')"

    # fetch the results
    sel_results = "div#links"
    results = page.query_selector(sel_results)
    if not results:
        logger.error(f"Unable to find selector `{sel_results}` with results")
        logger.debug(f"{body_text=}")
        return "Error: DuckDuckGo page structure changed or blocked. Try using 'perplexity' as the search engine instead: search(query, 'perplexity')"
    results = results.query_selector_all(".result")
    if not results:
        logger.error("Unable to find selector `.result` in results")
        logger.debug(f"{body_text=}")
        return "Error: DuckDuckGo page structure changed. Try using 'perplexity' as the search engine instead: search(query, 'perplexity')"

    # list results
    hits = []
    for result in results:
        url = result.query_selector("a").evaluate("el => el.href")
        h2 = result.query_selector("h2")
        if h2:
            title = h2.inner_text()
            desc = result.query_selector("span").inner_text().strip().split("\n")[0]
            hits.append(SearchResult(title, url, desc))
    return titleurl_to_list(hits)


def _wait_for_network_idle(
    page: Page, budget_ms: float = NETWORK_IDLE_TIMEOUT_MS
) -> None:
    """Give scripts a moment to fill a loaded page.

    Best effort: pages that keep polling or streaming never reach network idle,
    and the loaded document is still worth reading.
    """
    timeout = min(NETWORK_IDLE_TIMEOUT_MS, budget_ms)
    if timeout <= 0:  # Playwright reads 0 as "no timeout"
        return
    try:
        _validate_page_url(page.url)
    except ValueError:
        # A redirect landed outside the allowlist: don't let that page's scripts
        # run on. The caller's own check rejects it.
        return
    try:
        page.wait_for_load_state("networkidle", timeout=timeout)
    except PlaywrightTimeoutError:
        pass


def _get_aria_snapshot(browser: Browser, url: str) -> str:
    """Load a page and return its ARIA accessibility snapshot."""
    managed = _create_page(
        browser,
        locale="en-US",
    )
    page = managed.page
    try:
        page.goto(url)  # waits for the "load" state
        _wait_for_network_idle(page)
        # A redirect can land outside the allowlist; reject the final URL.
        _validate_page_url(page.url)
        snapshot = page.locator("body").aria_snapshot()
        if not snapshot:
            return "Error: Could not get accessibility snapshot for this page."
        return _format_snapshot(snapshot, page.url, page.title())
    finally:
        managed.close()


def aria_snapshot(url: str) -> str:
    """Get the ARIA accessibility snapshot of a webpage."""
    logger.info(f"Getting ARIA snapshot of '{url}'")
    _validate_entry_url(url)
    return _execute_with_retry(_get_aria_snapshot, url)


# --- Interactive browser functions (persistent page state) ---


def _close_current_page() -> None:
    """Close the current persistent page and owned context if open.

    Explicit close retires a borrowed context separately. This helper drops
    handles and closes only contexts owned by gptme.
    """
    global _current_page, _current_context, _session_owner
    if _current_page is not None:
        try:
            _current_page.close()
        except Exception:
            pass
        _current_page = None
    if _current_context is not None:
        try:
            _current_context.close()
        except Exception:
            pass
        _current_context = None
    if _is_cdp_connection() and _browser is not None:
        # Reset authentication together with ownership, including explicit close.
        ctx = _browser._session_context
        owned = getattr(_browser, "_session_context_owned", True)
        _browser._session_context = None
        _browser._session_context_owned = True
        if ctx is not None:
            if owned:
                try:
                    ctx.close()
                except Exception:
                    pass
    _session_owner = None


def _cleanup_failed_page() -> None:
    """Drop a failed tab without retiring its caller's hosted session."""
    if (
        _owns_provider_context_lease()
        and _browser is not None
        and not _browser._session_context_owned
    ):
        _drop_current_page_handle()
    else:
        _close_current_page()


def _conversation_key() -> str | None:
    """Return the calling conversation id, or None for CLI/tests."""
    from gptme.hooks import current_conversation_id

    return current_conversation_id.get()


def _session_belongs_to_caller() -> bool:
    """True if the live interactive session may be reused by this caller."""
    return _session_owner == _conversation_key()


def _require_session_owner() -> None:
    """Reject access to another conversation's live page or authentication."""
    if not _session_belongs_to_caller():
        raise RuntimeError(
            "Browser session belongs to another conversation. Call open_page(url) "
            "to start a new session."
        )


def _interactive_page_is_live() -> bool:
    """Return True if the interactive page handle can be navigated."""
    if _current_page is None:
        return False
    try:
        return not _current_page.is_closed()
    except Exception:
        return False


def _live_interactive_context() -> BrowserContext | None:
    """Return the current interactive context that should survive navigation.

    Launched browsers own ``_current_context``. CDP reuses the session context
    without taking ownership (``_current_context`` stays None).
    """
    if _current_context is not None:
        return _current_context
    if _is_cdp_connection() and _browser is not None:
        return _browser._session_context
    return None


def _drop_current_page_handle() -> None:
    """Close the current page without discarding the session context."""
    global _current_page
    if _current_page is not None:
        try:
            _current_page.close()
        except Exception:
            pass
        _current_page = None


def _goto_and_snapshot(url: str) -> str:
    """Navigate the current interactive page and return its ARIA snapshot."""
    page = _current_page
    if page is None:
        raise RuntimeError("No page is currently open")
    committed = False
    deadline = _monotonic() + INTERACTIVE_NAVIGATION_TIMEOUT_MS / 1000
    try:
        # Unlike framenavigated, goto's commit wait cannot be satisfied by a
        # same-document URL update in the old page while the request is pending.
        page.goto(url, wait_until="commit", timeout=INTERACTIVE_NAVIGATION_TIMEOUT_MS)
        committed = True
        # Share one budget between the commit and load waits. A zero timeout
        # disables Playwright's deadline, so keep the remaining wait positive.
        remaining_ms = max(1, (deadline - _monotonic()) * 1000)
        page.wait_for_load_state("load", timeout=remaining_ms)
        _wait_for_network_idle(page, budget_ms=(deadline - _monotonic()) * 1000)
        # A redirect may land outside the allowlist; reject the final URL.
        _validate_page_url(page.url)
    except PlaywrightTimeoutError as e:
        # A slow resource can hold the load event past the budget after the
        # document has committed. Closing the session here would log the user
        # out, so keep it: read the committed page (_page_snapshot enforces the
        # allowlist on the live URL), or report the timeout if nothing loaded.
        if not committed:
            # Playwright stopped waiting, but the browser may still commit this
            # navigation later. Leaving that tab live would let the next
            # click_element()/fill_element() act on an ambiguous page, so drop
            # the tab while keeping the session context (and its login).
            _drop_current_page_handle()
            raise RuntimeError(f"Timed out navigating to {url}: {e}") from e
        logger.info(f"Load event for '{url}' timed out; reading committed page")
        try:
            return _page_snapshot(timeout_ms=TIMED_OUT_SNAPSHOT_TIMEOUT_MS)
        except ValueError:
            # Allowlist enforcement already closed the page; keep its signal.
            raise
        except Exception as snapshot_error:
            # Say the navigation committed and the session survived, so the
            # agent calls snapshot_page() instead of retrying the navigation.
            raise RuntimeError(
                f"Navigated to {url} but the load event timed out and the "
                f"snapshot failed: {snapshot_error}"
            ) from snapshot_error
    except Exception as e:
        _cleanup_failed_page()
        if isinstance(e, ValueError):
            raise
        raise RuntimeError(f"Failed to navigate to {url}: {e}") from e
    return _page_snapshot()


def _page_snapshot(timeout_ms: float | None = None) -> str:
    """Get ARIA snapshot of the current persistent page."""
    if _current_page is None:
        raise RuntimeError("No page is currently open")
    # Never surface content from a page that has left the allowlist.
    _enforce_current_page_allowlist()
    body = _current_page.locator("body")
    snapshot = (
        body.aria_snapshot()
        if timeout_ms is None
        else body.aria_snapshot(timeout=timeout_ms)
    )
    if not snapshot:
        raise RuntimeError("Could not get accessibility snapshot.")
    return _format_snapshot(snapshot, _current_page.url, _current_page.title())


def _read_page_text(browser: Browser) -> str:
    """Read the text content of the current persistent page as Markdown."""
    _require_session_owner()
    if _current_page is None:
        raise RuntimeError("No page is open. Call open_page(url) first.")
    # The page may have navigated away from the allowlist since it was opened.
    _enforce_current_page_allowlist()
    body_html = _current_page.inner_html("body")
    return html_to_markdown(body_html)


def read_page_text() -> str:
    """Read the full text content of the current interactive page as Markdown.

    Returns the page content converted to Markdown, preserving text formatting.
    Useful for reading article text, documentation, or other content after
    navigating with open_page()/click_element().
    """
    if _current_page is None:
        raise RuntimeError("No page is open. Call open_page(url) first.")
    logger.info("Reading text content of current page")
    return _execute_with_retry(_read_page_text)


def _open_page(browser: Browser, url: str) -> str:
    """Open a page for interactive browsing and return its ARIA snapshot.

    Ordinary navigation reuses the live interactive context so cookies and
    localStorage from login survive a second ``open_page()``. Explicit
    ``close_page()`` / ``load_browser_state()`` still reset or replace it by
    clearing the page/context globals first.
    """
    global _current_page, _current_context, _session_owner

    _require_provider_context_owner()
    if not _session_belongs_to_caller():
        _close_current_page()

    if _interactive_page_is_live():
        return _goto_and_snapshot(url)

    ctx = _live_interactive_context()
    if ctx is not None and _session_belongs_to_caller():
        # Page is gone; keep the session and open a new tab in it.
        _drop_current_page_handle()
        try:
            _current_page = _new_page_in_context(ctx)
        except Exception as e:
            _cleanup_failed_page()
            raise RuntimeError(f"Failed to navigate to {url}: {e}") from e
        _session_owner = _conversation_key()
        return _goto_and_snapshot(url)

    # First open, or after explicit close/reset/state replacement.
    _close_current_page()
    # No global Accept override: page-driven requests (e.g. EventSource) keep
    # their native headers. Markdown preference is only for one-shot read_url().
    managed = _create_page(browser, **get_context_options())
    # Store page/context for interactive use; don't auto-close via ManagedPage
    _current_page = managed.page
    _current_context = managed._owned_context
    _session_owner = _conversation_key()
    return _goto_and_snapshot(url)


def _do_close_page(browser: Browser) -> str:
    """Close the current page on the browser thread."""
    global _provider_context_retired
    if _owns_provider_context_lease():
        # An explicit close retires the lease even if reconnect already
        # dropped our handle to the provider's default context.
        _provider_context_retired = True
    else:
        _require_session_owner()
    _close_current_page()
    return "Page closed."


def _enforce_current_page_allowlist() -> None:
    """Close the interactive page and raise if it left the allowlist.

    A click, form submit, meta-refresh, or JS navigation can move an already
    open page to a host outside the allowlist. Called before any content from
    the page is returned to the agent.
    """
    if _current_page is None:
        return
    try:
        _validate_page_url(_current_page.url)
    except ValueError:
        _cleanup_failed_page()
        raise


def close_page() -> str:
    """Close the current interactive browsing page."""
    # A timed-out navigation drops the tab but keeps the session context, so
    # the context (not only the page) decides whether there is anything to close.
    # Only its owner may treat it as open; another conversation keeps getting the
    # friendly message instead of an ownership error from _do_close_page().
    owned_context = _current_context if _session_belongs_to_caller() else None
    if (
        _current_page is None
        and owned_context is None
        and not _owns_provider_context_lease()
        and not (
            _is_cdp_connection()
            and _browser is not None
            and _browser._session_context is not None
        )
    ):
        return "No page is currently open."
    return _execute_with_retry(_do_close_page)


def _do_save_browser_state(browser: Browser, path: str) -> str:
    """Save current browser session state (cookies + localStorage) to a JSON file."""
    _require_session_owner()
    ctx: BrowserContext | None = _current_context
    if ctx is None and _browser is not None and _browser._session_context is not None:
        # Do not export a provider-owned context's full external state.
        if not getattr(_browser, "_session_context_owned", True):
            raise RuntimeError(
                "Saving state from a hosted CDP default context is not supported."
            )
        ctx = _browser._session_context
    if ctx is None:
        raise RuntimeError(
            "No browser context is active. Call open_page(url) first to open a page "
            "and authenticate, then save the session state."
        )
    # Anchor at the session workspace without resolving the destination symlink:
    # publication must replace that directory entry, not its referent.
    resolved = current_workspace() / Path(path).expanduser()
    resolved.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=".gptme-state-", dir=resolved.parent)
    try:
        os.close(fd)
        # Establish privacy before Playwright writes any authentication bytes.
        os.chmod(temporary, 0o600)
        ctx.storage_state(path=temporary)
        # Replace the directory entry, not a destination symlink's referent.
        os.replace(temporary, resolved)
    finally:
        Path(temporary).unlink(missing_ok=True)
    return f"Browser session state saved to {resolved}"


def save_browser_state(path: str) -> str:
    """Save the current browser session state (cookies, localStorage) to a file.

    Captures the full authentication state of the active browser context so it can
    be restored in a future session via ``GPTME_BROWSER_STORAGE_STATE``.

    Typical workflow::

        # 1. Open the page and log in manually or via fill_element/click_element:
        open_page("https://x.com/login")
        fill_element("#username", "you@example.com")
        fill_element("#password", "hunter2")
        click_element("text=Log in")

        # 2. Verify you're logged in, then save the session:
        save_browser_state("~/.config/gptme/twitter-session.json")

        # 3. Future sessions load it automatically:
        #    export GPTME_BROWSER_STORAGE_STATE=~/.config/gptme/twitter-session.json
        # OR call load_browser_state() programmatically without a restart.

    Args:
        path: File path to write the session JSON. Parent directories are
              created automatically. ``~`` is expanded. State is staged privately
              and replaces the destination only after serialization succeeds.
              A destination symlink is replaced, not followed.

    Returns:
        Confirmation string with the absolute path where the state was saved.
    """
    logger.info("Saving browser session state to %s", path)
    return _execute_with_retry(_do_save_browser_state, path)


def _do_load_browser_state(browser: Browser | None, path: str) -> str:
    """Load a previously saved browser session state for use in the next open_page()."""
    global _session_owner

    if _uses_provider_default_context():
        # Adding a context is not safe to assume on a hosted endpoint, and
        # importing state into the default context would mutate shared storage.
        raise RuntimeError("Restoring browser state on hosted CDP is not supported.")

    resolved = current_workspace() / Path(path).expanduser()
    if not resolved.exists():
        raise FileNotFoundError(
            f"Browser state file not found: {resolved}\n"
            "Save a session first with save_browser_state(path), then reload."
        )

    # Read and prepare the candidate before changing any working session state.
    state = json.loads(resolved.read_text(encoding="utf-8"))
    if not isinstance(state, dict) or any(
        not isinstance(state.get(key, []), list) for key in ("cookies", "origins")
    ):
        raise ValueError("Browser state must contain cookie and origin lists")
    options = get_context_options()
    options["storage_state"] = state
    replacement = browser.new_context(**options) if browser is not None else None
    cdp = _is_cdp_connection() and _browser is not None
    if not cdp and replacement is not None:
        # Launched mode creates its actual context on the next open_page().
        # Closing this validation context can itself fail; keep the old page then.
        replacement.close()
    if cdp and replacement is None:
        raise ValueError("browser required in CDP mode")

    _close_current_page()
    set_storage_state_override(resolved)

    if cdp and _browser is not None:
        if _browser._session_context is not None:
            if getattr(_browser, "_session_context_owned", True):
                try:
                    _browser._session_context.close()
                except Exception:
                    pass
            _browser._session_context = None
            _browser._session_context_owned = True

        # CDP mode reuses a session context for future tabs; refresh it now so
        # the next open_page() does not keep using the pre-load cookies.
        _browser._session_context = replacement
        _browser._session_context_owned = True
        _session_owner = _conversation_key()
        return (
            f"Browser state loaded from {resolved}; CDP session context refreshed. "
            "Call open_page(url) to start a session with the restored cookies and localStorage."
        )

    return (
        f"Browser state loaded from {resolved}. "
        "Call open_page(url) to start a session with the restored cookies and localStorage."
    )


def load_browser_state(path: str) -> str:
    """Load a previously saved browser session (cookies, localStorage) from a file.

    This is the in-session complement to ``save_browser_state()``.  Instead of
    restarting gptme with ``GPTME_BROWSER_STORAGE_STATE``, call this function
    directly to restore authentication state without a process restart.

    After calling ``load_browser_state()``, call ``open_page(url)`` to start a
    new browser session with the restored cookies and localStorage.

    Typical workflow::

        # Session A — log in and save state:
        open_page("https://x.com/login")
        fill_element("#username", "you@example.com")
        fill_element("#password", "hunter2")
        click_element("text=Log in")
        save_browser_state("~/.config/gptme/twitter-session.json")

        # Session B (same process, or a new one) — restore state and tweet:
        load_browser_state("~/.config/gptme/twitter-session.json")
        open_page("https://x.com")           # opens already logged in
        click_element("text=What is happening?!")
        fill_element('[data-testid="tweetTextarea_0"]', "hello from gptme!")
        click_element('[data-testid="tweetButtonInline"]')

    Args:
        path: Path to the session JSON previously written by ``save_browser_state()``.
              ``~`` is expanded to the home directory.

    Returns:
        Confirmation string. The next ``open_page()`` will use the restored state.

    Raises:
        FileNotFoundError: If *path* does not exist.
    """
    logger.info("Loading browser session state from %s", path)
    return _execute_with_retry(_do_load_browser_state, path)


def open_page(url: str) -> str:
    """Open a page for interactive browsing. Returns ARIA accessibility snapshot.

    Use this instead of read_url() when you need to interact with the page
    (click buttons, fill forms, scroll). The page stays open for subsequent
    click_element(), fill_element(), and scroll_page() calls.

    Subsequent calls navigate the current interactive session, so cookies and
    localStorage from login survive. ``close_page()`` and
    ``load_browser_state()`` start a fresh context.
    """
    logger.info(f"Opening page for interaction: '{url}'")
    _validate_entry_url(url)
    return _execute_with_retry(_open_page, url)


def _click(browser: Browser, selector: str) -> str:
    """Click an element on the current page."""
    _require_session_owner()
    if _current_page is None:
        raise RuntimeError("No page is open. Call open_page(url) first.")
    _current_page.locator(selector).click(timeout=10000)
    # Wait for page to settle after click (navigation or dynamic update)
    try:
        _current_page.wait_for_load_state("domcontentloaded", timeout=5000)
    except PlaywrightTimeoutError:
        pass  # Timeout is fine — page may not navigate
    # The click may have navigated to a host outside the allowlist.
    _enforce_current_page_allowlist()
    return _page_snapshot()


def click_element(selector: str) -> str:
    """Click an element on the current page and return updated ARIA snapshot.

    Args:
        selector: Playwright selector to find the element. Supports:
            - CSS: "#submit-btn", ".nav-link", "button"
            - Text: "text=Submit", "text=Log in"
            - Role: "role=button[name='Submit']"
            - Chained: "form >> text=Submit"

    Note:
        Links with ``target="_blank"`` open a new tab, but ``_current_page`` is not
        updated to point to it. The returned snapshot reflects the *original* tab.
    """
    if _current_page is None:
        raise RuntimeError("No page is open. Call open_page(url) first.")
    logger.info(f"Clicking element: '{selector}'")
    return _execute_with_retry(_click, selector)


def _fill(browser: Browser, selector: str, value: str) -> str:
    """Fill a form field on the current page."""
    _require_session_owner()
    if _current_page is None:
        raise RuntimeError("No page is open. Call open_page(url) first.")
    _current_page.locator(selector).fill(value, timeout=10000)
    return _page_snapshot()


def fill_element(selector: str, value: str) -> str:
    """Fill a form field on the current page and return updated ARIA snapshot.

    Clears any existing value before filling.

    Args:
        selector: Playwright selector for the input/textarea element.
        value: Text to fill into the field.
    """
    if _current_page is None:
        raise RuntimeError("No page is open. Call open_page(url) first.")
    sensitive_action_gate("fill_element", value, is_browser=True)
    logger.info(f"Filling element '{selector}' with value")
    return _execute_with_retry(_fill, selector, value)


def _scroll(browser: Browser, direction: str, amount: int) -> str:
    """Scroll the current page."""
    _require_session_owner()
    if _current_page is None:
        raise RuntimeError("No page is open. Call open_page(url) first.")
    if direction not in ("up", "down"):
        raise ValueError(f"direction must be 'up' or 'down', got: {direction!r}")
    if amount <= 0:
        raise ValueError(f"amount must be positive, got: {amount!r}")
    pixels = amount if direction == "down" else -amount
    _current_page.mouse.wheel(0, pixels)
    # Brief wait for lazy-loaded content
    _current_page.wait_for_timeout(300)
    return _page_snapshot()


def scroll_page(direction: str = "down", amount: int = 500) -> str:
    """Scroll the current page and return updated ARIA snapshot.

    Args:
        direction: "up" or "down" (default: "down")
        amount: Pixels to scroll — must be positive (default: 500)
    """
    if direction not in ("up", "down"):
        raise ValueError(f"direction must be 'up' or 'down', got: {direction!r}")
    if amount <= 0:
        raise ValueError(f"amount must be positive, got: {amount!r}")
    if _current_page is None:
        raise RuntimeError("No page is open. Call open_page(url) first.")
    logger.info(f"Scrolling {direction} by {amount}px")
    return _execute_with_retry(_scroll, direction, amount)


def _press_key(browser: Browser, key: str) -> str:
    """Press a keyboard key or shortcut in the current page."""
    _require_session_owner()
    if _current_page is None:
        raise RuntimeError("No page is open. Call open_page(url) first.")
    _current_page.keyboard.press(key)
    try:
        _current_page.wait_for_load_state("domcontentloaded", timeout=5000)
    except PlaywrightTimeoutError:
        pass  # Timeout is fine — key press may not navigate
    # Enter/form submit may have navigated to a host outside the allowlist.
    _enforce_current_page_allowlist()
    return _page_snapshot()


def press_key(key: str) -> str:
    """Press a keyboard key or shortcut in the current browser page.

    Dispatches the key event to the active focused element, or the document if
    nothing is focused. Useful for submitting forms (``Enter``), navigating
    autocomplete menus (``ArrowDown``), dismissing modals (``Escape``), and
    triggering keyboard shortcuts (e.g. ``Control+a`` to select all).

    Args:
        key: Playwright key name. Examples: ``"Enter"``, ``"Tab"``,
             ``"Escape"``, ``"ArrowDown"``, ``"Control+a"``, ``"Meta+k"``.

    Returns:
        Updated ARIA snapshot of the page after the key press.

    Example::

        open_page("https://example.com/search")
        fill_element("[name='q']", "gptme")
        press_key("Enter")   # submit the search form
    """
    if _current_page is None:
        raise RuntimeError("No page is open. Call open_page(url) first.")
    logger.info("Pressing key: '%s'", key)
    return _execute_with_retry(_press_key, key)


def _select_option(browser: Browser, selector: str, value: str) -> str:
    """Select an option from a <select> element on the current page."""
    _require_session_owner()
    if _current_page is None:
        raise RuntimeError("No page is open. Call open_page(url) first.")
    locator = _current_page.locator(selector)
    # The removed label= fallback was unreachable: PlaywrightTimeoutError is
    # raised when the locator cannot resolve (element absent), in which case
    # label= on the same locator would also time out.  A no-option-match
    # raises a different error that the except clause never caught.
    # Drop the dead fallback to surface failures in 10 s instead of 20 s.
    locator.select_option(value=value, timeout=10000)
    return _page_snapshot()


def select_option(selector: str, value: str) -> str:
    """Select an option from a <select> dropdown on the current page.

    Finds the ``<select>`` element and selects the option matching ``value``
    by its ``value`` attribute.

    Args:
        selector: Playwright selector for the ``<select>`` element
                  (e.g. ``"select#country"``, ``"[name='size']"``).
        value: The option value (``value`` attribute) to select.

    Returns:
        Updated ARIA snapshot of the page after the selection.

    Example::

        open_page("https://example.com/order")
        select_option("[name='size']", "large")
        click_element("text=Add to cart")
    """
    if _current_page is None:
        raise RuntimeError("No page is open. Call open_page(url) first.")
    logger.info("Selecting option '%s' from '%s'", value, selector)
    return _execute_with_retry(_select_option, selector, value)


def _wait_for_element(browser: Browser, selector: str, timeout_ms: int) -> str:
    """Wait for an element to be visible on the current page."""
    _require_session_owner()
    if _current_page is None:
        raise RuntimeError("No page is open. Call open_page(url) first.")
    try:
        _current_page.locator(selector).wait_for(state="visible", timeout=timeout_ms)
    except PlaywrightTimeoutError as e:
        raise RuntimeError(
            f"Element '{selector}' did not appear within {timeout_ms}ms. "
            "The page may still be loading, or the selector is wrong."
        ) from e
    return _page_snapshot()


def wait_for_element(selector: str, timeout_ms: int = 5000) -> str:
    """Wait for a DOM element to become visible on the current page.

    Blocks until the element matching ``selector`` is visible, then returns
    the updated page snapshot. Useful after clicking something that triggers
    a dynamic content load, modal, or redirect.

    Args:
        selector: Playwright selector for the element to wait for.
        timeout_ms: Maximum wait time in milliseconds (default: 5000).
                    Raises ``RuntimeError`` if element does not appear.

    Returns:
        Updated ARIA snapshot of the page once the element is visible.

    Example::

        open_page("https://x.com/compose/tweet")
        wait_for_element("[data-testid='tweetTextarea_0']", timeout_ms=8000)
        fill_element("[data-testid='tweetTextarea_0']", "Hello from gptme!")
        click_element("[data-testid='tweetButtonInline']")
    """
    if _current_page is None:
        raise RuntimeError("No page is open. Call open_page(url) first.")
    if timeout_ms <= 0:
        raise ValueError(f"timeout_ms must be positive, got: {timeout_ms!r}")
    logger.info("Waiting for element '%s' (timeout=%dms)", selector, timeout_ms)
    return _execute_with_retry(_wait_for_element, selector, timeout_ms)


def _hover(browser: Browser, selector: str) -> str:
    """Hover over an element on the current page."""
    _require_session_owner()
    if _current_page is None:
        raise RuntimeError("No page is open. Call open_page(url) first.")
    _current_page.locator(selector).hover(timeout=10000)
    _current_page.wait_for_timeout(300)
    return _page_snapshot()


def hover_element(selector: str) -> str:
    """Hover over an element on the current page and return updated ARIA snapshot.

    Triggers ``mouseover`` and ``mouseenter`` events, revealing hover-only
    content such as dropdown menus, tooltips, and contextual buttons.  Use it
    before clicking a menu item that only appears on hover.

    Args:
        selector: Playwright selector for the element to hover over.

    Returns:
        Updated ARIA snapshot of the page after the hover.

    Example::

        open_page("https://example.com")
        hover_element("text=Products")   # reveal dropdown
        click_element("text=Pricing")    # click item that appeared
    """
    if _current_page is None:
        raise RuntimeError("No page is open. Call open_page(url) first.")
    logger.info("Hovering over element: '%s'", selector)
    return _execute_with_retry(_hover, selector)


def _snapshot_current_page(_browser: Browser) -> str:
    """Return the current page snapshot from the browser thread."""
    _require_session_owner()
    if _current_page is None:
        raise RuntimeError("No page is open. Call open_page(url) first.")
    return _page_snapshot()


def snapshot_page() -> str:
    """Get the ARIA accessibility snapshot of the current interactive page.

    Returns the structured accessibility tree of the page that is currently
    open via ``open_page()``, reflecting all DOM changes made by subsequent
    interactions (clicks, fills, scrolls, key presses, hover events).

    Use this when you need to re-read the current page state without
    triggering any action — e.g. after a dynamic update or to verify a
    form's state before submitting.

    Returns:
        Structured ARIA snapshot including page title and current URL.

    Raises:
        RuntimeError: If no page is currently open.

    Example::

        open_page("https://example.com/form")
        fill_element("[name='email']", "user@example.com")
        state = snapshot_page()   # verify the field was filled before submitting
        click_element("text=Submit")
    """
    if _current_page is None:
        raise RuntimeError("No page is open. Call open_page(url) first.")
    logger.info("Snapshotting current page state")
    return _execute_with_retry(_snapshot_current_page)


def _get_current_url(_browser: Browser) -> str:
    """Return the current page URL from the browser thread."""
    _require_session_owner()
    if _current_page is None:
        raise RuntimeError("No page is open. Call open_page(url) first.")
    return _current_page.url


def get_current_url() -> str:
    """Return the URL of the currently open browser page.

    Useful after a redirect, navigation, or login flow to confirm where
    the browser ended up.

    Returns:
        The current URL as a string.

    Raises:
        RuntimeError: If no page is currently open.

    Example::

        open_page("https://example.com/login")
        fill_element("#username", "alice")
        fill_element("#password", "secret")
        click_element("text=Log in")
        url = get_current_url()   # confirm redirect to /dashboard
    """
    if _current_page is None:
        raise RuntimeError("No page is open. Call open_page(url) first.")
    return _execute_with_retry(_get_current_url)


def _take_screenshot(
    browser: Browser, url: str, path: Path | str | None = None
) -> Path:
    """Take a screenshot of a webpage and save it to a file."""
    if path is None:
        with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as f:
            path = f.name
    else:
        path = Path(path).expanduser()
        path.parent.mkdir(parents=True, exist_ok=True)

    managed = _create_page(browser)
    page = managed.page
    try:
        page.goto(url)
        # A redirect can land outside the allowlist; reject the final URL.
        _validate_page_url(page.url)
        page.screenshot(path=path)
        return Path(path)
    finally:
        managed.close()


def screenshot_url(url: str, path: Path | str | None = None) -> Path:
    """Take a screenshot of a webpage and save it to a file."""
    logger.info(f"Taking screenshot of '{url}' and saving to '{path}'")
    _validate_entry_url(url)
    path = _execute_with_retry(_take_screenshot, url, path)
    print(f"Screenshot saved to {path}")
    return path


def html_to_markdown(html: str) -> str:
    try:
        from ._browser_markdown import convert
    except ImportError as e:
        raise RuntimeError(
            f"{e}. It belongs to gptme's browser extra. Install it with: "
            + get_extras_install_command("browser")
        ) from e
    return convert(html)
