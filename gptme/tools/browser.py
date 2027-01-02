"""
Tools to let the assistant control a browser, including:

 - loading pages
 - reading their contents
 - searching the web
 - taking screenshots (Playwright only)
 - getting ARIA accessibility snapshots (Playwright only)
 - interactive browsing: click, fill forms, scroll (Playwright only)
 - reading PDFs (with page limits and vision fallback hints)
 - converting PDFs to images (using pdftoppm, ImageMagick, or vips)

Reading pages works with nothing but gptme itself: ``read_url`` fetches
the page or PDF and turns it into text. It reads what the server sends, so a page that
builds its text with JavaScript needs a browser. A page may take 30 seconds and
5 MB; a redirect from a public host into the local network is not followed.

Two backends add more:

Playwright backend:

 - Full browser automation with screenshots
 - Installation:

   .. code-block:: bash

       pipx install --force "gptme[browser]"
       # or
       uv tool install "gptme[browser]"

   Then download the browser (about 110 MB). It has to match the Playwright version in
   gptme's own environment: ``gptme-doctor`` prints the command, and so does gptme when
   it first needs the browser.

 - To use Firefox instead of Chromium (useful for pages that block headless Chromium):

   .. code-block:: bash

       # the command from gptme-doctor, with firefox instead of chromium-headless-shell
       export GPTME_BROWSER_ENGINE=firefox

 - To use a custom browser executable (e.g. a fingerprint-patched Firefox build
   such as `Camoufox <https://camoufox.com/>`_):

   .. code-block:: bash

       # Absolute or relative filesystem path
       export GPTME_BROWSER_ENGINE=/usr/local/bin/camoufox

       # Executable name on PATH (resolved via which)
       export GPTME_BROWSER_ENGINE=camoufox

   Custom executables are launched with the Firefox engine so they receive the
   same Playwright context options.  This is the recommended approach for
   evading bot-detection on pages that fingerprint headless browsers.

 - To use an existing Chromium-compatible browser over Chrome DevTools Protocol
   instead of launching Playwright's bundled Chromium, start it with remote
   debugging enabled and set GPTME_BROWSER_CDP_URL:

   .. code-block:: bash

       chromium --remote-debugging-port=9222
       export GPTME_BROWSER_CDP_URL=http://127.0.0.1:9222

Lynx backend:

 - Text-only browser for basic page reading and searching
 - No screenshot support
 - Installation:

   .. code-block:: bash

       # On Ubuntu
       sudo apt install lynx
       # On macOS
       brew install lynx
       # or any other way that gets you the `lynx` command

Provider Native Search:

 - When using Anthropic Claude models, native web search can be enabled
 - This uses Anthropic's built-in web search instead of web scraping
 - More reliable than Google/DuckDuckGo scraping (which is blocked by bot detection)
 - Configuration:

   .. code-block:: bash

       export GPTME_ANTHROPIC_WEB_SEARCH=true
       export GPTME_ANTHROPIC_WEB_SEARCH_MAX_USES=5  # Optional, default is 5

.. note::

    This is an experimental feature. It needs some work to be more robust and useful.
"""

import base64
import binascii
import contextlib
import importlib
import importlib.metadata
import importlib.util
import json
import logging
import os
import re
import shutil
import subprocess
import time
from collections.abc import Callable
from dataclasses import replace
from functools import wraps
from io import BytesIO
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, TypeVar, cast
from urllib.parse import urljoin, urlparse

from ..util.context import md_codeblock
from ..util.gh import (
    get_github_issue_content,
    get_github_pr_content,
    parse_github_url,
    transform_github_url,
)
from ..util.install import get_extras_install_command
from ..util.terminal import strip_terminal_controls
from ..util.workspace import current_workspace
from ._url_safety import PdfResponse, _validate_url_scheme
from .base import (
    ToolFunction,
    ToolSpec,
    ToolUse,
)

if TYPE_CHECKING:
    import requests
else:

    class _LazyRequests:
        """Keep requests off tool discovery while preserving the patchable attribute."""

        def __getattr__(self, name: str) -> Any:
            import requests as _requests

            return getattr(_requests, name)

    requests = _LazyRequests()

_MAX_REDIRECT_HOPS = 10


def _request_allowlisted(
    method: str,
    url: str,
    timeout: int,
    stream: bool = False,
    deadline: float | None = None,
    **kwargs: Any,
) -> "requests.Response":
    """Issue an HTTP request following redirects manually, so every hop is
    allowlist-checked *before* the request is made.

    With ``allow_redirects=True`` requests fetches the redirected host before
    any check can run -- the network request to the disallowed host already
    happened even though the response is later discarded. Following each hop
    explicitly (and validating the target URL first) closes that gap.

    A per-call ``Session`` preserves cookies across hops: a PDF endpoint may
    set a cookie on the redirect response that the destination requires, and
    per-hop standalone requests would drop it.

    With ``stream=True`` the body is not read yet, and the caller must close the
    response.
    """
    method = method.upper()
    session = requests.Session()
    # We follow redirects ourselves. Even with allow_redirects=False, requests reads
    # a redirect's whole body, however long, to prepare the next request.
    session.get_redirect_target = lambda resp: None  # type: ignore[method-assign]

    try:
        response: requests.Response = session.request(
            method, url, timeout=timeout, allow_redirects=False, stream=stream, **kwargs
        )
        for hop in range(_MAX_REDIRECT_HOPS + 1):
            if response.status_code not in (301, 302, 303, 307, 308) or not (
                response.headers.get("Location") or ""
            ):
                return response
            if hop == _MAX_REDIRECT_HOPS:
                if stream:
                    response.close()
                break
            if stream:
                response.close()
            if deadline is not None and time.monotonic() > deadline:
                raise RuntimeError(f"Redirects took too long fetching {url}")
            # Location may be relative; resolve against the current URL.
            next_url = urljoin(response.url, response.headers["Location"])
            _validate_url_scheme(next_url)
            if browser is None:
                from ._browser_plain import refuse_redirect_into_local_network

                refuse_redirect_into_local_network(response.url, next_url)
            response = session.request(
                method,
                next_url,
                timeout=timeout,
                allow_redirects=False,
                stream=stream,
                **kwargs,
            )
        raise RuntimeError(f"Too many redirects fetching {url}")
    finally:
        session.close()


# Availability check only — pypdf itself is imported lazily in _read_pdf_url,
# so PDF support doesn't add ~80ms to every startup (measured: `import pypdf`
# costs ~84ms per `python -X importtime`).
has_pypdf = importlib.util.find_spec("pypdf") is not None


def has_playwright() -> bool:
    """Check if playwright is available."""
    return importlib.util.find_spec("playwright") is not None


def has_lynx() -> bool:
    """Check if lynx is available."""
    return shutil.which("lynx") is not None


browser: Literal["playwright", "lynx"] | None = (
    "playwright" if has_playwright() else ("lynx" if has_lynx() else None)
)


# PDF-to-image CLI tool detection
def _has_imagemagick() -> bool:
    """Check if ImageMagick's convert command is available."""
    return shutil.which("convert") is not None


def _has_pdftoppm() -> bool:
    """Check if pdftoppm (from poppler-utils) is available."""
    return shutil.which("pdftoppm") is not None


def _has_vips() -> bool:
    """Check if vips CLI is available."""
    return shutil.which("vips") is not None


def _get_pdf_to_image_hints() -> str:
    """Get hints for converting PDF to images using available CLI tools.

    Auto-detects which tools are installed and provides appropriate guidance.
    """
    available_tools: list[str] = []
    if _has_pdftoppm():
        available_tools.append("pdftoppm")
    if _has_imagemagick():
        available_tools.append("convert")
    if _has_vips():
        available_tools.append("vips")

    if available_tools:
        tool_list = ", ".join(available_tools)
        return (
            f"**PDF-to-image tools available**: {tool_list}\n\n"
            "Use the `pdf_to_images()` function to convert PDF pages to images:\n"
            "```python\n"
            "images = pdf_to_images('https://example.com/doc.pdf')\n"
            "for img in images:\n"
            "    view_image(img)  # Analyze with vision\n"
            "```\n\n"
            "Options: `pages=(1, 3)` for specific pages, `dpi=200` for higher resolution."
        )
    return (
        "**No PDF-to-image tools detected.** Install one of:\n"
        "- `pdftoppm` (recommended): `sudo apt install poppler-utils` or `brew install poppler`\n"
        "- `convert` (ImageMagick): `sudo apt install imagemagick` or `brew install imagemagick`\n"
        "- `vips`: https://www.libvips.org/install.html (Debian/Ubuntu: `libvips-tools`, macOS: `brew install vips`)\n\n"
        "After installing, use `pdf_to_images()` to convert, then vision to analyze."
    )


def pdf_to_images(
    url_or_path: str,
    output_dir: str | Path | None = None,
    pages: tuple[int, int] | None = None,
    dpi: int = 150,
) -> list[Path]:
    """Convert PDF pages to images using auto-detected CLI tools.

    Auto-detects and uses the first available tool: pdftoppm, ImageMagick convert, or vips.

    Args:
        url_or_path: URL or local path to PDF file (relative to the session workspace)
        output_dir: Directory to save images, relative to the session workspace
                    (default: creates temp directory)
        pages: Optional tuple of (first_page, last_page) to convert (1-indexed).
               If None, converts all pages.
        dpi: Resolution for output images (default: 150)

    Returns:
        List of paths to generated PNG images

    Raises:
        RuntimeError: If no PDF-to-image tools are available
        subprocess.CalledProcessError: If conversion fails

    Example:
        >>> images = pdf_to_images("https://example.com/doc.pdf")
        >>> for img in images:
        ...     view_image(img)  # Analyze with vision tool
    """
    import atexit
    import tempfile

    workspace = current_workspace()

    # Determine output directory
    if output_dir is None:
        output_dir = Path(tempfile.mkdtemp(prefix="pdf_images_"))
        atexit.register(shutil.rmtree, str(output_dir), True)
    else:
        output_dir = workspace / Path(output_dir).expanduser()
        output_dir.mkdir(parents=True, exist_ok=True)

    # Download PDF if URL. Case-insensitive http(s) only; local paths stay
    # on disk (including Windows drive letters, which urlparse treats as a scheme).
    if _pdf_source_is_remote(url_or_path):
        logger.info(f"Downloading PDF from: {url_or_path}")
        try:
            # Manual redirect following: every hop is allowlist-checked
            # before the request is made.
            response = _request_allowlisted("GET", url_or_path, timeout=60)
            response.raise_for_status()
        except requests.ConnectionError as e:
            raise RuntimeError(f"Failed to connect to PDF URL: {url_or_path}") from e
        except requests.Timeout as e:
            raise RuntimeError(f"Timeout downloading PDF from: {url_or_path}") from e
        except requests.HTTPError as e:
            raise RuntimeError(
                f"HTTP error {response.status_code} downloading PDF from: {url_or_path}"
            ) from e
        pdf_path = output_dir / "input.pdf"
        pdf_path.write_bytes(response.content)
    else:
        pdf_path = workspace / Path(url_or_path).expanduser()
        if not pdf_path.exists():
            raise FileNotFoundError(f"PDF file not found: {pdf_path}")

    output_prefix = output_dir / "page"

    # Try tools in order of preference
    if _has_pdftoppm():
        converter = _convert_with_pdftoppm
    elif _has_imagemagick():
        converter = _convert_with_imagemagick
    elif _has_vips():
        return _convert_with_vips(pdf_path, output_prefix, pages, dpi)
    else:
        raise RuntimeError(
            "No PDF-to-image tools available. Install one of:\n"
            "- pdftoppm: sudo apt install poppler-utils (or brew install poppler)\n"
            "- convert: sudo apt install imagemagick (or brew install imagemagick)\n"
            "- vips: https://www.libvips.org/install.html (Debian/Ubuntu: libvips-tools, macOS: brew install vips)"
        )

    # Isolate the CLI glob from files left by earlier runs. Staging under
    # output_dir keeps the final replacements on the same filesystem.
    with tempfile.TemporaryDirectory(prefix=".pdf-pages-", dir=output_dir) as staging:
        images = converter(pdf_path, Path(staging) / output_prefix.name, pages, dpi)
        return [image.replace(output_dir / image.name) for image in images]


def _convert_with_pdftoppm(
    pdf_path: Path, output_prefix: Path, pages: tuple[int, int] | None, dpi: int
) -> list[Path]:
    """Convert PDF to images using pdftoppm."""
    cmd = ["pdftoppm", "-png", "-r", str(dpi)]
    if pages:
        cmd.extend(["-f", str(pages[0]), "-l", str(pages[1])])
    cmd.extend([str(pdf_path), str(output_prefix)])

    logger.info(f"Converting PDF with pdftoppm: {' '.join(cmd)}")
    try:
        subprocess.run(cmd, check=True, capture_output=True, text=True, timeout=60)
    except subprocess.TimeoutExpired:
        raise RuntimeError(
            f"pdftoppm timed out after 60s converting {pdf_path.name}"
        ) from None
    except subprocess.CalledProcessError as e:
        raise RuntimeError(
            f"pdftoppm failed (exit code {e.returncode}): {e.stderr or 'no output'}"
        ) from None

    # pdftoppm creates files like: page-1.png, page-2.png, etc.
    return sorted(output_prefix.parent.glob(f"{output_prefix.name}-*.png"))


def _convert_with_imagemagick(
    pdf_path: Path, output_prefix: Path, pages: tuple[int, int] | None, dpi: int
) -> list[Path]:
    """Convert PDF to images using ImageMagick convert."""
    # ImageMagick uses 0-indexed pages
    if pages:
        page_spec = f"[{pages[0] - 1}-{pages[1] - 1}]"
        input_spec = f"{pdf_path}{page_spec}"
    else:
        input_spec = str(pdf_path)

    output_pattern = f"{output_prefix}-%d.png"
    cmd = ["convert", "-density", str(dpi), input_spec, output_pattern]

    logger.info(f"Converting PDF with ImageMagick: {' '.join(cmd)}")
    try:
        subprocess.run(cmd, check=True, capture_output=True, text=True, timeout=60)
    except subprocess.TimeoutExpired:
        raise RuntimeError(
            f"ImageMagick timed out after 60s converting {pdf_path.name}"
        ) from None
    except subprocess.CalledProcessError as e:
        raise RuntimeError(
            f"ImageMagick failed (exit code {e.returncode}): {e.stderr or 'no output'}"
        ) from None

    # ImageMagick creates unpadded names (page-0.png ... page-10.png), so sort
    # by the page number: a lexical sort puts page-10 before page-2 (#6159).
    def _page_number(path: Path) -> int:
        suffix = path.stem.rsplit("-", 1)[-1]
        return int(suffix) if suffix.isdigit() else -1

    return sorted(
        output_prefix.parent.glob(f"{output_prefix.name}-*.png"), key=_page_number
    )


def _convert_with_vips(
    pdf_path: Path, output_prefix: Path, pages: tuple[int, int] | None, dpi: int
) -> list[Path]:
    """Convert PDF to images using vips."""
    output_files = []
    if pages:
        page_range = range(pages[0] - 1, pages[1])  # vips is 0-indexed
    else:
        # Try to get page count, default to 100 max
        page_range = range(100)

    for i, page_num in enumerate(page_range):
        output_file = output_prefix.parent / f"{output_prefix.name}-{i + 1}.png"
        cmd = [
            "vips",
            "pdfload",
            str(pdf_path),
            str(output_file),
            f"--page={page_num}",
            f"--dpi={dpi}",
        ]
        try:
            subprocess.run(cmd, check=True, capture_output=True, text=True, timeout=60)
            output_files.append(output_file)
        except subprocess.TimeoutExpired:
            raise  # Timeout is not end-of-pages; propagate as a real error
        except subprocess.CalledProcessError:
            # Reached end of pages
            if not pages:
                break
            raise

    return output_files


# Check for Perplexity availability
try:
    _perplexity_mod = importlib.import_module("._browser_perplexity", __package__)
    has_perplexity_key = _perplexity_mod.has_perplexity_key
    search_perplexity = _perplexity_mod.search_perplexity
    has_perplexity = has_perplexity_key()
except (ImportError, AttributeError):
    has_perplexity = False
    search_perplexity = None


def _lazy_playwright(name: str) -> Callable[..., Any]:
    """Return a stub that imports the playwright backend on first call.

    Importing ``_browser_playwright`` pulls in ``playwright.sync_api`` (~75 ms).
    Every chat loads this tool module, even when the browser is never used, so
    defer that import until a browser function actually runs. Availability is
    already decided by ``find_spec`` above, without importing playwright.
    """

    def call(*args: Any, **kwargs: Any) -> Any:
        from . import _browser_playwright

        return getattr(_browser_playwright, name)(*args, **kwargs)

    call.__name__ = call.__qualname__ = name
    return call


# noreorder
if TYPE_CHECKING:
    from ._browser_playwright import aria_snapshot as aria_snapshot_pw
    from ._browser_playwright import click_element as click_element_pw
    from ._browser_playwright import close_page as close_page_pw
    from ._browser_playwright import fill_element as fill_element_pw
    from ._browser_playwright import get_current_url as get_current_url_pw
    from ._browser_playwright import hover_element as hover_element_pw
    from ._browser_playwright import open_page as open_page_pw
    from ._browser_playwright import press_key as press_key_pw
    from ._browser_playwright import read_logs as read_logs_playwright
    from ._browser_playwright import read_page_text as read_page_text_pw
    from ._browser_playwright import read_url as read_url_playwright
    from ._browser_playwright import save_browser_state as save_browser_state_pw
    from ._browser_playwright import screenshot_url as screenshot_url_pw
    from ._browser_playwright import scroll_page as scroll_page_pw
    from ._browser_playwright import search_duckduckgo, search_google
    from ._browser_playwright import select_option as select_option_pw
    from ._browser_playwright import snapshot_page as snapshot_page_pw
    from ._browser_playwright import wait_for_element as wait_for_element_pw

# noreorder
if browser == "playwright" and not TYPE_CHECKING:
    aria_snapshot_pw = _lazy_playwright("aria_snapshot")
    click_element_pw = _lazy_playwright("click_element")
    close_page_pw = _lazy_playwright("close_page")
    fill_element_pw = _lazy_playwright("fill_element")
    get_current_url_pw = _lazy_playwright("get_current_url")
    hover_element_pw = _lazy_playwright("hover_element")
    open_page_pw = _lazy_playwright("open_page")
    press_key_pw = _lazy_playwright("press_key")
    read_logs_playwright = _lazy_playwright("read_logs")
    read_page_text_pw = _lazy_playwright("read_page_text")
    read_url_playwright = _lazy_playwright("read_url")
    save_browser_state_pw = _lazy_playwright("save_browser_state")
    screenshot_url_pw = _lazy_playwright("screenshot_url")
    scroll_page_pw = _lazy_playwright("scroll_page")
    search_duckduckgo = _lazy_playwright("search_duckduckgo")
    search_google = _lazy_playwright("search_google")
    select_option_pw = _lazy_playwright("select_option")
    snapshot_page_pw = _lazy_playwright("snapshot_page")
    wait_for_element_pw = _lazy_playwright("wait_for_element")
elif browser == "lynx":
    from ._browser_lynx import read_url as read_url_lynx  # fmt: skip
    from ._browser_lynx import search as search_lynx  # fmt: skip

logger = logging.getLogger(__name__)

# Always include all engine types in the type definition
EngineType = Literal[
    "google", "duckduckgo", "perplexity", "anthropic", "openai", "gemini"
]

# A page, PDF extract, or ARIA tree can be megabytes of already-materialized
# text. Python-call and direct-call paths only cap at 10 MiB; native
# ``from_function`` conversion has no cap at all. Bound the model-facing
# result the same way MCP does, and spill the full text when a conversation
# directory is active. Screenshots and PDF-to-image paths stay files.
BROWSER_MAX_OUTPUT_CHARS_ENV = "GPTME_BROWSER_MAX_OUTPUT_CHARS"
_DEFAULT_BROWSER_MAX_OUTPUT_CHARS = 100_000  # about 25k tokens
_F = TypeVar("_F", bound=Callable[..., Any])


def _browser_max_output_chars() -> int:
    raw = os.environ.get(BROWSER_MAX_OUTPUT_CHARS_ENV)
    if raw is None:
        return _DEFAULT_BROWSER_MAX_OUTPUT_CHARS
    try:
        value = int(raw)
    except ValueError:
        value = 0
    if value <= 0:
        logger.warning(
            "Ignoring invalid %s=%r (expected a positive integer)",
            BROWSER_MAX_OUTPUT_CHARS_ENV,
            raw,
        )
        return _DEFAULT_BROWSER_MAX_OUTPUT_CHARS
    return value


def _bound_browser_result(
    result: str, command_info: str, limit: int | None = None
) -> str:
    """Keep the head and tail of an oversized browser result.

    The full text is saved under the conversation's ``tool-outputs/`` when a
    conversation directory is active, and the omission marker names the file.

    ``limit`` counts retained source characters, not total length: the marker
    (and saved path) are appended on top so recovery stays possible at any limit.
    """
    if limit is None:
        limit = _browser_max_output_chars()
    if len(result) <= limit:
        return result

    saved_path = None
    try:
        from ..logmanager import LogManager
        from ..util.output_storage import save_large_output

        manager = LogManager.get_current_log()
        if manager and manager.logdir:
            _, saved_path = save_large_output(
                content=result,
                logdir=manager.logdir,
                output_type="browser",
                command_info=command_info,
            )
    except Exception as e:  # saving is best-effort; the bound must still apply
        logger.warning("Could not save full browser output: %s", e)

    head = limit // 2
    tail = limit - head
    marker = f"[... {len(result) - limit} characters omitted"
    marker += f", full output saved to {saved_path}" if saved_path else ""
    marker += "]"
    return f"{result[:head]}\n{marker}\n{result[-tail:]}"


def _bound_str_return(fn: _F) -> _F:
    """Clean and bound string returns so every call path agrees.

    Applies to Python, direct and native calls alike. Results carry remote page
    content, so terminal control sequences are removed first.
    """

    @wraps(fn)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        result = fn(*args, **kwargs)
        if isinstance(result, str):
            return _bound_browser_result(strip_terminal_controls(result), fn.__name__)
        return result

    return cast(_F, wrapper)


SEARCH_ENGINE_ERROR_PREFIX = "Error:"


def _available_search_engines() -> list[EngineType]:
    """Return usable search backends in priority order."""
    engines: list[EngineType] = []

    if has_perplexity:
        engines.append("perplexity")

    if browser in ("playwright", "lynx"):
        engines.append("google")

    # DuckDuckGo scraping is currently known-broken outside the lynx backend.
    if browser == "lynx":
        engines.append("duckduckgo")

    # The web search of a provider whose key is here; after the browser, so a
    # setup that searched without spending tokens keeps doing so.
    from ._browser_keysearch import available_key_engines

    engines.extend(available_key_engines())
    return engines


def _search_with_engine(query: str, engine: EngineType) -> str:
    """Execute a search with a specific engine without fallback.

    Note: the Error branches below are unreachable when called via search(), because
    search() only includes engines that pass _available_search_engines(). They remain
    here so _search_with_engine can be called directly (e.g. in tests) without the
    availability gate.
    """
    if engine == "perplexity":
        if has_perplexity:
            assert search_perplexity is not None
            return search_perplexity(query)
        return (
            "Error: Perplexity search not available. Set PERPLEXITY_API_KEY or "
            "OPENROUTER_API_KEY environment variable or add it to "
            "~/.config/gptme/config.toml"
        )

    if engine == "google":
        if browser == "playwright":
            return search_google(query)
        if browser == "lynx":
            return search_lynx(query, "google")
        return "Error: Google search not available because no browser backend is configured"

    if engine == "duckduckgo":
        if browser == "lynx":
            return search_lynx(query, "duckduckgo")
        return (
            "Error: DuckDuckGo search is unavailable because bot detection blocks "
            "the current browser backend"
        )

    if engine in ("anthropic", "openai", "gemini"):
        from ._browser_keysearch import search_with_key

        return search_with_key(query, engine)

    raise ValueError(f"Unknown search engine: {engine}")


def _search_failed(result: str) -> bool:
    return result.startswith(SEARCH_ENGINE_ERROR_PREFIX)


def _available_search_engines_text() -> str:
    engines = _available_search_engines()
    if not engines:
        return "none"
    return ", ".join(engines)


def examples(tool_format):
    # Define example output with newlines outside f-string (backslashes not allowed in f-string expressions)
    snapshot_example_result = (
        "Page: Example Domain\n"
        "URL: https://example.com/\n\n"
        '- WebArea "Example Domain":\n'
        '  - heading "Example Domain" [level=1]\n'
        '  - text "This domain is for use in illustrative examples..."\n'
        '  - link "More information..."'
    )
    interact_open_result = (
        "Page: Example\n"
        "URL: https://example.com/\n\n"
        '- WebArea "Example":\n  - textbox "Search" [name="q"]\n  - button "Go"'
    )
    interact_fill_result = (
        "Page: Example\n"
        "URL: https://example.com/\n\n"
        '- WebArea "Example":\n  - textbox "Search" [name="q"]: gptme\n  - button "Go"'
    )
    interact_fill_code = "fill_element('input[name=\"q\"]', 'gptme')"
    interact_click_result = (
        "Page: Search Results\n"
        "URL: https://example.com/search?q=gptme\n\n"
        '- WebArea "Search Results":\n  - heading "Results for: gptme"\n  - link "gptme on GitHub"'
    )
    read_page_text_result = "# Article Title\n\nThe article discusses..."
    pdf_example_result = (
        "--- Page 1 ---\n[PDF text content...]\n\n--- Page 2 ---\n[More content...]\n\n---\n"
        "**Note**: This PDF has 42 pages. Showing first 10 pages.\n"
        "To read more pages, use: `read_url('...', max_pages=N)` where N is the desired count, or 0 for all pages.\n\n"
        "**Tip**: If this text extraction seems incomplete or garbled (common with scanned documents, "
        "complex layouts, or image-heavy PDFs), try vision-based reading: convert pages to images "
        "using a PDF-to-image tool, then use the vision tool to analyze them."
    )
    return f"""
### Reading docs
User: how does gptme work?
Assistant: Let's read the docs.
{ToolUse("ipython", [], "read_url('https://gptme.org/docs/')").to_output(tool_format)}

### Answer question from URL with browsing
User: find out which is the latest ActivityWatch version from superuserlabs.org
Assistant: Let's browse the site.
{ToolUse("ipython", [], "read_url('https://superuserlabs.org/')").to_output(tool_format)}
System:
{md_codeblock("https://superuserlabs.org/", "... [ActivityWatch](https://activitywatch.net/) ...")}
Assistant: Couldn't find the answer on the page. Following link to the ActivityWatch website.
{ToolUse("ipython", [], "read_url('https://activitywatch.net/')").to_output(tool_format)}
System:
{md_codeblock("https://activitywatch.net/", "... Download latest version v0.12.2 ...")}
Assistant: The latest version of ActivityWatch is v0.12.2

### Searching
User: who is the founder of ActivityWatch?
Assistant: Let's search for that.
{ToolUse("ipython", [], "search('ActivityWatch founder')").to_output(tool_format)}
System:
{md_codeblock("result", "ActivityWatch was founded by Erik Bjäreholt in 2016...")}
Assistant: The founder of ActivityWatch is Erik Bjäreholt.

### Searching for latest information
User: what are the latest developments in AI?
Assistant: Let me search for that.
{ToolUse("ipython", [], "search('latest developments in AI')").to_output(tool_format)}
System:
{md_codeblock("result", "Based on recent developments, AI has seen significant advances...")}
Assistant: Based on the search results, here are the latest AI developments...

### Take screenshot of page
User: take a screenshot of the ActivityWatch website
Assistant: Certainly! I'll use the browser tool to screenshot the ActivityWatch website.
{ToolUse("ipython", [], "screenshot_url('https://activitywatch.net')").to_output(tool_format)}
System:
{md_codeblock("result", "Screenshot saved to screenshot.png")}

### Get ARIA snapshot to see interactive elements
User: what interactive elements are on example.com?
Assistant: Let me get the accessibility snapshot of the page.
{ToolUse("ipython", [], "snapshot_url('https://example.com')").to_output(tool_format)}
System:
{md_codeblock("result", snapshot_example_result)}
Assistant: The page has a heading "Example Domain", a paragraph with description text, and a link "More information...".

### Interactive browsing: open page, click, fill
User: search for gptme on example.com's search form
Assistant: I'll open the page, fill the search form, and click submit.
{ToolUse("ipython", [], "open_page('https://example.com')").to_output(tool_format)}
System:
{md_codeblock("result", interact_open_result)}
Assistant: I can see a search box and button. Let me fill in the search and click Go.
{ToolUse("ipython", [], interact_fill_code).to_output(tool_format)}
System:
{md_codeblock("result", interact_fill_result)}
{ToolUse("ipython", [], "click_element('text=Go')").to_output(tool_format)}
System:
{md_codeblock("result", interact_click_result)}
Assistant: The search was submitted and the page now shows results for "gptme".

### Read full text content of interactive page
User: what does the article say?
Assistant: Let me read the full text content of the current page.
{ToolUse("ipython", [], "read_page_text()").to_output(tool_format)}
System:
{md_codeblock("result", read_page_text_result)}
Assistant: The article covers [summary of content].

### Read URL and check browser logs
User: read this page and check if there are any console errors
Assistant: I'll read the page first and then check the browser logs.
{ToolUse("ipython", [], "read_url('https://example.com')").to_output(tool_format)}
System:
{md_codeblock("https://example.com", "This domain is for use in illustrative examples...")}
Assistant: Now let me check the browser console logs:
{ToolUse("ipython", [], "read_logs()").to_output(tool_format)}
System:
{md_codeblock("result", "No logs or errors captured.")}

### Read PDF document
User: read this research paper from arxiv
Assistant: I'll read the PDF and extract its text content.
{ToolUse("ipython", [], "read_url('https://arxiv.org/pdf/2410.12361v2')").to_output(tool_format)}
System:
{md_codeblock("result", pdf_example_result)}
Assistant: I've extracted the text from the PDF. The paper discusses [summary of key points]...
""".strip()


def _tool_instructions() -> str:
    available_search = _available_search_engines_text()
    return (
        "Browse the web: read any URL or PDF with read_url(), "
        f"search the web with search() using auto-detected backends and fallback "
        f"(available now: {available_search}), "
        "capture screenshots with screenshot_url(), "
        "use snapshot_url() to instantly understand page structure and locate interactive elements without a screenshot, "
        "use open_page() + click_element()/fill_element()/scroll_page() to fully automate "
        "multi-step web interactions such as form submissions and paginated browsing — "
        "each call returns an ARIA snapshot so you can verify the updated page state and plan your next step, "
        "use read_page_text() to get the full text content of the current interactive page as Markdown, "
        "check browser console errors with read_logs(), "
        "or convert a local PDF to images with pdf_to_images()."
    )


# What works without a browser backend.
_PLAIN_FUNCTIONS = ("read_url", "search", "pdf_to_images")


def _plain_examples(tool_format):
    return f"""
### Reading a page
User: which is the latest ActivityWatch version?
Assistant: Let's read the downloads page.
{ToolUse("ipython", [], "read_url('https://activitywatch.net/downloads/')").to_output(tool_format)}
""".strip()


def _plain_spec() -> ToolSpec:
    """The tool without Playwright and lynx: only what needs no browser."""
    search_note = (
        f"search the web with search() (available now: {_available_search_engines_text()})"
        if _available_search_engines()
        else "search() needs a key for Perplexity, OpenRouter, Anthropic, OpenAI or Gemini"
    )
    text = (
        "Read any web page or PDF as text with read_url(); "
        f"{search_note}; convert a local PDF to images with pdf_to_images(). "
        "No browser is set up, so pages can't be clicked, filled in or screenshotted."
    )
    return replace(
        tool,
        desc="Read web pages and search the web",
        instructions="""### When to use browser

Use read_url to fetch live web content. Prefer it over memory for current
information, and over scraping pages with shell commands. For services with
APIs, prefer shell or Python. Name the address your answer comes from.""",
        instructions_format={"tool": text},
        examples=_plain_examples,
        functions=[f for f in tool.functions or [] if f.name in _PLAIN_FUNCTIONS],
    )


def init() -> ToolSpec:
    if browser is None:
        return _plain_spec()
    # Note: _tool_instructions() is evaluated once at init time, so the
    # "available now:" list reflects backend availability at startup.
    # search() itself always re-evaluates _available_search_engines() at call time.
    return replace(
        tool,
        instructions_format={**tool.instructions_format, "tool": _tool_instructions()},
    )


def has_browser_tool():
    # Reading needs no backend: without one, read_url fetches the page itself.
    return True


def _pdf_source_is_remote(url_or_path: str) -> bool:
    """Return True if *url_or_path* should be fetched over HTTP(S).

    Classification is syntactic, not filesystem-dependent. Local paths stay
    local, including Windows drive letters and POSIX paths that contain
    URL-like substrings (a download saved as
    ``downloads/https://example.com/doc.pdf``). A source is a URL only when
    it begins with ``{scheme}://``; a later ``://`` is just path text.

    An http(s) URL is always remote, even if POSIX would collapse
    ``https://x`` to a local ``https:/x`` that happens to exist. That
    existence shortcut let a CWD directory named ``https:`` (or ``HTTP:``)
    skip host/credential checks and substitute a local PDF for a fetch.
    file:// and gopher:// still fail the shared validator. Single-letter
    schemes (``C://temp/file.pdf``) are Windows drive letters, not URLs.
    """
    parsed = urlparse(url_or_path)
    scheme = parsed.scheme.lower()
    # urlparse("https:report.pdf") has scheme=https but is a filename.
    # urlparse("downloads/https://host/doc.pdf") has no scheme: "/" is not a
    # scheme character, so the :// is inside the path.
    if not (scheme and url_or_path.lower().startswith(f"{scheme}://")):
        return False
    # urlparse("C://temp/file.pdf").scheme == "c" and the string starts
    # with "c://". That is a drive letter, not a network URL.
    if len(scheme) == 1:
        return False
    _validate_url_scheme(url_or_path)
    return True


def _is_pdf_url(url: str) -> bool:
    """Check if URL points to a PDF file."""
    _validate_url_scheme(url)

    # A .pdf suffix can name an HTML wrapper (for example a wiki file page).
    # Prefer a web-page content type; generic download types keep the suffix fallback.
    try:
        # Manual redirect following: every hop is allowlist-checked
        # before the request is made.
        response = _request_allowlisted("HEAD", url, timeout=10)
        # If HEAD is refused, don't probe with a GET: that could use up a link
        # that works only once. Both backends notice a PDF during the real load.
        content_type = (
            response.headers.get("Content-Type", "").split(";", 1)[0].strip().lower()
        )
        if content_type == "application/pdf":
            return True
        if response.ok and (
            content_type.startswith("text/") or content_type == "application/xhtml+xml"
        ):
            return False
    except (requests.RequestException, RuntimeError):
        pass
    return url.lower().endswith(".pdf")


# Default max pages for PDF reading
DEFAULT_PDF_MAX_PAGES = 10


def _read_pdf_url(
    url: str,
    max_pages: int | None = None,
    data: bytes | None = None,
    response: "requests.Response | None" = None,
) -> str:
    """Read PDF content from URL using pypdf.

    Args:
        url: URL of the PDF to read
        max_pages: Maximum number of pages to read (default: 10).
                   Set to 0 to read all pages.
        data: The PDF itself, if the browser already has it.
    """
    _validate_url_scheme(url)

    if not has_pypdf:
        return (
            "Error: PDF support requires pypdf. Install with: "
            + get_extras_install_command("docs")
        )

    import pypdf

    # Use default if not specified
    if max_pages is None:
        max_pages = DEFAULT_PDF_MAX_PAGES

    try:
        if data is None:
            if response is None:
                # Download PDF content
                logger.info(f"Downloading PDF from: {url}")
                # Manual redirect following: every hop is allowlist-checked
                # before the request is made.
                response = _request_allowlisted("GET", url, timeout=30, stream=True)

            from . import _browser_plain as plain

            seconds = plain.MAX_PDF_SECONDS
            # A body that is cut short leaves the connection open unless it is closed.
            with contextlib.closing(response):
                response.raise_for_status()
                data, cut = plain._read_body(
                    response, time.monotonic() + seconds, plain.MAX_PDF_BYTES, seconds
                )
            if cut:
                return f"Error reading PDF: it stopped {cut}"

        # Read PDF
        pdf_file = BytesIO(data)
        reader = pypdf.PdfReader(pdf_file)
        total_pages = len(reader.pages)

        # Determine how many pages to read
        pages_to_read = total_pages if max_pages == 0 else min(max_pages, total_pages)
        truncated = pages_to_read < total_pages

        # Extract text from pages
        text_parts = []
        for i, page in enumerate(reader.pages[:pages_to_read]):
            page_text = page.extract_text()
            if page_text.strip():  # Only add non-empty pages
                text_parts.append(f"--- Page {i + 1} ---\n{page_text}")

        if not text_parts:
            return (
                "Error: PDF appears to be empty or contains only images.\n\n"
                "**Tip**: For image-based or complex PDFs, convert to images first:\n\n"
                + _get_pdf_to_image_hints()
            )

        result = "\n\n".join(text_parts)

        # Add footer with hints
        footer_parts = []

        # Truncation notice
        if truncated:
            footer_parts.append(
                f"**Note**: This PDF has {total_pages} pages. Showing first {pages_to_read} pages.\n"
                f"To read more pages, use: `read_url('{url}', max_pages=N)` where N is the desired count, or 0 for all pages."
            )

        # Vision alternative hint with CLI tool detection
        footer_parts.append(
            "**Tip**: If this text extraction seems incomplete or garbled (common with scanned documents, "
            "complex layouts, or image-heavy PDFs), try vision-based reading:\n\n"
            + _get_pdf_to_image_hints()
        )

        if footer_parts:
            result += "\n\n---\n" + "\n\n".join(footer_parts)

        logger.info(
            f"Successfully extracted text from {pages_to_read}/{total_pages} pages"
        )
        return result

    except Exception as e:
        logger.error(f"Error reading PDF: {e}")
        return f"Error reading PDF: {e}"


# Far more than fits into a prompt, but a PR's diff can be much larger still
_MAX_PR_DIFF_BYTES = 10_000_000
_MAX_PR_DIFF_SECONDS = 30
# Room for the marker of a cut, which can name a file
_CUT_MARKER_RESERVE = 500


def _read_body_start(response: "requests.Response") -> tuple[bytes, bool]:
    """Read a streamed body up to the size and time limits for a PR's diff.

    Returns the bytes and whether the rest was left out. The time is checked
    between chunks; within one, only the request's own timeout applies.
    """
    deadline = time.monotonic() + _MAX_PR_DIFF_SECONDS
    body = bytearray()
    for chunk in response.iter_content(chunk_size=64 * 1024):
        body += chunk
        if len(body) > _MAX_PR_DIFF_BYTES:
            return bytes(body[:_MAX_PR_DIFF_BYTES]), True
        if time.monotonic() > deadline:
            return bytes(body), True
    return bytes(body), False


def _read_public_pr_diff(url: str) -> str | None:
    """Fetch the code changes of a public GitHub PR as plain text, without a login.

    Returns None when GitHub doesn't hand out a diff: the PR is private or
    doesn't exist, or the number belongs to an issue. Also for the PR's other
    pages (one commit, the checks), which the diff of the whole PR doesn't answer.

    A very large diff is only read in part, and the text says so.
    """
    info = parse_github_url(url)
    if not info or info["type"] != "pull":
        return None
    subpage = urlparse(url).path.strip("/").split("/")[4:]
    if subpage not in ([], ["files"], ["changes"]):
        return None

    # .patch would add the commit messages, but also the authors' email addresses
    diff_url = (
        f"https://github.com/{info['owner']}/{info['repo']}/pull/{info['number']}.diff"
    )
    try:
        _validate_url_scheme(diff_url)
        response = _request_allowlisted("GET", diff_url, timeout=30, stream=True)
        try:
            # An issue's number redirects to the issue page, which is HTML
            content_type = response.headers.get("Content-Type", "")
            if response.status_code != 200 or not content_type.startswith("text/plain"):
                return None
            body, is_cut = _read_body_start(response)
        finally:
            response.close()
    except (OSError, ValueError, RuntimeError) as e:
        logger.warning(f"Failed to fetch {diff_url}: {e}")
        return None

    diff = body.decode("utf-8", errors="replace").strip()
    if diff and is_cut:
        note = (
            f"[This diff is incomplete: only its first {len(body):,} bytes were "
            "downloaded. Files may be missing.]"
        )
        # At both ends, because later limits keep only the start, or start and end
        return f"{note}\n\n{diff}\n\n{note}"
    return diff or None


def read_pr_without_gh(url: str, bounded_by_caller: bool = False) -> str:
    """Read a GitHub PR when gh can't: its page, and its code if it is public.

    The page has the description and the conversation but not the code, and needs
    a browser. The diff needs neither browser nor login. Returns what could be read.

    ``bounded_by_caller`` is for a caller that keeps only the start and end of a long
    result. That cut would hit the middle, where the code begins, so the code is
    shortened here to fit. A page without a diff stays whole: cutting it twice
    would remove the first marker, and with it the path to the full text.
    """

    def read_page(limit: int | None) -> str:
        text = strip_terminal_controls(_read_url_with_browser(url))
        return text if limit is None else _bound_browser_result(text, "read_url", limit)

    limit = _browser_max_output_chars()

    diff = _read_public_pr_diff(url)
    if diff is None:
        return read_page(None if bounded_by_caller else limit)

    page = ""
    try:
        # At most half, so that a long discussion can't crowd out the code
        page = read_page(limit // 2)
    except Exception as e:
        logger.debug(f"Could not open the page of {url}: {e}")
    about = page or (
        "The PR's page could not be read, so its title, description, comments and "
        "checks are missing here."
    )
    start = f"{about}\n\n## Code changes of this PR\n\n"
    code = strip_terminal_controls(diff)
    if bounded_by_caller and len(start) + len(code) > limit:
        # With a very small limit there is no room left; then the caller's cut decides
        room = limit - len(start) - _CUT_MARKER_RESERVE
        if room > 0:
            code = _bound_browser_result(code, "read_url", room)
    return start + code


def read_url(url: str, max_pages: int | None = None) -> str:
    """Read a webpage or PDF in a text format.

    Args:
        url: URL to read
        max_pages: For PDFs only - maximum pages to read (default: 10).
                   Set to 0 to read all pages. Ignored for web pages.
    """
    # Fetch a GitHub file's raw content, not its HTML blob view, including PDFs.
    url = transform_github_url(url)

    # Check if it's a PDF first
    if browser is None:
        # The request for the page tells; a HEAD before it would not count
        # against the time limit.
        _validate_url_scheme(url)
        is_pdf = url.lower().endswith(".pdf")
    else:
        is_pdf = _is_pdf_url(url)
    if is_pdf:
        return _read_pdf_url(url, max_pages)

    # GitHub: issues and PRs
    github_info = parse_github_url(url)
    if github_info:
        if github_info["type"] == "pull":
            content = get_github_pr_content(url)
            if content:
                return f"<!-- Source: gh pr view (GitHub CLI) -->\n\n{content}"
            return read_pr_without_gh(url, bounded_by_caller=True)
        content = get_github_issue_content(
            github_info["owner"], github_info["repo"], github_info["number"]
        )
        if content:
            return f"<!-- Source: gh issue view (GitHub CLI) -->\n\n{content}"

    # GitHub: repo root
    if _is_github_repo_url(url):
        return _read_github_repo(url)

    # Otherwise use normal browser reading (max_pages ignored)
    if browser is None:
        return _read_url_plain(url, max_pages)
    try:
        return _read_url_with_browser(url)
    except PdfResponse as pdf:
        # The HEAD check missed it, but the page load saw a PDF.
        return _read_pdf_url(url, max_pages, pdf.data)


def _read_url_plain(url: str, max_pages: int | None = None) -> str:
    """Read a page without a browser backend."""
    import urllib3

    from . import _browser_plain

    # The caller's URL may have been rewritten (GitHub blob to raw) since it was
    # checked, and the request below checks only where redirects lead.
    _validate_url_scheme(url)
    deadline = time.monotonic() + _browser_plain.MAX_SECONDS
    try:
        with _request_allowlisted(
            "GET",
            url,
            timeout=_browser_plain.READ_TIMEOUT,
            deadline=deadline,
            headers=_browser_plain.HEADERS,
            stream=True,
        ) as response:
            content_type = response.headers.get("Content-Type", "").lower()
            if content_type.startswith("application/pdf"):
                # This response, not a new one: a redirect may have set a cookie.
                return _read_pdf_url(response.url, max_pages, response=response)
            return _browser_plain.fetch(response, url, deadline)
    except (requests.RequestException, urllib3.exceptions.HTTPError, OSError) as e:
        raise RuntimeError(f"Could not read {url}: {e}") from e


def _is_github_repo_url(url: str) -> bool:
    """Check if URL is a GitHub repository URL that gh can handle."""
    # Match github.com/owner/repo patterns (not raw files, issues, PRs, etc.)
    pattern = r"^https?://github\.com/[^/]+/[^/]+/?$"
    return bool(re.match(pattern, url.rstrip("/")))


def _read_github_repo(url: str) -> str:
    """Read a GitHub repo using gh CLI for clean, structured output."""
    match = re.match(r"https?://github\.com/([^/]+)/([^/]+)/?", url)
    if not match:
        return _read_url_with_browser(url)

    owner, repo = match.groups()
    repo = repo.rstrip("/")
    full_repo = f"{owner}/{repo}"

    try:
        result = subprocess.run(
            [
                "gh",
                "repo",
                "view",
                full_repo,
                "--json",
                "name,description,url,stargazerCount,forkCount,licenseInfo,repositoryTopics,homepageUrl,defaultBranchRef",
            ],
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )

        if result.returncode != 0:
            logger.warning(f"gh repo view failed: {result.stderr}")
            return _read_url_with_browser(url)

        data = json.loads(result.stdout)

        lines = [f"# {data['name']}", ""]

        if data.get("description"):
            lines += [data["description"], ""]

        lines.append(f"**URL**: {data['url']}")
        lines.append(f"**Stars**: {data.get('stargazerCount', 'N/A')}")
        lines.append(f"**Forks**: {data.get('forkCount', 'N/A')}")

        if data.get("licenseInfo"):
            lines.append(f"**License**: {data['licenseInfo'].get('name', 'N/A')}")

        topics = [t["name"] for t in (data.get("repositoryTopics") or [])]
        if topics:
            lines.append(f"**Topics**: {', '.join(topics)}")

        if data.get("homepageUrl"):
            lines.append(f"**Homepage**: {data['homepageUrl']}")

        branch = (data.get("defaultBranchRef") or {}).get("name", "main")
        lines += [f"**Default branch**: {branch}", ""]

        # Fetch README
        readme_result = subprocess.run(
            ["gh", "api", f"repos/{full_repo}/readme"],
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
        if readme_result.returncode == 0:
            try:
                readme_data = json.loads(readme_result.stdout)
                readme_content = base64.b64decode(readme_data["content"]).decode(
                    "utf-8"
                )
            except (
                binascii.Error,
                json.JSONDecodeError,
                KeyError,
                UnicodeDecodeError,
            ) as e:
                logger.warning(f"Failed to parse README for {full_repo}: {e}")
            else:
                lines += ["## README", "", readme_content]
        else:
            logger.debug(f"No README found: {readme_result.stderr}")

        return "<!-- Source: gh repo view (GitHub CLI) -->\n\n" + "\n".join(lines)

    except FileNotFoundError:
        logger.warning("gh CLI not found, falling back to browser")
    except Exception as e:
        logger.warning(f"Error reading GitHub repo with gh: {e}")

    return _read_url_with_browser(url)


def _read_url_with_browser(url: str) -> str:
    """Read a URL using the available browser backend (no PDF/GitHub special-casing)."""
    if browser == "playwright":
        return read_url_playwright(url)
    if browser == "lynx":
        return read_url_lynx(url)
    return _read_url_plain(url)


def search(query: str, engine: EngineType | None = None) -> str:
    """Search for a query on a search engine.

    If no engine is specified, automatically chooses the best available backend
    and falls back to the next usable backend on failure.
    """
    available_engines = _available_search_engines()

    if engine is not None:
        if engine not in available_engines:
            available_text = (
                ", ".join(available_engines) if available_engines else "none"
            )
            return (
                f"Error: Search engine '{engine}' is not currently available. "
                f"Available engines: {available_text}"
            )
        engines_to_try = [engine]
    else:
        engines_to_try = available_engines

    if not engines_to_try:
        return (
            "Error: No search backends are currently available. Set one of "
            "PERPLEXITY_API_KEY, OPENROUTER_API_KEY, ANTHROPIC_API_KEY, OPENAI_API_KEY "
            "or GEMINI_API_KEY, or install a browser backend."
        )

    errors: list[str] = []
    for candidate in engines_to_try:
        logger.info(f"Searching for '{query}' on {candidate}")
        try:
            result = _search_with_engine(query, candidate)
        except Exception as exc:
            logger.warning(
                "Search backend %s failed with exception", candidate, exc_info=exc
            )
            errors.append(f"{candidate}: {exc}")
            continue
        if not _search_failed(result):
            return result
        errors.append(
            f"{candidate}: {result.removeprefix(SEARCH_ENGINE_ERROR_PREFIX).strip()}"
        )

    target = (
        "All available search backends"
        if engine is None
        else f"The requested search backend '{engine}'"
    )
    return f"Error: {target} failed for query '{query}'.\n" + "\n".join(
        f"- {error}" for error in errors
    )


def search_playwright(query: str, engine: EngineType = "google") -> str:
    """Search for a query on a search engine using Playwright."""
    if engine == "google":
        return search_google(query)
    if engine == "duckduckgo":
        return search_duckduckgo(query)
    raise ValueError(f"Unknown search engine: {engine}")


def screenshot_url(url: str, path: Path | str | None = None) -> Path:
    """Take a screenshot of a webpage."""
    assert browser
    if browser == "playwright":
        return screenshot_url_pw(url, path)
    raise ValueError("Screenshot not supported with lynx backend")


def snapshot_url(url: str) -> str:
    """Get the ARIA accessibility snapshot of a webpage.

    Returns a structured text representation of the page's accessibility tree,
    showing interactive elements (buttons, links, inputs) with their roles and names.
    Useful for understanding page structure and finding elements to interact with.

    The output includes a metadata header with the page title and current URL
    (which may differ from the requested URL after redirects).
    """
    assert browser
    if browser == "playwright":
        return aria_snapshot_pw(url)
    raise ValueError("ARIA snapshots not supported with lynx backend")


def read_logs() -> str:
    """Read browser console logs from the last read URL."""
    assert browser
    if browser == "playwright":
        return read_logs_playwright()
    raise ValueError("Browser logs not supported with lynx backend")


def open_page(url: str) -> str:
    """Open a page for interactive browsing. Returns ARIA accessibility snapshot.

    Use this instead of read_url() when you need to interact with the page
    (click buttons, fill forms, scroll). The page stays open for subsequent
    click_element(), fill_element(), and scroll_page() calls.

    Subsequent calls navigate the current interactive session, so cookies and
    localStorage from login survive. ``close_page()`` and
    ``load_browser_state()`` start a fresh context.

    The output includes a metadata header with the page title and current URL.
    """
    assert browser
    if browser == "playwright":
        return open_page_pw(url)
    raise ValueError("Interactive browsing not supported with lynx backend")


def close_page() -> str:
    """Close the current interactive browsing page.

    Frees browser resources. A new page can be opened with open_page().
    """
    assert browser
    if browser == "playwright":
        return close_page_pw()
    raise ValueError("Interactive browsing not supported with lynx backend")


def save_browser_state(path: str) -> str:
    """Save the current browser session (cookies, localStorage) to a file.

    Captures the full authentication state of the active browser context so
    it can be restored in a future session via ``GPTME_BROWSER_STORAGE_STATE``.

    Call this after logging in to a site with open_page() + fill_element() +
    click_element() so you don't have to re-authenticate next time.

    Typical workflow::

        open_page("https://x.com/login")
        fill_element("#username", "you@example.com")
        fill_element("#password", "hunter2")
        click_element("text=Log in")
        save_browser_state("~/.config/gptme/twitter-session.json")
        # Next session: export GPTME_BROWSER_STORAGE_STATE=~/.config/gptme/twitter-session.json

    Args:
        path: File path to write the session JSON. Directories are created
              automatically. ``~`` is expanded to the home directory.

    Returns:
        Confirmation string with the absolute path where the state was saved.
    """
    assert browser
    if browser == "playwright":
        return save_browser_state_pw(path)
    raise ValueError(
        "save_browser_state() is only supported with the playwright backend"
    )


def load_browser_state(path: str) -> str:
    """Load a previously saved browser session (cookies, localStorage) from a file.

    In-session complement to ``save_browser_state()``.  Restores authentication
    state without requiring a process restart or setting the
    ``GPTME_BROWSER_STORAGE_STATE`` environment variable.

    After calling this, call ``open_page(url)`` to start a browser session with
    the restored cookies and localStorage.

    Typical workflow::

        # First session — log in and save state:
        open_page("https://x.com/login")
        fill_element("#username", "you@example.com")
        fill_element("#password", "hunter2")
        click_element("text=Log in")
        save_browser_state("~/.config/gptme/twitter-session.json")

        # Later in the same session (or a new one):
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
    assert browser
    if browser == "playwright":
        from ._browser_playwright import load_browser_state as load_browser_state_pw

        return load_browser_state_pw(path)
    raise ValueError(
        "load_browser_state() is only supported with the playwright backend"
    )


def read_page_text() -> str:
    """Read the full text content of the current interactive page as Markdown.

    Requires open_page() to be called first. Returns the page body converted
    to Markdown, preserving text formatting. Useful for reading article text,
    documentation, or other content after navigating to a page.

    Unlike read_url(), this reads from the current interactive session — so
    it reflects the page state after any clicks, form fills, or navigation.
    """
    assert browser
    if browser == "playwright":
        return read_page_text_pw()
    raise ValueError("Interactive browsing not supported with lynx backend")


def click_element(selector: str) -> str:
    """Click an element on the current page and return updated ARIA snapshot.

    Requires open_page() to be called first.

    Args:
        selector: Playwright selector to find the element. Supports:

            - CSS: "#submit-btn", ".nav-link", "button"
            - Text: "text=Submit", "text=Log in"
            - Role: "role=button[name='Submit']"
            - Chained: "form >> text=Submit"
    """
    assert browser
    if browser == "playwright":
        return click_element_pw(selector)
    raise ValueError("Interactive browsing not supported with lynx backend")


def fill_element(selector: str, value: str) -> str:
    """Fill a form field on the current page and return updated ARIA snapshot.

    Requires open_page() to be called first. Clears any existing value before filling.

    Args:
        selector: Playwright selector for the input/textarea element.
        value: Text to fill into the field.
    """
    assert browser
    if browser == "playwright":
        return fill_element_pw(selector, value)
    raise ValueError("Interactive browsing not supported with lynx backend")


def scroll_page(direction: str = "down", amount: int = 500) -> str:
    """Scroll the current page and return updated ARIA snapshot.

    Requires open_page() to be called first.

    Args:
        direction: "up" or "down" (default: "down")
        amount: Pixels to scroll (default: 500)
    """
    assert browser
    if browser == "playwright":
        return scroll_page_pw(direction, amount)
    raise ValueError("Interactive browsing not supported with lynx backend")


def press_key(key: str) -> str:
    """Press a keyboard key or shortcut in the current browser page.

    Dispatches the key event to the focused element (or document). Use for
    submitting forms (``Enter``), navigating menus (``ArrowDown``), dismissing
    dialogs (``Escape``), or triggering shortcuts (e.g. ``Control+a``).

    Requires open_page() to be called first.

    Args:
        key: Playwright key name. Examples: ``"Enter"``, ``"Tab"``,
             ``"Escape"``, ``"ArrowDown"``, ``"Control+a"``, ``"Meta+k"``.

    Returns:
        Updated ARIA snapshot of the page after the key press.

    Example::

        open_page("https://example.com/search")
        fill_element("[name='q']", "gptme")
        press_key("Enter")
    """
    assert browser
    if browser == "playwright":
        return press_key_pw(key)
    raise ValueError("Interactive browsing not supported with lynx backend")


def select_option(selector: str, value: str) -> str:
    """Select an option from a <select> dropdown on the current page.

    Requires open_page() to be called first.

    Args:
        selector: Playwright selector for the ``<select>`` element.
        value: The option value attribute or visible text to select.

    Returns:
        Updated ARIA snapshot of the page after the selection.

    Example::

        open_page("https://example.com/order")
        select_option("[name='size']", "large")
        click_element("text=Add to cart")
    """
    assert browser
    if browser == "playwright":
        return select_option_pw(selector, value)
    raise ValueError("Interactive browsing not supported with lynx backend")


def wait_for_element(selector: str, timeout_ms: int = 5000) -> str:
    """Wait for a DOM element to become visible on the current page.

    Blocks until the element matching ``selector`` is visible, then returns
    the updated ARIA snapshot. Use after actions that trigger dynamic content
    loading (modals, async renders, redirects).

    Requires open_page() to be called first.

    Args:
        selector: Playwright selector for the element to wait for.
        timeout_ms: Maximum wait time in milliseconds (default: 5000).

    Returns:
        Updated ARIA snapshot once the element is visible.

    Example::

        open_page("https://x.com/compose/tweet")
        wait_for_element("[data-testid='tweetTextarea_0']", timeout_ms=8000)
        fill_element("[data-testid='tweetTextarea_0']", "Hello from gptme!")
        click_element("[data-testid='tweetButtonInline']")
    """
    assert browser
    if browser == "playwright":
        return wait_for_element_pw(selector, timeout_ms)
    raise ValueError("Interactive browsing not supported with lynx backend")


def hover_element(selector: str) -> str:
    """Hover over an element on the current page and return updated ARIA snapshot.

    Triggers mouseover/mouseenter events, revealing hover-only content such as
    dropdown menus, tooltips, and contextual buttons. Use before clicking a
    menu item that only appears on hover.

    Requires open_page() to be called first.

    Args:
        selector: Playwright selector for the element to hover over.

    Returns:
        Updated ARIA snapshot of the page after the hover.

    Example::

        open_page("https://example.com")
        hover_element("text=Products")   # reveal dropdown
        click_element("text=Pricing")    # click item that appeared
    """
    assert browser
    if browser == "playwright":
        return hover_element_pw(selector)
    raise ValueError("Interactive browsing not supported with lynx backend")


def snapshot_page() -> str:
    """Get the ARIA accessibility snapshot of the current interactive page.

    Returns the structured accessibility tree of the page open via open_page(),
    reflecting all DOM changes made by subsequent interactions. Use to re-read
    the current page state without triggering any action.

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
    assert browser
    if browser == "playwright":
        return snapshot_page_pw()
    raise ValueError("Interactive browsing not supported with lynx backend")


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
        click_element("text=Log in")
        url = get_current_url()   # confirm redirect to /dashboard
    """
    assert browser
    if browser == "playwright":
        return get_current_url_pw()
    raise ValueError("Interactive browsing not supported with lynx backend")


# Apply the bound to public string-returning functions so Python-call,
# direct-call, and native ``from_function`` conversion all spill the same way.
# Path-returning helpers (screenshots, PDF-to-image) are left unchanged.
read_url = _bound_str_return(read_url)
search = _bound_str_return(search)
snapshot_url = _bound_str_return(snapshot_url)
read_logs = _bound_str_return(read_logs)
open_page = _bound_str_return(open_page)
close_page = _bound_str_return(close_page)
save_browser_state = _bound_str_return(save_browser_state)
load_browser_state = _bound_str_return(load_browser_state)
read_page_text = _bound_str_return(read_page_text)
click_element = _bound_str_return(click_element)
fill_element = _bound_str_return(fill_element)
scroll_page = _bound_str_return(scroll_page)
press_key = _bound_str_return(press_key)
select_option = _bound_str_return(select_option)
wait_for_element = _bound_str_return(wait_for_element)
hover_element = _bound_str_return(hover_element)
snapshot_page = _bound_str_return(snapshot_page)
get_current_url = _bound_str_return(get_current_url)


tool = ToolSpec(
    name="browser",
    desc="Browse, interact with, search, or screenshot the web",
    instructions="""### When to use browser

Use browser to fetch live web content, search the web, interact with pages, or
take screenshots. Prefer browser over memory for current information. For
services with APIs, prefer shell or Python over scraping.""",
    instructions_format={
        # Compact description for OpenAI tool format (full docstrings exceed 1024 chars)
        "tool": "Browse the web: read any URL or PDF with read_url(), "
        "search the web with search() using auto-detected backends and fallback, "
        "capture screenshots with screenshot_url(), "
        "get ARIA accessibility snapshots with snapshot_url(), "
        "interact with pages using open_page() + click_element()/fill_element()/"
        "scroll_page()/press_key()/select_option()/wait_for_element()/"
        "hover_element()/snapshot_page()/get_current_url(), "
        "read interactive page content with read_page_text(), "
        "save/restore browser auth sessions with save_browser_state()/load_browser_state(), "
        "check browser console errors with read_logs(), "
        "or convert a local PDF to images with pdf_to_images().",
    },
    examples=examples,
    functions=[
        ToolFunction.from_callable(f)
        for f in [
            read_url,
            search,
            screenshot_url,
            snapshot_url,
            open_page,
            close_page,
            save_browser_state,
            load_browser_state,
            read_page_text,
            click_element,
            fill_element,
            scroll_page,
            press_key,
            select_option,
            wait_for_element,
            read_logs,
            pdf_to_images,
            hover_element,
            snapshot_page,
            get_current_url,
        ]
    ],
    available=has_browser_tool,
    available_hint=(
        "install the browser extra: pipx install --force 'gptme[browser]' "
        "or uv tool install 'gptme[browser]'"
    ),
    init=init,
    hints=frozenset({"web", "destructive"}),
)
__doc__ = tool.get_doc(__doc__)
