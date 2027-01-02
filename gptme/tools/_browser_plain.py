"""Read a web page without a browser: fetch it over HTTP and turn it into text.

``read_url`` uses this when neither Playwright nor lynx is installed, so reading
a page works right after gptme is. The rules of the other backends hold: http(s)
only, no credentials in the URL, and every redirect hop is checked against the
session's allowed hosts before it is requested.
"""

import codecs
import contextlib
import ipaddress
import json
import re
import socket
import time
from urllib.parse import urljoin, urlparse

import requests
import urllib3
from bs4 import BeautifulSoup
from bs4.dammit import EncodingDetector

from ..__version__ import __version__
from ..util.install import get_extras_install_command
from ._browser_markdown import convert

MAX_BYTES = 5 * 1024 * 1024
MAX_SECONDS = 30
# A paper or a manual is often larger than a page, and slower to arrive.
MAX_PDF_BYTES = 50 * 1024 * 1024
MAX_PDF_SECONDS = 120
# How long one read may stay silent. It can come on top of MAX_SECONDS.
READ_TIMEOUT = 10

HEADERS = {
    "User-Agent": f"gptme/{__version__} (+https://gptme.org)",
    "Accept": "text/markdown, text/html;q=0.9, text/plain;q=0.8, */*;q=0.5",
}

_HTML_TYPES = {"text/html", "application/xhtml+xml"}
_TEXT_TYPES = {
    "application/json",
    "application/xml",
    "application/javascript",
    "application/x-javascript",
    "application/yaml",
    "application/x-yaml",
    "application/toml",
}


def _addresses_are_public(url: str) -> list[bool]:
    """For each address of the URL's host, whether it is a public one."""
    host = urlparse(url).hostname or ""
    try:
        infos = socket.getaddrinfo(host, None)
    except (OSError, UnicodeError):
        return []  # the request will fail on its own
    return [ipaddress.ip_address(info[4][0]).is_global for info in infos]


def refuse_redirect_into_local_network(start_url: str, next_url: str) -> None:
    """Keep a public page from sending the reader into the local network.

    Asking for a local address directly stays possible: people read their own
    servers. It is the redirect from outside that nobody asked for. A host with
    both a public and a local address counts as outside at the start and as
    local as a target.

    This stops a plain redirect, not DNS rebinding: the connection looks the name
    up again. A name that can't be looked up here passes, because behind a proxy
    only the proxy may know it.
    """
    if all(_addresses_are_public(next_url)):
        return
    start = _addresses_are_public(start_url)
    if start and not any(start):
        return  # began inside, so it may stay inside
    raise ValueError(
        f"{start_url} redirects to {next_url}, an address inside the local "
        "network. Not followed. Read that address directly if it is meant."
    )


def _is_text(content_type: str) -> bool:
    return (
        content_type.startswith("text/")
        or content_type in _TEXT_TYPES
        or content_type.endswith(("+json", "+xml"))
    )


def _read_body(
    response: requests.Response,
    deadline: float,
    max_bytes: int | None = None,
    seconds: int | None = None,
) -> tuple[bytes, str]:
    """The body, and why it was cut short if it was."""
    max_bytes = max_bytes or MAX_BYTES
    # read1 hands over what has arrived, so a page that trickles can't outlast
    # the deadline by waiting for a full buffer.
    read = getattr(response.raw, "read1", response.raw.read)
    chunks: list[bytes] = []
    size = 0
    while time.monotonic() < deadline:
        try:
            chunk = read(65536, decode_content=True)
        except (urllib3.exceptions.HTTPError, OSError):
            if not chunks:
                raise
            return b"".join(chunks), "where the server stopped sending"
        if not chunk:
            return b"".join(chunks), ""
        chunks.append(chunk)
        size += len(chunk)
        if size > max_bytes:
            return b"".join(chunks)[:max_bytes], f"after {max_bytes // 2**20} MB"
    return b"".join(chunks), f"after {seconds or MAX_SECONDS} seconds"


def _decode(body: bytes, header: str, is_html: bool) -> str:
    """Decode by what the server or the page declares, else as UTF-8."""
    declared = None
    if "charset=" in header.lower():
        declared = header.lower().split("charset=")[1].split(";")[0].strip(" \"'")
    elif body.startswith((codecs.BOM_UTF16_LE, codecs.BOM_UTF16_BE)):
        declared = "utf-16"
    else:
        declared = EncodingDetector.find_declared_encoding(body, is_html=is_html)
    try:
        text = body.decode(declared or "utf-8", errors="replace")
    except LookupError:
        text = body.decode("utf-8", errors="replace")
    return text.lstrip("\ufeff")


_FENCE = re.compile(r"(`{3,})[^`]*$")

# What a page states about itself and often doesn't show without JavaScript.
_FACTS = ("softwareVersion", "datePublished", "dateModified")


def _page_facts(soup: BeautifulSoup) -> str:
    """Version and dates from the page's JSON-LD metadata."""
    facts: dict[str, str] = {}
    for script in soup.find_all("script", type="application/ld+json"):
        try:
            data = json.loads(script.get_text())
        except (ValueError, RecursionError):
            continue
        items = data if isinstance(data, list) else [data]
        items += [
            part
            for item in items
            if isinstance(item, dict) and isinstance(item.get("@graph"), list)
            for part in item["@graph"]
        ]
        for item in items:
            if isinstance(item, dict):
                for key in _FACTS:
                    if isinstance(value := item.get(key), str) and value:
                        facts.setdefault(key, " ".join(value.split())[:100])
    return "\n".join(f"{key}: {value}" for key, value in facts.items())


def _collapse_blank_lines(text: str) -> str:
    """One blank line between paragraphs; fenced code stays as it is.

    One pass over the lines: a pattern that looks ahead for the closing fence
    takes minutes on a page with many fences that are never closed.
    """
    lines: list[str] = []
    fence = ""  # what closes the block we are in
    after_blank = False
    for line in text.split("\n"):
        bare = line.lstrip(" \t>").rstrip()
        blank = not fence and not line.strip()
        if blank and after_blank:
            continue
        if fence:
            if bare == fence:
                fence = ""
        elif opening := _FENCE.match(bare):
            fence = opening[1]
        lines.append("" if blank else line)
        after_blank = blank
    return "\n".join(lines)


def _html_to_text(html: str, url: str) -> str:
    soup = BeautifulSoup(html, "html.parser")
    base = soup.find("base", href=True)
    base_url = url
    if base:
        with contextlib.suppress(ValueError):  # such as "http://[broken"
            base_url = urljoin(url, str(base["href"]))
    title = soup.title.get_text(strip=True) if soup.title else ""
    loads_scripts = soup.find("script", src=True) is not None
    text = convert(html, base_url=base_url).strip()
    # The converter repeats <title>, and layout markup leaves runs of blank lines.
    if title and text.startswith(title):
        text = text[len(title) :].lstrip()
    text = _collapse_blank_lines(text)
    if loads_scripts and len(text) < 100:
        text += (
            "\n\n(This page shows little text without JavaScript. Reading it needs "
            f"the full browser: {get_extras_install_command('browser')})"
        )
    if facts := _page_facts(soup):
        text = f"From the page's metadata:\n{facts}\n\n{text}"
    return f"# {title}\n\n{text}" if title else text


def fetch(response: requests.Response, url: str, deadline: float) -> str:
    """Turn a streamed response for ``url`` into the text the assistant reads."""
    header = response.headers.get("Content-Type", "")
    content_type = header.split(";")[0].strip().lower()
    if content_type and not _is_text(content_type):
        raise RuntimeError(
            f"{response.url} is {content_type}, not a page of text. "
            "Download it with the shell tool to work with it."
        )

    body, cut = _read_body(response, deadline)
    if (
        not content_type
        and not body.startswith((codecs.BOM_UTF16_LE, codecs.BOM_UTF16_BE))
        and (b"\0" in body[:1024] or body.startswith(b"%PDF-"))
    ):
        raise RuntimeError(f"{response.url} is a binary file, not a page of text.")

    is_html = content_type in _HTML_TYPES or (
        not content_type
        and body[:200].lstrip().lower().startswith((b"<!doctype html", b"<html"))
    )
    text = _decode(body, header, is_html)
    if is_html:
        text = _html_to_text(text, response.url)

    notes = []
    if response.status_code >= 400:
        notes.append(f"HTTP {response.status_code} {response.reason}")
    if response.url.rstrip("/") != url.rstrip("/"):
        notes.append(f"Redirected to {response.url}")
    if cut:
        text += f"\n\n[The page was cut off {cut}.]"
    return "\n".join([*notes, "", text]) if notes else text
