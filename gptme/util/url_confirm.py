"""Ask before the links in a message are opened."""

import logging
import re
import time
from collections import deque

from .terminal import show_terminal_controls

logger = logging.getLogger(__name__)

PASTED_LINKS_NOTE = (
    "A link in a pasted email can confirm or cancel something when it is opened."
)

# An answer that comes sooner was not meant for the question: lines pasted into a
# terminal that doesn't mark a paste arrive as typed ones, and one may say "Yes".
READ_DELAY = 0.2

# The same answer that often in a row is no pasted text: something answers by itself.
_MAX_SAME_ANSWERS = 10_000

# Characters that take no room: newsletters pad "empty" lines with them.
_INVISIBLE = (
    r"\u00ad\u034f\u061c\u115f\u1160\u17b4\u17b5\u180b-\u180f\u200b-\u200f"
    r"\u2060-\u2064\u2800\u3164\ufe00-\ufe0f\ufeff\uffa0\U000e0000-\U000e0fff"
)
_BLANK = re.compile(rf"[\s{_INVISIBLE}]+")

# Nothing but the name or number of the site, and maybe a port, before the path.
_PLAIN_SITE = re.compile(
    r"https?://(?:[a-z0-9._-]+|\[[0-9a-f:.]+\])(?::\d*)?(?:[/?#]|$)",
    re.IGNORECASE | re.ASCII,  # without ASCII, [a-z] also matches a dotless i
)

# The latest texts pasted into this process that have links among other words.
_pasted_texts: deque[str] = deque(maxlen=100)
_MAX_PASTED_CHARS = 1_000_000  # of all of them, but the latest always stays

# After an address: it goes on, so this is the beginning of a longer one.
_GOES_ON = r"[?.,!:;)]*[\w/%&=#~+@-]"


def note_paste(text: str) -> None:
    """Remember a pasted text, so that a bare Enter doesn't open its links.

    A link pasted by itself is one the user picked, as in "summarize <link>".
    """
    if "://" in text and not all(
        word.lower().startswith(("http://", "https://")) for word in text.split()
    ):
        _pasted_texts.append(text)
        while len(_pasted_texts) > 1 and (
            sum(map(len, _pasted_texts)) > _MAX_PASTED_CHARS
        ):
            del _pasted_texts[0]


def _first_paragraph(content: str) -> str:
    lines: list[str] = []
    for line in content.splitlines():
        visible = _BLANK.sub("", line)
        if visible.startswith(">") or (lines and not visible):
            break
        if visible:
            lines.append(line)
    return "\n".join(lines)


def has_pasted_urls(content: str) -> bool:
    """Whether a URL came with a pasted text, such as an email.

    That is a URL in a text the terminal reported as pasted. Not every paste is
    known (an argument, an entry from the history), so it is also any URL that
    stands only below the first paragraph, or in lines quoted with ``>``.

    Such a link came with the text, and opening it can act on it ("cancel your
    booking with one click"), so a bare Enter must not open it.
    """
    from .context import extract_urls  # fmt: skip

    urls = set(extract_urls(content))
    for url in urls:
        whole = re.compile(rf"{re.escape(url)}(?!{_GOES_ON})")
        if any(whole.search(text) for text in _pasted_texts):
            return True
    return not urls <= set(extract_urls(_first_paragraph(content)))


def display_url(url: str) -> str:
    """The address as plain text, naming the site if that is easy to misread."""
    shown = re.sub(
        f"[{_INVISIBLE}]",
        lambda m: m[0].encode("ascii", "backslashreplace").decode(),
        show_terminal_controls(url),
    )
    if _PLAIN_SITE.match(url):
        return shown
    # As browsers and requests read it: a backslash ends the name like a slash.
    match = re.match(r"https?:[\\/]*([^\\/?#]*)", url, re.IGNORECASE)
    host = match[1].rpartition("@")[2] if match else ""
    if not host.isascii():
        import idna  # comes with requests  # fmt: skip

        name, colon, port = host.partition(":")
        try:
            host = idna.encode(name, uts46=True).decode() + colon + port
        except idna.IDNAError:
            host = host.encode("ascii", "backslashreplace").decode()
    return f"{shown}  (opens {show_terminal_controls(host)})"


def _ask(question: str) -> str:
    from rich import print as rprint

    from .prompt import prompt_alert

    ignored = same = 0
    previous = None
    while same < _MAX_SAME_ANSWERS:
        asked_at = time.monotonic()
        response = prompt_alert(question)
        if time.monotonic() - asked_at >= READ_DELAY:
            break
        ignored += bool(response)
        same = same + 1 if response == previous else 1
        previous = response
    else:
        response = "n"
    if ignored:
        lines = "1 line" if ignored == 1 else f"{ignored} lines"
        rprint(
            f"[yellow]Not sent: {lines} that came in before you could read the "
            "question. Was it a pasted text? Arrow up brings the lines back.[/yellow]"
        )
    return response


def confirm_urls(urls: list[str], default: bool = True) -> list[str]:
    """Prompt user to confirm which URLs to read.

    Args:
        urls: List of URLs found in the message
        default: Whether a bare Enter reads them

    Returns:
        List of URLs the user confirmed to read
    """
    from rich import print as rprint
    from rich.text import Text

    from .program_status import program_status

    if not urls:
        return []

    # Text: brackets in an address are not markup
    if len(urls) == 1:
        rprint(
            Text.assemble(
                ("Found URL in message:", "yellow"), " ", display_url(urls[0])
            )
        )
    else:
        rprint(f"[yellow]Found {len(urls)} URLs in message:[/yellow]")
        for i, url in enumerate(urls, 1):
            rprint(Text(f"  {i}. {display_url(url)}"))
    if not default:
        rprint(f"[yellow]{PASTED_LINKS_NOTE}[/yellow]")

    try:
        # The turn cannot proceed until the user answers, and this prompt runs
        # before any turn scope starts, so report it or the terminal keeps
        # showing the previous idle/done state while approval is required.
        with program_status("blocked", "permission"):
            response = _ask(
                f"Read URL(s)? [{'Y/n' if default else 'y/N'}/select numbers]"
            )
    except (EOFError, KeyboardInterrupt):
        return []

    if response in ("n", "no") or (not response and not default):
        logger.info("User declined to read URLs")
        return []

    if response in ("", "y", "yes"):
        return urls

    # Parse number selection (e.g., "1,3" or "1 3" or "1-3")
    selected: list[str] = []
    for part in re.split(r"[,\s]+", response):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            try:
                start, end = map(int, part.split("-", 1))
                selected.extend(
                    urls[i - 1] for i in range(start, end + 1) if 1 <= i <= len(urls)
                )
            except ValueError:
                continue
        else:
            try:
                idx = int(part)
                if 1 <= idx <= len(urls):
                    selected.append(urls[idx - 1])
            except ValueError:
                continue

    if not selected:
        # If parsing failed or no valid selection, treat empty as abort
        logger.info("No valid URL selection, skipping all")
        return []

    return selected
