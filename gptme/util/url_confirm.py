"""Ask before the links in a message are opened."""

import logging
import re

logger = logging.getLogger(__name__)

PASTED_LINKS_NOTE = (
    "A link in a pasted email can confirm or cancel something when it is opened."
)


def has_pasted_urls(content: str) -> bool:
    """Whether a URL stands only in a pasted text, such as an email.

    That is everything below the first paragraph, and lines quoted with ``>``.

    Such a link came with the text, and opening it can act on it ("cancel your
    booking with one click"), so a bare Enter must not open it.
    """
    from .context import extract_urls  # fmt: skip

    request = re.split(r"(?:^|\n)[^\S\n]*(?:\n|>)", content.strip(), maxsplit=1)[0]
    return not set(extract_urls(content)) <= set(extract_urls(request))


def confirm_urls(urls: list[str], default: bool = True) -> list[str]:
    """Prompt user to confirm which URLs to read.

    Args:
        urls: List of URLs found in the message
        default: Whether a bare Enter reads them

    Returns:
        List of URLs the user confirmed to read
    """
    from rich import print as rprint

    from .program_status import program_status
    from .prompt import prompt_alert

    if not urls:
        return []

    if len(urls) == 1:
        rprint(f"[yellow]Found URL in message:[/yellow] {urls[0]}")
    else:
        rprint(f"[yellow]Found {len(urls)} URLs in message:[/yellow]")
        for i, url in enumerate(urls, 1):
            rprint(f"  {i}. {url}")
    if not default:
        rprint(f"[yellow]{PASTED_LINKS_NOTE}[/yellow]")

    try:
        # The turn cannot proceed until the user answers, and this prompt runs
        # before any turn scope starts, so report it or the terminal keeps
        # showing the previous idle/done state while approval is required.
        with program_status("blocked", "permission"):
            response = prompt_alert(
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
