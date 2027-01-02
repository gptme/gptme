"""
Perplexity search backend for the browser tool.
"""

import logging
import re
from typing import Any

from ..llm.constants import OPENROUTER_APP_HEADERS

logger = logging.getLogger(__name__)


SYSTEM_PROMPT = """You are a helpful AI assistant.

Rules:
1. Provide only the final answer. It is important that you do not include any explanation on the steps below.
2. Do not show the intermediate steps information.

Steps:
1. Decide if the answer should be a brief sentence or a list of suggestions.
2. If it is a list of suggestions, first, write a brief and natural introduction based on the original query.
3. Followed by a list of suggestions, each suggestion should be split by two newlines.
""".strip()


def _sources(data: dict[str, Any]) -> list[tuple[str, str]]:
    """Return the (title, url) pairs a response carries, in ``[n]`` marker order.

    Perplexity puts them in top-level ``search_results`` (or plain ``citations``
    URLs); OpenRouter moves them to ``url_citation`` annotations on the message.
    """
    message = data["choices"][0]["message"]
    items = (
        data.get("search_results")
        or [
            a.get("url_citation") or {}
            for a in message.get("annotations") or []
            if a.get("type") == "url_citation"
        ]
        or [{"url": url} for url in data.get("citations") or []]
    )
    return [
        (" ".join((item.get("title") or "").split()), item.get("url") or "")
        for item in items
    ]


# Fenced blocks (opened at the start of a line, optionally behind blockquote
# markers or a list bullet) and inline code spans (a backtick run closed by one
# of the same length): indexing such as ``xs[3]`` there is not a citation
# marker. A triple backtick mentioned mid-sentence opens nothing. A fence
# inside a blockquote ends where the quote ends, even unclosed; any other
# fence runs to its closing line or the end of the answer.
_LIST = r"(?:(?:[-*+]|\d+[.)])[ \t]+)?"
_QUOTE = r"[ \t]*>[ \t>]*"
# A closing fence is at least as long as its opener, in the same character, and
# is followed by nothing but whitespace (a CRLF answer ends its lines with ``\r``).
_LONGER = r"(?:(?<=`)`*|(?<=~)~*)[ \t]*"
_CLOSE = rf"{_LONGER}\r?$"
# Backticks after a backtick run make it an inline span, not an opening fence.
_OPEN = r"(`{3,}(?=[^\n`]*$)|~{3,})[^\n]*"
_CODE = re.compile(
    rf"^{_QUOTE}{_LIST}{_OPEN}"
    rf"(?:\n(?!{_QUOTE}{_LIST}\1{_CLOSE})[ \t]*>[^\n]*)*"
    rf"(?:\n{_QUOTE}{_LIST}\1{_LONGER})?"
    rf"|^[ \t]*{_LIST}{_OPEN}(?s:.*?)(?:^[ \t]*{_LIST}\2{_CLOSE}|\Z)"
    r"|(?<!`)(`+)(?!`)[^\n]*?(?<!`)\3(?!`)",
    re.MULTILINE,
)


def _with_sources(content: str, sources: list[tuple[str, str]]) -> str:
    """Append the links behind the ``[n]`` markers in ``content``.

    A response lists every page it looked at, so only the cited ones are kept,
    or all of them when the answer has no usable marker.
    """
    numbered = [(n, title, url) for n, (title, url) in enumerate(sources, 1) if url]
    # Markers follow words directly ("France[1][2]"), so they cannot be told
    # apart from indexing by the preceding character; only code is skipped.
    markers = {int(n) for n in re.findall(r"\[(\d+)\]", _CODE.sub(" ", content))}
    cited = [source for source in numbered if source[0] in markers]
    lines = [
        f"[{n}] {title} - {url}" if title else f"[{n}] {url}"
        for n, title, url in cited or numbered
    ]
    if not lines:
        return content
    return f"{content}\n\nSources:\n" + "\n".join(lines)


def search_perplexity(query: str) -> str:
    """Search using Perplexity AI API."""
    try:
        # Try to import OpenAI
        try:
            from openai import OpenAI
        except ImportError:
            return (
                "Error: OpenAI package not installed. Install with: pip install openai"
            )

        from ..config import get_config

        cfg = get_config()

        # Get API key - try Perplexity first, then OpenRouter
        api_key = cfg.get_env("PERPLEXITY_API_KEY")
        use_openrouter = False

        if not api_key:
            api_key = cfg.get_env("OPENROUTER_API_KEY")
            if api_key:
                use_openrouter = True

        if not api_key:
            return "Error: Perplexity search not available. Set PERPLEXITY_API_KEY or OPENROUTER_API_KEY environment variable or add it to ~/.config/gptme/config.toml"

        # Create client and search
        headers: dict[str, str] = {}
        if use_openrouter:
            client = OpenAI(
                api_key=api_key,
                base_url="https://openrouter.ai/api/v1",
            )
            model = "perplexity/sonar-pro"
            headers |= OPENROUTER_APP_HEADERS
        else:
            client = OpenAI(
                api_key=api_key,
                base_url="https://api.perplexity.ai",
            )
            model = "sonar-pro"
            headers["X-Pplx-Integration"] = "gptme"

        response = client.chat.completions.create(
            model=model,
            extra_headers=headers,
            messages=[
                {
                    "role": "system",
                    "content": SYSTEM_PROMPT,
                },
                {
                    "role": "user",
                    "content": query,
                },
            ],
        )

        msg = response.choices[0].message
        if not msg.content:
            return "Error: No response from Perplexity API"

        try:
            sources = _sources(response.model_dump())
        except Exception:
            # Source fields are untyped raw JSON; an odd shape must not turn a
            # good answer into an "Error:" that sends search() to another engine.
            logger.warning("Could not read Perplexity sources", exc_info=True)
            return msg.content
        return _with_sources(msg.content, sources)

    except Exception as e:
        # Keep the shared "Error:" prefix so search() falls back to the next engine.
        return f"Error: Perplexity search failed: {e}"


def has_perplexity_key() -> bool:
    """Check if Perplexity or OpenRouter API key is available."""
    from ..config import get_config

    cfg = get_config()
    return bool(cfg.get_env("PERPLEXITY_API_KEY") or cfg.get_env("OPENROUTER_API_KEY"))
