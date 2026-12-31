"""Web search through the web search an LLM provider offers with its key.

Anthropic, OpenAI and Gemini can search the web themselves. Whoever has one
of their keys can search without a browser or a Perplexity key; the call uses
the provider's cheap model (``SUMMARY_MODELS``) and returns the answer with
the pages it cites, in the same form as the Perplexity backend.
"""

import logging
from typing import Any, Literal

import requests

from ._browser_perplexity import _with_sources

logger = logging.getLogger(__name__)

KeyEngine = Literal["anthropic", "openai", "gemini"]
KEY_ENGINES: tuple[KeyEngine, ...] = ("anthropic", "openai", "gemini")
_ENV = {
    "anthropic": "ANTHROPIC_API_KEY",
    "openai": "OPENAI_API_KEY",
    "gemini": "GEMINI_API_KEY",
}
# Variables that send the provider's requests to another server.
_BASE_URL_ENV = {
    "anthropic": ("LLM_PROXY_URL", "ANTHROPIC_BASE_URL"),
    "openai": ("LLM_PROXY_URL", "OPENAI_BASE_URL", "OPENAI_API_BASE"),
    "gemini": ("LLM_PROXY_URL",),
}
ANTHROPIC_DEFAULT_BASE_URL = "https://api.anthropic.com"
_TIMEOUT = 120  # seconds; a search answer takes a few searches and a summary
_PROMPT = "Search the web and answer briefly: "


def _key(engine: KeyEngine) -> str | None:
    from ..config import get_config
    from ..credentials import get_stored_api_key

    config = get_config()
    stored = get_stored_api_key(engine)
    if any(config.get_env(name) for name in _BASE_URL_ENV[engine]):
        # The key in the environment may belong to that server, so the provider
        # must not see it. One saved for the provider itself is fine.
        return stored
    return config.get_env(_ENV[engine]) or stored


def available_key_engines() -> list[KeyEngine]:
    """The providers with a key here, in the order they are tried."""
    return [engine for engine in KEY_ENGINES if _key(engine)]


def _model(engine: KeyEngine) -> str:
    from ..llm.models import get_recommended_model, get_summary_model

    return get_summary_model(engine) or get_recommended_model(engine)


def _anthropic_answer(data: dict[str, Any]) -> str:
    if data.get("stop_reason") == "pause_turn":
        return "Error: the search did not finish"
    blocks = data.get("content") or []
    # What Claude says before its first search only announces the search.
    results = [
        b.get("content") for b in blocks if b.get("type") == "web_search_tool_result"
    ]
    kinds = [b.get("type") for b in blocks]
    # A failed search has an error object where the list of pages would be.
    searched = (
        any(isinstance(r, list) for r in results)
        if results
        else "server_tool_use" in kinds
    )
    if "server_tool_use" in kinds:
        blocks = blocks[kinds.index("server_tool_use") :]
    text = "".join(b.get("text") or "" for b in blocks if b.get("type") == "text")
    sources = [
        (c.get("title") or "", c.get("url") or "")
        for b in blocks
        if b.get("type") == "text"
        for c in b.get("citations") or []
    ]
    if not sources:  # no citation: list the pages the search returned
        sources = [
            (r.get("title") or "", r.get("url") or "")
            for b in blocks
            if b.get("type") == "web_search_tool_result"
            and isinstance(b.get("content"), list)
            for r in b["content"]
        ]
    return _answer(text, sources, searched)


def _openai_answer(data: dict[str, Any]) -> str:
    parts = [
        part
        for item in data.get("output") or []
        if item.get("type") == "message"
        for part in item.get("content") or []
        if part.get("type") == "output_text"
    ]
    sources = [
        (a.get("title") or "", a.get("url") or "")
        for part in parts
        for a in part.get("annotations") or []
        if a.get("type") == "url_citation"
    ]
    searched = any(
        item.get("type") == "web_search_call" and item.get("status") != "failed"
        for item in data.get("output") or []
    )
    return _answer("".join(p.get("text") or "" for p in parts), sources, searched)


def _gemini_answer(data: dict[str, Any]) -> str:
    candidate = (data.get("candidates") or [{}])[0]
    parts = (candidate.get("content") or {}).get("parts") or []
    grounding = candidate.get("groundingMetadata") or {}
    chunks = grounding.get("groundingChunks") or []
    sources = [
        ((c.get("web") or {}).get("title") or "", (c.get("web") or {}).get("uri") or "")
        for c in chunks
    ]
    searched = bool(chunks or grounding.get("webSearchQueries"))
    return _answer("".join(p.get("text") or "" for p in parts), sources, searched)


def _answer(text: str, sources: list[tuple[str, str]], searched: bool) -> str:
    if not searched:
        # From memory, or an apology; an error lets the next engine try.
        return "Error: the model answered without a working web search"
    if not text.strip():
        return "Error: the search returned no answer"
    unique = list(dict.fromkeys((" ".join(t.split()), u) for t, u in sources if u))
    return _with_sources(text.strip(), unique)


def search_with_key(query: str, engine: KeyEngine) -> str:
    """Answer ``query`` with ``engine``'s own web search and list its sources."""
    key = _key(engine)
    if not key:
        return f"Error: {_ENV[engine]} is not set"
    model = _model(engine)
    prompt = _PROMPT + query
    try:
        if engine == "anthropic":
            import anthropic

            # Explicit, or the SDK sends the Anthropic key to ANTHROPIC_BASE_URL.
            client = anthropic.Anthropic(
                api_key=key, base_url=ANTHROPIC_DEFAULT_BASE_URL, timeout=_TIMEOUT
            )
            response = client.messages.create(
                model=model,
                max_tokens=4096,
                tools=[
                    {"type": "web_search_20260318", "name": "web_search", "max_uses": 3}
                ],
                messages=[{"role": "user", "content": prompt}],
            )
            return _anthropic_answer(response.model_dump())
        if engine == "openai":
            from openai import OpenAI

            from ..llm.llm_openai import OPENAI_DEFAULT_BASE_URL

            # Explicit, or the SDK sends the OpenAI key to OPENAI_BASE_URL.
            client_oa = OpenAI(
                api_key=key, base_url=OPENAI_DEFAULT_BASE_URL, timeout=_TIMEOUT
            )
            result = client_oa.responses.create(
                model=model,
                tools=[{"type": "web_search"}],
                tool_choice="required",
                input=prompt,
            )
            return _openai_answer(result.model_dump())
        reply = requests.post(
            f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent",
            headers={"x-goog-api-key": key},
            json={
                "contents": [{"parts": [{"text": prompt}]}],
                "tools": [{"google_search": {}}],
            },
            timeout=_TIMEOUT,
        )
        reply.raise_for_status()
        return _gemini_answer(reply.json())
    except Exception as e:
        # Never echo the request: a requests error can carry the URL, not the key,
        # but keep the message short and keep the "Error:" prefix for fallback.
        logger.warning("Web search through %s failed", engine, exc_info=e)
        return f"Error: web search through {engine} ({model}) failed: {type(e).__name__}: {e}"
