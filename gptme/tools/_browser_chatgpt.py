"""Web search through the ChatGPT login the conversation already runs on.

OpenAI searches the web itself for a ChatGPT subscription. Google and
DuckDuckGo mostly answer an automated browser with a CAPTCHA, so for somebody
who signed in with ChatGPT and has no search key this is the one that works.
"""

import logging
import time
from typing import Any

logger = logging.getLogger(__name__)

_PROVIDER = "openai-subscription"
_INSTRUCTIONS = (
    "Search the web for the user's query and answer it briefly from what you "
    "find. Link the page behind each statement. If the query is not a question, "
    "list the most relevant pages with their links and what they say."
)
# A search takes 5 to 15 seconds. The chat's own limits (ten minutes of silence,
# three retries) would keep search() from ever asking the next engine.
_SILENCE_TIMEOUT = 45
_TOTAL_TIMEOUT = 120


def _chat_model() -> str | None:
    """The conversation's model without its effort suffix, if ChatGPT runs it."""
    from ..llm.models import get_default_model

    model = get_default_model()
    if model is None or model.provider != _PROVIDER:
        return None
    return model.model.split(":")[0]


def has_chatgpt_search() -> bool:
    """Whether this conversation runs on a ChatGPT login.

    A stored login is not enough: somebody who chats with a local model should
    not have their searches sent to OpenAI because they once signed in there.
    """
    return _chat_model() is not None


def _request(query: str, model: str) -> dict[str, Any]:
    from ..llm.llm_openai_subscription import _transform_to_codex_request

    body = _transform_to_codex_request(
        [{"role": "user", "content": [{"type": "input_text", "text": query}]}],
        model,
        instructions=_INSTRUCTIONS,
    )
    # Set here, because the conversation's own effort wins over an argument.
    body["reasoning"] = {"effort": "low"}
    body["tools"] = [{"type": "web_search"}]
    body["tool_choice"] = "required"  # no answers from memory
    return body


def _ask(query: str, model: str) -> list[dict[str, Any]]:
    """Send the search and return the finished output items."""
    from ..llm import llm_openai_subscription as subscription

    auth = subscription.get_auth()
    deadline = time.monotonic() + _TOTAL_TIMEOUT
    items: list[dict[str, Any]] = []
    with subscription._http_session.post(
        subscription.CODEX_ENDPOINT,
        json=_request(query, model),
        headers={
            "Authorization": f"Bearer {auth.access_token}",
            "Content-Type": "application/json",
            "OpenAI-Beta": "responses=experimental",
            "chatgpt-account-id": auth.account_id,
            "originator": "gptme",
        },
        stream=True,
        timeout=(10, _SILENCE_TIMEOUT),
    ) as response:
        if response.status_code != 200:
            raise RuntimeError(f"HTTP {response.status_code}: {response.text[:300]}")
        for line in response.iter_lines():
            if time.monotonic() > deadline:
                raise TimeoutError(f"no answer after {_TOTAL_TIMEOUT} seconds")
            event = subscription._parse_sse_response(line) or {}
            kind = event.get("type")
            if kind == "response.output_item.done":
                items.append(event["item"])
            elif kind in ("response.completed", "response.done"):
                return items
            elif kind in ("response.failed", "response.incomplete", "error"):
                raise RuntimeError(f"the search did not finish ({kind})")
    raise RuntimeError("the connection ended before the answer did")


def _answer(items: list[dict[str, Any]]) -> str:
    """The text of the reply, with the cited pages it does not link itself."""
    if not any(item.get("type") == "web_search_call" for item in items):
        raise RuntimeError("the model answered without searching")
    parts = [
        part
        for item in items
        if item.get("type") == "message"
        for part in item.get("content") or []
        if part.get("type") == "output_text"
    ]
    text = "\n\n".join(part.get("text") or "" for part in parts).strip()
    if not text:
        raise RuntimeError("the search returned no answer")
    cited = {
        note["url"]: note.get("title") or note["url"]
        for part in parts
        for note in part.get("annotations") or []
        if note.get("type") == "url_citation" and note.get("url")
    }
    missing = [f"- {title}: {url}" for url, title in cited.items() if url not in text]
    return f"{text}\n\nSources:\n" + "\n".join(missing) if missing else text


def search_chatgpt(query: str) -> str:
    """Let OpenAI search the web for ``query`` and return its answer with links."""
    from ._url_safety import _get_allow_hosts

    model = _chat_model()
    if model is None:
        return "Error: ChatGPT search needs a conversation on a ChatGPT login"
    if _get_allow_hosts() is not None:
        # OpenAI's search reads any site and does not know the list.
        return "Error: ChatGPT search is off while --allow-hosts limits the sites"
    try:
        return _answer(_ask(query, model))
    except Exception as e:
        # Keep the shared "Error:" prefix so search() falls back to the next engine.
        logger.warning("ChatGPT search failed: %s", e)
        return f"Error: ChatGPT search failed: {e}"
