"""Web search through the ChatGPT login the conversation already runs on.

OpenAI searches the web itself for a ChatGPT subscription. Google and
DuckDuckGo mostly answer an automated browser with a CAPTCHA, so for somebody
who signed in with ChatGPT and has no search key this is the one that works.
"""

import logging
import re
import time
from collections.abc import Iterator
from typing import Any

import requests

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
# To connect and to read, when the login has to be renewed first.
_RENEWAL_TIMEOUT = (10, 30)


def _chat_model() -> str | None:
    """The conversation's model without its effort suffix, if ChatGPT runs it."""
    from ..llm.models import get_default_model

    model = get_default_model()
    if model is None or model.provider != _PROVIDER:
        return None
    return model.model.split(":")[0]


def has_chatgpt_search() -> bool:
    """Whether this conversation runs on a ChatGPT login and may search any site.

    A stored login is not enough: somebody who chats with a local model should
    not have their searches sent to OpenAI because they once signed in there.
    """
    from ._url_safety import _get_allow_hosts

    # OpenAI's search reads any site and does not know the list of --allow-hosts.
    return _chat_model() is not None and _get_allow_hosts() is None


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
    from ..llm.openai_responses import ResponsesStreamError

    deadline = time.monotonic() + _TOTAL_TIMEOUT

    def time_left() -> float:
        # Raises by itself when the subagent we run in was cancelled.
        subagent = subscription._subagent_time_left()
        left = deadline - time.monotonic()
        if subagent is not None:
            left = min(left, subagent)
        if left <= 0:
            raise TimeoutError("the search took too long")
        return left

    # Cutting a renewal short can lose the new refresh token when the old one is
    # already used up, and with it the login. So give it its time (twice, as
    # another process may be renewing it first) or leave it to the chat.
    if time_left() < 2 * sum(_RENEWAL_TIMEOUT) and subscription.needs_renewal():
        raise TimeoutError("not enough time left to renew the ChatGPT login")
    auth = subscription.get_auth(timeout=_RENEWAL_TIMEOUT)
    left = time_left()

    def lines(response: requests.Response) -> Iterator[bytes]:
        try:
            yield from response.iter_lines()
        except requests.RequestException:
            time_left()  # A chunked reply that we cut off ourselves raises here.
            raise

    items: list[dict[str, Any]] = []
    with (
        subscription._http_session.post(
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
            timeout=(min(10, left), min(_SILENCE_TIMEOUT, left)),
        ) as response,
        # Ends a read that is still waiting when the time is up.
        subscription._response_deadline(response, time_left()),
    ):
        if response.status_code != 200:
            raise RuntimeError(f"HTTP {response.status_code}: {response.text[:300]}")
        for line in lines(response):
            time_left()
            event = subscription._parse_sse_response(line) or {}
            kind = event.get("type")
            if kind == "response.output_item.done":
                items.append(event["item"])
            elif event.get("done") or kind in ("response.completed", "response.done"):
                return items
            elif kind == "response.incomplete":
                raise RuntimeError("the answer was cut off")
            elif kind in ("response.failed", "error"):
                failed = event.get("response") or {}
                raise ResponsesStreamError.from_error(
                    kind, failed.get("error") or event.get("error") or event
                )
    time_left()  # Say so if it was our own limit that ended the connection.
    raise RuntimeError("the connection ended before the answer did")


def _answer(items: list[dict[str, Any]]) -> str:
    """The text of the reply, with the cited pages it does not link itself."""
    if not any(
        item.get("type") == "web_search_call" and item.get("status") != "failed"
        for item in items
    ):
        raise RuntimeError("the model answered without searching")
    parts = [
        part
        for item in items
        if item.get("type") == "message" and item.get("phase") != "commentary"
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
    missing = [
        f"- {title}: {url}"
        for url, title in cited.items()
        # The whole address: a longer one that starts the same is another page.
        if not re.search(re.escape(url) + r"(?![\w/?#&=%-]|\.\w)", text)
    ]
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
