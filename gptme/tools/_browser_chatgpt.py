"""Web search through the ChatGPT login the conversation already runs on.

OpenAI searches the web itself for a ChatGPT subscription. Google and
DuckDuckGo mostly answer an automated browser with a CAPTCHA, so for somebody
who signed in with ChatGPT and has no search key this is the one that works.
"""

import logging

logger = logging.getLogger(__name__)

_PROVIDER = "openai-subscription"
_INSTRUCTIONS = (
    "Search the web for the user's query and answer it briefly from what you "
    "find. Link the page behind each statement. If the query is not a question, "
    "list the most relevant pages with their links and what they say."
)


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


def search_chatgpt(query: str) -> str:
    """Let OpenAI search the web for ``query`` and return its answer with links."""
    from ..llm import llm_openai_subscription as subscription
    from ..message import Message
    from ._url_safety import _validate_entry_url

    model = _chat_model()
    if model is None:
        return "Error: ChatGPT search needs a conversation on a ChatGPT login"
    # Searching is web access: honour the allowlist, as the other engines do.
    _validate_entry_url(subscription.CODEX_ENDPOINT)
    try:
        answer = subscription.chat(
            [Message("system", _INSTRUCTIONS), Message("user", query)],
            f"{model}:low",
            web_search=True,
        )
    except Exception as e:
        # Keep the shared "Error:" prefix so search() falls back to the next engine.
        logger.warning("ChatGPT search failed", exc_info=True)
        return f"Error: ChatGPT search failed: {e}"
    return answer.strip() or "Error: ChatGPT search returned no answer"
