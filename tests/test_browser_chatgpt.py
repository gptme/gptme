"""Web search through the conversation's ChatGPT login."""

from unittest.mock import patch

import pytest

from gptme.llm import llm_openai_subscription as subscription
from gptme.llm.models import set_default_model
from gptme.llm.models.resolution import _default_model_var
from gptme.tools import browser
from gptme.tools._url_safety import set_session_allow_hosts


@pytest.fixture(autouse=True)
def _browser_without_keys(monkeypatch):
    monkeypatch.setattr(browser, "browser", "lynx")
    monkeypatch.setattr(browser, "has_perplexity", False)
    monkeypatch.setattr(
        browser, "search_lynx", lambda query, engine: f"{engine} result", raising=False
    )
    token = _default_model_var.set(None)
    yield
    _default_model_var.reset(token)
    set_session_allow_hosts(None)


def test_a_chatgpt_conversation_searches_through_its_login():
    set_default_model("openai-subscription/gpt-6-astra:high")
    with patch.object(subscription, "chat", return_value="91 x 55 mm\n") as chat:
        assert browser.search("meishi size") == "91 x 55 mm"
    messages, model = chat.call_args.args
    assert messages[-1].content == "meishi size"
    assert model == "gpt-6-astra:low"
    assert chat.call_args.kwargs == {"web_search": True}


@pytest.mark.parametrize("model", [None, "openai/gpt-6-luna", "local/llama3.2:3b"])
def test_other_conversations_never_use_the_login(model):
    if model:
        set_default_model(model)
    with patch.object(subscription, "chat") as chat:
        assert browser.search("query") == "google result"
        assert browser.search("query", "chatgpt").startswith("Error:")
    chat.assert_not_called()


@pytest.mark.parametrize("reply", [ConnectionError("down"), "", " \n"])
def test_a_failed_search_asks_the_next_engine(reply):
    set_default_model("openai-subscription/gpt-6-astra")
    with patch.object(subscription, "chat", side_effect=[reply]):
        assert browser.search("query") == "google result"


def test_the_host_allowlist_holds():
    set_default_model("openai-subscription/gpt-6-astra")
    set_session_allow_hosts(["example.com"])
    with patch.object(subscription, "chat") as chat:
        assert browser.search("query", "chatgpt").startswith("Error:")
    chat.assert_not_called()


@pytest.mark.parametrize("web_search", [True, False])
def test_the_request_offers_web_search_only_when_asked(web_search):
    class Stop(Exception):
        pass

    auth = subscription.SubscriptionAuth(
        access_token="t", refresh_token=None, account_id="a", expires_at=0
    )
    with (
        patch.object(subscription, "get_auth", return_value=auth),
        patch.object(subscription._http_session, "post", side_effect=Stop) as post,
        pytest.raises(Stop),
    ):
        subscription.chat([], "gpt-6-astra", web_search=web_search)
    tools = post.call_args.kwargs["json"].get("tools")
    assert tools == ([{"type": "web_search"}] if web_search else None)
