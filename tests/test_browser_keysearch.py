"""Search through the web search of the provider whose key is there."""

from unittest.mock import Mock, patch

import pytest

from gptme.tools import _browser_keysearch as keysearch
from gptme.tools.browser import _available_search_engines, search

# conftest replaces this for every test; keep the real one for the tests below.
real_available_key_engines = keysearch.available_key_engines


@pytest.fixture
def keys(monkeypatch):
    def use(**present: str):
        monkeypatch.setattr(
            keysearch, "_key", lambda engine: present.get(engine) or None
        )
        monkeypatch.setattr(
            keysearch, "available_key_engines", real_available_key_engines
        )

    return use


def test_engines_follow_the_keys_that_are_there(keys):
    keys(gemini="g", openai="o")
    assert real_available_key_engines() == ["openai", "gemini"]


@pytest.mark.parametrize(
    ("engine", "name"),
    [
        ("openai", "OPENAI_BASE_URL"),
        ("openai", "OPENAI_API_BASE"),
        ("anthropic", "ANTHROPIC_BASE_URL"),
        ("openai", "LLM_PROXY_URL"),
        ("anthropic", "LLM_PROXY_URL"),
        ("gemini", "LLM_PROXY_URL"),
    ],
)
def test_a_key_for_another_server_is_not_sent_to_the_provider(
    monkeypatch, engine, name
):
    key_name = keysearch._ENV[engine]
    env = {key_name: "gateway-token", name: "https://gateway.example/v1"}
    config = Mock(get_env=env.get)
    monkeypatch.setattr("gptme.config.get_config", lambda: config)
    monkeypatch.setattr("gptme.credentials.get_stored_api_key", lambda engine: None)
    assert engine not in real_available_key_engines()
    monkeypatch.setattr("gptme.credentials.get_stored_api_key", lambda engine: "own")
    assert keysearch._key(engine) == "own"
    env.pop(name)
    assert keysearch._key(engine) == "gateway-token"


@patch("gptme.tools.browser.has_perplexity", True)
@patch("gptme.tools.browser.browser", "playwright")
def test_key_engines_come_after_perplexity_and_the_browser(keys):
    keys(anthropic="a")
    assert _available_search_engines() == ["perplexity", "google", "anthropic"]


@patch("gptme.tools.browser.has_perplexity", False)
@patch("gptme.tools.browser.browser", None)
def test_without_any_key_the_error_names_what_would_work(keys):
    keys()
    result = search("weather in Lund tomorrow")
    assert result.startswith("Error: No search backends")
    for name in ("OPENROUTER_API_KEY", "ANTHROPIC_API_KEY", "GEMINI_API_KEY"):
        assert name in result


@patch("gptme.tools.browser.has_perplexity", False)
@patch("gptme.tools.browser.browser", None)
def test_search_falls_back_to_the_next_key(keys, monkeypatch):
    keys(openai="o", gemini="g")
    calls = []

    def fake(query, engine):
        calls.append(engine)
        return "Error: quota" if engine == "openai" else "Sunny [1]"

    monkeypatch.setattr(keysearch, "search_with_key", fake)
    assert search("weather") == "Sunny [1]"
    assert calls == ["openai", "gemini"]


def test_anthropic_answer_lists_cited_pages():
    data = {
        "content": [
            {"type": "server_tool_use", "name": "web_search"},
            {
                "type": "web_search_tool_result",
                "content": [{"url": "https://a.example", "title": "A"}],
            },
            {"type": "text", "text": "The newest is v0.14.5", "citations": None},
            {
                "type": "text",
                "text": " (released in December).",
                "citations": [
                    {"url": "https://b.example/r", "title": "Releases"},
                    {"url": "https://b.example/r", "title": "Releases"},
                ],
            },
        ]
    }
    assert keysearch._anthropic_answer(data) == (
        "The newest is v0.14.5 (released in December).\n\n"
        "Sources:\n[1] Releases - https://b.example/r"
    )


def test_anthropic_answer_without_citations_lists_search_results():
    data = {
        "content": [
            {
                "type": "web_search_tool_result",
                "content": [{"url": "https://a.example", "title": "A"}],
            },
            {"type": "text", "text": "Rain."},
        ]
    }
    assert keysearch._anthropic_answer(data).endswith("[1] A - https://a.example")


def test_a_failed_anthropic_search_is_an_error_so_search_moves_on():
    data = {
        "content": [
            {
                "type": "web_search_tool_result",
                "content": {"type": "web_search_tool_result_error"},
            },
            {"type": "text", "text": "I could not search."},
        ]
    }
    assert keysearch._anthropic_answer(data).startswith("Error:")
    # One that failed after another worked, as at the limit of searches, is fine.
    worked = {
        "type": "web_search_tool_result",
        "content": [{"url": "https://a.example", "title": "A"}],
    }
    data["content"].insert(0, worked)
    assert keysearch._anthropic_answer(data).endswith("[1] A - https://a.example")


def test_openai_answer_lists_url_citations():
    data = {
        "output": [
            {"type": "web_search_call"},
            {
                "type": "message",
                "content": [
                    {
                        "type": "output_text",
                        "text": "Sunny, 3 °C.",
                        "annotations": [
                            {
                                "type": "url_citation",
                                "url": "https://smhi.example",
                                "title": "SMHI",
                            }
                        ],
                    }
                ],
            },
        ]
    }
    assert keysearch._openai_answer(data) == (
        "Sunny, 3 °C.\n\nSources:\n[1] SMHI - https://smhi.example"
    )


def test_gemini_answer_lists_grounding_chunks():
    data = {
        "candidates": [
            {
                "content": {"parts": [{"text": "Cloudy."}]},
                "groundingMetadata": {
                    "groundingChunks": [
                        {"web": {"uri": "https://x.example", "title": "yr.no"}}
                    ]
                },
            }
        ]
    }
    assert keysearch._gemini_answer(data).endswith("[1] yr.no - https://x.example")


def test_an_answer_from_memory_is_an_error_so_search_moves_on():
    said = {"type": "output_text", "text": "Fine."}
    message = {"type": "message", "content": [said]}
    failed = {"type": "web_search_call", "status": "failed"}
    text = {"content": {"parts": [{"text": "Fine."}]}}
    for answer in (
        keysearch._openai_answer({"output": [message]}),
        keysearch._openai_answer({"output": [failed, message]}),
        keysearch._gemini_answer({"candidates": [text]}),
        keysearch._anthropic_answer({"content": [{"type": "text", "text": "Fine."}]}),
    ):
        assert answer.startswith("Error:")


def test_an_empty_answer_is_an_error_so_search_moves_on():
    assert keysearch._gemini_answer({"candidates": []}).startswith("Error:")


def test_gemini_key_goes_in_a_header_not_the_url(keys, monkeypatch):
    keys(gemini="secret-key")
    response = Mock()
    response.json.return_value = {
        "candidates": [
            {
                "content": {"parts": [{"text": "Fine."}]},
                "groundingMetadata": {"webSearchQueries": ["weather"]},
            }
        ]
    }
    post = Mock(return_value=response)
    monkeypatch.setattr(keysearch.requests, "post", post)
    assert keysearch.search_with_key("weather", "gemini") == "Fine."
    url = post.call_args.args[0]
    assert "secret-key" not in url
    assert post.call_args.kwargs["headers"] == {"x-goog-api-key": "secret-key"}
    assert post.call_args.kwargs["json"]["tools"] == [{"google_search": {}}]


def test_a_failing_call_returns_an_error(keys, monkeypatch):
    keys(gemini="g")
    monkeypatch.setattr(
        keysearch.requests, "post", Mock(side_effect=ConnectionError("down"))
    )
    assert keysearch.search_with_key("q", "gemini").startswith(
        "Error: web search through gemini"
    )


def test_anthropic_answer_drops_the_announcement_before_the_search():
    data = {
        "content": [
            {"type": "text", "text": "I'll search for that."},
            {"type": "server_tool_use"},
            {"type": "web_search_tool_result", "content": []},
            {"type": "text", "text": "Sunny."},
        ]
    }
    assert keysearch._anthropic_answer(data) == "Sunny."


def test_anthropic_paused_turn_is_not_an_answer():
    data = {
        "stop_reason": "pause_turn",
        "content": [{"type": "text", "text": "I'll search for that."}],
    }
    assert keysearch._anthropic_answer(data).startswith("Error:")


def test_openai_key_is_not_sent_to_openai_base_url(monkeypatch):
    openai = pytest.importorskip("openai")
    client = Mock()
    client.return_value.responses.create.return_value.model_dump.return_value = {}
    monkeypatch.setenv("OPENAI_BASE_URL", "http://localhost:1/v1")
    monkeypatch.setattr(openai, "OpenAI", client)
    monkeypatch.setattr(keysearch, "_key", lambda engine: "sk-test")
    keysearch.search_with_key("q", "openai")
    assert client.call_args.kwargs["base_url"] == "https://api.openai.com/v1"


def test_anthropic_key_is_not_sent_to_anthropic_base_url(monkeypatch):
    anthropic = pytest.importorskip("anthropic")
    client = Mock()
    client.return_value.messages.create.return_value.model_dump.return_value = {}
    monkeypatch.setenv("ANTHROPIC_BASE_URL", "http://localhost:1")
    monkeypatch.setattr(anthropic, "Anthropic", client)
    monkeypatch.setattr(keysearch, "_key", lambda engine: "sk-test")
    keysearch.search_with_key("q", "anthropic")
    assert client.call_args.kwargs["base_url"] == "https://api.anthropic.com"
