"""One failed OpenRouter model listing must not be repeated for every lookup."""

import pytest
import requests

from gptme.config import Config, set_config
from gptme.llm import llm_openai


class _Network:
    """Counts model-list requests, and fails them while ``down``."""

    def __init__(self) -> None:
        self.calls = 0
        self.down = True
        self.body = b'{"data": []}'

    def get(self, url, **kwargs):
        self.calls += 1
        self.timeout = kwargs["timeout"]
        if self.down:
            raise requests.ConnectTimeout("timed out")
        response = requests.Response()
        response.status_code = 200
        response._content = self.body
        return response


@pytest.fixture
def network(monkeypatch: pytest.MonkeyPatch):
    for name in ("LLM_PROXY_API_KEY", "LLM_PROXY_URL"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-test")
    set_config(Config())
    network = _Network()
    monkeypatch.setattr(llm_openai.requests, "get", network.get)
    monkeypatch.setattr(llm_openai, "_catalog_failures", {}, raising=False)
    llm_openai.get_available_models.cache_clear()
    yield network
    llm_openai.get_available_models.cache_clear()


def _list() -> list:
    return llm_openai.get_available_models("openrouter")


def test_lookups_after_a_failure_do_not_wait_again(network, caplog) -> None:
    for _ in range(12):
        with pytest.raises(requests.RequestException, match="timed out"):
            _list()
    assert network.calls == 1
    assert caplog.text.count("Failed to retrieve models from openrouter") == 1
    assert network.timeout[0] <= 5  # seconds to connect


def test_unreadable_catalog_is_not_downloaded_again(network) -> None:
    network.down = False
    network.body = b'{"data": [{"id": "a/b", "pricing": {"prompt": null}}]}'
    for _ in range(3):
        with pytest.raises((TypeError, requests.RequestException)):
            _list()
    assert network.calls == 1


def test_retried_after_a_while(network, monkeypatch: pytest.MonkeyPatch) -> None:
    with pytest.raises(requests.RequestException):
        _list()
    network.down = False
    now = llm_openai.time.monotonic()
    monkeypatch.setattr(
        llm_openai.time,
        "monotonic",
        lambda: now + llm_openai._CATALOG_RETRY_SECONDS + 1,
    )
    assert _list() == []
    assert network.calls == 2


def test_another_key_is_tried_at_once(network, monkeypatch) -> None:
    with pytest.raises(requests.RequestException):
        _list()
    network.down = False
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-other")
    assert _list() == []


def test_explicit_retry_ignores_the_remembered_failure(network) -> None:
    with pytest.raises(requests.RequestException):
        _list()
    network.down = False
    llm_openai.forget_catalog_failures()
    assert _list() == []
