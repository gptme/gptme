"""One failed OpenRouter model listing must not be repeated for every lookup."""

import json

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
        self.status = 200

    def get(self, url, **kwargs):
        self.calls += 1
        self.timeout = kwargs["timeout"]
        if self.down:
            raise requests.ConnectTimeout("timed out")
        response = requests.Response()
        response.status_code = self.status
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
    monkeypatch.setattr(llm_openai, "_catalog_failure", {}, raising=False)
    llm_openai.get_available_models.cache_clear()
    yield network
    llm_openai.get_available_models.cache_clear()


def _list() -> list:
    return llm_openai.get_available_models("openrouter")


def test_lookups_after_a_failure_do_not_wait_again(network, caplog) -> None:
    for _ in range(12):
        with pytest.raises(requests.ConnectTimeout, match="timed out"):
            _list()
    assert network.calls == 1
    assert caplog.text.count("Failed to retrieve models from openrouter") == 1
    assert network.timeout[0] <= 5  # seconds to connect


def test_unreadable_catalog_is_not_downloaded_again(network) -> None:
    network.down = False
    network.body = b'{"data": [{"id": "a/b", "pricing": {"prompt": null}}]}'
    for _ in range(3):
        with pytest.raises(TypeError):
            _list()
    assert network.calls == 1


def test_repeated_failure_keeps_its_http_status(network) -> None:
    network.down = False
    network.status = 401
    errors = []
    for _ in range(3):
        with pytest.raises(requests.HTTPError) as error:
            _list()
        assert error.value.response is not None
        assert error.value.response.status_code == 401
        errors.append(error.value)
    assert network.calls == 1
    # Raising writes to the exception, so threads must not share one.
    assert len({id(error) for error in errors}) == 3


@pytest.mark.parametrize(
    "bad",
    [
        {"id": "a/bad", "pricing": None},
        {"id": "a/bad", "pricing": {"prompt": None}},
        {"id": "a/bad", "pricing": {"prompt": "free"}},
        {"id": "a/bad", "architecture": None},
        # json.loads turns 1e999 into inf, and int(inf) raises OverflowError.
        {
            "id": "a/bad",
            "pricing": {"overrides": [{"min_prompt_tokens": float("inf")}]},
        },
        # An integer literal too large for float() raises OverflowError too.
        {"id": "a/bad", "pricing": {"prompt": 10**400}},
        # Non-finite prices must be skipped, not stored as inf/nan: they would
        # reach cost accounting and serialise as the non-standard ``Infinity``.
        {"id": "a/bad", "pricing": {"prompt": "NaN"}},
        {"id": "a/bad", "pricing": {"completion": "1e999"}},
        {"id": "a/bad", "pricing": {"input_cache_read": float("nan")}},
        # Finite per token, but infinite per million tokens.
        {"id": "a/bad", "pricing": {"prompt": "1e305"}},
        {
            "id": "a/bad",
            "pricing": {"overrides": [{"min_prompt_tokens": 200_000, "prompt": "NaN"}]},
        },
        {
            "id": "a/bad",
            "pricing": {
                "overrides": [{"min_prompt_tokens": 200_000, "input_cache_read": "inf"}]
            },
        },
        None,
    ],
)
def test_one_unreadable_entry_does_not_hide_the_others(
    network, bad, caplog: pytest.LogCaptureFixture
) -> None:
    good = {"pricing": {"prompt": "0.000001"}, "context_length": None}
    network.down = False
    network.body = json.dumps(
        {"data": [{"id": "a/first", **good}, bad, {"id": "a/last", **good}]}
    ).encode()
    with caplog.at_level("WARNING", logger=llm_openai.logger.name):
        models = _list()
    assert [m.model for m in models] == ["a/first", "a/last"]
    assert [m.context for m in models] == [128_000, 128_000]
    # The dropped model must not vanish silently at the default log level.
    assert "Skipped 1 unreadable" in caplog.text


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


def test_only_the_last_failure_is_kept(network, monkeypatch) -> None:
    """A long-running server must not collect old keys."""
    for key in ("sk-or-1", "sk-or-2"):
        monkeypatch.setenv("OPENROUTER_API_KEY", key)
        with pytest.raises(requests.RequestException):
            _list()
    assert [key for _, key in llm_openai._catalog_failure] == ["sk-or-2"]
    network.down = False
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-3")
    _list()
    assert not llm_openai._catalog_failure


@pytest.mark.parametrize(("force", "calls"), [(False, 1), (True, 2)])
def test_only_a_forced_health_check_tries_again(
    network, monkeypatch, force: bool, calls: int
) -> None:
    api_v2 = pytest.importorskip("gptme.server.api_v2")
    monkeypatch.setattr(api_v2, "_provider_health_cache", {})
    monkeypatch.setattr(api_v2, "_provider_health_cache_time", float("-inf"))
    monkeypatch.setattr(
        api_v2, "list_available_providers", lambda: [("openrouter", "env")]
    )
    with pytest.raises(requests.RequestException):
        _list()
    health = api_v2._get_provider_health_response(force)
    assert health["providers"]["openrouter"]["status"] == "error"
    assert network.calls == calls
