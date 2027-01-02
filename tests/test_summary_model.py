"""Summary configuration, selection, and bounded unavailable-model fallback."""

from unittest.mock import Mock

import httpx2
import pytest
from openai import APIStatusError, AuthenticationError, NotFoundError, RateLimitError

from gptme.config.user import load_user_config
from gptme.llm.models.resolution import get_model, get_summary_model_for
from gptme.message import Message
from gptme.util.summary import complete_summary


@pytest.mark.parametrize("value", ['"gemini/current"', "42", '""', '"gemini"'])
def test_summary_config(tmp_path, value: str) -> None:
    path = tmp_path / "config.toml"
    path.write_text(f'[models]\ndefault = "gemini"\nsummary = {value}\n')
    config = load_user_config(str(path))
    assert config.models.default == "gemini"
    assert config.models.summary == (
        "gemini/current" if value == '"gemini/current"' else None
    )


def _configure(monkeypatch, summary: str | None) -> None:
    from gptme.config import get_config

    monkeypatch.setattr(get_config().user.models, "summary", summary)


@pytest.fixture
def no_model_fetch(monkeypatch) -> None:
    """Resolve models that are not in the registry without asking OpenRouter."""
    monkeypatch.setattr(
        "gptme.llm.models.listing._get_models_for_provider", lambda *a, **kw: []
    )


def test_summary_resolution(monkeypatch) -> None:
    _configure(monkeypatch, None)
    assert get_summary_model_for("gemini") == "gemini/gemini-3.8-flash"
    assert (
        get_summary_model_for("anthropic/claude-opus-5-5")
        == "anthropic/claude-haiku-5-5"
    )
    assert get_summary_model_for("local/my-model") == "local/my-model"
    _configure(monkeypatch, "openai/gpt-5-mini")
    assert get_summary_model_for("gemini") == "openai/gpt-5-mini"


@pytest.mark.parametrize(
    "model",
    [
        "openrouter/openrouter/free",
        "openrouter/cohere/north-mini-code:free",
        "openrouter/cohere/north-mini-code:free@cohere",
    ],
)
def test_free_main_model_is_its_own_summary_model(
    monkeypatch, no_model_fetch, model: str
) -> None:
    _configure(monkeypatch, None)
    assert get_summary_model_for(model) == model
    _configure(monkeypatch, "openai/gpt-5-mini")
    assert get_summary_model_for(model) == "openai/gpt-5-mini"


def test_paid_openrouter_model_keeps_recommended_summary(
    monkeypatch, no_model_fetch
) -> None:
    from gptme.llm.models.recommended import SUMMARY_MODELS

    _configure(monkeypatch, None)
    expected = f"openrouter/{SUMMARY_MODELS['openrouter']}"
    assert get_summary_model_for("openrouter/z-ai/glm-5") == expected


@pytest.mark.parametrize(
    "outcome",
    [RuntimeError("402 no credits"), "<think>unfinished", "I cannot name this"],
)
def test_failed_naming_does_not_warn(
    monkeypatch, no_model_fetch, caplog, outcome
) -> None:
    from gptme.util.auto_naming import auto_generate_display_name

    _configure(monkeypatch, None)
    complete = Mock(
        side_effect=[outcome if isinstance(outcome, Exception) else (outcome, None)]
    )
    monkeypatch.setattr("gptme.llm._chat_complete", complete)
    messages = [Message("user", "Help me debug a Python script that fails to parse.")]
    with caplog.at_level("DEBUG", logger="gptme.util.auto_naming"):
        assert (
            auto_generate_display_name(messages, "openrouter/openrouter/free") is None
        )
    assert complete.call_args.args[1] == "openrouter/openrouter/free"
    naming = [r for r in caplog.records if r.name == "gptme.util.auto_naming"]
    assert naming
    assert all(r.levelname == "DEBUG" for r in naming)


@pytest.mark.parametrize(
    ("status", "error_type"),
    [
        (404, NotFoundError),
        (402, APIStatusError),
        (401, AuthenticationError),
        (429, RateLimitError),
    ],
)
def test_summary_error_policy(
    monkeypatch, caplog, status: int, error_type: type
) -> None:
    _configure(monkeypatch, "gemini/unavailable")
    error = error_type(
        "model unavailable",
        response=httpx2.Response(
            status, request=httpx2.Request("POST", "https://example.com")
        ),
        body=None,
    )
    calls: list[str] = []

    def complete(messages, model: str, tools):
        calls.append(model)
        if len(calls) == 1:
            raise error
        return "Useful title", None

    monkeypatch.setattr("gptme.llm._chat_complete", complete)
    messages = [Message("user", "Please summarize this")]
    if status in (402, 404):
        with caplog.at_level("INFO", logger="gptme.util.summary"):
            assert complete_summary(messages, "gemini/main") == "Useful title"
        assert calls == ["gemini/unavailable", "gemini/main"]
        assert "[models].summary" in caplog.text
        assert f"({status})" in caplog.text
    else:
        with pytest.raises(error_type):
            complete_summary(messages, "gemini/main")
        assert calls == ["gemini/unavailable"]


def test_unpaid_main_model_keeps_its_own_error(monkeypatch) -> None:
    """Without credits for either model, the main model's refusal is raised."""
    _configure(monkeypatch, "gemini/unpaid")
    calls: list[str] = []

    def complete(messages, model: str, tools):
        calls.append(model)
        raise APIStatusError(
            f"no credits for {model}",
            response=httpx2.Response(
                402, request=httpx2.Request("POST", "https://example.com")
            ),
            body=None,
        )

    monkeypatch.setattr("gptme.llm._chat_complete", complete)
    with pytest.raises(APIStatusError, match="no credits for gemini/main"):
        complete_summary([Message("user", "Please summarize this")], "gemini/main")
    assert calls == ["gemini/unpaid", "gemini/main"]


def test_summarize_str_rejects_incomplete_nonempty_output(monkeypatch) -> None:
    from gptme.llm import _summarize_str

    model = get_model("openai/gpt-5-mini")
    monkeypatch.setattr("gptme.llm.get_default_model_summary", lambda: model)
    complete = Mock(return_value=("partial summary", {"incomplete": True}))
    monkeypatch.setattr("gptme.llm._chat_complete", complete)

    with pytest.raises(RuntimeError, match="cut off at the output token limit"):
        _summarize_str("Please summarize this")
    complete.assert_called_once()


def test_complete_summary_rejects_incomplete_output_without_fallback(
    monkeypatch,
) -> None:
    summary_model = "openai/gpt-5-mini"
    _configure(monkeypatch, summary_model)
    complete = Mock(return_value=("partial summary", {"incomplete": True}))
    monkeypatch.setattr("gptme.llm._chat_complete", complete)
    messages = [Message("user", "Please summarize this")]

    with pytest.raises(RuntimeError, match="cut off at the output token limit"):
        complete_summary(messages, "gemini/main")
    complete.assert_called_once_with(messages, summary_model, None)


def test_no_retry_when_summary_is_main(monkeypatch) -> None:
    _configure(monkeypatch, "gemini/main")
    calls = []

    def complete(*args):
        calls.append(args)
        raise NotFoundError(
            "missing",
            response=httpx2.Response(
                404, request=httpx2.Request("POST", "https://example.com")
            ),
            body=None,
        )

    monkeypatch.setattr("gptme.llm._chat_complete", complete)
    with pytest.raises(NotFoundError):
        complete_summary([], "gemini/main")
    assert len(calls) == 1


def test_auto_naming_uses_summary_override(monkeypatch) -> None:
    from gptme.util.auto_naming import _generate_llm_name

    _configure(monkeypatch, "gemini/selected-summary")
    calls = []

    def complete(messages, model, tools):
        calls.append(model)
        return "Python debugging", None

    monkeypatch.setattr("gptme.llm._chat_complete", complete)
    result = _generate_llm_name(
        [
            Message(
                "user",
                "Help me debug a Python script that fails to parse my configuration file.",
            )
        ],
        "gemini/main",
    )
    assert result == "Python debugging"
    assert calls == ["gemini/selected-summary"]


def test_provider_only_main_is_not_retried(monkeypatch) -> None:
    _configure(monkeypatch, None)
    calls = []

    def complete(*args):
        calls.append(args)
        raise NotFoundError(
            "missing",
            response=httpx2.Response(
                404, request=httpx2.Request("POST", "https://example.com")
            ),
            body=None,
        )

    monkeypatch.setattr("gptme.llm._chat_complete", complete)
    with pytest.raises(NotFoundError):
        complete_summary([], "deepseek")
    assert len(calls) == 1


def test_default_summary_resolver_honors_override(monkeypatch) -> None:
    from gptme.llm.models import get_default_model_summary, set_default_model
    from gptme.llm.models.resolution import _default_model_var

    token = _default_model_var.set(None)
    try:
        _configure(monkeypatch, "openai/gpt-5-mini")
        set_default_model("gemini")
        summary = get_default_model_summary()
        assert summary is not None
        assert summary.full == "openai/gpt-5-mini"
    finally:
        _default_model_var.reset(token)


def test_active_gemini_examples_do_not_reference_deprecated_models() -> None:
    from pathlib import Path

    from gptme.llm.models import MODELS

    docs = Path(__file__).resolve().parents[1] / "docs"
    retired = [
        name for name, meta in MODELS["gemini"].items() if meta.get("deprecated")
    ]
    for name in ("config.rst", "providers.rst", "getting-started.rst", "models.rst"):
        text = (docs / name).read_text()
        for model in retired:
            assert model not in text, f"{name} recommends deprecated {model}"


@pytest.mark.parametrize("provider", ["anthropic", "subscription"])
@pytest.mark.parametrize("status", [404, 402, 401, 429, 500])
def test_other_provider_error_policy(monkeypatch, provider: str, status: int) -> None:
    import anthropic
    import httpx2
    import requests

    _configure(monkeypatch, "gemini/unavailable")
    error: Exception
    if provider == "anthropic":
        error_class = (
            anthropic.NotFoundError if status == 404 else anthropic.APIStatusError
        )
        error = error_class(
            "failed",
            response=httpx2.Response(
                status, request=httpx2.Request("POST", "https://example.com")
            ),
            body=None,
        )
    else:
        response = requests.Response()
        response.status_code = status
        error = requests.HTTPError("failed", response=response)
    calls = []

    def complete(messages, model, tools):
        calls.append(model)
        if len(calls) == 1:
            raise error
        return "Recovered title", None

    monkeypatch.setattr("gptme.llm._chat_complete", complete)
    if status in (402, 404):
        assert complete_summary([], "gemini/main") == "Recovered title"
        assert len(calls) == 2
    else:
        with pytest.raises(type(error)):
            complete_summary([], "gemini/main")
        assert len(calls) == 1


def test_anthropic_summary_initializes_client(monkeypatch) -> None:
    from gptme.llm import llm_anthropic

    class Initialized(Exception):
        pass

    def initialize(config) -> None:
        raise Initialized

    monkeypatch.setattr(llm_anthropic, "_anthropic", None)
    monkeypatch.setattr(llm_anthropic, "init", initialize)
    _configure(monkeypatch, "anthropic/claude-haiku-4-5")
    # Execute the real dispatch and adapter path, stopping at initialization
    # rather than sending a network request or relying on existing credentials.
    with pytest.raises(Initialized):
        complete_summary([], "gemini/main")


def test_same_model_summary_preserves_active_metadata(monkeypatch) -> None:
    from gptme.llm.models import ModelMeta, get_default_model_summary
    from gptme.llm.models.resolution import _default_model_var

    meta = ModelMeta(provider="local", model="custom", context=8192)
    token = _default_model_var.set(meta)
    try:
        for override in (None, meta.full):
            _configure(monkeypatch, override)
            assert get_default_model_summary() is meta
    finally:
        _default_model_var.reset(token)


def test_summary_models_are_active() -> None:
    from gptme.llm.models.data import MODELS
    from gptme.llm.models.recommended import SUMMARY_MODELS
    from gptme.llm.models.types import MODEL_ALIASES

    for provider, model in SUMMARY_MODELS.items():
        model = MODEL_ALIASES.get(provider, {}).get(model, model)
        meta = MODELS[provider].get(model)  # type: ignore[index]
        assert meta is not None, f"{provider}/{model} not in MODELS"
        assert not meta.get("deprecated"), f"{provider}/{model} is deprecated"
