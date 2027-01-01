import json
import logging
from unittest.mock import patch

import pytest

from gptme.llm import PROVIDER_DEFAULT_MODELS
from gptme.llm.models import (
    MODEL_ALIASES,
    MODELS,
    RECOMMENDED_MODELS,
    SUMMARY_MODELS,
    ModelMeta,
    Provider,
    _apply_model_filters,
    _find_closest_model_properties,
    _get_models_for_provider,
    get_model,
    get_model_list,
    get_recommended_model,
    list_models,
)
from gptme.llm.models.data import PARALLEL_TOOL_CALL_EXCEPTIONS, _mark_parallel


def test_get_static_model():
    """Test getting a model that exists in static MODELS dict."""
    model = get_model("openai/gpt-4o")
    assert model.provider == "openai"
    assert model.model == "gpt-4o"
    assert model.context > 0


@pytest.mark.parametrize(
    ("name", "input_price", "output_price"),
    [
        ("claude-sonnet-5-5", 2, 10),
        ("claude-opus-5", 5, 25),
        ("claude-sonnet-5", 2, 10),
        ("claude-opus-5-5", 4, 20),
        ("claude-opus-5-6", 4, 20),
        ("claude-sonnet-5-6", 2, 10),
        ("claude-fable-5", 10, 50),
        ("claude-fable-5-1", 10, 50),
    ],
)
def test_claude_5_metadata(name, input_price, output_price, caplog):
    """Explicit and dated model IDs resolve without 4.x metadata fallbacks."""
    for model_id in (name, f"{name}-20261001"):
        with caplog.at_level(logging.WARNING):
            meta = get_model(f"anthropic/{model_id}")
        assert meta.context == 1_000_000
        assert meta.max_output == 128_000
        assert meta.price_input == input_price
        assert meta.price_output == output_price
        assert meta.supports_vision
        assert meta.supports_reasoning
        assert meta.supports_parallel_tool_calls
    assert not any("Unknown model" in record.message for record in caplog.records)


def test_get_model_provider_only():
    """Test getting recommended model when only provider is given."""
    model = get_model("openai")
    assert model.provider == "openai"
    assert model.model == "gpt-5.6-sol"  # current recommended model


@pytest.mark.parametrize(
    ("provider", "full_model"),
    sorted(PROVIDER_DEFAULT_MODELS.items()),
)
def test_provider_default_models_resolve_without_unknown_fallback(
    provider, full_model, caplog
):
    """Provider default models should stay synced with the model registry."""
    with caplog.at_level(logging.WARNING):
        model = get_model(full_model)

    assert model.full == full_model
    assert model.provider_key == provider
    assert not model.deprecated, f"{full_model} is deprecated"
    assert not any("Unknown model" in record.message for record in caplog.records)

    # openrouter ids keep a vendor prefix, so the bare split below does not apply.
    # The default id is in the static registry and must not warn.
    if provider != "openrouter":
        _, model_name = full_model.split("/", 1)
        model_name = MODEL_ALIASES.get(provider, {}).get(model_name, model_name)
        assert model_name in MODELS[provider]


def test_get_model_unknown_provider_model():
    """Test fallback for unknown provider/model combination."""
    model = get_model("unknown-provider/unknown-model")
    assert model.provider == "unknown"
    assert model.model == "unknown-provider/unknown-model"
    assert model.context == 128_000  # fallback context


def test_get_model_by_name_only():
    """Test getting model by name only (searches all providers)."""
    model = get_model("gpt-4o")
    assert model.provider == "openai"
    assert model.model == "gpt-4o"


def test_get_model_unknown_name_only():
    """Test fallback for unknown model name without provider."""
    model = get_model("completely-unknown-model")
    assert model.provider == "unknown"
    assert model.model == "completely-unknown-model"
    assert model.context == 128_000


@patch("gptme.llm.models.listing._get_models_for_provider")
def test_get_model_dynamic_fetch_success(mock_get_models):
    """Test successful dynamic model fetching for OpenRouter."""
    # Mock a dynamic model
    dynamic_model = ModelMeta(
        provider="openrouter",
        model="test-dynamic-model",
        context=100_000,
        price_input=1.0,
        price_output=2.0,
    )
    mock_get_models.return_value = [dynamic_model]

    model = get_model("openrouter/test-dynamic-model")
    assert model.provider == "openrouter"
    assert model.model == "test-dynamic-model"
    assert model.context == 100_000
    assert model.price_input == 1.0

    mock_get_models.assert_called_once_with("openrouter", dynamic_fetch=True)


@patch("gptme.llm.models.listing._get_models_for_provider")
def test_get_model_gptme_dynamic_fetch_success(mock_get_models):
    """Test successful dynamic model fetching for gptme."""
    dynamic_model = ModelMeta(provider="gptme", model="openai/gpt-5", context=256_000)
    mock_get_models.return_value = [dynamic_model]

    model = get_model("gptme/openai/gpt-5")
    assert model.provider == "gptme"
    assert model.model == "openai/gpt-5"
    assert model.context == 256_000

    mock_get_models.assert_called_once_with("gptme", dynamic_fetch=True)


@patch("gptme.llm.models.listing._get_models_for_provider")
def test_get_model_dynamic_fetch_failure(mock_get_models):
    """Test fallback when dynamic model fetching fails."""
    mock_get_models.side_effect = Exception("API error")

    model = get_model("openrouter/test-dynamic-model")
    assert model.provider == "openrouter"
    assert model.model == "test-dynamic-model"
    assert model.context > 0  # falls back to closest/recommended model context


@patch("gptme.llm.models.listing._get_models_for_provider")
def test_get_model_dynamic_fetch_model_not_found(mock_get_models):
    """Test fallback when dynamic model is not found in results."""
    other_model = ModelMeta(provider="openrouter", model="other-model", context=100_000)
    mock_get_models.return_value = [other_model]

    model = get_model("openrouter/test-dynamic-model")
    assert model.provider == "openrouter"
    assert model.model == "test-dynamic-model"
    assert model.context > 0  # falls back to closest/recommended model context


def test_get_models_for_provider():
    """Test getting models for a specific provider."""
    # Test with static models only
    openai_models = _get_models_for_provider("openai", dynamic_fetch=False)
    assert len(openai_models) > 0
    assert all(m.provider == "openai" for m in openai_models)


@patch("gptme.llm.get_available_models")
def test_get_models_for_provider_gptme_dynamic_fetch(mock_get_available_models):
    """gptme provider should use dynamic fetching for model listing."""
    dynamic_model = ModelMeta(provider="gptme", model="openai/gpt-5", context=256_000)
    mock_get_available_models.return_value = [dynamic_model]

    models = _get_models_for_provider("gptme", dynamic_fetch=True)

    assert models == [dynamic_model]
    mock_get_available_models.assert_called_once_with("gptme")


@patch("gptme.llm.models.listing._get_models_for_provider")
def test_get_model_name_only_dynamic_fetch_skipped_without_slash(mock_get_models):
    """Test that OpenRouter dynamic fetch is skipped for bare model names without '/'.

    OpenRouter models are always provider/model format, so a bare name without '/'
    cannot match. The API timeout makes this a ~10s hang for nonexistent models.
    """
    model = get_model("test-model")
    assert model.provider == "unknown"
    assert model.model == "test-model"
    assert model.context == 128_000

    # Should NOT try OpenRouter dynamic fetch (no "/" in model name)
    mock_get_models.assert_not_called()


@patch("gptme.llm.models.listing._get_models_for_provider")
def test_get_model_name_only_with_dynamic_fetch(mock_get_models):
    """Test model lookup by name only with dynamic fetching from OpenRouter.

    Dynamic fetch is only attempted when the model name contains '/' (OpenRouter
    format: provider/model).
    """
    # Mock OpenRouter dynamic model — model name includes "/"
    dynamic_model = ModelMeta(
        provider="openrouter", model="test-provider/test-model", context=100_000
    )
    mock_get_models.return_value = [dynamic_model]

    # The name includes "/" so it could be an OpenRouter model
    model = get_model("test-provider/test-model")
    assert model.provider == "openrouter"
    assert model.model == "test-provider/test-model"
    assert model.context == 100_000

    # Should have tried OpenRouter dynamic fetch
    mock_get_models.assert_called_with("openrouter", dynamic_fetch=True)


def test_get_model_openrouter_with_subprovider_suffix():
    """Test getting an OpenRouter model with subprovider suffix (e.g., @moonshotai).

    This tests the fix for issue #1180 where models with subprovider suffixes
    like 'openrouter/moonshotai/kimi-k2@moonshotai' were not found in static MODELS.
    """
    # Test without suffix (should work)
    model_no_suffix = get_model("openrouter/deepseek/deepseek-v4-pro")
    assert model_no_suffix.provider == "openrouter"
    assert model_no_suffix.model == "deepseek/deepseek-v4-pro"
    assert model_no_suffix.context == 1_000_000

    # Test with suffix (this was the bug - would return fallback 128k context)
    model_with_suffix = get_model("openrouter/deepseek/deepseek-v4-pro@deepseek")
    assert model_with_suffix.provider == "openrouter"
    assert (
        model_with_suffix.model == "deepseek/deepseek-v4-pro@deepseek"
    )  # preserves original name
    assert model_with_suffix.context == 1_000_000  # should match the non-suffix version

    # Verify price is also correct (not fallback $0)
    assert model_with_suffix.price_input == model_no_suffix.price_input
    assert model_with_suffix.price_output == model_no_suffix.price_output


def test_get_model_openrouter_subprovider_suffix_not_in_static():
    """Test that models with subprovider suffix not in static MODELS still work via dynamic fetch."""
    # This model doesn't exist in static MODELS, so it should try dynamic fetch
    # We can't easily mock here, but we can verify it doesn't crash and returns something
    model = get_model("openrouter/anthropic/claude-3-opus@anthropic")
    # Should either find it via dynamic fetch or return fallback
    assert model.provider == "openrouter"
    # The model name should preserve the suffix
    assert "@anthropic" in model.model


@pytest.mark.parametrize(
    ("provider", "expected_model"),
    [
        ("openai", "gpt-5.6-sol"),
        ("anthropic", "claude-sonnet-5-5"),
        ("gemini", "gemini-4-hydrogen"),
        ("openrouter", "deepseek/deepseek-v4.1-flash"),
        ("xai", "grok-4.7"),
        ("deepseek", "deepseek-flash"),
        ("groq", "openai/gpt-oss-120b"),
        ("moonshot", "kimi-k3.1-pro"),
        ("openai-subscription", "gpt-6-astra"),
        ("grok-subscription", "grok-4.7"),
    ],
)
def test_get_recommended_model(provider, expected_model):
    """Test that all providers with models have a recommended default."""
    result = get_recommended_model(provider)
    assert result == expected_model
    # Verify the recommended model actually exists in MODELS
    # (strip an OpenRouter ``@provider`` pin; it is routing, not identity)
    if MODELS.get(provider):
        assert result.split("@")[0] in MODELS[provider], (
            f"Recommended model '{result}' not found in MODELS['{provider}']"
        )


@pytest.mark.parametrize("provider", ["openai", "openai-subscription"])
def test_gpt_6_1_sol_registered(provider: Provider) -> None:
    """GPT-6.1 Sol is in the static registry, priced at $2/$10 per 1M (below GPT-5.6 Sol's $5/$30)."""
    meta = MODELS[provider]["gpt-6.1-sol"]
    assert meta["context"] == 1_050_000
    assert meta["price_input"] == 2
    assert meta["price_output"] == 10
    assert meta["price_cache_read"] == 0.10
    assert get_model(f"{provider}/gpt-6.1-sol").context == 1_050_000


@pytest.mark.parametrize("provider", ["openai", "openai-subscription"])
def test_gpt_6_2_sol_registered(provider):
    """Without an entry, GPT-6.2 Sol falls back to another model's $5/$30 metadata."""
    meta = get_model(f"{provider}/gpt-6.2-sol")
    assert meta.model == "gpt-6.2-sol"
    assert meta.context == 1_050_000
    assert (meta.price_input, meta.price_output) == (2, 10)
    assert meta.price_cache_read == 0.10


@pytest.mark.parametrize("provider", sorted(RECOMMENDED_MODELS))
def test_recommended_models_have_metadata(provider):
    """Every recommended/summary model must exist in the static registry.

    The docs render RECOMMENDED_MODELS at build time, so a typo here would
    ship straight to gptme.org.
    """
    if not MODELS.get(provider):
        pytest.skip(f"{provider} has no static registry (proxy provider)")
    for table in (RECOMMENDED_MODELS, SUMMARY_MODELS):
        if provider not in table:
            continue
        name = table[provider].split("@")[0]
        name = MODEL_ALIASES.get(provider, {}).get(name, name)
        assert name in MODELS[provider], f"{provider}/{name} missing from MODELS"
        assert not MODELS[provider][name].get("deprecated"), (
            f"{provider}/{name} is deprecated"
        )


@pytest.mark.parametrize(
    "name",
    [
        # Deprecated 2026-09-30, retires 2026-11-30 (gptme/gptme#4930)
        "claude-sonnet-4-5-20250929",
        # Already retired upstream
        "claude-opus-4-1-20250805",
        "claude-opus-4-20250514",
        "claude-sonnet-4-20250514",
    ],
)
def test_retiring_anthropic_models_are_deprecated(name):
    """Anthropic models past (or near) retirement are flagged deprecated.

    They stay resolvable when requested explicitly, but are hidden from the
    default model listing.
    See https://platform.claude.com/docs/en/about-claude/model-deprecations
    """
    assert MODELS["anthropic"][name].get("deprecated") is True
    # Still resolvable via explicit --model, including through its alias
    assert get_model(f"anthropic/{name}").deprecated
    listed = {
        m.model
        for m in get_model_list(provider_filter="anthropic", dynamic_fetch=False)
    }
    assert name not in listed
    listed_all = {
        m.model
        for m in get_model_list(
            provider_filter="anthropic", include_deprecated=True, dynamic_fetch=False
        )
    }
    assert name in listed_all


def test_sonnet_4_5_alias_resolves_to_deprecated_model():
    """The bare claude-sonnet-4-5 alias still works but carries the deprecated flag."""
    assert MODEL_ALIASES["anthropic"]["claude-sonnet-4-5"] == (
        "claude-sonnet-4-5-20250929"
    )
    assert get_model("anthropic/claude-sonnet-4-5").deprecated


def test_deepseek_v41_aliases_share_current_capabilities():
    """Retired DeepSeek model IDs resolve to V4.1 Flash capabilities."""
    direct = get_model("deepseek/deepseek-v4-flash")
    assert direct.supports_vision
    assert direct.max_output == 384_000

    openrouter = get_model("openrouter/deepseek/deepseek-v4-flash")
    assert openrouter.context == 1_048_576
    assert openrouter.max_output == 384_000
    # OpenRouter's legacy v4-flash id stays text-only (hosts differ from v4.1-flash)
    assert not openrouter.supports_vision

    flash = get_model("openrouter/deepseek/deepseek-v4.1-flash")
    assert flash.supports_vision
    assert flash.max_output == 384_000


def test_recommended_models_resolve_via_get_model():
    """``gptme -m <provider>`` must resolve every recommended model with real metadata."""
    for provider in RECOMMENDED_MODELS:
        # "gptme" provider has an empty static registry and falls through to a live
        # dynamic fetch against the cloud endpoint. Skip it here; it is covered by
        # test_get_model_gptme_dynamic_fetch_success with a patched _get_models_for_provider.
        if provider == "gptme":
            continue
        meta = get_model(provider)
        assert meta.provider == provider
        assert meta.model == RECOMMENDED_MODELS[provider]
        assert meta.context > 0


@pytest.mark.parametrize("provider", ["azure", "nvidia", "local"])
def test_get_recommended_model_raises_for_unconfigured(provider):
    """Test that providers without default models raise with a helpful message."""
    with pytest.raises(ValueError, match="requires specifying a model"):
        get_recommended_model(provider)


def test_get_model_provider_only_deepseek():
    """Test that 'gptme -m deepseek' resolves to deepseek-v4-flash."""
    model = get_model("deepseek")
    assert model.provider == "deepseek"
    assert model.model == "deepseek-flash"


def test_get_model_provider_only_groq():
    """Test that 'gptme -m groq' resolves to a model Groq still serves."""
    model = get_model("groq")
    assert model.provider == "groq"
    assert model.model == "openai/gpt-oss-120b"
    assert not model.deprecated
    assert PROVIDER_DEFAULT_MODELS["groq"] == model.full


@pytest.mark.parametrize("name", ["llama-3.1-8b-instant", "llama-3.3-70b-versatile"])
def test_retired_groq_models_keep_their_prices(name):
    """Enterprise contracts still use them, and a price of 0 hides their costs."""
    model = get_model(f"groq/{name}")
    assert model.deprecated
    assert model.price_input > 0
    assert model.price_output > 0


@patch("gptme.llm.models.listing._get_configured_providers")
def test_list_models_available_only(mock_configured, capsys):
    """Test that --available filters to only configured providers."""
    mock_configured.return_value = {"anthropic"}

    list_models(available_only=True, dynamic_fetch=False)
    output = capsys.readouterr().out

    assert "anthropic" in output
    # Should not contain unconfigured providers
    assert "\nopenai" not in output
    assert "\ngemini" not in output


def test_custom_provider_without_default_model_says_how_to_name_one(monkeypatch):
    from gptme.config import ProviderConfig, get_config

    custom = ProviderConfig(name="mycustom", base_url="http://127.0.0.1:9/v1")
    monkeypatch.setattr(get_config().user, "providers", [custom])

    with pytest.raises(ValueError, match="gptme -m mycustom/your-model-name"):
        get_model("mycustom")


def test_custom_provider_models_keep_markdown_default(monkeypatch):
    from gptme.config import ProviderConfig, get_config

    custom = ProviderConfig(
        name="mycustom", base_url="http://127.0.0.1:9/v1", default_model="m1"
    )
    monkeypatch.setattr(get_config().user, "providers", [custom])

    for name in ("mycustom", "mycustom/m1"):
        meta = get_model(name)
        assert meta.model == "mycustom/m1"
        assert meta.default_tool_format is None


def test_custom_provider_tool_format_override(monkeypatch):
    from gptme.config import ProviderConfig, get_config

    custom = ProviderConfig(
        name="mycustom",
        base_url="http://127.0.0.1:9/v1",
        default_model="m1",
        tool_format="tool",
    )
    monkeypatch.setattr(get_config().user, "providers", [custom])

    for name in ("mycustom", "mycustom/m1"):
        meta = get_model(name)
        assert meta.model == "mycustom/m1"
        assert meta.default_tool_format == "tool"


def test_servers_without_a_key_count_as_configured(monkeypatch):
    """`models list --available` was empty for someone with only a local server."""
    from gptme.config import ProviderConfig, get_config
    from gptme.llm.models.listing import _get_configured_providers

    url = "http://127.0.0.1:9/v1"
    monkeypatch.delenv("OPENAI_API_BASE", raising=False)
    monkeypatch.delenv("GATEWAY_KEY", raising=False)
    monkeypatch.setenv("OPENAI_BASE_URL", url)
    monkeypatch.setattr(
        get_config().user,
        "providers",
        [
            ProviderConfig(name="ollama", base_url=url),
            ProviderConfig(name="gateway", base_url=url, api_key_env="GATEWAY_KEY"),
        ],
    )

    configured = _get_configured_providers()
    assert {"local", "ollama"} <= configured
    assert "gateway" not in configured

    monkeypatch.setenv("GATEWAY_KEY", "x")
    assert "gateway" in _get_configured_providers()


@patch("gptme.llm.models.listing._get_configured_providers")
def test_list_models_shows_availability_markers(mock_configured, capsys):
    """Test that detailed format shows availability markers."""
    mock_configured.return_value = {"anthropic", "openai"}

    list_models(provider_filter="anthropic", dynamic_fetch=False)
    output = capsys.readouterr().out

    assert "[✓]" in output


@patch("gptme.llm.models.listing._get_configured_providers")
def test_list_models_unconfigured_marker(mock_configured, capsys):
    """Test that unconfigured providers show ✗ marker."""
    mock_configured.return_value = set()

    list_models(provider_filter="anthropic", dynamic_fetch=False)
    output = capsys.readouterr().out

    assert "[✗]" in output


@patch("gptme.llm.models.listing._get_configured_providers")
def test_list_models_simple_available(mock_configured, capsys):
    """Test that --simple --available filters correctly."""
    mock_configured.return_value = {"anthropic"}

    list_models(simple_format=True, available_only=True, dynamic_fetch=False)
    output = capsys.readouterr().out

    lines = [line for line in output.strip().split("\n") if line]
    # All lines should be anthropic models
    assert all("anthropic/" in line for line in lines)
    # Should not contain any other provider
    assert not any("openai/" in line for line in lines)


@patch("gptme.llm.models.listing._get_configured_providers")
@patch("gptme.llm.models.listing.get_model_list")
def test_list_models_json_available_keeps_plugin_models(
    mock_get_model_list, mock_configured, capsys
):
    """Plugin models should survive --available filtering via their model prefix."""
    mock_configured.return_value = {"minimax"}
    mock_get_model_list.return_value = [
        ModelMeta(
            provider="unknown",
            model="minimax/MiniMax-M3",
            context=1_000_000,
        ),
        ModelMeta(
            provider="unknown",
            model="minimax/MiniMax-M2.7",
            context=204_800,
        ),
    ]

    list_models(json_output=True, available_only=True)
    output = capsys.readouterr().out
    data = json.loads(output)

    assert [model["model"] for model in data] == [
        "minimax/MiniMax-M3",
        "minimax/MiniMax-M2.7",
    ]


# --- Tests for closest-match heuristic ---


def test_kimi_k3_metadata():
    """Kimi K3 must not silently inherit the smaller K2 metadata."""
    model = get_model("moonshot/kimi-k3")

    assert model.context == 1_048_576
    assert model.max_output == 1_048_576
    assert model.supports_reasoning is True
    assert model.supports_vision is True
    assert model.supports_parallel_tool_calls is True
    assert model.supports_strict_tools is True
    assert model.price_input == 3.0
    assert model.price_output == 15.0


def test_kimi_k2_7_code_does_not_borrow_from_k3():
    """Older accounts can still use it; K3's 1M context would overfill it."""
    model = get_model("moonshot/kimi-k2.7-code")
    assert model.context == 262_144


def test_moonshot_kimi_k2_is_text_only():
    """Direct Moonshot kimi-k2 is text-only; vision arrived with kimi-k2.5 (#5471)."""
    k2 = get_model("moonshot/kimi-k2")
    assert k2.supports_vision is False

    # Later K2/K3 entries remain multimodal.
    assert get_model("moonshot/kimi-k2.6").supports_vision is True
    assert get_model("moonshot/kimi-k3").supports_vision is True


def test_mistral_large_4_openrouter_metadata():
    """Mistral Large 4 must expose reasoning so callers can disable its high default."""
    model = get_model("openrouter/mistralai/mistral-large-4-0")

    assert model.context == 524_288
    assert model.max_output == 262_144
    assert model.supports_reasoning is True
    assert model.supports_vision is True
    assert model.price_input == 0.68
    assert model.price_output == 2.09
    assert model.price_cache_read == 0.07


class TestClosestModelMatch:
    """Tests for _find_closest_model_properties and its integration in get_model."""

    def test_unknown_anthropic_sonnet_uses_closest_sonnet(self):
        """An unknown claude-sonnet variant should inherit from the latest known sonnet."""
        model = get_model("anthropic/claude-sonnet-5-0")
        assert model.provider == "anthropic"
        assert model.model == "claude-sonnet-5-0"
        # Should get real metadata from closest sonnet, not generic fallback
        assert model.context == 1_000_000  # claude-sonnet-4-6 has 1M context (GA)
        assert model.supports_vision is True
        assert model.price_input > 0
        assert model.price_output > 0

    def test_unknown_anthropic_opus_uses_closest_opus(self):
        """An unknown claude-opus variant should inherit from the nearest known opus."""
        model = get_model("anthropic/claude-opus-5-0")
        assert model.provider == "anthropic"
        assert model.context == 1_000_000
        assert model.supports_reasoning is True
        # Not Opus 5.5, which is cheaper.
        assert model.price_input == get_model("anthropic/claude-opus-5").price_input

    @pytest.mark.parametrize(
        ("unlisted", "borrowed"),
        [
            ("gemini/gemini-3.6-flash", "gemini/gemini-3.8-flash"),  # not flash-lite
            ("gemini/gemini-3.6-flash-lite", "gemini/gemini-3.5-flash-lite"),
            ("openai/gpt-5.4-codex", "openai/gpt-5.5"),  # not gpt-5.4-pro
            ("openai/gpt-5.5-pro", "openai/gpt-5.4-pro"),
            # Here -pro is the main model, not a dearer variant.
            ("deepseek/deepseek-v5", "deepseek/deepseek-v4-pro"),
            ("moonshot/kimi-k3.2-flash", "moonshot/kimi-k3.1-pro"),
        ],
    )
    def test_unlisted_model_gets_the_price_of_its_own_tier(self, unlisted, borrowed):
        got, want = get_model(unlisted), get_model(borrowed)
        assert (got.price_input, got.price_output) == (
            want.price_input,
            want.price_output,
        )

    def test_unknown_openai_gpt_uses_closest_gpt(self):
        """An unknown GPT model should inherit the closest version, not the newest cutoff."""
        model = get_model("openai/gpt-6")
        assert model.provider == "openai"
        # The requested id is kept; metadata comes from gpt-6-sol.
        assert model.model == "gpt-6"
        assert model.context == 1_050_000
        assert model.price_input == 2
        # gpt-6.2-sol carries a cache rate; the same major stays on gpt-6-sol.
        assert model.price_cache_read is None

    def test_unknown_gemini_uses_closest_gemini(self):
        """An unknown Gemini model should inherit from the closest known Gemini."""
        model = get_model("gemini/gemini-4.0-pro")
        assert model.provider == "gemini"
        assert model.context >= 1_000_000  # Gemini models have large contexts
        assert model.price_input > 0

    def test_closest_match_skips_deprecated_models(self):
        """Closest match should prefer non-deprecated models."""
        props = _find_closest_model_properties("anthropic", "claude-sonnet-99")
        assert props is not None
        assert not props.get("deprecated", False)

    def test_closest_match_falls_back_to_recommended(self):
        """When no family prefix matches, fall back to recommended model."""
        # "totally-new-model" doesn't match any family prefix in anthropic
        props = _find_closest_model_properties("anthropic", "totally-new-model")
        assert props is not None
        # Should get recommended model (claude-sonnet-4-6) properties
        assert props["context"] == 1_000_000  # claude-sonnet-4-6 has 1M context (GA)

    def test_tier_word_without_family_falls_back_to_recommended(self):
        """A tier word with no vendor family must not crash the ranker."""
        props = _find_closest_model_properties("anthropic", "zzzz-haiku-latest")
        assert props is not None
        assert props["context"] == 1_000_000

    def test_closest_match_empty_provider_returns_none(self):
        """Providers with no models in registry return None."""
        props = _find_closest_model_properties("azure", "some-model")
        assert props is None

    def test_closest_match_unknown_provider_returns_none(self):
        """Providers not in MODELS at all return None."""
        props = _find_closest_model_properties("nonexistent", "some-model")  # type: ignore[arg-type]
        assert props is None

    def test_get_model_unknown_anthropic_not_generic_fallback(self):
        """Unknown Haiku 5.x inherits Haiku 5.5, not Haiku 4.5."""
        model = get_model("anthropic/claude-haiku-5-0")
        assert model.model == "claude-haiku-5-0"
        assert model.context == 1_000_000
        assert model.price_input == 0.1
        assert model.price_output == 0.5
        assert model.max_output == 128_000
        assert model.supports_parallel_tool_calls is True

    def test_unknown_haiku_4_stays_on_haiku_4_5(self):
        """A Haiku 4.x name still inherits Haiku 4.5, not Haiku 5.5."""
        model = get_model("anthropic/claude-haiku-4-0")
        assert model.model == "claude-haiku-4-0"
        assert model.context == 200_000
        assert model.price_input == 1

    def test_get_model_unknown_xai_uses_closest_grok(self):
        """An unknown grok model should match the grok family."""
        model = get_model("xai/grok-5")
        assert model.provider == "xai"
        assert model.supports_reasoning is True
        assert model.price_input > 0

    def test_next_major_borrows_newest_of_nearest_major(self):
        """Across a major gap, borrow the newest release of that major.

        Component-wise distance ranks grok-4 (1, 0) ahead of grok-4.7 (1, 7)
        and gpt-6-sol ahead of gpt-6.3-astra.
        """
        grok = get_model("xai/grok-5")
        assert grok.context == 500_000
        assert grok.price_input == 2
        assert grok.max_output == 128_000

        gpt7 = get_model("openai/gpt-7")
        newest = get_model("openai/gpt-6.3-astra")
        assert gpt7.context == newest.context
        assert gpt7.price_input == newest.price_input
        assert gpt7.price_cache_read == newest.price_cache_read

    def test_tier_token_beats_a_closer_other_tier(self):
        """A tier word wins before version distance, so prices stay on that tier."""
        astra = get_model("openai/gpt-6.9-astra")
        assert astra.price_input == 8
        assert astra.price_output == 40

        flash = get_model("deepseek/deepseek-v4.2-flash")
        assert flash.price_input == 0.15
        assert flash.price_output == 0.6

    @patch(
        "gptme.llm.models.listing._get_models_for_provider",
        side_effect=Exception("offline"),
    )
    def test_openrouter_haiku_does_not_borrow_opus(self, _fetch, caplog):
        """An unlisted Haiku must not inherit Opus price and context."""
        from gptme.llm.models.resolution import _logged_warnings

        _logged_warnings.clear()
        with caplog.at_level(logging.WARNING):
            model = get_model("openrouter/anthropic/claude-haiku-6")
        assert model.model == "anthropic/claude-haiku-6"
        assert model.price_input == 0.1
        assert model.price_output == 0.5
        assert model.context == 1_000_000
        assert "anthropic/claude-haiku-5.5" in caplog.text

    def test_unpinned_latest_prefers_newest_in_tier(self):
        """Names with no version number borrow the newest same-tier model.

        Padding a missing version with zeros used to select the oldest id.
        """
        haiku = get_model("anthropic/claude-haiku-latest")
        assert haiku.context == 1_000_000
        assert haiku.price_input == 0.1
        assert haiku.max_output == 128_000

        pro = get_model("gemini/gemini-pro-latest")
        flash = get_model("gemini/gemini-flash-latest")
        assert pro.price_input == get_model("gemini/gemini-3.1-pro-preview").price_input
        assert pro.max_output == 64_000
        assert flash.price_input == get_model("gemini/gemini-3.8-flash").price_input
        assert flash.max_output == 65_536
        assert (
            flash.price_input != get_model("gemini/gemini-1.5-flash-latest").price_input
        )

    def test_refresh_suffix_does_not_outrank_newer_minor(self):
        """A trailing MMDD or MM-DD tag is not a version component.

        deepseek-v4-flash-0731 parsed as (4, 731) and beat v4.1-flash, so an
        unpinned OpenRouter flash name borrowed the superseded rate card.
        """
        from gptme.llm.models.resolution import _find_closest_model, _version_components

        assert _version_components("deepseek/deepseek-v4-flash-0731") == (4,)
        assert _version_components("deepseek/deepseek-v4.1-flash") == (4, 1)
        assert _version_components("gemini-2.5-flash-preview-04-17") == (2, 5)
        assert _version_components("claude-sonnet-4-5-20250929") == (4, 5)

        borrowed = _find_closest_model("openrouter", "deepseek/deepseek-flash-latest")
        assert borrowed is not None
        name, props = borrowed
        assert name == "deepseek/deepseek-v4.1-flash"
        assert props["price_input"] == 0.3
        assert props["price_output"] == 1.2

    def test_fast_tier_borrows_fast_card(self, monkeypatch):
        """fast is a tier: a current fast model is a better match than grok-4.7."""
        card = {**MODELS["xai"]["grok-4.3"], "price_input": 0.2, "context": 2_000_000}
        monkeypatch.setitem(MODELS["xai"], "grok-4.4-fast", card)
        fast = get_model("xai/grok-5-fast")
        assert fast.model == "grok-5-fast"
        assert fast.price_input == 0.2
        assert fast.context == 2_000_000

    def test_fast_name_without_a_current_fast_model(self):
        """xAI has retired its fast models, so the newest one is the estimate."""
        fast = get_model("xai/grok-5-fast")
        newest = get_model("xai/grok-4.7")
        assert fast.price_input == newest.price_input
        assert fast.context == newest.context

    @pytest.mark.parametrize(
        "name", ["grok-4-1-fast", "grok-4-fast", "grok-4", "grok-3"]
    )
    def test_retired_grok_names_carry_the_card_of_grok_4_3(self, name):
        """xAI answers them with grok-4.3 and bills its price."""
        retired = get_model(f"xai/{name}")
        current = get_model("xai/grok-4.3")
        assert retired.model == name
        assert retired.deprecated
        assert retired.context == current.context
        assert retired.max_output == current.max_output
        assert retired.price_input == current.price_input
        assert retired.price_output == current.price_output
        assert retired.price_tiers == current.price_tiers

    def test_closest_warning_names_borrowed_model(self, caplog):
        from gptme.llm.models.resolution import _logged_warnings

        _logged_warnings.clear()
        with caplog.at_level(logging.WARNING):
            get_model("xai/grok-5")
        assert "using metadata from grok-4.7" in caplog.text

    @patch(
        "gptme.llm.models.listing._get_models_for_provider",
        side_effect=Exception("offline"),
    )
    def test_host_suffix_does_not_defeat_date_strip(self, fetch, caplog):
        """An @host suffix is routing, not part of the name the date strip sees."""
        from gptme.llm.models.resolution import _logged_warnings

        _logged_warnings.clear()
        with caplog.at_level(logging.WARNING):
            dated = get_model(
                "openrouter/anthropic/claude-sonnet-5.5-20261201@anthropic"
            )
        base = get_model("openrouter/anthropic/claude-sonnet-5.5")
        assert dated.model == "anthropic/claude-sonnet-5.5-20261201@anthropic"
        assert dated.context == base.context
        assert dated.price_input == base.price_input
        assert "using metadata from" not in caplog.text
        fetch.assert_called_once_with("openrouter", dynamic_fetch=True)

    def test_local_model_does_not_warn(self, caplog):
        """No local model is in the registry, so a warning would greet every start."""
        from gptme.llm.models.resolution import _logged_warnings

        _logged_warnings.clear()
        with caplog.at_level(logging.WARNING):
            local = get_model("local/llama-3-not-listed")
        assert local.context == 128_000
        assert local.default_tool_format == "tool"
        assert "llama-3-not-listed" not in caplog.text

    def test_local_fallback_names_the_assumed_context(self, caplog):
        """The assumed context is the part a local user can fix, so name it."""
        from gptme.llm.models.resolution import _logged_warnings

        _logged_warnings.clear()
        with caplog.at_level(logging.DEBUG, logger="gptme.llm.models.resolution"):
            get_model("local/llama-3-not-listed")
        assert "llama-3-not-listed" in caplog.text
        assert "128000" in caplog.text
        assert "context_budget" in caplog.text

    def test_local_fallback_names_the_assumed_context_once(self, caplog):
        """Repeated lookups of one local model log the debug line once."""
        from gptme.llm.models.resolution import _logged_warnings

        _logged_warnings.clear()
        with caplog.at_level(logging.DEBUG, logger="gptme.llm.models.resolution"):
            for _ in range(5):
                get_model("local/llama-3-not-listed")
            get_model("local/other-not-listed")
        assert caplog.text.count("Unknown local model llama-3-not-listed") == 1
        assert caplog.text.count("Unknown local model other-not-listed") == 1

    @patch(
        "gptme.llm.models.listing._get_models_for_provider",
        side_effect=Exception("offline"),
    )
    def test_gptme_unknown_model_warns(self, _fetch, caplog):
        from gptme.llm.models.resolution import _logged_warnings

        _logged_warnings.clear()
        with caplog.at_level(logging.WARNING):
            model = get_model("gptme/totally-unknown-model-xyz")
        assert model.context == 128_000
        assert "gptme/totally-unknown-model-xyz" in caplog.text


class TestSupportsParallelToolCalls:
    """Test the supports_parallel_tool_calls flag on ModelMeta."""

    def test_claude_sonnet_4_6_supports_parallel(self):
        """claude-sonnet-4-6 was explicitly verified to support parallel tool calls."""
        model = get_model("anthropic/claude-sonnet-4-6")
        assert model.supports_parallel_tool_calls is True

    def test_claude_opus_4_6_supports_parallel(self):
        model = get_model("anthropic/claude-opus-4-6")
        assert model.supports_parallel_tool_calls is True

    def test_claude_haiku_4_5_does_not_support_parallel(self):
        """claude-haiku-4-5 was explicitly verified to NOT emit parallel tool calls."""
        model = get_model("anthropic/claude-haiku-4-5-20251001")
        assert model.supports_parallel_tool_calls is False

    def test_claude_3_5_sonnet_does_not_support_parallel(self):
        """Older claude-3.x models do not support parallel tool calls."""
        model = get_model("anthropic/claude-3-5-sonnet-20241022")
        assert model.supports_parallel_tool_calls is False

    def test_gpt5_supports_parallel(self):
        model = get_model("openai/gpt-5")
        assert model.supports_parallel_tool_calls is True

    def test_gpt4o_supports_parallel(self):
        model = get_model("openai/gpt-4o")
        assert model.supports_parallel_tool_calls is True

    def test_openrouter_claude_sonnet_5_5_supports_parallel(self):
        """claude-sonnet-5.5 via OpenRouter should also support parallel tool calls."""
        model = get_model("openrouter/anthropic/claude-sonnet-5.5")
        assert model.supports_parallel_tool_calls is True

    def test_gemini_supports_parallel(self):
        """Gemini docs document parallel function calling for current models."""
        model = get_model("gemini/gemini-2.5-flash")
        assert model.supports_parallel_tool_calls is True

    def test_xai_grok_supports_parallel(self):
        """xAI docs: parallel function calling is enabled by default."""
        model = get_model("xai/grok-4")
        assert model.supports_parallel_tool_calls is True

    def test_grok_subscription_supports_parallel(self):
        model = get_model("grok-subscription/grok-4.6")
        assert model.supports_parallel_tool_calls is True

    def test_groq_llama_33_supports_parallel(self):
        """Groq's supported-models table lists llama-3.3-70b-versatile as Yes."""
        model = get_model("groq/llama-3.3-70b-versatile")
        assert model.supports_parallel_tool_calls is True

    def test_deepseek_supports_parallel(self):
        model = get_model("deepseek/deepseek-chat")
        assert model.supports_parallel_tool_calls is True

    def test_openrouter_gemini_alias_supports_parallel(self):
        model = get_model("openrouter/google/gemini-3.5-flash")
        assert model.supports_parallel_tool_calls is True

    def test_moonshot_kimi_k2_parallel_not_recorded(self):
        """Kimi K2/K2.6 stay unset: official tool-call docs do not document parallel."""
        model = get_model("moonshot/kimi-k2")
        assert model.supports_parallel_tool_calls is False

    def test_deepseek_strict_not_recorded(self):
        """DeepSeek strict mode needs the /beta base URL, which gptme does not use."""
        model = get_model("deepseek/deepseek-chat")
        assert model.supports_strict_tools is False

    def test_unknown_model_defaults_to_false(self):
        """Unknown models fall back to False (safe default — don't break things)."""
        model = get_model("unknown-provider/unknown-model")
        assert model.supports_parallel_tool_calls is False

    def test_mark_parallel_does_not_overwrite_explicit_false(self):
        stamped = _mark_parallel(
            {
                "a": {"context": 1, "supports_parallel_tool_calls": False},
                "b": {"context": 1},
            }
        )
        assert stamped["a"]["supports_parallel_tool_calls"] is False
        assert stamped["b"]["supports_parallel_tool_calls"] is True

    def test_mark_parallel_skips_exceptions(self):
        """Models in the exceptions set are not stamped True."""
        stamped = _mark_parallel(
            {
                "a": {"context": 1},
                "b": {"context": 1},
            },
            exceptions=frozenset({"a"}),
        )
        assert "supports_parallel_tool_calls" not in stamped["a"]
        assert stamped["b"]["supports_parallel_tool_calls"] is True

    def test_mark_parallel_exception_does_not_override_explicit_true(self):
        """An explicit True in a model dict wins over being in the exceptions set."""
        stamped = _mark_parallel(
            {"a": {"context": 1, "supports_parallel_tool_calls": True}},
            exceptions=frozenset({"a"}),
        )
        assert stamped["a"]["supports_parallel_tool_calls"] is True

    # --- Per-model exception spot checks ---

    def test_gemini_1_5_flash_latest_not_stamped_parallel(self):
        """gemini-1.5-flash-latest is in PARALLEL_TOOL_CALL_EXCEPTIONS — not stamped."""
        model = get_model("gemini/gemini-1.5-flash-latest")
        assert model.supports_parallel_tool_calls is False

    def test_gemini_2_0_flash_lite_not_stamped_parallel(self):
        """gemini-2.0-flash-lite is in PARALLEL_TOOL_CALL_EXCEPTIONS — not stamped."""
        model = get_model("gemini/gemini-2.0-flash-lite")
        assert model.supports_parallel_tool_calls is False

    def test_gemini_2_0_flash_thinking_exp_not_stamped_parallel(self):
        """gemini-2.0-flash-thinking-exp is in exceptions — not stamped."""
        model = get_model("gemini/gemini-2.0-flash-thinking-exp-01-21")
        assert model.supports_parallel_tool_calls is False

    def test_gemini_2_5_flash_lite_not_stamped_parallel(self):
        """gemini-2.5-flash-lite is in PARALLEL_TOOL_CALL_EXCEPTIONS — not stamped."""
        model = get_model("gemini/gemini-2.5-flash-lite")
        assert model.supports_parallel_tool_calls is False

    def test_grok_2_vision_not_stamped_parallel(self):
        """grok-2-vision-1212 is in PARALLEL_TOOL_CALL_EXCEPTIONS — not stamped."""
        model = get_model("xai/grok-2-vision-1212")
        assert model.supports_parallel_tool_calls is False

    def test_exceptions_set_is_subset_of_provider_models(self):
        """Every name in PARALLEL_TOOL_CALL_EXCEPTIONS must exist in a stamped provider."""
        from gptme.llm.models.data import PARALLEL_TOOL_PROVIDERS

        all_provider_model_names: set[str] = set()
        for provider_str in PARALLEL_TOOL_PROVIDERS:
            models_for_provider = MODELS.get(provider_str)  # type: ignore[call-overload]
            if models_for_provider:
                all_provider_model_names.update(models_for_provider.keys())
        unknown = PARALLEL_TOOL_CALL_EXCEPTIONS - all_provider_model_names
        assert not unknown, (
            f"PARALLEL_TOOL_CALL_EXCEPTIONS contains names not in any stamped provider: {unknown}"
        )


class TestSupportsResponsesAPI:
    def test_gpt5_family_is_marked_for_responses_api(self):
        model = get_model("openai/gpt-5")
        assert model.supports_responses_api is True

    def test_gpt4o_is_not_marked_for_responses_api(self):
        model = get_model("openai/gpt-4o")
        assert model.supports_responses_api is False


@pytest.mark.parametrize(
    ("provider", "name"),
    sorted((p, n) for p, models in MODELS.items() for n in models),
)
def test_get_model_preserves_route_dialect_fields(provider: str, name: str):
    """get_model must preserve dialect/capability metadata for every static registry row."""
    meta = MODELS[provider][name]  # type: ignore[index]
    resolved = get_model(f"{provider}/{name}")
    assert resolved.default_tool_format == meta.get("default_tool_format")
    assert resolved.supports_strict_tools == meta.get("supports_strict_tools", False)
    assert resolved.preferred_edit_format == meta.get("preferred_edit_format")
    assert resolved.deprecated == meta.get("deprecated", False)
    assert resolved.pricing_type == meta.get("pricing_type", "per_token")
    assert resolved.supports_parallel_tool_calls == meta.get(
        "supports_parallel_tool_calls", False
    )


def test_openrouter_constructor_stamps_default_tool_format():
    """Dynamic OpenRouter listing rows must carry the openai-compat dialect."""
    from gptme.llm.llm_openai import openrouter_model_to_modelmeta

    meta = openrouter_model_to_modelmeta(
        {
            "id": "openrouter/anthropic/claude-3-5-sonnet",
            "pricing": {"prompt": "0", "completion": "0"},
            "architecture": {"input_modalities": ["text"]},
            "supported_parameters": [],
        }
    )
    assert meta.default_tool_format == "tool"


def test_openai_compatible_constructor_stamps_default_tool_format():
    """Dynamic openai-compat listing rows must carry the openai-compat dialect."""
    from gptme.llm.llm_openai import _openai_compatible_model_to_modelmeta

    meta = _openai_compatible_model_to_modelmeta(
        {
            "id": "some-model",
            "context_length": 8192,
            "architecture": {"input_modalities": ["text"]},
        },
        provider_name="custom",
    )
    assert meta.default_tool_format == "tool"


@pytest.mark.parametrize(
    "bad_context",
    [
        "",
        "32k",
        "-1",
        "0",
        32768.5,
        float("inf"),
        -1,
        -8192,
        0,
        None,
        True,
        False,
        [],
        {},
    ],
)
def test_openai_compatible_constructor_rejects_invalid_context_length(bad_context):
    """A context_length that is not a positive whole number falls back to the 128k default."""
    from gptme.llm.llm_openai import _openai_compatible_model_to_modelmeta

    meta = _openai_compatible_model_to_modelmeta(
        {"id": "some-model", "context_length": bad_context}, provider_name="custom"
    )
    assert meta.context == 128_000
    assert type(meta.context) is int


def test_openai_compatible_constructor_keeps_valid_context_length():
    from gptme.llm.llm_openai import _openai_compatible_model_to_modelmeta

    meta = _openai_compatible_model_to_modelmeta(
        {"id": "some-model", "context_length": 32768}, provider_name="custom"
    )
    assert meta.context == 32768


@pytest.mark.parametrize(
    "bad_value",
    [
        "4096.5",
        "4k",
        "9" * 5000,
        4096.5,
        float("nan"),
        -1.0,
        -1,
        0,
        None,
        True,
        [0],
        {},
    ],
)
def test_listing_converters_reject_invalid_context_and_max_output(bad_value):
    """Both listing converters drop a context_length and max_completion_tokens
    that is not a positive whole number (top-level and under top_provider) instead of passing it on."""
    from gptme.llm.llm_openai import (
        _openai_compatible_model_to_modelmeta,
        openrouter_model_to_modelmeta,
    )

    compat = _openai_compatible_model_to_modelmeta(
        {
            "id": "some-model",
            "context_length": bad_value,
            "max_completion_tokens": bad_value,
        },
        provider_name="custom",
    )
    assert compat.context == 128_000
    assert compat.max_output is None

    router = openrouter_model_to_modelmeta(
        {
            "id": "vendor/some-model",
            "context_length": bad_value,
            "max_completion_tokens": bad_value,
            "top_provider": {"max_completion_tokens": bad_value},
            "pricing": {"prompt": "0", "completion": "0"},
            "architecture": {"input_modalities": ["text"]},
            "supported_parameters": [],
        }
    )
    assert router.context == 128_000
    assert router.max_output is None


@pytest.mark.parametrize("form", [int, float, str])
def test_listing_converters_keep_valid_limits(form):
    """Some servers send 32768.0 or "32768"; that is still the model's real limit."""
    from gptme.llm.llm_openai import (
        _openai_compatible_model_to_modelmeta,
        openrouter_model_to_modelmeta,
    )

    compat = _openai_compatible_model_to_modelmeta(
        {
            "id": "m",
            "context_length": form(32768),
            "max_completion_tokens": form(4096),
        },
        provider_name="custom",
    )
    assert (compat.context, compat.max_output) == (32768, 4096)

    router = openrouter_model_to_modelmeta(
        {
            "id": "vendor/m",
            "context_length": form(32768),
            "top_provider": {"max_completion_tokens": form(2048)},
            "pricing": {"prompt": "0", "completion": "0"},
            "architecture": {"input_modalities": ["text"]},
            "supported_parameters": [],
        }
    )
    assert (router.context, router.max_output) == (32768, 2048)
    for limit in (compat.context, compat.max_output, router.context, router.max_output):
        assert type(limit) is int


def test_model_to_dict_serializes_default_tool_format():
    """A stamped model serializes default_tool_format; unstamped omits it."""
    from gptme.llm.models.listing import model_to_dict
    from gptme.llm.models.types import CustomProvider

    stamped = ModelMeta(
        provider=CustomProvider("test"),
        model="m1",
        context=8192,
        default_tool_format="tool",
    )
    d = model_to_dict(stamped)
    assert d["default_tool_format"] == "tool"

    unstamped = ModelMeta(provider=CustomProvider("test"), model="m2", context=8192)
    assert "default_tool_format" not in model_to_dict(unstamped)


def test_fetch_models_parallel_propagates_config_context():
    """Workers see the caller's ContextVar config (e.g. custom providers)."""
    import contextvars

    from gptme.config import get_config
    from gptme.config.core import _config_var
    from gptme.llm.models.listing import _fetch_models_parallel

    sentinel = object()
    seen: list = []

    def fake_fetch(provider, dynamic_fetch):
        seen.append(get_config())
        return [provider]

    def run():
        _config_var.set(sentinel)  # type: ignore[arg-type]
        with patch(
            "gptme.llm.models.listing._get_models_for_provider", side_effect=fake_fetch
        ):
            return _fetch_models_parallel(["openai", "anthropic", "local"], False)

    result = contextvars.copy_context().run(run)
    assert result == [["openai"], ["anthropic"], ["local"]]
    assert seen == [sentinel] * 3


@patch("gptme.llm.models.listing._fetch_models_parallel")
def test_list_models_detailed_uses_parallel_fetch(mock_fetch, capsys):
    """The default detailed output renders models returned by the parallel fetch.

    Pins behavior, not just the call: a sentinel model returned for one provider
    must appear in the printed output, so removing the detailed path (or wiring
    it to a different fetch) fails the test.
    """
    from gptme.llm.models import list_models

    sentinel = ModelMeta(provider="openai", model="parallel-sentinel", context=8192)

    def fake_fetch(providers, dynamic_fetch):
        return [[sentinel] if str(p) == "openai" else [] for p in providers]

    mock_fetch.side_effect = fake_fetch
    list_models(dynamic_fetch=False)
    assert mock_fetch.call_count == 1
    providers_arg, dynamic_arg = mock_fetch.call_args.args
    assert "openai" in providers_arg
    assert dynamic_arg is False
    out = capsys.readouterr().out
    assert "parallel-sentinel" in out


def test_gemini_flash_lite_hidden_from_setup_but_still_resolvable() -> None:
    """Hide the retired model from setup without breaking explicit configurations."""
    static_gemini = _get_models_for_provider("gemini", dynamic_fetch=False)
    static_names = {m.model for m in static_gemini}
    assert "gemini-2.5-flash-lite" in static_names

    setup_names = {m.model for m in _apply_model_filters(static_gemini)}
    assert "gemini-2.5-flash-lite" not in setup_names
    assert "gemini-2.5-flash" not in setup_names
    assert "gemini-3.8-flash" in setup_names

    all_names = {
        m.model for m in _apply_model_filters(static_gemini, include_deprecated=True)
    }
    assert "gemini-2.5-flash-lite" in all_names

    meta = get_model("gemini/gemini-2.5-flash-lite")
    assert meta.model == "gemini-2.5-flash-lite"
    assert meta.deprecated


def test_gpt4o_alias_prices_match_published_rates():
    """The `gpt-4o` alias points at gpt-4o-2024-08-06, not the 2024-05-13 snapshot.

    OpenAI's model page (verified 2026-11-24) lists $2.50/$10 per 1M tokens for
    the alias; the old $5/$15 was the 2024-05-13 snapshot price, which made
    every gpt-4o cost estimate roughly double. The page also lists a 16,384
    max output, which bounds the compaction budget.
    """
    meta = get_model("openai/gpt-4o")
    assert meta.price_input == pytest.approx(2.5)
    assert meta.price_output == pytest.approx(10)
    assert meta.max_output == 16_384


def test_openrouter_haiku_5_5_matches_native_reasoning_metadata():
    """OpenRouter Haiku 5.5 thinks and returns 128k, like the native model (#6014)."""
    from gptme.llm.models.effort import validate_reasoning_effort

    routed = get_model("openrouter/anthropic/claude-haiku-5.5")
    native = get_model("anthropic/claude-haiku-5-5")
    assert routed.supports_reasoning is native.supports_reasoning is True
    assert routed.max_output == native.max_output == 128_000
    validate_reasoning_effort(routed, "high")


def test_dated_gpt4o_snapshots_keep_vision():
    """A dated gpt-4o snapshot is still gpt-4o: an image input is not refused on it."""
    for name in (
        "gpt-4o-2024-08-06",
        "gpt-4o-2024-05-13",
        "gpt-4o-mini-2024-07-18",
    ):
        assert get_model(f"openai/{name}").supports_vision is True, name


@patch("gptme.llm.models.listing._get_configured_providers", return_value=set())
def test_list_models_available_says_when_nothing_is_set_up(mock_configured, capsys):
    """A heading with nothing below it looked like a broken command."""
    list_models(available_only=True, dynamic_fetch=False)
    assert "gptme-onboard" in capsys.readouterr().out


@patch("gptme.llm.models.listing._get_configured_providers", return_value={"anthropic"})
def test_list_models_available_names_the_provider_not_set_up(mock_configured, capsys):
    """Someone with a working provider is not sent through the setup again."""
    list_models(available_only=True, provider_filter="openai", dynamic_fetch=False)
    output = capsys.readouterr().out
    assert "'openai' is not set up" in output
    assert "gptme-onboard" not in output


@pytest.mark.parametrize(
    "configured", ["local", "broken-plugin"], ids=["server-down", "plugin-not-loaded"]
)
@patch("gptme.llm.models.listing._get_models_for_provider", return_value=[])
@patch("gptme.llm.models.listing._get_configured_providers")
def test_list_models_available_says_when_a_provider_has_no_models(
    mock_configured, _mock_models, capsys, configured
):
    mock_configured.return_value = {configured}
    list_models(available_only=True)
    out = capsys.readouterr().out
    assert f"None: no matching models from {configured}." in out
    assert "onboard" not in out


def test_custom_provider_tool_format_in_listing(monkeypatch):
    from gptme.config import ProviderConfig, get_config
    from gptme.llm.llm_openai import _openai_compatible_model_to_modelmeta

    monkeypatch.setattr(
        get_config().user,
        "providers",
        [
            ProviderConfig(
                name="mine",
                base_url="http://127.0.0.1:9/v1",
                default_model="m1",
                tool_format="markdown",
            ),
            ProviderConfig(
                name="plain", base_url="http://127.0.0.1:9/v1", default_model="m2"
            ),
        ],
    )

    def meta(name):
        return _openai_compatible_model_to_modelmeta({"id": "m"}, name)

    assert meta("mine").default_tool_format == "markdown"
    assert meta("plain").default_tool_format == "tool"


def test_custom_provider_invalid_tool_format_keeps_provider():
    from gptme.config import ProviderConfig

    provider = ProviderConfig(
        name="mine",
        base_url="http://127.0.0.1:9/v1",
        default_model="m1",
        tool_format="tools",
    )
    assert provider.base_url == "http://127.0.0.1:9/v1"
    assert provider.tool_format is None


def test_custom_provider_listing_keeps_existing_tool_when_unset():
    from gptme.config import ProviderConfig, get_config
    from gptme.llm.llm_openai import _openai_compatible_model_to_modelmeta

    old = get_config().user.providers
    try:
        get_config().user.providers = [
            ProviderConfig(
                name="plain2", base_url="http://127.0.0.1:9/v1", default_model="m2"
            )
        ]
        meta = _openai_compatible_model_to_modelmeta({"id": "m"}, "plain2")
        assert meta.default_tool_format == "tool"
    finally:
        get_config().user.providers = old


def test_custom_provider_nonstring_tool_format_keeps_provider():
    from gptme.config import ProviderConfig

    provider = ProviderConfig(
        name="mine2",
        base_url="http://127.0.0.1:9/v1",
        tool_format=["tool"],  # type: ignore[arg-type]
    )
    assert provider.base_url == "http://127.0.0.1:9/v1"
    assert provider.tool_format is None
