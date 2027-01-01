"""Tests for custom OpenAI-compatible providers configuration."""

import logging
import os
import tempfile
from pathlib import Path
from unittest.mock import patch

import pytest

from gptme.config import Config, ProviderConfig, UserConfig
from gptme.config.user import get_user_config_runtime_path, load_user_config


def test_provider_config_creation():
    """Test creating a ProviderConfig instance."""
    provider = ProviderConfig(
        name="test-provider",
        base_url="http://localhost:8000/v1",
        api_key_env="TEST_API_KEY",
        default_model="test-model",
    )

    assert provider.name == "test-provider"
    assert provider.base_url == "http://localhost:8000/v1"
    assert provider.api_key_env == "TEST_API_KEY"
    assert provider.default_model == "test-model"


def test_provider_api_key_priority():
    """Test API key resolution priority."""
    # Test 1: Direct API key
    provider = ProviderConfig(
        name="test",
        base_url="http://localhost:8000/v1",
        api_key="direct-key",
    )

    config = Config()
    assert provider.get_api_key(config) == "direct-key"

    # Test 2: Environment variable
    provider = ProviderConfig(
        name="test",
        base_url="http://localhost:8000/v1",
        api_key_env="TEST_KEY",
    )

    # Would require mocking config.get_env_required

    # Test 3: Default (provider name uppercase)
    provider = ProviderConfig(
        name="myservice",
        base_url="http://localhost:8000/v1",
    )

    # Would check for MYSERVICE_API_KEY env var


def test_user_config_with_providers():
    """Test UserConfig can hold multiple providers."""
    providers = [
        ProviderConfig(
            name="vllm-local",
            base_url="http://localhost:8000/v1",
            default_model="meta-llama/Llama-3.1-8B",
        ),
        ProviderConfig(
            name="azure-gpt4",
            base_url="https://my-endpoint.openai.azure.com",
            api_key_env="AZURE_API_KEY",
        ),
    ]

    config = UserConfig(providers=providers)

    assert len(config.providers) == 2
    assert config.providers[0].name == "vllm-local"
    assert config.providers[1].name == "azure-gpt4"


def test_backward_compatibility_local_provider():
    """Test that 'local' provider still works with existing env vars."""
    # The "local" provider should still work using OPENAI_BASE_URL
    # This is tested in the init function with the existing elif branch


def test_malformed_provider_entries_skipped_not_fatal():
    """A malformed [[providers]] entry must not crash config loading.

    Regression test: a provider missing a required field (name or base_url)
    previously raised an unhandled TypeError from `_load_user_config`, which
    crashed every gptme/gptme-util invocation (including `--help`) since
    config loading happens eagerly at startup.
    """
    config_toml = """
[[providers]]
name = "missing-base-url"

[[providers]]
base_url = "http://localhost:9999/v1"

[[providers]]
name = "valid"
base_url = "http://localhost:8000/v1"

[env]
"""
    with tempfile.NamedTemporaryFile(
        encoding="utf-8", mode="w", suffix=".toml", delete=False
    ) as f:
        f.write(config_toml)
    try:
        config = load_user_config(f.name)
        # Only the valid entry should survive; malformed ones are skipped.
        assert len(config.providers) == 1
        assert config.providers[0].name == "valid"
    finally:
        os.remove(f.name)


def test_non_dict_provider_entry_skipped_not_fatal():
    """A non-table [[providers]] entry (e.g. a bare string) must not crash."""
    config_toml = """
providers = ["not-a-table"]

[env]
"""
    with tempfile.NamedTemporaryFile(
        encoding="utf-8", mode="w", suffix=".toml", delete=False
    ) as f:
        f.write(config_toml)
    try:
        config = load_user_config(f.name)
        assert config.providers == []
    finally:
        os.remove(f.name)


@pytest.mark.parametrize(
    "malformed",
    ['"invalid"', "42", "true", '{ name = "bad" }', '["bad", 42, {}]'],
)
@pytest.mark.parametrize("runtime", [False, True])
def test_malformed_main_providers_allow_local_overlay(
    tmp_path: Path, caplog, malformed: str, runtime: bool
) -> None:
    main = tmp_path / "config.toml"
    main.write_text(f"providers = {malformed}\n", encoding="utf-8")
    (tmp_path / "config.local.toml").write_text(
        '[[providers]]\nname = "local"\nbase_url = "http://localhost:8000/v1"\n',
        encoding="utf-8",
    )
    if runtime:
        get_user_config_runtime_path(str(main)).write_text("# defaults\n")

    config = load_user_config(str(main))

    assert [p.name for p in config.providers] == ["local"]
    warnings = [
        record.getMessage()
        for record in caplog.records
        if record.levelno >= logging.WARNING
    ]
    assert any("providers" in message for message in warnings)
    assert all("runtime defaults" not in message for message in warnings)


@pytest.mark.parametrize("runtime", [False, True])
@pytest.mark.parametrize(
    ("main_value", "local_value", "expected"),
    [
        ('"openai"', '"anthropic"', "anthropic"),
        ('{ region = "old" }', '{ region = "new" }', {"region": "new"}),
        ('["openai"]', '["anthropic"]', ["anthropic"]),
    ],
)
def test_nested_plugin_providers_keep_normal_overlay_semantics(
    tmp_path: Path,
    runtime: bool,
    main_value: str,
    local_value: str,
    expected: str | dict[str, str] | list[str],
) -> None:
    main = tmp_path / "config.toml"
    main.write_text(f"[plugin.router]\nproviders = {main_value}\n", encoding="utf-8")
    (tmp_path / "config.local.toml").write_text(
        f"[plugin.router]\nproviders = {local_value}\n", encoding="utf-8"
    )
    if runtime:
        get_user_config_runtime_path(str(main)).write_text(
            '[plugin.router]\nproviders = "runtime"\n', encoding="utf-8"
        )

    config = load_user_config(str(main))

    assert config.plugin["router"]["providers"] == expected


@pytest.mark.parametrize("malformed", ['"invalid"', "42", '{ name = "bad" }'])
def test_malformed_local_provider_container_keeps_main(
    tmp_path: Path, caplog, malformed: str
) -> None:
    main = tmp_path / "config.toml"
    main.write_text(
        '[[providers]]\nname = "main"\nbase_url = "http://localhost:8000/v1"\n',
        encoding="utf-8",
    )
    (tmp_path / "config.local.toml").write_text(f"providers = {malformed}\n")

    assert [p.name for p in load_user_config(str(main)).providers] == ["main"]
    assert "providers" in caplog.text


@pytest.mark.parametrize("malformed", ['"invalid"', "42", '{ name = "bad" }'])
def test_malformed_runtime_providers_are_not_repaired_by_local_overlay(
    tmp_path: Path, malformed: str
) -> None:
    main = tmp_path / "config.toml"
    main.write_text("# user\n")
    runtime = get_user_config_runtime_path(str(main))
    runtime.write_text(f"providers = {malformed}\n")
    (tmp_path / "config.local.toml").write_text(
        '[[providers]]\nname = "local"\nbase_url = "http://localhost:8000/v1"\n'
    )

    with pytest.raises(ValueError, match="providers.*should be a list") as exc_info:
        load_user_config(str(main))
    assert str(runtime) in str(exc_info.value)


def test_local_provider_partial_override_and_malformed_override(tmp_path: Path) -> None:
    main = tmp_path / "config.toml"
    main.write_text(
        '[[providers]]\nname = "keep"\nbase_url = "http://localhost:8000/v1"\n'
        '[[providers]]\nname = "override"\nbase_url = "http://localhost:9000/v1"\n'
    )
    (tmp_path / "config.local.toml").write_text(
        '[[providers]]\nname = "keep"\nunexpected_key = true\n'
        '[[providers]]\nname = "override"\napi_key = "synthetic-key"\n'
        '[[providers]]\nname = "new"\nbase_url = "http://localhost:7000/v1"\n'
    )

    providers = load_user_config(str(main)).providers
    assert [p.name for p in providers] == ["keep", "override", "new"]
    assert providers[0].base_url == "http://localhost:8000/v1"
    assert providers[1].base_url == "http://localhost:9000/v1"
    assert providers[1].api_key == "synthetic-key"


def test_malformed_user_providers_skipped_with_empty_runtime_overlay(
    tmp_path: Path,
) -> None:
    """A runtime overlay with no providers must not make user errors fatal."""
    main = tmp_path / "config.toml"
    main.write_text(
        """
[[providers]]
name = "missing-base-url"

[[providers]]
name = "valid"
base_url = "http://localhost:8000/v1"
""",
        encoding="utf-8",
    )
    get_user_config_runtime_path(str(main)).write_text(
        "# runtime overlay, no providers\n", encoding="utf-8"
    )

    config = load_user_config(str(main))
    assert [p.name for p in config.providers] == ["valid"]


def test_malformed_user_provider_skipped_alongside_runtime_providers(
    tmp_path: Path,
) -> None:
    """Valid runtime providers survive a malformed extra in user config."""
    main = tmp_path / "config.toml"
    main.write_text(
        """
[[providers]]
name = "missing-base-url"

[[providers]]
name = "valid-user"
base_url = "http://localhost:8000/v1"
""",
        encoding="utf-8",
    )
    get_user_config_runtime_path(str(main)).write_text(
        """
[[providers]]
name = "runtime-ok"
base_url = "http://localhost:9000/v1"
""",
        encoding="utf-8",
    )

    config = load_user_config(str(main))
    names = [p.name for p in config.providers]
    assert "missing-base-url" not in names
    assert "runtime-ok" in names
    assert "valid-user" in names


def test_malformed_same_name_override_does_not_drop_runtime_provider(
    tmp_path: Path,
) -> None:
    """A malformed user override of a runtime provider must not remove it.

    Merge-by-name used to apply unexpected keys onto the runtime entry, after
    which non-strict parse skipped the whole provider.
    """
    main = tmp_path / "config.toml"
    main.write_text(
        """
[[providers]]
name = "runtime-ok"
unexpected_key = true
""",
        encoding="utf-8",
    )
    get_user_config_runtime_path(str(main)).write_text(
        """
[[providers]]
name = "runtime-ok"
base_url = "http://localhost:9000/v1"
""",
        encoding="utf-8",
    )

    config = load_user_config(str(main))
    assert [p.name for p in config.providers] == ["runtime-ok"]
    assert config.providers[0].base_url == "http://localhost:9000/v1"


def test_valid_same_name_user_override_still_applies(tmp_path: Path) -> None:
    """A well-formed same-name override still merges onto the runtime entry."""
    main = tmp_path / "config.toml"
    main.write_text(
        """
[[providers]]
name = "runtime-ok"
api_key = "user-secret"
""",
        encoding="utf-8",
    )
    get_user_config_runtime_path(str(main)).write_text(
        """
[[providers]]
name = "runtime-ok"
base_url = "http://localhost:9000/v1"
""",
        encoding="utf-8",
    )

    config = load_user_config(str(main))
    assert len(config.providers) == 1
    assert config.providers[0].name == "runtime-ok"
    assert config.providers[0].base_url == "http://localhost:9000/v1"
    assert config.providers[0].api_key == "user-secret"


def test_custom_provider_supports_tools_api():
    """Test that custom providers support the tools API.

    Regression test for https://github.com/gptme/gptme/issues/1330
    Custom providers (e.g. llama-server) are OpenAI-compatible and should
    support the tools API, but the check was failing because it passed the
    full model path (e.g. 'sanctuary/gpt-oss') to is_custom_provider()
    instead of just the provider name ('sanctuary').
    """
    from gptme.llm.llm_openai import _spec2tool
    from gptme.llm.models import ModelMeta
    from gptme.tools.base import Parameter, ToolSpec

    # Create a minimal tool spec
    spec = ToolSpec(
        name="test_tool",
        desc="A test tool",
        instructions="Use this tool for testing",
        parameters=[
            Parameter(
                name="arg",
                type="string",
                description="A test argument",
                required=True,
            ),
        ],
    )

    # Simulate a custom provider model (provider="unknown", model="sanctuary/gpt-oss")
    model = ModelMeta(provider="unknown", model="sanctuary/gpt-oss", context=128_000)

    # Mock is_custom_provider to return True for "sanctuary"
    with patch("gptme.llm.llm_openai.is_custom_provider") as mock_icp:
        mock_icp.return_value = True
        result = _spec2tool(spec, model)

    # Verify the provider name was extracted correctly (not the full model path)
    mock_icp.assert_called_once_with("sanctuary")

    # Verify we got a valid tool definition back
    assert result["type"] == "function"
    assert result["function"]["name"] == "test_tool"
    assert "parameters" in result["function"]


def test_usage_cost_with_custom_provider_does_not_use_openai_pricing():
    """A config-defined [[providers]] model must not be priced as OpenAI.

    Regression test for https://github.com/gptme/gptme/issues/5918: usage
    recording passed provider="openai", so an unpriced custom-provider model
    was looked up as "openai/myllm/qwen3" and closest-matched an OpenAI model,
    inventing a cost. Custom providers have no catalog prices, so the lookup
    must use the qualified name and record 0.
    """
    from types import SimpleNamespace

    from gptme.config import get_config, set_config
    from gptme.llm.llm_openai import _record_usage
    from gptme.util.cost_tracker import CostTracker

    previous = get_config()
    set_config(
        Config(
            user=UserConfig(
                providers=[
                    ProviderConfig(
                        name="myllm",
                        base_url="http://localhost:8000/v1",
                    )
                ]
            )
        )
    )
    usage = SimpleNamespace(
        prompt_tokens=100_000,
        completion_tokens=1_000,
        total_tokens=101_000,
    )
    CostTracker.start_session("custom-provider-pricing")
    try:
        metadata = _record_usage(usage, "myllm/qwen3")
    finally:
        costs = CostTracker.end_session("custom-provider-pricing")
        set_config(previous)

    assert costs is not None
    (entry,) = costs.entries
    assert entry.cost == 0.0
    assert metadata is not None
    assert metadata.get("cost", 0.0) == 0.0


# Example configuration that would be in gptme.toml:
EXAMPLE_CONFIG = """
[prompt]
about_user = "I am a developer"

[env]
SOME_VAR = "value"

[[providers]]
name = "vllm-local"
base_url = "http://localhost:8000/v1"
default_model = "meta-llama/Llama-3.1-8B"

[[providers]]
name = "azure-gpt4"
base_url = "https://my-azure-endpoint.openai.azure.com/openai/deployments"
api_key_env = "AZURE_API_KEY"
default_model = "gpt-4"

[[providers]]
name = "groq"
base_url = "https://api.groq.com/openai/v1"
api_key_env = "GROQ_API_KEY"
default_model = "llama-3.1-70b-versatile"
"""


def _models_request(provider: str, config: Config) -> tuple[str, str | None]:
    """The address and Authorization header that listing the models sends."""
    from gptme.llm import llm_openai

    with (
        patch("gptme.llm.llm_openai.get_config", return_value=config),
        patch("gptme.llm.llm_openai.is_custom_provider", lambda p: p != "local"),
        patch("gptme.llm.llm_openai.requests.get") as get,
    ):
        get.return_value.json.return_value = {"data": [{"id": "m1"}]}
        models = llm_openai.get_available_models.__wrapped__(provider)
    assert [m.model for m in models] == ["m1"]
    return get.call_args.args[0], (get.call_args.kwargs["headers"] or {}).get(
        "Authorization"
    )


@pytest.mark.parametrize(
    ("entry", "env", "expected"),
    [
        ({"api_key": "direct"}, {}, "Bearer direct"),
        ({"api_key_env": "GW_KEY"}, {"GW_KEY": "named"}, "Bearer named"),
        ({}, {"MY_GW_API_KEY": "by-name"}, "Bearer by-name"),
        # No key: no placeholder either, and the listing is still tried.
        ({}, {}, None),
        ({"api_key_env": "GW_KEY"}, {}, None),
    ],
)
def test_listing_models_sends_the_provider_key(
    monkeypatch: pytest.MonkeyPatch,
    entry: dict[str, str],
    env: dict[str, str],
    expected: str | None,
) -> None:
    for name in ("GW_KEY", "MY_GW_API_KEY"):
        monkeypatch.delenv(name, raising=False)
        monkeypatch.delenv(f"GPTME_{name}", raising=False)
    provider = ProviderConfig(name="my-gw", base_url="http://gw.example/v1", **entry)
    config = Config(user=UserConfig(providers=[provider], env=env))

    url, authorization = _models_request("my-gw", config)
    assert (url, authorization) == ("http://gw.example/v1/models", expected)


@pytest.mark.parametrize(
    ("base_url", "models_url"),
    [
        ("http://gw.example/v1", "http://gw.example/v1/models"),
        ("http://gw.example/v1/", "http://gw.example/v1/models"),
        ("http://gw.example/v1beta/openai/", "http://gw.example/v1beta/openai/models"),
        ("http://gw.example/api/paas/v4", "http://gw.example/api/paas/v4/models"),
        ("http://gw.example:8000", "http://gw.example:8000/v1/models"),
        ("http://gw.example:8000/", "http://gw.example:8000/v1/models"),
    ],
)
def test_models_are_listed_below_the_address_of_the_provider(
    base_url: str, models_url: str
) -> None:
    provider = ProviderConfig(name="my-gw", base_url=base_url)
    url, _ = _models_request("my-gw", Config(user=UserConfig(providers=[provider])))
    assert url == models_url


@pytest.mark.parametrize("address", ["OPENAI_BASE_URL", "OPENAI_API_BASE", None])
def test_listing_local_models_sends_the_key_only_to_a_named_server(
    monkeypatch: pytest.MonkeyPatch, address: str | None
) -> None:
    """The same address and key as a conversation with ``local/MODEL``."""
    for name in ("OPENAI_BASE_URL", "OPENAI_API_BASE", "OPENAI_API_KEY"):
        monkeypatch.delenv(name, raising=False)
        monkeypatch.delenv(f"GPTME_{name}", raising=False)
    env = {"OPENAI_API_KEY": "the-key"}
    if address:
        env[address] = "http://gw.example/v1"

    url, authorization = _models_request("local", Config(user=UserConfig(env=env)))
    if address:
        assert (url, authorization) == ("http://gw.example/v1/models", "Bearer the-key")
    else:
        assert "gw.example" not in url
        assert authorization is None
