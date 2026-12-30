"""The provider health check doesn't call a wrong key fine."""

from types import SimpleNamespace

import pytest

from gptme.llm.validate import VALIDATION_TIMEOUT_ERROR, ApiKeyValidationStatus

pytest.importorskip("flask", reason="the server extra is not installed")


@pytest.mark.parametrize(
    ("key_status", "message", "expected"),
    [
        ("VALID", "", ("ok", None)),
        ("INVALID", "Invalid API key.", ("error", "Invalid API key.")),
        # The model list answered, so the provider is not down
        ("UNREACHABLE", VALIDATION_TIMEOUT_ERROR, ("configured", None)),
    ],
)
def test_probe_openrouter_checks_the_key(
    monkeypatch: pytest.MonkeyPatch, key_status, message, expected
):
    """OpenRouter lists its models for any key, so the list alone proves nothing."""
    from gptme import llm
    from gptme.server import api_v2 as api_module

    seen = []

    def check(key, provider, timeout):
        seen.append((key, provider))
        return ApiKeyValidationStatus[key_status], message

    monkeypatch.setenv("LLM_PROXY_URL", "")
    monkeypatch.setenv("GPTME_OPENROUTER_API_KEY", "sk-or-test")
    monkeypatch.setattr(llm, "get_available_models", lambda provider: ["a model"])
    monkeypatch.setattr(api_module, "validate_api_key_status", check)

    result = api_module._probe_provider("openrouter")

    assert (result["status"], result["error"]) == expected
    assert seen == [("sk-or-test", "openrouter")]


def test_probe_openrouter_does_not_check_the_key_behind_a_proxy(
    monkeypatch: pytest.MonkeyPatch,
):
    from gptme import llm
    from gptme.server import api_v2 as api_module

    monkeypatch.setenv("LLM_PROXY_URL", "https://proxy.example/v1")
    monkeypatch.setattr(llm, "get_available_models", lambda provider: ["a model"])
    monkeypatch.setattr(
        api_module, "validate_api_key_status", lambda *a, **k: pytest.fail("checked")
    )

    assert api_module._probe_provider("openrouter")["status"] == "ok"


def test_probe_openrouter_checks_the_key_in_the_time_left(
    monkeypatch: pytest.MonkeyPatch,
):
    """Both requests share the limit, after which the panel says "Timeout"."""
    from gptme import llm
    from gptme.server import api_v2 as api_module

    clock = [100.0]
    given = []

    def list_models(provider):
        clock[0] += 2.5
        return ["a model"]

    def check(key, provider, timeout):
        given.append(timeout)
        return ApiKeyValidationStatus.VALID, ""

    monkeypatch.setenv("LLM_PROXY_URL", "")
    monkeypatch.setenv("GPTME_OPENROUTER_API_KEY", "sk-or-test")
    monkeypatch.setattr(api_module, "time", SimpleNamespace(monotonic=lambda: clock[0]))
    monkeypatch.setattr(llm, "get_available_models", list_models)
    monkeypatch.setattr(api_module, "validate_api_key_status", check)

    assert api_module._probe_provider("openrouter")["status"] == "ok"
    assert given == [2]


def test_probe_nvidia_does_not_claim_a_check():
    """NVIDIA lists its models without looking at the key."""
    from gptme.server import api_v2 as api_module

    assert api_module._probe_provider("nvidia")["status"] == "configured"
