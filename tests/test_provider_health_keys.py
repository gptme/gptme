"""The provider health check doesn't call a wrong key fine."""

import pytest

pytest.importorskip("flask", reason="the server extra is not installed")


@pytest.mark.parametrize(
    ("key_status", "message", "expected"),
    [
        ("VALID", "", ("ok", None)),
        ("INVALID", "Invalid API key.", ("error", "Invalid API key.")),
    ],
)
def test_probe_openrouter_checks_the_key(
    monkeypatch: pytest.MonkeyPatch, key_status, message, expected
):
    """OpenRouter lists its models for any key, so the list alone proves nothing."""
    from gptme import llm
    from gptme.llm.validate import ApiKeyValidationStatus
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


def test_probe_nvidia_does_not_claim_a_check():
    """NVIDIA lists its models without looking at the key."""
    from gptme.server import api_v2 as api_module

    assert api_module._probe_provider("nvidia")["status"] == "configured"
