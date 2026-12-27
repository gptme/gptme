"""Pin which endpoint-override variables each OpenAI-compatible provider honours.

Offline: only constructs clients, never sends a request. The matrix is documented in
docs/providers-supported.rst ("Endpoint overrides"); change both together.
"""

import pytest

from gptme.config import Config, UserConfig
from gptme.llm import llm_openai

STUB = "http://127.0.0.1:9991"
OVERRIDES = ("LLM_PROXY_URL", "OPENAI_BASE_URL")
CLEAN = (*OVERRIDES, "OPENAI_API_BASE", "LLM_PROXY_API_KEY")

# provider -> (api key env var, built-in host fragment)
FIXED_HOST = {
    "gemini": ("GEMINI_API_KEY", "generativelanguage.googleapis.com"),
    "xai": ("XAI_API_KEY", "api.x.ai"),
    "groq": ("GROQ_API_KEY", "api.groq.com"),
    "deepseek": ("DEEPSEEK_API_KEY", "api.deepseek.com"),
    "moonshot": ("MOONSHOT_API_KEY", "api.moonshot.ai"),
    "nvidia": ("NVIDIA_API_KEY", "integrate.api.nvidia.com"),
}
PROXYABLE = {
    "openai": ("OPENAI_API_KEY", "api.openai.com"),
    "openrouter": ("OPENROUTER_API_KEY", "openrouter.ai"),
    "requesty": ("REQUESTY_API_KEY", "router.requesty.ai"),
}


def _init(monkeypatch, provider, key_var, **env):
    for var in CLEAN:
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv(key_var, "sk-test")
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    monkeypatch.setattr(llm_openai, "clients", {})
    # Isolated config: a developer's [env] block must not leak into the matrix.
    llm_openai.init(provider, Config(user=UserConfig()))
    return str(llm_openai.clients[provider].base_url)


@pytest.mark.parametrize("provider", sorted(FIXED_HOST))
@pytest.mark.parametrize("var", OVERRIDES)
def test_fixed_host_providers_ignore_generic_overrides(monkeypatch, provider, var):
    """gemini/xai/groq/deepseek/moonshot/nvidia always use their own host.

    Neither LLM_PROXY_URL nor OPENAI_BASE_URL (nor a <PROVIDER>_BASE_URL) reroutes
    them; a gateway needs a custom `[[providers]]` entry under another name.
    """
    key_var, host = FIXED_HOST[provider]
    url = _init(
        monkeypatch,
        provider,
        key_var,
        **{var: STUB + "/v1", f"{provider.upper()}_BASE_URL": STUB + "/v1"},
    )
    assert host in url and "127.0.0.1" not in url


@pytest.mark.parametrize("provider", sorted(PROXYABLE))
def test_proxyable_providers_honour_llm_proxy_url_only(monkeypatch, provider):
    key_var, host = PROXYABLE[provider]
    assert _init(monkeypatch, provider, key_var, LLM_PROXY_URL=STUB) == (
        STUB + "/messages/"
    )
    # OPENAI_BASE_URL must not reroute (it would leak the provider key, #5179)
    assert host in _init(monkeypatch, provider, key_var, OPENAI_BASE_URL=STUB + "/v1")


def test_local_uses_openai_base_url_or_ollama(monkeypatch):
    assert "127.0.0.1:9991" in _init(
        monkeypatch, "local", "OPENAI_API_KEY", OPENAI_BASE_URL=STUB + "/v1"
    )
    assert llm_openai.clients["local"].api_key == "sk-test"
    assert "127.0.0.1:11434" in _init(
        monkeypatch, "local", "OPENAI_API_KEY", LLM_PROXY_URL=STUB
    )
    # Nobody named that server, so it must not get the key meant for OpenAI.
    assert llm_openai.clients["local"].api_key == "ollama"
