"""``GET /api/v2/models`` lists the providers a user added, not only the built-in ones."""

from typing import Any
from unittest.mock import patch

import pytest

pytest.importorskip("flask", reason="flask not installed; install -E server")

from gptme.config import Config, ProviderConfig, UserConfig
from gptme.llm.models import ModelMeta, ProviderPlugin


@pytest.mark.parametrize("proxy", [False, True])
def test_custom_and_plugin_models_are_listed(
    client: Any, monkeypatch: pytest.MonkeyPatch, proxy: bool
) -> None:
    monkeypatch.setattr("gptme.plugins.registry._initialized", False)
    for name in ("LLM_PROXY_URL", "LLM_PROXY_API_KEY"):
        monkeypatch.delenv(name, raising=False)
        monkeypatch.delenv(f"GPTME_{name}", raising=False)
    env = (
        {"LLM_PROXY_URL": "http://proxy.example", "LLM_PROXY_API_KEY": "k"}
        if proxy
        else {}
    )
    user = UserConfig(
        # A name that a built-in provider or a plugin has too is listed once.
        providers=[
            ProviderConfig(name=name, base_url="http://gw.example/v1")
            for name in ("my-gw", "openai", "plug")
        ],
        env=env,
    )
    user.models.favorites = ["my-gw/org/m1"]
    plugin = ProviderPlugin(name="plug", api_key_env=None, base_url="http://p.example")

    def fake_models(provider: str, dynamic_fetch: bool = True) -> list[ModelMeta]:
        # As the real functions return them: the whole name for a custom provider.
        if provider == "my-gw":
            return [ModelMeta("unknown", "my-gw/org/m1", context=1000)]
        if provider == "plug":
            return [ModelMeta("unknown", "plug/m2", context=1000)]
        if provider == "openai":
            return [ModelMeta("openai", "gpt-x", context=1000)]
        return []

    with (
        patch("gptme.server.api_v2.Config", return_value=Config(user=user)),
        patch(
            "gptme.llm.provider_plugins._discover_provider_plugins_raw",
            return_value=(plugin,),
        ),
        patch("gptme.llm.models.listing._get_models_for_provider", fake_models),
    ):
        response = client.get("/api/v2/models")

    assert response.status_code == 200
    data = response.get_json()
    listed = [(m["id"], m["provider"], m["model"]) for m in data["models"]]
    if proxy:
        # The proxy decides which providers there are.
        assert listed == [("openai/gpt-x", "openai", "gpt-x")]
        return
    assert listed == [
        ("openai/gpt-x", "openai", "gpt-x"),
        ("my-gw/org/m1", "my-gw", "org/m1"),
        ("plug/m2", "plug", "m2"),
    ]
    assert data["favorites"] == ["my-gw/org/m1"]


def test_a_custom_model_can_be_saved_as_the_default(
    client: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The picker lists it, so "Default for new chats" has to accept it."""
    saved: list[str] = []

    def persist(model: str) -> bool:
        saved.append(model)
        return False

    monkeypatch.setattr("gptme.server.api_v2._persist_default_model", persist)
    monkeypatch.setattr("gptme.llm.is_custom_provider", lambda name: name == "my-gw")

    url = "/api/v2/user/default-model"
    response = client.post(url, json={"model": "my-gw/org/m1"})
    assert response.status_code == 200, response.get_json()
    assert saved == ["my-gw/org/m1"]

    response = client.post(url, json={"model": "nosuch/m1"})
    assert response.status_code == 400
    assert response.get_json() == {"error": "Unknown provider: nosuch"}
