"""Tests for first-start local model discovery, saved keyless providers, and Ollama context errors."""

from __future__ import annotations

import sys
from unittest.mock import patch

import pytest

from gptme.cli.setup import (
    _choose_first_run_auth,
    _setup_local_provider,
    ask_for_api_key,
)
from gptme.config import Config, UserConfig
from gptme.config.models import ProviderConfig
from gptme.llm import (
    _waiting_status_message,
    guess_provider_from_config,
    is_context_length_error,
    list_available_providers,
    mark_llm_reply_origin,
)
from gptme.llm.local_discovery import (
    DiscoveryResult,
    LocalProviderCandidate,
    discover_local_providers,
    save_discovered_provider,
)
from gptme.message import Message


def _ollama_result(models: tuple[str, ...] = ("qwen3.5:4b",)) -> DiscoveryResult:
    return DiscoveryResult(
        candidate=LocalProviderCandidate(
            name="ollama",
            display_name="Ollama",
            base_url="http://127.0.0.1:11434/v1",
            hint="ollama serve",
        ),
        status="up",
        reason="ok",
        models=models,
    )


def test_choose_first_run_auth_offers_local_first():
    printed: list[str] = []
    with (
        patch(
            "gptme.cli.setup.console.print",
            side_effect=lambda msg, *a, **kw: printed.append(str(msg)),
        ),
        patch("gptme.cli.setup.Prompt.ask", return_value="1") as mock_ask,
    ):
        choice = _choose_first_run_auth([_ollama_result(("qwen3.5:9b", "llama3.1:8b"))])

    assert choice == "1"
    mock_ask.assert_called_once_with(
        "Connection", choices=["1", "2", "3", "4", "5", "6", "7"], default="1"
    )
    menu = "\n".join(printed)
    assert "1. Ollama (local) — qwen3.5:9b, llama3.1:8b" in menu
    assert "2. ChatGPT Plus/Pro subscription" in menu
    assert "7. Custom OpenAI-compatible provider" in menu


def test_choose_first_run_auth_without_local_unchanged():
    with (
        patch("gptme.cli.setup.console.print"),
        patch("gptme.cli.setup.Prompt.ask", return_value="1") as mock_ask,
    ):
        choice = _choose_first_run_auth([])

    assert choice == "1"
    mock_ask.assert_called_once_with(
        "Connection", choices=["1", "2", "3", "4", "5", "6"], default="1"
    )


def test_setup_local_provider_single_model_persists_without_extra_prompt():
    saved_providers: list[ProviderConfig] = []
    saved_values: list[tuple[str, str]] = []
    cfg = Config(user=UserConfig())

    with (
        patch("gptme.config.get_config", return_value=cfg),
        patch(
            "gptme.config.save_provider_config",
            side_effect=lambda p, local=False: saved_providers.append(p),
        ),
        patch(
            "gptme.cli.setup.set_config_value",
            side_effect=lambda k, v, **kw: saved_values.append((k, v)),
        ),
        patch("gptme.cli.setup.console.print"),
    ):
        selected, key = _setup_local_provider(_ollama_result(("qwen3.5:4b",)))

    assert selected == "ollama"
    assert key == ""
    assert len(saved_providers) == 1
    assert saved_providers[0].name == "ollama"
    assert saved_providers[0].base_url == "http://127.0.0.1:11434/v1"
    assert saved_providers[0].default_model == "qwen3.5:4b"
    assert ("models.default", "ollama/qwen3.5:4b") in saved_values


def test_setup_local_provider_multiple_models_prompts():
    saved_values: list[tuple[str, str]] = []
    cfg = Config(user=UserConfig())

    with (
        patch("gptme.config.get_config", return_value=cfg),
        patch("gptme.config.save_provider_config"),
        patch(
            "gptme.cli.setup.set_config_value",
            side_effect=lambda k, v, **kw: saved_values.append((k, v)),
        ),
        patch("gptme.cli.setup.Prompt.ask", return_value="2"),
        patch("gptme.cli.setup.console.print"),
    ):
        selected, key = _setup_local_provider(
            _ollama_result(("qwen3.5:4b", "llama3.1:8b"))
        )

    assert selected == "ollama"
    assert key == ""
    assert ("models.default", "ollama/llama3.1:8b") in saved_values


def test_ask_for_api_key_dispatches_to_local_provider():
    cfg = Config(user=UserConfig())
    with (
        patch("gptme.cli.setup.get_config", return_value=cfg),
        patch("gptme.cli.setup.running_local_servers", return_value=[_ollama_result()]),
        patch("gptme.cli.setup._choose_first_run_auth", return_value="1"),
        patch(
            "gptme.cli.setup._setup_local_provider",
            return_value=("ollama", ""),
        ) as mock_local,
        patch("gptme.cli.setup.console.print"),
    ):
        result = ask_for_api_key()

    assert result == ("ollama", "")
    mock_local.assert_called_once()


def test_list_and_guess_include_saved_keyless_custom_provider(tmp_path):
    cfg = Config(
        user=UserConfig(
            providers=[
                ProviderConfig(
                    name="ollama",
                    base_url="http://127.0.0.1:11434/v1",
                    default_model="qwen3.5:4b",
                )
            ]
        )
    )
    with (
        patch("gptme.llm.get_config", return_value=cfg),
        patch.object(cfg, "get_env", return_value=None),
        patch("gptme.credentials.list_stored_credentials", return_value=[]),
        patch("gptme.credentials.get_credentials_dir", return_value=tmp_path),
        patch("gptme.llm.Path.home", return_value=tmp_path),
        patch("gptme.llm.get_plugin_api_keys", return_value={}),
        patch("gptme.llm.is_output_json", return_value=True),
    ):
        available = list_available_providers(cfg)
        guessed = guess_provider_from_config()

    assert ("ollama", "config") in available
    assert guessed == "ollama"


@pytest.mark.parametrize(
    ("extra", "env", "listed"),
    [
        ({"api_key_env": "MYGATEWAY_API_KEY"}, {}, False),
        ({"api_key_env": "MYGATEWAY_API_KEY"}, {"MYGATEWAY_API_KEY": "k"}, True),
        ({"api_key": "k", "api_key_env": "MYGATEWAY_API_KEY"}, {}, True),
        ({"default_model": None}, {}, False),
        # No key setting: a server on this computer needs none, a remote one does.
        ({}, {}, False),
        ({}, {"MYGATEWAY_API_KEY": "k"}, True),
        ({"base_url": "http://localhost:11434/v1"}, {}, True),
        ({"base_url": "http://[::1]:11434/v1"}, {}, True),
        ({"base_url": "http://192.168.1.20:11434/v1"}, {}, False),
    ],
)
def test_custom_provider_that_cannot_start_is_not_listed(tmp_path, extra, env, listed):
    entry = {
        "name": "mygateway",
        "base_url": "https://gateway.example/v1",
        "default_model": "m",
        **extra,
    }
    cfg = Config(user=UserConfig(providers=[ProviderConfig(**entry)]))
    with (
        patch.object(cfg, "get_env", side_effect=env.get),
        patch("gptme.credentials.list_stored_credentials", return_value=[]),
        patch("gptme.credentials.get_credentials_dir", return_value=tmp_path),
        patch("gptme.llm.Path.home", return_value=tmp_path),
        patch("gptme.llm.get_plugin_api_keys", return_value={}),
    ):
        available = list_available_providers(cfg)

    assert available == ([("mygateway", "config")] if listed else [])


def test_is_context_length_error_recognizes_ollama_400():
    import httpx2
    import openai

    resp = httpx2.Response(
        400,
        request=httpx2.Request("POST", "http://127.0.0.1:11434/v1/chat/completions"),
    )
    err = openai.BadRequestError(
        "Error code: 400 - the prompt is longer than the context length currently available to the model",
        response=resp,
        body={
            "error": {
                "message": "the prompt is longer than the context length currently available to the model"
            }
        },
    )
    mark_llm_reply_origin(err)
    assert is_context_length_error(err) is True


def test_waiting_status_message_for_local_first_turn():
    user_only = [Message("system", "sys"), Message("user", "hi")]
    with_reply = [*user_only, Message("assistant", "hello"), Message("user", "next")]

    assert (
        _waiting_status_message("local/qwen3.5:4b", user_only)
        == "The model is reading gptme's instructions, this happens once..."
    )
    assert _waiting_status_message("local/qwen3.5:4b", with_reply) == "Thinking..."
    assert _waiting_status_message("openai/gpt-4o", user_only) == "Thinking..."


def test_first_start_does_not_ask_which_conversation_to_load(tmp_path, monkeypatch):
    from gptme.cli.main import pick_log

    monkeypatch.setattr("gptme.cli.main.get_logs_dir", lambda: tmp_path)
    monkeypatch.setattr("gptme.logmanager.get_user_conversations", lambda: iter(()))
    # pick is optional, so take the way without it; that one asks with input()
    monkeypatch.setitem(sys.modules, "pick", None)
    with patch("builtins.input", side_effect=AssertionError("asked")):
        assert pick_log().parent == tmp_path


@pytest.mark.parametrize(
    ("base_url", "saved_as", "saved_url", "key"),
    [
        (
            "https://gpu.example/v1",
            "ollama-local-local",
            "http://127.0.0.1:11434/v1",
            None,
        ),
        (
            "http://localhost:11434/v1",
            "ollama",
            "http://localhost:11434/v1",
            "secret",
        ),
    ],
)
def test_saving_a_local_server_keeps_a_key_only_for_the_same_address(
    base_url, saved_as, saved_url, key, monkeypatch
):
    monkeypatch.delenv("GPTME_NO_LOCAL_DISCOVERY", raising=False)
    others = [
        ProviderConfig(name="ollama", base_url=base_url, api_key="secret"),
        ProviderConfig(name="ollama-local", base_url="https://b.example/v1"),
    ]
    cfg = Config(user=UserConfig(providers=others))
    (result,) = discover_local_providers(
        candidates=[_ollama_result().candidate],
        configured=cfg.user.providers,
        fetch=lambda url, timeout: (200, b'{"data": [{"id": "m"}]}'),
    )
    with (
        patch("gptme.config.get_config", return_value=cfg),
        patch("gptme.config.save_provider_config") as save,
    ):
        assert save_discovered_provider(result, "m") == f"{saved_as}/m"

    saved = save.call_args.args[0]
    assert (saved.name, saved.api_key) == (saved_as, key)
    assert saved.base_url == saved_url
