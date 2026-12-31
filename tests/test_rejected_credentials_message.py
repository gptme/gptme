"""A rejected key or sign-in says which one it was and how to replace it."""

import json
import time
from pathlib import Path
from types import SimpleNamespace

import anthropic
import httpx2
import openai
import pytest
import requests

from gptme import llm
from gptme.cli.fatal_error import (
    _classify_fatal_error,
    _format_fatal_error,
    _is_users_to_fix,
)
from gptme.config import (
    ChatConfig,
    Config,
    ProjectConfig,
    ProviderConfig,
    set_config,
)
from gptme.credentials import set_stored_api_key
from gptme.llm import (
    PROVIDER_API_KEYS,
    llm_anthropic,
    llm_gptme,
    llm_openai,
    mark_llm_reply_origin,
)
from gptme.llm.credential_errors import (
    _env_key_source,
    describe_provider_failure,
    tag_provider,
)
from gptme.llm.sent_keys import sent_keys
from gptme.message import Message

SECRET = "sk-very-secret"


@pytest.fixture(autouse=True)
def _no_keys(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """No credential of the developer's own may decide what the message says."""
    for name in (
        *PROVIDER_API_KEYS.values(),
        "LLM_PROXY_API_KEY",
        "LLM_PROXY_URL",
        "GPTME_CLOUD_API_KEY",
        "CLOUD_API_KEY",
    ):
        monkeypatch.delenv(name, raising=False)
        monkeypatch.delenv(f"GPTME_{name}", raising=False)
    monkeypatch.setattr("gptme.credentials.get_credentials_dir", lambda: tmp_path)
    set_config(Config())


def _anthropic_401() -> anthropic.AuthenticationError:
    body = {
        "type": "error",
        "error": {"type": "authentication_error", "message": "invalid x-api-key"},
    }
    return anthropic.AuthenticationError(
        f"Error code: 401 - {body}",
        response=httpx2.Response(
            401, request=httpx2.Request("POST", "https://api.anthropic.com/v1/messages")
        ),
        body=body,
    )


def _openai_401(status: int = 401) -> openai.APIStatusError:
    body = {"message": "Incorrect API key provided.", "code": "invalid_api_key"}
    return openai.APIStatusError(
        f"Error code: {status} - {body['message']}",
        response=httpx2.Response(
            status, request=httpx2.Request("POST", "https://example.com/v1")
        ),
        body=body,
    )


def _message(
    monkeypatch: pytest.MonkeyPatch, model: str, error: Exception
) -> tuple[str, Exception]:
    """What the user reads when the provider call inside ``reply()`` raises."""

    def fail(*args, **kwargs):
        mark_llm_reply_origin(error)  # as the real provider call does
        raise error

    monkeypatch.setattr(llm, "_reply_after_hooks", fail)
    with pytest.raises(type(error)) as exc:
        llm.reply([Message("user", "hi")], model, stream=False)
    return _format_fatal_error(exc.value), exc.value


def test_key_from_the_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", SECRET)
    text, error = _message(monkeypatch, "anthropic/claude-sonnet-5-5", _anthropic_401())
    assert text == (
        "anthropic rejected the API key (401: invalid x-api-key).\n"
        "The key comes from the ANTHROPIC_API_KEY environment variable. "
        "Set a working key there and restart gptme. "
        "Get one at https://console.anthropic.com/settings/keys"
    )
    # Scripts depend on the exit code, so the wording must not change it.
    assert _classify_fatal_error(error) == ("auth_error", 76)


def test_key_page_is_not_linked_twice(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", SECRET)
    page = "https://platform.openai.com/account/api-keys"
    error = _openai_401()
    error.body = {"message": f"Incorrect API key provided. Find yours at {page}."}
    text, _ = _message(monkeypatch, "openai/gpt-5", error)
    assert text.count(page) == 1


def test_prefixed_variable_wins(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "sk-good")
    monkeypatch.setenv("GPTME_OPENAI_API_KEY", SECRET)
    text, _ = _message(monkeypatch, "openai/gpt-5", _openai_401())
    assert "the GPTME_OPENAI_API_KEY environment variable" in text


def test_key_from_config(monkeypatch: pytest.MonkeyPatch) -> None:
    config = Config()
    config.user.env["GROQ_API_KEY"] = SECRET
    set_config(config)
    # Groq goes through the OpenAI SDK, but its key is the one to replace.
    text, _ = _message(monkeypatch, "groq/llama-3.3-70b-versatile", _openai_401())
    assert text.startswith("groq rejected the API key (401: Incorrect API key")
    assert "GROQ_API_KEY in your gptme config" in text
    assert "OPENAI_API_KEY" not in text
    assert SECRET not in text


def test_key_from_the_project_not_the_user_config() -> None:
    """The project's value wins, so editing the user config would not help."""
    config = Config(project=ProjectConfig(env={"GROQ_API_KEY": SECRET}))
    config.user.env["GROQ_API_KEY"] = "sk-good"
    source = _env_key_source(config, "GROQ_API_KEY")
    assert source == "GROQ_API_KEY in this project's gptme.toml"

    config.chat = ChatConfig(env={"GROQ_API_KEY": SECRET})
    source = _env_key_source(config, "GROQ_API_KEY")
    assert source == "GROQ_API_KEY in this conversation's config"


@pytest.mark.parametrize(
    ("settings", "env_var", "advice"),
    [
        ({"api_key_env": "COMPANY_TOKEN"}, "COMPANY_TOKEN", None),
        ({}, "MY_LLM_API_KEY", None),
        (
            {"api_key": SECRET},
            None,
            "The key is the api_key of provider my-llm in your gptme config.",
        ),
        ({}, None, "No key is set. Put the server's key in MY_LLM_API_KEY"),
    ],
)
def test_custom_provider_key(
    monkeypatch: pytest.MonkeyPatch,
    settings: dict,
    env_var: str | None,
    advice: str | None,
) -> None:
    monkeypatch.delenv("MY_LLM_API_KEY", raising=False)
    if env_var:
        monkeypatch.setenv(env_var, SECRET)
        advice = f"The key comes from the {env_var} environment variable."
    config = Config()
    config.user.providers = [
        ProviderConfig(name="my-llm", base_url="http://llm.example/v1", **settings)
    ]
    set_config(config)
    text, _ = _message(monkeypatch, "my-llm/m", _openai_401())
    assert advice
    assert advice in text
    assert SECRET not in text


def test_local_provider_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("OPENAI_API_BASE", raising=False)
    monkeypatch.setenv("OPENAI_BASE_URL", "http://llm.example/v1")
    text, _ = _message(monkeypatch, "local/m", _openai_401())
    assert "No key is set. Put the server's key in OPENAI_API_KEY" in text
    monkeypatch.setenv("OPENAI_API_KEY", SECRET)
    text, _ = _message(monkeypatch, "local/m", _openai_401())
    assert "the OPENAI_API_KEY environment variable" in text


@pytest.mark.parametrize("own_key", [None, SECRET])
def test_local_provider_without_address_names_the_address(
    monkeypatch: pytest.MonkeyPatch, own_key: str | None
) -> None:
    """Without an address gptme sends a placeholder, not OPENAI_API_KEY."""
    for name in ("OPENAI_BASE_URL", "OPENAI_API_BASE"):
        monkeypatch.delenv(name, raising=False)
        monkeypatch.delenv(f"GPTME_{name}", raising=False)
    if own_key:
        monkeypatch.setenv("OPENAI_API_KEY", own_key)
    text, _ = _message(monkeypatch, "local/m", _openai_401())
    assert "placeholder key 'ollama' to http://127.0.0.1:11434/v1" in text
    assert "Set OPENAI_BASE_URL" in text
    assert "The key comes from" not in text
    assert "No key is set" not in text
    assert SECRET not in text


def test_stored_key(monkeypatch: pytest.MonkeyPatch) -> None:
    set_stored_api_key("openai", SECRET)
    text, _ = _message(monkeypatch, "openai/gpt-5", _openai_401())
    assert "The key comes from credentials.toml." in text
    assert SECRET not in text


@pytest.mark.parametrize("provider", ["openai", "openrouter", "requesty", "gptme"])
def test_proxy_key_replaces_the_provider_key(
    monkeypatch: pytest.MonkeyPatch, provider: str
) -> None:
    own = "GPTME_CLOUD_API_KEY" if provider == "gptme" else PROVIDER_API_KEYS[provider]
    monkeypatch.setenv(own, "sk-good")
    monkeypatch.setenv("LLM_PROXY_API_KEY", SECRET)
    monkeypatch.setenv("LLM_PROXY_URL", "https://proxy.example.com/v1")
    text, _ = _message(monkeypatch, f"{provider}/m", _openai_401())
    assert "the LLM_PROXY_API_KEY environment variable" in text
    assert own not in text
    assert "Get one at" not in text


def test_gptme_cloud_key_is_not_a_sign_in(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GPTME_CLOUD_API_KEY", SECRET)
    monkeypatch.setattr("gptme.llm.llm_gptme._load_token", lambda **_: None)
    text, _ = _message(monkeypatch, "gptme/m", _openai_401())
    assert "the GPTME_CLOUD_API_KEY environment variable" in text
    assert "gptme-auth" not in text


def test_gptme_cloud_key_from_the_bare_variable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # ``Config.get_env`` reads CLOUD_API_KEY for the GPTME_-prefixed name.
    monkeypatch.setenv("CLOUD_API_KEY", SECRET)
    monkeypatch.setattr("gptme.llm.llm_gptme._load_token", lambda **_: None)
    text, _ = _message(monkeypatch, "gptme/m", _openai_401())
    assert "the CLOUD_API_KEY environment variable" in text
    assert "GPTME_GPTME_CLOUD_API_KEY" not in text


def test_gptme_cloud_key_from_config(monkeypatch: pytest.MonkeyPatch) -> None:
    config = Config()
    config.user.env["CLOUD_API_KEY"] = SECRET
    set_config(config)
    monkeypatch.setattr("gptme.llm.llm_gptme._load_token", lambda **_: None)
    text, _ = _message(monkeypatch, "gptme/m", _openai_401())
    assert "CLOUD_API_KEY in your gptme config" in text
    assert "GPTME_CLOUD_API_KEY in your gptme config" not in text


def test_gptme_sign_in(monkeypatch: pytest.MonkeyPatch) -> None:
    # The stored sign-in wins over the variable, so it is what was rejected.
    monkeypatch.setenv("GPTME_CLOUD_API_KEY", SECRET)
    monkeypatch.setattr(
        "gptme.llm.llm_gptme._load_token", lambda **_: {"access_token": "t"}
    )
    text, _ = _message(monkeypatch, "gptme/m", _openai_401())
    assert text.endswith("Sign in again with: gptme-auth login")


def _expired_sign_in(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """A device-flow token file as left by a session that outlived its sign-in."""
    monkeypatch.setattr("gptme.llm.llm_gptme._TOKEN_DIR", tmp_path / "auth")
    path = llm_gptme._get_token_path()
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps({"access_token": "t", "expires_at": time.time() - 3600}))


def test_expired_sign_in_asks_for_a_new_one(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # The client was built with the token at startup, so it was what got rejected.
    _expired_sign_in(monkeypatch, tmp_path)
    text, _ = _message(monkeypatch, "gptme/m", _openai_401())
    assert text.endswith("Sign in again with: gptme-auth login")
    assert "rejected the sign-in" in text


def test_expired_sign_in_beside_a_key_mentions_both(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # Either may have been sent: the token was valid at startup or it was not.
    _expired_sign_in(monkeypatch, tmp_path)
    monkeypatch.setenv("GPTME_CLOUD_API_KEY", SECRET)
    text, _ = _message(monkeypatch, "gptme/m", _openai_401())
    assert "the GPTME_CLOUD_API_KEY environment variable" in text
    assert "If you signed in instead, run: gptme-auth login" in text


def test_claude_on_gptme_cloud_never_uses_the_proxy_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("LLM_PROXY_API_KEY", SECRET)
    monkeypatch.setenv("LLM_PROXY_URL", "https://proxy.example.com/v1")
    monkeypatch.setattr(
        "gptme.llm.llm_gptme._load_token", lambda **_: {"access_token": "t"}
    )
    text, _ = _message(monkeypatch, "gptme/claude", _anthropic_401())
    assert text.endswith("Sign in again with: gptme-auth login")


def test_hook_error_is_not_blamed_on_a_key(monkeypatch: pytest.MonkeyPatch) -> None:
    """A speech hook with its own OpenAI key can fail inside the same call."""
    monkeypatch.setenv("ANTHROPIC_API_KEY", SECRET)
    error = _openai_401()

    def fail(*args, **kwargs):
        raise error

    monkeypatch.setattr(llm, "_reply_after_hooks", fail)
    with pytest.raises(openai.APIStatusError):
        llm.reply([Message("user", "hi")], "anthropic/claude-sonnet-5-5", stream=False)
    assert _format_fatal_error(error) == str(error)


def test_subscription_asks_for_a_new_sign_in(monkeypatch: pytest.MonkeyPatch) -> None:
    response = requests.Response()
    response.status_code = 401
    error = requests.HTTPError("Codex API error 401: token expired", response=response)
    text, _ = _message(monkeypatch, "openai-subscription/gpt-5.5", error)
    assert text == (
        "openai-subscription rejected the sign-in "
        "(401: Codex API error 401: token expired).\n"
        "Sign in again with: gptme-auth openai-subscription"
    )


def test_other_statuses_keep_the_provider_text(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", SECRET)
    error = _openai_401(status=400)
    text, _ = _message(monkeypatch, "openai/gpt-5", error)
    assert text == str(error)


# Status and body as the providers answered a made-up key on 30 December 2026.
_REFUSALS_WITHOUT_401 = [
    (
        "gemini",
        400,
        [
            {
                "error": {
                    "code": 400,
                    "message": "Please pass a valid API key",
                    "status": "INVALID_ARGUMENT",
                }
            }
        ],
    ),
    (
        "gemini",
        400,
        [
            {
                "error": {
                    "code": 400,
                    "message": "Invalid Auth key.",
                    "status": "INVALID_ARGUMENT",
                }
            }
        ],
    ),
    (
        "xai",
        400,
        {
            "code": "invalid-argument",
            "error": "Incorrect API key provided. You can obtain an API key from "
            "https://console.x.ai.",
        },
    ),
    (
        "requesty",
        403,
        {"error": {"origin": "router", "message": "Invalid authorization token"}},
    ),
]


def _answer(status: int, body: object) -> openai.APIStatusError:
    """The error the OpenAI SDK makes of a provider's answer."""
    transport = httpx2.MockTransport(lambda _: httpx2.Response(status, json=body))
    client = openai.OpenAI(
        api_key=SECRET,
        base_url="https://example.com/v1",
        max_retries=0,
        http_client=httpx2.Client(transport=transport),
    )
    with pytest.raises(openai.APIStatusError) as exc:
        client.chat.completions.create(model="m", messages=[])
    return exc.value


@pytest.mark.parametrize(("provider", "status", "body"), _REFUSALS_WITHOUT_401)
def test_a_key_refused_without_a_401(
    monkeypatch: pytest.MonkeyPatch, provider: str, status: int, body: object
) -> None:
    env_var = PROVIDER_API_KEYS[provider]
    monkeypatch.setenv(env_var, SECRET)
    text, error = _message(monkeypatch, f"{provider}/m", _answer(status, body))
    assert text.startswith(f"{provider} rejected the API key ({status}: ")
    assert f"The key comes from the {env_var} environment variable." in text
    assert _is_users_to_fix(error)
    assert _classify_fatal_error(error) == ("auth_error", 76)


@pytest.mark.parametrize(
    ("provider", "status"), [("gemini", 400), ("xai", 400), ("requesty", 403)]
)
def test_the_same_status_for_another_reason_is_not_blamed_on_the_key(
    monkeypatch: pytest.MonkeyPatch, provider: str, status: int
) -> None:
    monkeypatch.setenv(PROVIDER_API_KEYS[provider], SECRET)
    answer = _answer(status, {"error": {"message": "The request is too large"}})
    text, _ = _message(monkeypatch, f"{provider}/m", answer)
    assert text == f"Error code: {status} - The request is too large"


def _401_that_repeats(key: str) -> openai.APIStatusError:
    body = {"message": f"Bad key Bearer {key}"}
    return openai.APIStatusError(
        f"Error code: 401 - {body['message']}",
        response=httpx2.Response(
            401, request=httpx2.Request("POST", "https://example.com/v1")
        ),
        body=body,
    )


@pytest.mark.parametrize("provider", ["openai", "local", "anthropic", "gptme"])
def test_a_key_repeated_by_the_server_is_not_printed(
    monkeypatch: pytest.MonkeyPatch, provider: str
) -> None:
    client = SimpleNamespace(api_key=SECRET)
    if provider == "anthropic":
        monkeypatch.setattr(llm_anthropic, "_anthropic", client)
    elif provider == "gptme":
        monkeypatch.setattr(llm_anthropic, "_anthropic_gptme", client)
    else:
        monkeypatch.setattr(llm_openai, "clients", {provider: client})
    text, _ = _message(monkeypatch, f"{provider}/some-model", _401_that_repeats(SECRET))
    assert SECRET not in text
    assert "(401: Bad key Bearer [REDACTED])" in text


@pytest.mark.parametrize("openai_key", ["abc", "abcdef"])
@pytest.mark.parametrize("echoed_key", ["abc", "abcdef"])
def test_overlapping_gptme_client_keys_are_redacted(
    monkeypatch: pytest.MonkeyPatch, openai_key: str, echoed_key: str
) -> None:
    anthropic_key = "abcdef" if openai_key == "abc" else "abc"
    monkeypatch.setattr(
        llm_openai, "clients", {"gptme": SimpleNamespace(api_key=openai_key)}
    )
    monkeypatch.setattr(
        llm_anthropic, "_anthropic_gptme", SimpleNamespace(api_key=anthropic_key)
    )
    text, _ = _message(monkeypatch, "gptme/some-model", _401_that_repeats(echoed_key))
    assert "(401: Bad key Bearer [REDACTED])" in text


@pytest.mark.parametrize(
    ("key", "kept"),
    [(SECRET, kept) for kept in [1, 2, 3, 4, 10, len(SECRET) - 1]]
    + [("Z9ab", kept) for kept in [1, 2, 3]],
)
def test_a_key_cut_off_with_a_long_answer_is_not_printed(
    monkeypatch: pytest.MonkeyPatch, key: str, kept: int
) -> None:
    client = SimpleNamespace(api_key=key)
    monkeypatch.setattr(llm_openai, "clients", {"openai": client})
    error = _401_that_repeats(key)
    # the text is cut after 399 characters, here within the key
    error.body = {"message": "x" * (398 - kept) + f" {key} and more"}
    text, _ = _message(monkeypatch, "openai/some-model", error)
    assert "x [REDACTED]…)" in text


def test_a_stand_in_key_does_not_change_the_text(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = SimpleNamespace(api_key="ollama")
    monkeypatch.setattr(llm_openai, "clients", {"local": client})
    text, _ = _message(monkeypatch, "local/some-model", _401_that_repeats("ollama"))
    assert "(401: Bad key Bearer ollama)" in text


@pytest.mark.parametrize("key", ["Q", "Z9", "abc", "hunter2"])
def test_a_short_secret_repeated_by_the_server_is_not_printed(
    monkeypatch: pytest.MonkeyPatch, key: str
) -> None:
    # A local/compatible server can accept a secret of any length.
    client = SimpleNamespace(api_key=key)
    monkeypatch.setattr(llm_openai, "clients", {"local": client})
    text, _ = _message(monkeypatch, "local/some-model", _401_that_repeats(key))
    assert key not in text
    assert "(401: Bad key Bearer [REDACTED])" in text


SPACED = "sk-a  b\tc\nd"


def _echoing_401(key: str, *, body_has_reason: bool = True) -> openai.APIStatusError:
    """OpenAI's own wording for a refused key, as a compatible server repeats it."""
    message = f"Incorrect API key provided: {key}. You can find your API key at x."
    body = {"message": message, "code": "invalid_api_key"}
    return openai.APIStatusError(
        f"Error code: 401 - {body}",
        response=httpx2.Response(
            401, request=httpx2.Request("POST", "https://example.com/v1")
        ),
        body=body if body_has_reason else None,
    )


def _install_client(
    monkeypatch: pytest.MonkeyPatch, provider: str, key: str | None
) -> None:
    client = SimpleNamespace(api_key=key) if key else None
    if provider == "anthropic":
        monkeypatch.setattr(llm_anthropic, "_anthropic", client)
    elif provider == "gptme":
        monkeypatch.setattr(llm_anthropic, "_anthropic_gptme", client)
        monkeypatch.setattr(llm_anthropic, "_anthropic_gptme_key", key)
    else:
        monkeypatch.setattr(llm_openai, "clients", {provider: client})


@pytest.mark.parametrize("provider", ["openai", "local", "anthropic", "gptme"])
@pytest.mark.parametrize("body_has_reason", [True, False])
def test_a_key_with_whitespace_repeated_by_the_server_is_not_printed(
    monkeypatch: pytest.MonkeyPatch, provider: str, body_has_reason: bool
) -> None:
    # ``_reason_in_body`` collapses whitespace, and the SDK's own text spells
    # tabs and line breaks the way Python does.
    _install_client(monkeypatch, provider, SPACED)
    error = _echoing_401(SPACED, body_has_reason=body_has_reason)
    text, _ = _message(monkeypatch, f"{provider}/some-model", error)
    assert "[REDACTED]" in text
    for spelling in (SPACED, " ".join(SPACED.split()), repr(SPACED)[1:-1]):
        assert spelling not in text
    assert " ".join(repr(SPACED)[1:-1].split()) not in text


def test_a_json_text_body_with_an_escaped_whitespace_key_is_not_printed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # LM Studio-style plain-text body: JSON as text, collapsed after escaping
    _install_client(monkeypatch, "local", SPACED)
    error = _echoing_401(SPACED)
    error.body = json.dumps({"message": f"Bad key {SPACED}"})
    text, _ = _message(monkeypatch, "local/some-model", error)
    assert "(401: " in text
    assert "sk-a" not in text


@pytest.mark.parametrize("sdk", [openai.OpenAI, anthropic.Anthropic])
@pytest.mark.parametrize("key", ["sk-a'b", "sk-a'b\\c", "sk-a'b  c\td"])
def test_a_key_quoted_inside_the_sdk_message_is_not_printed(
    monkeypatch: pytest.MonkeyPatch, sdk: type, key: str
) -> None:
    # No recognized reason field: the formatter must use the SDK's own text.
    # The double quote elsewhere in the message makes repr escape the apostrophe
    # in the key, even though repr(key) on its own does not escape it.
    body = {"unrecognized": f'Bad key {key}; see "help".'}
    transport = httpx2.MockTransport(lambda request: httpx2.Response(401, json=body))
    with (
        sdk(api_key=key, http_client=httpx2.Client(transport=transport)) as client,
        pytest.raises(
            (openai.AuthenticationError, anthropic.AuthenticationError)
        ) as exc,
    ):
        client.post("/test", cast_to=dict)
    provider = "openai" if sdk is openai.OpenAI else "anthropic"
    _install_client(monkeypatch, provider, key)
    text, error = _message(monkeypatch, f"{provider}/some-model", exc.value)
    assert "sk-a" not in text
    assert "sk-a" not in describe_provider_failure(error)
    if sdk is anthropic.Anthropic:
        assert "[REDACTED]" in text
    # OpenAI 3 omits unknown body fields from its error text altogether.


def _swap_while_in_flight(
    monkeypatch: pytest.MonkeyPatch, provider: str, sent: str, later: str
) -> None:
    """A generation that sends with ``sent``, then the cache is given ``later``."""
    _install_client(monkeypatch, provider, sent)
    if provider == "gptme":
        monkeypatch.setattr(llm_gptme, "get_api_key", lambda config: sent)
        monkeypatch.setattr(
            llm_anthropic, "_anthropic_gptme", SimpleNamespace(api_key=sent)
        )
        monkeypatch.setattr(llm_anthropic, "_anthropic_gptme_key", sent)

    def request(*args, **kwargs):
        # what ``chat``/``stream`` do at the start of a request
        if provider in ("anthropic", "gptme"):
            llm_anthropic._request_client(provider == "gptme")
        else:
            llm_openai.get_client(provider)  # type: ignore[arg-type]
        _install_client(monkeypatch, provider, later)  # ``/account`` replaced it
        error = _echoing_401(sent)
        mark_llm_reply_origin(error)
        raise error

    monkeypatch.setattr(llm, "_reply_after_hooks", request)


@pytest.mark.parametrize("provider", ["openai", "local", "anthropic", "gptme"])
def test_a_key_replaced_while_the_request_was_in_flight_is_not_printed(
    monkeypatch: pytest.MonkeyPatch, provider: str
) -> None:
    sent, later = "sk-sent-key-A", "sk-new-key-B"
    _swap_while_in_flight(monkeypatch, provider, sent, later)
    with pytest.raises(openai.APIStatusError) as exc:
        llm.reply([Message("user", "hi")], f"{provider}/some-model", stream=False)
    shown = _format_fatal_error(exc.value)
    assert sent not in shown
    assert "[REDACTED]" in shown
    # The same text is what the server and the TUI store and show
    assert sent not in describe_provider_failure(exc.value)
    # What we noted is on the object only: it is not part of its text
    assert sent_keys(exc.value) == (sent,)
    assert later not in shown


def test_keys_of_one_generation_do_not_reach_the_next(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _swap_while_in_flight(monkeypatch, "openai", "sk-first", "sk-second")
    with pytest.raises(openai.APIStatusError):
        llm.reply([Message("user", "hi")], "openai/some-model", stream=False)

    def other(*args, **kwargs):
        llm_openai.get_client("openai")  # sends with the second key
        error = _echoing_401("sk-first")
        mark_llm_reply_origin(error)
        raise error

    _install_client(monkeypatch, "openai", "sk-second")
    monkeypatch.setattr(llm, "_reply_after_hooks", other)
    with pytest.raises(openai.APIStatusError) as exc:
        llm.reply([Message("user", "hi")], "openai/some-model", stream=False)
    assert exc.value._gptme_sent_keys == ("sk-second",)  # type: ignore[attr-defined]


def test_an_auxiliary_reply_caught_by_the_outer_generation_keeps_its_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # A GENERATION_PRE hook (the context selector) replies under
    # ``independent_recovery_scope`` inside the main generation, and catches
    # its failure: the error never leaves the outer scope, so the inner one
    # has to tag it.
    from gptme.llm.recovery import independent_recovery_scope, recover_generation

    sent, later = "sk-aux-key-A", "sk-new-key-B"
    _install_client(monkeypatch, "openai", sent)
    caught: list[openai.APIStatusError] = []

    def auxiliary() -> None:
        llm_openai.get_client("openai")
        _install_client(monkeypatch, "openai", later)
        error = _echoing_401(sent)
        mark_llm_reply_origin(error)
        raise error

    def main() -> str:
        with independent_recovery_scope():
            try:
                recover_generation(auxiliary)
            except openai.APIStatusError as error:
                caught.append(error)
        return "ok"

    assert recover_generation(main) == "ok"
    assert sent_keys(caught[0]) == (sent,)
    tag_provider(caught[0], "openai/some-model")  # what ``reply()`` does
    shown = describe_provider_failure(caught[0])
    assert "rejected the API key" in shown
    assert sent not in shown


def test_no_credit_reads_as_a_sentence() -> None:
    reason = "Your credit balance is too low to access the Anthropic API."
    body = {
        "type": "error",
        "error": {"type": "invalid_request_error", "message": reason},
    }
    error = anthropic.BadRequestError(
        f"Error code: 400 - {body}",
        response=httpx2.Response(
            400, request=httpx2.Request("POST", "https://api.anthropic.com/v1/messages")
        ),
        body=body,
    )
    assert _format_fatal_error(error) == f"Error code: 400 - {reason}"


def test_401_from_outside_a_reply_is_not_blamed_on_a_key() -> None:
    error = _openai_401()
    assert _format_fatal_error(error) == str(error)


@pytest.mark.parametrize("status", [400, 401, 403])
@pytest.mark.parametrize("credential", ["API key", "sign-in"])
def test_the_server_log_still_calls_it_an_authentication_failure(credential, status):
    pytest.importorskip("flask", reason="the server extra is not installed")
    from gptme.server.session_step import classify_generation_error

    message = (
        f"openai rejected the {credential} ({status}: nope).\nThe key comes from X."
    )

    assert classify_generation_error(message) == f"Authentication failed — {message}"
