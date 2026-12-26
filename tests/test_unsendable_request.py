"""A key or address that can't be made into a request is named, never quoted."""

import socket

import httpx
import openai
import pytest

from gptme.cli.fatal_error import _log_fatal_error
from gptme.llm import mark_llm_reply_origin
from gptme.llm.credential_errors import describe_provider_failure, tag_provider


@pytest.fixture
def server():
    """A port that accepts connections: headers are only checked once connected."""
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        sock.listen(8)
        yield f"127.0.0.1:{sock.getsockname()[1]}/v1"


def _failure(api_key: str, base_url: str, model: str = "openai/m") -> Exception:
    client = openai.OpenAI(api_key=api_key, base_url=base_url, max_retries=0)
    with pytest.raises((openai.APIConnectionError, UnicodeEncodeError)) as exc:
        client.chat.completions.create(
            model="m", messages=[{"role": "user", "content": "hi"}]
        )
    mark_llm_reply_origin(exc.value)
    tag_provider(exc.value, model)
    return exc.value


@pytest.mark.parametrize(
    ("api_key", "reason"),
    [
        ("sk-secret\n", "has a line break or a space at its end"),
        ("sk-secret ", "has a line break or a space at its end"),
        ("\u201csk-secret\u201d", "such as a curly quote"),
    ],
)
def test_a_key_that_cannot_be_sent_is_named(
    monkeypatch: pytest.MonkeyPatch, server: str, api_key: str, reason: str
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", api_key)

    message = describe_provider_failure(_failure(api_key, f"http://{server}"))

    assert message.startswith("openai: not sent, the API key ")
    assert reason in message
    assert "The key comes from the OPENAI_API_KEY environment variable." in message
    assert "sk-secret" not in message


@pytest.mark.parametrize(
    ("model", "proxy_url", "setting"),
    [
        ("openai/m", "proxy.example.com/v1", "Fix LLM_PROXY_URL and"),
        ("local/m", None, "Fix OPENAI_BASE_URL (or OPENAI_API_BASE) and"),
        # A proxy for other providers has no say over a local server's address
        ("local/m", "http://proxy.example.com", "Fix OPENAI_BASE_URL"),
        ("openai/m", None, "Fix the server address you set and"),
        # gptme.ai ignores a proxy that has no key of its own
        ("gptme/m", "http://proxy.example.com", "Fix the server address you set"),
    ],
)
def test_an_address_without_a_scheme_names_the_setting_behind_it(
    monkeypatch: pytest.MonkeyPatch,
    server: str,
    model: str,
    proxy_url: str | None,
    setting: str,
) -> None:
    monkeypatch.delenv("LLM_PROXY_URL", raising=False)
    monkeypatch.delenv("LLM_PROXY_API_KEY", raising=False)
    if proxy_url:
        monkeypatch.setenv("LLM_PROXY_URL", proxy_url)

    message = describe_provider_failure(_failure("sk-x", server, model))

    assert "the server address must start with http:// or https://" in message
    assert setting in message


def test_an_unrelated_codec_error_is_left_alone() -> None:
    with pytest.raises(UnicodeEncodeError) as exc:
        "\u201c".encode("ascii")
    mark_llm_reply_origin(exc.value)

    assert describe_provider_failure(exc.value) == str(exc.value)


def test_a_bad_address_of_a_tool_is_not_blamed_on_the_provider() -> None:
    with pytest.raises(RuntimeError) as exc:
        try:
            httpx.get("example.com/x")
        except httpx.UnsupportedProtocol as e:
            raise RuntimeError("weather: could not load example.com/x") from e

    message = describe_provider_failure(exc.value)

    assert message == "weather: could not load example.com/x"


def test_the_cli_prints_only_the_reason(
    caplog: pytest.LogCaptureFixture, server: str
) -> None:
    error = _failure("sk-secret\n", f"http://{server}")

    with caplog.at_level("ERROR", logger="gptme.cli.fatal_error"):
        _log_fatal_error(error, verbose=False)

    # A retry warning of the provider lands here too when an earlier test lowered the level.
    messages = [
        r.getMessage() for r in caplog.records if r.name == "gptme.cli.fatal_error"
    ]
    assert len(messages) == 1
    assert messages[0].startswith("openai: not sent")
