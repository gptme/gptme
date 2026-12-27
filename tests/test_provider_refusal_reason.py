"""A refused request shows the provider's reason, not just "Error code: 400"."""

import logging
from typing import Any

import httpx2
import openai
import pytest

from gptme.cli.fatal_error import _format_fatal_error
from gptme.llm import mark_llm_reply_origin, recovery


def _refusal(status: int, **response: Any) -> openai.APIStatusError:
    """The error the installed SDK raises for this HTTP response."""
    client = openai.OpenAI(
        api_key="sk-x",
        base_url="http://provider.test/v1",
        max_retries=0,
        http_client=httpx2.Client(
            transport=httpx2.MockTransport(
                lambda request: httpx2.Response(status, **response)
            )
        ),
    )
    with pytest.raises(openai.APIStatusError) as exc:
        client.chat.completions.create(
            model="m", messages=[{"role": "user", "content": "hi"}]
        )
    return exc.value


@pytest.mark.parametrize(
    ("body", "reason"),
    [
        # Gemini wraps its error in a list
        (
            [{"error": {"code": 400, "message": "Please pass a valid API key"}}],
            "Please pass a valid API key",
        ),
        ({"error": "No models loaded."}, "No models loaded."),
        ({"detail": "Model not found"}, "Model not found"),
        ({"detail": [{"loc": ["body"], "msg": "Field required"}]}, "Field required"),
        # Already in the SDK's text: must not appear twice
        ({"error": {"message": "Invalid API Key"}}, "Invalid API Key"),
    ],
)
def test_reason_is_shown_whatever_the_body_looks_like(body: Any, reason: str) -> None:
    error = _refusal(400, json=body)
    mark_llm_reply_origin(error)
    mark_llm_reply_origin(error)  # nested handlers tag the same error again
    assert _format_fatal_error(error) == f"Error code: 400 - {reason}"
    assert error.message == str(error)


def test_plain_text_is_shown_and_shortened() -> None:
    error = _refusal(400, text="upstream\n  refused " + "x" * 1000)
    mark_llm_reply_origin(error)
    assert str(error).startswith("Error code: 400 - upstream refused xxx")
    assert len(str(error)) < 450


@pytest.mark.parametrize(
    "response", [{"text": "<html><h1>502</h1></html>"}, {"json": {}}, {"text": ""}]
)
def test_body_without_a_reason_keeps_the_status(response: dict[str, Any]) -> None:
    error = _refusal(502, **response)
    mark_llm_reply_origin(error)
    assert str(error) == "Error code: 502"


def test_retry_says_why_it_waits(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setattr(recovery, "backoff_wait", lambda *args: False)
    error = _refusal(
        429, json={"error": {"message": "Limit 50 per day. Try again in 7m12s."}}
    )
    mark_llm_reply_origin(error)
    replies = iter([error])

    def generate() -> str:
        for failure in replies:
            raise failure
        return "answer"

    with caplog.at_level(logging.WARNING, logger="gptme.llm.recovery"):
        assert recovery.recover_generation(generate) == "answer"
    assert "Error code: 429 - Limit 50 per day. Try again in 7m12s." in caplog.text
