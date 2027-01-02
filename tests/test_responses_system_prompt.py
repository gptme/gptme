"""The system prompt is the first ``input`` item of a Responses API request."""

import pytest

from gptme.llm import llm_openai_subscription
from gptme.llm.openai_responses import _messages_to_responses_input, with_instructions
from gptme.message import Message


def test_earlier_request_is_a_prefix_of_the_next_one():
    """Only an unchanged start of ``input`` is read from the prompt cache."""
    first = [Message("system", "You are concise."), Message("user", "hello")]
    later = [
        *first,
        Message("assistant", "Hi."),
        Message("system", "The time is now 12:00."),
        Message("user", "bye"),
    ]
    bodies = []
    for messages in (first, later):
        instructions, items = _messages_to_responses_input(messages)
        bodies.append(
            llm_openai_subscription._transform_to_codex_request(
                items, "gpt-6.3-astra", instructions=instructions
            )
        )

    # GPT-6.2 and newer never cache what is in this field.
    assert all("instructions" not in body for body in bodies)
    sent, next_sent = (body["input"] for body in bodies)
    assert sent[0] == {"role": "developer", "content": "You are concise."}
    assert next_sent[: len(sent)] == sent


@pytest.mark.parametrize("items", [[], [{"role": "user", "content": "hello"}]])
def test_no_system_prompt_adds_no_item(items):
    assert with_instructions(items, None) == items


def test_transform_keeps_instructions_under_codex_char_cap():
    text = "You are concise."
    body = llm_openai_subscription._transform_to_codex_request(
        [], "gpt-5.6-sol", instructions=text
    )
    assert body["input"][0]["content"] == text


def test_transform_marks_fallback_truncation_boundary(monkeypatch):
    """Fallback truncation must not concatenate unrelated text fragments."""
    monkeypatch.setattr(llm_openai_subscription, "CODEX_INSTRUCTIONS_MAX_CHARS", 24)
    text = "AAAAAA\n\nBBBBBB\n\nCCCCCC\n\nDDDDDD"
    marker = "<cut>"
    monkeypatch.setattr(
        llm_openai_subscription, "CODEX_INSTRUCTIONS_TRUNCATION_MARKER", marker
    )

    body = llm_openai_subscription._transform_to_codex_request(
        [], "gpt-5.6-sol", instructions=text
    )

    assert len(body["input"][0]["content"]) == 24
    assert marker in body["input"][0]["content"]
    assert body["input"][0]["content"].startswith(text[:9])
    assert body["input"][0]["content"].endswith(text[-10:])
