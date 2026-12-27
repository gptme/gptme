"""A model gets its own reasoning back between tool calls (ChatGPT subscription)."""

import json
import logging
from typing import Any
from unittest.mock import patch

import pytest
import requests

from gptme.llm import llm_openai_subscription as subscription
from gptme.llm import responses_reasoning
from gptme.llm.llm_openai_subscription import SubscriptionAuth
from gptme.message import Message
from gptme.tools import get_tool, init_tools

REFUSED = json.dumps(
    {
        "error": {
            "code": "invalid_encrypted_content",
            "message": "The encrypted content xxxx could not be verified.",
            "type": "invalid_request_error",
        }
    }
)


class FakeResponse:
    raw = None

    def __init__(self, events=(), status_code=200, text=""):
        self.events, self.status_code, self.text = events, status_code, text
        self.headers: dict[str, str] = {}

    def iter_lines(self):
        for event in self.events:
            yield f"data: {json.dumps(event)}".encode()

    def close(self):
        pass


def done(**item: Any) -> dict[str, Any]:
    return {"type": "response.output_item.done", "item": item}


def reasoning(content: str) -> dict[str, Any]:
    return done(type="reasoning", id="rs_1", summary=[], encrypted_content=content)


def call(call_id: str) -> list[dict[str, Any]]:
    item = {"type": "function_call", "id": "fc_1", "name": "save", "call_id": call_id}
    args = json.dumps({"path": "a.txt", "content": "a"})
    return [
        {"type": "response.output_item.added", "item": item | {"arguments": ""}},
        {
            "type": "response.function_call_arguments.done",
            "item_id": "fc_1",
            "arguments": args,
        },
        done(**item, arguments=args),
    ]


TEXT = [
    {"type": "response.output_item.added", "item": {"type": "message", "id": "m"}},
    {"type": "response.output_text.delta", "delta": "Saving."},
    done(type="message", id="m", role="assistant", content=[]),
]
END = [{"type": "response.done"}]


@pytest.fixture(autouse=True)
def tools():
    responses_reasoning._by_call.clear()
    init_tools(allowlist=["save"])
    yield
    responses_reasoning._by_call.clear()


def ask(messages, *responses, model="gpt-6.1-sol", account="acc"):
    """Send ``messages``; return the reply and the ``input`` of every request."""
    sent: list[list[dict[str, Any]]] = []
    replies = iter(responses)

    def post(*args, **kwargs):
        sent.append(json.loads(json.dumps(kwargs["json"]))["input"])
        return next(replies)

    auth = SubscriptionAuth(
        access_token="t", refresh_token="r", account_id=account, expires_at=9e12
    )
    with (
        patch.object(subscription, "get_auth", return_value=auth),
        patch.object(subscription._http_session, "post", side_effect=post),
    ):
        reply = "".join(subscription.stream(messages, model, tools=[get_tool("save")]))
    return reply, sent


def kinds(items):
    return [
        item.get("encrypted_content") or item.get("type") or item.get("role")
        if item.get("type") != "message"
        else item["role"]
        for item in items
    ]


def after(reply: str, call_id: str) -> list[Message]:
    return [
        Message("user", "Save a file."),
        Message("assistant", reply),
        Message("system", "Saved.", call_id=call_id),
    ]


def test_next_step_gets_the_reasoning_before_its_call():
    reply, _ = ask(
        [Message("user", "Save a file.")],
        FakeResponse([reasoning("R1"), *call("call_1"), *END]),
    )
    _, sent = ask(after(reply, "call_1"), FakeResponse(END))
    assert kinds(sent[0]) == ["user", "R1", "function_call", "function_call_output"]


def test_reasoning_keeps_its_place_around_the_text():
    reply, _ = ask(
        [Message("user", "Save a file.")],
        FakeResponse([reasoning("R1"), *TEXT, reasoning("R2"), *call("call_1"), *END]),
    )
    _, sent = ask(after(reply, "call_1"), FakeResponse(END))
    assert kinds(sent[0]) == [
        "user",
        "R1",
        "assistant",
        "R2",
        "function_call",
        "function_call_output",
    ]


@pytest.mark.parametrize("other", [{"model": "gpt-5.4"}, {"account": "other"}])
def test_other_model_or_account_does_not_get_it(other):
    reply, _ = ask(
        [Message("user", "Save a file.")],
        FakeResponse([reasoning("R1"), *call("call_1"), *END]),
    )
    _, sent = ask(after(reply, "call_1"), FakeResponse(END), **other)
    assert "R1" not in kinds(sent[0])


def test_refused_reasoning_is_dropped_and_the_request_repeated(caplog):
    reply, _ = ask(
        [Message("user", "Save a file.")],
        FakeResponse([reasoning("R1"), *call("call_1"), *END]),
    )
    with caplog.at_level(logging.WARNING):
        _, sent = ask(
            after(reply, "call_1"),
            FakeResponse(status_code=400, text=REFUSED),
            FakeResponse(END),
        )
    assert [("R1" in kinds(items)) for items in sent] == [True, False]
    assert "retrying without it" in caplog.text
    # Forgotten: the next request doesn't run into it again.
    _, sent = ask(after(reply, "call_1"), FakeResponse(END))
    assert "R1" not in kinds(sent[0])


def test_refusal_without_reasoning_is_an_error():
    with pytest.raises(requests.HTTPError):
        ask([Message("user", "Hi")], FakeResponse(status_code=400, text=REFUSED))


def test_reasoning_is_not_in_the_reply_or_its_metadata():
    events = [reasoning("SECRET"), *call("call_1"), *END]
    auth = SubscriptionAuth(
        access_token="t", refresh_token="r", account_id="acc", expires_at=9e12
    )
    with (
        patch.object(subscription, "get_auth", return_value=auth),
        patch.object(
            subscription._http_session, "post", return_value=FakeResponse(events)
        ),
    ):
        reply, meta = subscription.chat_with_metadata(
            [Message("user", "Save a file.")], "gpt-6.1-sol", tools=[get_tool("save")]
        )
    assert "SECRET" not in reply + json.dumps(meta)


def test_memory_is_bounded(monkeypatch):
    monkeypatch.setattr(responses_reasoning, "MAX_CALLS", 3)
    capture = responses_reasoning.ReasoningCapture("s")
    for n in range(5):
        for event in [reasoning(f"R{n}"), *call(f"call_{n}")]:
            capture.feed(event)
    assert [key[1] for key in responses_reasoning._by_call] == [
        "call_2",
        "call_3",
        "call_4",
    ]
