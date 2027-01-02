"""A model gets its own reasoning back between tool calls (ChatGPT subscription)."""

import hashlib
import json
import logging
from contextlib import nullcontext
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import patch

import pytest
import requests

from gptme.llm import llm_openai, responses_reasoning
from gptme.llm import llm_openai_subscription as subscription
from gptme.llm.llm_openai_subscription import SubscriptionAuth
from gptme.llm.models import ModelMeta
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
def tools(monkeypatch):
    monkeypatch.delenv("GPTME_OPENAI_RESPONSES_API", raising=False)
    monkeypatch.delenv("GPTME_THINKING_EFFORT", raising=False)
    responses_reasoning._by_call.clear()
    init_tools(allowlist=["save"])
    yield
    responses_reasoning._by_call.clear()


def ask(messages, *responses, model="gpt-6.1-sol", account="acc"):
    """Send ``messages``; return the reply and the ``input`` of every request."""
    sent: list[list[dict[str, Any]]] = []
    replies = iter(responses)

    def post(*args, **kwargs):
        system_prompt, *conversation = json.loads(json.dumps(kwargs["json"]))["input"]
        assert system_prompt["role"] == "developer"
        sent.append(conversation)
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


# --- Plain OpenAI API route (llm_openai.py) ---


class FakeBadRequestError(Exception):
    def __init__(self, message: str, body: dict[str, Any] | None = None):
        super().__init__(message)
        self.status_code = 400
        self.body = body


def _openai_model_meta(
    model: str = "gpt-5.4",
    *,
    supports_reasoning: bool = True,
    supports_responses_api: bool = True,
) -> ModelMeta:
    return ModelMeta(
        provider="openai",
        model=model,
        context=128000,
        supports_reasoning=supports_reasoning,
        supports_responses_api=supports_responses_api,
    )


def _fake_openai_client(
    responses_iter,
    *,
    base_url: str = llm_openai.OPENAI_DEFAULT_BASE_URL,
):
    sent: list[dict[str, Any]] = []

    def create(**kwargs: Any):
        sent.append(json.loads(json.dumps(kwargs)))
        nxt = next(responses_iter)
        if isinstance(nxt, Exception):
            raise nxt
        return nxt

    class _FakeClient:
        def __init__(self) -> None:
            self.base_url = base_url
            self.responses = SimpleNamespace(create=create)

    return _FakeClient(), sent


def test_openai_stream_replays_encrypted_reasoning_and_retries(caplog):
    # SDK-style attribute objects (not just dicts) in the stream.
    sdk_reasoning = SimpleNamespace(
        type="response.output_item.done",
        item=SimpleNamespace(
            type="reasoning",
            summary=[SimpleNamespace(type="summary_text", text="Thinking.")],
            encrypted_content="ENC_1",
        ),
    )
    first_stream = [sdk_reasoning, *call("call_1"), *END]
    second_stream = END
    bad_req = FakeBadRequestError(
        "invalid_encrypted_content",
        body={"error": {"code": "invalid_encrypted_content"}},
    )
    client, sent = _fake_openai_client(iter([first_stream, bad_req, second_stream]))
    meta = _openai_model_meta()

    save_tool = get_tool("save")
    assert save_tool is not None
    with (
        patch.object(llm_openai, "get_client", return_value=client),
        patch("gptme.llm.models.get_model", return_value=meta),
        patch("gptme.llm.get_provider_from_model", return_value="openai"),
    ):
        reply = "".join(
            llm_openai._stream_responses(
                [Message("user", "Save a file.")],
                "openai/gpt-5.4",
                tools=[save_tool],
                model_meta=meta,
            )
        )
        assert sent[0]["include"] == ["reasoning.encrypted_content"]

        with caplog.at_level(logging.WARNING):
            "".join(
                llm_openai._stream_responses(
                    after(reply, "call_1"),
                    "openai/gpt-5.4",
                    tools=[save_tool],
                    model_meta=meta,
                )
            )

    assert kinds(sent[1]["input"]) == [
        "user",
        "ENC_1",
        "function_call",
        "function_call_output",
    ]
    assert "ENC_1" not in kinds(sent[2]["input"])
    assert "retrying without it" in caplog.text


def test_openai_non_stream_replays_encrypted_reasoning_and_retries(caplog):
    first_resp = SimpleNamespace(
        status="completed",
        incomplete_details=None,
        usage=None,
        output=[
            SimpleNamespace(
                type="reasoning",
                summary=[SimpleNamespace(type="summary_text", text="Plan.")],
                encrypted_content="ENC_NS",
            ),
            SimpleNamespace(
                type="function_call",
                id="fc_1",
                call_id="call_ns",
                name="save",
                arguments=json.dumps({"path": "a.txt", "content": "a"}),
            ),
        ],
    )
    second_resp = SimpleNamespace(
        status="completed",
        incomplete_details=None,
        usage=None,
        output=[
            SimpleNamespace(
                type="message",
                content=[SimpleNamespace(type="output_text", text="Done.")],
            )
        ],
    )
    bad_req = FakeBadRequestError(
        "invalid_encrypted_content",
        body={"error": {"code": "invalid_encrypted_content"}},
    )
    client, sent = _fake_openai_client(iter([first_resp, bad_req, second_resp]))
    meta = _openai_model_meta()

    with (
        patch.object(llm_openai, "get_client", return_value=client),
        patch("gptme.llm.models.get_model", return_value=meta),
        patch("gptme.llm.get_provider_from_model", return_value="openai"),
    ):
        reply, _ = llm_openai.chat(
            [Message("user", "Save a file.")],
            "openai/gpt-5.4",
            tools=[get_tool("save")],
        )
        assert sent[0]["include"] == ["reasoning.encrypted_content"]

        with caplog.at_level(logging.WARNING):
            reply2, _ = llm_openai.chat(
                after(reply, "call_ns"),
                "openai/gpt-5.4",
                tools=[get_tool("save")],
            )

    assert reply2 == "Done."
    assert kinds(sent[1]["input"]) == [
        "user",
        "assistant",
        "ENC_NS",
        "function_call",
        "function_call_output",
    ]
    assert sent[1]["input"][2]["summary"] == [{"type": "summary_text", "text": "Plan."}]
    assert "ENC_NS" not in kinds(sent[2]["input"])
    assert "retrying without it" in caplog.text


def test_openai_compatible_base_url_omits_include():
    client, sent = _fake_openai_client(
        iter([END]),
        base_url="https://my-azure.openai.azure.com/openai/v1",
    )
    meta = _openai_model_meta()

    save_tool = get_tool("save")
    assert save_tool is not None
    with (
        patch.object(llm_openai, "get_client", return_value=client),
        patch("gptme.llm.models.get_model", return_value=meta),
        patch("gptme.llm.get_provider_from_model", return_value="openai"),
    ):
        "".join(
            llm_openai._stream_responses(
                [Message("user", "Hi")],
                "openai/gpt-5.4",
                tools=[save_tool],
                model_meta=meta,
            )
        )

    assert "include" not in sent[0]


def test_openai_reasoning_scope_separates_provider_base_url_and_model():
    c1 = cast(Any, SimpleNamespace(base_url="https://api.openai.com/v1"))
    c2 = cast(Any, SimpleNamespace(base_url="https://other.example.com/v1"))
    s1 = llm_openai._responses_reasoning_scope("openai", c1, "gpt-5.4")
    s2 = llm_openai._responses_reasoning_scope("openai", c2, "gpt-5.4")
    s3 = llm_openai._responses_reasoning_scope("azure", c1, "gpt-5.4")
    s4 = llm_openai._responses_reasoning_scope("openai", c1, "gpt-5.3")
    assert len({s1, s2, s3, s4}) == 4


def test_openai_reasoning_scope_separates_api_keys():
    # A new key (`/account`) is another organization: it cannot open the old
    # key's items, so it must not be sent them.
    a = cast(Any, SimpleNamespace(base_url="https://api.openai.com/v1", api_key="k1"))
    b = cast(Any, SimpleNamespace(base_url="https://api.openai.com/v1", api_key="k2"))
    sa = llm_openai._responses_reasoning_scope("openai", a, "gpt-5.4")
    sb = llm_openai._responses_reasoning_scope("openai", b, "gpt-5.4")
    assert sa != sb
    assert "k1" not in sa
    # Keep the complete credential digest in the private cache scope.
    assert (
        sa
        == f"openai:https://api.openai.com/v1:{hashlib.sha256(b'k1').hexdigest()}:gpt-5.4"
    )


def _tool_step_responses():
    first = SimpleNamespace(
        status="completed",
        incomplete_details=None,
        usage=None,
        output=[
            SimpleNamespace(
                type="reasoning", summary=[], encrypted_content="ENC_BUDGET"
            ),
            SimpleNamespace(
                type="function_call",
                id="fc_1",
                call_id="call_budget",
                name="save",
                arguments=json.dumps({"path": "a.txt", "content": "a"}),
            ),
        ],
    )
    refused = FakeBadRequestError(
        "invalid_encrypted_content",
        body={"error": {"code": "invalid_encrypted_content"}},
    )
    return first, refused


def _run_tool_step(client, meta):
    with (
        patch.object(llm_openai, "get_client", return_value=client),
        patch("gptme.llm.models.get_model", return_value=meta),
        patch("gptme.llm.get_provider_from_model", return_value="openai"),
    ):
        reply, _ = llm_openai.chat(
            [Message("user", "Save a file.")],
            "openai/gpt-5.4",
            tools=[get_tool("save")],
        )
        return llm_openai.chat(
            after(reply, "call_budget"), "openai/gpt-5.4", tools=[get_tool("save")]
        )


def test_resend_without_reasoning_is_counted_against_the_recovery_budget():
    first, refused = _tool_step_responses()
    done = SimpleNamespace(
        status="completed",
        incomplete_details=None,
        usage=None,
        output=[
            SimpleNamespace(
                type="message",
                content=[SimpleNamespace(type="output_text", text="Done.")],
            )
        ],
    )
    client, sent = _fake_openai_client(iter([first, refused, done]))
    with patch("gptme.llm.recovery.reserve_recovery_request") as reserve:
        _run_tool_step(client, _openai_model_meta())
    # First call, then the refused request, then its resend.
    assert len(sent) == 3
    assert reserve.call_count == 3


def test_resend_without_reasoning_is_refused_when_no_request_is_left():
    first, refused = _tool_step_responses()
    client, sent = _fake_openai_client(iter([first, refused]))
    with (
        patch.object(llm_openai, "request_budget_exhausted", return_value=True),
        pytest.raises(FakeBadRequestError),
    ):
        _run_tool_step(client, _openai_model_meta())
    assert len(sent) == 2


def test_resend_without_reasoning_is_aborted_by_stop():
    first, refused = _tool_step_responses()
    client, sent = _fake_openai_client(iter([first, refused]))

    class Stopped(Exception):
        pass

    def gate() -> None:
        raise Stopped

    with (
        patch("gptme.llm.recovery.check_generation_gate", side_effect=gate),
        pytest.raises(Stopped),
    ):
        _run_tool_step(client, _openai_model_meta())
    assert len(sent) == 2


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("exhaustion", ["deadline", "requests"])
def test_resend_preserves_backend_error_if_reservation_loses_allowance(
    stream, exhaustion
):
    from gptme.llm.recovery import generation_gate, recovery_scope

    first, refused = _tool_step_responses()
    initial = [reasoning("ENC_BUDGET"), *call("call_budget"), *END] if stream else first
    client, sent = _fake_openai_client(iter([initial, refused]))
    meta = _openai_model_meta()
    save_tool = get_tool("save")
    assert save_tool is not None

    def generate(messages):
        if stream:
            return "".join(
                llm_openai._stream_responses(
                    messages,
                    "openai/gpt-5.4",
                    tools=[save_tool],
                    model_meta=meta,
                )
            )
        return llm_openai.chat(messages, "openai/gpt-5.4", tools=[save_tool])[0]

    with (
        patch.object(llm_openai, "get_client", return_value=client),
        patch.object(llm_openai, "bounded_client", return_value=nullcontext(client)),
        patch("gptme.llm.models.get_model", return_value=meta),
        patch("gptme.llm.get_provider_from_model", return_value="openai"),
    ):
        reply = generate([Message("user", "Save a file.")])
        with recovery_scope() as budget:
            budget.max_attempts = 2

            def expire_allowance():
                # The gate runs after the advisory availability check, before
                # the authoritative reservation. No real retry may be sent.
                if exhaustion == "deadline":
                    budget.deadline = 0
                else:
                    budget.requests = budget.max_attempts

            with (
                generation_gate(expire_allowance),
                pytest.raises(FakeBadRequestError) as error,
            ):
                generate(after(reply, "call_budget"))
            assert error.value is refused
    assert len(sent) == 2
    assert "ENC_BUDGET" in kinds(sent[1]["input"])


@pytest.mark.parametrize("stream", [False, True])
def test_plain_openai_refusal_without_replayed_reasoning_is_not_resent(stream):
    _, refused = _tool_step_responses()
    client, sent = _fake_openai_client(iter([refused]))
    meta = _openai_model_meta()
    save_tool = get_tool("save")
    assert save_tool is not None
    with (
        patch.object(llm_openai, "get_client", return_value=client),
        patch("gptme.llm.models.get_model", return_value=meta),
        patch("gptme.llm.get_provider_from_model", return_value="openai"),
        pytest.raises(FakeBadRequestError) as error,
    ):
        messages = [Message("user", "Save a file.")]
        if stream:
            list(
                llm_openai._stream_responses(
                    messages, "openai/gpt-5.4", tools=[save_tool], model_meta=meta
                )
            )
        else:
            llm_openai.chat(messages, "openai/gpt-5.4", tools=[save_tool])
    assert error.value is refused
    assert len(sent) == 1
    assert "reasoning" not in kinds(sent[0]["input"])
