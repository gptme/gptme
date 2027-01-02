"""Anthropic streaming over a mocked SSE transport (real SDK parsing).

- Usage: the stream reports input_tokens / cache_*_input_tokens on
  message_start and usually only ``output_tokens`` on message_delta; omitted
  fields must keep their message_start values.
- Thinking: a clamped budget must not drop below the 1024 API minimum.
- A tool_use block with ``input: {}`` streams no argument JSON; the emitted
  call must still parse as a tool call.
"""

import json
from copy import deepcopy
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, cast

import anthropic
import httpx2 as httpx
import pytest

from gptme import llm
from gptme.llm import llm_anthropic
from gptme.message import Message
from gptme.tools import get_tool_format, init_tools, set_tool_format
from gptme.tools.base import ToolUse

if TYPE_CHECKING:
    from collections.abc import Generator


def _sse(events):
    return "".join(
        f"event: {ev['type']}\ndata: {json.dumps(ev)}\n\n" for ev in events
    ).encode()


EVENTS = [
    {
        "type": "message_start",
        "message": {
            "id": "msg_1",
            "type": "message",
            "role": "assistant",
            "model": "claude-sonnet-4-6",
            "content": [],
            "stop_reason": None,
            "stop_sequence": None,
            "usage": {
                "input_tokens": 1200,
                "cache_creation_input_tokens": 200,
                "cache_read_input_tokens": 5000,
                "output_tokens": 1,
            },
        },
    },
    {
        "type": "content_block_start",
        "index": 0,
        "content_block": {"type": "text", "text": ""},
    },
    {
        "type": "content_block_delta",
        "index": 0,
        "delta": {"type": "text_delta", "text": "Hello"},
    },
    {"type": "content_block_stop", "index": 0},
    {
        "type": "message_delta",
        "delta": {"stop_reason": "end_turn", "stop_sequence": None},
        # Exactly the documented shape: only output_tokens.
        "usage": {"output_tokens": 15},
    },
    {"type": "message_stop"},
]


def test_stream_metadata_keeps_message_start_input_tokens(monkeypatch):
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            content=_sse(EVENTS),
        )

    client = anthropic.Anthropic(
        api_key="sk-test",
        http_client=httpx.Client(transport=httpx.MockTransport(handler)),
        max_retries=0,
    )
    monkeypatch.setattr(llm_anthropic, "_anthropic", client)

    gen = llm_anthropic.stream(
        [Message("system", "sys"), Message("user", "hi")],
        "claude-sonnet-4-6",
        None,
    )
    parts = []
    while True:
        try:
            parts.append(next(gen))
        except StopIteration as exc:
            metadata = exc.value
            break

    assert "".join(parts) == "Hello"
    assert metadata is not None
    usage = metadata["usage"]
    assert usage["output_tokens"] == 15
    # Input/cache counts from message_start must not be lost.
    assert usage == {
        "input_tokens": 1200,
        "output_tokens": 15,
        "cache_read_tokens": 5000,
        "cache_creation_tokens": 200,
    }


def _text_block(index, text):
    return [
        {
            "type": "content_block_start",
            "index": index,
            "content_block": {"type": "text", "text": ""},
        },
        {
            "type": "content_block_delta",
            "index": index,
            "delta": {"type": "text_delta", "text": text},
        },
        {"type": "content_block_stop", "index": index},
    ]


def test_native_web_search_query_stays_out_of_the_reply(monkeypatch, caplog):
    """Anthropic runs the search itself; its arguments are not reply text."""
    search = [
        {
            "type": "content_block_start",
            "index": 1,
            "content_block": {
                "type": "server_tool_use",
                "id": "srvtoolu_1",
                "name": "web_search",
                "input": {},
            },
        },
        *(
            {
                "type": "content_block_delta",
                "index": 1,
                "delta": {"type": "input_json_delta", "partial_json": part},
            }
            for part in ('{"query": "gptme', ' news"}')
        ),
        {"type": "content_block_stop", "index": 1},
        {
            "type": "content_block_start",
            "index": 2,
            "content_block": {
                "type": "web_search_tool_result",
                "tool_use_id": "srvtoolu_1",
                "content": [
                    {
                        "type": "web_search_result",
                        "url": "https://example.com",
                        "title": "T",
                        "encrypted_content": "ENC",
                        "page_age": None,
                    }
                ],
            },
        },
        {"type": "content_block_stop", "index": 2},
    ]
    events = [
        EVENTS[0],
        *_text_block(0, "Let me search. "),
        *search,
        *_text_block(3, "Here is the news."),
        *EVENTS[-2:],
    ]
    client = anthropic.Anthropic(
        api_key="sk-test",
        http_client=httpx.Client(
            transport=httpx.MockTransport(
                lambda request: httpx.Response(
                    200,
                    headers={"content-type": "text/event-stream"},
                    content=_sse(events),
                )
            )
        ),
        max_retries=0,
    )
    monkeypatch.setattr(llm_anthropic, "_anthropic", client)

    reply = "".join(
        llm_anthropic.stream(
            [Message("system", "sys"), Message("user", "hi")],
            "claude-sonnet-4-6",
            None,
        )
    )

    assert reply == "Let me search. Here is the news."
    assert "Unknown" not in caplog.text


def test_merge_stream_usage_prefers_delta_values_when_present():
    start = SimpleNamespace(
        input_tokens=10,
        output_tokens=1,
        cache_creation_input_tokens=2,
        cache_read_input_tokens=3,
    )
    delta = SimpleNamespace(
        input_tokens=12,
        output_tokens=40,
        cache_creation_input_tokens=None,
        cache_read_input_tokens=None,
    )
    merged = llm_anthropic._merge_stream_usage(start, delta)
    assert merged.input_tokens == 12
    assert merged.output_tokens == 40
    assert merged.cache_creation_input_tokens == 2
    assert merged.cache_read_input_tokens == 3
    assert llm_anthropic._merge_stream_usage(None, delta) is delta


NOARG_EVENTS: list[dict[str, Any]] = [
    {
        "type": "message_start",
        "message": {
            "id": "msg_1",
            "type": "message",
            "role": "assistant",
            "model": "claude-sonnet-4-6",
            "content": [],
            "stop_reason": None,
            "stop_sequence": None,
            "usage": {"input_tokens": 10, "output_tokens": 1},
        },
    },
    {
        "type": "content_block_start",
        "index": 0,
        "content_block": {
            "type": "tool_use",
            "id": "toolu_01",
            "name": "complete",
            "input": {},
        },
    },
    {
        "type": "content_block_delta",
        "index": 0,
        "delta": {"type": "input_json_delta", "partial_json": ""},
    },
    {"type": "content_block_stop", "index": 0},
    {
        "type": "message_delta",
        "delta": {"stop_reason": "tool_use", "stop_sequence": None},
        "usage": {"output_tokens": 12},
    },
    {"type": "message_stop"},
]


@pytest.mark.parametrize("partial_json", ["", "{}"])
@pytest.mark.parametrize("stop_reason", ["tool_use", "end_turn", "refusal", None])
def test_streamed_tool_call_requires_tool_use_stop(
    monkeypatch, partial_json, stop_reason
):
    events = deepcopy(NOARG_EVENTS)
    events[2]["delta"]["partial_json"] = partial_json
    events[4]["delta"]["stop_reason"] = stop_reason

    requests = []

    def handler(request):
        requests.append(request)
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            content=_sse(events),
        )

    client = anthropic.Anthropic(
        api_key="sk-test",
        http_client=httpx.Client(transport=httpx.MockTransport(handler)),
        max_retries=0,
    )
    monkeypatch.setattr(llm_anthropic, "_anthropic", client)
    successes: list[bool] = []
    monkeypatch.setattr(
        llm_anthropic,
        "record_llm_request",
        lambda **kwargs: successes.append(kwargs["success"]),
    )

    gen = llm_anthropic.stream(
        [Message("system", "sys"), Message("user", "you are done")],
        "claude-sonnet-4-6",
        None,
    )
    parts: list[str] = []
    if stop_reason != "tool_use":
        error_type: type[httpx.RemoteProtocolError] | type[anthropic.APIError]
        if stop_reason is None:
            # A missing terminal reason is still an incomplete protocol stream.
            monkeypatch.setenv("GPTME_TEST_MAX_RETRIES", "1")
            error_type = httpx.RemoteProtocolError
        else:
            error_type = anthropic.APIError

            def unexpected_backoff(*args, **kwargs):
                pytest.fail("A terminal tool response must not be retried")

            monkeypatch.setattr(llm_anthropic, "backoff_wait", unexpected_backoff)
            monkeypatch.setattr(llm_anthropic, "get_max_retries", lambda: 3)
            monkeypatch.delenv("GPTME_TEST_MAX_RETRIES", raising=False)
        with pytest.raises(error_type, match="stop_reason") as exc:
            parts.extend(gen)
        if stop_reason is not None:
            from gptme.llm import (
                is_llm_reply_error,
                is_provider_error,
                mark_llm_reply_origin,
            )
            from gptme.llm.recovery import is_transient_provider_error

            mark_llm_reply_origin(exc.value)
            assert is_provider_error(exc.value)
            assert is_llm_reply_error(exc.value)
            assert not is_transient_provider_error(exc.value)
        assert len(requests) == 1
        assert successes == [False]
        assert not list(ToolUse.iter_from_content("".join(parts), "tool"))
        return

    parts.extend(gen)
    text = "".join(parts)
    calls = list(ToolUse.iter_from_content(text, "tool"))
    assert [(c.tool, c.call_id, c.kwargs) for c in calls] == [
        ("complete", "toolu_01", {})
    ], repr(text)
    assert successes == [True]


def _tool_block(index, call_id, name, partial_json):
    return [
        {
            "type": "content_block_start",
            "index": index,
            "content_block": {
                "type": "tool_use",
                "id": call_id,
                "name": name,
                "input": {},
            },
        },
        {
            "type": "content_block_delta",
            "index": index,
            "delta": {"type": "input_json_delta", "partial_json": partial_json},
        },
        {"type": "content_block_stop", "index": index},
    ]


def _stream_truncated(monkeypatch, blocks, stop_reason):
    """Stream ``blocks`` ending in a truncation; return text, requests, successes."""
    events = [
        NOARG_EVENTS[0],
        *blocks,
        {
            "type": "message_delta",
            "delta": {"stop_reason": stop_reason, "stop_sequence": None},
            "usage": {"output_tokens": 12},
        },
        {"type": "message_stop"},
    ]
    requests = []
    successes: list[bool] = []

    def handler(request):
        requests.append(request)
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            content=_sse(events),
        )

    client = anthropic.Anthropic(
        api_key="sk-test",
        http_client=httpx.Client(transport=httpx.MockTransport(handler)),
        max_retries=0,
    )
    monkeypatch.setattr(llm_anthropic, "_anthropic", client)
    monkeypatch.setattr(
        llm_anthropic,
        "record_llm_request",
        lambda **kwargs: successes.append(kwargs["success"]),
    )
    text = "".join(
        llm_anthropic.stream(
            [Message("system", "sys"), Message("user", "write files")],
            "claude-sonnet-4-6",
            None,
        )
    )
    return text, requests, successes


@pytest.mark.parametrize("stop_reason", ["max_tokens", "model_context_window_exceeded"])
@pytest.mark.parametrize(
    ("cut_json", "second_call_ran"),
    [
        # The block stops even at the cut, so completeness comes from the
        # arguments: a closed object is complete, a fragment mid-string is not,
        # and an empty fragment set is ambiguous — it is both the no-argument
        # call and what a cap landing right after the block start leaves — so
        # it is withheld rather than run with empty kwargs.
        ("", False),
        ("{}", True),
        ('{"path": "big.txt", "content": "ab', False),
    ],
)
def test_truncated_reply_keeps_finished_tool_calls(
    monkeypatch, stop_reason, cut_json, second_call_ran
):
    """A complete call runs even at the cut; only the cut-off one is withheld."""
    text, requests, successes = _stream_truncated(
        monkeypatch,
        [
            *_tool_block(0, "toolu_01", "shell", '{"command": "ls"}'),
            *_tool_block(1, "toolu_02", "save", cut_json),
        ],
        stop_reason,
    )

    calls = list(ToolUse.iter_from_content(text, "tool"))
    expected = [("shell", "toolu_01", {"command": "ls"})]
    if second_call_ran:
        expected.append(("save", "toolu_02", {}))
    assert [(c.tool, c.call_id, c.kwargs) for c in calls] == expected, repr(text)
    if second_call_ran:
        assert "toolu_02" in text
        assert "cut off" not in text
    else:
        assert "toolu_02" not in text
        assert f"`save` tool call in this reply was cut off ({stop_reason})" in text
    assert len(requests) == 1
    assert successes == [True]


def test_truncated_text_after_tool_call_keeps_the_call(monkeypatch):
    """A cut in a later text block leaves the preceding tool call complete."""
    text, _, _ = _stream_truncated(
        monkeypatch,
        [
            *_tool_block(0, "toolu_01", "shell", '{"command": "ls"}'),
            {
                "type": "content_block_start",
                "index": 1,
                "content_block": {"type": "text", "text": ""},
            },
            {
                "type": "content_block_delta",
                "index": 1,
                "delta": {"type": "text_delta", "text": "Next I will"},
            },
            {"type": "content_block_stop", "index": 1},
        ],
        "max_tokens",
    )

    calls = list(ToolUse.iter_from_content(text, "tool"))
    assert [c.call_id for c in calls] == ["toolu_01"], repr(text)
    assert text.endswith("Next I will")
    assert "cut off" not in text


@pytest.mark.parametrize("thinking", [False, True])
@pytest.mark.parametrize("break_on_tooluse", [False, True])
def test_cutoff_notice_reaches_the_next_request(
    monkeypatch, break_on_tooluse, thinking
):
    """The model must learn a call was skipped, even after an early tool break."""
    text, _, _ = _stream_truncated(
        monkeypatch,
        [
            *_tool_block(0, "toolu_01", "shell", '{"command": "ls"}'),
            *_tool_block(1, "toolu_02", "save", '{"path": "big.txt", "content": "ab'),
        ],
        "max_tokens",
    )
    if thinking:
        text = f"<think>\nplan\n<!-- think-sig: sig== -->\n</think>\n\n{text}"
    # Only read if the reply is consumed past the finished call.
    chunks = [text, "after-the-call"]
    monkeypatch.setattr(
        llm,
        "_stream",
        lambda *args, **kwargs: llm._StreamWithMetadata(
            (chunk for chunk in chunks), "anthropic/claude-sonnet-4-6"
        ),
    )
    shell = init_tools(["shell"])[0]
    previous_format = get_tool_format()
    set_tool_format("tool")
    try:
        reply = llm._reply_stream(
            [Message("user", "write files")],
            "anthropic/claude-sonnet-4-6",
            None,
            break_on_tooluse=break_on_tooluse,
        )
    finally:
        set_tool_format(previous_format)

    assert ("after-the-call" in reply.content) is not break_on_tooluse
    sent, _, _ = llm_anthropic._prepare_messages_for_api(
        [
            Message("system", "sys"),
            Message("user", "write files"),
            reply,
            Message("system", "file.txt", call_id="toolu_01"),
        ],
        [shell],
    )

    blocks: list[Any] = list(sent[1]["content"])
    prose = "".join(b["text"] for b in blocks if b["type"] == "text")
    assert "`save` tool call in this reply was cut off (max_tokens)" in prose
    assert [b["id"] for b in blocks if b["type"] == "tool_use"] == ["toolu_01"]


@pytest.mark.parametrize(
    ("max_tokens", "expected"),
    [
        (300, None),
        (800, None),
        (1200, None),
        (1279, None),
        (1280, {"type": "enabled", "budget_tokens": 1024}),
    ],
)
def test_clamped_thinking_budget_respects_api_minimum(max_tokens, expected):
    """A clamped budget below Anthropic's 1024 minimum disables thinking."""
    model = "claude-sonnet-4-5"  # budget_tokens (non-adaptive) thinking
    budget, use_thinking = llm_anthropic._adjust_thinking_budget(
        max_tokens, 16000, True, model
    )
    param = llm_anthropic._build_thinking_param(model, use_thinking, budget)
    assert param == expected


@pytest.mark.parametrize("thinking_budget", [0, 500, 1023, 1024])
def test_configured_thinking_budget_respects_api_minimum(thinking_budget):
    model = "claude-sonnet-4-5"
    budget, use_thinking = llm_anthropic._adjust_thinking_budget(
        64000, thinking_budget, True, model
    )
    param = llm_anthropic._build_thinking_param(model, use_thinking, budget)
    expected = (
        {"type": "enabled", "budget_tokens": 1024} if thinking_budget == 1024 else None
    )
    assert param == expected


@pytest.mark.parametrize("missing_terminal", ["stop_reason", "message_stop"])
def test_incomplete_tool_stream_still_retries(monkeypatch, missing_terminal):
    incomplete = deepcopy(NOARG_EVENTS)
    if missing_terminal == "stop_reason":
        incomplete[4]["delta"]["stop_reason"] = None
    else:
        incomplete.pop()
    requests = []
    backoffs = []

    def handler(request):
        requests.append(request)
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            content=_sse(incomplete if len(requests) == 1 else NOARG_EVENTS),
        )

    client = anthropic.Anthropic(
        api_key="sk-test",
        http_client=httpx.Client(transport=httpx.MockTransport(handler)),
        max_retries=0,
    )
    monkeypatch.setattr(llm_anthropic, "_anthropic", client)
    monkeypatch.setattr(llm_anthropic, "get_max_retries", lambda: 3)
    monkeypatch.delenv("GPTME_TEST_MAX_RETRIES", raising=False)
    monkeypatch.setattr(
        llm_anthropic,
        "backoff_wait",
        lambda *args, **kwargs: backoffs.append(args),
    )
    text = "".join(
        llm_anthropic.stream(
            [Message("system", "sys"), Message("user", "you are done")],
            "claude-sonnet-4-6",
            None,
        )
    )
    assert len(requests) == 2
    assert len(backoffs) == 1
    calls = list(ToolUse.iter_from_content(text, "tool"))
    assert [(c.tool, c.call_id, c.kwargs) for c in calls] == [
        ("complete", "toolu_01", {})
    ]


@pytest.mark.parametrize(
    ("stop_reason", "expected_incomplete"),
    [
        ("max_tokens", True),
        ("model_context_window_exceeded", True),
        ("end_turn", False),
    ],
)
def test_stream_marks_truncated_response_incomplete(
    monkeypatch, stop_reason, expected_incomplete
):
    """Streaming must set metadata['incomplete'] = True on truncated stop reasons."""
    events = [
        {
            "type": "message_start",
            "message": {
                "id": "msg_trunc",
                "type": "message",
                "role": "assistant",
                "model": "claude-sonnet-4-6",
                "content": [],
                "stop_reason": None,
                "stop_sequence": None,
                "usage": {"input_tokens": 10, "output_tokens": 0},
            },
        },
        {
            "type": "content_block_start",
            "index": 0,
            "content_block": {"type": "text", "text": ""},
        },
        {
            "type": "content_block_delta",
            "index": 0,
            "delta": {"type": "text_delta", "text": "Partial answer"},
        },
        {"type": "content_block_stop", "index": 0},
        {
            "type": "message_delta",
            "delta": {"stop_reason": stop_reason, "stop_sequence": None},
            "usage": {"output_tokens": 42},
        },
        {"type": "message_stop"},
    ]

    def handler(_request):
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            content=_sse(events),
        )

    client = anthropic.Anthropic(
        api_key="sk-test",
        http_client=httpx.Client(transport=httpx.MockTransport(handler)),
        max_retries=0,
    )
    monkeypatch.setattr(llm_anthropic, "_anthropic", client)

    gen = llm_anthropic.stream(
        [Message("system", "sys"), Message("user", "hi")],
        "claude-sonnet-4-6",
        None,
    )
    chunks: list[str] = []
    metadata = None
    try:
        while True:
            chunks.append(next(gen))
    except StopIteration as stop:
        metadata = stop.value

    assert "".join(chunks) == "Partial answer"
    if expected_incomplete:
        assert metadata is not None
        assert metadata.get("incomplete") is True
    else:
        assert not (metadata or {}).get("incomplete")


@pytest.mark.parametrize("stop_reason", ["max_tokens", "model_context_window_exceeded"])
def test_truncated_tool_reply_marked_incomplete_when_stream_closed_early(
    monkeypatch, stop_reason
):
    """break_on_tooluse closes the stream at the finished call, before return."""
    events = [
        NOARG_EVENTS[0],
        *_tool_block(0, "toolu_01", "shell", '{"command": "ls"}'),
        *_tool_block(1, "toolu_02", "save", '{"path": "big.txt", "content": "ab'),
        {
            "type": "message_delta",
            "delta": {"stop_reason": stop_reason, "stop_sequence": None},
            "usage": {"output_tokens": 12},
        },
        {"type": "message_stop"},
    ]

    def handler(_request):
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            content=_sse(events),
        )

    client = anthropic.Anthropic(
        api_key="sk-test",
        http_client=httpx.Client(transport=httpx.MockTransport(handler)),
        max_retries=0,
    )
    monkeypatch.setattr(llm_anthropic, "_anthropic", client)

    partial: dict = {}
    stream = llm._StreamWithMetadata(
        llm_anthropic.stream(
            [Message("system", "sys"), Message("user", "write files")],
            "claude-sonnet-4-6",
            None,
            _partial=partial,
        ),
        "anthropic/claude-sonnet-4-6",
        partial,
    )
    it = cast("Generator[str, None, None]", iter(stream))
    next(it)  # what break_on_tooluse does: stop at the first finished call...
    it.close()  # ...and close the stream, so the generator never returns
    assert stream.metadata is not None
    assert stream.metadata.get("incomplete") is True


def test_tool_use_reply_keeps_output_tokens_when_stream_closed_early(monkeypatch):
    """The common agent turn: native tool_use, stream closed at the first yield."""
    events = [
        NOARG_EVENTS[0],
        *_tool_block(0, "toolu_01", "shell", '{"command": "ls"}'),
        {
            "type": "message_delta",
            "delta": {"stop_reason": "tool_use", "stop_sequence": None},
            "usage": {"output_tokens": 12},
        },
        {"type": "message_stop"},
    ]

    def handler(_request):
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            content=_sse(events),
        )

    client = anthropic.Anthropic(
        api_key="sk-test",
        http_client=httpx.Client(transport=httpx.MockTransport(handler)),
        max_retries=0,
    )
    monkeypatch.setattr(llm_anthropic, "_anthropic", client)

    partial: dict = {}
    stream = llm._StreamWithMetadata(
        llm_anthropic.stream(
            [Message("system", "sys"), Message("user", "run ls")],
            "claude-sonnet-4-6",
            None,
            _partial=partial,
        ),
        "anthropic/claude-sonnet-4-6",
        partial,
    )
    it = cast("Generator[str, None, None]", iter(stream))
    next(it)
    it.close()
    assert stream.metadata is not None
    assert stream.metadata["usage"]["output_tokens"] == 12
    assert not stream.metadata.get("incomplete")


@pytest.mark.parametrize(
    ("text", "output_tokens", "stop_reason", "ends_turn", "success"),
    [
        (None, 0, "end_turn", False, False),
        (None, 0, "end_turn", True, True),
        # Billed visible output that never arrived.
        (None, 15, "end_turn", True, False),
        (None, 0, "max_tokens", True, False),
        ("\n", 1, "end_turn", False, False),
        ("\n", 1, "end_turn", True, True),
        ("Hello", 15, "end_turn", False, True),
    ],
)
def test_empty_stream_success_matches_reply_caller(
    monkeypatch, text, output_tokens, stop_reason, ends_turn, success
):
    from gptme.llm.recovery import (
        EmptyStreamError,
        empty_reply_ends_turn,
        empty_reply_is_final,
    )

    delta = {
        "type": "message_delta",
        "delta": {"stop_reason": stop_reason, "stop_sequence": None},
        "usage": {"output_tokens": output_tokens},
    }
    blocks = [] if text is None else _text_block(0, text)
    content = _sse([EVENTS[0], *blocks, delta, EVENTS[-1]])
    client = anthropic.Anthropic(
        api_key="sk-test",
        http_client=httpx.Client(
            transport=httpx.MockTransport(
                lambda request: httpx.Response(
                    200,
                    headers={"content-type": "text/event-stream"},
                    content=content,
                )
            )
        ),
        max_retries=0,
    )
    monkeypatch.setattr(llm_anthropic, "_anthropic", client)
    successes: list[bool] = []
    monkeypatch.setattr(
        llm_anthropic,
        "record_llm_request",
        lambda **kwargs: successes.append(kwargs["success"]),
    )

    messages = [Message("system", "sys"), Message("user", "hi")]
    with empty_reply_ends_turn(ends_turn):
        if (text or "").strip():
            llm._reply_stream(messages, "anthropic/claude-sonnet-4-6", None)
        else:
            # The real caller raises; telemetry must agree with its verdict.
            with pytest.raises(EmptyStreamError) as caught:
                llm._reply_stream(messages, "anthropic/claude-sonnet-4-6", None)
            assert empty_reply_is_final(caught.value) is success

    assert successes == [success]


@pytest.mark.parametrize("streaming", [False, True])
@pytest.mark.parametrize("text", [None, "Hello"])
def test_redacted_thinking_reply_matches_with_and_without_streaming(
    monkeypatch, caplog, streaming: bool, text: str | None
) -> None:
    """The real reply caller must preserve redacted output, not retry it as empty."""
    from gptme.llm import recovery

    start = EVENTS[0]
    assert isinstance(start, dict)
    message = start["message"]
    assert isinstance(message, dict)
    redacted = {"type": "redacted_thinking", "data": "opaque-provider-data"}
    blocks = [redacted]
    if text is not None:
        blocks.append({"type": "text", "text": text})
    events = [
        EVENTS[0],
        {"type": "content_block_start", "index": 0, "content_block": redacted},
        {"type": "content_block_stop", "index": 0},
        *([] if text is None else _text_block(1, text)),
        *EVENTS[-2:],
    ]
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        assert json.loads(request.content).get("stream", False) is streaming
        if streaming:
            return httpx.Response(
                200,
                headers={"content-type": "text/event-stream"},
                content=_sse(events),
            )
        return httpx.Response(
            200,
            json={
                **message,
                "content": blocks,
                "stop_reason": "end_turn",
                "usage": {"input_tokens": 1200, "output_tokens": 15},
            },
        )

    client = anthropic.Anthropic(
        api_key="sk-test",
        http_client=httpx.Client(transport=httpx.MockTransport(handler)),
        max_retries=0,
    )
    monkeypatch.setattr(llm_anthropic, "_anthropic", client)
    monkeypatch.setattr(llm, "init_llm", lambda *a: None)
    monkeypatch.setattr(recovery, "backoff_wait", lambda *a: False)
    successes: list[bool] = []
    monkeypatch.setattr(
        llm_anthropic,
        "record_llm_request",
        lambda **kwargs: successes.append(kwargs["success"]),
    )

    with client:
        reply = llm.reply(
            [Message("system", "sys"), Message("user", "hi")],
            "anthropic/claude-sonnet-4-6",
            stream=streaming,
        )

    assert reply.content.startswith("<think redacted>\n\n</think redacted>")
    if text is not None:
        assert reply.content.rstrip().endswith(text)
    assert "opaque-provider-data" not in reply.content
    assert "Unknown block" not in caplog.text
    assert reply.metadata is not None
    assert reply.metadata["usage"]["output_tokens"] == 15
    assert successes == [True]
    assert len(requests) == 1
