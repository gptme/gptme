"""Offline output -> persistence -> next-request phase regressions (#4616)."""

import base64
import hashlib
import json
from collections.abc import Generator, Iterator
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

import pytest
from openai.types.responses import ResponseOutputMessage

from gptme.llm import llm_openai, llm_openai_subscription
from gptme.llm.models import get_model
from gptme.llm.openai_responses import _messages_to_responses_input
from gptme.logmanager.manager import _merge_consecutive_messages
from gptme.message import Message, MessageMetadata, msgs2dicts
from gptme.tools import get_tool


def _message(text: str, phase: str | None, index: int = 0) -> dict[str, Any]:
    item: dict[str, Any] = {
        "type": "message",
        "role": "assistant",
        "id": f"msg_{index}",
        "status": "completed",
        "content": [{"type": "output_text", "text": text, "annotations": []}],
    }
    if phase is not None:
        item["phase"] = phase
    return item


def _drain(gen: Generator[str, None, MessageMetadata | None]) -> Message:
    parts: list[str] = []
    while True:
        try:
            parts.append(next(gen))
        except StopIteration as done:
            return Message("assistant", "".join(parts), metadata=done.value)


def _reload(msg: Message, serialization: str) -> Message:
    if serialization == "json":
        data = json.loads(json.dumps(msg.to_dict()))
        return Message(data["role"], data["content"], metadata=data.get("metadata"))
    return Message.from_toml(msg.to_toml())


class _SSE:
    status_code = 200
    text = ""

    def __init__(self, events: list[dict[str, Any]]) -> None:
        self.events = events

    def iter_lines(self) -> Iterator[bytes]:
        for event in self.events:
            yield f"data: {json.dumps(event)}".encode()

    def close(self) -> None:
        pass


def _generate(
    monkeypatch: pytest.MonkeyPatch,
    provider: str,
    items: list[dict[str, Any]],
    source: str,
) -> Message:
    events: list[dict[str, Any]] = []
    for index, item in enumerate(items):
        if source == "terminal":
            continue
        added = dict(item, content=[]) if item["type"] == "message" else item
        events.append(
            {"type": "response.output_item.added", "output_index": index, "item": added}
        )
        if item["type"] == "message":
            for content_index, part in enumerate(item["content"]):
                events.append(
                    {
                        "type": "response.output_text.delta",
                        "output_index": index,
                        "item_id": item["id"],
                        "content_index": content_index,
                        "delta": part["text"],
                    }
                )
        else:
            events.append(
                {
                    "type": "response.function_call_arguments.delta",
                    "output_index": index,
                    "delta": item["arguments"],
                }
            )
        events.append(
            {"type": "response.output_item.done", "output_index": index, "item": item}
        )
    events.append(
        {
            "type": "response.completed",
            "response": {
                "output": items if source in ("terminal", "both") else [],
                "usage": None,
            },
        }
    )
    if provider == "subscription":
        monkeypatch.setattr(
            llm_openai_subscription,
            "get_auth",
            lambda: SimpleNamespace(access_token="test", account_id="test"),
        )
        monkeypatch.setattr(
            llm_openai_subscription._http_session,
            "post",
            Mock(return_value=_SSE(events)),
        )
        return _drain(llm_openai_subscription.stream([Message("user", "hi")], "gpt-5"))

    # SDK models (including the installed SDK's forward-compatible phase field).
    def sdk_item(item: dict[str, Any]) -> Any:
        return (
            ResponseOutputMessage.model_construct(**item)
            if item["type"] == "message"
            else SimpleNamespace(**item)
        )

    sdk_events = [
        SimpleNamespace(
            **{
                **e,
                **({"item": sdk_item(e["item"])} if "item" in e else {}),
                **(
                    {
                        "response": SimpleNamespace(
                            output=[sdk_item(i) for i in e["response"]["output"]],
                            usage=None,
                        )
                    }
                    if "response" in e
                    else {}
                ),
            }
        )
        for e in events
    ]
    create = Mock(return_value=sdk_events)
    client = SimpleNamespace(responses=SimpleNamespace(create=create))
    monkeypatch.setattr(llm_openai, "get_client", lambda _: client)
    monkeypatch.setattr(llm_openai, "_is_proxy", lambda _: False)
    if provider == "sdk_nonstream":
        create.return_value = SimpleNamespace(
            output=[sdk_item(i) for i in items], usage=None
        )
        text, metadata = llm_openai.chat([Message("user", "hi")], "openai/gpt-5", None)
        return Message("assistant", text, metadata=metadata)
    return _drain(
        llm_openai._stream_responses(
            [Message("user", "hi")], "openai/gpt-5", None, get_model("openai/gpt-5")
        )
    )


def _prepare(
    msg: Message, provider: str, *, with_call: bool = True
) -> list[dict[str, Any]]:
    messages = [msg]
    if with_call:
        messages.append(Message("system", "ok", call_id="call_1"))
    if provider == "subscription":
        return _messages_to_responses_input(messages)[1]
    shell = get_tool("shell")
    assert shell is not None
    return llm_openai._prepare_messages_for_responses_api(
        messages, "openai/gpt-5", [shell]
    )[1]


@pytest.mark.parametrize("provider", ["subscription", "sdk", "sdk_nonstream"])
@pytest.mark.parametrize("source", ["terminal", "deltas", "both"])
@pytest.mark.parametrize("serialization", ["json", "toml"])
def test_ordered_phase_roundtrip(
    monkeypatch: pytest.MonkeyPatch, provider: str, source: str, serialization: str
) -> None:
    items = [
        _message("I will inspect.", "commentary"),
        {
            "type": "function_call",
            "name": "shell",
            "call_id": "call_1",
            "arguments": '{"command":"pwd"}',
        },
        _message("Done.", "final_answer", 2),
    ]
    msg = _reload(_generate(monkeypatch, provider, items, source), serialization)
    replay = _prepare(msg, provider)
    assert [(i.get("type", "message"), i.get("phase")) for i in replay] == [
        ("message", "commentary"),
        ("function_call", None),
        ("message", "final_answer"),
        ("function_call_output", None),
    ]
    assert replay[0]["content"] == "I will inspect."
    assert replay[2]["content"] == "Done."
    assert json.loads(replay[1]["arguments"]) == {"command": "pwd"}
    assert replay[3]["call_id"] == "call_1"


@pytest.mark.parametrize(
    "phase", ["commentary", "final_answer", "partial_answer", "future_phase", None]
)
@pytest.mark.parametrize("provider", ["subscription", "sdk", "sdk_nonstream"])
def test_optional_phase_not_inferred(
    monkeypatch: pytest.MonkeyPatch, phase: str | None, provider: str
) -> None:
    msg = _generate(monkeypatch, provider, [_message("Hello", phase)], "terminal")
    replay = _prepare(msg, provider)[0]
    assert replay.get("phase") == phase
    if phase is None:
        assert "phase" not in replay
        assert not (msg.metadata or {}).get("responses_output")


def test_edits_and_reasoning_strip(monkeypatch: pytest.MonkeyPatch) -> None:
    msg = _generate(
        monkeypatch, "subscription", [_message("Original", "commentary")], "terminal"
    )
    edited = msg.replace(content="Edited")
    assert _prepare(edited, "sdk")[0] == {"role": "assistant", "content": "Edited"}
    # Only reasoning present during capture may be stripped. Neither adding
    # reasoning nor changing original whitespace is an authorized content edit.
    from gptme.llm.responses_phase import ResponsesPhaseCapture

    capture = ResponsesPhaseCapture()
    capture.output_item(0, _message("Original", "commentary"))
    content = "<think>private reasoning</think>\nOriginal"
    with_reasoning = Message(
        "assistant", content, metadata=capture.metadata(None, content)
    )
    assert _prepare(with_reasoning, "sdk")[0]["phase"] == "commentary"
    assert (
        _prepare(with_reasoning.replace(content="Original"), "sdk")[0]["phase"]
        == "commentary"
    )
    assert "private reasoning" not in json.dumps(with_reasoning.metadata)
    assert "phase" not in _prepare(msg.replace(content=" Original "), "sdk")[0]
    assert "responses_output" not in msgs2dicts([msg])[0]
    chat_dicts, _ = llm_openai._prepare_messages_for_api([msg], "openai/gpt-4o", None)
    assert "phase" not in json.dumps(chat_dicts)
    assert "responses_output" not in json.dumps(chat_dicts)


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        pytest.param(
            "Use the `<think>` tag. Then ship it.",
            "Use the `<think>` tag. Then ship it.",
            id="literal-tag",
        ),
        pytest.param(
            "Use the ``<thinking>`` tag. Then ship it.",
            "Use the ``<thinking>`` tag. Then ship it.",
            id="double-backticks",
        ),
        pytest.param(
            "Visible answer. <think>interrupted reasoning",
            "Visible answer.",
            id="interrupted-reasoning",
        ),
        pytest.param(
            "Use the `<think>` tag. Then ship it. <think>interrupted reasoning",
            "Use the `<think>` tag. Then ship it.",
            id="literal-and-interrupted",
        ),
    ],
)
def test_unclosed_think_tag_in_next_request(text: str, expected: str) -> None:
    from gptme.llm.responses_phase import ResponsesPhaseCapture

    capture = ResponsesPhaseCapture()
    capture.output_item(0, _message(text, "final_answer"))
    msg = Message("assistant", text, metadata=capture.metadata(None, text))
    _, items = _messages_to_responses_input([msg])
    assert items == [
        {"role": "assistant", "content": expected, "phase": "final_answer"}
    ]


@pytest.mark.parametrize("leading", ["", "  ", "\t"])
def test_legacy_truncated_inline_tag_replays_only_visible_text(leading: str) -> None:
    from gptme.llm.responses_phase import _digest

    visible = leading + "Use the `<think>` tag. Then ship it."
    content = visible + " <think>interrupted reasoning"
    msg = Message(
        "assistant",
        content,
        metadata={
            "responses_output": {
                "content_digest": _digest(content),
                "items": [
                    {
                        "type": "message",
                        "text": leading + "Use the `",
                        "phase": "final_answer",
                    }
                ],
            }
        },
    )
    _, items = _messages_to_responses_input([msg])
    assert items == [{"role": "assistant", "content": visible, "phase": "final_answer"}]


def test_prose_keeps_fenced_reasoning_example() -> None:
    """A complete fenced reasoning example is code; prose after it survives."""
    from gptme.llm.responses_phase import _prose

    code = "```xml\n<think>example</think>\n```"
    content = "<think>private</think>Example:\n" + code + "\nAfter."
    assert _prose(content) == "Example:\n" + code + "\nAfter."
    # An interrupted reasoning block outside fences is still dropped.
    assert _prose(code + "\nDone <think>cut off") == code + "\nDone"


@pytest.mark.parametrize(
    ("content", "expected"),
    [
        ("Use `~~~<think>` in XML.\nAnswer", "Use `~~~"),
        ("Use `the\n<think>` tag.\nAnswer", "Use `the"),
        (
            "Use ` here.<think>plan ` x\n```\nsecret\n</think>\nAnswer\n```\ncode\n```\n",
            "Use ` here.\nAnswer\n```\ncode\n```\n",
        ),
        (
            "An unmatched ` marker.\n<think>\nprivate `variable`\n</think>\nAnswer",
            "An unmatched ` marker.\n\nAnswer",
        ),
    ],
)
def test_inline_scan_phase_roundtrip(content: str, expected: str) -> None:
    from gptme.context import strip_reasoning
    from gptme.llm.responses_phase import ResponsesPhaseCapture, replay_responses_output

    capture = ResponsesPhaseCapture()
    capture.output_item(0, _message(content, "final_answer"))
    metadata = capture.metadata(None, content)
    assert metadata is not None
    replay = [{"role": "assistant", "content": expected, "phase": "final_answer"}]
    assert replay_responses_output(content, metadata["responses_output"]) == replay
    stripped, _ = strip_reasoning(content)
    assert replay_responses_output(stripped, metadata["responses_output"]) == replay


@pytest.mark.parametrize("indent", ["", "  "])
@pytest.mark.parametrize("ending", ["\n", "\r\n", "\n  "])
def test_fenced_phase_whitespace_roundtrip(indent: str, ending: str) -> None:
    from gptme.context import strip_reasoning
    from gptme.llm.responses_phase import ResponsesPhaseCapture, replay_responses_output

    text = indent + "```xml\n<think>example</think>\n```" + ending
    content = "<think>private</think>\n" + text
    capture = ResponsesPhaseCapture()
    capture.output_item(0, _message(text, "final_answer"))
    metadata = capture.metadata(None, content)
    assert metadata is not None
    output = metadata["responses_output"]
    expected = [{"role": "assistant", "content": text, "phase": "final_answer"}]
    assert replay_responses_output(content, output) == expected
    stripped, _ = strip_reasoning(content)
    assert replay_responses_output(stripped, output) == expected
    assert replay_responses_output(stripped + "edited", output) is None


def test_phase_digest_trims_all_edge_prose_lines() -> None:
    from gptme.context import strip_reasoning
    from gptme.llm.responses_phase import ResponsesPhaseCapture, replay_responses_output

    content = ' \n \nBefore\n@shell(call_1): {"command":"pwd"}\n<think>private</think>After\n \n '
    capture = ResponsesPhaseCapture()
    capture.output_item(0, _message(" \n \nBefore\n", "commentary"))
    capture.output_item(1, {"type": "function_call", "call_id": "call_1"})
    capture.output_item(
        2, _message("<think>private</think>After\n \n ", "final_answer")
    )
    metadata = capture.metadata(None, content)
    assert metadata is not None
    stripped, _ = strip_reasoning(content)
    replay = replay_responses_output(stripped, metadata["responses_output"])
    assert replay is not None
    assert replay[0]["phase"] == "commentary"
    assert replay[2]["phase"] == "final_answer"


@pytest.mark.parametrize(
    "text",
    [
        "\n\n```xml\n<think>example</think>\n```\n\n",
        " \n \nExample: <think>private</think>done\n \n ",
    ],
)
def test_phase_preserves_all_prose_edge_whitespace(text: str) -> None:
    from gptme.llm.responses_phase import ResponsesPhaseCapture, replay_responses_output

    capture = ResponsesPhaseCapture()
    capture.output_item(0, _message(text, "final_answer"))
    metadata = capture.metadata(None, text)
    assert metadata is not None
    expected = text.replace("<think>private</think>", "")
    replay = [{"role": "assistant", "content": expected, "phase": "final_answer"}]
    assert replay_responses_output(text, metadata["responses_output"]) == replay
    from gptme.context import strip_reasoning

    stripped, _ = strip_reasoning(text)
    assert replay_responses_output(stripped, metadata["responses_output"]) == replay


@pytest.mark.parametrize(
    "text",
    [
        "Before<think>private</think>\n\n",
        "<think>private</think>```xml\n",
    ],
)
def test_phase_strip_digest_uses_original_scan_boundaries(text: str) -> None:
    from gptme.context import strip_reasoning
    from gptme.llm.responses_phase import ResponsesPhaseCapture, replay_responses_output

    raw_call = '@shell(call_1): {"command":"pwd"}'
    content = text + raw_call
    capture = ResponsesPhaseCapture()
    capture.output_item(0, _message(text, "commentary"))
    capture.output_item(1, {"type": "function_call", "call_id": "call_1"})
    metadata = capture.metadata(None, content)
    assert metadata is not None
    stripped, _ = strip_reasoning(content)
    replay = replay_responses_output(stripped, metadata["responses_output"])
    assert replay is not None
    assert replay[0]["phase"] == "commentary"
    assert replay[1]["call_id"] == "call_1"
    assert json.loads(replay[1]["arguments"]) == {"command": "pwd"}
    assert (
        replay_responses_output(stripped + "edited", metadata["responses_output"])
        is None
    )


def test_phase_strip_digest_does_not_rescan_new_fence() -> None:
    from gptme.context import strip_reasoning
    from gptme.llm.responses_phase import ResponsesPhaseCapture, replay_responses_output

    content = "<think>private</think>```xml\n"
    capture = ResponsesPhaseCapture()
    capture.output_item(0, _message(content, "final_answer"))
    metadata = capture.metadata(None, content)
    assert metadata is not None
    stripped, _ = strip_reasoning(content)
    assert replay_responses_output(stripped, metadata["responses_output"]) is not None


def test_phase_strip_digest_matches_autocompact_across_calls() -> None:
    """The digest covers what strip_reasoning does to the whole message."""
    from gptme.context import strip_reasoning
    from gptme.llm.responses_phase import ResponsesPhaseCapture, replay_responses_output

    before = "Use ` here\n"
    raw_call = '@shell(call_1): {"command":"pwd"}'
    after = "\nSo <think>p ` q</think>After"
    content = before + raw_call + after
    capture = ResponsesPhaseCapture()
    capture.output_item(0, _message(before, "commentary"))
    capture.output_item(1, {"type": "function_call", "call_id": "call_1"})
    capture.output_item(2, _message(after, "final_answer"))
    metadata = capture.metadata(None, content)
    assert metadata is not None
    stripped, _ = strip_reasoning(content)
    assert "<think>" not in stripped
    replay = replay_responses_output(stripped, metadata["responses_output"])
    assert replay is not None
    assert replay[2]["phase"] == "final_answer"


def test_phase_strip_digest_never_covers_changed_arguments() -> None:
    from gptme.context import strip_reasoning
    from gptme.llm.responses_phase import (
        ResponsesPhaseCapture,
        replay_responses_output,
        strip_responses_reasoning,
    )

    raw_call = '@shell(call_1): {"command":"echo <think>keep</think>"}'
    content = "<think>private</think>Run\n" + raw_call
    capture = ResponsesPhaseCapture()
    capture.output_item(0, _message("<think>private</think>Run\n", "commentary"))
    capture.output_item(1, {"type": "function_call", "call_id": "call_1"})
    metadata = capture.metadata(None, content)
    assert metadata is not None
    output = metadata["responses_output"]
    unsafe, _ = strip_reasoning(content)
    assert unsafe != content
    assert replay_responses_output(unsafe, output) is None
    safe = strip_responses_reasoning(content)
    assert safe == "Run\n" + raw_call
    replay = replay_responses_output(safe, output)
    assert replay is not None
    assert replay[1]["arguments"] == '{"command":"echo <think>keep</think>"}'


def test_adjacent_phased_messages_survive_preparation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    first = _generate(
        monkeypatch, "subscription", [_message("First", "commentary")], "terminal"
    )
    second = _generate(
        monkeypatch, "subscription", [_message("Second", "final_answer")], "terminal"
    )
    assert len(_merge_consecutive_messages([first, second])) == 2
    items = _messages_to_responses_input(_merge_consecutive_messages([first, second]))[
        1
    ]
    assert [i["phase"] for i in items] == ["commentary", "final_answer"]


@pytest.mark.parametrize("provider", ["subscription", "sdk", "sdk_nonstream"])
@pytest.mark.parametrize("source", ["terminal", "deltas", "both"])
@pytest.mark.parametrize("text", ["  Héj 🌍\n\n", "\n\nHello\n", " \t "])
def test_whitespace_and_unicode(
    monkeypatch: pytest.MonkeyPatch, provider: str, source: str, text: str
) -> None:
    msg = _reload(
        _generate(monkeypatch, provider, [_message(text, "commentary")], source), "toml"
    )
    assert _prepare(msg, provider)[0] == {
        "role": "assistant",
        "content": text,
        "phase": "commentary",
    }


@pytest.mark.parametrize("provider", ["subscription", "sdk", "sdk_nonstream"])
@pytest.mark.parametrize("source", ["terminal", "deltas", "both"])
def test_multiple_content_parts(
    monkeypatch: pytest.MonkeyPatch, provider: str, source: str
) -> None:
    item = _message("Hello ", "final_answer")
    item["content"].append({"type": "output_text", "text": "🌍!", "annotations": []})
    msg = _generate(monkeypatch, provider, [item], source)
    replay = _prepare(msg, provider)
    assert replay[0] == {
        "role": "assistant",
        "content": "Hello 🌍!",
        "phase": "final_answer",
    }


@pytest.mark.parametrize(
    "malformed",
    [
        None,
        1,
        [],
        "bad",
        {},
        {"items": None},
        {"items": [None]},
        {"items": [{"type": "message", "text": 4}]},
    ],
)
def test_malformed_metadata_falls_back(malformed: Any) -> None:
    from gptme.llm.responses_phase import _digest

    if isinstance(malformed, dict):
        malformed = {**malformed, "content_digest": _digest("Current")}
    msg = Message("assistant", "Current", metadata={"responses_output": malformed})
    assert _prepare(msg, "subscription")[0] == {
        "role": "assistant",
        "content": "Current",
    }
    assert _prepare(msg, "sdk")[0] == {"role": "assistant", "content": "Current"}


def test_buffered_tool_output_keeps_original_item_order() -> None:
    from gptme.llm.responses_phase import ResponsesPhaseCapture

    capture = ResponsesPhaseCapture()
    capture.output_item(0, _message("Before", "commentary"))
    capture.output_item(1, {"type": "function_call", "call_id": "call_1"})
    capture.output_item(2, _message("After", "final_answer", 2))
    # #4567 buffers function output until authoritative completion. Its display
    # order is not the wire output_index order. No parser changes in this PR.
    content = 'BeforeAfter\n@shell(call_1): {"command":"pwd"}'
    msg = Message("assistant", content, metadata=capture.metadata(None, content))
    replay = _prepare(msg, "sdk")
    assert [i.get("phase", i.get("type")) for i in replay] == [
        "commentary",
        "function_call",
        "final_answer",
        "function_call_output",
    ]


@pytest.mark.parametrize("provider", ["subscription", "sdk", "sdk_nonstream"])
@pytest.mark.parametrize("source", ["terminal", "both"])
@pytest.mark.parametrize("with_call", [False, True])
def test_split_fence_roundtrip(
    monkeypatch: pytest.MonkeyPatch, provider: str, source: str, with_call: bool
) -> None:
    from gptme.tools.autocompact.engine import auto_compact_log

    before = "```xml\n<think>literal example\n"
    closer = "</think>\n<thinking>also literal</thinking>\n```\n"
    after = closer + "<thinking>private plan</thinking>Done"
    arguments = """{ "command": "printf '<think>literal argument</think>'" }"""
    items = [_message(before, "commentary")]
    if with_call:
        items.append(
            {
                "type": "function_call",
                "name": "shell",
                "call_id": "call_1",
                "arguments": arguments,
            }
        )
    items.append(_message(after, "final_answer", 2))
    msg = _reload(_generate(monkeypatch, provider, items, source), "toml")
    assert (msg.metadata or {}).get("responses_output") is not None
    assert "private plan" not in json.dumps(msg.metadata)

    compacted = list(
        auto_compact_log([msg], limit=10_000, reasoning_strip_age_threshold=0)
    )[0]
    outside = (
        "<think>private plan</think>"
        if source == "both" and provider != "sdk_nonstream"
        else "<thinking>private plan</thinking>"
    )
    assert compacted.content == msg.content.replace(outside, "")
    for replay_provider in ("subscription", "sdk"):
        replay = _prepare(msg, replay_provider, with_call=with_call)
        assert _prepare(compacted, replay_provider, with_call=with_call) == replay
        assert [i.get("phase", i.get("type")) for i in replay] == (
            ["commentary", "function_call", "final_answer", "function_call_output"]
            if with_call
            else ["commentary", "final_answer"]
        )
        assert replay[0]["content"] == before
        assert replay[2 if with_call else 1]["content"] == closer + "Done"
        if with_call:
            assert replay[1]["arguments"] == arguments
        for original in ("Done", "literal argument") if with_call else ("Done",):
            edited = msg.replace(content=msg.content.replace(original, "edited"))
            assert all(
                "phase" not in i
                for i in _prepare(edited, replay_provider, with_call=with_call)
            )


@pytest.mark.parametrize("with_call", [False, True])
def test_nonstream_fence_closer_uses_display_separator(
    monkeypatch: pytest.MonkeyPatch, with_call: bool
) -> None:
    from gptme.tools.autocompact.engine import auto_compact_log

    before = "```xml\n<think>literal example</think>\n"
    closer = "```"
    reasoning = "<think>private plan</think>"
    arguments = '{ "command": "printf literal" }'
    items = [_message(before, "commentary")]
    if with_call:
        items.append(
            {
                "type": "function_call",
                "name": "shell",
                "call_id": "call_1",
                "arguments": arguments,
            }
        )
    items.extend(
        [
            _message(closer, "commentary", 2),
            _message(reasoning + "Done", "final_answer", 3),
        ]
    )
    msg = _reload(_generate(monkeypatch, "sdk_nonstream", items, "terminal"), "toml")
    assert f"{closer}\n{reasoning}Done" in msg.content
    assert (msg.metadata or {}).get("responses_output") is not None
    assert "private plan" not in json.dumps(msg.metadata)

    compacted = list(
        auto_compact_log([msg], limit=10_000, reasoning_strip_age_threshold=0)
    )[0]
    assert compacted.content == msg.content.replace(reasoning, "")
    for provider in ("subscription", "sdk"):
        replay = _prepare(msg, provider, with_call=with_call)
        assert _prepare(compacted, provider, with_call=with_call) == replay
        assert [item.get("phase", item.get("type")) for item in replay] == (
            [
                "commentary",
                "function_call",
                "commentary",
                "final_answer",
                "function_call_output",
            ]
            if with_call
            else ["commentary", "commentary", "final_answer"]
        )
        assert replay[0]["content"] == before
        assert replay[2 if with_call else 1]["content"] == closer
        assert replay[3 if with_call else 2]["content"] == "Done"
        if with_call:
            assert replay[1]["arguments"] == arguments


@pytest.mark.parametrize("provider", ["subscription", "sdk", "sdk_nonstream"])
def test_unmatched_tag_in_early_item_keeps_final_answer(
    monkeypatch: pytest.MonkeyPatch, provider: str
) -> None:
    first = "I'll grep for the `<think>` tag.\n"
    last = "Final answer: 42."
    arguments = '{"command": "ls"}'
    items = [
        _message(first, "commentary"),
        {
            "type": "function_call",
            "name": "shell",
            "call_id": "call_1",
            "arguments": arguments,
        },
        _message(last, "final_answer", 2),
    ]
    msg = _reload(_generate(monkeypatch, provider, items, "terminal"), "toml")
    for replay_provider in ("subscription", "sdk"):
        replay = _prepare(msg, replay_provider)
        prose = "".join(
            item["content"] for item in replay if item.get("role") == "assistant"
        )
        assert first.strip() in prose
        assert last in prose
        call = next(item for item in replay if item.get("type") == "function_call")
        assert json.loads(call["arguments"]) == {"command": "ls"}


@pytest.mark.parametrize("provider", ["subscription", "sdk", "sdk_nonstream"])
@pytest.mark.parametrize("with_call", [False, True])
def test_literal_tag_pair_across_items_keeps_both_messages(
    monkeypatch: pytest.MonkeyPatch, provider: str, with_call: bool
) -> None:
    from gptme.tools.autocompact.engine import auto_compact_log

    first, last = "The `<think>` tag opens.\n", "The `</think>` tag closes."
    arguments = '{"command": "ls"}'
    items = [_message(first, "commentary")]
    if with_call:
        items.append(
            {
                "type": "function_call",
                "name": "shell",
                "call_id": "call_1",
                "arguments": arguments,
            }
        )
    items.append(_message(last, "final_answer", len(items)))
    msg = _reload(_generate(monkeypatch, provider, items, "terminal"), "toml")
    for replay_provider in ("subscription", "sdk"):
        replay = _prepare(msg, replay_provider, with_call=with_call)
        assert replay[0]["content"] == first
        assert replay[0]["phase"] == "commentary"
        if with_call:
            assert replay[1]["type"] == "function_call"
            assert replay[1]["arguments"] == arguments
        assert replay[2 if with_call else 1]["content"] == last
        assert replay[2 if with_call else 1]["phase"] == "final_answer"
    compacted = list(
        auto_compact_log([msg], limit=10_000, reasoning_strip_age_threshold=0)
    )[0]
    assert compacted.content == msg.content


def test_replay_rejects_preexisting_truncated_multi_item_anchor() -> None:
    from gptme.llm.responses_phase import replay_responses_output

    content = "Mention the `<think>` tag.\nThe final answer is 42."
    old_anchor = {
        "content_digest": hashlib.sha256(content.encode()).hexdigest(),
        "items": [
            {"type": "message", "text": "Mention the `", "phase": "commentary"},
            {"type": "message", "text": "", "phase": "final_answer"},
        ],
    }
    assert replay_responses_output(content, old_anchor) is None


@pytest.mark.parametrize("reasoning", ["", "<think>private plan</think>"])
def test_opt_in_compaction_keeps_unmatched_tag_and_following_prose(
    monkeypatch: pytest.MonkeyPatch, reasoning: str
) -> None:
    from gptme.tools.autocompact.engine import auto_compact_log

    before = "Use the `<think>` tag for reasoning."
    after = " Then run the tests."
    msg = _generate(
        monkeypatch,
        "sdk_nonstream",
        [_message(before + reasoning + after, "final_answer")],
        "terminal",
    )
    assert (msg.metadata or {}).get("responses_output") is not None
    compacted = list(
        auto_compact_log([msg], limit=10_000, reasoning_strip_age_threshold=0)
    )[0]
    assert compacted.content == before + after


def test_opt_in_compaction_matches_multi_item_replay_with_quoted_tag() -> None:
    from gptme.llm.responses_phase import ResponsesPhaseCapture
    from gptme.tools.autocompact.engine import auto_compact_log

    first = "Use `<think>` tags.<think>private plan</think>Before\n"
    last = "After"
    content = first + last
    capture = ResponsesPhaseCapture()
    capture.output_item(0, _message(first, "commentary"))
    capture.output_item(1, _message(last, "final_answer"))
    msg = Message("assistant", content, metadata=capture.metadata(None, content))

    compacted = list(
        auto_compact_log([msg], limit=10_000, reasoning_strip_age_threshold=0)
    )[0]
    assert compacted.content == "Use `Before\nAfter"
    for provider in ("subscription", "sdk"):
        assert _prepare(compacted, provider, with_call=False) == [
            {"role": "assistant", "content": "Use `Before\n", "phase": "commentary"},
            {"role": "assistant", "content": last, "phase": "final_answer"},
        ]


@pytest.mark.parametrize("provider", ["sdk", "sdk_nonstream"])
@pytest.mark.parametrize(
    ("status", "arguments"),
    [("incomplete", "{}"), ("completed", '{"command":'), ("completed", "[]")],
)
def test_rejected_responses_call_is_not_saved_or_replayed(
    monkeypatch: pytest.MonkeyPatch, provider: str, status: str, arguments: str
) -> None:
    items = [
        _message("Checking.", "commentary"),
        {
            "type": "function_call",
            "name": "shell",
            "call_id": "rejected",
            "status": status,
            "arguments": arguments,
        },
        {
            "type": "function_call",
            "name": "shell",
            "call_id": "call_1",
            "arguments": '{"command":"pwd"}',
        },
    ]
    msg = _reload(_generate(monkeypatch, provider, items, "terminal"), "json")
    assert "rejected" not in msg.content
    replay = _prepare(msg, provider)
    assert replay[0]["content"] == "Checking."
    assert [i["call_id"] for i in replay if i.get("type") == "function_call"] == [
        "call_1"
    ]


def test_rejected_call_not_reinstated_and_no_opaque_data() -> None:
    from gptme.llm.responses_phase import ResponsesPhaseCapture

    capture = ResponsesPhaseCapture()
    events = [
        {
            "type": "response.completed",
            "response": {
                "output": [
                    {
                        "type": "reasoning",
                        "encrypted_content": "DO NOT STORE",
                        "summary": [{"text": "private"}],
                    },
                    _message("Hello", "commentary"),
                    {
                        "type": "function_call",
                        "call_id": "rejected",
                        "arguments": '{"command":"do not execute"}',
                    },
                ]
            },
        }
    ]
    list(capture.events(events))
    msg = Message("assistant", "Hello", metadata=capture.metadata(None, "Hello"))
    assert _prepare(msg, "subscription") == [
        {"role": "assistant", "content": "Hello", "phase": "commentary"}
    ]
    assert "private" not in json.dumps(msg.metadata)
    assert "DO NOT STORE" not in json.dumps(msg.metadata)
    assert "arguments" not in json.dumps(msg.metadata)
    incomplete = msg.replace(content='Hello\n@shell(rejected): {"command":')
    assert not any(
        i.get("type") == "function_call" for i in _prepare(incomplete, "subscription")
    )


@pytest.mark.parametrize("provider", ["subscription", "sdk", "sdk_nonstream"])
@pytest.mark.parametrize("source", ["terminal", "both"])
@pytest.mark.parametrize("tag", ["think", "thinking"])
def test_review_native_argument_reasoning_tags_are_literal(
    monkeypatch: pytest.MonkeyPatch, provider: str, source: str, tag: str
) -> None:
    """4423052665 / 4423410407: never strip tags inside current JSON values."""
    command = f"printf '<{tag}>keep</{tag}>'\n<!-- think-sig: literal\nvalue -->"
    items = [
        _message("Running", "commentary"),
        {
            "type": "function_call",
            "id": "fc_1",
            "name": "shell",
            "call_id": "call_1",
            "arguments": json.dumps({"command": command}),
        },
    ]
    msg = _reload(_generate(monkeypatch, provider, items, source), "toml")
    for replay_provider in ("subscription", "sdk"):
        replay = _prepare(msg, replay_provider)
        assert replay[0].get("phase") == "commentary"
        assert json.loads(replay[1]["arguments"]) == {"command": command}
        edited = msg.replace(content=msg.content.replace("keep", "edited"))
        updated = _prepare(edited, replay_provider)
        assert "phase" not in updated[0]
        calls = [item for item in updated if item.get("type") == "function_call"]
        assert json.loads(calls[0]["arguments"]) == {
            "command": command.replace("keep", "edited")
        }


@pytest.mark.parametrize("provider", ["subscription", "sdk", "sdk_nonstream"])
@pytest.mark.parametrize("source", ["terminal", "deltas", "both"])
@pytest.mark.parametrize("tag", ["think", "thinking"])
def test_review_inline_reasoning_keeps_phase_without_persisting_reasoning(
    monkeypatch: pytest.MonkeyPatch, provider: str, source: str, tag: str
) -> None:
    """4423052674: capture and comparison must normalize the same prose."""
    raw = f"<{tag}>private plan\n<!-- think-sig: secret\nsignature -->\n</{tag}>Hello"
    msg = _reload(
        _generate(monkeypatch, provider, [_message(raw, "final_answer")], source),
        "json",
    )
    assert "private plan" not in json.dumps(msg.metadata)
    assert "secret" not in json.dumps(msg.metadata)
    for replay_provider in ("subscription", "sdk"):
        replay = _prepare(msg, replay_provider)
        assert replay[0] == {
            "role": "assistant",
            "content": "Hello",
            "phase": "final_answer",
        }
        stripped = msg.replace(content="Hello")
        assert _prepare(stripped, replay_provider)[0] == replay[0]
        edited = msg.replace(content=msg.content.replace("Hello", "Edited"))
        assert "phase" not in _prepare(edited, replay_provider)[0]


def test_review_empty_phased_nonstream_still_raises(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """4423410416: an item boundary alone is not usable completion content."""
    item = _message("", "final_answer")
    item["content"] = []
    with pytest.raises(ValueError, match="no usable output"):
        _generate(monkeypatch, "sdk_nonstream", [item], "terminal")


def test_incomplete_reasoning_only_response_raises_length_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A reasoning model that spent max_output_tokens thinking maps to finish_reason=length."""
    reasoning = SimpleNamespace(type="reasoning", id="rs_1", summary=[], content=None)
    response = SimpleNamespace(
        status="incomplete",
        incomplete_details=SimpleNamespace(reason="max_output_tokens"),
        output=[reasoning],
        usage=None,
    )
    client = SimpleNamespace(
        responses=SimpleNamespace(create=Mock(return_value=response))
    )
    monkeypatch.setattr(llm_openai, "get_client", lambda _: client)
    monkeypatch.setattr(llm_openai, "_is_proxy", lambda _: False)
    with pytest.raises(llm_openai.EmptyResponseError) as exc:
        llm_openai.chat([Message("user", "hi")], "openai/gpt-5", None)
    assert exc.value.finish_reason == "length"


@pytest.mark.parametrize("provider", ["subscription", "sdk", "sdk_nonstream"])
@pytest.mark.parametrize("source", ["terminal", "deltas", "both"])
@pytest.mark.parametrize("serialization", ["json", "toml"])
def test_combined_parser_reasoning_and_native_json_roundtrip(
    monkeypatch: pytest.MonkeyPatch, provider: str, source: str, serialization: str
) -> None:
    """Merged #4567 buffers calls; original phases/order and literal JSON survive."""
    command = "printf '<think>literal</think><thinking>also literal</thinking>'\n<!-- think-sig: literal\nsignature -->"
    items = [
        _message(
            "<thinking>private plan\n<!-- think-sig: secret\nwrapped -->\n</thinking>Before",
            "commentary",
        ),
        {
            "type": "function_call",
            "id": "fc_1",
            "name": "shell",
            "call_id": "call_1",
            "arguments": json.dumps({"command": command}),
        },
        _message("After", "final_answer", 2),
    ]
    msg = _reload(_generate(monkeypatch, provider, items, source), serialization)
    assert "private plan" not in json.dumps(msg.metadata)
    assert "secret" not in json.dumps(msg.metadata)
    for replay_provider in ("subscription", "sdk"):
        replay = _prepare(msg, replay_provider)
        assert [(i.get("type", "message"), i.get("phase")) for i in replay] == [
            ("message", "commentary"),
            ("function_call", None),
            ("message", "final_answer"),
            ("function_call_output", None),
        ]
        assert replay[0]["content"] == "Before"
        assert replay[2]["content"] == "After"
        assert json.loads(replay[1]["arguments"]) == {"command": command}


@pytest.mark.parametrize("provider", ["subscription", "sdk", "sdk_nonstream"])
@pytest.mark.parametrize("source", ["terminal", "deltas", "both"])
@pytest.mark.parametrize("serialization", ["json", "toml"])
@pytest.mark.parametrize(
    "parts",
    [
        (("Hello\n\n\nWorld",), ("After",)),
        (("Hello\n\n\nWorld\n\n\n\nAgain\n\n\n\n\nEnd",), ("After",)),
        (("Hello\n\n", "\nWorld\n"), ("\n\nAfter\n\n\n", "\nDone")),
    ],
)
def test_review_blank_line_runs_preserve_exact_phased_text(
    monkeypatch: pytest.MonkeyPatch,
    provider: str,
    source: str,
    serialization: str,
    parts: tuple[tuple[str, ...], tuple[str, ...]],
) -> None:
    """4423978037: comparison normalization must be symmetric, not replay edits."""
    messages = []
    for index, (chunks, phase) in enumerate(zip(parts, ("commentary", "final_answer"))):
        item = _message("", phase, index * 2)
        item["content"] = [
            {"type": "output_text", "text": text, "annotations": []} for text in chunks
        ]
        messages.append(item)
    command = "printf 'Hello\n\n\nWorld\n\n\n\nAgain'"
    call = {
        "type": "function_call",
        "id": "fc_1",
        "name": "shell",
        "call_id": "call_1",
        "arguments": json.dumps({"command": command}),
    }
    msg = _reload(
        _generate(monkeypatch, provider, [messages[0], call, messages[1]], source),
        serialization,
    )
    for replay_provider in ("subscription", "sdk"):
        replay = _prepare(msg, replay_provider)
        assert replay[0] == {
            "role": "assistant",
            "content": "".join(parts[0]),
            "phase": "commentary",
        }
        assert replay[2] == {
            "role": "assistant",
            "content": "".join(parts[1]),
            "phase": "final_answer",
        }
        assert json.loads(replay[1]["arguments"]) == {"command": command}
        # Even normalization-equivalent whitespace edits must fail the digest.
        edited = msg.replace(
            content=msg.content.replace("Hello\n\n\nWorld", "Hello\n\nWorld", 1)
        )
        assert edited.content != msg.content
        assert all("phase" not in item for item in _prepare(edited, replay_provider))


@pytest.mark.parametrize("provider", ["subscription", "sdk", "sdk_nonstream"])
@pytest.mark.parametrize("with_call", [False, True])
@pytest.mark.parametrize("attachment", ["files", "file_hashes"])
def test_review_attachments_decline_text_only_replay(
    monkeypatch: pytest.MonkeyPatch,
    provider: str,
    with_call: bool,
    attachment: str,
) -> None:
    """4424180857: real SDK image preparation must not be bypassed by replay."""
    items = [_message("Hello", "commentary")]
    if with_call:
        items.append(
            {
                "type": "function_call",
                "name": "shell",
                "call_id": "call_1",
                "arguments": '{"command":"pwd"}',
            }
        )
    msg = _generate(monkeypatch, provider, items, "terminal")
    assert (msg.metadata or {}).get("responses_output")
    with TemporaryDirectory() as directory:
        image = Path(directory) / "pixel.png"
        image_data = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+jRZkAAAAASUVORK5CYII="
        image.write_bytes(base64.b64decode(image_data))
        attached = msg.replace(
            files=[image] if attachment == "files" else [],
            file_hashes={str(image): "changed"} if attachment == "file_hashes" else {},
        )
        # Compare actual provider preparation with ordinary current-content conversion.
        # Subscription's existing converter is text-only; do not claim image support.
        for replay_provider in ("sdk", "subscription"):
            actual = _prepare(attached, replay_provider)
            ordinary = _prepare(attached.replace(metadata=None), replay_provider)
            if replay_provider == "sdk" and attachment == "files":
                images = [
                    part
                    for item in actual
                    if isinstance(item.get("content"), list)
                    for part in item["content"]
                    if part.get("type") == "input_image"
                ]
                assert len(images) == 1
                assert images[0]["image_url"] == f"data:image/png;base64,{image_data}"
            assert actual == ordinary
            assert all("phase" not in item for item in actual)
            calls = [item for item in actual if item.get("type") == "function_call"]
            assert len(calls) == int(with_call)
            if with_call:
                assert json.loads(calls[0]["arguments"]) == {"command": "pwd"}
        # Preparation must not mutate the original message's attachments.
        assert attached.files == ([image] if attachment == "files" else [])


@pytest.mark.parametrize("provider", ["sdk", "subscription"])
@pytest.mark.parametrize("source", ["both", "terminal"])
def test_stream_message_boundaries_match_chat(
    monkeypatch: pytest.MonkeyPatch, provider: str, source: str
) -> None:
    first = _message("I will check ", "commentary")
    first["content"].append(
        {"type": "output_text", "text": "the files.", "annotations": []}
    )
    items = [first, _message("## Results", "final_answer", 1)]
    chat = _generate(monkeypatch, "sdk_nonstream", items, "terminal")
    streamed = _generate(monkeypatch, provider, items, source)

    assert streamed.content == chat.content == "I will check the files.\n## Results"
    assert _prepare(streamed, provider, with_call=False) == _prepare(
        chat, provider, with_call=False
    )
