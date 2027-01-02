import logging
import threading
import time
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import MagicMock, Mock, patch

import httpx2
import openai  # warm import cache before per-test 10s timeout
import openai._types  # warm openai._types (NOT_GIVEN) before per-test 10s timeout
import pytest
from openai.types.chat import ChatCompletionChunk
from pydantic import BaseModel

from gptme.config import get_config
from gptme.llm import llm_openai
from gptme.llm.llm_openai import (
    ContentPart,
    _content_to_responses_input,
    _make_responses_text_config,
    _maybe_apply_verbosity,
    _merge_tool_results_with_same_call_id,
    _messages_dicts_to_responses_input,
    _prepare_messages_for_api,
    _should_use_responses_api,
)
from gptme.llm.models import get_default_model, get_model, set_default_model
from gptme.llm.openai_responses import (
    ResponsesStreamError,
    _tool_spec_to_responses_tool,
)
from gptme.message import Message
from gptme.tools import ToolSpec, clear_tools, get_tool, init_tools
from gptme.tools.base import MAX_TOOL_DESCRIPTION_LENGTH

EXPECTED_SAVE_TOOL_DESCRIPTION = (
    "Create or overwrite a file with the given content.\n\n"
    "The path can be relative to the current directory, or absolute.\n"
    "If the current directory changes, the path will be relative to the new "
    "directory.\n\n"
    "### When to use save vs patch\n\n"
    "Use `save` for new files, full rewrites, or edits that touch most of a "
    "file.\n"
    "Use `patch` for targeted edits to existing files; it keeps surrounding "
    "content intact."
)


@pytest.fixture(autouse=True)
def reset_default_model():
    default_model = get_default_model() or get_config().get_env("MODEL")
    assert default_model, "No default model set in config or environment"
    yield
    set_default_model(default_model)


@pytest.fixture(autouse=True)
def reset_verbosity_warning_flag():
    """Reset the _verbosity_warned flag before each test to prevent cross-test interference."""
    original_flag = llm_openai._verbosity_warned
    llm_openai._verbosity_warned = False
    yield
    llm_openai._verbosity_warned = original_flag


def _collect_stream_result(generator):
    chunks: list[str] = []
    while True:
        try:
            chunks.append(next(generator))
        except StopIteration as exc:
            return "".join(chunks), exc.value


def test_openai_request_timeout_respects_subagent_deadline(monkeypatch) -> None:
    from gptme.llm.subagent_deadline import set_subagent_request_deadline

    now = 1000.0
    monkeypatch.setattr(llm_openai.time, "time", lambda: now)
    client = SimpleNamespace(timeout=60.0)
    set_subagent_request_deadline(now + 30.0)
    try:
        assert llm_openai._subagent_timeout_kwargs(client) == {"timeout": 30.0}
        now += 20.0
        assert llm_openai._subagent_timeout_kwargs(client) == {"timeout": 10.0}
    finally:
        set_subagent_request_deadline(None)


def test_openai_request_timeout_keeps_shorter_client_timeout(monkeypatch) -> None:
    from gptme.llm.subagent_deadline import set_subagent_request_deadline

    now = 1000.0
    monkeypatch.setattr(llm_openai.time, "time", lambda: now)
    client = SimpleNamespace(timeout=5.0)
    set_subagent_request_deadline(now + 30.0)
    try:
        assert llm_openai._subagent_timeout_kwargs(client) == {"timeout": 5.0}
    finally:
        set_subagent_request_deadline(None)


def test_openai_request_timeout_caps_each_httpx_phase(monkeypatch) -> None:
    from gptme.llm.subagent_deadline import set_subagent_request_deadline

    now = 1000.0
    monkeypatch.setattr(llm_openai.time, "time", lambda: now)
    client = SimpleNamespace(
        timeout=httpx2.Timeout(connect=2.0, read=15.0, write=5.0, pool=12.0)
    )
    set_subagent_request_deadline(now + 10.0)
    try:
        timeout = llm_openai._subagent_timeout_kwargs(client)["timeout"]
    finally:
        set_subagent_request_deadline(None)

    assert isinstance(timeout, httpx2.Timeout)
    assert timeout.connect == 2.0
    assert timeout.read == 10.0
    assert timeout.write == 5.0
    assert timeout.pool == 10.0


def test_subagent_timeout_caps_none_httpx_phases(monkeypatch) -> None:
    from gptme.llm.subagent_deadline import (
        set_subagent_request_deadline,
        subagent_request_timeout,
    )

    now = 1000.0
    monkeypatch.setattr(llm_openai.time, "time", lambda: now)
    set_subagent_request_deadline(now + 10.0)
    try:
        timeout = subagent_request_timeout(
            httpx2.Timeout(connect=2.0, read=None, write=5.0, pool=12.0)
        )
    finally:
        set_subagent_request_deadline(None)

    assert isinstance(timeout, httpx2.Timeout)
    assert (timeout.connect, timeout.read, timeout.write, timeout.pool) == (
        2.0,
        10.0,
        5.0,
        10.0,
    )


def test_subagent_request_timeout_without_deadline() -> None:
    from gptme.llm.subagent_deadline import (
        set_subagent_request_deadline,
        subagent_request_timeout,
    )

    set_subagent_request_deadline(None)
    try:
        assert subagent_request_timeout(60.0) is None
    finally:
        set_subagent_request_deadline(None)


def test_stalled_openai_subagent_request_releases_worker(monkeypatch) -> None:
    from gptme.llm.subagent_deadline import set_subagent_request_deadline

    max_time = 0.2
    request_started = threading.Event()
    request_calls = 0

    def stalled_response(**kwargs):
        nonlocal request_calls
        request_calls += 1
        timeout = kwargs["timeout"]
        assert 0 < timeout <= max_time
        request_started.set()
        threading.Event().wait(timeout)
        raise httpx2.ReadTimeout("fake provider stalled")

    mock_client = SimpleNamespace(
        responses=SimpleNamespace(create=stalled_response),
        timeout=60.0,
    )
    monkeypatch.setattr(llm_openai, "get_client", lambda _provider: mock_client)
    monkeypatch.setattr(llm_openai, "_is_proxy", lambda _client: False)

    def subagent_request():
        set_subagent_request_deadline(time.time() + max_time)
        try:
            return llm_openai.chat(
                [Message(role="user", content="Say hello.")],
                "openai/gpt-5",
                None,
            )
        finally:
            set_subagent_request_deadline(None)

    started = time.monotonic()
    with ThreadPoolExecutor(max_workers=1) as executor:
        future = executor.submit(subagent_request)
        assert request_started.wait(timeout=1.0)
        with pytest.raises(httpx2.ReadTimeout, match="fake provider stalled"):
            future.result(timeout=1.0)

    assert future.done()
    assert request_calls == 1
    assert time.monotonic() - started < 1.0


def test_openai_request_timeout_rejects_expired_deadline(monkeypatch) -> None:
    from gptme.llm.subagent_deadline import set_subagent_request_deadline

    monkeypatch.setattr(llm_openai.time, "time", lambda: 1000.0)
    client = SimpleNamespace(timeout=60.0)
    set_subagent_request_deadline(999.0)
    try:
        with pytest.raises(TimeoutError, match="deadline expired"):
            llm_openai._subagent_timeout_kwargs(client)
    finally:
        set_subagent_request_deadline(None)


def test_openai_request_timeout_is_omitted_without_subagent_deadline() -> None:
    assert llm_openai._subagent_timeout_kwargs(SimpleNamespace()) == {}


@pytest.mark.parametrize("consume_all", [False, True], ids=["early-close", "eof"])
def test_chat_completion_stream_closes_http_body(
    monkeypatch: pytest.MonkeyPatch, consume_all: bool
) -> None:
    class ResponseBody(httpx2.SyncByteStream):
        closed = False
        read_tail = False

        def __iter__(self) -> Iterator[bytes]:
            yield (
                b'data: {"id":"chat-1","object":"chat.completion.chunk",'
                b'"created":1,"model":"gpt-4o-mini","choices":[{"index":0,'
                b'"delta":{"content":"hello"},"finish_reason":null}]}\n\n'
            )
            self.read_tail = True
            yield (
                b'data: {"id":"chat-1","object":"chat.completion.chunk",'
                b'"created":1,"model":"gpt-4o-mini","choices":[{"index":0,'
                b'"delta":{},"finish_reason":"stop"}]}\n\n'
            )
            yield b"data: [DONE]\n\n"

        def close(self) -> None:
            self.closed = True

    body = ResponseBody()

    def respond(request: httpx2.Request) -> httpx2.Response:
        assert request.url.path == "/v1/chat/completions"
        return httpx2.Response(200, stream=body)

    with httpx2.Client(transport=httpx2.MockTransport(respond)) as http_client:
        sdk = openai.OpenAI(
            api_key="test", base_url="https://example.test/v1", http_client=http_client
        )
        create = sdk.chat.completions.create
        sdk_streams: list[openai.Stream[ChatCompletionChunk]] = []

        def retain_sdk_stream(**kwargs: Any) -> openai.Stream[ChatCompletionChunk]:
            # Keep the SDK iterator alive so collection cannot close the body.
            sdk_stream = cast(openai.Stream[ChatCompletionChunk], create(**kwargs))
            sdk_streams.append(sdk_stream)
            return sdk_stream

        monkeypatch.setattr(sdk.chat.completions, "create", retain_sdk_stream)
        monkeypatch.setattr(llm_openai, "get_client", lambda _provider: sdk)
        stream = llm_openai.stream(
            [Message("user", "Hello")], "openai/gpt-4o-mini", None
        )
        try:
            assert next(stream) == "hello"
            assert not body.closed
            if consume_all:
                assert list(stream) == []
            else:
                stream.close()
            assert body.closed
            assert body.read_tail is consume_all
        finally:
            stream.close()
            for sdk_stream in sdk_streams:
                sdk_stream.close()


def test_message_conversion():
    messages = [
        Message(role="system", content="Initial Message", pinned=True, hide=True),
        Message(role="system", content="Project prompt", hide=True),
        Message(role="user", content="First user prompt"),
    ]

    model = get_model("openai/gpt-4o")
    messages_dict, tools_dict = _prepare_messages_for_api(messages, model.full, None)

    assert tools_dict is None
    assert messages_dict == [
        {"role": "system", "content": [{"type": "text", "text": "Initial Message"}]},
        {"role": "system", "content": [{"type": "text", "text": "Project prompt"}]},
        {"role": "user", "content": [{"type": "text", "text": "First user prompt"}]},
    ]


def test_message_conversion_o1():
    messages = [
        Message(role="system", content="Initial Message", pinned=True, hide=True),
        Message(role="system", content="Project prompt", hide=True),
        Message(role="user", content="First user prompt"),
    ]

    model = get_model("openai/o1-mini")
    messages_dict, _ = _prepare_messages_for_api(messages, model.full, None)

    assert messages_dict == [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "<system>\nInitial Message\n</system>"}
            ],
        },
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "<system>\nProject prompt\n</system>"}
            ],
        },
        {"role": "user", "content": [{"type": "text", "text": "First user prompt"}]},
    ]


def test_message_conversion_without_tools():
    init_tools(allowlist=["save"])

    messages = [
        Message(role="system", content="Initial Message", pinned=True, hide=True),
        Message(role="system", content="Project prompt", hide=True),
        Message(role="user", content="First user prompt"),
        Message(
            role="assistant",
            content="<thinking>\nSomething\n</thinking>\n```save path.txt\nfile_content\n```",
        ),
        Message(role="system", content="Saved to toto.txt"),
    ]

    model = get_model("openai/gpt-4o")
    messages_dicts, _ = _prepare_messages_for_api(messages, model.full, None)

    assert messages_dicts == [
        {"role": "system", "content": [{"type": "text", "text": "Initial Message"}]},
        {"role": "system", "content": [{"type": "text", "text": "Project prompt"}]},
        {"role": "user", "content": [{"type": "text", "text": "First user prompt"}]},
        {
            "role": "assistant",
            "content": [
                {
                    "type": "text",
                    "text": "<thinking>\nSomething\n</thinking>\n```save path.txt\nfile_content\n```",
                }
            ],
        },
        {
            "role": "system",
            "content": [{"type": "text", "text": "Saved to toto.txt"}],
        },
    ]


def test_message_conversion_with_tools():
    init_tools(allowlist=["save"])

    messages = [
        Message(role="user", content="First user prompt"),
        Message(
            role="assistant",
            content='<thinking>\nSomething\n</thinking>\n@save(tool_call_id): {"path": "path.txt", "content": "file_content"}',
        ),
        Message(role="system", content="Saved to toto.txt", call_id="tool_call_id"),
        Message(role="user", content="Second user prompt"),
        Message(
            role="assistant",
            content='\n@save(tool_call_id): {"path": "path.txt", "content": "file_content"}',
        ),
        Message(role="system", content="Saved to toto.txt", call_id="tool_call_id"),
        Message(role="system", content="(Modified by user)", call_id="tool_call_id"),
    ]

    tool_save = get_tool("save")
    assert tool_save

    model = get_model("openai/gpt-4o")
    messages_dicts, tools_dict = _prepare_messages_for_api(
        messages, model.full, [tool_save]
    )

    assert tools_dict == [
        {
            "type": "function",
            "function": {
                "name": "save",
                "description": EXPECTED_SAVE_TOOL_DESCRIPTION,
                "parameters": {
                    "type": "object",
                    "properties": {
                        "path": {
                            "type": "string",
                            "description": "The path of the file",
                        },
                        "content": {
                            "type": "string",
                            "description": "The content to save",
                        },
                    },
                    "required": ["path", "content"],
                    "additionalProperties": False,
                },
                "strict": True,
            },
        }
    ]

    assert messages_dicts == [
        {"role": "user", "content": [{"type": "text", "text": "First user prompt"}]},
        {
            "role": "assistant",
            "content": [
                {"type": "text", "text": "<thinking>\nSomething\n</thinking>\n"}
            ],
            "tool_calls": [
                {
                    "id": "tool_call_id",
                    "type": "function",
                    "function": {
                        "name": "save",
                        "arguments": '{"path": "path.txt", "content": "file_content"}',
                    },
                }
            ],
        },
        {
            "role": "tool",
            "content": [{"type": "text", "text": "Saved to toto.txt"}],
            "tool_call_id": "tool_call_id",
        },
        {"role": "user", "content": [{"type": "text", "text": "Second user prompt"}]},
        {
            "role": "assistant",
            "tool_calls": [
                {
                    "id": "tool_call_id",
                    "type": "function",
                    "function": {
                        "name": "save",
                        "arguments": '{"path": "path.txt", "content": "file_content"}',
                    },
                }
            ],
        },
        {
            "role": "tool",
            # Multiple tool messages with the same call_id are merged; when all
            # parts are plain text the result is flattened to a string so that
            # strict providers (e.g. DeepSeek) accept the message.
            "content": "Saved to toto.txt\n\n(Modified by user)",
            "tool_call_id": "tool_call_id",
        },
    ]


def test_merge_tool_results_flattens_text_to_string():
    """Merged tool results with all-text parts must produce a plain string.

    DeepSeek (and DeepSeek via OpenRouter) requires tool message content to be a
    string, not an array of content parts.  When a single tool call yields
    multiple messages (e.g. stdout + stderr from pip install), the merge function
    must collapse pure-text arrays to a single "\n\n"-joined string.

    Regression test for https://github.com/gptme/gptme/issues/3459
    """
    call_id = "call_abc123"
    messages = [
        {"role": "tool", "content": "stdout output", "tool_call_id": call_id},
        {
            "role": "tool",
            "content": "WARNING: running pip as root",
            "tool_call_id": call_id,
        },
    ]
    result = _merge_tool_results_with_same_call_id(iter(messages))

    assert len(result) == 1, "Two messages with same call_id should be merged into one"
    merged = result[0]
    assert merged["role"] == "tool"
    assert merged["tool_call_id"] == call_id
    # Content must be a plain string (not a list) for strict providers like DeepSeek
    assert isinstance(merged["content"], str), (
        f"Merged tool content should be a string, got {type(merged['content'])}"
    )
    assert "stdout output" in merged["content"]
    assert "WARNING: running pip as root" in merged["content"]


def test_merge_tool_results_keeps_list_when_non_text_parts():
    """When merged parts include non-text content (e.g. images), keep array form."""
    call_id = "call_img456"
    image_part = {
        "type": "image_url",
        "image_url": {"url": "data:image/png;base64,abc"},
    }
    messages = [
        {
            "role": "tool",
            "content": [{"type": "text", "text": "see image:"}],
            "tool_call_id": call_id,
        },
        {"role": "tool", "content": [image_part], "tool_call_id": call_id},
    ]
    result = _merge_tool_results_with_same_call_id(iter(messages))

    assert len(result) == 1
    merged = result[0]
    # When a non-text part is present the content MUST stay as a list so the
    # image survives the round-trip.
    assert isinstance(merged["content"], list), (
        "Content with image parts should remain a list"
    )
    assert len(merged["content"]) == 2


def test_merge_tool_results_single_message_unchanged():
    """A single tool message (no merging needed) is passed through as-is."""
    call_id = "call_solo"
    messages = [
        {
            "role": "tool",
            "content": [{"type": "text", "text": "only output"}],
            "tool_call_id": call_id,
        },
    ]
    result = _merge_tool_results_with_same_call_id(iter(messages))

    assert len(result) == 1
    # Single-message case: content format is not changed by the merge function
    assert result[0] == messages[0]


def test_message_conversion_with_tool_and_non_tool():
    init_tools(allowlist=["save", "shell"])

    messages = [
        Message(role="user", content="First user prompt"),
        Message(
            role="assistant",
            content='\n@save(tool_call_id): {"path": "path.txt", "content": "file_content"}',
        ),
        Message(role="system", content="Saved to toto.txt", call_id="tool_call_id"),
        Message(
            role="assistant",
            content=(
                "The script `hello.py` has been created. "
                "Run it using the command:\n\n```shell\npython hello.py\n```\n"
            ),
        ),
        Message(
            role="system",
            content="Ran command: `python hello.py`\n\n `Hello, world!`\n\n",
        ),
    ]

    tool_save = get_tool("save")
    tool_shell = get_tool("shell")
    assert tool_save and tool_shell

    model = get_model("openai/gpt-4o")
    messages_dicts, _ = _prepare_messages_for_api(
        messages, model.full, [tool_save, tool_shell]
    )

    assert messages_dicts == [
        {"role": "user", "content": [{"type": "text", "text": "First user prompt"}]},
        {
            "role": "assistant",
            "tool_calls": [
                {
                    "id": "tool_call_id",
                    "type": "function",
                    "function": {
                        "name": "save",
                        "arguments": '{"path": "path.txt", "content": "file_content"}',
                    },
                }
            ],
        },
        {
            "role": "tool",
            "content": [{"type": "text", "text": "Saved to toto.txt"}],
            "tool_call_id": "tool_call_id",
        },
        {
            "role": "assistant",
            "content": [
                {
                    "type": "text",
                    "text": "The script `hello.py` has been created. Run it using the command:\n\n```shell\npython hello.py\n```\n",
                }
            ],
        },
        {
            "role": "system",
            "content": [
                {
                    "type": "text",
                    "text": "Ran command: `python hello.py`\n\n `Hello, world!`\n\n",
                }
            ],
        },
    ]


def test_handle_tools_buffers_non_tool_system_between_tool_calls_and_response():
    """Non-tool system messages between tool_calls and tool responses are buffered.

    DeepSeek and other strict APIs require that an assistant message with tool_calls
    be immediately followed by tool messages. A plain system message (no call_id)
    in between — e.g. a shellcheck warning emitted before the actual tool result —
    causes a 400 error. The fix buffers such messages and re-emits them after the
    tool responses.
    """
    init_tools(allowlist=["shell"])

    messages = [
        Message(role="user", content="Run a shell command"),
        Message(
            role="assistant",
            content='@shell(call_001): {"command": "echo hello"}',
        ),
        # Non-tool system message (e.g. shellcheck warning) — no call_id
        Message(role="system", content="Shellcheck found potential issues: SC2086"),
        # Actual tool result — has call_id
        Message(role="system", content="Output: hello", call_id="call_001"),
    ]

    tool_shell = get_tool("shell")
    assert tool_shell

    model = get_model("openai/gpt-4o")
    messages_dicts, _ = _prepare_messages_for_api(messages, model.full, [tool_shell])

    # The tool response must immediately follow the assistant tool_calls message.
    # The non-tool system message must appear AFTER the tool response.
    assert messages_dicts[0]["role"] == "user"
    assert messages_dicts[1]["role"] == "assistant"
    assert "tool_calls" in messages_dicts[1]
    # Index 2 must be the tool response, not the shellcheck warning
    assert messages_dicts[2]["role"] == "tool"
    assert messages_dicts[2]["tool_call_id"] == "call_001"
    # The buffered system message must appear after the tool response
    assert messages_dicts[3]["role"] == "system"
    content = messages_dicts[3]["content"]
    assert isinstance(content, list)
    first_part = content[0]
    assert isinstance(first_part, dict)
    assert first_part["text"] == "Shellcheck found potential issues: SC2086"


def test_handle_tools_buffers_system_until_all_parallel_tool_responses():
    """Buffered messages must not interrupt parallel tool responses."""
    init_tools(allowlist=["shell"])

    messages = [
        Message(role="user", content="Run two shell commands"),
        Message(
            role="assistant",
            content=(
                '@shell(call_001): {"command": "echo one"}\n'
                '@shell(call_002): {"command": "echo two"}'
            ),
        ),
        Message(role="system", content="Shellcheck warning"),
        Message(role="system", content="Output: one", call_id="call_001"),
        Message(role="system", content="Output: two", call_id="call_002"),
    ]

    tool_shell = get_tool("shell")
    assert tool_shell

    model = get_model("openai/gpt-4o")
    messages_dicts, _ = _prepare_messages_for_api(messages, model.full, [tool_shell])

    assert [message["role"] for message in messages_dicts] == [
        "user",
        "assistant",
        "tool",
        "tool",
        "system",
    ]
    assert messages_dicts[2]["tool_call_id"] == "call_001"
    assert messages_dicts[3]["tool_call_id"] == "call_002"


def test_message_conversion_tool_response_with_image():
    """Tool responses with image files should use follow-up user messages for images.

    When a tool response (system + call_id) has image file attachments (e.g. from
    view_image via ipython), the tool message itself must remain text-only (OpenAI
    tool messages only support text content), but the images should be forwarded as
    a follow-up user message so vision-capable models can still see them.
    """
    import tempfile
    from pathlib import Path

    init_tools(allowlist=["save"])

    with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as f:
        # Write minimal PNG header (just needs to exist and be readable)
        f.write(b"\x89PNG\r\n\x1a\n" + b"\x00" * 100)
        image_path = Path(f.name)

    try:
        messages = [
            Message(role="user", content="Can you view this image?"),
            Message(
                role="assistant",
                content='@ipython(call1): {"code": "view_image(\'/path/image.png\')"}',
            ),
            # Tool response with image file (like view_image returns)
            Message(
                role="system",
                content="Viewing image at `/path/image.png`\nImage size: 100x100, 0.1KB",
                call_id="call1",
                files=[image_path],
            ),
        ]

        tool_save = get_tool("save")
        assert tool_save

        model = get_model("openai/gpt-4o")
        messages_dicts, _ = _prepare_messages_for_api(messages, model.full, [tool_save])

        # The tool response (index 2) should be a "tool" message with text-only content
        tool_msg = messages_dicts[2]
        assert tool_msg["role"] == "tool", "Tool response must have role='tool'"
        assert tool_msg["tool_call_id"] == "call1"
        # Content should be a list of text parts only, no image_url parts
        content = tool_msg["content"]
        assert isinstance(content, list), "Tool message content must be a list"
        for part in content:
            if isinstance(part, dict):
                assert part.get("type") != "image_url", (
                    "Tool messages must not have images"
                )

        # A follow-up user message (index 3) should carry the image for vision models
        assert len(messages_dicts) == 4, (
            "Expected follow-up user message for tool response image"
        )
        followup_msg = messages_dicts[3]
        assert followup_msg["role"] == "user", (
            "Follow-up image message must be user role"
        )
        followup_content = followup_msg["content"]
        assert isinstance(followup_content, list)
        image_parts = [
            p
            for p in followup_content
            if isinstance(p, dict) and p.get("type") == "image_url"
        ]
        assert len(image_parts) == 1, "Follow-up message should have exactly one image"
    finally:
        image_path.unlink(missing_ok=True)


@pytest.mark.parametrize(
    ("name", "size", "reason"),
    [
        ("scan.tiff", 4, "only local PNG, JPEG, GIF and WebP"),
        ("scan.png", 20 * 1024 * 1024 + 1, "Image size exceeds 20MB"),
    ],
)
def test_message_conversion_tool_response_says_why_a_file_is_not_shown(
    tmp_path, name, size, reason
):
    """A vision model must learn why a picture did not arrive, and not that it lacks vision."""
    init_tools(allowlist=["save"])
    scan = tmp_path / name
    with scan.open("wb") as f:
        f.truncate(size)
    call = '@ipython(call1): {"code": "view_image(\'scan\')"}'
    messages = [
        Message(role="user", content="Can you view this image?"),
        Message(role="assistant", content=call),
        Message("system", "Viewing image", call_id="call1", files=[scan]),
    ]
    tool_save = get_tool("save")
    assert tool_save
    model = get_model("openai/gpt-4o")
    messages_dicts, _ = _prepare_messages_for_api(messages, model.full, [tool_save])
    assert messages_dicts[-1]["role"] == "user"
    content = str(messages_dicts[-1]["content"])
    assert reason in content
    assert name in content
    assert "Model doesn't support" not in content

    # The same file attached to a user message gets the same reason
    attached = [Message(role="user", content="What is this?", files=[scan])]
    messages_dicts, _ = _prepare_messages_for_api(attached, model.full, None)
    content = str(messages_dicts[-1]["content"])
    assert reason in content
    assert "Model doesn't support" not in content


def test_message_conversion_tool_response_with_image_no_vision():
    """Tool responses with images on non-vision models should not generate follow-up messages."""
    import tempfile
    from pathlib import Path

    init_tools(allowlist=["save"])

    with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as f:
        f.write(b"\x89PNG\r\n\x1a\n" + b"\x00" * 100)
        image_path = Path(f.name)

    try:
        messages = [
            Message(role="user", content="Can you view this image?"),
            Message(
                role="assistant",
                content='@ipython(call1): {"code": "view_image(\'/path/image.png\')"}',
            ),
            Message(
                role="system",
                content="Viewing image",
                call_id="call1",
                files=[image_path],
            ),
        ]

        tool_save = get_tool("save")
        assert tool_save

        # Use a model without vision support
        model = get_model("openai/gpt-3.5-turbo")
        messages_dicts, _ = _prepare_messages_for_api(messages, model.full, [tool_save])

        # No follow-up user message should be added for non-vision models
        assert len(messages_dicts) == 3, (
            "Non-vision model should not generate follow-up image message"
        )
        assert messages_dicts[2]["role"] == "tool"
        # The model must learn that the picture did not arrive.
        assert "doesn't support viewing" in str(messages_dicts[2]["content"])
        content = messages_dicts[2]["content"]
        assert isinstance(content, list)
        text = "".join(part["text"] for part in content if isinstance(part, dict))
        assert str(image_path) in text
    finally:
        image_path.unlink(missing_ok=True)


def test_timeout_default(monkeypatch):
    """Test that timeout uses NOT_GIVEN (client default) when LLM_API_TIMEOUT is not set."""
    from unittest.mock import Mock, patch

    from openai._types import NOT_GIVEN

    import gptme.llm.llm_openai as llm_openai
    from gptme.config import get_config

    # Set dummy API key for validation (client is mocked anyway)
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    # Clear any existing LLM_API_TIMEOUT config
    monkeypatch.delenv("LLM_API_TIMEOUT", raising=False)

    # Clear the clients cache to force re-initialization
    llm_openai.clients.clear()

    # Get config instance
    config = get_config()

    with patch("openai.OpenAI") as mock_openai:
        mock_client = Mock()
        mock_openai.return_value = mock_client

        # Initialize OpenAI provider
        llm_openai.init("openai", config)

        # Client construction is lazy; force materialization
        _ = llm_openai.get_client("openai").base_url

        # Verify OpenAI was called with NOT_GIVEN (uses client default)
        mock_openai.assert_called_once()
        call_kwargs = mock_openai.call_args[1]
        assert call_kwargs["timeout"] is NOT_GIVEN


def test_timeout_custom(monkeypatch):
    """Test that custom timeout is used when LLM_API_TIMEOUT is set."""
    from unittest.mock import Mock, patch

    import gptme.llm.llm_openai as llm_openai
    from gptme.config import get_config

    # Set dummy API key for validation (client is mocked anyway)
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    # Set custom timeout
    monkeypatch.setenv("LLM_API_TIMEOUT", "1800")

    # Clear the clients cache to force re-initialization
    llm_openai.clients.clear()

    # Get config instance
    config = get_config()

    with patch("openai.OpenAI") as mock_openai:
        mock_client = Mock()
        mock_openai.return_value = mock_client

        # Initialize OpenAI provider
        llm_openai.init("openai", config)

        # Client construction is lazy; force materialization
        _ = llm_openai.get_client("openai").base_url

        # Verify OpenAI was called with custom timeout
        mock_openai.assert_called_once()
        call_kwargs = mock_openai.call_args[1]
        assert call_kwargs["timeout"] == 1800.0


def test_timeout_all_providers(monkeypatch):
    """Test that timeout is passed to all OpenAI-compatible providers."""
    from typing import cast
    from unittest.mock import Mock, patch

    import gptme.llm.llm_openai as llm_openai
    from gptme.config import get_config
    from gptme.llm.models import Provider

    # Set custom timeout
    monkeypatch.setenv("LLM_API_TIMEOUT", "900")

    # Get config instance
    config = get_config()

    providers_to_test = ["openai", "openrouter", "groq", "deepseek", "xai"]

    for provider_str in providers_to_test:
        # Clear the clients cache
        llm_openai.clients.clear()

        # Cast to Provider type for mypy
        provider = cast(Provider, provider_str)

        with patch("openai.OpenAI") as mock_openai:
            mock_client = Mock()
            mock_openai.return_value = mock_client

            # Initialize provider
            try:
                llm_openai.init(provider, config)
            except Exception:
                # Skip providers that require additional config
                continue

            # Client construction is lazy; force materialization
            _ = llm_openai.get_client(provider).base_url

            # Verify timeout was passed
            if mock_openai.called:
                call_kwargs = mock_openai.call_args[1]
                assert call_kwargs["timeout"] == 900.0, (
                    f"Provider {provider} didn't receive correct timeout"
                )


def test_timeout_invalid_value(monkeypatch):
    """Test that invalid timeout values raise ValueError with clear message."""
    from unittest.mock import patch

    import pytest

    import gptme.llm.llm_openai as llm_openai
    from gptme.config import get_config

    # Set invalid timeout and dummy API key for test environment
    monkeypatch.setenv("LLM_API_TIMEOUT", "not-a-number")
    monkeypatch.setenv("OPENAI_API_KEY", "test-key-for-invalid-timeout-test")

    # Clear the clients cache
    llm_openai.clients.clear()

    # Get config instance
    config = get_config()

    # Should raise ValueError on invalid config
    with (
        patch("openai.OpenAI"),
        pytest.raises(ValueError, match="Invalid LLM_API_TIMEOUT"),
    ):
        llm_openai.init("openai", config)


def test_reinit_preserves_existing_base_url(monkeypatch):
    from types import SimpleNamespace

    import gptme.llm.llm_openai as llm_openai

    llm_openai.clients.clear()
    llm_openai.clients["openrouter"] = SimpleNamespace(  # type: ignore[assignment]
        base_url="https://openrouter.ai/api/v1"
    )

    captured: dict[str, str | None] = {}

    def fake_init_openai_client(provider, api_key, base_url=None, timeout=None):
        captured["provider"] = provider
        captured["api_key"] = api_key
        captured["base_url"] = base_url
        captured["timeout"] = str(timeout) if timeout is not None else None

    monkeypatch.setattr(llm_openai, "_init_openai_client", fake_init_openai_client)

    llm_openai.reinit("openrouter", "sk-or-test-12345678")

    assert captured == {
        "provider": "openrouter",
        "api_key": "sk-or-test-12345678",
        "base_url": "https://openrouter.ai/api/v1",
        "timeout": None,
    }


def test_message_conversion_gpt5_with_tool_results():
    """Test that gpt-5 models preserve tool result messages (system with call_id).

    This is a regression test for issue #650 where tool results were being
    incorrectly converted to user messages by _prep_o1, causing the API
    to fail with "No tool output found for function call".
    """
    init_tools(allowlist=["save"])

    messages = [
        Message(role="system", content="System prompt", hide=True),
        Message(role="user", content="Save something to file.txt"),
        # Tool call from assistant (in tool format)
        Message(
            role="assistant",
            content='@save(call_123): {"path": "file.txt", "content": "test"}',
        ),
        # Tool result (system message with call_id)
        Message(role="system", content="Saved to file.txt", call_id="call_123"),
    ]

    # Test with gpt-5 model (uses _prep_o1)
    model = get_model("openai/gpt-5")
    save_tool = get_tool("save")
    assert save_tool is not None, "save tool not found"
    messages_dict, tools_dict = _prepare_messages_for_api(
        messages, model.full, [save_tool]
    )

    # Convert to list for indexing
    messages_list = list(messages_dict)

    # Verify that:
    # 1. Regular system message is converted to user message
    # 2. Tool result (system with call_id) is converted to tool message
    assert messages_list[0]["role"] == "user"  # System prompt -> user
    content_0 = messages_list[0]["content"]
    assert isinstance(content_0, list)
    first_part = content_0[0]
    assert isinstance(first_part, dict)
    assert "<system>" in first_part["text"]

    assert messages_list[1]["role"] == "user"  # User message stays user

    assert messages_list[2]["role"] == "assistant"  # Assistant with tool call
    assert "tool_calls" in messages_list[2]
    assert messages_list[2]["tool_calls"][0]["id"] == "call_123"

    # The critical assertion: tool result should be role="tool", not role="user"
    assert messages_list[3]["role"] == "tool"  # Tool result preserved!
    assert messages_list[3]["tool_call_id"] == "call_123"
    content_3 = messages_list[3]["content"]
    assert isinstance(content_3, list)
    first_part_3 = content_3[0]
    assert isinstance(first_part_3, dict)
    assert first_part_3["text"] == "Saved to file.txt"


def test_chat_uses_responses_api_for_gpt5_by_default(monkeypatch):
    from openai.types.responses.response_usage import ResponseUsage

    fake_response = SimpleNamespace(
        output=[
            SimpleNamespace(
                type="reasoning",
                summary=[SimpleNamespace(text="Need no extra tools.")],
                content=None,
            ),
            SimpleNamespace(
                type="message",
                content=[
                    SimpleNamespace(type="output_text", text="Hello from Responses")
                ],
            ),
        ],
        usage=ResponseUsage.model_validate(
            {
                "input_tokens": 120,
                "input_tokens_details": {"cached_tokens": 20, "cache_write_tokens": 0},
                "output_tokens": 30,
                "output_tokens_details": {"reasoning_tokens": 10},
                "total_tokens": 150,
            }
        ),
    )
    responses_create = Mock(return_value=fake_response)
    mock_client = SimpleNamespace(
        responses=SimpleNamespace(create=responses_create),
        chat=SimpleNamespace(completions=SimpleNamespace(create=Mock())),
        timeout=60.0,
    )

    monkeypatch.setattr(llm_openai, "get_client", lambda provider: mock_client)
    monkeypatch.setattr(llm_openai, "_is_proxy", lambda client: False)

    from gptme.llm.subagent_deadline import set_subagent_request_deadline

    now = 1000.0
    monkeypatch.setattr(llm_openai.time, "time", lambda: now)
    set_subagent_request_deadline(now + 30.0)
    try:
        result, metadata = llm_openai.chat(
            [
                Message(role="system", content="You are concise."),
                Message(role="user", content="Say hello."),
            ],
            "openai/gpt-5",
            None,
        )
    finally:
        set_subagent_request_deadline(None)

    # Reasoning summary is embedded as a <think> block, consistent with the
    # streaming path and the Anthropic provider (instead of being dropped).
    assert result == "<think>\nNeed no extra tools.\n</think>\nHello from Responses"
    assert metadata is not None
    assert metadata["usage"]["input_tokens"] == 100
    assert metadata["usage"]["output_tokens"] == 30
    responses_create.assert_called_once()
    kwargs = responses_create.call_args.kwargs
    assert kwargs["model"] == "gpt-5"
    assert "instructions" not in kwargs  # see with_instructions
    assert kwargs["input"] == [
        {"role": "developer", "content": "You are concise."},
        {"role": "user", "content": "Say hello."},
    ]
    assert kwargs["store"] is False
    assert kwargs["timeout"] == pytest.approx(30.0, abs=0.1)
    mock_client.chat.completions.create.assert_not_called()


@pytest.mark.parametrize("partial", [False, True])
def test_chat_rejects_failed_responses_and_counts_usage(
    monkeypatch: pytest.MonkeyPatch, partial: bool
) -> None:
    from openai.types.responses import Response

    message = {
        "type": "message",
        "content": [{"type": "output_text", "text": "private partial answer"}],
    }
    response = Response.model_construct(
        status="failed",
        instructions="private instructions",
        error={"code": "invalid_prompt", "message": "Invalid input"},
        output=[message] if partial else [],
        usage={"input_tokens": 10, "output_tokens": 2, "total_tokens": 12},
    )
    create = Mock(return_value=response)
    client = SimpleNamespace(responses=SimpleNamespace(create=create))
    monkeypatch.setattr(llm_openai, "get_client", lambda provider: client)
    monkeypatch.setattr(llm_openai, "_is_proxy", lambda client: False)
    record = Mock()
    monkeypatch.setattr(llm_openai, "record_llm_request", record)

    with pytest.raises(
        ResponsesStreamError, match="invalid_prompt.*Invalid input"
    ) as exc:
        llm_openai.chat([Message(role="user", content="Hello")], "openai/gpt-5", None)

    assert "private" not in str(exc.value)
    create.assert_called_once()
    record.assert_called_once()
    assert record.call_args.kwargs["success"] is False
    assert record.call_args.kwargs["total_tokens"] == 12


def test_chat_does_not_send_after_subagent_deadline_expires(monkeypatch) -> None:
    from gptme.llm.subagent_deadline import set_subagent_request_deadline

    responses_create = Mock()
    mock_client = SimpleNamespace(
        responses=SimpleNamespace(create=responses_create),
        timeout=60.0,
    )
    monkeypatch.setattr(llm_openai, "get_client", lambda _provider: mock_client)
    monkeypatch.setattr(llm_openai, "_is_proxy", lambda _client: False)
    monkeypatch.setattr(llm_openai.time, "time", lambda: 1000.0)
    set_subagent_request_deadline(999.0)
    try:
        with pytest.raises(TimeoutError, match="deadline expired"):
            llm_openai.chat(
                [Message(role="user", content="Say hello.")],
                "openai/gpt-5",
                None,
            )
    finally:
        set_subagent_request_deadline(None)

    responses_create.assert_not_called()


def test_chat_responses_api_formats_function_calls(monkeypatch):
    fake_response = SimpleNamespace(
        output=[
            SimpleNamespace(
                type="function_call",
                name="save",
                call_id="call_123",
                arguments='{"path":"note.txt","content":"hi"}',
            )
        ],
        usage=None,
    )
    responses_create = Mock(return_value=fake_response)
    mock_client = SimpleNamespace(
        responses=SimpleNamespace(create=responses_create),
        chat=SimpleNamespace(completions=SimpleNamespace(create=Mock())),
    )

    monkeypatch.setattr(llm_openai, "get_client", lambda provider: mock_client)
    monkeypatch.setattr(llm_openai, "_is_proxy", lambda client: False)

    result, metadata = llm_openai.chat(
        [Message(role="user", content="Save a note.")],
        "openai/gpt-5",
        None,
    )

    assert result == '@save(call_123): {"path":"note.txt","content":"hi"}'
    assert metadata is None
    responses_create.assert_called_once()
    mock_client.chat.completions.create.assert_not_called()


def test_chat_completions_embeds_reasoning_content(monkeypatch):
    """Chat Completions reasoning (DeepSeek/OpenRouter) is embedded, not dropped.

    Keeps the non-streaming path consistent with ``stream()`` and Anthropic,
    which both surface reasoning as a ``<think>`` block instead of discarding it.
    """
    completion = SimpleNamespace(
        usage=None,
        choices=[
            SimpleNamespace(
                finish_reason="stop",
                message=SimpleNamespace(
                    content="The answer is 4.",
                    tool_calls=None,
                    reasoning_content="Adding 2 and 2 gives 4.",
                ),
            )
        ],
    )
    raw_resp = SimpleNamespace(parse=lambda: completion, headers={})
    completions_create = Mock(return_value=raw_resp)
    mock_client = SimpleNamespace(
        chat=SimpleNamespace(
            completions=SimpleNamespace(
                with_raw_response=SimpleNamespace(create=completions_create)
            )
        ),
        timeout=60.0,
    )

    monkeypatch.setattr(llm_openai, "get_client", lambda provider: mock_client)
    monkeypatch.setattr(llm_openai, "_is_proxy", lambda client: False)
    monkeypatch.setattr(llm_openai, "_should_use_responses_api", lambda *args: False)

    from gptme.llm.subagent_deadline import set_subagent_request_deadline

    now = 1000.0
    monkeypatch.setattr(llm_openai.time, "time", lambda: now)
    set_subagent_request_deadline(now + 30.0)
    try:
        result, _ = llm_openai.chat(
            [Message(role="user", content="What is 2+2?")],
            "openai/gpt-4o",
            None,
        )
    finally:
        set_subagent_request_deadline(None)

    assert result == "<think>\nAdding 2 and 2 gives 4.\n</think>\n\nThe answer is 4."
    assert completions_create.call_args.kwargs["timeout"] == pytest.approx(
        30.0, abs=0.1
    )


def test_extract_responses_reasoning_prefers_summary_over_content():
    item = SimpleNamespace(
        summary=[SimpleNamespace(text="short summary")],
        content=[SimpleNamespace(text="full reasoning")],
    )
    assert llm_openai._extract_responses_reasoning(item) == "short summary"


def test_extract_responses_reasoning_falls_back_to_content():
    item = SimpleNamespace(
        summary=[],
        content=[SimpleNamespace(text="full reasoning")],
    )
    assert llm_openai._extract_responses_reasoning(item) == "full reasoning"


def test_content_to_responses_input_preserves_images():
    content: list[ContentPart | str] = [
        {"type": "text", "text": "Describe this image."},
        {
            "type": "image_url",
            "image_url": {"url": "data:image/png;base64,abc123"},
        },
    ]

    assert _content_to_responses_input(content) == [
        {"type": "input_text", "text": "Describe this image."},
        {
            "type": "input_image",
            "image_url": "data:image/png;base64,abc123",
            "detail": "auto",
        },
    ]


def test_messages_dicts_to_responses_input_collects_instructions_and_tool_events():
    instructions, items = _messages_dicts_to_responses_input(
        [
            {"role": "system", "content": "You are concise."},
            {"role": "system", "content": "Prefer bullet points."},
            {
                "role": "assistant",
                "content": "Saving now.",
                "tool_calls": [
                    {
                        "id": "call_123",
                        "type": "function",
                        "function": {
                            "name": "save",
                            "arguments": '{"path":"note.txt","content":"hi"}',
                        },
                    }
                ],
            },
            {
                "role": "tool",
                "content": "Saved to note.txt",
                "tool_call_id": "call_123",
            },
            {"role": "system", "content": "User edited file", "call_id": "call_123"},
            {"role": "user", "content": "What next?"},
        ]
    )

    assert instructions == "You are concise.\n\nPrefer bullet points."
    assert items == [
        {"role": "assistant", "content": "Saving now."},
        {
            "type": "function_call",
            "call_id": "call_123",
            "name": "save",
            "arguments": '{"path":"note.txt","content":"hi"}',
        },
        {
            "type": "function_call_output",
            "call_id": "call_123",
            "output": "Saved to note.txt",
        },
        {"role": "user", "content": "What next?"},
    ]


def test_tool_spec_to_responses_tool_warns_on_truncated_description(caplog):
    spec = ToolSpec(name="save", desc="x" * (MAX_TOOL_DESCRIPTION_LENGTH + 100))

    with caplog.at_level(logging.WARNING, logger="gptme.llm.openai_responses"):
        tool = _tool_spec_to_responses_tool(spec)

    assert tool["description"] == "x" * MAX_TOOL_DESCRIPTION_LENGTH
    assert "Description for tool `save` is too long" in caplog.text


def test_tool_spec_to_responses_tool_preserves_optional_shell_background() -> None:
    from gptme.tools.shell import tool as shell_tool

    result = _tool_spec_to_responses_tool(shell_tool)

    assert result["parameters"]["required"] == ["command"]
    assert result["parameters"]["properties"]["background"]["type"] == "boolean"
    assert result["strict"] is False


def test_tool_spec_to_responses_tool_preserves_all_required_behavior() -> None:
    from gptme.tools.base import Parameter

    spec = ToolSpec(
        name="test",
        desc="A test tool",
        parameters=[Parameter(name="command", type="string", required=True)],
    )

    result = _tool_spec_to_responses_tool(spec)

    assert result["parameters"]["required"] == ["command"]
    assert "strict" not in result


def test_llm_openai_all_excludes_private_responses_helpers():
    assert "_content_to_responses_input" not in llm_openai.__all__
    assert "_messages_dicts_to_responses_input" not in llm_openai.__all__


def test_should_use_responses_api_enabled_by_default(monkeypatch):
    """Responses API is on by default for supported models; off for unsupported or proxy."""
    monkeypatch.setattr(llm_openai, "_is_proxy", lambda client: False)

    client = cast(Any, SimpleNamespace())
    # gpt-5 supports Responses API → enabled by default
    assert (
        _should_use_responses_api("openai", get_model("openai/gpt-5"), client) is True
    )
    # gpt-4o does not have supports_responses_api=True → Chat Completions
    assert (
        _should_use_responses_api("openai", get_model("openai/gpt-4o"), client) is False
    )
    # Non-openai provider → Chat Completions
    assert (
        _should_use_responses_api("openrouter", get_model("openai/gpt-5"), client)
        is False
    )

    # Proxy → Chat Completions (proxy may not support Responses API format)
    monkeypatch.setattr(llm_openai, "_is_proxy", lambda client: True)
    assert (
        _should_use_responses_api("openai", get_model("openai/gpt-5"), client) is False
    )


def test_should_use_responses_api_can_be_disabled(monkeypatch):
    """GPTME_OPENAI_RESPONSES_API=0 forces Chat Completions even for supported models."""
    monkeypatch.setenv("GPTME_OPENAI_RESPONSES_API", "0")
    monkeypatch.setattr(llm_openai, "_is_proxy", lambda client: False)

    client = cast(Any, SimpleNamespace())
    assert (
        _should_use_responses_api("openai", get_model("openai/gpt-5"), client) is False
    )


def test_make_responses_text_config_includes_schema_and_verbosity(monkeypatch):
    class OutputSchema(BaseModel):
        answer: str

    monkeypatch.setattr(llm_openai, "OPENAI_VERBOSITY", "high")

    config = _make_responses_text_config(OutputSchema, get_model("openai/gpt-5"))

    assert config == {
        "format": {
            "type": "json_schema",
            "name": "OutputSchema",
            "schema": OutputSchema.model_json_schema(),
            "strict": True,
        },
        "verbosity": "high",
    }


@pytest.mark.parametrize("model_id", ["openai/gpt-6-sol", "openai/gpt-6.1-sol"])
def test_make_responses_text_config_includes_verbosity_for_gpt6(monkeypatch, model_id):
    monkeypatch.setattr(llm_openai, "OPENAI_VERBOSITY", "low")

    config = _make_responses_text_config(None, get_model(model_id))

    assert config == {"verbosity": "low"}


def test_stream_forwards_output_schema_to_responses_path(monkeypatch):
    class OutputSchema(BaseModel):
        answer: str

    seen: dict[str, Any] = {}

    def fake_stream_responses(
        messages,
        model,
        tools,
        model_meta,
        output_schema=None,
        max_tokens=None,
        temperature=None,
        top_p=None,
    ):
        seen["messages"] = messages
        seen["model"] = model
        seen["tools"] = tools
        seen["model_meta"] = model_meta
        seen["output_schema"] = output_schema
        seen["max_tokens"] = max_tokens
        if False:
            yield ""
        return None

    monkeypatch.setattr(llm_openai, "get_client", lambda provider: object())
    monkeypatch.setattr(llm_openai, "_is_proxy", lambda client: False)
    monkeypatch.setattr(llm_openai, "_should_use_responses_api", lambda *args: True)
    monkeypatch.setattr(llm_openai, "_stream_responses", fake_stream_responses)

    text, metadata = _collect_stream_result(
        llm_openai.stream(
            [Message(role="user", content="Return structured output.")],
            "openai/gpt-5",
            None,
            output_schema=OutputSchema,
            max_tokens=42,
        )
    )

    assert text == ""
    assert metadata is None
    assert seen["output_schema"] is OutputSchema
    assert seen["max_tokens"] == 42
    assert seen["model"] == "openai/gpt-5"


def test_stream_responses_includes_output_schema_in_text_config(monkeypatch):
    class OutputSchema(BaseModel):
        answer: str

    events = [
        SimpleNamespace(
            type="response.completed",
            response=SimpleNamespace(usage=None),
        ),
    ]
    responses_create = Mock(return_value=events)
    mock_client = SimpleNamespace(
        responses=SimpleNamespace(create=responses_create), timeout=60.0
    )

    monkeypatch.setattr(llm_openai, "get_client", lambda provider: mock_client)
    monkeypatch.setattr(llm_openai, "_is_proxy", lambda client: False)

    from gptme.llm.subagent_deadline import set_subagent_request_deadline

    now = 1000.0
    monkeypatch.setattr(llm_openai.time, "time", lambda: now)
    set_subagent_request_deadline(now + 30.0)
    try:
        text, metadata = _collect_stream_result(
            llm_openai._stream_responses(
                [Message(role="user", content="Return structured output.")],
                "openai/gpt-5",
                None,
                get_model("openai/gpt-5"),
                output_schema=OutputSchema,
            )
        )
    finally:
        set_subagent_request_deadline(None)

    assert text == ""
    assert metadata is None
    responses_create.assert_called_once()
    assert responses_create.call_args.kwargs["timeout"] == pytest.approx(30.0, abs=0.1)
    assert responses_create.call_args.kwargs["text"] == {
        "format": {
            "type": "json_schema",
            "name": "OutputSchema",
            "schema": OutputSchema.model_json_schema(),
            "strict": True,
        }
    }


def test_stream_responses_emits_function_calls_and_usage(monkeypatch):
    from openai.types.responses.response_usage import ResponseUsage

    usage = ResponseUsage.model_validate(
        {
            "input_tokens": 120,
            "input_tokens_details": {"cached_tokens": 20, "cache_write_tokens": 0},
            "output_tokens": 30,
            "output_tokens_details": {"reasoning_tokens": 10},
            "total_tokens": 150,
        }
    )
    events = [
        SimpleNamespace(
            type="response.output_item.added",
            output_index=0,
            item=SimpleNamespace(
                type="function_call", id="item_1", name="save", call_id="call_123"
            ),
        ),
        SimpleNamespace(
            type="response.function_call_arguments.delta",
            output_index=0,
            delta='{"path":"note.txt"',
        ),
        SimpleNamespace(
            type="response.function_call_arguments.delta",
            output_index=0,
            delta=',"content":"hi"}',
        ),
        SimpleNamespace(
            type="response.completed",
            response=SimpleNamespace(usage=usage),
        ),
    ]
    responses_create = Mock(return_value=events)
    mock_client = SimpleNamespace(responses=SimpleNamespace(create=responses_create))

    monkeypatch.setattr(llm_openai, "get_client", lambda provider: mock_client)
    monkeypatch.setattr(llm_openai, "_is_proxy", lambda client: False)

    text, metadata = _collect_stream_result(
        llm_openai._stream_responses(
            [Message(role="user", content="Save a note.")],
            "openai/gpt-5",
            None,
            get_model("openai/gpt-5"),
        )
    )

    assert text == '\n@save(call_123): {"path":"note.txt","content":"hi"}'
    assert metadata is not None
    assert metadata["usage"]["input_tokens"] == 100
    assert metadata["usage"]["output_tokens"] == 30
    responses_create.assert_called_once()


def test_stream_responses_removes_duplicate_thinking_text_when_reasoning_deltas_present(
    monkeypatch,
):
    events = [
        SimpleNamespace(
            type="response.reasoning_text.delta", delta="Need no extra tools."
        ),
        SimpleNamespace(
            type="response.output_text.delta",
            delta="<thinking>Need no extra tools.</thinking>Hello from Responses",
        ),
        SimpleNamespace(
            type="response.completed",
            response=SimpleNamespace(usage=None),
        ),
    ]
    responses_create = Mock(return_value=events)
    mock_client = SimpleNamespace(responses=SimpleNamespace(create=responses_create))

    monkeypatch.setattr(llm_openai, "get_client", lambda provider: mock_client)
    monkeypatch.setattr(llm_openai, "_is_proxy", lambda client: False)

    text, metadata = _collect_stream_result(
        llm_openai._stream_responses(
            [Message(role="user", content="Say hello.")],
            "openai/gpt-5",
            None,
            get_model("openai/gpt-5"),
        )
    )

    assert text == "<think>\nNeed no extra tools.\n</think>\nHello from Responses"
    assert metadata is None
    responses_create.assert_called_once()


def test_stream_responses_converts_split_thinking_tags_without_reasoning_deltas(
    monkeypatch,
):
    events = [
        SimpleNamespace(type="response.output_text.delta", delta="Hello <thin"),
        SimpleNamespace(
            type="response.output_text.delta",
            delta="king>plan</thinking> world",
        ),
        SimpleNamespace(
            type="response.completed",
            response=SimpleNamespace(usage=None),
        ),
    ]
    responses_create = Mock(return_value=events)
    mock_client = SimpleNamespace(responses=SimpleNamespace(create=responses_create))

    monkeypatch.setattr(llm_openai, "get_client", lambda provider: mock_client)
    monkeypatch.setattr(llm_openai, "_is_proxy", lambda client: False)

    text, metadata = _collect_stream_result(
        llm_openai._stream_responses(
            [Message(role="user", content="Think, then answer.")],
            "openai/gpt-5",
            None,
            get_model("openai/gpt-5"),
        )
    )

    assert text == "Hello <think>plan</think> world"
    assert metadata is None
    responses_create.assert_called_once()


def test_transform_msgs_for_groq():
    """Test that _transform_msgs_for_special_provider handles mixed content types."""
    from typing import Any

    from gptme.llm.llm_openai import _transform_msgs_for_special_provider
    from gptme.llm.models import ModelMeta

    # Create a mock Groq model
    groq_model = ModelMeta(
        provider="groq",
        model="llama-3.1-8b-instant",
        context=8192,
    )

    # Test with list content containing only text parts
    messages: list[dict[str, Any]] = [
        {
            "role": "system",
            "content": [
                {"type": "text", "text": "You are a helpful assistant."},
                {"type": "text", "text": "Be concise."},
            ],
        },
        {
            "role": "user",
            "content": "Hello",
        },
    ]

    result = list(_transform_msgs_for_special_provider(messages, groq_model))
    assert result[0]["content"] == "You are a helpful assistant.\n\nBe concise."
    assert result[1]["content"] == "Hello"

    # Test with mixed content (text and image) - images should be filtered out
    messages_with_image: list[dict[str, Any]] = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "What is in this image?"},
                {
                    "type": "image_url",
                    "image_url": {"url": "data:image/png;base64,abc"},
                },
            ],
        },
    ]

    result = list(_transform_msgs_for_special_provider(messages_with_image, groq_model))
    assert result[0]["content"] == "What is in this image?"


def test_transform_msgs_for_groq_no_content():
    """Test that messages without content key are passed through unchanged."""
    from typing import Any

    from gptme.llm.llm_openai import _transform_msgs_for_special_provider
    from gptme.llm.models import ModelMeta

    groq_model = ModelMeta(
        provider="groq",
        model="llama-3.1-8b-instant",
        context=8192,
    )

    # Tool call message without content key
    messages: list[dict[str, Any]] = [
        {
            "role": "assistant",
            "tool_calls": [
                {
                    "id": "call_123",
                    "type": "function",
                    "function": {"name": "get_weather", "arguments": "{}"},
                }
            ],
        },
    ]

    result = list(_transform_msgs_for_special_provider(messages, groq_model))
    assert "content" not in result[0]
    assert result[0]["tool_calls"] == messages[0]["tool_calls"]


def test_transform_msgs_for_groq_images_only():
    """Test that messages with only non-text content use placeholder."""
    from typing import Any

    from gptme.llm.llm_openai import _transform_msgs_for_special_provider
    from gptme.llm.models import ModelMeta

    groq_model = ModelMeta(
        provider="groq",
        model="llama-3.1-8b-instant",
        context=8192,
    )

    # Message with only image content
    messages: list[dict[str, Any]] = [
        {
            "role": "user",
            "content": [
                {
                    "type": "image_url",
                    "image_url": {"url": "data:image/png;base64,abc"},
                },
            ],
        },
    ]

    result = list(_transform_msgs_for_special_provider(messages, groq_model))
    assert result[0]["content"] == "[non-text content]"


def test_transform_msgs_for_deepseek_tool_calls():
    """Test that DeepSeek assistant messages with tool_calls get empty content field."""
    from typing import Any

    from gptme.llm.llm_openai import _transform_msgs_for_special_provider
    from gptme.llm.models import ModelMeta

    deepseek_model = ModelMeta(
        provider="deepseek",
        model="deepseek-reasoner",
        context=8192,
    )

    # Assistant message with tool_calls but no content (typical for deepseek-reasoner)
    messages: list[dict[str, Any]] = [
        {
            "role": "assistant",
            "tool_calls": [
                {
                    "id": "call_123",
                    "type": "function",
                    "function": {
                        "name": "get_weather",
                        "arguments": '{"location": "NYC"}',
                    },
                }
            ],
        },
    ]

    result = list(_transform_msgs_for_special_provider(messages, deepseek_model))

    # DeepSeek requires reasoning_content for assistant messages with tool_calls
    # Since we don't store reasoning_content, we add an empty reasoning_content field
    assert "reasoning_content" in result[0]
    assert result[0]["reasoning_content"] == ""
    assert result[0]["tool_calls"] == messages[0]["tool_calls"]


def test_transform_msgs_for_deepseek_tool_results():
    """Test that DeepSeek tool result messages are not affected."""
    from typing import Any

    from gptme.llm.llm_openai import _transform_msgs_for_special_provider
    from gptme.llm.models import ModelMeta

    deepseek_model = ModelMeta(
        provider="deepseek",
        model="deepseek-reasoner",
        context=8192,
    )

    # Tool result message without content
    messages: list[dict[str, Any]] = [
        {
            "role": "tool",
            "tool_call_id": "call_123",
            "content": "Weather is sunny",
        },
    ]

    result = list(_transform_msgs_for_special_provider(messages, deepseek_model))

    # Tool messages should pass through unchanged
    assert result[0] == messages[0]


def test_transform_msgs_for_openrouter_deepseek_array_tool_content():
    """Test that array-form tool result content is flattened for DeepSeek via OpenRouter.

    When _merge_tool_results_with_same_call_id merges multiple tool messages
    (e.g. stdout + stderr from pip install) it produces list-form content:
        {"role": "tool", "content": [{"type": "text", "text": "..."}, ...]}

    Direct deepseek provider handles this in the groq/deepseek branch.
    But deepseek-v4-flash arrives as provider="openrouter", so that branch is
    skipped and the array reaches DeepSeek, which rejects it with invalid_request.

    Regression test: gptme/gptme#3459 (6 invalid_request failures in 14 days).
    """
    from typing import Any

    from gptme.llm.llm_openai import _transform_msgs_for_special_provider
    from gptme.llm.models import ModelMeta

    # deepseek/deepseek-v4-flash is registered under provider="openrouter" in data.py
    openrouter_deepseek = ModelMeta(
        provider="openrouter",
        model="deepseek/deepseek-v4-flash",
        context=1_000_000,
        supports_reasoning=True,
    )

    # Array-form tool content as produced by _merge_tool_results_with_same_call_id
    messages: list[dict[str, Any]] = [
        {
            "role": "tool",
            "tool_call_id": "call_abc",
            "content": [
                {"type": "text", "text": "stdout: installing numpy"},
                {"type": "text", "text": "stderr: WARNING: running as root"},
            ],
        },
    ]

    result = list(_transform_msgs_for_special_provider(messages, openrouter_deepseek))

    # Array content must be flattened to a string — DeepSeek rejects list form
    assert result[0]["role"] == "tool"
    assert result[0]["tool_call_id"] == "call_abc"
    assert isinstance(result[0]["content"], str)
    assert "stdout: installing numpy" in result[0]["content"]
    assert "stderr: WARNING: running as root" in result[0]["content"]


def test_transform_msgs_for_openrouter_non_deepseek_array_tool_content_unchanged():
    """Non-DeepSeek OpenRouter models (e.g. Kimi) pass array tool content through unchanged."""
    from typing import Any

    from gptme.llm.llm_openai import _transform_msgs_for_special_provider
    from gptme.llm.models import ModelMeta

    # A non-DeepSeek OpenRouter model that also has supports_reasoning=True
    openrouter_kimi = ModelMeta(
        provider="openrouter",
        model="moonshot/moonshot-v1-8k",
        context=8192,
        supports_reasoning=True,
    )

    messages: list[dict[str, Any]] = [
        {
            "role": "tool",
            "tool_call_id": "call_xyz",
            "content": [
                {"type": "text", "text": "result text"},
            ],
        },
    ]

    result = list(_transform_msgs_for_special_provider(messages, openrouter_kimi))

    # Non-DeepSeek OpenRouter models: array content passes through unchanged
    assert result[0]["content"] == messages[0]["content"]


def test_transform_msgs_for_deepseek_reasoner_think_content_string():
    """Test that deepseek-reasoner assistant messages with <think> content and tool_calls
    get <think> extracted into reasoning_content, not embedded in content.

    This is the root cause of the tool-call loop: sending <think> tags embedded in
    content instead of the separate reasoning_content field causes deepseek-reasoner
    to misinterpret the conversation history and retry the same tool call.
    """
    from typing import Any

    from gptme.llm.llm_openai import _transform_msgs_for_special_provider
    from gptme.llm.models import ModelMeta

    deepseek_reasoner_model = ModelMeta(
        provider="deepseek",
        model="deepseek-reasoner",
        context=128_000,
        supports_reasoning=True,
    )

    # Typical assistant message after streaming: <think> block + tool call in content
    # (tool_calls field already extracted by _handle_tools, content retains <think> text)
    messages: list[dict[str, Any]] = [
        {
            "role": "assistant",
            "content": "<think>\nLet me install numpy.\n</think>\n\n",
            "tool_calls": [
                {
                    "id": "call_abc",
                    "type": "function",
                    "function": {
                        "name": "shell",
                        "arguments": '{"command": "pip install numpy"}',
                    },
                }
            ],
        },
    ]

    result = list(
        _transform_msgs_for_special_provider(messages, deepseek_reasoner_model)
    )

    assert len(result) == 1
    msg = result[0]
    # reasoning_content should contain the extracted reasoning, not empty string
    assert "reasoning_content" in msg
    assert "Let me install numpy." in msg["reasoning_content"]
    # content should be cleaned — no <think> tags
    assert "<think>" not in (msg.get("content") or "")
    assert "<think>" not in msg.get("reasoning_content", "")
    # tool_calls must be preserved
    assert msg["tool_calls"] == messages[0]["tool_calls"]


def test_transform_msgs_for_deepseek_reasoner_think_content_list():
    """Test that deepseek-reasoner assistant messages with list content containing
    <think> tags and tool_calls get <think> extracted into reasoning_content.

    _handle_tools returns content as a list when there is text before the tool call.
    """
    from typing import Any

    from gptme.llm.llm_openai import _transform_msgs_for_special_provider
    from gptme.llm.models import ModelMeta

    deepseek_reasoner_model = ModelMeta(
        provider="deepseek",
        model="deepseek-reasoner",
        context=128_000,
        supports_reasoning=True,
    )

    # content is a list (as produced by _handle_tools when there's text before the call)
    messages: list[dict[str, Any]] = [
        {
            "role": "assistant",
            "content": [
                {"type": "text", "text": "<think>\nReasoning here.\n</think>\n\n"}
            ],
            "tool_calls": [
                {
                    "id": "call_xyz",
                    "type": "function",
                    "function": {
                        "name": "shell",
                        "arguments": '{"command": "pip install numpy"}',
                    },
                }
            ],
        },
    ]

    result = list(
        _transform_msgs_for_special_provider(messages, deepseek_reasoner_model)
    )

    assert len(result) == 1
    msg = result[0]
    assert "reasoning_content" in msg
    assert "Reasoning here." in msg["reasoning_content"]
    assert "<think>" not in (msg.get("content") or "")
    assert msg["tool_calls"] == messages[0]["tool_calls"]


def test_transform_msgs_for_deepseek_chat_no_think_unchanged():
    """Test that deepseek-chat (non-reasoner) messages without <think> are unchanged."""
    from typing import Any

    from gptme.llm.llm_openai import _transform_msgs_for_special_provider
    from gptme.llm.models import ModelMeta

    deepseek_chat_model = ModelMeta(
        provider="deepseek",
        model="deepseek-chat",
        context=128_000,
    )

    # deepseek-chat doesn't generate <think> content; no content here = None case
    messages: list[dict[str, Any]] = [
        {
            "role": "assistant",
            "tool_calls": [
                {
                    "id": "call_123",
                    "type": "function",
                    "function": {"name": "shell", "arguments": '{"command": "ls"}'},
                }
            ],
        },
    ]

    result = list(_transform_msgs_for_special_provider(messages, deepseek_chat_model))

    assert len(result) == 1
    # reasoning_content: "" is still required even for deepseek-chat (PR #918)
    assert result[0]["reasoning_content"] == ""
    assert result[0]["tool_calls"] == messages[0]["tool_calls"]


# Tests for OpenAI retry logic
class TestOpenAIRetryLogic:
    """Tests for OpenAI API retry logic."""

    @pytest.mark.slow
    def test_handle_openai_transient_error_rate_limit(self):
        """Test that rate limit errors trigger retry."""
        from unittest.mock import MagicMock, patch

        from openai import RateLimitError

        from gptme.llm.llm_openai import _handle_openai_transient_error

        # Create a mock RateLimitError
        mock_response = MagicMock()
        mock_response.status_code = 429
        error = RateLimitError("Rate limit exceeded", response=mock_response, body=None)

        # Should not raise on first attempts (will sleep and return)
        with patch("time.sleep"):
            # On attempt 0 (not last attempt), should just sleep
            _handle_openai_transient_error(
                error, attempt=0, max_retries=3, base_delay=0.1
            )

    def test_handle_openai_transient_error_honors_retry_after(self):
        """Rate-limit retries use the provider's requested cooldown."""
        from unittest.mock import patch

        import httpx2
        from openai import RateLimitError

        from gptme.llm.llm_openai import _handle_openai_transient_error

        response = httpx2.Response(
            429,
            headers={"Retry-After": "12"},
            request=httpx2.Request("POST", "https://example.test/v1/chat"),
        )
        error = RateLimitError("Rate limit exceeded", response=response, body=None)

        with patch(
            "gptme.llm.llm_openai.backoff_wait", return_value=False
        ) as mock_wait:
            _handle_openai_transient_error(
                error, attempt=0, max_retries=3, base_delay=0.1
            )
        from gptme.llm.recovery import retry_wait_aborted

        mock_wait.assert_called_once_with(12, None, retry_wait_aborted)

    @pytest.mark.slow
    def test_handle_openai_transient_error_server_error(self):
        """Test that 5xx server errors trigger retry."""
        from unittest.mock import MagicMock, patch

        from openai import APIStatusError

        from gptme.llm.llm_openai import _handle_openai_transient_error

        # Create a mock 500 error
        mock_response = MagicMock()
        mock_response.status_code = 500
        error = APIStatusError(
            "Internal server error", response=mock_response, body=None
        )

        with patch("time.sleep"):
            # Should retry on 500 error
            _handle_openai_transient_error(
                error, attempt=0, max_retries=3, base_delay=0.1
            )

    @pytest.mark.parametrize(
        "error_name",
        [
            "RemoteProtocolError",
            "ReadError",
            "ConnectError",
            "ReadTimeout",
            "WriteTimeout",
            "PoolTimeout",
        ],
    )
    def test_handle_openai_transient_error_retries_httpx2_transport(self, error_name):
        """openai 3 streams over httpx2: its mid-stream transport errors retry."""
        from unittest.mock import patch

        import httpx2

        from gptme.llm.llm_openai import _handle_openai_transient_error

        error = getattr(httpx2, error_name)("peer closed connection")
        with patch("time.sleep"):
            # A non-retryable error is re-raised; returning means it will retry.
            _handle_openai_transient_error(
                error, attempt=0, max_retries=3, base_delay=0.1
            )

    def test_handle_openai_transient_error_raises_on_client_error(self):
        """Test that client errors (4xx except 429) are raised immediately."""
        from unittest.mock import MagicMock

        from openai import APIStatusError

        from gptme.llm.llm_openai import _handle_openai_transient_error

        # Create a mock 400 error (client error, not transient)
        mock_response = MagicMock()
        mock_response.status_code = 400
        error = APIStatusError("Bad request", response=mock_response, body=None)

        # Should raise immediately on 400 error (not transient)
        with pytest.raises(APIStatusError):
            _handle_openai_transient_error(
                error, attempt=0, max_retries=3, base_delay=0.1
            )

    def test_handle_openai_transient_error_raises_on_max_retries(self):
        """Test that error is raised after max retries."""
        from unittest.mock import MagicMock

        from openai import RateLimitError

        from gptme.llm.llm_openai import _handle_openai_transient_error

        mock_response = MagicMock()
        mock_response.status_code = 429
        error = RateLimitError("Rate limit exceeded", response=mock_response, body=None)

        # On final attempt, should raise
        with pytest.raises(RateLimitError):
            _handle_openai_transient_error(
                error, attempt=2, max_retries=3, base_delay=0.1
            )

    def test_handle_openai_transient_error_openrouter_overloaded(self):
        """Test that OpenRouter Anthropic 'Overloaded' errors trigger retry.

        OpenRouter proxies Anthropic models and may return overloaded errors
        with the message in the body rather than the message attribute.
        See: https://github.com/ErikBjare/bob/issues/287
        """
        from unittest.mock import MagicMock, patch

        from openai import APIStatusError

        from gptme.llm.llm_openai import _handle_openai_transient_error

        # Test with overload in body dict
        mock_response = MagicMock()
        mock_response.status_code = 400  # Not 5xx, to test body-based detection
        error = APIStatusError(
            "Error", response=mock_response, body={"error": "Overloaded"}
        )

        # Test retry path: on attempt 0, should back off (wait) and return (retry)
        with patch(
            "gptme.llm.llm_openai.backoff_wait", return_value=False
        ) as mock_wait:
            _handle_openai_transient_error(
                error, attempt=0, max_retries=3, base_delay=0.1
            )
            # Assert retry path was taken (backoff wait called = will retry)
            mock_wait.assert_called_once()

        # Test with overload in string representation
        error_str = APIStatusError("Overloaded", response=mock_response, body=None)

        with patch(
            "gptme.llm.llm_openai.backoff_wait", return_value=False
        ) as mock_wait:
            _handle_openai_transient_error(
                error_str, attempt=0, max_retries=3, base_delay=0.1
            )
            # Assert retry path was taken
            mock_wait.assert_called_once()

        # Test non-retry path: on last attempt, should raise the error
        with patch(
            "gptme.llm.llm_openai.backoff_wait", return_value=False
        ) as mock_wait:
            import pytest

            with pytest.raises(APIStatusError):
                _handle_openai_transient_error(
                    error, attempt=2, max_retries=3, base_delay=0.1
                )
            # On last attempt, should not back off (no retry)
            mock_wait.assert_not_called()

    def test_handle_openai_transient_error_plain_apierror_retried(self):
        """A plain openai.APIError from an in-stream error event is retried.

        OpenAI-compatible providers can send an error inside an HTTP-200 stream
        body ({"error": {...}}); the SDK raises openai.APIError rather than
        APIStatusError, so it must still hit the transient keyword check.
        """
        from unittest.mock import patch

        import httpx2
        from openai import APIError

        from gptme.llm.llm_openai import _handle_openai_transient_error

        request = httpx2.Request("POST", "https://example.test/v1/chat")
        error = APIError("Overloaded", request=request, body={"code": 502})

        with patch(
            "gptme.llm.llm_openai.backoff_wait", return_value=False
        ) as mock_wait:
            _handle_openai_transient_error(
                error, attempt=0, max_retries=3, base_delay=0.1
            )
        mock_wait.assert_called_once()

    def test_handle_openai_transient_error_plain_apierror_non_transient(self):
        """A non-transient plain openai.APIError is raised immediately."""
        import httpx2
        from openai import APIError

        from gptme.llm.llm_openai import _handle_openai_transient_error

        request = httpx2.Request("POST", "https://example.test/v1/chat")
        error = APIError("Invalid request", request=request, body={"code": 400})

        with pytest.raises(APIError):
            _handle_openai_transient_error(
                error, attempt=0, max_retries=3, base_delay=0.1
            )

    def test_handle_openai_transient_error_openrouter_402_diagnostic(self, caplog):
        """Test that OpenRouter 402 'insufficient credits' errors surface an
        actionable diagnostic before re-raising.

        OpenRouter reserves max_tokens + reasoning_budget worth of credits when
        max_tokens is omitted, so a partially-spent key can return 402 with an
        "affordable: X, requested: Y" body. Without a hint, the eval pipeline
        catches the APIStatusError silently and writes empty conversation.jsonl.
        See: https://github.com/gptme/gptme/issues/2383
        """
        import logging
        from unittest.mock import MagicMock

        import pytest
        from openai import APIStatusError

        from gptme.llm.llm_openai import _handle_openai_transient_error

        mock_response = MagicMock()
        mock_response.status_code = 402
        error = APIStatusError(
            "Payment required",
            response=mock_response,
            body={
                "error": {
                    "message": (
                        "This request requires more credits, or fewer "
                        "max_tokens. You requested up to 65536 tokens, but "
                        "can only afford 14993."
                    ),
                    "code": 402,
                }
            },
        )

        # 402 is non-transient → must raise immediately even on attempt 0
        with (
            caplog.at_level(logging.WARNING, logger="gptme.llm.llm_openai"),
            pytest.raises(APIStatusError),
        ):
            _handle_openai_transient_error(
                error, attempt=0, max_retries=3, base_delay=0.1
            )

        # The diagnostic must mention max_tokens so users can act on it.
        warning_messages = [
            r.message for r in caplog.records if r.levelno >= logging.WARNING
        ]
        assert any(
            "max_tokens" in msg.lower() and "402" in msg for msg in warning_messages
        ), (
            f"Expected an actionable 402 diagnostic mentioning max_tokens, got: {warning_messages}"
        )

    @staticmethod
    def _warnings_for(caplog, status: int, message: str) -> list[str]:
        import httpx2
        from openai import APIStatusError

        from gptme.llm.llm_openai import _handle_openai_transient_error

        response = httpx2.Response(status, request=httpx2.Request("POST", "http://x"))
        error = APIStatusError(
            f"Error code: {status} - {message}",
            response=response,
            body={"message": message},
        )
        with caplog.at_level("WARNING"), pytest.raises(APIStatusError):
            _handle_openai_transient_error(
                error, attempt=0, max_retries=3, base_delay=0.1
            )
        return [r.getMessage() for r in caplog.records]

    @pytest.mark.parametrize("reason_in_text", [True, False])
    @pytest.mark.parametrize(
        ("reason", "advice"),
        [
            ("Insufficient credits. Add more at https://example.com/C", "Top up"),
            # what gptme.ai sends: no reservation to lower
            (
                "Insufficient credits. Please add more credits to your account.",
                "Top up",
            ),
            (
                "This request requires more credits, or fewer max_tokens. You "
                "requested up to 65536 tokens, but can only afford 200.",
                "--max-tokens",
            ),
        ],
    )
    def test_out_of_credits_says_the_reason_once(
        self, caplog, reason, advice, reason_in_text
    ):
        """The warning advises; only the raised error quotes the provider.

        openai 3 leaves just the code in the text for some body shapes.
        """
        import httpx2
        from openai import APIStatusError

        from gptme.llm.llm_openai import _handle_openai_transient_error

        response = httpx2.Response(402, request=httpx2.Request("POST", "http://x"))
        error = APIStatusError(
            f"Error code: 402 - {reason}" if reason_in_text else "Error code: 402",
            response=response,
            body={"message" if reason_in_text else "detail": reason},
        )
        with (
            caplog.at_level("WARNING"),
            pytest.raises(APIStatusError) as raised,
        ):
            _handle_openai_transient_error(
                error, attempt=0, max_retries=3, base_delay=0.1
            )
        (warning,) = [r.getMessage() for r in caplog.records]
        assert advice in warning
        assert reason.lower() not in warning.lower()
        assert "{" not in warning
        assert str(raised.value).count(reason) == 1

    @pytest.mark.parametrize(
        "message",
        [
            "registry.ollama.ai/library/gemma:2b does not support tools",
            '"auto" tool choice requires --enable-auto-tool-choice and '
            "--tool-call-parser to be set",
        ],
    )
    def test_server_without_tool_calls_names_the_way_out(self, caplog, message):
        (warning,) = self._warnings_for(caplog, 400, message)
        assert "--tool-format markdown" in warning

    def test_handle_openai_transient_error_generic_402_no_diagnostic(self, caplog):
        """Test that a generic 402 (no OpenRouter hint keywords) does NOT emit the
        credits diagnostic, proving the detection branch is keyword-gated."""
        import logging
        from unittest.mock import MagicMock

        import pytest
        from openai import APIStatusError

        from gptme.llm.llm_openai import _handle_openai_transient_error

        mock_response = MagicMock()
        mock_response.status_code = 402
        error = APIStatusError(
            "Payment required",
            response=mock_response,
            body={"error": {"message": "Unauthorized.", "code": 402}},
        )

        with (
            caplog.at_level(logging.WARNING, logger="gptme.llm.llm_openai"),
            pytest.raises(APIStatusError),
        ):
            _handle_openai_transient_error(
                error, attempt=0, max_retries=3, base_delay=0.1
            )

        warning_messages = [
            r.message for r in caplog.records if r.levelno >= logging.WARNING
        ]
        assert not any("max_tokens" in msg.lower() for msg in warning_messages), (
            f"Generic 402 should NOT trigger credits diagnostic, got: {warning_messages}"
        )

    def test_handle_openai_transient_error_gateway_out_of_credits_402(self, caplog):
        """A gateway/proxy 402 reporting out-of-credits (e.g. the gptme.ai LLM
        gateway) surfaces an actionable diagnostic and re-raises without retry.

        This is distinct from the OpenRouter reservation case: the body has no
        "more credits / max_tokens" hints, just a plain out-of-credits message.
        See: https://github.com/gptme/gptme-cloud/issues/61
        """
        import logging
        from unittest.mock import MagicMock

        import pytest
        from openai import APIStatusError

        from gptme.llm.llm_openai import _handle_openai_transient_error

        mock_response = MagicMock()
        mock_response.status_code = 402
        error = APIStatusError(
            "Payment required",
            response=mock_response,
            body={
                "error": {
                    "message": "Insufficient credits remaining on your account.",
                    "code": 402,
                }
            },
        )

        # 402 is non-transient → must raise immediately even on attempt 0
        with (
            caplog.at_level(logging.WARNING, logger="gptme.llm.llm_openai"),
            pytest.raises(APIStatusError),
        ):
            _handle_openai_transient_error(
                error, attempt=0, max_retries=3, base_delay=0.1
            )

        warning_messages = [
            r.message for r in caplog.records if r.levelno >= logging.WARNING
        ]
        # Diagnostic should name the cause (credits) without claiming it's the
        # OpenRouter max_tokens reservation case.
        assert any(
            "credit" in msg.lower() and "402" in msg for msg in warning_messages
        ), f"Expected an out-of-credits 402 diagnostic, got: {warning_messages}"
        assert not any("max_tokens" in msg.lower() for msg in warning_messages), (
            f"Gateway out-of-credits 402 should not claim the OpenRouter "
            f"reservation cause, got: {warning_messages}"
        )

    @pytest.mark.slow
    def test_retry_decorator_retries_on_transient_error(self, monkeypatch):
        """Test that the retry decorator properly retries on transient errors."""
        from unittest.mock import MagicMock, patch

        from openai import RateLimitError

        from gptme.llm.llm_openai import retry_on_openai_error

        # Clear test max_retries override to test actual retry behavior
        monkeypatch.delenv("GPTME_TEST_MAX_RETRIES", raising=False)

        call_count = 0
        mock_response = MagicMock()
        mock_response.status_code = 429

        @retry_on_openai_error(max_retries=3, base_delay=0.01)
        def flaky_function():
            nonlocal call_count
            call_count += 1
            if call_count < 3:
                raise RateLimitError(
                    "Rate limit exceeded", response=mock_response, body=None
                )
            return "success"

        with patch("time.sleep"):
            result = flaky_function()

        assert result == "success"
        assert call_count == 3

    @pytest.mark.slow
    def test_retry_generator_decorator_retries_on_transient_error(self, monkeypatch):
        """Test that the generator retry decorator properly retries on transient errors."""
        from unittest.mock import MagicMock, patch

        from openai import RateLimitError

        from gptme.llm.llm_openai import retry_generator_on_openai_error

        # Clear test max_retries override to test actual retry behavior
        monkeypatch.delenv("GPTME_TEST_MAX_RETRIES", raising=False)

        call_count = 0
        mock_response = MagicMock()
        mock_response.status_code = 429

        @retry_generator_on_openai_error(max_retries=3, base_delay=0.01)
        def flaky_generator():
            nonlocal call_count
            call_count += 1
            if call_count < 2:
                raise RateLimitError(
                    "Rate limit exceeded", response=mock_response, body=None
                )
            yield "chunk1"
            yield "chunk2"
            return "metadata"

        with patch("time.sleep"):
            results = list(flaky_generator())

        assert results == ["chunk1", "chunk2"]
        assert call_count == 2

    @pytest.mark.slow
    def test_retry_generator_only_retries_before_yield(self, monkeypatch):
        """Test that retry_generator_on_openai_error only retries if no content has been yielded.

        This prevents duplicate output when an error occurs mid-stream.
        Issue: https://github.com/gptme/gptme/issues/1030 (Finding 6)
        """
        from unittest.mock import MagicMock, patch

        from openai import RateLimitError

        from gptme.llm.llm_openai import retry_generator_on_openai_error

        # Clear test max_retries override to test actual retry behavior
        monkeypatch.delenv("GPTME_TEST_MAX_RETRIES", raising=False)

        mock_response = MagicMock()
        mock_response.status_code = 429

        def make_rate_limit_error():
            return RateLimitError(
                "Rate limit exceeded", response=mock_response, body=None
            )

        # Test 1: Should retry when error occurs before any yield
        call_count = 0

        @retry_generator_on_openai_error(max_retries=3, base_delay=0.01)
        def gen_fails_before_yield():
            nonlocal call_count
            call_count += 1
            if call_count < 3:
                raise make_rate_limit_error()
            yield "success"

        with patch("time.sleep"):
            result = list(gen_fails_before_yield())

        assert result == ["success"], f"Expected ['success'], got {result}"
        assert call_count == 3, f"Expected 3 calls (2 retries), got {call_count}"

    def test_retry_generator_no_retry_after_yield(self, monkeypatch):
        """Test that retry_generator_on_openai_error does NOT retry after content has been yielded.

        This prevents duplicate output when an error occurs mid-stream.
        Issue: https://github.com/gptme/gptme/issues/1030 (Finding 6)
        """
        from unittest.mock import MagicMock, patch

        from openai import RateLimitError

        from gptme.llm.llm_openai import retry_generator_on_openai_error

        # Clear test max_retries override to test actual retry behavior
        monkeypatch.delenv("GPTME_TEST_MAX_RETRIES", raising=False)

        mock_response = MagicMock()
        mock_response.status_code = 429

        @retry_generator_on_openai_error(max_retries=3, base_delay=0.01)
        def gen_fails_after_yield():
            yield "chunk1"
            yield "chunk2"
            raise RateLimitError(
                "Rate limit exceeded", response=mock_response, body=None
            )

        # Should NOT retry when error occurs after yielding (would cause duplicates)
        collected = []
        with pytest.raises(RateLimitError), patch("time.sleep"):
            for chunk in gen_fails_after_yield():
                collected.append(chunk)  # noqa: PERF402

        # Should have received chunks before error, and NOT duplicated
        assert collected == [
            "chunk1",
            "chunk2",
        ], f"Expected ['chunk1', 'chunk2'], got {collected}"

    def test_retry_generator_preserves_return_value(self, monkeypatch):
        """Test that retry_generator_on_openai_error preserves generator return values."""
        from gptme.llm.llm_openai import retry_generator_on_openai_error

        # Clear test max_retries override
        monkeypatch.delenv("GPTME_TEST_MAX_RETRIES", raising=False)

        @retry_generator_on_openai_error(max_retries=3, base_delay=0.01)
        def gen_with_return():
            yield "chunk1"
            yield "chunk2"
            return {"metadata": "value"}

        gen = gen_with_return()
        chunks = []
        return_value = None
        try:
            while True:
                chunks.append(next(gen))
        except StopIteration as e:
            return_value = e.value

        assert chunks == ["chunk1", "chunk2"]
        assert return_value == {"metadata": "value"}


@pytest.mark.parametrize(
    "model",
    ["moonshot/kimi-k3", "moonshot/kimi-k3.1-pro", "moonshot/kimi-k3.2-flash"],
)
def test_prepare_kimi_k3_preserves_reasoning_across_turns(model):
    """K3 requires historical reasoning content even without a tool call."""
    messages = [
        Message(role="user", content="Solve this."),
        Message(
            role="assistant",
            content="<think>Work through it.</think>\nThe answer is 42.",
        ),
        Message(role="user", content="Check that answer."),
    ]

    result, _ = _prepare_messages_for_api(messages, model, None)

    assert result[1]["reasoning_content"] == "Work through it."
    assert result[1]["content"] == "The answer is 42."


@pytest.mark.parametrize(
    "model",
    ["moonshot/kimi-k3", "moonshot/kimi-k3.1-pro", "moonshot/kimi-k3.2-flash"],
)
def test_prepare_kimi_k3_preserves_reasoning_for_tool_calls(model):
    """K3 requires complete historical assistant messages on tool turns."""
    init_tools(allowlist=["shell"])
    shell = get_tool("shell")
    assert shell
    messages = [
        Message(role="user", content="List the files."),
        Message(
            role="assistant",
            content=(
                "<think>Inspect the directory first.</think>\n"
                '@shell(call_123): {"command": "ls"}'
            ),
        ),
        Message(role="system", content="README.md", call_id="call_123"),
    ]

    result, _ = _prepare_messages_for_api(messages, model, [shell])

    assert result[1]["reasoning_content"] == "Inspect the directory first."
    assert result[1].get("content") is None
    assert result[1]["tool_calls"][0]["id"] == "call_123"


def test_transform_msgs_for_openrouter_reasoning_tool_calls():
    """Test that OpenRouter reasoning models get empty reasoning_content for tool_calls.

    This fixes the error: "thinking is enabled but reasoning_content is missing
    in assistant tool call message" when using models like Moonshot AI Kimi K2.5
    with --tool-format tool.
    """
    from typing import Any

    from gptme.llm.llm_openai import _transform_msgs_for_special_provider
    from gptme.llm.models import ModelMeta

    # Moonshot AI Kimi model accessed via OpenRouter with reasoning support
    openrouter_reasoning_model = ModelMeta(
        provider="openrouter",
        model="moonshotai/kimi-k2.5",
        context=262_144,
        supports_reasoning=True,
    )

    # Assistant message with tool_calls but no content
    messages: list[dict[str, Any]] = [
        {
            "role": "assistant",
            "tool_calls": [
                {
                    "id": "call_123",
                    "type": "function",
                    "function": {
                        "name": "shell",
                        "arguments": '{"command": "ls"}',
                    },
                }
            ],
        },
    ]

    result = list(
        _transform_msgs_for_special_provider(messages, openrouter_reasoning_model)
    )

    # OpenRouter reasoning models need reasoning_content for assistant messages with tool_calls
    assert "reasoning_content" in result[0]
    assert result[0]["reasoning_content"] == ""
    assert result[0]["tool_calls"] == messages[0]["tool_calls"]


def test_transform_msgs_for_openrouter_non_reasoning():
    """Test that OpenRouter models without reasoning support are unchanged."""
    from typing import Any

    from gptme.llm.llm_openai import _transform_msgs_for_special_provider
    from gptme.llm.models import ModelMeta

    # Regular OpenRouter model without reasoning
    openrouter_model = ModelMeta(
        provider="openrouter",
        model="openai/gpt-4",
        context=128_000,
        supports_reasoning=False,
    )

    messages: list[dict[str, Any]] = [
        {
            "role": "assistant",
            "tool_calls": [
                {
                    "id": "call_123",
                    "type": "function",
                    "function": {
                        "name": "shell",
                        "arguments": '{"command": "ls"}',
                    },
                }
            ],
        },
    ]

    result = list(_transform_msgs_for_special_provider(messages, openrouter_model))

    # Non-reasoning models should NOT get reasoning_content added
    assert "reasoning_content" not in result[0]
    assert result[0]["tool_calls"] == messages[0]["tool_calls"]


def test_transform_msgs_extracts_reasoning_content():
    """Test that OpenRouter reasoning models extract thinking content from <think> tags."""
    from typing import Any

    from gptme.llm.llm_openai import _transform_msgs_for_special_provider
    from gptme.llm.models import ModelMeta

    openrouter_reasoning_model = ModelMeta(
        provider="openrouter",
        model="moonshotai/kimi-k2.5",
        context=262_144,
        supports_reasoning=True,
    )

    # Message with thinking content in <think> tags
    messages: list[dict[str, Any]] = [
        {
            "role": "assistant",
            "content": "<think>I need to run ls to list files</think>\n\nLet me check the files.",
            "tool_calls": [
                {
                    "id": "call_123",
                    "type": "function",
                    "function": {
                        "name": "shell",
                        "arguments": '{"command": "ls"}',
                    },
                }
            ],
        },
    ]

    result = list(
        _transform_msgs_for_special_provider(messages, openrouter_reasoning_model)
    )

    # Should extract the actual reasoning content
    assert "reasoning_content" in result[0]
    assert result[0]["reasoning_content"] == "I need to run ls to list files"

    # Should remove <think> tags from content to prevent context duplication
    assert result[0]["content"] == "Let me check the files."
    assert "<think>" not in result[0]["content"]


def test_transform_msgs_handles_list_content():
    """Test that OpenRouter reasoning models correctly handle list content (multi-modal messages).

    This fixes the error: "expected string or bytes-like object, got 'list'"
    when content is a list of content parts instead of a string.
    """
    from typing import Any

    from gptme.llm.llm_openai import _transform_msgs_for_special_provider
    from gptme.llm.models import ModelMeta

    openrouter_reasoning_model = ModelMeta(
        provider="openrouter",
        model="moonshotai/kimi-k2.5",
        context=262_144,
        supports_reasoning=True,
    )

    # Message with list content (multi-modal format)
    messages: list[dict[str, Any]] = [
        {
            "role": "assistant",
            "content": [
                {"type": "text", "text": "<think>Reasoning here</think>"},
                {"type": "text", "text": "Actual response content"},
            ],
            "tool_calls": [
                {
                    "id": "call_123",
                    "type": "function",
                    "function": {
                        "name": "shell",
                        "arguments": '{"command": "ls"}',
                    },
                }
            ],
        },
    ]

    result = list(
        _transform_msgs_for_special_provider(messages, openrouter_reasoning_model)
    )

    # Should extract reasoning from list content
    assert "reasoning_content" in result[0]
    assert result[0]["reasoning_content"] == "Reasoning here"

    # Content should be cleaned (reasoning extracted)
    result_content = result[0]["content"]
    assert isinstance(result_content, str)
    assert "<think>" not in result_content
    assert "Actual response content" in result_content


def test_transform_msgs_handles_string_list_content():
    """Test that list content with string items (not dicts) is handled correctly."""
    from typing import Any

    from gptme.llm.llm_openai import _transform_msgs_for_special_provider
    from gptme.llm.models import ModelMeta

    openrouter_reasoning_model = ModelMeta(
        provider="openrouter",
        model="moonshotai/kimi-k2.5",
        context=262_144,
        supports_reasoning=True,
    )

    # Message with list of strings (edge case)
    messages: list[dict[str, Any]] = [
        {
            "role": "assistant",
            "content": ["<think>Thinking</think>", "Response text"],
            "tool_calls": [
                {
                    "id": "call_456",
                    "type": "function",
                    "function": {
                        "name": "ipython",
                        "arguments": '{"code": "1+1"}',
                    },
                }
            ],
        },
    ]

    result = list(
        _transform_msgs_for_special_provider(messages, openrouter_reasoning_model)
    )

    # Should handle string list items
    assert "reasoning_content" in result[0]
    assert result[0]["reasoning_content"] == "Thinking"


def test_transform_msgs_openrouter_removes_empty_content():
    """Test that OpenRouter reasoning models remove content when it's empty after stripping
    <think> tags, to avoid provider errors (e.g. Z.AI/GLM rejects empty text content).

    Regression test for: 'messages[2].content[0].text:text cannot be empty'
    """
    from typing import Any

    from gptme.llm.llm_openai import _transform_msgs_for_special_provider
    from gptme.llm.models import ModelMeta

    # Z.AI GLM model accessed via OpenRouter with reasoning support
    openrouter_reasoning_model = ModelMeta(
        provider="openrouter",
        model="z-ai/glm-5",
        context=131_072,
        supports_reasoning=True,
    )

    # Assistant message where content is ONLY thinking (no actual text after stripping)
    # This happens when GLM outputs <think>reasoning</think> with no text response
    messages: list[dict[str, Any]] = [
        {
            "role": "assistant",
            "content": "<think>I should use IPython to compute primes</think>\n",
            "tool_calls": [
                {
                    "id": "call_123",
                    "type": "function",
                    "function": {
                        "name": "ipython",
                        "arguments": '{"code": "print([p for p in range(2, 50)])"}',
                    },
                }
            ],
        },
    ]

    result = list(
        _transform_msgs_for_special_provider(messages, openrouter_reasoning_model)
    )

    # Reasoning should be extracted
    assert "reasoning_content" in result[0]
    assert "IPython" in result[0]["reasoning_content"]

    # Content should be REMOVED (not set to empty string) to avoid provider rejection
    assert "content" not in result[0], (
        "Empty content should be removed to avoid Z.AI/GLM rejection of empty text"
    )


def test_merge_consecutive_preserves_files():
    """Test that _merge_consecutive preserves files when merging messages.

    This is critical for OpenRouter models with supports_reasoning=True,
    which use _prep_deepseek_reasoner which calls _merge_consecutive.
    If files (like images) are not preserved, vision features break.
    """
    from pathlib import Path

    from gptme.llm.llm_openai import _merge_consecutive
    from gptme.message import Message

    # Simulate what happens with _prep_o1 + _merge_consecutive:
    # System messages become user messages, then get merged with the actual user message
    system_as_user1 = Message(
        "user",
        "<system>You are a helpful assistant</system>",
    )
    system_as_user2 = Message(
        "user",
        "<system>Context files here</system>",
    )
    user_with_image = Message(
        "user",
        "/path/to/image.png",
        files=[Path("/path/to/image.png")],
        file_hashes={"/path/to/image.png": "abc123"},
    )

    # Merge all three consecutive user messages
    msgs = [system_as_user1, system_as_user2, user_with_image]
    merged = list(_merge_consecutive(msgs))

    # Should result in a single merged message
    assert len(merged) == 1
    merged_msg = merged[0]

    # The image file should be preserved
    assert len(merged_msg.files) == 1
    assert Path("/path/to/image.png") in merged_msg.files

    # File hashes should be preserved
    assert merged_msg.file_hashes.get("/path/to/image.png") == "abc123"

    # All content should be merged
    assert "<system>You are a helpful assistant</system>" in merged_msg.content
    assert "<system>Context files here</system>" in merged_msg.content
    assert "/path/to/image.png" in merged_msg.content


def test_prep_deepseek_reasoner_preserves_image_files():
    """Test that _prep_deepseek_reasoner preserves image files.

    This is the actual flow for OpenRouter reasoning models like Claude Opus.
    """
    from pathlib import Path

    from gptme.llm.llm_openai import _prep_deepseek_reasoner
    from gptme.message import Message

    # Simulate a typical conversation start:
    # 1. Main system prompt
    # 2. Context files system message
    # 3. User message with pasted image
    messages = [
        Message("system", "You are a helpful assistant."),
        Message("system", "## Context files\n- README.md"),
        Message("system", "Token budget: 200000"),
        Message(
            "user",
            "/path/to/screenshot.png",
            files=[Path("/path/to/screenshot.png")],
            file_hashes={"/path/to/screenshot.png": "hash123"},
        ),
    ]

    # Apply the deepseek reasoner prep (used for supports_reasoning models)
    result = list(_prep_deepseek_reasoner(messages))

    # Should have: first system message unchanged, then merged user messages
    assert len(result) == 2
    assert result[0].role == "system"  # First message unchanged
    assert result[1].role == "user"  # Merged user messages

    # The image file must be preserved in the merged user message
    assert len(result[1].files) == 1
    assert Path("/path/to/screenshot.png") in result[1].files
    assert result[1].file_hashes.get("/path/to/screenshot.png") == "hash123"


def test_merge_consecutive_does_not_merge_parallel_tool_results():
    """Regression: _merge_consecutive must NOT merge parallel tool results.

    DeepSeek 400s with "An assistant message with 'tool_calls' must be followed
    by tool messages responding to each 'tool_call_id'" when two consecutive
    tool result messages with *different* call_ids are merged into one that only
    carries the first call_id.  See gptme/gptme#3846.

    Tool results are stored as role="system" messages with a call_id.
    """
    from gptme.llm.llm_openai import _merge_consecutive
    from gptme.message import Message

    # Tool results are system messages with a call_id
    tool_result_0 = Message("system", "result 0", call_id="call_00")
    tool_result_1 = Message("system", "result 1", call_id="call_01")

    merged = list(_merge_consecutive([tool_result_0, tool_result_1]))

    # Both tool results must survive — merging drops the second call_id.
    assert len(merged) == 2
    assert merged[0].call_id == "call_00"
    assert merged[1].call_id == "call_01"


def test_merge_consecutive_still_merges_same_call_id():
    """Messages with the same call_id (multi-yield from one tool) can still merge."""
    from gptme.llm.llm_openai import _merge_consecutive
    from gptme.message import Message

    chunk1 = Message("system", "chunk1", call_id="call_00")
    chunk2 = Message("system", "chunk2", call_id="call_00")

    merged = list(_merge_consecutive([chunk1, chunk2]))

    assert len(merged) == 1
    assert merged[0].call_id == "call_00"
    assert "chunk1" in merged[0].content
    assert "chunk2" in merged[0].content


def test_merge_consecutive_merges_none_call_id():
    """Messages with no call_id (plain same-role content) can still merge."""
    from gptme.llm.llm_openai import _merge_consecutive
    from gptme.message import Message

    msg1 = Message("user", "hello")
    msg2 = Message("user", "world")

    merged = list(_merge_consecutive([msg1, msg2]))

    assert len(merged) == 1
    assert "hello" in merged[0].content
    assert "world" in merged[0].content


# --- Tests for extra_body (OpenRouter provider routing) ---


class TestExtraBody:
    """Tests for OpenRouter extra_body provider routing preferences."""

    @staticmethod
    def _make_model(model: str, **kwargs):
        from gptme.llm.models.types import ModelMeta

        return ModelMeta(
            provider=kwargs.pop("provider", "openrouter"),
            model=model,
            context=kwargs.pop("context", 128000),
            **kwargs,
        )

    def test_non_openrouter_returns_empty(self):
        from gptme.llm.llm_openai import extra_body

        meta = self._make_model("gpt-4o", provider="openai")
        result = extra_body("openai", meta)
        assert result == {}

    def test_openrouter_has_require_parameters(self):
        from gptme.llm.llm_openai import extra_body

        meta = self._make_model("anthropic/claude-sonnet-4-20250514")
        result = extra_body("openrouter", meta)
        assert result["provider"]["require_parameters"] is True

    def test_openrouter_has_data_collection_deny_by_default(self, monkeypatch):
        """All models default to data_collection='deny' for privacy."""
        from gptme.llm.llm_openai import extra_body

        monkeypatch.delenv("OPENROUTER_DATA_COLLECTION", raising=False)
        monkeypatch.delenv("GPTME_OPENROUTER_DATA_COLLECTION", raising=False)
        # Non-reasoning model
        meta = self._make_model("anthropic/claude-sonnet-4-20250514")
        result = extra_body("openrouter", meta)
        assert result["provider"]["data_collection"] == "deny"
        # Reasoning model — privacy constraints now apply regardless of reasoning
        meta_r = self._make_model(
            "deepseek/deepseek-v4-flash-0731", supports_reasoning=True
        )
        result_r = extra_body("openrouter", meta_r)
        assert result_r["provider"]["data_collection"] == "deny"

    def test_openrouter_provider_override_with_at_sign(self):
        from gptme.llm.llm_openai import extra_body

        meta = self._make_model("anthropic/claude-sonnet-4-20250514@anthropic")
        result = extra_body("openrouter", meta)
        prov = result["provider"]
        assert prov["order"] == ["anthropic"]
        assert prov["allow_fallbacks"] is False
        # Should still have require_parameters (non-reasoning model)
        assert prov["require_parameters"] is True

    def test_openrouter_provider_override_multi_pin(self, monkeypatch):
        """``model@a,b`` becomes an ordered allowlist with fallbacks disabled."""
        from gptme.llm.llm_openai import extra_body

        monkeypatch.delenv("OPENROUTER_PROVIDER_ORDER", raising=False)
        meta = self._make_model("deepseek/deepseek-v4-flash-0731@together, fireworks,")
        prov = extra_body("openrouter", meta)["provider"]
        assert prov["order"] == ["together", "fireworks"]
        assert prov["allow_fallbacks"] is False

    def test_openrouter_provider_order_env_default(self, monkeypatch):
        """OPENROUTER_PROVIDER_ORDER is the default allowlist when no pin is given."""
        from gptme.llm.llm_openai import extra_body

        monkeypatch.setenv("OPENROUTER_PROVIDER_ORDER", "fireworks,together")
        meta = self._make_model("deepseek/deepseek-v4-flash-0731")
        prov = extra_body("openrouter", meta)["provider"]
        assert prov["order"] == ["fireworks", "together"]
        assert prov["allow_fallbacks"] is False

    def test_openrouter_pin_beats_provider_order_env(self, monkeypatch):
        from gptme.llm.llm_openai import extra_body

        monkeypatch.setenv("OPENROUTER_PROVIDER_ORDER", "fireworks,together")
        meta = self._make_model("deepseek/deepseek-v4-flash-0731@deepseek")
        prov = extra_body("openrouter", meta)["provider"]
        assert prov["order"] == ["deepseek"]

    def test_openrouter_no_provider_override(self, monkeypatch):
        from gptme.llm.llm_openai import extra_body

        monkeypatch.delenv("OPENROUTER_PROVIDER_ORDER", raising=False)
        meta = self._make_model("anthropic/claude-sonnet-4-20250514")
        result = extra_body("openrouter", meta)
        prov = result["provider"]
        assert "order" not in prov
        assert "allow_fallbacks" not in prov

    def test_openrouter_usage_accounting(self):
        from gptme.llm.llm_openai import extra_body

        meta = self._make_model("openai/gpt-4o")
        result = extra_body("openrouter", meta)
        assert result["usage"] == {"include": True}

    def test_openrouter_reasoning_model(self):
        from gptme.llm.llm_openai import extra_body

        meta = self._make_model("openai/o3", supports_reasoning=True)
        result = extra_body("openrouter", meta)
        assert "reasoning" in result
        assert result["reasoning"]["enabled"] is True

    def test_openrouter_reasoning_model_has_require_parameters(self):
        """Reasoning models now also set require_parameters=True (fail toward privacy).

        As of 2026-09-09, 20+ hosts of common reasoning models (DeepSeek V4,
        GLM-5.3, etc.) support the reasoning parameter, so the constraint no
        longer eliminates all providers.  If it does, the caller retries with
        relaxed_privacy=True (see chat()/stream()).
        """
        from gptme.llm.llm_openai import extra_body

        meta = self._make_model(
            "deepseek/deepseek-v4-flash-0731", supports_reasoning=True
        )
        result = extra_body("openrouter", meta)
        assert "reasoning" in result
        assert result["provider"]["require_parameters"] is True

    def test_openrouter_non_reasoning_model_has_require_parameters(self):
        """Non-reasoning models should still set require_parameters=True."""
        from gptme.llm.llm_openai import extra_body

        meta = self._make_model("anthropic/claude-sonnet-4-20250514")
        result = extra_body("openrouter", meta)
        assert "reasoning" not in result
        assert result["provider"]["require_parameters"] is True

    def test_openrouter_relaxed_privacy_drops_require_parameters_keeps_deny(
        self, monkeypatch
    ):
        """relaxed_privacy=True drops require_parameters but PRESERVES data_collection=deny.

        The relaxed 404-fallback path only drops the require_parameters
        capability guard.  The deny-by-default data_collection policy is kept so
        a retry can never silently route prompts to a training host; relaxing
        data_collection requires an explicit OPENROUTER_DATA_COLLECTION override.
        """
        from gptme.llm.llm_openai import extra_body

        monkeypatch.delenv("OPENROUTER_DATA_COLLECTION", raising=False)
        monkeypatch.delenv("GPTME_OPENROUTER_DATA_COLLECTION", raising=False)
        meta = self._make_model(
            "deepseek/deepseek-v4-flash-0731", supports_reasoning=True
        )
        result = extra_body("openrouter", meta, relaxed_privacy=True)
        assert "require_parameters" not in result["provider"]
        # deny-by-default preserved even in the relaxed fallback path
        assert result["provider"]["data_collection"] == "deny"

    def test_openrouter_relaxed_privacy_honors_explicit_env_override(self, monkeypatch):
        """relaxed_privacy=True honours an explicit OPENROUTER_DATA_COLLECTION=allow override."""
        from gptme.llm.llm_openai import extra_body

        monkeypatch.setenv("OPENROUTER_DATA_COLLECTION", "allow")
        monkeypatch.delenv("GPTME_OPENROUTER_DATA_COLLECTION", raising=False)
        meta = self._make_model(
            "deepseek/deepseek-v4-flash-0731", supports_reasoning=True
        )
        result = extra_body("openrouter", meta, relaxed_privacy=True)
        assert "require_parameters" not in result["provider"]
        assert result["provider"]["data_collection"] == "allow"

    def test_openrouter_data_collection_env_override_allow(self, monkeypatch):
        from gptme.llm.llm_openai import extra_body

        monkeypatch.setenv("OPENROUTER_DATA_COLLECTION", "allow")
        meta = self._make_model("anthropic/claude-sonnet-4-20250514")
        result = extra_body("openrouter", meta)
        assert result["provider"]["data_collection"] == "allow"

    def test_openrouter_data_collection_env_override_deny(self, monkeypatch):
        from gptme.llm.llm_openai import extra_body

        monkeypatch.setenv("OPENROUTER_DATA_COLLECTION", "deny")
        meta = self._make_model("anthropic/claude-sonnet-4-20250514")
        result = extra_body("openrouter", meta)
        assert result["provider"]["data_collection"] == "deny"

    def test_openrouter_reasoning_model_has_data_collection_deny_by_default(
        self, monkeypatch
    ):
        """Reasoning models now default to data_collection='deny' (fail toward privacy).

        The earlier concern that the triple constraint (require_parameters +
        reasoning + data_collection=deny) would eliminate all OpenRouter providers
        no longer holds: as of 2026-09-09, 20+ hosts support reasoning and
        no-training policy simultaneously.  If a model has no matching host,
        OpenRouter returns 404 "No endpoints found" and gptme retries once with
        relaxed_privacy=True.
        """
        from gptme.llm.llm_openai import extra_body

        monkeypatch.delenv("OPENROUTER_DATA_COLLECTION", raising=False)
        monkeypatch.delenv("GPTME_OPENROUTER_DATA_COLLECTION", raising=False)
        meta = self._make_model(
            "deepseek/deepseek-v4-flash-0731", supports_reasoning=True
        )
        result = extra_body("openrouter", meta)
        assert "reasoning" in result
        assert result["provider"]["data_collection"] == "deny"

    def test_openrouter_data_collection_gptme_prefixed_env(self, monkeypatch):
        """GPTME_OPENROUTER_DATA_COLLECTION takes precedence over bare form."""
        from gptme.llm.llm_openai import extra_body

        monkeypatch.setenv("GPTME_OPENROUTER_DATA_COLLECTION", "allow")
        monkeypatch.delenv("OPENROUTER_DATA_COLLECTION", raising=False)
        meta = self._make_model("anthropic/claude-sonnet-4-20250514")
        result = extra_body("openrouter", meta)
        assert result["provider"]["data_collection"] == "allow"

    # --- Quantization routing tests ---

    def test_openrouter_no_quantization_by_default(self, monkeypatch):
        from gptme.llm.llm_openai import extra_body

        monkeypatch.delenv("OPENROUTER_QUANTIZATION", raising=False)
        monkeypatch.delenv("GPTME_OPENROUTER_QUANTIZATION", raising=False)
        meta = self._make_model("anthropic/claude-sonnet-4-20250514")
        result = extra_body("openrouter", meta)
        assert "quantizations" not in result["provider"]

    def test_openrouter_quantization_single(self, monkeypatch):
        from gptme.llm.llm_openai import extra_body

        monkeypatch.setenv("OPENROUTER_QUANTIZATION", "fp16")
        monkeypatch.delenv("GPTME_OPENROUTER_QUANTIZATION", raising=False)
        meta = self._make_model("anthropic/claude-sonnet-4-20250514")
        result = extra_body("openrouter", meta)
        assert result["provider"]["quantizations"] == ["fp16"]

    def test_openrouter_quantization_multiple(self, monkeypatch):
        from gptme.llm.llm_openai import extra_body

        monkeypatch.setenv("OPENROUTER_QUANTIZATION", "fp16,bf16,fp8")
        monkeypatch.delenv("GPTME_OPENROUTER_QUANTIZATION", raising=False)
        meta = self._make_model("anthropic/claude-sonnet-4-20250514")
        result = extra_body("openrouter", meta)
        assert result["provider"]["quantizations"] == ["fp16", "bf16", "fp8"]

    def test_openrouter_quantization_whitespace_handling(self, monkeypatch):
        from gptme.llm.llm_openai import extra_body

        monkeypatch.setenv("OPENROUTER_QUANTIZATION", " fp16 , int8 , int4 ")
        monkeypatch.delenv("GPTME_OPENROUTER_QUANTIZATION", raising=False)
        meta = self._make_model("anthropic/claude-sonnet-4-20250514")
        result = extra_body("openrouter", meta)
        assert result["provider"]["quantizations"] == ["fp16", "int8", "int4"]

    def test_openrouter_quantization_empty_string_ignored(self, monkeypatch):
        from gptme.llm.llm_openai import extra_body

        monkeypatch.setenv("OPENROUTER_QUANTIZATION", "")
        monkeypatch.delenv("GPTME_OPENROUTER_QUANTIZATION", raising=False)
        meta = self._make_model("anthropic/claude-sonnet-4-20250514")
        result = extra_body("openrouter", meta)
        assert "quantizations" not in result["provider"]

    def test_openrouter_quantization_gptme_prefixed_env(self, monkeypatch):
        """GPTME_OPENROUTER_QUANTIZATION takes precedence over bare form."""
        from gptme.llm.llm_openai import extra_body

        monkeypatch.setenv("GPTME_OPENROUTER_QUANTIZATION", "int4")
        monkeypatch.delenv("OPENROUTER_QUANTIZATION", raising=False)
        meta = self._make_model("anthropic/claude-sonnet-4-20250514")
        result = extra_body("openrouter", meta)
        assert result["provider"]["quantizations"] == ["int4"]

    def test_openrouter_quantization_all_openrouter_values_accepted(
        self, monkeypatch, caplog
    ):
        """Every level OpenRouter accepts passes through without a warning."""
        from gptme.llm.llm_openai import extra_body

        levels = "int4,int8,fp4,mxfp4,nvfp4,fp6,fp8,mxfp8,fp16,bf16,fp32,unknown"
        monkeypatch.setenv("OPENROUTER_QUANTIZATION", levels)
        monkeypatch.delenv("GPTME_OPENROUTER_QUANTIZATION", raising=False)
        meta = self._make_model("anthropic/claude-sonnet-4-20250514")
        with caplog.at_level("WARNING", logger="gptme.llm.llm_openai"):
            result = extra_body("openrouter", meta)
        assert result["provider"]["quantizations"] == levels.split(",")
        assert "Unknown OPENROUTER_QUANTIZATION" not in caplog.text

    def test_openrouter_quantization_unknown_value_warns(self, monkeypatch, caplog):
        from gptme.llm.llm_openai import extra_body

        monkeypatch.setenv("OPENROUTER_QUANTIZATION", "fp16,fp12")
        monkeypatch.delenv("GPTME_OPENROUTER_QUANTIZATION", raising=False)
        meta = self._make_model("anthropic/claude-sonnet-4-20250514")
        with caplog.at_level("WARNING", logger="gptme.llm.llm_openai"):
            result = extra_body("openrouter", meta)
        assert result["provider"]["quantizations"] == ["fp16", "fp12"]
        assert "Unknown OPENROUTER_QUANTIZATION value(s): fp12" in caplog.text


def _make_api_status_error(message: str, status_code: int, body: object = None):
    """Build an openai.APIStatusError without a real httpx.Response."""
    import httpx2
    from openai import APIStatusError

    response = httpx2.Response(
        status_code,
        request=httpx2.Request("POST", "https://openrouter.ai/api/v1/chat/completions"),
    )
    return APIStatusError(message, response=response, body=body)


class TestOpenRouterNoEndpointsError:
    """Tests for _is_openrouter_no_endpoints_error helper."""

    def test_detects_no_endpoints_in_message(self):
        from gptme.llm.llm_openai import _is_openrouter_no_endpoints_error

        e = _make_api_status_error(
            "No endpoints found that match your data policies",
            404,
            body={
                "error": {"message": "No endpoints found that match your data policies"}
            },
        )
        assert _is_openrouter_no_endpoints_error(e)

    def test_detects_no_providers_in_body(self):
        from gptme.llm.llm_openai import _is_openrouter_no_endpoints_error

        e = _make_api_status_error(
            "No providers available",
            404,
            body={"error": "No providers available for this model"},
        )
        assert _is_openrouter_no_endpoints_error(e)

    def test_matches_no_endpoints_on_400(self):
        """A 400 with the no-endpoints message matches (broadened beyond 404).

        The original code comment documented that the triple constraint
        "eliminates all available providers and causes 400 errors", so the
        fallback must also fire on a 400 that carries the no-endpoints signal.
        """
        from gptme.llm.llm_openai import _is_openrouter_no_endpoints_error

        e = _make_api_status_error(
            "No endpoints found",
            400,
            body={"error": "No endpoints found"},
        )
        assert _is_openrouter_no_endpoints_error(e)

    def test_does_not_match_other_400(self):
        from gptme.llm.llm_openai import _is_openrouter_no_endpoints_error

        e = _make_api_status_error(
            "Bad request",
            400,
            body={"error": "Unsupported parameter"},
        )
        assert not _is_openrouter_no_endpoints_error(e)

    def test_does_not_match_other_404(self):
        from gptme.llm.llm_openai import _is_openrouter_no_endpoints_error

        e = _make_api_status_error(
            "Model not found",
            404,
            body={"error": "Model not found"},
        )
        assert not _is_openrouter_no_endpoints_error(e)

    def test_does_not_match_non_api_error(self):
        from gptme.llm.llm_openai import _is_openrouter_no_endpoints_error

        assert not _is_openrouter_no_endpoints_error(ValueError("No endpoints"))
        assert not _is_openrouter_no_endpoints_error(RuntimeError("404"))


class TestOpenRouterPrivacyFallbackRetry:
    """Caller-level tests for the chat()/stream() relaxed-privacy retry.

    Regression guard for the Greptile finding that the fallback wiring was
    untested: chat()/stream() receiving an OpenRouter "No endpoints found" 404
    must retry strict-first then relaxed, keep data_collection=deny in the
    relaxed retry (never silently route to a training host), and only retry on
    the OpenRouter backend.
    """

    @pytest.fixture(autouse=True)
    def _clear_relaxed_memo(self):
        llm_openai._openrouter_relaxed_until.clear()
        yield
        llm_openai._openrouter_relaxed_until.clear()

    @staticmethod
    def _success_completion():
        from openai.types.completion_usage import CompletionUsage

        return SimpleNamespace(
            usage=CompletionUsage.model_validate(
                {
                    "prompt_tokens": 10,
                    "completion_tokens": 5,
                    "total_tokens": 15,
                }
            ),
            choices=[
                SimpleNamespace(
                    finish_reason="stop",
                    message=SimpleNamespace(
                        content="Hello",
                        tool_calls=None,
                        reasoning_content=None,
                    ),
                )
            ],
        )

    def _chat_error(self):
        return _make_api_status_error(
            "No endpoints found that match your data policies",
            404,
            body={
                "error": {"message": "No endpoints found that match your data policies"}
            },
        )

    def _setup_openrouter_chat(self, monkeypatch, side_effect):
        """Wire a mock openrouter chat-completions client with the given side_effect."""
        completions_create = Mock(side_effect=side_effect)
        mock_client = SimpleNamespace(
            chat=SimpleNamespace(
                completions=SimpleNamespace(
                    with_raw_response=SimpleNamespace(create=completions_create)
                )
            )
        )
        monkeypatch.setattr(llm_openai, "get_client", lambda provider: mock_client)
        monkeypatch.setattr(llm_openai, "_is_proxy", lambda client: False)
        monkeypatch.setattr(
            llm_openai, "_should_use_responses_api", lambda *args: False
        )
        return completions_create

    def test_chat_retries_relaxed_on_no_endpoints_and_keeps_deny(self, monkeypatch):
        """chat() retries once relaxed on a no-endpoints 404, keeping data_collection=deny."""
        completion = self._success_completion()
        raw_ok = SimpleNamespace(parse=lambda: completion, headers={})

        err = self._chat_error()
        calls = []

        def _create(**kwargs):
            calls.append(kwargs.get("extra_body", {}))
            if len(calls) == 1:
                raise err
            return raw_ok

        completions_create = self._setup_openrouter_chat(monkeypatch, _create)

        result, _ = llm_openai.chat(
            [Message(role="user", content="Hi")],
            "openrouter/deepseek/deepseek-v4-flash-0731",
            None,
        )

        # Strict-first, relaxed-second: two create calls
        assert completions_create.call_count == 2
        # First (strict) request had require_parameters + data_collection=deny
        assert calls[0]["provider"]["require_parameters"] is True
        assert calls[0]["provider"]["data_collection"] == "deny"
        # Relaxed retry drops require_parameters but keeps deny (privacy preserved)
        assert "require_parameters" not in calls[1]["provider"]
        assert calls[1]["provider"]["data_collection"] == "deny"
        assert result == "Hello"

    def test_chat_reraises_non_endpoint_error(self, monkeypatch):
        """chat() re-raises a 404 that is not an OpenRouter no-endpoints error."""
        other_err = _make_api_status_error(
            "Model not found",
            404,
            body={"error": "Model not found"},
        )
        calls = []

        def _create(**kwargs):
            calls.append(kwargs.get("extra_body", {}))
            raise other_err

        completions_create = self._setup_openrouter_chat(monkeypatch, _create)

        with pytest.raises(openai.APIStatusError):
            llm_openai.chat(
                [Message(role="user", content="Hi")],
                "openrouter/deepseek/deepseek-v4-flash-0731",
                None,
            )
        # No retry happened
        assert completions_create.call_count == 1

    def test_stream_retries_relaxed_on_no_endpoints_and_keeps_deny(self, monkeypatch):
        """stream() retries once relaxed on a no-endpoints 404, keeping data_collection=deny."""
        from gptme.message import Message

        err = self._chat_error()
        calls = []

        class _FakeStream:
            """Iterable that yields a single content chunk then ends."""

            response = SimpleNamespace(headers={})

            def __iter__(self):
                yield SimpleNamespace(
                    usage=None,
                    choices=[
                        SimpleNamespace(
                            finish_reason=None,
                            delta=SimpleNamespace(
                                reasoning_content=None,
                                reasoning=None,
                                content="Hello",
                                tool_calls=None,
                            ),
                        )
                    ],
                )
                yield SimpleNamespace(
                    usage=None,
                    choices=[
                        SimpleNamespace(
                            finish_reason="stop",
                            delta=SimpleNamespace(content=None, tool_calls=None),
                        )
                    ],
                )

        def _create(**kwargs):
            calls.append(kwargs.get("extra_body", {}))
            if len(calls) == 1:
                raise err
            return _FakeStream()

        mock_client = SimpleNamespace(
            chat=SimpleNamespace(completions=SimpleNamespace(create=_create))
        )
        monkeypatch.setattr(llm_openai, "get_client", lambda provider: mock_client)
        monkeypatch.setattr(llm_openai, "_is_proxy", lambda client: False)
        monkeypatch.setattr(
            llm_openai, "_should_use_responses_api", lambda *args: False
        )

        result = "".join(
            llm_openai.stream(
                [Message(role="user", content="Hi")],
                "openrouter/deepseek/deepseek-v4-flash-0731",
                None,
            )
        )

        # Strict-first, relaxed-second
        assert len(calls) == 2
        assert calls[0]["provider"]["require_parameters"] is True
        assert calls[0]["provider"]["data_collection"] == "deny"
        # Relaxed retry keeps deny (privacy preserved), only drops require_parameters
        assert "require_parameters" not in calls[1]["provider"]
        assert calls[1]["provider"]["data_collection"] == "deny"
        assert result == "Hello"

    def test_chat_remembers_relaxed_routing_for_next_request(self, monkeypatch):
        """After one no-endpoints 404, the next chat() goes straight to relaxed."""
        completion = self._success_completion()
        raw_ok = SimpleNamespace(parse=lambda: completion, headers={})
        err = self._chat_error()
        calls = []

        def _create(**kwargs):
            calls.append(kwargs.get("extra_body", {}))
            if len(calls) == 1:
                raise err
            return raw_ok

        self._setup_openrouter_chat(monkeypatch, _create)
        model = "openrouter/deepseek/deepseek-v4-flash-0731"
        llm_openai.chat([Message(role="user", content="Hi")], model, None)
        llm_openai.chat([Message(role="user", content="Again")], model, None)

        # strict (404), relaxed (ok), then relaxed directly: no second strict attempt
        assert len(calls) == 3
        assert calls[0]["provider"]["require_parameters"] is True
        assert "require_parameters" not in calls[2]["provider"]
        assert calls[2]["provider"]["data_collection"] == "deny"

    @pytest.mark.parametrize("next_request_fails", [False, True])
    def test_stream_remembers_relaxed_routing_for_next_request(
        self, monkeypatch, next_request_fails
    ):
        """A remembered stream starts relaxed and does not repeat its fallback."""
        from gptme.message import Message

        err = self._chat_error()
        calls = []

        class _FakeStream:
            response = SimpleNamespace(headers={})

            def __iter__(self):
                yield SimpleNamespace(
                    usage=None,
                    choices=[
                        SimpleNamespace(
                            finish_reason="stop",
                            delta=SimpleNamespace(
                                reasoning_content=None,
                                reasoning=None,
                                content="Hello",
                                tool_calls=None,
                            ),
                        )
                    ],
                )

        def _create(**kwargs):
            calls.append(kwargs.get("extra_body", {}))
            if len(calls) == 1 or (next_request_fails and len(calls) >= 3):
                raise err
            return _FakeStream()

        monkeypatch.setenv("GPTME_TEST_MAX_RETRIES", "1")
        mock_client = SimpleNamespace(
            chat=SimpleNamespace(completions=SimpleNamespace(create=_create))
        )
        monkeypatch.setattr(llm_openai, "get_client", lambda provider: mock_client)
        monkeypatch.setattr(llm_openai, "_is_proxy", lambda client: False)
        monkeypatch.setattr(
            llm_openai, "_should_use_responses_api", lambda *args: False
        )

        model = "openrouter/deepseek/deepseek-v4-flash-0731"
        assert (
            "".join(
                llm_openai.stream([Message(role="user", content="Hi")], model, None)
            )
            == "Hello"
        )
        if next_request_fails:
            with pytest.raises(openai.APIStatusError) as excinfo:
                list(
                    llm_openai.stream(
                        [Message(role="user", content="Again")], model, None
                    )
                )
            assert excinfo.value is err
        else:
            assert (
                "".join(
                    llm_openai.stream(
                        [Message(role="user", content="Again")], model, None
                    )
                )
                == "Hello"
            )

        # strict (404), relaxed (ok), then relaxed directly: no second strict attempt
        assert len(calls) == 3
        assert calls[0]["provider"]["require_parameters"] is True
        assert "require_parameters" not in calls[2]["provider"]
        assert calls[2]["provider"]["data_collection"] == "deny"

    def test_stream_abandoned_early_still_remembers_relaxed_routing(self, monkeypatch):
        """A consumer that stops reading early must still seed the memo.

        gptme-server breaks out of the stream once a tool call is complete,
        before the provider's terminal chunk. The memo must already be written
        by then, or every server turn repeats the strict 404 (gptme/gptme#5233,
        row 5).
        """
        from gptme.message import Message

        model = "openrouter/deepseek/deepseek-v4-flash-0731"
        key = "openrouter:deepseek/deepseek-v4-flash-0731"
        calls = []

        def _chunk(content, finish_reason=None):
            return SimpleNamespace(
                usage=None,
                choices=[
                    SimpleNamespace(
                        finish_reason=finish_reason,
                        delta=SimpleNamespace(
                            reasoning_content=None,
                            reasoning=None,
                            content=content,
                            tool_calls=None,
                        ),
                    )
                ],
            )

        class _FakeStream:
            response = SimpleNamespace(headers={})

            def __iter__(self):
                yield _chunk("Hello")
                yield _chunk(" world", finish_reason="stop")

            def close(self):
                pass

        def _create(**kwargs):
            calls.append(kwargs.get("extra_body", {}))
            if len(calls) == 1:
                raise self._chat_error()
            return _FakeStream()

        monkeypatch.setenv("GPTME_TEST_MAX_RETRIES", "1")
        client = SimpleNamespace(
            chat=SimpleNamespace(completions=SimpleNamespace(create=_create))
        )
        monkeypatch.setattr(llm_openai, "get_client", lambda provider: client)
        monkeypatch.setattr(llm_openai, "_is_proxy", lambda client: False)
        monkeypatch.setattr(llm_openai, "_should_use_responses_api", lambda *a: False)

        gen = llm_openai.stream([Message("user", "Hi")], model, None)
        assert next(gen) == "Hello"
        gen.close()

        assert llm_openai._openrouter_relaxed_remembered(key)
        assert len(calls) == 2
        assert calls[0]["provider"]["require_parameters"] is True
        assert "require_parameters" not in calls[1]["provider"]

    def test_bounded_request_ignores_relaxed_memo(self, monkeypatch):
        """Strict request bounds must not start relaxed from the memo."""
        completion = self._success_completion()
        raw_ok = SimpleNamespace(parse=lambda: completion, headers={})
        calls = []

        def _create(**kwargs):
            calls.append(kwargs.get("extra_body", {}))
            return raw_ok

        self._setup_openrouter_chat(monkeypatch, _create)
        model = "openrouter/deepseek/deepseek-v4-flash-0731"
        key = "openrouter:deepseek/deepseek-v4-flash-0731"
        llm_openai._remember_openrouter_relaxed(key)
        assert llm_openai._openrouter_relaxed_remembered(key)
        monkeypatch.setattr(llm_openai, "strict_request_bounds_active", lambda: True)

        llm_openai.chat([Message(role="user", content="Hi")], model, None)

        # The memo is ignored: the bounded call still tries strict routing first.
        assert len(calls) == 1
        assert calls[0]["provider"]["require_parameters"] is True

    @pytest.mark.parametrize("max_requests", [1, 2])
    def test_bounded_no_endpoints_preserves_error_without_memo(
        self, monkeypatch, max_requests
    ):
        """A bounded strict miss must not relax routing or seed the memo."""
        from gptme.llm.request_limits import request_limits

        err = self._chat_error()
        create = self._setup_openrouter_chat(monkeypatch, err)
        client = llm_openai.get_client("openrouter")
        monkeypatch.setattr(
            client, "base_url", "https://openrouter.ai/api/v1", raising=False
        )
        monkeypatch.setattr(client, "max_retries", 0, raising=False)
        monkeypatch.setattr(
            client, "_client", SimpleNamespace(follow_redirects=False), raising=False
        )
        model = "openrouter/deepseek/deepseek-v4-flash-0731"
        key = "openrouter:deepseek/deepseek-v4-flash-0731"

        with (
            request_limits(model, 10000, max_requests),
            pytest.raises(openai.APIStatusError) as excinfo,
        ):
            llm_openai.chat([Message(role="user", content="Hi")], model, None)

        assert excinfo.value is err
        assert create.call_count == 1
        provider = create.call_args.kwargs["extra_body"]["provider"]
        assert provider["require_parameters"] is True
        assert provider["data_collection"] == "deny"
        assert not llm_openai._openrouter_relaxed_remembered(key)

    @pytest.mark.parametrize("strict_fails", [False, True])
    @pytest.mark.parametrize("remembered", [False, True])
    def test_bounded_stream_never_relaxes(self, monkeypatch, strict_fails, remembered):
        """Even a direct internal stream call must not weaken strict routing."""
        from gptme.llm.request_limits import request_limits

        model = "openrouter/deepseek/deepseek-v4-flash-0731"
        key = "openrouter:deepseek/deepseek-v4-flash-0731"
        if remembered:
            llm_openai._remember_openrouter_relaxed(key)
        err = self._chat_error()
        calls = []

        def _create(**kwargs):
            calls.append(kwargs["extra_body"])
            if strict_fails:
                raise err
            return iter(
                [
                    SimpleNamespace(
                        usage=None,
                        choices=[
                            SimpleNamespace(
                                finish_reason="stop",
                                delta=SimpleNamespace(content="Hi", tool_calls=None),
                            )
                        ],
                    )
                ]
            )

        client = SimpleNamespace(
            base_url="https://openrouter.ai/api/v1",
            max_retries=0,
            _client=SimpleNamespace(follow_redirects=False),
            chat=SimpleNamespace(completions=SimpleNamespace(create=_create)),
        )
        monkeypatch.setattr(llm_openai, "get_client", lambda provider: client)
        monkeypatch.setattr(llm_openai, "_is_proxy", lambda client: False)
        monkeypatch.setattr(llm_openai, "_should_use_responses_api", lambda *a: False)
        monkeypatch.setenv("GPTME_TEST_MAX_RETRIES", "1")

        with request_limits(model, 10000, 2):
            if strict_fails:
                with pytest.raises(openai.APIStatusError) as excinfo:
                    list(llm_openai.stream([Message("user", "Hi")], model, None))
                assert excinfo.value is err
            else:
                list(llm_openai.stream([Message("user", "Hi")], model, None))

        assert len(calls) == 1
        assert calls[0]["provider"]["require_parameters"] is True
        assert calls[0]["provider"]["data_collection"] == "deny"
        assert llm_openai._openrouter_relaxed_remembered(key) is remembered

    @pytest.mark.parametrize("streaming", [False, True])
    def test_failed_relaxed_retry_does_not_seed_memo(self, monkeypatch, streaming):
        """An unsuccessful fallback must not relax the next request."""
        model = "openrouter/deepseek/deepseek-v4-flash-0731"
        key = "openrouter:deepseek/deepseek-v4-flash-0731"
        strict_error = self._chat_error()
        relaxed_error = _make_api_status_error("Unsupported parameter", 400)
        calls = []

        def _create(**kwargs):
            calls.append(kwargs["extra_body"])
            if len(calls) % 2:
                raise strict_error
            raise relaxed_error

        if streaming:
            client = SimpleNamespace(
                chat=SimpleNamespace(completions=SimpleNamespace(create=_create))
            )
            monkeypatch.setattr(llm_openai, "get_client", lambda provider: client)
            monkeypatch.setattr(llm_openai, "_is_proxy", lambda client: False)
            monkeypatch.setattr(
                llm_openai, "_should_use_responses_api", lambda *a: False
            )
        else:
            self._setup_openrouter_chat(monkeypatch, _create)
        monkeypatch.setenv("GPTME_TEST_MAX_RETRIES", "1")

        for _ in range(2):
            with pytest.raises(openai.APIStatusError) as excinfo:
                if streaming:
                    list(llm_openai.stream([Message("user", "Hi")], model, None))
                else:
                    llm_openai.chat([Message("user", "Hi")], model, None)
            assert excinfo.value is relaxed_error
            assert not llm_openai._openrouter_relaxed_remembered(key)

        assert len(calls) == 4
        for strict, relaxed in zip(calls[::2], calls[1::2]):
            assert strict["provider"]["require_parameters"] is True
            assert "require_parameters" not in relaxed["provider"]
            assert relaxed["provider"]["data_collection"] == "deny"

    @pytest.mark.parametrize("streaming", [False, True])
    def test_relaxed_response_failure_does_not_seed_memo(self, monkeypatch, streaming):
        """HTTP success alone does not prove that a fallback response is usable."""
        import httpx

        model = "openrouter/deepseek/deepseek-v4-flash-0731"
        key = "openrouter:deepseek/deepseek-v4-flash-0731"
        err = httpx.RemoteProtocolError("broken response body")
        calls = []

        def fail_parse():
            raise err

        class BrokenStream:
            response = SimpleNamespace(headers={})

            def __iter__(self):
                raise err
                yield  # Make the failure occur during iteration, not construction.

        def _create(**kwargs):
            calls.append(kwargs["extra_body"])
            if len(calls) % 2:
                raise self._chat_error()
            if streaming:
                return BrokenStream()
            return SimpleNamespace(parse=fail_parse, headers={})

        if streaming:
            client = SimpleNamespace(
                chat=SimpleNamespace(completions=SimpleNamespace(create=_create))
            )
            monkeypatch.setattr(llm_openai, "get_client", lambda provider: client)
            monkeypatch.setattr(llm_openai, "_is_proxy", lambda client: False)
            monkeypatch.setattr(
                llm_openai, "_should_use_responses_api", lambda *a: False
            )
        else:
            self._setup_openrouter_chat(monkeypatch, _create)
        monkeypatch.setenv("GPTME_TEST_MAX_RETRIES", "1")

        for _ in range(2):
            with pytest.raises(httpx.RemoteProtocolError) as excinfo:
                if streaming:
                    list(llm_openai.stream([Message("user", "Hi")], model, None))
                else:
                    llm_openai.chat([Message("user", "Hi")], model, None)
            assert excinfo.value is err
            assert not llm_openai._openrouter_relaxed_remembered(key)
        assert len(calls) == 4
        assert all(c["provider"]["require_parameters"] for c in calls[::2])

    def test_relaxed_routing_memo_expires(self, monkeypatch):
        """The memo is bounded: after the TTL, strict routing is tried again."""
        now = [1000.0]
        monkeypatch.setattr(llm_openai.time, "monotonic", lambda: now[0])
        model = "deepseek/deepseek-v4-flash-0731"
        llm_openai._remember_openrouter_relaxed(model)
        assert llm_openai._openrouter_relaxed_remembered(model)
        assert not llm_openai._openrouter_relaxed_remembered("other/model")
        now[0] += llm_openai._OPENROUTER_RELAXED_TTL_S
        assert not llm_openai._openrouter_relaxed_remembered(model)

    def test_relaxed_routing_memo_serializes_expiry_cleanup(self, monkeypatch):
        """A reader cannot remove a stale key while a writer is deleting it."""
        from concurrent.futures import ThreadPoolExecutor
        from threading import Event

        deleting = Event()
        resume = Event()
        reading = Event()
        read_finished = Event()

        class PausedCleanup(dict):
            def __delitem__(self, key):
                deleting.set()
                assert resume.wait(5), "cleanup was not released"
                super().__delitem__(key)

        monkeypatch.setattr(
            llm_openai, "_openrouter_relaxed_until", PausedCleanup({"expired": 0.0})
        )

        def read_expired():
            reading.set()
            try:
                return llm_openai._openrouter_relaxed_remembered("expired")
            finally:
                read_finished.set()

        with ThreadPoolExecutor(max_workers=2) as pool:
            writer = pool.submit(llm_openai._remember_openrouter_relaxed, "new")
            try:
                assert deleting.wait(5), "cleanup did not start"
                reader = pool.submit(read_expired)
                assert reading.wait(5), "reader did not start"
                assert not read_finished.wait(0.1), "reader raced with cleanup"
            finally:
                resume.set()
            writer.result(timeout=5)
            assert reader.result(timeout=5) is False
        assert set(llm_openai._openrouter_relaxed_until) == {"new"}

    def test_relaxed_routing_memo_prunes_expired_entries(self, monkeypatch):
        """Expired entries are dropped when a new key is remembered."""
        now = [1000.0]
        monkeypatch.setattr(llm_openai.time, "monotonic", lambda: now[0])
        llm_openai._remember_openrouter_relaxed("one/model")
        now[0] += llm_openai._OPENROUTER_RELAXED_TTL_S
        llm_openai._remember_openrouter_relaxed("two/model")
        assert set(llm_openai._openrouter_relaxed_until) == {"two/model"}


class TestOpenAIStreamMalformedChunk:
    """stream() must convert an SDK chunk-parsing crash into a retryable
    provider/protocol error carrying model + provider context, while
    re-raising real SDK and httpx errors unchanged.

    Regression guard for the minimax-m3 `list index out of range` crash
    (gptme/llm/llm_openai.py stream(), 2026-09-28) that died opaque and
    unclassifiable. Wrapping as ValueError was not enough: retry and
    interactive recovery do not recognize ValueError. See gptme/gptme#3984.
    """

    @staticmethod
    def _setup_stream(monkeypatch, stream_obj):
        from gptme.message import Message

        mock_client = SimpleNamespace(
            chat=SimpleNamespace(
                completions=SimpleNamespace(create=lambda **kwargs: stream_obj)
            )
        )
        monkeypatch.setattr(llm_openai, "get_client", lambda provider: mock_client)
        monkeypatch.setattr(llm_openai, "_is_proxy", lambda client: False)
        monkeypatch.setattr(
            llm_openai, "_should_use_responses_api", lambda *args: False
        )
        # Avoid the autouse GPTME_TEST_MAX_RETRIES=2 backoff on retryable errors
        # unless a test is specifically asserting retry behaviour.
        monkeypatch.setenv("GPTME_TEST_MAX_RETRIES", "1")
        return [Message(role="user", content="Hi")]

    @staticmethod
    def _raising_stream(exc: BaseException):
        """openai.Stream-shaped stub: parsing crashes on next(), not iter().

        The SDK's Stream.__iter__ is a generator; Stream.__next__ forwards to
        the internal __stream__ iterator where malformed SSE parsing raises.
        A generator __iter__ that raises before its first yield happens to
        exercise next() too, but it hides the real crash site.
        """

        class _BadStream:
            response = SimpleNamespace(headers={})

            def __iter__(self):
                return self

            def __next__(self):
                raise exc

        return _BadStream()

    def test_malformed_chunk_raises_retryable_protocol_error(self, monkeypatch):
        """A chunk-parsing IndexError surfaces as httpx.RemoteProtocolError."""
        import httpx

        from gptme.llm import is_provider_error, mark_llm_reply_origin

        messages = self._setup_stream(
            monkeypatch, self._raising_stream(IndexError("list index out of range"))
        )
        with pytest.raises(
            httpx.RemoteProtocolError, match="OpenAI stream iteration failed"
        ) as excinfo:
            list(
                llm_openai.stream(
                    messages,
                    "openrouter/minimax/minimax-m3",
                    None,
                )
            )
        err = excinfo.value
        msg = str(err)
        assert "OpenAI stream iteration failed" in msg
        assert "minimax-m3" in msg
        assert "openrouter" in msg
        assert "list index out of range" in msg
        assert isinstance(err.__cause__, IndexError)
        assert not is_provider_error(err)
        mark_llm_reply_origin(err)
        assert is_provider_error(err)

    def test_httpx2_error_during_iteration_reraises_unchanged(self, monkeypatch):
        """openai 3's httpx2 transport errors keep their type mid-stream."""
        import httpx2

        err = httpx2.ReadTimeout("read timed out")
        messages = self._setup_stream(monkeypatch, self._raising_stream(err))
        with pytest.raises(httpx2.ReadTimeout) as excinfo:
            list(
                llm_openai.stream(
                    messages, "openrouter/deepseek/deepseek-v4-flash-0731", None
                )
            )
        assert excinfo.value is err

    def test_api_error_during_iteration_reraises_unchanged(self, monkeypatch):
        """A real provider API error mid-stream is not converted."""
        err = _make_api_status_error(
            "rate limited", 429, body={"error": "rate limited"}
        )

        messages = self._setup_stream(monkeypatch, self._raising_stream(err))
        with pytest.raises(openai.APIStatusError) as excinfo:
            list(
                llm_openai.stream(
                    messages,
                    "openrouter/deepseek/deepseek-v4-flash-0731",
                    None,
                )
            )
        assert excinfo.value is err

    def test_httpx_transport_error_during_iteration_reraises_unchanged(
        self, monkeypatch
    ):
        """Raw httpx transport errors keep retry handling; not wrapped."""
        import httpx

        err = httpx.ConnectError("connection reset")

        messages = self._setup_stream(monkeypatch, self._raising_stream(err))
        with pytest.raises(httpx.ConnectError) as excinfo:
            list(
                llm_openai.stream(
                    messages,
                    "openrouter/minimax/minimax-m3",
                    None,
                )
            )
        assert excinfo.value is err

    def test_malformed_chunk_is_retried_before_output(self, monkeypatch):
        """Malformed-chunk errors are retried by the stream decorator."""
        calls = {"n": 0}

        class _GoodStream:
            response = SimpleNamespace(headers={})

            def __iter__(self):
                yield SimpleNamespace(
                    usage=None,
                    choices=[
                        SimpleNamespace(
                            finish_reason="stop",
                            delta=SimpleNamespace(content=None, tool_calls=None),
                        )
                    ],
                )

        def create(**_kwargs):
            calls["n"] += 1
            return (
                self._raising_stream(IndexError("list index out of range"))
                if calls["n"] < 2
                else _GoodStream()
            )

        mock_client = SimpleNamespace(
            chat=SimpleNamespace(completions=SimpleNamespace(create=create))
        )
        monkeypatch.setattr(llm_openai, "get_client", lambda provider: mock_client)
        monkeypatch.setattr(llm_openai, "_is_proxy", lambda client: False)
        monkeypatch.setattr(
            llm_openai, "_should_use_responses_api", lambda *args: False
        )
        # Pin 2 attempts (one retry). GPTME_TEST_MAX_RETRIES only short-circuits
        # the backoff; the decorator's loop count comes from get_max_retries(),
        # so GPTME_LLM_MAX_RETRIES must be pinned too — otherwise a supported
        # GPTME_LLM_MAX_RETRIES=1 gives the loop a single attempt and
        # calls["n"]==2 fails.
        monkeypatch.setenv("GPTME_TEST_MAX_RETRIES", "2")
        monkeypatch.setenv("GPTME_LLM_MAX_RETRIES", "2")
        monkeypatch.setattr(llm_openai, "backoff_wait", lambda *a, **k: False)

        from gptme.message import Message

        list(
            llm_openai.stream(
                [Message(role="user", content="Hi")],
                "openrouter/minimax/minimax-m3",
                None,
            )
        )
        assert calls["n"] == 2

    def test_responses_api_malformed_event_raises_retryable_protocol_error(
        self, monkeypatch
    ):
        """The Responses API stream is guarded too (default for GPT-5/o-series).

        Same class of SDK parsing crash as the Chat Completions path: a
        malformed SSE event from the provider must not escape as an opaque
        ``IndexError``, since native OpenAI GPT-5/o-series route through the
        Responses API.
        """
        import httpx

        from gptme.llm import is_provider_error, mark_llm_reply_origin

        mock_client = SimpleNamespace(
            responses=SimpleNamespace(
                create=Mock(
                    return_value=self._raising_stream(
                        IndexError("list index out of range")
                    )
                )
            )
        )
        monkeypatch.setattr(llm_openai, "get_client", lambda provider: mock_client)
        monkeypatch.setattr(llm_openai, "_is_proxy", lambda client: False)

        with pytest.raises(
            httpx.RemoteProtocolError, match="OpenAI stream iteration failed"
        ) as excinfo:
            list(
                llm_openai._stream_responses(
                    [Message(role="user", content="Hi")],
                    "openai/gpt-5",
                    None,
                    get_model("openai/gpt-5"),
                )
            )
        err = excinfo.value
        assert "gpt-5" in str(err)
        assert "openai" in str(err)
        assert isinstance(err.__cause__, IndexError)
        assert not is_provider_error(err)
        mark_llm_reply_origin(err)
        assert is_provider_error(err)

    def test_consumer_throw_is_not_converted_to_protocol_error(self):
        """Only next() is guarded; a consumer .throw() stays the original exception.

        Wrapping ``yield next(iterator)`` in try/except catches exceptions thrown
        into the generator at the yield point (``.throw()`` or ``yield from``)
        and would misclassify a genuine consumer bug as a provider protocol
        error. Regression for gptme/gptme#3984 AI-review P1.
        """
        import httpx

        gen = llm_openai._guarded_stream_iter(
            iter(["chunk"]),
            model="openrouter/minimax/minimax-m3",
            provider="openrouter",
        )
        assert next(gen) == "chunk"
        with pytest.raises(IndexError, match="consumer bug") as excinfo:
            gen.throw(IndexError("consumer bug"))
        assert not isinstance(excinfo.value, httpx.RemoteProtocolError)
        assert excinfo.value.__cause__ is None

    def test_guard_converts_indexerror_from_next_not_iter(self):
        """Directly exercise the next() boundary the SDK crash actually hits."""
        import httpx

        gen = llm_openai._guarded_stream_iter(
            self._raising_stream(IndexError("list index out of range")),
            model="openrouter/minimax/minimax-m3",
            provider="openrouter",
        )
        with pytest.raises(
            httpx.RemoteProtocolError, match="OpenAI stream iteration failed"
        ) as excinfo:
            next(gen)
        assert isinstance(excinfo.value.__cause__, IndexError)


class TestRecordUsageCacheTokens:
    """Tests for _record_usage cache token extraction.

    Regression guard for a bug where OpenRouter-proxied Anthropic calls were
    dropping cache_creation_input_tokens on the floor, causing telemetry and
    cost calculations to under-report cache-write activity.
    """

    @staticmethod
    def _make_usage(
        *,
        prompt_tokens,
        completion_tokens,
        cached_tokens=None,
        cache_creation_input_tokens=None,
        cache_write_tokens=None,
    ):
        """Build an OpenAI-SDK CompletionUsage mirroring provider responses.

        OpenAI SDK's pydantic models allow extras, so OpenRouter's Anthropic
        cache-write fields survive either as a top-level passthrough
        (`cache_creation_input_tokens`) or nested under
        `prompt_tokens_details.cache_write_tokens`.
        """
        from openai.types.completion_usage import CompletionUsage

        raw: dict = {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
        }
        prompt_tokens_details: dict | None = None
        if cached_tokens is not None or cache_write_tokens is not None:
            prompt_tokens_details = {"audio_tokens": 0}
            if cached_tokens is not None:
                prompt_tokens_details["cached_tokens"] = cached_tokens
            if cache_write_tokens is not None:
                prompt_tokens_details["cache_write_tokens"] = cache_write_tokens
        if prompt_tokens_details is not None:
            raw["prompt_tokens_details"] = prompt_tokens_details
        if cache_creation_input_tokens is not None:
            raw["cache_creation_input_tokens"] = cache_creation_input_tokens
        return CompletionUsage.model_validate(raw)

    @staticmethod
    def _make_responses_usage(
        *,
        input_tokens,
        output_tokens,
        cached_tokens=None,
        reasoning_tokens=None,
    ):
        from openai.types.responses.response_usage import ResponseUsage

        raw: dict = {
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "total_tokens": input_tokens + output_tokens,
        }
        if cached_tokens is not None:
            raw["input_tokens_details"] = {
                "cached_tokens": cached_tokens,
                "cache_write_tokens": 0,
            }
        if reasoning_tokens is not None:
            raw["output_tokens_details"] = {"reasoning_tokens": reasoning_tokens}
        return ResponseUsage.model_validate(raw)

    def test_openai_direct_no_cache_fields(self):
        """Direct OpenAI calls without caching — no cache tokens recorded."""
        from gptme.llm.llm_openai import _record_usage

        usage = self._make_usage(prompt_tokens=1000, completion_tokens=200)
        metadata = _record_usage(usage, "openai/gpt-4o")

        assert metadata is not None
        assert metadata["usage"]["input_tokens"] == 1000
        assert metadata["usage"]["output_tokens"] == 200
        assert "cache_read_tokens" not in metadata["usage"]
        assert "cache_creation_tokens" not in metadata["usage"]

    def test_openai_cached_tokens_only(self):
        """OpenAI-style caching: cached_tokens populated, no cache_creation."""
        from gptme.llm.llm_openai import _record_usage

        usage = self._make_usage(
            prompt_tokens=1500, completion_tokens=100, cached_tokens=500
        )
        metadata = _record_usage(usage, "openai/gpt-4o")

        assert metadata is not None
        # input_tokens should exclude cache_read to avoid double counting
        assert metadata["usage"]["input_tokens"] == 1000
        assert metadata["usage"]["cache_read_tokens"] == 500
        assert "cache_creation_tokens" not in metadata["usage"]

    def test_openrouter_anthropic_cache_creation_extracted(self):
        """OpenRouter-proxied Anthropic: cache_creation_input_tokens extracted.

        Regression test: prior to this fix, cache_creation_input_tokens was
        silently dropped for any model routed through llm_openai.py.
        """
        from gptme.llm.llm_openai import _record_usage

        usage = self._make_usage(
            prompt_tokens=3000,
            completion_tokens=200,
            cached_tokens=500,
            cache_creation_input_tokens=2000,
        )
        metadata = _record_usage(usage, "openrouter/anthropic/claude-sonnet-4.5")

        assert metadata is not None
        # input_tokens = prompt_tokens - cache_read - cache_creation
        # = 3000 - 500 - 2000 = 500
        assert metadata["usage"]["input_tokens"] == 500
        assert metadata["usage"]["cache_read_tokens"] == 500
        assert metadata["usage"]["cache_creation_tokens"] == 2000

    def test_openrouter_anthropic_cache_creation_only(self):
        """First cache-write call: creation tokens but no reads yet."""
        from gptme.llm.llm_openai import _record_usage

        usage = self._make_usage(
            prompt_tokens=2500,
            completion_tokens=150,
            cache_creation_input_tokens=2000,
        )
        metadata = _record_usage(usage, "openrouter/anthropic/claude-haiku-4.5")

        assert metadata is not None
        # No cached_tokens field at all — just cache_creation
        assert metadata["usage"]["input_tokens"] == 500
        assert metadata["usage"]["cache_creation_tokens"] == 2000
        assert "cache_read_tokens" not in metadata["usage"]

    def test_openrouter_anthropic_cache_creation_zero_still_recorded(self):
        """Explicit 0 for cache_creation should still be recorded.

        This distinguishes 'provider returned 0' (cache disabled/miss) from
        'field not present' (legacy/non-supporting provider).
        """
        from gptme.llm.llm_openai import _record_usage

        usage = self._make_usage(
            prompt_tokens=1000,
            completion_tokens=100,
            cached_tokens=0,
            cache_creation_input_tokens=0,
        )
        metadata = _record_usage(usage, "openrouter/anthropic/claude-sonnet-4.5")

        assert metadata is not None
        # Both explicit zeros preserved in metadata (truthy-check would drop them)
        assert metadata["usage"]["cache_read_tokens"] == 0
        assert metadata["usage"]["cache_creation_tokens"] == 0

    def test_openrouter_nested_cache_write_tokens_extracted(self):
        """OpenRouter nested usage shape: cache_write_tokens extracted.

        Live OpenRouter responses now expose cache writes under
        prompt_tokens_details.cache_write_tokens instead of the older top-level
        cache_creation_input_tokens passthrough field.
        """
        from gptme.llm.llm_openai import _record_usage

        usage = self._make_usage(
            prompt_tokens=3000,
            completion_tokens=200,
            cached_tokens=500,
            cache_write_tokens=1800,
        )
        metadata = _record_usage(usage, "openrouter/anthropic/claude-haiku-4.5")

        assert metadata is not None
        assert metadata["usage"]["input_tokens"] == 700
        assert metadata["usage"]["cache_read_tokens"] == 500
        assert metadata["usage"]["cache_creation_tokens"] == 1800

    def test_openrouter_prefers_top_level_cache_creation_when_both_present(self):
        """Prefer explicit top-level passthrough when both shapes are present."""
        from gptme.llm.llm_openai import _record_usage

        usage = self._make_usage(
            prompt_tokens=3000,
            completion_tokens=200,
            cached_tokens=500,
            cache_creation_input_tokens=1600,
            cache_write_tokens=1800,
        )
        metadata = _record_usage(usage, "openrouter/anthropic/claude-haiku-4.5")

        assert metadata is not None
        assert metadata["usage"]["input_tokens"] == 900
        assert metadata["usage"]["cache_creation_tokens"] == 1600

    def test_responses_usage_shape_is_supported(self):
        """Responses API usage objects should feed the same metadata pipeline."""
        from gptme.llm.llm_openai import _record_usage

        usage = self._make_responses_usage(
            input_tokens=900,
            output_tokens=120,
            cached_tokens=200,
            reasoning_tokens=40,
        )
        metadata = _record_usage(usage, "openai/gpt-5")

        assert metadata is not None
        assert metadata["usage"]["input_tokens"] == 700
        assert metadata["usage"]["output_tokens"] == 120
        assert metadata["usage"]["cache_read_tokens"] == 200
        assert metadata["usage"]["cache_creation_tokens"] == 0


@pytest.mark.parametrize(
    ("model_id", "supports_verbosity"),
    [
        ("azure/gpt-35-turbo", False),
        ("azure/gpt-35-turbo-16k", False),
        ("azure/gpt-35-turbo-instruct", False),
        ("azure/gpt-35", False),
        ("azure/gpt-35-turbo16k", False),
        ("azure/gpt-35-turbo_prod", False),
        ("azure/gpt-41-mini", False),
        ("azure/gpt-52", True),
        ("local/gpt-35-turbo", False),
        ("openai/gpt-4o", False),
        ("openai/gpt-5", True),
        ("openai/gpt-6-sol", True),
        ("openai/gpt-6.1-sol", True),
        ("openai/gpt-10", True),
    ],
)
def test_verbosity_request_config_by_model(monkeypatch, model_id, supports_verbosity):
    monkeypatch.setattr(llm_openai, "OPENAI_VERBOSITY", "low")
    model = get_model(model_id)
    assert model.provider != "unknown"

    body = llm_openai.extra_body(model.provider, model)
    text = _make_responses_text_config(None, model) or {}

    for config in (body, text):
        assert ("verbosity" in config) is supports_verbosity
        if supports_verbosity:
            assert config["verbosity"] == "low"


class TestMaybeApplyVerbosity:
    """Tests for OPENAI_VERBOSITY request-body handling on GPT-5+ models."""

    def test_unset_skips(self, monkeypatch):
        monkeypatch.setattr(llm_openai, "OPENAI_VERBOSITY", None)
        body: dict = {}
        model = get_model("openai/gpt-5")
        _maybe_apply_verbosity(body, model)
        assert "verbosity" not in body

    def test_non_gpt5_model_skipped(self, monkeypatch):
        monkeypatch.setattr(llm_openai, "OPENAI_VERBOSITY", "high")
        body: dict = {}
        model = get_model("openai/gpt-4o")
        _maybe_apply_verbosity(body, model)
        assert "verbosity" not in body

    @pytest.mark.parametrize("level", ["low", "medium", "high"])
    def test_valid_level_applied_to_gpt5(self, monkeypatch, level):
        monkeypatch.setattr(llm_openai, "OPENAI_VERBOSITY", level)
        body: dict = {}
        model = get_model("openai/gpt-5")
        _maybe_apply_verbosity(body, model)
        assert body["verbosity"] == level

    def test_valid_level_applied_to_gpt5_5(self, monkeypatch):
        monkeypatch.setattr(llm_openai, "OPENAI_VERBOSITY", "low")
        body: dict = {}
        model = get_model("openai/gpt-5.5")
        _maybe_apply_verbosity(body, model)
        assert body["verbosity"] == "low"

    @pytest.mark.parametrize(
        "model_id",
        ["openai/gpt-6-sol", "openai/gpt-6.1-sol", "openai/gpt-6-luna"],
    )
    def test_valid_level_applied_to_gpt6(self, monkeypatch, model_id):
        monkeypatch.setattr(llm_openai, "OPENAI_VERBOSITY", "low")
        body: dict = {}
        model = get_model(model_id)
        _maybe_apply_verbosity(body, model)
        assert body["verbosity"] == "low"

    def test_invalid_level_ignored(self, monkeypatch, caplog):
        monkeypatch.setattr(llm_openai, "OPENAI_VERBOSITY", "verbose")
        monkeypatch.setattr(llm_openai, "_verbosity_warned", False)
        body: dict = {}
        model = get_model("openai/gpt-5")
        import logging

        with caplog.at_level(logging.WARNING, logger="gptme.llm.llm_openai"):
            _maybe_apply_verbosity(body, model)
        assert "verbosity" not in body
        assert "OPENAI_VERBOSITY" in caplog.text
        assert "verbose" in caplog.text

    def test_invalid_level_warns_only_once(self, monkeypatch):
        monkeypatch.setattr(llm_openai, "OPENAI_VERBOSITY", "verbose")
        monkeypatch.setattr(llm_openai, "_verbosity_warned", False)
        model = get_model("openai/gpt-5")

        # Patch the module logger directly. caplog record counts are not
        # isolated under `make test` (`pytest -n 16`): sibling workers leak
        # OPENAI_VERBOSITY warnings into this test (same class of flake as
        # gptme/gptme#3896).
        with patch.object(llm_openai.logger, "warning") as warning:
            _maybe_apply_verbosity({}, model)
            # Verify the flag was persisted (guards against parallel-state interference)
            assert llm_openai._verbosity_warned is True
            _maybe_apply_verbosity({}, model)
        warning.assert_called_once()
        assert "OPENAI_VERBOSITY" in warning.call_args.args[0]
        assert warning.call_args.args[1] == "verbose"


class TestOpenrouterModelToModelmeta:
    """Tests for openrouter_model_to_modelmeta — particularly the proxy double-prefix fix."""

    def _model_data(self, model_id: str) -> dict:
        return {
            "id": model_id,
            "context_length": 128000,
            "pricing": {"prompt": "0.000003", "completion": "0.000015"},
            "architecture": {"modality": "text->text"},
            "supported_parameters": [],
        }

    @pytest.mark.parametrize(
        ("parameters", "expected"),
        [(["tools", "parallel_tool_calls"], True), (["tools"], False), ([], False)],
    )
    def test_parallel_tool_calls(self, parameters: list[str], expected: bool) -> None:
        from gptme.llm.llm_openai import openrouter_model_to_modelmeta

        data = self._model_data("deepseek/deepseek-v4.1-flash-1214")
        data["supported_parameters"] = parameters
        meta = openrouter_model_to_modelmeta(data)
        assert meta.supports_parallel_tool_calls is expected

    def test_native_id_no_change(self):
        """Direct OpenRouter API returns bare IDs — full should be openrouter/..."""
        from gptme.llm.llm_openai import openrouter_model_to_modelmeta

        meta = openrouter_model_to_modelmeta(
            self._model_data("anthropic/claude-sonnet-4-20250514")
        )
        assert meta.full == "openrouter/anthropic/claude-sonnet-4-20250514"

    def test_proxy_prefixed_id_strips_duplicate(self):
        """Supabase models proxy pre-prefixes IDs — must not produce double prefix."""
        from gptme.llm.llm_openai import openrouter_model_to_modelmeta

        meta = openrouter_model_to_modelmeta(
            self._model_data("openrouter/anthropic/claude-sonnet-4-20250514")
        )
        assert meta.full == "openrouter/anthropic/claude-sonnet-4-20250514"

    @pytest.mark.parametrize(
        "model_id", ["openrouter/free", "openrouter/openrouter/free"]
    )
    def test_genuine_openrouter_prefixed_id_is_kept(self, model_id):
        """gptme/gptme#6904: "openrouter/free" became model "free", which 404s."""
        from gptme.llm import _get_base_model
        from gptme.llm.llm_openai import openrouter_model_to_modelmeta

        meta = openrouter_model_to_modelmeta(self._model_data(model_id))
        assert meta.full == "openrouter/openrouter/free"
        assert _get_base_model(meta.full) == "openrouter/free"

    @pytest.mark.parametrize(
        ("proxied", "model_id"),
        [
            (False, "openrouter/free"),
            (True, "openrouter/openrouter/free"),
            # A proxy that passes OpenRouter's own list on unchanged.
            (True, "openrouter/free"),
        ],
    )
    @patch("gptme.llm.llm_openai.requests.get")
    @patch("gptme.llm.llm_openai.get_config")
    def test_listing_strips_only_added_prefixes(
        self, mock_get_config, mock_get, proxied, model_id
    ):
        from gptme.llm.llm_openai import get_available_models

        get_available_models.cache_clear()
        env = {"OPENROUTER_API_KEY": "sk-or"}
        if proxied:
            env |= {"LLM_PROXY_API_KEY": "k", "LLM_PROXY_URL": "https://p/messages"}
        mock_get_config.return_value.get_env.side_effect = env.get
        mock_get_config.return_value.get_env_required.side_effect = env.__getitem__
        mock_get.return_value.json.return_value = {"data": [self._model_data(model_id)]}

        try:
            models = get_available_models("openrouter")
        finally:
            get_available_models.cache_clear()

        assert [m.full for m in models] == ["openrouter/openrouter/free"]


class TestGetAvailableModels:
    """Tests for OpenAI-compatible model listing helpers."""

    @patch("gptme.llm.llm_openai.requests.get")
    @patch("gptme.llm.llm_openai.get_config")
    @patch("gptme.llm.llm_gptme.get_models_url")
    @patch("gptme.llm.llm_gptme.get_api_key")
    def test_gptme_provider_uses_authenticated_models_endpoint(
        self,
        mock_get_api_key,
        mock_get_models_url,
        mock_get_config,
        mock_requests_get,
    ):
        """gptme model listing should hit its OpenAI-compatible /models endpoint."""
        from gptme.llm.llm_openai import get_available_models

        get_available_models.cache_clear()
        mock_get_config.return_value = MagicMock()
        mock_get_api_key.return_value = "gptme-token"
        mock_get_models_url.return_value = "https://auth.gptme.ai/functions/v1"
        mock_response = MagicMock()
        mock_response.json.return_value = {
            "data": [{"id": "openai/gpt-5", "context_length": 256000}]
        }
        mock_requests_get.return_value = mock_response

        models = get_available_models("gptme")

        mock_requests_get.assert_called_once_with(
            "https://auth.gptme.ai/functions/v1/models",
            headers={"Authorization": "Bearer gptme-token"},
            timeout=(3, 10),
        )
        assert len(models) == 1
        assert models[0].provider == "gptme"
        assert models[0].model == "openai/gpt-5"
        assert models[0].context == 256_000


class TestResolveMaxTokens:
    """Tests for _resolve_max_tokens — OpenRouter default-max-tokens behavior."""

    @pytest.fixture(autouse=True)
    def _model_meta(self, monkeypatch):
        """Pin model metadata so no test fetches the OpenRouter model list.

        Defaults to an unknown output limit, which falls back to 16000.
        Tests that need metadata set ``self.meta``.
        """
        from gptme.llm import models
        from gptme.llm.models import ModelMeta

        self.meta = ModelMeta("openrouter", "vendor/model", context=200_000)
        monkeypatch.setattr(models, "get_model", lambda _model: self.meta)

    @pytest.mark.parametrize(
        ("context", "max_output", "expected"),
        [
            # Model's own limit when it leaves room for input and is under the
            # fixed ceiling.
            (1_000_000, 24_000, 24_000),
            # Large limits stop at the 32k ceiling, not 1/8 of the window
            # (Sonnet 4.6; DeepSeek V4.1 near-window limit).
            (1_000_000, 64_000, 32_000),
            (1_048_576, 384_000, 32_000),
            # Window cap still applies below the ceiling.
            (200_000, 64_000, 25_000),
            # Unknown context window falls back to the 16k floor.
            (None, 64_000, 16_000),
            # max_output == context (xai/moonshot) on a small window: 16k floor.
            (100_000, 100_000, 16_000),
            # A limit below the floor is the model's real maximum.
            (128_000, 8_192, 8_192),
            # Unknown output limit keeps the 16k fallback.
            (1_000_000, None, 16_000),
        ],
    )
    def test_openrouter_default_from_metadata(
        self, monkeypatch, context, max_output, expected
    ):
        """The OpenRouter default comes from model metadata, bounded by the window."""
        from gptme.llm import _resolve_max_tokens
        from gptme.llm.models import ModelMeta

        monkeypatch.delenv("GPTME_MAX_TOKENS", raising=False)
        self.meta = ModelMeta(
            "openrouter", "vendor/model", context=context, max_output=max_output
        )
        assert _resolve_max_tokens("openrouter/vendor/model", None) == expected

    def test_openrouter_default_survives_metadata_lookup_error(self, monkeypatch):
        """A failing model lookup falls back to 16000 instead of raising."""
        from gptme.llm import _resolve_max_tokens, models

        def _boom(_model):
            raise RuntimeError("no metadata")

        monkeypatch.delenv("GPTME_MAX_TOKENS", raising=False)
        monkeypatch.setattr(models, "get_model", _boom)
        assert _resolve_max_tokens("openrouter/vendor/model", None) == 16_000

    def test_explicit_max_tokens_passthrough(self, monkeypatch):
        """Explicit max_tokens is passed through unchanged."""
        from gptme.llm import _resolve_max_tokens

        result = _resolve_max_tokens(
            "openrouter/anthropic/claude-sonnet-4-20250514", 500
        )
        assert result == 500

    def test_non_openrouter_returns_none(self, monkeypatch):
        """Non-OpenRouter models return None (no default applied)."""
        from gptme.llm import _resolve_max_tokens

        result = _resolve_max_tokens("openai/gpt-5", None)
        assert result is None

    def test_openrouter_default_applied(self, monkeypatch):
        """Unknown output limit: OpenRouter falls back to the 16k default."""
        from gptme.llm import _resolve_max_tokens

        monkeypatch.delenv("GPTME_MAX_TOKENS", raising=False)
        result = _resolve_max_tokens(
            "openrouter/anthropic/claude-sonnet-4-20250514", None
        )
        assert result == 16000

    def test_gptme_max_tokens_env_override(self, monkeypatch):
        """GPTME_MAX_TOKENS env var overrides the default."""
        from gptme.llm import _resolve_max_tokens

        monkeypatch.setenv("GPTME_MAX_TOKENS", "32000")
        result = _resolve_max_tokens(
            "openrouter/anthropic/claude-sonnet-4-20250514", None
        )
        assert result == 32000

    def test_explicit_beats_env(self, monkeypatch):
        """Explicit max_tokens wins over GPTME_MAX_TOKENS env var."""
        from gptme.llm import _resolve_max_tokens

        monkeypatch.setenv("GPTME_MAX_TOKENS", "32000")
        result = _resolve_max_tokens(
            "openrouter/anthropic/claude-sonnet-4-20250514", 1000
        )
        assert result == 1000

    def test_env_empty_string_falls_back_to_default(self, monkeypatch):
        """Empty GPTME_MAX_TOKENS falls back to default, not None."""
        from gptme.llm import _resolve_max_tokens

        monkeypatch.setenv("GPTME_MAX_TOKENS", "")
        result = _resolve_max_tokens(
            "openrouter/anthropic/claude-sonnet-4-20250514", None
        )
        assert result == 16000

    def test_env_invalid_string_falls_back_to_default(self, monkeypatch):
        """Invalid GPTME_MAX_TOKENS falls back to default."""
        from gptme.llm import _resolve_max_tokens

        monkeypatch.setenv("GPTME_MAX_TOKENS", "sixteen-k")
        result = _resolve_max_tokens(
            "openrouter/anthropic/claude-sonnet-4-20250514", None
        )
        assert result == 16000

    def test_env_negative_falls_back_to_default(self, monkeypatch):
        """Negative GPTME_MAX_TOKENS falls back to default."""
        from gptme.llm import _resolve_max_tokens

        monkeypatch.setenv("GPTME_MAX_TOKENS", "-100")
        result = _resolve_max_tokens(
            "openrouter/anthropic/claude-sonnet-4-20250514", None
        )
        assert result == 16000

    def test_env_zero_falls_back_to_default(self, monkeypatch):
        """Zero GPTME_MAX_TOKENS falls back to default."""
        from gptme.llm import _resolve_max_tokens

        monkeypatch.setenv("GPTME_MAX_TOKENS", "0")
        result = _resolve_max_tokens(
            "openrouter/anthropic/claude-sonnet-4-20250514", None
        )
        assert result == 16000

    def test_explicit_arg_is_explicit(self, monkeypatch):
        from gptme.llm import _max_tokens_is_explicit

        monkeypatch.delenv("GPTME_MAX_TOKENS", raising=False)
        assert _max_tokens_is_explicit("openrouter/vendor/model", 65536) is True

    def test_env_is_explicit_for_openrouter(self, monkeypatch):
        from gptme.llm import _max_tokens_is_explicit

        monkeypatch.setenv("GPTME_MAX_TOKENS", "65536")
        assert _max_tokens_is_explicit("openrouter/vendor/model", None) is True

    def test_env_is_not_explicit_for_openai(self, monkeypatch):
        from gptme.llm import _max_tokens_is_explicit

        monkeypatch.setenv("GPTME_MAX_TOKENS", "65536")
        assert _max_tokens_is_explicit("openai/gpt-5", None) is False

    def test_default_is_not_explicit(self, monkeypatch):
        from gptme.llm import _max_tokens_is_explicit

        monkeypatch.delenv("GPTME_MAX_TOKENS", raising=False)
        assert _max_tokens_is_explicit("openrouter/vendor/model", None) is False


class TestSpec2ToolStrictSchema:
    """Tests for strict tool schema support based on model capability flag."""

    def _all_required_spec(self) -> "ToolSpec":
        from gptme.tools.base import Parameter, ToolSpec

        return ToolSpec(
            name="test",
            desc="A test tool",
            parameters=[
                Parameter(name="x", type="string", description="arg", required=True)
            ],
        )

    def test_model_with_strict_support_gets_strict_true(self):
        """Models with supports_strict_tools=True get strict:True when all params required."""
        from gptme.llm.llm_openai import _spec2tool
        from gptme.llm.models.types import ModelMeta

        model = ModelMeta(
            provider="openai",
            model="gpt-4o",
            context=4096,
            supports_strict_tools=True,
        )
        result = _spec2tool(self._all_required_spec(), model)
        assert result["function"]["strict"] is True

    def test_registry_gpt4o_gets_strict_true(self):
        """gpt-4o from the model registry has supports_strict_tools=True."""
        from gptme.llm.llm_openai import _spec2tool
        from gptme.llm.models import get_model

        model = get_model("openai/gpt-4o")
        result = _spec2tool(self._all_required_spec(), model)
        assert result["function"]["strict"] is True

    def test_registry_legacy_model_no_strict(self):
        """Deprecated models (gpt-4-turbo, gpt-4) do NOT get strict:True."""
        from gptme.llm.llm_openai import _spec2tool
        from gptme.llm.models import get_model

        for legacy in ("openai/gpt-4-turbo", "openai/gpt-4"):
            model = get_model(legacy)
            result = _spec2tool(self._all_required_spec(), model)
            assert "strict" not in result["function"], (
                f"{legacy} should not get strict=True (pre-strict-mode model)"
            )

    def test_azure_without_strict_support_no_strict(self):
        """Azure deployments with unknown capability default to no strict.

        Azure deployment names are arbitrary and may back pre-strict-mode models.
        Strict mode must be explicitly enabled via supports_strict_tools=True.
        """
        from gptme.llm.llm_openai import _spec2tool
        from gptme.llm.models.types import ModelMeta

        model = ModelMeta(provider="azure", model="my-company-deployment", context=4096)
        result = _spec2tool(self._all_required_spec(), model)
        assert "strict" not in result["function"]

    def test_azure_with_strict_support_gets_strict_true(self):
        """Azure deployments explicitly marked as supports_strict_tools get strict:True."""
        from gptme.llm.llm_openai import _spec2tool
        from gptme.llm.models.types import ModelMeta

        model = ModelMeta(
            provider="azure",
            model="my-gpt4o-deployment",
            context=4096,
            supports_strict_tools=True,
        )
        result = _spec2tool(self._all_required_spec(), model)
        assert result["function"]["strict"] is True

    def test_openrouter_provider_no_strict(self):
        """openrouter provider should NOT get strict: True (not supported)."""
        from gptme.llm.llm_openai import _spec2tool
        from gptme.llm.models.types import ModelMeta

        model = ModelMeta(provider="openrouter", model="openai/gpt-4o", context=4096)
        result = _spec2tool(self._all_required_spec(), model)
        assert "strict" not in result["function"]

    def test_openai_with_optional_param_no_strict(self):
        """strict:True is skipped when some params are optional.

        OpenAI strict mode requires ALL params in required[], which isn't satisfied
        when a ToolSpec has optional (required=False) parameters.
        """
        from gptme.llm.llm_openai import _spec2tool
        from gptme.llm.models.types import ModelMeta
        from gptme.tools.base import Parameter, ToolSpec

        spec = ToolSpec(
            name="test",
            desc="A test tool",
            parameters=[
                Parameter(
                    name="path",
                    type="string",
                    description="required path",
                    required=True,
                ),
                Parameter(
                    name="limit",
                    type="integer",
                    description="optional limit",
                    required=False,
                ),
            ],
        )
        model = ModelMeta(
            provider="openai",
            model="gpt-4o",
            context=4096,
            supports_strict_tools=True,
        )
        result = _spec2tool(spec, model)
        assert "strict" not in result["function"]

    def test_openai_no_params_gets_strict_true(self):
        """strict:True applies to no-parameter tools (all() on empty list is True)."""
        from gptme.llm.llm_openai import _spec2tool
        from gptme.llm.models.types import ModelMeta
        from gptme.tools.base import ToolSpec

        spec = ToolSpec(name="test", desc="A tool with no params", parameters=[])
        model = ModelMeta(
            provider="openai",
            model="gpt-4o",
            context=4096,
            supports_strict_tools=True,
        )
        result = _spec2tool(spec, model)
        assert result["function"]["strict"] is True


class TestSpec2ToolProviderCoverage:
    """Every provider whose models default to the "tool" format must serialize.

    ``OPENAI_COMPAT_PROVIDERS`` stamps each of its models with
    ``default_tool_format="tool"``, so if ``_spec2tool`` rejects the provider the
    default configuration crashes with "Provider doesn't support tools API"
    before a request is sent. gemini, groq, and xai did exactly that — the two
    lists had silently drifted (dogfood 2026-10-01).
    """

    def _spec(self) -> "ToolSpec":
        from gptme.tools.base import Parameter, ToolSpec

        return ToolSpec(
            name="test",
            desc="A test tool",
            parameters=[
                Parameter(name="x", type="string", description="arg", required=True)
            ],
        )

    def test_all_openai_compat_providers_serialize(self):
        from typing import cast

        from gptme.llm.llm_openai import _spec2tool
        from gptme.llm.models import OPENAI_COMPAT_PROVIDERS, Provider
        from gptme.llm.models.types import ModelMeta

        for provider in sorted(OPENAI_COMPAT_PROVIDERS):
            model = ModelMeta(
                provider=cast("Provider", provider),
                model=f"{provider}/test",
                context=4096,
            )
            result = _spec2tool(self._spec(), model)
            assert result["type"] == "function", provider
            assert result["function"]["name"] == "test", provider

    def test_registry_gemini_tool_format_matches_serializer(self):
        """gemini's registry default_tool_format must be serializable.

        Regression: ``gptme -m gemini/… --non-interactive "…"`` with default
        flags crashed with "Fatal error: Provider doesn't support tools API".
        """
        from gptme.llm.llm_openai import _spec2tool
        from gptme.llm.models import get_model

        model = get_model("gemini/gemini-3-flash-preview")
        assert model.default_tool_format == "tool"
        result = _spec2tool(self._spec(), model)
        assert result["function"]["name"] == "test"


class TestSpec2ToolDescription:
    """Tests for the schema description source: a format-specific compact
    summary (``instructions_format["tool"]``) must be used verbatim instead
    of the base instructions, which can exceed the 1024-char API cap."""

    def _model(self):
        from gptme.llm.models.types import ModelMeta

        return ModelMeta(
            provider="openai",
            model="gpt-4o",
            context=4096,
        )

    def test_instructions_format_tool_used_verbatim(self):
        """An instructions_format['tool'] override is the schema description
        as-is — NOT appended to the (long) base instructions."""
        from gptme.llm.llm_openai import _spec2tool
        from gptme.tools.base import ToolSpec

        spec = ToolSpec(
            name="test",
            desc="A test tool",
            instructions="B" * 3000,
            instructions_format={"tool": "Compact summary."},
        )
        result = _spec2tool(spec, self._model())
        assert result["function"]["description"] == "Compact summary."

    def test_no_override_falls_back_to_instructions(self):
        """Without an override, the base instructions remain the source."""
        from gptme.llm.llm_openai import _spec2tool
        from gptme.tools.base import ToolSpec

        spec = ToolSpec(name="test", desc="A test tool", instructions="Use it thus.")
        result = _spec2tool(spec, self._model())
        assert "Use it thus." in result["function"]["description"]

    def test_hashline_edit_schema_description_under_cap(self):
        """Real-world regression: hashline_edit's base instructions are
        ~3.6k chars; its compact override must keep the schema description
        within the 1024-char cap and mention the core operations."""
        from gptme.llm.llm_openai import _spec2tool
        from gptme.tools.hashline_edit import tool as hashline_edit_tool

        result = _spec2tool(hashline_edit_tool, self._model())
        desc = result["function"]["description"]
        assert len(desc) <= 1024, f"description is {len(desc)} chars"
        assert "PUT N.=M" in desc
        assert "CUT N.=M" in desc
        assert "[PATH#TAG]" in desc

    def test_openai_responses_uses_override(self):
        """The Responses-API converter honours the same preference."""
        from gptme.llm.openai_responses import _tool_spec_to_responses_tool
        from gptme.tools.base import ToolSpec

        spec = ToolSpec(
            name="test",
            desc="A test tool",
            instructions="B" * 3000,
            instructions_format={"tool": "Compact summary."},
        )
        result = _tool_spec_to_responses_tool(spec)
        assert result["description"] == "Compact summary."


def test_record_usage_preserves_resolved_model_without_usage():
    """Provider metadata survives responses that omit token accounting."""
    from gptme.llm.llm_openai import _record_usage

    assert _record_usage(
        None,
        "openrouter/meta-llama/llama-3.1",
        resolved_model="openrouter/meta-llama/llama-3.1@groq",
    ) == {
        "model": "openrouter/meta-llama/llama-3.1",
        "resolved_model": "openrouter/meta-llama/llama-3.1@groq",
    }


class TestMakeResolvedModel:
    """Tests for _make_resolved_model — the OpenRouter subprovider slug builder."""

    def test_basic_provider_appended(self):
        from gptme.llm.llm_openai import _make_resolved_model

        result = _make_resolved_model("openrouter/meta-llama/llama-3.1", "Groq")
        assert result == "openrouter/meta-llama/llama-3.1@groq"

    def test_provider_slug_spaces_to_dashes(self):
        """'Together AI' → 'together-ai'."""
        from gptme.llm.llm_openai import _make_resolved_model

        result = _make_resolved_model("openrouter/meta-llama/llama-3.1", "Together AI")
        assert result == "openrouter/meta-llama/llama-3.1@together-ai"

    def test_provider_slug_lowercased(self):
        from gptme.llm.llm_openai import _make_resolved_model

        result = _make_resolved_model(
            "openrouter/anthropic/claude-3.5-sonnet", "Anthropic"
        )
        assert result == "openrouter/anthropic/claude-3.5-sonnet@anthropic"

    def test_returns_none_when_already_matches(self):
        """Returns None when the resolved slug equals the model string — no new info."""
        from gptme.llm.llm_openai import _make_resolved_model

        result = _make_resolved_model(
            "openrouter/anthropic/claude-3.5-sonnet@anthropic", "Anthropic"
        )
        assert result is None

    def test_at_suffix_explicit_overrides(self):
        """A model with an existing @suffix gets its base extracted and a new slug applied."""
        from gptme.llm.llm_openai import _make_resolved_model

        result = _make_resolved_model(
            "openrouter/meta-llama/llama-3.1@groq", "Together AI"
        )
        assert result == "openrouter/meta-llama/llama-3.1@together-ai"

    def test_user_pinned_stem_returns_none(self):
        """@together is a stem of slug 'together-ai' → user pinned intent matches → None."""
        from gptme.llm.llm_openai import _make_resolved_model

        result = _make_resolved_model(
            "openrouter/meta-llama/llama-3.1@together", "Together AI"
        )
        assert result is None

    @pytest.mark.parametrize("suffix", ["moonshotai", "MoonshotAI"])
    def test_user_pinned_compact_provider_id_returns_none(self, suffix):
        """Display-name separators and suffix casing do not imply rerouting."""
        from gptme.llm.llm_openai import _make_resolved_model

        result = _make_resolved_model(
            f"openrouter/moonshotai/kimi-k2.5@{suffix}", "Moonshot AI"
        )
        assert result is None

    def test_multi_pin_first_provider_records_resolved(self):
        """Multi-provider allowlist: first entry served → record which one ran."""
        from gptme.llm.llm_openai import _make_resolved_model

        result = _make_resolved_model(
            "openrouter/deepseek/deepseek-v4-flash@together,fireworks", "Together AI"
        )
        assert result == "openrouter/deepseek/deepseek-v4-flash@together-ai"

    def test_multi_pin_second_provider_records_resolved(self):
        """Multi-provider allowlist: fallback entry served → record which one ran."""
        from gptme.llm.llm_openai import _make_resolved_model

        result = _make_resolved_model(
            "openrouter/deepseek/deepseek-v4-flash@together,fireworks", "Fireworks"
        )
        assert result == "openrouter/deepseek/deepseek-v4-flash@fireworks"

    def test_single_pin_still_returns_none_on_match(self):
        """Single-provider pin: a match still returns None (no new info)."""
        from gptme.llm.llm_openai import _make_resolved_model

        result = _make_resolved_model(
            "openrouter/deepseek/deepseek-v4-flash@deepseek", "DeepSeek"
        )
        assert result is None


class TestIsProxy:
    """Direct unit tests for _is_proxy() URL comparison — regression for #3526."""

    @pytest.mark.parametrize(
        ("proxy_url", "client_base_url"),
        [
            # no suffix: init() appends /messages, httpx normalizes with trailing slash
            ("http://127.0.0.1:8080", "http://127.0.0.1:8080/messages/"),
            # trailing slash: init() strips it before appending /messages
            ("http://127.0.0.1:8080/", "http://127.0.0.1:8080/messages/"),
            # messages suffix plus trailing slash: do not append another /messages
            ("http://127.0.0.1:8080/messages/", "http://127.0.0.1:8080/messages/"),
            # already has /messages: init() leaves it unchanged, httpx adds trailing slash
            ("http://127.0.0.1:8080/messages", "http://127.0.0.1:8080/messages/"),
        ],
    )
    def test_proxy_url_spellings_return_true(
        self, monkeypatch, proxy_url, client_base_url
    ):
        from gptme.llm.llm_openai import _is_proxy

        _is_proxy.cache_clear()
        monkeypatch.setenv("LLM_PROXY_URL", proxy_url)
        client = MagicMock()
        client.base_url = client_base_url
        assert _is_proxy(client), (
            f"LLM_PROXY_URL={proxy_url!r} should be detected as proxy"
        )
        _is_proxy.cache_clear()

    def test_no_proxy_url_returns_false(self, monkeypatch):
        from gptme.llm.llm_openai import _is_proxy

        _is_proxy.cache_clear()
        monkeypatch.delenv("LLM_PROXY_URL", raising=False)
        monkeypatch.delenv("GPTME_LLM_PROXY_URL", raising=False)
        client = MagicMock()
        client.base_url = "http://127.0.0.1:8080/messages/"
        assert not _is_proxy(client)
        _is_proxy.cache_clear()


def test_handle_tools_keeps_pairing_for_unavailable_tool_call():
    """A structured call to a tool that is not loaded must still become a tool_call.

    gptme answers such a call with a paired error tool_result ("Tool 'read' is
    not available for execution"). If the extractor dropped the call because
    the tool is not runnable, that result would be an orphan `tool` message and
    strict providers (DeepSeek) 400 every later request: "Messages with role
    'tool' must be a response to a preceding message with 'tool_calls'".
    """
    clear_tools()  # init_tools() is additive; start without the default set
    init_tools(allowlist=["shell"])
    assert get_tool("read") is None

    messages = [
        Message(role="user", content="Read calc.py"),
        Message(role="assistant", content='@read(call_007): {"path": "calc.py"}'),
        Message(
            role="system",
            content="Tool 'read' is not available for execution.",
            call_id="call_007",
        ),
    ]

    tool_shell = get_tool("shell")
    assert tool_shell
    model = get_model("openai/gpt-4o")
    messages_dicts, _ = _prepare_messages_for_api(messages, model.full, [tool_shell])

    assert messages_dicts[1]["role"] == "assistant"
    tool_calls = messages_dicts[1].get("tool_calls")
    assert tool_calls and tool_calls[0]["id"] == "call_007"
    assert tool_calls[0]["function"]["name"] == "read"
    assert messages_dicts[2]["role"] == "tool"
    assert messages_dicts[2]["tool_call_id"] == "call_007"


def test_handle_tools_demotes_orphan_tool_result_to_user_text():
    """A buffered orphan result is moved after the valid tool-response run."""
    init_tools(allowlist=["shell"])

    messages = [
        Message(role="user", content="hi"),
        Message(role="assistant", content='@shell(call_live): {"command": "true"}'),
        # Result whose assistant call was lost (old log / interrupted turn).
        # Put it before the valid result to exercise the buffered path without
        # leaving the live call unanswered in the API transcript.
        Message(role="system", content="stale output", call_id="call_gone"),
        Message(role="system", content="live output", call_id="call_live"),
    ]

    tool_shell = get_tool("shell")
    assert tool_shell
    model = get_model("openai/gpt-4o")
    messages_dicts, _ = _prepare_messages_for_api(messages, model.full, [tool_shell])

    assert [m["role"] for m in messages_dicts] == [
        "user",
        "assistant",
        "tool",
        "user",
    ]
    assert messages_dicts[2]["tool_call_id"] == "call_live"
    demoted = messages_dicts[-1]
    assert "tool_call_id" not in demoted
    assert demoted["role"] == "user"
    content = demoted["content"]
    text: str | None
    if isinstance(content, list):
        first = content[0]
        assert isinstance(first, dict)
        text = first["text"]
    else:
        text = content
    assert isinstance(text, str)
    assert "stale output" in text


class TestNonStreamToolCalls:
    """Non-stream chat() must keep tool calls and text regardless of finish_reason.

    Some OpenAI-compatible backends (Gemini compat, some vLLM/Ollama builds)
    return tool calls with finish_reason="stop", and a "tool_calls" response can
    carry assistant text. The streaming path keeps both; non-stream must too.
    """

    @staticmethod
    def _completion(
        finish_reason: str, content: str | None, reasoning: str | None = None
    ):
        from openai.types.chat import ChatCompletionMessageToolCall
        from openai.types.completion_usage import CompletionUsage

        tool_call = ChatCompletionMessageToolCall.model_validate(
            {
                "id": "call_1",
                "type": "function",
                "function": {"name": "shell", "arguments": '{"command": "ls"}'},
            }
        )
        return SimpleNamespace(
            usage=CompletionUsage.model_validate(
                {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}
            ),
            choices=[
                SimpleNamespace(
                    finish_reason=finish_reason,
                    message=SimpleNamespace(
                        content=content,
                        tool_calls=[tool_call],
                        reasoning_content=reasoning,
                    ),
                )
            ],
        )

    @pytest.mark.parametrize("finish_reason", ["stop", "tool_calls"])
    @pytest.mark.parametrize("content", [None, "Let me check."])
    def test_chat_keeps_tool_calls_and_content(
        self, monkeypatch, finish_reason, content
    ):
        completion = self._completion(finish_reason, content)
        raw = SimpleNamespace(parse=lambda: completion, headers={})
        mock_client = SimpleNamespace(
            chat=SimpleNamespace(
                completions=SimpleNamespace(
                    with_raw_response=SimpleNamespace(create=Mock(return_value=raw))
                )
            )
        )
        monkeypatch.setattr(llm_openai, "get_client", lambda provider: mock_client)
        monkeypatch.setattr(llm_openai, "_is_proxy", lambda client: False)
        monkeypatch.setattr(
            llm_openai, "_should_use_responses_api", lambda *args: False
        )

        result, _ = llm_openai.chat(
            [Message(role="user", content="Hi")],
            "openrouter/deepseek/deepseek-v4-flash-0731",
            None,
        )

        tool_line = '@shell(call_1): {"command": "ls"}'
        expected = f"{content}\n{tool_line}" if content else tool_line
        assert result == expected

    @pytest.mark.parametrize("finish_reason", ["stop", "tool_calls"])
    def test_chat_orders_reasoning_before_content_and_tool_calls(
        self, monkeypatch, finish_reason
    ):
        """Reasoning, text and tool calls together: think block first, tool last."""
        completion = self._completion(finish_reason, "Let me check.", "Need to list.")
        raw = SimpleNamespace(parse=lambda: completion, headers={})
        mock_client = SimpleNamespace(
            chat=SimpleNamespace(
                completions=SimpleNamespace(
                    with_raw_response=SimpleNamespace(create=Mock(return_value=raw))
                )
            )
        )
        monkeypatch.setattr(llm_openai, "get_client", lambda provider: mock_client)
        monkeypatch.setattr(llm_openai, "_is_proxy", lambda client: False)
        monkeypatch.setattr(
            llm_openai, "_should_use_responses_api", lambda *args: False
        )

        result, _ = llm_openai.chat(
            [Message(role="user", content="Hi")],
            "openrouter/deepseek/deepseek-v4-flash-0731",
            None,
        )

        assert result == (
            "<think>\nNeed to list.\n</think>\n\n"
            "Let me check.\n"
            '@shell(call_1): {"command": "ls"}'
        )


# ---------------------------------------------------------------------------
# Degeneration guard tests
# ---------------------------------------------------------------------------


class TestRepetitionDetector:
    """Unit tests for the _RepetitionDetector sliding-window n-gram guard."""

    def _make_detector(self, **kwargs):
        from gptme.llm.llm_openai import _RepetitionDetector

        kwargs.setdefault("threshold", 0.8)
        kwargs.setdefault("check_interval", 50)
        kwargs.setdefault("min_content", 100)
        return _RepetitionDetector(**kwargs)

    def test_clean_text_does_not_trip(self):
        # Sequential number string: "0 1 2 3 ... 499" — every 32-char window is unique.
        det = self._make_detector()
        clean = " ".join(str(i) for i in range(500))
        tripped = det.feed(clean)
        assert not tripped
        assert det.score < 0.5

    def test_highly_repetitive_text_trips(self):
        det = self._make_detector(trip_count=3)
        # Short repeating pattern: period < ngram_size → every window after the
        # first period is a duplicate → score near 1.0.
        repeated = "REPEAT REPEAT REPEAT REPEAT " * 50
        tripped = det.feed(repeated)
        assert tripped
        assert det.score >= 0.8

    def test_trip_count_gate(self):
        """Guard must see trip_count consecutive checks before tripping."""
        from gptme.llm.llm_openai import _RepetitionDetector

        # Use trip_count=5 and check_interval=200 so we can control exactly
        # how many intervals fire by feeding content in known-size batches.
        det = _RepetitionDetector(
            threshold=0.7,
            check_interval=200,
            min_content=200,
            trip_count=5,
        )
        # Highly repetitive chunk just under (trip_count-1) * check_interval
        # above min_content: fires exactly (trip_count-1) checks.
        repeated = "PATTERN " * 100  # 800 chars → (800-200)/200 = 3 full intervals
        det.feed(repeated)
        assert not det.tripped
        assert det._consecutive >= 1  # at least one above-threshold check fired

        # One more large repetitive chunk pushes it over trip_count.
        det.feed(repeated)
        assert det.tripped

    def test_feed_is_noop_after_trip(self):
        det = self._make_detector(trip_count=3)
        repeated = "SAME SAME SAME SAME SAME SAME " * 50
        det.feed(repeated)
        assert det.tripped
        old_score = det.score
        det.feed(" ".join(str(i) for i in range(200)))
        # Score doesn't change after tripping.
        assert det.score == old_score

    def test_score_zero_for_short_window(self):
        """No check fires before min_content threshold is reached."""
        det = self._make_detector(min_content=1000)
        det.feed("short text")
        assert det.score == 0.0

    def test_code_block_skips_content(self):
        """Content inside a code fence should not advance the clean counter."""
        det = self._make_detector(min_content=200, check_interval=50)
        code_fence_content = "```\n" + ("x = 1\n" * 100) + "```\n"
        det.feed(code_fence_content)
        # Only the closing fence line (4 chars) is counted as clean content
        # since the opening fence immediately flips the code-block state.
        assert det._clean_len < 20

    def test_oversized_single_line_still_trips(self):
        """A line longer than the window must not empty the scoring buffer."""
        det = self._make_detector(
            trip_count=3, window=200, check_interval=50, min_content=100
        )
        # One newline-free, highly repetitive chunk far larger than the window:
        # trimming must keep its tail rather than evict the whole chunk.
        tripped = det.feed("AB" * 5000)
        assert tripped
        assert det.score >= 0.8


class TestDegenerationThreshold:
    """Tests for the _degeneration_threshold() env-var parser."""

    def test_default_returns_default_value(self, monkeypatch):
        from gptme.llm._degeneration import (
            _DEGEN_THRESHOLD_DEFAULT,
            _degeneration_threshold,
        )

        monkeypatch.delenv("GPTME_DEGENERATION_THRESHOLD", raising=False)
        assert _degeneration_threshold() == _DEGEN_THRESHOLD_DEFAULT

    def test_disabled_via_zero(self, monkeypatch):
        from gptme.llm.llm_openai import _degeneration_threshold

        monkeypatch.setenv("GPTME_DEGENERATION_THRESHOLD", "0")
        assert _degeneration_threshold() is None

    def test_disabled_via_false(self, monkeypatch):
        from gptme.llm.llm_openai import _degeneration_threshold

        monkeypatch.setenv("GPTME_DEGENERATION_THRESHOLD", "false")
        assert _degeneration_threshold() is None

    def test_custom_float(self, monkeypatch):
        from gptme.llm.llm_openai import _degeneration_threshold

        monkeypatch.setenv("GPTME_DEGENERATION_THRESHOLD", "0.75")
        assert _degeneration_threshold() == pytest.approx(0.75)

    def test_invalid_string_returns_default(self, monkeypatch):
        from gptme.llm._degeneration import (
            _DEGEN_THRESHOLD_DEFAULT,
            _degeneration_threshold,
        )

        monkeypatch.setenv("GPTME_DEGENERATION_THRESHOLD", "not-a-number")
        assert _degeneration_threshold() == _DEGEN_THRESHOLD_DEFAULT


class TestExtraBodyProviderIgnore:
    """Tests for provider_ignore parameter in extra_body()."""

    @staticmethod
    def _make_model(model: str, **kwargs):
        from gptme.llm.models.types import ModelMeta

        return ModelMeta(
            provider=kwargs.pop("provider", "openrouter"),
            model=model,
            context=kwargs.pop("context", 128000),
            **kwargs,
        )

    def test_provider_ignore_added_to_openrouter_prefs(self):
        from gptme.llm.llm_openai import extra_body

        meta = self._make_model("deepseek/deepseek-v4-flash-0731")
        body = extra_body("openrouter", meta, provider_ignore=["together"])
        assert body["provider"]["ignore"] == ["together"]

    def test_provider_ignore_none_omits_key(self):
        from gptme.llm.llm_openai import extra_body

        meta = self._make_model("deepseek/deepseek-v4-flash-0731")
        body = extra_body("openrouter", meta, provider_ignore=None)
        assert "ignore" not in body.get("provider", {})

    def test_provider_ignore_empty_list_omits_key(self):
        from gptme.llm.llm_openai import extra_body

        meta = self._make_model("deepseek/deepseek-v4-flash-0731")
        body = extra_body("openrouter", meta, provider_ignore=[])
        assert "ignore" not in body.get("provider", {})

    def test_provider_ignore_lowercases_ids(self):
        from gptme.llm.llm_openai import extra_body

        meta = self._make_model("deepseek/deepseek-v4-flash-0731")
        body = extra_body("openrouter", meta, provider_ignore=["Together", "FIREWORKS"])
        assert body["provider"]["ignore"] == ["together", "fireworks"]

    def test_provider_ignore_not_added_for_non_openrouter(self):
        from gptme.llm.llm_openai import extra_body

        meta = self._make_model("gpt-4o", provider="openai")
        body = extra_body("openai", meta, provider_ignore=["together"])
        # Non-OpenRouter providers have no provider routing prefs at all.
        assert "provider" not in body


class TestDegenerationMetadata:
    """Verify that degeneration data is populated in MessageMetadata."""

    def test_metadata_field_exists(self):
        from gptme.message import DegenerationData, MessageMetadata

        meta: MessageMetadata = {
            "model": "openrouter/deepseek/deepseek-v4-flash-0731",
            "degeneration": DegenerationData(
                provider="together",
                score=0.92,
                retried=True,
            ),
        }
        assert meta["degeneration"]["provider"] == "together"
        assert meta["degeneration"]["score"] == pytest.approx(0.92)
        assert meta["degeneration"]["retried"] is True


class TestDegenerationDetectorCodeScoring:
    """The guard scores only non-code text and tolerates split fences."""

    def _make(self, **kwargs):
        from gptme.llm.llm_openai import _RepetitionDetector

        kwargs.setdefault("threshold", 0.8)
        kwargs.setdefault("check_interval", 50)
        kwargs.setdefault("min_content", 100)
        return _RepetitionDetector(**kwargs)

    def test_repetitive_code_block_does_not_trip(self):
        det = self._make()
        # Unique non-code prefix so the check cadence advances.
        prefix = " ".join(str(i) for i in range(300)) + "\n"
        code = "```python\n" + ("x = x + 1\n" * 100) + "```\n"
        det.feed(prefix + code)
        assert det.checks_performed >= 1
        assert not det.tripped
        # The repetitive code never reaches the scored buffer.
        assert det.score < 0.5

    def test_fence_split_across_chunks_is_excluded(self):
        det = self._make()
        prefix = " ".join(str(i) for i in range(300)) + "\n``"
        det.feed(prefix)
        det.feed("`\n")
        det.feed("x = x + 1\n" * 200)
        assert not det.tripped
        assert det.score < 0.5

    def test_scored_buffer_is_bounded_to_window(self):
        det = self._make(window=200, min_content=100_000)
        det.feed("alpha beta gamma delta\n" * 500)
        # Buffer holds at most the window (plus one final line).
        assert det._window_len <= 200 + len("alpha beta gamma delta\n")

    def test_stream_without_final_newline_is_scored(self):
        det = self._make(threshold=0.7)
        det.feed("REPEAT REPEAT REPEAT " * 60)
        assert det.tripped

    def test_carried_line_rollback_preserves_check_cadence(self):
        det = self._make(threshold=1.0, min_content=100, check_interval=200)
        det.feed("a" * 450)
        checks_before = det.checks_performed

        det.feed("a" * 50)
        det.feed("\n")

        assert checks_before == 2
        assert det.checks_performed == 2
        assert det._clean_len == 501
        assert det._since_check == 101


class TestDegenerationThresholdValidation:
    """Reject non-finite / out-of-range thresholds instead of honouring them."""

    @pytest.mark.parametrize("value", ["nan", "inf", "-inf", "-1", "-0.5", "1.5", "2"])
    def test_invalid_numeric_threshold_falls_back_to_default(self, monkeypatch, value):
        from gptme.llm._degeneration import (
            _DEGEN_THRESHOLD_DEFAULT,
            _degeneration_threshold,
        )

        monkeypatch.setenv("GPTME_DEGENERATION_THRESHOLD", value)
        assert _degeneration_threshold() == _DEGEN_THRESHOLD_DEFAULT

    def test_boundary_one_is_accepted(self, monkeypatch):
        from gptme.llm.llm_openai import _degeneration_threshold

        monkeypatch.setenv("GPTME_DEGENERATION_THRESHOLD", "1.0")
        assert _degeneration_threshold() == pytest.approx(1.0)


class TestDegenerationConfigEnv:
    """Ensure degeneration settings go through get_config().get_env()."""

    @staticmethod
    def _fresh_config(monkeypatch, *, user_env=None, env_overrides=None):
        from gptme.config import Config, get_config, set_config
        from gptme.config.user import UserConfig

        original = get_config()
        cfg = Config(user=UserConfig(env=dict(user_env or {})))
        if env_overrides:
            cfg.env_overrides.update(env_overrides)
        monkeypatch.delenv("GPTME_DEGENERATION_THRESHOLD", raising=False)
        monkeypatch.delenv("DEGENERATION_THRESHOLD", raising=False)
        monkeypatch.delenv("GPTME_DEGENERATION_RETRY", raising=False)
        monkeypatch.delenv("DEGENERATION_RETRY", raising=False)
        set_config(cfg)
        return original, set_config

    @pytest.mark.parametrize(("raw", "expected"), [("0", None), ("0.75", 0.75)])
    def test_threshold_reads_user_config_env(self, monkeypatch, raw, expected):
        from gptme.llm._degeneration import _degeneration_threshold

        original, set_config = self._fresh_config(
            monkeypatch, user_env={"DEGENERATION_THRESHOLD": raw}
        )
        try:
            assert _degeneration_threshold() == expected
        finally:
            set_config(original)

    def test_threshold_env_override_beats_os_environ(self, monkeypatch):
        from gptme.llm._degeneration import _degeneration_threshold

        original, set_config = self._fresh_config(
            monkeypatch, env_overrides={"DEGENERATION_THRESHOLD": "0"}
        )
        monkeypatch.setenv("GPTME_DEGENERATION_THRESHOLD", "0.75")
        try:
            assert _degeneration_threshold() is None
        finally:
            set_config(original)

    def test_threshold_invalid_user_config_value_falls_back_to_default(
        self, monkeypatch, caplog
    ):
        from gptme.llm._degeneration import (
            _DEGEN_THRESHOLD_DEFAULT,
            _degeneration_threshold,
        )

        original, set_config = self._fresh_config(
            monkeypatch, user_env={"DEGENERATION_THRESHOLD": "bad"}
        )
        try:
            with caplog.at_level("WARNING"):
                assert _degeneration_threshold() == _DEGEN_THRESHOLD_DEFAULT
            assert "GPTME_DEGENERATION_THRESHOLD" in caplog.text
        finally:
            set_config(original)

    @pytest.mark.parametrize("source", ["user_env", "env_overrides"])
    def test_retry_reads_config_env_and_overrides(self, monkeypatch, source):
        from gptme.llm._degeneration import _degeneration_retry_enabled

        original, set_config = self._fresh_config(
            monkeypatch, **{source: {"DEGENERATION_RETRY": "1"}}
        )
        try:
            assert _degeneration_retry_enabled() is True
        finally:
            set_config(original)

    def test_unset_config_returns_defaults_and_os_environ_still_works(
        self, monkeypatch
    ):
        from gptme.llm._degeneration import (
            _DEGEN_THRESHOLD_DEFAULT,
            _degeneration_retry_enabled,
            _degeneration_threshold,
        )

        original, set_config = self._fresh_config(monkeypatch)
        try:
            assert _degeneration_threshold() == _DEGEN_THRESHOLD_DEFAULT
            assert _degeneration_retry_enabled() is False
            monkeypatch.setenv("GPTME_DEGENERATION_THRESHOLD", "0.6")
            monkeypatch.setenv("GPTME_DEGENERATION_RETRY", "yes")
            assert _degeneration_threshold() == pytest.approx(0.6)
            assert _degeneration_retry_enabled() is True
        finally:
            set_config(original)


_OR_MODEL = "openrouter/deepseek/deepseek-v4-flash-0731"


def _degen_chunk(content=None, reasoning=None, provider=None):
    chunk = SimpleNamespace(
        usage=None,
        choices=[
            SimpleNamespace(
                finish_reason=None,
                delta=SimpleNamespace(
                    reasoning_content=reasoning,
                    reasoning=None,
                    content=content,
                    tool_calls=None,
                ),
            )
        ],
    )
    if provider is not None:
        chunk.model_extra = {"provider": provider}
    return chunk


def _openrouter_stream(chunks, provider="Together"):
    """Stream-shaped stub carrying the OpenRouter provider header."""

    class _Stream:
        response = SimpleNamespace(
            headers={"x-openrouter-provider": provider} if provider else {}
        )

        def __iter__(self):
            return iter(chunks)

        def close(self):
            pass

    return _Stream()


class TestDegenerationStreamBehaviour:
    """End-to-end stream() behaviour for the degeneration guard."""

    def _setup(self, monkeypatch, streams):
        calls: list[dict] = []

        def _create(**kwargs):
            calls.append(kwargs)
            return streams[len(calls) - 1]

        mock_client = SimpleNamespace(
            chat=SimpleNamespace(completions=SimpleNamespace(create=_create)),
            _client=SimpleNamespace(follow_redirects=False),
            timeout=600.0,
        )
        mock_client.with_options = lambda **kwargs: SimpleNamespace(
            **{**vars(mock_client), **kwargs}
        )
        monkeypatch.setattr(llm_openai, "get_client", lambda provider: mock_client)
        monkeypatch.setattr(llm_openai, "_is_proxy", lambda client: False)
        monkeypatch.setattr(
            llm_openai, "_should_use_responses_api", lambda *args: False
        )
        monkeypatch.delenv("GPTME_DEGENERATION_THRESHOLD", raising=False)
        return calls

    def test_aborts_without_retry_by_default(self, monkeypatch):
        """Default: degeneration fails instead of returning a partial answer."""
        monkeypatch.delenv("GPTME_DEGENERATION_RETRY", raising=False)
        chunks = [
            _degen_chunk(content="REPEAT " * 60, provider="Together"),
            _degen_chunk(content="REPEAT " * 60, provider="Together"),
            _degen_chunk(content="REPEAT " * 80, provider="Together"),
        ]
        calls = self._setup(monkeypatch, [_openrouter_stream(chunks)])

        with pytest.raises(llm_openai.DegenerationDetected) as exc_info:
            _collect_stream_result(
                llm_openai.stream([Message(role="user", content="Hi")], _OR_MODEL, None)
            )

        assert len(calls) == 1
        assert exc_info.value.degenerate_provider == "together"
        assert exc_info.value.score >= 0.85

    def test_local_provider_runaway_loop_aborts(self, monkeypatch):
        """Issue #6544: a local server looping on one command must be aborted."""
        monkeypatch.delenv("GPTME_DEGENERATION_RETRY", raising=False)
        chunks = [_degen_chunk(content="```shell\n")]
        chunks += [_degen_chunk(content="cat games.txt\n" * 50) for _ in range(40)]
        calls = self._setup(monkeypatch, [_openrouter_stream(chunks)])

        with pytest.raises(llm_openai.DegenerationDetected) as exc_info:
            _collect_stream_result(
                llm_openai.stream(
                    [Message(role="user", content="Hi")], "local/test", None
                )
            )

        assert len(calls) == 1
        assert exc_info.value.degenerate_provider is None

    def test_local_provider_streams_live_with_retry_enabled(self, monkeypatch):
        """Only OpenRouter can retry, so other backends must not withhold output."""
        monkeypatch.setenv("GPTME_DEGENERATION_RETRY", "1")
        chunks = [_degen_chunk(content="```\n")]
        chunks += [_degen_chunk(content=f"x_{i} = {i}\n") for i in range(300)]
        state = {"consumed": 0}

        class _Stream:
            response = SimpleNamespace(headers={})

            def __iter__(self):
                for item in chunks:
                    state["consumed"] += 1
                    yield item

            def close(self):
                pass

        self._setup(monkeypatch, [_Stream()])

        gen = llm_openai.stream(
            [Message(role="user", content="Hi")], "local/test", None
        )
        assert next(gen)
        assert state["consumed"] < 10  # not buffered up to the withhold cap

    def test_degeneration_retry_leaves_room_for_malformed_retry(self, monkeypatch):
        """A degenerate first attempt must not use up the forced-tool retry."""
        from gptme.tools.save import tool_save

        monkeypatch.setenv("GPTME_DEGENERATION_RETRY", "1")
        degen = _degen_chunk(content="REPEAT " * 200, provider="Together")
        malformed = _degen_chunk(content="", provider="Fireworks")
        malformed.choices[0].finish_reason = "stop"
        malformed.choices[0].model_extra = {
            "native_finish_reason": "MALFORMED_RESPONSE"
        }
        clean = _degen_chunk(content="Hello", provider="Fireworks")
        terminal = _degen_chunk(provider="Fireworks")
        terminal.choices[0].finish_reason = "stop"
        streams = [
            _openrouter_stream([degen], provider="Together"),
            _openrouter_stream([malformed], provider="Fireworks"),
            _openrouter_stream([clean, terminal], provider="Fireworks"),
        ]
        calls = self._setup(monkeypatch, streams)

        text, _ = _collect_stream_result(
            llm_openai.stream(
                [Message(role="user", content="Hi")], _OR_MODEL, [tool_save]
            )
        )

        assert len(calls) == 3
        assert "tool_choice" not in calls[1]
        assert calls[2]["tool_choice"] == "required"
        assert text == "Hello"

    def test_retry_does_not_append_abandoned_output(self, monkeypatch):
        """With retry opt-in, a clean retry replaces rather than appends output."""
        monkeypatch.setenv("GPTME_DEGENERATION_RETRY", "1")
        degen = _degen_chunk(content="REPEAT " * 200, provider="Together")
        clean = _degen_chunk(content="Hello", provider="Fireworks")
        terminal = _degen_chunk(provider="Fireworks")
        terminal.choices[0].finish_reason = "stop"
        streams = [
            _openrouter_stream([degen], provider="Together"),
            _openrouter_stream([clean, terminal], provider="Fireworks"),
        ]
        calls = self._setup(monkeypatch, streams)

        text, metadata = _collect_stream_result(
            llm_openai.stream([Message(role="user", content="Hi")], _OR_MODEL, None)
        )

        assert len(calls) == 2
        # The retry excludes the degenerate subprovider.
        assert calls[1]["extra_body"]["provider"]["ignore"] == ["together"]
        # No abandoned prefix was appended to the caller's output.
        assert text == "Hello"
        assert metadata["degeneration"]["provider"] == "together"
        assert metadata["degeneration"]["retried"] is True

    def test_degenerate_retry_is_aborted(self, monkeypatch):
        """The sole retry remains guarded and cannot pass degeneration through."""
        monkeypatch.setenv("GPTME_DEGENERATION_RETRY", "1")
        degen = _degen_chunk(content="REPEAT " * 200, provider="Together")
        retry_degen = _degen_chunk(content="SECOND REPEAT " * 200, provider="Fireworks")
        calls = self._setup(
            monkeypatch,
            [
                _openrouter_stream([degen], provider="Together"),
                _openrouter_stream([retry_degen], provider="Fireworks"),
            ],
        )

        with pytest.raises(llm_openai.DegenerationDetected) as exc_info:
            _collect_stream_result(
                llm_openai.stream([Message(role="user", content="Hi")], _OR_MODEL, None)
            )

        assert len(calls) == 2
        assert calls[1]["extra_body"]["provider"]["ignore"] == ["together"]
        assert exc_info.value.degenerate_provider == "fireworks"

    def test_pinned_provider_is_not_retried_against_itself(self, monkeypatch):
        """A single-provider pin resolves to no alternative host: abort, no retry."""
        monkeypatch.setenv("GPTME_DEGENERATION_RETRY", "1")
        pinned = _OR_MODEL + "@together"
        degen = _degen_chunk(content="REPEAT " * 200, provider="Together")
        calls = self._setup(
            monkeypatch, [_openrouter_stream([degen], provider="Together")]
        )

        with pytest.raises(llm_openai.DegenerationDetected) as exc_info:
            _collect_stream_result(
                llm_openai.stream([Message(role="user", content="Hi")], pinned, None)
            )

        assert len(calls) == 1
        assert exc_info.value.degenerate_provider is None

    def test_failure_after_streaming_marks_visible_output(self, monkeypatch):
        """A late trip raises without looking atomic to higher-level retries."""
        from gptme.llm import reply

        monkeypatch.delenv("GPTME_DEGENERATION_RETRY", raising=False)
        chunks = [
            _degen_chunk(content="REPEAT " * 60, provider="Together"),
            _degen_chunk(content="REPEAT " * 60, provider="Together"),
        ]
        self._setup(monkeypatch, [_openrouter_stream(chunks)])
        # reply() initializes the provider client first; skip it so the test
        # does not depend on an earlier test (or OPENROUTER_API_KEY) having
        # registered an openrouter client on this xdist worker.
        monkeypatch.setattr("gptme.llm.init_llm", lambda provider: None)

        with pytest.raises(llm_openai.DegenerationDetected) as exc_info:
            reply(
                [Message(role="user", content="Hi")],
                _OR_MODEL,
                stream=True,
                tools=None,
                on_token=lambda _text: None,
            )

        assert getattr(exc_info.value, "_gptme_llm_reply_output_emitted", False) is True
        assert (
            getattr(exc_info.value, "_gptme_llm_reply_visible_output_emitted", False)
            is True
        )

    def test_code_only_stream_still_emits_before_completion(self, monkeypatch):
        """Withholding is capped so code-heavy replies keep streaming."""
        monkeypatch.setenv("GPTME_DEGENERATION_RETRY", "1")
        # Fenced (non-repetitive) code never disarms the detector; the
        # withheld prefix must still flush at the cap instead of growing
        # unbounded until the stream completes.
        chunks = [_degen_chunk(content="```\n", provider="Together")]
        chunks += [
            _degen_chunk(
                content="".join(f"x{n}_{i} = {n * i}\n" for i in range(200)),
                provider="Together",
            )
            for n in range(12)
        ]
        chunks.append(_degen_chunk(content="```\n", provider="Together"))

        def _counting_stream(items):
            state = {"consumed": 0}

            class _Stream:
                response = SimpleNamespace(
                    headers={"x-openrouter-provider": "Together"}
                )

                def __iter__(self):
                    for item in items:
                        state["consumed"] += 1
                        yield item

                def close(self):
                    pass

            return _Stream(), state

        stream, state = _counting_stream(chunks)
        self._setup(monkeypatch, [stream])

        gen = llm_openai.stream([Message(role="user", content="Hi")], _OR_MODEL, None)
        first = next(gen)
        assert first  # output began before the stream was exhausted
        assert state["consumed"] < len(chunks)


@pytest.mark.parametrize("status", [408, 409])
def test_openai_retries_408_409(status):
    from unittest.mock import patch

    import httpx2
    from openai import APIStatusError

    from gptme.llm.llm_openai import _handle_openai_transient_error

    response = httpx2.Response(status, request=httpx2.Request("POST", "http://x"))
    error = APIStatusError("transient", response=response, body=None)
    with patch("gptme.llm.llm_openai.backoff_wait", return_value=False) as w:
        _handle_openai_transient_error(error, attempt=0, max_retries=3, base_delay=0)
    w.assert_called_once()


def test_short_request_error_summaries():
    import requests

    from gptme.llm.llm_openai import _short_request_error

    conn = requests.ConnectionError(
        "HTTPConnectionPool(host='192.0.2.1', port=8000): Max retries exceeded "
        'with url: /v1/models (Caused by NewConnectionError("HTTPConnection('
        "host='192.0.2.1', port=8000): Failed to establish a new connection: "
        '[Errno 113] No route to host"))'
    )
    assert _short_request_error(conn) == "No route to host"
    assert _short_request_error(requests.ConnectionError("boom")) == (
        "connection failed"
    )
    assert _short_request_error(requests.Timeout("slow")) == "timed out"
    # stray parens after the errno reason do not leak into the summary
    assert (
        _short_request_error(
            requests.ConnectionError("[Errno 113] No route to host (eth0)')")
        )
        == "No route to host"
    )
    # certificate failures keep their reason instead of "connection failed"
    ssl = requests.exceptions.SSLError(
        "HTTPSConnectionPool(host='llm.local', port=443): Max retries exceeded "
        "with url: /v1/models (Caused by SSLError(SSLCertVerificationError(1, "
        "'[SSL: CERTIFICATE_VERIFY_FAILED] certificate verify failed: "
        "self-signed certificate in certificate chain (_ssl.c:1006)')))"
    )
    assert _short_request_error(ssl) == (
        "SSL certificate verify failed: self-signed certificate in certificate chain"
    )
    assert _short_request_error(requests.exceptions.SSLError("x")) == "SSL error"

    resp = requests.Response()
    resp.status_code = 401
    assert _short_request_error(requests.HTTPError(response=resp)) == "HTTP 401"


def test_openai_compatible_models_unreachable_logs_one_line(caplog):
    import requests

    from gptme.llm.llm_openai import _get_openai_compatible_models

    err = requests.ConnectionError("... [Errno 111] Connection refused'))")
    with patch("gptme.llm.llm_openai.requests.get", side_effect=err) as get:
        models = _get_openai_compatible_models(
            None, "myserver", "http://192.0.2.1:8000/v1"
        )
    assert models == []
    assert get.call_args.kwargs["timeout"] == (3, 10)
    assert "myserver provider: unavailable (Connection refused)" in caplog.text
    assert "HTTPConnectionPool" not in caplog.text


@pytest.mark.parametrize(
    "bad",
    [{"id": "bad", "architecture": None}, {"id": "bad", "context_length": None}, None],
)
def test_openai_compatible_unreadable_entry_does_not_hide_the_others(bad, caplog):
    """gptme/gptme#7253: one null field must not drop the provider's whole list."""
    from gptme.llm.llm_openai import _get_openai_compatible_models

    resp = MagicMock()
    resp.json.return_value = {"data": [{"id": "first"}, bad, {"id": "last"}]}
    with (
        patch("gptme.llm.llm_openai.requests.get", return_value=resp),
        caplog.at_level("WARNING", logger="gptme.llm.llm_openai"),
    ):
        models = _get_openai_compatible_models(None, "myserver", "http://x/v1")
    if bad is None:
        assert [m.model for m in models] == ["first", "last"]
        assert "Skipped 1 unreadable myserver model(s)" in caplog.text
    else:
        # A null field is read as absent, so the entry itself is kept.
        assert [m.model for m in models] == ["first", "bad", "last"]
        assert all(m.context == 128_000 for m in models)


@pytest.mark.parametrize(
    ("entry", "vision"),
    [
        (
            {
                "id": "m",
                "architecture": {
                    "input_modalities": None,
                    "modality": "text+image->text",
                },
            },
            True,
        ),
        ({"id": "m", "architecture": {"modality": None}}, False),
        ({"id": None, "name": "m"}, False),
        ({"id": "m", "supports_streaming": None, "supports_reasoning": None}, False),
    ],
)
def test_openai_compatible_null_field_reads_as_absent(entry, vision):
    from gptme.llm.llm_openai import _openai_compatible_model_to_modelmeta

    model = _openai_compatible_model_to_modelmeta(entry, "myserver")
    assert model.model == "m"
    assert model.supports_vision is vision
    assert model.supports_streaming is True
    assert model.supports_reasoning is False


def test_openai_compatible_all_unreadable_warns_for_local_server(caplog):
    from gptme.llm.llm_openai import _get_openai_compatible_models

    resp = MagicMock()
    resp.json.return_value = {"data": ["not-a-model"]}
    with (
        patch("gptme.llm.llm_openai.requests.get", return_value=resp),
        caplog.at_level("WARNING", logger="gptme.llm.llm_openai"),
    ):
        assert _get_openai_compatible_models(None, "local", "http://x/v1") == []
    assert "Skipped 1 unreadable local model(s), 0 listed" in caplog.text


# Gemini's OpenAI-compatible endpoint attaches an opaque thought signature to
# each function call and rejects the next request (HTTP 400, "Function call is
# missing a thought_signature") unless it is sent back on that call.
_GEMINI_MODEL = "gemini/gemini-2.5-flash"
_GEMINI_EXTRA = {"google": {"thought_signature": "c2lnLWNhbGwtMQ=="}}


def _gemini_shell_conversation() -> list[Message]:
    return [
        Message(role="user", content="Read probe.txt."),
        Message(
            role="assistant",
            content='@shell(call_1): {"command": "cat probe.txt"}',
            metadata={
                "model": _GEMINI_MODEL,
                "thought_signatures": {"call_1": "c2lnLWNhbGwtMQ=="},
            },
        ),
        Message(role="system", content="PROBE", call_id="call_1"),
    ]


def test_stream_completions_captures_gemini_thought_signature(monkeypatch, tmp_path):
    from openai.types.chat.chat_completion_chunk import ChoiceDeltaToolCall

    from gptme.logmanager.manager import Log, _gen_read_jsonl

    def chunk(tool_call):
        return SimpleNamespace(
            usage=None,
            choices=[
                SimpleNamespace(
                    finish_reason=None,
                    delta=SimpleNamespace(
                        reasoning_content=None,
                        reasoning=None,
                        content=None,
                        tool_calls=[ChoiceDeltaToolCall.model_validate(tool_call)],
                    ),
                )
            ],
        )

    # Signatures arrive on interleaved continuation chunks without ids, so each
    # must be attributed to its own call by index. Arguments are emitted with
    # the initial calls; the continuation chunks carry only signature metadata.
    chunks = [
        chunk(
            {
                "index": 0,
                "id": "call_1",
                "type": "function",
                "function": {
                    "name": "shell",
                    "arguments": '{"command": "cat probe.txt"}',
                },
            }
        ),
        chunk(
            {
                "index": 1,
                "id": "call_2",
                "type": "function",
                "function": {"name": "shell", "arguments": '{"command": "ls"}'},
            }
        ),
        chunk(
            {
                "index": 1,
                "extra_content": {"google": {"thought_signature": "sig-2"}},
            }
        ),
        chunk(
            {
                "index": 0,
                "extra_content": _GEMINI_EXTRA,
            }
        ),
    ]
    chunks.append(
        SimpleNamespace(
            usage=None,
            choices=[
                SimpleNamespace(
                    finish_reason="tool_calls",
                    delta=SimpleNamespace(content=None, tool_calls=None),
                )
            ],
        )
    )
    create = Mock(return_value=chunks)
    client = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=create))
    )
    monkeypatch.setattr(llm_openai, "get_client", lambda provider: client)
    monkeypatch.setattr(llm_openai, "_is_proxy", lambda client: False)
    monkeypatch.setattr(llm_openai, "_should_use_responses_api", lambda *a: False)

    gen = llm_openai.stream([Message(role="user", content="hi")], _GEMINI_MODEL, None)
    parts: list[str] = []
    while True:
        try:
            parts.append(next(gen))
        except StopIteration as exc:
            metadata = exc.value
            break

    assert "@shell(call_1): " in "".join(parts)
    assert metadata["thought_signatures"] == {
        "call_1": "c2lnLWNhbGwtMQ==",
        "call_2": "sig-2",
    }

    # Exercise the captured metadata through persistence and API preparation,
    # rather than only checking the in-memory capture map.
    init_tools(allowlist=["shell"])
    shell = get_tool("shell")
    assert shell
    path = tmp_path / "conversation.jsonl"
    Log(
        [
            Message(role="user", content="hi"),
            Message(role="assistant", content="".join(parts), metadata=metadata),
            Message(role="system", content="PROBE", call_id="call_1"),
            Message(role="system", content="probe.txt", call_id="call_2"),
        ]
    ).write_jsonl(path)
    reloaded = list(_gen_read_jsonl(path))

    result, _ = _prepare_messages_for_api(reloaded, _GEMINI_MODEL, [shell])

    assert {
        call["id"]: call["extra_content"]  # type: ignore[typeddict-item]
        for call in result[1]["tool_calls"]
    } == {
        "call_1": _GEMINI_EXTRA,
        "call_2": {"google": {"thought_signature": "sig-2"}},
    }


def _stream_text(
    monkeypatch,
    deltas: list[dict],
    model: str,
    create_calls: list[Mock] | None = None,
) -> str:
    """Run llm_openai.stream() over fake Chat Completions deltas and join it."""
    from openai.types.chat.chat_completion_chunk import ChoiceDeltaToolCall

    def chunk(delta: dict, finish_reason: str | None = None):
        tool_calls = delta.get("tool_calls")
        return SimpleNamespace(
            usage=None,
            choices=[
                SimpleNamespace(
                    finish_reason=finish_reason,
                    delta=SimpleNamespace(
                        reasoning_content=delta.get("reasoning_content"),
                        reasoning=None,
                        content=delta.get("content"),
                        tool_calls=[
                            ChoiceDeltaToolCall.model_validate(tc) for tc in tool_calls
                        ]
                        if tool_calls
                        else None,
                    ),
                )
            ],
        )

    chunks = [chunk(d) for d in deltas] + [chunk({}, finish_reason="stop")]
    create = Mock(return_value=chunks)
    client = SimpleNamespace(
        timeout=60.0, chat=SimpleNamespace(completions=SimpleNamespace(create=create))
    )
    if create_calls is not None:
        create_calls.append(create)
    monkeypatch.setattr(llm_openai, "get_client", lambda provider: client)
    monkeypatch.setattr(llm_openai, "_is_proxy", lambda client: False)
    monkeypatch.setattr(llm_openai, "_should_use_responses_api", lambda *a: False)
    return "".join(llm_openai.stream([Message(role="user", content="hi")], model, None))


_OPENCODE_DEEPSEEK = "opencode-go/deepseek-v4.1-flash"


def test_stream_chat_completions_remembers_ids_before_names(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    text = _stream_text(
        monkeypatch,
        [
            {
                "tool_calls": [
                    {"index": 0, "type": "function", "id": "call_a"},
                    {"index": 1, "type": "function", "id": "call_b"},
                ]
            },
            {"tool_calls": [{"index": 0, "function": {"name": "shell"}}]},
            {"tool_calls": [{"index": 1, "function": {"name": "shell"}}]},
            {
                "tool_calls": [
                    {"index": 1, "function": {"arguments": '{"command":"pwd"}'}}
                ]
            },
            {
                "tool_calls": [
                    {"index": 0, "function": {"arguments": '{"command":"ls"}'}}
                ]
            },
        ],
        _GEMINI_MODEL,
    )
    assert (
        text == '\n@shell(call_a): {"command":"ls"}\n@shell(call_b): {"command":"pwd"}'
    )


def test_stream_chat_completions_keeps_interleaved_arguments_with_their_call(
    monkeypatch,
) -> None:
    text = _stream_text(
        monkeypatch,
        [
            {
                "tool_calls": [
                    {
                        "index": 0,
                        "id": "call_a",
                        "type": "function",
                        "function": {"name": "shell", "arguments": '{"command":"'},
                    },
                    {
                        "index": 1,
                        "id": "call_b",
                        "type": "function",
                        "function": {"name": "shell", "arguments": '{"command":"'},
                    },
                ]
            },
            {"tool_calls": [{"index": 1, "function": {"arguments": 'pwd"}'}}]},
            {"tool_calls": [{"index": 0, "function": {"arguments": 'ls"}'}}]},
        ],
        _GEMINI_MODEL,
    )
    assert (
        text == '\n@shell(call_a): {"command":"ls"}\n@shell(call_b): {"command":"pwd"}'
    )


def test_stream_chat_completions_passes_subagent_timeout(monkeypatch) -> None:
    from gptme.llm.subagent_deadline import set_subagent_request_deadline

    create_calls: list[Mock] = []
    now = 1000.0
    monkeypatch.setattr(llm_openai.time, "time", lambda: now)
    set_subagent_request_deadline(now + 30.0)
    try:
        text = _stream_text(
            monkeypatch,
            [{"content": "Hello"}],
            _OPENCODE_DEEPSEEK,
            create_calls,
        )
    finally:
        set_subagent_request_deadline(None)

    assert text == "Hello"
    assert len(create_calls) == 1
    assert create_calls[0].call_args.kwargs["timeout"] == pytest.approx(30.0, abs=0.1)


def test_stream_transition_delta_with_reasoning_and_content_keeps_content(
    monkeypatch,
):
    """A delta carrying both the reasoning tail and the first content token
    (observed from vLLM-served DeepSeek behind OpenCode Go) must not drop the
    content token."""
    text = _stream_text(
        monkeypatch,
        [
            {"reasoning_content": "Let me"},
            {"reasoning_content": " check.", "content": "C"},
            {"content": "ASCADE picks cleanup."},
        ],
        _OPENCODE_DEEPSEEK,
    )
    assert text == "<think>\nLet me check.\n</think>\n\nCASCADE picks cleanup."


def test_stream_transition_delta_with_reasoning_and_tool_call_closes_think_first(
    monkeypatch,
):
    """A delta carrying the reasoning tail together with the first tool-call
    fragment must close <think> before the call, not splice "</think>" into the
    call's arguments on the next chunk."""
    text = _stream_text(
        monkeypatch,
        [
            {"reasoning_content": "Now commit."},
            {
                "reasoning_content": " Careful with quotes.",
                "tool_calls": [
                    {
                        "index": 0,
                        "id": "chatcmpl-tool-1",
                        "type": "function",
                        "function": {"name": "shell", "arguments": '{"command": "'},
                    }
                ],
            },
            {
                "tool_calls": [
                    {"index": 0, "function": {"arguments": 'git commit -m fix"}'}}
                ]
            },
        ],
        _OPENCODE_DEEPSEEK,
    )
    assert text == (
        "<think>\nNow commit. Careful with quotes.\n</think>\n\n"
        '\n@shell(chatcmpl-tool-1): {"command": "git commit -m fix"}'
    )
    assert text.count("</think>") == 1


def test_stream_reasoning_then_separate_content_unchanged(monkeypatch):
    """The common, well-separated stream shape keeps its existing output."""
    text = _stream_text(
        monkeypatch,
        [
            {"reasoning_content": "Think."},
            {"content": "Answer."},
        ],
        _OPENCODE_DEEPSEEK,
    )
    assert text == "<think>\nThink.\n</think>\n\nAnswer."


def test_chat_completions_captures_gemini_thought_signature(monkeypatch):
    from openai.types.chat import ChatCompletionMessageToolCall

    tool_call = ChatCompletionMessageToolCall.model_validate(
        {
            "id": "call_1",
            "type": "function",
            "function": {"name": "shell", "arguments": "{}"},
            "extra_content": _GEMINI_EXTRA,
        }
    )
    completion = SimpleNamespace(
        usage=None,
        choices=[
            SimpleNamespace(
                finish_reason="tool_calls",
                message=SimpleNamespace(content=None, tool_calls=[tool_call]),
            )
        ],
    )
    raw_resp = SimpleNamespace(parse=lambda: completion, headers={})
    client = SimpleNamespace(
        chat=SimpleNamespace(
            completions=SimpleNamespace(
                with_raw_response=SimpleNamespace(create=Mock(return_value=raw_resp))
            )
        )
    )
    monkeypatch.setattr(llm_openai, "get_client", lambda provider: client)
    monkeypatch.setattr(llm_openai, "_is_proxy", lambda client: False)
    monkeypatch.setattr(llm_openai, "_should_use_responses_api", lambda *a: False)

    result, metadata = llm_openai.chat(
        [Message(role="user", content="hi")], _GEMINI_MODEL, None
    )

    assert result == "@shell(call_1): {}"
    assert metadata is not None
    assert metadata["thought_signatures"] == {"call_1": "c2lnLWNhbGwtMQ=="}


def test_prepare_gemini_replays_thought_signature_after_persistence(tmp_path):
    """The signature survives a conversation.jsonl round trip and is replayed."""
    from gptme.logmanager.manager import Log, _gen_read_jsonl

    init_tools(allowlist=["shell"])
    shell = get_tool("shell")
    assert shell
    path = tmp_path / "conversation.jsonl"
    Log(_gemini_shell_conversation()).write_jsonl(path)
    reloaded = list(_gen_read_jsonl(path))

    result, _ = _prepare_messages_for_api(reloaded, _GEMINI_MODEL, [shell])

    tool_call = result[1]["tool_calls"][0]
    assert tool_call["id"] == "call_1"
    assert tool_call["extra_content"] == _GEMINI_EXTRA  # type: ignore[typeddict-item]


def test_prepare_non_gemini_does_not_send_thought_signature():
    init_tools(allowlist=["shell"])
    shell = get_tool("shell")
    assert shell

    result, _ = _prepare_messages_for_api(
        _gemini_shell_conversation(), "openai/gpt-4o", [shell]
    )

    tool_call = result[1]["tool_calls"][0]
    assert tool_call["id"] == "call_1"
    assert "extra_content" not in tool_call


def test_nonstream_chat_marks_length_response_incomplete(monkeypatch):
    """Non-streaming Chat Completions must expose finish_reason=length."""
    from openai.types.completion_usage import CompletionUsage

    completion = SimpleNamespace(
        usage=CompletionUsage.model_validate(
            {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}
        ),
        choices=[
            SimpleNamespace(
                finish_reason="length",
                message=SimpleNamespace(
                    content="partial answer",
                    tool_calls=None,
                    reasoning_content=None,
                ),
            )
        ],
    )
    raw = SimpleNamespace(parse=lambda: completion, headers={})
    mock_client = SimpleNamespace(
        chat=SimpleNamespace(
            completions=SimpleNamespace(
                with_raw_response=SimpleNamespace(create=Mock(return_value=raw))
            )
        )
    )
    monkeypatch.setattr(llm_openai, "get_client", lambda provider: mock_client)
    monkeypatch.setattr(llm_openai, "_is_proxy", lambda client: False)
    monkeypatch.setattr(llm_openai, "_should_use_responses_api", lambda *args: False)

    result, metadata = llm_openai.chat(
        [Message(role="user", content="Write a lot")],
        "openrouter/deepseek/deepseek-v4-flash-0731",
        None,
    )

    assert result == "partial answer"
    assert metadata is not None
    assert metadata.get("incomplete") is True


def _affordable_402(affordable: int = 21845) -> openai.APIStatusError:
    response = MagicMock()
    response.status_code = 402
    return openai.APIStatusError(
        "Payment required",
        response=response,
        body={
            "error": {
                "message": (
                    "This request requires more credits, or fewer max_tokens. "
                    f"You requested up to 65536 tokens, but can only afford {affordable}."
                ),
                "code": 402,
            }
        },
    )


class TestAffordableMaxTokensRetry:
    """A key that cannot afford the reservation is retried once at the affordable size."""

    def test_parses_affordable_size(self):
        from gptme.llm.llm_openai import affordable_max_tokens

        assert affordable_max_tokens(_affordable_402(21845), 65536) == 21845
        assert affordable_max_tokens(_affordable_402(21845), None) == 21845

    def test_no_retry_when_unhelpful(self):
        from gptme.llm.llm_openai import affordable_max_tokens

        # Too small to be useful, or not smaller than what was requested.
        assert affordable_max_tokens(_affordable_402(200), 65536) is None
        assert affordable_max_tokens(_affordable_402(21845), 16000) is None
        # Other errors are not affordable-size errors.
        assert affordable_max_tokens(ValueError("can only afford 5000"), 9000) is None

    def test_chat_retries_once_at_affordable_size(self, monkeypatch):
        from gptme.llm.llm_openai import retry_on_openai_error

        monkeypatch.delenv("GPTME_TEST_MAX_RETRIES", raising=False)
        seen: list[int | None] = []

        @retry_on_openai_error(max_retries=1, base_delay=0)
        def call(*, max_tokens=None):
            seen.append(max_tokens)
            if max_tokens == 65536:
                raise _affordable_402(21845)
            return "ok"

        # max_retries=1 allows no transient retry: the corrected request is free.
        assert call(max_tokens=65536) == "ok"
        assert seen == [65536, 21845]

    def test_chat_second_402_raises(self, monkeypatch):
        from gptme.llm.llm_openai import retry_on_openai_error

        monkeypatch.delenv("GPTME_TEST_MAX_RETRIES", raising=False)
        seen: list[int | None] = []

        @retry_on_openai_error(max_retries=3, base_delay=0)
        def call(*, max_tokens=None):
            seen.append(max_tokens)
            raise _affordable_402(max_tokens // 2)

        with pytest.raises(openai.APIStatusError):
            call(max_tokens=65536)
        # One corrected request, then the non-transient 402 is raised.
        assert seen == [65536, 32768]

    def test_stream_retries_once_at_affordable_size(self, monkeypatch):
        from gptme.llm.llm_openai import retry_generator_on_openai_error

        monkeypatch.delenv("GPTME_TEST_MAX_RETRIES", raising=False)
        seen: list[int | None] = []

        @retry_generator_on_openai_error(max_retries=1, base_delay=0)
        def gen(*, max_tokens=None):
            seen.append(max_tokens)
            if max_tokens == 65536:
                raise _affordable_402(21845)
            yield "chunk"

        assert list(gen(max_tokens=65536)) == ["chunk"]
        assert seen == [65536, 21845]

    def test_resend_counts_against_recovery_budget(self, monkeypatch):
        """Inside reply recovery, the resend is debited like any provider send."""
        from gptme.llm.llm_openai import retry_on_openai_error
        from gptme.llm.recovery import recovery_scope, reserve_recovery_request

        monkeypatch.delenv("GPTME_TEST_MAX_RETRIES", raising=False)
        monkeypatch.setenv("GPTME_LLM_MAX_RETRIES", "2")
        seen: list[int | None] = []

        @retry_on_openai_error(base_delay=0)
        def call(*, max_tokens=None):
            reserve_recovery_request()  # what the real send path does
            seen.append(max_tokens)
            if max_tokens == 65536:
                raise _affordable_402(21845)
            return "ok"

        with recovery_scope() as budget:
            assert call(max_tokens=65536) == "ok"
        assert seen == [65536, 21845]
        assert budget.requests == 2

    def test_exhausted_recovery_budget_raises_original_402(self, monkeypatch):
        """With no request left, the 402 surfaces instead of a budget error."""
        from gptme.llm.llm_openai import retry_generator_on_openai_error
        from gptme.llm.recovery import recovery_scope, reserve_recovery_request

        monkeypatch.delenv("GPTME_TEST_MAX_RETRIES", raising=False)
        monkeypatch.setenv("GPTME_LLM_MAX_RETRIES", "1")
        seen: list[int | None] = []

        @retry_generator_on_openai_error(base_delay=0)
        def gen(*, max_tokens=None):
            reserve_recovery_request()
            seen.append(max_tokens)
            raise _affordable_402(21845)
            yield "unreachable"

        with recovery_scope(), pytest.raises(openai.APIStatusError):
            list(gen(max_tokens=65536))
        assert seen == [65536]

    def test_stop_during_first_request_blocks_resend(self, monkeypatch):
        """A Stop that lands while the first send is pending sends nothing more."""
        from gptme.llm.llm_openai import retry_on_openai_error
        from gptme.llm.recovery import generation_gate

        class _Stopped(Exception):
            pass

        monkeypatch.delenv("GPTME_TEST_MAX_RETRIES", raising=False)
        stopped = False
        seen: list[int | None] = []

        def gate() -> None:
            if stopped:
                raise _Stopped

        @retry_on_openai_error(base_delay=0)
        def call(*, max_tokens=None):
            nonlocal stopped
            seen.append(max_tokens)
            stopped = True  # Stop pressed while this request is in flight
            raise _affordable_402(21845)

        with generation_gate(gate), pytest.raises(_Stopped):
            call(max_tokens=65536)
        assert seen == [65536]

    def test_strict_request_limit_is_preserved(self, monkeypatch):
        """An explicit max_provider_requests bound is never exceeded by the resend."""
        from gptme.llm import request_limits as rl
        from gptme.llm.llm_openai import retry_on_openai_error

        monkeypatch.delenv("GPTME_TEST_MAX_RETRIES", raising=False)
        seen: list[int | None] = []

        @retry_on_openai_error(base_delay=0)
        def call(*, max_tokens=None):
            limit = rl._limits.get()
            assert limit is not None
            limit.used += 1  # reserve_request's debit, without a real client
            seen.append(max_tokens)
            raise _affordable_402(21845)

        with (
            rl.request_limits("openrouter/vendor/model", 10_000, 1),
            pytest.raises(openai.APIStatusError),
        ):
            call(max_tokens=65536)
        assert seen == [65536]

    def test_explicit_flag_skips_affordable_retry(self, monkeypatch):
        """An explicit --max-tokens size is not silently lowered on 402."""
        from gptme.llm.llm_openai import retry_on_openai_error

        monkeypatch.delenv("GPTME_TEST_MAX_RETRIES", raising=False)
        seen: list[int | None] = []

        @retry_on_openai_error(max_retries=1, base_delay=0)
        def call(*, max_tokens=None, max_tokens_explicit=False):
            seen.append(max_tokens)
            raise _affordable_402(21845)

        with pytest.raises(openai.APIStatusError):
            call(max_tokens=65536, max_tokens_explicit=True)
        assert seen == [65536]

    def test_stream_explicit_flag_skips_affordable_retry(self, monkeypatch):
        from gptme.llm.llm_openai import retry_generator_on_openai_error

        monkeypatch.delenv("GPTME_TEST_MAX_RETRIES", raising=False)
        seen: list[int | None] = []

        @retry_generator_on_openai_error(max_retries=1, base_delay=0)
        def gen(*, max_tokens=None, max_tokens_explicit=False):
            seen.append(max_tokens)
            raise _affordable_402(21845)
            yield "unreachable"

        with pytest.raises(openai.APIStatusError):
            list(gen(max_tokens=65536, max_tokens_explicit=True))
        assert seen == [65536]

    def test_gptme_max_tokens_env_skips_affordable_retry(self, monkeypatch):
        """GPTME_MAX_TOKENS is an explicit size: a 402 is not resent smaller."""
        from gptme.llm import _chat_complete
        from gptme.llm.llm_openai import retry_on_openai_error

        monkeypatch.setenv("GPTME_MAX_TOKENS", "65536")
        monkeypatch.delenv("GPTME_TEST_MAX_RETRIES", raising=False)
        seen: list[int | None] = []

        @retry_on_openai_error(max_retries=1, base_delay=0)
        def fake_chat(*args, max_tokens=None, max_tokens_explicit=False, **kwargs):
            seen.append(max_tokens)
            raise _affordable_402(21845)

        monkeypatch.setattr("gptme.llm.llm_openai.chat", fake_chat)

        with pytest.raises(openai.APIStatusError):
            _chat_complete(
                [Message(role="user", content="hi")],
                "openrouter/vendor/model",
                None,
            )
        assert seen == [65536]

    def test_chat_complete_arg_skips_affordable_retry(self, monkeypatch):
        """An explicit max_tokens argument is not resent smaller on 402."""
        from gptme.llm import _chat_complete
        from gptme.llm.llm_openai import retry_on_openai_error

        monkeypatch.delenv("GPTME_MAX_TOKENS", raising=False)
        monkeypatch.delenv("GPTME_TEST_MAX_RETRIES", raising=False)
        seen: list[int | None] = []

        @retry_on_openai_error(max_retries=1, base_delay=0)
        def fake_chat(*args, max_tokens=None, max_tokens_explicit=False, **kwargs):
            seen.append(max_tokens)
            raise _affordable_402(21845)

        monkeypatch.setattr("gptme.llm.llm_openai.chat", fake_chat)

        with pytest.raises(openai.APIStatusError):
            _chat_complete(
                [Message(role="user", content="hi")],
                "openrouter/vendor/model",
                None,
                max_tokens=65536,
            )
        assert seen == [65536]

    def test_chat_complete_default_still_retries(self, monkeypatch):
        """A metadata/default size is still resent once at the affordable size."""
        from gptme.llm import _chat_complete, models
        from gptme.llm.llm_openai import retry_on_openai_error
        from gptme.llm.models import ModelMeta

        monkeypatch.delenv("GPTME_MAX_TOKENS", raising=False)
        monkeypatch.delenv("GPTME_TEST_MAX_RETRIES", raising=False)
        monkeypatch.setattr(
            models,
            "get_model",
            lambda _model: ModelMeta("openrouter", "vendor/model", context=200_000),
        )
        seen: list[int | None] = []

        @retry_on_openai_error(max_retries=1, base_delay=0)
        def fake_chat(*args, max_tokens=None, max_tokens_explicit=False, **kwargs):
            seen.append(max_tokens)
            if max_tokens == 16_000:
                raise _affordable_402(8_000)
            return "ok", None

        monkeypatch.setattr("gptme.llm.llm_openai.chat", fake_chat)

        result, _ = _chat_complete(
            [Message(role="user", content="hi")],
            "openrouter/vendor/model",
            None,
        )
        assert result == "ok"
        assert seen == [16_000, 8_000]


class TestChatCompletionsRefusal:
    """Chat Completions chat() and stream() should surface refusal text."""

    def test_chat_returns_refusal_when_content_is_none(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        mock_client = MagicMock()
        mock_choice = SimpleNamespace(
            finish_reason="stop",
            message=SimpleNamespace(
                content=None,
                refusal="I cannot help with that.",
                tool_calls=None,
            ),
        )
        mock_response = SimpleNamespace(
            choices=[mock_choice],
            usage=None,
        )
        raw_response = MagicMock()
        raw_response.parse.return_value = mock_response
        raw_response.headers = {}
        mock_client.chat.completions.with_raw_response.create.return_value = (
            raw_response
        )
        monkeypatch.setattr(llm_openai, "get_client", lambda _provider: mock_client)

        text, _meta = llm_openai.chat(
            [Message("user", "Hello")], "openai/gpt-4o-mini", None
        )
        assert text == "I cannot help with that."

    def test_stream_yields_refusal_deltas(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        chunks = [
            SimpleNamespace(
                choices=[
                    SimpleNamespace(
                        delta=SimpleNamespace(
                            content=None,
                            refusal="I cannot ",
                            tool_calls=None,
                        ),
                        finish_reason=None,
                    )
                ],
                usage=None,
            ),
            SimpleNamespace(
                choices=[
                    SimpleNamespace(
                        delta=SimpleNamespace(
                            content=None,
                            refusal="help with that.",
                            tool_calls=None,
                        ),
                        finish_reason="stop",
                    )
                ],
                usage=None,
            ),
        ]
        mock_client = MagicMock()
        mock_client.chat.completions.create.return_value = iter(chunks)
        monkeypatch.setattr(llm_openai, "get_client", lambda _provider: mock_client)

        text, _meta = _collect_stream_result(
            llm_openai.stream([Message("user", "Hello")], "openai/gpt-4o-mini", None)
        )
        assert text == "I cannot help with that."

    def test_stream_closes_reasoning_block_before_refusal(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        chunks = [
            SimpleNamespace(
                choices=[
                    SimpleNamespace(
                        delta=SimpleNamespace(
                            reasoning_content="evaluating request",
                            content=None,
                            refusal=None,
                            tool_calls=None,
                        ),
                        finish_reason=None,
                    )
                ],
                usage=None,
            ),
            SimpleNamespace(
                choices=[
                    SimpleNamespace(
                        delta=SimpleNamespace(
                            reasoning_content=None,
                            content=None,
                            refusal="I must decline.",
                            tool_calls=None,
                        ),
                        finish_reason="stop",
                    )
                ],
                usage=None,
            ),
        ]
        mock_client = MagicMock()
        mock_client.chat.completions.create.return_value = iter(chunks)
        monkeypatch.setattr(llm_openai, "get_client", lambda _provider: mock_client)

        text, _meta = _collect_stream_result(
            llm_openai.stream([Message("user", "Hello")], "openai/gpt-4o-mini", None)
        )
        assert text == "<think>\nevaluating request\n</think>\n\nI must decline."


class TestDegenerationDetectorRunawayCode:
    """A runaway loop inside (or after) a code fence must still trip the guard."""

    @staticmethod
    def _feed_chunked(det, text, size=7):
        return any(det.feed(text[i : i + size]) for i in range(0, len(text), size))

    def test_unclosed_fence_repeated_command_trips(self):
        """Issue #6544: ``cat games.txt`` streamed thousands of times."""
        from gptme.llm._degeneration import _RepetitionDetector

        det = _RepetitionDetector()
        stream = "```shell\n" + "cat games.txt\n" * 4096
        assert self._feed_chunked(det, stream)
        assert det.score >= 0.95

    def test_newline_free_loop_inside_fence_trips(self):
        from gptme.llm._degeneration import _RepetitionDetector

        det = _RepetitionDetector()
        assert self._feed_chunked(det, "```shell\n" + "cat games.txt " * 4096)

    def test_repeated_closed_fences_trip(self):
        from gptme.llm._degeneration import _RepetitionDetector

        det = _RepetitionDetector()
        assert self._feed_chunked(det, "```shell\ncat games.txt\n```\n" * 4096)

    def test_moderately_repetitive_code_does_not_trip(self):
        from gptme.llm._degeneration import (
            _DEGEN_CODE_MIN_CONTENT,
            _RepetitionDetector,
        )

        det = _RepetitionDetector()
        # Well past the code-scoring gate, so the code window is really scored.
        code = "```python\n" + "".join(f"assert f({i}) == {i}\n" for i in range(800))
        assert len(code) > _DEGEN_CODE_MIN_CONTENT + 1000
        assert not self._feed_chunked(det, code + "```\n")
        assert det.checks_performed > 0

    def test_crossing_the_code_gate_does_not_burst_checks(self):
        """The pre-gate backlog must not fire back-to-back checks on one window."""
        from gptme.llm._degeneration import (
            _DEGEN_CODE_MIN_CONTENT,
            _RepetitionDetector,
        )

        det = _RepetitionDetector()
        unique = "".join(f"v{i} = {i * 7919 % 10007}\n" for i in range(600))
        head = "```python\n" + unique[: _DEGEN_CODE_MIN_CONTENT - 2000]
        tail = "cat games.txt\n" * 150  # the last 2000+ chars are a loop
        assert not det.feed(head)
        # One chunk carries the stream across the gate; only ~100 chars of it
        # lie past the gate, which is less than one check interval.
        assert not det.feed(tail[: 2000 + 100])
        assert det.checks_performed == 0

    def test_flushed_carry_does_not_turn_continuation_into_fence(self):
        """Backticks that continue a long flushed line are not a closing fence."""
        from gptme.llm._degeneration import _RepetitionDetector

        det = _RepetitionDetector()
        long_line = 's = "' + "".join(f"{i:x}" for i in range(1200))
        assert len(long_line) > 2000
        assert not det.feed("```python\n" + long_line)
        assert det._in_code
        # The next chunk starts with backticks, but mid-line.
        assert not det.feed("``` still the same string\n")
        assert det._in_code
        # A genuine fence on its own line afterwards closes the block.
        assert not det.feed("```\n")
        assert not det._in_code

    def test_long_unique_code_does_not_trip(self):
        from gptme.llm._degeneration import _RepetitionDetector

        det = _RepetitionDetector()
        code = "```python\n" + "".join(
            f"def func_{i}(arg_{i}):\n    return arg_{i} * {i} + {i * 7}\n\n"
            for i in range(500)
        )
        assert not self._feed_chunked(det, code)


@pytest.mark.parametrize("value", ["0", "-1", "nan", "-inf"])
def test_llm_api_timeout_rejects_non_positive_or_nan(monkeypatch, value):
    """0 made every request time out instantly (11 retries with backoff); -1/nan
    failed late with an opaque httpx error. Reject them at client init."""
    from unittest.mock import patch

    import gptme.llm.llm_openai as llm_openai
    from gptme.config import get_config

    monkeypatch.setenv("LLM_API_TIMEOUT", value)
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    llm_openai.clients.clear()
    with (
        patch("openai.OpenAI"),
        pytest.raises(ValueError, match="Invalid LLM_API_TIMEOUT"),
    ):
        llm_openai.init("openai", get_config())


def test_parse_api_timeout_values():
    from gptme.llm.constants import parse_api_timeout

    assert parse_api_timeout("", None) is None
    assert parse_api_timeout("300", None) == 300.0
    assert parse_api_timeout("0.5", None) == 0.5


class TestReasoningOutsideOutputCount:
    """Providers that bill reasoning as output but leave it out of the output count.

    The usage objects are real replies from 2026-12-24.
    """

    @staticmethod
    def _usage(prompt: int, completion: int, total: int, reasoning: int | None = None):
        from openai.types.completion_usage import CompletionUsage

        raw: dict = {
            "prompt_tokens": prompt,
            "completion_tokens": completion,
            "total_tokens": total,
        }
        if reasoning is not None:
            raw["completion_tokens_details"] = {"reasoning_tokens": reasoning}
        return CompletionUsage.model_validate(raw)

    @pytest.mark.parametrize(
        ("model", "usage", "output", "reasoning"),
        [
            # Gemini: only the total shows it
            ("gemini/gemini-3-flash-preview", (13, 11, 158), 145, 134),
            # cut off by the token limit while still thinking
            ("gemini/gemini-3-flash-preview", (18, 0, 55), 37, 37),
            # xAI: named in the details, not in the output count
            ("xai/grok-4-fast", (206, 2, 624, 416), 418, 416),
            # OpenAI: already part of the output count
            ("openai/gpt-5", (100, 50, 150, 40), 50, 40),
            # an unexplained gap elsewhere is not guessed to be reasoning
            ("groq/some-model", (13, 11, 158), 11, None),
            ("gemini/gemini-2.5-flash", (13, 3, 16), 3, None),
        ],
    )
    def test_output_includes_reasoning(self, model, usage, output, reasoning):
        from gptme.llm.llm_openai import _record_usage

        metadata = _record_usage(self._usage(*usage), model)

        assert metadata is not None
        assert metadata["usage"]["input_tokens"] == usage[0]
        assert metadata["usage"]["output_tokens"] == output
        assert metadata["usage"].get("reasoning_tokens") == reasoning

    def test_reasoning_is_in_the_cost(self):
        from gptme.llm.llm_openai import _record_usage
        from gptme.llm.models import get_model

        model = "gemini/gemini-3-flash-preview"
        metadata = _record_usage(self._usage(13, 11, 158), model)

        meta = get_model(model)
        assert metadata is not None
        assert metadata["cost"] == pytest.approx(
            (13 * meta.price_input + 145 * meta.price_output) / 1e6
        )

    def test_token_mismatch_is_not_shown_to_users(self, caplog):
        from gptme.llm.llm_openai import _record_usage

        with caplog.at_level("INFO"):
            _record_usage(self._usage(13, 11, 158), "gemini/gemini-3-flash-preview")
            _record_usage(self._usage(13, 11, 158), "groq/some-model")

        assert "does not match sum of parts" not in caplog.text


@pytest.mark.parametrize("model", ["qwen@q4_k_m", "@cf/meta/llama"])
@pytest.mark.parametrize("kind", ["stream", "chat"])
def test_model_id_with_at_sign_is_sent_whole(kind, model):
    """``@`` is only an OpenRouter suffix; other providers use it in model ids."""
    from unittest import mock

    from gptme.llm import llm_openai as o
    from gptme.message import Message

    sent = {}

    def create(**kw):
        sent.update(kw)
        raise SystemExit

    client = mock.MagicMock()
    client.base_url = "http://127.0.0.1:1/v1"
    client.chat.completions.create = create
    client.chat.completions.with_raw_response.create = create
    client.with_options.return_value = client
    patched = mock.patch.object(o, "get_client", return_value=client)
    with patched, pytest.raises(SystemExit):
        result = getattr(o, kind)([Message("user", "hi")], f"local/{model}", None)
        if kind == "stream":
            list(result)
    assert sent["model"] == model
