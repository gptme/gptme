import json
import logging
import os
import re
import time
from dataclasses import replace
from pathlib import Path
from typing import assert_type, cast

import httpx2
import pytest
from anthropic import Anthropic
from pydantic import TypeAdapter

import gptme.llm.llm_anthropic as llm_anthropic
from gptme.config import get_config, set_config
from gptme.llm.llm_anthropic import (
    _HAS_OUTPUT_CONFIG,
    _adjust_thinking_budget,
    _build_thinking_param,
    _fast_mode_kwargs,
    _output_config_kwargs,
    _prepare_messages_for_api,
    _requires_adaptive_thinking,
    _resolve_effort_level,
    _resolve_thinking_budget,
)
from gptme.llm.utils import extract_tool_uses_from_assistant_message
from gptme.message import Message
from gptme.prompts import SYSTEM_PROMPT_CACHE_BOUNDARY
from gptme.tools import ToolUse, get_tool, init_tools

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


def test_reinit_requires_non_empty_api_key():
    with pytest.raises(ValueError, match="api_key must be non-empty"):
        llm_anthropic.reinit("")


class _EnvConfig:
    def __init__(self, env: dict[str, str]):
        self.env = env

    def get_env(self, key: str, default: str | None = None) -> str | None:
        return self.env.get(key, default)


def _restore_anthropic_globals():
    return (
        llm_anthropic._anthropic,
        llm_anthropic._is_proxy,
        llm_anthropic._anthropic_gptme,
        llm_anthropic._anthropic_gptme_key,
    )


def test_anthropic_base_url_from_config_not_os_environ(monkeypatch):
    """config.toml [env] ANTHROPIC_BASE_URL must reach the client.

    The SDK only reads os.environ. gptme's [env] contract is get_env(), so
    passing base_url=None made a config-only value hit api.anthropic.com.
    """
    saved = _restore_anthropic_globals()
    monkeypatch.delenv("ANTHROPIC_BASE_URL", raising=False)
    monkeypatch.delenv("LLM_PROXY_URL", raising=False)
    cfg = _EnvConfig({"ANTHROPIC_BASE_URL": "http://127.0.0.1:9992"})
    monkeypatch.setattr("gptme.config.get_config", lambda: cfg)
    try:
        llm_anthropic._init_anthropic("sk-ant-x")
        client = llm_anthropic.get_client()
        assert client is not None
        assert str(client.base_url).rstrip("/") == "http://127.0.0.1:9992"
        assert llm_anthropic._is_proxy is False
    finally:
        (
            llm_anthropic._anthropic,
            llm_anthropic._is_proxy,
            llm_anthropic._anthropic_gptme,
            llm_anthropic._anthropic_gptme_key,
        ) = saved


def test_llm_proxy_url_wins_over_anthropic_base_url(monkeypatch):
    saved = _restore_anthropic_globals()
    monkeypatch.delenv("ANTHROPIC_BASE_URL", raising=False)
    cfg = _EnvConfig({"ANTHROPIC_BASE_URL": "http://127.0.0.1:9992"})
    monkeypatch.setattr("gptme.config.get_config", lambda: cfg)
    try:
        llm_anthropic._init_anthropic("sk-ant-x", proxy_url="http://127.0.0.1:9993")
        client = llm_anthropic.get_client()
        assert client is not None
        assert str(client.base_url).rstrip("/") == "http://127.0.0.1:9993"
        assert llm_anthropic._is_proxy is True
    finally:
        (
            llm_anthropic._anthropic,
            llm_anthropic._is_proxy,
            llm_anthropic._anthropic_gptme,
            llm_anthropic._anthropic_gptme_key,
        ) = saved


def test_process_env_anthropic_base_url_still_reaches_sdk(monkeypatch):
    saved = _restore_anthropic_globals()
    monkeypatch.setenv("ANTHROPIC_BASE_URL", "http://127.0.0.1:9991")
    monkeypatch.setattr("gptme.config.get_config", lambda: _EnvConfig({}))
    try:
        llm_anthropic._init_anthropic("sk-ant-x")
        client = llm_anthropic.get_client()
        assert client is not None
        assert str(client.base_url).rstrip("/") == "http://127.0.0.1:9991"
        assert llm_anthropic._is_proxy is False
    finally:
        (
            llm_anthropic._anthropic,
            llm_anthropic._is_proxy,
            llm_anthropic._anthropic_gptme,
            llm_anthropic._anthropic_gptme_key,
        ) = saved


def test_message_conversion():
    messages = [
        Message(role="system", content="Initial Message", pinned=True, hide=True),
        Message(role="system", content="Project prompt", hide=True),
        Message(role="user", content="First user prompt"),
    ]

    messages_dicts, system_messages, tools = _prepare_messages_for_api(messages, None)

    assert tools is None

    assert system_messages == [
        {
            "type": "text",
            "text": "Initial Message\n\nProject prompt",
            "cache_control": {"type": "ephemeral"},
        }
    ]

    assert list(messages_dicts) == [
        {
            "role": "user",
            "content": [
                {
                    "type": "text",
                    "text": "First user prompt",
                    "cache_control": {"type": "ephemeral"},
                }
            ],
        }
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

    messages_dicts, _, _ = _prepare_messages_for_api(messages, None)

    assert messages_dicts == [
        {
            "role": "user",
            "content": [
                {
                    "type": "text",
                    "text": "First user prompt",
                    "cache_control": {"type": "ephemeral"},
                }
            ],
        },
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
            "role": "user",
            "content": [
                {
                    "type": "text",
                    "text": "<system>Saved to toto.txt</system>",
                    "cache_control": {"type": "ephemeral"},
                }
            ],
        },
    ]


@pytest.mark.parametrize(
    ("content", "has_call", "thinking"),
    [
        # Signed thinking followed by a plain answer, no tool call
        (
            "<think>\nsimple arithmetic\n<!-- think-sig: SIG123 -->\n</think>\n\nThe answer is 4.",
            False,
            "simple arithmetic",
        ),
        # Text after a native tool call, on the next line
        (
            'Let me save it.\n@save(call_1): {"path": "a.txt", "content": "x"}\nThe answer is 4.',
            True,
            None,
        ),
        # Streamed text directly after the tool JSON, on the same line
        (
            'Let me save it.\n@save(call_1): {"path": "a.txt", "content": "x"}The answer is 4.',
            True,
            None,
        ),
    ],
)
def test_assistant_text_survives_tool_conversion(
    content: str, has_call: bool, thinking: str | None
):
    """Answer text must not be dropped when a turn has thinking or a tool call."""
    init_tools(allowlist=["save"])
    tool_save = get_tool("save")
    assert tool_save
    messages = [
        Message(role="system", content="System prompt"),
        Message(role="user", content="What is 2+2?"),
        Message(role="assistant", content=content),
    ]
    if has_call:
        messages.append(Message(role="system", content="Saved", call_id="call_1"))
    messages.append(Message(role="user", content="Thanks"))

    messages_dicts, _, _ = _prepare_messages_for_api(messages, [tool_save])

    assistant = next(m for m in messages_dicts if m["role"] == "assistant")
    parts: list[dict] = json.loads(json.dumps(assistant["content"]))
    texts = [p["text"] for p in parts if p["type"] == "text"]
    assert any("The answer is 4." in t for t in texts), parts
    assert not any("@save" in t or '"content"' in t for t in texts), parts
    tool_uses = [p for p in parts if p["type"] == "tool_use"]
    assert len(tool_uses) == (1 if has_call else 0), parts
    if thinking:
        assert {
            "type": "thinking",
            "thinking": thinking,
            "signature": "SIG123",
        } in parts


def test_unsigned_thinking_without_tool_call_is_kept_verbatim():
    """Visible <think> text from a non-reasoning model is not a signed
    thinking block: it must not be stripped from later requests."""
    init_tools(allowlist=["save"])
    tool_save = get_tool("save")
    assert tool_save
    content = "<think>\nweighing options\n</think>\n\nThe answer is 4."
    messages = [
        Message(role="system", content="System prompt"),
        Message(role="user", content="What is 2+2?"),
        Message(role="assistant", content=content),
        Message(role="user", content="Thanks"),
    ]

    messages_dicts, _, _ = _prepare_messages_for_api(messages, [tool_save])

    assistant = next(m for m in messages_dicts if m["role"] == "assistant")
    dumped = json.dumps(assistant["content"])
    assert "weighing options" in dumped, assistant
    assert "The answer is 4." in dumped, assistant


@pytest.mark.parametrize("tag", ["think", "thinking"])
@pytest.mark.parametrize(
    ("signature", "framed"), [("", False), ("SIG123", False), ("SIG123", True)]
)
def test_interleaved_thinking_preserves_tool_call_boundaries(
    tag: str, signature: str, framed: bool
) -> None:
    """Thinking follows streamed tool JSON without a leading newline."""
    init_tools(allowlist=["save"])
    tool_save = get_tool("save")
    assert tool_save
    signature_comment = f"\n<!-- think-sig: {signature} -->" if signature else ""
    if framed:
        footer = llm_anthropic._thinking_footer(signature, "Next file")
        signature_comment = f"\n{footer}"
    content = (
        '\n@save(call_1): {"path": "a.txt", "content": "x"}'
        f"<{tag}>\nNext file{signature_comment}\n</{tag}>\n\n"
        '\n@save(call_2): {"path": "b.txt", "content": "y"}'
    )
    messages = [
        Message(role="system", content="System prompt"),
        Message(role="user", content="Save both files"),
        Message(role="assistant", content=content),
        Message(role="system", content="Saved a.txt", call_id="call_1"),
        Message(role="system", content="Saved b.txt", call_id="call_2"),
        Message(role="user", content="Thanks"),
    ]

    messages_dicts, _, _ = _prepare_messages_for_api(messages, [tool_save])

    assistant = next(m for m in messages_dicts if m["role"] == "assistant")
    parts: list[dict] = json.loads(json.dumps(assistant["content"]))
    calls = [p for p in parts if p["type"] == "tool_use"]
    assert [p["id"] for p in calls] == ["call_1", "call_2"], parts
    assert [p["input"] for p in calls] == [
        {"path": "a.txt", "content": "x"},
        {"path": "b.txt", "content": "y"},
    ]
    assert not any("@save" in p["text"] for p in parts if p["type"] == "text")
    thinking = [p for p in parts if p["type"] == "thinking"]
    assert thinking == (
        [{"type": "thinking", "thinking": "Next file", "signature": signature}]
        if signature
        else []
    )


def test_same_line_text_after_tool_call_is_not_parsed_as_call():
    """Text after a call's JSON is mid-line, so a call-like example in it
    stays text instead of becoming a second call."""
    init_tools(allowlist=["save"])
    content = (
        '@save(call_1): {"path": "a.txt", "content": "x"}'
        '@save(call_2): {"path": "b.txt", "content": "y"}\n'
        '@save(call_3): {"path": "c.txt", "content": "z"}'
    )

    parts, tool_uses = extract_tool_uses_from_assistant_message(
        content, tool_format_override="tool"
    )

    assert [t.call_id for t in tool_uses] == ["call_1", "call_3"]
    assert any("@save(call_2)" in p["text"] for p in parts), parts


@pytest.mark.parametrize(
    "content",
    [
        # Text continues on the next line after same-line text
        '@save(call_1): {"path": "a.txt", "content": "x"}- one\n- two',
        # ...and the next part ends at another call
        '@save(call_1): {"path": "a.txt", "content": "x"}- one\n- two\n'
        '@save(call_2): {"path": "b.txt", "content": "y"}',
    ],
)
def test_same_line_text_after_tool_call_stays_one_part(content: str):
    """Providers join parts with blank lines, so text after a call that
    spans lines must be one part, or a list or code sample breaks apart."""
    init_tools(allowlist=["save"])

    parts, _ = extract_tool_uses_from_assistant_message(
        content, tool_format_override="tool"
    )

    texts = [p["text"] for p in parts]
    assert texts == ["- one\n- two\n"], parts


@pytest.mark.parametrize(
    "content",
    [
        "Here is the chart.",
        "<think>\nlooking\n<!-- think-sig: SIG123 -->\n</think>\n\nHere is the chart.",
    ],
)
def test_assistant_images_survive_tool_conversion(content: str, tmp_path: Path):
    """Images attached to an assistant reply stay when native tools are on."""
    from PIL import Image

    image = tmp_path / "chart.png"
    Image.new("RGB", (2, 2)).save(image)
    init_tools(allowlist=["save"])
    tool_save = get_tool("save")
    assert tool_save
    messages = [
        Message(role="system", content="System prompt"),
        Message(role="user", content="Plot it"),
        Message(role="assistant", content=content, files=[image]),
        Message(role="user", content="Thanks"),
    ]

    messages_dicts, _, _ = _prepare_messages_for_api(messages, [tool_save])

    assistant = next(m for m in messages_dicts if m["role"] == "assistant")
    parts: list[dict] = json.loads(json.dumps(assistant["content"]))
    assert [p["type"] for p in parts].count("image") == 1, parts
    assert parts[-1]["type"] == "image", parts
    texts = [p["text"] for p in parts if p["type"] == "text"]
    assert any("Here is the chart." in t for t in texts), parts


@pytest.mark.parametrize("has_call", [False, True])
def test_assistant_attachment_labels_stay_with_images(has_call: bool, tmp_path: Path):
    """The production converter must retain each file label beside its image."""
    from PIL import Image

    images = [tmp_path / "first.png", tmp_path / "second.png"]
    for image, color in zip(images, ["red", "blue"], strict=True):
        Image.new("RGB", (2, 2), color=color).save(image)
    init_tools(allowlist=["save"])
    tool_save = get_tool("save")
    assert tool_save
    content = (
        "<think>\nlooking\n<!-- think-sig: SIG123 -->\n</think>\nHere are the charts."
    )
    if has_call:
        content += '\n@save(call_1): {"path": "a.txt", "content": "x"}'
    messages = [
        Message(role="system", content="System prompt"),
        Message(role="user", content="Compare the charts"),
        Message(role="assistant", content=content, files=[*images]),
    ]
    if has_call:
        messages.append(Message(role="system", content="Saved", call_id="call_1"))
    messages.append(Message(role="user", content="Thanks"))

    messages_dicts, _, _ = _prepare_messages_for_api(messages, [tool_save])

    assistant = next(m for m in messages_dicts if m["role"] == "assistant")
    parts: list[dict] = json.loads(json.dumps(assistant["content"]))
    assert parts[0] == {
        "type": "thinking",
        "thinking": "looking",
        "signature": "SIG123",
    }
    image_indices = [i for i, part in enumerate(parts) if part["type"] == "image"]
    assert len(image_indices) == 2, parts
    for image, index in zip(images, image_indices, strict=True):
        assert parts[index - 1]["type"] == "text", parts
        assert (
            parts[index - 1]["text"].strip().endswith(f"![{image.name}]({image.name}):")
        ), parts
        other = images[1] if image == images[0] else images[0]
        assert other.name not in parts[index - 1]["text"], parts
    assert sum(p["type"] == "tool_use" for p in parts) == has_call


def test_text_after_tool_call_precedes_attached_image():
    """Text that follows a tool call must stay before an attached image:
    the image is appended while the text is still pending otherwise."""
    init_tools(allowlist=["save"])

    content = [
        {
            "type": "text",
            "text": '@save(call_1): {"path": "a.txt", "content": "x"}'
            "Here is the chart.",
        },
        {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}},
    ]

    parts, tool_uses = extract_tool_uses_from_assistant_message(
        cast("list[dict[str, str]]", content), tool_format_override="tool"
    )

    assert [t.call_id for t in tool_uses] == ["call_1"]
    assert [p["type"] for p in parts] == ["text", "image_url"], parts
    assert parts[0]["text"].strip() == "Here is the chart."


def test_text_around_an_image_keeps_its_order():
    """Text on both sides of an image stays separate and in place; buffering
    the first text while appending the image would move the image first."""
    init_tools(allowlist=["save"])

    content = [
        {"type": "text", "text": "Before"},
        {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}},
        {"type": "text", "text": "After"},
    ]

    parts, tool_uses = extract_tool_uses_from_assistant_message(
        cast("list[dict[str, str]]", content), tool_format_override="tool"
    )

    assert tool_uses == []
    assert [p["type"] for p in parts] == ["text", "image_url", "text"], parts
    assert parts[0]["text"].strip() == "Before"
    assert parts[2]["text"].strip() == "After"


@pytest.mark.parametrize("separator", ["", "\n"])
def test_native_calls_keep_their_order_relative_to_text_and_images(
    tmp_path: Path, separator: str
) -> None:
    from PIL import Image

    init_tools(allowlist=["save"])
    tool_save = get_tool("save")
    assert tool_save is not None
    image = tmp_path / "chart.png"
    Image.new("RGB", (2, 2)).save(image)
    messages = [
        Message(role="system", content="System prompt"),
        Message(role="user", content="Save both files"),
        Message(
            role="assistant",
            content=(
                'Before saving.\n@save(call_1): {"path":"a.txt","content":"x"}'
                f"{separator}First saved.\n"
                '@save(call_2): {"path":"b.txt","content":"y"}\nBoth saved.'
            ),
            files=[image],
        ),
        Message(role="system", content="Saved a.txt", call_id="call_1"),
        Message(role="system", content="Saved b.txt", call_id="call_2"),
    ]
    converted, _, _ = _prepare_messages_for_api(messages, [tool_save])
    assistant = next(m for m in converted if m["role"] == "assistant")
    parts: list[dict] = json.loads(json.dumps(assistant["content"]))
    order = []
    for part in parts:
        if part["type"] == "tool_use":
            order.append(part["id"])
        elif part["type"] == "image":
            order.append("image")
        elif part["type"] == "text":
            order.extend(
                text
                for text in ("Before saving.", "First saved.", "Both saved.")
                if text in part["text"]
            )
    assert order == [
        "Before saving.",
        "call_1",
        "First saved.",
        "call_2",
        "Both saved.",
        "image",
    ], parts


def test_native_calls_stay_on_both_sides_of_an_image() -> None:
    init_tools(allowlist=["save"])
    image = {
        "type": "image",
        "source": {"type": "base64", "media_type": "image/png", "data": "AAAA"},
    }
    content = [
        {"type": "text", "text": '@save(call_1): {"path":"a.txt","content":"x"}'},
        image,
        {"type": "text", "text": '@save(call_2): {"path":"b.txt","content":"y"}'},
    ]
    converted = list(
        llm_anthropic._handle_tools([{"role": "assistant", "content": content}])
    )
    parts = converted[0]["content"]
    assert [part["type"] for part in parts] == ["tool_use", "image", "tool_use"]
    assert parts[0]["id"] == "call_1"
    assert parts[1] == image
    assert parts[2]["id"] == "call_2"


def test_message_conversion_with_tools():
    init_tools(allowlist=["save"])

    messages = [
        Message(role="system", content="Initial Message", pinned=True, hide=True),
        Message(role="system", content="Project prompt", hide=True),
        Message(role="user", content="First user prompt"),
        Message(
            role="assistant",
            # Include the embedded signature so the thinking block survives round-trip.
            content='<thinking>\nSomething\n<!-- think-sig: test-sig-abc== -->\n</thinking>\n@save(tool_call_id): {"path": "path.txt", "content": "file_content"}',
        ),
        Message(role="system", content="Saved to toto.txt", call_id="tool_call_id"),
        Message(role="system", content="(Modified by user)", call_id="tool_call_id"),
    ]

    tool_save = get_tool("save")

    assert tool_save

    messages_dicts, _, tools = _prepare_messages_for_api(messages, [tool_save])

    assert tools == [
        {
            "name": "save",
            "description": EXPECTED_SAVE_TOOL_DESCRIPTION,
            "input_schema": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "The path of the file"},
                    "content": {"type": "string", "description": "The content to save"},
                },
                "required": ["path", "content"],
                "additionalProperties": False,
            },
        }
    ]

    # NOTE: <thinking> tags are converted to proper Anthropic thinking blocks.
    # The embedded <!-- think-sig: ... --> comment is parsed out to supply the
    # required `signature` field; without it the Anthropic API returns a 400.
    assert list(messages_dicts) == [
        {
            "role": "user",
            "content": [
                {
                    "type": "text",
                    "text": "First user prompt",
                    "cache_control": {"type": "ephemeral"},
                }
            ],
        },
        {
            "role": "assistant",
            "content": [
                {
                    "type": "thinking",
                    "thinking": "Something",
                    "signature": "test-sig-abc==",
                },
                {
                    "type": "tool_use",
                    "id": "tool_call_id",
                    "name": "save",
                    "input": {"path": "path.txt", "content": "file_content"},
                },
            ],
        },
        {
            "role": "user",
            "content": [
                {
                    "type": "tool_result",
                    "content": [
                        {
                            "type": "text",
                            "text": "Saved to toto.txt\n\n(Modified by user)",
                        }
                    ],
                    "tool_use_id": "tool_call_id",
                    "cache_control": {"type": "ephemeral"},
                }
            ],
        },
    ]


def test_message_conversion_preserves_empty_signed_thinking():
    """An empty thinking block still round-trips into the next request.

    Claude 5 can return signature-bearing thinking blocks whose text is empty;
    re-sending the history must carry the block back verbatim or Anthropic
    rejects the assistant turn.
    """
    init_tools(allowlist=["save"])

    messages = [
        Message(role="system", content="Project prompt", hide=True),
        Message(role="user", content="First user prompt"),
        Message(
            role="assistant",
            content=(
                "<thinking>\n<!-- think-sig: empty-sig== -->\n</thinking>\n"
                '@save(tool_call_id): {"path": "path.txt", "content": "file_content"}'
            ),
        ),
        Message(role="system", content="Saved", call_id="tool_call_id"),
    ]

    tool_save = get_tool("save")
    assert tool_save

    messages_dicts = list(_prepare_messages_for_api(messages, [tool_save])[0])
    assistant = next(m for m in messages_dicts if m["role"] == "assistant")
    assert assistant["content"] == [
        {
            "type": "thinking",
            "thinking": "",
            "signature": "empty-sig==",
        },
        {
            "type": "tool_use",
            "id": "tool_call_id",
            "name": "save",
            "input": {"path": "path.txt", "content": "file_content"},
        },
    ]


def test_message_conversion_with_tool_and_non_tool():
    init_tools(allowlist=["save", "shell"])

    messages = [
        Message(role="system", content="Initial Message", pinned=True, hide=True),
        Message(role="system", content="Project prompt", hide=True),
        Message(
            role="assistant",
            content='\n@save(tool_call_id): {"path": "path.txt", "content": "file_content"}',
        ),
        Message(role="system", content="Saved to toto.txt", call_id="tool_call_id"),
        Message(
            role="assistant",
            content=(
                "The script `hello.py` has been created. "
                "Run it using the command:\n\n```shell\npython hello.py\n```"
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

    messages_dicts, _, _ = _prepare_messages_for_api(messages, [tool_save, tool_shell])

    assert messages_dicts == [
        {
            "role": "assistant",
            "content": [
                {
                    "type": "tool_use",
                    "id": "tool_call_id",
                    "name": "save",
                    "input": {"path": "path.txt", "content": "file_content"},
                }
            ],
        },
        {
            "role": "user",
            "content": [
                {
                    "type": "tool_result",
                    "content": [{"type": "text", "text": "Saved to toto.txt"}],
                    "tool_use_id": "tool_call_id",
                    "cache_control": {"type": "ephemeral"},
                }
            ],
        },
        {
            "role": "assistant",
            "content": [
                {
                    "type": "text",
                    "text": "The script `hello.py` has been created. Run it using the command:\n\n```shell\npython hello.py\n```",
                }
            ],
        },
        {
            "role": "user",
            "content": [
                {
                    "type": "text",
                    "text": "<system>Ran command: `python hello.py`\n\n `Hello, world!`\n\n</system>",
                    "cache_control": {"type": "ephemeral"},
                }
            ],
        },
    ]


def test_boundary_keeps_dynamic_context_out_of_static_system_prompt():
    from gptme.logmanager.manager import prune_ephemeral_messages

    messages = [
        Message(role="system", content="Core prompt"),
        Message(role="system", content="Static workspace prompt"),
        Message(role="system", content=SYSTEM_PROMPT_CACHE_BOUNDARY),
        Message(role="system", content="Dynamic context"),
        Message(role="user", content="Actual user prompt"),
    ]
    messages = prune_ephemeral_messages(messages)

    messages_dicts, system_messages, _ = _prepare_messages_for_api(messages, None)

    assert system_messages == [
        {
            "type": "text",
            "text": "Core prompt\n\nStatic workspace prompt",
            "cache_control": {"type": "ephemeral"},
        }
    ]

    assert messages_dicts == [
        {
            "role": "user",
            "content": [
                {
                    "type": "text",
                    "text": "<system>"
                    + SYSTEM_PROMPT_CACHE_BOUNDARY
                    + "</system>\n\n<system>Dynamic context</system>\n\nActual user prompt",
                    "cache_control": {"type": "ephemeral"},
                }
            ],
        }
    ]


# Updated tests for generator retry behavior


def test_anthropic_rate_limit_honors_retry_after():
    """Anthropic rate-limit retries use the provider's requested cooldown."""
    from unittest.mock import patch

    from anthropic import RateLimitError
    from httpx2 import Request, Response

    from gptme.llm.llm_anthropic import _handle_anthropic_transient_error

    response = Response(
        429,
        headers={"Retry-After": "12"},
        request=Request("POST", "https://api.anthropic.com/v1/messages"),
    )
    error = RateLimitError("Rate limit exceeded", response=response, body=None)

    with patch("gptme.llm.llm_anthropic.backoff_wait", return_value=False) as mock_wait:
        _handle_anthropic_transient_error(
            error, attempt=0, max_retries=3, base_delay=0.1
        )
    from gptme.llm.recovery import retry_wait_aborted

    mock_wait.assert_called_once_with(12, None, retry_wait_aborted)


def test_retry_on_overloaded_retries_timeout_once():
    """A single APITimeoutError is retried (SDK retries are disabled)."""
    from unittest.mock import patch

    import httpx2
    from anthropic import APITimeoutError

    from gptme.llm.llm_anthropic import retry_on_overloaded

    calls = []

    @retry_on_overloaded(max_retries=3, base_delay=0.0)
    def flaky():
        calls.append(1)
        if len(calls) == 1:
            raise APITimeoutError(request=httpx2.Request("POST", "http://x"))
        return "ok"

    with patch("gptme.llm.llm_anthropic.backoff_wait", return_value=False):
        assert flaky() == "ok"
    assert len(calls) == 2


def test_retry_generator_timeout_retries_only_before_yield():
    """Streaming: a timeout before the first yield is retried; after a yield it is not."""
    from unittest.mock import patch

    import httpx2
    from anthropic import APITimeoutError

    from gptme.llm.llm_anthropic import retry_generator_on_overloaded

    def timeout():
        return APITimeoutError(request=httpx2.Request("POST", "http://x"))

    early_calls = []

    @retry_generator_on_overloaded(max_retries=3, base_delay=0.0)
    def timeout_before_yield():
        early_calls.append(1)
        if len(early_calls) == 1:
            raise timeout()
        yield "ok"

    late_calls = []

    @retry_generator_on_overloaded(max_retries=3, base_delay=0.0)
    def timeout_after_yield():
        late_calls.append(1)
        yield "partial"
        raise timeout()

    with patch("gptme.llm.llm_anthropic.backoff_wait", return_value=False):
        assert list(timeout_before_yield()) == ["ok"]
        assert len(early_calls) == 2

        gen = timeout_after_yield()
        assert next(gen) == "partial"
        with pytest.raises(APITimeoutError):
            next(gen)
        assert len(late_calls) == 1


@pytest.mark.parametrize("status", [408, 409])
def test_anthropic_retries_408_409(status):
    from unittest.mock import patch

    from anthropic import APIStatusError
    from httpx2 import Request, Response

    from gptme.llm.llm_anthropic import _handle_anthropic_transient_error

    response = Response(status, request=Request("POST", "http://x"))
    error = APIStatusError("transient", response=response, body=None)
    with patch("gptme.llm.llm_anthropic.backoff_wait", return_value=False) as w:
        _handle_anthropic_transient_error(error, attempt=0, max_retries=3, base_delay=0)
    w.assert_called_once()


def test_retry_generator_only_retries_before_yield():
    """Test that retry_generator_on_overloaded only retries if no content has been yielded.

    This prevents duplicate output when an error occurs mid-stream.
    Issue: https://github.com/gptme/gptme/issues/1030 (Finding 4)
    """
    import os

    from gptme.llm.llm_anthropic import retry_generator_on_overloaded

    # Create a mock that looks like an Anthropic API 500 error
    def make_api_error():
        from anthropic import APIStatusError
        from httpx2 import Request, Response

        request = Request("POST", "https://api.anthropic.com/v1/messages")
        response = Response(500, request=request)
        return APIStatusError("Internal server error", response=response, body=None)

    # Clear the test max retries env var for this test
    old_val = os.environ.pop("GPTME_TEST_MAX_RETRIES", None)
    try:
        # Track call count to verify retry behavior
        call_count = 0

        @retry_generator_on_overloaded(max_retries=3, base_delay=0.01)
        def gen_fails_before_yield():
            nonlocal call_count
            call_count += 1
            if call_count < 3:
                raise make_api_error()
            yield "success"

        @retry_generator_on_overloaded(max_retries=3, base_delay=0.01)
        def gen_fails_after_yield():
            yield "chunk1"
            yield "chunk2"
            raise make_api_error()

        # Test 1: Should retry when error occurs before any yield
        call_count = 0
        result = list(gen_fails_before_yield())
        assert result == ["success"], f"Expected ['success'], got {result}"
        assert call_count == 3, f"Expected 3 calls (2 retries), got {call_count}"

        # Test 2: Should NOT retry when error occurs after yielding
        # (would cause duplicate output)
        collected = []
        try:
            for chunk in gen_fails_after_yield():
                collected.append(chunk)  # noqa: PERF402
        except Exception:
            pass  # Expected to raise

        # Should have received chunks before error, and NOT duplicated
        assert collected == [
            "chunk1",
            "chunk2",
        ], f"Expected ['chunk1', 'chunk2'], got {collected}"
    finally:
        if old_val is not None:
            os.environ["GPTME_TEST_MAX_RETRIES"] = old_val


def test_retry_generator_preserves_return_value():
    """Test that retry_generator_on_overloaded preserves generator return values."""
    from gptme.llm.llm_anthropic import retry_generator_on_overloaded

    @retry_generator_on_overloaded(max_retries=3, base_delay=0.01)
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


def test_web_search_tool_enabled():
    """Test that web search tool is included when environment variable is set."""
    # Set environment variable
    os.environ["GPTME_ANTHROPIC_WEB_SEARCH"] = "true"
    os.environ["GPTME_ANTHROPIC_WEB_SEARCH_MAX_USES"] = "3"

    try:
        messages = [
            Message(
                role="system",
                content="You are a helpful assistant.",
                pinned=True,
                hide=True,
            ),
            Message(role="user", content="What's the weather today?"),
        ]

        messages_dicts, system_messages, tools_dict = _prepare_messages_for_api(
            messages, None
        )

        # Verify web search tool is included
        assert tools_dict is not None
        assert len(tools_dict) == 1
        assert tools_dict[0]["type"] == "web_search_20250305"
        assert tools_dict[0]["name"] == "web_search"
        assert tools_dict[0]["max_uses"] == 3
    finally:
        # Clean up environment variables
        os.environ.pop("GPTME_ANTHROPIC_WEB_SEARCH", None)
        os.environ.pop("GPTME_ANTHROPIC_WEB_SEARCH_MAX_USES", None)


def test_web_search_tool_disabled():
    """Test that web search tool is not included when environment variable is not set."""
    # Ensure environment variable is not set
    os.environ.pop("GPTME_ANTHROPIC_WEB_SEARCH", None)

    messages = [
        Message(
            role="system",
            content="You are a helpful assistant.",
            pinned=True,
            hide=True,
        ),
        Message(role="user", content="What's the weather today?"),
    ]

    messages_dicts, system_messages, tools_dict = _prepare_messages_for_api(
        messages, None
    )

    # Verify no tools are included
    assert tools_dict is None


def test_fast_mode_disabled_by_default(monkeypatch):
    """_fast_mode_kwargs returns {} when GPTME_ANTHROPIC_FAST_MODE is unset."""
    monkeypatch.delenv("GPTME_ANTHROPIC_FAST_MODE", raising=False)
    assert _fast_mode_kwargs() == {}


@pytest.mark.parametrize("value", ["1", "true", "TRUE", "yes", "Yes", "YES"])
def test_fast_mode_enabled(monkeypatch, value):
    """_fast_mode_kwargs injects extra_body speed=fast when enabled (truthy values)."""
    monkeypatch.setenv("GPTME_ANTHROPIC_FAST_MODE", value)
    assert _fast_mode_kwargs() == {"extra_body": {"speed": "fast"}}


@pytest.mark.parametrize("value", ["0", "false", "no", "", "off"])
def test_fast_mode_falsy_values_disabled(monkeypatch, value):
    """_fast_mode_kwargs treats non-truthy values as disabled."""
    monkeypatch.setenv("GPTME_ANTHROPIC_FAST_MODE", value)
    assert _fast_mode_kwargs() == {}


def test_web_search_tool_with_other_tools():
    """Test that web search tool is combined with other tools."""
    os.environ["GPTME_ANTHROPIC_WEB_SEARCH"] = "true"

    try:
        init_tools(allowlist=["save"])
        tool_save = get_tool("save")
        assert tool_save is not None

        messages = [
            Message(
                role="system",
                content="You are a helpful assistant.",
                pinned=True,
                hide=True,
            ),
            Message(role="user", content="Search and save results"),
        ]

        messages_dicts, system_messages, tools_dict = _prepare_messages_for_api(
            messages, [tool_save]
        )

        # Verify both tools are included
        assert tools_dict is not None
        assert len(tools_dict) == 2

        # Check that save tool is present
        save_tool = next((t for t in tools_dict if t.get("name") == "save"), None)
        assert save_tool is not None

        # Check that web_search tool is present
        web_search_tool = next(
            (t for t in tools_dict if t.get("type") == "web_search_20250305"), None
        )
        assert web_search_tool is not None
        assert web_search_tool["max_uses"] == 5  # type: ignore[typeddict-item]
    finally:
        os.environ.pop("GPTME_ANTHROPIC_WEB_SEARCH", None)


class TestResolveThinkingBudget:
    """_resolve_thinking_budget handles GPTME_THINKING_EFFORT and GPTME_REASONING_BUDGET."""

    def setup_method(self):
        # Isolate tests from ambient env
        self._saved = {}
        for key in ("GPTME_THINKING_EFFORT", "GPTME_REASONING_BUDGET"):
            self._saved[key] = os.environ.pop(key, None)

    def teardown_method(self):
        for key, val in self._saved.items():
            if val is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = val

    def test_default_is_high(self):
        assert _resolve_thinking_budget() == 16000

    def test_reasoning_budget_integer(self):
        os.environ["GPTME_REASONING_BUDGET"] = "12345"
        assert _resolve_thinking_budget() == 12345

    def test_reasoning_budget_invalid_raises(self):
        os.environ["GPTME_REASONING_BUDGET"] = "not-a-number"
        with pytest.raises(ValueError, match="GPTME_REASONING_BUDGET"):
            _resolve_thinking_budget()

    @pytest.mark.parametrize(
        ("effort", "expected"),
        [
            ("low", 2000),
            ("medium", 8000),
            ("high", 16000),
            ("xhigh", 24000),
            ("max", 32000),
        ],
    )
    def test_effort_levels(self, effort, expected):
        os.environ["GPTME_THINKING_EFFORT"] = effort
        assert _resolve_thinking_budget() == expected

    def test_effort_case_insensitive(self):
        os.environ["GPTME_THINKING_EFFORT"] = "XHIGH"
        assert _resolve_thinking_budget() == 24000

    def test_effort_invalid_raises(self):
        os.environ["GPTME_THINKING_EFFORT"] = "extreme"
        with pytest.raises(ValueError, match="GPTME_THINKING_EFFORT"):
            _resolve_thinking_budget()

    def test_effort_wins_when_both_set(self, caplog):
        os.environ["GPTME_THINKING_EFFORT"] = "low"
        os.environ["GPTME_REASONING_BUDGET"] = "99999"
        with caplog.at_level(logging.WARNING, logger="gptme.llm.llm_anthropic"):
            assert _resolve_thinking_budget() == 2000
        assert any(
            "GPTME_THINKING_EFFORT" in rec.message
            and "GPTME_REASONING_BUDGET" in rec.message
            for rec in caplog.records
        )

    def test_reads_config_override_without_os_environ(self):
        """Resolution goes through get_config().get_env(), not os.environ
        directly — this is what lets subagent(reasoning_effort=...) scope an
        override to its own thread's Config without touching the process-wide
        environment (see subagent/execution.py's thread-local config set)."""
        from gptme.config.core import get_config

        assert "GPTME_THINKING_EFFORT" not in os.environ
        try:
            get_config().user.env["THINKING_EFFORT"] = "xhigh"
            assert _resolve_thinking_budget() == 24000
        finally:
            get_config().user.env.pop("THINKING_EFFORT", None)


class TestResolveEffortLevel:
    """_resolve_effort_level returns the raw level string or None."""

    def setup_method(self):
        self._saved = os.environ.pop("GPTME_THINKING_EFFORT", None)

    def teardown_method(self):
        if self._saved is None:
            os.environ.pop("GPTME_THINKING_EFFORT", None)
        else:
            os.environ["GPTME_THINKING_EFFORT"] = self._saved

    def test_returns_none_when_not_set(self):
        assert _resolve_effort_level() is None

    @pytest.mark.parametrize("level", ["low", "medium", "high", "xhigh", "max"])
    def test_returns_level_string(self, level):
        os.environ["GPTME_THINKING_EFFORT"] = level
        assert _resolve_effort_level() == level

    def test_normalises_to_lowercase(self):
        os.environ["GPTME_THINKING_EFFORT"] = "XHIGH"
        assert _resolve_effort_level() == "xhigh"

    def test_raises_on_invalid_level(self):
        os.environ["GPTME_THINKING_EFFORT"] = "extreme"
        with pytest.raises(ValueError, match="Invalid GPTME_THINKING_EFFORT"):
            _resolve_effort_level()

    def test_reads_config_override_without_os_environ(self):
        from gptme.config.core import get_config

        assert "GPTME_THINKING_EFFORT" not in os.environ
        try:
            get_config().user.env["THINKING_EFFORT"] = "medium"
            assert _resolve_effort_level() == "medium"
        finally:
            get_config().user.env.pop("THINKING_EFFORT", None)


class TestOutputConfigKwargs:
    def setup_method(self):
        self._saved = os.environ.pop("GPTME_THINKING_EFFORT", None)

    def teardown_method(self):
        if self._saved is None:
            os.environ.pop("GPTME_THINKING_EFFORT", None)
        else:
            os.environ["GPTME_THINKING_EFFORT"] = self._saved

    def test_returns_empty_when_not_using_thinking(self, monkeypatch):
        monkeypatch.setattr("gptme.llm.llm_anthropic._HAS_OUTPUT_CONFIG", True)
        os.environ["GPTME_THINKING_EFFORT"] = "xhigh"

        assert _output_config_kwargs(use_thinking=False) == {}

    def test_returns_empty_when_sdk_does_not_support_output_config(self, monkeypatch):
        monkeypatch.setattr("gptme.llm.llm_anthropic._HAS_OUTPUT_CONFIG", False)
        os.environ["GPTME_THINKING_EFFORT"] = "xhigh"

        assert _output_config_kwargs(use_thinking=True) == {}

    def test_returns_empty_when_effort_is_unset(self, monkeypatch):
        monkeypatch.setattr("gptme.llm.llm_anthropic._HAS_OUTPUT_CONFIG", True)

        assert _output_config_kwargs(use_thinking=True) == {}

    def test_returns_output_config_when_supported(self, monkeypatch):
        monkeypatch.setattr("gptme.llm.llm_anthropic._HAS_OUTPUT_CONFIG", True)
        os.environ["GPTME_THINKING_EFFORT"] = "XHIGH"

        assert _output_config_kwargs(use_thinking=True) == {
            "output_config": {"effort": "xhigh"}
        }


def test_has_output_config_is_bool():
    """_HAS_OUTPUT_CONFIG must be a bool (True when SDK >= 0.77)."""
    assert isinstance(_HAS_OUTPUT_CONFIG, bool)


class TestRequiresAdaptiveThinking:
    """Opus 4.7+ rejects ``thinking.type=enabled`` with HTTP 400."""

    @pytest.mark.parametrize(
        "model",
        [
            "claude-opus-4-7",
            "anthropic/claude-opus-4-7",
            "openrouter/anthropic/claude-opus-4-7",
            "claude-opus-4-7-20260401",
            "anthropic/claude-opus-4-7-20260401",
            "claude-opus-4-8",
            "anthropic/claude-opus-4-8",
            "openrouter/anthropic/claude-opus-4-8",
            "claude-opus-5",
            "claude-sonnet-5",
            "anthropic/claude-sonnet-5-20260701",
            "claude-sonnet-5-5",
            "anthropic/claude-sonnet-5-5-20260928",
            "claude-opus-5-5",
            "claude-opus-5-6",
            "anthropic/claude-opus-5-6-20261221",
            "claude-sonnet-5-6",
            "claude-fable-5",
            "claude-fable-5-1",
            "claude-haiku-5-5",
            "anthropic/claude-haiku-5-5",
        ],
    )
    def test_adaptive_required(self, model):
        assert _requires_adaptive_thinking(model) is True

    @pytest.mark.parametrize(
        "model",
        [
            "claude-opus-4-6",
            "claude-sonnet-4-6",
            "claude-opus-4-5-20251101",
            "anthropic/claude-opus-4-6",
            "openrouter/anthropic/claude-sonnet-4-5",
            "claude-haiku-4-5",
            # A non-numeric suffix is a different model, not a dated release.
            "claude-sonnet-5-5-mini",
            "claude-opus-5-5-lite",
            "claude-fable-5-preview",
        ],
    )
    def test_legacy_still_used(self, model):
        assert _requires_adaptive_thinking(model) is False


class TestBuildThinkingParam:
    """_build_thinking_param dispatches on model and thinking flag."""

    def test_disabled_returns_none(self):
        assert (
            _build_thinking_param(
                "claude-opus-4-7", use_thinking=False, thinking_budget=8000
            )
            is None
        )

    def test_sonnet_55_disabled_uses_between_tools(self):
        assert _build_thinking_param(
            "anthropic/claude-sonnet-5-5", use_thinking=False, thinking_budget=8000
        ) == {"type": "between_tools"}

    @pytest.mark.parametrize(
        "model",
        [
            "claude-sonnet-5-5",
            "claude-opus-5-5",
            "claude-opus-5-6",
            "claude-sonnet-5-6",
            "claude-fable-5",
            "claude-fable-5-1",
        ],
    )
    def test_claude_5_uses_adaptive_with_visible_summaries(self, model):
        assert _build_thinking_param(
            model, use_thinking=True, thinking_budget=8000
        ) == {"type": "adaptive", "display": "summarized"}

    @pytest.mark.parametrize(
        "model", ["claude-haiku-5-5", "anthropic/claude-haiku-5-5"]
    )
    def test_haiku_55_never_sends_budget_tokens(self, model):
        # Haiku 5.5 rejects budget_tokens and hides thinking text by default.
        assert _build_thinking_param(
            model, use_thinking=True, thinking_budget=8000
        ) == {"type": "adaptive", "display": "summarized"}


@pytest.mark.parametrize("reasoning", ["0", "1"])
@pytest.mark.parametrize(
    "thinking_text",
    ["", "Example:\n<think>\nquoted\n</think>\n@shell(quote): {}\n  λ\n"],
)
@pytest.mark.parametrize(
    "model",
    [
        "claude-sonnet-5-5",
        "claude-opus-5-5",
        "claude-opus-5-6",
        "claude-sonnet-5-6",
        "claude-fable-5",
        "claude-fable-5-1",
    ],
)
def test_claude_5_chat_wire_payload(model, reasoning, thinking_text, monkeypatch):
    """The real SDK sends supported thinking fields, including reasoning-off mode."""
    payloads = []

    def serve(request):
        payloads.append(json.loads(request.content))
        return httpx2.Response(
            200,
            json={
                "id": "msg_test",
                "type": "message",
                "role": "assistant",
                "model": model,
                "content": [
                    {
                        "type": "thinking",
                        "thinking": thinking_text,
                        "signature": "opaque-sig==",
                    },
                    {"type": "text", "text": "Hello"},
                ],
                "stop_reason": "end_turn",
                "stop_sequence": None,
                "usage": {"input_tokens": 10, "output_tokens": 5},
            },
        )

    monkeypatch.setenv("GPTME_REASONING", reasoning)
    monkeypatch.setenv("GPTME_THINKING_EFFORT", "high")
    monkeypatch.setattr(llm_anthropic, "_is_proxy", False)
    monkeypatch.setattr(llm_anthropic, "_HAS_OUTPUT_CONFIG", True)
    with httpx2.Client(transport=httpx2.MockTransport(serve)) as http_client:
        # A configured client timeout bypasses the SDK's non-streaming token
        # limit; production clients always set one in _init_anthropic().
        client = Anthropic(api_key="test-key", http_client=http_client, timeout=600)
        monkeypatch.setattr(llm_anthropic, "_anthropic", client)
        answer, _ = llm_anthropic.chat(
            [Message("system", "Be helpful."), Message("user", "Hello")],
            model,
            tools=None,
        )

    payload = payloads[0]
    if model == "claude-sonnet-5-5" and reasoning == "0":
        assert payload["thinking"] == {"type": "between_tools"}
        # Thinking is suppressed, so no effort should be sent either.
        assert "output_config" not in payload
    else:
        assert payload["thinking"] == {"type": "adaptive", "display": "summarized"}
        assert payload["output_config"] == {"effort": "high"}
    assert "top_p" not in payload
    assert payload["max_tokens"] == 128_000
    # Empty signed thinking must survive conversion back into the next request.
    blocks, text = llm_anthropic._extract_thinking_content(answer)
    assert blocks == [(thinking_text, "opaque-sig==")]
    assert text == "Hello"


@pytest.mark.parametrize(
    ("model", "reasoning", "include_tools"),
    [
        ("claude-opus-4-7", "0", False),
        ("claude-sonnet-5-5", "1", True),
    ],
)
def test_chat_serializes_optional_sdk_parameters(
    monkeypatch: pytest.MonkeyPatch,
    model: str,
    reasoning: str,
    include_tools: bool,
) -> None:
    """Optional SDK fields are omitted when unset and serialized when set."""
    tools = None
    if include_tools:
        init_tools(allowlist=["save"])
        tool_save = get_tool("save")
        assert tool_save is not None
        tools = [tool_save]

    payloads: list[dict[str, object]] = []
    payload_parser: TypeAdapter[dict[str, object]] = TypeAdapter(dict[str, object])

    def serve(request: httpx2.Request) -> httpx2.Response:
        payloads.append(payload_parser.validate_json(request.content))
        # These fixed model names come from the parameter table above. Serve
        # wire JSON directly, without httpx2's dynamically typed json argument.
        response_body = (
            '{"id":"msg_test","type":"message","role":"assistant",'
            f'"model":"{model}","content":[{{"type":"text","text":"Hello"}}],'
            '"stop_reason":"end_turn","stop_sequence":null,'
            '"usage":{"input_tokens":10,"output_tokens":5}}'
        )
        return httpx2.Response(
            200, text=response_body, headers={"Content-Type": "application/json"}
        )

    monkeypatch.setenv("GPTME_REASONING", reasoning)
    monkeypatch.setenv("GPTME_THINKING_EFFORT", "high")
    monkeypatch.setattr(llm_anthropic, "_is_proxy", False)
    monkeypatch.setattr(llm_anthropic, "_HAS_OUTPUT_CONFIG", True)
    with httpx2.Client(transport=httpx2.MockTransport(serve)) as http_client:
        client = Anthropic(api_key="test-key", http_client=http_client, timeout=600)
        monkeypatch.setattr(llm_anthropic, "_anthropic", client)
        answer = llm_anthropic.chat(
            [Message("system", "Be helpful."), Message("user", "Hello")],
            model,
            tools=tools,
        )[0]

    assert_type(answer, str)
    assert answer == "Hello"
    if include_tools:
        tools_payload = payloads[0]["tools"]
        assert isinstance(tools_payload, list)
        assert isinstance(tools_payload[0], dict)
        assert tools_payload[0]["name"] == "save"
        assert payloads[0]["thinking"] == {"type": "adaptive", "display": "summarized"}
        assert payloads[0]["output_config"] == {"effort": "high"}
    else:
        assert "tools" not in payloads[0]
        assert "thinking" not in payloads[0]
        assert "output_config" not in payloads[0]


@pytest.mark.parametrize(
    ("model", "native"),
    [("claude-opus-4-8", True), ("claude-opus-4-7", False)],
)
def test_chat_native_system_messages(
    monkeypatch: pytest.MonkeyPatch, model: str, native: bool
) -> None:
    """Non-streaming requests send mid-turn system messages like stream() does."""
    payloads: list[dict[str, object]] = []
    payload_parser: TypeAdapter[dict[str, object]] = TypeAdapter(dict[str, object])

    def serve(request: httpx2.Request) -> httpx2.Response:
        payloads.append(payload_parser.validate_json(request.content))
        response_body = (
            '{"id":"msg_test","type":"message","role":"assistant",'
            f'"model":"{model}","content":[{{"type":"text","text":"Hello"}}],'
            '"stop_reason":"end_turn","stop_sequence":null,'
            '"usage":{"input_tokens":10,"output_tokens":5}}'
        )
        return httpx2.Response(
            200, text=response_body, headers={"Content-Type": "application/json"}
        )

    monkeypatch.setattr(llm_anthropic, "_is_proxy", False)
    with httpx2.Client(transport=httpx2.MockTransport(serve)) as http_client:
        client = Anthropic(api_key="test-key", http_client=http_client, timeout=600)
        monkeypatch.setattr(llm_anthropic, "_anthropic", client)
        llm_anthropic.chat(
            [
                Message("system", "Be helpful."),
                Message("user", "Hello"),
                Message("system", "Mid-turn note"),
            ],
            model,
            tools=None,
        )

    messages = payloads[0]["messages"]
    assert isinstance(messages, list)
    roles = [message["role"] for message in messages]
    assert roles == (["user", "system"] if native else ["user"])
    assert ("<system>Mid-turn note</system>" in str(messages)) is not native


def test_opus_47_returns_adaptive():
    # Opus 4.7 gets ``{"type": "adaptive"}`` — never legacy, regardless of budget.
    assert _build_thinking_param(
        "claude-opus-4-7", use_thinking=True, thinking_budget=8000
    ) == {"type": "adaptive"}


def test_opus_47_adaptive_ignores_budget():
    # Budget is irrelevant once adaptive: effort flows via output_config.
    assert _build_thinking_param(
        "claude-opus-4-7", use_thinking=True, thinking_budget=32000
    ) == {"type": "adaptive"}


def test_opus_48_returns_adaptive():
    assert _build_thinking_param(
        "claude-opus-4-8", use_thinking=True, thinking_budget=8000
    ) == {"type": "adaptive"}


def test_opus_46_returns_legacy_enabled():
    assert _build_thinking_param(
        "claude-opus-4-6", use_thinking=True, thinking_budget=12345
    ) == {"type": "enabled", "budget_tokens": 12345}


def test_sonnet_returns_legacy_enabled():
    assert _build_thinking_param(
        "claude-sonnet-4-6", use_thinking=True, thinking_budget=4000
    ) == {"type": "enabled", "budget_tokens": 4000}


def test_openrouter_prefix_opus_47():
    assert _build_thinking_param(
        "openrouter/anthropic/claude-opus-4-7",
        use_thinking=True,
        thinking_budget=8000,
    ) == {"type": "adaptive"}


class TestAdjustThinkingBudgetAdaptive:
    """_adjust_thinking_budget must not disable thinking for adaptive models."""

    def test_adaptive_model_small_max_tokens_keeps_thinking(self):
        # Legacy logic would disable thinking here (budget=8000 > max_tokens=100).
        # For Opus 4.7 (adaptive), budget_tokens is irrelevant — thinking stays on.
        budget, use_thinking = _adjust_thinking_budget(
            max_tokens=100,
            thinking_budget=8000,
            use_thinking=True,
            model="claude-opus-4-7",
        )
        assert use_thinking is True
        assert budget == 8000  # unchanged; adaptive doesn't use this field

    def test_adaptive_model_tiny_max_tokens_keeps_thinking(self):
        # Even max_tokens=1 must not suppress adaptive thinking.
        budget, use_thinking = _adjust_thinking_budget(
            max_tokens=1,
            thinking_budget=8000,
            use_thinking=True,
            model="claude-opus-4-7",
        )
        assert use_thinking is True

    def test_adaptive_model_prefixed_keeps_thinking(self):
        budget, use_thinking = _adjust_thinking_budget(
            max_tokens=50,
            thinking_budget=16000,
            use_thinking=True,
            model="anthropic/claude-opus-4-7",
        )
        assert use_thinking is True

    def test_legacy_model_small_max_tokens_disables_thinking(self):
        # Legacy path unchanged: Opus 4.6 with tiny max_tokens still disables.
        _, use_thinking = _adjust_thinking_budget(
            max_tokens=50,
            thinking_budget=8000,
            use_thinking=True,
            model="claude-opus-4-6",
        )
        assert use_thinking is False

    def test_adaptive_thinking_disabled_returns_unchanged(self):
        # use_thinking=False stays False regardless of model.
        budget, use_thinking = _adjust_thinking_budget(
            max_tokens=100,
            thinking_budget=8000,
            use_thinking=False,
            model="claude-opus-4-7",
        )
        assert use_thinking is False
        assert budget == 8000


class TestReasoningEffortStamp:
    """metadata.reasoning_effort records the level that shaped the request."""

    def setup_method(self):
        self._saved = os.environ.pop("GPTME_THINKING_EFFORT", None)

    def teardown_method(self):
        if self._saved is None:
            os.environ.pop("GPTME_THINKING_EFFORT", None)
        else:
            os.environ["GPTME_THINKING_EFFORT"] = self._saved

    def test_effective_level_requires_thinking_and_env(self):
        from gptme.llm.llm_anthropic import _effective_effort_level

        assert _effective_effort_level(use_thinking=True) is None
        os.environ["GPTME_THINKING_EFFORT"] = "XHIGH"
        assert _effective_effort_level(use_thinking=True) == "xhigh"
        # thinking disabled (model/tools/max_tokens clamp) → level had no effect
        assert _effective_effort_level(use_thinking=False) is None

    def test_stamp_adds_level_string_not_budget(self):
        from gptme.llm.llm_anthropic import _stamp_reasoning_effort

        base = {"model": "claude-sonnet-4-6", "usage": {"output_tokens": 5}}
        stamped = _stamp_reasoning_effort(dict(base), "claude-sonnet-4-6", "high")  # type: ignore[arg-type]
        assert stamped == {**base, "reasoning_effort": "high"}
        # no usage metadata at all → minimal record still names the level
        assert _stamp_reasoning_effort(None, "claude-sonnet-4-6", "low") == {
            "model": "claude-sonnet-4-6",
            "reasoning_effort": "low",
        }
        # no level → untouched
        assert _stamp_reasoning_effort(None, "claude-sonnet-4-6", None) is None
        assert _stamp_reasoning_effort(dict(base), "claude-sonnet-4-6", None) == base  # type: ignore[arg-type]

    def test_partial_stream_metadata_includes_effort_and_usage(self):
        """message_start fallback must carry the request's effort, not just usage."""
        from types import SimpleNamespace

        from gptme.llm.llm_anthropic import _partial_stream_metadata

        os.environ["GPTME_THINKING_EFFORT"] = "high"
        usage = SimpleNamespace(
            input_tokens=12,
            cache_read_input_tokens=3,
            cache_creation_input_tokens=None,
        )
        stamped = _partial_stream_metadata(
            "claude-sonnet-4-6", usage, use_thinking=True
        )
        assert stamped["model"] == "claude-sonnet-4-6"
        assert stamped["usage"] == {"input_tokens": 12, "cache_read_tokens": 3}
        assert stamped["reasoning_effort"] == "high"

    def test_partial_stream_metadata_effort_without_usage(self):
        from gptme.llm.llm_anthropic import _partial_stream_metadata

        os.environ["GPTME_THINKING_EFFORT"] = "low"
        stamped = _partial_stream_metadata("claude-sonnet-4-6", None, use_thinking=True)
        assert stamped == {"model": "claude-sonnet-4-6", "reasoning_effort": "low"}

    def test_partial_stream_metadata_omits_effort_when_thinking_off(self):
        from gptme.llm.llm_anthropic import _partial_stream_metadata

        os.environ["GPTME_THINKING_EFFORT"] = "high"
        stamped = _partial_stream_metadata(
            "claude-sonnet-4-6",
            None,
            use_thinking=False,
        )
        assert stamped == {"model": "claude-sonnet-4-6"}
        assert "reasoning_effort" not in stamped


def test_chat_uses_explicit_timeout():
    """chat() must pass an explicit float timeout, not NOT_GIVEN.

    With NOT_GIVEN and the SDK default client timeout, the Anthropic SDK runs
    its streaming-required check and raises ValueError for max_tokens > ~21k,
    which breaks non-streaming chat() for every 64k+ max_output model.
    Defaults to 600s (SDK default) when LLM_API_TIMEOUT is not set.
    """
    from unittest.mock import MagicMock, patch

    import gptme.llm.llm_anthropic as llm_anthropic

    mock_client = MagicMock()
    mock_response = MagicMock()
    mock_response.content = []
    mock_response.usage = MagicMock(
        input_tokens=10,
        output_tokens=5,
        cache_read_input_tokens=0,
        cache_creation_input_tokens=0,
    )
    mock_response.model = "claude-sonnet-4-6"
    mock_client.messages.create.return_value = mock_response

    msgs = [
        Message(role="system", content="sys"),
        Message(role="user", content="hello"),
    ]
    with (
        patch.object(llm_anthropic, "_anthropic", mock_client),
        patch("gptme.config.get_config") as mock_get_config,
    ):
        mock_get_config.return_value.get_env.return_value = None
        llm_anthropic.chat(msgs, model="claude-sonnet-4-6", tools=None)

    timeout = mock_client.messages.create.call_args.kwargs.get("timeout")
    assert timeout == 600.0, (
        f"chat() passed timeout={timeout!r}; expected explicit 600.0 (SDK default)"
    )


def test_chat_uses_configured_timeout():
    """chat() passes an explicitly configured LLM_API_TIMEOUT through."""
    from unittest.mock import MagicMock, patch

    import gptme.llm.llm_anthropic as llm_anthropic

    mock_client = MagicMock()
    mock_response = MagicMock()
    mock_response.content = []
    mock_response.usage = MagicMock(
        input_tokens=10,
        output_tokens=5,
        cache_read_input_tokens=0,
        cache_creation_input_tokens=0,
    )
    mock_response.model = "claude-sonnet-4-6"
    mock_client.messages.create.return_value = mock_response

    with (
        patch.object(llm_anthropic, "_anthropic", mock_client),
        patch("gptme.config.get_config") as mock_get_config,
    ):
        mock_get_config.return_value.get_env.side_effect = lambda key, *args: (
            "300" if key == "LLM_API_TIMEOUT" else None
        )
        llm_anthropic.chat(
            [
                Message(role="system", content="sys"),
                Message(role="user", content="hello"),
            ],
            model="claude-sonnet-4-6",
            tools=None,
        )

    assert mock_client.messages.create.call_args.kwargs["timeout"] == 300.0


@pytest.mark.parametrize("value", ["0", "-1", "nan"])
def test_chat_timeout_rejects_non_positive_or_nan(value):
    """LLM_API_TIMEOUT=0 made every request time out at once and retry like a
    hang; -1/nan failed late in httpx. _chat_timeout() names the setting."""
    from unittest.mock import patch

    import gptme.llm.llm_anthropic as llm_anthropic

    with patch("gptme.config.get_config") as mock_get_config:
        mock_get_config.return_value.get_env.side_effect = lambda key, *args: (
            value if key == "LLM_API_TIMEOUT" else None
        )
        with pytest.raises(ValueError, match="Invalid LLM_API_TIMEOUT"):
            llm_anthropic._chat_timeout()


def test_chat_large_max_tokens_bypasses_sdk_streaming_check():
    """Regression: a real SDK client with the default timeout must accept a
    non-streaming chat() call with a 64k max_tokens budget.

    Before the explicit timeout, the SDK raised ValueError("Streaming is
    required for operations that may take longer than 10 minutes") before
    any HTTP request. The request is intercepted at the transport layer so
    no network access is needed.
    """
    from unittest.mock import patch

    import anthropic
    import httpx2

    import gptme.llm.llm_anthropic as llm_anthropic

    def handler(request: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(
            200,
            json={
                "id": "msg_test",
                "type": "message",
                "role": "assistant",
                "model": "claude-sonnet-4-6",
                "content": [{"type": "text", "text": "ok"}],
                "stop_reason": "end_turn",
                "stop_sequence": None,
                "usage": {"input_tokens": 10, "output_tokens": 1},
            },
        )

    client = anthropic.Anthropic(
        api_key="sk-ant-test",
        max_retries=0,
        http_client=httpx2.Client(transport=httpx2.MockTransport(handler)),
    )
    msgs = [
        Message(role="system", content="sys"),
        Message(role="user", content="hello"),
    ]
    with (
        patch.object(llm_anthropic, "_anthropic", client),
        patch("gptme.config.get_config") as mock_get_config,
    ):
        mock_get_config.return_value.get_env.return_value = None
        content, _meta = llm_anthropic.chat(
            msgs, model="claude-sonnet-4-6", tools=None, max_tokens=64_000
        )
    assert "ok" in content


@pytest.mark.parametrize(
    "tool_input",
    [
        {"path": "config.json", "content": '{"name": "demo", "enabled": true}\n'},
        {"path": "notes.txt", "content": "hello\nworld\n"},
        {"path": "路径.txt", "content": "Unicode, 'quotes', and \\backslashes\n"},
        {"path": "empty.txt", "content": "", "options": [True, False, None, {"n": 3}]},
    ],
)
def test_chat_preserves_tool_input(
    tool_input: dict[str, object], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Native arguments survive the real SDK, persisted syntax, and API replay."""
    init_tools(["save"])
    response_encoder: TypeAdapter[dict[str, object]] = TypeAdapter(dict[str, object])

    def serve(request: httpx2.Request) -> httpx2.Response:
        response_payload: dict[str, object] = {
            "id": "msg_tool",
            "type": "message",
            "role": "assistant",
            "model": "claude-sonnet-4-6",
            "content": [
                {
                    "type": "tool_use",
                    "id": "toolu_save",
                    "name": "save",
                    "input": tool_input,
                }
            ],
            "stop_reason": "tool_use",
            "stop_sequence": None,
            "usage": {"input_tokens": 10, "output_tokens": 5},
        }
        return httpx2.Response(
            200,
            content=response_encoder.dump_json(response_payload),
            headers={"Content-Type": "application/json"},
        )

    messages = [Message("system", "Be helpful."), Message("user", "Save the file.")]
    with httpx2.Client(transport=httpx2.MockTransport(serve)) as http_client:
        client = Anthropic(api_key="test-key", http_client=http_client)
        monkeypatch.setattr(llm_anthropic, "_anthropic", client)
        content, _ = llm_anthropic.chat(messages, "claude-sonnet-4-6", tools=None)

    calls = list(ToolUse.iter_from_content(content, tool_format_override="tool"))
    assert len(calls) == 1
    assert calls[0].kwargs == tool_input
    assert calls[0].call_id == "toolu_save"

    save_tool = get_tool("save")
    assert save_tool is not None
    replay, _, _ = _prepare_messages_for_api(
        [*messages, Message("assistant", content)], [save_tool]
    )
    tool_block = next(
        block
        for block in replay[-1]["content"]
        if isinstance(block, dict) and block.get("type") == "tool_use"
    )
    assert tool_block.get("input") == tool_input


def _mock_anthropic_chat_client():
    from unittest.mock import MagicMock

    client = MagicMock()
    client.timeout = httpx2.Timeout(600.0)
    response = MagicMock()
    response.content = []
    response.usage = MagicMock(
        input_tokens=10,
        output_tokens=5,
        cache_read_input_tokens=0,
        cache_creation_input_tokens=0,
    )
    response.model = "claude-sonnet-4-6"
    client.messages.create.return_value = response
    return client


def _deadline_test_messages():
    return [
        Message(role="system", content="sys"),
        Message(role="user", content="hello"),
    ]


def test_chat_uses_subagent_deadline_timeout():
    """Thread-mode subagent requests use their remaining deadline budget."""
    from unittest.mock import patch

    from gptme.llm.llm_anthropic import set_subagent_request_deadline

    mock_client = _mock_anthropic_chat_client()
    set_subagent_request_deadline(time.time() + 30.0)
    try:
        with patch.object(llm_anthropic, "_anthropic", mock_client):
            llm_anthropic.chat(
                _deadline_test_messages(), model="claude-sonnet-4-6", tools=None
            )
    finally:
        set_subagent_request_deadline(None)

    actual_timeout = mock_client.messages.create.call_args.kwargs["timeout"]
    assert isinstance(actual_timeout, float)
    assert actual_timeout == pytest.approx(30.0, abs=0.1)


def test_chat_subagent_deadline_shrinks_between_requests(monkeypatch):
    """Each request recomputes the remaining absolute deadline."""
    from unittest.mock import patch

    from gptme.llm.llm_anthropic import set_subagent_request_deadline

    now = 1000.0
    monkeypatch.setattr(llm_anthropic.time, "time", lambda: now)
    mock_client = _mock_anthropic_chat_client()
    set_subagent_request_deadline(now + 30.0)
    try:
        with patch.object(llm_anthropic, "_anthropic", mock_client):
            llm_anthropic.chat(
                _deadline_test_messages(), model="claude-sonnet-4-6", tools=None
            )
            now += 20.0
            llm_anthropic.chat(
                _deadline_test_messages(), model="claude-sonnet-4-6", tools=None
            )
    finally:
        set_subagent_request_deadline(None)

    timeouts = [
        call.kwargs["timeout"] for call in mock_client.messages.create.call_args_list
    ]
    assert timeouts == [pytest.approx(30.0), pytest.approx(10.0)]


def test_chat_subagent_expired_deadline_stops_retry(monkeypatch):
    """A retry does not start after the subagent deadline expires."""
    from unittest.mock import patch

    from anthropic import APIConnectionError

    from gptme.llm.llm_anthropic import set_subagent_request_deadline

    now = 1000.0
    monkeypatch.setattr(llm_anthropic.time, "time", lambda: now)

    def expire_during_backoff(*args, **kwargs):
        nonlocal now
        now = 1002.0
        return False

    monkeypatch.setattr(llm_anthropic, "backoff_wait", expire_during_backoff)
    mock_client = _mock_anthropic_chat_client()
    mock_client.messages.create.side_effect = APIConnectionError(
        request=httpx2.Request("POST", "https://example.test")
    )
    set_subagent_request_deadline(now + 1.0)
    try:
        with (
            patch.object(llm_anthropic, "_anthropic", mock_client),
            pytest.raises(TimeoutError, match="deadline expired"),
        ):
            llm_anthropic.chat(
                _deadline_test_messages(), model="claude-sonnet-4-6", tools=None
            )
    finally:
        set_subagent_request_deadline(None)

    assert mock_client.messages.create.call_count == 1


def test_chat_subagent_deadline_capped_by_client_timeout():
    """A reused client's shorter timeout wins over the subagent budget."""
    from unittest.mock import patch

    from gptme.llm.llm_anthropic import set_subagent_request_deadline

    mock_client = _mock_anthropic_chat_client()
    mock_client.timeout = httpx2.Timeout(60.0)
    set_subagent_request_deadline(time.time() + 300.0)
    try:
        with patch.object(llm_anthropic, "_anthropic", mock_client):
            llm_anthropic.chat(
                _deadline_test_messages(), model="claude-sonnet-4-6", tools=None
            )
    finally:
        set_subagent_request_deadline(None)

    actual_timeout = mock_client.messages.create.call_args.kwargs["timeout"]
    assert actual_timeout == pytest.approx(60.0)


def test_chat_subagent_deadline_cleared_between_calls():
    """Clearing after a bounded request restores the explicit ordinary timeout."""
    from unittest.mock import patch

    from gptme.llm.llm_anthropic import set_subagent_request_deadline

    mock_client = _mock_anthropic_chat_client()
    set_subagent_request_deadline(time.time() + 30.0)
    try:
        with patch.object(llm_anthropic, "_anthropic", mock_client):
            llm_anthropic.chat(
                _deadline_test_messages(), model="claude-sonnet-4-6", tools=None
            )
            set_subagent_request_deadline(None)
            llm_anthropic.chat(
                _deadline_test_messages(), model="claude-sonnet-4-6", tools=None
            )
    finally:
        set_subagent_request_deadline(None)

    calls = mock_client.messages.create.call_args_list
    assert calls[0].kwargs["timeout"] == pytest.approx(30.0, abs=0.1)
    assert calls[1].kwargs["timeout"] == 600.0


def test_unsupported_attachment_is_mentioned(tmp_path):
    """A non-image binary attachment must not vanish from the payload.

    process_image_file() skips it; the OpenAI provider then adds a warning
    part, and Anthropic must do the same (gptme/gptme#5218 item 13).
    """
    from gptme.llm.llm_anthropic import _prepare_messages_for_api

    pdf = tmp_path / "q3-report.pdf"
    pdf.write_bytes(b"%PDF-1.7\n\xff\xfe binary")
    dicts, _, _ = _prepare_messages_for_api(
        [
            Message("system", "sys"),
            Message("user", "Summarize the attached report.", files=[pdf]),
        ],
        None,
    )
    texts = [
        part["text"]
        for message in dicts
        if isinstance(message["content"], list)
        for part in message["content"]
        if part.get("type") == "text"
    ]
    assert f"[WARNING: Model doesn't support viewing file: {pdf.name}]" in texts, dicts
    assert all(str(tmp_path) not in text for text in texts), dicts


@pytest.mark.parametrize("oversized", [True, False])
def test_image_failure_keeps_specific_diagnostic(tmp_path, oversized):
    """Image size/read failures must not get an unsupported-file warning too."""
    from gptme.llm.llm_anthropic import _process_file

    image = tmp_path / "image.png"
    if oversized:
        image.write_bytes(b"\x00" * (5 * 1024 * 1024 + 1))
    result = _process_file(
        {"role": "user", "content": "Inspect the image.", "files": [image]}
    )
    texts = [part["text"] for part in result["content"]]
    expected = (
        "Image size exceeds 5MB. Please upload a smaller image."
        if oversized
        else "Error reading file image.png. Please check the file path."
    )
    assert expected in texts
    assert not any("doesn't support viewing file" in text for text in texts)


@pytest.mark.parametrize(
    "thinking_text",
    ["", "Plain λ reasoning.", "Example:\n<think>\nλ quoted\n</think>\n  "],
)
def test_stream_signed_thinking_length_roundtrip(thinking_text, monkeypatch):
    """The real SDK's thinking deltas retain exact framing and Unicode lengths."""

    def serve(request):
        events: list[dict[str, object]] = [
            {
                "type": "message_start",
                "message": {
                    "id": "msg_think",
                    "type": "message",
                    "role": "assistant",
                    "model": "claude-sonnet-5-5",
                    "content": [],
                    "stop_reason": None,
                    "stop_sequence": None,
                    "usage": {"input_tokens": 10, "output_tokens": 0},
                },
            },
            {
                "type": "content_block_start",
                "index": 0,
                "content_block": {"type": "thinking", "thinking": "", "signature": ""},
            },
            *[
                {
                    "type": "content_block_delta",
                    "index": 0,
                    "delta": {"type": "thinking_delta", "thinking": part},
                }
                for part in [thinking_text[:10], thinking_text[10:]]
            ],
            {
                "type": "content_block_delta",
                "index": 0,
                "delta": {"type": "signature_delta", "signature": "stream-sig=="},
            },
            {"type": "content_block_stop", "index": 0},
            {
                "type": "message_delta",
                "delta": {"stop_reason": "end_turn", "stop_sequence": None},
                "usage": {"output_tokens": 10},
            },
            {"type": "message_stop"},
        ]
        sse = "".join(
            f"event: {event['type']}\ndata: {json.dumps(event)}\n\n" for event in events
        )
        return httpx2.Response(
            200, headers={"content-type": "text/event-stream"}, text=sse
        )

    with httpx2.Client(transport=httpx2.MockTransport(serve)) as http_client:
        client = Anthropic(api_key="test-key", http_client=http_client)
        monkeypatch.setattr(llm_anthropic, "_anthropic", client)
        answer = "".join(
            llm_anthropic.stream(
                [Message("system", "Be helpful."), Message("user", "Think")],
                "claude-sonnet-5-5",
                None,
            )
        )
    assert llm_anthropic._extract_thinking_content(answer) == (
        [(thinking_text, "stream-sig==")],
        "",
    )
    # Releases without length framing read the first signature comment and strip
    # every one, so logs written now must still replay there after a downgrade.
    if "</think>" not in thinking_text:
        old_comment = re.compile(r"\n<!-- think-sig: (.*?) -->", re.DOTALL)
        block = answer.split("<think>", 1)[1].split("</think>", 1)[0]
        signature = old_comment.search(block)
        assert signature is not None
        assert signature.group(1) == "stream-sig=="
        assert old_comment.sub("", block).strip() == thinking_text


@pytest.mark.parametrize("effort", ["low", "high", "xhigh", "max"])
def test_haiku_short_output_budget_disables_default_thinking(
    monkeypatch: pytest.MonkeyPatch, effort: str
) -> None:
    """A summary-sized response must reserve its budget for text, not thought."""
    monkeypatch.setenv("GPTME_REASONING", "1")
    monkeypatch.setenv("GPTME_THINKING_EFFORT", effort)
    monkeypatch.setattr(llm_anthropic, "_is_proxy", False)
    monkeypatch.setattr(llm_anthropic, "_HAS_OUTPUT_CONFIG", True)
    payloads: list[dict[str, object]] = []
    parser: TypeAdapter[dict[str, object]] = TypeAdapter(dict[str, object])

    def serve(request: httpx2.Request) -> httpx2.Response:
        payload = parser.validate_json(request.content)
        payloads.append(payload)
        if payload.get("thinking") != {"type": "disabled"}:
            # Adaptive thinking can consume a short budget before the first text.
            content = [{"type": "thinking", "thinking": "", "signature": "sig"}]
            stop = "max_tokens"
        else:
            content = [{"type": "text", "text": "A short summary."}]
            stop = "end_turn"
        return httpx2.Response(
            200,
            json={
                "id": "msg_short_summary",
                "type": "message",
                "role": "assistant",
                "model": "claude-haiku-5-5",
                "content": content,
                "stop_reason": stop,
                "stop_sequence": None,
                "usage": {"input_tokens": 10, "output_tokens": 128},
            },
        )

    with httpx2.Client(transport=httpx2.MockTransport(serve)) as http_client:
        client = Anthropic(api_key="test-key", http_client=http_client, timeout=600)
        monkeypatch.setattr(llm_anthropic, "_anthropic", client)
        answer, _ = llm_anthropic.chat(
            [
                Message("system", "Be concise."),
                Message("user", "Summarize this in a sentence."),
            ],
            "claude-haiku-5-5",
            tools=None,
            max_tokens=128,
        )
    assert answer == "A short summary."
    assert payloads[0]["max_tokens"] == 128
    assert payloads[0]["thinking"] == {"type": "disabled"}
    # High inherited effort must not invalidate an explicitly disabled request.
    assert "output_config" not in payloads[0]


def test_thread_local_reasoning_off_disables_thinking(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A subagent's context config, not just os.environ, turns thinking off."""
    monkeypatch.delenv("GPTME_REASONING", raising=False)
    model = llm_anthropic.get_model("anthropic/claude-haiku-5-5")
    assert llm_anthropic._should_use_thinking(model, None)

    previous = get_config()
    set_config(replace(previous, env_overrides={"REASONING": "0"}))
    try:
        assert not llm_anthropic._should_use_thinking(model, None)
    finally:
        set_config(previous)


def test_haiku_reasoning_off_is_explicit(monkeypatch: pytest.MonkeyPatch) -> None:
    """Omitting thinking enables it on Haiku 5.5, so off needs a wire value."""
    monkeypatch.setenv("GPTME_REASONING", "0")
    model = llm_anthropic.get_model("anthropic/claude-haiku-5-5")
    enabled = llm_anthropic._should_use_thinking(model, None)
    assert not enabled
    assert _build_thinking_param("claude-haiku-5-5", enabled, 16000) == {
        "type": "disabled"
    }


@pytest.mark.parametrize(
    "model", ["claude-opus-5", "claude-sonnet-5", "claude-sonnet-5-0"]
)
@pytest.mark.parametrize(
    ("reasoning", "thinking"),
    [
        ("1", {"type": "adaptive", "display": "summarized"}),
        ("0", {"type": "disabled"}),
    ],
)
def test_claude_5_0_never_sends_budget_tokens(model, reasoning, thinking, monkeypatch):
    """Opus 5 and Sonnet 5 answer 400 to budget_tokens, and think if left alone."""
    monkeypatch.setenv("GPTME_REASONING", reasoning)
    meta = llm_anthropic.get_model(f"anthropic/{model}")
    enabled = llm_anthropic._should_use_thinking(meta, None)
    assert _build_thinking_param(model, enabled, 16000) == thinking


@pytest.mark.parametrize(
    ("model", "limit", "expected"),
    [
        ("claude-haiku-5-5", 1279, False),
        ("claude-opus-5", 128, False),
        ("claude-sonnet-5-20260701", 128, False),
        ("claude-sonnet-5", 8192, True),
        ("anthropic/claude-haiku-5-5-20261007", 128, False),
        ("claude-haiku-5-5", 1280, True),
        ("claude-haiku-5-5", 8192, True),
        ("claude-opus-5-5", 128, True),
        ("claude-sonnet-5-5", 128, True),
        ("claude-haiku-4-5", 128, False),
    ],
)
def test_short_thinking_budget_model_boundaries(
    model: str, limit: int, expected: bool
) -> None:
    _, enabled = _adjust_thinking_budget(limit, 16000, True, model=model)
    assert enabled is expected


def test_chat_marks_max_tokens_response_incomplete(monkeypatch):
    """Non-streaming chat must expose a max_tokens cut-off in metadata."""

    def serve(request):
        return httpx2.Response(
            200,
            json={
                "id": "msg_cut",
                "type": "message",
                "role": "assistant",
                "model": "claude-test",
                "content": [{"type": "text", "text": "partial answer"}],
                "stop_reason": "max_tokens",
                "stop_sequence": None,
                "usage": {"input_tokens": 10, "output_tokens": 5},
            },
        )

    with httpx2.Client(transport=httpx2.MockTransport(serve)) as http_client:
        client = Anthropic(api_key="test-key", http_client=http_client, timeout=600)
        monkeypatch.setattr(llm_anthropic, "_anthropic", client)
        answer, metadata = llm_anthropic.chat(
            [Message("system", "Be helpful."), Message("user", "Write a lot")],
            "claude-test",
            tools=None,
        )

    assert answer == "partial answer"
    assert metadata is not None
    assert metadata.get("incomplete") is True
