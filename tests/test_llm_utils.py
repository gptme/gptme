"""Tests for shared LLM utility functions in gptme.llm.utils."""

import re
from typing import Any
from unittest.mock import Mock

import pytest

from gptme.llm.utils import apply_cache_control, parameters2dict, process_image_file
from gptme.tools.base import Parameter

_ANSI_RE = re.compile(r"\x1b\[[0-9;]*[a-zA-Z]")

# --- parameters2dict tests ---


class TestParameters2Dict:
    def test_empty_parameters(self):
        result = parameters2dict([])
        assert result == {
            "type": "object",
            "properties": {},
            "required": [],
            "additionalProperties": False,
        }

    def test_single_required_parameter(self):
        params = [
            Parameter(
                name="path", type="string", description="The file path", required=True
            )
        ]
        result = parameters2dict(params)
        assert result == {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "The file path"},
            },
            "required": ["path"],
            "additionalProperties": False,
        }

    def test_single_optional_parameter(self):
        params = [
            Parameter(
                name="verbose",
                type="boolean",
                description="Enable verbose output",
                required=False,
            )
        ]
        result: dict[str, Any] = parameters2dict(params)
        assert result["required"] == []
        assert "verbose" in result["properties"]

    def test_mixed_required_and_optional(self):
        params = [
            Parameter(
                name="path", type="string", description="The file path", required=True
            ),
            Parameter(
                name="content", type="string", description="File content", required=True
            ),
            Parameter(
                name="overwrite",
                type="boolean",
                description="Overwrite if exists",
                required=False,
            ),
        ]
        result: dict[str, Any] = parameters2dict(params)
        assert result["required"] == ["path", "content"]
        assert len(result["properties"]) == 3
        assert result["additionalProperties"] is False

    def test_preserves_parameter_types(self):
        params = [
            Parameter(
                name="count",
                type="integer",
                description="Number of items",
                required=True,
            ),
            Parameter(
                name="name", type="string", description="Item name", required=True
            ),
            Parameter(
                name="enabled", type="boolean", description="Is enabled", required=False
            ),
        ]
        result: dict[str, Any] = parameters2dict(params)
        assert result["properties"]["count"]["type"] == "integer"
        assert result["properties"]["name"]["type"] == "string"
        assert result["properties"]["enabled"]["type"] == "boolean"

    @pytest.mark.parametrize(
        ("param_type", "values"),
        [
            ("string", ["fast", "slow"]),
            ("integer", [0, 2]),
            ("boolean", [False, True]),
            ("number", [0.5, 1.25]),
        ],
    )
    def test_preserves_enum_values(self, param_type: str, values: list[Any]) -> None:
        params = [Parameter(name="value", type=param_type, enum=values)]
        result: dict[str, Any] = parameters2dict(params)
        actual = result["properties"]["value"]["enum"]
        assert actual == values
        assert [type(value) for value in actual] == [type(value) for value in values]

    @pytest.mark.parametrize("values", [None, []])
    def test_omits_missing_or_empty_enum(self, values: list[Any] | None) -> None:
        params = [Parameter(name="value", type="string", enum=values)]
        result: dict[str, Any] = parameters2dict(params)
        assert "enum" not in result["properties"]["value"]

    def test_preserves_enum_without_type(self) -> None:
        params = [
            Parameter(name="value", type=None, description="Pick a value", enum=[0, 2])
        ]
        result: dict[str, Any] = parameters2dict(params)
        assert result["properties"]["value"] == {
            "description": "Pick a value",
            "enum": [0, 2],
        }


# --- apply_cache_control tests ---


class TestApplyCacheControl:
    def test_empty_messages(self):
        messages, system = apply_cache_control([], None)
        assert messages == []
        assert system is None

    def test_system_message_in_messages_array(self):
        """OpenAI-style: system message as first message in the array."""
        messages = [
            {"role": "system", "content": "You are helpful."},
            {"role": "user", "content": "Hello"},
        ]
        result_msgs, result_sys = apply_cache_control(messages, None)

        # System message should have cache_control on its content
        sys_content = result_msgs[0]["content"]
        assert isinstance(sys_content, list)
        assert sys_content[0]["cache_control"] == {"type": "ephemeral"}

        # User message (last user msg) should have cache_control
        user_content = result_msgs[1]["content"]
        assert isinstance(user_content, list)
        assert user_content[0]["cache_control"] == {"type": "ephemeral"}

    def test_separate_system_messages(self):
        """Anthropic-style: system messages as separate list."""
        messages = [
            {"role": "user", "content": "Hello"},
        ]
        system_messages = [
            {"type": "text", "text": "You are helpful."},
        ]
        result_msgs, result_sys = apply_cache_control(messages, system_messages)

        # System messages should have cache_control
        assert result_sys is not None
        assert result_sys[0]["cache_control"] == {"type": "ephemeral"}

    def test_last_two_user_messages_get_cache_control(self):
        """Cache control should be applied to the last two user messages."""
        messages = [
            {"role": "user", "content": "First question"},
            {"role": "assistant", "content": "First answer"},
            {"role": "user", "content": "Second question"},
            {"role": "assistant", "content": "Second answer"},
            {"role": "user", "content": "Third question"},
        ]
        result_msgs, _ = apply_cache_control(messages, None)

        # First user message should NOT have cache_control
        first_user = result_msgs[0]["content"]
        if isinstance(first_user, list):
            assert "cache_control" not in first_user[0]
        else:
            # String content — no cache control applied
            assert isinstance(first_user, str)

        # Second user message (index 2) SHOULD have cache_control
        second_user = result_msgs[2]["content"]
        assert isinstance(second_user, list)
        assert second_user[0]["cache_control"] == {"type": "ephemeral"}

        # Third user message (index 4) SHOULD have cache_control
        third_user = result_msgs[4]["content"]
        assert isinstance(third_user, list)
        assert third_user[0]["cache_control"] == {"type": "ephemeral"}

    def test_does_not_mutate_originals(self):
        """apply_cache_control should not modify the input messages."""
        messages = [
            {"role": "user", "content": "Hello"},
        ]
        system_messages = [
            {"type": "text", "text": "System prompt"},
        ]
        # Keep copies
        orig_msg = {"role": "user", "content": "Hello"}
        orig_sys = {"type": "text", "text": "System prompt"}

        apply_cache_control(messages, system_messages)

        # Originals should be unchanged
        assert messages[0] == orig_msg
        assert system_messages[0] == orig_sys

    def test_list_content_format(self):
        """Messages with list content should be handled correctly."""
        messages: list[dict[str, Any]] = [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "Look at this image"},
                    {"type": "image", "source": {"data": "base64..."}},
                ],
            },
        ]
        result_msgs, _ = apply_cache_control(messages, None)

        # The last non-empty part should get cache_control
        content = result_msgs[0]["content"]
        assert isinstance(content, list)
        # The image part (last part) should get cache_control
        has_cache_control = any(
            "cache_control" in part for part in content if isinstance(part, dict)
        )
        assert has_cache_control

    def test_single_user_message(self):
        """Single user message should still get cache_control."""
        messages = [
            {"role": "user", "content": "Hello"},
        ]
        result_msgs, _ = apply_cache_control(messages, None)
        content = result_msgs[0]["content"]
        assert isinstance(content, list)
        assert content[0]["cache_control"] == {"type": "ephemeral"}

    def test_empty_system_message_text(self):
        """System message with empty text should not get cache_control."""
        system_messages = [
            {"type": "text", "text": ""},
        ]
        _, result_sys = apply_cache_control([], system_messages)
        assert result_sys is not None
        assert "cache_control" not in result_sys[0]

    def test_system_in_messages_with_list_content(self):
        """System message in messages array with pre-formatted list content."""
        messages: list[dict[str, Any]] = [
            {
                "role": "system",
                "content": [
                    {"type": "text", "text": "System prompt part 1"},
                    {"type": "text", "text": "System prompt part 2"},
                ],
            },
            {"role": "user", "content": "Hello"},
        ]
        result_msgs, _ = apply_cache_control(messages, None)

        # System message's last text part should have cache_control
        sys_content = result_msgs[0]["content"]
        assert isinstance(sys_content, list)
        # Last part should have cache_control
        assert sys_content[-1]["cache_control"] == {"type": "ephemeral"}
        # First part should NOT
        assert "cache_control" not in sys_content[0]


# --- process_image_file tests ---


class TestProcessImageFile:
    def test_valid_png_image(self, tmp_path):
        """Processing a valid PNG file should return base64 data and media type."""
        img_file = tmp_path / "test.png"
        # Write a minimal valid-ish PNG (just needs to be readable bytes)
        img_file.write_bytes(b"\x89PNG\r\n\x1a\n" + b"\x00" * 100)

        content_parts: list[dict] = []
        result = process_image_file(str(img_file), content_parts)

        assert result is not None
        data, media_type = result
        assert media_type == "image/png"
        assert len(data) > 0  # base64 encoded
        # Should have added a text label part
        assert len(content_parts) == 1
        assert content_parts[0]["type"] == "text"
        assert "test.png" in content_parts[0]["text"]

    def test_valid_jpg_image(self, tmp_path):
        """JPG should be normalized to jpeg media type."""
        img_file = tmp_path / "photo.jpg"
        img_file.write_bytes(b"\xff\xd8\xff" + b"\x00" * 100)

        content_parts: list[dict] = []
        result = process_image_file(str(img_file), content_parts)

        assert result is not None
        _, media_type = result
        assert media_type == "image/jpeg"

    def test_valid_jpeg_image(self, tmp_path):
        """JPEG extension should also work."""
        img_file = tmp_path / "photo.jpeg"
        img_file.write_bytes(b"\xff\xd8\xff" + b"\x00" * 100)

        content_parts: list[dict] = []
        result = process_image_file(str(img_file), content_parts)

        assert result is not None
        _, media_type = result
        assert media_type == "image/jpeg"

    def test_valid_gif_image(self, tmp_path):
        """GIF images should be supported."""
        img_file = tmp_path / "anim.gif"
        img_file.write_bytes(b"GIF89a" + b"\x00" * 100)

        content_parts: list[dict] = []
        result = process_image_file(str(img_file), content_parts)

        assert result is not None
        _, media_type = result
        assert media_type == "image/gif"

    def test_valid_webp_image(self, tmp_path):
        """WebP images should be supported."""
        img_file = tmp_path / "photo.webp"
        img_file.write_bytes(b"RIFF" + b"\x00" * 4 + b"WEBP" + b"\x00" * 100)

        content_parts: list[dict] = []
        result = process_image_file(str(img_file), content_parts)

        assert result is not None
        _, media_type = result
        assert media_type == "image/webp"

    def test_unsupported_file_type(self, tmp_path):
        """Non-image file extensions should be rejected."""
        txt_file = tmp_path / "readme.txt"
        txt_file.write_bytes(b"hello world")

        content_parts: list[dict] = []
        result = process_image_file(str(txt_file), content_parts)

        assert result is None
        assert len(content_parts) == 0

    def test_uri_skipped(self):
        """URIs should be skipped (not treated as local files)."""
        content_parts: list[dict] = []
        result = process_image_file("https://example.com/image.png", content_parts)

        assert result is None
        assert len(content_parts) == 0

    def test_file_too_large(self, tmp_path):
        """Files exceeding max_size_mb should be rejected."""
        img_file = tmp_path / "huge.png"
        # Write 6MB of data (exceeds default 5MB limit)
        img_file.write_bytes(b"\x89PNG\r\n\x1a\n" + b"\x00" * (6 * 1024 * 1024))

        content_parts: list[dict] = []
        result = process_image_file(str(img_file), content_parts, max_size_mb=5)

        assert result is None
        # Should have both a label and an error message
        assert len(content_parts) == 2
        assert (
            "exceeds" in content_parts[1]["text"].lower()
            or "5MB" in content_parts[1]["text"]
        )

    def test_nonexistent_file(self, tmp_path):
        """Non-existent file should return None with error message."""
        content_parts: list[dict] = []
        result = process_image_file(str(tmp_path / "nonexistent.png"), content_parts)

        assert result is None
        # Should have label + error
        assert len(content_parts) == 2
        assert "error" in content_parts[1]["text"].lower()

    def test_expand_user(self):
        """expand_user=True should expand ~ in paths."""
        # Create a file with a tilde path won't work in CI, but we can test
        # that the option doesn't crash
        content_parts: list[dict] = []
        result = process_image_file(
            "~/nonexistent.png", content_parts, expand_user=True
        )
        # Should fail gracefully (file doesn't exist)
        assert result is None

    def test_vision_support_check_false(self, tmp_path):
        """When vision support check returns False, should skip."""
        img_file = tmp_path / "test.png"
        img_file.write_bytes(b"\x89PNG\r\n\x1a\n" + b"\x00" * 100)

        content_parts: list[dict] = []
        result = process_image_file(
            str(img_file), content_parts, check_vision_support=lambda: False
        )

        assert result is None

    def test_vision_support_check_true(self, tmp_path):
        """When vision support check returns True, should process normally."""
        img_file = tmp_path / "test.png"
        img_file.write_bytes(b"\x89PNG\r\n\x1a\n" + b"\x00" * 100)

        content_parts: list[dict] = []
        result = process_image_file(
            str(img_file), content_parts, check_vision_support=lambda: True
        )

        assert result is not None

    def test_custom_max_size(self, tmp_path):
        """Custom max_size_mb should be respected."""
        img_file = tmp_path / "small.png"
        # Write 2MB of data
        img_file.write_bytes(b"\x89PNG\r\n\x1a\n" + b"\x00" * (2 * 1024 * 1024))

        # Should fail with 1MB limit
        content_parts: list[dict] = []
        result = process_image_file(str(img_file), content_parts, max_size_mb=1)
        assert result is None

        # Should succeed with 3MB limit
        content_parts2: list[dict] = []
        result2 = process_image_file(str(img_file), content_parts2, max_size_mb=3)
        assert result2 is not None


@pytest.mark.parametrize("chunk_size", [1, 7, 10000])
@pytest.mark.parametrize("break_on_tooluse", [False, True])
def test_reply_stream_ipython_terminal_projection(
    monkeypatch, chunk_size, break_on_tooluse
):
    """Terminal projection must not alter callbacks, saved content, or tool breaks."""
    import io
    import json

    from rich.console import Console

    from gptme.llm import _reply_stream, _StreamWithMetadata
    from gptme.message import Message
    from gptme.tools import init_tools

    init_tools(["ipython"], include_mcp=False)
    from gptme.tools.base import set_tool_format

    # context-local; the autouse init_ fixture resets it for the next test
    set_tool_format("tool")
    source = 'values = [1, 2]\nprint("} \\" [/tmp/source] ```")'
    call = "@ipython(call-1): " + json.dumps(
        {"code": source, "kernel": "python3"}, indent=2
    )
    suffix = "\nAfter the call"
    raw = call + suffix

    def chunks():
        for i in range(0, len(raw), chunk_size):
            yield raw[i : i + chunk_size]
        return {"model": "mock/echo", "usage": {"output_tokens": 9}}

    monkeypatch.setattr(
        "gptme.llm._stream",
        lambda *args, **kwargs: _StreamWithMetadata(chunks(), "mock/echo"),
    )
    captured = io.StringIO()
    terminal = Console(file=captured, width=160, force_terminal=True, record=True)
    monkeypatch.setattr("gptme.llm.rprint", terminal.print)
    tokens: list[str] = []
    result = _reply_stream(
        [Message("user", "hi")],
        model="mock/echo",
        tools=None,
        on_token=tokens.append,
        break_on_tooluse=break_on_tooluse,
    )

    expected = call if break_on_tooluse else raw
    assert result.content == expected
    assert "".join(tokens) == expected
    assert result.metadata is not None
    assert result.metadata["usage"]["output_tokens"] == 9
    rendered = terminal.export_text()
    assert "@ipython(call-1):" in rendered
    assert source in rendered
    assert 'arguments: {"kernel": "python3"}' in rendered
    assert '"code":' not in rendered
    assert ("After the call" in rendered) is (not break_on_tooluse)
    assert "\x1b[" in captured.getvalue()


def test_reply_stream_stops_after_complete_shell_heredoc(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from collections.abc import Generator

    from gptme.llm import _reply_stream, _StreamWithMetadata
    from gptme.message import Message
    from gptme.tools import init_tools
    from gptme.tools.base import set_tool_format

    init_tools(["shell"], include_mcp=False)
    set_tool_format("markdown")
    first = "```shell\ncat > README.md <<'EOF'\n# Title\n```\n"
    rest = "example\n```\nEOF\n```\n"

    def chunks() -> Generator[str, None, None]:
        yield first
        yield rest + "After the call\n"

    monkeypatch.setattr(
        "gptme.llm._stream",
        lambda *args, **kwargs: _StreamWithMetadata(chunks(), "mock/echo"),
    )
    result = _reply_stream([Message("user", "hi")], "mock/echo", None)
    assert result.content == first + rest


def test_reply_stream_tool_display_projects_shell_and_streams_prose(monkeypatch):
    """Prose streams immediately; complete native shell calls are projected."""
    import io

    from rich.console import Console

    from gptme.llm import _reply_stream, _StreamWithMetadata
    from gptme.message import Message

    captured = io.StringIO()
    terminal = Console(file=captured, width=160, force_terminal=True, record=True)
    monkeypatch.setattr("gptme.llm.rprint", terminal.print)
    ordinary = 'Hello\n@shell(call-2): {"command": "pwd"}\nAfter\n'

    def chunks():
        yield "Hello"
        assert "Hello" in captured.getvalue()
        yield ordinary[len("Hello") :]

    monkeypatch.setattr(
        "gptme.llm._stream",
        lambda *args, **kwargs: _StreamWithMetadata(chunks(), "mock/echo"),
    )
    result = _reply_stream(
        [Message("user", "hi")], "mock/echo", None, break_on_tooluse=False
    )
    assert result.content == ordinary
    rendered = terminal.export_text()
    assert "Hello" in rendered
    assert "@shell(call-2):" in rendered
    assert "pwd" in rendered
    assert "After" in rendered
    assert '"command":' not in rendered


@pytest.mark.parametrize("error", [None, KeyboardInterrupt, RuntimeError])
def test_reply_stream_unfinished_ipython_display_is_flushed(monkeypatch, error):
    """A cancelled or broken stream must display incomplete native calls once."""
    import io

    from rich.console import Console

    from gptme.llm import _reply_stream, _StreamWithMetadata
    from gptme.message import Message

    raw = '@ipython(partial): {"code": "print(\\n[/tmp/source]'
    captured = io.StringIO()
    terminal = Console(file=captured, width=160)
    monkeypatch.setattr("gptme.llm.rprint", terminal.print)

    def chunks():
        yield raw[:9]
        yield raw[9:]
        if error:
            raise error()

    monkeypatch.setattr(
        "gptme.llm._stream",
        lambda *args, **kwargs: _StreamWithMetadata(chunks(), "mock/echo"),
    )
    if error is RuntimeError:
        with pytest.raises(RuntimeError):
            _reply_stream([Message("user", "hi")], "mock/echo", None)
    else:
        result = _reply_stream([Message("user", "hi")], "mock/echo", None)
        suffix = "... ^C Interrupted" if error is KeyboardInterrupt else ""
        assert result.content == raw + suffix
    assert captured.getvalue().count(raw) == 1


def test_tool_call_display_compacts_emitted_prefix():
    """Emitted prose is dropped so later drain scans do not rescan the whole reply."""
    from gptme.util.tool_display import ToolCallDisplay, ToolCodeDisplay

    display = ToolCallDisplay()
    prefix = "Hello world\n" * 40
    streamed = "".join(part for part in display.feed(prefix) if isinstance(part, str))
    assert streamed == prefix
    assert "Hello world" not in display._buf
    assert display._emitted == 0

    parts = list(display.feed('@shell(c1): {"command": "pwd"}\nAfter\n'))
    assert any(isinstance(p, ToolCodeDisplay) and p.code == "pwd" for p in parts)
    assert any(isinstance(p, str) and "After" in p for p in parts)


def test_tool_call_display_compacts_up_to_incomplete_call():
    from gptme.util.tool_display import ToolCallDisplay, ToolCodeDisplay

    display = ToolCallDisplay()
    list(display.feed('Prose before\n@shell(c1): {"command": "pw'))
    assert "Prose before" not in display._buf
    assert display._buf.startswith("@shell")
    parts = list(display.feed('d"}'))
    assert any(isinstance(p, ToolCodeDisplay) and p.code == "pwd" for p in parts)
    assert display.finish() == ""


def test_tool_call_display_retains_open_fence_across_chunks():
    """An unclosed fence must survive compaction so later native calls stay literal."""
    from gptme.util.tool_display import ToolCallDisplay, ToolCodeDisplay

    display = ToolCallDisplay()
    list(display.feed("```example\n"))
    assert "```example" in display._buf
    parts = list(display.feed('@shell(c1): {"command": "pwd"}\n'))
    assert not any(isinstance(p, ToolCodeDisplay) for p in parts)
    parts = list(display.feed('```\nAfter\n@shell(c2): {"command": "ls"}\n'))
    projected = [p for p in parts if isinstance(p, ToolCodeDisplay)]
    assert len(projected) == 1
    assert projected[0].code == "ls"


def test_tool_call_display_drops_closed_fence():
    from gptme.util.tool_display import ToolCallDisplay

    display = ToolCallDisplay()
    list(display.feed("```example\nfoo\n```\n"))
    assert display._buf == ""
    assert display._emitted == 0


def test_tool_call_display_abandoned_partial_call_streams_later_prose():
    """An incomplete native call that turns into illegal JSON must not freeze."""
    from gptme.util.tool_display import ToolCallDisplay, ToolCodeDisplay

    display = ToolCallDisplay()
    assert list(display.feed("@shell(call-2): {")) == []
    parts = list(display.feed("\nThis is ordinary prose\nMore text\n"))
    streamed = "".join(p for p in parts if isinstance(p, str))
    assert "This is ordinary prose" in streamed
    assert "More text" in streamed
    assert not any(isinstance(p, ToolCodeDisplay) for p in parts)
    assert display.finish() == ""


def test_tool_call_display_pretty_printed_json_still_projects():
    """A newline after '{' is still a live JSON prefix, not an abandoned call."""
    from gptme.util.tool_display import ToolCallDisplay, ToolCodeDisplay

    display = ToolCallDisplay()
    assert list(display.feed("@shell(c1): {\n")) == []
    parts = list(display.feed('  "command": "pwd"\n}'))
    projected = [p for p in parts if isinstance(p, ToolCodeDisplay)]
    assert len(projected) == 1
    assert projected[0].code == "pwd"
    assert display.finish() == ""


def test_tool_call_display_holds_header_newline_for_next_json_chunk():
    """Header plus newline must stay buffered so the JSON chunk is still a call."""
    from gptme.util.tool_display import ToolCallDisplay, ToolCodeDisplay

    display = ToolCallDisplay()
    assert list(display.feed("@shell(c1):\n")) == []
    assert display._buf.startswith("@shell")
    parts = list(display.feed('{"command": "pwd"}'))
    projected = [p for p in parts if isinstance(p, ToolCodeDisplay)]
    assert len(projected) == 1
    assert projected[0].code == "pwd"


def test_reply_stream_abandoned_partial_call_still_streams_prose(monkeypatch):
    """Abandoned '@shell(...): {' must not hide later streamed prose."""
    import io

    from rich.console import Console

    from gptme.llm import _reply_stream, _StreamWithMetadata
    from gptme.message import Message

    captured = io.StringIO()
    terminal = Console(file=captured, width=160, force_terminal=True, record=True)
    monkeypatch.setattr("gptme.llm.rprint", terminal.print)
    ordinary = "@shell(call-2): {\nThis is ordinary prose\n"

    def chunks():
        yield "@shell(call-2): {"
        yield "\nThis is ordinary prose\n"

    monkeypatch.setattr(
        "gptme.llm._stream",
        lambda *args, **kwargs: _StreamWithMetadata(chunks(), "mock/echo"),
    )
    result = _reply_stream(
        [Message("user", "hi")], "mock/echo", None, break_on_tooluse=False
    )
    assert result.content == ordinary
    rendered = terminal.export_text()
    assert "This is ordinary prose" in rendered


@pytest.mark.parametrize("stream", [False, True])
def test_reply_ipython_display_with_offline_provider(capsys, stream):
    """The actual provider/reply path shares terminal-only formatting."""
    import json

    from gptme.llm import reply
    from gptme.message import Message

    source = "values = [1, 2]\nprint(values)"
    request = "\n@ipython(offline): " + json.dumps({"code": source})
    result = reply([Message("user", request)], "mock/echo", stream=stream)
    assert result.content == "Echo: " + request
    # Strip ANSI escape codes before checking: the IPython block is rendered
    # with syntax highlighting in the terminal, so the raw source won't match.
    assert source in _ANSI_RE.sub("", capsys.readouterr().out)


def test_reply_stream_on_token_callback(monkeypatch):
    """on_token callback receives complete lines (not individual characters)."""
    from gptme.llm import _reply_stream
    from gptme.message import Message

    # Mock _stream to yield known chunks
    chunks_to_yield = ["Hello", ", ", "world!"]

    def _fake_gen(chunks):
        yield from chunks

    class _FakeStream:
        def __init__(self, chunks):
            self.gen = _fake_gen(chunks)
            self.metadata = {"model": "test/model"}

        def __iter__(self):
            yield from self.gen

    monkeypatch.setattr(
        "gptme.llm._stream",
        lambda *args, **kwargs: _FakeStream(chunks_to_yield),
    )

    collected: list[str] = []

    result = _reply_stream(
        messages=[Message("user", "hi")],
        model="test/model",
        tools=None,
        on_token=collected.append,
    )

    expected_text = "Hello, world!"
    assert result.content == expected_text
    assert "".join(collected) == expected_text
    # on_token receives whole lines (or fragments without newline for the final partial line),
    # not individual characters — fewer calls than chars.
    assert len(collected) < len(expected_text)


def test_reply_stream_generation_chunk_hook(monkeypatch):
    """generation.chunk hooks receive streamed lines even without an on_token callback."""
    from gptme.hooks import HookType, clear_hooks, register_hook
    from gptme.llm import _reply_stream
    from gptme.message import Message

    chunks_to_yield = ["Hello world.\n", "How are you?"]

    def _fake_gen(chunks):
        yield from chunks

    class _FakeStream:
        def __init__(self, chunks):
            self.gen = _fake_gen(chunks)
            self.metadata = {"model": "test/model"}

        def __iter__(self):
            yield from self.gen

    monkeypatch.setattr(
        "gptme.llm._stream",
        lambda *args, **kwargs: _FakeStream(chunks_to_yield),
    )

    received: list[str] = []

    def chunk_hook(chunk, **kwargs):
        received.append(chunk)
        return
        yield  # make it a generator

    clear_hooks(HookType.GENERATION_CHUNK)
    register_hook("test.chunk", HookType.GENERATION_CHUNK, chunk_hook)
    try:
        # Note: no on_token — the hook alone drives chunk emission.
        result = _reply_stream(
            messages=[Message("user", "hi")],
            model="test/model",
            tools=None,
        )
    finally:
        clear_hooks(HookType.GENERATION_CHUNK)

    assert result.content == "Hello world.\nHow are you?"
    # Hook receives whole lines (newline-terminated) plus the final partial line.
    assert received == ["Hello world.\n", "How are you?"]


def test_reply_stream_quiet_mode_suppresses_terminal_output(monkeypatch):
    """Quiet streaming must preserve content without writing terminal output."""
    from gptme.llm import _reply_stream
    from gptme.message import Message, get_output_format, set_output_format

    chunks = [
        "<think>\n",
        "hidden reasoning\n",
        "</think>\n",
        "Visible answer",
    ]
    printed: list[str] = []

    def _fake_gen(c):
        yield from c

    class _FakeStream:
        def __init__(self, c):
            self.gen = _fake_gen(c)
            self.metadata = {"model": "test/model"}

        def __iter__(self):
            yield from self.gen

    monkeypatch.setattr(
        "gptme.llm._stream",
        lambda *args, **kwargs: _FakeStream(chunks),
    )
    monkeypatch.setattr("gptme.llm.rprint", lambda *a, **kw: printed.append(str(a)))

    saved = get_output_format()
    try:
        set_output_format("quiet")
        result = _reply_stream(
            messages=[Message("user", "hi")],
            model="test/model",
            tools=None,
        )
    finally:
        set_output_format(saved)

    assert result.content == "".join(chunks)
    assert printed == []


def test_reply_stream_on_token_break_on_tooluse(monkeypatch):
    """on_token receives only content up to the break_on_tooluse breakpoint."""
    from gptme.llm import _reply_stream, _StreamWithMetadata
    from gptme.message import Message
    from gptme.tools import init_tools

    init_tools()

    # Use ``shell`` lang tag (recognized by get_tool_for_langtag).
    # Exec langs (shell, bash, …) close immediately in streaming mode without
    # requiring a blank line after the closing ``` — a bare fence at depth 1 is
    # unambiguously a closer for langs that have no triple-backtick syntax.
    tool_block = "```shell\necho hi\n```\n"
    suffix = "This text should not be reached"

    def _fake_gen(chunks):
        yield from chunks

    monkeypatch.setattr(
        "gptme.llm._stream",
        lambda *args, **kwargs: _StreamWithMetadata(
            _fake_gen([tool_block, suffix]), "test/model"
        ),
    )

    collected: list[str] = []

    result = _reply_stream(
        messages=[Message("user", "hi")],
        model="test/model",
        tools=None,
        on_token=collected.append,
        break_on_tooluse=True,
    )

    received_text = "".join(collected)
    # on_token should only receive content up to (including) the newline that triggered break
    assert received_text == tool_block
    assert result.content == tool_block
    # suffix was never streamed
    assert suffix not in received_text
    # on_token receives whole lines, so fewer calls than characters
    assert len(collected) < len(tool_block)


def test_reply_stream_stops_at_hallucinated_ran_command(monkeypatch):
    """Do not keep model-written 'Ran command' output in the reply (#6520)."""
    from gptme.llm import _reply_stream, _StreamWithMetadata
    from gptme.message import Message
    from gptme.tools import init_tools

    init_tools(["shell"])
    tool_block = "```shell\necho hi\n```\n"
    fake_result = "Ran command: `echo hi`\nhello\n"
    suffix = "All tests passed.\n"

    def _fake_gen(chunks):
        yield from chunks

    monkeypatch.setattr(
        "gptme.llm._stream",
        lambda *args, **kwargs: _StreamWithMetadata(
            _fake_gen([tool_block, fake_result, suffix]), "test/model"
        ),
    )

    collected: list[str] = []
    result = _reply_stream(
        messages=[Message("user", "hi")],
        model="test/model",
        tools=None,
        on_token=collected.append,
        break_on_tooluse=False,
    )

    received_text = "".join(collected)
    assert result.content == tool_block
    assert "Ran command:" not in result.content
    assert "All tests passed" not in result.content
    assert "Ran command:" not in received_text
    assert suffix not in received_text


def test_reply_stream_glued_ran_command_keeps_shell_closer(monkeypatch):
    """A closer with 'Ran command' glued on still yields a runnable shell (#6520)."""
    from gptme.llm import _reply_stream, _StreamWithMetadata
    from gptme.message import Message
    from gptme.tools import init_tools
    from gptme.tools.base import ToolUse

    init_tools(["shell"])
    chunks = ["```shell\necho hi\n", "```Ran command: `echo hi`\n", "OK\n"]

    def _fake_gen(parts):
        yield from parts

    monkeypatch.setattr(
        "gptme.llm._stream",
        lambda *args, **kwargs: _StreamWithMetadata(_fake_gen(chunks), "test/model"),
    )

    result = _reply_stream(
        messages=[Message("user", "hi")],
        model="test/model",
        tools=None,
        break_on_tooluse=False,
    )
    assert result.content == "```shell\necho hi\n```\n"
    assert "Ran command:" not in result.content
    tool_uses = [
        tu
        for tu in ToolUse.iter_from_content(result.content, "markdown")
        if tu.is_runnable
    ]
    assert [(tu.tool, tu.content) for tu in tool_uses] == [("shell", "echo hi")]


def test_reply_stream_on_token_break_on_tooluse_tool_format_without_newline(
    monkeypatch,
):
    """tool-format breakpoint must not wait for a trailing newline."""
    from gptme.llm import _reply_stream, _StreamWithMetadata
    from gptme.message import Message
    from gptme.tools import get_tool_format, init_tools, set_tool_format

    init_tools()

    tool_call = '@shell(tool_uid): {"command": "echo hi"}'
    suffix = "This text should not be reached"

    def _fake_gen(chunks):
        yield from chunks

    monkeypatch.setattr(
        "gptme.llm._stream",
        lambda *args, **kwargs: _StreamWithMetadata(
            _fake_gen([tool_call + suffix]), "test/model"
        ),
    )

    collected: list[str] = []
    previous_format = get_tool_format()
    set_tool_format("tool")
    try:
        result = _reply_stream(
            messages=[Message("user", "hi")],
            model="test/model",
            tools=None,
            on_token=collected.append,
            break_on_tooluse=True,
        )
    finally:
        set_tool_format(previous_format)

    received_text = "".join(collected)
    assert received_text == tool_call
    assert result.content == tool_call
    assert suffix not in received_text


def test_reply_stream_on_token_break_on_tooluse_xml_format_without_newline(
    monkeypatch,
):
    """xml-format breakpoint must not wait for a trailing newline."""
    from gptme.llm import _reply_stream, _StreamWithMetadata
    from gptme.message import Message
    from gptme.tools import get_tool_format, init_tools, set_tool_format

    init_tools()

    tool_call = "<tool-use>\n<shell>\necho hi\n</shell>\n</tool-use>"
    suffix = "This text should not be reached"

    def _fake_gen(chunks):
        yield from chunks

    monkeypatch.setattr(
        "gptme.llm._stream",
        lambda *args, **kwargs: _StreamWithMetadata(
            _fake_gen([tool_call + suffix]), "test/model"
        ),
    )

    collected: list[str] = []
    previous_format = get_tool_format()
    set_tool_format("xml")
    try:
        result = _reply_stream(
            messages=[Message("user", "hi")],
            model="test/model",
            tools=None,
            on_token=collected.append,
            break_on_tooluse=True,
        )
    finally:
        set_tool_format(previous_format)

    received_text = "".join(collected)
    assert received_text == tool_call
    assert result.content == tool_call
    assert suffix not in received_text


def test_reply_stream_on_token_thinking_tag_suppressed(monkeypatch):
    """on_token must not receive thinking-tag lines or their content.

    Reasoning traces appear as ``<think>\\n...\\n</think>`` blocks in the raw
    stream.  ACP clients should receive only the final answer text, not the
    raw reasoning.  Critically, even the opening ``<think>`` tag must be
    suppressed — previous code would forward it to on_token before
    ``are_thinking`` could flip at the trailing newline.
    """
    from gptme.llm import _reply_stream
    from gptme.message import Message

    # Model emits a thinking block followed by the actual answer.
    # Each element in the list is one "chunk" from the provider.
    # Use the *real* Anthropic closing sequence "\n</think>\n\n" (double newline)
    # to exercise the post-close blank-line suppression fix.
    chunks = [
        "<think>\n",
        "some private reasoning\n",
        "\n</think>\n\n",
        "Hello, world!",
    ]
    full_text = "".join(chunks)

    def _fake_gen(c):
        yield from c

    class _FakeStream:
        def __init__(self, c):
            self.gen = _fake_gen(c)
            self.metadata = {"model": "test/model"}

        def __iter__(self):
            yield from self.gen

    monkeypatch.setattr(
        "gptme.llm._stream",
        lambda *args, **kwargs: _FakeStream(chunks),
    )

    collected: list[str] = []

    result = _reply_stream(
        messages=[Message("user", "hi")],
        model="test/model",
        tools=None,
        on_token=collected.append,
    )

    received_text = "".join(collected)

    # The persistent log must contain the full text (including thinking block).
    assert result.content == full_text

    # on_token must only receive the final answer — no thinking content.
    assert received_text == "Hello, world!"

    # Specifically: opening tag must NOT appear (was the root cause of the bug).
    assert "<think>" not in received_text
    assert "</think>" not in received_text
    assert "some private reasoning" not in received_text

    # The trailing blank "\n" from "\n</think>\n\n" must not leak as a leading
    # newline before the answer.  (Without the `and line_buffer` guard, callers
    # would receive "\nHello, world!" instead of "Hello, world!".)
    assert not received_text.startswith("\n")


def test_reply_stream_multiline_think_sig_suppressed(monkeypatch):
    """Multiline <!-- think-sig: ... --> comments must be invisible in streaming.

    The fix in #2703 only suppressed the FIRST line of the comment.  Continuation
    lines (plain base64) were still printed dimly because are_thinking=True.
    This test verifies all lines of the comment are hidden from the terminal
    output AND from on_token callbacks.
    """
    from gptme.llm import _reply_stream
    from gptme.message import Message

    # Multiline think-sig as Anthropic emits it
    chunks = [
        "<think>\n",
        "some reasoning\n",
        "<!-- think-sig: abc123\n",  # first line starts comment
        "continuation_base64\n",  # continuation line — was leaked before fix
        "more_base64 -->\n",  # closing line
        "\n</think>\n\n",
        "Actual answer",
    ]
    full_text = "".join(chunks)

    def _fake_gen(c):
        yield from c

    class _FakeStream:
        def __init__(self, c):
            self.gen = _fake_gen(c)
            self.metadata = {"model": "test/model"}

        def __iter__(self):
            yield from self.gen

    monkeypatch.setattr(
        "gptme.llm._stream",
        lambda *args, **kwargs: _FakeStream(chunks),
    )

    collected: list[str] = []
    result = _reply_stream(
        messages=[Message("user", "hi")],
        model="test/model",
        tools=None,
        on_token=collected.append,
    )

    # Full output (stored log) must include the raw comment for round-tripping
    assert "think-sig" in result.content
    assert result.content == full_text

    received_text = "".join(collected)

    # Terminal / on_token output must be clean
    assert received_text == "Actual answer", repr(received_text)
    assert "think-sig" not in received_text
    assert "continuation_base64" not in received_text
    assert "more_base64" not in received_text


def test_reply_stream_think_sig_long_line_not_printed(monkeypatch):
    """Long think-sig lines must never reach rprint (terminal display).

    The previous fix (#2703) called print_clear() after printing each char
    dim one-by-one.  For lines longer than the terminal width the content
    already wrapped, and print_clear() (which only issues \\r + spaces for
    the current row) could not erase the wrapped rows.

    The fix: buffer thinking-block chars and emit per-line, so think-sig lines
    are simply discarded from the buffer without ever touching the terminal.
    """
    from gptme.llm import _reply_stream
    from gptme.message import Message

    # A long base64-looking think-sig line that would wrap in an 80-col terminal
    long_sig = "A" * 300
    chunks = [
        "<think>\n",
        "short reasoning\n",
        f"<!-- think-sig: {long_sig}\n",  # first line (>80 chars)
        f"{long_sig} -->\n",  # closing line still long
        "</think>\n\n",
        "Answer",
    ]

    def _fake_gen(c):
        yield from c

    class _FakeStream:
        def __init__(self, c):
            self.gen = _fake_gen(c)
            self.metadata = {"model": "test/model"}

        def __iter__(self):
            yield from self.gen

    monkeypatch.setattr(
        "gptme.llm._stream",
        lambda *args, **kwargs: _FakeStream(chunks),
    )

    printed: list[str] = []
    monkeypatch.setattr("gptme.llm.rprint", lambda *a, **kw: printed.append(str(a)))

    result = _reply_stream(
        messages=[Message("user", "hi")],
        model="test/model",
        tools=None,
    )

    # The raw signature must survive in stored content for round-tripping
    assert "think-sig" in result.content

    # No think-sig content must ever have been passed to rprint
    printed_text = " ".join(printed)
    assert "think-sig" not in printed_text, (
        f"think-sig leaked to terminal: {printed_text[:200]}"
    )
    assert long_sig not in printed_text, "long sig line leaked to terminal"


def test_extract_thinking_content_with_signature():
    """_extract_thinking_content must parse embedded think-sig comments."""
    from gptme.llm.llm_anthropic import _extract_thinking_content

    sig = "abc123XYZ=="
    content = (
        f"<think>\nsome reasoning\n<!-- think-sig: {sig} -->\n</think>\nAnswer here."
    )

    blocks, cleaned = _extract_thinking_content(content)

    assert len(blocks) == 1
    thinking, signature = blocks[0]
    assert thinking == "some reasoning"
    assert "Answer here." in cleaned
    assert "<think>" not in cleaned
    assert signature == sig
    # Signature comment must not appear in thinking content
    assert "think-sig" not in thinking


def test_extract_thinking_content_no_signature():
    """_extract_thinking_content returns empty signature when none embedded."""
    from gptme.llm.llm_anthropic import _extract_thinking_content

    content = "<think>\nsome reasoning\n</think>\nAnswer."

    blocks, cleaned = _extract_thinking_content(content)

    assert len(blocks) == 1
    thinking, signature = blocks[0]
    assert thinking == "some reasoning"
    assert signature == ""


def test_extract_thinking_content_leading_unsigned_disabled() -> None:
    """Display callers can skip the leading-unsigned heuristic (gptme/gptme#6424)."""
    from gptme.llm.llm_anthropic import _extract_thinking_content, _thinking_footer

    literal = "<think>reasoning</think> goes first, then the answer."
    assert _extract_thinking_content(literal, leading_unsigned=False) == ([], literal)
    assert _extract_thinking_content(literal) == (
        [("reasoning", "")],
        "goes first, then the answer.",
    )

    thinking = "Hmm, the log says parser.py."
    footer = _thinking_footer("c2lnbmF0dXJl" * 20, thinking)
    signed = f"<think>\n{thinking}\n{footer}\n</think>\n\nIt is a state machine."
    blocks, cleaned = _extract_thinking_content(signed, leading_unsigned=False)
    assert blocks == [(thinking, "c2lnbmF0dXJl" * 20)]
    assert cleaned == "It is a state machine."


def test_extract_thinking_content_multi_block():
    """_extract_thinking_content preserves per-block signatures for multiple blocks."""
    from gptme.llm.llm_anthropic import _extract_thinking_content

    sig1 = "firstSig=="
    sig2 = "secondSig=="
    content = (
        f"<think>\nfirst reasoning\n<!-- think-sig: {sig1} -->\n</think>\n"
        f"<think>\nsecond reasoning\n<!-- think-sig: {sig2} -->\n</think>\n"
        "Answer here."
    )

    blocks, cleaned = _extract_thinking_content(content)

    assert len(blocks) == 2
    assert blocks[0] == ("first reasoning", sig1)
    assert blocks[1] == ("second reasoning", sig2)
    assert "Answer here." in cleaned
    assert "<think>" not in cleaned


def test_extract_thinking_content_keeps_literal_tags_after_text():
    """gptme#5218 item 11: literal tags in prose or tool arguments are content."""
    from gptme.llm.llm_anthropic import _extract_thinking_content

    content = (
        "<think>\nplan\n</think>\n"
        "Run this:\n"
        '@shell(call-1): {"command": "printf \'<think>keep</think>\'"}'
    )

    blocks, cleaned = _extract_thinking_content(content)

    assert blocks == [("plan", "")]
    assert "printf '<think>keep</think>'" in cleaned
    assert cleaned.startswith("Run this:")


def test_extract_thinking_content_span_across_tool_call_is_kept():
    """A literal span that crosses a tool call must not delete the call."""
    from gptme.llm.llm_anthropic import _extract_thinking_content

    tool_call = '@save(call-1): {"path": "a.txt", "content": "x"}'
    content = f"Note <thinking> starts here\n{tool_call}\nand ends </thinking> here."

    blocks, cleaned = _extract_thinking_content(content)

    assert blocks == []
    assert cleaned == content


def test_extract_thinking_content_interleaved_signed_block():
    """A signed block after text is still real thinking (interleaved)."""
    from gptme.llm.llm_anthropic import _extract_thinking_content

    sig = "laterSig=="
    content = (
        "First answer.\n"
        f"<think>\nmore reasoning\n<!-- think-sig: {sig} -->\n</think>\n"
        "Second answer with literal <think>x</think>."
    )

    blocks, cleaned = _extract_thinking_content(content)

    assert blocks == [("more reasoning", sig)]
    assert "think-sig" not in cleaned
    assert "First answer." in cleaned
    assert "literal <think>x</think>." in cleaned


def test_handle_tools_keeps_tool_use_with_literal_think_argument():
    """The tool_use survives when its argument contains a literal think tag."""
    from gptme.llm.llm_anthropic import _handle_tools
    from gptme.tools import init_tools

    init_tools()

    tool_call = '@shell(call-1): {"command": "printf \'<think>keep</think>\'"}'
    result = list(
        _handle_tools([{"role": "assistant", "content": f"Ok.\n{tool_call}"}])
    )

    content = result[0]["content"]
    tool_uses = [b for b in content if b.get("type") == "tool_use"]
    assert len(tool_uses) == 1
    assert "<think>keep</think>" in str(tool_uses[0]["input"])


@pytest.mark.parametrize("tag", ["think", "thinking"])
@pytest.mark.parametrize("prefix", ["", "Wrap it in <think> tags.\n"])
def test_handle_tools_literal_opener_before_signed_thinking(
    tag: str, prefix: str
) -> None:
    """An unmatched literal cannot consume a later signed block or its tool pair."""
    import json

    from gptme.llm.llm_anthropic import _extract_thinking_content, _handle_tools
    from gptme.tools import init_tools

    init_tools()
    command = f"printf '<{tag}>'"
    tool_call = f"@shell(call-1): {json.dumps({'command': command})}"
    literal = prefix + tool_call
    signed = f"<{tag}>\nmore reasoning\n<!-- think-sig: laterSig== -->\n</{tag}>"
    content = f"{literal}\n{signed}\nDone."

    assert _extract_thinking_content(content) == (
        [("more reasoning", "laterSig==")],
        f"{literal}\nDone.",
    )
    result = list(
        _handle_tools(
            [
                {"role": "assistant", "content": content},
                {"role": "user", "call_id": "call-1", "content": "ok"},
            ]
        )
    )
    uses = [part for part in result[0]["content"] if part["type"] == "tool_use"]
    assert len(uses) == 1
    assert uses[0]["input"] == {"command": command}
    assert uses[0]["id"] == result[1]["content"][0]["tool_use_id"] == "call-1"
    assert result[0]["content"][0] == {
        "type": "thinking",
        "thinking": "more reasoning",
        "signature": "laterSig==",
    }


@pytest.mark.parametrize("tag", ["think", "thinking"])
def test_extract_thinking_content_unmatched_prose_opener(tag: str) -> None:
    from gptme.llm.llm_anthropic import _extract_thinking_content

    literal = f"Wrap it in <{tag}> tags."
    content = (
        f"{literal}\n<{tag}>\nreasoning\n<!-- think-sig: sig -->\n</{tag}>\nAnswer."
    )
    assert _extract_thinking_content(content) == (
        [("reasoning", "sig")],
        f"{literal}\nAnswer.",
    )


@pytest.mark.parametrize("multiline", [False, True])
def test_extract_thinking_content_signed_literal_in_tool(multiline: bool) -> None:
    """Even a signature-looking comment inside JSON is tool data, not thinking."""
    import json

    from gptme.llm.llm_anthropic import _extract_thinking_content

    argument = "<think>\nliteral\n<!-- think-sig: not-a-signature -->\n</think>"
    arguments = json.dumps({"content": argument}, indent=2 if multiline else None)
    tool_call = f"@save(call-1): {arguments}"
    content = (
        f"{tool_call}\n"
        "<think>\nreal reasoning\n<!-- think-sig: realSig -->\n</think>\nDone."
    )
    assert _extract_thinking_content(content) == (
        [("real reasoning", "realSig")],
        f"{tool_call}\nDone.",
    )


@pytest.mark.parametrize("tag", ["think", "thinking"])
@pytest.mark.parametrize(
    "reasoning",
    [
        'Consider this call:\n@shell(quoted): {"command": "echo example"}\nDo not run it.',
        "The user wants <think> tags preserved.",
        "The user wants <thinking> tags preserved.",
        "Keep the literal <think>x</think> and <thinking>y</thinking>.",
        "  reasoning with significant whitespace\n\n",
    ],
)
@pytest.mark.parametrize("prefix", ["", "An interleaved answer.\n"])
@pytest.mark.parametrize("length_framed", [False, True])
def test_handle_tools_signed_thinking_keeps_quoted_content(
    tag: str, reasoning: str, prefix: str, length_framed: bool
) -> None:
    """Replay the provider's exact signed text, not tags/calls quoted inside it."""
    from gptme.llm.llm_anthropic import (
        _extract_thinking_content,
        _handle_tools,
        _thinking_footer,
    )
    from gptme.tools import init_tools

    init_tools()
    if length_framed:
        reasoning += "\nExample:\n<think>\nquoted\n</think>\nContinue"
        reasoning += f"\n<think>\nx\n{_thinking_footer('inner', 'x')}\n</think>"
    tool_call = '@shell(real-call): {"command": "echo real"}'
    footer = (
        _thinking_footer("signed==", reasoning)
        if length_framed
        else "<!-- think-sig: signed== -->"
    )
    content = f"{prefix}<{tag}>\n{reasoning}\n{footer}\n</{tag}>\n{tool_call}"
    assert _extract_thinking_content(content) == (
        [(reasoning, "signed==")],
        f"{prefix}{tool_call}",
    )
    result = list(
        _handle_tools(
            [
                {"role": "assistant", "content": content},
                {"role": "user", "call_id": "real-call", "content": "real"},
            ]
        )
    )
    assert result[0]["content"][0] == {
        "type": "thinking",
        "thinking": reasoning,
        "signature": "signed==",
    }
    uses = [part for part in result[0]["content"] if part["type"] == "tool_use"]
    assert len(uses) == 1
    assert uses[0]["input"] == {"command": "echo real"}
    assert uses[0]["id"] == result[1]["content"][0]["tool_use_id"] == "real-call"


def test_extract_thinking_content_unsigned_before_signed() -> None:
    """A legacy unsigned block must not absorb the following signed block."""
    from gptme.llm.llm_anthropic import _extract_thinking_content

    content = (
        "<think>\nlegacy\n</think>\nAnswer.\n"
        "<think>\nsigned\n<!-- think-sig: sig -->\n</think>"
    )
    assert _extract_thinking_content(content) == (
        [("legacy", ""), ("signed", "sig")],
        "Answer.",
    )


@pytest.mark.parametrize("tag", ["think", "thinking"])
@pytest.mark.parametrize(
    "reasoning",
    [
        "Use <{tag}> as a marker, closed by </{tag}> later.",
        'Consider this:\n@shell(quoted): {{"command": "echo example"}}',
    ],
)
def test_handle_tools_unsigned_reasoning_mentioning_tags(
    tag: str, reasoning: str
) -> None:
    """History from another provider keeps leading reasoning out of the answer."""
    from gptme.llm.llm_anthropic import _handle_tools
    from gptme.tools import init_tools

    init_tools()
    reasoning = reasoning.format(tag=tag)
    tool_call = '@shell(call-1): {"command": "echo real"}'
    content = f"<{tag}>\n{reasoning}\n</{tag}>\n\nAnswer.\n{tool_call}"

    result = list(_handle_tools([{"role": "assistant", "content": content}]))

    parts = result[0]["content"]
    assert [part["type"] for part in parts] == ["text", "tool_use"]
    assert parts[0]["text"].strip() == "Answer."
    assert parts[1]["id"] == "call-1"


@pytest.mark.parametrize("tag", ["think", "thinking"])
@pytest.mark.parametrize("separator", [" tags wrap reasoning.", "\nplan"])
def test_extract_thinking_content_leading_opener_closed_in_tool_call(
    tag: str, separator: str
) -> None:
    """A closing tag inside tool JSON cannot close a leading literal opener."""
    from gptme.llm.llm_anthropic import _extract_thinking_content

    content = (
        f"<{tag}>{separator} Check:\n"
        f'@shell(call-1): {{"command": "grep -c \'</{tag}>\' log"}}'
    )

    assert _extract_thinking_content(content) == ([], content)


@pytest.mark.parametrize("tag", ["think", "thinking"])
@pytest.mark.parametrize("opener_close", ["plan</{tag}>", "plan\n</{tag}>"])
@pytest.mark.parametrize(
    "later_line", ["</{tag}> is the closing tag.", "</{tag}>", "Close with </{tag}>"]
)
def test_handle_tools_later_closing_tag_keeps_tool_pair(
    tag: str, opener_close: str, later_line: str
) -> None:
    """Leading reasoning ends at its own closer, not at one after a tool call."""
    from gptme.llm.llm_anthropic import _handle_tools
    from gptme.tools import init_tools

    init_tools()
    tool_call = '@shell(call-1): {"command": "echo real"}'
    content = (
        f"<{tag}>\n{opener_close.format(tag=tag)}\n{tool_call}\n"
        f"{later_line.format(tag=tag)}"
    )

    result = list(
        _handle_tools(
            [
                {"role": "assistant", "content": content},
                {"role": "user", "call_id": "call-1", "content": "real"},
            ]
        )
    )

    uses = [part for part in result[0]["content"] if part["type"] == "tool_use"]
    assert len(uses) == 1
    assert uses[0]["id"] == result[1]["content"][0]["tool_use_id"] == "call-1"


def test_extract_thinking_content_legacy_quoted_signature_comment() -> None:
    """Without a length, a quoted comment drops the block instead of mis-signing it."""
    from gptme.llm.llm_anthropic import _extract_thinking_content

    reasoning = "Logs store <!-- think-sig: example --> comments."
    content = f"<think>\n{reasoning}\n<!-- think-sig: real -->\n</think>\nAnswer."

    blocks, cleaned = _extract_thinking_content(content)

    assert [signature for _, signature in blocks] == [""]
    assert cleaned == "Answer."


def test_extract_thinking_content_many_literal_blocks() -> None:
    from gptme.llm.llm_anthropic import _extract_thinking_content

    literal = "Example: " + "<think>literal</think> " * 10_000
    content = literal + "<think>\nreasoning\n<!-- think-sig: sig -->\n</think>"
    assert _extract_thinking_content(content) == (
        [("reasoning", "sig")],
        literal.strip(),
    )


@pytest.mark.parametrize("tag", ["think", "thinking"])
@pytest.mark.parametrize("example_opener", ["<{tag}>\n", "Write <{tag}>\n"])
@pytest.mark.parametrize("later_framed", [False, True])
@pytest.mark.parametrize("gap", ["\nThen: ", "\n", ""])
def test_extract_thinking_content_example_comment_before_call(
    tag: str, example_opener: str, later_framed: bool, gap: str
) -> None:
    """A quoted signature comment must not borrow a later block's closing tag."""
    from gptme.llm.llm_anthropic import _extract_thinking_content, _thinking_footer

    prose = (
        example_opener.format(tag=tag)
        + "<!-- think-sig: example -->\n"
        + '@shell(real-call): {"command": "echo real"}'
        + gap
    )
    footer = (
        _thinking_footer("realSig", "reasoning")
        if later_framed
        else "<!-- think-sig: realSig -->"
    )
    signed = f"<{tag}>\nreasoning\n{footer}\n</{tag}>"

    # Streamed history can open the later block directly after the call's JSON.
    assert _extract_thinking_content(prose + signed) == (
        [("reasoning", "realSig")],
        prose.strip(),
    )


@pytest.mark.parametrize("chars", [3, 999])
def test_extract_thinking_content_stale_length_keeps_signature_clean(
    chars: int,
) -> None:
    """An edited block falls back to delimiters without corrupting the signature."""
    from gptme.llm.llm_anthropic import _extract_thinking_content

    content = (
        "<think>\nedited reasoning\n<!-- think-sig: sig== -->\n"
        f"<!-- think-sig: chars={chars} crc32=00000000 -->\n</think>\nDone."
    )

    assert _extract_thinking_content(content) == (
        [("edited reasoning", "sig==")],
        "Done.",
    )


@pytest.mark.parametrize("opener", ["<think>\n", "Write <think>\n"])
def test_handle_tools_stale_length_aimed_at_earlier_opener(opener: str) -> None:
    """A stale length that lands on an earlier opener must not swallow a call."""
    from gptme.llm.llm_anthropic import _handle_tools, _thinking_footer
    from gptme.tools import init_tools

    init_tools()
    head = f'{opener}first\n</think>\n@shell(call-1): {{"command": "echo real"}}\n'
    signed = "<think>\nedited"
    # The length reaches back to just after the first opener.
    stale = len(head + signed) - len(opener)
    footer = _thinking_footer("sig==", "x" * stale)
    content = f"{head}{signed}\n{footer}\n</think>"

    result = list(
        _handle_tools(
            [
                {"role": "assistant", "content": content},
                {"role": "user", "call_id": "call-1", "content": "real"},
            ]
        )
    )

    parts = result[0]["content"]
    assert [p["id"] for p in parts if p["type"] == "tool_use"] == ["call-1"]
    assert [p["thinking"] for p in parts if p["type"] == "thinking"] == ["edited"]


@pytest.mark.parametrize("tag", ["think", "thinking"])
@pytest.mark.parametrize("opener_close", ["plan</{tag}>", "plan\n</{tag}>"])
@pytest.mark.parametrize(
    "later_line", ["</{tag}>", "Close with </{tag}>", "Close with </{tag}>\nDone."]
)
def test_handle_tools_mid_line_closer_keeps_tool_pair(
    tag: str, opener_close: str, later_line: str
) -> None:
    """Text after the closer on its line must not push the block past a call."""
    from gptme.llm.llm_anthropic import _handle_tools
    from gptme.tools import init_tools

    init_tools()
    tool_call = '@shell(call-1): {"command": "echo real"}'
    content = (
        f"<{tag}>\n{opener_close.format(tag=tag)}Answer.\n{tool_call}\n"
        f"{later_line.format(tag=tag)}"
    )

    result = list(
        _handle_tools(
            [
                {"role": "assistant", "content": content},
                {"role": "user", "call_id": "call-1", "content": "real"},
            ]
        )
    )

    parts = result[0]["content"]
    assert parts[0]["type"] == "text"
    assert parts[0]["text"].startswith("Answer.")
    uses = [part for part in parts if part["type"] == "tool_use"]
    assert len(uses) == 1
    assert uses[0]["id"] == result[1]["content"][0]["tool_use_id"] == "call-1"


@pytest.mark.parametrize("tag", ["think", "thinking"])
@pytest.mark.parametrize("example", ['{"command": ', '{"command": "echo'])
def test_handle_tools_mention_then_unfinished_call(tag: str, example: str) -> None:
    """An unfinished example stays in the reasoning, so it cannot hide a call."""
    from gptme.llm.llm_anthropic import _handle_tools
    from gptme.tools import init_tools

    init_tools()
    content = (
        f"<{tag}>\nClose with </{tag}> later.\n@shell(quoted): {example}\n"
        f'</{tag}>\n\nAnswer.\n@shell(call-1): {{"command": "echo real"}}'
    )

    result = list(_handle_tools([{"role": "assistant", "content": content}]))

    parts = result[0]["content"]
    assert [part["type"] for part in parts] == ["text", "tool_use"]
    assert parts[0]["text"].strip() == "Answer."
    assert parts[1]["id"] == "call-1"


@pytest.mark.parametrize("tag", ["think", "thinking"])
def test_extract_thinking_content_mention_then_quoted_call(tag: str) -> None:
    """Known limit: a mentioned closer before a quoted call ends the reasoning.

    It cannot be told apart from a real mid-line closer followed by a real call.
    """
    from gptme.llm.llm_anthropic import _extract_thinking_content

    quoted = '@shell(quoted): {"command": "echo example"}'
    content = f"<{tag}>\nClose with </{tag}> later.\n{quoted}\n</{tag}>\n\nAnswer."

    assert _extract_thinking_content(content) == (
        [("Close with", "")],
        f"later.\n{quoted}\n</{tag}>\n\nAnswer.",
    )


@pytest.mark.parametrize(
    "literal",
    ["<think>literal</think> ", "Use <think> tags. "],
)
def test_extract_thinking_content_searches_tool_calls_once(
    literal: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Literal tags must not each rescan the rest of the reply for a tool call."""
    from gptme.llm import llm_anthropic

    spy = Mock(wraps=llm_anthropic.toolcall_re)
    monkeypatch.setattr(llm_anthropic, "toolcall_re", spy)
    content = "Example: " + literal * 100

    assert llm_anthropic._extract_thinking_content(content) == ([], content.strip())
    assert spy.search.call_count == 1


def test_handle_tools_thinking_with_signature():
    """_handle_tools must include thinking block with signature when available."""
    from gptme.llm.llm_anthropic import _handle_tools
    from gptme.tools import init_tools

    init_tools()

    # Use a tool-format tool call so _handle_tools converts content to a list.
    sig = "testSignature=="
    tool_call = '@save(call-1): {"path": "hello.py", "content": "print()"}'
    messages = [
        {
            "role": "assistant",
            "content": f"<think>\nI think...\n<!-- think-sig: {sig} -->\n</think>\n{tool_call}",
        }
    ]

    result = list(_handle_tools(messages))
    assert len(result) == 1
    content = result[0]["content"]
    assert isinstance(content, list)

    thinking_blocks = [b for b in content if b.get("type") == "thinking"]
    assert len(thinking_blocks) == 1
    assert thinking_blocks[0]["thinking"] == "I think..."
    assert thinking_blocks[0]["signature"] == sig


def test_handle_tools_thinking_without_signature_skipped():
    """_handle_tools must skip thinking blocks that lack a signature."""
    from gptme.llm.llm_anthropic import _handle_tools
    from gptme.tools import init_tools

    init_tools()

    tool_call = '@save(call-1): {"path": "hello.py", "content": "print()"}'
    messages = [
        {
            "role": "assistant",
            "content": f"<think>\nI think...\n</think>\n{tool_call}",
        }
    ]

    result = list(_handle_tools(messages))
    assert len(result) == 1
    content = result[0]["content"]
    assert isinstance(content, list)

    thinking_blocks = [b for b in content if b.get("type") == "thinking"]
    assert len(thinking_blocks) == 0
    # Tool use must still be present
    tool_blocks = [b for b in content if b.get("type") == "tool_use"]
    assert len(tool_blocks) >= 1


# --- break_on_tooluse model-dependent default tests ---


class TestBreakOnTooluseDefault:
    """Test that reply() sets break_on_tooluse based on model capabilities.

    PR #1724 made break_on_tooluse model-dependent: models that support
    parallel tool calls (e.g. Sonnet 4.6+) default to False (don't break),
    while others default to True (break after each tool block).
    GPTME_BREAK_ON_TOOLUSE env var overrides the default.
    """

    @staticmethod
    def _capture_break_on_tooluse(monkeypatch):
        """Set up mocks to capture the break_on_tooluse value passed to _reply_stream."""
        from gptme.message import Message

        captured: dict[str, Any] = {}

        def fake_reply_stream(messages, model, tools, break_on_tooluse=None, **kwargs):
            captured["break_on_tooluse"] = break_on_tooluse
            return Message("assistant", "ok")

        monkeypatch.setattr("gptme.llm._reply_stream", fake_reply_stream)
        monkeypatch.setattr("gptme.llm.init_llm", lambda *a, **kw: None)
        # Suppress hooks that try to access workspace state
        monkeypatch.setattr("gptme.hooks.trigger_hook", lambda *a, **kw: iter([]))
        return captured

    def test_parallel_model_defaults_break_off(self, monkeypatch):
        """Models supporting parallel tool calls should default break_on_tooluse=False."""
        from gptme.llm import reply
        from gptme.message import Message

        captured = self._capture_break_on_tooluse(monkeypatch)
        # Remove env var to test model-dependent default
        monkeypatch.delenv("GPTME_BREAK_ON_TOOLUSE", raising=False)

        reply(
            [Message("user", "hi")],
            model="anthropic/claude-sonnet-4-6",
            stream=True,
        )
        assert captured["break_on_tooluse"] is False

    def test_non_parallel_model_defaults_break_on(self, monkeypatch):
        """Models NOT supporting parallel tool calls should default break_on_tooluse=True."""
        from gptme.llm import reply
        from gptme.message import Message

        captured = self._capture_break_on_tooluse(monkeypatch)
        monkeypatch.delenv("GPTME_BREAK_ON_TOOLUSE", raising=False)

        reply(
            [Message("user", "hi")],
            model="anthropic/claude-haiku-4-5-20251001",
            stream=True,
        )
        assert captured["break_on_tooluse"] is True

    def test_env_var_overrides_parallel_model(self, monkeypatch):
        """GPTME_BREAK_ON_TOOLUSE=1 should force break_on_tooluse=True even for parallel-capable models."""
        from gptme.llm import reply
        from gptme.message import Message

        captured = self._capture_break_on_tooluse(monkeypatch)
        monkeypatch.setenv("GPTME_BREAK_ON_TOOLUSE", "1")

        reply(
            [Message("user", "hi")],
            model="anthropic/claude-sonnet-4-6",
            stream=True,
        )
        assert captured["break_on_tooluse"] is True

    def test_env_var_overrides_non_parallel_model(self, monkeypatch):
        """GPTME_BREAK_ON_TOOLUSE=0 should force break_on_tooluse=False even for non-parallel models."""
        from gptme.llm import reply
        from gptme.message import Message

        captured = self._capture_break_on_tooluse(monkeypatch)
        monkeypatch.setenv("GPTME_BREAK_ON_TOOLUSE", "0")

        reply(
            [Message("user", "hi")],
            model="anthropic/claude-haiku-4-5-20251001",
            stream=True,
        )
        assert captured["break_on_tooluse"] is False

    def test_openai_parallel_model_defaults_break_off(self, monkeypatch):
        """Cross-provider check: OpenAI models with parallel support also default to False."""
        from gptme.llm import reply
        from gptme.message import Message

        captured = self._capture_break_on_tooluse(monkeypatch)
        monkeypatch.delenv("GPTME_BREAK_ON_TOOLUSE", raising=False)

        reply(
            [Message("user", "hi")],
            model="openai/gpt-4o",
            stream=True,
        )
        assert captured["break_on_tooluse"] is False

    def test_old_claude_model_defaults_break_on(self, monkeypatch):
        """Older Claude 3.5 models without parallel support should default to True."""
        from gptme.llm import reply
        from gptme.message import Message

        captured = self._capture_break_on_tooluse(monkeypatch)
        monkeypatch.delenv("GPTME_BREAK_ON_TOOLUSE", raising=False)

        reply(
            [Message("user", "hi")],
            model="anthropic/claude-3-5-sonnet-20241022",
            stream=True,
        )
        assert captured["break_on_tooluse"] is True


class TestMaxTokensEnvOverride:
    def test_chat_complete_uses_env_override(self, monkeypatch):
        from gptme.llm import _chat_complete
        from gptme.message import Message

        captured: dict[str, Any] = {}

        def fake_chat(
            messages,
            model,
            tools,
            output_schema=None,
            max_tokens=None,
            temperature=None,
            top_p=None,
            *,
            max_tokens_explicit=False,
        ):
            captured["max_tokens"] = max_tokens
            captured["max_tokens_explicit"] = max_tokens_explicit
            return "ok", {"model": model}

        monkeypatch.setenv("GPTME_MAX_TOKENS", "8192")
        monkeypatch.setattr("gptme.llm.llm_openai.chat", fake_chat)

        response, metadata = _chat_complete(
            [Message("user", "hi")],
            "openrouter/anthropic/claude-haiku-4-5",
            None,
        )

        assert response == "ok"
        assert metadata == {"model": "openrouter/anthropic/claude-haiku-4-5"}
        assert captured["max_tokens"] == 8192
        assert captured["max_tokens_explicit"] is True

    def test_chat_complete_prefers_explicit_max_tokens(self, monkeypatch):
        from gptme.llm import _chat_complete
        from gptme.message import Message

        captured: dict[str, Any] = {}

        def fake_chat(
            messages,
            model,
            tools,
            output_schema=None,
            max_tokens=None,
            temperature=None,
            top_p=None,
            *,
            max_tokens_explicit=False,
        ):
            captured["max_tokens"] = max_tokens
            captured["max_tokens_explicit"] = max_tokens_explicit
            return "ok", {"model": model}

        monkeypatch.setenv("GPTME_MAX_TOKENS", "8192")
        monkeypatch.setattr("gptme.llm.llm_openai.chat", fake_chat)

        _chat_complete(
            [Message("user", "hi")],
            "openrouter/anthropic/claude-haiku-4-5",
            None,
            max_tokens=2048,
        )

        assert captured["max_tokens"] == 2048
        assert captured["max_tokens_explicit"] is True

    def test_chat_complete_ignores_env_override_for_openai(self, monkeypatch):
        from gptme.llm import _chat_complete
        from gptme.message import Message

        captured: dict[str, Any] = {}

        def fake_chat(
            messages,
            model,
            tools,
            output_schema=None,
            max_tokens=None,
            temperature=None,
            top_p=None,
            *,
            max_tokens_explicit=False,
        ):
            captured["max_tokens"] = max_tokens
            captured["max_tokens_explicit"] = max_tokens_explicit
            return "ok", {"model": model}

        monkeypatch.setenv("GPTME_MAX_TOKENS", "8192")
        monkeypatch.setattr("gptme.llm.llm_openai.chat", fake_chat)

        _chat_complete(
            [Message("user", "hi")],
            "openai/gpt-4o-mini",
            None,
        )

        assert captured["max_tokens"] is None
        assert captured["max_tokens_explicit"] is False

    def test_stream_uses_env_override(self, monkeypatch):
        from gptme.llm import _stream
        from gptme.message import Message

        captured: dict[str, Any] = {}

        def fake_stream(
            messages,
            model,
            tools,
            output_schema=None,
            max_tokens=None,
            temperature=None,
            top_p=None,
            *,
            max_tokens_explicit=False,
        ):
            captured["max_tokens"] = max_tokens
            captured["max_tokens_explicit"] = max_tokens_explicit
            if False:
                yield ""
            return {"model": model}

        monkeypatch.setenv("GPTME_MAX_TOKENS", "4096")
        monkeypatch.setattr("gptme.llm.llm_openai.stream", fake_stream)

        wrapper = _stream(
            [Message("user", "hi")],
            "openrouter/anthropic/claude-haiku-4-5",
            None,
        )

        assert list(wrapper) == []
        assert wrapper.metadata == {"model": "openrouter/anthropic/claude-haiku-4-5"}
        assert captured["max_tokens"] == 4096
        assert captured["max_tokens_explicit"] is True

    def test_stream_ignores_env_override_for_openai(self, monkeypatch):
        from gptme.llm import _stream
        from gptme.message import Message

        captured: dict[str, Any] = {}

        def fake_stream(
            messages,
            model,
            tools,
            output_schema=None,
            max_tokens=None,
            temperature=None,
            top_p=None,
            *,
            max_tokens_explicit=False,
        ):
            captured["max_tokens"] = max_tokens
            captured["max_tokens_explicit"] = max_tokens_explicit
            if False:
                yield ""
            return {"model": model}

        monkeypatch.setenv("GPTME_MAX_TOKENS", "4096")
        monkeypatch.setattr("gptme.llm.llm_openai.stream", fake_stream)

        wrapper = _stream(
            [Message("user", "hi")],
            "openai/gpt-4o-mini",
            None,
        )

        assert list(wrapper) == []
        assert wrapper.metadata == {"model": "openai/gpt-4o-mini"}
        assert captured["max_tokens"] is None
        assert captured["max_tokens_explicit"] is False


def _run_reply_stream(monkeypatch, chunks, **kwargs):
    from gptme.llm import _reply_stream, _StreamWithMetadata
    from gptme.message import Message
    from gptme.tools import init_tools

    def _gen():
        yield from chunks

    init_tools(["shell"])
    monkeypatch.setattr(
        "gptme.llm._stream",
        lambda *args, **kw: _StreamWithMetadata(_gen(), "test/model"),
    )
    return _reply_stream(
        messages=[Message("user", "hi")],
        model="test/model",
        tools=None,
        break_on_tooluse=False,
        **kwargs,
    )


def test_reply_stream_keeps_ran_command_inside_thinking(monkeypatch):
    """A quoted 'Ran command:' in reasoning must not cut the real answer (#6522)."""
    chunks = [
        "<think>\nRan command: `pytest`\nthe tests passed earlier\n</think>\n",
        "```shell\npytest\n```\n",
    ]
    result = _run_reply_stream(monkeypatch, chunks)
    assert result.content == "".join(chunks)


def test_reply_stream_final_line_ran_command_is_not_emitted(monkeypatch):
    """A last 'Ran command:' line without a newline never reaches callers (#6522)."""
    collected: list[str] = []
    result = _run_reply_stream(
        monkeypatch,
        ["```shell\necho hi\n```\n", "Ran command: `echo hi`"],
        on_token=collected.append,
    )
    assert result.content == "```shell\necho hi\n```\n"
    assert "Ran command" not in "".join(collected)


def test_reply_stream_only_ran_command_is_empty_stream_error(monkeypatch):
    """A reply that is only invented result framing is an empty reply (#6522)."""
    from gptme.llm import EmptyStreamError

    with pytest.raises(EmptyStreamError):
        _run_reply_stream(monkeypatch, ["Ran command: `echo hi`"])


def test_reply_stream_json_mode_keeps_ran_command(monkeypatch):
    """JSON output mode never rewrites the payload, streamed or not (#6522).

    The non-streaming path skips the invented-result stripping in JSON mode so a
    structured payload is not mutated; the streamed path has to agree.
    """
    from gptme.message import get_output_format, set_output_format

    chunks = ["```shell\necho hi\n```\n", "Ran command: `echo hi`\n"]
    saved = get_output_format()
    try:
        set_output_format("json")
        result = _run_reply_stream(monkeypatch, chunks)
    finally:
        set_output_format(saved)

    assert result.content == "".join(chunks)


def test_reply_stream_ambiguous_ran_command_is_held_then_dropped(monkeypatch):
    """A bare fence then 'Ran command:' that no later fence confirms is cut
    before callbacks see it, matching the returned message (#6522)."""
    collected: list[str] = []
    result = _run_reply_stream(
        monkeypatch,
        ["```save notes.md\nSteps:\n```\n", "Ran command: `ls`\n", "ok\n"],
        on_token=collected.append,
    )
    assert result.content == "```save notes.md\nSteps:\n```\n"
    assert "".join(collected) == result.content


def test_reply_stream_ambiguous_ran_command_released_when_confirmed(monkeypatch):
    """A later fence confirms the bare fence opened an example: held lines are
    delivered in order and the reply is kept whole (#6522)."""
    chunks = [
        "```save notes.md\nSteps:\n```\n",
        "Ran command: `ls`\n",
        "```\nDone\n```\n",
    ]
    collected: list[str] = []
    result = _run_reply_stream(monkeypatch, chunks, on_token=collected.append)
    assert result.content == "".join(chunks)
    assert "".join(collected) == result.content


def test_reply_stream_held_ran_command_never_leaks_on_fence_flip(monkeypatch):
    """A held result line is not released when a later unclosed tagged block
    flips the full-text verdict back to "inside the save" (#6522).

    The streaming reading keeps the bare fence open, so the line is held; the
    full-text reading then sees the unclosed ```text block and stops cutting,
    which used to flush the invented line to callbacks before end-of-stream
    cleanup dropped it from the message.
    """
    chunks = [
        "```save notes.md\nSteps:\n```\n",
        "Ran command: `ls`\n",
        "```text\nout\n```\n",
    ]
    collected: list[str] = []
    result = _run_reply_stream(monkeypatch, chunks, on_token=collected.append)
    assert result.content == "```save notes.md\nSteps:\n```\n"
    assert "Ran command:" not in "".join(collected)
    assert "".join(collected) == result.content


def test_reply_non_streaming_strips_ran_command(monkeypatch):
    """stream=False replies get the same stripping as streamed ones (#6522)."""
    from gptme.llm import _reply_after_hooks
    from gptme.message import Message

    monkeypatch.setattr("gptme.llm.init_llm", lambda *a, **k: None)
    monkeypatch.setattr(
        "gptme.llm._chat_complete",
        lambda *a, **k: (
            "```shell\nls\n```\nRan command: `ls`\nfoo\nAll tests passed\n",
            {},
        ),
    )
    result = _reply_after_hooks(
        [Message("user", "hi")],
        "openai/gpt-4o-mini",
        False,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
    )
    assert result.content == "```shell\nls\n```"


def test_reply_non_streaming_only_ran_command_is_empty_error(monkeypatch):
    """A non-streamed reply that is only invented results is an empty reply (#6522)."""
    from gptme.llm import EmptyStreamError, _reply_after_hooks
    from gptme.message import Message

    monkeypatch.setattr("gptme.llm.init_llm", lambda *a, **k: None)
    monkeypatch.setattr(
        "gptme.llm._chat_complete",
        lambda *a, **k: ("Ran command: `ls`\nfoo\n", {}),
    )
    with pytest.raises(EmptyStreamError):
        _reply_after_hooks(
            [Message("user", "hi")],
            "openai/gpt-4o-mini",
            False,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
        )


def test_strip_hallucinated_results_skips_xml_tool_format(monkeypatch):
    """XML tool calls keep a 'Ran command:' body line: not fences (#6522)."""
    from gptme._codeblock_fences import strip_hallucinated_tool_results

    monkeypatch.setattr("gptme.tools.get_tool_format", lambda: "xml")
    text = '<tool-use>\n<save path="a.md">\nRan command: ls\n</save>\n</tool-use>\n'
    assert strip_hallucinated_tool_results(text) == text
