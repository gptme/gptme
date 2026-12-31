"""
Tests for auto-compacting functionality that handles conversations with massive tool results.
"""

import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from threading import Barrier
from types import SimpleNamespace
from typing import TYPE_CHECKING

import pytest

from gptme.hooks import StopPropagation
from gptme.llm.models import get_default_model, get_model
from gptme.message import Message, len_tokens
from gptme.tools.autocompact import (
    _get_compacted_name,
    auto_compact_log,
    should_auto_compact,
)
from gptme.util.output_storage import create_tool_result_summary

if TYPE_CHECKING:
    from _collections_abc import dict_items


def _message_outputs(items: list[Message | StopPropagation]) -> list[Message]:
    assert all(isinstance(item, Message) for item in items)
    return [item for item in items if isinstance(item, Message)]


def create_test_conversation():
    """Create a test conversation with a massive tool result that works with any model."""
    # Create content that will definitely trigger auto-compacting
    model = get_default_model() or get_model("gpt-4")
    target_tokens = int(0.85 * model.context)  # 85% of context limit

    # Create a very large tool output with varied content that tokenizes to target_tokens
    # Use varied text so it doesn't compress well during tokenization
    words = [
        f"file_{i}.txt" for i in range(target_tokens // 2)
    ]  # ~2 tokens per filename
    repeated_content = "\n".join(words)
    tool_output = f"Ran command: `find /usr -type f`\n{repeated_content}"

    return [
        Message(
            "user", "Please run a command to list files", datetime.now(tz=timezone.utc)
        ),
        Message(
            "assistant",
            "I'll run the ls command for you.\n```shell\nfind /usr -type f\n```",
            datetime.now(tz=timezone.utc),
        ),
        Message("system", tool_output, datetime.now(tz=timezone.utc)),
    ]


def test_should_auto_compact_with_massive_tool_result():
    """Test that should_auto_compact correctly identifies conversations needing auto-compacting."""
    messages = create_test_conversation()

    # Should trigger auto-compacting due to massive tool result + being close to limit
    assert should_auto_compact(messages) == "rule_based"


def test_should_auto_compact_with_small_messages():
    """Test that should_auto_compact doesn't trigger for small conversations."""
    small_messages = [
        Message("user", "Hello", datetime.now(tz=timezone.utc)),
        Message("assistant", "Hi there!", datetime.now(tz=timezone.utc)),
        Message(
            "system", "Command executed successfully.", datetime.now(tz=timezone.utc)
        ),
    ]

    # Should not trigger auto-compacting
    assert should_auto_compact(small_messages) == "none"


def test_auto_compact_log_reduces_massive_tool_result():
    """Test that auto_compact_log properly reduces massive tool results."""
    messages = create_test_conversation()

    # Get original sizes
    original_msg = messages[2]  # The massive tool result
    model = get_default_model() or get_model("gpt-4")
    original_tokens = len_tokens(original_msg.content, model.model)
    original_chars = len(original_msg.content)

    # Verify we have a massive message to start with
    assert original_tokens > 2000, "Test message should be massive (>2000 tokens)"
    assert original_chars > 20000, "Test message should be massive (>20k chars)"

    # Apply auto-compacting
    compacted_messages = list(auto_compact_log(messages))

    # Verify structure is preserved
    assert len(compacted_messages) == 3, "Should preserve message count"
    assert compacted_messages[0].role == "user"
    assert compacted_messages[1].role == "assistant"
    assert compacted_messages[2].role == "system"

    # Verify the massive tool result was compacted
    compacted_msg = compacted_messages[2]
    compacted_tokens = len_tokens(compacted_msg.content, model.model)
    compacted_chars = len(compacted_msg.content)

    # Should be dramatically smaller
    assert compacted_chars < original_chars * 0.1, "Should reduce size by >90%"
    assert compacted_tokens < 200, "Compacted message should be under 200 tokens"

    # Should contain summary information
    assert "[Large tool output removed" in compacted_msg.content
    assert "tokens]" in compacted_msg.content
    assert "find /usr -type f" in compacted_msg.content


def test_create_tool_result_summary():
    """Test the create_tool_result_summary helper function."""
    from datetime import datetime

    from gptme.message import Message

    content = "Ran command: `ls -la`\n/usr/bin/file1.txt\n/usr/bin/file2.txt\n..."
    tokens = 1000
    msg = Message("system", content, timestamp=datetime.now(tz=timezone.utc))

    summary = create_tool_result_summary(msg.content, tokens, None, "autocompact")

    # Should contain key information
    assert "1000 tokens" in summary
    assert "Ran command: `ls -la`" in summary


def test_create_tool_result_summary_with_error():
    """Test summary generation for failed tool execution."""
    from datetime import datetime

    from gptme.message import Message

    content = (
        "Ran command: `invalid_command`\nError: command not found\nFailed to execute"
    )
    tokens = 500
    msg = Message("system", content, timestamp=datetime.now(tz=timezone.utc))

    summary = create_tool_result_summary(msg.content, tokens, None, "autocompact")

    # Should detect failure
    assert "500 tokens" in summary
    assert "Ran command: `invalid_command`" in summary


def test_auto_compact_preserves_small_messages():
    """Test that auto-compacting preserves small messages unchanged."""
    small_messages = [
        Message("user", "Hello", datetime.now(tz=timezone.utc)),
        Message("assistant", "Hi there!", datetime.now(tz=timezone.utc)),
        Message(
            "system", "Command executed successfully.", datetime.now(tz=timezone.utc)
        ),
    ]

    compacted = list(auto_compact_log(small_messages))

    # Should be unchanged
    assert len(compacted) == len(small_messages)
    for original, compacted_msg in zip(small_messages, compacted):
        assert original.content == compacted_msg.content
        assert original.role == compacted_msg.role


def test_auto_compact_preserves_pinned_messages():
    """Test that pinned messages are never compacted."""
    messages = create_test_conversation()
    # Make the massive message pinned
    messages[2] = messages[2].replace(pinned=True)

    compacted = list(auto_compact_log(messages))

    # Pinned message should be preserved unchanged
    assert compacted[2].content == messages[2].content
    assert compacted[2].pinned


def test_get_compacted_name_no_suffix():
    """Test compacted name generation for conversation without existing suffix."""
    import re

    name = _get_compacted_name("2025-10-13-flying-yellow-alien")
    # Should match: base-name-before-compact-XXXX where XXXX is timestamp suffix YYYYMMDD-HHMMSS
    assert re.match(r"^2025-10-13-flying-yellow-alien-compacted-\d{8}-\d{6}$", name)


def test_get_compacted_name_one_suffix():
    """Test compacted name generation when suffix already exists (gets new unique suffix)."""
    import re

    name = _get_compacted_name(
        "2025-10-13-flying-yellow-alien-compacted-20251029-100000"
    )
    # Should strip old suffix and add new one with timestamp
    assert re.match(r"^2025-10-13-flying-yellow-alien-compacted-\d{8}-\d{6}$", name)


def test_get_compacted_name_multiple_suffixes():
    """Test compacted name generation with multiple accumulated suffixes (should strip all)."""
    import re

    name = _get_compacted_name(
        "2025-10-13-flying-yellow-alien-compacted-20251028-120000-compacted-20251029-090000"
    )
    assert re.match(r"^2025-10-13-flying-yellow-alien-compacted-\d{8}-\d{6}$", name)


def test_get_compacted_name_edge_cases():
    """Test compacted name generation with various edge cases."""
    import re

    # Short name
    name = _get_compacted_name("conv")
    assert re.match(r"^conv-compacted-\d{8}-\d{6}$", name)

    # Name containing 'compact' but not as suffix
    name = _get_compacted_name("compact-test")
    assert re.match(r"^compact-test-compacted-\d{8}-\d{6}$", name)

    # Name ending with similar but different suffix
    name = _get_compacted_name("test-before-compaction")
    assert re.match(r"^test-before-compaction-compacted-\d{8}-\d{6}$", name)


@pytest.mark.slow
def test_get_compacted_name_uniqueness():
    """Test that multiple calls produce unique compacted names."""
    name1 = _get_compacted_name("my-conversation")
    time.sleep(1.1)  # Ensure unique timestamps (second-level resolution)
    name2 = _get_compacted_name("my-conversation")
    time.sleep(1.1)
    name3 = _get_compacted_name("my-conversation")

    # All should have the same base but different timestamps
    assert name1 != name2
    assert name2 != name3
    assert name1 != name3

    # All should start with the same base
    assert name1.startswith("my-conversation-compacted-")
    assert name2.startswith("my-conversation-compacted-")
    assert name3.startswith("my-conversation-compacted-")


def test_get_compacted_name_with_hex_suffix():
    """Test that compacted names with timestamp suffixes are correctly stripped.

    This is a regression test for the bug where:
    "my-conversation-compacted-20251028-120000" would become
    "my-conversation-compacted-20251028-120000-compacted-20251029-100000"
    instead of
    "my-conversation-compacted-20251029-100000"
    """
    import re

    # Test with a compacted name that has a valid timestamp suffix
    name = _get_compacted_name("my-conversation-compacted-20251028-120000")
    # Should strip the old suffix and add a new one
    assert re.match(r"^my-conversation-compacted-\d{8}-\d{6}$", name)
    # Should NOT contain the old timestamp
    assert "20251028-120000" not in name


def test_get_compacted_name_empty_string():
    """Test compacted name generation with empty string raises ValueError."""
    with pytest.raises(ValueError, match="conversation name cannot be empty"):
        _get_compacted_name("")


def test_strip_reasoning_removes_think_tags():
    """Test that strip_reasoning removes <think> tags."""
    from gptme.context import strip_reasoning

    content = "Before <think>This is reasoning</think> After"
    stripped, tokens_saved = strip_reasoning(content, "gpt-4")

    assert "<think>" not in stripped
    assert "</think>" not in stripped
    assert "Before" in stripped
    assert "After" in stripped
    assert tokens_saved > 0


def test_strip_reasoning_removes_thinking_tags():
    """Test that strip_reasoning removes <thinking> tags."""
    from gptme.context import strip_reasoning

    content = "Before <thinking>This is reasoning</thinking> After"
    stripped, tokens_saved = strip_reasoning(content, "gpt-4")

    assert "<thinking>" not in stripped
    assert "</thinking>" not in stripped
    assert "Before" in stripped
    assert "After" in stripped
    assert tokens_saved > 0


def test_strip_reasoning_handles_multiple_blocks():
    """Test that strip_reasoning removes multiple reasoning blocks."""
    from gptme.context import strip_reasoning

    content = "<think>First</think> Middle <thinking>Second</thinking> End"
    stripped, tokens_saved = strip_reasoning(content, "gpt-4")

    assert "<think>" not in stripped
    assert "<thinking>" not in stripped
    assert "Middle" in stripped
    assert "End" in stripped
    assert tokens_saved > 0


def test_strip_reasoning_leaves_fenced_code_intact():
    """Reasoning-tag text and blank lines inside a code block are code, not reasoning."""
    from gptme.context import strip_reasoning

    code = (
        "```python\n"
        "PATTERN = r'<think>.*?</think>'\n"
        "\n"
        "\n"
        "\n"
        "def f():\n"
        "    return PATTERN\n"
        "```"
    )
    content = "<think>let me plan</think>\nHere is the code:\n" + code
    stripped, tokens_saved = strip_reasoning(content, "gpt-4")

    assert "let me plan" not in stripped
    assert code in stripped
    assert tokens_saved > 0


def test_strip_reasoning_unclosed_fence_inside_think_does_not_hide_close():
    """A fence left open inside reasoning ends with the reasoning block."""
    from gptme.context import strip_reasoning

    code = "```py\na = 1\n\n\n\nb = 2\n```"
    content = "<think>plan:\n```python\nx = 1\n</think>\nAnswer:\n" + code
    stripped, _ = strip_reasoning(content, "gpt-4")

    assert stripped == "Answer:\n" + code


@pytest.mark.parametrize(
    "fence",
    [
        "```py\r\n<think>kept</think>\r\n```\r\n",  # CRLF closer
        "```\n<think>kept</think>\n`````\n",  # longer closer
        "````\n```\n<think>kept</think>\n````\n",  # shorter run is not a closer
        "~~~\n<think>kept</think>\n~~~\n",
    ],
)
def test_strip_reasoning_fence_closers(fence: str):
    """Fence closers follow the opener's character and length, with any line ending."""
    from gptme.context import strip_reasoning

    stripped, _ = strip_reasoning(fence + "after<think>gone</think> done", "gpt-4")

    assert stripped == fence + "after done"


@pytest.mark.parametrize("ticks", ["`", "``", "```", "````"])
def test_strip_reasoning_inline_code_is_not_a_fence(ticks: str) -> None:
    from gptme.context.compress import remove_reasoning

    content = f"{ticks}inline{ticks}\n<think>private</think>Answer"
    assert remove_reasoning(content) == f"{ticks}inline{ticks}\nAnswer"
    assert (
        remove_reasoning(content, drop_unclosed=True) == f"{ticks}inline{ticks}\nAnswer"
    )


@pytest.mark.parametrize("slashes", [1, 2, 3, 4])
def test_strip_reasoning_escaped_backtick_opener(slashes: int) -> None:
    from gptme.context.compress import remove_reasoning

    prefix = "Example " + "\\" * slashes + "`"
    content = prefix + "<think>private</think>` done"
    expected = prefix + "` done"
    assert remove_reasoning(content) == expected
    assert remove_reasoning(content, drop_unclosed=True) == expected


@pytest.mark.parametrize(
    ("content", "replay_override"),
    [
        ("Use `<think>example</think>` in XML.", None),
        ("Use `<think>\nexample</think>` in XML.", None),
        ("Use `the\n<think>` tag.\nAnswer", None),
        ("Use `~~~<think>` in XML.\nAnswer", None),
        (
            "The `<think>` tag is closed by </think> in output.",
            "The `<think>` tag is closed by </think> in output.",
        ),
        ("Use `<think>` tags.<think>private</think>", "Use `<think>` tags."),
        ("Use `the\n<think> tag` here.\n<think>private</think>", None),
        ("Use `the\n<think> tag` here.\nVisible.\n```xml\n</think>\n```", None),
    ],
)
def test_inline_tags_keep_existing_compaction_behaviour(
    content: str, replay_override: str | None
) -> None:
    """Responses replay only protects a standalone opener in inline code."""
    import re

    from gptme.context.compress import remove_reasoning
    from gptme.llm.responses_phase import _prose

    # The pre-PR compaction and replay rules, applied to the same input.
    expected = re.sub(r"<think>.*?</think>", "", content, flags=re.DOTALL)
    expected = re.sub(r"<thinking>.*?</thinking>", "", expected, flags=re.DOTALL)
    expected = re.sub(r"\n\n\n+", "\n\n", expected).strip()
    assert remove_reasoning(content) == expected
    replay = re.sub(r"<think(?:ing)?>.*", "", expected, flags=re.DOTALL).rstrip()
    assert _prose(content) == (replay if replay_override is None else replay_override)


@pytest.mark.parametrize("fence", ["```xml", "~~~xml"])
def test_inline_code_cannot_cross_fenced_block(fence: str) -> None:
    from gptme.context.compress import remove_reasoning

    prefix = f"An unmatched ` marker.\n{fence}\n<think>example</think>\n{fence[:3]}\n"
    content = prefix + "<think>private ` detail</think>\nAnswer"
    assert remove_reasoning(content) == prefix + "\nAnswer"
    assert remove_reasoning(content, drop_unclosed=True) == prefix + "\nAnswer"


@pytest.mark.parametrize("tag", ["think", "thinking"])
def test_inline_code_cannot_cross_streamed_reasoning_marker(tag: str) -> None:
    from gptme.context.compress import remove_reasoning
    from gptme.llm.responses_phase import _prose

    content = f"An unmatched ` marker.\n<{tag}>\nprivate `variable`\n</{tag}>\nAnswer"
    expected = "An unmatched ` marker.\n\nAnswer"
    assert remove_reasoning(content) == expected
    assert _prose(content) == expected


@pytest.mark.parametrize("tag", ["think", "thinking"])
@pytest.mark.parametrize("newline", ["\n", "\r\n"])
def test_stray_backtick_cannot_split_reasoning_block(tag: str, newline: str) -> None:
    """A span may not hold a line-start opener while its closer stays outside."""
    from gptme.context.compress import remove_reasoning
    from gptme.llm.responses_phase import _prose

    content = (
        f"Note: use ` for code.{newline}<{tag}>secret ` thing</{tag}>{newline}Answer"
    )
    expected = f"Note: use ` for code.{newline}{newline}Answer"
    assert remove_reasoning(content) == expected
    assert _prose(content) == expected


@pytest.mark.parametrize("opener", ["<think>", "<think>\n"])
def test_stray_backtick_cannot_split_mid_line_block(opener: str) -> None:
    from gptme.context.compress import remove_reasoning
    from gptme.llm.responses_phase import _prose

    content = f"Use ` carefully.{opener}plan ` x</think>Done"
    assert remove_reasoning(content) == "Use ` carefully.Done"
    assert _prose(content) == "Use ` carefully.Done"


@pytest.mark.parametrize("tag", ["think", "thinking"])
@pytest.mark.parametrize("fence", ["```", "```python", "~~~"])
def test_stray_backtick_does_not_hide_reasoning_close(tag: str, fence: str) -> None:
    """A later answer fence cannot hide a reasoning closer (P1 42ea737d9dfaf227)."""
    from gptme.context.compress import remove_reasoning
    from gptme.llm.responses_phase import _prose

    content = (
        f"Use ` here.<{tag}>plan ` x\n{fence}\nsecret\n</{tag}>\nAnswer\n"
        "```\ncode\n```\n"
    )
    expected = "Use ` here.\nAnswer\n```\ncode\n```\n"
    assert remove_reasoning(content) == expected
    assert remove_reasoning(content, drop_unclosed=True) == expected
    assert _prose(content) == expected


def test_stray_backtick_block_may_contain_fenced_code() -> None:
    from gptme.context.compress import remove_reasoning

    content = "Use ` here.<think>plan ` x\n```sh\nls\n```\n</think>Done"
    assert remove_reasoning(content) == "Use ` here.Done"


def test_strip_reasoning_marker_shaped_text_is_literal():
    """Text that looks like an internal placeholder is never rewritten."""
    from gptme.context import strip_reasoning

    code = "```\n<think>code</think>\n```"
    content = "literal \x00FENCE0\x00\n<think>r</think>\n" + code
    stripped, _ = strip_reasoning(content, "gpt-4")

    assert stripped == "literal \x00FENCE0\x00\n\n" + code


def test_strip_reasoning_removes_think_block_containing_code():
    """A code block inside a reasoning block goes with it."""
    from gptme.context import strip_reasoning

    content = "<think>try:\n```sh\nls\n```\n</think>Answer"
    stripped, _ = strip_reasoning(content, "gpt-4")

    assert stripped == "Answer"


def test_strip_reasoning_preserves_content_without_tags():
    """Test that strip_reasoning preserves content without reasoning tags."""
    from gptme.context import strip_reasoning

    content = "This is normal content without reasoning"
    stripped, tokens_saved = strip_reasoning(content, "gpt-4")

    assert stripped == content
    assert tokens_saved == 0


def test_auto_compact_strips_reasoning_from_older_messages():
    """Test that auto_compact_log strips reasoning from older messages."""
    messages = [
        Message(
            "user", "First <think>old reasoning</think>", datetime.now(tz=timezone.utc)
        ),
        Message(
            "assistant",
            "Second <think>old reasoning</think>",
            datetime.now(tz=timezone.utc),
        ),
        Message(
            "user", "Third <think>old reasoning</think>", datetime.now(tz=timezone.utc)
        ),
        Message(
            "assistant",
            "Fourth <think>old reasoning</think>",
            datetime.now(tz=timezone.utc),
        ),
        Message(
            "user", "Fifth <think>old reasoning</think>", datetime.now(tz=timezone.utc)
        ),
        Message(
            "assistant",
            "Recent <think>recent reasoning</think>",
            datetime.now(tz=timezone.utc),
        ),
        Message(
            "user",
            "Most recent <think>recent reasoning</think>",
            datetime.now(tz=timezone.utc),
        ),
    ]

    # Apply auto-compacting with reasoning_strip_age_threshold=5
    compacted = list(auto_compact_log(messages, reasoning_strip_age_threshold=5))

    # First two messages (distance from end >= 5) should have reasoning stripped
    assert "<think>" not in compacted[0].content
    assert "<think>" not in compacted[1].content

    # Last 5 messages (distance from end < 5) should keep reasoning
    for i in range(-5, 0):
        # Check if original had <think>, if so, compacted should too
        if "<think>" in messages[i].content:
            assert "<think>" in compacted[i].content


def test_auto_compact_reasoning_strip_threshold_zero():
    """Test that threshold=0 strips reasoning from all messages."""
    messages = [
        Message(
            "user",
            "Message 1 <think>reasoning 1</think>",
            datetime.now(tz=timezone.utc),
        ),
        Message(
            "assistant",
            "Message 2 <think>reasoning 2</think>",
            datetime.now(tz=timezone.utc),
        ),
        Message(
            "user",
            "Message 3 <think>reasoning 3</think>",
            datetime.now(tz=timezone.utc),
        ),
    ]

    # Apply with threshold=0 (strip all)
    compacted = list(auto_compact_log(messages, reasoning_strip_age_threshold=0))

    # All messages should have reasoning stripped
    for msg in compacted:
        assert "<think>" not in msg.content


if __name__ == "__main__":
    # Allow running the test directly
    pytest.main([__file__])


def test_extract_code_blocks():
    """Test code block extraction preserves code."""
    from gptme.tools.autocompact import extract_code_blocks

    content = """Here is some text.
```python
def hello():
    print("world")
```
More text after.
```bash
echo "test"
```
Final text."""

    cleaned, blocks = extract_code_blocks(content)

    # Should have 2 code blocks
    assert len(blocks) == 2

    # Cleaned content should have markers
    assert "__CODE_BLOCK_0__" in cleaned
    assert "__CODE_BLOCK_1__" in cleaned

    # Original code blocks preserved
    assert "def hello():" in blocks[0][1]
    assert 'echo "test"' in blocks[1][1]


def test_score_sentence():
    """Test sentence scoring heuristics."""
    from gptme.tools.autocompact import score_sentence

    # First sentence should score higher
    score_first = score_sentence("This is the first sentence.", 0, 5)
    score_middle = score_sentence("This is a middle sentence.", 2, 5)
    assert score_first > score_middle

    # Last sentence should score higher than middle
    score_last = score_sentence("This is the last sentence.", 4, 5)
    assert score_last > score_middle

    # Key terms increase score
    score_with_key = score_sentence("This contains an error message.", 2, 5)
    score_without_key = score_sentence("This is a normal sentence.", 2, 5)
    assert score_with_key > score_without_key


def test_compress_content():
    """Test content compression preserves code and important content."""
    from gptme.tools.autocompact import compress_content

    content = """First important sentence. This is filler text that can be removed.
Another filler sentence. This has an error we should keep.
```python
def critical_code():
    return "must preserve"
```
More filler text here. Final important conclusion."""

    compressed = compress_content(content, target_ratio=0.7)

    # Code block must be preserved
    assert "def critical_code():" in compressed
    assert 'return "must preserve"' in compressed

    # Important sentences should be kept (first, error, last)
    assert "First important sentence" in compressed or "error" in compressed

    # Should be shorter than original
    assert len(compressed) < len(content)


def test_auto_compact_phase3_compresses_long_messages():
    """Test Phase 3 extractive compression for long assistant messages."""
    from gptme.message import Message
    from gptme.tools.autocompact import auto_compact_log

    # Create a long assistant message (>1000 tokens worth of content)
    long_content = "This is a sentence. " * 200  # ~600 words = ~800 tokens
    long_content += "\n```python\ndef important(): pass\n```\n"
    long_content += "Final conclusion sentence. " * 50  # More padding

    messages = [
        Message("user", "Hello"),
        Message("assistant", "Short response"),
        Message("user", "Tell me more"),
        Message("assistant", long_content),  # This should be compressed (distance=3)
        Message("user", "Thanks"),
        Message("assistant", "You're welcome"),
        Message("user", "One more thing"),
    ]

    compacted = list(auto_compact_log(messages, limit=100000))

    # Should have same number of messages
    assert len(compacted) == len(messages)

    # The long message should be compressed
    long_msg_idx = 3
    original_length = len(messages[long_msg_idx].content)
    compacted_length = len(compacted[long_msg_idx].content)

    # Should be shorter
    assert compacted_length < original_length

    # Code block should still be present
    assert "def important():" in compacted[long_msg_idx].content


def test_auto_compact_phase3_preserves_tool_use_messages():
    """Phase 3 must not rewrite assistant messages that contain tool calls.

    The guard in Phase 3 skips messages where message_contains_tool_use() is True.
    This test verifies that guard actually fires: it places a long (>1000 token)
    tool-call message alongside a long non-tool-use message that triggers
    needs_phase3_compression=True, then confirms the tool-call message is
    unchanged while the non-tool-use message is compressed.
    """
    # >1000 tokens so Phase 3 would compress it if not for the guard
    tool_lines = "\n".join(f"echo line_{i}" for i in range(300))
    tool_msg = Message(
        "assistant",
        f"Planning before tool.\n```shell\n{tool_lines}\n```\nAfter the tool call.",
    )
    tool_result = Message("system", "Command executed successfully.")

    # Long non-tool-use assistant message at distance >= 3 from end — this is
    # what makes needs_phase3_compression=True and causes Phase 3 to actually run.
    long_content = "This is a detailed analysis sentence. " * 200
    long_content += "\n```python\ndef example(): pass\n```\n"
    long_content += "Final conclusion. " * 50

    messages = [
        Message("user", "Hello"),
        Message("assistant", long_content),  # idx 1, distance 5 — triggers Phase 3
        Message("user", "Tell me more"),
        tool_msg,  # idx 3, distance 3 — >1000 tokens but protected by guard
        tool_result,
        Message("assistant", "You're welcome"),
        Message("user", "One more thing"),
    ]

    compacted = list(auto_compact_log(messages, limit=100000))

    # Phase 3 ran: the long non-tool-use message was compressed
    assert len(compacted[1].content) < len(long_content)

    # The tool-call message must be preserved exactly despite being >1000 tokens
    assert compacted[3].content == tool_msg.content
    assert compacted[4].content == tool_result.content


def test_estimate_compaction_savings():
    """Test that estimate_compaction_savings correctly estimates potential savings."""
    from gptme.tools.autocompact import estimate_compaction_savings

    # Create messages with known characteristics
    messages = [
        Message("system", "System message"),
        Message("user", "Short user message"),
        Message(
            "assistant",
            "<think>This is reasoning content that should be stripped.</think>\nThis is the actual response.",
        ),
        Message("system", "Another system message"),
    ]

    total, estimated_savings, reasoning_savings = estimate_compaction_savings(
        messages, reasoning_strip_age_threshold=2
    )

    # Should detect some potential savings from reasoning stripping
    assert total > 0
    assert estimated_savings >= 0
    assert reasoning_savings >= 0


def test_estimate_compaction_savings_skips_tool_call_messages():
    """Phase 3 never rewrites a tool-call message, so the estimate must not count it."""
    from gptme.tools import init_tools
    from gptme.tools.autocompact import estimate_compaction_savings
    from gptme.util.reduce import message_contains_tool_use

    init_tools(["save", "shell"], include_mcp=False)
    body = "\n".join(
        f"def func_{i}(x):\n    return x * {i} + {i * 7} - 'value_{i}'"
        for i in range(600)
    )
    big = Message("assistant", f"Writing it.\n\n```save src/big.py\n{body}\n```")
    assert message_contains_tool_use(big)
    log = [
        Message("user", "write a big module"),
        big,
        Message("system", "Saved to src/big.py"),
        Message("user", "thanks"),
        Message("assistant", "done"),
        Message("user", "next"),
    ]
    total, _, _ = estimate_compaction_savings(log, limit=1_000_000)

    _, savings, _ = estimate_compaction_savings(log, limit=total - 10)

    assert savings == 0


def test_estimate_compaction_savings_tool_results_only_when_over_limit():
    """Test that tool result savings are only counted when over/close to limit.

    This tests the fix for Greptile review finding: estimation must match
    actual compaction logic, which only removes tool results when
    tokens > limit or close_to_limit.
    """
    from gptme.tools.autocompact import estimate_compaction_savings

    # Create message with massive tool result (>2000 tokens)
    massive_content = "x " * 3000  # ~3000 tokens
    messages = [
        Message("user", "Request"),
        Message(
            "system", massive_content, call_id="call_massive"
        ),  # Massive tool result
        Message("assistant", "Response"),
    ]

    # With a very high limit (not close to it), tool results should NOT be counted
    # because actual compaction wouldn't remove them
    total_high, savings_high, _ = estimate_compaction_savings(
        messages,
        limit=1000000,  # Very high limit
    )

    # With a low limit (definitely over it), tool results SHOULD be counted
    total_low, savings_low, _ = estimate_compaction_savings(
        messages,
        limit=100,  # Very low limit - definitely over
    )

    # Savings should be higher when over limit (tool results counted)
    assert savings_low > savings_high, (
        f"Savings should be higher when over limit: low_limit={savings_low}, "
        f"high_limit={savings_high}"
    )


def test_estimate_compaction_savings_respects_keep_head():
    """Savings inside the protected keep_head prefix must not be counted.

    The engine never trims messages at ``idx < keep_head``, so counting them in
    the estimate selects ``rule_based`` for savings the engine cannot realize;
    the post-hoc savings gate then rejects the view and the log stays over
    budget (Greptile finding on #4023).
    """
    from gptme.tools.autocompact import estimate_compaction_savings

    massive = "x " * 3000  # ~3000 tokens, above max_tool_result_tokens
    messages = [
        Message("system", "System prompt"),
        Message("system", massive, call_id="call_head"),  # idx 1, inside keep_head
        Message("user", "Request"),
        Message("assistant", "Response"),
    ]

    _, savings_kept, _ = estimate_compaction_savings(messages, limit=100, keep_head=2)
    assert savings_kept == 0, (
        "kept-head tool results must not count toward estimated savings"
    )

    # Sanity: the same log reports savings once the head is not protected.
    _, savings_free, _ = estimate_compaction_savings(messages, limit=100)
    assert savings_free > 0


def test_estimate_compaction_savings_includes_phase3():
    """Test that estimation includes Phase 3 assistant message compression.

    This tests the fix for Greptile review finding: estimation was missing
    Phase 3 which compresses long assistant messages.
    """
    from gptme.tools.autocompact import estimate_compaction_savings

    # Create conversation with long assistant message (>1000 tokens)
    long_assistant_content = "word " * 1500  # ~1500 tokens
    messages = [
        Message("user", "Request 1"),
        Message("assistant", long_assistant_content),  # Long, will be compressed
        Message("user", "Request 2"),
        Message("assistant", "Short response"),  # Recent, won't be compressed
        Message("user", "Request 3"),
        Message("assistant", "Final response"),  # Recent, won't be compressed
    ]

    # With low limit (over it), Phase 3 compression should be estimated
    total, estimated_savings, reasoning_savings = estimate_compaction_savings(
        messages,
        limit=100,  # Over limit to trigger Phase 3 estimation
        assistant_compression_age_threshold=2,  # Compress messages 2+ from end
    )

    # Should have savings from assistant compression (not just reasoning)
    # Since we have no reasoning tags, savings should come from compression
    assert estimated_savings > 0, (
        f"Expected compression savings for long assistant message, got {estimated_savings}"
    )


def test_estimate_compaction_savings_includes_phase0():
    """Phase 0 savings must count so 200–2000 token stale outputs pick rule-based.

    Without this, an over-budget log of mid-size tool results is sent to LLM
    summarization because Phase 2 only counts outputs above 2000 tokens.
    """
    from gptme.tools.autocompact import (
        estimate_compaction_savings,
        should_auto_compact,
    )

    stale = "word " * 400  # ~400 tokens, below Phase 2's 2000-token cutoff
    messages: list[Message] = [Message("user", "start")]
    for i in range(12):
        messages.append(
            Message("system", stale, datetime.now(tz=timezone.utc), call_id=f"call-{i}")
        )
        messages.append(Message("user", f"next {i}"))
    messages.extend(Message("user", f"recent {i}") for i in range(5))

    total, savings, _ = estimate_compaction_savings(messages, limit=100)
    assert savings > 0, "Phase 0 must contribute savings for mid-size stale outputs"
    # Savings should be a meaningful fraction, not a rounding crumb.
    assert savings / total > 0.10

    assert should_auto_compact(messages, limit=100) == "rule_based"


def test_should_auto_compact_respects_minimum_savings():
    """Test that should_auto_compact skips when estimated savings are too low.

    This tests the fix for Issue #945 where 3.8% savings wasn't worth
    the cost of prompt cache invalidation.
    """
    from gptme.tools.autocompact import should_auto_compact

    # Create messages that are close to limit but have minimal compaction potential
    # Small messages with no reasoning tags and no massive tool results
    messages = [Message("user", f"Short message {i}") for i in range(100)]

    # Even if close to limit, should not trigger if savings would be minimal
    result = should_auto_compact(messages, limit=100)  # Low limit to trigger check

    # With minimal savings potential (no reasoning, no tool results, no long messages),
    # should return "summarize" (not "rule_based") even though we're "over limit"
    assert result == "summarize", (
        "should_auto_compact should return 'summarize' when rule-based savings are below threshold"
    )


def test_should_auto_compact_triggers_with_high_savings():
    """Test that should_auto_compact triggers when savings are substantial."""
    from gptme.tools.autocompact import should_auto_compact

    # Create messages with high savings potential
    # Include reasoning content and massive tool result
    messages = [
        Message("user", "Initial request"),
        Message(
            "assistant",
            "<think>" + "reasoning " * 500 + "</think>\nResponse",
        ),
        Message(
            "system", "tool result " * 3000, call_id="call_high"
        ),  # Massive tool result
        Message("user", "Follow up"),
        Message("assistant", "Final response"),
    ]

    # Should trigger because:
    # 1. Massive tool result = high savings potential
    # 2. Reasoning tags = additional savings
    # 3. Over the low limit
    result = should_auto_compact(messages, limit=100)

    assert result == "rule_based", (
        "should_auto_compact should return 'rule_based' when savings exceed threshold"
    )


def test_compact_resume_error_handling():
    """Test that _compact_resume provides useful error messages when LLM fails."""
    from unittest.mock import MagicMock, patch

    from gptme.tools.autocompact import _compact_resume

    # Create a mock context with a mock log manager
    mock_manager = MagicMock()
    mock_ctx = MagicMock()
    mock_ctx.manager = mock_manager

    # Create enough messages to pass the minimum check
    messages = [
        Message("system", "System prompt"),
        Message("user", "User message 1"),
        Message("assistant", "Assistant response 1"),
        Message("user", "User message 2"),
        Message("assistant", "Assistant response 2"),
    ]

    # Mock the LLM to raise an exception with an empty message
    with patch("gptme.tools.autocompact.resume.llm") as mock_llm:
        # Exception with empty string (the bug we're fixing)
        mock_llm.reply.side_effect = Exception("")

        results = list(_compact_resume(mock_ctx, messages))

        # Should have the progress message and error message
        assert len(results) >= 2
        error_msg = results[-1]
        assert error_msg.role == "system"
        assert "Failed to generate resume" in error_msg.content
        # Should include exception type when message is empty
        assert "Exception" in error_msg.content


def test_compact_resume_error_with_message():
    """Test that _compact_resume shows actual error message when provided."""
    from unittest.mock import MagicMock, patch

    from gptme.tools.autocompact import _compact_resume

    mock_manager = MagicMock()
    mock_ctx = MagicMock()
    mock_ctx.manager = mock_manager

    messages = [
        Message("system", "System prompt"),
        Message("user", "User message 1"),
        Message("assistant", "Assistant response 1"),
        Message("user", "User message 2"),
        Message("assistant", "Assistant response 2"),
    ]

    with patch("gptme.tools.autocompact.resume.llm") as mock_llm:
        # Exception with actual message
        mock_llm.reply.side_effect = Exception("API rate limit exceeded")

        results = list(_compact_resume(mock_ctx, messages))

        error_msg = results[-1]
        assert "API rate limit exceeded" in error_msg.content


def test_compact_resume_no_model():
    """Test that _compact_resume handles missing model gracefully."""
    from unittest.mock import MagicMock, patch

    from gptme.tools.autocompact import _compact_resume

    mock_manager = MagicMock()
    mock_ctx = MagicMock()
    mock_ctx.manager = mock_manager

    messages = [
        Message("system", "System prompt"),
        Message("user", "User message 1"),
        Message("assistant", "Assistant response 1"),
        Message("user", "User message 2"),
        Message("assistant", "Assistant response 2"),
    ]

    with patch("gptme.tools.autocompact.resume.get_default_model") as mock_get_model:
        # No model configured
        mock_get_model.return_value = None

        results = list(_compact_resume(mock_ctx, messages))

        # Should have progress message and error about missing model
        assert len(results) >= 2
        error_msg = results[-1]
        assert error_msg.role == "system"
        assert "No default model configured" in error_msg.content


# Tests for context file parsing and loading (Issue #1148)


def test_parse_context_files_basic():
    """Test parsing file paths from resume content."""
    from gptme.tools.autocompact import _parse_context_files

    content = """
# Conversation Resume

## Summary
We worked on implementing a feature.

## Context Files

- `src/main.py` - Main entry point
- `docs/spec.md` - Specification
- `tests/test_feature.py` - Test file
"""
    files = _parse_context_files(content)
    assert "src/main.py" in files
    assert "docs/spec.md" in files
    assert "tests/test_feature.py" in files


def test_parse_context_files_absolute_paths():
    """Test parsing absolute file paths."""
    from gptme.tools.autocompact import _parse_context_files

    content = """
## Context Files

- `/home/user/project/config.yaml` - Config file
- `~/dotfiles/.bashrc` - Shell config
"""
    files = _parse_context_files(content)
    assert "/home/user/project/config.yaml" in files
    assert "~/dotfiles/.bashrc" in files


def test_parse_context_files_no_section():
    """Test parsing when no explicit Context Files section exists."""
    from gptme.tools.autocompact import _parse_context_files

    content = """
# Resume

Working on the following files:
- `src/app.py` - Application code
- `README.md` - Documentation
"""
    files = _parse_context_files(content)
    # Should still find files from the whole content
    assert len(files) >= 2


def test_parse_context_files_filters_urls():
    """Test that URLs are not parsed as files."""
    from gptme.tools.autocompact import _parse_context_files

    content = """
## Context Files

- `src/main.py` - Real file
- https://github.com/example/repo - URL should be ignored
- `#heading-link` - Anchor should be ignored
"""
    files = _parse_context_files(content)
    assert "src/main.py" in files
    assert not any("http" in f for f in files)
    assert not any(f.startswith("#") for f in files)


def test_load_context_files_existing(tmp_path):
    """Test loading files that exist."""
    from gptme.tools.autocompact import _load_context_files

    # Create test files
    test_file = tmp_path / "test.py"
    test_file.write_text("print('hello')")

    loaded = _load_context_files(["test.py"], workspace=tmp_path)
    assert len(loaded) == 1
    assert loaded[0][0] == "test.py"
    assert "print('hello')" in loaded[0][1]


def test_load_context_files_skips_credential_files(tmp_path):
    """Credential-bearing files are never re-injected on resume."""
    from gptme.tools.autocompact import _load_context_files

    (tmp_path / ".env").write_text("TOKEN=abc\n")
    (tmp_path / "posthog.env").write_text("KEY=abc\n")
    (tmp_path / ".env.example").write_text("KEY=\n")
    key_dir = tmp_path / ".ssh"
    key_dir.mkdir()
    (key_dir / "id_ed25519").write_text("private\n")
    cfg = tmp_path / ".config" / "secrets"
    cfg.mkdir(parents=True)
    (cfg / "x.txt").write_text("v\n")

    loaded = _load_context_files(
        [
            ".env",
            "posthog.env",
            ".env.example",
            ".ssh/id_ed25519",
            ".config/secrets/x.txt",
        ],
        workspace=tmp_path,
    )
    assert [p for p, _ in loaded] == [".env.example"]


def test_load_context_files_skips_relocated_gptme_config_dir(tmp_path, monkeypatch):
    """XDG_CONFIG_HOME inside the workspace still protects gptme's credential store."""
    from gptme.tools.autocompact import _load_context_files

    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "cfg"))
    store = tmp_path / "cfg" / "gptme"
    store.mkdir(parents=True)
    (store / "credentials.toml").write_text('[openai]\napi_key = "sk-private"\n')
    (store / "config.toml").write_text('[env]\nOPENAI_API_KEY = "sk-private"\n')
    (tmp_path / "notes.md").write_text("ok\n")

    loaded = _load_context_files(
        ["cfg/gptme/credentials.toml", "cfg/gptme/config.toml", "notes.md"],
        workspace=tmp_path,
    )
    assert [p for p, _ in loaded] == ["notes.md"]


def test_load_context_files_skips_cwd_credential_store_when_xdg_empty(
    tmp_path, monkeypatch
):
    """An empty XDG_CONFIG_HOME puts the writer's store under ./gptme; skip it."""
    from gptme.tools.autocompact import _load_context_files

    monkeypatch.setenv("XDG_CONFIG_HOME", "")
    monkeypatch.chdir(tmp_path)
    store = tmp_path / "gptme"
    store.mkdir()
    (store / "credentials.toml").write_text('[openai]\napi_key = "sk-private"\n')

    (store / "oauth").mkdir()
    (store / "oauth" / "openai_subscription.json").write_text('{"t": "x"}\n')
    (store / "resume.py").write_text("# source, not a secret\n")

    loaded = _load_context_files(
        [
            "gptme/credentials.toml",
            "gptme/oauth/openai_subscription.json",
            "gptme/resume.py",
        ],
        workspace=tmp_path,
    )
    assert [p for p, _ in loaded] == ["gptme/resume.py"]


@pytest.mark.parametrize(
    "credential_path", ["config.env.local", "staging.env.production"]
)
def test_load_context_files_rejects_named_dotenv_variants(tmp_path, credential_path):
    """Service-prefixed dotenv variants hold credentials just like .env.local."""
    from gptme.tools.autocompact import _load_context_files

    (tmp_path / credential_path).write_text("TOKEN=private\n")
    template = tmp_path / f"{credential_path}.example"
    template.write_text("TOKEN=\n")

    loaded = _load_context_files([credential_path, template.name], workspace=tmp_path)
    assert loaded == [(template.name, "TOKEN=\n")]


@pytest.mark.parametrize(
    "credential_path",
    [
        ".ENV",
        ".Env.Local",
        "Posthog.Env",
        ".SSH/id_ed25519",
        ".GnuPG/private.key",
        ".AWS/credentials",
        ".Config/Secrets/token.txt",
        ".SSH/service.env.TEMPLATE",
    ],
)
def test_load_context_files_rejects_mixed_case_credentials(tmp_path, credential_path):
    """Credential checks are conservative regardless of filesystem casing rules."""
    from gptme.tools.autocompact import _load_context_files

    credential = tmp_path / credential_path
    credential.parent.mkdir(parents=True, exist_ok=True)
    credential.write_text("TOKEN=private\n")
    template = tmp_path / ".ENV.Example"
    template.write_text("TOKEN=\n")

    loaded = _load_context_files([credential_path, template.name], workspace=tmp_path)
    assert loaded == [(template.name, "TOKEN=\n")]


@pytest.mark.parametrize("directory", [".ssh", ".gnupg", ".aws", ".config/secrets"])
@pytest.mark.parametrize("suffix", [".example", ".sample", ".template", ".dist"])
def test_load_context_files_rejects_templates_in_credential_directories(
    tmp_path, directory, suffix
):
    """Template suffixes must not override credential-directory protection."""
    from gptme.tools.autocompact import _load_context_files

    protected = tmp_path / directory / f"service.env{suffix}"
    protected.parent.mkdir(parents=True)
    protected.write_text("TOKEN=private\n")
    template = tmp_path / f".env{suffix}"
    template.write_text("TOKEN=\n")

    loaded = _load_context_files([str(protected), template.name], workspace=tmp_path)
    assert loaded == [(template.name, "TOKEN=\n")]


@pytest.mark.parametrize(
    "credential_path",
    [
        ".envrc",
        ".netrc",
        ".git-credentials",
        ".pgpass",
        ".npmrc",
        ".pypirc",
        "certs/server.pem",
        "keys/id_ed25519",
        "deploy/client.p12",
        ".config/gh/hosts.yml",
        ".docker/config.json",
        ".kube/config",
    ],
)
def test_load_context_files_skips_common_credential_files(tmp_path, credential_path):
    """Resume must not inline credential files a checkpoint happens to list."""
    from gptme.tools.autocompact import _load_context_files

    credential = tmp_path / credential_path
    credential.parent.mkdir(parents=True, exist_ok=True)
    credential.write_text("password ghp_SECRET\n")
    (tmp_path / "notes.txt").write_text("ordinary\n")

    loaded = _load_context_files([credential_path, "notes.txt"], workspace=tmp_path)

    assert loaded == [("notes.txt", "ordinary\n")]


@pytest.mark.parametrize("credential_path", [".env", ".config/secrets/posthog.env"])
@pytest.mark.parametrize("credential_is_link", [True, False])
def test_load_context_files_rejects_credential_symlinks(
    tmp_path, credential_path, credential_is_link
):
    """Both the suggested name and its resolved target must be safe."""
    from gptme.tools.autocompact import _load_context_files

    credential = tmp_path / credential_path
    credential.parent.mkdir(parents=True, exist_ok=True)
    ordinary = tmp_path / "ordinary.txt"
    link, target = (
        (credential, ordinary) if credential_is_link else (ordinary, credential)
    )
    target.write_text("TOKEN=private\n")
    try:
        link.symlink_to(target)
    except OSError:
        pytest.skip("symlink not permitted")
    template = tmp_path / ".env.example"
    template.write_text("TOKEN=\n")

    loaded = _load_context_files([str(link), template.name], workspace=tmp_path)
    assert loaded == [(template.name, "TOKEN=\n")]


@pytest.mark.parametrize("xdg", ["cfg", ""])
@pytest.mark.parametrize(
    "secret_name",
    [
        "auth/gptme-cloud-example.json",
        "config.toml.20261125.bak",
        "config.toml.orig",
        "config.toml~",
        "credentials.toml~",
        ".credentials.toml.swp",
    ],
)
def test_load_context_files_skips_config_tokens_and_backups(
    tmp_path, monkeypatch, xdg, secret_name
):
    from gptme.tools.autocompact import _load_context_files

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / xdg) if xdg else "")
    store = tmp_path / xdg / "gptme"
    secret = store / secret_name
    secret.parent.mkdir(parents=True)
    secret.write_text("private token\n")
    (tmp_path / "notes.md").write_text("ordinary\n")
    assert _load_context_files([str(secret), "notes.md"], workspace=tmp_path) == [
        ("notes.md", "ordinary\n")
    ]


@pytest.mark.parametrize("xdg", ["cfg", ""])
@pytest.mark.parametrize("credential_is_link", [True, False])
@pytest.mark.parametrize(
    "credential_name",
    ["credentials.toml", "config.toml~", "credentials.toml~", ".credentials.toml.swp"],
)
def test_load_context_files_skips_relocated_config_symlinks(
    tmp_path, monkeypatch, xdg, credential_is_link, credential_name
):
    from gptme.tools.autocompact import _load_context_files

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / xdg) if xdg else "")
    store = tmp_path / xdg / "gptme"
    store.mkdir(parents=True)
    credential = store / credential_name
    ordinary = tmp_path / "ordinary.txt"
    link, target = (
        (credential, ordinary) if credential_is_link else (ordinary, credential)
    )
    target.write_text("private token\n")
    try:
        link.symlink_to(target)
    except OSError:
        pytest.skip("symlink not permitted")
    # Both a suggestion of the credential name and a direct suggestion of the
    # differently named backing file must be rejected.
    assert _load_context_files([str(link), str(target)], workspace=tmp_path) == []


def test_load_context_files_blocks_dedicated_config_dir(tmp_path, monkeypatch):
    from gptme.tools.autocompact import _load_context_files

    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "cfg"))
    store = tmp_path / "cfg" / "gptme"
    store.mkdir(parents=True)
    secret = store / "arbitrary-token.txt"
    secret.write_text("private\n")
    assert _load_context_files([str(secret)], workspace=tmp_path) == []


@pytest.mark.parametrize("config_subdir", ["cfg/gptme", "gptme"])
def test_config_secret_containment_is_case_insensitive(
    tmp_path, monkeypatch, config_subdir
):
    from gptme.tools.autocompact.resume import _is_config_secret

    monkeypatch.chdir(tmp_path)
    assert _is_config_secret(
        tmp_path / config_subdir.upper() / "CREDENTIALS.TOML",
        [tmp_path / config_subdir],
    )


@pytest.mark.parametrize("xdg", ["cfg", ""])
def test_load_context_files_ignores_unrelated_source_symlink_loop(
    tmp_path, monkeypatch, xdg
):
    from gptme.tools.autocompact import _load_context_files

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / xdg) if xdg else "")
    try:
        (tmp_path / "gptme").symlink_to("gptme", target_is_directory=True)
    except OSError:
        pytest.skip("symlink not permitted")
    (tmp_path / "notes.md").write_text("ordinary\n")
    assert _load_context_files(["notes.md"], workspace=tmp_path) == [
        ("notes.md", "ordinary\n")
    ]


@pytest.mark.parametrize(
    "error", [OSError("symlink loop"), RuntimeError("symlink loop")]
)
def test_load_context_files_handles_source_resolution_error(
    tmp_path, monkeypatch, error
):
    from pathlib import Path

    from gptme.tools.autocompact import _load_context_files

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "cfg"))
    resolve = Path.resolve
    attempted_source_resolution = []

    def resolve_with_loop(path, *args, **kwargs):
        if path == tmp_path / "gptme":
            attempted_source_resolution.append(path)
            raise error
        return resolve(path, *args, **kwargs)

    monkeypatch.setattr(Path, "resolve", resolve_with_loop)
    (tmp_path / "notes.md").write_text("ordinary\n")
    store = tmp_path / "cfg" / "gptme"
    store.mkdir(parents=True)
    (store / "notes.md").write_text("private token\n")
    assert _load_context_files(
        ["cfg/gptme/notes.md", "notes.md"], workspace=tmp_path
    ) == [("notes.md", "ordinary\n")]
    assert attempted_source_resolution


def test_load_context_files_protects_process_cwd_store_from_other_workspace(
    tmp_path, monkeypatch
):
    from gptme.tools.autocompact import _load_context_files

    process_cwd = tmp_path / "host"
    process_cwd.mkdir()
    monkeypatch.chdir(process_cwd)
    monkeypatch.setenv("XDG_CONFIG_HOME", "")
    # Older versions wrote here; new writes use ~/.config instead. Keep
    # protecting credentials left behind without hiding ordinary source.
    store = process_cwd / "gptme"
    store.mkdir()
    (store / "credentials.toml").write_text(
        '[providers]\nopenai = "synthetic-test-key"\n'
    )
    (store / "resume.py").write_text("# ordinary source\n")
    # The workspace is a parent of cwd, not cwd itself. Protection must use
    # the legacy writer's process-relative store while preserving ordinary source.
    assert _load_context_files(
        ["host/gptme/credentials.toml", "host/gptme/resume.py"], workspace=tmp_path
    ) == [("host/gptme/resume.py", "# ordinary source\n")]


@pytest.mark.parametrize("xdg", ["cfg", ""])
@pytest.mark.parametrize("token_dir", ["auth", "oauth", "mcp-oauth"])
@pytest.mark.parametrize("nested", [False, True])
def test_load_context_files_skips_token_symlink_backing_paths(
    tmp_path, monkeypatch, xdg, token_dir, nested
):
    from gptme.tools.autocompact import _load_context_files

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / xdg) if xdg else "")
    store = tmp_path / xdg / "gptme" / token_dir
    store.mkdir(parents=True)
    target = tmp_path / "private-token.txt"
    if nested:
        target.mkdir()
        token = target / "token.txt"
    else:
        token = target
    token.write_text("synthetic private token\n")
    link = store / "provider"
    try:
        link.symlink_to(target, target_is_directory=nested)
    except OSError:
        pytest.skip("symlink not permitted")
    (tmp_path / "notes.md").write_text("ordinary\n")
    assert _load_context_files(
        [str(token), str(link / "token.txt" if nested else link), "notes.md"],
        workspace=tmp_path,
    ) == [("notes.md", "ordinary\n")]


@pytest.mark.parametrize("directory", [".config/git", "cfg/git"])
def test_load_context_files_skips_git_xdg_credentials(tmp_path, directory):
    from gptme.tools.autocompact import _load_context_files

    store = tmp_path / directory
    store.mkdir(parents=True)
    (store / "credentials").write_text("https://user:synthetic-token@example.com\n")
    (store / "config").write_text("[core]\n")
    assert _load_context_files(
        [f"{directory}/credentials", f"{directory}/config"], workspace=tmp_path
    ) == [(f"{directory}/config", "[core]\n")]


@pytest.mark.parametrize("error_kind", ["runtime-loop", "os-loop", "permission"])
def test_load_context_files_handles_broken_backup_individually(
    tmp_path, monkeypatch, error_kind
):
    import errno
    from pathlib import Path

    from gptme.tools.autocompact import _load_context_files

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "cfg"))
    store = tmp_path / "cfg" / "gptme"
    store.mkdir(parents=True)
    backup = store / "config.toml.bak"
    backup.write_text("synthetic private token\n")
    (tmp_path / "notes.md").write_text("ordinary\n")
    resolve = Path.resolve
    errors = {
        "runtime-loop": RuntimeError("Symlink loop"),
        "os-loop": OSError(errno.ELOOP, "Too many levels of symbolic links"),
        "permission": PermissionError(errno.EACCES, "Permission denied"),
    }
    attempted = []

    def resolve_with_error(path, *args, **kwargs):
        if path == backup:
            attempted.append(path)
            raise errors[error_kind]
        return resolve(path, *args, **kwargs)

    monkeypatch.setattr(Path, "resolve", resolve_with_error)
    loaded = _load_context_files(["notes.md"], workspace=tmp_path)
    assert attempted
    assert loaded == (
        [] if error_kind == "permission" else [("notes.md", "ordinary\n")]
    )


def test_load_context_files_nonexistent(tmp_path):
    """Test that nonexistent files are skipped gracefully."""
    from gptme.tools.autocompact import _load_context_files

    loaded = _load_context_files(
        ["nonexistent.py", "also_missing.md"], workspace=tmp_path
    )
    assert len(loaded) == 0


@pytest.mark.slow
def test_load_context_files_truncates_long_files(tmp_path):
    """Test that very long files are truncated."""
    from gptme.tools.autocompact import _load_context_files

    # Create a file with lots of content
    long_content = "x" * 50000 + "\n" + "y" * 50000
    test_file = tmp_path / "long.txt"
    test_file.write_text(long_content)

    loaded = _load_context_files(
        ["long.txt"], workspace=tmp_path, max_tokens_per_file=500
    )
    assert len(loaded) == 1
    # Should be truncated
    assert len(loaded[0][1]) < len(long_content)
    assert "truncated" in loaded[0][1].lower()


def test_load_context_files_rejects_paths_outside_workspace(tmp_path):
    """Summarizer-suggested paths must not escape the workspace."""
    from gptme.tools.autocompact import _load_context_files

    workspace = tmp_path / "ws"
    workspace.mkdir()
    (workspace / "ok.py").write_text("print('ok')")
    secret = tmp_path / "secret.txt"
    secret.write_text("SECRET")

    loaded = _load_context_files(
        [
            "ok.py",
            str(secret),
            "../secret.txt",
            "~/.ssh/id_rsa",
            "/etc/passwd",
        ],
        workspace=workspace,
    )
    assert [path for path, _ in loaded] == ["ok.py"]
    assert "SECRET" not in "".join(content for _, content in loaded)


def test_load_context_files_allows_absolute_path_inside_workspace(tmp_path):
    """Absolute paths are fine when they resolve inside the workspace."""
    from gptme.tools.autocompact import _load_context_files

    target = tmp_path / "inside.py"
    target.write_text("inside")
    loaded = _load_context_files([str(target)], workspace=tmp_path)
    assert len(loaded) == 1
    assert "inside" in loaded[0][1]


def test_load_context_files_rejects_symlink_escape(tmp_path):
    """Symlinks that resolve outside the workspace must not be read."""
    from gptme.tools.autocompact import _load_context_files

    workspace = tmp_path / "ws"
    workspace.mkdir()
    secret = tmp_path / "secret.txt"
    secret.write_text("SECRET")
    link = workspace / "link.txt"
    try:
        link.symlink_to(secret)
    except OSError:
        pytest.skip("symlink not permitted")

    loaded = _load_context_files(["link.txt"], workspace=workspace)
    assert loaded == []


def test_should_auto_compact_uses_budget_for_massive_tool_result_threshold():
    """A massive tool result below the configured budget must not trigger."""
    messages = [Message("system", "x " * 2500)]

    assert should_auto_compact(messages, limit=100_000) == "none"


def test_auto_compact_trims_at_exact_budget(monkeypatch):
    """Decision and engine use the same inclusive budget boundary.

    Token counts must be mocked for every equivalent list, not just the
    original ``messages`` object — the engine copies into ``compacted_log``.
    """
    messages = [Message("system", "tool output " * 100, call_id="call_exact")]
    from gptme.tools.autocompact import engine

    def fake_len_tokens(value, model=None):
        if isinstance(value, list):
            return sum(fake_len_tokens(item, model) for item in value)
        content = value.content if isinstance(value, Message) else value
        if isinstance(content, str) and content.startswith("tool output"):
            return 5000
        return 50

    monkeypatch.setattr(engine, "len_tokens", fake_len_tokens)

    compacted = list(
        auto_compact_log(messages, limit=5000, max_tool_result_tokens=2000)
    )

    assert compacted[0].content != messages[0].content


def test_should_auto_compact_returns_summarize_when_over_limit_low_savings():
    """Test that should_auto_compact returns 'summarize' when over limit but rule-based savings are too low."""
    # Many short user messages: over a low limit but nothing to rule-based compact
    messages = [Message("user", f"Short message {i}") for i in range(100)]
    result = should_auto_compact(messages, limit=100)
    assert result == "summarize"


def test_resume_via_llm_with_mocked_reply():
    """Test _resume_via_llm creates a resume using the LLM and replaces the log."""
    from unittest.mock import MagicMock, patch

    from gptme.tools.autocompact import _resume_via_llm

    mock_manager = MagicMock()
    mock_manager.workspace = None

    messages = [
        Message("system", "System prompt"),
        Message("user", "User message 1"),
        Message("assistant", "Assistant response 1"),
        Message("user", "User message 2"),
        Message("assistant", "Assistant response 2"),
    ]

    resume_content = (
        "# Resume\n## Summary\nWe discussed testing.\n"
        "## Context Files\n- `src/main.py` - Main file\n"
    )

    with patch("gptme.tools.autocompact.resume.llm") as mock_llm:
        mock_response = MagicMock()
        mock_response.content = resume_content
        mock_llm.reply.return_value = mock_response

        with patch("gptme.tools.autocompact.resume.get_default_model") as mock_model:
            mock_m = MagicMock()
            mock_m.full = "test-model"
            mock_model.return_value = mock_m

            results = list(
                _resume_via_llm(mock_manager, messages, use_view_branch=False)
            )

    # Should have progress message + completion message
    assert len(results) >= 2
    assert results[-1].role == "system"
    assert "LLM-powered resume completed" in results[-1].content
    # Log should have been replaced directly (not via view branch)
    mock_manager.write.assert_called_once()


def test_resume_via_llm_with_view_branch():
    """Test _resume_via_llm creates a view branch when use_view_branch=True."""
    from unittest.mock import MagicMock, patch

    from gptme.tools.autocompact import _resume_via_llm

    mock_manager = MagicMock()
    mock_manager.workspace = None
    mock_manager.get_next_view_name.return_value = "view-1"

    messages = [
        Message("system", "System prompt"),
        Message("user", "User message 1"),
        Message("assistant", "Assistant response 1"),
        Message("user", "User message 2"),
        Message("assistant", "Assistant response 2"),
    ]

    resume_content = "# Resume\n## Summary\nWe discussed testing.\n"

    with patch("gptme.tools.autocompact.resume.llm") as mock_llm:
        mock_response = MagicMock()
        mock_response.content = resume_content
        mock_llm.reply.return_value = mock_response

        with patch("gptme.tools.autocompact.resume.get_default_model") as mock_model:
            mock_m = MagicMock()
            mock_m.full = "test-model"
            mock_model.return_value = mock_m

            results = list(
                _resume_via_llm(mock_manager, messages, use_view_branch=True)
            )

    # Should create view branch instead of replacing log directly
    mock_manager.create_view.assert_called_once()
    mock_manager.switch_view.assert_called_once_with("view-1")
    # write() should NOT be called when using view branch
    mock_manager.write.assert_not_called()
    # Status messages should be hidden
    for msg in results:
        assert msg.hide is True


def test_resume_via_llm_unlocks_during_provider_call():
    """Summarization must drop a held conversation lock around llm.reply."""
    import threading
    from contextlib import contextmanager
    from unittest.mock import MagicMock, patch

    from gptme.tools.autocompact import _resume_via_llm

    mock_manager = MagicMock()
    mock_manager.workspace = None
    mock_manager.logdir = None
    mock_manager.current_view = None
    messages = [
        Message("system", "System prompt"),
        Message("user", "User message 1"),
        Message("assistant", "Assistant response 1"),
        Message("user", "User message 2"),
        Message("assistant", "Assistant response 2"),
    ]
    mock_manager.log.messages = messages
    mock_manager.get_next_view_name.return_value = "view-1"

    lock = threading.RLock()
    lock.acquire()
    unlocked_during_reply: list[bool] = []

    def fake_reply(*args, **kwargs):
        contended = threading.Event()

        def probe() -> None:
            got = lock.acquire(blocking=False)
            if got:
                lock.release()
            else:
                contended.set()

        probe_thread = threading.Thread(target=probe)
        probe_thread.start()
        probe_thread.join(timeout=5)
        unlocked_during_reply.append(not contended.is_set())
        mock_response = MagicMock()
        mock_response.content = "# Resume\n## Summary\nDone.\n"
        return mock_response

    @contextmanager
    def released():
        lock.release()
        try:
            yield
        finally:
            lock.acquire()

    with (
        patch("gptme.tools.autocompact.resume.llm") as mock_llm,
        patch("gptme.tools.autocompact.resume.get_default_model") as mock_model,
    ):
        mock_llm.reply.side_effect = fake_reply
        mock_m = MagicMock()
        mock_m.full = "test-model"
        mock_model.return_value = mock_m
        list(
            _resume_via_llm(
                mock_manager,
                messages,
                use_view_branch=True,
                llm_unlocked=released(),
            )
        )

    assert unlocked_during_reply == [True]
    reacquired = threading.Event()

    def probe_after() -> None:
        got = lock.acquire(blocking=False)
        if got:
            lock.release()
        else:
            reacquired.set()

    after_thread = threading.Thread(target=probe_after)
    after_thread.start()
    after_thread.join(timeout=5)
    assert reacquired.is_set()
    lock.release()


def test_resume_via_llm_discards_stale_result_after_unlock():
    """Do not apply a summary if the conversation moved during llm.reply."""
    import threading
    from contextlib import contextmanager
    from unittest.mock import MagicMock, patch

    from gptme.tools.autocompact import _resume_via_llm

    mock_manager = MagicMock()
    mock_manager.workspace = None
    mock_manager.logdir = None
    mock_manager.current_view = None
    mock_manager.log.messages = [
        Message("system", "System prompt"),
        Message("user", "User message 1"),
        Message("assistant", "Assistant response 1"),
    ]
    mock_manager.get_next_view_name.return_value = "view-1"

    messages = list(mock_manager.log.messages) + [
        Message("user", "User message 2"),
        Message("assistant", "Assistant response 2"),
    ]

    lock = threading.RLock()
    lock.acquire()

    def fake_reply(*args, **kwargs):
        mock_manager.current_view = "compacted-001"
        mock_manager.log.messages = mock_manager.log.messages + [
            Message("system", "tool result arrived during summary")
        ]
        mock_response = MagicMock()
        mock_response.content = "# Resume\n## Summary\nStale.\n"
        return mock_response

    @contextmanager
    def released():
        lock.release()
        try:
            yield
        finally:
            lock.acquire()

    with (
        patch("gptme.tools.autocompact.resume.llm") as mock_llm,
        patch("gptme.tools.autocompact.resume.get_default_model") as mock_model,
    ):
        mock_llm.reply.side_effect = fake_reply
        mock_m = MagicMock()
        mock_m.full = "test-model"
        mock_model.return_value = mock_m
        gen = _resume_via_llm(
            mock_manager,
            messages,
            use_view_branch=True,
            llm_unlocked=released(),
        )
        results = []
        applied: bool | None = None
        try:
            while True:
                results.append(next(gen))
        except StopIteration as e:
            rv = e.value
            applied = rv[0] if isinstance(rv, tuple) else rv

    mock_manager.create_view.assert_not_called()
    mock_manager.switch_view.assert_not_called()
    assert any("stale" in msg.content.lower() for msg in results)
    assert applied is False, (
        "Stale discard must return False so the hook does not record cooldown"
    )
    lock.release()


def test_keep_head_protects_head_messages_from_reasoning_strip():
    """Test that keep_head messages are not modified by reasoning stripping."""
    messages = [
        Message(
            "user",
            "Original task <think>old reasoning</think>",
            datetime.now(tz=timezone.utc),
        ),
        Message(
            "assistant",
            "Reply <think>old reasoning</think>",
            datetime.now(tz=timezone.utc),
        ),
        Message(
            "user", "Later <think>old reasoning</think>", datetime.now(tz=timezone.utc)
        ),
        Message(
            "assistant",
            "Final <think>old reasoning</think>",
            datetime.now(tz=timezone.utc),
        ),
    ]

    # With keep_head=1, the first message (system prompt / task) must be untouched
    compacted = list(
        auto_compact_log(messages, reasoning_strip_age_threshold=0, keep_head=1)
    )

    # Head message preserved verbatim
    assert compacted[0].content == messages[0].content
    assert "<think>" in compacted[0].content

    # Later messages still get reasoning stripped
    for msg in compacted[1:]:
        assert "<think>" not in msg.content


def test_keep_head_protects_head_messages_from_tool_truncation():
    """Test that keep_head messages are not truncated even when over the limit."""
    model = get_default_model() or get_model("gpt-4")
    # Clamp to at least 2100 so the tail always exceeds max_tool_result_tokens=2000,
    # ensuring phase-2 truncation fires regardless of the model's context size.
    target_tokens = max(2100, int(0.85 * model.context))

    words = [f"file_{i}.txt" for i in range(target_tokens // 2)]
    massive = "\n".join(words)
    head_content = "HEAD TASK CONTENT that must be preserved verbatim"
    tail_content = f"Ran command: `find /usr -type f`\n{massive}"

    messages = [
        Message("system", head_content, datetime.now(tz=timezone.utc)),
        Message(
            "assistant",
            "```shell\nfind /usr -type f\n```",
            datetime.now(tz=timezone.utc),
        ),
        Message("system", tail_content, datetime.now(tz=timezone.utc)),
    ]

    compacted = list(auto_compact_log(messages, keep_head=1))

    # Head message preserved verbatim despite massive tail triggering truncation
    assert compacted[0].content == head_content
    # Tail was truncated
    assert "[Large tool output removed" in compacted[2].content


def test_keep_head_zero_is_default_behavior():
    """Test that keep_head=0 (default) gives identical output to no param."""
    messages = create_test_conversation()

    default = list(auto_compact_log(messages))
    explicit = list(auto_compact_log(messages, keep_head=0))

    assert default == explicit


def test_keep_head_survives_reduce_log_fallback():
    """Protected head messages must not be touched by the reduce_log fallback.

    Passes a limit of 1 token so all three primary phases are guaranteed to
    fail to reach the limit and the fallback fires.  The head message must
    come out identical despite reduce_log being called on the tail.
    """
    head_content = "SYSTEM PROMPT — task context that must survive compaction"
    messages = [
        Message("system", head_content, datetime.now(tz=timezone.utc)),
        Message("user", "word " * 500, datetime.now(tz=timezone.utc)),
        Message("assistant", "word " * 500, datetime.now(tz=timezone.utc)),
    ]

    # limit=1 guarantees phases 1-3 leave us over-limit, triggering the fallback
    compacted = list(auto_compact_log(messages, limit=1, keep_head=1))

    # Head message must be yielded verbatim and pinned so downstream reduce_log
    # (e.g. in prepare_messages) cannot summarize or remove it.
    assert compacted[0].content == head_content
    assert compacted[0].pinned, (
        "head message must be pinned to survive downstream reduce_log"
    )


def test_keep_head_fully_protected_log_yields_verbatim():
    """When keep_head >= message count, all messages are protected.

    The fallback must yield the entire log verbatim rather than passing it to
    reduce_log (which has no knowledge of keep_head and would truncate the
    "protected" head messages).
    """
    head1 = "SYSTEM PROMPT — must survive"
    head2 = "USER TASK — must survive"
    messages = [
        Message("system", head1, datetime.now(tz=timezone.utc)),
        Message("user", head2, datetime.now(tz=timezone.utc)),
    ]

    # keep_head=2 covers all 2 messages; limit=1 forces the fallback
    compacted = list(auto_compact_log(messages, limit=1, keep_head=2))

    assert len(compacted) == 2
    assert compacted[0].content == head1
    assert compacted[1].content == head2
    assert compacted[0].pinned, (
        "head messages must be pinned to survive downstream reduce_log"
    )
    assert compacted[1].pinned, (
        "head messages must be pinned to survive downstream reduce_log"
    )


def test_compact_auto_handler_honors_env_keep_head(monkeypatch):
    """The /compact auto handler must use _get_keep_head(), not a hardcoded default.

    When GPTME_AUTOCOMPACT_KEEP_HEAD differs from the AutoCompactConfig default,
    the handler must pass the env value — not the dataclass default — to the
    provider via CompressionConfig.keep_head.
    """
    from unittest.mock import MagicMock, patch

    from gptme.tools.autocompact.handlers import _compact_auto

    # Set up a mock context
    mock_logdir = MagicMock()
    mock_ctx = MagicMock()
    mock_ctx.manager.logdir = mock_logdir

    msgs = [
        Message("system", "System prompt"),
        Message("user", "word " * 200),
        Message("system", "tool result " * 200),
    ]

    captured_keep_head = {}

    mock_provider = MagicMock()

    def fake_compress(messages, config):
        import hashlib

        from gptme.tools.autocompact.context_provider import CompactionResult

        captured_keep_head["value"] = config.keep_head
        msgs = list(messages)
        return CompactionResult(
            messages=msgs,
            source_digest=hashlib.sha256(b"test").hexdigest(),
            covered_through=len(msgs) - 1,
        )

    mock_provider.compress.side_effect = fake_compress

    with (
        patch(
            "gptme.tools.autocompact.handlers.should_auto_compact",
            return_value="rule_based",
        ),
        patch(
            "gptme.tools.autocompact.handlers.get_context_provider",
            return_value=mock_provider,
        ),
        patch("gptme.tools.autocompact.handlers.get_default_model", return_value=None),
        patch("gptme.config.get_config") as mock_get_config,
    ):
        # Simulate env var returning "5"
        mock_cfg = MagicMock()
        mock_cfg.get_env.return_value = "5"
        mock_get_config.return_value = mock_cfg

        list(_compact_auto(mock_ctx, msgs))

    assert captured_keep_head.get("value") == 5, (
        f"Expected keep_head=5 from env override, got {captured_keep_head.get('value')}"
    )


def test_autocompact_hook_honors_keep_head(monkeypatch, tmp_path):
    """The automatic compaction hook must pass keep_head via CompressionConfig.

    Regression test: hook.py constructed CompressionConfig without keep_head,
    so it defaulted to 0 while the manual /compact auto handler used
    _get_keep_head(). This caused automatic and manual compaction to behave
    inconsistently, with automatic compaction failing to preserve head messages.
    """
    from unittest.mock import MagicMock, patch

    import gptme.tools.autocompact.hook as hook_module
    from gptme.tools.autocompact.hook import autocompact_hook

    msgs = [
        Message("system", "System prompt"),
        Message("user", "word " * 200),
        Message("system", "tool result " * 200),
    ]

    mock_manager = MagicMock()
    mock_manager.logdir = tmp_path
    mock_manager.log.messages = msgs
    # Reset rate-limiting timer so the hook doesn't short-circuit
    hook_module._last_autocompact_attempt.clear()

    captured_keep_head: dict = {}
    mock_provider = MagicMock()

    def fake_compress(messages, config):
        import hashlib

        from gptme.tools.autocompact.context_provider import CompactionResult

        captured_keep_head["value"] = config.keep_head
        msgs = list(messages)
        return CompactionResult(
            messages=msgs,
            source_digest=hashlib.sha256(b"test").hexdigest(),
            covered_through=len(msgs) - 1,
        )

    mock_provider.compress.side_effect = fake_compress

    with (
        patch(
            "gptme.tools.autocompact.hook.should_auto_compact",
            return_value="rule_based",
        ),
        patch(
            "gptme.tools.autocompact.hook.get_context_provider",
            return_value=mock_provider,
        ),
        patch("gptme.tools.autocompact.hook.get_default_model", return_value=None),
        patch("gptme.config.get_config") as mock_get_config,
        patch("gptme.tools.autocompact.hook.trigger_hook", return_value=iter([])),
    ):
        mock_cfg = MagicMock()
        mock_cfg.get_env.return_value = "3"
        mock_get_config.return_value = mock_cfg

        list(autocompact_hook(mock_manager))

    assert captured_keep_head.get("value") == 3, (
        f"Expected keep_head=3 from env override, got {captured_keep_head.get('value')}; "
        "hook.py must call _get_keep_head() and pass it as CompressionConfig.keep_head"
    )


@pytest.mark.parametrize(
    "scenario", ["stale-cooldown", "cooldown-overflow", "latch-overflow"]
)
def test_autocompact_concurrent_pruning(
    scenario: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Two conversations can prune the same snapshot without aborting the hook."""
    from gptme.logmanager import LogManager
    from gptme.tools.autocompact import hook

    barrier = Barrier(2, timeout=5)

    class CooldownEntries(dict[tuple[str, str], tuple[float, int]]):
        def items(self) -> "dict_items[tuple[str, str], tuple[float, int]]":
            snapshot = self.copy().items()
            # Synchronize after both the expiry scan and the overflow snapshot.
            barrier.wait()
            return snapshot

    class LatchEntries(dict[tuple[str, str], int]):
        def __len__(self) -> int:
            size = super().__len__()
            # Both callers must compute the same overflow after taking a key snapshot.
            barrier.wait()
            return size

    now = 1_000_000.0
    oldest = ("/conv/oldest", "main")
    retained = ("/conv/retained", "main")
    newest = ("/conv/newest", "main")
    expected_attempts: dict[tuple[str, str], tuple[float, int]] = {}
    expected_latches: dict[tuple[str, str], int] = {}
    if scenario == "latch-overflow":
        attempts: dict[tuple[str, str], tuple[float, int]] = {}
        latches: dict[tuple[str, str], int] = LatchEntries(
            {oldest: 3, retained: 5, newest: 7}
        )
        expected_latches = {retained: 5, newest: 7}
    else:
        interval = hook._autocompact_min_interval
        cutoff = now - interval
        if scenario == "stale-cooldown":
            oldest_time, retained_time = cutoff - 1, cutoff
        else:
            oldest_time, retained_time = cutoff, cutoff + 1
        expected_attempts = {
            retained: (retained_time, 5),
            newest: (now, 7),
        }
        attempts = CooldownEntries(
            {
                retained: expected_attempts[retained],
                oldest: (oldest_time, 3),
                newest: (now, 7),
            }
        )
        latches = {}
    monkeypatch.setattr(hook, "_last_autocompact_attempt", attempts)
    monkeypatch.setattr(hook, "_failed_summarize", latches)
    monkeypatch.setattr(hook, "_MAX_TRACKED_CONVERSATIONS", 2)
    monkeypatch.setattr(hook, "time", SimpleNamespace(time=lambda: now))

    managers = [
        LogManager([Message("user", "Hello")], logdir=tmp_path / f"session-{i}")
        for i in range(2)
    ]
    with ThreadPoolExecutor(max_workers=2) as executor:
        futures = [executor.submit(list, hook.autocompact_hook(m)) for m in managers]
        assert [future.result() for future in futures] == [[], []]

    assert dict(dict.items(attempts)) == expected_attempts
    assert dict(dict.items(latches)) == expected_latches


def test_autocompact_throttle_is_per_conversation(monkeypatch):
    """A compact on one conversation must not skip a sibling's budget check."""
    from unittest.mock import MagicMock, patch

    import gptme.tools.autocompact.hook as hook_module
    from gptme.tools.autocompact.hook import autocompact_hook

    hook_module._last_autocompact_attempt.clear()
    monkeypatch.setattr(hook_module, "_autocompact_min_interval", 60)

    def make_manager(logdir: str, n: int = 3) -> MagicMock:
        manager = MagicMock()
        manager.logdir = logdir
        manager.log.messages = [Message("user", f"m{i}") for i in range(n)]
        return manager

    first = make_manager("/tmp/conv-a")
    second = make_manager("/tmp/conv-b")

    with (
        patch(
            "gptme.tools.autocompact.hook.should_auto_compact",
            return_value="none",
        ) as should_compact,
        patch("gptme.tools.autocompact.hook.get_default_model", return_value=None),
    ):
        # First conversation records no attempt because action is none, so
        # seed the guard as if it just compacted.
        hook_module._last_autocompact_attempt[
            (str(first.logdir), first.current_branch)
        ] = (
            time.time(),
            len(first.log.messages),
        )
        list(autocompact_hook(second))

    assert should_compact.called, (
        "Sibling conversation must still run should_auto_compact "
        "while another conversation is inside the reentrancy window"
    )


def test_autocompact_throttle_allows_retry_when_log_grows(monkeypatch):
    """Tool results appended inside the interval must not be skipped."""
    from unittest.mock import MagicMock, patch

    import gptme.tools.autocompact.hook as hook_module
    from gptme.tools.autocompact.hook import autocompact_hook

    hook_module._last_autocompact_attempt.clear()
    monkeypatch.setattr(hook_module, "_autocompact_min_interval", 60)

    manager = MagicMock()
    manager.logdir = "/tmp/conv-grow"
    manager.log.messages = [Message("user", "one"), Message("assistant", "two")]
    manager.current_branch = "main"
    hook_module._last_autocompact_attempt[
        (str(manager.logdir), manager.current_branch)
    ] = (
        time.time(),
        2,
    )
    manager.log.messages = [
        Message("user", "one"),
        Message("assistant", "two"),
        Message("system", "huge tool result"),
    ]

    with (
        patch(
            "gptme.tools.autocompact.hook.should_auto_compact",
            return_value="none",
        ) as should_compact,
        patch("gptme.tools.autocompact.hook.get_default_model", return_value=None),
    ):
        list(autocompact_hook(manager))

    assert should_compact.called


def test_autocompact_throttle_allows_retry_after_failed_compaction(monkeypatch):
    """Failed compaction must not suppress retry for the same message count.

    Regression: before the fix, _last_autocompact_attempt was recorded before
    provider.compress() ran. A compress() exception left the record set, so the
    next call with the same conversation and message count was throttled for 60s
    even though no compaction had succeeded.
    """
    from unittest.mock import MagicMock, patch

    import gptme.tools.autocompact.hook as hook_module
    from gptme.tools.autocompact.hook import autocompact_hook

    hook_module._last_autocompact_attempt.clear()
    monkeypatch.setattr(hook_module, "_autocompact_min_interval", 60)

    msgs = [Message("user", f"m{i}") for i in range(3)]
    manager = MagicMock()
    manager.logdir = "/tmp/conv-fail-retry"
    manager.current_branch = "master"
    manager.log.messages = msgs

    mock_provider = MagicMock()
    mock_provider.compress.side_effect = RuntimeError("provider down")

    with (
        patch(
            "gptme.tools.autocompact.hook.should_auto_compact",
            return_value="rule_based",
        ) as should_compact,
        patch(
            "gptme.tools.autocompact.hook.get_context_provider",
            return_value=mock_provider,
        ),
        patch("gptme.tools.autocompact.hook.get_default_model", return_value=None),
    ):
        # First call — compress() raises; hook must swallow the exception
        list(autocompact_hook(manager))

        # Attempt must NOT be recorded for a failed compaction
        conv_key = (str(manager.logdir), manager.current_branch)
        assert conv_key not in hook_module._last_autocompact_attempt, (
            "A failed compaction must not populate _last_autocompact_attempt; "
            "the retry window should remain open"
        )

        should_compact.reset_mock()

        # Second call with identical messages — must NOT be throttled
        list(autocompact_hook(manager))

    assert should_compact.called, (
        "should_auto_compact must be called on retry after a failed compaction "
        "with unchanged message count — no premature throttle should apply"
    )


def test_autocompact_summarize_stale_does_not_throttle(monkeypatch):
    """A discarded stale summarize must not populate the cooldown.

    Regression: the summarize branch recorded _last_autocompact_attempt after
    `yield from _resume_via_llm`, including the stale-discard early return.
    The next unchanged-length attempt was then throttled for 60s even though
    no compaction applied.
    """
    from unittest.mock import MagicMock, patch

    import gptme.tools.autocompact.hook as hook_module
    from gptme.tools.autocompact.hook import autocompact_hook

    hook_module._last_autocompact_attempt.clear()
    monkeypatch.setattr(hook_module, "_autocompact_min_interval", 60)

    msgs = [Message("user", f"m{i}") for i in range(3)]
    manager = MagicMock()
    manager.logdir = "/tmp/conv-stale-summarize"
    manager.current_branch = "master"
    manager.log.messages = msgs
    manager.workspace = None

    def fake_resume(*args, **kwargs):
        yield Message(
            "system",
            "Skipped stale auto-summarize: the conversation changed while "
            "the summary was generating.",
            hide=True,
        )
        return (False, "summarize")

    with (
        patch(
            "gptme.tools.autocompact.hook.should_auto_compact",
            return_value="summarize",
        ) as should_compact,
        patch(
            "gptme.tools.autocompact.hook._resume_via_llm",
            side_effect=fake_resume,
        ),
        patch("gptme.tools.autocompact.hook.get_default_model") as mock_model,
        patch("gptme.tools.autocompact.hook.get_project_config", return_value=None),
        patch(
            "gptme.tools.autocompact.hook.append_compaction_event",
        ) as mock_event,
        patch("gptme.tools.autocompact.hook.trigger_hook", return_value=iter([])),
    ):
        mock_m = MagicMock()
        mock_m.model = "gpt-4"
        mock_m.full = "openai/gpt-4"
        mock_m.context_budget = None
        mock_m.context = 200_000
        mock_m.max_output = 8192
        mock_model.return_value = mock_m

        list(autocompact_hook(manager))

        conv_key = (str(manager.logdir), manager.current_branch)
        assert conv_key not in hook_module._last_autocompact_attempt, (
            "A discarded summarize must not populate _last_autocompact_attempt; "
            "the retry window should remain open"
        )
        mock_event.assert_not_called()

        should_compact.reset_mock()
        list(autocompact_hook(manager))

    assert should_compact.called, (
        "should_auto_compact must be called on retry after a stale summarize "
        "with unchanged message count — no premature throttle should apply"
    )


def test_get_keep_head_negative_falls_back_to_default(monkeypatch):
    """_get_keep_head must treat negative env values as invalid and return the configured default.

    A user setting GPTME_AUTOCOMPACT_KEEP_HEAD=-1 might expect head retention to fall
    back to the default (2), not to be silently disabled. The old code returned
    max(0, int(raw)) = 0 for negatives, defeating head protection.
    """
    from gptme.tools.autocompact.config import _get_keep_head

    monkeypatch.setenv("GPTME_AUTOCOMPACT_KEEP_HEAD", "-1")
    result = _get_keep_head()

    assert result == 2, (
        f"Negative GPTME_AUTOCOMPACT_KEEP_HEAD=-1 should fall back to default 2, got {result}"
    )


def test_keep_head_success_path_pins_head_messages():
    """keep_head messages must be pinned on ALL yield paths, including early-return and success.

    Two paths previously missed pinning:
    1. Early-return path (log already fits in budget — no compaction needed).
    2. Success path (compaction brought final_tokens <= limit).

    Without pinning, a downstream limit_log call (e.g. in prepare_messages)
    could still drop the protected head messages because limit_log only preserves
    initial-system and pinned=True messages.

    Fix: pin the first keep_head messages on every yield path.
    """
    from gptme.tools.autocompact.engine import auto_compact_log

    model = get_default_model() or get_model("gpt-4")
    # Build a log with a massive tool result that phase-2 truncates, bringing
    # final_tokens <= limit so the SUCCESS path fires (not the fallback).
    target_tokens = max(2100, int(0.85 * model.context))
    words = [f"file_{i}.txt" for i in range(target_tokens // 2)]
    massive = "\n".join(words)
    head1 = "SYSTEM PROMPT — must be pinned"
    head2 = "USER TASK — must be pinned"

    messages = [
        Message("system", head1, datetime.now(tz=timezone.utc)),
        Message("user", head2, datetime.now(tz=timezone.utc)),
        Message(
            "assistant",
            "```shell\nfind /usr -type f\n```",
            datetime.now(tz=timezone.utc),
        ),
        Message("system", massive, datetime.now(tz=timezone.utc)),
    ]

    # Phase-2 truncates the massive tail; final_tokens <= limit → success path
    compacted = list(auto_compact_log(messages, keep_head=2))

    assert len(compacted) >= 2
    assert compacted[0].content == head1
    assert compacted[1].content == head2
    assert compacted[0].pinned, (
        "head[0] must be pinned so downstream limit_log skips it"
    )
    assert compacted[1].pinned, (
        "head[1] must be pinned so downstream limit_log skips it"
    )
    # Non-head messages must NOT be pinned
    for m in compacted[2:]:
        assert not m.pinned, f"non-head message should not be pinned: {m.content[:30]}"


# Tests for improved mode naming (issue #3618)


def test_cmd_compact_default_mode_is_summarize():
    """Plain /compact summarizes: trim often frees little (it is opt-in)."""
    from unittest.mock import MagicMock, patch

    from gptme.tools.autocompact.handlers import cmd_compact_handler

    mock_ctx = MagicMock()
    mock_ctx.args = []
    mock_ctx.manager.log.messages = [
        Message("user", "hi"),
        Message("assistant", "hello"),
    ]

    with patch("gptme.tools.autocompact.handlers._compact_summarize") as mock_s:
        mock_s.return_value = iter([Message("system", "summarized")])
        list(cmd_compact_handler(mock_ctx))

    mock_s.assert_called_once()


def _real_compact_ctx(tmp_path, args: list[str], history: list[Message]):
    """A /compact command context over a real LogManager, the command message
    appended last as the chat loop does."""
    from unittest.mock import MagicMock

    from gptme.logmanager import LogManager

    manager = LogManager(
        [*history, Message("user", " ".join(["/compact", *args]))],
        logdir=tmp_path / "conversation",
    )
    ctx = MagicMock()
    ctx.manager = manager
    ctx.args = args
    return ctx


_HISTORY = [
    Message("system", "system prompt"),
    Message("user", "question"),
    Message("assistant", "the last answer"),
]


@pytest.mark.parametrize("args", [[], ["summarize"], ["resume"]])
def test_cmd_compact_summarize_keeps_last_message(tmp_path, monkeypatch, args):
    """The summarizer sees the whole conversation, up to its last message.
    (The command undoes itself; slicing off one more dropped the last reply.)"""
    from gptme.logmanager import Log
    from gptme.tools.autocompact.handlers import cmd_compact_handler

    seen: list[list[str]] = []

    def fake_resume(mgr, msgs, **kwargs):
        seen.append([m.content for m in msgs])
        mgr.log = Log([Message("assistant", "checkpoint"), *msgs[-1:]])
        yield Message("system", "compacted")
        return True, "summarize"

    monkeypatch.setattr("gptme.tools.autocompact.handlers._resume_via_llm", fake_resume)
    list(cmd_compact_handler(_real_compact_ctx(tmp_path, args, _HISTORY)))

    assert seen == [[m.content for m in _HISTORY]]


def test_cmd_compact_trim_keeps_last_message(tmp_path, monkeypatch):
    """A trim that shortens the log is saved, and still ends with the last answer."""
    from types import SimpleNamespace

    from gptme.tools.autocompact.handlers import cmd_compact_handler

    monkeypatch.setattr(
        "gptme.tools.autocompact.handlers.should_auto_compact",
        lambda msgs, **kw: "rule_based",
    )

    class ShorteningProvider:
        def compress(self, msgs, config):
            return SimpleNamespace(
                messages=[
                    m.replace(content="[truncated]") if "huge" in m.content else m
                    for m in msgs
                ]
            )

    monkeypatch.setattr(
        "gptme.tools.autocompact.handlers.get_context_provider",
        lambda name: ShorteningProvider(),
    )
    history = [
        Message("system", "system prompt"),
        Message("user", "question"),
        Message("system", "huge tool output " * 1000),
        Message("assistant", "the last answer"),
    ]
    ctx = _real_compact_ctx(tmp_path, ["trim"], history)
    results = list(cmd_compact_handler(ctx))

    assert "Trim compaction completed" in results[-1].content
    contents = [m.content for m in ctx.manager.log.messages]
    assert contents == ["system prompt", "question", "[truncated]", "the last answer"]


def test_cmd_compact_trim_that_frees_nothing_leaves_log_unchanged(
    tmp_path, monkeypatch
):
    """No '✅ … 0.0% reduction': say nothing was freed and keep the log."""
    from gptme.tools.autocompact.handlers import cmd_compact_handler

    monkeypatch.setattr(
        "gptme.tools.autocompact.handlers.should_auto_compact",
        lambda msgs, **kw: "rule_based",
    )
    ctx = _real_compact_ctx(tmp_path, ["trim"], _HISTORY)
    results = list(cmd_compact_handler(ctx))

    assert [m.content for m in ctx.manager.log.messages] == [
        m.content for m in _HISTORY
    ]
    assert len(results) == 1
    assert "freed nothing" in results[0].content
    assert "✅" not in results[0].content
    assert not (ctx.manager.logdir / "compaction.jsonl").exists()


def test_cmd_compact_trim_mode_explicit():
    """Explicit /compact trim dispatches to trim path."""
    from unittest.mock import MagicMock, patch

    from gptme.tools.autocompact.handlers import cmd_compact_handler

    mock_ctx = MagicMock()
    mock_ctx.args = ["trim"]
    mock_ctx.manager.log.messages = [
        Message("user", "hi"),
        Message("user", "/compact trim"),
    ]

    with patch(
        "gptme.tools.autocompact.handlers.should_auto_compact",
        return_value="none",
    ):
        results = list(cmd_compact_handler(mock_ctx))

    assert any("Trim compaction not needed" in msg.content for msg in results)


def test_cmd_compact_summarize_mode():
    """Explicit /compact summarize dispatches to LLM summarize path."""
    from unittest.mock import MagicMock, patch

    from gptme.tools.autocompact.handlers import cmd_compact_handler

    mock_ctx = MagicMock()
    mock_ctx.args = ["summarize"]
    mock_ctx.manager.log.messages = [
        Message("user", "hi"),
        Message("user", "/compact summarize"),
    ]

    with patch("gptme.tools.autocompact.handlers._compact_summarize") as mock_summarize:
        mock_summarize.return_value = iter([Message("system", "summarized")])
        list(cmd_compact_handler(mock_ctx))

    mock_summarize.assert_called_once()


def test_cmd_compact_deprecated_auto_emits_warning():
    """Deprecated /compact auto emits a deprecation warning message."""
    from unittest.mock import MagicMock, patch

    from gptme.tools.autocompact.handlers import cmd_compact_handler

    mock_ctx = MagicMock()
    mock_ctx.args = ["auto"]
    mock_ctx.manager.log.messages = [
        Message("user", "hi"),
        Message("user", "/compact auto"),
    ]

    with patch(
        "gptme.tools.autocompact.handlers.should_auto_compact",
        return_value="none",
    ):
        results = list(cmd_compact_handler(mock_ctx))

    # First message must be the deprecation warning
    assert len(results) >= 1
    assert "deprecated" in results[0].content.lower()
    assert "trim" in results[0].content


def test_cmd_compact_deprecated_resume_emits_warning():
    """Deprecated /compact resume emits a deprecation warning message."""
    from unittest.mock import MagicMock, patch

    from gptme.tools.autocompact.handlers import cmd_compact_handler

    mock_ctx = MagicMock()
    mock_ctx.args = ["resume"]
    mock_ctx.manager.log.messages = [
        Message("user", "hi"),
        Message("user", "/compact resume"),
    ]

    with patch("gptme.tools.autocompact.handlers._compact_summarize") as mock_s:
        mock_s.return_value = iter([Message("system", "done")])
        results = list(cmd_compact_handler(mock_ctx))

    assert len(results) >= 1
    assert "deprecated" in results[0].content.lower()
    assert "summarize" in results[0].content
    mock_s.assert_called_once()


def test_cmd_compact_invalid_mode_error():
    """Unknown mode name yields a clear error with new mode names."""
    from unittest.mock import MagicMock

    from gptme.tools.autocompact.handlers import cmd_compact_handler

    mock_ctx = MagicMock()
    mock_ctx.args = ["bogus"]
    mock_ctx.manager.log.messages = [
        Message("user", "/compact bogus"),
    ]

    results = list(cmd_compact_handler(mock_ctx))

    assert len(results) == 1
    assert "Invalid compact method" in results[0].content
    assert "trim" in results[0].content
    assert "summarize" in results[0].content


def test_compaction_event_log_round_trip(tmp_path):
    from gptme.tools.autocompact.events import (
        append_compaction_event,
        read_compaction_events,
    )

    append_compaction_event(
        tmp_path,
        trigger="manual",
        method="trim",
        tokens_before=100,
        tokens_after=60,
        messages_before=5,
        messages_after=3,
        elapsed_seconds=0.25,
    )

    events = read_compaction_events(tmp_path)
    assert len(events) == 1
    assert events[0]["trigger"] == "manual"
    assert events[0]["method"] == "trim"
    assert events[0]["tokens"] == {
        "before_estimated": 100,
        "after_estimated": 60,
    }
    assert events[0]["savings"] == {"tokens": 40, "ratio": 0.4}
    assert events[0]["elapsed_seconds"] == 0.25


def test_compaction_event_lock_registry_releases_unused_paths(tmp_path):
    import gc

    from gptme.tools.autocompact import events

    events.append_compaction_event(
        tmp_path,
        trigger="manual",
        method="trim",
        tokens_before=100,
        tokens_after=60,
        messages_before=5,
        messages_after=3,
        elapsed_seconds=0.25,
    )

    gc.collect()
    assert not events._event_locks


def test_manual_trim_writes_compaction_event(tmp_path, monkeypatch):
    from unittest.mock import MagicMock

    from gptme.logmanager import LogManager
    from gptme.tools.autocompact.events import read_compaction_events
    from gptme.tools.autocompact.handlers import _compact_trim

    manager = LogManager(
        [
            Message("system", "system prompt"),
            Message("user", "task"),
            Message("system", "large output " * 100),
        ],
        logdir=tmp_path / "conversation",
    )
    ctx = MagicMock()
    ctx.manager = manager
    compacted = manager.log.messages[:2]
    monkeypatch.setattr(
        "gptme.tools.autocompact.handlers.should_auto_compact",
        lambda _msgs, **_kw: "rule_based",
    )
    provider = MagicMock()
    provider.compress.return_value.messages = compacted
    monkeypatch.setattr(
        "gptme.tools.autocompact.handlers.get_context_provider",
        lambda _name: provider,
    )

    list(_compact_trim(ctx, manager.log.messages))

    events = read_compaction_events(manager.logdir)
    assert len(events) == 1
    assert events[0]["trigger"] == "manual"
    assert events[0]["method"] == "trim"
    assert events[0]["messages"] == {"before": 3, "after": 2}


def test_manual_trim_keeps_master_log_and_recovery_refs(tmp_path, monkeypatch):
    """Manual trim must not rewrite the master log its recovery refs point into."""
    # The test relies on the default head retention; pin it against the host env.
    monkeypatch.setenv("GPTME_AUTOCOMPACT_KEEP_HEAD", "2")
    import json
    import re
    from contextvars import ContextVar
    from pathlib import Path
    from unittest.mock import MagicMock

    from gptme.llm.models import set_default_model
    from gptme.logmanager import LogManager
    from gptme.tools.autocompact.handlers import _compact_trim

    # Keep the real model lookup throughout compression without leaking its state.
    monkeypatch.setattr(
        "gptme.llm.models.resolution._default_model_var",
        ContextVar("test_default_model", default=None),
    )
    set_default_model("openai/gpt-4")
    original = " ".join(
        f"Sentence number {i} explains detail alpha{i} beta{i} gamma{i}."
        for i in range(400)
    )
    manager = LogManager(
        [
            Message("system", "system prompt"),
            Message("user", "explain it"),
            Message("assistant", original),
            Message("user", "now run it"),
            Message("assistant", "ok"),
            Message("user", "thanks"),
            Message("assistant", "the last answer"),
        ],
        logdir=tmp_path / "conv",
    )
    manager.write()
    ctx = MagicMock()
    ctx.manager = manager
    ctx.args = ["trim"]

    out = list(_compact_trim(ctx, manager.log.messages))
    assert "Trim compaction completed" in out[-1].content

    compacted = manager.log.messages[2].content
    assert compacted != original
    m = re.search(r"Master context: (\S+) \(bytes (\d+)-(\d+)\)", compacted)
    assert m, compacted[-400:]
    data = Path(m.group(1)).read_bytes()[int(m.group(2)) : int(m.group(3))]
    assert json.dumps(original) in data.decode(errors="replace")


def test_manual_summarize_writes_compaction_event(tmp_path, monkeypatch):
    from unittest.mock import MagicMock

    from gptme.logmanager import Log, LogManager
    from gptme.tools.autocompact.events import read_compaction_events
    from gptme.tools.autocompact.handlers import _compact_summarize

    messages = [Message("system", "system prompt"), Message("user", "task")]
    manager = LogManager(messages, logdir=tmp_path / "conversation")
    ctx = MagicMock()
    ctx.manager = manager

    def fake_resume(
        active_manager,
        _msgs,
        *,
        use_view_branch,
        compact_instructions=None,
        keep_recent_tokens=20_000,
        keep_head=0,
    ):
        assert use_view_branch is False
        active_manager.log = Log([Message("system", "summary")])
        yield Message("system", "done")
        return (True, "summarize")

    monkeypatch.setattr("gptme.tools.autocompact.handlers._resume_via_llm", fake_resume)

    list(_compact_summarize(ctx, messages))

    events = read_compaction_events(manager.logdir)
    assert len(events) == 1
    assert events[0]["trigger"] == "manual"
    assert events[0]["method"] == "summarize"
    assert events[0]["messages"] == {"before": 2, "after": 1}


def test_manual_summarize_writes_chunked_event_when_chunks_used(tmp_path, monkeypatch):
    """When _resume_via_llm returns method='chunked', the event records method='chunked'."""
    from unittest.mock import MagicMock

    from gptme.logmanager import Log, LogManager
    from gptme.tools.autocompact.events import read_compaction_events
    from gptme.tools.autocompact.handlers import _compact_summarize

    messages = [Message("system", "system prompt"), Message("user", "task")]
    manager = LogManager(messages, logdir=tmp_path / "conversation")
    ctx = MagicMock()
    ctx.manager = manager

    def fake_resume_chunked(
        active_manager,
        _msgs,
        *,
        use_view_branch,
        compact_instructions=None,
        keep_recent_tokens=20_000,
        keep_head=0,
    ):
        active_manager.log = Log([Message("system", "summary")])
        yield Message("system", "done")
        return (True, "chunked")

    monkeypatch.setattr(
        "gptme.tools.autocompact.handlers._resume_via_llm", fake_resume_chunked
    )

    list(_compact_summarize(ctx, messages))

    events = read_compaction_events(manager.logdir)
    assert len(events) == 1
    assert events[0]["trigger"] == "manual"
    assert events[0]["method"] == "chunked"
    assert events[0]["messages"] == {"before": 2, "after": 1}


def test_manual_summarize_skips_event_when_resume_not_applied(tmp_path, monkeypatch):
    """A False return from _resume_via_llm must not write a summarize event.

    Too-few-messages / no-model early exits yield a status message and return
    False without replacing the log. Recording a compaction event in that case
    claims a summarize that never happened.
    """
    from unittest.mock import MagicMock

    from gptme.logmanager import LogManager
    from gptme.tools.autocompact.events import read_compaction_events
    from gptme.tools.autocompact.handlers import _compact_summarize

    messages = [Message("system", "system prompt"), Message("user", "task")]
    manager = LogManager(messages, logdir=tmp_path / "conversation")
    ctx = MagicMock()
    ctx.manager = manager

    def fake_resume(*args, **kwargs):
        yield Message(
            "system", "Not enough conversation history to create a meaningful resume."
        )
        return (False, "summarize")

    monkeypatch.setattr("gptme.tools.autocompact.handlers._resume_via_llm", fake_resume)

    list(_compact_summarize(ctx, messages))

    assert read_compaction_events(manager.logdir) == []


def test_compact_trim_handler_honors_env_keep_head(monkeypatch):
    """The /compact trim handler must use _get_keep_head(), not a hardcoded default.

    When GPTME_AUTOCOMPACT_KEEP_HEAD differs from the AutoCompactConfig default,
    the handler must pass the env value — not the dataclass default — to
    auto_compact_log.  This is the equivalent of test_compact_auto_handler_honors_env_keep_head
    but using the new canonical name _compact_trim.
    """
    from unittest.mock import MagicMock, patch

    from gptme.tools.autocompact.handlers import _compact_trim

    mock_logdir = MagicMock()
    mock_ctx = MagicMock()
    mock_ctx.manager.logdir = mock_logdir

    msgs = [
        Message("system", "System prompt"),
        Message("user", "word " * 200),
        Message("system", "tool result " * 200),
    ]

    captured_keep_head = {}

    def fake_auto_compact_log(log, logdir=None, keep_head=0, **kw):
        captured_keep_head["value"] = keep_head
        yield from log

    with (
        patch(
            "gptme.tools.autocompact.handlers.should_auto_compact",
            return_value="rule_based",
        ),
        patch(
            "gptme.tools.autocompact.engine.auto_compact_log",
            side_effect=fake_auto_compact_log,
        ),
        patch("gptme.tools.autocompact.handlers.get_default_model", return_value=None),
        patch("gptme.config.get_config") as mock_get_config,
    ):
        mock_cfg = MagicMock()
        mock_cfg.get_env.return_value = "7"
        mock_get_config.return_value = mock_cfg

        list(_compact_trim(mock_ctx, msgs))

    assert captured_keep_head.get("value") == 7, (
        f"Expected keep_head=7 from env override, got {captured_keep_head.get('value')}"
    )


def test_cli_post_tool_compaction_appends_hook_messages(monkeypatch):
    """The CLI chat loop must run compaction after tool results, like the server.

    Regression test: TURN_POST fires only after the final assistant message of
    a turn, so a large tool result appended mid-turn used to ride the
    continuation request past the context budget with only limit_log as a
    last-resort guard. The CLI now mirrors the server's
    _compact_after_tool_results between steps.
    """
    from unittest.mock import MagicMock, patch

    from gptme.chat import _run_post_tool_compaction
    from gptme.hooks import StopPropagation
    from gptme.message import Message

    manager = MagicMock()
    appended: list = []
    manager.append.side_effect = appended.append

    hook_msgs = [
        Message("system", "compaction notice"),
        StopPropagation(),
        Message("system", "after stop"),
    ]

    with patch(
        "gptme.tools.autocompact.hook.autocompact_hook",
        return_value=iter(hook_msgs),
    ):
        _run_post_tool_compaction(manager)

    assert [m.content for m in appended] == ["compaction notice", "after stop"], (
        "The StopPropagation sentinel itself must not be appended to the log "
        "(matching the server's _compact_after_tool_results behavior)"
    )


def test_cli_post_tool_compaction_swallows_hook_errors(monkeypatch):
    """A compaction failure must not kill the CLI chat loop."""
    from unittest.mock import MagicMock, patch

    from gptme.chat import _run_post_tool_compaction

    manager = MagicMock()

    with patch(
        "gptme.tools.autocompact.hook.autocompact_hook",
        side_effect=RuntimeError("boom"),
    ):
        # Must not raise
        _run_post_tool_compaction(manager)

    manager.append.assert_not_called()


def test_cli_post_tool_compaction_reports_view_switch():
    """_run_post_tool_compaction must report whether the view was switched.

    Regression test (Greptile P1): when compaction replaces the active view
    mid-turn, the resumed log ends with the summary resume instead of the
    assistant's tool call, so the chat loop's content-based continuation check
    would end the turn without making the continuation request. The loop
    relies on this return value to keep the pre-compaction decision.
    """
    from unittest.mock import MagicMock, patch

    from gptme.chat import _run_post_tool_compaction

    manager = MagicMock()
    manager.current_view = "view-a"

    # No compaction (hook yields nothing): same view → False
    with patch("gptme.tools.autocompact.hook.autocompact_hook", return_value=iter([])):
        assert _run_post_tool_compaction(manager) is False

    # Compaction switches the view → True
    def switching_hook(manager):
        manager.current_view = "view-b"
        return iter([])

    with patch(
        "gptme.tools.autocompact.hook.autocompact_hook", side_effect=switching_hook
    ):
        assert _run_post_tool_compaction(manager) is True


def test_has_pending_tooluse_detects_runnable_tool_call():
    from gptme.chat import _has_pending_tooluse
    from gptme.logmanager import Log
    from gptme.message import Message

    log = Log(
        [
            Message("user", "run this"),
            Message("assistant", "```shell\necho hi\n```"),
        ]
    )
    assert _has_pending_tooluse(log) is True

    log_plain = Log(
        [
            Message("user", "hi"),
            Message("assistant", "All done, nothing left to run."),
        ]
    )
    assert _has_pending_tooluse(log_plain) is False


# --- Phase 1.5a safety fixes (gptme/gptme#3812) ---


def test_pending_tool_guard_ignores_ui_only_messages():
    """UI-only status messages must not count as tool results (Phase 1.5a).

    A hook notice between the tool call and its result previously satisfied the
    markdown fallback count, letting compaction orphan the pending result.
    """
    from gptme.tools.autocompact.hook import _has_pending_tool_calls

    msgs = [
        Message("user", "run this"),
        Message("assistant", "```shell\necho hi\n```"),
        Message("system", "hook notice", ui_only=True),
    ]
    assert _has_pending_tool_calls(msgs) is True

    # With the real result present, the call is answered even with UI-only
    # noise in between.
    msgs_answered = [
        Message("user", "run this"),
        Message("assistant", "```shell\necho hi\n```"),
        Message("system", "hook notice", ui_only=True),
        Message("system", "Ran shell command"),
    ]
    assert _has_pending_tool_calls(msgs_answered) is False


def test_pending_tool_guard_ignores_intervening_user_messages():
    """A user turn between a markdown tool call and its result is not an answer.

    The markdown fallback counts system result messages, not "any non-ui_only
    message". A user interrupt/follow-up would otherwise satisfy
    ``len(results) >= len(calls)`` and let compaction orphan the pending result.
    """
    from gptme.tools.autocompact.hook import _has_pending_tool_calls

    msgs = [
        Message("user", "run this"),
        Message("assistant", "```shell\necho hi\n```"),
        Message("user", "wait, actually don't"),
    ]
    assert _has_pending_tool_calls(msgs) is True

    msgs_answered = [
        Message("user", "run this"),
        Message("assistant", "```shell\necho hi\n```"),
        Message("user", "wait, actually don't"),
        Message("system", "Ran shell command"),
    ]
    assert _has_pending_tool_calls(msgs_answered) is False


def test_auto_compact_does_not_strip_reasoning_by_default():
    """Age-based reasoning stripping must be off by default (Phase 1.5a).

    Stripping edits the provider-visible prefix before retained signed thinking
    blocks, invalidating Anthropic signatures and dropping DeepSeek/Kimi
    ``reasoning_content`` on retained tool turns.
    """
    msgs = [
        Message(
            "user",
            f"message {i} <think>old reasoning {i}</think>",
            datetime.now(tz=timezone.utc),
        )
        for i in range(8)
    ]

    # Force the compaction path. Without a low limit, 8 short messages sit
    # under the default 80% context budget and early-return unchanged — the
    # test would pass even if default stripping were still enabled.
    compacted = list(auto_compact_log(msgs, limit=1))

    assert all("<think>" in m.content for m in compacted), (
        "Default compaction must not strip reasoning; pass "
        "reasoning_strip_age_threshold to opt in"
    )

    # Opting in restores the old behavior.
    opted_in = list(auto_compact_log(msgs, limit=1, reasoning_strip_age_threshold=2))
    assert any("<think>" not in m.content for m in opted_in)


def test_compress_content_preserves_think_blocks_verbatim():
    """compress_content must treat inline reasoning as opaque text."""
    from gptme.tools.autocompact.scoring import compress_content

    think = "<think>step one. step two. step three. signature-critical</think>"
    body = ". ".join(f"Sentence number {i} about the task" for i in range(20))
    content = f"{body}. {think} A final sentence."

    compressed = compress_content(content, target_ratio=0.5)

    assert think in compressed, (
        "Think block must survive compression byte-for-byte; rewriting it "
        "destroys the provider signature"
    )


def test_no_compaction_with_pending_tool_calls(monkeypatch):
    """Never compact while the last assistant message has unanswered tool calls."""
    from unittest.mock import MagicMock, patch

    import gptme.tools.autocompact.hook as hook_module

    hook_module._last_autocompact_attempt.clear()
    hook_module._failed_summarize.clear()
    monkeypatch.setattr(hook_module, "_autocompact_min_interval", 60)

    msgs = [
        Message("system", "System prompt"),
        Message("user", "do the thing"),
        Message("assistant", "```shell\necho hi\n```"),  # pending tool call
    ]
    manager = MagicMock()
    manager.logdir = "/tmp/conv-pending-tools"
    manager.current_branch = "master"
    manager.log.messages = msgs
    manager.current_view = "main"

    with (
        patch(
            "gptme.tools.autocompact.hook.should_auto_compact",
            return_value="summarize",
        ),
        patch("gptme.tools.autocompact.hook._resume_via_llm") as mock_resume,
    ):
        list(hook_module.autocompact_hook(manager))

    assert not mock_resume.called, "Must not compact with pending tool calls"


def test_reasoning_strip_and_tool_guard_are_not_run_when_not_pending(monkeypatch):
    """Sanity: with the tool result present the guard no longer blocks recovery."""
    from unittest.mock import MagicMock, patch

    import gptme.tools.autocompact.hook as hook_module

    hook_module._last_autocompact_attempt.clear()
    hook_module._failed_summarize.clear()
    monkeypatch.setattr(hook_module, "_autocompact_min_interval", 60)

    msgs = [
        Message("system", "System prompt"),
        Message("user", "do the thing"),
        Message("assistant", "```shell\necho hi\n```"),
        Message("system", "hi"),  # tool result answers the call
    ]
    manager = MagicMock()
    manager.logdir = "/tmp/conv-answered-tools"
    manager.current_branch = "master"
    manager.log.messages = msgs
    manager.current_view = "main"

    with (
        patch(
            "gptme.tools.autocompact.hook.should_auto_compact",
            return_value="summarize",
        ) as should_compact,
        patch(
            "gptme.tools.autocompact.hook._resume_via_llm",
            side_effect=lambda m, messages, **kw: iter([]),
        ) as mock_resume,
    ):
        out = _message_outputs(list(hook_module.autocompact_hook(manager)))

    assert should_compact.called
    assert not mock_resume.called
    assert len(out) == 1
    assert (out[0].metadata or {}).get("compaction_checkpoint_view") == "main"


def test_summarize_schedules_checkpoint_on_normal_turn_loop(monkeypatch):
    """Budget compaction must request a normal, tool-capable model turn first."""
    from unittest.mock import MagicMock, patch

    import gptme.tools.autocompact.hook as hook_module

    hook_module._last_autocompact_attempt.clear()
    hook_module._failed_summarize.clear()

    messages = [
        Message("system", "System prompt"),
        Message("user", "implement the feature"),
        Message("assistant", "I am working on it"),
    ]
    manager = MagicMock()
    manager.logdir = "/tmp/conv-checkpoint-turn"
    manager.current_branch = "master"
    manager.current_view = None
    manager.log.messages = messages

    with (
        patch(
            "gptme.tools.autocompact.hook.should_auto_compact",
            return_value="summarize",
        ),
        patch("gptme.tools.autocompact.hook.get_project_config", return_value=None),
        patch("gptme.tools.autocompact.hook._resume_via_llm") as mock_resume,
    ):
        out = _message_outputs(list(hook_module.autocompact_hook(manager)))

    assert not mock_resume.called, "checkpoint generation must use the normal turn loop"
    assert len(out) == 1
    request = out[0]
    assert request.role == "user"
    assert request.metadata == {
        "compaction_checkpoint_view": "",
        "compaction_checkpoint_needs_continuation": False,
    }
    assert "available tools" in request.content
    assert "structured checkpoint" in request.content


def test_checkpoint_turn_waits_for_tools_then_applies_final_response(monkeypatch):
    """Tool-call steps stay in the normal loop; the final response becomes the checkpoint."""
    from unittest.mock import MagicMock, patch

    import gptme.tools.autocompact.hook as hook_module

    hook_module._last_autocompact_attempt.clear()
    hook_module._failed_summarize.clear()

    original = [
        Message("system", "System prompt"),
        Message("user", "implement the feature"),
        Message("assistant", "I am working on it"),
    ]
    request = Message(
        "user",
        "Create a checkpoint",
        metadata={"compaction_checkpoint_view": ""},
    )
    tool_call = Message("assistant", "```shell\nprintf done > state.txt\n```")
    tool_result = Message("system", "Ran command: `printf done > state.txt`")
    messages = original + [request, tool_call, tool_result]

    manager = MagicMock()
    manager.logdir = "/tmp/conv-checkpoint-tools"
    manager.current_branch = "master"
    manager.current_view = None
    manager.log.messages = messages

    with (
        patch(
            "gptme.tools.autocompact.hook.should_auto_compact",
            return_value="summarize",
        ),
        patch("gptme.tools.autocompact.hook._resume_via_llm") as mock_resume,
    ):
        assert list(hook_module.autocompact_hook(manager)) == []
    assert not mock_resume.called, "a tool result is not a completed checkpoint"

    final = Message(
        "assistant",
        "## Objective\nShip the feature.\n\n## Current State\nState saved.",
    )
    manager.log.messages = messages + [final]

    def apply_checkpoint(_manager, source_messages, **kwargs):
        assert source_messages == original
        assert kwargs["checkpoint_response"] is final
        manager.current_view = "view-1"
        if False:
            yield Message("system", "unreachable")
        return (True, "summarize")

    with (
        patch(
            "gptme.tools.autocompact.hook.should_auto_compact",
            return_value="summarize",
        ),
        patch(
            "gptme.tools.autocompact.hook._resume_via_llm",
            side_effect=apply_checkpoint,
        ) as mock_resume,
        patch("gptme.tools.autocompact.hook.trigger_hook", return_value=iter([])),
    ):
        list(hook_module.autocompact_hook(manager))

    mock_resume.assert_called_once()


def test_checkpoint_request_reenters_normal_cli_step_loop(tmp_path, monkeypatch):
    """The CLI continues into a normal step after the hook queues the request."""
    import sys
    from unittest.mock import patch

    from gptme.chat import _process_message_conversation
    from gptme.logmanager import LogManager

    # import gptme.chat as chat_module would call getattr(gptme, 'chat') via
    # IMPORT_FROM bytecode, returning the cached chat *function* from the lazy
    # loader instead of the module.  Go through sys.modules directly.
    chat_module = sys.modules["gptme.chat"]

    manager = LogManager(
        [Message("system", "System prompt"), Message("user", "Do the work")],
        logdir=tmp_path / "conversation",
    )
    step_inputs: list[list[Message]] = []

    def fake_step(log, *args, **kwargs):
        step_inputs.append(list(log.messages))
        if len(step_inputs) == 1:
            return [Message("assistant", "Work completed.")]
        if len(step_inputs) == 2:
            assert step_inputs[-1][-1].role == "user"
            assert step_inputs[-1][-1].metadata == {
                "compaction_checkpoint_view": "",
                "compaction_checkpoint_needs_continuation": False,
            }
            return [
                Message("assistant", "```shell\nprintf saved > state.txt\n```"),
                Message("system", "Ran command: `printf saved > state.txt`"),
            ]
        return [Message("assistant", "## Objective\nFinish the work.")]

    applied_responses: list[Message] = []

    def apply_checkpoint(manager, source_messages, **kwargs):
        applied_responses.append(kwargs["checkpoint_response"])
        view = manager.get_next_view_name()
        manager.create_view(view, source_messages + applied_responses)
        manager.switch_view(view)
        if False:
            yield Message("system", "unreachable")
        return (True, "summarize")

    with (
        patch.object(chat_module, "step", side_effect=fake_step),
        patch.object(chat_module, "get_default_model", return_value=None),
        patch.object(chat_module, "trigger_hook", return_value=iter([])),
        patch(
            "gptme.tools.autocompact.hook.should_auto_compact",
            return_value="summarize",
        ),
        patch("gptme.tools.autocompact.hook.get_default_model", return_value=None),
        patch("gptme.tools.autocompact.hook.get_project_config", return_value=None),
        patch(
            "gptme.tools.autocompact.hook._resume_via_llm",
            side_effect=apply_checkpoint,
        ),
        patch("gptme.tools.autocompact.hook.trigger_hook", return_value=iter([])),
        patch("gptme.tools.autocompact.hook.append_compaction_event"),
    ):
        _process_message_conversation(
            manager,
            stream=False,
            tool_format="markdown",
            model="gpt-4",
        )

    assert len(step_inputs) == 3
    assert len(applied_responses) == 1
    assert applied_responses[0].content.startswith("## Objective")
    assert manager.current_view is not None


def test_failed_summarize_latches_to_trim(monkeypatch):
    """A rejected summarize must fall back to trim, not retry every tool step."""
    import hashlib
    from unittest.mock import MagicMock, patch

    import gptme.tools.autocompact.hook as hook_module
    from gptme.tools.autocompact.context_provider import CompactionResult

    hook_module._last_autocompact_attempt.clear()
    hook_module._failed_summarize.clear()
    monkeypatch.setattr(hook_module, "_autocompact_min_interval", 60)

    original = [Message("user", f"m{i}") for i in range(5)]
    msgs = original + [
        Message(
            "user",
            "Create checkpoint",
            metadata={"compaction_checkpoint_view": "main"},
        ),
        Message("assistant", "## Objective\nTest"),
    ]
    manager = MagicMock()
    manager.logdir = "/tmp/conv-latch"
    manager.current_branch = "master"
    manager.log.messages = msgs
    manager.current_view = "main"

    def rejected_resume(manager, messages, **kwargs):
        # Yield a status message but do not switch views (a rejected summarize).
        yield Message("system", "Generating...", hide=True, ui_only=True)

    mock_provider = MagicMock()
    mock_provider.compress.side_effect = lambda messages, config: CompactionResult(
        messages=list(messages),
        source_digest=hashlib.sha256(b"test").hexdigest(),
        covered_through=len(messages) - 1,
    )

    conv_key = ("/tmp/conv-latch", "master")

    with (
        patch(
            "gptme.tools.autocompact.hook.should_auto_compact",
            return_value="summarize",
        ),
        patch(
            "gptme.tools.autocompact.hook._resume_via_llm",
            side_effect=rejected_resume,
        ) as mock_resume,
        patch(
            "gptme.tools.autocompact.hook.get_context_provider",
            return_value=mock_provider,
        ),
        patch("gptme.tools.autocompact.hook.get_default_model", return_value=None),
        patch("gptme.tools.autocompact.hook.trigger_hook", return_value=iter([])),
    ):
        # 1. A rejected summarize sets the latch (no trim this step).
        out = _message_outputs(list(hook_module.autocompact_hook(manager)))
        assert conv_key in hook_module._failed_summarize
        assert not mock_provider.compress.called
        manager.log.messages.extend(out)
        mock_resume.reset_mock()
        mock_provider.reset_mock()

        # 2. Latched -> trim-only: summarize skipped, trim runs.
        list(hook_module.autocompact_hook(manager))
        assert not mock_resume.called, "Latch must suppress the summarize retry"
        assert mock_provider.compress.called, "Latch must fall back to trim"


def test_failed_summarize_latch_releases_after_growth(monkeypatch):
    """The latch releases once the conversation has grown enough to retry."""
    from unittest.mock import MagicMock, patch

    import gptme.tools.autocompact.hook as hook_module

    hook_module._last_autocompact_attempt.clear()
    hook_module._failed_summarize.clear()
    monkeypatch.setattr(hook_module, "_autocompact_min_interval", 60)

    conv_key = ("/tmp/conv-latch-growth", "master")
    n_before = 5
    msgs = [
        Message("user", f"m{i}")
        for i in range(n_before + hook_module._FAILURE_RETRY_GROWTH_MESSAGES)
    ]
    manager = MagicMock()
    manager.logdir = "/tmp/conv-latch-growth"
    manager.current_branch = "master"
    manager.log.messages = msgs
    manager.current_view = "main"
    # Pre-seed a latch from the earlier failure.
    hook_module._failed_summarize[conv_key] = n_before

    with (
        patch(
            "gptme.tools.autocompact.hook.should_auto_compact",
            return_value="summarize",
        ),
        patch(
            "gptme.tools.autocompact.hook._resume_via_llm",
            side_effect=lambda m, messages, **kw: iter([]),
        ) as mock_resume,
    ):
        out = _message_outputs(list(hook_module.autocompact_hook(manager)))

    assert conv_key not in hook_module._failed_summarize
    assert not mock_resume.called
    assert len(out) == 1
    assert (out[0].metadata or {}).get("compaction_checkpoint_view") == "main"


def test_no_compaction_with_partial_tool_results(monkeypatch):
    """A partial result set (some tools still pending) must still block compaction."""
    from unittest.mock import MagicMock, patch

    import gptme.tools.autocompact.hook as hook_module

    hook_module._last_autocompact_attempt.clear()
    hook_module._failed_summarize.clear()
    monkeypatch.setattr(hook_module, "_autocompact_min_interval", 60)

    msgs = [
        Message("system", "System prompt"),
        Message("user", "run both"),
        Message(
            "assistant",
            "```shell\necho one\n```\n```shell\necho two\n```",
        ),
        Message("system", "one"),  # only one of two results has arrived
    ]
    manager = MagicMock()
    manager.logdir = "/tmp/conv-partial-tools"
    manager.current_branch = "master"
    manager.log.messages = msgs
    manager.current_view = "main"

    with (
        patch(
            "gptme.tools.autocompact.hook.should_auto_compact",
            return_value="summarize",
        ),
        patch("gptme.tools.autocompact.hook._resume_via_llm") as mock_resume,
    ):
        list(hook_module.autocompact_hook(manager))

    assert not mock_resume.called, "Must not compact while one tool result is missing"


def test_hook_status_messages_do_not_count_as_growth(monkeypatch):
    """Hook-yielded UI-only messages must not defeat the effective-count throttle."""
    from gptme.tools.autocompact.hook import _effective_message_count

    msgs = [Message("user", "hi"), Message("assistant", "ok")]
    statuses = [Message("system", "status", ui_only=True) for _ in range(5)]
    assert _effective_message_count(msgs + statuses) == len(msgs)


def test_rule_based_status_message_is_ui_only(monkeypatch):
    """The rule-based success notice must be UI-only (not sent to the provider)."""
    import hashlib
    from unittest.mock import MagicMock, patch

    import gptme.tools.autocompact.hook as hook_module

    hook_module._last_autocompact_attempt.clear()
    hook_module._failed_summarize.clear()
    monkeypatch.setattr(hook_module, "_autocompact_min_interval", 60)

    msgs = [
        Message("system", "System prompt"),
        Message("user", "word " * 200),
        Message("system", "tool result " * 200),
    ]
    manager = MagicMock()
    manager.logdir = "/tmp/conv-ui-only"
    manager.current_branch = "master"
    manager.log.messages = msgs
    manager.current_view = "main"

    from gptme.tools.autocompact.context_provider import CompactionResult

    mock_provider = MagicMock()
    mock_provider.compress.side_effect = lambda messages, config: CompactionResult(
        messages=list(messages),
        source_digest=hashlib.sha256(b"test").hexdigest(),
        covered_through=len(messages) - 1,
    )

    with (
        patch(
            "gptme.tools.autocompact.hook.should_auto_compact",
            return_value="rule_based",
        ),
        patch(
            "gptme.tools.autocompact.hook.get_context_provider",
            return_value=mock_provider,
        ),
        patch("gptme.tools.autocompact.hook.get_default_model", return_value=None),
        patch("gptme.tools.autocompact.hook.trigger_hook", return_value=iter([])),
    ):
        yielded = list(hook_module.autocompact_hook(manager))

    notices = [m for m in yielded if isinstance(m, Message)]
    assert notices, "Expected a status message from the rule-based path"
    assert all(m.ui_only for m in notices), "Status messages must be ui_only"


def test_ui_only_is_excluded_from_provider_context():
    """prepare_messages drops ui_only messages from the provider-visible stream."""
    from gptme.logmanager import prepare_messages

    msgs = [
        Message("user", "hello"),
        Message("system", "🔄 Generating conversation resume...", ui_only=True),
        Message("assistant", "hi"),
    ]

    prepared = prepare_messages(msgs)

    assert all(not m.ui_only for m in prepared)
    assert "Generating conversation resume" not in "".join(m.content for m in prepared)


def test_ui_only_round_trips_through_json(tmp_path):
    """ui_only must persist to/from the log so it survives a resume."""
    import json

    from gptme.logmanager.manager import _gen_read_jsonl
    from gptme.message import Message

    msg = Message("system", "status", ui_only=True)
    assert msg.to_dict().get("ui_only") is True

    logfile = tmp_path / "conversation.jsonl"
    logfile.write_text(json.dumps(msg.to_dict()) + "\n")

    reloaded = list(_gen_read_jsonl(logfile))
    assert len(reloaded) == 1
    assert reloaded[0].ui_only is True


def test_ui_only_false_is_omitted_from_json():
    """Default messages must not gain a ui_only key (keeps logs unchanged)."""
    from gptme.message import Message

    assert "ui_only" not in Message("user", "hi").to_dict()


def test_estimate_excludes_think_bearing_assistant_messages():
    """The Phase 3 estimate must skip think-bearing messages, matching the engine.

    Otherwise the hook can repeatedly choose rule-based compaction and create
    views that never achieve the estimated savings.
    """
    from gptme.tools.autocompact import estimate_compaction_savings

    long_think = "<think>" + ("reasoning " * 2000) + "</think>"
    msgs = [
        Message("user", "req"),
        Message("assistant", long_think),
        Message("user", "req2"),
        Message("assistant", "ok"),
    ]

    _total, savings, _reasoning = estimate_compaction_savings(
        msgs,
        limit=100,  # Force over-limit so Phase 3 would otherwise count
        assistant_compression_age_threshold=2,
    )

    assert savings == 0, (
        "Think-bearing assistant messages are skipped by the engine and must not "
        "count toward estimated compression savings"
    )


def test_failed_summarize_latch_survives_ineffective_trim(monkeypatch):
    """A trim while latched must not clear the latch and reset the growth clock.

    Otherwise an ineffective trim (still over budget) lets summarize retry and
    fail again every 20 messages, creating repeated expensive attempts and
    throwaway views.
    """
    import hashlib
    from unittest.mock import MagicMock, patch

    import gptme.tools.autocompact.hook as hook_module
    from gptme.tools.autocompact.context_provider import CompactionResult

    hook_module._last_autocompact_attempt.clear()
    hook_module._failed_summarize.clear()
    monkeypatch.setattr(hook_module, "_autocompact_min_interval", 60)

    msgs = [Message("user", f"m{i}") for i in range(5)]
    manager = MagicMock()
    manager.logdir = "/tmp/conv-latch-trim-survives"
    manager.current_branch = "master"
    manager.log.messages = msgs
    manager.current_view = "main"

    mock_provider = MagicMock()
    mock_provider.compress.side_effect = lambda messages, config: CompactionResult(
        messages=list(messages),  # trim achieves nothing
        source_digest=hashlib.sha256(b"test").hexdigest(),
        covered_through=len(messages) - 1,
    )

    conv_key = ("/tmp/conv-latch-trim-survives", "master")
    hook_module._failed_summarize[conv_key] = 0

    with (
        patch(
            "gptme.tools.autocompact.hook.should_auto_compact",
            return_value="summarize",
        ),
        patch(
            "gptme.tools.autocompact.hook.get_context_provider",
            return_value=mock_provider,
        ),
        patch("gptme.tools.autocompact.hook.get_default_model", return_value=None),
        patch("gptme.tools.autocompact.hook.trigger_hook", return_value=iter([])),
    ):
        list(hook_module.autocompact_hook(manager))

    assert mock_provider.compress.called, "Latched summarize must trim"
    assert conv_key in hook_module._failed_summarize, (
        "An ineffective trim must not clear the failure latch"
    )


def test_failed_summarize_latch_rebases_after_trim(monkeypatch):
    """Growth is measured from the post-trim view, so the latch can still lift."""
    import hashlib
    from unittest.mock import MagicMock, patch

    import gptme.tools.autocompact.hook as hook_module
    from gptme.tools.autocompact.context_provider import CompactionResult

    hook_module._last_autocompact_attempt.clear()
    hook_module._failed_summarize.clear()
    monkeypatch.setattr(hook_module, "_autocompact_min_interval", 60)

    msgs = [Message("user", f"m{i}") for i in range(30)]
    manager = MagicMock()
    manager.logdir = "/tmp/conv-rebase"
    manager.current_branch = "master"
    manager.log.messages = msgs
    manager.current_view = "main"

    trimmed = [Message("user", "summary")]

    def create_view(_name, compacted):
        manager.log.messages = list(compacted)

    manager.create_view.side_effect = create_view

    mock_provider = MagicMock()
    mock_provider.compress.side_effect = lambda messages, config: CompactionResult(
        messages=list(trimmed),
        source_digest=hashlib.sha256(b"t").hexdigest(),
        covered_through=0,
    )

    conv_key = ("/tmp/conv-rebase", "master")
    hook_module._failed_summarize[conv_key] = 30

    with (
        patch(
            "gptme.tools.autocompact.hook.should_auto_compact",
            return_value="summarize",
        ),
        patch("gptme.tools.autocompact.hook._resume_via_llm") as mock_resume,
        patch(
            "gptme.tools.autocompact.hook.get_context_provider",
            return_value=mock_provider,
        ),
        patch("gptme.tools.autocompact.hook.get_default_model", return_value=None),
        patch("gptme.tools.autocompact.hook.trigger_hook", return_value=iter([])),
    ):
        # Latched -> trim; the latch must rebase to the post-trim view (1).
        list(hook_module.autocompact_hook(manager))
        assert not mock_resume.called
        assert hook_module._failed_summarize[conv_key] == 1, (
            "Latch must rebase to the post-trim count, or it can never lift"
        )

        # Growth >= threshold since the post-trim view releases the latch.
        manager.log.messages = trimmed + [
            Message("user", f"g{i}")
            for i in range(hook_module._FAILURE_RETRY_GROWTH_MESSAGES)
        ]
        out = _message_outputs(list(hook_module.autocompact_hook(manager)))
        assert not mock_resume.called
        assert (out[0].metadata or {}).get("compaction_checkpoint_view") == "main"


def test_failed_summarize_latch_baseline_never_moves_up(monkeypatch):
    """A count-preserving trim must not advance the latch baseline.

    Otherwise repeated trims each reset the growth clock and summarize is never
    retried (and each step creates another view).
    """
    import hashlib
    from unittest.mock import MagicMock, patch

    import gptme.tools.autocompact.hook as hook_module
    from gptme.tools.autocompact.context_provider import CompactionResult

    hook_module._last_autocompact_attempt.clear()
    hook_module._failed_summarize.clear()
    monkeypatch.setattr(hook_module, "_autocompact_min_interval", 60)

    manager = MagicMock()
    manager.logdir = "/tmp/conv-baseline"
    manager.current_branch = "master"
    manager.current_view = "main"

    def set_msgs(n):
        manager.log.messages = [Message("user", f"m{i}") for i in range(n)]

    def create_view(_name, compacted):
        manager.log.messages = list(compacted)

    manager.create_view.side_effect = create_view

    # A trim that preserves the message count (content truncation only).
    mock_provider = MagicMock()
    mock_provider.compress.side_effect = lambda messages, config: CompactionResult(
        messages=list(messages),
        source_digest=hashlib.sha256(b"same").hexdigest(),
        covered_through=len(messages) - 1,
    )

    conv_key = ("/tmp/conv-baseline", "master")
    threshold = hook_module._FAILURE_RETRY_GROWTH_MESSAGES
    hook_module._failed_summarize[conv_key] = 30

    with (
        patch(
            "gptme.tools.autocompact.hook.should_auto_compact",
            return_value="summarize",
        ),
        patch("gptme.tools.autocompact.hook._resume_via_llm") as mock_resume,
        patch(
            "gptme.tools.autocompact.hook.get_context_provider",
            return_value=mock_provider,
        ),
        patch("gptme.tools.autocompact.hook.get_default_model", return_value=None),
        patch("gptme.tools.autocompact.hook.trigger_hook", return_value=iter([])),
    ):
        # A count-preserving trim at 35 must NOT move the baseline up.
        set_msgs(35)
        list(hook_module.autocompact_hook(manager))
        assert hook_module._failed_summarize[conv_key] == 30, (
            "Count-preserving trim must not advance the latch baseline"
        )

        # Growth from 30 still accumulates: 50 - 30 = 20 releases the latch.
        set_msgs(30 + threshold)
        out = _message_outputs(list(hook_module.autocompact_hook(manager)))
        assert not mock_resume.called
        assert (out[0].metadata or {}).get("compaction_checkpoint_view") == "main"


def _big_plain_system_result(n_words: int) -> Message:
    """A recent tool result that Phase 2's largest-first loop will trim.

    Phase 0 preserves recent tool outputs in short logs, so Phase 2 handles it.
    """
    words = " ".join(f"tok{i}" for i in range(n_words))
    return Message(
        "system",
        f"Ran command: `find /usr -type f`\n{words}",
        datetime.now(tz=timezone.utc),
        call_id="call_big",
    )


def test_auto_compact_log_target_ratio_leaves_headroom():
    """Hysteresis: ``target_ratio`` trims below the trigger, not to it.

    Phase 1.5b: a trim that stops as soon as it is under the budget re-triggers
    on the next step. With three equal massive results and a limit of 2.2x one
    result, the default (ratio 1.0) stops after removing one (~2 results left);
    ratio 0.7 must remove a second result to reach its target.
    """
    from gptme.tools.autocompact import TRIM_TARGET_RATIO

    model = get_default_model() or get_model("gpt-4")
    results = [_big_plain_system_result(20000) for _ in range(3)]
    msgs = [
        Message("user", "list files", datetime.now(tz=timezone.utc)),
        Message("assistant", "ok", datetime.now(tz=timezone.utc)),
        *results,
    ]
    one_result_tokens = len_tokens(results[0].content, model.model)
    limit = int(2.2 * one_result_tokens)

    default = list(auto_compact_log(msgs, limit=limit))
    default_tokens = len_tokens(default, model.model)
    # Default lands under the trigger but without headroom above the target.
    assert default_tokens > int(TRIM_TARGET_RATIO * limit), (
        "precondition: default trim should not already be below the 0.7 target"
    )

    hysteretic = list(
        auto_compact_log(msgs, limit=limit, target_ratio=TRIM_TARGET_RATIO)
    )
    hysteretic_tokens = len_tokens(hysteretic, model.model)
    assert hysteretic_tokens <= int(TRIM_TARGET_RATIO * limit), (
        f"target_ratio={TRIM_TARGET_RATIO} should trim below the target "
        f"({hysteretic_tokens} > {int(TRIM_TARGET_RATIO * limit)})"
    )
    assert hysteretic_tokens < default_tokens, (
        "hysteretic trim must remove more than the default"
    )


def test_hook_rejects_view_below_min_savings(monkeypatch):
    """Phase 1.5b: never install a view that fails the actual savings gate."""
    import hashlib
    from unittest.mock import MagicMock, patch

    import gptme.tools.autocompact.hook as hook_module
    from gptme.tools.autocompact.context_provider import CompactionResult

    hook_module._last_autocompact_attempt.clear()
    hook_module._failed_summarize.clear()
    monkeypatch.setattr(hook_module, "_autocompact_min_interval", 60)

    msgs = [
        Message("system", "System prompt " * 50),
        Message("user", "do the thing " * 50),
        Message("system", "result " * 50),
    ]
    manager = MagicMock()
    manager.logdir = "/tmp/conv-savings-gate"
    manager.current_branch = "master"
    manager.log.messages = msgs
    manager.current_view = "main"

    mock_provider = MagicMock()

    def fake_compress(messages, config):
        # Returns the log essentially unchanged: ~0% savings.
        return CompactionResult(
            messages=list(messages),
            source_digest=hashlib.sha256(b"same").hexdigest(),
            covered_through=len(messages) - 1,
        )

    mock_provider.compress.side_effect = fake_compress

    with (
        patch(
            "gptme.tools.autocompact.hook.should_auto_compact",
            return_value="rule_based",
        ),
        patch(
            "gptme.tools.autocompact.hook.get_context_provider",
            return_value=mock_provider,
        ),
        # Pin the model so the savings gate is actually exercised regardless of
        # the ambient environment (with no default model the gate fails open).
        patch(
            "gptme.tools.autocompact.hook.get_default_model",
            return_value=get_model("openai/gpt-4o-mini"),
        ),
        # The rejection must fall back to the LLM summarizer instead of leaving
        # the over-budget log uncompacted until a provider overflow.
        patch(
            "gptme.tools.autocompact.hook._resume_via_llm",
            return_value=iter([]),
        ) as mock_resume,
    ):
        out = _message_outputs(list(hook_module.autocompact_hook(manager)))

    assert not manager.create_view.called, (
        "a view saving <MIN_SAVINGS_RATIO must be rejected, not installed"
    )
    # The rejected attempt is recorded so the unchanged log does not re-fire.
    assert (str(manager.logdir), "master") in hook_module._last_autocompact_attempt
    # Recovery starts a normal tool-capable checkpoint turn instead of a
    # tools-disabled direct summarizer call.
    assert not mock_resume.called
    assert (out[-1].metadata or {}).get("compaction_checkpoint_view") == "main"


def test_hook_installs_view_above_min_savings(monkeypatch):
    """Positive control: a view with real savings is installed as before."""
    import hashlib
    from unittest.mock import MagicMock, patch

    import gptme.tools.autocompact.hook as hook_module
    from gptme.tools.autocompact.context_provider import CompactionResult

    hook_module._last_autocompact_attempt.clear()
    hook_module._failed_summarize.clear()
    monkeypatch.setattr(hook_module, "_autocompact_min_interval", 60)

    big = "token " * 4000
    msgs = [
        Message("system", "System prompt"),
        Message("user", big),
        Message("system", big),
    ]
    manager = MagicMock()
    manager.logdir = "/tmp/conv-savings-pass"
    manager.current_branch = "master"
    manager.current_view = "main"

    def set_msgs(compacted):
        manager.log.messages = compacted

    manager.log.messages = msgs

    mock_provider = MagicMock()

    def fake_compress(messages, config):
        compacted = [messages[0], Message("system", "compacted")]
        return CompactionResult(
            messages=compacted,
            source_digest=hashlib.sha256(b"small").hexdigest(),
            covered_through=len(messages) - 1,
        )

    mock_provider.compress.side_effect = fake_compress
    manager.create_view.side_effect = lambda _name, compacted: set_msgs(compacted)

    with (
        patch(
            "gptme.tools.autocompact.hook.should_auto_compact",
            return_value="rule_based",
        ),
        patch(
            "gptme.tools.autocompact.hook.get_context_provider",
            return_value=mock_provider,
        ),
        patch("gptme.tools.autocompact.hook.trigger_hook", return_value=iter([])),
    ):
        list(hook_module.autocompact_hook(manager))

    assert manager.create_view.called, "a view with real savings should be installed"


# ── Phase 2: compact_instructions and keep_recent_tokens ───────────────────


def test_resume_via_llm_appends_compact_instructions(tmp_path, monkeypatch):
    """compact_instructions are appended to the checkpoint prompt."""

    from gptme.logmanager import LogManager
    from gptme.tools.autocompact.resume import _resume_via_llm

    messages = [
        Message("system", "system prompt"),
        Message("user", "task 1"),
        Message("assistant", "done 1"),
        Message("user", "task 2"),
        Message("assistant", "done 2"),
    ]
    manager = LogManager(messages, logdir=tmp_path / "conversation")

    captured_prompt: list[str] = []

    def fake_reply(msgs, **kwargs):
        last_user = next((m for m in reversed(msgs) if m.role == "user"), None)
        captured_prompt.append(last_user.content if last_user else "")
        return Message(
            "assistant", "## Objective\nTest task.\n\n## Context Files\n(none)"
        )

    monkeypatch.setattr("gptme.tools.autocompact.resume.llm.reply", fake_reply)

    list(_resume_via_llm(manager, messages, compact_instructions="Focus on test X."))

    assert captured_prompt, "LLM was never called"
    assert "Focus on test X." in captured_prompt[0]


@pytest.mark.parametrize("content", ["", "   \n\t  "])
@pytest.mark.parametrize("use_view_branch", [True, False])
def test_resume_via_llm_rejects_empty_checkpoint(
    tmp_path, monkeypatch, content, use_view_branch
):
    """An empty checkpoint must not replace history; the caller falls back to trim."""
    from gptme.logmanager import LogManager
    from gptme.tools.autocompact.resume import _resume_via_llm

    messages = [
        Message("system", "system prompt"),
        Message("user", "task 1"),
        Message("assistant", "done 1"),
        Message("user", "task 2"),
        Message("assistant", "done 2"),
    ]
    logdir = tmp_path / "conversation"
    manager = LogManager(list(messages), logdir=logdir)
    monkeypatch.setattr(
        "gptme.tools.autocompact.resume.llm.reply",
        lambda *a, **k: Message("assistant", content),
    )

    gen = _resume_via_llm(manager, messages, use_view_branch=use_view_branch)
    out: list[Message] = []
    try:
        while True:
            out.append(next(gen))
    except StopIteration as stop:
        rv = stop.value
        applied = rv[0] if isinstance(rv, tuple) else rv

    assert applied is False
    assert [m.content for m in manager.log.messages] == [m.content for m in messages]
    assert manager.current_view is None
    assert not (logdir / "RESUME.md").exists()
    assert any("empty checkpoint" in m.content for m in out)


def test_resume_via_llm_keep_recent_appends_tail(tmp_path, monkeypatch):
    """keep_recent_tokens > 0 preserves a tail of recent history after checkpoint."""
    from gptme.logmanager import LogManager
    from gptme.tools.autocompact.resume import _resume_via_llm

    messages = [
        Message("system", "system prompt"),
        Message("user", "old message 1"),
        Message("assistant", "old answer 1"),
        Message("user", "recent task"),
        Message("assistant", "recent answer"),
    ]
    manager = LogManager(messages, logdir=tmp_path / "conversation")

    def fake_reply(msgs, **kwargs):
        return Message("assistant", "## Objective\nTest.\n\n## Context Files\n(none)")

    monkeypatch.setattr("gptme.tools.autocompact.resume.llm.reply", fake_reply)

    list(_resume_via_llm(manager, messages, keep_recent_tokens=500))

    new_msgs = manager.log.messages
    contents = [m.content for m in new_msgs]
    # Recent tail should be preserved
    assert any("recent task" in c for c in contents), "Recent tail not in new log"


def test_resume_via_llm_keep_recent_no_system_duplication(tmp_path, monkeypatch):
    """The recent tail must not duplicate the leading system messages that
    fixed_parts already re-add verbatim (short-conversation case)."""
    from gptme.logmanager import LogManager
    from gptme.tools.autocompact.resume import _resume_via_llm

    messages = [
        Message("system", "system prompt"),
        Message("user", "old message 1"),
        Message("assistant", "old answer 1"),
        Message("user", "recent task"),
        Message("assistant", "recent answer"),
    ]
    manager = LogManager(messages, logdir=tmp_path / "conversation")

    def fake_reply(msgs, **kwargs):
        return Message("assistant", "## Objective\nTest.\n\n## Context Files\n(none)")

    monkeypatch.setattr("gptme.tools.autocompact.resume.llm.reply", fake_reply)

    list(_resume_via_llm(manager, messages, keep_recent_tokens=500))

    new_msgs = manager.log.messages
    system_prompts = [
        m for m in new_msgs if m.role == "system" and m.content == "system prompt"
    ]
    assert len(system_prompts) == 1, (
        f"System prompt duplicated {len(system_prompts)}x in compacted log"
    )


def test_resume_via_llm_keep_recent_zero_no_tail(tmp_path, monkeypatch):
    """keep_recent_tokens=0 omits the recent tail — checkpoint only."""
    from gptme.logmanager import LogManager
    from gptme.tools.autocompact.resume import _resume_via_llm

    messages = [
        Message("system", "system prompt"),
        Message("user", "old message 1"),
        Message("assistant", "old answer 1"),
        Message("user", "recent task"),
        Message("assistant", "recent answer"),
    ]
    manager = LogManager(messages, logdir=tmp_path / "conversation")

    def fake_reply(msgs, **kwargs):
        return Message("assistant", "## Objective\nTest.\n\n## Context Files\n(none)")

    monkeypatch.setattr("gptme.tools.autocompact.resume.llm.reply", fake_reply)

    list(_resume_via_llm(manager, messages, keep_recent_tokens=0))

    new_msgs = manager.log.messages
    contents = [m.content for m in new_msgs]
    # No raw history should remain (only system + checkpoint)
    assert not any("recent task" in c or "old message" in c for c in contents), (
        "Raw history unexpectedly present with keep_recent_tokens=0"
    )


def test_cmd_compact_summarize_passes_instructions(tmp_path, monkeypatch):
    """/compact summarize <instructions> passes them to _resume_via_llm."""
    from unittest.mock import MagicMock

    from gptme.logmanager import Log, LogManager
    from gptme.tools.autocompact.handlers import cmd_compact_handler

    messages = [
        Message("system", "system prompt"),
        Message("user", "task"),
        Message("user", "/compact summarize focus on issue #123"),
    ]
    manager = LogManager(messages, logdir=tmp_path / "conversation")
    ctx = MagicMock()
    ctx.manager = manager
    ctx.args = ["summarize", "focus", "on", "issue", "#123"]

    captured: list[str] = []

    def fake_resume(
        mgr,
        msgs,
        *,
        use_view_branch,
        compact_instructions=None,
        keep_recent_tokens=20_000,
        keep_head=0,
    ):
        captured.append(compact_instructions or "")
        mgr.log = Log([Message("system", "checkpoint")])
        yield Message("system", "compacted")

    monkeypatch.setattr("gptme.tools.autocompact.handlers._resume_via_llm", fake_resume)
    list(cmd_compact_handler(ctx))

    assert captured, "resume was not called"
    assert "focus on issue #123" in captured[0]


def test_autocompact_hook_cooldown_not_set_on_early_exit(monkeypatch):
    """Cooldown is NOT updated when action == 'none' (no premature rate-limit)."""
    from unittest.mock import MagicMock

    from gptme.tools.autocompact.hook import (
        _last_autocompact_attempt,
        autocompact_hook,
    )

    mock_manager = MagicMock()
    mock_manager.logdir = "/fake/conv"
    mock_manager.current_branch = "main"
    mock_manager.log.messages = [Message("user", "hello")]
    conv_key = (str(mock_manager.logdir), mock_manager.current_branch)

    monkeypatch.setattr(
        "gptme.tools.autocompact.hook.should_auto_compact",
        lambda msgs, limit=None, keep_head=0: "none",
    )
    monkeypatch.setattr(
        "gptme.tools.autocompact.hook.get_default_model",
        lambda: MagicMock(
            context=200_000, max_output=8192, full="openai/gpt-4", context_budget=None
        ),
    )

    _last_autocompact_attempt.pop(conv_key, None)
    list(autocompact_hook(mock_manager))
    assert conv_key not in _last_autocompact_attempt, (
        "Cooldown must not be set when action is 'none'"
    )


def test_resume_via_llm_fixed_content_over_budget_fits(tmp_path, monkeypatch):
    """When fixed content (checkpoint + system) alone exceeds the budget, the
    compacted view is shrunk (files dropped, checkpoint truncated) so the new
    log actually fits — instead of silently exceeding the budget."""
    from types import SimpleNamespace

    from gptme.logmanager import LogManager
    from gptme.tools.autocompact.resume import _resume_via_llm
    from gptme.util.tokens import len_tokens

    messages = [
        Message("system", "system prompt"),
        Message("user", "old message 1"),
        Message("assistant", "old answer 1"),
        Message("user", "recent task"),
        Message("assistant", "recent answer"),
    ]
    manager = LogManager(messages, logdir=tmp_path / "conversation")

    # Large checkpoint (~2000+ tokens) so fixed parts alone exceed the budget.
    big_checkpoint = "## Objective\n" + ("lorem ipsum dolor sit amet " * 400)

    def fake_reply(msgs, **kwargs):
        return Message("assistant", big_checkpoint)

    monkeypatch.setattr("gptme.tools.autocompact.resume.llm.reply", fake_reply)

    # Small-budget fake model: budget = min(0.9*3000, 3000-200-1000) = 1800.
    fake_model = SimpleNamespace(
        model="gpt-4",
        context=3000,
        max_output=200,
        full="openai/gpt-4",
        context_budget=None,
    )
    monkeypatch.setattr(
        "gptme.tools.autocompact.resume.get_default_model", lambda: fake_model
    )

    budget = 1800
    list(_resume_via_llm(manager, messages, keep_recent_tokens=20_000))

    new_msgs = manager.log.messages
    total = len_tokens(new_msgs, model="gpt-4")
    assert total <= budget, (
        f"Compacted view exceeds budget: {total} > {budget} ({len(new_msgs)} messages)"
    )
    # The checkpoint must still be present in truncated form
    contents = [m.content for m in new_msgs]
    assert any("Objective" in c for c in contents), "Checkpoint lost entirely"
    assert any("truncated to fit context budget" in c for c in contents), (
        "Truncation notice missing"
    )


def test_resume_via_llm_small_budget_tail_targets_ratio(tmp_path, monkeypatch):
    """Summarize must land the view at TRIM_TARGET_RATIO of the budget, not
    just under it. Keeping the recent tail up to the budget itself left small
    windows (GPTME_CONTEXT_BUDGET=6000, or a 16k-window local model) at
    97-99% after every compaction, so the next turn re-summarized."""
    from types import SimpleNamespace

    from gptme.logmanager import LogManager
    from gptme.tools.autocompact import TRIM_TARGET_RATIO
    from gptme.tools.autocompact.resume import _resume_via_llm
    from gptme.util.tokens import len_tokens

    filler = "lorem ipsum dolor sit amet " * 60
    messages = [Message("system", "system prompt")]
    for i in range(20):
        messages.append(Message("user", f"turn {i} {filler}"))
        messages.append(Message("assistant", f"answer {i} {filler}"))
    manager = LogManager(messages, logdir=tmp_path / "conversation")

    monkeypatch.setattr(
        "gptme.tools.autocompact.resume.llm.reply",
        lambda msgs, **kwargs: Message("assistant", "## Objective\nkeep going"),
    )
    fake_model = SimpleNamespace(
        model="gpt-4",
        context=16_384,
        max_output=8192,
        full="openai/gpt-4",
        context_budget=None,
    )
    monkeypatch.setattr(
        "gptme.tools.autocompact.resume.get_default_model", lambda: fake_model
    )
    budget = 6000
    monkeypatch.setattr(
        "gptme.tools.autocompact.resume.get_context_budget",
        lambda *args, **kwargs: budget,
    )
    assert len_tokens(messages, model="gpt-4") > budget

    list(_resume_via_llm(manager, messages, keep_recent_tokens=20_000))

    new_msgs = manager.log.messages
    total = len_tokens(new_msgs, model="gpt-4")
    assert total <= TRIM_TARGET_RATIO * budget, (
        f"Compacted view {total} exceeds target {TRIM_TARGET_RATIO * budget:.0f} "
        f"of budget {budget}; the next turn would re-trigger compaction"
    )
    # Recent history is still kept verbatim, just bounded.
    assert any(m.content.startswith("answer 19 ") for m in new_msgs)
    # A following exchange of the same size fits under the trigger.
    next_turn = messages[-2:]
    assert total + len_tokens(next_turn, model="gpt-4") < budget


def test_resume_via_llm_target_scales_with_provider_usage(tmp_path, monkeypatch):
    """The trigger compares provider-reported usage (tool schemas, template
    overhead, tokenizer drift), not the stored-log estimate. When the provider
    reports more than the estimate, the summarized view must shrink by the same
    factor, or that gap eats the hysteresis headroom and every turn recompacts."""
    from types import SimpleNamespace

    from gptme.logmanager import LogManager
    from gptme.tools.autocompact import TRIM_TARGET_RATIO
    from gptme.tools.autocompact.resume import _resume_via_llm
    from gptme.util.context_measurement import (
        anchor_context_usage,
        input_log_digest,
        measure_context_tokens,
    )
    from gptme.util.tokens import len_tokens

    filler = "lorem ipsum dolor sit amet " * 60
    messages = [Message("system", "system prompt")]
    for i in range(20):
        messages.append(Message("user", f"turn {i} {filler}"))
        messages.append(Message("assistant", f"answer {i} {filler}"))
    # The last response carries provider usage 25% above the local estimate.
    prefix = messages[:-1]
    inflation = 1.25
    messages[-1] = Message(
        "assistant",
        messages[-1].content,
        metadata={
            "usage": {
                "input_tokens": int(len_tokens(prefix, model="gpt-4") * inflation)
            }
        },
    )
    anchor_context_usage(
        messages[-1], len(prefix), input_log_digest(prefix), "openai/gpt-4"
    )
    estimated = len_tokens(messages, model="gpt-4")
    measured = measure_context_tokens(messages, "openai/gpt-4")
    assert measured > estimated
    manager = LogManager(messages, logdir=tmp_path / "conversation")

    monkeypatch.setattr(
        "gptme.tools.autocompact.resume.llm.reply",
        lambda msgs, **kwargs: Message("assistant", "## Objective\nkeep going"),
    )
    fake_model = SimpleNamespace(
        model="gpt-4",
        context=16_384,
        max_output=8192,
        full="openai/gpt-4",
        context_budget=None,
    )
    monkeypatch.setattr(
        "gptme.tools.autocompact.resume.get_default_model", lambda: fake_model
    )
    budget = 6000
    monkeypatch.setattr(
        "gptme.tools.autocompact.resume.get_context_budget",
        lambda *args, **kwargs: budget,
    )

    list(_resume_via_llm(manager, messages, keep_recent_tokens=20_000))

    total = len_tokens(manager.log.messages, model="gpt-4")
    assert total * measured / estimated <= TRIM_TARGET_RATIO * budget
    assert any(m.content.startswith("answer 19 ") for m in manager.log.messages)


def test_native_compaction_tail_targets_ratio(tmp_path, monkeypatch):
    """Anthropic-native compaction must size the kept tail toward
    TRIM_TARGET_RATIO of the budget too, not the full budget. Sizing to the
    full budget keeps more whole steps verbatim, so the view lands just under
    the trigger and the next turn compacts again."""
    from types import SimpleNamespace

    from gptme.logmanager import LogManager, prepare_messages
    from gptme.tools.autocompact import TRIM_TARGET_RATIO
    from gptme.tools.autocompact import native_anthropic as native
    from gptme.tools.autocompact.resume import (
        _apply_native_compaction,
        _split_recent_tail,
    )

    filler = "lorem ipsum dolor sit amet " * 30
    messages = [Message("system", "system prompt")]
    for i in range(12):
        messages.append(Message("user", f"turn {i} {filler}"))
        messages.append(Message("assistant", f"answer {i} {filler}"))
    manager = LogManager(messages, logdir=tmp_path / "conversation", lock=False)
    manager.write()

    captured: list[Message] = []
    monkeypatch.setattr(native, "anthropic_compaction_supported", lambda _: True)

    def compact(prefix, *args, **kwargs):
        captured.extend(prefix)
        return Message(
            "assistant",
            "summary",
            metadata={
                "anthropic_compaction_block": {
                    "type": "compaction",
                    "content": "summary",
                    "signature": "signed",
                }
            },
        )

    monkeypatch.setattr(native, "anthropic_native_compact", compact)
    # Leave room for whole steps after reserving the native summary output.
    budget = 7_000
    monkeypatch.setattr(
        "gptme.tools.autocompact.resume.get_context_budget",
        lambda *args, **kwargs: budget,
    )
    prepared = prepare_messages(messages)
    head = prepared[:1]
    body = prepared[1:]
    head_tokens = len_tokens(head, model="gpt-4")

    # What the pre-fix sizing (full budget) would have kept verbatim.
    _, full_budget_tail = _split_recent_tail(
        body, budget - head_tokens - native.COMPACT_MAX_TOKENS, model="gpt-4"
    )
    target_limit = int(budget * TRIM_TARGET_RATIO) - (
        head_tokens + native.COMPACT_MAX_TOKENS
    )
    _, target_tail = _split_recent_tail(body, target_limit, model="gpt-4")
    # Sanity: the fixture must discriminate the two sizings.
    assert 0 < len(target_tail) < len(full_budget_tail) < len(body)

    results = list(
        _apply_native_compaction(
            manager,
            prepared,
            use_view_branch=False,
            compact_instructions=None,
            keep_recent_tokens=100_000,
            keep_head=0,
            model_meta=SimpleNamespace(
                model="gpt-4",
                context=16_384,
                max_output=8192,
                full="openai/gpt-4",
                context_budget=None,
            ),
            llm_unlocked=None,
        )
    )
    assert any("Native compaction completed" in m.content for m in results)

    new_msgs = manager.log.messages
    kept = [m for m in new_msgs[1:] if not native.compaction_block_of(m)]
    # Recent steps are still kept verbatim, bounded by the target.
    assert kept and kept[-1].content.startswith("answer 11 ")
    assert len_tokens(kept, model="gpt-4") <= target_limit
    # A step the full-budget sizing would have kept is summarized instead.
    newly_summarized = [m for m in full_budget_tail if m not in kept]
    assert newly_summarized
    assert all(m in captured for m in newly_summarized)


def test_truncate_to_tokens_preserves_tail_sections():
    """Truncation must keep the checkpoint's tail (Open Items, Context Files),
    not only its beginning — otherwise the agent loses its remaining work."""
    from gptme.tools.autocompact.resume import _truncate_to_tokens
    from gptme.util.tokens import len_tokens

    head = "## Objective\nfix the thing\n\n" + ("filler line of text here\n" * 200)
    tail = "## Open Items\n- pending item xyz\n\n## Context Files\n- src/main.py"
    text = head + tail

    out = _truncate_to_tokens(text, 80, model="gpt-4")
    assert "Open Items" in out, "Open Items section lost to truncation"
    assert "pending item xyz" in out, "tail content lost to truncation"
    assert "Context Files" in out, "Context Files section lost to truncation"
    # Truncation mark marks the elided middle.
    assert "middle truncated" in out
    # And the result actually fits the budget (with slack for the mark/lines).
    assert len_tokens(out, model="gpt-4") <= 90


def test_get_recent_tail_drops_trailing_unmatched_tool_call():
    """A tail ending on an assistant tool-call whose result never arrived
    (mid-turn) must not keep the unmatched tool call."""
    from gptme.tools import ToolUse
    from gptme.tools.autocompact.resume import _get_recent_tail

    # End the conversation with the assistant tool call itself (result never
    # arrives) so the trailing-unmatched-tool-call branch is actually reached.
    msgs = [
        Message("system", "system prompt"),
        Message("user", "run the thing"),
        Message("user", "thanks"),
        Message("assistant", "```shell\necho hi\n```"),
    ]
    tail = _get_recent_tail(msgs, 10_000)
    assert tail, "tail unexpectedly empty"
    assert tail[-1].role != "assistant" or not any(
        tooluse.is_runnable for tooluse in ToolUse.iter_from_content(tail[-1].content)
    ), "Trailing unmatched tool call left in tail"
    assert any("run the thing" in m.content for m in tail), (
        "earlier messages unexpectedly dropped"
    )


def test_get_recent_tail_drops_interrupted_tool_call():
    """An assistant tool-call followed directly by a user message (the user
    interrupted before the result) is unmatched too and must be dropped."""
    from gptme.tools.autocompact.resume import _get_recent_tail

    call = Message("assistant", "```shell\necho hi\n```")
    msgs = [
        Message("user", "run the thing"),
        call,
        Message("user", "stop, do something else"),
        Message("assistant", "ok"),
    ]
    tail = _get_recent_tail(msgs, 10_000)
    assert call not in tail
    assert [m.content for m in tail] == [
        "run the thing",
        "stop, do something else",
        "ok",
    ]


@pytest.mark.parametrize("ending", ["answered", "interrupted", "pending"])
def test_split_recent_tail_is_lossless(ending):
    """The split pair must reconstruct the input exactly: prefix + tail == msgs.

    Cleanup of unmatched tool calls belongs to the tail-only consumer
    (:func:`_get_recent_tail`); the split itself never omits a message, so a
    caller that summarizes ``prefix`` and appends ``tail`` cannot silently
    drop an interrupted tool call (or any other message).
    """
    from gptme.tools.autocompact.resume import _split_recent_tail

    steps = [
        [
            Message("system", "system prompt"),
            Message("user", "run the thing"),
            Message("assistant", "```shell\necho hi\n```"),
            Message("system", "shellcheck warning"),
            Message("system", "hi", call_id="call-1"),
        ],
        [Message("user", "stop, do something else"), Message("assistant", "ok")],
    ]
    if ending == "interrupted":
        steps.append([Message("assistant", "```shell\necho interrupted\n```")])
    elif ending == "pending":
        steps.append([Message("user", "one more thing")])
    msgs = [msg for step in steps for msg in step]
    step_tokens = [len_tokens(step, model="gpt-4") for step in steps]

    # Check every budget, including just below/at each whole-step boundary.
    # An interrupted tool call must remain in the split, not be cleaned away.
    for budget in range(-1, sum(step_tokens) + 2):
        prefix, tail = _split_recent_tail(msgs, budget, model="gpt-4")
        expected_tail: list[Message] = []
        total = 0
        for step, tokens in reversed(list(zip(steps, step_tokens))):
            if total + tokens > budget:
                break
            expected_tail = step + expected_tail
            total += tokens
        assert prefix + tail == msgs, budget
        assert tail == expected_tail, budget
        assert prefix == msgs[: len(msgs) - len(expected_tail)], budget


def test_get_recent_tail_keeps_answered_tool_call():
    """A tool call followed by its result stays in the tail."""
    from gptme.tools.autocompact.resume import _get_recent_tail

    msgs = [
        Message("user", "run the thing"),
        Message("assistant", "```shell\necho hi\n```"),
        Message("system", "Ran command: echo hi\nhi"),
        Message("user", "thanks"),
    ]
    assert _get_recent_tail(msgs, 10_000) == msgs


def test_get_recent_tail_never_splits_multi_message_tool_step():
    """A boundary before an assistant call drops all of that call's results.

    Native execution can emit an unpaired warning before the final call-id
    result. Message-by-message selection kept that warning and result when the
    assistant call itself was just over the token boundary.
    """
    from gptme.tools.autocompact.resume import _get_recent_tail
    from gptme.util.tokens import len_tokens

    call = Message("assistant", "```shell\n" + ("# setup\n" * 200) + "echo hi\n```")
    warning = Message("system", "shellcheck warning")
    result = Message("system", "hi", call_id="call-1")
    final = Message("assistant", "The command completed.")
    msgs = [Message("user", "run it"), call, warning, result, final]
    budget = len_tokens([warning, result, final], model="gpt-4") + 5

    assert len_tokens([call, warning, result, final], model="gpt-4") > budget
    assert _get_recent_tail(msgs, budget, model="gpt-4") == [final]


def test_split_recent_tail_returns_provider_compaction_prefix():
    from gptme.tools.autocompact.resume import _split_recent_tail

    old_step = [Message("user", "old"), Message("assistant", "old answer")]
    recent_step = [Message("user", "recent"), Message("assistant", "recent answer")]
    budget = len_tokens(recent_step, model="gpt-4")

    prefix, tail = _split_recent_tail(old_step + recent_step, budget, model="gpt-4")

    assert prefix == old_step
    assert tail == recent_step


def test_resume_via_llm_file_drop_loop_counts_files(tmp_path, monkeypatch):
    """The file-dropping loop must compare total fixed tokens (essential +
    files) against the budget, not subtract file tokens from the essential
    count. With essentials over budget, the checkpoint gets truncated."""
    from types import SimpleNamespace

    from gptme.logmanager import LogManager
    from gptme.tools.autocompact.resume import _resume_via_llm
    from gptme.util.tokens import len_tokens

    messages = [
        Message("system", "system prompt"),
        Message("user", "old message 1"),
        Message("assistant", "old answer 1"),
        Message("user", "recent task"),
        Message("assistant", "recent answer"),
    ]
    manager = LogManager(messages, logdir=tmp_path / "conversation")

    big_checkpoint = "## Objective\n" + ("lorem ipsum dolor sit amet " * 400)

    def fake_reply(msgs, **kwargs):
        return Message("assistant", big_checkpoint)

    monkeypatch.setattr("gptme.tools.autocompact.resume.llm.reply", fake_reply)
    fake_model = SimpleNamespace(
        model="gpt-4",
        context=3000,
        max_output=200,
        full="openai/gpt-4",
        context_budget=None,
    )
    monkeypatch.setattr(
        "gptme.tools.autocompact.resume.get_default_model", lambda: fake_model
    )

    # Suggest a context file that cannot save the over-budget essentials.
    # Stubs respect the real contracts: _parse_context_files returns paths,
    # _load_context_files returns (path, content) tuples.
    monkeypatch.setattr(
        "gptme.tools.autocompact.resume._parse_context_files",
        lambda content: ["README.md"],
    )
    monkeypatch.setattr(
        "gptme.tools.autocompact.resume._load_context_files",
        lambda suggested, workspace: [(s, "small file") for s in suggested],
    )

    list(_resume_via_llm(manager, messages, keep_recent_tokens=20_000))

    new_msgs = manager.log.messages
    total = len_tokens(new_msgs, model="gpt-4")
    assert total <= 1800, f"Compacted view exceeds budget: {total} > 1800"
    assert any("truncated to fit context budget" in m.content for m in new_msgs), (
        "Checkpoint truncation notice missing"
    )


# ── Phase 2 (1.5b): checkpoint input clip, output cap, keep_head ────────────


def test_resume_via_llm_caps_checkpoint_max_tokens(tmp_path, monkeypatch):
    """The checkpoint call reserves a bounded output budget (1.5b cap)."""
    from gptme.logmanager import LogManager
    from gptme.tools.autocompact.resume import (
        SUMMARY_MAX_OUTPUT_TOKENS,
        _resume_via_llm,
    )

    messages = [
        Message("system", "system prompt"),
        Message("user", "task 1"),
        Message("assistant", "done 1"),
        Message("user", "task 2"),
        Message("assistant", "done 2"),
    ]
    manager = LogManager(messages, logdir=tmp_path / "conversation")

    captured: dict = {}

    def fake_reply(msgs, **kwargs):
        captured.update(kwargs)
        return Message("assistant", "## Objective\nTest.\n\n## Context Files\n(none)")

    monkeypatch.setattr("gptme.tools.autocompact.resume.llm.reply", fake_reply)

    list(_resume_via_llm(manager, messages))

    assert captured.get("max_tokens") is not None, "max_tokens was not passed"
    assert captured["max_tokens"] <= SUMMARY_MAX_OUTPUT_TOKENS


def test_resume_via_llm_keep_head_preserves_prefix(tmp_path, monkeypatch):
    """keep_head protects the first N messages of the original log verbatim,
    even past the always-kept system block."""
    from gptme.logmanager import LogManager
    from gptme.tools.autocompact.resume import _resume_via_llm

    messages = [
        Message("system", "core system prompt"),
        Message("user", "EARLY_USER_MARKER"),
        Message("assistant", "assistant 1"),
        Message("user", "recent task"),
        Message("assistant", "recent answer"),
    ]
    manager = LogManager(messages, logdir=tmp_path / "conversation")

    def fake_reply(msgs, **kwargs):
        return Message("assistant", "## Objective\nTest.\n\n## Context Files\n(none)")

    monkeypatch.setattr("gptme.tools.autocompact.resume.llm.reply", fake_reply)

    # keep_recent_tokens=0 so the early message can only survive via keep_head.
    list(_resume_via_llm(manager, messages, keep_recent_tokens=0, keep_head=2))

    contents = [m.content for m in manager.log.messages]
    assert any("EARLY_USER_MARKER" in c for c in contents), (
        "keep_head prefix not preserved in new view"
    )


def test_bound_summarize_input_clips_tool_output_and_drops_oldest():
    from gptme.tools.autocompact.resume import (
        _SUMMARY_PROMPT_OVERHEAD_TOKENS,
        SUMMARY_MAX_OUTPUT_TOKENS,
        SUMMARY_MAX_TOOL_OUTPUT_TOKENS,
        _bound_summarize_input,
    )

    model = "gpt-4"
    big = "line of tool output\n" * 20000
    msgs = [
        Message("system", "System prompt"),
        Message("user", "first task"),
        Message("system", big),
        Message("assistant", "ok"),
        Message("user", "second task"),
        Message("assistant", "done"),
    ]
    # Clipping only (no window): head verbatim, tool output clipped, count unchanged
    out = _bound_summarize_input(msgs, model, None, keep_head=1)
    assert len(out) == len(msgs)
    assert out[0].content == "System prompt"
    assert len_tokens(out[2].content, model) <= SUMMARY_MAX_TOOL_OUTPUT_TOKENS
    assert "characters omitted" in out[2].content

    # Tight window: oldest post-head messages dropped, recent tail + head kept.
    # The summarizer prompt is passed as an explicit reserve, matching the caller.
    resume_request = Message("user", "Summarize the conversation. " * 40)
    out = _bound_summarize_input(
        msgs,
        model,
        12500,
        keep_head=1,
        extra_reserve_tokens=len_tokens(resume_request, model),
    )
    assert out[0].content == "System prompt"
    assert "older messages omitted" in out[1].content
    assert out[-1].content == "done"
    # More than one message was dropped (the single marker absorbs the rest).
    assert len(out) < len(msgs)

    # The FULL request the caller assembles fits the window.
    full = out + [resume_request]
    assert len_tokens(full, model) <= (
        12500 - SUMMARY_MAX_OUTPUT_TOKENS - _SUMMARY_PROMPT_OVERHEAD_TOKENS
    )


def _recompaction_log(checkpoint: str = "CHECKPOINT_MARKER objective") -> list[Message]:
    """A log shaped like a compacted view: head, intro, checkpoint, new work."""
    return [
        Message("system", "core system prompt"),
        Message(
            "system",
            "Previous conversation resumed from LLM-generated summary:",
            metadata={"compaction_artifact": "intro"},
        ),
        Message("assistant", checkpoint),
        Message("user", "newer task"),
        Message("assistant", "newer answer"),
    ]


def test_find_previous_checkpoint_index():
    from gptme.tools.autocompact.resume import _find_previous_checkpoint_index

    msgs = _recompaction_log()
    assert _find_previous_checkpoint_index(msgs) == 2
    assert _find_previous_checkpoint_index(msgs[:2]) is None
    assert _find_previous_checkpoint_index(msgs[3:]) is None
    # An intro that is not followed by an assistant message is not a checkpoint.
    assert _find_previous_checkpoint_index([msgs[1], msgs[3]]) is None
    # A system/tool result merely beginning with the prose prefix is not one.
    lookalike = Message(
        "system", "Previous conversation resumed from cache, but loading failed"
    )
    assert _find_previous_checkpoint_index([lookalike, msgs[2]]) is None
    # Legacy persisted intros are recognized by shape only when the following
    # assistant message has the checkpoint structure the compactor requests.
    prose_lookalike = Message("system", "Previous conversation resumed from cache:")
    assert (
        _find_previous_checkpoint_index(
            [prose_lookalike, Message("assistant", "ordinary explanation")]
        )
        is None
    )
    assert (
        _find_previous_checkpoint_index(
            [prose_lookalike, Message("assistant", "## Objective\nlegacy checkpoint")]
        )
        == 1
    )


def test_compaction_artifact_detection_rejects_prefix_lookalikes():
    from gptme.tools.autocompact.resume import _is_compaction_artifact

    assert _is_compaction_artifact(
        Message("system", "Previous conversation resumed from RESUME.md:")
    )
    assert _is_compaction_artifact(
        Message(
            "system",
            "Context file `notes.md`:\n````\nbody\n````",
            metadata={"compaction_artifact": "context_file"},
        )
    )
    assert not _is_compaction_artifact(
        Message("system", "Context file `notes.md`:\n````\nbody\n````")
    )
    assert not _is_compaction_artifact(
        Message("system", "Context file `notes.md` could not be loaded")
    )
    assert not _is_compaction_artifact(
        Message("system", "Previous conversation resumed from cache, but failed")
    )


def test_resume_via_llm_recompaction_asks_to_carry_checkpoint_forward(
    tmp_path, monkeypatch
):
    from gptme.logmanager import LogManager
    from gptme.tools.autocompact.resume import _resume_via_llm

    messages = _recompaction_log()
    manager = LogManager(messages, logdir=tmp_path / "conversation")
    prompts: list[str] = []

    def fake_reply(msgs, **kwargs):
        prompts.append(msgs[-1].content)
        return Message("assistant", "## Objective\nTest.\n\n## Context Files\n(none)")

    monkeypatch.setattr("gptme.tools.autocompact.resume.llm.reply", fake_reply)

    list(_resume_via_llm(manager, messages))
    assert "already contains a checkpoint" in prompts[0]

    # First compaction (no earlier checkpoint) keeps the plain prompt.
    plain = [m for i, m in enumerate(messages) if i not in (1, 2)]
    manager = LogManager(plain, logdir=tmp_path / "conversation2")
    list(_resume_via_llm(manager, plain))
    assert "already contains a checkpoint" not in prompts[1]


def _overflow_msgs() -> list[Message]:
    msgs = [Message("system", "System prompt")]
    msgs.extend(
        Message("user" if i % 2 == 0 else "assistant", f"OLD-{i} " + "detail " * 600)
        for i in range(12)
    )
    msgs += [Message("user", "newest task"), Message("assistant", "newest answer")]
    return msgs


def test_bound_summarize_input_summarizes_omitted_messages():
    """Overflow: messages that do not fit are summarized, not dropped unseen."""
    from gptme.tools.autocompact.resume import (
        _SUMMARY_PROMPT_OVERHEAD_TOKENS,
        SUMMARY_MAX_OUTPUT_TOKENS,
        _bound_summarize_input,
    )

    model = "gpt-4"
    window = 16000
    msgs = _overflow_msgs()
    seen: list[tuple[list[Message], int]] = []

    def summarize(omitted: list[Message], max_tokens: int) -> str:
        seen.append((omitted, max_tokens))
        return "CHUNK-NOTE: user asked for OLD-0"

    out = _bound_summarize_input(
        msgs, model, window, keep_head=1, summarize_omitted=summarize
    )
    assert len(seen) == 1
    omitted, max_tokens = seen[0]
    # The oldest conversation message reaches the summarizer instead of vanishing.
    assert omitted[0].content.startswith("OLD-0")
    assert max_tokens > 0
    assert out[0].content == "System prompt"
    assert "CHUNK-NOTE" in out[1].content
    assert "did not fit the summarization window" in out[1].content
    assert len_tokens(out[1].content, model) <= max_tokens
    assert out[-1].content == "newest answer"
    assert len_tokens(out, model) <= (
        window - SUMMARY_MAX_OUTPUT_TOKENS - _SUMMARY_PROMPT_OVERHEAD_TOKENS
    )


def test_bound_summarize_input_failed_chunk_summary_keeps_marker():
    from gptme.tools.autocompact.resume import _bound_summarize_input

    out = _bound_summarize_input(
        _overflow_msgs(),
        "gpt-4",
        16000,
        keep_head=1,
        summarize_omitted=lambda omitted, max_tokens: None,
    )
    assert "older messages omitted" in out[1].content
    assert out[-1].content == "newest answer"


def test_bound_summarize_input_fitting_body_skips_chunk_summary():
    from gptme.tools.autocompact.resume import _bound_summarize_input

    msgs = _overflow_msgs()
    calls: list[int] = []

    def summarize(omitted: list[Message], max_tokens: int) -> str:
        calls.append(len(omitted))
        return "unused"

    out = _bound_summarize_input(
        msgs, "gpt-4", 200_000, keep_head=1, summarize_omitted=summarize
    )
    assert calls == []
    assert [m.content for m in out] == [m.content for m in msgs]


def test_summarize_in_chunks_fresh_context_per_chunk(monkeypatch):
    from gptme.tools.autocompact.resume import (
        _CHUNK_SUMMARY_PROMPT,
        _SUMMARY_PROMPT_OVERHEAD_TOKENS,
        SUMMARY_MAX_OUTPUT_TOKENS,
        _summarize_in_chunks,
    )

    model = "gpt-4"
    window = 14000
    requests: list[list[Message]] = []

    def fake_reply(msgs, **kwargs):
        requests.append(msgs)
        return Message("assistant", f"note {len(requests)}")

    monkeypatch.setattr("gptme.tools.autocompact.resume.llm.reply", fake_reply)
    msgs = _overflow_msgs()[1:13]
    summary = _summarize_in_chunks(msgs, "openai/gpt-4", model, window, 3000)

    assert summary is not None
    assert len(requests) > 1
    assert f"Part {len(requests)}/{len(requests)}" in summary
    # Every chunk is its own request ending with the chunk prompt, fits the
    # window, and together they cover each original message exactly once.
    covered = []
    for request in requests:
        assert request[-1].content == _CHUNK_SUMMARY_PROMPT
        assert len_tokens(request, model) <= (
            window - SUMMARY_MAX_OUTPUT_TOKENS - _SUMMARY_PROMPT_OVERHEAD_TOKENS
        ) + len_tokens(request[-1], model)
        covered += [m.content for m in request[:-1]]
    assert covered == [m.content for m in msgs]


def test_bound_summarize_input_summarizes_clipped_boundary_without_drops():
    """Keeping every message must not bypass the lost-content summary."""
    from gptme.tools.autocompact.resume import (
        _SUMMARY_PROMPT_OVERHEAD_TOKENS,
        SUMMARY_MAX_OUTPUT_TOKENS,
        _bound_summarize_input,
    )

    model = "gpt-4"
    window = 16000
    user = Message("user", "requirement detail " * 2500)
    seen = []

    def summarize(omitted, max_tokens):
        seen.append(omitted)
        return "BOUNDARY-NOTE: preserve the full user requirements"

    out = _bound_summarize_input(
        [user, Message("assistant", "short reply")],
        model,
        window,
        summarize_omitted=summarize,
    )

    assert seen == [[user]]
    assert len(out) == 3  # summary plus both retained messages
    assert "BOUNDARY-NOTE" in out[0].content
    assert "clipped boundary message" in out[0].content
    assert out[1].content != user.content
    assert out[-1].content == "short reply"
    assert len_tokens(out, model) <= (
        window - SUMMARY_MAX_OUTPUT_TOKENS - _SUMMARY_PROMPT_OVERHEAD_TOKENS
    )


def test_summarize_in_chunks_splits_oversized_message_losslessly(monkeypatch):
    """A requirement in a large message's middle reaches a fresh request."""
    from gptme.tools.autocompact.resume import (
        _SUMMARY_PROMPT_OVERHEAD_TOKENS,
        SUMMARY_MAX_OUTPUT_TOKENS,
        _summarize_in_chunks,
    )

    model = "gpt-4"
    window = 16000
    requirement = "MIDDLE-REQUIREMENT: never delete the database"
    user = Message(
        "user", "before detail " * 2000 + requirement + " after detail" * 2400
    )
    requests = []

    def fake_reply(msgs, **kwargs):
        requests.append(msgs)
        return Message(
            "assistant",
            requirement if any(requirement in m.content for m in msgs) else "note",
        )

    monkeypatch.setattr("gptme.tools.autocompact.resume.llm.reply", fake_reply)
    summary = _summarize_in_chunks([user], "openai/gpt-4", model, window, 2000)

    assert summary is not None and requirement in summary
    assert len(requests) > 1
    pieces = [m for request in requests for m in request[:-1]]
    assert "".join(m.content for m in pieces) == user.content
    assert all(m.role == user.role for m in pieces)
    for request in requests:
        assert len_tokens(request, model) <= (
            window - SUMMARY_MAX_OUTPUT_TOKENS - _SUMMARY_PROMPT_OVERHEAD_TOKENS
        )


def test_summarize_in_chunks_failure_returns_none(monkeypatch):
    from gptme.tools.autocompact.resume import _summarize_in_chunks

    def boom(msgs, **kwargs):
        raise RuntimeError("context length exceeded")

    monkeypatch.setattr("gptme.tools.autocompact.resume.llm.reply", boom)
    assert (
        _summarize_in_chunks(
            _overflow_msgs()[1:5], "openai/gpt-4", "gpt-4", 14000, 2000
        )
        is None
    )


def test_resume_via_llm_overflow_uses_chunked_summary(tmp_path, monkeypatch):
    """End to end: an over-window log gets chunk summaries before the checkpoint."""
    from unittest.mock import MagicMock

    from gptme.logmanager import LogManager
    from gptme.tools.autocompact.resume import _CHUNK_SUMMARY_PROMPT, _resume_via_llm

    messages = _overflow_msgs()
    manager = LogManager(messages, logdir=tmp_path / "conversation")
    model_meta = MagicMock()
    model_meta.full = "openai/gpt-4"
    model_meta.model = "gpt-4"
    model_meta.context = 16000
    model_meta.max_output = 4096
    monkeypatch.setattr(
        "gptme.tools.autocompact.resume.get_default_model", lambda: model_meta
    )
    requests: list[list[Message]] = []

    def fake_reply(msgs, **kwargs):
        requests.append(msgs)
        if msgs[-1].content == _CHUNK_SUMMARY_PROMPT:
            return Message("assistant", "CHUNK-NOTE: OLD-0 requirements")
        return Message("assistant", "## Objective\nTest.\n\n## Context Files\n(none)")

    monkeypatch.setattr("gptme.tools.autocompact.resume.llm.reply", fake_reply)
    gen = _resume_via_llm(manager, messages, keep_recent_tokens=0)
    outputs = []
    with pytest.raises(StopIteration) as stopped:
        while True:
            outputs.append(next(gen))
    assert outputs
    assert stopped.value.value == (True, "chunked")
    chunk_calls = [r for r in requests if r[-1].content == _CHUNK_SUMMARY_PROMPT]
    assert chunk_calls, "overflow did not trigger chunked summarization"
    final = requests[-1]
    assert final[-1].content != _CHUNK_SUMMARY_PROMPT
    assert any("CHUNK-NOTE" in m.content for m in final)


def test_bound_summarize_input_pins_previous_checkpoint():
    from gptme.tools.autocompact.resume import _bound_summarize_input

    model = "gpt-4"
    big = "line of conversation\n" * 20000
    msgs = _recompaction_log()
    # Many large newer messages push the checkpoint out of a tight window.
    msgs[3:3] = [Message("user", big), Message("assistant", big)] * 3
    checkpoint = msgs[2]

    unpinned = _bound_summarize_input(msgs, model, 20000, keep_head=1)
    assert checkpoint not in unpinned, "setup: checkpoint must be droppable"

    pinned = _bound_summarize_input(msgs, model, 20000, keep_head=1, pinned=checkpoint)
    assert pinned[0].content == "core system prompt"
    assert pinned[1] is checkpoint
    assert "older messages omitted" in pinned[2].content
    assert pinned[-1].content == msgs[-1].content


def test_bound_summarize_input_large_checkpoint_keeps_system_prompt():
    """A large pinned checkpoint must not clip a fitting system prompt."""
    from gptme.tools.autocompact.resume import _bound_summarize_input

    model = "gpt-4"
    system = Message("system", "essential system instruction\n" * 250)
    checkpoint = Message("assistant", "checkpoint state\n" * 7000)
    msgs = [system, checkpoint, Message("user", "newest progress")]

    out = _bound_summarize_input(msgs, model, 20000, keep_head=1, pinned=checkpoint)

    assert out[0].content == system.content
    assert out[1].content != checkpoint.content
    assert "characters omitted" in out[1].content
    assert out[-1].content == "newest progress"


@pytest.mark.slow
def test_bound_summarize_input_recomputes_checkpoint_after_clipping_head():
    """Space freed from an oversized head must be available to the checkpoint."""
    from gptme.tools.autocompact.resume import (
        _OMISSION_MARKER_RESERVE_TOKENS,
        _SUMMARY_PROMPT_OVERHEAD_TOKENS,
        SUMMARY_MAX_OUTPUT_TOKENS,
        _bound_summarize_input,
    )

    model = "gpt-4"
    context_window = 20000
    budget = (
        context_window - SUMMARY_MAX_OUTPUT_TOKENS - _SUMMARY_PROMPT_OVERHEAD_TOKENS
    )
    # Leave less than the omission reserve before the initial head clip.
    head_text = "system instruction "
    while len_tokens(head_text, model) < budget - _OMISSION_MARKER_RESERVE_TOKENS:
        head_text += "system instruction "
    checkpoint = Message("assistant", "## Objective\nKeep this task state.\n" * 100)
    newer = Message("user", "new progress")

    out = _bound_summarize_input(
        [Message("system", head_text), checkpoint, newer],
        model,
        context_window,
        keep_head=1,
        pinned=checkpoint,
    )

    assert out[-1] is newer
    assert len_tokens(out[1].content, model) > 100
    assert len_tokens(out, model) <= budget


def test_bound_summarize_input_large_checkpoint_reserves_half_for_newer_work():
    """An old checkpoint must not crowd authoritative newer work out."""
    from gptme.tools.autocompact.resume import (
        _OMISSION_MARKER_RESERVE_TOKENS,
        _SUMMARY_PROMPT_OVERHEAD_TOKENS,
        SUMMARY_MAX_OUTPUT_TOKENS,
        _bound_summarize_input,
    )

    model = "gpt-4"
    context_window = 20000
    system = Message("system", "essential system instruction")
    checkpoint = Message("assistant", "old checkpoint state\n" * 10000)
    newer = [Message("user", f"newer work {i}\n" * 5000) for i in range(3)]

    out = _bound_summarize_input(
        [system, checkpoint, *newer],
        model,
        context_window,
        keep_head=1,
        pinned=checkpoint,
    )

    budget = (
        context_window - SUMMARY_MAX_OUTPUT_TOKENS - _SUMMARY_PROMPT_OVERHEAD_TOKENS
    )
    available = budget - len_tokens(system, model) - _OMISSION_MARKER_RESERVE_TOKENS
    assert len_tokens(out[1], model) <= available // 2
    assert out[-1].content.endswith("newer work 2\n")


def test_bound_summarize_input_keeps_fitting_checkpoint_and_newer_work():
    """Do not clip a checkpoint when it and the newer work already fit."""
    from gptme.tools.autocompact.resume import _bound_summarize_input

    system = Message("system", "essential system instruction")
    checkpoint = Message("assistant", "old checkpoint state\n" * 1300)
    newer = Message("user", "small newer update\n" * 50)

    out = _bound_summarize_input(
        [system, checkpoint, newer],
        "gpt-4",
        20000,
        keep_head=1,
        pinned=checkpoint,
    )

    assert out == [system, checkpoint, newer]


def test_bound_summarize_input_keeps_pre_checkpoint_head_chronology():
    from gptme.tools.autocompact.resume import _bound_summarize_input

    system = Message("system", "core system prompt")
    original_request = Message("user", "Use SQLite")
    checkpoint = Message("assistant", "Changed database to PostgreSQL")
    newer = Message("user", "Continue")

    out = _bound_summarize_input(
        [system, original_request, checkpoint, newer],
        "gpt-4",
        20000,
        keep_head=2,
        pinned=checkpoint,
    )

    assert out == [system, original_request, checkpoint, newer]


def test_bound_summarize_input_keeps_chronology_after_omission_marker():
    from gptme.tools.autocompact.resume import _bound_summarize_input

    system = Message("system", "core system prompt")
    older = Message("user", "obsolete work " * 6000)
    original_request = Message("user", "Use SQLite")
    checkpoint = Message("assistant", "## Objective\nChanged database to PostgreSQL")
    newer = Message("user", "Continue " * 1600)

    out = _bound_summarize_input(
        [system, older, original_request, checkpoint, newer],
        "gpt-4",
        14000,
        keep_head=1,
        pinned=checkpoint,
    )

    assert any("older messages omitted" in m.content for m in out)
    assert out.index(original_request) < out.index(checkpoint) < out.index(newer)


def test_bound_summarize_input_reinserts_pinned_checkpoint_dropped_upstream():
    """prepare_messages can drop the checkpoint before pinning; it must come back."""
    from gptme.tools.autocompact.resume import _bound_summarize_input

    msgs = _recompaction_log()
    checkpoint = msgs[2]
    without = [m for m in msgs if m is not checkpoint]

    out = _bound_summarize_input(
        without, "gpt-4", 20000, keep_head=1, pinned=checkpoint
    )
    assert out[0].content == "core system prompt"
    assert out[1] is checkpoint


def test_bound_summarize_input_does_not_prefix_match_pinned_checkpoint():
    from gptme.tools.autocompact.resume import _bound_summarize_input

    checkpoint = Message("assistant", "Done")
    later = Message("assistant", "Done with the new task")
    msgs = [Message("system", "core system prompt"), later]

    out = _bound_summarize_input(msgs, "gpt-4", 20000, keep_head=1, pinned=checkpoint)

    assert out[1] is checkpoint
    assert out[-1] is later


def test_bound_summarize_input_splits_checkpoint_merged_with_newer_assistant():
    """prepare_messages may merge the checkpoint with an adjacent recent turn."""
    from gptme.tools.autocompact.resume import _bound_summarize_input

    checkpoint = Message("assistant", "## Objective\nOld state")
    merged = checkpoint.concat(Message("assistant", "newer completion"))
    system = Message("system", "core system prompt")

    out = _bound_summarize_input(
        [system, merged], "gpt-4", 20000, keep_head=1, pinned=checkpoint
    )

    assert out == [system, checkpoint, Message("assistant", "newer completion")]


def test_bound_summarize_input_preserves_long_user_request():
    """A long user request carries requirements; it must not be clipped as tool output."""
    from gptme.tools.autocompact.resume import (
        SUMMARY_MAX_TOOL_OUTPUT_TOKENS,
        _bound_summarize_input,
    )

    model = "gpt-4"
    request = "Requirement: do the thing.\n" * 2000
    msgs = [
        Message("system", "System prompt"),
        Message("user", request),
        Message("assistant", "done"),
    ]
    assert len_tokens(request, model) > SUMMARY_MAX_TOOL_OUTPUT_TOKENS

    out = _bound_summarize_input(msgs, model, None, keep_head=1)
    assert out[1].content == request, "user requirements must survive verbatim"


def test_bound_summarize_input_clips_when_newest_message_exceeds_window():
    """Even a single oversized newest message is clipped, not sent as-is."""
    from gptme.tools.autocompact.resume import (
        _SUMMARY_PROMPT_OVERHEAD_TOKENS,
        SUMMARY_MAX_OUTPUT_TOKENS,
        _bound_summarize_input,
    )

    model = "gpt-4"
    msgs = [
        Message("system", "System prompt"),
        Message("user", "hi"),
        Message("assistant", "blah " * 60000),
    ]
    context_window = 30000
    out = _bound_summarize_input(msgs, model, context_window, keep_head=1)
    assert len_tokens(out, model) <= (
        context_window - SUMMARY_MAX_OUTPUT_TOKENS - _SUMMARY_PROMPT_OVERHEAD_TOKENS
    )


def test_bound_summarize_input_boundary_clip_stays_within_budget():
    """A boundary body message clipped to a small share must still fit the budget.

    The clip runs with only the remaining body budget; if the clipped message
    overshot it, the assembled request would exceed the window this PR exists
    to bound.
    """
    from gptme.tools.autocompact.resume import (
        _SUMMARY_PROMPT_OVERHEAD_TOKENS,
        SUMMARY_MAX_OUTPUT_TOKENS,
        _bound_summarize_input,
    )

    model = "gpt-4"
    context_window = 13000
    budget = (
        context_window - SUMMARY_MAX_OUTPUT_TOKENS - _SUMMARY_PROMPT_OVERHEAD_TOKENS
    )
    msgs = [
        Message("system", "System prompt"),
        Message("user", "requirement line\n" * 40000),
    ]
    out = _bound_summarize_input(msgs, model, context_window, keep_head=1)
    assert len_tokens(out, model) <= budget


def test_bound_summarize_input_head_over_budget_keeps_conversation():
    """A system prompt over the window must not starve the conversation.

    Returning the clipped head alone makes the summarizer build a resume from
    system instructions with no task or progress, and that resume then replaces
    the working history. The newest conversation messages must survive.
    """
    from gptme.tools.autocompact.resume import (
        _SUMMARY_PROMPT_OVERHEAD_TOKENS,
        SUMMARY_MAX_OUTPUT_TOKENS,
        _bound_summarize_input,
    )

    model = "gpt-4"
    huge_system = "system instruction line\n" * 40000
    msgs = [
        Message("system", huge_system),
        Message("user", "the actual task"),
        Message("assistant", "working on it"),
        Message("user", "newest progress"),
    ]
    context_window = 30000
    out = _bound_summarize_input(msgs, model, context_window, keep_head=1)

    assert out[0].content != huge_system, "oversized system prompt must be clipped"
    assert any(m.content == "newest progress" for m in out), (
        "newest conversation message must survive a head-over-budget request"
    )
    assert len_tokens(out, model) <= (
        context_window - SUMMARY_MAX_OUTPUT_TOKENS - _SUMMARY_PROMPT_OVERHEAD_TOKENS
    )


def test_bound_summarize_input_head_under_budget_keeps_conversation():
    """A system prompt just under the window must not starve the conversation.

    The head fits ``budget`` but leaves less than the omission-marker reserve for
    the body, so ``body_budget = budget - head_tokens - reserve`` goes
    non-positive and the function used to return the head alone, dropping every
    user/assistant message. The newest conversation message must survive.
    """
    from gptme.tools.autocompact.resume import (
        _OMISSION_MARKER_RESERVE_TOKENS,
        _SUMMARY_PROMPT_OVERHEAD_TOKENS,
        SUMMARY_MAX_OUTPUT_TOKENS,
        _bound_summarize_input,
    )

    model = "gpt-4"
    context_window = 30000
    budget = (
        context_window - SUMMARY_MAX_OUTPUT_TOKENS - _SUMMARY_PROMPT_OVERHEAD_TOKENS
    )
    unit = "system instruction line with several words here\n"
    per = len_tokens(unit, model)
    head_text = unit * max((budget - _OMISSION_MARKER_RESERVE_TOKENS) // per, 1)
    # Land the head in (budget - reserve, budget]: it fits the window itself but
    # leaves no usable room for the body.
    while len_tokens(head_text, model) <= budget - _OMISSION_MARKER_RESERVE_TOKENS:
        head_text += unit
    head_tokens = len_tokens(head_text, model)
    assert budget - _OMISSION_MARKER_RESERVE_TOKENS < head_tokens <= budget

    msgs = [
        Message("system", head_text),
        Message("user", "the actual task"),
        Message("assistant", "working on it"),
        Message("user", "newest progress"),
    ]
    out = _bound_summarize_input(msgs, model, context_window, keep_head=1)

    assert any(m.content == "newest progress" for m in out), (
        "newest conversation message must survive a near-budget system prompt"
    )
    assert len_tokens(out, model) <= (
        context_window - SUMMARY_MAX_OUTPUT_TOKENS - _SUMMARY_PROMPT_OVERHEAD_TOKENS
    )


def test_bound_summarize_input_head_over_budget_multiple_head_messages():
    """Multiple oversized head messages must not overrun the head's share.

    A proportional per-message split can overrun its total by a token per
    message; if that pushed the clipped head up to the whole budget, the body
    budget would go non-positive and the conversation would be dropped again.
    """
    from gptme.tools.autocompact.resume import (
        _SUMMARY_PROMPT_OVERHEAD_TOKENS,
        SUMMARY_MAX_OUTPUT_TOKENS,
        _bound_summarize_input,
    )

    model = "gpt-4"
    msgs = [
        Message("system", "first system block\n" * 20000),
        Message("system", "second system block\n" * 20000),
        Message("user", "the actual task"),
        Message("user", "newest progress"),
    ]
    context_window = 30000
    out = _bound_summarize_input(msgs, model, context_window, keep_head=2)

    assert any(m.content == "newest progress" for m in out), (
        "newest conversation message must survive a multi-head over-budget request"
    )
    assert len_tokens(out, model) <= (
        context_window - SUMMARY_MAX_OUTPUT_TOKENS - _SUMMARY_PROMPT_OVERHEAD_TOKENS
    )


def test_clip_messages_to_budget_never_exceeds_budget():
    """A share below the omission-marker cost must not overrun the budget.

    _clip_middle cannot produce output smaller than its marker, so a message
    with a one-token share would otherwise overshoot and make the head swallow
    the body budget.
    """
    from gptme.tools.autocompact.resume import _clip_messages_to_budget

    model = "gpt-4"
    msgs = [Message("system", "long head text " * 5000) for _ in range(3)]
    out = _clip_messages_to_budget(msgs, 10, model)
    assert len_tokens(out, model) <= 10


def test_clip_middle_respects_cap_exactly():
    from gptme.tools.autocompact.resume import _clip_middle

    model = "gpt-4"
    content = "dense text with no newlines " * 50000
    for cap in (2000, 500, 120):
        clipped = _clip_middle(content, cap, model)
        assert len_tokens(clipped, model) <= cap
        assert "characters omitted" in clipped
        assert clipped is not content


def test_clip_middle_never_exceeds_sub_token_cap():
    """A single character can cost more than a sub-token cap; return empty then.

    Emoji cost >1 token per character, so the hard-prefix fallback can still
    overshoot a 1-token cap with one character. The cap contract must hold.
    """
    from gptme.tools.autocompact.resume import _clip_middle

    model = "gpt-4"
    clipped = _clip_middle("\U0001f600" * 1000, 1, model)
    assert len_tokens(clipped, model) <= 1


def test_resume_via_llm_first_compaction_keeps_context_file_lookalike(
    tmp_path, monkeypatch
):
    """Artifact-shaped system text is only removed during re-compaction."""
    from gptme.logmanager import LogManager
    from gptme.tools.autocompact.resume import _resume_via_llm

    lookalike = Message(
        "system", "Context file `policy.md`:\n````\nprovider instruction\n````"
    )
    messages = [
        Message("system", "core system prompt"),
        lookalike,
        Message("user", "task"),
        Message("assistant", "done"),
    ]
    manager = LogManager(messages, logdir=tmp_path / "conversation")
    monkeypatch.setattr(
        "gptme.tools.autocompact.resume.llm.reply",
        lambda msgs, **kw: Message("assistant", "## Objective\nNEW_CHECKPOINT"),
    )

    list(_resume_via_llm(manager, messages, keep_recent_tokens=0))

    assert lookalike in manager.log.messages


def test_resume_via_llm_recompaction_keeps_original_context_shaped_instruction(
    tmp_path, monkeypatch
):
    """A second compaction only removes the intro paired with its checkpoint."""
    from gptme.logmanager import LogManager
    from gptme.tools.autocompact.resume import _resume_via_llm

    lookalike = Message(
        "system", "Context file `policy.md`:\n````\nprovider instruction\n````"
    )
    messages = [
        Message("system", "core system prompt"),
        lookalike,
        Message("user", "task"),
        Message("assistant", "done"),
    ]
    manager = LogManager(messages, logdir=tmp_path / "conversation")
    replies = iter(
        [
            "## Objective\nFIRST_CHECKPOINT",
            "## Objective\nSECOND_CHECKPOINT",
        ]
    )
    monkeypatch.setattr(
        "gptme.tools.autocompact.resume.llm.reply",
        lambda msgs, **kw: Message("assistant", next(replies)),
    )

    list(_resume_via_llm(manager, messages, keep_recent_tokens=0))
    manager.append(Message("user", "more work"))
    manager.append(Message("assistant", "more done"))
    list(_resume_via_llm(manager, list(manager.log.messages), keep_recent_tokens=0))

    assert lookalike in manager.log.messages


def test_resume_via_llm_recompaction_drops_stale_intro_and_context_files(
    tmp_path, monkeypatch
):
    """Each compaction replaces the previous intro/context files instead of stacking them."""
    from gptme.logmanager import LogManager
    from gptme.tools.autocompact.resume import _resume_via_llm

    (tmp_path / "notes.md").write_text("notes body")
    messages = [Message("system", "core system prompt")]
    for i in range(3):
        messages += [Message("user", f"task {i}"), Message("assistant", f"done {i}")]
    manager = LogManager(messages, logdir=tmp_path / "conversation")
    (tmp_path / "conversation" / "config.toml").write_text(
        f'[chat]\nworkspace = "{tmp_path}"\n'
    )
    replies = iter(
        [
            "## Objective\nCP1\n\n## Context Files\n- `notes.md` — needed",
            "## Objective\nCP2\n\n## Context Files\n- `notes.md` — needed",
        ]
    )
    monkeypatch.setattr(
        "gptme.tools.autocompact.resume.llm.reply",
        lambda msgs, **kw: Message("assistant", next(replies)),
    )

    for rnd in range(2):
        list(_resume_via_llm(manager, list(manager.log.messages), keep_recent_tokens=0))
        manager.append(Message("user", f"more {rnd}"))
        manager.append(Message("assistant", f"ok {rnd}"))

    systems = [m.content for m in manager.log.messages if m.role == "system"]
    assert systems[0] == "core system prompt"
    assert sum(c.startswith("Previous conversation resumed from") for c in systems) == 1
    assert sum(c.startswith("Context file `") for c in systems) == 1
    context_msg = next(
        m for m in manager.log.messages if m.content.startswith("Context file `")
    )
    assert context_msg.metadata == {"compaction_artifact": "context_file"}

    # Provenance survives persistence; a later process can still retire this
    # generated snapshot without mistaking content-shaped instructions for it.
    from gptme.logmanager import Log

    reloaded = Log.read_jsonl(manager.logfile)
    reloaded_context = next(
        m for m in reloaded.messages if m.content.startswith("Context file `")
    )
    assert reloaded_context.metadata == {"compaction_artifact": "context_file"}


def test_resume_via_llm_recompaction_tail_does_not_keep_old_checkpoint(
    tmp_path, monkeypatch
):
    """A huge keep_recent window must not carry the old checkpoint after the new one."""
    from gptme.logmanager import LogManager
    from gptme.tools.autocompact.resume import (
        _find_previous_checkpoint_index,
        _resume_via_llm,
    )

    messages = _recompaction_log("OLD_CHECKPOINT objective")
    manager = LogManager(messages, logdir=tmp_path / "conversation")
    monkeypatch.setattr(
        "gptme.tools.autocompact.resume.llm.reply",
        lambda msgs, **kw: Message("assistant", "## Objective\nNEW_CHECKPOINT"),
    )

    list(_resume_via_llm(manager, list(manager.log.messages), keep_recent_tokens=10**6))

    view = list(manager.log.messages)
    assert not any("OLD_CHECKPOINT" in m.content for m in view)
    idx = _find_previous_checkpoint_index(view)
    assert idx is not None and "NEW_CHECKPOINT" in view[idx].content
    assert any(m.content == "newer answer" for m in view)


def test_checkpoint_turn_treats_unavailable_tool_call_as_intermediate():
    """A structured call to an unavailable tool is an intermediate step, never
    the finished checkpoint: it carries a call_id even though is_runnable is
    False, and installing it would drop context without a useful checkpoint."""
    from unittest.mock import patch

    from gptme.tools.autocompact.hook import _pending_checkpoint_turn

    request = Message(
        "user",
        "Create checkpoint",
        metadata={"compaction_checkpoint_view": ""},
    )
    tool_call = Message("assistant", '@missing_tool(call-1): {"arg": "x"}')
    messages = [Message("system", "System prompt"), request, tool_call]
    with patch("gptme.tools.base.get_tool_format", return_value="tool"):
        turn = _pending_checkpoint_turn(messages, "")
    assert turn is not None
    assert turn[1] is None


def test_owes_model_response_detects_unanswered_tool_results():
    """Tool results after the last assistant message mean the task was
    interrupted mid-flight and must resume after the checkpoint turn."""
    from gptme.tools.autocompact.hook import _owes_model_response

    assert not _owes_model_response(
        [Message("user", "hi"), Message("assistant", "done")]
    )
    assert _owes_model_response(
        [
            Message("user", "hi"),
            Message("assistant", "```shell\nls\n```"),
            Message("system", "Ran command: `ls`"),
        ]
    )


def test_overflow_recovery_carries_checkpoint_request_into_new_view():
    """The live checkpoint request keeps its identity on the recovery view so
    the hook still recognizes the completed checkpoint after overflow."""
    from gptme.tools.autocompact.recovery import _carry_checkpoint_request

    request = Message(
        "user",
        "Create checkpoint",
        metadata={"compaction_checkpoint_view": "old-view"},
    )
    failed = Message(
        "system",
        "rejected",
        metadata={"compaction_checkpoint_failed_view": "old-view"},
    )
    carried = _carry_checkpoint_request(
        [Message("user", "hi"), request, failed], "new-view"
    )
    assert (carried[1].metadata or {}).get("compaction_checkpoint_view") == "new-view"
    assert (carried[2].metadata or {}).get(
        "compaction_checkpoint_failed_view"
    ) == "new-view"
    assert not (carried[0].metadata or {}).get("compaction_checkpoint_view")


def test_checkpoint_turn_resumes_interrupted_task_after_install(tmp_path):
    """A task interrupted mid-flight (tool results pending a response) resumes
    after the checkpoint is installed instead of the CLI loop stopping."""
    import sys
    from unittest.mock import patch

    from gptme.chat import _process_message_conversation
    from gptme.logmanager import LogManager

    chat_module = sys.modules["gptme.chat"]

    manager = LogManager(
        [Message("system", "System prompt"), Message("user", "Do the work")],
        logdir=tmp_path / "conversation",
    )
    step_inputs: list[list[Message]] = []

    def fake_step(log, *args, **kwargs):
        step_inputs.append(list(log.messages))
        if len(step_inputs) == 1:
            # The model ran a tool; the result is pending a response when the
            # compaction fires, so the request must record the interruption.
            return [
                Message("assistant", "```shell\nprintf probe > state.txt\n```"),
                Message("system", "Ran command: `printf probe > state.txt`"),
            ]
        if len(step_inputs) == 2:
            # The checkpoint turn itself: a tool-free summary response.
            assert step_inputs[-1][-1].role == "user"
            assert (step_inputs[-1][-1].metadata or {}).get(
                "compaction_checkpoint_needs_continuation"
            ) is True
            return [Message("assistant", "## Objective\nState saved.")]
        return [Message("assistant", "Continuing the task from the checkpoint.")]

    applied_responses: list[Message] = []

    def apply_checkpoint(manager, source_messages, **kwargs):
        applied_responses.append(kwargs["checkpoint_response"])
        view = manager.get_next_view_name()
        manager.create_view(view, source_messages + applied_responses)
        manager.switch_view(view)
        if False:
            yield Message("system", "unreachable")
        return (True, "summarize")

    with (
        patch.object(chat_module, "step", side_effect=fake_step),
        patch.object(chat_module, "get_default_model", return_value=None),
        patch.object(chat_module, "trigger_hook", return_value=iter([])),
        patch(
            "gptme.tools.autocompact.hook.should_auto_compact",
            side_effect=["summarize", "none", "none", "none"],
        ),
        patch("gptme.tools.autocompact.hook.get_default_model", return_value=None),
        patch("gptme.tools.autocompact.hook.get_project_config", return_value=None),
        patch(
            "gptme.tools.autocompact.hook._resume_via_llm",
            side_effect=apply_checkpoint,
        ),
        patch("gptme.tools.autocompact.hook.trigger_hook", return_value=iter([])),
        patch("gptme.tools.autocompact.hook.append_compaction_event"),
    ):
        _process_message_conversation(
            manager,
            stream=False,
            tool_format="markdown",
            model="gpt-4",
        )

    assert len(applied_responses) == 1
    # Step 3 is the resumed task: it runs after the checkpoint was installed,
    # with the resumed view (ending in the checkpoint) as its input.
    assert len(step_inputs) == 3
    assert step_inputs[-1][-1].content.startswith("## Objective")
    assert manager.current_view is not None


def test_autocompact_hook_tries_native_before_checkpoint(tmp_path, monkeypatch):
    """On a compaction-capable Anthropic model, native compaction must be
    attempted before queueing the generic checkpoint turn."""
    from unittest.mock import MagicMock, patch

    import gptme.tools.autocompact.hook as hook_module
    from gptme.logmanager import LogManager
    from gptme.tools.autocompact import native_anthropic
    from gptme.tools.autocompact.events import read_compaction_events

    hook_module._last_autocompact_attempt.clear()
    hook_module._failed_summarize.clear()

    messages = [
        Message("system", "System prompt"),
        Message("user", "implement the feature"),
        Message("assistant", "I am working on it"),
        Message("user", "continue"),
        Message("assistant", "The feature is implemented"),
    ]
    manager = LogManager(messages, logdir=tmp_path / "conversation")

    anthropic_model = MagicMock()
    anthropic_model.full = "anthropic/claude-test"
    anthropic_model.model = "claude-test"
    anthropic_model.context = 200_000
    anthropic_model.max_output = 8192

    def fake_native(msgs, model, **kwargs):
        assert msgs[0].role == "system", "native path must receive the system head"
        return Message(
            "assistant",
            "[compacted]",
            metadata={
                "anthropic_compaction_block": {
                    "type": "compaction",
                    "content": "signed checkpoint",
                }
            },
        )

    with (
        patch(
            "gptme.tools.autocompact.hook.should_auto_compact",
            return_value="summarize",
        ),
        patch("gptme.tools.autocompact.hook.get_project_config") as mock_config,
        patch(
            "gptme.tools.autocompact.hook.get_default_model",
            return_value=anthropic_model,
        ),
        patch.object(
            native_anthropic, "anthropic_compaction_supported", return_value=True
        ),
        patch.object(
            native_anthropic, "anthropic_native_compact", side_effect=fake_native
        ) as mock_native,
    ):
        mock_config.return_value.context.keep_recent_tokens = 0
        mock_config.return_value.context.compact_instructions = None
        out = _message_outputs(list(hook_module.autocompact_hook(manager)))

    assert mock_native.called, "native path must be attempted before the checkpoint"
    assert not any(
        m.metadata and m.metadata.get("compaction_checkpoint_view") for m in out
    ), "checkpoint turn must not be queued when native compaction applied"

    events = read_compaction_events(manager.logdir)
    assert len(events) == 1
    assert events[0]["trigger"] == "budget"
    assert events[0]["method"] == "native"
    assert events[0]["messages"] == {"before": 5, "after": 3}


def test_autocompact_hook_falls_back_to_checkpoint_when_native_fails(monkeypatch):
    """When the native path declines, the generic checkpoint turn is queued
    with continuation metadata preserved."""
    from unittest.mock import MagicMock, patch

    import gptme.tools.autocompact.hook as hook_module

    hook_module._last_autocompact_attempt.clear()
    hook_module._failed_summarize.clear()

    messages = [
        Message("system", "System prompt"),
        Message("user", "implement the feature"),
        Message("assistant", "I am working on it"),
    ]
    manager = MagicMock()
    manager.logdir = "/tmp/conv-native-fallback"
    manager.current_branch = "master"
    manager.current_view = None
    manager.log.messages = messages

    anthropic_model = MagicMock()
    anthropic_model.full = "anthropic/claude-test"
    anthropic_model.model = "claude-test"
    anthropic_model.context = 200_000
    anthropic_model.max_output = 8192

    # Plain function (not a generator): yields nothing, reports not-applied.
    def fake_native(_manager, msgs, **kwargs):
        return iter(())

    with (
        patch(
            "gptme.tools.autocompact.hook.should_auto_compact",
            return_value="summarize",
        ),
        patch("gptme.tools.autocompact.hook.get_project_config", return_value=None),
        patch(
            "gptme.tools.autocompact.hook.get_default_model",
            return_value=anthropic_model,
        ),
        patch(
            "gptme.tools.autocompact.hook._apply_native_compaction",
            side_effect=fake_native,
        ),
    ):
        out = _message_outputs(list(hook_module.autocompact_hook(manager)))

    assert len(out) == 1
    meta = out[0].metadata or {}
    assert meta.get("compaction_checkpoint_view") == ""
    # needs_continuation is False because the last message is an assistant turn
    assert meta.get("compaction_checkpoint_needs_continuation") is False


def test_autocompact_summarize_native_path_prepares_messages(monkeypatch):
    """The automatic native-compaction path must prepare messages first.

    Regression: hook.py passed the raw checkpoint source to
    _apply_native_compaction, skipping prepare_messages. After /model or
    /tools load appends a replacement prompt mid-history, that prompt would
    stay buried in the history instead of moving to the front; compaction
    would then replace it with a signed block while keeping the old startup
    prompt, so later requests replay outdated model/tool instructions.
    """
    from unittest.mock import MagicMock, patch

    import gptme.tools.autocompact.hook as hook_module
    from gptme.tools.autocompact.hook import autocompact_hook

    # History where a replacement system prompt was appended after the start
    # (as /model or /tools load does). prepare_messages must move it to the
    # front before the native compaction helper sees it.
    msgs = [
        Message("system", "old startup prompt", pinned=True),
        Message("user", "hello " * 100),
        Message("assistant", "hi there " * 100),
        Message(
            "system",
            "replacement prompt after /model",
            metadata={"prompt_generation": "2"},
        ),
        Message("user", "more conversation " * 100),
    ]

    manager = MagicMock()
    manager.logdir = "/tmp/conv-native-prepared"
    manager.current_branch = "main"
    manager.current_view = "test-view"
    manager.log.messages = msgs

    hook_module._last_autocompact_attempt.clear()

    captured_msgs: dict = {}

    def fake_native_compaction(mgr, prepared, **kwargs):
        captured_msgs["prepared"] = list(prepared)
        yield Message("system", "native", hide=True, ui_only=True)
        return True

    mock_model = MagicMock()
    mock_model.model = "claude-sonnet-4-6"
    mock_model.full = "anthropic/claude-sonnet-4-6"
    mock_model.context = 200_000
    mock_model.max_output = 8192
    mock_model.context_budget = None

    with (
        patch.object(hook_module, "should_auto_compact", return_value="summarize"),
        patch.object(
            hook_module,
            "_apply_native_compaction",
            side_effect=fake_native_compaction,
        ),
        patch.object(hook_module, "get_default_model", return_value=mock_model),
        patch(
            "gptme.tools.autocompact.hook.get_project_config",
            side_effect=RuntimeError("no config"),
        ),
        patch("gptme.config.get_config") as mock_get_config,
        patch.object(hook_module, "trigger_hook", return_value=iter([])),
    ):
        mock_cfg = MagicMock()
        mock_cfg.chat = None
        mock_cfg.get_env.return_value = None
        mock_get_config.return_value = mock_cfg

        list(autocompact_hook(manager))

    assert "prepared" in captured_msgs, (
        "automatic summarize path must call _apply_native_compaction "
        "on an Anthropic model"
    )
    prepared = captured_msgs["prepared"]
    assert prepared[0].role == "system"
    assert prepared[0].content == "replacement prompt after /model", (
        "prepare_messages must move the appended replacement prompt to the "
        "front before native compaction; otherwise compaction preserves the "
        "stale startup prompt instead of the current instructions"
    )
    assert all(m.role != "system" for m in prepared[1:])


def test_create_tool_result_summary_save_failure_is_honest(tmp_path):
    """A failed save must not name a file and must not raise (#4663)."""
    from unittest.mock import patch

    with patch(
        "gptme.util.output_storage.save_large_output", side_effect=OSError("disk full")
    ):
        summary = create_tool_result_summary("x" * 5000, 1500, tmp_path, "autocompact")
    assert "could not be saved" in summary
    assert "Full output saved to" not in summary
    assert not (tmp_path / "tool-outputs").exists()


@pytest.mark.parametrize(
    "model_name", ["openai/gpt-4o-mini", "anthropic/claude-sonnet-4-5"]
)
def test_resume_via_llm_chunks_history_larger_than_window(
    tmp_path, monkeypatch, model_name
):
    """A history larger than the window is chunk-summarized, not cut by limit_log.

    Regression (#4309 follow-through, #5247 item 2): prepare_messages() applied
    the last-resort limit_log at the full window before _bound_summarize_input
    could chunk, so the oldest messages vanished without a trace and only one
    summarizer request was sent.
    """
    from dataclasses import replace as dc_replace

    from gptme.llm.models import get_model
    from gptme.logmanager import LogManager
    from gptme.tools.autocompact.resume import _resume_via_llm

    small = dc_replace(get_model(model_name), context=30_000)
    monkeypatch.setattr(
        "gptme.tools.autocompact.resume._apply_native_compaction",
        lambda *args, **kwargs: (_ for _ in ()).throw(
            AssertionError("overflow must chunk before native request")
        ),
    )
    for target in (
        "gptme.tools.autocompact.resume.get_default_model",
        "gptme.llm.models.get_default_model",
    ):
        monkeypatch.setattr(target, lambda: small)

    messages = [Message("system", "system prompt")]
    for i in range(60):
        messages.append(Message("user", f"OLDEST-{i} " + "word " * 700))
        messages.append(Message("assistant", f"answer {i} " + "word " * 50))
    manager = LogManager(messages, logdir=tmp_path / "conversation")

    requests: list[list[Message]] = []

    def fake_reply(msgs, **kwargs):
        requests.append(msgs)
        return Message(
            "assistant", "## Objective\nTest task.\n\n## Context Files\n(none)"
        )

    monkeypatch.setattr("gptme.tools.autocompact.resume.llm.reply", fake_reply)

    list(_resume_via_llm(manager, messages))

    # Chunk requests for the omitted prefix, then the final summarizer request.
    assert len(requests) > 1, "no chunk requests: oldest history was dropped"
    assert any("OLDEST-0 " in m.content for m in requests[0])


_FILLER = [f"Point {i} describes the ordinary case number {i}." for i in range(12)]


@pytest.mark.parametrize(
    ("opening", "closing"),
    [("````md\n```py\n", "\n```\n````"), ("~~~py\n", "\n~~~")],
)
def test_compress_content_keeps_code_in_every_kind_of_fence(opening, closing):
    from gptme.tools.autocompact import compress_content

    code = "# Step one. Then two.\na = 1\n# Read it. Close it. Go on.\nreturn a"
    block = f"{opening}{code}{closing}"
    content = "\n\n".join([*_FILLER[:6], block, *_FILLER[6:]])

    compressed = compress_content(content)

    assert len(compressed) < len(content)
    assert block in compressed


def test_compress_content_keeps_lines_and_list_numbers():
    from gptme.tools.autocompact import compress_content

    lines = [f"{i}. Item {i} is one step of the plan." for i in range(1, 21)]
    content = "Here is the plan.\n\n" + "\n".join(lines) + "\n\nThat is all of it."

    compressed = compress_content(content)

    kept = [line for line in compressed.split("\n") if line]
    assert 5 < len(kept) < len(lines)
    assert set(kept) <= {"Here is the plan.", *lines, "That is all of it."}


def test_compress_content_keeps_a_paragraph_break_before_a_dropped_sentence():
    from gptme.tools.autocompact.scoring import _join_kept, _split_sentences

    sentences, separators = _split_sentences("One.\n\nTwo. Three.\n  Four.")
    assert sentences == ["One.", "Two.", "Three.", "Four."]
    assert _join_kept([(0, "One."), (2, "Three.")], separators) == "One.\n\nThree."
    assert _join_kept([(0, "One."), (3, "Four.")], separators) == "One.\n\n  Four."


def test_compress_content_restores_code_inside_reasoning():
    from gptme.tools.autocompact import compress_content

    think = "<think>Try this.\n```py\nx = 1\n```\nIt works.</think>"
    assert think in compress_content("\n\n".join([think, *_FILLER]))


def test_second_compression_keeps_the_pointer_to_the_full_text(tmp_path):
    """Errors and paths score higher than the pointer, which then was dropped."""
    from gptme.logmanager import LogManager
    from gptme.tools.autocompact import auto_compact_log

    answer = "\n\n".join(
        f"Fixed the error in /src/mod{i}.py, so test {i} no longer failed."
        for i in range(300)
    )
    manager = LogManager(
        [
            Message("user", "hi"),
            Message("assistant", answer),
            *(Message("user", f"question {i}") for i in range(4)),
        ],
        logdir=tmp_path / "conversation",
        lock=False,
    )
    manager.write()

    log = manager.log.messages
    lengths = [len(answer)]
    for _ in range(2):
        log = list(
            auto_compact_log(
                log,
                limit=1_000_000,
                logdir=manager.logdir,
                source_logfile=manager.logfile,
            )
        )
        lengths.append(len(log[1].content))
        assert log[1].content.count(f"Master context: {manager.logfile} (bytes ") == 1
    assert lengths[0] > lengths[1] > lengths[2]


def test_mostly_code_answer_is_left_whole_when_the_pointer_costs_more(tmp_path):
    from gptme.logmanager import LogManager
    from gptme.tools.autocompact import auto_compact_log

    code = "\n".join(f"value_{i} = compute({i})" for i in range(400))
    answer = f"One. Two. Three. Four. Five.\n\n```js\n{code}\n```"
    manager = LogManager(
        [
            Message("user", "hi"),
            Message("assistant", answer),
            *(Message("user", f"question {i}") for i in range(4)),
        ],
        logdir=tmp_path / "conversation",
        lock=False,
    )
    manager.write()

    log = list(
        auto_compact_log(
            manager.log.messages,
            limit=1_000_000,
            logdir=manager.logdir,
            source_logfile=manager.logfile,
        )
    )
    assert log[1].content == answer


def _pointer(start: int) -> str:
    from gptme.util.master_context import (
        MessageByteRange,
        create_master_context_reference,
    )

    return create_master_context_reference(
        Path("/logs/x/conversation.jsonl"),
        MessageByteRange(1, start, start + 9000),
        3000,
        preview="Fixed the error in /src/mod0.py.",
    )


def test_compress_content_keeps_every_pointer_at_the_end():
    from gptme.tools.autocompact import compress_content

    body = "\n\n".join(
        f"Fixed the error in /src/mod{i}.py, so test {i} no longer failed."
        for i in range(40)
    )
    pointers = f"\n\n{_pointer(10)}\n\n{_pointer(20000)}"

    compressed = compress_content(body + pointers)

    assert compressed.endswith(pointers)
    assert len(compressed) < len(body + pointers)


def test_compress_content_treats_a_quoted_pointer_as_text():
    from gptme.tools.autocompact import compress_content

    block = f"```txt\nOne. Two. Three. Four.\n\n{_pointer(10)}\n```"
    content = "\n\n".join([*_FILLER[:6], block, *_FILLER[6:]])

    compressed = compress_content(content)

    assert block in compressed
    assert len(compressed) < len(content)


def test_split_sentences_splits_lists_at_their_top_level_items():
    from gptme.tools.autocompact.scoring import _split_sentences

    text = (
        "Steps:\n\n1. Install deps\n2. Run it. Twice.\n   - with a flag\n"
        "3) Deploy.\n\n   Then wait. Check.\n\nDone. Bye."
    )
    sentences, separators = _split_sentences(text)

    assert sentences == [
        "Steps:",
        "1. Install deps",
        "2. Run it. Twice.\n   - with a flag",
        "3) Deploy.\n\n   Then wait. Check.",
        "Done.",
        "Bye.",
    ]
    pairs = zip(separators, sentences, strict=True)
    assert "".join(sep + sentence for sep, sentence in pairs) == text


def test_compress_content_drops_single_items_of_a_list_without_full_stops():
    from gptme.tools.autocompact import compress_content

    lines = [f"{i}. Item {i} is one step of the plan" for i in range(1, 21)]
    compressed = compress_content("Here is the plan:\n" + "\n".join(lines))

    kept = [line for line in lines if line in compressed.split("\n")]
    assert 10 < len(kept) < len(lines)


@pytest.mark.parametrize("stop", ["", "."])
def test_compress_content_never_moves_a_nested_item_to_another_parent(stop):
    from gptme.tools.autocompact import compress_content

    pairs = [
        f"- Install part {i}{stop}\n  - with the flag --part-{i}{stop}"
        for i in range(30)
    ]
    compressed = compress_content("\n".join(pairs))

    assert len(compressed) < len("\n".join(pairs))
    kept = [pair for pair in pairs if pair in compressed]
    assert compressed == "\n".join(kept)


def test_split_sentences_ends_an_item_at_a_line_that_is_not_indented():
    from gptme.tools.autocompact.scoring import _split_sentences

    text = "- Done. Twice.\n  Indented, still the item.\nNot the item. Neither.\n- B."
    sentences, separators = _split_sentences(text)

    assert sentences == [
        "- Done. Twice.\n  Indented, still the item.",
        "Not the item.",
        "Neither.",
        "- B.",
    ]
    pairs = zip(separators, sentences, strict=True)
    assert "".join(sep + sentence for sep, sentence in pairs) == text


@pytest.mark.parametrize("item", ["- Done", "- Done.", "1. Done."])
def test_compress_content_shortens_text_after_a_single_list_line(item):
    """gptme/gptme#7670: all the text after one list line counted as that item."""
    from gptme.tools.autocompact import compress_content

    prose = "\n".join(
        f"Sentence number {i} says something minor about it." for i in range(200)
    )
    content = f"Summary:\n{item}\n{prose}"

    compressed = compress_content(content)

    assert len(compressed) < 0.8 * len(content)
    assert f"Summary:\n{item}\n" in compressed
