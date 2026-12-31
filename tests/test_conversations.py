"""Tests for conversation metadata, including last message preview."""

import json
import os
import sys
from io import BytesIO
from pathlib import Path

import pytest

import gptme.logmanager.conversations as conversations_mod
from gptme.logmanager import LogManager
from gptme.logmanager.conversations import (
    ConversationMeta,
    get_conversations,
    get_user_conversations,
    list_conversations,
)


def _make_conversation(
    tmp_path: Path, conv_id: str, messages: list[dict[str, object]]
) -> Path:
    """Create a minimal conversation directory with JSONL messages."""
    conv_dir = tmp_path / conv_id
    conv_dir.mkdir()
    jsonl = conv_dir / "conversation.jsonl"
    jsonl.write_text(
        "\n".join(json.dumps(msg, ensure_ascii=False) for msg in messages) + "\n",
        encoding="utf-8",
    )
    return conv_dir


@pytest.fixture()
def logs_dir(tmp_path, monkeypatch):
    """Redirect logs directory to tmp_path for isolated testing."""
    monkeypatch.setattr("gptme.logmanager.conversations.get_logs_dir", lambda: tmp_path)
    return tmp_path


def test_last_message_preview_basic(logs_dir):
    """Last message preview should contain truncated content of last user/assistant msg."""
    _make_conversation(
        logs_dir,
        "test-preview",
        [
            {
                "role": "system",
                "content": "System prompt",
                "timestamp": "2025-01-01T00:00:00Z",
            },
            {
                "role": "user",
                "content": "Hello world",
                "timestamp": "2025-01-01T00:00:01Z",
            },
            {
                "role": "assistant",
                "content": "Hi there!",
                "timestamp": "2025-01-01T00:00:02Z",
            },
        ],
    )
    convs = list(get_conversations())
    assert len(convs) == 1
    conv = convs[0]
    assert conv.last_message_role == "assistant"
    assert conv.last_message_preview == "Hi there!"


def test_last_message_preview_truncation(logs_dir):
    """Long messages should be truncated to 100 chars with ellipsis."""
    long_content = "x" * 200
    _make_conversation(
        logs_dir,
        "test-truncate",
        [
            {
                "role": "user",
                "content": long_content,
                "timestamp": "2025-01-01T00:00:00Z",
            },
        ],
    )
    convs = list(get_conversations())
    assert len(convs) == 1
    conv = convs[0]
    assert conv.last_message_role == "user"
    assert conv.last_message_preview == "x" * 100 + "..."
    assert len(conv.last_message_preview) == 103


def test_last_message_preview_whitespace_collapse(logs_dir):
    """Multiline content should be collapsed to single line."""
    _make_conversation(
        logs_dir,
        "test-whitespace",
        [
            {
                "role": "user",
                "content": "line one\nline two\n  indented",
                "timestamp": "2025-01-01T00:00:00Z",
            },
        ],
    )
    convs = list(get_conversations())
    assert len(convs) == 1
    conv = convs[0]
    assert conv.last_message_preview == "line one line two indented"


def test_last_message_preview_skips_system(logs_dir):
    """System messages should not appear as preview."""
    _make_conversation(
        logs_dir,
        "test-system-skip",
        [
            {
                "role": "user",
                "content": "Hello",
                "timestamp": "2025-01-01T00:00:00Z",
            },
            {
                "role": "system",
                "content": "System update",
                "timestamp": "2025-01-01T00:00:01Z",
            },
        ],
    )
    convs = list(get_conversations())
    assert len(convs) == 1
    conv = convs[0]
    # Should show user message, not system
    assert conv.last_message_role == "user"
    assert conv.last_message_preview == "Hello"


def test_last_message_preview_empty_conversation(logs_dir):
    """Conversations with only system messages should have no preview."""
    _make_conversation(
        logs_dir,
        "test-empty",
        [
            {
                "role": "system",
                "content": "System prompt",
                "timestamp": "2025-01-01T00:00:00Z",
            },
        ],
    )
    convs = list(get_conversations())
    assert len(convs) == 1
    conv = convs[0]
    assert conv.last_message_role is None
    assert conv.last_message_preview is None


@pytest.mark.parametrize(
    ("content", "expected"),
    [
        # `gptme -n` runs end on a bare tool call.
        ('@complete(call_2830051709591742765): {"result":"four"}', "complete: four"),
        ("@complete(call_1): {}", "complete"),
        (
            '@save(call_3332767284901225715): {"path": "fib.py", '
            '"content": "def fib(n):\\n    return n"}',
            "save: fib.py",
        ),
        # Text around the call stays; only the first line of an argument is shown.
        (
            'I will run it.\n@shell(call_9): {"command": "python fib.py\\nls"}\nDone.',
            "I will run it. shell: python fib.py Done.",
        ),
        (
            '@save(c1): {"path": "a.py", "content": "x"}\n'
            '@shell(c2): {"command": "python a.py"}',
            "save: a.py shell: python a.py",
        ),
        # A call can carry both: show the argument the tool runs (gptme/gptme#7663).
        (
            '@ipython(call_1): {"command": "print(1)", "code": "open(1)"}',
            "ipython: open(1)",
        ),
        ('@shell(c): {"code": "open(1)", "command": "ls"}', "shell: ls"),
        ('@ipython(c): {"path": "a.py", "code": "x()"}', "ipython: x()"),
        # Never substitute the unused run argument for a blank or missing one.
        ('@ipython(c): {"code": " ", "command": "ls"}', "ipython"),
        ('@ipython(c): {"command": "ls"}', "ipython"),
        ('@shell(c): {"command": "", "code": "rm x"}', "shell"),
        ('@tmux(c): {"command": " ", "code": "ls"}', "tmux"),
        ('@gh(c): {"code": "ls"}', "gh"),
        ('@mcp(c): {"command": null, "code": "ls"}', "mcp"),
        ('@todo(c): {"command": "", "code": "ls"}', "todo"),
        ('@browser(c): {"code": "", "command": "ls"}', "browser"),
        # Other string arguments still provide a fallback, in their original order.
        (
            '@ipython(c): {"code": " ", "command": "ls", "path": "a.py"}',
            "ipython: a.py",
        ),
        (
            '@shell(c): {"command": "", "code": "rm x", "path": "/tmp"}',
            "shell: /tmp",
        ),
        # An interrupted reply leaves the JSON unterminated.
        (
            'Starting.\n@save(call_5): {"path": "b.py", "content": "pri',
            "Starting. save",
        ),
        # An example inside a fenced block is not a call; the text after it stays.
        (
            'Try:\n```\n@save(c1): {"path": "a.py"\n```\nWhy does it hang?',
            'Try: ``` @save(c1): {"path": "a.py" ``` Why does it hang?',
        ),
        # A ~~~ fence is a fence too.
        (
            'Try:\n~~~\n@save(c1): {"path": "a.py"}\n~~~\nWhy does it hang?',
            'Try: ~~~ @save(c1): {"path": "a.py"} ~~~ Why does it hang?',
        ),
        # Deeply nested JSON must not raise out of the listing.
        (
            "@save(c): " + '{"a":' * 100000 + "1" + "}" * 100000,
            "save",
        ),
        # A number past the int-digit limit raises a plain ValueError, not a JSONDecodeError.
        ('@save(c): {"n": ' + "1" * 5000 + "}", "save"),
    ],
)
def test_last_message_preview_shortens_tool_calls(logs_dir, content, expected):
    """A preview shows a short form of tool calls, not the raw call text."""
    _make_conversation(
        logs_dir,
        "test-toolcall",
        [
            {"role": "user", "content": "go", "timestamp": "2025-01-01T00:00:00Z"},
            {
                "role": "assistant",
                "content": content,
                "timestamp": "2025-01-01T00:00:01Z",
            },
        ],
    )
    conv = next(iter(get_conversations()))
    assert conv.last_message_role == "assistant"
    assert conv.last_message_preview == expected


def test_conversation_meta_defaults():
    """New fields should default to None for backwards compatibility."""
    meta = ConversationMeta(
        id="test",
        name="test",
        path="/tmp/test",
        created=0.0,
        modified=0.0,
        messages=0,
        branches=1,
        workspace="/tmp",
    )
    assert meta.last_message_role is None
    assert meta.last_message_preview is None


def test_detail_false_matches_detail_true(logs_dir):
    """detail=False should return same preview/model/messages as detail=True."""
    messages: list[dict[str, object]] = [
        {
            "role": "system",
            "content": "System prompt",
            "timestamp": "2025-01-01T00:00:00Z",
        },
        {
            "role": "user",
            "content": "Hello world",
            "timestamp": "2025-01-01T00:00:01Z",
        },
        {
            "role": "assistant",
            "content": "Hi there!",
            "timestamp": "2025-01-01T00:00:02Z",
            "metadata": {"model": "test-model", "cost": 0.01},
        },
    ]
    _make_conversation(logs_dir, "test-detail", messages)

    full = list(get_conversations(detail=True))
    fast = list(get_conversations(detail=False))
    assert len(full) == len(fast) == 1

    # Preview, role, model, and message count should match
    assert fast[0].last_message_role == full[0].last_message_role
    assert fast[0].last_message_preview == full[0].last_message_preview
    assert fast[0].messages == full[0].messages
    assert fast[0].model == full[0].model
    assert fast[0].id == full[0].id
    assert fast[0].name == full[0].name


def test_detail_false_large_conversation(logs_dir):
    """detail=False uses tail scan for large files but still gets correct preview."""
    # Create a conversation large enough to trigger tail scan (>8KB)
    messages: list[dict[str, object]] = [
        {
            "role": "system",
            "content": "System prompt",
            "timestamp": "2025-01-01T00:00:00Z",
        },
    ]
    # Add enough messages to exceed _TAIL_BYTES (8192)
    messages.extend(
        {
            "role": "user" if i % 2 == 0 else "assistant",
            "content": f"Message {i}: {'x' * 100}",
            "timestamp": f"2025-01-01T00:{i:02d}:00Z",
        }
        for i in range(100)
    )
    # Add metadata at the end
    messages.append(
        {
            "role": "assistant",
            "content": "Final answer with details",
            "timestamp": "2025-01-01T01:40:00Z",
            "metadata": {"model": "test-model-v2", "cost": 0.05},
        }
    )
    _make_conversation(logs_dir, "test-large", messages)

    # Verify the file is larger than tail threshold
    conv_file = logs_dir / "test-large" / "conversation.jsonl"
    assert conv_file.stat().st_size > 8192

    full = list(get_conversations(detail=True))
    fast = list(get_conversations(detail=False))
    assert len(full) == len(fast) == 1

    # Core fields must match
    assert fast[0].last_message_role == full[0].last_message_role
    assert fast[0].last_message_preview == full[0].last_message_preview
    assert fast[0].messages == full[0].messages
    assert fast[0].model == full[0].model

    # In fast mode, cost/token fields are zeroed
    assert fast[0].total_cost == 0.0
    assert fast[0].total_input_tokens == 0

    # Full mode has actual cost
    assert full[0].total_cost == 0.05


def test_detail_false_multi_model_consistency(logs_dir):
    """Both scan modes should return the same model for multi-model conversations."""
    # Create a large conversation that switches models mid-way
    messages: list[dict[str, object]] = [
        {
            "role": "system",
            "content": "System prompt",
            "timestamp": "2025-01-01T00:00:00Z",
        },
        {
            "role": "assistant",
            "content": "Early response",
            "timestamp": "2025-01-01T00:00:01Z",
            "metadata": {"model": "model-early", "cost": 0.01},
        },
    ]
    # Pad to exceed _TAIL_BYTES (8192)
    messages.extend(
        {
            "role": "user" if i % 2 == 0 else "assistant",
            "content": f"Filler message {i}: {'y' * 100}",
            "timestamp": f"2025-01-01T00:{i:02d}:00Z",
        }
        for i in range(100)
    )
    # Switch to a different model at the end
    messages.append(
        {
            "role": "assistant",
            "content": "Late response with new model",
            "timestamp": "2025-01-01T01:41:00Z",
            "metadata": {"model": "model-late", "cost": 0.02},
        }
    )
    _make_conversation(logs_dir, "test-multi-model", messages)

    conv_file = logs_dir / "test-multi-model" / "conversation.jsonl"
    assert conv_file.stat().st_size > 8192

    full = list(get_conversations(detail=True))
    fast = list(get_conversations(detail=False))
    assert len(full) == len(fast) == 1

    # Both modes must return the same (most recent) model
    assert full[0].model == "model-late"
    assert fast[0].model == "model-late"
    assert fast[0].model == full[0].model


def test_get_user_conversations_skips_test_logs_before_scanning(logs_dir, monkeypatch):
    """User conversation listing must not scan test/eval logs at all."""
    _make_conversation(
        logs_dir,
        "real-conversation",
        [
            {
                "role": "user",
                "content": "hello",
                "timestamp": "2025-01-01T00:00:00Z",
            },
        ],
    )
    _make_conversation(
        logs_dir,
        "test-fixture-conversation",
        [
            {
                "role": "user",
                "content": "should be skipped",
                "timestamp": "2025-01-01T00:00:00Z",
            },
        ],
    )

    scanned: list[str] = []
    original_full_scan = conversations_mod._full_scan

    def wrapped_full_scan(conv_fn: Path):
        scanned.append(conv_fn.parent.name)
        if conv_fn.parent.name.startswith("test-"):
            raise AssertionError("test conversation was scanned on user path")
        return original_full_scan(conv_fn)

    monkeypatch.setattr("gptme.logmanager.conversations._full_scan", wrapped_full_scan)

    convs = list(get_user_conversations())
    assert [conv.id for conv in convs] == ["real-conversation"]
    assert scanned == ["real-conversation"]


@pytest.mark.parametrize(
    ("limit", "expected"),
    [(-5, 0), (0, 0), (1, 1), (10, 2), (sys.maxsize + 1, 2), (10**30, 2)],
)
def test_list_conversations_limit_bounds(logs_dir, limit, expected):
    """list_conversations clamps out-of-range limits instead of crashing islice().

    islice() rejects stop values outside [0, sys.maxsize], so both negative
    limits and limits larger than sys.maxsize (e.g. `chats list --limit 10**30`)
    previously raised ValueError. Clamping returns an empty/full list instead.
    """
    _make_conversation(
        logs_dir,
        "conv-one",
        [{"role": "user", "content": "hi", "timestamp": "2025-01-01T00:00:00Z"}],
    )
    _make_conversation(
        logs_dir,
        "conv-two",
        [{"role": "user", "content": "yo", "timestamp": "2025-01-02T00:00:00Z"}],
    )

    # Previously list_conversations(-5) raised ValueError from islice().
    convs = list_conversations(limit)
    assert len(convs) == expected


def test_conversation_meta_models_usage_interleaved(logs_dir):
    """ConversationMeta should accurately accumulate per-model usage across interleaved messages."""
    _make_conversation(
        logs_dir,
        "interleaved-models",
        [
            {"role": "user", "content": "Q1"},
            {
                "role": "assistant",
                "content": "A1",
                "metadata": {
                    "model": "openai/gpt-4o",
                    "cost": 0.04,
                    "usage": {
                        "input_tokens": 300,
                        "output_tokens": 100,
                        "cache_read_tokens": 100,
                    },
                },
            },
            {"role": "user", "content": "Q2"},
            {
                "role": "assistant",
                "content": "A2",
                "metadata": {
                    "model": "anthropic/claude-3-5-sonnet",
                    "cost": 0.10,
                    "usage": {
                        "input_tokens": 1000,
                        "output_tokens": 200,
                        "cache_read_tokens": 0,
                    },
                },
            },
            {"role": "user", "content": "Q3"},
            {
                "role": "assistant",
                "content": "A3",
                "metadata": {
                    "model": "openai/gpt-4o",
                    "cost": 0.06,
                    "usage": {
                        "input_tokens": 400,
                        "output_tokens": 150,
                        "cache_read_tokens": 200,
                    },
                },
            },
            {"role": "user", "content": "Q4"},
            {
                "role": "assistant",
                "content": "A4",
                "metadata": {
                    "model": "anthropic/claude-3-5-sonnet",
                    "cost": 0.05,
                    "usage": {
                        "input_tokens": 450,
                        "output_tokens": 100,
                        "cache_read_tokens": 50,
                    },
                },
            },
        ],
    )

    convs = list(get_conversations())
    assert len(convs) == 1
    meta = convs[0]

    assert "openai/gpt-4o" in meta.models_usage
    assert "anthropic/claude-3-5-sonnet" in meta.models_usage

    gpt4o = meta.models_usage["openai/gpt-4o"]
    assert abs(gpt4o["cost"] - 0.10) < 1e-6
    assert gpt4o["input_tokens"] == 1000  # (300 + 100) + (400 + 200)
    assert gpt4o["output_tokens"] == 250  # 100 + 150
    assert gpt4o["cache_read_tokens"] == 300  # 100 + 200

    claude = meta.models_usage["anthropic/claude-3-5-sonnet"]
    assert abs(claude["cost"] - 0.15) < 1e-6
    assert claude["input_tokens"] == 1500  # (1000 + 0) + (450 + 50)
    assert claude["output_tokens"] == 300  # 200 + 100
    assert claude["cache_read_tokens"] == 50  # 0 + 50


def _fast_and_full(logs_dir: Path, conv_id: str, messages: list[dict[str, object]]):
    _make_conversation(logs_dir, conv_id, messages)
    conversations_mod._count_messages.cache_clear()
    full = [c for c in get_conversations(detail=True) if c.id == conv_id]
    fast = [c for c in get_conversations(detail=False) if c.id == conv_id]
    assert len(full) == len(fast) == 1
    return fast[0], full[0]


@pytest.mark.parametrize("size", [100, 8200, 20000])
def test_detail_false_long_final_message(logs_dir, size):
    """A final line larger than the tail window must keep preview and model.

    Regression: the fast scanner dropped the partial first tail line, so a
    final JSONL line longer than _TAIL_BYTES consumed the whole tail and fast
    metadata lost the last-turn preview and model that the full scan reports.
    """
    messages: list[dict[str, object]] = [
        {
            "role": "user",
            "content": "Earlier question",
            "timestamp": "2025-01-01T00:00:00Z",
        },
        {
            "role": "assistant",
            "content": "final-answer-sentinel " + "x" * size,
            "timestamp": "2025-01-01T00:00:01Z",
            "metadata": {"model": "synthetic/test-model"},
        },
    ]
    fast, full = _fast_and_full(logs_dir, f"long-final-{size}", messages)
    assert full.last_message_preview is not None
    assert full.last_message_preview.startswith("final-answer-sentinel")
    assert fast.last_message_preview == full.last_message_preview
    assert fast.last_message_role == full.last_message_role == "assistant"
    assert fast.model == full.model == "synthetic/test-model"
    assert fast.messages == full.messages == 2


def test_detail_false_long_unicode_final_message(logs_dir):
    """Multi-byte content across the window boundary parses intact."""
    messages: list[dict[str, object]] = [
        {"role": "user", "content": "Fråga", "timestamp": "2025-01-01T00:00:00Z"},
        {
            "role": "assistant",
            "content": "svar-sentinel " + "åäö€😀" * 4000,
            "timestamp": "2025-01-01T00:00:01Z",
            "metadata": {"model": "synthetic/unicode-model"},
        },
    ]
    fast, full = _fast_and_full(logs_dir, "long-final-unicode", messages)
    data = (logs_dir / "long-final-unicode" / "conversation.jsonl").read_bytes()
    # The initial read starts on a UTF-8 continuation byte, not ASCII escapes.
    boundary = len(data) - conversations_mod._TAIL_BYTES
    assert data[boundary] & 0xC0 == 0x80
    assert fast.last_message_preview == full.last_message_preview
    assert (
        full.last_message_preview is not None
        and full.last_message_preview.startswith("svar-sentinel")
    )
    assert fast.model == full.model == "synthetic/unicode-model"


def test_detail_false_large_trailing_tool_message(logs_dir):
    """A huge tool result after the last answer must not hide that answer."""
    messages: list[dict[str, object]] = [
        {"role": "user", "content": "Run it", "timestamp": "2025-01-01T00:00:00Z"},
        {
            "role": "assistant",
            "content": "answer-before-tool-sentinel",
            "timestamp": "2025-01-01T00:00:01Z",
            "metadata": {"model": "synthetic/tool-model"},
        },
        {
            "role": "system",
            "content": "Ran shell command\n" + "output line\n" * 3000,
            "timestamp": "2025-01-01T00:00:02Z",
        },
    ]
    fast, full = _fast_and_full(logs_dir, "large-trailing-tool", messages)
    assert full.last_message_preview == "answer-before-tool-sentinel"
    assert fast.last_message_preview == full.last_message_preview
    assert fast.last_message_role == full.last_message_role == "assistant"
    assert fast.model == full.model == "synthetic/tool-model"
    assert fast.messages == full.messages == 3


@pytest.mark.parametrize("trailing_newline", [False, True])
def test_tail_reads_each_chunk_once(trailing_newline: bool) -> None:
    """Large tool tails must not reread windows or pull in old history."""

    class CountingReader(BytesIO):
        reads: list[int]

        def __init__(self, data: bytes) -> None:
            super().__init__(data)
            self.reads = []

        def read(self, size: int | None = -1) -> bytes:
            self.reads.append(-1 if size is None else size)
            return super().read(size)

    old = json.dumps({"role": "system", "content": "old" * 100000}).encode()
    answer = json.dumps(
        {"role": "assistant", "content": "answer", "metadata": {"model": "test"}}
    ).encode()
    tool = json.dumps({"role": "system", "content": "tool" * 20000}).encode()
    tail = answer + b"\n" + tool + (b"\n" if trailing_newline else b"")
    data = old + b"\n" + tail
    reader = CountingReader(data)
    for line in conversations_mod._read_tail_lines(reader, len(data)):
        if conversations_mod._is_candidate_line(line):
            assert line == answer
            break
    else:
        pytest.fail("missing assistant line")
    assert all(0 < size <= conversations_mod._TAIL_BYTES for size in reader.reads)
    assert sum(reader.reads) <= len(tail) + conversations_mod._TAIL_BYTES


@pytest.mark.parametrize("chunk_size", [1, 2, 7, 32, 8192])
@pytest.mark.parametrize("data", [b"", b"one", b"one\n", b"one\ntwo", b"one\n\ntwo\n"])
def test_tail_line_chunk_boundaries(
    monkeypatch: pytest.MonkeyPatch, chunk_size: int, data: bytes
) -> None:
    """Line reconstruction handles BOF, empty lines and a missing final LF."""
    monkeypatch.setattr(conversations_mod, "_TAIL_BYTES", chunk_size)
    lines = list(conversations_mod._read_tail_lines(BytesIO(data), len(data)))
    assert [line for line in lines if line] == list(reversed(data.split()))


def test_detail_false_long_user_message_keeps_previous_model(logs_dir):
    """Completing a long user line must not hide the preceding model."""
    messages: list[dict[str, object]] = [
        {"role": "system", "content": "padding" * 20000},
        {
            "role": "assistant",
            "content": "a" * 1000,
            "metadata": {"model": "synthetic/previous-model"},
        },
        {"role": "user", "content": "u" * 16000},
    ]
    fast, full = _fast_and_full(logs_dir, "long-user-previous-model", messages)
    assert fast.last_message_preview == full.last_message_preview
    assert fast.model == full.model == "synthetic/previous-model"


def test_unknown_chat_config_key_does_not_hide_other_conversations(logs_dir):
    """An unknown saved key does not hide listings or discard valid fields."""
    messages: list[dict[str, object]] = [{"role": "user", "content": "hi"}]
    _make_conversation(logs_dir, "good", messages)
    bad = _make_conversation(logs_dir, "bad", messages)
    config = '[chat]\nname = "Bad"\nfuture_key = 1\n'
    (bad / "config.toml").write_text(config)

    found = {conv.id: conv for conv in list_conversations()}
    assert set(found) == {"good", "bad"}
    assert found["bad"].name == "Bad"
    assert (bad / "config.toml").read_text() == config


def test_count_messages_cache_sees_same_tick_writes(tmp_path):
    """Appends and rewrites within one mtime tick must not return a cached count."""
    import os

    conv = tmp_path / "conversation.jsonl"
    line = b'{"role": "user", "content": "' + b"x" * 200 + b'"}\n'
    other = b'{"role": "user", "content": "' + b"y" * 200 + b'"}\n'
    conv.write_bytes(line * 3)
    ts = 1_800_000_000_000_000_000
    os.utime(conv, ns=(ts, ts))
    conversations_mod._count_messages.cache_clear()

    def count() -> int:
        st = conv.stat()
        return conversations_mod._count_messages(
            str(conv), st.st_mtime_ns, st.st_size, st.st_ino
        )

    assert count() == 3
    with open(conv, "ab") as f:
        f.write(line)
    os.utime(conv, ns=(ts, ts))  # append landed in the same timestamp tick
    assert count() == 4

    # A rewrite (undo/edit) replaces the file through a temporary file. Here
    # the replacement has the same size and timestamp but one message fewer.
    tmp = tmp_path / "conversation.jsonl.tmp"
    tmp.write_bytes(line * 2 + other[:-1] + b" " * len(line) + b"\n")
    assert tmp.stat().st_size == conv.stat().st_size
    os.utime(tmp, ns=(ts, ts))
    os.replace(tmp, conv)
    assert count() == 3


def test_count_messages_cache_survives_large_listing(
    logs_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Repeated scans of more than 256 large logs must not recount every file."""
    # Exercise the in-process count cache without the SQLite metadata shortcut.
    monkeypatch.setenv("GPTME_CONVERSATIONS_INDEX", "0")
    messages: list[dict[str, object]] = [
        {
            "role": "user",
            "content": "x" * 600,
            "timestamp": "2026-01-01T00:00:00Z",
        }
    ] * 20
    count = 300
    for i in range(count):
        conv_dir = _make_conversation(logs_dir, f"conv-{i:04d}", messages)
        assert (conv_dir / "conversation.jsonl").stat().st_size > 8192

    conversations_mod._count_messages.cache_clear()
    conversations_mod._fast_meta_cached.cache_clear()
    try:
        first = [meta.messages for meta in get_conversations(detail=False)]
        after_first_count = conversations_mod._count_messages.cache_info()
        after_first_meta = conversations_mod._fast_meta_cached.cache_info()
        second = [meta.messages for meta in get_conversations(detail=False)]
        after_second_count = conversations_mod._count_messages.cache_info()
        after_second_meta = conversations_mod._fast_meta_cached.cache_info()
        assert first == second == [20] * count
        assert after_first_count.misses == count
        assert after_first_meta.misses == count
        assert after_second_count.misses == count, (
            "second listing recounted unchanged logs"
        )
        assert after_second_meta.misses == count, (
            "second listing re-read unchanged metadata"
        )
        assert after_second_meta.hits == count
    finally:
        conversations_mod._count_messages.cache_clear()
        conversations_mod._fast_meta_cached.cache_clear()


def test_fast_meta_cache_invalidation_and_isolation(
    logs_dir: Path, tmp_path: Path
) -> None:
    """_fast_meta_cached must invalidate on conv/config/metadata/agent edits and isolate mutables."""
    import os

    messages: list[dict[str, object]] = [
        {
            "role": "user",
            "content": "x" * 600,
            "timestamp": "2026-01-01T00:00:00Z",
        }
    ] * 20
    conv_dir = _make_conversation(logs_dir, "conv-cache-test", messages)
    conv_file = conv_dir / "conversation.jsonl"
    assert conv_file.stat().st_size > 8192

    agent_dir = tmp_path / "agent"
    agent_dir.mkdir()
    agent_toml = agent_dir / "gptme.toml"
    agent_toml.write_text('[agent]\nname = "AgentOne"\n', encoding="utf-8")

    cfg_file = conv_dir / "config.toml"
    cfg_file.write_text(
        f'[chat]\nname = "NameOne"\nagent = "{agent_dir}"\n', encoding="utf-8"
    )
    meta_file = conv_dir / "metadata.toml"
    meta_file.write_text('starred = false\ntags = ["alpha"]\n', encoding="utf-8")

    ts = 1_800_000_000_000_000_000
    for f in (conv_file, cfg_file, meta_file, agent_toml):
        os.utime(f, ns=(ts, ts))

    conversations_mod._count_messages.cache_clear()
    conversations_mod._fast_meta_cached.cache_clear()
    try:
        # Pass 1: miss; Pass 2: hit
        m1 = list(get_conversations(detail=False))[0]
        assert m1.name == "NameOne"
        assert m1.agent_name == "AgentOne"
        assert m1.starred is False
        assert m1.tags == ["alpha"]
        assert m1.messages == 20

        # Mutating returned containers must not poison cached values
        m1.tags.append("poisoned")
        m2 = list(get_conversations(detail=False))[0]
        assert m2.tags == ["alpha"]
        assert conversations_mod._fast_meta_cached.cache_info().hits == 1

        # Same-tick metadata.toml atomic update invalidates _fast_meta_cached
        # while _count_messages STILL hits (conversation.jsonl unchanged).
        tmp_meta = conv_dir / "metadata.toml.tmp"
        tmp_meta.write_text('starred = true\ntags = ["beta"]\n', encoding="utf-8")
        os.utime(tmp_meta, ns=(ts, ts))
        os.replace(tmp_meta, meta_file)
        m3 = list(get_conversations(detail=False))[0]
        assert m3.starred is True
        assert m3.tags == ["beta"]
        assert conversations_mod._count_messages.cache_info().hits == 1

        # Same-tick config.toml atomic update invalidates _fast_meta_cached
        tmp_cfg = conv_dir / "config.toml.tmp"
        tmp_cfg.write_text(
            f'[chat]\nname = "NameTwo"\nagent = "{agent_dir}"\n', encoding="utf-8"
        )
        os.utime(tmp_cfg, ns=(ts, ts))
        os.replace(tmp_cfg, cfg_file)
        m4 = list(get_conversations(detail=False))[0]
        assert m4.name == "NameTwo"

        # Editing agent's gptme.toml is seen immediately (resolved outside _fast_meta_cached)
        agent_toml.write_text('[agent]\nname = "AgentTwo"\n', encoding="utf-8")
        os.utime(agent_toml, ns=(ts + 1_000_000_000, ts + 1_000_000_000))
        m5 = list(get_conversations(detail=False))[0]
        assert m5.agent_name == "AgentTwo"

        # Same-tick append to conversation.jsonl invalidates both caches
        with open(conv_file, "ab") as fh:
            fh.write(
                b'{"role": "assistant", "content": "new-reply", "timestamp": "2026-01-01T00:01:00Z"}\n'
            )
        os.utime(conv_file, ns=(ts, ts))
        m6 = list(get_conversations(detail=False))[0]
        assert m6.messages == 21
        assert m6.last_message_preview == "new-reply"
    finally:
        conversations_mod._count_messages.cache_clear()
        conversations_mod._fast_meta_cached.cache_clear()


def _large_conversation(logs_dir: Path, conv_id: str) -> Path:
    messages: list[dict[str, object]] = [
        {"role": "user", "content": "x" * 600, "timestamp": "2026-01-01T00:00:00Z"}
    ] * 20
    conv_dir = _make_conversation(logs_dir, conv_id, messages)
    assert (conv_dir / "conversation.jsonl").stat().st_size > 8192
    return conv_dir


@pytest.mark.skipif(sys.platform == "win32", reason="symlinks need privileges")
def test_fast_meta_cache_follows_retargeted_workspace_link(
    logs_dir: Path, tmp_path: Path
) -> None:
    """Retargeting a linked <conv>/workspace under `@log` must reach listings."""
    conv_dir = _large_conversation(logs_dir, "conv-ws-link")
    (conv_dir / "config.toml").write_text(
        '[chat]\nworkspace = "@log"\n', encoding="utf-8"
    )
    first, second = tmp_path / "ws-one", tmp_path / "ws-two"
    first.mkdir()
    second.mkdir()
    link = conv_dir / "workspace"
    link.symlink_to(first, target_is_directory=True)

    conversations_mod._fast_meta_cached.cache_clear()
    try:
        assert list(get_conversations(detail=False))[0].workspace == str(first)
        # Same config.toml and conversation.jsonl: only the link changes.
        link.unlink()
        link.symlink_to(second, target_is_directory=True)
        assert list(get_conversations(detail=False))[0].workspace == str(second)
    finally:
        conversations_mod._fast_meta_cached.cache_clear()


def test_fast_meta_cache_does_not_pin_failed_reads(
    logs_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A transient config/metadata read failure must be retried, not cached."""
    import gptme.config.chat as chat_mod

    conv_dir = _large_conversation(logs_dir, "conv-read-fail")
    (conv_dir / "config.toml").write_text('[chat]\nname = "Named"\n', encoding="utf-8")
    (conv_dir / "metadata.toml").write_text("starred = true\n", encoding="utf-8")

    real_read_config = chat_mod._read_config_text
    real_read_metadata = conversations_mod.read_metadata
    failing = {"config": True, "metadata": True}

    def flaky_config(path: Path) -> str:
        if failing["config"]:
            raise PermissionError("sharing violation")
        return real_read_config(path)

    def flaky_metadata(logdir: Path, **kwargs: bool):
        if failing["metadata"]:
            raise PermissionError("sharing violation")
        return real_read_metadata(logdir, **kwargs)

    monkeypatch.setattr(chat_mod, "_read_config_text", flaky_config)
    monkeypatch.setattr(conversations_mod, "read_metadata", flaky_metadata)

    conversations_mod._fast_meta_cached.cache_clear()
    try:
        broken = list(get_conversations(detail=False))[0]
        assert broken.name == "conv-read-fail"
        assert broken.starred is False

        # Files are untouched, so the stat keys are identical to the failed read.
        failing["config"] = failing["metadata"] = False
        healed = list(get_conversations(detail=False))[0]
        assert healed.name == "Named"
        assert healed.starred is True
    finally:
        conversations_mod._fast_meta_cached.cache_clear()


@pytest.mark.parametrize("detail", [True, False])
def test_unnamed_conversation_gets_readable_name(logs_dir, capsys, detail):
    """Listings show a generated ID as words, and still print the ID itself."""
    from gptme.tools.chats import list_chats

    conv_id = "2026-12-19-dancing-blue-walrus"
    conv_dir = _make_conversation(
        logs_dir,
        conv_id,
        [{"role": "user", "content": "hi", "timestamp": "2026-12-19T00:00:00+00:00"}],
    )

    (conv,) = get_conversations(detail=detail)
    assert (conv.id, conv.name) == (conv_id, "Dancing Blue Walrus")
    assert LogManager.load(conv_dir, lock=False).name == "Dancing Blue Walrus"

    list_chats()
    assert f"Dancing Blue Walrus (id: {conv_id}) (1 msgs)" in capsys.readouterr().out

    (conv_dir / "config.toml").write_text('[chat]\nname = "Fix login"\n')
    (conv,) = get_conversations(detail=detail)
    assert conv.name == "Fix login"


def _settle(conv_dir: Path) -> None:
    """Backdate a conversation's files past the index's racy-clean window."""
    import os

    for p in [conv_dir, *conv_dir.rglob("*")]:
        st = p.stat()
        os.utime(p, ns=(st.st_atime_ns, st.st_mtime_ns - 10_000_000_000))


def test_conv_index_caches_and_invalidates_on_mutations(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """SQLite metadata index hits on unchanged files and invalidates on edits."""

    from gptme.logmanager import conv_index

    logs_dir = tmp_path / "logs"
    logs_dir.mkdir()
    cache_dir = tmp_path / "cache"
    monkeypatch.setattr("gptme.logmanager.conversations.get_logs_dir", lambda: logs_dir)
    monkeypatch.setattr(conv_index, "_trusted_cache_base", str(cache_dir))
    monkeypatch.setenv("GPTME_CONVERSATIONS_INDEX", "1")

    conv_dir = _make_conversation(
        logs_dir,
        "cached-conv",
        [
            {
                "role": "user",
                "content": "first message",
                "timestamp": "2026-01-01T00:00:00Z",
            }
        ],
    )

    scans = 0
    real_full_scan = conversations_mod._full_scan

    def counting_full_scan(conv_fn: Path):
        nonlocal scans
        scans += 1
        return real_full_scan(conv_fn)

    monkeypatch.setattr(conversations_mod, "_full_scan", counting_full_scan)

    # A just-written conversation is racily clean: read, but not cached.
    list_conversations(10, detail=True)
    assert scans == 1
    scans = 0
    _settle(conv_dir)

    # Cold call populates the SQLite metadata cache.
    first = list_conversations(10, detail=True)
    assert len(first) == 1
    assert first[0].messages == 1
    assert scans == 1

    # Warm call hits SQLite cache without re-scanning conversation.jsonl.
    second = list_conversations(10, detail=True)
    assert len(second) == 1
    assert second[0].messages == 1
    assert scans == 1

    # Mutating conversation.jsonl invalidates cache.
    jsonl = conv_dir / "conversation.jsonl"
    with jsonl.open("a", encoding="utf-8") as f:
        f.write(
            json.dumps(
                {
                    "role": "assistant",
                    "content": "second message",
                    "timestamp": "2026-01-01T00:00:01Z",
                }
            )
            + "\n"
        )
    _settle(conv_dir)
    third = list_conversations(10, detail=True)
    assert third[0].messages == 2
    assert scans == 2

    # Mutating config.toml invalidates cache (picks up new name).
    cfg = conv_dir / "config.toml"
    cfg.write_text('[chat]\nname = "Renamed Chat"\n', encoding="utf-8")
    _settle(conv_dir)
    fourth = list_conversations(10, detail=True)
    assert fourth[0].name == "Renamed Chat"
    assert scans == 3

    # Mutating metadata.toml invalidates cache (picks up starred flag).
    meta_toml = conv_dir / "metadata.toml"
    meta_toml.write_text("starred = true\n", encoding="utf-8")
    _settle(conv_dir)
    fifth = list_conversations(10, detail=True)
    assert fifth[0].starred is True
    assert scans == 4

    # Adding a branch file invalidates detail=True cache.
    branches_dir = conv_dir / "branches"
    branches_dir.mkdir()
    (branches_dir / "alt.jsonl").write_text("{}\n", encoding="utf-8")
    _settle(conv_dir)
    sixth = list_conversations(10, detail=True)
    assert sixth[0].branches == 2
    assert scans == 5

    # GPTME_CONVERSATIONS_INDEX=0 disables cache cleanly.
    monkeypatch.setenv("GPTME_CONVERSATIONS_INDEX", "0")
    seventh = list_conversations(10, detail=True)
    assert seventh[0].branches == 2
    assert scans == 6


def test_fast_search_handles_parallel_batches_unicode_and_escapes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Fast prefilter handles >head batches, Unicode case-folding, and JSON escapes."""
    import os

    from gptme.logmanager import conv_index
    from gptme.tools.chats import search_chats

    logs_dir = tmp_path / "logs"
    logs_dir.mkdir()
    cache_dir = tmp_path / "cache"
    monkeypatch.setattr("gptme.logmanager.conversations.get_logs_dir", lambda: logs_dir)
    monkeypatch.setattr(conv_index, "_trusted_cache_base", str(cache_dir))
    monkeypatch.setenv("GPTME_CONVERSATIONS_INDEX", "1")

    base_ts = 1_700_000_000
    # Create 45 conversations so the search crosses _SYNC_SEARCH_HEAD (32)
    # into the parallel batch executor.
    for i in range(45):
        conv_id = f"2026-01-01-conv-{i:03d}"
        if i == 2:
            content = 'Needle with "quotes" and path C:\\temp\\file'
        elif i == 5:
            content = "FRÅGA om svensk text"
        elif i == 40:
            content = "Recent deep-token-alpha hit"
        else:
            content = f"Filler conversation {i}"
        conv_dir = _make_conversation(
            logs_dir,
            conv_id,
            [{"role": "user", "content": content, "timestamp": "2026-01-01T00:00:00Z"}],
        )
        os.utime(conv_dir / "conversation.jsonl", (base_ts + i, base_ts + i))

    # 1. Plain ASCII query hitting an older conversation beyond head_end (32).
    search_chats('with "quotes"', max_results=5)
    out = capsys.readouterr().out
    assert "2026-01-01-conv-002" in out

    # 2. Non-ASCII Unicode case-insensitive query beyond head_end (32).
    search_chats("fråga", max_results=5)
    out = capsys.readouterr().out
    assert "2026-01-01-conv-005" in out

    # 3. Fast ASCII head hit.
    search_chats("deep-token-alpha", max_results=5)
    out = capsys.readouterr().out
    assert "2026-01-01-conv-040" in out


def test_conv_index_sees_same_size_same_tick_replacement(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An atomic rewrite keeping size and mtime (undo/edit) still invalidates."""
    import os

    from gptme.logmanager import conv_index

    logs_dir = tmp_path / "logs"
    logs_dir.mkdir()
    monkeypatch.setattr("gptme.logmanager.conversations.get_logs_dir", lambda: logs_dir)
    monkeypatch.setattr(conv_index, "_trusted_cache_base", str(tmp_path / "cache"))
    monkeypatch.setenv("GPTME_CONVERSATIONS_INDEX", "1")

    def msg(content: str) -> dict[str, object]:
        return {"role": "user", "content": content, "timestamp": "2026-01-01T00:00:00Z"}

    conv_dir = _make_conversation(logs_dir, "conv", [msg("alpha one")])
    _settle(conv_dir)
    jsonl = conv_dir / "conversation.jsonl"
    st = jsonl.stat()
    assert list_conversations(10, detail=True)[0].last_message_preview == "alpha one"

    tmp = conv_dir / "conversation.jsonl.tmp"
    tmp.write_text(json.dumps(msg("bravo two")) + "\n", encoding="utf-8")
    os.utime(tmp, ns=(st.st_atime_ns, st.st_mtime_ns))
    os.replace(tmp, jsonl)
    assert jsonl.stat().st_size == st.st_size
    assert list_conversations(10, detail=True)[0].last_message_preview == "bravo two"


def test_list_conversations_fills_limit_past_unreadable_entries(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Unreadable newest entries are skipped without shortening the page."""
    import os

    if os.name != "posix" or os.geteuid() == 0:
        pytest.skip("needs a non-root POSIX user for mode 000")
    logs_dir = tmp_path / "logs"
    logs_dir.mkdir()
    monkeypatch.setattr("gptme.logmanager.conversations.get_logs_dir", lambda: logs_dir)
    msgs: list[dict[str, object]] = [
        {"role": "user", "content": "hi", "timestamp": "2026-01-01T00:00:00Z"}
    ]
    unreadable = []
    for i in range(10):
        conv_dir = _make_conversation(logs_dir, f"conv-{i}", msgs)
        jsonl = conv_dir / "conversation.jsonl"
        os.utime(jsonl, ns=(i * 10**9, (1_700_000_000 + i) * 10**9))
        if i >= 4:  # the six newest: more than any fixed scan margin
            unreadable.append(jsonl)
    for jsonl in unreadable:
        jsonl.chmod(0)
    try:
        got = list_conversations(3, detail=False)
        assert [c.id for c in got] == ["conv-3", "conv-2", "conv-1"]
    finally:
        for jsonl in unreadable:
            jsonl.chmod(0o644)


def test_raw_prefilter_skipped_for_letters_non_ascii_lowercases_to() -> None:
    """KELVIN SIGN lowercases to 'k' and U+0130 to 'i'; bytes.lower() cannot."""
    from gptme.logmanager import conv_index

    assert conv_index.can_use_raw_bytes_prefilter("abc")
    assert not conv_index.can_use_raw_bytes_prefilter("kelvin")
    assert not conv_index.can_use_raw_bytes_prefilter("Ink")


def test_conv_index_row_does_not_outlive_an_edit_made_while_reading(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A rename landing while metadata is built must not be cached as current."""
    import os

    from gptme.logmanager import conv_index

    logs_dir = tmp_path / "logs"
    logs_dir.mkdir()
    monkeypatch.setattr("gptme.logmanager.conversations.get_logs_dir", lambda: logs_dir)
    monkeypatch.setattr(conv_index, "_trusted_cache_base", str(tmp_path / "cache"))
    monkeypatch.setenv("GPTME_CONVERSATIONS_INDEX", "1")
    msgs: list[dict[str, object]] = [
        {"role": "user", "content": "hi", "timestamp": "2026-01-01T00:00:00Z"}
    ]
    conv_dir = _make_conversation(logs_dir, "conv", msgs)
    cfg = conv_dir / "config.toml"
    cfg.write_text('[chat]\nname = "Old"\n', encoding="utf-8")
    _settle(conv_dir)

    real = conversations_mod._meta_from_file

    def rename_during_read(conv_fn: Path, **kwargs):
        meta = real(conv_fn, **kwargs)
        cfg.write_text('[chat]\nname = "New name"\n', encoding="utf-8")
        st = cfg.stat()
        os.utime(cfg, ns=(st.st_atime_ns, st.st_mtime_ns - 10_000_000_000))
        return meta

    monkeypatch.setattr(conversations_mod, "_meta_from_file", rename_during_read)
    assert list_conversations(10, detail=False)[0].name == "Old"
    monkeypatch.setattr(conversations_mod, "_meta_from_file", real)
    assert list_conversations(10, detail=False)[0].name == "New name"


def test_search_candidates_stop_within_a_parallel_batch_at_deadline(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The deadline is honoured per file, not once per 128-file batch."""
    import os
    import threading

    from gptme.logmanager import conv_index

    clock = {"now": 0.0}
    calls = {"n": 0}
    lock = threading.Lock()

    def fake_match(conv_fn, **kwargs):
        with lock:
            calls["n"] += 1
            if calls["n"] >= 40:
                clock["now"] = 100.0
        return True

    monkeypatch.setattr(conv_index, "_file_matches_query", fake_match)
    monkeypatch.setattr(conv_index.time, "monotonic", lambda: clock["now"])
    st = os.stat(__file__)
    scanned = [(Path(f"/nonexistent/{i}/conversation.jsonl"), st) for i in range(160)]
    progress: dict[str, int | bool] = {}
    hits = list(
        conv_index.iter_search_candidates(
            "abc",
            scanned,
            logs_dir=Path("/nonexistent"),
            deadline=50.0,
            progress=progress,
        )
    )
    assert progress["timed_out"] is True
    assert len(hits) < 40 + 16, len(hits)


def test_fast_search_reads_the_active_view_like_read_chat(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A compacted conversation is searched in its active view, as LogManager.load shows it."""
    from gptme.logmanager import conv_index
    from gptme.tools.chats import search_chats

    logs_dir = tmp_path / "logs"
    logs_dir.mkdir()
    monkeypatch.setattr("gptme.logmanager.conversations.get_logs_dir", lambda: logs_dir)
    monkeypatch.setattr(conv_index, "_trusted_cache_base", str(tmp_path / "cache"))
    monkeypatch.setenv("GPTME_CONVERSATIONS_INDEX", "1")

    ts = "2026-01-01T00:00:00Z"
    conv_dir = _make_conversation(
        logs_dir,
        "2026-01-01-compacted",
        [
            {"role": "user", "content": "first", "timestamp": ts},
            {"role": "assistant", "content": "compactedawayword", "timestamp": ts},
        ],
    )
    views = conv_dir / "views"
    views.mkdir()
    (views / "compacted-1.jsonl").write_text(
        json.dumps({"role": "user", "content": "summaryonlyword", "timestamp": ts})
        + "\n"
    )
    (views / ".current").write_text("compacted-1")

    search_chats("summaryonlyword", max_results=5)
    out = capsys.readouterr().out
    assert "2026-01-01-compacted" in out
    assert "message 1," in out  # position in the view, which read_chat opens

    search_chats("compactedawayword", max_results=5)
    assert "No results found" in capsys.readouterr().out

    # A view with bytes but no readable rows is ignored, as LogManager does.
    (views / "compacted-1.jsonl").write_text("not json\n")
    search_chats("compactedawayword", max_results=5)
    assert "2026-01-01-compacted" in capsys.readouterr().out


@pytest.mark.parametrize(
    ("content", "expected"),
    [
        ("<think>plan</think>Answer", "Answer"),
        ("<thinking>a</thinking>x<think>b</think>y", "xy"),
        ("Answer<think>never closed", "Answer"),
        ("<think>a</think>kept<think>never closed", "kept"),
        ("<think>mismatched</thinking>rest", "rest"),
    ],
)
def test_parse_preview_strips_think_blocks(content: str, expected: str) -> None:
    import json

    from gptme.logmanager.conversations import _parse_preview

    line = json.dumps({"role": "assistant", "content": content}).encode()
    assert _parse_preview(line) == ("assistant", expected)


def test_parse_preview_unterminated_think_openers_are_linear() -> None:
    """A large last message with many ``<think>`` openers and no closer
    (112 KB took ~6 s with the lazy regex) must not stall the listing."""
    import json
    import time

    from gptme.logmanager.conversations import _parse_preview

    line = json.dumps({"role": "user", "content": "<think>" * 20000}).encode()
    start = time.perf_counter()
    assert _parse_preview(line) == (None, None)
    assert time.perf_counter() - start < 2.0


@pytest.mark.parametrize("detail", [False, True])
def test_sqlite_index_does_not_pin_failed_metadata_reads(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, detail: bool
) -> None:
    """A transient metadata read error must not be persisted into the SQLite index."""
    from gptme.logmanager import conv_index
    from gptme.logmanager import conversations as conv_mod

    logs_dir = tmp_path / "logs"
    logs_dir.mkdir()
    monkeypatch.setattr(conv_mod, "get_logs_dir", lambda: logs_dir)
    monkeypatch.setattr(conv_index, "_trusted_cache_base", str(tmp_path / "cache"))
    monkeypatch.setenv("GPTME_CONVERSATIONS_INDEX", "1")
    conv_mod._fast_meta_cached.cache_clear()

    ts = "2026-01-01T00:00:00Z"
    conv_dir = _make_conversation(
        logs_dir,
        "2026-01-01-transient-fail",
        [{"role": "user", "content": "hello", "timestamp": ts}],
    )
    (conv_dir / "metadata.toml").write_text("starred = true\n")
    _settle(conv_dir)

    real_read_metadata = conv_mod.read_metadata
    fail = {"on": True}

    def flaky_read_metadata(path: Path, *, strict: bool = False):
        if fail["on"]:
            if strict:
                raise OSError("simulated sharing violation")
            return conv_mod.ConversationMetadata()
        return real_read_metadata(path, strict=strict)

    monkeypatch.setattr(conv_mod, "read_metadata", flaky_read_metadata)

    first = list(conv_mod.get_conversations(detail=detail))
    assert len(first) == 1
    assert first[0].starred is False

    # Once the transient error clears, the next listing must read the real
    # metadata instead of returning the degraded row from SQLite.
    fail["on"] = False
    second = list(conv_mod.get_conversations(detail=detail))
    assert len(second) == 1
    assert second[0].starred is True


@pytest.fixture
def indexed_logs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """An empty logs dir with the persistent index switched on."""
    from gptme.logmanager import conv_index

    logs = tmp_path / "logs"
    logs.mkdir()
    monkeypatch.setattr(conversations_mod, "get_logs_dir", lambda: logs)
    monkeypatch.setattr(conv_index, "_trusted_cache_base", str(tmp_path / "cache"))
    monkeypatch.setenv("GPTME_CONVERSATIONS_INDEX", "1")
    return logs


def _index_bytes(tmp_path: Path) -> bytes:
    files = (tmp_path / "cache" / "gptme").glob("conversations-index.sqlite*")
    return b"".join(f.read_bytes() for f in files)


_HELLO: dict[str, object] = {
    "role": "user",
    "content": "hello",
    "timestamp": "2026-01-01T00:00:00Z",
}


def test_conv_index_does_not_cache_a_just_changed_branches_dir(
    indexed_logs: Path,
) -> None:
    """A branch added in the same mtime tick as the listing is still counted."""
    import os

    conv_dir = _make_conversation(indexed_logs, "conv", [_HELLO])
    _settle(conv_dir)
    branches = conv_dir / "branches"
    branches.mkdir(exist_ok=True)
    (branches / "a.jsonl").write_text("")
    st = branches.stat()
    assert list_conversations(10, detail=True)[0].branches == 2

    (branches / "b.jsonl").write_text("")
    os.utime(branches, ns=(st.st_atime_ns, st.st_mtime_ns))
    assert list_conversations(10, detail=True)[0].branches == 3


@pytest.mark.parametrize("detail", [False, True])
def test_conv_index_does_not_pin_agent_fields(
    indexed_logs: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, detail: bool
) -> None:
    """A failed read of the agent's config heals on the next listing."""
    agent_dir = tmp_path / "agent"
    agent_dir.mkdir()
    (agent_dir / "gptme.toml").write_text('[agent]\nname = "Ada"\n')
    _settle(agent_dir)
    conv_dir = _make_conversation(indexed_logs, "conv", [_HELLO])
    (conv_dir / "config.toml").write_text(f'[chat]\nagent = "{agent_dir.as_posix()}"\n')
    _settle(conv_dir)

    with monkeypatch.context() as m:
        m.setattr(conversations_mod, "get_project_config", lambda *a, **kw: None)
        assert list_conversations(10, detail=detail)[0].agent_name is None
    assert list_conversations(10, detail=detail)[0].agent_name == "Ada"


@pytest.mark.parametrize("others", [["kept"], []], ids=["one left", "none left"])
@pytest.mark.parametrize("through_gptme", [True, False])
def test_conv_index_forgets_deleted_conversations(
    indexed_logs: Path, tmp_path: Path, through_gptme: bool, others: list[str]
) -> None:
    """A deleted conversation's last message does not stay in the index."""
    import shutil

    from gptme.logmanager import conv_index

    secret = {**_HELLO, "content": "my secret plan"}
    conv_dir = _make_conversation(indexed_logs, "gone", [secret])
    _settle(conv_dir)
    for name in others:
        _settle(_make_conversation(indexed_logs, name, [_HELLO]))
    list_conversations(10)
    assert b"my secret plan" in _index_bytes(tmp_path)

    if through_gptme:
        assert conversations_mod.delete_conversation("gone")
    else:
        shutil.rmtree(conv_dir)
        # The next process cleans up, even if it only reads from the index.
        conv_index._cleaned_logs_dirs.clear()
        assert [c.id for c in list_conversations(10)] == others
    assert b"my secret plan" not in _index_bytes(tmp_path)


@pytest.mark.skipif(os.name != "posix", reason="POSIX file modes")
def test_conv_index_is_made_private(indexed_logs: Path, tmp_path: Path) -> None:
    """An index that others can open is replaced, with its sidecar files."""
    _settle(_make_conversation(indexed_logs, "conv", [_HELLO]))
    db = tmp_path / "cache" / "gptme" / "conversations-index.sqlite"
    db.parent.mkdir(parents=True)
    old = [Path(f"{db}{suffix}") for suffix in ("", "-wal", "-shm")]
    for f in old:
        f.touch()
        f.chmod(0o644)
    list_conversations(10)
    assert db.stat().st_size
    assert all(f.stat().st_mode & 0o077 == 0 for f in old if f.exists())


@pytest.mark.parametrize(
    ("raw", "query"), [(r"\u0061bc", "abc"), (r"a\/b", "a/b"), ("xyz", "abc")]
)
def test_search_finds_escaped_plain_characters(
    indexed_logs: Path, raw: str, query: str, capsys: pytest.CaptureFixture[str]
) -> None:
    """JSON may escape plain characters, though gptme itself does not."""
    from gptme.tools.chats import search_chats

    conv_dir = _make_conversation(indexed_logs, "escaped", [_HELLO])
    path = conv_dir / "conversation.jsonl"
    path.write_text(path.read_text().replace("hello", raw))
    search_chats(query)
    assert ("escaped" in capsys.readouterr().out) == (raw != "xyz")


def test_scan_orders_same_time_conversations_by_id(indexed_logs: Path) -> None:
    """The server's cursors rely on (modified, id), newest and highest first."""
    import os

    for name in ("b", "c", "a"):
        conv_dir = _make_conversation(indexed_logs, name, [_HELLO])
        os.utime(conv_dir / "conversation.jsonl", (1_700_000_000, 1_700_000_000))
    assert [c.id for c in list_conversations(10)] == ["c", "b", "a"]


def test_parallel_search_keeps_matches_found_before_batch_deadline(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Matches already found in a parallel batch are yielded even if the deadline passes mid-batch."""
    import os
    import threading

    from gptme.logmanager import conv_index

    clock = {"now": 0.0}
    lock = threading.Lock()
    calls = {"n": 0}

    def fake_match(conv_fn: Path, **_kwargs: object) -> bool:
        with lock:
            calls["n"] += 1
            if calls["n"] >= 40:
                clock["now"] = 100.0
        return conv_fn.parent.name == "35"

    monkeypatch.setattr(conv_index, "_file_matches_query", fake_match)
    monkeypatch.setattr(conv_index.time, "monotonic", lambda: clock["now"])
    st = os.stat(__file__)
    scanned = [(Path(f"/nonexistent/{i}/conversation.jsonl"), st) for i in range(60)]
    progress: dict[str, int | bool] = {}
    hits = list(
        conv_index.iter_search_candidates(
            "abc",
            scanned,
            logs_dir=Path("/nonexistent"),
            deadline=50.0,
            progress=progress,
        )
    )
    assert progress["timed_out"] is True
    assert [p.parent.name for p, _ in hits] == ["35"]
    assert int(progress["scanned"]) >= 36


def test_fast_search_continues_past_unreadable_hit_to_fill_max_results(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """If a hit's metadata read raises OSError, fast search keeps scanning to fill max_results."""
    import os

    from gptme.logmanager import conv_index
    from gptme.logmanager import conversations as conv_mod
    from gptme.tools.chats import search_chats

    logs_dir = tmp_path / "logs"
    logs_dir.mkdir()
    monkeypatch.setattr(conv_mod, "get_logs_dir", lambda: logs_dir)
    monkeypatch.setattr(conv_index, "_trusted_cache_base", str(tmp_path / "cache"))
    monkeypatch.setenv("GPTME_CONVERSATIONS_INDEX", "1")

    ts = "2026-01-01T00:00:00Z"
    older = _make_conversation(
        logs_dir,
        "2026-01-01-older-hit",
        [{"role": "user", "content": "uniquehitword", "timestamp": ts}],
    )
    newer = _make_conversation(
        logs_dir,
        "2026-01-02-newer-vanished",
        [{"role": "user", "content": "uniquehitword", "timestamp": ts}],
    )
    os.utime(older / "conversation.jsonl", (1_700_000_000, 1_700_000_000))
    os.utime(newer / "conversation.jsonl", (1_700_001_000, 1_700_001_000))

    real_fn = conv_mod._meta_from_file

    def flaky_meta(conv_fn: Path, *, detail: bool = True, conv_stat=None):
        if conv_fn.parent.name == "2026-01-02-newer-vanished":
            raise FileNotFoundError("deleted mid-search")
        return real_fn(conv_fn, detail=detail, conv_stat=conv_stat)

    monkeypatch.setattr(conv_mod, "_meta_from_file", flaky_meta)

    search_chats("uniquehitword", max_results=1)
    out = capsys.readouterr().out
    assert "2026-01-01-older-hit" in out
