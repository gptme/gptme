"""Tests for the conversation stats feature (gptme-util chats stats)."""

import json
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from unittest.mock import patch

import pytest
from click.testing import CliRunner

from gptme.cli.util import main
from gptme.logmanager import ConversationMeta
from gptme.message import Message
from gptme.tools.chats import _parse_since, conversation_stats

# --- _parse_since tests ---


def test_parse_since_none():
    assert _parse_since(None) is None


def test_parse_since_days():
    result = _parse_since("7d")
    assert result is not None
    expected = (datetime.now(tz=timezone.utc) - timedelta(days=7)).timestamp()
    # Allow 2 second tolerance
    assert abs(result - expected) < 2


def test_parse_since_date():
    result = _parse_since("2026-01-15")
    expected = datetime(2026, 1, 15, tzinfo=timezone.utc).timestamp()
    assert result == expected


def test_parse_since_invalid():
    with pytest.raises(ValueError, match="Invalid --since format"):
        _parse_since("not-a-date")


def test_parse_since_zero_days():
    result = _parse_since("0d")
    assert result is not None
    now = datetime.now(tz=timezone.utc).timestamp()
    assert abs(result - now) < 2


def test_parse_since_non_ascii_digit_rejected():
    # ² passes isdigit() but not isascii(); must raise ValueError, not ValueError from int()
    with pytest.raises(ValueError, match="Invalid --since format"):
        _parse_since("²d")


def test_parse_since_devanagari_digit_rejected():
    # ३ passes isdigit() but not isascii()
    with pytest.raises(ValueError, match="Invalid --since format"):
        _parse_since("३d")


def test_parse_since_oversized_days():
    # 99999999 days overflows timedelta; must raise ValueError, not OverflowError
    with pytest.raises(ValueError, match="too large"):
        _parse_since("99999999d")


# --- conversation_stats tests ---


def _make_conv(
    id: str,
    messages: int = 10,
    days_ago: int = 0,
    agent_name: str | None = None,
    model: str | None = None,
    cost: float = 0.0,
    input_tokens: int = 0,
    output_tokens: int = 0,
    cache_read_tokens: int = 0,
    last_message_role: str | None = None,
    last_message_preview: str | None = None,
) -> ConversationMeta:
    """Helper to create test ConversationMeta objects."""
    now = datetime.now(tz=timezone.utc)
    ts = (now - timedelta(days=days_ago)).timestamp()
    return ConversationMeta(
        id=id,
        name=f"conv-{id}",
        path=f"/tmp/fake/{id}/conversation.jsonl",
        created=ts,
        modified=ts,
        messages=messages,
        branches=1,
        workspace="/tmp",
        agent_name=agent_name,
        model=model,
        total_cost=cost,
        total_input_tokens=input_tokens,
        total_output_tokens=output_tokens,
        total_cache_read_tokens=cache_read_tokens,
        last_message_role=last_message_role,
        last_message_preview=last_message_preview,
    )


@patch("gptme.logmanager.get_user_conversations")
def test_stats_basic(mock_get_convs, capsys):
    """Test basic stats output."""
    mock_get_convs.return_value = iter(
        [
            _make_conv("a", messages=20, days_ago=0, agent_name="Bob"),
            _make_conv("b", messages=10, days_ago=1),
            _make_conv("c", messages=30, days_ago=2, agent_name="Bob"),
        ]
    )

    conversation_stats()

    output = capsys.readouterr().out
    assert "Total conversations:  3" in output
    assert "Total messages:       60" in output
    assert "Avg messages/conv:    20.0" in output
    assert "Bob" in output
    assert "interactive" in output


@patch("gptme.logmanager.get_user_conversations")
def test_stats_json(mock_get_convs, capsys):
    """Test JSON output."""
    mock_get_convs.return_value = iter(
        [
            _make_conv("a", messages=20, days_ago=0, agent_name="Alice"),
            _make_conv("b", messages=10, days_ago=1),
        ]
    )

    conversation_stats(as_json=True)

    output = capsys.readouterr().out
    data = json.loads(output)
    assert data["total_conversations"] == 2
    assert data["total_messages"] == 30
    assert data["avg_messages_per_conversation"] == 15.0
    assert "Alice" in data["by_agent"]
    assert "interactive" in data["by_agent"]


@patch("gptme.logmanager.get_user_conversations")
def test_stats_since_filter(mock_get_convs, capsys):
    """Test --since filtering stops at cutoff."""
    mock_get_convs.return_value = iter(
        [
            _make_conv("recent", messages=5, days_ago=1),
            _make_conv("old", messages=5, days_ago=10),
        ]
    )

    conversation_stats(since="3d")

    output = capsys.readouterr().out
    assert "Total conversations:  1" in output


@patch("gptme.logmanager.get_user_conversations")
def test_stats_empty(mock_get_convs, capsys):
    """Test empty conversation list."""
    mock_get_convs.return_value = iter([])

    conversation_stats()

    output = capsys.readouterr().out
    assert "No conversations found." in output


@patch("gptme.logmanager.get_user_conversations")
def test_stats_since_empty(mock_get_convs, capsys):
    """Test empty result with --since filter."""
    mock_get_convs.return_value = iter(
        [
            _make_conv("old", messages=5, days_ago=30),
        ]
    )

    conversation_stats(since="1d")

    output = capsys.readouterr().out
    assert "No conversations found since 1d." in output


@pytest.mark.parametrize("since", [None, "1d"])
def test_stats_empty_json(since: str | None, monkeypatch: pytest.MonkeyPatch) -> None:
    # An existing conversation outside the requested window is also an empty result.
    conversations = [_make_conv("old", days_ago=30)] if since else []
    monkeypatch.setattr(
        "gptme.logmanager.get_user_conversations", lambda: iter(conversations)
    )
    args = ["chats", "stats", "--json"]
    if since:
        args.extend(["--since", since])
    result = CliRunner().invoke(main, args)
    assert result.exit_code == 0, result.output
    stats = json.loads(result.output)
    assert stats["total_conversations"] == stats["total_messages"] == 0
    assert stats["oldest"] is None and stats["newest"] is None
    assert stats["by_agent"] == stats["by_model"] == {}
    assert len(stats["by_day"]) == (1 if since else 14)
    assert set(stats["by_day"].values()) == {0}


@patch("gptme.logmanager.get_user_conversations")
def test_stats_median(mock_get_convs, capsys):
    """Test median calculation."""
    mock_get_convs.return_value = iter(
        [
            _make_conv("a", messages=100, days_ago=0),
            _make_conv("b", messages=10, days_ago=1),
            _make_conv("c", messages=5, days_ago=2),
        ]
    )

    conversation_stats()

    output = capsys.readouterr().out
    assert "Median messages/conv: 10" in output


@patch("gptme.logmanager.get_user_conversations")
def test_stats_median_even(mock_get_convs, capsys):
    """Test median calculation for even-length list (returns true median, not upper-middle)."""
    mock_get_convs.return_value = iter(
        [
            _make_conv("a", messages=20, days_ago=0),
            _make_conv("b", messages=10, days_ago=1),
        ]
    )

    conversation_stats()

    output = capsys.readouterr().out
    # True median of [10, 20] is 15.0, not 20 (upper-middle)
    assert "Median messages/conv: 15.0" in output


def test_stats_invalid_since():
    """Test that invalid --since value raises a friendly UsageError, not a traceback."""
    runner = CliRunner()
    result = runner.invoke(main, ["chats", "stats", "--since", "foo"])
    assert result.exit_code != 0
    # Should be a friendly usage error, not a Python traceback
    assert "Error" in result.output
    assert "Traceback" not in result.output


# --- CLI integration tests ---


@patch("gptme.logmanager.get_user_conversations")
def test_cli_chats_stats(mock_get_convs):
    """Test the CLI command via Click runner."""
    mock_get_convs.return_value = iter(
        [
            _make_conv("a", messages=15, days_ago=0, agent_name="Bob"),
            _make_conv("b", messages=25, days_ago=1),
        ]
    )

    runner = CliRunner()
    result = runner.invoke(main, ["chats", "stats", "--since", "7d"])
    assert result.exit_code == 0
    assert "Total conversations:  2" in result.output
    assert "Bob" in result.output


@patch("gptme.logmanager.get_user_conversations")
def test_cli_chats_stats_json(mock_get_convs):
    """Test the CLI command with --json flag."""
    mock_get_convs.return_value = iter(
        [
            _make_conv("a", messages=15, days_ago=0),
        ]
    )

    runner = CliRunner()
    result = runner.invoke(main, ["chats", "stats", "--json"])
    assert result.exit_code == 0
    data = json.loads(result.output)
    assert data["total_conversations"] == 1


@patch("gptme.logmanager.get_user_conversations")
def test_stats_json_by_day_includes_zeros(mock_get_convs):
    """JSON by_day should include zero-count days (consistent with text histogram)."""
    import io
    from contextlib import redirect_stdout

    mock_get_convs.return_value = iter([_make_conv("a", messages=5, days_ago=0)])
    buf = io.StringIO()
    with redirect_stdout(buf):
        conversation_stats(since=None, as_json=True)
    data = json.loads(buf.getvalue())
    # by_day should have hist_days (14) entries including zeros
    assert len(data["by_day"]) == 14
    # Today should have count 1
    today = datetime.now(tz=timezone.utc).strftime("%Y-%m-%d")
    assert data["by_day"][today] == 1
    # Other days should be 0
    for day, count in data["by_day"].items():
        if day != today:
            assert count == 0, f"Expected 0 for {day}, got {count}"


def test_stats_includes_start_date_in_daily_counts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    conv = _make_conv("yesterday", days_ago=1)
    since = datetime.fromtimestamp(conv.modified, tz=timezone.utc).date().isoformat()
    monkeypatch.setattr("gptme.logmanager.get_user_conversations", lambda: iter([conv]))

    result = CliRunner().invoke(main, ["chats", "stats", "--since", since, "--json"])
    assert result.exit_code == 0, result.output
    stats = json.loads(result.output)
    assert stats["total_conversations"] == 1
    assert stats["by_day"][since] == 1


@patch("gptme.logmanager.get_user_conversations")
def test_stats_hist_days_capped_at_365(mock_get_convs):
    """hist_days should be capped at 365 even for very old --since dates."""
    # --since 2020-01-01 would be ~2200 days — must be capped at 365.
    mock_get_convs.return_value = iter([_make_conv("a", messages=5, days_ago=0)])

    import io
    from contextlib import redirect_stdout

    buf = io.StringIO()
    with redirect_stdout(buf):
        conversation_stats(since="2020-01-01", as_json=True)
    data = json.loads(buf.getvalue())
    # by_day must be capped at 365, not ~2200+ days
    assert len(data["by_day"]) == 365


@patch("gptme.logmanager.LogManager")
@patch("gptme.logmanager.get_conversation_by_id")
def test_session_stats_json(mock_get_conv, mock_log_manager, capsys):
    """Detailed stats for one conversation should include tools, usage, and duration."""
    mock_get_conv.return_value = _make_conv(
        "demo-chat",
        messages=4,
        agent_name="Bob",
        model="openai/gpt-5",
        cost=0.1234,
        input_tokens=1200,
        output_tokens=345,
        cache_read_tokens=600,
        last_message_role="assistant",
        last_message_preview="Done.",
    )
    mock_log_manager.load.return_value = SimpleNamespace(
        full_log=[
            Message(
                "system",
                "system prompt",
                timestamp=datetime(2026, 1, 1, 12, 0, tzinfo=timezone.utc),
            ),
            Message(
                "user",
                "hello",
                timestamp=datetime(2026, 1, 1, 12, 1, tzinfo=timezone.utc),
            ),
            Message(
                "assistant",
                '@shell(call-1): {"command": "pwd"}\n@read(call-2): {"path": "/tmp/demo"}',
                timestamp=datetime(2026, 1, 1, 12, 3, tzinfo=timezone.utc),
            ),
            Message(
                "assistant",
                "Done.",
                timestamp=datetime(2026, 1, 1, 12, 4, tzinfo=timezone.utc),
            ),
        ]
    )

    conversation_stats(conversation_id="demo-chat", as_json=True)

    data = json.loads(capsys.readouterr().out)
    assert data["id"] == "demo-chat"
    assert data["messages"]["total"] == 4
    assert data["messages"]["by_role"]["assistant"] == 2
    assert data["tool_calls"]["total"] == 2
    assert data["tool_calls"]["by_tool"] == {"shell": 1, "read": 1}
    assert data["usage"]["total_tokens"] == 1545
    assert data["usage"]["cost"] == 0.1234
    assert data["duration_seconds"] == 240
    assert data["last_message"]["preview"] == "Done."


@patch("gptme.logmanager.LogManager")
@patch("gptme.logmanager.get_conversation_by_id")
def test_cli_chats_stats_single_conversation(mock_get_conv, mock_log_manager):
    """CLI should support inspecting a single conversation by ID."""
    mock_get_conv.return_value = _make_conv(
        "demo-chat",
        messages=3,
        model="anthropic/claude-sonnet-4-6",
        input_tokens=800,
        output_tokens=200,
    )
    mock_log_manager.load.return_value = SimpleNamespace(
        full_log=[
            Message(
                "user",
                "hello",
                timestamp=datetime(2026, 1, 1, 12, 0, tzinfo=timezone.utc),
            ),
            Message(
                "assistant",
                '@shell(call-1): {"command": "pwd"}',
                timestamp=datetime(2026, 1, 1, 12, 2, tzinfo=timezone.utc),
            ),
            Message(
                "system",
                "Ran command",
                timestamp=datetime(2026, 1, 1, 12, 3, tzinfo=timezone.utc),
            ),
        ]
    )

    runner = CliRunner()
    result = runner.invoke(main, ["chats", "stats", "demo-chat"])
    assert result.exit_code == 0, result.output
    assert "Conversation Stats: conv-demo-chat" in result.output
    assert "Tool calls:           1" in result.output
    assert "shell=1" in result.output
    assert "anthropic/claude-sonnet-4-6" in result.output


def test_cli_chats_stats_rejects_since_with_id():
    """Per-conversation stats should not accept aggregate-only filters."""
    runner = CliRunner()
    result = runner.invoke(main, ["chats", "stats", "demo-chat", "--since", "7d"])
    assert result.exit_code != 0
    assert "Cannot use --since" in result.output


@pytest.fixture
def usage_histories(tmp_path, monkeypatch):
    """Exercise the real JSONL scanner, not mocked conversation aggregates."""
    import os

    monkeypatch.setattr("gptme.logmanager.conversations.get_logs_dir", lambda: tmp_path)

    def write_history(name, metadata, days_ago=0):
        directory = tmp_path / name
        directory.mkdir()
        path = directory / "conversation.jsonl"
        rows = [{"role": "user", "content": "hello"}]
        rows.extend(
            {"role": "assistant", "content": "reply", "metadata": meta}
            for meta in metadata
        )
        path.write_text("\n".join(json.dumps(row) for row in rows) + "\n")
        ts = (datetime.now(timezone.utc) - timedelta(days=days_ago)).timestamp()
        os.utime(path, (ts, ts))

    return write_history


def test_cli_stats_real_mixed_model_usage(usage_histories):
    usage_histories(
        "mixed",
        [
            {
                "model": "provider/model-a",
                "cost": 1.25,
                "usage": {
                    "input_tokens": 80,
                    "cache_read_tokens": 20,
                    "output_tokens": 10,
                },
            },
            {
                "model": "provider/model-b",
                "cost": 0.25,
                "usage": {"input_tokens": 20, "output_tokens": 2},
            },
        ],
    )
    usage_histories(
        "single",
        [
            {
                "model": "provider/model-a",
                "cost": 0.5,
                "input_tokens": 30,
                "output_tokens": 3,
            },
        ],
    )
    runner = CliRunner()
    result = runner.invoke(main, ["chats", "stats", "--json"])
    assert result.exit_code == 0, result.output
    data = json.loads(result.output)
    assert data["total_conversations"] == 2
    assert data["total_cost"] == 2.0
    assert data["total_input_tokens"] == 150
    assert data["total_output_tokens"] == 15
    assert data["total_cache_read_tokens"] == 20
    assert data["by_model"] == {
        "provider/model-a": {
            "conversations": 2,
            "cost": 1.75,
            "input_tokens": 130,
            "output_tokens": 13,
        },
        "provider/model-b": {
            "conversations": 1,
            "cost": 0.25,
            "input_tokens": 20,
            "output_tokens": 2,
        },
    }
    assert sum(data["by_day"].values()) == 2
    text = runner.invoke(main, ["chats", "stats"])
    assert text.exit_code == 0, text.output
    a_line = next(
        line for line in text.output.splitlines() if "provider/model-a" in line
    )
    b_line = next(
        line for line in text.output.splitlines() if "provider/model-b" in line
    )
    assert "2 convs" in a_line and "143 tok" in a_line and "$1.75" in a_line
    assert "1 convs" in b_line and "22 tok" in b_line and "$0.25" in b_line


def test_metadata_without_usage_is_not_an_unknown_model(usage_histories):
    """Every new conversation starts with a system message that has metadata."""
    first = {"checkout_trust": "trusted", "prompt_model": "provider/model-a"}
    usage_histories(
        "answered", [first, {"model": "provider/model-a", "input_tokens": 10}]
    )
    usage_histories("failed", [first])

    result = CliRunner().invoke(main, ["chats", "stats", "--json"])

    assert result.exit_code == 0, result.output
    by_model = json.loads(result.output)["by_model"]
    assert {model: row["conversations"] for model, row in by_model.items()} == {
        "provider/model-a": 1,
        "unknown": 1,
    }


@pytest.mark.parametrize("cache_field", ["cache_read_tokens", "cache_creation_tokens"])
@pytest.mark.parametrize("nested", [False, True], ids=["flat", "nested"])
@pytest.mark.parametrize("model", [None, "provider/model-a"])
def test_cli_stats_cache_only_usage(usage_histories, cache_field, nested, model):
    from gptme.logmanager import get_user_conversations

    metadata = [{"model": model}] if model else []
    usage = {cache_field: 37}
    metadata.append({"usage": usage} if nested else usage)
    usage_histories("cache-only", metadata)
    expected_model = model or "unknown"
    expected_cache_read = 37 if cache_field == "cache_read_tokens" else 0

    result = CliRunner().invoke(main, ["chats", "stats", "--json"])

    assert result.exit_code == 0, result.output
    data = json.loads(result.output)
    assert data["total_input_tokens"] == 37
    assert data["total_output_tokens"] == 0
    assert data["total_cache_read_tokens"] == expected_cache_read
    assert data["by_model"] == {
        expected_model: {
            "conversations": 1,
            "cost": 0.0,
            "input_tokens": 37,
            "output_tokens": 0,
        },
    }
    # The CLI's legacy fallback can hide an empty models_usage dictionary.
    # Check the real scanner result too, including per-model cache reads.
    conversation = next(get_user_conversations())
    assert conversation.models_usage == {
        expected_model: {
            "cost": 0.0,
            "input_tokens": 37,
            "output_tokens": 0,
            "cache_read_tokens": expected_cache_read,
        },
    }


@pytest.mark.parametrize("since", [None, "7d"])
def test_cli_stats_unknown_zero_and_filtered_usage(usage_histories, since):
    # Usage before any model is known stays unknown; metadata without a model
    # after a model switch inherits the scanner's current model.
    usage_histories(
        "unknown-and-known",
        [
            {"cost": 0.125, "input_tokens": 5, "output_tokens": 1},
            {
                "model": "provider/model-a",
                "cost": 0.5,
                "usage": {"input_tokens": 10, "output_tokens": 2},
            },
            {"cost": 0.25, "input_tokens": 20, "output_tokens": 3},
            {"model": "provider/zero"},
        ],
    )
    usage_histories("no-metadata", [])
    usage_histories(
        "old",
        [
            {"model": "provider/old", "cost": 2.0, "input_tokens": 50},
        ],
        days_ago=30,
    )
    args = ["chats", "stats"] + (["--since", since] if since else [])
    runner = CliRunner()
    result = runner.invoke(main, [*args, "--json"])
    assert result.exit_code == 0, result.output
    data = json.loads(result.output)
    expected = {
        "unknown": {
            "conversations": 2,
            "cost": 0.125,
            "input_tokens": 5,
            "output_tokens": 1,
        },
        "provider/model-a": {
            "conversations": 1,
            "cost": 0.75,
            "input_tokens": 30,
            "output_tokens": 5,
        },
        "provider/zero": {
            "conversations": 1,
            "cost": 0.0,
            "input_tokens": 0,
            "output_tokens": 0,
        },
    }
    if not since:
        expected["provider/old"] = {
            "conversations": 1,
            "cost": 2.0,
            "input_tokens": 50,
            "output_tokens": 0,
        }
    assert data["by_model"] == expected
    assert data["total_conversations"] == (2 if since else 3)
    for field, total_field in [
        ("cost", "total_cost"),
        ("input_tokens", "total_input_tokens"),
        ("output_tokens", "total_output_tokens"),
    ]:
        assert sum(row[field] for row in data["by_model"].values()) == data[total_field]
    text = runner.invoke(main, args)
    assert text.exit_code == 0, text.output
    unknown = next(line for line in text.output.splitlines() if "unknown" in line)
    assert "2 convs" in unknown and "6 tok" in unknown and "$0.12" in unknown
    assert ("provider/old" in text.output) == (since is None)


@pytest.mark.parametrize("model", [None, "provider/legacy"])
@patch("gptme.logmanager.get_user_conversations")
def test_stats_legacy_totals_fallback(mock_get_convs, capsys, model):
    # Old callers/cached metadata have no models_usage. Preserve their totals.
    mock_get_convs.return_value = iter(
        [
            _make_conv(
                "legacy", model=model, cost=0.5, input_tokens=40, output_tokens=4
            ),
        ]
    )
    conversation_stats(as_json=True)
    data = json.loads(capsys.readouterr().out)
    assert data["by_model"] == {
        model or "unknown": {
            "conversations": 1,
            "cost": 0.5,
            "input_tokens": 40,
            "output_tokens": 4,
        },
    }
    assert data["total_cost"] == 0.5
