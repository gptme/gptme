from gptme.context.compress import analyze_incremental_compression
from gptme.message import Message


def test_incremental_min_size_counts_utf8_bytes():
    messages = [
        Message("user", "abcde"),
        Message("assistant", "中文"),
        Message("user", "123456"),
        Message("assistant", "你好!"),
    ]

    trajectory = analyze_incremental_compression(messages, min_size=6)

    assert [msg for msg, _ in trajectory] == messages[1:]
    assert [stats.original_size for _, stats in trajectory] == [6, 6, 7]
