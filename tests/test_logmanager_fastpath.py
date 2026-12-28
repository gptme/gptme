"""The fast paths in JSONL reading keep the slow paths' behaviour."""

import json
from datetime import datetime, timezone

from gptme.logmanager.manager import Log


def test_read_jsonl_timestamp_fallback_and_bad_metadata(tmp_path):
    rows = [
        # hour 24 is valid ISO 8601 that datetime.fromisoformat rejects
        {"role": "user", "content": "a", "timestamp": "2024-01-01T24:00:00+00:00"},
        {"role": "user", "content": "b", "metadata": ["not", "a", "mapping"]},
        {"role": "user", "content": "c", "metadata": {"input_tokens": 3}},
    ]
    path = tmp_path / "conversation.jsonl"
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))

    first, last = Log.read_jsonl(path).messages
    assert first.timestamp == datetime(2024, 1, 2, tzinfo=timezone.utc)
    assert last.content == "c"
    assert last.metadata == {"usage": {"input_tokens": 3}}
