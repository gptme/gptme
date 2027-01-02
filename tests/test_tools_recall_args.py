"""Focused tests for integer argument parsing in execute_recall."""

from unittest.mock import patch

from gptme.message import Message
from gptme.tools.recall import execute_recall


def test_execute_recall_rejects_bool_and_unconvertible_result_id() -> None:
    for bad in (True, ["1"], {"id": 1}, float("inf")):
        msg = execute_recall(None, None, {"result_id": bad})  # type: ignore[dict-item]
        assert "requires a result_id" in msg.content


def test_execute_recall_valid_int_still_calls_lookup() -> None:
    stub = Message("system", "hello world")
    with patch("gptme.tools.recall._lookup_master_result", return_value=stub) as mock:
        msg = execute_recall(None, None, {"result_id": "2", "start_char": "0"})
    mock.assert_called_once_with(2)
    assert "hello world" in msg.content
