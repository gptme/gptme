"""Tests for SWEBenchInfo serialization helpers."""

from datetime import datetime, timezone

from gptme.eval.swebench.info import SWEBenchInfo


def test_from_dict_timestamp_none_uses_default() -> None:
    info = SWEBenchInfo.from_dict(
        {
            "instance_id": "i1",
            "model_name": "m1",
            "target": True,
            "timestamp": None,
        }
    )
    assert isinstance(info.timestamp, datetime)


def test_from_dict_timestamp_datetime_preserved() -> None:
    ts = datetime(2026, 1, 1, 12, 0, tzinfo=timezone.utc)
    info = SWEBenchInfo.from_dict(
        {
            "instance_id": "i1",
            "model_name": "m1",
            "target": True,
            "timestamp": ts,
        }
    )
    assert info.timestamp == ts


def test_from_dict_timestamp_iso_string_parsed() -> None:
    info = SWEBenchInfo.from_dict(
        {
            "instance_id": "i1",
            "model_name": "m1",
            "target": True,
            "timestamp": "2026-01-01T12:00:00+00:00",
        }
    )
    assert info.timestamp == datetime(2026, 1, 1, 12, 0, tzinfo=timezone.utc)
