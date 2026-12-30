"""Parity tests for lightweight session existence and latest-user timestamp lookup."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING

import pytest

if TYPE_CHECKING:
    from pathlib import Path

pytest.importorskip(
    "flask", reason="flask not installed, install server extras (-E server)"
)


def _reference_latest_user_timestamp(conversation_id: str) -> str | None:
    from gptme.logmanager import LogManager
    from gptme.util.clock import isoformat_with_offset

    manager = LogManager.load(conversation_id, lock=False)
    latest_user = next(
        (msg for msg in reversed(manager.log.messages) if msg.role == "user"),
        None,
    )
    return isoformat_with_offset(latest_user.timestamp) if latest_user else None


@pytest.fixture
def isolated_logs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    logs_dir = tmp_path / "logs"
    logs_dir.mkdir()
    monkeypatch.setenv("GPTME_LOGS_HOME", str(logs_dir))
    return logs_dir


@pytest.fixture
def flask_client(isolated_logs: Path, monkeypatch: pytest.MonkeyPatch):
    from gptme.server.app import create_app

    monkeypatch.setenv("GPTME_DISABLE_AUTH", "true")
    app = create_app()
    app.config["TESTING"] = True
    return app.test_client()


def _write_transcript(logs_dir: Path, conv_id: str, raw_bytes: bytes) -> Path:
    conv_dir = logs_dir / conv_id
    conv_dir.mkdir(parents=True, exist_ok=True)
    logfile = conv_dir / "conversation.jsonl"
    logfile.write_bytes(raw_bytes)
    return conv_dir


@pytest.mark.parametrize(
    ("name", "raw_bytes"),
    [
        ("empty", b""),
        (
            "no-user-messages",
            (
                json.dumps(
                    {
                        "role": "system",
                        "content": "You are helpful.",
                        "timestamp": "2026-12-01T10:00:00+00:00",
                    }
                )
                + "\n"
                + json.dumps(
                    {
                        "role": "assistant",
                        "content": 'Mentions "user" in text',
                        "timestamp": "2026-12-01T10:01:00+00:00",
                    }
                )
                + "\n"
            ).encode("utf-8"),
        ),
        (
            "normal-with-trailing-assistant-mentioning-user",
            (
                json.dumps(
                    {
                        "role": "user",
                        "content": "first prompt",
                        "timestamp": "2026-12-01T10:00:00+00:00",
                    }
                )
                + "\n"
                + json.dumps(
                    {
                        "role": "user",
                        "content": "second prompt",
                        "timestamp": "2026-12-01T10:05:30.123456+00:00",
                    }
                )
                + "\n"
                + json.dumps(
                    {
                        "role": "assistant",
                        "content": 'The "user" asked a question.',
                        "timestamp": "2026-12-01T10:06:00+00:00",
                    }
                )
                + "\n"
            ).encode("utf-8"),
        ),
        (
            "trailing-corrupt-line",
            (
                json.dumps(
                    {
                        "role": "user",
                        "content": "valid prompt",
                        "timestamp": "2026-12-01T11:00:00+00:00",
                    }
                )
                + "\n"
                + '{"role": "user", "content": "truncated\n'
            ).encode("utf-8"),
        ),
        (
            "missing-timestamp-uses-file-mtime",
            (json.dumps({"role": "user", "content": "legacy message"}) + "\n").encode(
                "utf-8"
            ),
        ),
        (
            "last-user-without-timestamp-after-timestamped",
            (
                json.dumps(
                    {
                        "role": "user",
                        "content": "new prompt",
                        "timestamp": "2026-12-01T10:00:00+00:00",
                    }
                )
                + "\n"
                + json.dumps({"role": "user", "content": "legacy row"})
                + "\n"
            ).encode("utf-8"),
        ),
        ("only-corrupt-rows", b'{"role": "user", "content": "trunc\n'),
        (
            "utf8-bom-and-crlf-no-trailing-newline",
            (
                "\ufeff"
                + json.dumps(
                    {
                        "role": "user",
                        "content": "bom prompt café",
                        "timestamp": "2026-12-01T12:00:00+00:00",
                    },
                    ensure_ascii=False,
                )
                + "\r\n"
                + json.dumps(
                    {
                        "role": "user",
                        "content": "crlf prompt",
                        "timestamp": "2026-12-01T12:30:00+00:00",
                    }
                )
            ).encode("utf-8"),
        ),
        (
            "unicode-escaped-role",
            b'{"role": "\\u0075ser", "content": "escaped", "timestamp": "2026-12-01T13:00:00+00:00"}\n',
        ),
        (
            "multi-chunk-large-messages-and-multibyte-utf8",
            (
                json.dumps(
                    {
                        "role": "user",
                        "content": "é" * 9000,
                        "timestamp": "2026-12-01T14:00:00+00:00",
                    },
                    ensure_ascii=False,
                )
                + "\n"
                + json.dumps(
                    {
                        "role": "assistant",
                        "content": "reply " * 4000,
                        "timestamp": "2026-12-01T14:05:00+00:00",
                    }
                )
                + "\n"
            ).encode("utf-8"),
        ),
    ],
)
def test_latest_user_timestamp_matches_logmanager(
    isolated_logs: Path, name: str, raw_bytes: bytes
) -> None:
    """Tail scan must match LogManager.load across all transcript edge cases."""
    from gptme.server.api_v2_common import _latest_user_timestamp

    conv_id = f"parity-{name}"
    _write_transcript(isolated_logs, conv_id, raw_bytes)

    expected = _reference_latest_user_timestamp(conv_id)
    actual = _latest_user_timestamp(conv_id)
    assert actual == expected


def test_latest_user_timestamp_active_view_fallback(isolated_logs: Path) -> None:
    """Active compacted view marker falls back to LogManager.load semantics."""
    from gptme.server.api_v2_common import _latest_user_timestamp

    conv_id = "parity-active-view"
    conv_dir = _write_transcript(
        isolated_logs,
        conv_id,
        (
            json.dumps(
                {
                    "role": "user",
                    "content": "main prompt",
                    "timestamp": "2026-12-01T10:00:00+00:00",
                }
            )
            + "\n"
        ).encode("utf-8"),
    )
    views_dir = conv_dir / "views"
    views_dir.mkdir()
    (views_dir / "compacted-001.jsonl").write_text(
        json.dumps(
            {
                "role": "user",
                "content": "view prompt",
                "timestamp": "2026-12-02T10:00:00+00:00",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    (views_dir / ".current").write_text("compacted-001\n", encoding="utf-8")

    assert _latest_user_timestamp(conv_id) == _reference_latest_user_timestamp(conv_id)
    assert _latest_user_timestamp(conv_id) == "2026-12-02T10:00:00+00:00"


def test_session_routes_avoid_full_logmanager_load(
    flask_client, isolated_logs: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """SSE connect and session-control routes do not parse full transcripts."""
    from gptme.logmanager import LogManager
    from gptme.server.session_models import SessionManager

    conv_id = "fast-session-conv"
    expected_ts = "2026-12-23T09:15:00+00:00"
    _write_transcript(
        isolated_logs,
        conv_id,
        (
            json.dumps(
                {
                    "role": "user",
                    "content": "hello",
                    "timestamp": expected_ts,
                }
            )
            + "\n"
            + json.dumps(
                {
                    "role": "assistant",
                    "content": "hi there",
                    "timestamp": "2026-12-23T09:15:05+00:00",
                }
            )
            + "\n"
        ).encode("utf-8"),
    )

    def _fail_load(*_args, **_kwargs):
        raise AssertionError("LogManager.load should not be called")

    monkeypatch.setattr(LogManager, "load", staticmethod(_fail_load))

    # 1. SSE connect reads connected event with accurate latest_user_timestamp
    resp = flask_client.get(f"/api/v2/conversations/{conv_id}/events")
    assert resp.status_code == 200
    it = resp.response
    first_chunk = next(it)
    resp.close()
    assert first_chunk.startswith(b"data: ")
    connected = json.loads(first_chunk[6:])
    assert connected["type"] == "connected"
    assert connected["latest_user_timestamp"] == expected_ts
    session_id = connected["session_id"]

    try:
        # 2. Refresh events succeeds without loading the log
        refresh = flask_client.post(f"/api/v2/conversations/{conv_id}/events/refresh")
        assert refresh.status_code == 200

        # 3. Interrupt succeeds without loading the log
        interrupt = flask_client.post(
            f"/api/v2/conversations/{conv_id}/interrupt",
            json={"session_id": session_id},
        )
        assert interrupt.status_code == 200

        # 3b. Tool confirm existence check avoids loading the log
        confirm = flask_client.post(
            f"/api/v2/conversations/{conv_id}/tool/confirm",
            json={
                "session_id": session_id,
                "tool_id": "nonexistent-tool",
                "action": "confirm",
            },
        )
        assert confirm.status_code == 404
        assert "Tool not found" in confirm.get_json()["error"]

        # 4. Missing conversation returns 404 (not 403) on all control routes
        assert (
            flask_client.get("/api/v2/conversations/does-not-exist/events").status_code
            == 404
        )
        assert (
            flask_client.post(
                "/api/v2/conversations/does-not-exist/events/refresh"
            ).status_code
            == 404
        )
        assert (
            flask_client.post(
                "/api/v2/conversations/does-not-exist/step",
                json={"session_id": session_id},
            ).status_code
            == 404
        )
        assert (
            flask_client.post(
                "/api/v2/conversations/does-not-exist/tool/confirm",
                json={
                    "session_id": session_id,
                    "tool_id": "t1",
                    "action": "confirm",
                },
            ).status_code
            == 404
        )
        assert (
            flask_client.post(
                "/api/v2/conversations/does-not-exist/rerun",
                json={"session_id": session_id},
            ).status_code
            == 404
        )
        assert (
            flask_client.post(
                "/api/v2/conversations/does-not-exist/interrupt",
                json={"session_id": session_id},
            ).status_code
            == 404
        )
    finally:
        SessionManager.remove_session(session_id)


def test_half_written_conversation_still_connects(
    flask_client, isolated_logs: Path
) -> None:
    """An unreadable transcript exists: connect, do not 404."""
    from gptme.server.session_models import SessionManager

    _write_transcript(isolated_logs, "half-written", b'{"role": "user", "cont')
    resp = flask_client.get("/api/v2/conversations/half-written/events")
    assert resp.status_code == 200
    first_chunk = next(resp.response)
    resp.close()
    connected = json.loads(first_chunk[6:])
    assert connected["latest_user_timestamp"] is None
    SessionManager.remove_session(connected["session_id"])
