"""The idle cleanup must not silently kill the job an agent is waiting for."""

import sys
import time
from datetime import datetime, timedelta, timezone
from unittest.mock import patch

import pytest

pytest.importorskip("flask")

from test_server_v2 import v2_conv  # noqa: F401

from gptme.server.session_models import SessionManager
from gptme.tools import init_tools
from gptme.tools import shell_background as sb

pytestmark = pytest.mark.skipif(sys.platform == "win32", reason="runs sleep")


@pytest.fixture
def idle_job(v2_conv, client, monkeypatch):  # noqa: F811
    """A running job in a conversation that nobody has touched for an hour."""
    init_tools(["shell"])
    cid = v2_conv["conversation_id"]
    monkeypatch.setattr(sb, "_current_conversation_id", lambda: cid)
    job = sb.start_background_job("sleep 60")
    for session in SessionManager.get_sessions_for_conversation(cid):
        session.last_activity = datetime.now(tz=timezone.utc) - timedelta(minutes=61)
    yield cid, job
    sb.reset_background_jobs(cid, all_conversations=False)


def _last_message(client, cid: str) -> str:
    return client.get(f"/api/v2/conversations/{cid}").get_json()["log"][-1]["content"]


def test_idle_cleanup_waits_for_a_running_job(idle_job, client):
    cid, job = idle_job
    SessionManager.clean_inactive_sessions()
    assert job.is_running()
    assert SessionManager.get_sessions_for_conversation(cid)

    job.kill()
    deadline = time.monotonic() + 10
    while not job._completion_notified and time.monotonic() < deadline:
        time.sleep(0.01)
    # The agent may still be woken with the result.
    SessionManager.clean_inactive_sessions()
    assert SessionManager.get_sessions_for_conversation(cid)

    # Nothing delivered it for an hour, for example because the user pressed Stop.
    job._end_time = time.time() - timedelta(minutes=61).total_seconds()
    SessionManager.clean_inactive_sessions()
    assert not SessionManager.get_sessions_for_conversation(cid)
    assert "job #1 finished" in _last_message(client, cid)


def test_idle_cleanup_waits_for_a_job_that_has_just_ended(idle_job):
    """Its reader has not queued the result yet, so nothing could report it."""
    cid, job = idle_job
    job.start_time = time.time() - timedelta(hours=25).total_seconds()
    with patch.object(sb, "_notify_completion"):
        job.process.kill()
        job.process.wait(timeout=10)
        SessionManager.clean_inactive_sessions()
        assert SessionManager.get_sessions_for_conversation(cid)


def test_idle_cleanup_names_a_job_it_stops_after_a_day(idle_job, client):
    cid, job = idle_job
    job.start_time = time.time() - timedelta(hours=25).total_seconds()
    SessionManager.clean_inactive_sessions()
    assert not job.is_running()
    assert "#1: sleep 60" in _last_message(client, cid)


def test_idle_cleanup_reports_a_result_beside_a_stopped_job(idle_job, client):
    cid, job = idle_job
    done = sb.start_background_job("echo built")
    deadline = time.monotonic() + 10
    while not done._completion_notified and time.monotonic() < deadline:
        time.sleep(0.01)
    done._end_time = time.time() - timedelta(minutes=61).total_seconds()
    job.start_time = time.time() - timedelta(hours=25).total_seconds()
    SessionManager.clean_inactive_sessions()
    log = client.get(f"/api/v2/conversations/{cid}").get_json()["log"]
    result, note = [m["content"] for m in log[-2:]]
    assert "job #2 finished (exit code 0)" in result
    assert "built" in result
    assert "#1: sleep 60" in note
    assert "#2" not in note
