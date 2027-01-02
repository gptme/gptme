"""The idle cleanup must not silently kill the job an agent is waiting for."""

import sys
import time
from datetime import datetime, timedelta, timezone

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
    # The result waits in the queue: dropping the session would lose it.
    SessionManager.clean_inactive_sessions()
    assert SessionManager.get_sessions_for_conversation(cid)

    sb._purge_completion_queue({cid})
    SessionManager.clean_inactive_sessions()
    assert not SessionManager.get_sessions_for_conversation(cid)
    assert "cleaned up" not in _last_message(client, cid)


def test_idle_cleanup_names_a_job_it_stops_after_a_day(idle_job, client):
    cid, job = idle_job
    job.start_time = time.time() - timedelta(hours=25).total_seconds()
    SessionManager.clean_inactive_sessions()
    assert not job.is_running()
    assert "#1: sleep 60" in _last_message(client, cid)


def test_idle_cleanup_after_a_day_keeps_an_undelivered_result(idle_job, client):
    cid, _ = idle_job
    done = sb.start_background_job("echo built")
    deadline = time.monotonic() + 10
    while not done._completion_notified and time.monotonic() < deadline:
        time.sleep(0.01)
    for job in sb.list_background_jobs():
        job.start_time = time.time() - timedelta(hours=25).total_seconds()
    SessionManager.clean_inactive_sessions()
    log = client.get(f"/api/v2/conversations/{cid}").get_json()["log"]
    result, note = [m["content"] for m in log[-2:]]
    assert "job #2 finished (exit code 0)" in result
    assert "built" in result
    assert "#1: sleep 60" in note
    assert "#2" not in note
