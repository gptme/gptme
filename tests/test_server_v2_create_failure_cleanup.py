"""PUT /api/v2/conversations/<id> leaves its logdir behind when a step after
mkdir fails, so every retry with the same id is a permanent 409 and the id
is a broken stub. The route already removes the logdir for its own 403/400
exits after mkdir, but not for exceptions.
"""

import errno
import threading

import pytest

pytest.importorskip("flask")

from gptme.config import ChatConfig
from gptme.dirs import get_logs_dir
from gptme.logmanager import LogManager
from gptme.server.session_models import SessionManager


def test_failed_create_can_be_retried(client, monkeypatch):
    conversation_id = "hunt2a11-put-orphan"
    real_write = LogManager.write
    state = {"fail": True}

    def write(self, *args, **kwargs):
        if state["fail"]:
            raise OSError(errno.ENOSPC, "No space left on device")
        return real_write(self, *args, **kwargs)

    monkeypatch.setattr(LogManager, "write", write)
    r = client.put(f"/api/v2/conversations/{conversation_id}", json={})
    assert r.status_code == 500
    state["fail"] = False  # disk recovers

    logdir = get_logs_dir() / conversation_id
    assert not logdir.exists(), sorted(p.name for p in logdir.iterdir())
    assert client.get(f"/api/v2/conversations/{conversation_id}").status_code == 404

    retry = client.put(f"/api/v2/conversations/{conversation_id}", json={})
    assert retry.status_code == 200, retry.get_json()


def test_failure_before_the_log_write_is_cleaned_up(client, monkeypatch):
    """load_or_create runs right after mkdir and creates the workspace."""
    conversation_id = "hunt2a11-put-orphan-early"
    real = ChatConfig.load_or_create
    state = {"fail": True}

    def load_or_create(*args, **kwargs):
        if state["fail"]:
            raise OSError(errno.ENOSPC, "No space left on device")
        return real(*args, **kwargs)

    monkeypatch.setattr(ChatConfig, "load_or_create", staticmethod(load_or_create))
    assert (
        client.put(f"/api/v2/conversations/{conversation_id}", json={}).status_code
        == 500
    )
    state["fail"] = False

    assert not (get_logs_dir() / conversation_id).exists()
    retry = client.put(f"/api/v2/conversations/{conversation_id}", json={})
    assert retry.status_code == 200, retry.get_json()


def test_create_holds_the_conversation_lock_until_saved(client, monkeypatch):
    """Another client must not act on the log before the config is saved."""
    conversation_id = "hunt2a11-put-lock"
    real_write = LogManager.write
    held_by_other_thread = []

    def write(self, *args, **kwargs):
        result = real_write(self, *args, **kwargs)
        # The log is now visible on disk; a second thread must still be locked out.
        lock = SessionManager.conversation_lock(conversation_id)
        probe = []
        t = threading.Thread(target=lambda: probe.append(lock.acquire(blocking=False)))
        t.start()
        t.join()
        if probe[0]:
            lock.release()
        held_by_other_thread.append(not probe[0])
        return result

    monkeypatch.setattr(LogManager, "write", write)
    r = client.put(f"/api/v2/conversations/{conversation_id}", json={})
    assert r.status_code == 200, r.get_json()
    assert held_by_other_thread == [True]
