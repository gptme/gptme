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
    assert r.status_code == 507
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
        == 507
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


def test_failed_create_drops_a_cached_listing(client, monkeypatch):
    """A list request can cache the logdir between the log write and the failure,
    so the failed id must be invalidated out of the conversations cache."""
    conversation_id = "hunt2a11-put-cache"
    real_save = ChatConfig.save

    def save(self, *args, **kwargs):
        # The log exists on disk here; a concurrent client lists and caches it.
        listed: list[list[str]] = []

        def list_concurrently() -> None:
            with client.application.test_client() as other:
                r = other.get("/api/v2/conversations?paginated=1")
                listed.append([c["id"] for c in r.get_json()["conversations"]])

        t = threading.Thread(target=list_concurrently)
        t.start()
        t.join()
        assert conversation_id in listed[0], listed
        raise OSError(errno.ENOSPC, "No space left on device")

    monkeypatch.setattr(ChatConfig, "save", save)
    assert (
        client.put(f"/api/v2/conversations/{conversation_id}", json={}).status_code
        == 507
    )
    monkeypatch.setattr(ChatConfig, "save", real_save)

    listing = client.get("/api/v2/conversations?paginated=1")
    ids = [c["id"] for c in listing.get_json()["conversations"]]
    assert conversation_id not in ids, ids


def test_failed_create_releases_the_log_file_lock(client, monkeypatch):
    """On Windows an open ``.lock`` makes the cleanup rmtree a silent no-op, so the
    logdir would stay and every retry would 409. Assert the lock is released
    before cleanup, which also holds on POSIX."""
    conversation_id = "hunt2a11-put-lockfd"
    # LogManager only takes its file lock outside pytest; enable it for this test.
    monkeypatch.delenv("PYTEST_CURRENT_TEST", raising=False)
    created: list[LogManager] = []
    real_load = LogManager.load.__func__  # type: ignore[attr-defined]

    def load(cls, *args, **kwargs):
        manager = real_load(cls, *args, **kwargs)
        if kwargs.get("create"):
            created.append(manager)
        return manager

    def save(self, *args, **kwargs):
        raise OSError(errno.ENOSPC, "No space left on device")

    monkeypatch.setattr(LogManager, "load", classmethod(load))
    monkeypatch.setattr(ChatConfig, "save", save)
    r = client.put(f"/api/v2/conversations/{conversation_id}", json={})
    assert r.status_code == 507
    assert len(created) == 1
    assert created[0]._lock_fd is None
    assert not (get_logs_dir() / conversation_id).exists()
