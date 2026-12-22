"""PUT /api/v2/conversations/<id> leaves its logdir behind when a step after
mkdir fails, so every retry with the same id is a permanent 409 and the id
is a broken stub. The route already removes the logdir for its own 403/400
exits after mkdir, but not for exceptions.
"""

import errno

from gptme.dirs import get_logs_dir
from gptme.logmanager import LogManager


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
