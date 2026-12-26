"""A queued steer must survive a failed transcript write (gptme/gptme#6169).

If the transcript write then fails (ENOSPC/EIO/quota), the steer is in
neither the queue nor the log: the user's accepted message is gone.
"""

import errno

from gptme.dirs import get_logs_dir
from gptme.logmanager import LogManager
from gptme.prompt_queue import get_prompt_queue_path, queue_prompt

STEER = "STEER: stop and use the staging DB instead"


def _create(client, conversation_id):
    r = client.put(f"/api/v2/conversations/{conversation_id}", json={})
    assert r.status_code == 200, r.get_json()
    return get_logs_dir() / conversation_id


def _steer_survives(conversation_id) -> bool:
    logdir = get_logs_dir() / conversation_id
    queue = get_prompt_queue_path(logdir)
    in_queue = queue.exists() and STEER in queue.read_text()
    in_log = any(
        STEER in m.content
        for m in LogManager.load(conversation_id, lock=False).log.messages
    )
    return in_queue or in_log


def _failing_write(monkeypatch):
    real_write = LogManager.write
    state = {"fail": True}

    def write(self, *args, **kwargs):
        if state["fail"]:
            raise OSError(errno.ENOSPC, "No space left on device")
        return real_write(self, *args, **kwargs)

    monkeypatch.setattr(LogManager, "write", write)
    return state


def test_turn_end_steer_delivery_failure_loses_steer(client, monkeypatch):
    """session_step._keep_steer_prompts (step() finally / crash handlers)."""
    from gptme.server.session_models import SessionManager
    from gptme.server.session_step import _keep_steer_prompts

    conversation_id = "hunt2a11-steer-keep"
    logdir = _create(client, conversation_id)
    session = SessionManager.get_sessions_for_conversation(conversation_id)[0]
    queue_prompt(logdir, STEER, steer=True)  # what POST /steer does

    state = _failing_write(monkeypatch)
    delivered = _keep_steer_prompts(conversation_id, session, "main")
    state["fail"] = False  # disk recovers

    assert delivered is False  # failure swallowed, only logged
    assert _steer_survives(conversation_id), "steer neither queued nor in log"


def test_post_message_steer_drain_failure_loses_steer(client, monkeypatch):
    """api_v2.api_conversation_post drains undelivered steers first."""
    conversation_id = "hunt2a11-steer-post"
    logdir = _create(client, conversation_id)
    queue_prompt(logdir, STEER, steer=True)

    state = _failing_write(monkeypatch)
    r = client.post(
        f"/api/v2/conversations/{conversation_id}",
        json={"role": "user", "content": "next message"},
    )
    state["fail"] = False
    assert r.status_code == 507
    assert _steer_survives(conversation_id), "steer neither queued nor in log"


def test_steer_persisted_before_append_raised_is_not_requeued(client, monkeypatch):
    """The transcript write succeeded, then the notify step failed: no duplicate."""
    from gptme.server.session_models import SessionManager
    from gptme.server.session_step import _append_steer_prompts

    conversation_id = "hunt2a11-steer-no-dup"
    logdir = _create(client, conversation_id)
    session = SessionManager.get_sessions_for_conversation(conversation_id)[0]
    queue_prompt(logdir, STEER, steer=True)

    def failing_add_event(*args, **kwargs):
        raise RuntimeError("event bus down")

    monkeypatch.setattr(SessionManager, "add_event", failing_add_event)
    manager = LogManager.load(conversation_id, lock=False)
    try:
        _append_steer_prompts(manager, session)
    except RuntimeError:
        pass
    queue = get_prompt_queue_path(logdir)
    assert not (queue.exists() and STEER in queue.read_text())
    on_disk = LogManager.load(conversation_id, lock=False).log.messages
    assert sum(STEER in m.content for m in on_disk) == 1


def test_steer_kept_in_memory_when_requeue_also_fails(client, monkeypatch):
    """Transcript write and requeue both fail: the next drain still delivers it."""
    import gptme.prompt_queue as pq
    from gptme.prompt_queue import append_steer_prompts

    conversation_id = "hunt2a11-steer-stranded"
    logdir = _create(client, conversation_id)
    queue_prompt(logdir, STEER, steer=True)

    def failing_requeue(*args, **kwargs):
        raise OSError(errno.ENOSPC, "No space left on device")

    def failing_append(message):
        raise OSError(errno.ENOSPC, "No space left on device")

    with monkeypatch.context() as m:
        m.setattr(pq, "requeue_prompts", failing_requeue)
        try:
            append_steer_prompts(logdir, failing_append)
        except OSError:
            pass

    delivered: list = []
    assert append_steer_prompts(logdir, delivered.append) == 1
    assert [m.content for m in delivered] == [STEER]
    assert append_steer_prompts(logdir, delivered.append) == 0


def test_stranded_steer_reaches_turn_end_delivery_and_dies_with_conversation(
    client, monkeypatch
):
    """No queue file exists after a failed requeue; delete must not leak it."""
    import gptme.prompt_queue as pq
    from gptme.prompt_queue import (
        append_steer_prompts,
        discard_stranded_steers,
        has_stranded_steers,
    )
    from gptme.server.session_models import SessionManager
    from gptme.server.session_step import _keep_steer_prompts

    conversation_id = "hunt2a11-steer-stranded-turn-end"
    logdir = _create(client, conversation_id)
    session = SessionManager.get_sessions_for_conversation(conversation_id)[0]
    queue_prompt(logdir, STEER, steer=True)

    def fail(*args, **kwargs):
        raise OSError(errno.ENOSPC, "No space left on device")

    with monkeypatch.context() as m:
        m.setattr(pq, "requeue_prompts", fail)
        try:
            append_steer_prompts(logdir, fail)
        except OSError:
            pass
    assert not get_prompt_queue_path(logdir).exists()
    assert has_stranded_steers(logdir, "main")

    # The turn-end path must still deliver it despite there being no queue file.
    assert _keep_steer_prompts(conversation_id, session, "main") is True
    assert _steer_survives(conversation_id)

    # A deleted conversation forgets its stranded steers.
    pq._stranded_steers[(str(logdir), "main")] = []
    pq._stranded_steers[(str(logdir), "main")].append(object())  # type: ignore[arg-type]
    discard_stranded_steers(logdir)
    assert not has_stranded_steers(logdir, "main")


def test_stranded_steer_survives_a_failing_drain(client, monkeypatch):
    """A drain that raises (disk still full) must not drop in-memory steers."""
    import gptme.prompt_queue as pq
    from gptme.prompt_queue import append_steer_prompts, has_stranded_steers

    conversation_id = "hunt2a11-steer-stranded-drain-fails"
    logdir = _create(client, conversation_id)
    pq._stranded_steers[(str(logdir), "main")] = [pq.Message("user", STEER)]

    def failing_drain(*args, **kwargs):
        raise OSError(errno.ENOSPC, "No space left on device")

    with monkeypatch.context() as m:
        m.setattr(pq, "drain_steer_prompts", failing_drain)
        try:
            append_steer_prompts(logdir, lambda message: None)
        except OSError:
            pass
    assert has_stranded_steers(logdir, "main")
    delivered: list = []
    assert append_steer_prompts(logdir, delivered.append) == 1
    assert [m.content for m in delivered] == [STEER]


def test_stranded_steers_share_one_key_through_a_symlinked_logdir(tmp_path):
    """has/discard see steers held under the resolved path (and vice versa)."""
    from gptme.message import Message
    from gptme.prompt_queue import (
        _stranded_dir_key,
        _stranded_steers,
        _stranded_steers_lock,
        discard_stranded_steers,
        has_stranded_steers,
    )

    real = tmp_path / "real" / "conv"
    real.mkdir(parents=True)
    link_parent = tmp_path / "link"
    link_parent.symlink_to(tmp_path / "real")
    via_link = link_parent / "conv"

    with _stranded_steers_lock:
        _stranded_steers[(_stranded_dir_key(real), "main")] = [Message("user", STEER)]
    try:
        assert has_stranded_steers(via_link, "main")
        discard_stranded_steers(via_link)
        assert not has_stranded_steers(real, "main")
    finally:
        with _stranded_steers_lock:
            _stranded_steers.pop((_stranded_dir_key(real), "main"), None)
