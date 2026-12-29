"""Opening a conversation says that a restart ended its running command.

The call used to stay unanswered until the user sent another message, so the
conversation ended on a command that seemed to run forever.
"""

import json
import os
import subprocess
import sys
import uuid
from datetime import datetime, timedelta, timezone

import pytest

pytest.importorskip("flask", reason="flask not installed; install -E server")

from test_server_conversation_open_elsewhere import other_process
from test_server_pending_approvals_restart import _restart, _waiting

from gptme.logmanager import LogManager
from gptme.message import Message
from gptme.server import session_step
from gptme.server.session_models import SessionManager
from gptme.tools import shell_background, shell_job_marker

CALL = '@shell(call_a): {"command": "sleep 600"}'


@pytest.fixture
def ended(client):
    """A conversation whose last call was running when the server ended."""

    def make(age: timedelta = timedelta(hours=1), *later: Message) -> str:
        conversation_id = f"ended-command-{uuid.uuid4().hex[:8]}"
        response = client.put(
            f"/api/v2/conversations/{conversation_id}", json={"prompt": "Test"}
        )
        assert response.status_code == 200
        manager = LogManager.load(conversation_id, lock=False)
        manager.append(Message("user", "run it"))
        manager.append(
            Message(
                "assistant",
                CALL,
                timestamp=datetime.now(tz=timezone.utc) - age,
                metadata={"tool_format": "tool"},
            )
        )
        for message in later:
            manager.append(message)
        _restart(conversation_id)
        return conversation_id

    return make


def _open(client, conversation_id: str) -> list[dict]:
    """Open the event stream; return its events through the first batch of events.

    The ping before that batch only confirms the connection.
    """
    response = client.get(f"/api/v2/conversations/{conversation_id}/events")
    assert response.status_code == 200
    events: list[dict] = []
    try:
        for chunk in response.response:
            text = chunk.decode() if isinstance(chunk, bytes) else chunk
            events.append(json.loads(text.removeprefix("data: ")))
            if [e["type"] for e in events].count("ping") == 2:
                return [e for e in events if e["type"] != "ping"]
    finally:
        response.close()
    raise AssertionError("the stream ended")


def _results(conversation_id: str) -> list[str]:
    log = LogManager.load(conversation_id, lock=False).log.messages
    return [m.content for m in log if m.call_id == "call_a"]


def test_opening_closes_the_ended_command_and_tells_the_client(client, ended):
    conversation_id = ended()
    events = _open(client, conversation_id)

    [result] = _results(conversation_id)
    assert "the gptme server restarted" in result
    # The web UI keeps a result that starts like this visible (stepGrouping.ts).
    assert result.startswith(
        "Tool call interrupted before it returned a result: the process"
    )
    # The client loaded the log before it connected, so it needs the event.
    edit = events[-1]
    assert edit["type"] == "conversation_edited"
    assert edit["log"][-1]["content"] == result

    _open(client, conversation_id)
    assert len(_results(conversation_id)) == 1


def test_a_call_of_this_process_is_left_alone(client, ended):
    conversation_id = ended(-timedelta(hours=1))
    assert _open(client, conversation_id)[-1]["type"] == "connected"
    assert _results(conversation_id) == []


def test_an_old_turn_is_not_rewritten(client, ended):
    conversation_id = ended(timedelta(hours=1), Message("user", "never mind"))
    assert _open(client, conversation_id)[-1]["type"] == "connected"
    assert _results(conversation_id) == []


def test_a_terminal_that_has_it_open_keeps_its_call(client, ended):
    conversation_id = ended()
    with other_process(LogManager.load(conversation_id, lock=False).logdir):
        assert _open(client, conversation_id)[-1]["type"] == "connected"
    assert _results(conversation_id) == []


def test_an_approval_that_still_waits_is_not_closed(client, monkeypatch):
    conversation_id = _waiting(client)
    _restart(conversation_id)
    monkeypatch.setattr(
        session_step,
        "_PROCESS_STARTED",
        datetime.now(tz=timezone.utc) + timedelta(hours=1),
    )
    assert _open(client, conversation_id)[-1]["type"] == "connected"
    assert _results(conversation_id) == []
    [session] = SessionManager.get_sessions_for_conversation(conversation_id)
    assert session.pending_tools


def test_a_failed_repair_does_not_break_the_stream(client, ended, monkeypatch):
    conversation_id = ended()

    def fail(*args):
        raise OSError("disk full")

    with monkeypatch.context() as patch:
        patch.setattr(session_step, "_repair_dangling_calls", fail)
        assert _open(client, conversation_id)[0]["type"] == "connected"
    # The next connection tries again.
    _open(client, conversation_id)
    assert len(_results(conversation_id)) == 1


@pytest.mark.skipif(
    os.name == "nt" or os.geteuid() == 0, reason="needs a file it may not write"
)
@pytest.mark.parametrize("waiting", [True, False], ids=["approvals", "no approval"])
def test_a_lock_file_of_another_user_does_not_break_the_stream(client, ended, waiting):
    """`sudo gptme` leaves a lock file that the server can read but not write."""
    conversation_id = _waiting(client) if waiting else ended()
    if waiting:
        _restart(conversation_id)
    lockfile = LogManager.load(conversation_id, lock=False).logdir / ".lock"
    lockfile.touch()
    lockfile.chmod(0o444)
    assert _open(client, conversation_id)[-1]["type"] == "connected"
    assert _results(conversation_id) == []

    # Once it can be checked, the next connection does what this one could not.
    lockfile.chmod(0o644)
    if waiting:
        _restart(conversation_id)
        assert len(_open(client, conversation_id)[-1]["pending_tools"]) == 2
    else:
        _open(client, conversation_id)
        assert len(_results(conversation_id)) == 1


@pytest.fixture
def job(client, monkeypatch):
    """A background job that a server conversation started."""
    conversation_id = f"lost-job-{uuid.uuid4().hex[:8]}"
    response = client.put(
        f"/api/v2/conversations/{conversation_id}", json={"prompt": "Test"}
    )
    assert response.status_code == 200
    logdir = LogManager.load(conversation_id, lock=False).logdir
    for name, value in {
        "_current_conversation_id": conversation_id,
        "_current_log_dir": logdir,
        "_current_server_session_id": response.get_json()["session_id"],
    }.items():
        monkeypatch.setattr(shell_background, name, lambda *_, value=value: value)
    # A finished job would start a step of its own.
    monkeypatch.setattr(
        shell_background, "wake_server_for_completed_jobs", lambda *_: False
    )
    yield shell_background.start_background_job("sleep 600")
    shell_background.reset_background_jobs(conversation_id, all_conversations=False)


def _notes(conversation_id: str) -> list[str]:
    log = LogManager.load(conversation_id, lock=False).log.messages
    return [m.content for m in log if "background shell job" in m.content]


def _new_process(conversation_id: str) -> None:
    _restart(conversation_id)
    session_step._opened_conversations.discard(conversation_id)
    for mark in shell_job_marker._markers.values():
        mark.close()
    shell_job_marker._markers.clear()


def test_opening_names_the_background_job_a_restart_ended(client, job):
    """Its call is answered, so nothing else in the log shows that it is gone."""
    conversation_id = job.conversation_id
    assert _open(client, conversation_id)[-1]["type"] == "connected"  # it still runs

    # As a server that is told to stop does; one that is killed doesn't get here.
    shell_background.reset_background_jobs()
    _new_process(conversation_id)
    event = _open(client, conversation_id)[-1]

    [note] = _notes(conversation_id)
    assert note.startswith(
        "The gptme server restarted before it could report background shell job #1: `sleep 600`"
    )
    assert (event["type"], event["message"]["content"]) == ("message_added", note)

    _new_process(conversation_id)
    assert _open(client, conversation_id)[-1]["type"] == "connected"
    assert len(_notes(conversation_id)) == 1


def _finish(job) -> None:
    job.kill()
    job._capture_finished.wait(10)
    job._reader_thread.join(10)


def _deliver(job) -> list[Message]:
    manager = LogManager.load(job.conversation_id, lock=False)
    return list(shell_background.background_job_completion_hook(manager))


def test_a_result_that_was_not_delivered_is_named(client, job):
    """A finished job's result waits in memory while the conversation is busy."""
    _finish(job)
    _new_process(job.conversation_id)
    _open(client, job.conversation_id)
    assert len(_notes(job.conversation_id)) == 1


@pytest.mark.parametrize("delivered", [True, False])
def test_a_wake_removes_the_mark_only_if_it_delivers(job, monkeypatch, delivered):
    monkeypatch.undo()
    monkeypatch.setattr(
        SessionManager, "request_shell_wake", lambda *_, **__: delivered
    )
    _finish(job)
    shell_background.wake_server_for_completed_jobs(job.conversation_id)
    assert shell_job_marker.has_marks(job.log_dir) is not delivered


def test_a_failing_sync_of_the_mark_does_not_stop_the_result(job, monkeypatch):
    def fail(_fd):
        raise OSError("disk")

    _finish(job)
    monkeypatch.setattr("gptme.util.output_storage.os.fsync", fail)
    assert len(_deliver(job)) == 1
    assert not shell_job_marker.has_marks(job.log_dir)


@pytest.mark.parametrize("ending", ["delivered", "session closed"])
def test_a_job_that_ended_before_the_restart_is_not_named(client, job, ending):
    if ending == "delivered":
        _finish(job)
        assert len(_deliver(job)) == 1
    else:
        shell_background.reset_background_jobs(
            job.conversation_id, all_conversations=False
        )
    _new_process(job.conversation_id)
    assert _open(client, job.conversation_id)[-1]["type"] == "connected"
    assert _notes(job.conversation_id) == []


def test_an_unreadable_mark_does_not_break_the_stream(client, job):
    [mark] = shell_job_marker._markers.values()
    _new_process(job.conversation_id)
    good = mark.path.read_text()
    mark.path.write_text("[]")
    mark.path.with_name("running-job-2.json").write_text(good)
    _open(client, job.conversation_id)
    assert len(_notes(job.conversation_id)) == 1  # the readable one
    assert not shell_job_marker.has_marks(job.log_dir)


def test_a_mark_is_gone_before_it_is_unlocked(job, monkeypatch):
    """Else another server finds an unlocked mark and reports the job as lost."""
    [mark] = shell_job_marker._markers.values()
    close = type(mark).close
    seen: list[bool] = []

    def spy(self) -> None:
        seen.append(self.path.exists())
        close(self)

    monkeypatch.setattr(type(mark), "close", spy)
    shell_job_marker.mark_ended(job.log_dir, job.id)
    assert seen == [os.name == "nt"]
    assert not mark.path.exists()


def test_the_job_of_another_running_server_is_not_lost(client, job):
    """Two servers can share a log folder; only the end of the owner loses a job."""
    conversation_id = job.conversation_id
    shell_background.reset_background_jobs(conversation_id, all_conversations=False)
    code = (
        "import sys, pathlib; from gptme.tools.shell_job_marker import mark_running; "
        "mark_running(pathlib.Path(sys.argv[1]), 7, 'make', 'main'); "
        "print('ready', flush=True); sys.stdin.read()"
    )
    with subprocess.Popen(
        [sys.executable, "-c", code, str(job.log_dir)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
    ) as other:
        try:
            assert other.stdout is not None
            assert "ready" in other.stdout.readline()
            _new_process(conversation_id)
            _open(client, conversation_id)
            assert _notes(conversation_id) == []
        finally:
            other.kill()
    # The other server ended; this one has had the conversation open before.
    _open(client, conversation_id)
    [note] = _notes(conversation_id)
    assert "job #7: `make`" in note


def test_a_fork_does_not_lose_the_job_of_its_original(client, job):
    """`/fork` copies the folder with the mark; the job still belongs to the original."""
    fork = f"{job.conversation_id}-fork"
    LogManager.load(job.conversation_id, lock=False).fork(fork)
    assert list(LogManager.load(fork, lock=False).logdir.rglob("running-job-*.json"))
    _open(client, fork)
    assert _notes(fork) == []
    assert not shell_job_marker.has_marks(LogManager.load(fork, lock=False).logdir)

    _new_process(job.conversation_id)
    _open(client, job.conversation_id)
    assert len(_notes(job.conversation_id)) == 1


def test_a_mark_that_cannot_be_removed_is_reported_once(client, job, monkeypatch):
    """Else every connection adds the same note to the transcript."""
    [mark] = shell_job_marker._markers.values()
    _new_process(job.conversation_id)

    unlink = type(mark.path).unlink

    def refuse(self, *args, **kwargs):
        if self == mark.path:
            raise OSError("read-only")
        return unlink(self, *args, **kwargs)

    monkeypatch.setattr(type(mark.path), "unlink", refuse)
    try:
        for _ in range(3):
            _open(client, job.conversation_id)
        assert len(_notes(job.conversation_id)) == 1
        # Another restart: this process's memory of it is gone, the file says it.
        shell_job_marker._reported.clear()
        _new_process(job.conversation_id)
        _open(client, job.conversation_id)
        assert len(_notes(job.conversation_id)) == 1
    finally:
        shell_job_marker._reported.clear()


@pytest.mark.skipif(os.name == "nt", reason="needs symlinks")
def test_a_symlinked_mark_directory_is_not_read(job, tmp_path):
    [mark] = shell_job_marker._markers.values()
    _new_process(job.conversation_id)
    elsewhere = tmp_path / "elsewhere"
    mark.path.parent.rename(elsewhere)
    mark.path.parent.symlink_to(elsewhere)
    assert not shell_job_marker.has_marks(job.log_dir)
    assert shell_job_marker.lost_jobs(job.log_dir) == []
    assert (elsewhere / mark.path.name).exists()


def test_a_finished_job_whose_mark_cannot_be_removed_is_not_lost(
    client, job, monkeypatch
):
    """Its result was delivered; the leftover file must not read as a lost job."""
    [mark] = shell_job_marker._markers.values()
    unlink = type(mark.path).unlink

    def refuse(self, *args, **kwargs):
        if self == mark.path:
            raise OSError("read-only")
        return unlink(self, *args, **kwargs)

    monkeypatch.setattr(type(mark.path), "unlink", refuse)
    try:
        shell_job_marker.mark_ended(job.log_dir, job.id)
        assert mark.path.exists()
        # A real restart loses what this process remembers; the file must say it.
        shell_job_marker._reported.clear()
        _new_process(job.conversation_id)
        _open(client, job.conversation_id)
        assert _notes(job.conversation_id) == []
    finally:
        shell_job_marker._reported.clear()


def test_a_late_end_of_an_old_job_does_not_take_the_new_jobs_mark(job):
    """A job ID is reused once its conversation is reset."""
    old = job
    shell_background.reset_background_jobs(job.conversation_id, all_conversations=False)
    new = shell_background.start_background_job("sleep 601")
    assert new.id == old.id
    [mark] = shell_job_marker._markers.values()

    shell_job_marker.mark_ended(old.log_dir, old.id, owner=old)

    assert mark.path.exists()
    assert list(shell_job_marker._markers.values()) == [mark]


def test_a_job_reset_while_its_mark_is_written_leaves_no_mark(job, monkeypatch):
    """Else its file outlives the session and a restart reports a cancelled job."""
    mark_running = shell_background.mark_running

    def reset_first(*args, **kwargs):
        shell_background.reset_background_jobs(
            job.conversation_id, all_conversations=False
        )
        mark_running(*args, **kwargs)

    monkeypatch.setattr(shell_background, "mark_running", reset_first)
    shell_background.start_background_job("sleep 602")

    assert shell_job_marker._markers == {}
    assert not shell_job_marker.has_marks(job.log_dir)
