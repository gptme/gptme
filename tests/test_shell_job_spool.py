"""Regression tests for direct-job spool review findings (gptme/gptme#4826)."""

import json
import os
import queue as queue_mod
import shlex
import subprocess
import sys
import threading
import time
from pathlib import Path
from unittest.mock import Mock

import pytest

from gptme.tools.shell_background import (
    _SPOOL_PENDING_MAX,
    BackgroundJob,
    _write_job_log,
    complete_background_job,
    format_job_output,
    register_background_job,
    reset_background_jobs,
    start_background_job,
)
from gptme.tools.shell_job_commands import execute_output_command
from gptme.util.output_storage import open_private_output_file


@pytest.mark.parametrize("is_stdout", [True, False])
@pytest.mark.parametrize("ending", ["", "\nSAFE-NEXT-LINE\n"])
@pytest.mark.parametrize("prefix", ["", "normal line\n"])
def test_overflow_discards_secret_suffix_until_newline(
    tmp_path, is_stdout: bool, ending: str, prefix: str
) -> None:
    job = BackgroundJob(1, "synthetic", Mock(), 0)
    stream = open_private_output_file(tmp_path, "shell-jobs", "overflow.live")
    if is_stdout:
        job._stdout_spool = stream
    else:
        job._stderr_spool = stream
    try:
        job._spool_text(
            is_stdout, prefix + "API_SECRET=" + "x" * _SPOOL_PENDING_MAX, final=False
        )
        job._spool_text(is_stdout, "secret-suffix" + ending, final=False)
        job._spool_text(is_stdout, "", final=True)
        saved = stream.path.read_text()
        assert "secret-suffix" not in saved
        assert "pending sanitation window exceeded" in saved
        assert ("SAFE-NEXT-LINE" in saved) == bool(ending)
    finally:
        stream.close()


@pytest.fixture
def direct_job(tmp_path, monkeypatch):
    monkeypatch.setattr(
        "gptme.tools.shell_background._current_log_dir", lambda: tmp_path
    )
    script = "import sys; sys.stderr.write('ERROR-BEGIN\\n' + 'error line\\n' * 110000 + 'ERROR-END\\n'); sys.exit(2)"
    job = start_background_job(
        f"{shlex.quote(sys.executable)} -c {shlex.quote(script)}"
    )
    try:
        assert job.process.wait(timeout=15) == 2
        assert job._reader_thread is not None
        job._reader_thread.join(timeout=5)
        assert not job._reader_thread.is_alive()
        yield job
    finally:
        reset_background_jobs()


@pytest.mark.slow
def test_preview_names_both_stream_files(direct_job) -> None:
    preview = format_job_output(direct_job, *direct_job.get_output(), complete=True)
    assert direct_job._stderr_spool is not None
    stderr_path = direct_job._stderr_spool.path
    assert f"stderr: `{stderr_path}`" in preview
    assert f"stdout: `{direct_job.log_path}`" in preview
    assert "ERROR-BEGIN" in stderr_path.read_text()
    assert "ERROR-END" in stderr_path.read_text()
    assert direct_job._stderr_buffer_start > 0


@pytest.mark.slow
def test_preview_reports_ram_evicted_prefix(direct_job) -> None:
    """The spool is complete, but the preview tail must not look complete."""
    preview = format_job_output(direct_job, *direct_job.get_output(), complete=True)
    dropped = direct_job._stdout_buffer_start + direct_job._stderr_buffer_start
    assert dropped > 0
    assert (
        f"Preview omits the earliest {dropped} chars (evicted from memory)" in preview
    )
    assert "read them from the files above" in preview
    assert "omitted text may also be missing" not in preview


@pytest.mark.slow
def test_incremental_preview_does_not_report_global_ram_eviction(
    direct_job, monkeypatch
) -> None:
    """Incremental reads use spool cursors, not the evicted RAM prefix."""
    monkeypatch.setattr(
        "gptme.tools.shell_job_commands.get_background_job", lambda _: direct_job
    )
    assert direct_job._stderr_buffer_start > 0
    messages = list(execute_output_command(f"{direct_job.id} --new"))
    preview = "\n".join(message.content for message in messages)
    assert "ERROR-END" in preview
    assert "truncated, showing last" in preview  # Display truncation stays visible.
    assert "Preview omits the earliest" not in preview
    assert (
        "No new output."
        in list(execute_output_command(f"{direct_job.id} --new"))[0].content
    )


@pytest.mark.slow
def test_reader_closes_files_while_job_remains_reachable(direct_job) -> None:
    for stream in (direct_job._stdout_spool, direct_job._stderr_spool):
        assert stream is not None
        with pytest.raises(OSError, match="Bad file descriptor"):
            os.fstat(stream._fd)
        assert stream.path.exists()
    # Rendering a completed job must not reopen or rewrite its closed spools.
    assert "Full output" in format_job_output(
        direct_job, *direct_job.get_output(), complete=True
    )


def test_final_snapshot_closes_descriptor_and_stays_readable(tmp_path) -> None:
    job = BackgroundJob(1, "promoted", Mock(), time.time(), log_dir=tmp_path)
    complete_background_job(job, "line\n" * 3000, "error\n")
    assert job._snapshot_stream is not None
    with pytest.raises(OSError, match="Bad file descriptor"):
        os.fstat(job._snapshot_stream._fd)
    assert job.log_path is not None
    saved = job.log_path.read_text()
    assert "error" in saved
    assert _write_job_log(job, "replacement", "", final=False) == job.log_path
    assert job.log_path.read_text() == saved


@pytest.mark.parametrize("final", [False, True])
def test_partial_spool_never_claims_full_output(tmp_path, final: bool) -> None:
    job = BackgroundJob(1, "synthetic", Mock(), 0, log_dir=tmp_path)
    stream = open_private_output_file(tmp_path, "shell-jobs", "partial.live")
    job._stdout_spool = stream
    job.log_path = stream.path
    job._spool_from_reader = True
    try:
        job._spool_text(True, "x" * (_SPOOL_PENDING_MAX + 1), final=False)
        job._spool_text(True, "", final=True)
        assert job._stdout_buffer_start == 0
        if final:
            _write_job_log(job, "", "", final=True)
        preview = format_job_output(job, "", "", complete=True)
        assert "Full output" not in preview
        assert "Partial output" in preview
    finally:
        stream.close()


@pytest.mark.slow
@pytest.mark.parametrize("operation", ["write", "fsync"])
@pytest.mark.parametrize("evicted", [False, True])
def test_failed_final_snapshot_does_not_break_later_output(
    tmp_path, monkeypatch, operation: str, evicted: bool
) -> None:
    job = BackgroundJob(1, "promoted", Mock(), time.time(), log_dir=tmp_path)
    real_operation = getattr(os, operation)

    def fail(*args):
        raise OSError("simulated disk failure")

    monkeypatch.setattr(os, operation, fail)
    complete_background_job(
        job, "retained line\n" * (100000 if evicted else 3000), "error\n"
    )
    assert not job._final_log_written
    # Repeated disk failures must not turn into a closed-file ValueError.
    preview = format_job_output(job, *job.get_output(), complete=True)
    assert "retained line" in preview
    assert "Full output" not in preview
    monkeypatch.setattr(os, operation, real_operation)
    preview = format_job_output(job, *job.get_output(), complete=True)
    assert ("Full output" in preview) != evicted
    assert ("were not retained" in preview) == evicted
    assert job.log_path is not None
    assert "retained line" in job.log_path.read_text()
    assert job._snapshot_stream is not None
    with pytest.raises(OSError, match="Bad file descriptor"):
        os.fstat(job._snapshot_stream._fd)
    saved = job.log_path.read_text()
    # Completion retries must finalize once, not rewrite on every preview.
    assert _write_job_log(job, "replacement", "", final=False) == job.log_path
    assert job.log_path.read_text() == saved


@pytest.mark.slow
def test_registered_pipe_process_preserves_supplied_final_output(
    tmp_path, monkeypatch
) -> None:
    monkeypatch.setattr(
        "gptme.tools.shell_background._current_log_dir", lambda: tmp_path
    )
    process = subprocess.Popen(
        [
            sys.executable,
            "-c",
            "print('BEGIN'); print('line\\n' * 300000); print('END')",
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    try:
        job = register_background_job("external reader", process)
        stdout, stderr = process.communicate(timeout=15)
        complete_background_job(job, stdout.decode(), stderr.decode())
        assert job.log_path is not None
        saved = job.log_path.read_text()
        assert "BEGIN" in saved
        assert "END" in saved
        assert job._stdout_buffer_start > 0
        assert "Full output" in format_job_output(job, *job.get_output(), complete=True)
    finally:
        if process.poll() is None:
            process.kill()
        process.communicate()
        reset_background_jobs()


def test_registered_capture_takes_the_registering_branch(tmp_path, monkeypatch) -> None:
    """A promoted foreground capture carries the branch of its registration.

    The capture replaces the constructed job, so it must not keep
    ``BackgroundJob``'s default ``main`` branch (gptme/gptme#5105).
    """
    from gptme.hooks import current_conversation_id
    from gptme.logmanager import LogManager

    monkeypatch.setattr(
        "gptme.tools.shell_background._current_log_dir", lambda: tmp_path
    )
    manager = Mock()
    manager.chat_id = "conv-branch"
    manager.current_branch = "feature-x"
    monkeypatch.setattr(LogManager, "get_current_log", lambda: manager)
    capture = BackgroundJob(0, "promoted", Mock(), 0, conversation_id="conv-branch")
    token = current_conversation_id.set("conv-branch")
    try:
        job = register_background_job("promoted", Mock(), capture=capture)
        assert job is capture
        assert job.branch == "feature-x"
    finally:
        current_conversation_id.reset(token)
        reset_background_jobs("conv-branch", all_conversations=False)


def test_spool_open_failure_also_tolerates_cleanup_fsync_failure(
    tmp_path, monkeypatch
) -> None:
    process = Mock()
    process.stdout.fileno.return_value = 10
    job = BackgroundJob(1, "synthetic", process, 0)
    job.log_dir = tmp_path
    stream = open_private_output_file(tmp_path, "shell-jobs", "cleanup.live")
    opens = 0

    def open_stream(*args):
        nonlocal opens
        opens += 1
        if opens == 1:
            return stream
        raise OSError("cannot create stderr spool")

    def fail_fsync(fd):
        raise OSError("cannot flush cleanup")

    monkeypatch.setattr(
        "gptme.tools.shell_background.open_private_output_file", open_stream
    )
    monkeypatch.setattr(os, "fsync", fail_fsync)
    job._open_spools()
    assert not job._spool_from_reader
    assert job._stdout_spool is None
    assert job._stderr_spool is None
    assert stream._closed
    with pytest.raises(OSError, match="Bad file descriptor"):
        os.fstat(stream._fd)


def test_live_spool_with_pending_line_does_not_claim_full_output(tmp_path) -> None:
    job = BackgroundJob(1, "synthetic", Mock(), 0, log_dir=tmp_path)
    stream = open_private_output_file(tmp_path, "shell-jobs", "pending.live")
    job._stdout_spool = stream
    job.log_path = stream.path
    job._spool_from_reader = True
    try:
        job._spool_text(True, "x" * 10000, final=False)
        preview = format_job_output(job, "x" * 10000, "")
        assert "Full output" not in preview
        assert "pending sanitation" in preview
        job._spool_text(True, "", final=True)
        # Flushing a line is not capture completion: a later chunk can arrive.
        assert "Live output" in format_job_output(job, "x" * 10000, "", complete=True)
        job._capture_finished.set()
        assert "Full output" in format_job_output(job, "x" * 10000, "", complete=True)
    finally:
        stream.close()


@pytest.mark.parametrize("preview_while_running", [False, True])
@pytest.mark.parametrize("evicted", [False, True])
def test_fallback_snapshot_closes_without_hiding_loss(
    tmp_path, monkeypatch, preview_while_running: bool, evicted: bool
) -> None:
    import threading

    from gptme.tools import shell_background as bg

    process = Mock()
    process.stdout.fileno.return_value = 10
    process.stderr = None
    process.poll.return_value = 0
    job = BackgroundJob(1, "fallback", process, time.time(), log_dir=tmp_path)
    real_open = bg.open_private_output_file

    def open_stream(log_dir, category, name):
        if name.endswith(".stderr.live"):
            raise OSError("temporary stderr spool failure")
        return real_open(log_dir, category, name)

    monkeypatch.setattr(bg, "open_private_output_file", open_stream)
    job._open_spools()
    assert not job._spool_from_reader
    job.stdout_buffer = ["retained line\n" * 3000]
    job._stdout_buffer_start = 123 if evicted else 0
    # Keep a live thread reference, as completion can render before it returns.
    job._reader_thread = threading.current_thread()
    if preview_while_running:
        format_job_output(job, *job.get_output())
        assert job._snapshot_stream is not None
        assert not job._snapshot_stream._closed
    monkeypatch.setattr(bg, "_wait_readable", lambda fds, timeout: fds)
    monkeypatch.setattr(os, "read", lambda fd, size: b"")
    try:
        job._read_output()
        if preview_while_running:
            assert job._snapshot_stream is not None
            assert job._snapshot_stream._closed
        for _ in range(2):
            preview = bg._completion_message(job).content
            assert ("were not retained" in preview) == evicted
            assert ("Full output" in preview) != evicted
            assert job._snapshot_stream is not None
            assert job._snapshot_stream._closed
            assert job.log_path is not None
            assert "retained line" in job.log_path.read_text()
        assert len(list(tmp_path.glob("tool-outputs/shell-jobs/*.log"))) == 1
    finally:
        if job._snapshot_stream is not None:
            job._snapshot_stream.close()


@pytest.mark.parametrize("is_stdout", [True, False])
def test_reader_spool_inherits_chat_redaction_policy(tmp_path, monkeypatch, is_stdout):
    from gptme.config import ChatConfig, Config, UserConfig, _config_var

    monkeypatch.delenv("GPTME_SHELL_REDACT_SECRETS", raising=False)
    monkeypatch.delenv("SHELL_REDACT_SECRETS", raising=False)
    user = UserConfig(env={"SHELL_REDACT_SECRETS": "0"})
    monkeypatch.setattr("gptme.config.core.Config", lambda: Config(user=user))
    config = Config(user=user, chat=ChatConfig(env={"SHELL_REDACT_SECRETS": "1"}))
    token = _config_var.set(config)
    stream_name = "stdout" if is_stdout else "stderr"
    secret = "Zq8" + "x7WmK2pL9vR4tY6uN3bH5jC1"
    process = subprocess.Popen(
        [
            sys.executable,
            "-c",
            f"import sys; sys.{stream_name}.write('API_SECRET={secret}\\n')",
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    job = BackgroundJob(1, "synthetic", process, time.time(), log_dir=tmp_path)
    try:
        job.start_reader()
        assert process.wait(timeout=15) == 0
        assert job._reader_thread is not None
        job._reader_thread.join(timeout=5)
        assert not job._reader_thread.is_alive()
        path = job.log_path if is_stdout else job.stderr_log_path
        assert path is not None
        saved = path.read_text()
        assert "API_SECRET=" in saved
        assert secret not in saved
    finally:
        _config_var.reset(token)
        if process.poll() is None:
            process.kill()
        process.communicate()


def test_writer_queue_full_does_not_block_reader(tmp_path) -> None:
    job = BackgroundJob(1, "synthetic", Mock(), 0, log_dir=tmp_path)
    stream = open_private_output_file(tmp_path, "shell-jobs", "queued.live")
    job._stdout_spool = stream
    job._spool_from_reader = True
    job._spool_queue = queue_mod.Queue(maxsize=1)
    job._spool_queue.put_nowait((stream, True, b"held\n"))
    try:
        t0 = time.monotonic()
        job._commit_spool_bytes(True, b"dropped because the writer is busy\n")
        assert time.monotonic() - t0 < 0.2
        assert job._capture_partial
        assert "queue_full" in job._partial_reasons
        assert job._stdout_discarded_bytes > 0
        assert not job._spool_persist_stdout
    finally:
        stream.close()


def test_stream_quota_stops_persistence_and_marks_partial(
    tmp_path, monkeypatch
) -> None:
    import gptme.tools.shell_background as bg

    monkeypatch.setattr(bg, "_SPOOL_STREAM_QUOTA", 64)
    job = BackgroundJob(1, "synthetic", Mock(), 0, log_dir=tmp_path)
    stream = open_private_output_file(tmp_path, "shell-jobs", "quota.live")
    job._stdout_spool = stream
    try:
        job._spool_text(True, "keep-me\n" + ("x" * 200) + "\n", final=False)
        saved = stream.path.read_bytes()
        assert b"keep-me" in saved
        assert b"retained-stream quota exceeded" in saved
        assert job._capture_partial
        assert "quota" in job._partial_reasons
        assert len(saved) <= 64
        assert job._stdout_discarded_bytes > 0
        job._spool_text(True, "after-quota\n", final=False)
        assert b"after-quota" not in stream.path.read_bytes()
    finally:
        stream.close()


@pytest.mark.slow
def test_receipt_published_after_direct_job_finalize(direct_job) -> None:
    assert direct_job.receipt_path is not None
    receipt = json.loads(direct_job.receipt_path.read_text())
    assert receipt["job_id"] == direct_job.id
    assert receipt["capture_state"] in {"complete", "partial"}
    assert receipt["exit_code"] == 2
    assert receipt["stderr"]["committed_bytes"] > 0
    assert receipt["stderr"]["path"] == str(direct_job.stderr_log_path)
    assert receipt["stdout"]["path"] == str(direct_job.log_path)
    assert "ERROR-BEGIN" in Path(receipt["stderr"]["path"]).read_text()
    # Reader progress keeps moving after publish; the final receipt must not
    # carry a snapshot of it that is stale the moment it is written.
    assert "cursor_bytes" not in receipt["stdout"]
    assert "cursor_bytes" not in receipt["stderr"]


@pytest.mark.slow
def test_incremental_read_survives_unreadable_spool_file(direct_job) -> None:
    assert direct_job.stderr_log_path is not None
    direct_job.stderr_log_path.unlink()
    _out, err = direct_job.get_output(incremental=True)
    assert "spool file unreadable" in err
    assert direct_job._stderr_byte_cursor == direct_job._stderr_committed_bytes
    assert direct_job.get_output(incremental=True)[1] == ""


@pytest.mark.slow
def test_byte_cursors_are_independent_of_ram_offsets(direct_job) -> None:
    assert direct_job._stderr_buffer_start > 0
    first_out, first_err = direct_job.get_output(incremental=True)
    assert "ERROR-BEGIN" in first_err or "ERROR-END" in first_err
    assert isinstance(first_out, str)
    assert direct_job._stderr_byte_cursor == direct_job._stderr_committed_bytes
    assert direct_job._stderr_byte_cursor != direct_job._stderr_read_offset
    second_out, second_err = direct_job.get_output(incremental=True)
    assert second_out == ""
    assert second_err == ""


def test_conversation_quota_refuses_snapshot_fallback(tmp_path, monkeypatch) -> None:
    import gptme.tools.shell_background as bg

    monkeypatch.setattr(bg, "_SPOOL_CONVERSATION_QUOTA", 1)
    bg._conversation_spool_bytes[None] = 1
    bg._conversation_spool_seeded.add(None)
    process = Mock()
    process.stdout.fileno.return_value = 10
    process.stderr = None
    job = BackgroundJob(1, "quota-refused", process, time.time(), log_dir=tmp_path)
    try:
        job._open_spools()
        assert job._spool_quota_refused
        assert not job._spool_from_reader
        job.stdout_buffer = ["retained line\n" * 50]
        path = _write_job_log(job, *job.get_output(), final=True, complete=True)
        assert path is None
        assert list(tmp_path.glob("tool-outputs/shell-jobs/*")) == []
    finally:
        reset_background_jobs()


def test_conversation_quota_seeds_from_existing_files(tmp_path, monkeypatch) -> None:
    import gptme.tools.shell_background as bg

    jobs_dir = tmp_path / "tool-outputs" / "shell-jobs"
    jobs_dir.mkdir(parents=True)
    (jobs_dir / "old.stdout.live").write_bytes(b"x" * 1000)
    monkeypatch.setattr(bg, "_SPOOL_CONVERSATION_QUOTA", 1000)
    process = Mock()
    process.stdout.fileno.return_value = 10
    job = BackgroundJob(1, "seed-disk", process, time.time(), log_dir=tmp_path)
    try:
        job._open_spools()
        assert job._spool_quota_refused
        assert not job._spool_from_reader
        assert "conversation_quota" in job._partial_reasons
    finally:
        reset_background_jobs()


def test_queue_full_unreserves_queued_bytes(tmp_path) -> None:
    job = BackgroundJob(1, "synthetic", Mock(), 0, log_dir=tmp_path)
    stream = open_private_output_file(tmp_path, "shell-jobs", "queued.live")
    job._stdout_spool = stream
    job._spool_from_reader = True
    job._spool_queue = queue_mod.Queue(maxsize=1)
    job._spool_queue.put_nowait((stream, True, b"held\n"))
    try:
        job._commit_spool_bytes(True, b"dropped because the writer is busy\n")
        assert job._spool_queued_bytes == 0
        assert "queue_full" in job._partial_reasons
    finally:
        stream.close()


def test_finalize_stop_signal_closes_writer_and_publishes(tmp_path) -> None:
    process = Mock()
    process.stdout.fileno.return_value = 10
    process.stderr = None
    process.returncode = 0
    job = BackgroundJob(1, "writer-stop", process, time.time(), log_dir=tmp_path)
    try:
        job._open_spools()
        assert job._spool_writer_thread is not None
        job._finalize_spools()
        assert not job._spool_writer_thread.is_alive()
        assert job.receipt_path is not None
        assert job.receipt_path.is_file()
    finally:
        reset_background_jobs()


def test_failed_writer_waits_for_reader_before_publishing_receipt(
    tmp_path, monkeypatch
) -> None:
    import gptme.tools.shell_background as bg

    process = Mock(returncode=None)
    stream = open_private_output_file(tmp_path, "shell-jobs", "failed.live")
    job = BackgroundJob(1, "writer-error", process, 0, log_dir=tmp_path)
    job._stdout_spool = stream
    job.log_path = stream.path
    job._spool_from_reader = True
    job._spool_queue = queue_mod.Queue()
    job._commit_spool_bytes(True, b"before failure\n")

    def fail_write(*args):
        raise OSError("simulated disk failure")

    monkeypatch.setattr(job, "_write_spool_payload", fail_write)
    try:
        job._spool_writer_loop()
        assert stream._closed
        assert job.receipt_path is None
        # The pipe reader keeps draining after disk persistence fails.
        job._commit_spool_bytes(True, b"after failure\n")
        monkeypatch.setattr(bg, "_MAX_BUFFER_SIZE", 64)
        job._ingest_text(True, "after failure\n" * 20)
        assert job._stdout_buffer_start > 0
        preview = format_job_output(job, *job.get_output(), complete=True)
        assert "Partial output (capture omitted data)" in preview
        assert "Preview omits the earliest" in preview
        assert "read them from the files above" not in preview
        assert "omitted text may also be missing from the files" in preview
        process.returncode = 7
        job._finalize_spools()
        assert job.receipt_path is not None
        receipt = json.loads(job.receipt_path.read_text())
        assert receipt["exit_code"] == 7
        assert receipt["capture_state"] == "partial"
        assert receipt["stdout"]["discarded_bytes"] >= len(b"after failure\n")
        assert receipt["partial_reasons"] == ["write_error"]
    finally:
        stream.close()
        bg._conversation_spool_bytes.clear()


def test_full_stop_queue_that_drains_does_not_report_timeout(tmp_path) -> None:
    import threading

    process = Mock(returncode=0)
    stream = open_private_output_file(tmp_path, "shell-jobs", "draining.live")
    job = BackgroundJob(1, "full-stop-queue", process, 0, log_dir=tmp_path)
    job._stdout_spool = stream
    job.log_path = stream.path
    job._spool_from_reader = True
    job._spool_queue = queue_mod.Queue(maxsize=1)
    job._commit_spool_bytes(True, b"retained\n")

    # Model a writer scheduled only when finalize reaches join: the stop
    # sentinel cannot fit, but the stop event reliably ends the drained loop.
    writer = Mock()
    writer.is_alive.return_value = False

    def drain_on_join(*, timeout):
        thread = threading.Thread(target=job._spool_writer_loop)
        thread.start()
        thread.join(timeout=timeout)
        assert not thread.is_alive()

    writer.join.side_effect = drain_on_join
    job._spool_writer_thread = writer
    try:
        job._finalize_spools()
        assert stream.path.read_bytes() == b"retained\n"
        assert job.receipt_path is not None
        receipt = json.loads(job.receipt_path.read_text())
        assert receipt["capture_state"] == "complete"
        assert receipt["partial_reasons"] == []
        assert receipt["stdout"]["committed_bytes"] == len(b"retained\n")
    finally:
        stream.close()


def _assert_raw_conserved(counts: dict) -> None:
    assert counts["raw_observed_bytes"] == (
        counts["raw_accepted_bytes"]
        + counts["raw_pending_bytes"]
        + counts["raw_discarded_bytes"]
    )


@pytest.mark.slow
def test_receipt_reports_raw_pipe_bytes_separately_from_representation(
    direct_job,
) -> None:
    assert direct_job.receipt_path is not None
    receipt = json.loads(direct_job.receipt_path.read_text())
    assert receipt["byte_count_basis"] == "sanitized_utf8_representation"
    assert receipt["raw_byte_count_basis"] == "pipe_bytes_read"
    produced = len(b"ERROR-BEGIN\n" + b"error line\n" * 110000 + b"ERROR-END\n")
    stderr = receipt["stderr"]
    assert stderr["raw_observed_bytes"] == produced
    assert stderr["raw_accepted_bytes"] == produced
    assert stderr["raw_pending_bytes"] == 0
    assert stderr["raw_discarded_bytes"] == 0
    assert receipt["stdout"]["raw_observed_bytes"] == 0
    for name in ("stdout", "stderr"):
        _assert_raw_conserved(receipt[name])


def _run_direct_job(tmp_path, monkeypatch, script: str) -> dict:
    monkeypatch.setattr(
        "gptme.tools.shell_background._current_log_dir", lambda: tmp_path
    )
    job = start_background_job(
        f"{shlex.quote(sys.executable)} -c {shlex.quote(script)}"
    )
    try:
        job.process.wait(timeout=15)
        assert job._reader_thread is not None
        job._reader_thread.join(timeout=5)
        assert not job._reader_thread.is_alive()
        assert job.receipt_path is not None
        return json.loads(job.receipt_path.read_text())
    finally:
        reset_background_jobs()


def test_raw_counts_survive_split_and_invalid_utf8(tmp_path, monkeypatch) -> None:
    """Raw bytes are counted at the pipe, not re-derived from decoded text."""
    script = (
        "import os, sys, time\n"
        "w = sys.stdout.buffer\n"
        "w.write(b'caf\\xc3'); w.flush(); time.sleep(0.2)\n"
        "w.write(b'\\xa9\\n\\xff\\xfe bad\\nno-newline-tail\\xe2\\x82'); w.flush()\n"
    )
    receipt = _run_direct_job(tmp_path, monkeypatch, script)
    stdout = receipt["stdout"]
    produced = len(b"caf\xc3\xa9\n\xff\xfe bad\nno-newline-tail\xe2\x82")
    assert stdout["raw_observed_bytes"] == produced
    # Invalid bytes are replaced in the representation, so its size differs.
    assert receipt["stdout"]["committed_bytes"] != produced
    assert stdout["raw_accepted_bytes"] == produced
    assert stdout["raw_pending_bytes"] == 0
    _assert_raw_conserved(stdout)


def test_raw_counts_attribute_quota_loss_to_discarded(tmp_path, monkeypatch) -> None:
    import gptme.tools.shell_background as bg

    monkeypatch.setattr(bg, "_SPOOL_STREAM_QUOTA", 4096)
    script = "import sys; sys.stdout.write('line of output\\n' * 2000)"
    receipt = _run_direct_job(tmp_path, monkeypatch, script)
    stdout = receipt["stdout"]
    assert receipt["capture_state"] == "partial"
    assert stdout["raw_observed_bytes"] == len("line of output\n") * 2000
    assert 0 < stdout["raw_accepted_bytes"] <= 4096
    assert stdout["raw_discarded_bytes"] > 0
    assert stdout["raw_pending_bytes"] == 0
    _assert_raw_conserved(stdout)


def test_raw_counts_attribute_sanitation_window_drop(tmp_path) -> None:
    job = BackgroundJob(1, "synthetic", Mock(), 0)
    stream = open_private_output_file(tmp_path, "shell-jobs", "window.live")
    job._stdout_spool = stream
    try:
        oversized = b"API_SECRET=" + b"x" * _SPOOL_PENDING_MAX
        suffix = b"secret-suffix\n"
        safe = b"SAFE\n"
        job._append_output(1, 1, oversized)
        assert job._stdout_raw.discarded == len(oversized)
        assert job._stdout_raw.pending == 0
        job._append_output(1, 1, suffix + safe)
        job._append_output(1, 1, b"", final=True)
        raw = job._stdout_raw
        assert raw.observed == len(oversized + suffix + safe)
        assert raw.discarded == len(oversized + suffix)
        assert raw.accepted == len(safe)
        assert raw.pending == 0
    finally:
        stream.close()


@pytest.mark.parametrize("is_stdout", [True, False])
@pytest.mark.parametrize("overflow_first", [True, False])
def test_raw_counts_conserve_composed_sanitation_and_quota_cut(
    tmp_path, monkeypatch, is_stdout: bool, overflow_first: bool
) -> None:
    """Exercise real quota writes after a drop, including a synthetic marker."""
    import gptme.tools.shell_background as bg

    monkeypatch.setattr(bg, "_SPOOL_PENDING_MAX", 16)
    marker = b"[omitted: pending sanitation window exceeded]\n"
    room = len(marker) + 3 if overflow_first else 3
    monkeypatch.setattr(bg, "_SPOOL_STREAM_QUOTA", room + len(bg._SPOOL_QUOTA_MARKER))
    job = BackgroundJob(1, "synthetic", Mock(), 0)
    stream = open_private_output_file(tmp_path, "shell-jobs", "composed.live")
    setattr(job, "_stdout_spool" if is_stdout else "_stderr_spool", stream)
    fd = 1 if is_stdout else 2
    raw = job._stdout_raw if is_stdout else job._stderr_raw
    try:
        if overflow_first:
            oversized = b"x" * 17
            suffix = b"unsafe-suffix\n"
            safe = b"SAFE-LINE\n"
            job._append_output(fd, 1, oversized)
            job._append_output(fd, 1, suffix + safe)
            discarded = len(oversized + suffix) + len(safe) - 3
            saved_prefix = marker + safe[:3]
        else:
            # The omitted tail marker is appended to the same quota-cut write.
            safe = b"SAFE-LINE\n"
            oversized = b"x" * 17
            job._append_output(fd, 1, safe + oversized)
            discarded = len(oversized) + len(safe) - 3
            saved_prefix = safe[:3]
        job._append_output(fd, 1, b"", final=True)
        assert stream.path.read_bytes() == saved_prefix + bg._SPOOL_QUOTA_MARKER
        assert raw.accepted == 3
        assert raw.discarded == discarded
        assert raw.pending == 0
        _assert_raw_conserved(job._raw_receipt_fields(is_stdout))
    finally:
        stream.close()


@pytest.mark.parametrize("is_stdout", [True, False])
def test_raw_discard_resume_with_split_utf8_keeps_next_line_bytes(
    tmp_path, monkeypatch, is_stdout: bool
) -> None:
    """Buffered bytes on either side of the newline retain their provenance."""
    import gptme.tools.shell_background as bg

    monkeypatch.setattr(bg, "_SPOOL_PENDING_MAX", 16)
    job = BackgroundJob(1, "synthetic", Mock(), 0)
    stream = open_private_output_file(tmp_path, "shell-jobs", "split-resume.live")
    setattr(job, "_stdout_spool" if is_stdout else "_stderr_spool", stream)
    fd = 1 if is_stdout else 2
    oversized = b"x" * 17
    suffix = "\u20ac\n".encode()
    safe = "caf\u00e9\n".encode()
    try:
        job._append_output(fd, 1, oversized)
        job._append_output(fd, 1, suffix[:2])
        _assert_raw_conserved(job._raw_receipt_fields(is_stdout))
        job._append_output(fd, 1, suffix[2:] + safe[:4])
        counts = job._raw_receipt_fields(is_stdout)
        assert counts["raw_discarded_bytes"] == len(oversized + suffix)
        assert counts["raw_pending_bytes"] == 4
        _assert_raw_conserved(counts)
        job._append_output(fd, 1, safe[4:])
        job._append_output(fd, 1, b"", final=True)
        counts = job._raw_receipt_fields(is_stdout)
        assert counts["raw_accepted_bytes"] == len(safe)
        assert counts["raw_discarded_bytes"] == len(oversized + suffix)
        assert counts["raw_pending_bytes"] == 0
        _assert_raw_conserved(counts)
    finally:
        stream.close()


def test_raw_full_enqueue_stays_accepted_when_writer_fails_concurrently(
    tmp_path, monkeypatch
) -> None:
    """A writer-thread failure after a full enqueue is not a quota cut."""
    job = BackgroundJob(1, "synthetic", Mock(), 0)
    stream = open_private_output_file(tmp_path, "shell-jobs", "race.live")
    job._stdout_spool = stream

    def enqueue_then_writer_fails(is_stdout: bool, data: bytes) -> int:
        job._spool_persist_stdout = False  # as _spool_writer_loop does on OSError
        return len(data)

    monkeypatch.setattr(job, "_commit_spool_bytes", enqueue_then_writer_fails)
    try:
        # ANSI removal shrinks the representation below the raw size.
        chunk = b"\x1b[31mred text\x1b[0m\n"
        job._append_output(1, 1, chunk)
        assert job._stdout_raw.accepted == len(chunk)
        assert job._stdout_raw.discarded == 0
    finally:
        stream.close()


def test_raw_pending_holds_unfinished_line_until_eof(tmp_path) -> None:
    job = BackgroundJob(1, "synthetic", Mock(), 0)
    stream = open_private_output_file(tmp_path, "shell-jobs", "pending.live")
    job._stdout_spool = stream
    try:
        job._append_output(1, 1, b"done\npartial \xe2\x82")
        raw = job._stdout_raw
        assert raw.accepted == len(b"done\n")
        assert raw.pending == len(b"partial ")
        # The incomplete multibyte character is still inside the decoder.
        assert job._raw_receipt_fields(True)["raw_pending_bytes"] == len(
            b"partial \xe2\x82"
        )
        job._append_output(1, 1, b"\xac\n")
        job._append_output(1, 1, b"", final=True)
        fields = job._raw_receipt_fields(True)
        assert fields["raw_accepted_bytes"] == fields["raw_observed_bytes"]
        assert fields["raw_pending_bytes"] == 0
    finally:
        stream.close()


def test_raw_counts_unknown_for_text_without_pipe_provenance(tmp_path) -> None:
    job = BackgroundJob(1, "synthetic", Mock(), 0)
    stream = open_private_output_file(tmp_path, "shell-jobs", "adopted.live")
    job._stdout_spool = stream
    try:
        job._ingest_text(True, "decoded upstream\n")
        assert job._raw_receipt_fields(True) == {
            "raw_observed_bytes": None,
            "raw_accepted_bytes": None,
            "raw_pending_bytes": None,
            "raw_discarded_bytes": None,
        }
        # Empty flushes do not invalidate an otherwise-known stream.
        job._ingest_text(False, "", final=True)
        assert job._raw_receipt_fields(False)["raw_observed_bytes"] == 0
    finally:
        stream.close()


def test_writer_failure_counts_unwritten_and_drained_bytes_as_discarded(
    tmp_path, monkeypatch
) -> None:
    import gptme.tools.shell_background as bg

    stream = open_private_output_file(tmp_path, "shell-jobs", "lost.live")
    job = BackgroundJob(1, "writer-lost", Mock(returncode=0), 0, log_dir=tmp_path)
    job._stdout_spool = stream
    job.log_path = stream.path
    job._spool_from_reader = True
    job._spool_queue = queue_mod.Queue()
    job._commit_spool_bytes(True, b"before failure\n")
    job._commit_spool_bytes(True, b"drained leftover\n")

    def fail_write(*args):
        raise OSError("simulated disk failure")

    monkeypatch.setattr(job, "_write_spool_payload", fail_write)
    try:
        job._spool_writer_loop()
        job._finalize_spools()
        assert job.receipt_path is not None
        receipt = json.loads(job.receipt_path.read_text())
        lost = len(b"before failure\n") + len(b"drained leftover\n")
        assert receipt["stdout"]["committed_bytes"] == 0
        assert receipt["stdout"]["discarded_bytes"] >= lost
    finally:
        stream.close()
        bg._conversation_spool_bytes.clear()


def test_incremental_read_continues_from_ram_after_persistence_stops(
    tmp_path, monkeypatch
) -> None:
    import gptme.tools.shell_background as bg

    monkeypatch.setattr(bg, "_SPOOL_STREAM_QUOTA", 64)
    process = Mock(returncode=None)
    process.stdout.fileno.return_value = 10
    stream = open_private_output_file(tmp_path, "shell-jobs", "late.live")
    job = BackgroundJob(1, "late-output", process, 0, log_dir=tmp_path)
    job._stdout_spool = stream
    job.log_path = stream.path
    job._spool_from_reader = True
    try:
        job._append_output(10, 10, b"keep-me\n" + b"x" * 200 + b"\n")
        assert not job._spool_persist_stdout
        first_out, _ = job.get_output(incremental=True)
        assert "keep-me" in first_out
        # Exactly one delivery of "keep-me" — committed bytes must not be
        # duplicated by the RAM tail (resume is set after the boundary chunk).
        assert first_out.count("keep-me") == 1
        # The unsaved tail of the boundary chunk (the x's after the quota cut)
        # must be served from RAM — previously, resume pointed past the whole
        # chunk and the tail was silently dropped.
        assert first_out.count("x") >= 185
        # Output after the quota stopped persistence must still be served.
        job._append_output(10, 10, b"BUILD FAILED\n")
        new_out, _ = job.get_output(incremental=True)
        assert new_out == "BUILD FAILED\n"
        again_out, _ = job.get_output(incremental=True)
        assert again_out == ""
        # A trailing partial line must not be replayed while nothing new arrived.
        job._append_output(10, 10, b"partial-no-newline")
        partial_out, _ = job.get_output(incremental=True)
        assert partial_out == "partial-no-newline"
        idle_out, _ = job.get_output(incremental=True)
        assert idle_out == ""
    finally:
        stream.close()
        bg._conversation_spool_bytes.clear()


def test_ram_resume_counts_characters_not_bytes_for_non_ascii(
    tmp_path, monkeypatch
) -> None:
    """A quota cut inside non-ASCII output must resume at the right character."""
    import gptme.tools.shell_background as bg

    monkeypatch.setattr(bg, "_SPOOL_STREAM_QUOTA", 256)
    process = Mock(returncode=None)
    process.stdout.fileno.return_value = 10
    stream = open_private_output_file(tmp_path, "shell-jobs", "utf8.live")
    job = BackgroundJob(1, "utf8-output", process, 0, log_dir=tmp_path)
    job._stdout_spool = stream
    job.log_path = stream.path
    job._spool_from_reader = True
    try:
        # 3-byte characters: bytes committed at the cut exceed characters.
        text = "é" * 200 + "\nFAILURE-LINE\n"
        job._append_output(10, 10, text.encode("utf-8"))
        assert not job._spool_persist_stdout
        resume = job._stdout_ram_resume
        assert resume is not None
        # Resume is a character offset into the decoded stream: it must not
        # pass the committed prefix and must land before the failure line.
        # 256-byte quota / 2-byte chars => at most ~128 characters committed.
        assert resume <= 130
        out, _ = job.get_output(incremental=True)
        assert "FAILURE-LINE" in out
    finally:
        stream.close()
        bg._conversation_spool_bytes.clear()


def test_close_spool_files_waits_for_cursor_reader(tmp_path) -> None:
    """Closing live spool fds is ordered after an in-flight cursor read."""
    process = Mock(returncode=None)
    stream = open_private_output_file(tmp_path, "shell-jobs", "close.live")
    job = BackgroundJob(1, "close-order", process, 0, log_dir=tmp_path)
    job._stdout_spool = stream
    done = threading.Event()

    def close_then_signal() -> None:
        job._close_spool_files()
        done.set()

    with job._cursor_lock:
        t = threading.Thread(target=close_then_signal)
        t.start()
        assert not done.wait(0.2)
        assert not stream._closed
    t.join(timeout=5)
    assert done.is_set()
    assert stream._closed


def test_writer_failure_sets_ram_resume_without_subsequent_output(
    tmp_path, monkeypatch
) -> None:
    """Incremental reads must serve RAM content after a write failure in the
    writer loop even when no further output arrives from the process.

    The writer loop path: the payload is queued and later dequeued by the
    loop, which fails the write.  _append_output set ram_resume only when new
    text arrives *after* the failure, so if the process goes silent the cursor
    was left at None — incremental reads returned empty even though the buffer
    had the content.  The fix sets ram_resume in the loop's OSError handler.
    """
    import gptme.tools.shell_background as bg

    process = Mock(returncode=None)
    process.stdout.fileno.return_value = 10
    stream = open_private_output_file(tmp_path, "shell-jobs", "fail-resume.live")
    job = BackgroundJob(1, "fail-resume", process, 0, log_dir=tmp_path)
    job._stdout_spool = stream
    job.log_path = stream.path
    job._spool_from_reader = True
    job._spool_queue = queue_mod.Queue()
    try:
        # Populate the RAM buffer (as the reader would do) but bypass the
        # synchronous write path by putting the payload directly on the queue.
        with job._buffer_lock:
            job.stdout_buffer.append("hello-lost\n")
        # Place the same content on the writer queue so the loop dequeues it.
        job._spool_queue.put_nowait((stream, True, b"hello-lost\n"))
        # Signal the loop to drain and exit after one item.
        job._spool_queue.put_nowait(None)

        # Make the writer fail when it tries to write the queued payload.
        def fail_write(*args):
            raise OSError("simulated disk failure")

        monkeypatch.setattr(job, "_write_spool_payload", fail_write)
        job._spool_writer_loop()

        # Writer has failed; persistence stopped.
        assert not job._spool_persist_stdout
        # ram_resume must be set even without a subsequent _append_output call.
        assert job._stdout_ram_resume is not None
        # The buffered content must be served via incremental read.
        out, _ = job.get_output(incremental=True)
        assert "hello-lost" in out
    finally:
        stream.close()
        bg._conversation_spool_bytes.clear()


def test_per_conversation_reset_clears_spool_quota(tmp_path, monkeypatch) -> None:
    """reset_background_jobs with all_conversations=False must clear the spool
    quota counter for the given conversation so a re-used id starts fresh."""
    import gptme.tools.shell_background as bg

    conv_id = "conv-reset-test"
    # Seed a non-zero usage for the conversation.
    with bg._conversation_spool_lock:
        bg._conversation_spool_bytes[conv_id] = 10_000
        bg._conversation_spool_seeded.add(conv_id)

    reset_background_jobs(conv_id, all_conversations=False)

    # After per-conversation reset the counter must be gone.
    with bg._conversation_spool_lock:
        assert conv_id not in bg._conversation_spool_bytes
        assert conv_id not in bg._conversation_spool_seeded
