"""Log forwarding from eval workers: delivery, sweep safety and logger levels."""

import logging
import logging.handlers
import signal
import threading
import time
from concurrent.futures import Future
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from gptme.eval.run import EvalInterrupted, run_evals
from gptme.eval.types import CaseResult, EvalResult, EvalSpec, ModelConfig


class _RecordSink(logging.Handler):
    def __init__(self) -> None:
        super().__init__(logging.NOTSET)
        self.records: list[logging.LogRecord] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.records.append(record)


def _forwarded_records_from_pool_worker(start_method: str, *, forward: bool):
    """Log from a real pool worker; return the records the parent handler saw."""
    import multiprocessing
    from concurrent.futures import ProcessPoolExecutor

    from gptme.eval.main import _forward_worker_logs
    from gptme.eval.run import _configure_worker_logging

    root = logging.getLogger()
    sink = _RecordSink()
    saved_handlers, saved_level = root.handlers[:], root.level
    root.handlers[:] = [sink]
    root.setLevel(logging.INFO)
    try:
        with _forward_worker_logs() as log_forwarding:
            assert log_forwarding is not None
            context = multiprocessing.get_context(start_method)
            with ProcessPoolExecutor(
                1,
                mp_context=context,
                initializer=_configure_worker_logging,
                initargs=(False, log_forwarding if forward else None),
            ) as executor:
                # Logger.warning pickles by logger name; a single worker keeps
                # the initializer and the log call in the same process.
                worker_logger = logging.getLogger("gptme.eval.worker-probe")
                executor.submit(
                    worker_logger.warning, "worker-record: %s", "ünï-ع"
                ).result(60)
    finally:
        root.handlers[:] = saved_handlers
        root.setLevel(saved_level)
    return [r for r in sink.records if r.name == "gptme.eval.worker-probe"]


@pytest.mark.slow
@pytest.mark.parametrize("start_method", ["spawn", "forkserver", "fork"])
def test_eval_worker_logs_reach_parent_handlers(start_method):
    """Records from a pool worker reach the parent's handlers under any start method.

    Windows (and macOS) default to spawn, where a fresh worker has none of the
    parent's handlers and ``multiprocessing_logging`` could not forward its
    records; with fork the worker would also emit through inherited copies.
    """
    import multiprocessing

    if start_method not in multiprocessing.get_all_start_methods():
        pytest.skip(f"{start_method} is unavailable")
    records = _forwarded_records_from_pool_worker(start_method, forward=True)
    assert [r.getMessage() for r in records] == ["worker-record: ünï-ع"]
    assert records[0].levelno == logging.WARNING
    assert records[0].processName != "MainProcess"


@pytest.mark.slow
def test_eval_worker_logs_lost_without_forwarding_under_spawn():
    """Control for the test above: without forwarding a spawn worker's record is lost."""
    import multiprocessing

    if "spawn" not in multiprocessing.get_all_start_methods():
        pytest.skip("spawn is unavailable")
    assert _forwarded_records_from_pool_worker("spawn", forward=False) == []


def test_run_evals_inside_log_forwarding_keeps_manager_alive(tmp_path):
    """The end-of-run process sweep must not kill the log-forwarding SyncManager.

    Reproduced stdlib-side: ``SyncManager`` is a multiprocessing child, so
    ``active_children()`` + ``terminate()`` killed it and ``listener.stop()``
    then raised ConnectionRefusedError before ``write_results()`` could run.
    Only the worker pool is faked; the manager and the sweep are real.
    """
    from gptme.eval.main import _forward_worker_logs

    class InlineExecutor:
        def __init__(self, max_workers, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb):
            return False

        def submit(self, fn, test, agent, *args, **kwargs):
            future: Future = Future()
            future.set_result(
                EvalResult(
                    name=test["name"],
                    status="success",
                    results=[CaseResult(name="ok", passed=True, duration=0.0)],
                    timings={"gen": 0.0, "run": 0.0, "eval": 0.0},
                    gen_stdout="",
                    gen_stderr="",
                    run_stdout="",
                    run_stderr="",
                    log_dir=agent.log_dir,
                    workspace_dir=agent.workspace_dir,
                )
            )
            return future

    def fake_agent(*args, **kwargs):
        log_dir = tmp_path / "log"
        workspace_dir = tmp_path / "workspace"
        log_dir.mkdir(exist_ok=True)
        workspace_dir.mkdir(exist_ok=True)
        return SimpleNamespace(log_dir=log_dir, workspace_dir=workspace_dir)

    evals: list[EvalSpec] = [
        {"name": "first", "files": {}, "run": "", "prompt": "", "expect": {}}
    ]
    model_config = ModelConfig(model="fake/model", tool_format="markdown")

    root = logging.getLogger()
    saved_handlers = root.handlers[:]
    root.handlers[:] = [_RecordSink()]
    try:
        with (
            patch("gptme.eval.run.ProcessPoolExecutor", InlineExecutor),
            patch(
                "gptme.eval.run.tqdm", side_effect=lambda iterable, **kwargs: iterable
            ),
            patch("gptme.eval.run.GPTMe", side_effect=fake_agent),
            patch("gptme.eval.run.is_claude_code_model", return_value=False),
            patch("gptme.eval.run.load_pass_rate_data", return_value=None),
            patch(
                "gptme.eval.run.apply_gate",
                side_effect=lambda model, eval_name, no_lessons, data: (
                    no_lessons,
                    "default",
                ),
            ),
            _forward_worker_logs() as log_forwarding,
        ):
            results = run_evals(
                evals=evals,
                model_configs=[model_config],
                timeout=5,
                parallel=1,
                log_forwarding=log_forwarding,
            )
            # the manager must still answer after the sweep
            assert log_forwarding is not None
            log_forwarding.queue.qsize()
    finally:
        root.handlers[:] = saved_handlers

    assert [r.status for r in results[model_config]] == ["success"]


def test_forwarded_worker_keeps_parent_logger_levels():
    """httpx=WARNING set by configure_logging() must hold in spawn/forkserver workers.

    The forwarding branch of ``_configure_worker_logging`` returns before
    ``configure_logging()``, so a fresh worker would send httpx INFO records.
    """
    from gptme.eval.main import _forward_worker_logs
    from gptme.eval.run import _configure_worker_logging

    root = logging.getLogger()
    httpx_logger = logging.getLogger("httpx")
    saved = (root.handlers[:], root.level, httpx_logger.level)
    root.handlers[:] = [_RecordSink()]
    httpx_logger.setLevel(logging.WARNING)
    try:
        with _forward_worker_logs() as log_forwarding:
            assert log_forwarding is not None
            assert log_forwarding.logger_levels["httpx"] == logging.WARNING
            # simulate a fresh worker: httpx level unset
            httpx_logger.setLevel(logging.NOTSET)
            _configure_worker_logging(False, log_forwarding)
            assert httpx_logger.level == logging.WARNING
    finally:
        root.handlers[:] = saved[0]
        root.setLevel(saved[1])
        httpx_logger.setLevel(saved[2])


def test_dead_manager_does_not_discard_interrupted_results():
    """Closing log forwarding must let ``EvalInterrupted`` and its results through."""
    import multiprocessing

    from gptme.eval.main import _forward_worker_logs

    root = logging.getLogger()
    saved_handlers = root.handlers[:]
    root.handlers[:] = [_RecordSink()]
    before = set(multiprocessing.active_children())
    interrupted = EvalInterrupted({})
    try:
        with pytest.raises(EvalInterrupted) as exc_info, _forward_worker_logs():
            for process in set(multiprocessing.active_children()) - before:
                process.kill()
                process.join()
            raise interrupted
    finally:
        root.handlers[:] = saved_handlers
    assert exc_info.value is interrupted


@pytest.mark.skipif(
    not hasattr(signal, "pthread_kill"), reason="needs signal.pthread_kill"
)
def test_repeated_ctrl_c_while_closing_loses_neither_results_nor_logs():
    """Ctrl-C while the last record is being handled: cleanup still finishes."""
    import multiprocessing

    from gptme.eval.main import _forward_worker_logs

    real_stop = logging.handlers.QueueListener.stop
    handling, stopping, release = (threading.Event() for _ in range(3))

    class SlowSink(_RecordSink):
        def emit(self, record):
            handling.set()
            release.wait(10)
            super().emit(record)

    def stop(self):
        stopping.set()
        real_stop(self)

    main = threading.main_thread().ident
    assert main is not None

    def press_ctrl_c():
        # The record is still being handled, so the stop can't be over yet.
        if handling.wait(10) and stopping.wait(10):
            for _ in range(5):
                time.sleep(0.05)
                signal.pthread_kill(main, signal.SIGINT)
            time.sleep(0.05)
        release.set()

    root = logging.getLogger()
    saved_handlers = root.handlers[:]
    sink = SlowSink()
    root.handlers[:] = [sink]
    saved_sigint = signal.signal(signal.SIGINT, signal.default_int_handler)
    before = set(multiprocessing.active_children())
    interrupted = EvalInterrupted({})
    presser = threading.Thread(target=press_ctrl_c)
    try:
        with (
            patch.object(logging.handlers.QueueListener, "stop", stop),
            pytest.raises(KeyboardInterrupt) as exc_info,
            _forward_worker_logs() as forwarding,
        ):
            assert forwarding is not None
            record = {"msg": "last", "levelno": logging.WARNING}
            forwarding.queue.put(logging.makeLogRecord(record))
            presser.start()
            raise interrupted
        # A late Ctrl-C must not abort the test run itself.
        handler = signal.signal(signal.SIGINT, signal.SIG_IGN)
        # Read these before the cleanup could finish in the background.
        messages = [record.getMessage() for record in sink.records]
        children = set(multiprocessing.active_children()) - before
    finally:
        release.set()
        if presser.ident is not None:  # started
            presser.join()
        signal.signal(signal.SIGINT, saved_sigint)
        root.handlers[:] = saved_handlers
    assert exc_info.value is interrupted
    assert messages == ["last"]
    assert children == set()
    assert handler is signal.default_int_handler


@pytest.mark.parametrize(
    "broken",
    [
        "multiprocessing.managers.SyncManager.Queue",
        "logging.handlers.QueueListener.start",
    ],
)
def test_failed_setup_leaves_no_manager_process(broken):
    import multiprocessing

    from gptme.eval.main import _forward_worker_logs

    root = logging.getLogger()
    saved_handlers = root.handlers[:]
    root.handlers[:] = [_RecordSink()]
    before = set(multiprocessing.active_children())
    try:
        # ``exc_info`` holds the traceback, so the manager can't be collected
        # (which would also end its process) before the check.
        with (
            patch(broken, side_effect=OSError("no")),
            pytest.raises(OSError, match="no") as exc_info,
            _forward_worker_logs(),
        ):
            pass
        left = set(multiprocessing.active_children()) - before
        del exc_info
        assert left == set()
    finally:
        root.handlers[:] = saved_handlers
