"""Log forwarding from eval workers: sweep safety and logger levels."""

import logging
from concurrent.futures import Future
from types import SimpleNamespace
from unittest.mock import patch

from gptme.eval.run import run_evals
from gptme.eval.types import CaseResult, EvalResult, EvalSpec, ModelConfig


class _RecordSink(logging.Handler):
    def emit(self, record: logging.LogRecord) -> None:
        pass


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
