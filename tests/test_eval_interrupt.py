"""Interrupted eval runs keep the results that finished (gptme/gptme#5902)."""

import importlib
from concurrent.futures import CancelledError
from concurrent.futures.process import BrokenProcessPool
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
from click.testing import CliRunner

from gptme.eval import run as eval_run
from gptme.eval.main import main
from gptme.eval.run import EvalInterrupted, run_evals
from gptme.eval.types import CaseResult, EvalResult, EvalSpec, ModelConfig

_eval_main_module = importlib.import_module("gptme.eval.main")


# Another Ctrl-C while ``run_evals`` waits for a leftover worker to stop.
@pytest.mark.parametrize("ctrl_c_while_stopping", [False, True])
@pytest.mark.parametrize(
    ("loop_ctrl_c", "second_ctrl_c", "consumed_before_ctrl_c"),
    [
        (True, False, None),
        # Ctrl-C only lands in the executor's shutdown, outside the handler.
        (False, True, None),
        # A second Ctrl-C lands in the shutdown after the handler already ran.
        (True, True, None),
        # as_completed handed over a BrokenProcessPool future before the interrupt.
        (True, False, "broken"),
        # as_completed handed over a prefetched eval that a worker hit by Ctrl-C
        # skipped, before the parent's own KeyboardInterrupt (gptme/gptme#6809).
        (True, False, "skipped"),
    ],
)
def test_run_evals_interrupt_keeps_finished_results(
    tmp_path,
    loop_ctrl_c,
    second_ctrl_c,
    consumed_before_ctrl_c,
    ctrl_c_while_stopping,
):
    """Ctrl-C mid-run returns the evals that finished (gptme/gptme#5902).

    One eval finished, one was running (its worker got the same SIGINT), one
    was still queued, one failed with a broken pool, one was prefetched and
    skipped after the interrupt. Only the finished one is a result.
    """

    class FakeFuture:
        """``running`` futures cannot be cancelled; on interrupt they finish
        with the worker's KeyboardInterrupt, as ProcessPoolExecutor reports it."""

        def __init__(
            self, result: EvalResult, running: bool, error: Exception | None = None
        ):
            self._result = result
            self._running = running
            self._error = error
            self._cancelled = False

        def cancel(self):
            if self._running or self._error:
                return False
            self._cancelled = True
            return True

        def cancelled(self):
            return self._cancelled

        def done(self):
            return self._cancelled or self._running or self._error is not None

        def exception(self, timeout=None):
            if self._error:
                return self._error
            return KeyboardInterrupt() if self._running else None

        def result(self, timeout=None):
            if self._cancelled:
                raise CancelledError
            if self._error:
                raise self._error
            if self._running:
                raise KeyboardInterrupt
            return self._result

    class FakeExecutor:
        def __init__(self, max_workers, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb):
            if second_ctrl_c:
                raise KeyboardInterrupt
            return False

        def submit(self, fn, test, agent, *args, **kwargs) -> FakeFuture:
            errors: dict[str, Exception] = {
                "broken": BrokenProcessPool("idle worker killed by SIGINT"),
                "skipped": eval_run._SkippedAfterInterrupt(),
            }
            return FakeFuture(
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
                ),
                running=test["name"] == "running",
                error=errors.get(test["name"]),
            )

    def fake_as_completed(futures, timeout):
        yield futures[0]
        if consumed_before_ctrl_c:
            yield futures[[e["name"] for e in evals].index(consumed_before_ctrl_c)]
        if loop_ctrl_c:
            raise KeyboardInterrupt

    evals: list[EvalSpec] = [
        {"name": "fast", "files": {}, "run": "", "prompt": "", "expect": {}},
        {"name": "running", "files": {}, "run": "", "prompt": "", "expect": {}},
        {"name": "queued", "files": {}, "run": "", "prompt": "", "expect": {}},
        {"name": "broken", "files": {}, "run": "", "prompt": "", "expect": {}},
        {"name": "skipped", "files": {}, "run": "", "prompt": "", "expect": {}},
    ]
    model_config = ModelConfig(model="fake/model", tool_format="markdown")
    agent = SimpleNamespace(log_dir=tmp_path, workspace_dir=tmp_path)
    worker = Mock()
    worker.join.side_effect = [KeyboardInterrupt, None]
    worker.is_alive.return_value = False
    leftover = [worker] if ctrl_c_while_stopping else []

    with (
        patch("gptme.eval.run.ProcessPoolExecutor", FakeExecutor),
        patch("gptme.eval.run.as_completed", side_effect=fake_as_completed),
        patch("gptme.eval.run.tqdm", side_effect=lambda iterable, **kwargs: iterable),
        patch("gptme.eval.run.GPTMe", return_value=agent),
        patch("gptme.eval.run.is_claude_code_model", return_value=False),
        patch("gptme.eval.run.load_pass_rate_data", return_value=None),
        patch(
            "gptme.eval.run.apply_gate",
            side_effect=lambda model, eval_name, no_lessons, data: (
                no_lessons,
                "default",
            ),
        ),
        patch("gptme.eval.run.multiprocessing.active_children", return_value=leftover),
        # A bare KeyboardInterrupt would abort pytest instead of failing the test.
        pytest.raises(KeyboardInterrupt) as ei,
    ):
        run_evals(evals=evals, model_configs=[model_config], timeout=1, parallel=2)

    assert isinstance(ei.value, EvalInterrupted)
    results = ei.value.results[model_config]
    assert [(r.name, r.status) for r in results] == [("fast", "success")]


def test_eval_cli_writes_finished_results_on_interrupt():
    """An interrupted run still writes the finished results, then exits 130."""
    partial: dict[ModelConfig, list[EvalResult]] = {
        ModelConfig(model="fake/model", tool_format="markdown"): []
    }
    written: list[object] = []

    def interrupted_run_evals(*args, **kwargs):
        raise EvalInterrupted(partial)

    runner = CliRunner()
    with (
        patch.object(_eval_main_module, "run_evals", side_effect=interrupted_run_evals),
        patch.object(_eval_main_module, "print_model_results", return_value=None),
        patch.object(_eval_main_module, "print_model_results_table", return_value=None),
        patch.object(
            _eval_main_module,
            "write_results",
            side_effect=lambda results, **kwargs: written.append(results),
        ),
    ):
        result = runner.invoke(main, ["hello", "--model", "anthropic"])

    assert result.exit_code == 130, result.output
    assert written == [partial]


def _fake_execute(test, agent, *args, **kwargs):
    return test["name"]


def _submit_to_real_pool(event, n: int):
    """Submit ``n`` evals to a real one-worker pool wired like ``run_evals``."""
    import multiprocessing
    from concurrent.futures import ProcessPoolExecutor

    ctx = multiprocessing.get_context("fork")
    with ProcessPoolExecutor(
        1,
        mp_context=ctx,
        initializer=eval_run._init_worker,
        initargs=(event,),
    ) as ex:
        futures = [
            ex.submit(eval_run._run_eval_worker, {"name": f"e{i}"}, None)
            for i in range(n)
        ]
    return futures


def test_prefetched_evals_do_not_start_after_interrupt():
    """A prefetched eval is RUNNING for the pool, so cancel() cannot stop it;
    it must skip itself once the run is interrupted (gptme/gptme#5902)."""
    import multiprocessing

    if "fork" not in multiprocessing.get_all_start_methods():
        pytest.skip("needs fork to inherit the patched execute")
    event = multiprocessing.get_context("fork").Event()

    with patch.object(eval_run, "execute", _fake_execute):
        ran = _submit_to_real_pool(event, 2)
        assert [f.result() for f in ran] == ["e0", "e1"]

        event.set()
        skipped = _submit_to_real_pool(event, 2)
    assert all(
        isinstance(f.exception(), eval_run._SkippedAfterInterrupt) for f in skipped
    )


def test_worker_hit_by_ctrl_c_stops_the_next_eval():
    """A worker whose own eval gets the SIGINT flags the run as interrupted, so
    the eval it would pick up next skips even before the parent sets the flag."""
    import multiprocessing

    event = multiprocessing.Event()

    def raise_interrupt(*args, **kwargs):
        raise KeyboardInterrupt

    eval_run._init_worker(event)
    try:
        with (
            patch.object(eval_run, "execute", raise_interrupt),
            pytest.raises(KeyboardInterrupt),
        ):
            eval_run._run_eval_worker({"name": "a"}, None)
        assert event.is_set()
        with pytest.raises(eval_run._SkippedAfterInterrupt):
            eval_run._run_eval_worker({"name": "b"}, None)
    finally:
        eval_run._interrupt_event = None


def test_terminated_worker_runs_execute_cleanup(tmp_path):
    """``run_evals`` terminates leftover workers after a second Ctrl-C; SIGTERM
    must unwind ``execute`` so its eval process group is cleaned up."""
    import multiprocessing
    import os
    import signal
    import time
    from concurrent.futures import ProcessPoolExecutor

    if "fork" not in multiprocessing.get_all_start_methods():
        pytest.skip("needs fork to inherit the patched execute")
    started, cleaned = tmp_path / "started", tmp_path / "cleaned"

    def slow_execute(test, agent, *args, **kwargs):
        started.write_text(str(os.getpid()))
        try:
            time.sleep(60)
        finally:
            cleaned.write_text("ok")

    ctx = multiprocessing.get_context("fork")
    event = ctx.Event()
    with (
        patch.object(eval_run, "execute", slow_execute),
        ProcessPoolExecutor(
            1, mp_context=ctx, initializer=eval_run._init_worker, initargs=(event,)
        ) as ex,
    ):
        ex.submit(eval_run._run_eval_worker, {"name": "e"}, None)
        deadline = time.time() + 20
        while not started.exists() and time.time() < deadline:
            time.sleep(0.05)
        assert started.exists()
        os.kill(int(started.read_text()), signal.SIGTERM)
        deadline = time.time() + 20
        while not cleaned.exists() and time.time() < deadline:
            time.sleep(0.05)
    assert cleaned.read_text() == "ok"


def test_repeated_stop_signals_do_not_cut_worker_cleanup_short(tmp_path):
    """More Ctrl-Cs and the parent's SIGTERM land while a worker unwinds the
    first Ctrl-C. Its cleanup must still finish (or eval processes are orphaned)
    and it must then exit, not swallow the SIGTERM and idle in the pool loop."""
    import multiprocessing
    import os
    import signal
    import time

    if "fork" not in multiprocessing.get_all_start_methods():
        pytest.skip("needs fork to inherit the patched execute")
    started, cleaning, cleaned = (
        tmp_path / name for name in ("started", "cleaning", "cleaned")
    )

    def slow_execute(test, agent, *args, **kwargs):
        try:
            started.touch()
            time.sleep(60)
        finally:
            cleaning.touch()
            time.sleep(1)
            cleaned.touch()

    def worker(event):
        eval_run._init_worker(event)
        try:
            eval_run._run_eval_worker({"name": "e"}, None)
        except BaseException:
            pass  # the pool reports the error and waits for the next eval
        time.sleep(60)

    def wait_for(path):
        deadline = time.time() + 20
        while not path.exists() and time.time() < deadline:
            time.sleep(0.02)
        assert path.exists()

    ctx = multiprocessing.get_context("fork")
    with patch.object(eval_run, "execute", slow_execute):
        process = ctx.Process(target=worker, args=(ctx.Event(),))
        process.start()
    assert process.pid is not None
    try:
        wait_for(started)
        os.kill(process.pid, signal.SIGINT)
        wait_for(cleaning)
        os.kill(process.pid, signal.SIGINT)
        time.sleep(0.1)
        os.kill(process.pid, signal.SIGTERM)
        process.join(timeout=20)
        assert cleaned.exists()
        assert process.exitcode == 128 + signal.SIGTERM
    finally:
        process.kill()
        process.join()


def test_ctrl_c_after_unwinding_does_not_cancel_a_pending_sigterm():
    """A SIGINT just after the eval unwound must not skip the SIGTERM exit."""
    import signal

    with (
        patch.object(eval_run, "_in_eval", False),
        patch.object(eval_run, "_terminated", True),
        patch.object(eval_run.os, "_exit", side_effect=SystemExit) as exit_,
        pytest.raises(SystemExit),
    ):
        eval_run._on_worker_sigint(signal.SIGINT, None)
    exit_.assert_called_once_with(128 + signal.SIGTERM)


def test_repeated_ctrl_c_while_unwinding_is_ignored():
    """A second SIGINT during the eval's cleanup must not raise again."""
    import signal

    with (
        patch.object(eval_run, "_in_eval", True),
        patch.object(eval_run, "_unwinding", True),
    ):
        eval_run._on_worker_sigint(signal.SIGINT, None)  # must not raise


def test_init_worker_keeps_sigint_ignored_when_caller_ignored_it():
    """A run started with SIGINT ignored (``nohup``) must stay shielded."""
    import signal

    event = Mock()
    old_int = signal.getsignal(signal.SIGINT)
    old_term = signal.getsignal(signal.SIGTERM)
    try:
        with patch.object(
            eval_run.multiprocessing, "parent_process", return_value=object()
        ):
            signal.signal(signal.SIGINT, signal.SIG_IGN)
            eval_run._init_worker(event)
            assert signal.getsignal(signal.SIGINT) is signal.SIG_IGN
            signal.signal(signal.SIGINT, signal.default_int_handler)
            eval_run._init_worker(event)
            assert signal.getsignal(signal.SIGINT) is eval_run._on_worker_sigint
    finally:
        signal.signal(signal.SIGINT, old_int)
        signal.signal(signal.SIGTERM, old_term)
        eval_run._interrupt_event = None


def test_stop_process_kills_a_worker_that_ignores_terminate():
    process = Mock()
    process.is_alive.return_value = True

    assert eval_run._stop_process(process, grace_period=0) is False

    process.terminate.assert_called_once_with()
    process.kill.assert_called_once_with()
    assert process.join.call_count == 2


def test_ctrl_c_during_submission_keeps_finished_results(tmp_path):
    """Ctrl-C while later evals are still being submitted must not skip
    ``write_results``: workers already finished the first one (gptme/gptme#6815).

    The first eval is submitted and still running when the second ``GPTMe``
    construction (the parent building the next agent) is hit by Ctrl-C; it
    finishes while the executor shuts down, and must still be recorded.
    """
    from concurrent.futures import Future

    class FakeExecutor:
        def __init__(self, max_workers, **kwargs):
            self.pending: list[tuple[Future, EvalResult]] = []

        def __enter__(self):
            return self

        def __exit__(self, *exc_info):
            # Shutdown waits for running work, so it finishes only now.
            for future, result in self.pending:
                future.set_result(result)
            return False

        def submit(self, fn, test, agent, *args, **kwargs) -> Future:
            future: Future = Future()
            future.set_running_or_notify_cancel()
            self.pending.append(
                (
                    future,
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
                    ),
                )
            )
            return future

    evals: list[EvalSpec] = [
        {"name": name, "files": {}, "run": "", "prompt": "", "expect": {}}
        for name in ("done", "interrupted-while-submitting", "never-submitted")
    ]
    model_config = ModelConfig(model="fake/model", tool_format="markdown")
    agent = SimpleNamespace(log_dir=tmp_path, workspace_dir=tmp_path)

    with (
        patch("gptme.eval.run.ProcessPoolExecutor", FakeExecutor),
        patch("gptme.eval.run.tqdm", side_effect=lambda iterable, **kwargs: iterable),
        patch("gptme.eval.run.GPTMe", side_effect=[agent, KeyboardInterrupt]),
        patch("gptme.eval.run.is_claude_code_model", return_value=False),
        patch("gptme.eval.run.load_pass_rate_data", return_value=None),
        patch(
            "gptme.eval.run.apply_gate",
            side_effect=lambda model, eval_name, no_lessons, data: (
                no_lessons,
                "default",
            ),
        ),
        patch("gptme.eval.run.multiprocessing.active_children", return_value=[]),
        pytest.raises(EvalInterrupted) as ei,
    ):
        run_evals(evals=evals, model_configs=[model_config], timeout=1, parallel=2)

    results = ei.value.results[model_config]
    assert [(r.name, r.status) for r in results] == [("done", "success")]


def test_skip_is_raised_before_execute_runs():
    """``_SkippedAfterInterrupt`` is the worker's first statement, so a row it
    produced never had a started eval; a failure inside ``execute`` is not one."""
    import multiprocessing

    event = multiprocessing.Event()
    started: list[str] = []

    def failing_execute(test, *args, **kwargs):
        started.append(test["name"])
        raise RuntimeError("eval blew up mid-run")

    eval_run._init_worker(event)
    try:
        event.set()
        with patch.object(eval_run, "execute", failing_execute):
            with pytest.raises(eval_run._SkippedAfterInterrupt):
                eval_run._run_eval_worker({"name": "skipped"}, None)
            assert started == []

            event.clear()
            with pytest.raises(RuntimeError):
                eval_run._run_eval_worker({"name": "ran"}, None)
            assert started == ["ran"]
    finally:
        eval_run._interrupt_event = None
