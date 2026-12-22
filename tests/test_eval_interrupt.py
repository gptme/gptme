"""Interrupted eval runs keep the results that finished (gptme/gptme#5902)."""

import importlib
from concurrent.futures import CancelledError
from types import SimpleNamespace
from unittest.mock import patch

import pytest
from click.testing import CliRunner

from gptme.eval.main import main
from gptme.eval.run import EvalInterrupted, run_evals
from gptme.eval.types import CaseResult, EvalResult, EvalSpec, ModelConfig

_eval_main_module = importlib.import_module("gptme.eval.main")


def test_run_evals_interrupt_keeps_finished_results(tmp_path):
    """Ctrl-C mid-run returns the evals that finished (gptme/gptme#5902).

    One eval finished, one was running (its worker got the same SIGINT), one
    was still queued. Only the finished one is a result.
    """

    class FakeFuture:
        """``running`` futures cannot be cancelled; on interrupt they finish
        with the worker's KeyboardInterrupt, as ProcessPoolExecutor reports it."""

        def __init__(self, result: EvalResult, running: bool):
            self._result = result
            self._running = running
            self._cancelled = False

        def cancel(self):
            if self._running:
                return False
            self._cancelled = True
            return True

        def cancelled(self):
            return self._cancelled

        def done(self):
            return self._cancelled or self._running

        def exception(self, timeout=None):
            return KeyboardInterrupt() if self._running else None

        def result(self, timeout=None):
            if self._cancelled:
                raise CancelledError
            if self._running:
                raise KeyboardInterrupt
            return self._result

    class FakeExecutor:
        def __init__(self, max_workers):
            pass

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb):
            return False

        def submit(self, fn, test, agent, *args, **kwargs) -> FakeFuture:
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
            )

    def fake_as_completed(futures, timeout):
        yield futures[0]
        raise KeyboardInterrupt

    evals: list[EvalSpec] = [
        {"name": "fast", "files": {}, "run": "", "prompt": "", "expect": {}},
        {"name": "running", "files": {}, "run": "", "prompt": "", "expect": {}},
        {"name": "queued", "files": {}, "run": "", "prompt": "", "expect": {}},
    ]
    model_config = ModelConfig(model="fake/model", tool_format="markdown")
    agent = SimpleNamespace(log_dir=tmp_path, workspace_dir=tmp_path)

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
        patch("gptme.eval.run.multiprocessing.active_children", return_value=[]),
        pytest.raises(EvalInterrupted) as ei,
    ):
        run_evals(evals=evals, model_configs=[model_config], timeout=1, parallel=2)

    assert isinstance(ei.value, KeyboardInterrupt)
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
