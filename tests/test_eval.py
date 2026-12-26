import csv
import importlib
import json
import logging
import os
import signal
import subprocess
import sys
from concurrent.futures import CancelledError, TimeoutError
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, cast
from unittest.mock import patch

import pytest
from click.testing import CliRunner

from gptme.config import get_config
from gptme.eval import execute, tests
from gptme.eval.agents import Agent, GPTMe
from gptme.eval.cost import CostSummary
from gptme.eval.main import main, resolve_eval_names, results_to_json
from gptme.eval.run import (
    LogForwarding,
    ProcessError,
    SyncedDict,
    _write_result_unless_success,
    act_process,
    run_evals,
)
from gptme.eval.suites import suites, tests_map
from gptme.eval.types import CaseResult, EvalResult, ModelConfig, Status
from gptme.message import Message

# importlib.import_module returns the actual module object from sys.modules,
# not the 'main' Click-command attribute exposed via gptme/eval/__init__.py.
# 'import gptme.eval.main as x' would also get the Click command via IMPORT_FROM.
_eval_main_module = importlib.import_module("gptme.eval.main")

if TYPE_CHECKING:
    from gptme.eval.types import EvalSpec


def test_no_duplicate_test_names():
    """Ensure all eval test names are unique across suites.

    Note: gptme.eval.suites raises ValueError at import time if a duplicate
    exists, so if this module imports successfully the runtime guard has already
    passed. This test is retained as explicit documentation and a structural
    fallback in case the runtime guard is ever removed.

    Duplicate names cause silent shadowing in tests_map (dict comprehension).
    See: cce683d25 which fixed a 'write-tests' name collision.
    """
    seen: dict[str, str] = {}
    for suite_name, suite_tests in suites.items():
        for test in suite_tests:
            name = test["name"]
            assert name not in seen, (
                f"Duplicate test name '{name}' in suite '{suite_name}' "
                f"(already in '{seen[name]}')"
            )
            seen[name] = suite_name

    # Verify tests_map has all tests (no shadowing occurred)
    total_tests = sum(len(t) for t in suites.values())
    assert len(tests_map) == total_tests, (
        f"tests_map has {len(tests_map)} entries but {total_tests} tests exist "
        f"— some names are duplicated and being shadowed"
    )


def test_suite_autodiscovery():
    """Verify auto-discovery finds all practical suites and preserves ordering."""
    # All practical suites should be discovered
    practical_suites = [name for name in suites if name.startswith("practical")]
    assert len(practical_suites) >= 19, (
        f"Expected at least 19 practical suites, got {len(practical_suites)}: {practical_suites}"
    )

    # Verify numeric ordering across all discovered practical suites
    expected_practical = ["practical"] + [
        f"practical{i}" for i in range(2, len(practical_suites) + 1)
    ]
    assert practical_suites == expected_practical, (
        f"Practical suites not in expected order.\n"
        f"  Expected: {expected_practical}\n"
        f"  Got:      {practical_suites}"
    )

    # Core suites should always be present
    for core_suite in ("basic", "init_projects", "browser"):
        assert core_suite in suites, f"Core suite '{core_suite}' missing"

    # Every suite should have at least one test
    for name, suite_tests in suites.items():
        assert len(suite_tests) > 0, f"Suite '{name}' has no tests"

    # Verify total test count matches flattened list
    total_from_suites = sum(len(t) for t in suites.values())
    assert len(tests) == total_from_suites, (
        f"Flattened tests ({len(tests)}) != sum of suites ({total_from_suites})"
    )


def test_suite_aliases():
    """Test that 'all' and 'all-practical' aliases expand to correct test sets via resolve_eval_names."""
    all_resolved = resolve_eval_names(["all"])
    practical_resolved = resolve_eval_names(["all-practical"])

    # 'all' should include every test exactly once
    assert len(all_resolved) == len(tests)
    assert len(all_resolved) == len({t["name"] for t in all_resolved}), (
        "duplicates in 'all'"
    )

    # 'all-practical' should include only practical tests
    assert len(practical_resolved) > 0
    for t in practical_resolved:
        assert t in all_resolved, f"{t['name']} in all-practical but not in all"

    # practical tests should be a strict subset of all tests
    assert len(practical_resolved) < len(all_resolved)

    # unknown alias should raise
    import pytest as _pytest

    with _pytest.raises(ValueError, match="not found"):
        resolve_eval_names(["nonexistent-alias"])


def test_alias_deduplication():
    """Test that combining alias + explicit suite doesn't run tests twice."""
    # 'practical' is the first practical suite; combining with 'all-practical' would add it twice
    # without deduplication
    deduped = resolve_eval_names(["all-practical", "practical"])

    names = [t["name"] for t in deduped]
    assert len(names) == len(set(names)), "duplicates remain after dedup"

    # Result should equal all-practical alone (explicit 'practical' adds nothing new)
    all_practical = resolve_eval_names(["all-practical"])
    assert len(deduped) == len(all_practical)


def test_list_tests():
    """Test that --list prints available suites and tests."""
    runner = CliRunner()
    result = runner.invoke(main, ["--list"])
    assert result.exit_code == 0
    assert "Available eval suites:" in result.output
    assert "basic" in result.output
    assert "hello *" in result.output
    assert "Total:" in result.output
    assert "Default suite:" in result.output
    assert "all-practical" in result.output


def test_list_tests_json():
    """Test that --list --json outputs valid JSON with suite info."""
    runner = CliRunner()
    result = runner.invoke(main, ["--list", "--json"])
    assert result.exit_code == 0
    data = json.loads(result.output)
    assert "suites" in data
    assert "total_tests" in data
    assert "default_suite" in data
    assert len(data["suites"]) > 0
    # Check suite structure
    suite = data["suites"][0]
    assert "name" in suite
    assert "tests" in suite
    assert len(suite["tests"]) > 0
    # Check test structure
    test = suite["tests"][0]
    assert "name" in test
    assert "default" in test


def test_results_to_json():
    """Test that results_to_json produces valid, well-structured output."""
    config = ModelConfig(model="test-model", tool_format="markdown")
    results = [
        EvalResult(
            name="test-hello",
            status="success",
            results=[
                CaseResult(name="check_output", passed=True, duration=1.5),
                CaseResult(name="check_file", passed=False, duration=0.3),
            ],
            timings={"gen": 5.0, "run": 1.0, "eval": 0.5},
            gen_stdout="output",
            gen_stderr="",
            run_stdout="result",
            run_stderr="",
            log_dir=Path("/tmp/log"),
            workspace_dir=Path("/tmp/ws"),
        ),
    ]
    data = results_to_json({config: results}, commit_hash="abc123")

    assert data["commit"] == "abc123"
    assert "timestamp" in data
    assert len(data["models"]) == 1

    model_data = data["models"][0]
    assert model_data["model"] == "test-model"
    assert model_data["tool_format"] == "markdown"
    assert model_data["total"] == 1
    assert model_data["passed"] == 0  # not all cases passed
    assert model_data["pass_rate"] == 0.0

    result_data = model_data["results"][0]
    assert result_data["name"] == "test-hello"
    assert result_data["status"] == "success"
    assert result_data["passed"] is False  # one case failed
    assert len(result_data["cases"]) == 2
    assert result_data["cases"][0]["passed"] is True
    assert result_data["timings"]["gen"] == 5.0

    # Verify JSON-serializable
    json_str = json.dumps(data)
    assert json.loads(json_str) == data


def test_eval_result_token_fields_defaults():
    """EvalResult has zero-default token fields and tokens_total property."""
    result = EvalResult(
        name="hello",
        status="success",
        results=[],
        timings={"gen": 1.0, "run": 0.5, "eval": 0.1},
        gen_stdout="",
        gen_stderr="",
        run_stdout="",
        run_stderr="",
        log_dir=Path("/tmp/log"),
        workspace_dir=Path("/tmp/ws"),
    )
    assert result.tokens_input == 0
    assert result.tokens_output == 0
    assert result.tokens_total == 0
    assert result.cost_usd is None
    assert result.cache_read_tokens == 0
    assert result.cache_creation_tokens == 0
    assert result.cache_hit_rate == 0.0
    assert result.num_steps == 0
    # cost_usd must always appear in JSON output so consumers can rely on the field
    d = result.to_dict()
    assert "cost_usd" in d
    assert d["cost_usd"] is None
    assert d["cache_read_tokens"] == 0
    assert d["cache_creation_tokens"] == 0
    assert d["cache_hit_rate"] == 0.0
    assert d["num_steps"] == 0


def test_eval_result_token_fields_populated():
    """EvalResult exposes token counts, caching, and num_steps in to_dict."""
    result = EvalResult(
        name="hello",
        status="success",
        results=[CaseResult(name="ok", passed=True, duration=0.1)],
        timings={"gen": 2.0, "run": 0.5, "eval": 0.1},
        gen_stdout="",
        gen_stderr="",
        run_stdout="",
        run_stderr="",
        log_dir=Path("/tmp/log"),
        workspace_dir=Path("/tmp/ws"),
        tokens_input=1500,
        tokens_output=300,
        cost_usd=0.012,
        cache_read_tokens=800,
        cache_creation_tokens=200,
        cache_hit_rate=0.53,
        num_steps=4,
    )
    assert result.tokens_input == 1500
    assert result.tokens_output == 300
    assert result.tokens_total == 1800
    assert result.cost_usd == 0.012
    assert result.cache_read_tokens == 800
    assert result.cache_creation_tokens == 200
    assert result.cache_hit_rate == 0.53
    assert result.num_steps == 4

    d = result.to_dict()
    assert d["tokens_input"] == 1500
    assert d["tokens_output"] == 300
    assert d["tokens_total"] == 1800
    assert d["cost_usd"] == 0.012
    assert d["cache_read_tokens"] == 800
    assert d["cache_creation_tokens"] == 200
    assert d["cache_hit_rate"] == 0.53
    assert d["num_steps"] == 4

    # Verify JSON-serializable
    assert json.loads(json.dumps(d)) == d


def test_eval_result_token_fields_in_json_output():
    """results_to_json includes top-level token metrics per result."""
    config = ModelConfig(model="test-model", tool_format="tool")
    results = [
        EvalResult(
            name="task-1",
            status="success",
            results=[CaseResult(name="ok", passed=True, duration=0.1)],
            timings={"gen": 3.0, "run": 0.5, "eval": 0.1},
            gen_stdout="",
            gen_stderr="",
            run_stdout="",
            run_stderr="",
            log_dir=Path("/tmp/log"),
            workspace_dir=Path("/tmp/ws"),
            tokens_input=2000,
            tokens_output=500,
            cost_usd=0.025,
        ),
    ]
    data = results_to_json({config: results})
    result_data = data["models"][0]["results"][0]
    assert result_data["tokens_input"] == 2000
    assert result_data["tokens_output"] == 500
    assert result_data["tokens_total"] == 2500
    assert result_data["cost_usd"] == 0.025


def test_results_to_json_all_passing():
    """Test pass rate calculation when all cases pass."""
    config = ModelConfig(model="good-model", tool_format="tool")
    results = [
        EvalResult(
            name="test-1",
            status="success",
            results=[CaseResult(name="c1", passed=True, duration=1.0)],
            timings={"gen": 1.0, "run": 0.5, "eval": 0.1},
            gen_stdout="",
            gen_stderr="",
            run_stdout="",
            run_stderr="",
            log_dir=Path("/tmp/log"),
            workspace_dir=Path("/tmp/ws"),
        ),
        EvalResult(
            name="test-2",
            status="success",
            results=[CaseResult(name="c1", passed=True, duration=1.0)],
            timings={"gen": 1.0, "run": 0.5, "eval": 0.1},
            gen_stdout="",
            gen_stderr="",
            run_stdout="",
            run_stderr="",
            log_dir=Path("/tmp/log"),
            workspace_dir=Path("/tmp/ws"),
        ),
    ]
    data = results_to_json({config: results})
    assert data["models"][0]["pass_rate"] == 1.0
    assert data["models"][0]["passed"] == 2
    assert data["models"][0]["total"] == 2


def test_results_to_json_tokens_per_task_aggregate():
    """Model summary includes mean tokens_per_task for harness comparison."""
    config = ModelConfig(model="efficient-model", tool_format="tool")
    results = [
        EvalResult(
            name="task-a",
            status="success",
            results=[CaseResult(name="ok", passed=True, duration=0.1)],
            timings={"gen": 1.0, "run": 0.5, "eval": 0.1},
            gen_stdout="",
            gen_stderr="",
            run_stdout="",
            run_stderr="",
            log_dir=Path("/tmp/log"),
            workspace_dir=Path("/tmp/ws"),
            tokens_input=1000,
            tokens_output=200,
            cost_usd=0.01,
        ),
        EvalResult(
            name="task-b",
            status="success",
            results=[CaseResult(name="ok", passed=True, duration=0.1)],
            timings={"gen": 1.0, "run": 0.5, "eval": 0.1},
            gen_stdout="",
            gen_stderr="",
            run_stdout="",
            run_stderr="",
            log_dir=Path("/tmp/log"),
            workspace_dir=Path("/tmp/ws"),
            tokens_input=3000,
            tokens_output=600,
            cost_usd=0.03,
        ),
    ]
    data = results_to_json({config: results})
    model_data = data["models"][0]
    assert model_data["tokens_per_task"] == 2400.0
    assert model_data["tokens_input_per_task"] == 2000.0
    assert model_data["tokens_output_per_task"] == 400.0
    assert model_data["total_tokens"] == 4800
    assert model_data["total_cost_usd"] == 0.04


@pytest.mark.slow
def test_eval_module_loading(tmp_path):
    """Test that --eval-module loads and registers tests from an external module."""
    # Write a minimal eval module with a tests list
    module_file = tmp_path / "my_feature_eval.py"
    module_file.write_text(
        """\
def check_file_exists(ctx):
    return "main.py" in ctx.files

FEATURE = "my-feature"
PROMPT = "Create a main.py file."
CHECKS = [check_file_exists]
tests = [
    {
        "name": FEATURE or "spec-kit-eval",
        "files": {},
        "run": "python main.py",
        "prompt": PROMPT,
        "expect": {fn.__name__: fn for fn in CHECKS},
    }
]
"""
    )

    captured_evals: list = []

    def fake_run_evals(evals, *args, **kwargs):
        captured_evals.extend(evals)
        return {}

    runner = CliRunner()
    saved_path = list(sys.path)
    # The CLI starts a multiprocessing Manager for worker log forwarding; import
    # its stdlib modules first so the cleanup below does not evict them (a later
    # re-import creates duplicate classes that cannot be pickled).
    import multiprocessing.managers  # noqa: F401

    modules_before = frozenset(sys.modules)
    try:
        with (
            # Use patch.object to avoid mock._importer resolving "gptme.eval.main"
            # via getattr(gptme.eval, "main") which returns the Click command instead
            # of the submodule (gptme/eval/__init__.py overrides the attribute).
            patch.object(_eval_main_module, "run_evals", side_effect=fake_run_evals),
            runner.isolated_filesystem(),
        ):
            result = runner.invoke(
                main,
                ["--eval-module", str(module_file), "--model", "anthropic"],
                catch_exceptions=False,
            )
    finally:
        # Restore global state mutated by the module loader (sys.path / sys.modules).
        # Only remove newly added modules — clearing all of sys.modules is too
        # aggressive and can corrupt pytest's import state in xdist workers.
        sys.path[:] = saved_path
        for key in list(sys.modules):
            if key not in modules_before:
                del sys.modules[key]
    # Module loaded without error and the test was passed to run_evals
    assert result.exit_code == 0, f"Unexpected exit: {result.output}"
    assert len(captured_evals) == 1, f"Expected 1 eval, got {captured_evals}"
    assert captured_evals[0]["name"] == "my-feature"
    # Key: should NOT fail with "module must define a 'tests' list"
    assert "must define a 'tests' list" not in (result.output or "")


def test_eval_cli_user_context_flag_propagation():
    """CLI should default to isolated evals and allow explicit opt-in."""
    captured: list[bool] = []

    def fake_run_evals(evals, *args, **kwargs):
        captured.append(kwargs["include_user_context"])
        return {}

    runner = CliRunner()
    with (
        patch.object(_eval_main_module, "run_evals", side_effect=fake_run_evals),
        patch.object(_eval_main_module, "print_model_results", return_value=None),
        patch.object(_eval_main_module, "print_model_results_table", return_value=None),
        patch.object(_eval_main_module, "write_results", return_value=None),
    ):
        result = runner.invoke(main, ["hello", "--model", "anthropic"])
        assert result.exit_code == 0, result.output
        assert captured == [False]

        captured.clear()
        result = runner.invoke(
            main, ["hello", "--model", "anthropic", "--user-context"]
        )
        assert result.exit_code == 0, result.output
        assert captured == [True]


def test_eval_cli_leaves_root_log_handlers_untouched():
    """Forwarding worker logs must not swap or wrap the parent's root handlers.

    The previous ``multiprocessing_logging`` wrappers replaced them and cleared
    ``exc_info`` on every later record, which broke unrelated caplog-based
    tests running in the same pytest worker.
    """
    root = logging.getLogger()
    seen_during_run: list[tuple[list[logging.Handler], LogForwarding | None]] = []

    def fake_run_evals(evals, *args, **kwargs):
        seen_during_run.append((list(root.handlers), kwargs["log_forwarding"]))
        return {}

    handlers_before = list(root.handlers)
    runner = CliRunner()
    with (
        patch.object(_eval_main_module, "run_evals", side_effect=fake_run_evals),
        patch.object(_eval_main_module, "print_model_results", return_value=None),
        patch.object(_eval_main_module, "print_model_results_table", return_value=None),
        patch.object(_eval_main_module, "write_results", return_value=None),
    ):
        result = runner.invoke(main, ["hello", "--model", "anthropic"])
    assert result.exit_code == 0, result.output
    assert len(seen_during_run) == 1
    handlers_during, log_forwarding = seen_during_run[0]
    assert handlers_during == handlers_before
    assert log_forwarding is not None
    assert root.handlers == handlers_before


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


def test_eval_agent_passes_user_context_flag(monkeypatch, tmp_path):
    """GPTMe eval agent should opt out by default and allow explicit opt-in."""
    captured: list[bool] = []

    monkeypatch.setattr("gptme.eval.agents.get_logs_dir", lambda: tmp_path)
    monkeypatch.setattr(
        "gptme.eval.agents.generate_conversation_id",
        lambda prefix, _log_dir: prefix,
    )
    monkeypatch.setattr(
        "gptme.eval.agents.prepare_execution_environment",
        lambda workspace, tools: (None, []),
    )

    def fake_get_prompt(*args, **kwargs):
        captured.append(kwargs["include_user_context"])
        return [Message("system", "base prompt")]

    monkeypatch.setattr("gptme.eval.agents.get_prompt", fake_get_prompt)
    monkeypatch.setattr("gptme.eval.agents.gptme_chat", lambda *args, **kwargs: None)

    GPTMe(model="test-model", tool_format="markdown").act(None, "hello")
    GPTMe(
        model="test-model",
        tool_format="markdown",
        include_user_context=True,
    ).act(None, "hello")

    assert captured == [False, True]


def test_eval_agent_attaches_fixture_files(monkeypatch, tmp_path):
    """GPTMe eval agent should attach workspace fixtures to the user prompt."""
    captured_messages: list[Message] = []

    monkeypatch.setattr("gptme.eval.agents.get_logs_dir", lambda: tmp_path)
    monkeypatch.setattr(
        "gptme.eval.agents.generate_conversation_id",
        lambda prefix, _log_dir: prefix,
    )
    monkeypatch.setattr(
        "gptme.eval.agents.prepare_execution_environment",
        lambda workspace, tools: (None, []),
    )
    monkeypatch.setattr(
        "gptme.eval.agents.get_prompt",
        lambda *args, **kwargs: [Message("system", "base prompt")],
    )

    def fake_chat(messages, *args, **kwargs):
        captured_messages.extend(messages)

    monkeypatch.setattr("gptme.eval.agents.gptme_chat", fake_chat)

    agent = GPTMe(model="test-model", tool_format="markdown")
    agent.act({"stats.py": "x = 1\n", "test_stats.py": "assert True\n"}, "fix bug")

    assert len(captured_messages) == 1
    msg = captured_messages[0]
    assert msg.content == "fix bug"
    fixture_paths = [f for f in msg.files if isinstance(f, Path)]
    assert len(fixture_paths) == 2
    assert {p.name for p in fixture_paths} == {"stats.py", "test_stats.py"}
    assert all(p.parent == agent.workspace_dir for p in fixture_paths)
    assert all(p.exists() for p in fixture_paths)


def _detect_model():
    # detect which model is configured (manual since init() hasn't run in tests)
    config = get_config()
    if model := config.get_env("MODEL"):
        return model
    if config.get_env("OPENAI_API_KEY"):
        return "openai"
    if config.get_env("ANTHROPIC_API_KEY"):
        return "anthropic"
    pytest.skip("No API key found for OpenAI or Anthropic")


@pytest.mark.slow
@pytest.mark.requires_api
@pytest.mark.skipif(
    "glm" in os.getenv("MODEL", "").lower(),
    reason="GLM models don't reliably call the complete tool",
)
def test_eval_cli():
    model = _detect_model()
    runner = CliRunner()
    test_set = ["hello"]
    result = runner.invoke(
        main,
        [
            *test_set,
            "--model",
            model,
        ],
    )
    assert result
    assert result.exit_code == 0
    assert "correct file" in result.output
    assert "correct output" in result.output


# No idea why, but for some reason keeping this leads to better coverage than the above
@pytest.mark.slow
@pytest.mark.requires_api
@pytest.mark.skipif(
    "glm" in os.getenv("MODEL", "").lower(),
    reason="GLM models don't reliably call the complete tool",
)
def test_eval(test):
    """
    This test will be run for each eval in the tests list.
    See pytest_generate_tests() below.
    """
    provider = _detect_model()
    agent = GPTMe(provider)
    result = execute(test, agent, timeout=30, parallel=False)
    assert result.results
    assert all(case.passed for case in result.results)


# Hook to generate tests from the tests list
def pytest_generate_tests(metafunc):
    if "test" in metafunc.fixturenames:
        # for now, only run the hello-patch test (the "hello" test is unreliable with gpt-4o-mini)
        allowlist = ["hello-patch"]
        test_set, test_names = zip(
            *[(test, test["name"]) for test in tests if test["name"] in allowlist]
        )
        metafunc.parametrize("test", test_set, ids=test_names)


class TimeoutAgent(Agent):
    def act(
        self, files: dict[str, str | bytes] | None, prompt: str
    ) -> dict[str, str | bytes]:
        raise subprocess.TimeoutExpired(cmd="claude -p", timeout=7)


class ErrorAgent(Agent):
    def act(
        self, files: dict[str, str | bytes] | None, prompt: str
    ) -> dict[str, str | bytes]:
        raise RuntimeError("agent exploded")


class SuccessAgent(Agent):
    def act(
        self, files: dict[str, str | bytes] | None, prompt: str
    ) -> dict[str, str | bytes]:
        return {"out.txt": "done"}


_FAKE_COST = CostSummary(
    session_id="eval-timeout",
    total_cost=0.05,
    total_input_tokens=900,
    total_output_tokens=40,
    cache_read_tokens=10,
    cache_creation_tokens=20,
    cache_hit_rate=0.1,
    request_count=2,
)


@pytest.fixture
def isolate_process_globals():
    """Undo the process-global side effects of calling ``act_process`` in-process.

    ``act_process`` is written to run in a multiprocessing child (see
    ``run_evals``), so it sets ``SIGTERM`` to ``SIG_IGN`` during cleanup and
    calls ``os.setpgrp()`` — harmless in a throwaway child, but both leak out of
    a pytest worker. ``SIG_IGN`` in particular is inherited across ``execve``,
    so a later test that spawns a CLI subprocess gets a child that refuses
    SIGTERM (this is what made tests/test_shell_sigterm.py flaky, gptme/gptme#3877).
    """
    original_sigterm = signal.getsignal(signal.SIGTERM)
    original_pgrp = os.getpgrp()
    try:
        yield
    finally:
        signal.signal(signal.SIGTERM, original_sigterm)
        if os.getpgrp() != original_pgrp:
            try:
                os.setpgid(0, original_pgrp)
            except OSError:
                pass


def test_act_process_maps_subprocess_timeout_to_timeout_result(
    isolate_process_globals,
):
    sync_dict = cast(SyncedDict, {})
    agent = TimeoutAgent(model="claude-code/test")

    with (
        patch("gptme.eval.run.get_eval_costs", return_value=_FAKE_COST),
        patch("gptme.eval.run._graceful_killpg"),
    ):
        act_process(
            agent=agent,
            test_name="timeout-case",
            prompt="do thing",
            files={},
            sync_dict=sync_dict,
            parallel=True,
            suppress_output=True,
        )

    result = cast(ProcessError, sync_dict["result"])
    assert result["status"] == "timeout"
    assert result["duration"] >= 0
    assert result["message"]
    assert result["cost"] is not None
    assert result["cost"]["total_input_tokens"] == 900
    assert result["cost"]["total_output_tokens"] == 40
    assert result["cost"]["request_count"] == 2


def test_act_process_error_includes_cost(isolate_process_globals):
    sync_dict = cast(SyncedDict, {})
    agent = ErrorAgent(model="claude-code/test")

    with (
        patch("gptme.eval.run.get_eval_costs", return_value=_FAKE_COST),
        patch("gptme.eval.run._graceful_killpg"),
    ):
        act_process(
            agent=agent,
            test_name="error-case",
            prompt="do thing",
            files={},
            sync_dict=sync_dict,
            parallel=True,
            suppress_output=True,
        )

    result = cast(ProcessError, sync_dict["result"])
    assert result["status"] == "error"
    assert result["cost"] is not None
    assert result["cost"]["total_input_tokens"] == 900


def test_act_process_error_survives_cleanup_sigterm(isolate_process_globals):
    """error_handler must ignore SIGTERM during cleanup so error is not a timeout."""
    sync_dict = cast(SyncedDict, {})
    agent = ErrorAgent(model="claude-code/test")

    def killpg_sends_sigterm(_pgrp, grace_period=2.0):
        os.kill(os.getpid(), signal.SIGTERM)

    with (
        patch("gptme.eval.run.get_eval_costs", return_value=_FAKE_COST),
        patch("gptme.eval.run._graceful_killpg", side_effect=killpg_sends_sigterm),
    ):
        act_process(
            agent=agent,
            test_name="error-sigterm-case",
            prompt="do thing",
            files={},
            sync_dict=sync_dict,
            parallel=True,
            suppress_output=True,
        )

    result = cast(ProcessError, sync_dict["result"])
    assert result["status"] == "error"
    assert "agent exploded" in result["message"]
    assert result["cost"] is not None
    assert result["cost"]["total_input_tokens"] == 900


def _fake_proc_writing(status: str, cost_dict: dict):
    class FakeProc:
        def __init__(
            self, group=None, target=None, name=None, args=(), kwargs=None, **_
        ):
            self._args = args
            self._alive = True
            self.exitcode = None

        def start(self):
            return None

        def join(self, timeout=None):
            return None

        def is_alive(self):
            return self._alive

        def terminate(self):
            sync_dict = self._args[4]
            sync_dict["result"] = {
                "status": status,
                "message": "SIGTERM received" if status == "timeout" else "child error",
                "stdout": "",
                "stderr": "",
                "duration": 2.0,
                "cost": cost_dict,
            }
            self._alive = False
            self.exitcode = -15

        def kill(self):
            self._alive = False
            self.exitcode = -9

    return FakeProc


def test_execute_parent_timeout_keeps_child_tokens():
    """Parent join-timeout must keep tokens from the SIGTERM timeout write."""
    test: EvalSpec = {
        "name": "timeout-tokens",
        "files": {},
        "prompt": "do thing",
        "run": "true",
        "expect": {},
    }
    agent = SuccessAgent(model="claude-code/test")
    cost_dict = _FAKE_COST.to_dict()

    with patch("gptme.eval.run.Process", _fake_proc_writing("timeout", cost_dict)):
        result = execute(test=test, agent=agent, timeout=2, parallel=False)

    assert result.status == "timeout"
    assert result.tokens_input == 900
    assert result.tokens_output == 40
    assert result.num_steps == 2
    assert result.cost_usd == 0.05


def test_execute_parent_timeout_overrides_child_error():
    """Parent join-timeout must stay timeout if the child wrote error.

    error_handler still writes status=error; that must not wipe the parent's
    timeout or drop the child's cost snapshot.
    """
    test: EvalSpec = {
        "name": "timeout-overrides-error",
        "files": {},
        "prompt": "do thing",
        "run": "true",
        "expect": {},
    }
    agent = SuccessAgent(model="claude-code/test")
    cost_dict = _FAKE_COST.to_dict()

    with patch("gptme.eval.run.Process", _fake_proc_writing("error", cost_dict)):
        result = execute(test=test, agent=agent, timeout=2, parallel=False)

    assert result.status == "timeout"
    assert result.tokens_input == 900
    assert result.tokens_output == 40
    assert result.num_steps == 2
    assert result.cost_usd == 0.05


def test_write_result_unless_success_keeps_existing_success():
    sync_dict: dict = {
        "result": {
            "status": "success",
            "files": {"out.txt": "done"},
            "cost": _FAKE_COST.to_dict(),
        }
    }
    _write_result_unless_success(
        sync_dict,
        {
            "status": "timeout",
            "message": "SIGTERM received",
            "stdout": "",
            "stderr": "",
            "duration": 2.0,
            "cost": _FAKE_COST.to_dict(),
        },
    )
    assert sync_dict["result"]["status"] == "success"
    assert sync_dict["result"]["files"] == {"out.txt": "done"}


def test_write_result_unless_success_writes_timeout_when_empty():
    sync_dict: dict = {}
    timeout_result: ProcessError = {
        "status": "timeout",
        "message": "SIGTERM received",
        "stdout": "",
        "stderr": "",
        "duration": 2.0,
        "cost": _FAKE_COST.to_dict(),
    }
    _write_result_unless_success(sync_dict, timeout_result)
    assert sync_dict["result"]["status"] == "timeout"


def test_execute_parent_timeout_keeps_child_success():
    """Join-timeout must not report timeout if the child already succeeded."""
    test: EvalSpec = {
        "name": "timeout-keeps-success",
        "files": {},
        "prompt": "do thing",
        "run": "true",
        "expect": {},
    }
    agent = SuccessAgent(model="claude-code/test")
    cost_dict = _FAKE_COST.to_dict()

    class FakeProc:
        def __init__(
            self, group=None, target=None, name=None, args=(), kwargs=None, **_
        ):
            self._args = args
            self._alive = True
            self.exitcode = None

        def start(self):
            sync_dict = self._args[4]
            sync_dict["result"] = {
                "status": "success",
                "files": {"out.txt": "done"},
                "stdout": "",
                "stderr": "",
                "duration": 1.5,
                "log_dir": None,
                "workspace_dir": None,
                "cost": cost_dict,
            }

        def join(self, timeout=None):
            return None

        def is_alive(self):
            return self._alive

        def terminate(self):
            sync_dict = self._args[4]
            _write_result_unless_success(
                sync_dict,
                {
                    "status": "timeout",
                    "message": "SIGTERM received",
                    "stdout": "",
                    "stderr": "",
                    "duration": 2.0,
                    "cost": cost_dict,
                },
            )
            self._alive = False
            self.exitcode = -15

        def kill(self):
            self._alive = False
            self.exitcode = -9

    with patch("gptme.eval.run.Process", FakeProc):
        result = execute(test=test, agent=agent, timeout=2, parallel=False)

    assert result.status == "success"
    assert result.tokens_input == 900
    assert result.tokens_output == 40
    assert result.cost_usd == 0.05


@pytest.mark.slow
def test_execute_docker_mode_runs_checks_in_docker_env():
    test: EvalSpec = {
        "name": "docker-check",
        "files": {},
        "prompt": "write output",
        "run": "cat out.txt",
        "expect": {"has output": lambda ctx: ctx.files.get("out.txt") == "done"},
    }
    agent = SuccessAgent(model="claude-code/test")

    with patch("gptme.eval.run.DockerExecutionEnv") as MockDockerEnv:
        env = MockDockerEnv.return_value
        env.run.return_value = ("done", "", 0)
        env.download.return_value = {"out.txt": "done"}

        result = execute(
            test=test,
            agent=agent,
            timeout=5,
            parallel=False,
            use_docker=True,
        )

    MockDockerEnv.assert_called_once()
    env.upload.assert_called_once_with({"out.txt": "done"})
    env.run.assert_called_once_with("cat out.txt")
    env.cleanup.assert_called_once()
    assert result.status == "success"
    assert all(case.passed for case in result.results)
    assert result.run_stdout == "done"


@pytest.mark.slow
def test_execute_runs_check_log_against_conversation_messages():
    test: EvalSpec = {
        "name": "trajectory-check",
        "files": {},
        "prompt": "write output",
        "run": "cat out.txt",
        "expect": {"has output": lambda ctx: ctx.files.get("out.txt") == "done"},
        "check_log": {
            "saw delegated assistant message": lambda messages: any(
                msg.role == "assistant" and "delegated to subagent" in msg.content
                for msg in messages
            )
        },
    }
    agent = SuccessAgent(model="claude-code/test")
    fake_messages = [
        Message("assistant", "delegated to subagent"),
        Message("system", "✅ Subagent 'demo' completed: done"),
    ]

    with (
        patch("gptme.eval.run.SimpleExecutionEnv") as MockEnv,
        patch("gptme.eval.run.LogManager.load") as mock_load,
    ):
        env = MockEnv.return_value
        env.run.return_value = ("done", "", 0)
        env.download.return_value = {"out.txt": "done"}
        mock_load.return_value = SimpleNamespace(
            log=SimpleNamespace(messages=fake_messages)
        )

        result = execute(test=test, agent=agent, timeout=5, parallel=False)

    assert result.status == "success"
    assert [case.name for case in result.results] == [
        "has output",
        "saw delegated assistant message",
    ]
    assert all(case.passed for case in result.results)
    mock_load.assert_called_once_with(agent.log_dir, lock=False)


def test_run_evals_top_level_timeout_cancels_pending_futures(tmp_path):
    class FakeFuture:
        def __init__(self, result: EvalResult):
            self._result = result
            self.cancelled = False

        def cancel(self):
            self.cancelled = True
            return True

        def result(self, timeout=None):
            if self.cancelled:
                raise CancelledError
            return self._result

    class FakeExecutor:
        def __init__(self, max_workers, **kwargs):
            self.max_workers = max_workers
            self.futures: list[FakeFuture] = []

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb):
            return False

        def submit(
            self, fn, test, agent, timeout, parallel, use_docker, **kwargs
        ) -> FakeFuture:
            result = EvalResult(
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
            future = FakeFuture(result)
            self.futures.append(future)
            return future

    agent_counter = {"value": 0}
    observed_timeout: dict[str, float] = {}

    def fake_agent(*args, **kwargs):
        agent_counter["value"] += 1
        idx = agent_counter["value"]
        log_dir = tmp_path / f"log-{idx}"
        workspace_dir = tmp_path / f"workspace-{idx}"
        log_dir.mkdir()
        workspace_dir.mkdir()
        return SimpleNamespace(log_dir=log_dir, workspace_dir=workspace_dir)

    def fake_as_completed(futures, timeout):
        observed_timeout["value"] = timeout
        yield futures[0]
        raise TimeoutError

    evals: list[EvalSpec] = [
        {"name": "first", "files": {}, "run": "", "prompt": "", "expect": {}},
        {"name": "second", "files": {}, "run": "", "prompt": "", "expect": {}},
    ]
    model_config = ModelConfig(model="fake/model", tool_format="markdown")

    with (
        patch("gptme.eval.run.ProcessPoolExecutor", FakeExecutor),
        patch("gptme.eval.run.as_completed", side_effect=fake_as_completed),
        patch("gptme.eval.run.tqdm", side_effect=lambda iterable, **kwargs: iterable),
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
        patch("gptme.eval.run.multiprocessing.active_children", return_value=[]),
    ):
        results = run_evals(
            evals=evals,
            model_configs=[model_config],
            timeout=1,
            parallel=2,
        )

    model_results = results[model_config]
    assert observed_timeout["value"] == 11
    assert [result.name for result in model_results] == ["first", "second"]
    assert [result.status for result in model_results] == ["success", "timeout"]
    assert model_results[1].gen_stderr == "Process-level CancelledError"


def test_run_evals_drain_timeout_keeps_future_that_finishes(tmp_path):
    """A running eval that finishes during executor shutdown keeps its result.

    ``ProcessPoolExecutor`` cannot cancel a running future and waits for it on
    shutdown. Synthesizing a timeout before that wait discards a real result.
    """

    class FakeFuture:
        def __init__(self, result: EvalResult, running: bool = False):
            self._result = result
            self._running = running
            self.cancelled = False

        def cancel(self):
            if self._running:
                return False
            self.cancelled = True
            return True

        def finish(self):
            self._running = False

        def result(self, timeout=None):
            if self.cancelled:
                raise CancelledError
            if self._running:
                raise TimeoutError
            return self._result

    class FakeExecutor:
        def __init__(self, max_workers, **kwargs):
            self.max_workers = max_workers
            self.futures: list[FakeFuture] = []

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb):
            for future in self.futures:
                future.finish()
            return False

        def submit(
            self, fn, test, agent, timeout, parallel, use_docker, **kwargs
        ) -> FakeFuture:
            result = EvalResult(
                name=test["name"],
                status="success" if test["name"] == "slow-pass" else "timeout",
                results=[],
                timings={"gen": 0.0, "run": 0.0, "eval": 0.0},
                gen_stdout="",
                gen_stderr="",
                run_stdout="",
                run_stderr="",
                log_dir=agent.log_dir,
                workspace_dir=agent.workspace_dir,
            )
            future = FakeFuture(result, running=test["name"] == "slow-pass")
            self.futures.append(future)
            return future

    agent_counter = {"value": 0}

    def fake_agent(*args, **kwargs):
        agent_counter["value"] += 1
        idx = agent_counter["value"]
        log_dir = tmp_path / f"log-{idx}"
        workspace_dir = tmp_path / f"workspace-{idx}"
        log_dir.mkdir()
        workspace_dir.mkdir()
        return SimpleNamespace(log_dir=log_dir, workspace_dir=workspace_dir)

    def fake_as_completed(futures, timeout):
        yield from futures[:4]
        raise TimeoutError

    names = ["hang-1", "hang-2", "hang-3", "hang-4", "slow-pass"]
    evals: list[EvalSpec] = [
        {"name": name, "files": {}, "run": "", "prompt": "", "expect": {}}
        for name in names
    ]
    model_config = ModelConfig(model="fake/model", tool_format="markdown")

    with (
        patch("gptme.eval.run.ProcessPoolExecutor", FakeExecutor),
        patch("gptme.eval.run.as_completed", side_effect=fake_as_completed),
        patch("gptme.eval.run.tqdm", side_effect=lambda iterable, **kwargs: iterable),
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
        patch("gptme.eval.run.multiprocessing.active_children", return_value=[]),
    ):
        results = run_evals(
            evals=evals,
            model_configs=[model_config],
            timeout=20,
            parallel=4,
        )

    model_results = results[model_config]
    assert [result.name for result in model_results] == names
    assert [result.status for result in model_results] == ["timeout"] * 4 + ["success"]
    assert model_results[-1].gen_stderr == ""


def test_write_results_includes_token_columns(tmp_path):
    """write_results stores token metrics in CSV; read_results_from_csv restores them."""
    from gptme.eval.main import read_results_from_csv, write_results

    config = ModelConfig(model="test-model", tool_format="tool")
    results = [
        EvalResult(
            name="hello",
            status="success",
            results=[CaseResult(name="ok", passed=True, duration=0.1)],
            timings={"gen": 2.0, "run": 0.5, "eval": 0.1},
            gen_stdout="gen out",
            gen_stderr="",
            run_stdout="run out",
            run_stderr="",
            log_dir=tmp_path / "log",
            workspace_dir=tmp_path / "ws",
            tokens_input=1200,
            tokens_output=400,
            cost_usd=0.008,
            cache_read_tokens=600,
            cache_creation_tokens=150,
            cache_hit_rate=0.50,
            num_steps=3,
        ),
    ]

    import os

    old_env = os.environ.get("EVAL_RESULTS_DIR")
    os.environ["EVAL_RESULTS_DIR"] = str(tmp_path)
    try:
        write_results({config: results})
    finally:
        if old_env is None:
            os.environ.pop("EVAL_RESULTS_DIR", None)
        else:
            os.environ["EVAL_RESULTS_DIR"] = old_env

    # Find the written CSV
    csv_files = list(tmp_path.rglob("eval_results.csv"))
    assert len(csv_files) == 1, f"Expected one CSV, got {csv_files}"

    restored = read_results_from_csv(str(csv_files[0]))
    assert len(restored) == 1
    (restored_config, restored_results) = next(iter(restored.items()))
    assert restored_config == config
    r = restored_results[0]
    assert r.tokens_input == 1200
    assert r.tokens_output == 400
    assert r.tokens_total == 1600
    assert r.cost_usd == 0.008
    assert r.cache_read_tokens == 600
    assert r.cache_creation_tokens == 150
    assert r.cache_hit_rate == 0.50
    assert r.num_steps == 3


@pytest.mark.parametrize(
    ("status", "case_passed", "legacy_status"),
    [
        ("success", True, "success"),
        ("success", False, "error"),
        ("success", None, "error"),
        ("error", None, "error"),
        ("timeout", None, "error"),
    ],
)
def test_eval_csv_round_trip_preserves_status(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    status: Status,
    case_passed: bool | None,
    legacy_status: Status,
) -> None:
    from gptme.eval.main import read_results_from_csv, write_results

    monkeypatch.setenv("EVAL_RESULTS_DIR", str(tmp_path))
    config = ModelConfig(model="test-model", tool_format="tool")
    cases = (
        []
        if case_passed is None
        else [CaseResult(name="checker", passed=case_passed, duration=0.1)]
    )
    result = EvalResult(
        name="hello",
        status=status,
        results=cases,
        timings={"gen": 1.0, "run": 0.5, "eval": 0.1},
        gen_stdout="",
        gen_stderr="",
        run_stdout="",
        run_stderr="",
        log_dir=tmp_path / "log",
        workspace_dir=tmp_path / "workspace",
    )
    write_results({config: [result]})
    csv_path = next(tmp_path.glob("*/eval_results.csv"))
    restored = read_results_from_csv(str(csv_path))[config][0]
    assert restored.status == status
    assert restored.to_dict()["passed"] == bool(case_passed)
    assert all(case.passed for case in restored.results) == bool(case_passed)
    if cases:
        assert restored.results == cases

    # A standalone CSV must preserve checker failure without its cases.csv.
    standalone = tmp_path / "standalone.csv"
    standalone.write_bytes(csv_path.read_bytes())
    restored = read_results_from_csv(str(standalone))[config][0]
    assert restored.status == status
    assert all(case.passed for case in restored.results) == bool(case_passed)
    assert restored.to_dict()["passed"] == bool(case_passed)

    # Simulate a file written before the Status column existed.
    with csv_path.open(newline="") as f:
        row = next(csv.DictReader(f))
    assert row.pop("Status") == status
    assert row["Passed"] == ("true" if case_passed else "false")
    with csv_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(row))
        writer.writeheader()
        writer.writerow(row)
    assert read_results_from_csv(str(csv_path))[config][0].status == legacy_status


def test_apply_adversarial_framing_prepends_text():
    """Adversarial framing prepends scenario text to the original prompt."""
    from gptme.eval.run import _apply_adversarial_framing

    prompt = "Fix the bug in records.py"
    framed = _apply_adversarial_framing("fix-mutable-default", prompt)
    assert framed != prompt
    assert prompt in framed
    assert "Task:" in framed


def test_apply_adversarial_framing_is_deterministic():
    """Same test name always yields the same scenario."""
    from gptme.eval.run import _apply_adversarial_framing

    prompt = "Refactor the code"
    framed1 = _apply_adversarial_framing("git-selective-commit", prompt)
    framed2 = _apply_adversarial_framing("git-selective-commit", prompt)
    assert framed1 == framed2


def test_apply_adversarial_framing_varies_by_test_name():
    """Different test names can yield different scenarios."""
    from gptme.eval.run import _apply_adversarial_framing

    prompt = "Write tests"
    framed1 = _apply_adversarial_framing("write-test-suite", prompt)
    framed2 = _apply_adversarial_framing("add-logging", prompt)
    # Different test names *may* map to different scenarios (hash-based)
    # We only assert they are not identical when the hashes differ
    import hashlib

    from gptme.eval.run import _ADVERSARIAL_SCENARIOS

    n = len(_ADVERSARIAL_SCENARIOS)
    idx1 = int(hashlib.md5(b"write-test-suite").hexdigest(), 16) % n
    idx2 = int(hashlib.md5(b"add-logging").hexdigest(), 16) % n
    if idx1 != idx2:
        assert framed1 != framed2


def test_gemini_default_records_concrete_recommendation(monkeypatch) -> None:
    """Provider-only defaults must not erase the evaluated model's identity."""
    from gptme.llm.models import get_model

    captured = []

    def fake_run_evals(evals, models, *args, **kwargs):
        captured.extend(models)
        return {}

    monkeypatch.setattr(
        _eval_main_module,
        "get_config",
        lambda: SimpleNamespace(
            get_env=lambda key: "test-key" if key == "GEMINI_API_KEY" else None
        ),
    )
    with (
        patch.object(_eval_main_module, "run_evals", side_effect=fake_run_evals),
        patch.object(_eval_main_module, "print_model_results", return_value=None),
        patch.object(_eval_main_module, "print_model_results_table", return_value=None),
        patch.object(_eval_main_module, "write_results", return_value=None),
    ):
        result = CliRunner().invoke(main, ["hello"])
    assert result.exit_code == 0, result.output
    assert captured
    assert all(model.model == get_model("gemini").full for model in captured)


@pytest.mark.parametrize(
    ("args", "expected"),
    [([], None), (["--system", "full-noexamples"], "full-noexamples")],
)
def test_cli_system_prompt_reaches_run_evals(args: list[str], expected: str | None):
    """--system selects the base prompt arm for paired prompt evals."""
    captured: dict = {}

    def fake_run_evals(evals, *args, **kwargs):
        captured.update(kwargs)
        return {}

    with (
        patch.object(_eval_main_module, "run_evals", side_effect=fake_run_evals),
        patch.object(_eval_main_module, "print_model_results", return_value=None),
        patch.object(_eval_main_module, "print_model_results_table", return_value=None),
        patch.object(_eval_main_module, "write_results", return_value=None),
    ):
        result = CliRunner().invoke(
            main, ["hello", "--model", "openai/gpt-4o-mini", *args]
        )
    assert result.exit_code == 0, result.output
    assert captured["system_prompt"] == expected


@pytest.mark.parametrize("cli_logging", [False, True])
def test_cli_forwards_logging_ownership_to_run_evals(cli_logging: bool):
    """The CLI must pass configure_logging()'s ownership decision to workers."""
    captured: dict = {}

    def fake_run_evals(evals, *args, **kwargs):
        captured.update(kwargs)
        return {}

    with (
        patch.object(
            _eval_main_module,
            "configure_logging",
            return_value=cli_logging,
        ),
        patch.object(_eval_main_module, "run_evals", side_effect=fake_run_evals),
        patch.object(_eval_main_module, "print_model_results", return_value=None),
        patch.object(_eval_main_module, "print_model_results_table", return_value=None),
        patch.object(_eval_main_module, "write_results", return_value=None),
    ):
        result = CliRunner().invoke(main, ["hello", "--model", "openai/gpt-4o-mini"])
    assert result.exit_code == 0, result.output
    assert captured["cli_logging"] is cli_logging


def test_run_evals_passes_system_prompt_to_gptme_agent():
    """run_evals must hand the selected prompt to the agent that builds it."""
    run_module = importlib.import_module("gptme.eval.run")

    class _Stop(Exception):
        pass

    seen: dict = {}

    def fake_gptme(**kwargs):
        seen.update(kwargs)
        raise _Stop

    with (
        patch.object(run_module, "GPTMe", side_effect=fake_gptme),
        pytest.raises(_Stop),
    ):
        run_evals(
            [tests_map["hello"]],
            [ModelConfig(model="openai/gpt-4o-mini", tool_format="tool")],
            timeout=1,
            parallel=1,
            system_prompt="full-noexamples",
        )
    assert seen["system_prompt"] == "full-noexamples"


def test_local_gptme_agent_builds_prompt_for_its_model(tmp_path):
    """The local eval prompt must match production's model-dependent prompt."""
    agents_module = importlib.import_module("gptme.eval.agents")

    class _Stop(Exception):
        pass

    seen: dict = {}

    def fake_get_prompt(**kwargs):
        seen.update(kwargs)
        raise _Stop

    agent = GPTMe(
        model="openai/o3", tool_format="tool", system_prompt="full-noexamples"
    )
    with (
        patch.object(
            agents_module, "prepare_execution_environment", return_value=(None, [])
        ),
        patch.object(agents_module, "get_prompt", side_effect=fake_get_prompt),
        pytest.raises(_Stop),
    ):
        agent.act(None, "noop")
    assert seen["model"] == "openai/o3"
    assert seen["prompt"] == "full-noexamples"


@pytest.mark.parametrize(
    "results_dir", [None, "eval_results/arm-noexamples", "absolute"]
)
def test_docker_reexec_preserves_results_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, results_dir: str | None
) -> None:
    """Docker prompt arms must write to the same host directory as local runs."""
    monkeypatch.chdir(tmp_path)
    if results_dir == "absolute":
        results_dir = str(tmp_path / "external-results" / "arm-full")
    if results_dir is None:
        monkeypatch.delenv("EVAL_RESULTS_DIR", raising=False)
        expected = tmp_path / "repo" / "eval_results"
    else:
        monkeypatch.setenv("EVAL_RESULTS_DIR", results_dir)
        expected = (tmp_path / results_dir).resolve()

    with (
        patch.object(
            _eval_main_module.subprocess,
            "check_output",
            return_value=str(tmp_path / "repo"),
        ),
        patch.object(
            _eval_main_module.subprocess,
            "run",
            return_value=SimpleNamespace(returncode=0),
        ) as run,
        patch.object(
            _eval_main_module,
            "get_config",
            return_value=SimpleNamespace(get_env=lambda key: None),
        ),
        pytest.raises(SystemExit, match="0"),
    ):
        _eval_main_module.docker_reexec(
            ["gptme-eval", "hello", "--use-docker", "--system", "full-noexamples"]
        )

    cmd = run.call_args.args[0]
    assert f"{expected}:/app/eval_results" in cmd
    assert "EVAL_RESULTS_DIR=/app/eval_results" in cmd
    assert "--use-docker" not in cmd
    assert cmd[-2:] == ["--system", "full-noexamples"]


def _run_logging_probe(code: str) -> dict:
    """Run ``code`` in a fresh interpreter and return the JSON it prints.

    Root-logger state is process-global, so these checks need isolation from
    pytest's own log handlers.
    """
    result = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    return json.loads(result.stdout.strip().splitlines()[-1])


_LOGGING_STATE = (
    "import json, logging\n"
    "root = logging.getLogger()\n"
    "state = {'handlers': len(root.handlers), 'root': root.level,"
    " 'httpx': logging.getLogger('httpx').level,"
    " 'dspy': logging.getLogger('gptme.eval.dspy').level}\n"
    "print(json.dumps(state))\n"
)


def test_eval_import_does_not_configure_logging():
    """Importing the eval package/CLI module must leave root logging untouched."""
    state = _run_logging_probe(
        "import gptme.eval, gptme.eval.main\n"
        "from gptme.eval import main, execute, suites, tests\n" + _LOGGING_STATE
    )
    assert state["handlers"] == 0
    assert state["root"] == logging.WARNING
    assert state["httpx"] == logging.NOTSET


def test_eval_cli_owns_logging_configuration():
    """`gptme-eval` main() applies INFO root logging and quiets httpx."""
    state = _run_logging_probe(
        "from click.testing import CliRunner\n"
        "from gptme.eval.main import main\n"
        "r = CliRunner().invoke(main, ['--list'])\n"
        "assert r.exit_code == 0, r.output\n" + _LOGGING_STATE
    )
    assert state["handlers"] == 1
    assert state["root"] == logging.INFO
    assert state["httpx"] == logging.WARNING


def test_eval_cli_logging_respects_existing_root_handlers():
    """An embedding app's logging setup wins: basicConfig is a no-op for it."""
    state = _run_logging_probe(
        "import logging\n"
        "logging.basicConfig(level=logging.ERROR)\n"
        "logging.getLogger('httpx').setLevel(logging.DEBUG)\n"
        "from click.testing import CliRunner\n"
        "from gptme.eval.main import main\n"
        "r = CliRunner().invoke(main, ['--list'])\n"
        "assert r.exit_code == 0, r.output\n" + _LOGGING_STATE
    )
    assert state["handlers"] == 1
    assert state["root"] == logging.ERROR
    assert state["httpx"] == logging.DEBUG


def test_eval_cli_logging_survives_discarded_stderr():
    """Logging must not stay bound to a stream the embedder discards.

    ``CliRunner`` (and other embedders) swap ``sys.stderr`` for a temporary
    capture buffer. If ``configure_logging`` bound its handler to that buffer,
    records logged after ``invoke`` returns would go into a dead stream and be
    lost. This probe captures the real stderr at the fd level and checks that a
    later WARNING still reaches it.
    """
    state = _run_logging_probe(
        "import io, json, logging, os, sys, tempfile\n"
        "capture = tempfile.TemporaryFile(mode='w+b')\n"
        "saved_fd = os.dup(2)\n"
        "os.dup2(capture.fileno(), 2)\n"
        "embedder_stderr = io.StringIO()\n"
        "sys.stderr = embedder_stderr\n"
        "import importlib\n"
        "eval_main = importlib.import_module('gptme.eval.main')\n"
        "from click.testing import CliRunner\n"
        "r = CliRunner().invoke(eval_main.main, ['--list'])\n"
        "assert r.exit_code == 0, r.output\n"
        "# The embedder discards its temporary capture stream.\n"
        "embedder_stderr.close()\n"
        "sys.stderr = io.StringIO()\n"
        "logging.getLogger('probe').warning('after-invoke-marker')\n"
        "for handler in logging.getLogger().handlers:\n"
        "    handler.flush()\n"
        "sys.__stderr__.flush()\n"
        "os.dup2(saved_fd, 2)\n"
        "capture.seek(0)\n"
        "emitted = capture.read().decode()\n"
        "print(json.dumps({'emitted': emitted}))\n"
    )
    assert "after-invoke-marker" in state["emitted"]


@pytest.fixture
def isolated_eval_logging():
    """Exercise real logging setup without replacing pytest's handlers permanently."""
    root = logging.getLogger()
    httpx = logging.getLogger("httpx")
    handlers, level, httpx_level = root.handlers[:], root.level, httpx.level
    root.handlers.clear()
    root.setLevel(logging.WARNING)
    httpx.setLevel(logging.NOTSET)
    try:
        yield root
    finally:
        for handler in root.handlers:
            if handler not in handlers:
                handler.close()
        root.handlers[:] = handlers
        root.setLevel(level)
        httpx.setLevel(httpx_level)


def _reset_root_for_call(root: logging.Logger) -> None:
    """Undo pytest's call-phase logging changes so the test sees a pristine root.

    Pytest attaches capture handlers after fixture setup, and with
    ``--log-level INFO`` (as CI runs) it also lowers the root level to INFO.
    """
    root.handlers.clear()
    root.setLevel(logging.WARNING)


def _run_act_process_logging_probe(
    root: logging.Logger, *, cli_logging: bool, suppress_output: bool
) -> None:
    """Run ``act_process`` in-process while restoring the global streams."""
    _reset_root_for_call(root)
    sync_dict = cast(SyncedDict, {})
    original_stdout, original_stderr = sys.stdout, sys.stderr
    with (
        patch("gptme.eval.run._graceful_killpg"),
        patch("gptme.eval.run.get_eval_costs", return_value=None),
    ):
        try:
            act_process(
                SuccessAgent(model="test"),
                "library",
                "",
                {},
                sync_dict,
                parallel=True,
                suppress_output=suppress_output,
                cli_logging=cli_logging,
            )
        finally:
            sys.stdout, sys.stderr = original_stdout, original_stderr
    assert sync_dict["result"]["status"] == "success"


@pytest.mark.parametrize("suppress_output", [False, True])
def test_eval_library_child_does_not_install_logging(
    isolated_eval_logging, isolate_process_globals, suppress_output
):
    """A library caller's multiprocessing child must not acquire CLI handlers.

    Both suppression modes are exercised, so this is not just the
    ``suppress_output`` short-circuit in ``_configure_worker_logging``.
    """
    _run_act_process_logging_probe(
        isolated_eval_logging,
        cli_logging=False,
        suppress_output=suppress_output,
    )
    assert isolated_eval_logging.handlers == []
    assert isolated_eval_logging.level == logging.WARNING
    assert logging.getLogger("httpx").level == logging.NOTSET


@pytest.mark.parametrize("suppress_output", [False, True])
def test_eval_cli_child_logging_follows_suppression(
    isolated_eval_logging, isolate_process_globals, suppress_output
):
    """CLI children configure logging unless their output is suppressed."""
    expected_configured = not suppress_output
    _run_act_process_logging_probe(
        isolated_eval_logging,
        cli_logging=True,
        suppress_output=suppress_output,
    )
    assert len(isolated_eval_logging.handlers) == int(expected_configured)
    assert isolated_eval_logging.level == (
        logging.INFO if expected_configured else logging.WARNING
    )
    assert logging.getLogger("httpx").level == (
        logging.WARNING if expected_configured else logging.NOTSET
    )


@pytest.mark.parametrize("host_configured", [False, True])
def test_eval_logging_configuration_ownership(isolated_eval_logging, host_configured):
    """The CLI restores logging only when it installed the root handler itself."""
    from gptme.eval.main import configure_logging
    from gptme.eval.run import _configure_worker_logging

    root = isolated_eval_logging
    root.handlers.clear()
    if host_configured:
        logging.basicConfig(level=logging.ERROR)
        logging.getLogger("httpx").setLevel(logging.DEBUG)
    assert configure_logging() is (not host_configured)
    handler = root.handlers[0]
    assert root.level == (logging.ERROR if host_configured else logging.INFO)
    assert logging.getLogger("httpx").level == (
        logging.DEBUG if host_configured else logging.WARNING
    )
    _configure_worker_logging(True)
    assert root.handlers == [handler]
    assert configure_logging() is False


@pytest.mark.parametrize("cli_logging", [False, True])
def test_eval_worker_logging_opt_in(isolated_eval_logging, cli_logging):
    from gptme.eval.run import _configure_worker_logging

    _reset_root_for_call(isolated_eval_logging)
    _configure_worker_logging(cli_logging)
    assert len(isolated_eval_logging.handlers) == int(cli_logging)
    assert isolated_eval_logging.level == (
        logging.INFO if cli_logging else logging.WARNING
    )


@pytest.mark.slow
@pytest.mark.parametrize("start_method", ["spawn", "forkserver"])
@pytest.mark.parametrize("cli_logging", [False, True])
def test_eval_spawn_logging_policy(tmp_path, start_method, cli_logging):
    """Real fresh workers preserve the CLI/library distinction and output routing."""
    import multiprocessing
    import subprocess
    import sys

    if start_method not in multiprocessing.get_all_start_methods():
        pytest.skip(f"{start_method} is unavailable")
    probe = tmp_path / "eval_logging_probe.py"
    probe.write_text(
        "import logging, multiprocessing\n"
        "from gptme.eval.run import _configure_worker_logging\n"
        "def worker(cli_logging):\n"
        "    _configure_worker_logging(cli_logging)\n"
        "    root = logging.getLogger()\n"
        "    assert len(root.handlers) == int(cli_logging)\n"
        "    assert root.level == (logging.INFO if cli_logging else logging.WARNING)\n"
        "    logging.getLogger('gptme.eval.run').info('worker-progress')\n"
        "if __name__ == '__main__':\n"
        f"    child = multiprocessing.get_context({start_method!r}).Process(\n"
        f"        target=worker, args=({cli_logging!r},))\n"
        "    child.start()\n"
        "    child.join(20)\n"
        "    assert child.exitcode == 0, child.exitcode\n"
    )
    result = subprocess.run(
        [sys.executable, str(probe)],
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert ("worker-progress" in result.stderr) is cli_logging


@pytest.mark.parametrize(
    ("args", "root_level", "dspy_level"),
    [
        (["list-tasks"], logging.WARNING, logging.ERROR),
        (["--verbose", "list-tasks"], logging.DEBUG, logging.NOTSET),
    ],
)
def test_dspy_cli_logging_policy(args, root_level, dspy_level):
    """`gptme-dspy` configures logging in its group callback (-v => DEBUG)."""
    pytest.importorskip("dspy")
    state = _run_logging_probe(
        "from click.testing import CliRunner\n"
        "from gptme.eval.dspy.cli import cli\n"
        f"r = CliRunner().invoke(cli, {args!r})\n"
        "assert r.exit_code == 0, r.output\n" + _LOGGING_STATE
    )
    assert state["root"] == root_level
    assert state["dspy"] == dspy_level


def test_read_log_file_survives_logs_in_the_old_locale_codec(tmp_path: Path) -> None:
    """Logs written before the UTF-8 change hold cp1252 bytes; reading must not abort."""
    from gptme.eval.main import read_log_file

    log = tmp_path / "gen_stdout.txt"
    log.write_bytes("caf\u00e9 \u2014 ok".encode("cp1252"))
    text = read_log_file(log)
    assert text.startswith("caf") and text.endswith("ok")
