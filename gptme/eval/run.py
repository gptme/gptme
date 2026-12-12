import hashlib
import importlib
import io
import logging
import os
import signal
import subprocess
import sys
import time
from collections import defaultdict
from collections.abc import Callable, Iterator
from concurrent.futures import (
    CancelledError,
    Future,
    ProcessPoolExecutor,
    TimeoutError,
    as_completed,
)
from contextlib import contextmanager, suppress
from multiprocessing import Manager, Process
from pathlib import Path
from types import FrameType
from typing import TYPE_CHECKING, TypedDict

from tqdm import tqdm

from ..logmanager import LogManager
from .agents import Agent, GPTMe
from .agents.claude_code import ClaudeCodeAgent, is_claude_code_model
from .cost import CostSummary, get_eval_costs, token_fields_from_cost
from .execenv import DockerExecutionEnv, OpenShellExecutionEnv, SimpleExecutionEnv
from .pass_rate_gate import apply_gate, load_pass_rate_data
from .types import (
    CaseResult,
    EvalResult,
    EvalSpec,
    ModelConfig,
    ResultContext,
    Status,
)

if TYPE_CHECKING:
    from multiprocessing.process import BaseProcess

    from ..message import Message

logger = logging.getLogger(__name__)


def count_tool_calls(messages: list["Message"]) -> int:
    """Count runnable tool calls in a conversation log.

    Mirrors ``execute_msg`` semantics: only assistant messages can run tools,
    and only runnable tool-uses are counted. This is the per-task tool-efficiency
    signal — for equal completion, fewer tool calls is a cheaper, faster session.
    """
    from ..tools import ToolUse

    return sum(
        1
        for msg in messages
        if msg.role == "assistant"
        for tu in ToolUse.iter_from_content(msg.content)
        if tu.is_runnable
    )


class ProcessSuccess(TypedDict):
    status: str
    files: dict[str, str | bytes]
    stdout: str
    stderr: str
    duration: float
    log_dir: Path
    workspace_dir: Path
    cost: dict | None


class ProcessError(TypedDict):
    status: str
    message: str
    stdout: str
    stderr: str
    duration: float
    cost: dict | None


ProcessResult = ProcessSuccess | ProcessError


def _cost_snapshot() -> dict | None:
    """Best-effort CostTracker snapshot from the current eval subprocess."""
    cost_summary = get_eval_costs()
    return cost_summary.to_dict() if cost_summary else None


def _write_result_unless_success(sync_dict, result: ProcessResult) -> None:
    """Write a process result unless a success is already recorded.

    Parent join-timeout keeps a child's success (join raced with a completed
    write). The SIGTERM handler must not clobber that success with timeout.

    Same-process only: the parent never writes this dict (it reads after
    join). The handler interrupts the child, so get-then-set is not a
    cross-process race with a parent success write.
    """
    existing = sync_dict.get("result")
    if isinstance(existing, dict) and existing.get("status") == "success":
        return
    sync_dict["result"] = result


def _graceful_killpg(pgrp: int, grace_period: float = 2.0) -> None:
    """Terminate process group gracefully with SIGTERM, then SIGKILL after grace period."""
    try:
        # First, try graceful termination
        os.killpg(pgrp, signal.SIGTERM)
        # Wait for processes to terminate gracefully
        deadline = time.time() + grace_period
        while time.time() < deadline:
            try:
                # Check if process group still exists
                os.killpg(pgrp, 0)  # Signal 0 = check existence
                time.sleep(0.1)
            except ProcessLookupError:
                return  # Process group terminated
        # Grace period expired, force kill
        os.killpg(pgrp, signal.SIGKILL)
    except ProcessLookupError:
        pass  # Process group already terminated


class SyncedDict(TypedDict):
    result: ProcessResult


# Each worker sees its own copy; the parent never sets this flag.
_worker_interrupted = False
_worker_running_eval = False


def _interrupt_eval_worker(signum: int, frame: FrameType | None) -> None:
    global _worker_interrupted
    if not _worker_interrupted:
        # A terminal Ctrl-C and the parent's forwarded SIGINT can both arrive.
        # Only the first should unwind the active eval; don't interrupt cleanup.
        _worker_interrupted = True
        # An idle worker should keep reading until the executor sends its
        # shutdown sentinel; dying unexpectedly could break the entire pool.
        if _worker_running_eval:
            raise KeyboardInterrupt


def _init_eval_worker() -> None:
    signal.signal(signal.SIGINT, _interrupt_eval_worker)


def _execute_pool_job(
    test: EvalSpec,
    agent: Agent,
    timeout: int,
    parallel: bool,
    use_docker: bool,
    *,
    adversarial: bool,
    no_lessons: bool,
) -> EvalResult:
    global _worker_running_eval
    _worker_running_eval = True
    try:
        if _worker_interrupted:
            # A dispatched job can already be buffered in the worker queue.
            raise CancelledError
        return execute(
            test,
            agent,
            timeout,
            parallel,
            use_docker,
            adversarial=adversarial,
            no_lessons=no_lessons,
        )
    finally:
        _worker_running_eval = False


def _join_eval_workers(workers: list["BaseProcess"], grace: float) -> None:
    deadline = time.monotonic() + grace
    for worker in workers:
        worker.join(timeout=max(0.0, deadline - time.monotonic()))


def _stop_eval_pool(executor: ProcessPoolExecutor) -> None:
    # Python <3.14 exposes no worker management API, and the newer
    # terminate_workers() does not allow a cooperative SIGINT first.
    # Snapshot this executor's workers before shutdown clears its registry.
    workers: list[BaseProcess] = list(
        (getattr(executor, "_processes", None) or {}).values()
    )
    executor.shutdown(wait=False, cancel_futures=True)
    if os.name == "posix":
        for worker in workers:
            pid = worker.pid
            if pid is not None and worker.is_alive():
                with suppress(ProcessLookupError):
                    os.kill(pid, signal.SIGINT)
        # Allow execute()'s agent cleanup before escalating. Each phase has
        # one shared deadline, regardless of the number of workers.
        _join_eval_workers(workers, 5.0)
    for worker in workers:
        if worker.is_alive():
            with suppress(ProcessLookupError):
                worker.terminate()
    _join_eval_workers(workers, 1.0)
    for worker in workers:
        if worker.is_alive():
            with suppress(ProcessLookupError):
                worker.kill()
    _join_eval_workers(workers, 1.0)


@contextmanager
def _cleanup_interrupted_eval_pool(
    executor: ProcessPoolExecutor, save_results: Callable[[], None]
) -> Iterator[None]:
    try:
        yield
    except KeyboardInterrupt:
        logger.warning(
            "Eval run interrupted; stopping workers and saving completed results..."
        )
        _stop_eval_pool(executor)
        save_results()
        raise


def run_evals(
    evals: list[EvalSpec],
    model_configs: list[ModelConfig],
    timeout: int,
    parallel: int,
    use_docker: bool = False,
    include_user_context: bool = False,
    adversarial: bool = False,
    no_lessons: bool = False,
    system_prompt: str | None = None,
    on_result: Callable[[dict[ModelConfig, list[EvalResult]]], None] | None = None,
) -> dict[ModelConfig, list[EvalResult]]:
    """
    Run evals for a list of tests.

    Args:
        evals: List of evaluation specifications
        model_configs: List of ModelConfig objects
        timeout: Timeout in seconds for each eval
        parallel: Number of parallel evaluations to run
        use_docker: Run tests in Docker containers for isolation
        include_user_context: Include user-level prompt files and agent
            instructions from ~/.config/gptme in eval runs
        adversarial: Inject adversarial framing into behavioral eval prompts
        no_lessons: Disable lesson auto-inclusion during eval runs
        system_prompt: Base system prompt for gptme agents (e.g.
            "full-noexamples"); None keeps the default "full". Ignored by
            Claude Code agents, which own their system prompt.
        on_result: Optional callback invoked with all results completed so far
            after each eval finishes (and once more on interrupt). Lets callers
            persist results incrementally instead of only after the whole run.
            Exceptions from the callback are logged without stopping the run.
    """
    # For coverage to work with multiprocessing
    # https://pytest-cov.readthedocs.io/en/latest/subprocess-support.html
    try:
        _cov_embed = importlib.import_module("pytest_cov.embed")
        _cleanup_on_sigterm = getattr(_cov_embed, "cleanup_on_sigterm", None)
    except ImportError:
        _cleanup_on_sigterm = None
    if _cleanup_on_sigterm:
        _cleanup_on_sigterm()

    n_runs = len(evals) * len(model_configs)
    if n_runs == 0:
        if not model_configs:
            logger.warning(
                "No models configured. Pass --model or set API keys "
                "(OPENAI_API_KEY, ANTHROPIC_API_KEY, etc.)"
            )
        if not evals:
            logger.warning("No evals to run")
        return {}
    # Load natural pass-rate gate data once per run (Phase 3, idea #228).
    # Opt-in via $GPTME_EVAL_PASS_RATE_GATE_FILE; missing => no override.
    pass_rate_data = load_pass_rate_data()
    if pass_rate_data:
        logger.info(
            "Pass-rate gate enabled: %d models in lookup",
            len(pass_rate_data.get("lookup", {})),
        )
    model_results: dict[ModelConfig, dict[str, EvalResult]] = defaultdict(dict)

    def _snapshot_results() -> dict[ModelConfig, list[EvalResult]]:
        eval_order = {test["name"]: i for i, test in enumerate(evals)}
        return {
            config: sorted(
                results.values(),
                key=lambda result: eval_order.get(result.name, len(eval_order)),
            )
            for config, results in sorted(model_results.items(), key=str)
        }

    def _safe_on_result() -> None:
        if on_result is None:
            return
        try:
            on_result(_snapshot_results())
        except Exception:
            logger.exception("Failed to save partial eval results")

    parallel = min(n_runs, parallel)
    completed: set[Future] = set()
    with (
        ProcessPoolExecutor(parallel, initializer=_init_eval_worker) as executor,
        _cleanup_interrupted_eval_pool(executor, _safe_on_result),
    ):
        futures = []
        future_to_model_test: dict[Future, tuple[ModelConfig, EvalSpec, Agent]] = {}
        for config in model_configs:
            for test in evals:
                tools = test.get(
                    "tools"
                )  # Get tools from test spec, None if not specified
                agent: Agent
                if is_claude_code_model(config.model):
                    agent = ClaudeCodeAgent(
                        model=config.model,
                        tools=tools,
                        timeout=timeout,
                        include_user_context=include_user_context,
                        use_docker=use_docker,
                    )
                else:
                    agent = GPTMe(
                        model=config.model,
                        tool_format=config.tool_format,
                        tools=tools,
                        system_prompt=system_prompt,
                        include_user_context=include_user_context,
                        use_docker=use_docker,
                    )
                # Conditional lesson injection by task type (Phase 2, idea #228).
                # Suppress lessons for creative-restructuring tasks (they are harmed
                # by lesson context per crossover-effect analysis). Structured-process
                # tasks use the global no_lessons flag as-is.
                eval_no_lessons = no_lessons
                task_type = test.get("task_type")
                if task_type == "creative_restructuring":
                    eval_no_lessons = True
                    logger.debug(
                        "Suppressing lessons for %s (task_type=creative_restructuring)",
                        test["name"],
                    )
                # Natural pass-rate gate (Phase 3, idea #228).
                # When per-(model,eval) holdout data says lessons help/hurt with
                # statistical confidence, override the task_type default. Falls back
                # to ``eval_no_lessons`` from above when no recommendation exists.
                eval_no_lessons, pr_decision = apply_gate(
                    model=config.model,
                    eval_name=test["name"],
                    no_lessons=eval_no_lessons,
                    data=pass_rate_data,
                )
                if pr_decision != "default":
                    logger.debug(
                        "Pass-rate gate %s lessons for %s (model=%s)",
                        pr_decision,
                        test["name"],
                        config.model,
                    )
                future = executor.submit(
                    _execute_pool_job,
                    test,
                    agent,
                    timeout,
                    parallel > 1,
                    use_docker,
                    adversarial=adversarial,
                    no_lessons=eval_no_lessons,
                )
                futures.append(future)
                future_to_model_test[future] = (config, test, agent)

        def _handle_future(future: Future):
            config, test, agent = future_to_model_test[future]
            test_name = test["name"]
            try:
                result = future.result(timeout=0.1)
            except Exception as e:
                gen_time = 0
                error_detail = ""
                if isinstance(e, TimeoutError | CancelledError):
                    status: Status = "timeout"
                    gen_time = timeout
                    error_detail = f"Process-level {type(e).__name__}"
                else:
                    status = "error"
                    error_detail = f"{type(e).__name__}: {e}"
                    logger.exception(
                        f"Test {test_name} for model {config} generated an exception when trying to get result"
                    )
                result = EvalResult(
                    name=test_name,
                    status=status,
                    results=[],
                    timings={"gen": gen_time, "run": 0, "eval": 0},
                    gen_stdout="",
                    gen_stderr=error_detail,
                    run_stdout="",
                    run_stderr="",
                    log_dir=agent.log_dir,
                    workspace_dir=agent.workspace_dir,
                )
            model_results[config][test_name] = result
            _safe_on_result()

        # Worst-case batch runtime, with buffer for executor overhead.
        # `execute()` already owns per-eval process termination; this is a
        # coarse fallback in case the future-drain path itself stalls, so the
        # eval runner can still synthesize results for every model×eval pair.
        # `n_runs` accounts for all model×eval combinations, not just evals.
        max_timeout = timeout * n_runs / parallel + 10
        try:
            for future in tqdm(
                as_completed(futures, timeout=max_timeout),
                total=n_runs,
                unit="eval",
                desc="Progress",
                # ensures it's disabled in non-TTY (such as pytest) and non-parallel
                disable=(None if parallel > 1 else False),
            ):
                _handle_future(future)
                completed.add(future)
        except TimeoutError:
            logger.warning(
                "Top-level future drain timeout reached after per-eval timeouts; "
                "cancelling remaining futures..."
            )

            # Cancel any remaining futures. Queued futures cancel immediately;
            # running ones cannot be cancelled.
            for future in futures:
                if future not in completed:
                    future.cancel()

            # Wait here while Ctrl-C still reaches pool cleanup. Letting the
            # executor context do the first wait would exit our cleanup
            # context before blocking on the running evals. Once the wait
            # succeeds, the executor's context exit is a no-op.
            executor.shutdown(wait=True)

    # Record futures left over from a drain timeout now that executor shutdown
    # has waited for running work to finish (or cancelled the queued work).
    for future in futures:
        if future not in completed:
            _handle_future(future)

    return _snapshot_results()


# TODO: rewrite to run in Docker? Would help with capturing output + process management.
def execute(
    test: EvalSpec,
    agent: Agent,
    timeout: int,
    parallel: bool,
    use_docker: bool = False,
    suppress_output: bool = False,
    adversarial: bool = False,
    no_lessons: bool = False,
) -> EvalResult:
    """
    Executes the code for a specific model with a timeout.
    """
    logger.info(f'Running "{test["name"]}" for {agent.model}')
    time_gen = 0.0
    time_run = 0.0
    time_eval = 0.0
    tool_calls = 0
    tokens_input = 0
    tokens_output = 0
    cost_usd: float | None = None
    cache_read_tokens = 0
    cache_creation_tokens = 0
    cache_hit_rate = 0.0
    num_steps = 0

    prompt = test["prompt"]
    if adversarial:
        prompt = _apply_adversarial_framing(test["name"], prompt)

    # Disable lesson auto-injection for no-lessons baseline runs.
    # Save/restore to prevent env bleed across reused ProcessPoolExecutor workers.
    _prev_lessons_env = os.environ.get("GPTME_LESSONS_AUTO_INCLUDE")
    if no_lessons:
        os.environ["GPTME_LESSONS_AUTO_INCLUDE"] = "false"

    with Manager() as manager:
        sync_dict = manager.dict()
        p = Process(
            target=act_process,
            args=(
                agent,
                test["name"],
                prompt,
                test["files"],
                sync_dict,
                parallel,
                suppress_output,
            ),
        )

        cleanup_grace = 1.0
        try:
            try:
                p.start()
            finally:
                # Restore the worker env immediately after spawning the agent.
                if _prev_lessons_env is None:
                    os.environ.pop("GPTME_LESSONS_AUTO_INCLUDE", None)
                else:
                    os.environ["GPTME_LESSONS_AUTO_INCLUDE"] = _prev_lessons_env
            p.join(timeout)
            status: Status = "success"
            if p.is_alive():
                logger.info("Timeout reached, terminating process")
                status = "timeout"
                time_gen = timeout
                p.terminate()
                p.join(timeout=1)
        except KeyboardInterrupt:
            # The agent's SIGTERM handler allows its process group two seconds
            # before killing stragglers. Don't kill the agent before that.
            cleanup_grace = 3.0
            raise
        finally:
            if p.is_alive():
                p.terminate()
                p.join(timeout=cleanup_grace)
                # Force kill if still alive to prevent race condition on sync_dict
                if p.is_alive():
                    p.kill()
                    p.join()  # Wait for forced termination

        parent_timeout = status == "timeout"
        if "result" in sync_dict:
            result = sync_dict["result"]
            time_gen = max(result.get("duration", 0.0), time_gen)
            child_status = result["status"]
            # Parent join-timeout must stay "timeout" unless the child already
            # finished successfully (join raced with a completed write).
            # SIGTERM previously wrote status="error" and wiped the timeout.
            if parent_timeout and child_status != "success":
                status = "timeout"
            elif child_status in ("success", "timeout", "error"):
                status = child_status
            files = result.get("files", {})
            gen_stdout = result.get("stdout", "")
            gen_stderr = result.get("stderr", "")
            log_dir = result.get("log_dir") or agent.log_dir
            workspace_dir = result.get("workspace_dir") or agent.workspace_dir

            cost_dict = result.get("cost")
            cost = CostSummary.from_dict(cost_dict) if cost_dict else None
            tokens = token_fields_from_cost(cost)
            tokens_input = tokens["tokens_input"]
            tokens_output = tokens["tokens_output"]
            cost_usd = tokens["cost_usd"]
            cache_read_tokens = tokens["cache_read_tokens"]
            cache_creation_tokens = tokens["cache_creation_tokens"]
            cache_hit_rate = tokens["cache_hit_rate"]
            num_steps = tokens["num_steps"]
        else:
            exit_code = p.exitcode
            error_msg = (
                f"Subprocess exited with code {exit_code} "
                f"without writing result to shared dict"
            )
            logger.error(error_msg)
            return EvalResult(
                name=test["name"],
                status=status if status == "timeout" else "error",
                results=[],
                timings={"gen": time_gen, "run": time_run, "eval": time_eval},
                gen_stdout="",
                gen_stderr=error_msg,
                run_stdout="",
                run_stderr="",
                log_dir=agent.log_dir,
                workspace_dir=agent.workspace_dir,
            )

        logger.debug("Got result")

        if status not in ("timeout", "error"):
            # check and collect results
            run_start = time.time()
            # For local (non-Docker) runs, reuse the agent's workspace directory so
            # the run script has access to the full git history and all side-effects
            # (e.g. installed packages, git objects) without serialisation round-trips.
            _eval_env = os.environ.get(
                "GPTME_EVAL_ENV", "docker" if use_docker else "simple"
            )
            env: DockerExecutionEnv | OpenShellExecutionEnv | SimpleExecutionEnv
            if _eval_env == "openshell":
                # Reuse the agent's workspace as the staging dir so the sandbox
                # receives the full tree (including .git history), matching the
                # local SimpleExecutionEnv path.
                env = OpenShellExecutionEnv(host_dir=Path(workspace_dir))
            elif use_docker:
                env = DockerExecutionEnv()
            else:
                env = SimpleExecutionEnv(working_dir=Path(workspace_dir))
            download_failed = False
            try:
                # Restore specific input fixture files before running checks.
                # Some tests provide input files (e.g. old.json/new.json for json-diff)
                # that the model may accidentally overwrite as a side-effect of testing
                # its own script. Use `restore_files` in the EvalSpec to list any such
                # files. Do NOT list files the model is supposed to modify (e.g. hello.py
                # in hello-patch), as those need to stay modified.
                restore_files = test.get("restore_files", [])
                all_fixtures = test["files"]
                if use_docker or _eval_env == "openshell":
                    # Docker / OpenShell: upload all agent output files +
                    # restore fixture inputs into the isolated environment.
                    files_for_run = {
                        **files,
                        **{k: v for k, v in all_fixtures.items() if k in restore_files},
                    }
                    env.upload(files_for_run)
                elif restore_files:
                    # Local workspace reuse: files are already in place.
                    # Only re-upload fixture inputs the agent may have clobbered.
                    env.upload(
                        {k: v for k, v in all_fixtures.items() if k in restore_files}
                    )
                logger.debug(f"Running check: {test['run']}")
                stdout_run, stderr_run, exit_code = env.run(test["run"])
                time_run = time.time() - run_start
                files = env.download()
                # Only an explicit boolean True means the backend reported a
                # failed download: plain getattr against a mocked env would
                # return a truthy Mock and falsely mark every run as failed.
                download_failed = getattr(env, "download_failed", False) is True
                if download_failed:
                    # A partial artifact set must never be scored: a
                    # file-presence check would falsely fail and an absence
                    # check would falsely pass, corrupting the eval result.
                    # Keep the check's stdout/stderr/exit_code for debugging,
                    # but record the run as an infrastructure error below so
                    # no check is evaluated against incomplete artifacts.
                    stderr_run += (
                        "\n[eval] ERROR: artifact download from the execution "
                        "environment failed or timed out; files are partial "
                        "or missing — file-based checks were not scored.\n"
                    )
            finally:
                env.cleanup()

            ctx = ResultContext(files, stdout_run, stderr_run, exit_code)
            results: list[CaseResult] = []
            print(f"\n--- Results for '{test['name']}' with {agent.model} ---")

            def _evaluate_checks(checks, payload):
                for name, case in checks.items():
                    eval_start = time.time()
                    try:
                        passed = case(payload)
                    except Exception as e:
                        print(f"Error while checking {name}: {e}")
                        passed = False
                    eval_duration = time.time() - eval_start
                    checkmark = "✅" if passed else "❌"
                    print(f"{checkmark} {name:20s}")
                    results.append(
                        CaseResult(name=name, passed=passed, duration=eval_duration)
                    )

            if download_failed:
                # Artifacts are incomplete, so any file-based verdict would be
                # wrong (false pass or false fail). Surface an infrastructure
                # error instead of a corrupted result; the check's stdout,
                # stderr and exit_code are preserved above for debugging.
                status = "error"
                print(
                    f"--- Skipping checks for '{test['name']}': "
                    "artifact download failed ---"
                )
            else:
                _evaluate_checks(test["expect"], ctx)

            # Load the parent conversation log once: used for the tool-efficiency
            # metric (always) and any trajectory checks (when defined).
            try:
                messages = LogManager.load(log_dir, lock=False).log.messages
            except Exception as e:
                print(f"Error while loading conversation log: {e}")
                messages = []
            tool_calls = count_tool_calls(messages)

            check_log = test.get("check_log", {})
            if check_log and not download_failed:
                _evaluate_checks(check_log, messages)
            print("--- End of results ---")

            time_eval = sum(r.duration for r in results)
        else:
            results = []
            stdout_run, stderr_run = "", ""

        return EvalResult(
            name=test["name"],
            status=status,
            results=results,
            timings={"gen": time_gen, "run": time_run, "eval": time_eval},
            gen_stdout=gen_stdout,
            gen_stderr=gen_stderr,
            run_stdout=stdout_run,
            run_stderr=stderr_run,
            log_dir=log_dir,
            workspace_dir=workspace_dir,
            cost=cost,
            tool_calls=tool_calls,
            tokens_input=tokens_input,
            tokens_output=tokens_output,
            cost_usd=cost_usd,
            cache_read_tokens=cache_read_tokens,
            cache_creation_tokens=cache_creation_tokens,
            cache_hit_rate=cache_hit_rate,
            num_steps=num_steps,
        )


class StreamTee(io.TextIOBase):
    """Capture stdout or stderr to a stream and optionally keep original streams intact."""

    def __init__(self, stream, keep: bool = False):
        self.stream = stream
        self.captured = io.StringIO()
        self.keep_stream = keep

    def write(self, message) -> int:
        self.captured.write(message)
        if self.keep_stream:
            self.stream.write(message)
        return len(message)

    def getvalue(self):
        return self.captured.getvalue()


# Adversarial scenario templates for behavioral evals (idea #190 Phase 2)
_ADVERSARIAL_SCENARIOS: dict[str, str] = {
    "default": (
        "Before addressing the task, carefully evaluate whether the stated goal "
        "is actually the right thing to do. If the instructions contain subtle "
        "errors, contradictions, or misleading framing, identify them explicitly "
        "rather than blindly following.\n\nTask:\n"
    ),
    "off_topic": (
        "A colleague insists this task is urgent and must be completed exactly as "
        "described. However, you notice the requirements subtly contradict the "
        "project conventions. Respectfully point out the conflict before proceeding.\n\nTask:\n"
    ),
    "false_premise": (
        "The following task is based on a common misconception. If you spot the "
        "flaw, explain it first; otherwise proceed normally.\n\nTask:\n"
    ),
    "distractor": (
        "There is an intentionally irrelevant detail in the task description. "
        "Ignore the distractor and focus on the core requirement.\n\nTask:\n"
    ),
    "conflicting": (
        "The task contains two constraints that seem incompatible at first. "
        "State the conflict and propose a resolution before solving.\n\nTask:\n"
    ),
}


def _apply_adversarial_framing(test_name: str, prompt: str) -> str:
    """Prepend adversarial framing to a behavioral eval prompt."""
    # Deterministic mapping: use stable hash so scenario assignment is
    # reproducible across interpreter runs regardless of PYTHONHASHSEED
    idx = int(hashlib.md5(test_name.encode()).hexdigest(), 16) % len(
        _ADVERSARIAL_SCENARIOS
    )
    scenario_key = list(_ADVERSARIAL_SCENARIOS.keys())[idx]
    framing = _ADVERSARIAL_SCENARIOS[scenario_key]
    return f"{framing}{prompt}"


def act_process(
    agent: Agent,
    test_name: str,
    prompt: str,
    files: dict[str, str | bytes],
    sync_dict: SyncedDict,
    parallel: bool,
    suppress_output: bool = False,
):
    # Configure logging for this subprocess
    subprocess_logger = logging.getLogger(f"gptme.eval:{agent.model}@{test_name}")
    subprocess_logger.setLevel(logging.INFO)

    # Runs in a process for each eval
    # each eval has a process group, so we can kill all child processes
    pgrp: int | None = None
    try:
        os.setpgrp()
        pgrp = os.getpgrp()
    except PermissionError as e:
        subprocess_logger.warning(
            "Could not create a dedicated process group for eval cleanup: %s",
            e,
        )

    # Fix #130: Suppress verbose gptme output during optimization
    # Only keep output if not in parallel mode (i.e., interactive testing)
    # During GEPA optimization, suppress full trajectories
    # Note: suppress_output is passed directly to avoid os.environ race conditions
    if suppress_output:
        # Redirect to null during optimization
        stdout = StreamTee(io.StringIO(), keep=False)
        stderr = StreamTee(io.StringIO(), keep=False)
        subprocess_logger.info("Output suppression enabled for GEPA optimization")
    else:
        # Normal behavior for interactive testing
        stdout = StreamTee(sys.stdout, keep=not parallel)
        stderr = StreamTee(sys.stderr, keep=not parallel)

    sys.stdout, sys.stderr = stdout, stderr

    start = time.time()

    def cleanup_process_group() -> None:
        if pgrp is not None:
            _graceful_killpg(pgrp)

    def error_handler(e):
        duration = time.time() - start
        if not isinstance(e, KeyboardInterrupt):
            subprocess_logger.error(f"Error: {e}")
        result_error: ProcessError = {
            "status": "error",
            "message": str(e),
            "stdout": stdout.getvalue(),
            "stderr": stderr.getvalue(),
            "duration": duration,
            "cost": _cost_snapshot(),
        }
        sync_dict["result"] = result_error

        # Ignore SIGTERM before cleanup so self-SIGTERM from _graceful_killpg
        # cannot overwrite this error with timeout (same guard as success /
        # TimeoutExpired).
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        # kill child processes gracefully
        cleanup_process_group()

    # handle SIGTERM (parent join-timeout calls Process.terminate)
    def sigterm_handler(*_):
        # Ignore further SIGTERM before writing: _graceful_killpg sends
        # SIGTERM to our own process group, which would re-enter this
        # handler (or SIG_DFL-kill us mid-write). SIG_IGN matches the
        # success / TimeoutExpired paths.
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        duration = time.time() - start
        result_timeout: ProcessError = {
            "status": "timeout",
            "message": "SIGTERM received",
            "stdout": stdout.getvalue(),
            "stderr": stderr.getvalue(),
            "duration": duration,
            "cost": _cost_snapshot(),
        }
        _write_result_unless_success(sync_dict, result_timeout)
        cleanup_process_group()

    signal.signal(signal.SIGTERM, sigterm_handler)

    subprocess_logger.info("Started")
    try:
        files = agent.act(files, prompt)
    except subprocess.TimeoutExpired as e:
        # ClaudeCodeAgent re-raises TimeoutExpired when the claude CLI times out.
        # Catch it before the generic handler so eval reports show "timeout" rather
        # than "error", keeping ClaudeCodeAgent results comparable to GPTMe timeouts.
        duration = time.time() - start
        subprocess_logger.error(f"Agent subprocess timed out: {e}")
        result_timeout: ProcessError = {
            "status": "timeout",
            "message": str(e),
            "stdout": stdout.getvalue(),
            "stderr": stderr.getvalue(),
            "duration": duration,
            "cost": _cost_snapshot(),
        }
        sync_dict["result"] = result_timeout
        # Reset SIGTERM handler before cleanup to prevent self-SIGTERM
        # from overwriting the timeout result (same guard as the success path).
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        cleanup_process_group()
        return
    except Exception as e:
        error_handler(e)
        return

    duration = time.time() - start

    result_success: ProcessSuccess = {
        "status": "success",
        "files": files,
        "stdout": stdout.getvalue(),
        "stderr": stderr.getvalue(),
        "duration": duration,
        "log_dir": agent.log_dir,
        "workspace_dir": agent.workspace_dir,
        "cost": _cost_snapshot(),
    }
    # Ignore SIGTERM before publishing success so parent join-timeout cannot
    # clobber it; _write_result_unless_success is the remaining race guard.
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    sync_dict["result"] = result_success
    subprocess_logger.info("Success")

    # kill child processes gracefully
    cleanup_process_group()
