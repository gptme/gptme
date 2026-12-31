import contextvars
import hashlib
import importlib
import io
import logging
import logging.handlers
import multiprocessing
import os
import signal
import subprocess
import sys
import time
from collections import defaultdict
from concurrent.futures import (
    CancelledError,
    Future,
    ProcessPoolExecutor,
    TimeoutError,
    as_completed,
)
from concurrent.futures.process import BrokenProcessPool
from multiprocessing import Manager, Process
from pathlib import Path
from typing import TYPE_CHECKING, Any, NamedTuple, TypedDict

from tqdm import tqdm

from ..logmanager import LogManager
from .agents import Agent, GPTMe
from .agents.claude_code import ClaudeCodeAgent, is_claude_code_model
from .cost import CostSummary, get_eval_costs, token_fields_from_cost
from .execenv import DockerExecutionEnv, OpenShellExecutionEnv, SimpleExecutionEnv
from .filestore import FileStore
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
    from multiprocessing.synchronize import Event as MpEvent

    from ..message import Message
    from ..tools import ToolFormat

logger = logging.getLogger(__name__)


class LogForwarding(NamedTuple):
    """Where eval workers send their log records, and at which level.

    ``queue`` must be a ``multiprocessing.Manager().Queue()`` proxy: unlike a
    plain ``multiprocessing.Queue`` it can be pickled as an argument to
    ``ProcessPoolExecutor.submit()``, so it works under every start method.
    """

    # Any: the manager proxy type is not exposed (typeshed: _QueueLike)
    queue: Any
    level: int
    # Explicit per-logger levels set in the parent (e.g. httpx=WARNING): spawn
    # and forkserver workers do not inherit them, and the listener replays
    # records without re-checking the parent's logger levels.
    logger_levels: dict[str, int] = {}


def _configure_worker_logging(
    cli_logging: bool, log_forwarding: LogForwarding | None = None
) -> None:
    """Restore CLI-owned logging in spawn/forkserver workers, never library calls.

    The explicit opt-in travels through both process boundaries, since being a
    multiprocessing child alone does not mean the caller owns logging policy.

    With ``log_forwarding`` the worker's root handlers are replaced by a
    ``QueueHandler``, so the parent's own handlers format and emit every record
    regardless of start method (fork would otherwise duplicate the inherited
    handlers, spawn/forkserver would start with none).
    """
    if log_forwarding is not None:
        root = logging.getLogger()
        root.handlers[:] = [logging.handlers.QueueHandler(log_forwarding.queue)]
        root.setLevel(log_forwarding.level)
        for name, level in log_forwarding.logger_levels.items():
            logging.getLogger(name).setLevel(level)
        return

    if not cli_logging:
        return

    from .main import configure_logging

    configure_logging()


def count_tool_calls(
    messages: list["Message"],
    *,
    tool_format: "ToolFormat | None" = None,
    tools: list[str] | None = None,
) -> int:
    """Count runnable tool calls in a conversation log.

    Mirrors ``execute_msg`` semantics: only assistant messages can run tools,
    and only runnable tool-uses are counted. This is the per-task tool-efficiency
    signal — for equal completion, fewer tool calls is a cheaper, faster session.

    Parsing depends on the loaded tools and the tool format. ``execute()`` runs
    in a worker that never loads tools, so it passes the agent's ``tool_format``
    and ``tools`` (``None`` = default set); they are loaded in an isolated
    context that does not leak into the caller. MCP servers are not started,
    so MCP tool calls are not counted. Without ``tool_format`` the caller's
    context is used as-is.
    """
    from ..tools import ToolUse, clear_tools, init_tools
    from ..tools.base import set_tool_format

    def count() -> int:
        return sum(
            1
            for msg in messages
            if msg.role == "assistant"
            for tu in ToolUse.iter_from_content(msg.content)
            if tu.is_runnable
        )

    if tool_format is None:
        return count()

    def count_isolated() -> int:
        try:
            clear_tools()
            set_tool_format(tool_format)
            init_tools(tools, include_mcp=False)
        except Exception as e:
            # Best-effort metric: a tools list the worker cannot load must not
            # fail the eval after its checks already ran. Fall back to parsing
            # with whatever loaded (possibly nothing), still in this isolated
            # context so the caller's tool state is untouched.
            print(f"Warning: tool loading failed while counting tool calls: {e}")
        return count()

    return contextvars.copy_context().run(count_isolated)


class EvalInterrupted(KeyboardInterrupt):
    """Ctrl-C stopped ``run_evals``; ``results`` holds the evals that finished."""

    def __init__(self, results: dict[ModelConfig, list[EvalResult]]) -> None:
        super().__init__("eval run interrupted")
        self.results = results


class _SkippedAfterInterrupt(Exception):
    """A prefetched eval was not started because the run was interrupted."""


class _KeepResultsOnExitInterrupt:
    """Wrap an executor so Ctrl-C while ``__exit__`` waits for workers is recorded.

    A second Ctrl-C (the cancel banner invites one) lands in the executor's
    ``shutdown(wait=True)``, outside ``run_evals``' handler. Without this it would
    skip the collection step and discard every finished result (gptme/gptme#5902).
    """

    def __init__(self, executor: ProcessPoolExecutor) -> None:
        self.executor = executor
        self.interrupted = False

    def __enter__(self) -> ProcessPoolExecutor:
        return self.executor.__enter__()

    def __exit__(self, *exc_info) -> bool | None:
        try:
            return self.executor.__exit__(*exc_info)
        except KeyboardInterrupt:
            self.interrupted = True
            return False


# Set in ``run_evals`` and in every worker (via the pool initializer). Workers
# raise it when their eval is hit by Ctrl-C, and check it before starting one.
_interrupt_event: "MpEvent | None" = None


class _WorkerTerminated(BaseException):
    """SIGTERM reached a worker mid-eval; unwind so ``execute``'s cleanup runs."""


_in_eval = False
# The current eval is already unwinding from a stop signal. Raising again would
# cut ``execute``'s cleanup short and orphan its eval and Manager processes.
_unwinding = False
_terminated = False


def _on_worker_sigint(signum: int, frame) -> None:
    global _unwinding
    if _in_eval:
        if _unwinding:
            return
        _unwinding = True
    elif _terminated:
        # Between the eval unwinding and ``_run_eval_worker`` acting on SIGTERM.
        os._exit(128 + signal.SIGTERM)
    raise KeyboardInterrupt


def _on_worker_sigterm(signum: int, frame) -> None:
    global _unwinding, _terminated
    if not _in_eval:
        os._exit(128 + signum)
    _terminated = True  # ``_run_eval_worker`` exits once the eval has unwound
    if not _unwinding:
        _unwinding = True
        raise _WorkerTerminated


def _init_worker(event: "MpEvent") -> None:
    global _interrupt_event
    _interrupt_event = event
    if multiprocessing.parent_process() is not None:
        # ``run_evals`` terminates leftover workers after Ctrl-C. The default
        # SIGTERM would skip ``execute``'s ``finally`` and orphan its eval
        # process group, which keeps making paid model calls.
        signal.signal(signal.SIGTERM, _on_worker_sigterm)
        # A caller that started the run with SIGINT ignored (``nohup``, a
        # background job in a non-interactive shell) shielded it from Ctrl-C.
        if signal.getsignal(signal.SIGINT) is not signal.SIG_IGN:
            signal.signal(signal.SIGINT, _on_worker_sigint)


def _run_eval_worker(*args, **kwargs) -> "EvalResult":
    """Run ``execute`` unless Ctrl-C already stopped the run.

    ``ProcessPoolExecutor`` moves ``max_workers + 1`` queued evals into its call
    queue and marks them running, so ``Future.cancel()`` cannot stop them. After
    Ctrl-C a worker would otherwise unwind and start the next prefetched eval
    with no pending SIGINT (gptme/gptme#5902).
    """
    global _in_eval, _unwinding
    if _interrupt_event is not None and _interrupt_event.is_set():
        raise _SkippedAfterInterrupt
    _unwinding = False
    _in_eval = True
    try:
        return execute(*args, **kwargs)
    except KeyboardInterrupt:
        if _interrupt_event is not None:
            _interrupt_event.set()
        raise
    finally:
        _in_eval = False
        if _terminated:
            # ``execute`` has cleaned up; exit rather than let the pool loop on.
            os._exit(128 + signal.SIGTERM)


def _stop_process(process, grace_period: float = 10) -> bool:
    """Terminate ``process``, killing it after ``grace_period`` seconds.

    Returns whether Ctrl-C arrived meanwhile. ``run_evals`` still holds the
    finished results at that point, so it must not escape as a bare
    ``KeyboardInterrupt`` (gptme/gptme#5902). Keep waiting instead of killing
    early, which would skip the worker's cleanup.
    """
    interrupted = False
    deadline = time.monotonic() + grace_period
    while True:
        try:
            process.terminate()
            process.join(timeout=max(0, deadline - time.monotonic()))
            if process.is_alive():
                process.kill()
                process.join()
            return interrupted
        except KeyboardInterrupt:
            interrupted = True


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
    """Terminate a process group with SIGTERM, then SIGKILL after a grace period.

    ``act_process`` leads the group it cleans up, so it first moves back to its
    parent's group: otherwise it would wait for itself and then SIGKILL itself.
    ``pgrp`` is its own PID, which stays reserved while it lives, so signals to
    the group can't reach unrelated processes.

    This is terminal teardown and it takes over the exit status of the group's
    children: ``waitpid(-pgrp)`` reaps every exited member, including children
    the agent holds as ``subprocess.Popen``. A later ``wait()``/``poll()`` on
    one gets ECHILD, which Python reports as status 0, so a child that failed
    reads as a success. Its only caller, ``act_process``, runs it after the
    eval result is stored and reads no child status afterwards. The local shell
    of ``execenv`` starts its own session and is outside the group. Its
    ``docker exec`` clients are in the group, but their status is read before
    ``act()`` returns. Read a status before calling this if a caller ever needs it.
    """
    try:
        if os.getpgrp() == pgrp:
            try:
                os.setpgid(0, os.getpgid(os.getppid()))
            except OSError:
                # Intentional fallback (e.g. after a session change or when
                # the parent is gone): we stay in the group and signal it with
                # ourselves. Callers have ignored SIGTERM and published their
                # result, so the group never empties and the final SIGKILL
                # below ends us after the grace period, with the children.
                # Covered by tests/test_eval_killpg.py (gptme/gptme#7878).
                pass

        os.killpg(pgrp, signal.SIGTERM)
        deadline = time.time() + grace_period
        while time.time() < deadline:
            # Unreaped children would keep the group alive
            try:
                while os.waitpid(-pgrp, os.WNOHANG)[0]:
                    pass
            except ChildProcessError:
                pass
            os.killpg(pgrp, 0)  # raises once the group is empty
            time.sleep(0.05)
    except (ProcessLookupError, PermissionError):
        pass  # nothing left that we can signal
    finally:
        # Ctrl-C can interrupt cleanup after the worker rejoins the parent's
        # group. End any stubborn children before allowing it to unwind.
        try:
            os.killpg(pgrp, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            pass


class SyncedDict(TypedDict):
    result: ProcessResult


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
    cli_logging: bool = False,
    log_forwarding: LogForwarding | None = None,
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
        cli_logging: Restore gptme-eval's logging in workers. Leave False for
            library callers and when an embedding application owns logging.
        log_forwarding: Forward worker log records to the caller's root
            handlers through this queue (see ``LogForwarding``).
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
    parallel = min(n_runs, parallel)
    # Children that exist before the run belong to the caller (e.g. the
    # log-forwarding SyncManager); the final sweep must leave them alone.
    preexisting_children = set(multiprocessing.active_children())
    interrupt_event = multiprocessing.Event()
    pool_guard = _KeepResultsOnExitInterrupt(
        ProcessPoolExecutor(
            parallel, initializer=_init_worker, initargs=(interrupt_event,)
        )
    )
    with pool_guard as executor:
        futures = []
        future_to_model_test: dict[Future, tuple[ModelConfig, EvalSpec, Agent]] = {}
        submit_interrupted = False
        try:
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
                        _run_eval_worker,
                        test,
                        agent,
                        timeout,
                        parallel > 1,
                        use_docker,
                        adversarial=adversarial,
                        no_lessons=eval_no_lessons,
                        cli_logging=cli_logging,
                        log_forwarding=log_forwarding,
                    )
                    future_to_model_test[future] = (config, test, agent)
                    futures.append(future)
        except KeyboardInterrupt:
            # Ctrl-C while agents are still being created and evals submitted:
            # workers may already have finished earlier ones. Collect those
            # below instead of letting a bare KeyboardInterrupt skip
            # ``write_results`` (gptme/gptme#6815 review).
            logger.warning("Interrupted while submitting evals; cancelling...")
            submit_interrupted = True
            interrupt_event.set()
            for future in futures:
                future.cancel()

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

        # Worst-case batch runtime, with buffer for executor overhead.
        # `execute()` already owns per-eval process termination; this is a
        # coarse fallback in case the future-drain path itself stalls, so the
        # eval runner can still synthesize results for every model×eval pair.
        # `n_runs` accounts for all model×eval combinations, not just evals.
        max_timeout = timeout * n_runs / parallel + 10
        completed = set()
        interrupted = submit_interrupted
        try:
            for future in tqdm(
                # Already interrupted: skip the drain; the leftover loop below
                # records whatever finished.
                as_completed([] if interrupted else futures, timeout=max_timeout),
                total=n_runs,
                unit="eval",
                desc="Progress",
                # ensures it's disabled in non-TTY (such as pytest) and non-parallel
                disable=(None if parallel > 1 else False),
            ):
                _handle_future(future)
                completed.add(future)
        except KeyboardInterrupt:
            # Keep what already finished (gptme/gptme#5902). Queued evals are
            # cancelled; prefetched ones that cannot be cancelled see the event
            # and skip. Shutdown waits for the running ones, which receive the
            # same terminal SIGINT.
            logger.warning("Interrupted; cancelling evals that have not started...")
            interrupted = True
            interrupt_event.set()
            for future in futures:
                future.cancel()
        except TimeoutError:
            logger.warning(
                "Top-level future drain timeout reached after per-eval timeouts; "
                "cancelling remaining futures..."
            )

            # Cancel any remaining futures. Queued futures cancel immediately;
            # running ones cannot be cancelled. The executor waits for those on
            # shutdown, so collect their real results below instead of
            # synthesizing a timeout before they finish.
            for future in futures:
                if future not in completed:
                    future.cancel()

    interrupted = interrupted or pool_guard.interrupted
    if interrupted:
        # Ctrl-C reaches every pool worker. An idle one dies, the executor fails
        # all pending evals with BrokenProcessPool; a busy one sets the interrupt
        # event, so its next prefetched eval raises _SkippedAfterInterrupt.
        # ``as_completed`` may have handed either over before the parent saw
        # KeyboardInterrupt. Those evals never ran, so drop the "error" rows
        # recorded for them (gptme/gptme#6809).
        for future in completed:
            if not future.cancelled() and isinstance(
                future.exception(), (_SkippedAfterInterrupt, BrokenProcessPool)
            ):
                config, test, _ = future_to_model_test[future]
                model_results[config].pop(test["name"], None)

    # Record futures left over from a drain timeout now that executor shutdown
    # has waited for running work to finish (or cancelled the queued work).
    for future in futures:
        if future in completed:
            continue
        if interrupted and (
            future.cancelled()
            or not future.done()
            # A worker hit by the same SIGINT re-raises KeyboardInterrupt.
            or not isinstance(future.exception(), (Exception, type(None)))
            # Prefetched evals that skipped, or ones failed by a pool that broke
            # because Ctrl-C killed an idle worker: neither ran to a result.
            or isinstance(
                future.exception(), (_SkippedAfterInterrupt, BrokenProcessPool)
            )
        ):
            continue  # never ran, unfinished or interrupted: no result to record
        _handle_future(future)

    # Ensure all processes are terminated. Workers unwind ``execute`` on SIGTERM
    # (see ``_init_worker``), so give them time to stop their eval processes.
    for process in multiprocessing.active_children():
        if process in preexisting_children:
            continue
        interrupted = _stop_process(process) or interrupted

    model_results_final: dict[ModelConfig, list[EvalResult]] = defaultdict(list)
    for config in sorted(model_results, key=str):
        # sort results by test order
        model_results_final[config] = sorted(
            model_results[config].values(),
            key=lambda result: [test["name"] for test in evals].index(result.name),
        )

    if interrupted:
        raise EvalInterrupted(model_results_final)
    return model_results_final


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
    cli_logging: bool = False,
    log_forwarding: LogForwarding | None = None,
) -> EvalResult:
    """
    Executes the code for a specific model with a timeout.
    """
    _configure_worker_logging(cli_logging and not suppress_output, log_forwarding)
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
                cli_logging,
                log_forwarding,
            ),
        )

        try:
            p.start()
        finally:
            # Restore parent env immediately after fork; child already has its own copy.
            if _prev_lessons_env is None:
                os.environ.pop("GPTME_LESSONS_AUTO_INCLUDE", None)
            else:
                os.environ["GPTME_LESSONS_AUTO_INCLUDE"] = _prev_lessons_env
        try:
            p.join(timeout)
            status: Status = "success"
            if p.is_alive():
                logger.info("Timeout reached, terminating process")
                status = "timeout"
                time_gen = timeout
                p.terminate()
                p.join(timeout=1)
        finally:
            if p.is_alive():
                p.terminate()
                p.join(timeout=1)
                # Force kill if still alive to prevent race condition on sync_dict
                if p.is_alive():
                    # The handler may be stuck in workspace cleanup before its
                    # group teardown. Kill its dedicated group from the parent
                    # too, but never signal an inherited group if setpgrp failed.
                    try:
                        if p.pid is not None and os.getpgid(p.pid) == p.pid:
                            os.killpg(p.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass  # The worker already exited.
                    p.kill()
                    # Its children may ignore SIGTERM. If the worker has no group,
                    # this raises: POSIX gives no process a PID that an existing
                    # group uses, and join() hasn't freed this one yet.
                    if p.pid is not None:
                        try:
                            os.killpg(p.pid, signal.SIGKILL)
                        except (ProcessLookupError, PermissionError):
                            pass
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
            tool_calls = count_tool_calls(
                messages, tool_format=agent.tool_format, tools=agent.tools
            )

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
    cli_logging: bool = False,
    log_forwarding: LogForwarding | None = None,
):
    # Only the CLI may opt in; library children must not acquire root handlers.
    _configure_worker_logging(cli_logging and not suppress_output, log_forwarding)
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
    #
    # Forced-termination guarantees (see "Timeouts" in docs/evals.rst):
    #
    # - Kept: what ``stdout``/``stderr`` (``StreamTee``) captured before the
    #   signal, the cost snapshot, and the duration. They are written to
    #   ``sync_dict`` first, so a later kill cannot lose them.
    # - Best-effort cleanup: ``FileStore`` temp directories this process created.
    #   Their ``atexit`` hook never runs, because the process ends by SIGKILL.
    #   Descendants can still write; filesystem errors or the parent's SIGKILL
    #   deadline can leave directories behind.
    # - Lost: ``finally`` blocks and ``atexit`` callbacks, and anything still
    #   in a userspace buffer (an unflushed ``open()``, a subprocess's stdio).
    #   Running arbitrary callbacks here could hang on the agent's own locks
    #   or let the agent resume, and the parent kills this process anyway
    #   after about a second.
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
        try:
            FileStore._cleanup_all()
        except Exception:
            subprocess_logger.exception("Temp workspace cleanup failed")
        cleanup_process_group()
        # The result is stored in the parent's manager by now. Returning would
        # resume the agent, which could then report a success.
        os._exit(128 + signal.SIGTERM)

    signal.signal(signal.SIGTERM, sigterm_handler)
    # Don't inherit the pool worker's handler, which ignores repeated SIGINTs.
    # A SIGINT that was ignored from the start stays ignored.
    if signal.getsignal(signal.SIGINT) is _on_worker_sigint:
        signal.signal(signal.SIGINT, signal.default_int_handler)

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
