import logging
import shutil
import subprocess
import time
from copy import copy
from pathlib import Path
from tempfile import mkdtemp

from gptme.eval.agents import Agent
from gptme.eval.cost import get_eval_costs, token_fields_from_cost
from gptme.eval.types import CaseResult, EvalResult
from gptme.util.cost_tracker import CostTracker
from gptme.util.git_cmd import GIT_CMD

from .retrieval import retrieve_files_for_prompt
from .utils import (
    KEY_INSTANCE_ID,
    KEY_MODEL,
    KEY_PATCH,
    append_prediction,
    get_file_spans_from_patch,
    load_existing_predictions,
    load_instances,
    setup_swebench_repo,
)

logger = logging.getLogger(__name__)


def run_swebench_evaluation(
    agent: Agent,
    dataset_name: str = "princeton-nlp/SWE-bench_Lite",
    split: str = "test",
    instance_ids: list[str] | None = None,
    repo_base_dir: str | None = None,
    output_dir: str | Path | None = None,
    resume: bool = False,
    retrieval_strategy: str = "none",
) -> tuple[list[EvalResult], Path]:
    """Run SWE-bench evaluation, returning results and path to predictions JSONL.

    The predictions JSONL file can be fed to the official SWE-bench harness::

        python -m swebench.harness.run_evaluation \\
            --predictions_path predictions.jsonl \\
            --run_id my_run \\
            --dataset_name princeton-nlp/SWE-bench_Lite

    Args:
        agent: The agent to evaluate.
        dataset_name: HuggingFace dataset name.
        split: Dataset split to use.
        instance_ids: Specific instance IDs to evaluate, or None for all.
        repo_base_dir: Base directory to clone repos into.
        output_dir: Directory to write predictions.jsonl; defaults to ./runs/swebench.
        resume: If True, skip instances already present in predictions.jsonl.
        retrieval_strategy: File retrieval strategy passed to each evaluate_instance call.
            - "none" (default): plain problem statement, no retrieval.
            - "grep-embed": two-stage retrieval — keyword-grep to localize files,
              then embed their contents directly in the prompt. This eliminates the
              agent's exploration phase by giving it the relevant code upfront.

    Returns:
        (results, predictions_path) tuple.
    """
    logger.info(
        f"Starting SWE-bench evaluation with dataset: {dataset_name}, split: {split}"
    )
    instances = load_instances(dataset_name, split)

    if instance_ids:
        logger.info(f"Filtering instances to: {instance_ids}")
        instances = {id: instances[id] for id in instance_ids if id in instances}

    if output_dir is None:
        output_dir = Path("runs/swebench")
    predictions_path = Path(output_dir) / "predictions.jsonl"

    # Resume: skip instances already evaluated
    skipped = 0
    if resume:
        existing = load_existing_predictions(predictions_path)
        if existing:
            before = len(instances)
            instances = {k: v for k, v in instances.items() if k not in existing}
            skipped = before - len(instances)
            logger.info(
                f"Resuming: {skipped} already evaluated, {len(instances)} remaining"
            )
    elif predictions_path.exists():
        # Without --resume, start fresh — warn so users don't lose progress accidentally
        logger.warning(
            f"Overwriting existing {predictions_path} (use --resume to continue from where you left off)"
        )
        predictions_path.unlink()

    total = len(instances)
    logger.info(f"Evaluating {total} instances")

    results = []
    eval_start = time.time()

    for idx, (instance_id, instance) in enumerate(instances.items(), 1):
        elapsed = time.time() - eval_start
        if idx > 1:
            avg_per_instance = elapsed / (idx - 1)
            remaining = avg_per_instance * (total - idx + 1)
            eta_min = remaining / 60
            logger.info(
                f"[{idx}/{total}] Evaluating {instance_id} "
                f"(elapsed: {elapsed / 60:.1f}m, ETA: {eta_min:.1f}m)"
            )
        else:
            logger.info(f"[{idx}/{total}] Evaluating {instance_id}")

        result, patch = evaluate_instance(
            agent, instance, repo_base_dir, retrieval_strategy=retrieval_strategy
        )
        results.append(result)

        # Write incrementally so progress survives interruption
        prediction = {
            KEY_INSTANCE_ID: instance_id,
            KEY_MODEL: agent.model,
            KEY_PATCH: patch,
        }
        append_prediction(prediction, predictions_path)

    total_time = time.time() - eval_start
    logger.info(
        f"Completed evaluation of {len(results)} instances in {total_time / 60:.1f}m"
        + (f" ({skipped} skipped via --resume)" if skipped else "")
    )
    logger.info(
        f"Predictions written to {predictions_path}. "
        "Run the official harness with:\n"
        f"  python -m swebench.harness.run_evaluation "
        f"--predictions_path {predictions_path} "
        "--run_id gptme_eval "
        f"--dataset_name {dataset_name}"
    )

    return results, predictions_path


def _git(workspace: str | Path, *args: str) -> str:
    return subprocess.run(
        [GIT_CMD, *args],
        cwd=workspace,
        capture_output=True,
        encoding="utf-8",
        errors="replace",
        check=True,
        timeout=60,
    ).stdout


def evaluate_instance(
    agent: Agent,
    instance: dict,
    repo_base_dir: str | None,
    retrieval_strategy: str = "none",
) -> tuple[EvalResult, str]:
    """Run agent on a single SWE-bench instance and capture the generated patch.

    Args:
        agent: The agent to evaluate.
        instance: SWE-bench instance dict (from load_instances).
        repo_base_dir: Base directory for cloned repos.
        retrieval_strategy: Controls how the problem statement is augmented:
            - "none" (default): plain problem statement, no retrieval.
            - "grep-embed": keyword-grep to localize relevant files, then embed
              their contents directly in the prompt (two-stage approach). This
              eliminates the agent's exploration phase — the relevant code is
              provided upfront so the agent can make a targeted edit immediately.

    Returns:
        (EvalResult, patch) where patch is the unified diff produced by the agent.
        The EvalResult uses a file-coverage heuristic for fast feedback; for
        authoritative pass/fail, feed the patch through the official SWE-bench
        harness (``python -m swebench.harness.run_evaluation``).
    """
    instance_id = instance["instance_id"]
    problem_statement = instance["problem_statement"]

    logger.info(f"Evaluating instance: {instance_id} (retrieval: {retrieval_strategy})")
    logger.debug(f"Problem statement: {problem_statement}")

    # Reset cost tracker so each task captures only its own tokens, not
    # accumulated totals from previous tasks in the same sequential loop.
    CostTracker.start_session(f"swebench:{instance_id}")

    start_time = time.time()
    patch = ""
    # Keep the caller's configured agent as a template. Each attempt needs its
    # own checkout and conversation, including retries and failed instances.
    agent = copy(agent)
    try:
        agent.log_dir = Path(mkdtemp(prefix="swebench-", dir=agent.log_dir))
        agent.workspace_dir = agent.log_dir / "workspace"
        logger.info(f"Executing agent for instance {instance_id}")
        repo_dir = setup_swebench_repo(instance, repo_base_dir)
        # Never merge into a previous checkout: removed, ignored and agent-created
        # files (and read-only Git objects) can survive or break the next copy.
        shutil.copytree(repo_dir, agent.workspace_dir)
        base_commit = _git(agent.workspace_dir, "rev-parse", "HEAD").strip()

        # Build the prompt based on retrieval strategy.
        # With "grep-embed": localize relevant files via keyword-grep, then embed
        # their contents directly so the agent can fix the bug without exploring.
        if retrieval_strategy == "grep-embed":
            prompt = retrieve_files_for_prompt(
                Path(agent.workspace_dir),
                problem_statement,
                top_n=3,
            )
        else:
            prompt = problem_statement

        agent.act(None, prompt)
    except Exception as e:
        logger.error(f"Error during agent execution for instance {instance_id}: {e}")
        cost = get_eval_costs()
        return (
            EvalResult(
                name=instance_id,
                status="error",
                results=[],
                timings={"gen": time.time() - start_time, "run": 0, "eval": 0},
                gen_stdout="",
                gen_stderr=str(e),
                run_stdout="",
                run_stderr="",
                log_dir=agent.log_dir,
                workspace_dir=agent.workspace_dir,
                cost=cost,
                **token_fields_from_cost(cost),
            ),
            patch,
        )

    gen_time = time.time() - start_time
    logger.info(
        f"Agent execution completed for instance {instance_id} in {gen_time:.2f} seconds"
    )

    # Capture diff from agent workspace (repo copy). Compare with the commit the
    # agent started from, so what it staged or committed counts too. `git diff`
    # lists the files it created only once they are in the index.
    try:
        try:
            _git(agent.workspace_dir, "add", "--all")
        except subprocess.CalledProcessError as e:
            # E.g. an empty Git repository that the agent created in the workspace
            logger.warning(f"Could not stage new files for {instance_id}: {e.stderr}")
        patch = _git(agent.workspace_dir, "diff", "--binary", base_commit)
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as e:
        logger.warning(
            f"git diff failed for instance {instance_id}; treating as empty patch: {e}"
        )

    # Fast heuristic: check whether the patch touches the expected files.
    # NOTE: This is NOT authoritative — use the official SWE-bench harness for
    #       real pass/fail results.
    logger.info(f"Running file-coverage heuristic for instance {instance_id}")
    eval_start = time.time()
    heuristic_pass = _file_coverage_heuristic(instance, patch)
    eval_time = time.time() - eval_start

    logger.info(
        f"Heuristic check for {instance_id}: {'pass' if heuristic_pass else 'fail'} "
        f"(not authoritative — run official harness for real results)"
    )

    cost = get_eval_costs()
    return (
        EvalResult(
            name=instance_id,
            status="success",
            results=[
                CaseResult(
                    name="file_coverage_heuristic",
                    passed=heuristic_pass,
                    duration=eval_time,
                )
            ],
            timings={"gen": gen_time, "run": 0, "eval": eval_time},
            gen_stdout="",
            gen_stderr="",
            run_stdout=patch,
            run_stderr="",
            log_dir=agent.log_dir,
            workspace_dir=agent.workspace_dir,
            cost=cost,
            **token_fields_from_cost(cost),
        ),
        patch,
    )


def _file_coverage_heuristic(instance: dict, generated_patch: str) -> bool:
    """Fast heuristic: check if the patch touches the expected files.

    This is NOT equivalent to running the SWE-bench test suite. A patch can
    touch all expected files and still fail, or touch different files and pass.
    Use the official harness for authoritative results.
    """
    expected_spans = instance.get("expected_spans")
    if not expected_spans:
        # Without expected_spans we can't do a coverage check; return True
        # so we don't suppress patches that might be correct.
        logger.debug(
            "No 'expected_spans' in instance — skipping file coverage heuristic"
        )
        return True

    generated_spans = get_file_spans_from_patch(generated_patch)

    for file_path in expected_spans:
        if file_path not in generated_spans:
            logger.info(f"File {file_path} not found in generated patch")
            return False

    logger.info("All expected files found in generated patch")
    return True
