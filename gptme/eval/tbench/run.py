"""
CLI for running Terminal-Bench evaluations with gptme.

This provides a convenient wrapper around terminal-bench's `tb run` command,
pre-configured to use the gptme agent adapter.
"""

from __future__ import annotations

import shlex
import shutil
import subprocess
import sys

import click

from . import DEFAULT_DATASET, DEFAULT_MODEL, INSTALL_COMMANDS


@click.command()
@click.option(
    "--model",
    "-m",
    default=DEFAULT_MODEL,
    show_default=True,
    help="Model to use.",
)
@click.option(
    "--dataset",
    default=DEFAULT_DATASET,
    show_default=True,
    help="Terminal-Bench dataset, as name==version.",
)
@click.option("--task", "-t", multiple=True, help="Task ID(s) to run. Omit to run all.")
@click.option(
    "--n-trials", default=1, show_default=True, help="Number of trials per task."
)
@click.option(
    "--output-dir",
    default="runs/tbench",
    show_default=True,
    help="Directory for results.",
)
@click.option("--verbose", "-v", is_flag=True, help="Verbose output.")
def main(
    model: str,
    dataset: str,
    task: tuple[str, ...],
    n_trials: int,
    output_dir: str,
    verbose: bool,
) -> None:
    """Run Terminal-Bench evaluation with gptme.

    \b
    Needs Docker, and terminal-bench installed next to gptme. Use a new
    environment with Python 3.12 or later:
        pip install gptme terminal-bench==0.2.18
        pip install --no-deps litellm==1.102.0

    \b
    Example:
        gptme-eval-tbench --task hello-world
        gptme-eval-tbench --model anthropic/claude-haiku-4-5 --task hello-world --task broken-python
    """
    # Only check that it is there: terminal-bench has no ``tb --version``.
    if shutil.which("tb") is None:
        click.echo(
            "terminal-bench is not installed. In a new environment with Python 3.12 "
            "or later, run:\n  " + "\n  ".join(INSTALL_COMMANDS),
            err=True,
        )
        sys.exit(1)

    agent_import = "gptme.eval.tbench.agent:GptmeAgent"

    cmd = [
        "tb",
        "run",
        "--dataset",
        dataset,
        "--agent-import-path",
        agent_import,
        "--model",
        model,
        "--n-attempts",
        str(n_trials),
        "--output-path",
        output_dir,
    ]

    for t in task:
        cmd += ["--task-id", t]

    if verbose:
        cmd += ["--log-level", "debug"]

    click.echo(f"Running: {shlex.join(cmd)}")
    result = subprocess.run(cmd, check=False)
    sys.exit(result.returncode)


if __name__ == "__main__":
    main()
