"""Interactive tutorial mode — learn gptme by doing.

Walks new users through 3 beginner tasks with guided prompts,
scaffolded hints, and automated completion validators.
"""

from __future__ import annotations

import shutil
import subprocess
import sys
import tempfile
import textwrap
from dataclasses import dataclass
from enum import Enum, auto
from pathlib import Path
from typing import TYPE_CHECKING

import click

from ..util.stdio import allow_unencodable_stdout

if TYPE_CHECKING:
    from collections.abc import Callable

README = """\
# Tutorial Demo

This is a sample project for the gptme tutorial.

## What is gptme?

gptme is a terminal-based AI assistant that can read files, write code,
run commands, and help you build software — from your terminal.

## Getting Started

Complete the tutorial tasks to learn the basics.
"""

BUGGY_SCRIPT = """\
# This script has a bug — can you find and fix it?
def greet(name):
    return f"Hello, {name}!"

names = ["Alice", "Bob", "Charlie"]
for i in range(len(names) + 1):  # off-by-one error
    print(greet(names[i]))
"""


@dataclass
class TutorialTask:
    title: str
    prompt: str
    hint: str
    validate_fn: Callable[[Path], tuple[bool, str]]
    prepare_fn: Callable[[Path], None]


def _remove_path(path: Path) -> None:
    if path.is_dir() and not path.is_symlink():
        shutil.rmtree(path)
    else:
        path.unlink(missing_ok=True)


def _prepare_summarize(tmpdir: Path) -> None:
    _remove_path(tmpdir / "summary.md")


def _prepare_write_test(tmpdir: Path) -> None:
    for pattern in ("test_*.py", "*_test.py"):
        for test_file in tmpdir.glob(pattern):
            if test_file.is_file() or test_file.is_symlink():
                test_file.unlink()


def _prepare_fix_bug(tmpdir: Path) -> None:
    script = tmpdir / "buggy.py"
    _remove_path(script)
    script.write_text(BUGGY_SCRIPT, encoding="utf-8")


def _validate_summarize(tmpdir: Path) -> tuple[bool, str]:
    """summary.md must be created with non-empty content."""
    summary = tmpdir / "summary.md"
    if not summary.is_file():
        return False, "summary.md not found — did gptme write the summary to a file?"
    content = summary.read_text(encoding="utf-8").strip()
    if not content:
        return False, "summary.md is empty"
    return True, "Summary written to summary.md!"


def _validate_write_test(tmpdir: Path) -> tuple[bool, str]:
    """A test_*.py file containing a test function with an assertion must exist."""
    test_files = [
        path
        for pattern in ("test_*.py", "*_test.py")
        for path in tmpdir.glob(pattern)
        if path.is_file()
    ]
    if not test_files:
        return False, "No test file (test_*.py) found in the directory"
    content = test_files[0].read_text(encoding="utf-8")
    if "def test_" not in content:
        return False, f"{test_files[0].name}: no test function (def test_…)"
    if "assert" not in content:
        return False, f"{test_files[0].name}: no assertions found"
    return True, f"Test file created: {test_files[0].name}"


def _validate_fix_bug(tmpdir: Path) -> tuple[bool, str]:
    """buggy.py must run without errors after the fix."""
    script = tmpdir / "buggy.py"
    if not script.is_file():
        return False, "buggy.py not found"
    try:
        result = subprocess.run(
            [sys.executable, str(script)],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return False, "Script timed out (infinite loop?)"
    if result.returncode != 0:
        return False, f"Script still fails: {result.stderr.strip()[:120]}"
    return True, "Bug fixed — script runs successfully!"


TASKS: list[TutorialTask] = [
    TutorialTask(
        title="Summarize a file",
        prompt="Summarize the contents of README.md and write the summary to summary.md",
        hint='Try: gptme "Summarize README.md and write the summary to summary.md"',
        validate_fn=_validate_summarize,
        prepare_fn=_prepare_summarize,
    ),
    TutorialTask(
        title="Write a test",
        prompt=(
            "Write a pytest test for this function and save it to test_add.py:\n\n"
            "def add(a, b):\n"
            "    return a + b"
        ),
        hint='Try: gptme "Write a pytest test for add(a, b) and save to test_add.py"',
        validate_fn=_validate_write_test,
        prepare_fn=_prepare_write_test,
    ),
    TutorialTask(
        title="Fix a bug",
        prompt="Find and fix the bug in buggy.py so it runs without errors",
        hint='Try: gptme "Fix the bug in buggy.py"',
        validate_fn=_validate_fix_bug,
        prepare_fn=_prepare_fix_bug,
    ),
]


class TaskResult(Enum):
    COMPLETED = auto()
    SKIPPED = auto()
    QUIT = auto()


def _run_task(task: TutorialTask, tmpdir: Path, num: int, total: int) -> TaskResult:
    """Run one tutorial task interactively and return its outcome."""
    click.echo(f"\n{'=' * 55}")
    click.echo(f"Task {num}/{total}: {task.title}")
    click.echo(f"{'=' * 55}")
    # The goal can have several lines of code: line them up under the first.
    click.echo(f"\nGoal:  {textwrap.indent(task.prompt, ' ' * 7).lstrip()}")
    click.echo(f"Hint:  {task.hint}\n")

    while True:
        click.echo("[Enter] Run with gptme  [s] Skip  [q] Quit: ", nl=False)
        try:
            choice = click.getchar()
        except OSError as e:
            # stdin is not a terminal and /dev/tty cannot be opened (CI, a pipe,
            # a container without a pty).
            click.echo()
            raise click.ClickException(
                "The tutorial is interactive and needs a terminal. "
                "Run gptme-tutorial directly in a terminal window."
            ) from e
        click.echo()

        if choice in ("q", "Q"):
            return TaskResult.QUIT
        if choice in ("s", "S"):
            click.echo("Skipping task.")
            return TaskResult.SKIPPED

        # An unsuccessful attempt may leave a plausible-looking artifact behind.
        # Restore this task's inputs before retrying so validation only sees this run.
        task.prepare_fn(tmpdir)

        # Run gptme non-interactively in the tutorial directory
        click.echo(f'\n$ gptme --non-interactive "{task.prompt}"\n')
        result = subprocess.run(
            # This install's gptme, which need not be the one on PATH, if any.
            # -P: never import from the directory it starts in.
            [
                sys.executable,
                "-P",
                "-m",
                "gptme",
                "--non-interactive",
                task.prompt,
            ],
            cwd=str(tmpdir),
            check=False,
        )
        if result.returncode != 0:
            click.echo(f"\n✗ gptme exited with status {result.returncode}.")
            click.echo("Try again (or press 's' to skip).\n")
            continue

        passed, message = task.validate_fn(tmpdir)
        if passed:
            click.echo(f"\n✓ {message}")
            return TaskResult.COMPLETED
        click.echo(f"\n✗ Not quite: {message}")
        click.echo("Try again (or press 's' to skip).\n")


@click.command("tutorial")
@click.option(
    "--task",
    "task_num",
    type=int,
    default=None,
    metavar="N",
    help="Run a specific task (1-3) instead of all.",
)
def main(task_num: int | None) -> None:
    """Interactive tutorial: learn gptme by doing.

    Walks you through 3 hands-on tasks that teach gptme's core capabilities:
    reading files, writing code, and fixing bugs. Each task runs gptme with a
    curated prompt, then checks whether the goal was achieved.

    \b
    Tasks:
      1. Summarize a file    — file reading and summarization
      2. Write a test        — code generation and file creation
      3. Fix a bug           — debugging and editing

    Run a specific task: gptme-tutorial --task 2
    """
    allow_unencodable_stdout()
    click.echo("\nWelcome to the gptme interactive tutorial!")
    click.echo("Complete 3 hands-on tasks to learn the basics.\n")

    if task_num is not None and (task_num < 1 or task_num > len(TASKS)):
        raise click.BadParameter(
            f"Must be between 1 and {len(TASKS)}.",
            param_hint="--task",
        )

    tasks = [TASKS[task_num - 1]] if task_num is not None else TASKS
    start_num = task_num or 1

    with tempfile.TemporaryDirectory(prefix="gptme-tutorial-") as tmpdir_str:
        tmpdir = Path(tmpdir_str)
        (tmpdir / "README.md").write_text(README, encoding="utf-8")
        (tmpdir / "buggy.py").write_text(BUGGY_SCRIPT, encoding="utf-8")

        completed = 0
        quit_early = False
        for i, task in enumerate(tasks, start=start_num):
            result = _run_task(task, tmpdir, i, len(TASKS))
            if result is TaskResult.QUIT:
                quit_early = True
                break
            if result is TaskResult.COMPLETED:
                completed += 1

    click.echo(f"\n{'=' * 55}")
    heading = "Tutorial stopped." if quit_early else "Tutorial complete!"
    click.echo(f"{heading} {completed}/{len(tasks)} task(s) done.")
    click.echo("\nWhat's next?")
    click.echo("  gptme --help       See all options")
    click.echo("  gptme-doctor       Check your setup")
    click.echo("  https://gptme.org  Full documentation")
    click.echo(f"{'=' * 55}\n")
