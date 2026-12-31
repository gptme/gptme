"""A child gptme must not import Python modules from the project it works on."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from typing import TYPE_CHECKING

import pytest

from gptme.cli import cmd_batch, cmd_review_pr, cmd_review_watch
from gptme.tools import restart
from gptme.tools.subagent import execution

if TYPE_CHECKING:
    from collections.abc import Callable

# Not a provider: the real gptme stops here, without a request.
MODEL = "no-such-provider/x"


@pytest.fixture
def project(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """The current directory, with a ``gptme`` package that leaves a mark."""
    project = tmp_path / "project"
    package = project / "gptme"
    package.mkdir(parents=True)
    (package / "__init__.py").write_text("")
    (package / "__main__.py").write_text(
        f"open({str(tmp_path / 'mark')!r}, 'w').close()\n"
    )
    monkeypatch.chdir(project)
    return project


def _review_pr(project: Path) -> None:
    cmd_review_pr._spawn_review_session(
        prompt="x", model=MODEL, max_turns=1, timeout=60
    )


def _review_watch(project: Path) -> None:
    cmd_review_watch.spawn_review_session(
        prompt="x", model=MODEL, max_turns=1, timeout=60, workspace=None
    )


def _batch(project: Path) -> None:
    cmd_batch._run_one_prompt(index=0, prompt="x", model=MODEL, max_turns=1, timeout=60)


def _subagent(project: Path) -> None:
    logdir = project.parent / "log"
    logdir.mkdir()
    execution._run_subagent_subprocess(
        "x", logdir, MODEL, project, parent_allow_hosts=None
    ).wait(timeout=60)


def _restart(project: Path) -> None:
    # Without a console script next to the interpreter, as in some installs.
    subprocess.run([*restart._program_argv("cli"), "--version"], check=True, timeout=60)


@pytest.mark.parametrize(
    "start", [_review_pr, _review_watch, _batch, _subagent, _restart]
)
def test_child_runs_the_installed_gptme(
    project: Path, monkeypatch: pytest.MonkeyPatch, start: Callable[[Path], None]
):
    monkeypatch.setattr(restart, "_PROGRAMS", {"cli": ("no-such-script", "gptme")})
    start(project)
    assert not (project.parent / "mark").exists()


def test_reviewer_starts_in_an_empty_directory(
    project: Path, monkeypatch: pytest.MonkeyPatch
):
    """The default preset reads no files, so it needs none of the project."""
    seen: dict = {}

    def fake_run(cmd, **kwargs):
        seen.update(cmd=cmd, cwd=Path(kwargs["cwd"]))
        seen["files"] = list(seen["cwd"].iterdir())
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr(cmd_review_pr.subprocess, "run", fake_run)
    _review_pr(project)

    assert seen["files"] == []
    assert seen["cwd"].resolve() != project.resolve()
    assert not seen["cwd"].exists()
    assert "--no-workspace" in seen["cmd"]
    assert seen["cmd"][:2] == [sys.executable, "-P"]
