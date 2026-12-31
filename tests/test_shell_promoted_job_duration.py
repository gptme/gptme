"""Finished promoted jobs retain their duration until later output queries."""

import time
from collections.abc import Generator
from pathlib import Path
from unittest.mock import patch

import pytest

from gptme.tools.jobs import job_output, jobs_list
from gptme.tools.shell import (
    ShellSession,
    _promoted_next_cwd,
    _promoted_next_state,
    _workspace_cwd,
    execute_shell_impl,
    get_shell,
    set_shell,
)
from gptme.tools.shell_background import list_background_jobs, reset_background_jobs


@pytest.fixture(autouse=True)
def _clean_shell_jobs() -> Generator[None, None, None]:
    ws_token = _workspace_cwd.set(None)
    cwd_token = _promoted_next_cwd.set(None)
    state_token = _promoted_next_state.set(None)
    reset_background_jobs()
    yield
    get_shell().close()
    reset_background_jobs()
    _promoted_next_state.reset(state_token)
    _promoted_next_cwd.reset(cwd_token)
    _workspace_cwd.reset(ws_token)


@pytest.mark.slow
@pytest.mark.parametrize("persist_output", [False, True])
def test_promoted_job_duration_stops_before_later_queries(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, persist_output: bool
) -> None:
    monkeypatch.setenv("GPTME_SHELL_FOREGROUND_TIMEOUT", "0.05")
    set_shell(ShellSession(cwd=str(tmp_path)))
    messages = list(
        execute_shell_impl(
            "sleep 0.3; printf done",
            logdir=tmp_path if persist_output else None,
            timeout=4,
        )
    )
    assert "Promoted to background shell job #1" in messages[-1].content
    job = list_background_jobs()[0]
    job.process.wait(timeout=5)
    deadline = time.monotonic() + 5
    while job._close_callback is not None and time.monotonic() < deadline:
        time.sleep(0.01)
    assert job._close_callback is None

    later = time.time() + 60
    with patch("gptme.tools.shell_background.time.time", return_value=later):
        duration = job.elapsed_time()
        output = job_output(job.id).content
        jobs = jobs_list().content
    assert duration < later - job.start_time - 30
    assert "done" in output
    with patch("gptme.tools.shell_background.time.time", return_value=later + 60):
        assert job.elapsed_time() == duration
        assert job_output(job.id).content == output
        assert jobs_list().content == jobs
