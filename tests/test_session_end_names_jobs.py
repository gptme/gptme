"""Ending a terminal session stops its background jobs, so it names them."""

import sys
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from gptme.chat import _should_prompt_for_input
from gptme.hooks import current_conversation_id
from gptme.logmanager import Log
from gptme.message import Message
from gptme.tools.shell import _session_end_shell_cleanup
from gptme.tools.shell_background import reset_background_jobs, start_background_job

pytestmark = pytest.mark.skipif(sys.platform == "win32", reason="runs sleep")


@pytest.fixture
def end_session(tmp_path: Path):
    """End the session of the conversation in which the test starts its jobs."""
    reset_background_jobs()
    token = current_conversation_id.set(tmp_path.name)
    manager: Any = SimpleNamespace(logdir=tmp_path)
    yield lambda **kwargs: list(_session_end_shell_cleanup(manager, **kwargs))
    current_conversation_id.reset(token)
    reset_background_jobs()


def test_names_only_the_jobs_that_still_run(end_session):
    running = start_background_job("sleep 60 &&\n  echo one")
    done = start_background_job("true")
    done.process.wait(timeout=10)
    start_background_job("sleep 61; " + "echo long; " * 50)

    (note,) = end_session()

    assert not running.is_running()
    first, second = [li for li in note.content.splitlines() if li.startswith("- ")]
    assert first == "- #1: sleep 60 && echo one"
    assert second.startswith("- #3: sleep 61; echo long;")
    assert second.endswith(" …")


def test_resuming_waits_for_the_user(end_session):
    """The note is the last message, and must not make the model answer it."""
    start_background_job("sleep 60")
    talk = [Message("user", "start the app"), Message("assistant", "It is running.")]
    assert _should_prompt_for_input(Log([*talk, *end_session()]))


def test_says_nothing_without_running_jobs(end_session):
    start_background_job("true").process.wait(timeout=10)
    assert end_session() == []


def test_a_server_session_adds_no_note(end_session):
    job = start_background_job("sleep 60")
    assert end_session(server_managed=True) == []
    assert not job.is_running()


def test_a_server_closing_an_idle_conversation_adds_a_note(end_session):
    start_background_job("sleep 60")
    (note,) = end_session(server_managed=True, idle_cleanup=True)
    assert "cleaned up" in note.content
    assert "- #1: sleep 60" in note.content


def test_resuming_after_an_idle_cleanup_with_a_result_waits_for_the_user(end_session):
    done = start_background_job("echo built")
    deadline = time.monotonic() + 10
    while not done._completion_notified and time.monotonic() < deadline:
        time.sleep(0.01)
    talk = [Message("user", "build it"), Message("assistant", "It is running.")]
    (result,) = end_session(server_managed=True, idle_cleanup=True)
    assert "built" in result.content
    assert _should_prompt_for_input(Log([*talk, result]))
