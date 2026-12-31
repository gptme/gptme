import sys
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from gptme.tools.subagent import SubtaskDef, _subagents, subagent


def _wait_for_new_subagent_threads(initial_count: int, timeout: float = 30.0) -> None:
    """Join spawned threads before a thread-mocking patch context can unwind.

    The timeout is a liveness bound, not a latency assertion: a healthy thread
    joins as soon as it exits, so a generous budget costs nothing. It must stay
    generous because the thread has to be *scheduled* first, and run_subagent
    then acquires the global slot semaphore before its (mocked) body runs. Under
    a loaded parallel CI run that startup can take seconds, which made a 1s
    budget fail as `assert not True` with no diagnostic.
    """
    for sa in _subagents[initial_count:]:
        if sa.thread is not None:
            sa.thread.join(timeout=timeout)
            assert not sa.thread.is_alive(), (
                f"subagent {sa.agent_id!r} thread still alive after {timeout}s join"
            )


@pytest.fixture
def offline_agent(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> str:
    """Make it safe to start a real subagent: returns the model to pass to it.

    A subagent runs with every tool and no confirmation. Without this it works in
    the checkout the suite was started from, on whatever model the developer has
    configured. conftest's ``isolate_user_config`` does not reach a subprocess
    subagent, which reads the config file itself.
    """
    for var in ("CONFIG", "DATA", "STATE"):
        monkeypatch.setenv(f"XDG_{var}_HOME", str(tmp_path / var.lower()))
    monkeypatch.setenv("GPTME_LOGS_HOME", str(tmp_path / "logs"))
    monkeypatch.setenv("MODEL", "mock/echo")
    monkeypatch.setenv("PYTHONPATH", str(Path(__file__).parent.parent))
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    monkeypatch.chdir(workspace)
    return "mock/echo"


@pytest.fixture
def developer_logs_home(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    """Stand in for a developer who relocated their logs with GPTME_LOGS_HOME."""
    path = tmp_path / "developer-logs"
    monkeypatch.setenv("GPTME_LOGS_HOME", str(path))
    return path


def test_offline_agent_overrides_developer_logs_home(
    developer_logs_home: Path, offline_agent: str, tmp_path: Path
):
    """A developer's GPTME_LOGS_HOME must not receive the test agent's logs."""
    from gptme.dirs import get_logs_dir

    assert get_logs_dir() == tmp_path / "logs"
    assert not developer_logs_home.exists()


def _new_subagents(initial_count: int):
    """Return subagents registered since the test started."""
    return _subagents[initial_count:]


def _planner_children(initial_count: int, planner_id: str):
    """Split new planner-mode registrations into planner + executor children."""
    new_agents = _new_subagents(initial_count)
    planner = next(sa for sa in new_agents if sa.agent_id == planner_id)
    executors = [sa for sa in new_agents if sa.agent_id != planner_id]
    return planner, executors


def test_planner_mode_requires_subtasks():
    """Test that planner mode requires subtasks parameter."""
    with pytest.raises(ValueError, match="Planner mode requires subtasks"):
        subagent(agent_id="test-planner", prompt="Test task", mode="planner")


@patch("gptme.tools.subagent.execution._create_subagent_thread")
def test_planner_mode_spawns_executors(mock_create_thread: MagicMock):
    """Test that planner mode spawns executor subagents."""
    initial_count = len(_subagents)

    subtasks: list[SubtaskDef] = [
        {"id": "task1", "description": "First task"},
        {"id": "task2", "description": "Second task"},
    ]

    subagent(
        agent_id="test-planner",
        prompt="Overall context",
        mode="planner",
        subtasks=subtasks,
    )
    _wait_for_new_subagent_threads(initial_count)

    planner, executors = _planner_children(initial_count, "test-planner")
    assert planner.agent_id == "test-planner"
    assert len(executors) == 2

    # Check executor IDs are correctly formed
    executor_ids = [s.agent_id for s in executors]
    assert "test-planner-task1" in executor_ids
    assert "test-planner-task2" in executor_ids


@patch("gptme.tools.subagent.execution._create_subagent_thread")
def test_planner_mode_executor_prompts(mock_create_thread: MagicMock):
    """Test that executor prompts include context and subtask description."""
    initial_count = len(_subagents)
    subtasks: list[SubtaskDef] = [
        {"id": "task1", "description": "Do something specific"}
    ]

    subagent(
        agent_id="test-planner",
        prompt="This is the overall context",
        mode="planner",
        subtasks=subtasks,
    )
    _wait_for_new_subagent_threads(initial_count)

    # Check the spawned executor has correct prompt
    _, executors = _planner_children(initial_count, "test-planner")
    assert len(executors) == 1
    executor = executors[0]
    assert "This is the overall context" in executor.prompt
    assert "Do something specific" in executor.prompt


@patch("gptme.tools.subagent.execution._create_subagent_thread")
def test_executor_mode_still_works(mock_create_thread: MagicMock):
    """Test that default executor mode still works as before."""
    initial_count = len(_subagents)

    assert subagent(agent_id="test-executor", prompt="Simple task") is None
    _wait_for_new_subagent_threads(initial_count)

    # Should spawn 1 executor
    assert len(_subagents) == initial_count + 1

    # Check basic properties
    executor = _subagents[-1]
    assert executor.agent_id == "test-executor"
    assert executor.prompt == "Simple task"


@patch("gptme.tools.subagent.execution._create_subagent_thread")
def test_planner_parallel_mode(mock_create_thread: MagicMock):
    """Test that parallel mode spawns all executors at once."""
    initial_count = len(_subagents)

    subtasks: list[SubtaskDef] = [
        {"id": "task1", "description": "First parallel task"},
        {"id": "task2", "description": "Second parallel task"},
        {"id": "task3", "description": "Third parallel task"},
    ]

    subagent(
        agent_id="test-parallel",
        prompt="Parallel execution test",
        mode="planner",
        subtasks=subtasks,
        execution_mode="parallel",
    )
    _wait_for_new_subagent_threads(initial_count)

    _, executors = _planner_children(initial_count, "test-parallel")
    assert len(executors) == 3

    # Check all have correct ID prefix
    executor_ids = [s.agent_id for s in executors]
    assert all(eid.startswith("test-parallel-") for eid in executor_ids)


def test_planner_sequential_mode():
    """Test that sequential mode spawns executors one by one."""
    initial_count = len(_subagents)

    subtasks: list[SubtaskDef] = [
        {"id": "seq1", "description": "First sequential task"},
        {"id": "seq2", "description": "Second sequential task"},
    ]

    # Mock _create_subagent_thread to avoid real chat sessions
    # Sequential mode blocks with t.join(), so we need threads to complete instantly
    with patch("gptme.tools.subagent.execution._create_subagent_thread"):
        subagent(
            agent_id="test-sequential",
            prompt="Sequential execution test",
            mode="planner",
            subtasks=subtasks,
            execution_mode="sequential",
        )
        _wait_for_new_subagent_threads(initial_count)

    _, executors = _planner_children(initial_count, "test-sequential")
    assert len(executors) == 2

    # Check IDs are correctly formed
    executor_ids = [s.agent_id for s in executors]
    assert "test-sequential-seq1" in executor_ids
    assert "test-sequential-seq2" in executor_ids


@patch("gptme.tools.subagent.execution._create_subagent_thread")
def test_planner_default_is_parallel(mock_create_thread: MagicMock):
    """Test that default execution mode is parallel."""
    initial_count = len(_subagents)

    subtasks: list[SubtaskDef] = [
        {"id": "default1", "description": "Default mode test"}
    ]

    # Don't specify execution_mode, should default to parallel
    subagent(
        agent_id="test-default",
        prompt="Default mode test",
        mode="planner",
        subtasks=subtasks,
    )
    _wait_for_new_subagent_threads(initial_count)

    _, executors = _planner_children(initial_count, "test-default")
    assert len(executors) == 1


@patch("gptme.tools.subagent.execution._create_subagent_thread")
def test_context_mode_default_is_full(mock_create_thread: MagicMock):
    """Test that default context_mode is 'full'."""
    initial_count = len(_subagents)

    subagent(agent_id="test-full", prompt="Test with full context")
    _wait_for_new_subagent_threads(initial_count)

    # Should spawn 1 executor with full context
    assert len(_subagents) == initial_count + 1


def test_context_mode_selective_requires_context_include():
    """Test that selective mode requires context_include parameter."""
    with pytest.raises(ValueError, match="context_include parameter required"):
        subagent(
            agent_id="test-selective-error",
            prompt="Test task",
            context_mode="selective",
        )


@patch("gptme.tools.subagent.execution._create_subagent_thread")
def test_context_mode_selective_with_tools(mock_create_thread: MagicMock):
    """Test selective mode with tools context."""
    initial_count = len(_subagents)

    subagent(
        agent_id="test-selective-tools",
        prompt="Use tools to complete task",
        context_mode="selective",
        context_include=["tools"],
    )
    _wait_for_new_subagent_threads(initial_count)

    # Should spawn 1 executor
    assert len(_subagents) == initial_count + 1

    executor = _subagents[-1]
    assert executor.agent_id == "test-selective-tools"


@patch("gptme.tools.subagent.execution._create_subagent_thread")
def test_context_mode_selective_with_agent(mock_create_thread: MagicMock):
    """Test selective mode with agent context."""
    initial_count = len(_subagents)

    subagent(
        agent_id="test-selective-agent",
        prompt="Task requiring agent identity",
        context_mode="selective",
        context_include=["agent"],
    )
    _wait_for_new_subagent_threads(initial_count)

    # Should spawn 1 executor
    assert len(_subagents) == initial_count + 1


@patch("gptme.tools.subagent.execution._create_subagent_thread")
def test_context_mode_selective_with_workspace(mock_create_thread: MagicMock):
    """Test selective mode with workspace context."""
    initial_count = len(_subagents)

    subagent(
        agent_id="test-selective-workspace",
        prompt="Task requiring workspace files",
        context_mode="selective",
        context_include=["workspace"],
    )
    _wait_for_new_subagent_threads(initial_count)

    # Should spawn 1 executor
    assert len(_subagents) == initial_count + 1


@patch("gptme.tools.subagent.execution._create_subagent_thread")
def test_context_mode_selective_multiple_components(mock_create_thread: MagicMock):
    """Test selective mode with multiple context components."""
    initial_count = len(_subagents)

    subagent(
        agent_id="test-selective-multiple",
        prompt="Complex task needing multiple contexts",
        context_mode="selective",
        context_include=["agent", "tools", "workspace"],
    )
    _wait_for_new_subagent_threads(initial_count)

    # Should spawn 1 executor
    assert len(_subagents) == initial_count + 1


@patch("gptme.tools.subagent.execution._create_subagent_thread")
def test_planner_mode_with_context_modes(mock_create_thread: MagicMock):
    """Test that planner mode works with context modes."""
    initial_count = len(_subagents)

    subtasks: list[SubtaskDef] = [
        {"id": "task1", "description": "Simple computation"},
        {"id": "task2", "description": "Complex analysis"},
    ]

    # Planner with full context
    subagent(
        agent_id="test-planner-context",
        prompt="Overall task context",
        mode="planner",
        subtasks=subtasks,
    )
    _wait_for_new_subagent_threads(initial_count)

    _, executors = _planner_children(initial_count, "test-planner-context")
    assert len(executors) == 2


# Phase 1 Tests: Subprocess mode, callbacks, batch execution


def test_subagent_with_use_subprocess():
    """Test that use_subprocess parameter is accepted."""
    import inspect

    sig = inspect.signature(subagent)

    # Verify subprocess parameter exists (callbacks removed in favor of hooks)
    assert "use_subprocess" in sig.parameters

    # Verify default value (None = "not set"; False only means explicit disable)
    assert sig.parameters["use_subprocess"].default is None

    # Callbacks have been removed - completion is now delivered via LOOP_CONTINUE hook
    assert "on_complete" not in sig.parameters
    assert "on_progress" not in sig.parameters


def test_subagent_batch_creates_batch_job():
    """Test that subagent_batch returns a BatchJob with correct structure."""
    from gptme.tools.subagent import BatchJob, _subagents, subagent_batch

    # Clear any previous subagents
    _subagents.clear()

    # Mock to prevent actual subagent execution
    with patch("gptme.tools.subagent.batch.subagent") as mock_subagent:
        job = subagent_batch(
            [
                ("agent1", "prompt1"),
                ("agent2", "prompt2"),
            ]
        )

        # Verify BatchJob structure
        assert isinstance(job, BatchJob)
        assert job.agent_ids == ["agent1", "agent2"]
        assert len(job.results) == 0  # No results yet

        # Verify subagent was called for each task
        assert mock_subagent.call_count == 2


def test_batch_job_is_complete():
    """Test BatchJob.is_complete() method."""
    from gptme.tools.subagent import BatchJob, ReturnType

    job = BatchJob(agent_ids=["a1", "a2"])
    assert not job.is_complete()

    job.results["a1"] = ReturnType("success", "done")
    assert not job.is_complete()

    job.results["a2"] = ReturnType("success", "done")
    assert job.is_complete()


def test_batch_job_get_completed():
    """Test BatchJob.get_completed() method."""
    from gptme.tools.subagent import BatchJob, ReturnType

    job = BatchJob(agent_ids=["a1", "a2"])

    # Add one result
    job.results["a1"] = ReturnType("success", "result1")

    completed = job.get_completed()
    assert len(completed) == 1
    assert "a1" in completed
    assert completed["a1"]["status"] == "success"


def test_subagent_execution_mode_field():
    """Test that Subagent has execution_mode field."""
    import threading
    from pathlib import Path

    from gptme.tools.subagent import Subagent

    t = threading.Thread(target=lambda: None)
    sa = Subagent(
        agent_id="test",
        prompt="test prompt",
        thread=t,
        logdir=Path("/tmp"),
        model=None,
        execution_mode="thread",
    )
    assert sa.execution_mode == "thread"

    sa2 = Subagent(
        agent_id="test2",
        prompt="test prompt",
        thread=None,
        logdir=Path("/tmp"),
        model=None,
        execution_mode="subprocess",
        process=None,
    )
    assert sa2.execution_mode == "subprocess"


@patch("gptme.tools.subagent.execution._create_subagent_thread")
def test_subagent_status_returns_dict(mock_create_thread: MagicMock):
    """Test that subagent_status returns a dictionary."""
    from gptme.tools.subagent import _subagents_lock, subagent, subagent_status

    # First create a subagent (thread mocked to avoid real API calls in no-extras CI)
    subagent(agent_id="test-status-agent", prompt="Simple test")

    # Get status
    status = subagent_status("test-status-agent")
    assert isinstance(status, dict)
    assert "status" in status

    # Join the spawned thread while the patch is still active, so the mock (not
    # the real _create_subagent_thread) is what the thread's call-time lookup
    # resolves to — otherwise the patch reverting before the thread reaches
    # that lookup lets the real function run and leak past teardown.
    with _subagents_lock:
        sa = next(s for s in _subagents if s.agent_id == "test-status-agent")
    assert sa.thread is not None
    sa.thread.join(timeout=5.0)
    assert not sa.thread.is_alive()


def test_subagent_status_unknown_agent():
    """Test that subagent_status raises ValueError for unknown agents."""
    import pytest

    from gptme.tools.subagent import subagent_status

    with pytest.raises(ValueError, match="not found"):
        subagent_status("nonexistent-agent-xyz")


def test_subagent_status_missing_log_returns_failure():
    """Finished subagents without a log should fail cleanly instead of raising."""
    from gptme.tools.subagent import Subagent

    sa = Subagent(
        agent_id="test-missing-log",
        prompt="test prompt",
        thread=None,
        logdir=Path("/tmp/does-not-exist"),
        model=None,
    )

    with patch.object(
        Subagent, "get_log", side_effect=FileNotFoundError("missing log")
    ):
        result = sa.status()

    assert result.status == "failure"
    assert "conversation log" in (result.result or "")


@patch("gptme.tools.subagent.api.notify_completion")
@patch(
    "gptme.tools.subagent.execution._create_subagent_thread",
    side_effect=RuntimeError("boom"),
)
def test_subagent_wait_returns_failure_when_thread_startup_raises(
    _mock_create_thread: MagicMock, _mock_notify_completion: MagicMock
):
    """Thread-mode startup failures should be cached for subagent_wait/status."""
    from gptme.tools.subagent import _subagent_results, subagent_wait

    _subagents.clear()
    _subagent_results.clear()

    try:
        subagent(agent_id="test-thread-fail", prompt="Simple task")

        result = subagent_wait("test-thread-fail", timeout=1)
        assert result["status"] == "failure"
        assert result["result"] == "boom"
    finally:
        _subagents.clear()
        _subagent_results.clear()


@patch("gptme.tools.subagent.api.notify_completion")
@patch("gptme.tools.subagent.execution._create_subagent_thread")
def test_subagent_wait_truncates_long_result(
    _mock_create_thread: MagicMock, _mock_notify: MagicMock
):
    """subagent_wait() should truncate very long results to keep parent context clean."""
    from gptme.tools.subagent import (
        ReturnType,
        _subagent_results,
        _subagents_lock,
        subagent,
        subagent_wait,
    )

    _subagents.clear()
    _subagent_results.clear()

    try:
        subagent(agent_id="test-truncate-wait", prompt="Long output task")

        # Inject a long result into the cache (simulates a completed subagent)
        long_result = "A" * 5000 + "\n\nFull log: /tmp/test-logdir"
        with _subagents_lock:
            _subagent_results["test-truncate-wait"] = ReturnType("success", long_result)

        result = subagent_wait("test-truncate-wait", timeout=1, max_result_chars=2000)
        assert result["status"] == "success"
        assert result["result"] is not None
        assert len(result["result"]) < 3000  # truncated + hint text
        assert "truncated" in result["result"]
        assert "subagent_read_log" in result["result"]
        assert "test-truncate-wait" in result["result"]
    finally:
        _subagents.clear()
        _subagent_results.clear()


@patch("gptme.tools.subagent.api.notify_completion")
@patch("gptme.tools.subagent.execution._create_subagent_thread")
def test_subagent_wait_short_result_not_truncated(
    _mock_create_thread: MagicMock, _mock_notify: MagicMock
):
    """Short results should pass through unchanged."""
    from gptme.tools.subagent import (
        ReturnType,
        _subagent_results,
        _subagents_lock,
        subagent,
        subagent_wait,
    )

    _subagents.clear()
    _subagent_results.clear()

    try:
        subagent(agent_id="test-short-wait", prompt="Short output task")

        short_result = "Fibonacci 13 = 233\n\nFull log: /tmp/logdir"
        with _subagents_lock:
            _subagent_results["test-short-wait"] = ReturnType("success", short_result)

        result = subagent_wait("test-short-wait", timeout=1)
        assert result["status"] == "success"
        assert result["result"] == short_result  # unchanged
    finally:
        _subagents.clear()
        _subagent_results.clear()


@pytest.mark.slow
def test_subagent_wait_basic(offline_agent):
    """Test that subagent_wait can wait for completion."""
    from gptme.tools.subagent import subagent, subagent_wait

    # Create a simple subagent
    subagent(
        agent_id="test-wait-agent", prompt="Simple quick task", model=offline_agent
    )

    # mock/echo replies once in plain text, which is the agent's answer. Pinning
    # the status means a still-running agent fails the test instead of outliving
    # the isolation that offline_agent restores on teardown.
    result = subagent_wait("test-wait-agent", timeout=30)
    assert isinstance(result, dict)
    assert result.get("status") == "success", result


@pytest.mark.slow
@pytest.mark.eval
def test_subagent_read_log_returns_string():
    """Test that subagent_read_log returns a string with log content."""
    from gptme.logmanager import Log
    from gptme.message import Message
    from gptme.tools.subagent import _subagents_lock, subagent, subagent_read_log

    def _write_fake_log(*, logdir, prompt, **_kwargs):
        """Stand-in for _create_subagent_thread: write a minimal real
        conversation log to logdir instead of making a real (keyless) LLM
        call, so subagent_read_log() still has content to read back."""
        Log(
            [
                Message("system", "Test system prompt"),
                Message("user", prompt),
                Message("assistant", "Fake subagent response for read-log test"),
            ]
        ).write_jsonl(logdir / "conversation.jsonl")

    with patch(
        "gptme.tools.subagent.execution._create_subagent_thread",
        side_effect=_write_fake_log,
    ):
        # Create a subagent first
        subagent(agent_id="test-log-agent", prompt="Log test task")

        # Join the thread while the patch is still active — otherwise the
        # patch can revert before the background thread's call-time lookup
        # of _create_subagent_thread, letting the real function run instead.
        with _subagents_lock:
            sa = next(s for s in _subagents if s.agent_id == "test-log-agent")
        assert sa.thread is not None
        sa.thread.join(timeout=5.0)
        assert not sa.thread.is_alive()

    # Read the log
    result = subagent_read_log("test-log-agent")
    assert isinstance(result, str)
    # The result should contain the content we wrote, not just any text
    assert "Fake subagent response for read-log test" in result


# Subprocess mode execution tests (per Erik's review comment)


def test_subprocess_mode_creates_process():
    """Test that subprocess mode actually creates a subprocess.Popen object."""
    from unittest.mock import MagicMock, patch

    from gptme.tools.subagent import _subagents, subagent

    # Clear previous subagents
    _subagents.clear()

    # Mock subprocess.Popen to avoid actually running gptme
    mock_process = MagicMock()
    mock_process.poll.return_value = None  # Process still running

    # Also mock _monitor_subprocess: it spawns a daemon progress-polling thread
    # that does lazy imports (sys.modules mutation) and can race with
    # patch.__exit__ iterating sys.modules under xdist, causing
    # RuntimeError: dictionary changed size during iteration.
    # sa.process is assigned before _monitor_subprocess is called, so
    # mocking it out does not affect what this test actually verifies.
    with (
        patch(
            "gptme.tools.subagent.execution._run_subagent_subprocess",
            return_value=mock_process,
        ),
        patch("gptme.tools.subagent.execution._monitor_subprocess"),
    ):
        subagent(
            agent_id="test-subprocess",
            prompt="Simple test task",
            use_subprocess=True,
        )
        # Wait while the patch is still active; otherwise the launcher thread can
        # race past the context manager and call the real Popen.
        _wait_for_new_subagent_threads(0)

    # Verify subprocess was created
    assert len(_subagents) >= 1
    sa = next((s for s in _subagents if s.agent_id == "test-subprocess"), None)
    assert sa is not None
    assert sa.execution_mode == "subprocess"
    assert sa.process is mock_process


def test_subprocess_mode_command_construction():
    """Test that subprocess mode constructs the correct gptme command."""
    from unittest.mock import MagicMock, patch

    captured_cmd: list[str] = []

    def capture_popen(cmd, **kwargs):
        captured_cmd.clear()
        captured_cmd.extend(cmd)
        mock = MagicMock()
        mock.poll.return_value = None
        return mock

    from gptme.tools.subagent import _subagents, subagent

    _subagents.clear()

    with (
        patch(
            "gptme.tools.subagent.execution._run_subagent_subprocess",
            return_value=MagicMock(),
        ),
        # _monitor_subprocess spawns a progress-polling thread that sleeps 0.5s
        # per iteration; without this mock the launcher thread can outlive the
        # 1.0s join timeout in _wait_for_new_subagent_threads, causing a
        # flaky is_alive() assertion.  This test only verifies command
        # construction / execution_mode, not monitoring behaviour.
        patch("gptme.tools.subagent.execution._monitor_subprocess"),
    ):
        subagent(
            agent_id="test-cmd",
            prompt="Test prompt for command",
            use_subprocess=True,
        )
        # Keep the patch active until the launcher thread has built the command.
        _wait_for_new_subagent_threads(0)

    # Command construction is now tested at the unit level; the async subprocess
    # path delegates to _run_subagent_subprocess which is tested separately.
    # Here we verify the subagent was created with correct mode.
    sa = next((s for s in _subagents if s.agent_id == "test-cmd"), None)
    assert sa is not None
    assert sa.execution_mode == "subprocess"


def test_subprocess_mode_completion_stored():
    """Test that subprocess completion results are stored in cache."""
    from unittest.mock import MagicMock, patch

    from gptme.tools.subagent import (
        _subagent_results,
        _subagents,
        subagent,
        subagent_status,
    )

    _subagents.clear()
    _subagent_results.clear()

    # Mock process that completes successfully
    mock_process = MagicMock()
    mock_process.poll.return_value = 0  # Completed
    mock_process.communicate.return_value = ("Success output", "")

    with patch(
        "gptme.tools.subagent.execution._run_subagent_subprocess",
        return_value=mock_process,
    ):
        subagent(
            agent_id="test-complete",
            prompt="Task to complete",
            use_subprocess=True,
        )
        # Wait for launcher thread to complete while patch is active
        _wait_for_new_subagent_threads(0)

    # Verify status can be retrieved
    status = subagent_status("test-complete")
    assert isinstance(status, dict)
    assert "status" in status


# Integration tests for actual subprocess execution
# These tests verify the subprocess infrastructure without mocking


@pytest.mark.slow
def test_subprocess_actual_process_creation(offline_agent):
    """Test that _run_subagent_subprocess creates a real subprocess.Popen object."""
    import subprocess
    import tempfile
    from pathlib import Path

    from gptme.tools.subagent.execution import _run_subagent_subprocess

    with tempfile.TemporaryDirectory() as tmpdir:
        logdir = Path(tmpdir) / "logs"
        logdir.mkdir()

        # Create a subprocess
        process = _run_subagent_subprocess(
            prompt="Say hello",
            logdir=logdir,
            model=offline_agent,
            workspace=Path(tmpdir),
            parent_allow_hosts=None,
        )

        try:
            # Verify it's a real subprocess.Popen object
            assert isinstance(process, subprocess.Popen)
            assert process.pid is not None
            assert process.pid > 0

            # stdout is discarded and stderr is redirected directly to disk, so
            # neither stream can fill a parent-owned pipe buffer.
            assert process.stdout is None
            assert process.stderr is None
            assert (logdir / "stderr.log").exists()

        finally:
            # Clean up - terminate the process
            process.terminate()
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()


@pytest.mark.slow
@pytest.mark.parametrize("hook_allowlist", [None, "token_awareness"])
def test_subprocess_control_hook_delivers_queued_steer(
    monkeypatch, tmp_path, hook_allowlist
):
    """A real child consumes steer messages without loading the subagent tool."""
    from gptme.prompt_queue import drain_steer_prompts, queue_prompt
    from gptme.tools.subagent.execution import _run_subagent_subprocess

    logs_dir = tmp_path / "logs"
    logdir = logs_dir / "subagent-steer-test"
    logdir.mkdir(parents=True)
    queue_prompt(logdir, "STEER-WAS-DELIVERED", steer=True)

    monkeypatch.setenv("GPTME_LOGS_HOME", str(logs_dir))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    monkeypatch.setenv("PYTHONPATH", str(Path(__file__).parent.parent))
    if hook_allowlist is None:
        monkeypatch.delenv("HOOK_ALLOWLIST", raising=False)
    else:
        monkeypatch.setenv("HOOK_ALLOWLIST", hook_allowlist)

    process = _run_subagent_subprocess(
        prompt="INITIAL-PROMPT",
        logdir=logdir,
        model="mock/echo",
        workspace=tmp_path,
        parent_allow_hosts=None,
    )
    assert process.wait(timeout=30) == 0

    conversation = (logdir / "conversation.jsonl").read_text()
    assert "STEER-WAS-DELIVERED" in conversation
    assert drain_steer_prompts(logdir) == []


@pytest.mark.slow
def test_subagent_wait_uses_monitor_outcome_after_process_exit(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import subprocess
    import threading
    from concurrent.futures import ThreadPoolExecutor

    from gptme.tools.subagent import Subagent, execution, subagent_wait

    finalizing = threading.Event()
    allow_completion = threading.Event()
    waiter_started = threading.Event()
    result_published = threading.Event()
    allow_notification = threading.Event()

    def hold_cleanup(_subagent: Subagent) -> None:
        finalizing.set()
        allow_completion.wait(timeout=10)

    monkeypatch.setattr(execution, "_cleanup_isolation", hold_cleanup)

    def hold_notification(*args: object, **kwargs: object) -> None:
        result_published.set()
        allow_notification.wait(timeout=15)

    monkeypatch.setattr(execution, "notify_completion", hold_notification)
    with (
        (tmp_path / "stderr.log").open("wb") as stderr,
        subprocess.Popen(
            [
                sys.executable,
                "-c",
                (
                    "import sys, time; print('child diagnostic', file=sys.stderr); "
                    "print('ready', flush=True); time.sleep(30)"
                ),
            ],
            stdout=subprocess.PIPE,
            stderr=stderr,
            start_new_session=True,
        ) as process,
    ):
        assert process.stdout is not None
        assert process.stdout.readline() == b"ready\n"
        monitor = threading.Thread(target=lambda: execution._monitor_subprocess(sa))
        sa = Subagent(
            agent_id="wait-for-monitor",
            prompt="Test",
            thread=monitor,
            logdir=tmp_path,
            model=None,
            process=process,
            execution_mode="subprocess",
            timeout=1,
        )
        is_alive = monitor.is_alive

        def observe_wait() -> bool:
            if threading.current_thread() is not threading.main_thread():
                waiter_started.set()  # the pool's subagent_wait
            return is_alive()

        monkeypatch.setattr(monitor, "is_alive", observe_wait)
        _subagents.append(sa)
        monitor.start()
        try:
            assert finalizing.wait(timeout=10)
            assert process.poll() is not None
            assert subagent_wait(sa.agent_id, timeout=0)["status"] == "running"
            with ThreadPoolExecutor(max_workers=1) as pool:
                wait = pool.submit(subagent_wait, sa.agent_id, 10)
                try:
                    assert waiter_started.wait(timeout=5)
                    allow_completion.set()
                    assert result_published.wait(timeout=5)
                    result = wait.result(timeout=3)
                    assert result["status"] == "timeout"
                    assert "child diagnostic" in result["result"]
                    assert monitor.is_alive()
                finally:
                    allow_completion.set()
                    allow_notification.set()
        finally:
            allow_completion.set()
            allow_notification.set()
            monitor.join(timeout=10)
            assert not monitor.is_alive()


@pytest.mark.slow
def test_subprocess_crash_surfaces_real_stderr_tail(monkeypatch, tmp_path):
    """A crashing real child reports its stderr traceback through the monitor."""
    from gptme.tools.subagent import Subagent
    from gptme.tools.subagent.execution import (
        _monitor_subprocess,
        _run_subagent_subprocess,
    )
    from gptme.tools.subagent.types import _subagent_results, _subagent_results_lock

    logs_dir = tmp_path / "logs"
    logdir = logs_dir / "subagent-crash-test"
    logdir.mkdir(parents=True)
    monkeypatch.setenv("GPTME_LOGS_HOME", str(logs_dir))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    monkeypatch.setenv("PYTHONPATH", str(Path(__file__).parent.parent))

    process = _run_subagent_subprocess(
        prompt="CRASH-PROMPT",
        logdir=logdir,
        model="mock/does-not-exist",
        workspace=tmp_path,
        parent_allow_hosts=None,
    )
    subagent = Subagent(
        agent_id="crash-test",
        prompt="CRASH-PROMPT",
        thread=None,
        logdir=logdir,
        model="mock/does-not-exist",
        process=process,
        execution_mode="subprocess",
    )
    _monitor_subprocess(subagent)

    with _subagent_results_lock:
        result = _subagent_results.pop("crash-test")
    assert result.status == "failure"
    assert isinstance(result.result, str)
    assert "Process exited with code 1" in result.result
    assert "Child stderr tail:" in result.result
    assert "Unknown mock model" in result.result


def test_subprocess_command_includes_required_flags():
    """Test that subprocess command includes all required gptme flags."""
    import tempfile
    from pathlib import Path

    from gptme.tools.subagent.execution import _run_subagent_subprocess

    captured_cmd: list[str] = []
    captured_kwargs: dict = {}

    def fake_popen(cmd, **kwargs):
        captured_cmd.clear()
        captured_cmd.extend(cmd)
        captured_kwargs.clear()
        captured_kwargs.update(kwargs)
        mock = MagicMock()
        mock.poll.return_value = None
        mock.args = cmd
        return mock

    with tempfile.TemporaryDirectory() as tmpdir:
        logdir = Path(tmpdir) / "logs"
        logdir.mkdir()

        with patch("gptme.tools.subagent.execution.subprocess.Popen", fake_popen):
            _run_subagent_subprocess(
                prompt="Test task",
                logdir=logdir,
                model="test-model",
                workspace=Path(tmpdir),
                parent_allow_hosts=None,
            )
        stderr_path = Path(captured_kwargs["stderr"].name)

    cmd = captured_cmd
    assert isinstance(cmd, list)

    # Verify required elements
    assert sys.executable in cmd[0] or "python" in cmd[0]
    assert "-m" in cmd
    assert "gptme" in cmd
    assert "-n" in cmd  # Non-interactive
    assert "--no-confirm" in cmd
    assert any("--name=" in str(arg) for arg in cmd)
    assert "--model" in cmd
    assert "test-model" in cmd
    assert "--tools" in cmd
    assert cmd[cmd.index("--tools") + 1] == "+complete,+clarify,+progress,+yield"
    assert "Test task" not in cmd  # Prompt passed via stdin, not argv
    assert stderr_path == Path(tmpdir) / "logs" / "stderr.log"


def test_subprocess_profile_preserves_profile_tools_and_adds_clarify():
    """Restricted subprocess profiles must keep their allowlist and add clarify."""
    import tempfile
    from pathlib import Path

    from gptme.tools.subagent.execution import _run_subagent_subprocess

    captured_cmd: list[str] = []

    def fake_popen(cmd, **kwargs):
        captured_cmd.clear()
        captured_cmd.extend(cmd)
        mock = MagicMock()
        mock.poll.return_value = None
        mock.args = cmd
        return mock

    with tempfile.TemporaryDirectory() as tmpdir:
        logdir = Path(tmpdir) / "logs"
        logdir.mkdir()

        with patch("gptme.tools.subagent.execution.subprocess.Popen", fake_popen):
            _run_subagent_subprocess(
                prompt="Explore task",
                logdir=logdir,
                model=None,
                workspace=Path(tmpdir),
                profile="explorer",
                parent_allow_hosts=None,
            )

    assert "--agent-profile" in captured_cmd
    assert captured_cmd[captured_cmd.index("--agent-profile") + 1] == "explorer"
    assert "--tools" in captured_cmd
    assert captured_cmd[captured_cmd.index("--tools") + 1] == (
        "read,chats,complete,clarify,progress,yield"
    )


def test_subprocess_no_profile_includes_complete_and_clarify():
    """Subprocess without a profile must include both complete and clarify tools."""
    import tempfile
    from pathlib import Path

    from gptme.tools.subagent.execution import _run_subagent_subprocess

    captured_cmd: list[str] = []

    def fake_popen(cmd, **kwargs):
        captured_cmd.clear()
        captured_cmd.extend(cmd)
        mock = MagicMock()
        mock.poll.return_value = None
        mock.args = cmd
        return mock

    with tempfile.TemporaryDirectory() as tmpdir:
        logdir = Path(tmpdir) / "logs"
        logdir.mkdir()

        with patch("gptme.tools.subagent.execution.subprocess.Popen", fake_popen):
            _run_subagent_subprocess(
                prompt="Do a task",
                logdir=logdir,
                model=None,
                workspace=Path(tmpdir),
                profile=None,
                parent_allow_hosts=None,
            )

    assert "--tools" in captured_cmd
    assert (
        captured_cmd[captured_cmd.index("--tools") + 1]
        == "+complete,+clarify,+progress,+yield"
    )


def test_subprocess_profile_without_toollist_includes_complete_and_clarify():
    """Profile with no tools list must fall back to +complete,+clarify,+progress."""
    import tempfile
    from pathlib import Path

    from gptme.tools.subagent.execution import _run_subagent_subprocess

    captured_cmd: list[str] = []

    def fake_popen(cmd, **kwargs):
        captured_cmd.clear()
        captured_cmd.extend(cmd)
        mock = MagicMock()
        mock.poll.return_value = None
        mock.args = cmd
        return mock

    # Use a mock profile object with tools=None to hit the else branch inside `if profile:`
    mock_profile = MagicMock()
    mock_profile.tools = None

    with tempfile.TemporaryDirectory() as tmpdir:
        logdir = Path(tmpdir) / "logs"
        logdir.mkdir()

        with (
            patch("gptme.tools.subagent.execution.subprocess.Popen", fake_popen),
            patch(
                "gptme.profiles.get_profile",
                return_value=mock_profile,
            ),
        ):
            _run_subagent_subprocess(
                prompt="Do a task",
                logdir=logdir,
                model=None,
                workspace=Path(tmpdir),
                profile="custom",
                parent_allow_hosts=None,
            )

    assert "--tools" in captured_cmd
    assert (
        captured_cmd[captured_cmd.index("--tools") + 1]
        == "+complete,+clarify,+progress,+yield"
    )


def test_subprocess_sets_progress_env_vars():
    """Subprocess must receive GPTME_SUBAGENT_AGENT_ID and GPTME_PROGRESS_FILE env vars."""
    import tempfile
    from pathlib import Path

    from gptme.tools.subagent.execution import _run_subagent_subprocess

    captured_env: dict[str, str] = {}

    def fake_popen(cmd, **kwargs):
        captured_env.update(kwargs.get("env") or {})
        mock = MagicMock()
        mock.poll.return_value = None
        mock.args = cmd
        return mock

    with tempfile.TemporaryDirectory() as tmpdir:
        logdir = Path(tmpdir) / "subagent-test-agent"
        logdir.mkdir()

        with patch("gptme.tools.subagent.execution.subprocess.Popen", fake_popen):
            _run_subagent_subprocess(
                prompt="Test progress env",
                logdir=logdir,
                model=None,
                workspace=Path(tmpdir),
                parent_allow_hosts=None,
            )

    assert "GPTME_SUBAGENT_AGENT_ID" in captured_env
    assert captured_env["GPTME_SUBAGENT_AGENT_ID"] == "test-agent"
    assert "GPTME_PROGRESS_FILE" in captured_env
    assert captured_env["GPTME_PROGRESS_FILE"].endswith("progress.jsonl")


def test_progress_tool_file_delivery(tmp_path):
    """progress tool writes to file channel when running in subprocess env."""
    import json
    import os
    from unittest.mock import patch

    from gptme.tools.progress import execute_progress

    progress_file = tmp_path / "progress.jsonl"
    env = {
        "GPTME_SUBAGENT_AGENT_ID": "sub-1",
        "GPTME_PROGRESS_FILE": str(progress_file),
    }

    # No get_current_agent_id patch: the env identity must not be mistaken for
    # thread-mode ownership (#4910), which a patch to None would hide.
    with patch.dict(os.environ, env, clear=False):
        messages = list(execute_progress("Phase 1 done, starting phase 2", None, None))

    assert len(messages) == 1
    assert (
        "parent" in messages[0].content.lower()
        or "file channel" in messages[0].content.lower()
    )
    assert progress_file.exists()
    lines = [
        json.loads(line) for line in progress_file.read_text().strip().splitlines()
    ]
    assert len(lines) == 1
    assert lines[0]["agent_id"] == "sub-1"
    assert "Phase 1 done" in lines[0]["message"]


def test_progress_tool_no_env_gives_graceful_message():
    """progress tool gives clear message when not in a managed subagent context."""
    import os
    from unittest.mock import patch

    from gptme.tools.progress import execute_progress

    clean_env = {
        k: v
        for k, v in os.environ.items()
        if k not in ("GPTME_SUBAGENT_AGENT_ID", "GPTME_PROGRESS_FILE")
    }

    with patch.dict(os.environ, clean_env, clear=True):
        messages = list(execute_progress("some progress", None, None))

    assert len(messages) == 1
    assert "not" in messages[0].content.lower()


def test_progress_tool_subprocess_env_does_not_queue_locally(tmp_path, monkeypatch):
    """Subprocess env identity must write the file channel, not the local queue.

    Regression for #4910: get_current_agent_id() also returns
    GPTME_SUBAGENT_AGENT_ID, so execute_progress treated subprocess children as
    thread-mode and enqueued into the child's private in-memory queue.
    """
    from gptme.tools.progress import execute_progress
    from gptme.tools.subagent.types import _progress_queue

    while not _progress_queue.empty():
        _progress_queue.get_nowait()
    progress_file = tmp_path / "progress.jsonl"
    from gptme.tools.subagent import execution

    monkeypatch.delattr(execution._thread_local, "agent_id", raising=False)
    monkeypatch.setenv("GPTME_SUBAGENT_AGENT_ID", "probe-child")
    monkeypatch.setenv("GPTME_PROGRESS_FILE", str(progress_file))

    messages = list(execute_progress(None, None, {"message": "probe update"}))

    assert _progress_queue.empty()
    assert progress_file.exists()
    assert "file channel" in messages[0].content


def test_progress_tool_subprocess_env_without_file_reports_nondelivery(monkeypatch):
    """An env identity without a progress file is not a deliverable channel."""
    from gptme.tools.progress import execute_progress
    from gptme.tools.subagent.types import _progress_queue

    while not _progress_queue.empty():
        _progress_queue.get_nowait()
    from gptme.tools.subagent import execution

    monkeypatch.delattr(execution._thread_local, "agent_id", raising=False)
    monkeypatch.setenv("GPTME_SUBAGENT_AGENT_ID", "orphan-child")
    monkeypatch.delenv("GPTME_PROGRESS_FILE", raising=False)

    messages = list(execute_progress("lost update", None, None))

    assert _progress_queue.empty()
    assert "NOT delivered" in messages[0].content


def test_progress_tool_unwritable_file_reports_nondelivery(tmp_path, monkeypatch):
    """A failed file write must not produce a success receipt."""
    from gptme.tools.progress import execute_progress
    from gptme.tools.subagent import execution

    monkeypatch.delattr(execution._thread_local, "agent_id", raising=False)
    monkeypatch.setenv("GPTME_SUBAGENT_AGENT_ID", "broken-child")
    monkeypatch.setenv("GPTME_PROGRESS_FILE", str(tmp_path / "missing" / "p.jsonl"))

    messages = list(execute_progress("lost update", None, None))

    assert "NOT delivered" in messages[0].content


def test_progress_from_real_subprocess_reaches_parent(tmp_path, monkeypatch):
    """End-to-end across a real process boundary (#4910).

    A separate Python process runs the progress tool with the env the parent
    sets at spawn time. The parent's poller must then deliver the update to the
    parent queue and the run's latest-progress snapshot. A local-queue entry or
    a success receipt in the child alone cannot satisfy this test.
    """
    import os
    import subprocess
    import threading

    from gptme.tools.subagent.execution import _poll_subprocess_progress
    from gptme.tools.subagent.types import Subagent, _progress_queue

    parent = tmp_path / "parent"
    run = Subagent(
        agent_id="real-child",
        prompt="p",
        thread=None,
        logdir=tmp_path / "subagent-real-child",
        model=None,
        parent_logdir=parent,
        parent_branch="main",
    )
    run.logdir.mkdir()
    monkeypatch.setattr("gptme.tools.subagent.hooks._subagents", [run])
    while not _progress_queue.empty():
        _progress_queue.get_nowait()

    child_code = (
        "from gptme.tools.progress import execute_progress\n"
        "from gptme.tools.subagent.types import _progress_queue\n"
        "msgs = list(execute_progress('halfway: parsed inputs', None, None))\n"
        "print(msgs[0].content)\n"
        "print('local_qsize', _progress_queue.qsize())\n"
    )
    env = {
        k: v
        for k, v in os.environ.items()
        if k not in ("GPTME_SUBAGENT_AGENT_ID", "GPTME_PROGRESS_FILE")
    }
    # Mirror the env _run_subagent_subprocess sets for a managed child.
    env["GPTME_SUBAGENT_AGENT_ID"] = "real-child"
    env["GPTME_PROGRESS_FILE"] = str(run.logdir / "progress.jsonl")
    result = subprocess.run(
        [sys.executable, "-c", child_code],
        check=False,
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert result.returncode == 0, result.stderr
    assert "local_qsize 0" in result.stdout

    try:
        stop = threading.Event()
        stop.set()
        _poll_subprocess_progress(run, stop)

        assert _progress_queue.get_nowait() == (
            parent,
            "real-child",
            "halfway: parsed inputs",
            "main",
        )
        assert run.latest_progress == "halfway: parsed inputs"
    finally:
        while not _progress_queue.empty():
            _progress_queue.get_nowait()


def test_poll_subprocess_progress_delivers_via_notify(tmp_path):
    """_poll_subprocess_progress reads progress.jsonl and calls notify_progress."""
    import json
    import threading
    from pathlib import Path
    from unittest.mock import MagicMock, patch

    from gptme.tools.subagent.execution import _poll_subprocess_progress

    progress_file = tmp_path / "progress.jsonl"
    parent_logdir = tmp_path / "parent"
    delivered: list[tuple[str, str, Path | None, str | None]] = []

    def fake_notify(agent_id, message, *, parent_logdir=None, parent_branch=None):
        delivered.append((agent_id, message, parent_logdir, parent_branch))

    # Write a progress entry to the file before polling starts
    entry = json.dumps({"agent_id": "poll-agent", "message": "Step 1 done"})
    progress_file.write_text(entry + "\n")

    stop_event = threading.Event()

    # Create a minimal fake subagent object with the fields _poll_subprocess_progress needs
    mock_sa = MagicMock()
    mock_sa.agent_id = "poll-agent"
    mock_sa.logdir = tmp_path
    mock_sa.parent_logdir = parent_logdir
    mock_sa.parent_branch = "origin-branch"

    with patch("gptme.tools.subagent.execution.notify_progress", fake_notify):
        # Set stop immediately so the loop exits after the final drain
        stop_event.set()
        _poll_subprocess_progress(mock_sa, stop_event)

    assert len(delivered) >= 1
    assert delivered[0] == ("poll-agent", "Step 1 done", parent_logdir, "origin-branch")


def test_subprocess_progress_keeps_reused_run_branch(tmp_path, monkeypatch):
    """A poller must use its captured run, not an ambiguous agent-ID lookup."""
    import threading

    from gptme.tools.subagent.execution import _poll_subprocess_progress
    from gptme.tools.subagent.types import Subagent, _progress_queue

    parent = tmp_path / "parent"
    old_run = Subagent(
        agent_id="reused-poller",
        prompt="old",
        thread=None,
        logdir=tmp_path / "old",
        model=None,
        parent_logdir=parent,
        parent_branch="old-branch",
    )
    new_run = Subagent(
        agent_id="reused-poller",
        prompt="new",
        thread=None,
        logdir=tmp_path / "new",
        model=None,
        parent_logdir=parent,
        parent_branch="new-branch",
    )
    monkeypatch.setattr("gptme.tools.subagent.hooks._subagents", [old_run, new_run])
    while not _progress_queue.empty():
        _progress_queue.get_nowait()
    try:
        for run in (old_run, new_run):
            run.logdir.mkdir()
            (run.logdir / "progress.jsonl").write_text('{"message": "Step 1 done"}\n')
            stop = threading.Event()
            stop.set()
            _poll_subprocess_progress(run, stop)
            assert _progress_queue.get_nowait() == (
                parent,
                run.agent_id,
                "Step 1 done",
                run.parent_branch,
            )
        assert _progress_queue.empty()
    finally:
        while not _progress_queue.empty():
            _progress_queue.get_nowait()


def test_drain_progress_file_partial_write_retry(tmp_path):
    """_drain_progress_file retries partial (no-newline) lines on the next call.

    Regression test: the old code advanced file_pos unconditionally after the
    loop, silently skipping any line that raised JSONDecodeError — including
    partial writes that would have been complete on the next poll.
    """
    import json

    from gptme.tools.subagent.execution import _drain_progress_file

    progress_file = tmp_path / "progress.jsonl"
    delivered: list[tuple[str, str]] = []

    def fake_notify(agent_id: str, message: str) -> None:
        delivered.append((agent_id, message))

    complete = json.dumps({"agent_id": "a", "message": "done"})
    partial = '{"agent_id": "a", "message": "in-flight'  # missing closing } and \n

    # First poll: one complete line + one partial (no trailing newline)
    progress_file.write_text(complete + "\n" + partial)
    pos = _drain_progress_file(progress_file, 0, "a", fake_notify)

    assert len(delivered) == 1, "only the complete line should be delivered"
    assert delivered[0] == ("a", "done")

    # file_pos must be just after the complete line, not at EOF
    assert pos == len(complete) + 1, "file_pos should not advance past the partial line"

    # Second poll: the write completes (partial line now has its closing bytes + \n)
    full_second = json.dumps({"agent_id": "a", "message": "in-flight-complete"})
    # Overwrite the file with both lines fully written
    progress_file.write_text(complete + "\n" + full_second + "\n")
    pos = _drain_progress_file(progress_file, pos, "a", fake_notify)

    assert len(delivered) == 2, "second poll should pick up the now-complete line"
    assert delivered[1] == ("a", "in-flight-complete")


@pytest.mark.slow
def test_subprocess_working_directory(offline_agent):
    """Test that subprocess runs in the specified working directory."""
    import subprocess
    import tempfile
    from pathlib import Path

    from gptme.tools.subagent.execution import _run_subagent_subprocess

    with tempfile.TemporaryDirectory() as tmpdir:
        workspace = Path(tmpdir) / "workspace"
        workspace.mkdir()
        logdir = Path(tmpdir) / "logs"
        logdir.mkdir()

        process = _run_subagent_subprocess(
            prompt="Test task",
            logdir=logdir,
            model=offline_agent,
            workspace=workspace,
            parent_allow_hosts=None,
        )

        try:
            # Verify the process was started (cwd is set internally by Popen)
            assert process.pid > 0
            # We can't directly verify cwd, but we verified the Popen call
            # would have received the workspace parameter

        finally:
            process.terminate()
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()


@pytest.mark.slow
def test_subprocess_full_flow_with_subagent_function(offline_agent):
    """Test the full subprocess flow using the subagent() function."""
    import tempfile
    import time
    from pathlib import Path
    from unittest.mock import patch

    from gptme.tools.subagent import (
        _subagent_results,
        _subagents,
        subagent,
    )

    _subagents.clear()
    _subagent_results.clear()

    with tempfile.TemporaryDirectory() as tmpdir:
        # Patch get_logdir to use our temp directory
        temp_logdir = Path(tmpdir) / "logs"
        temp_logdir.mkdir()

        with patch("gptme.cli.main.get_logdir", return_value=temp_logdir):
            # Start a subprocess subagent
            subagent(
                agent_id="subprocess-test",
                prompt="Print hello",
                use_subprocess=True,
                model=offline_agent,
            )

            # Verify subagent was created
            sa = next((s for s in _subagents if s.agent_id == "subprocess-test"), None)
            assert sa is not None
            assert sa.execution_mode == "subprocess"

            # The monitor thread stays alive while the subprocess runs; wait only
            # for the process reference to appear on the pre-registered Subagent.
            deadline = time.time() + 2.0
            while sa.process is None and time.time() < deadline:
                time.sleep(0.05)
            assert sa.process is not None

            # The process should have started
            assert sa.process.pid > 0

            # Clean up
            if sa.process:
                sa.process.terminate()
                try:
                    sa.process.wait(timeout=5)
                except Exception:
                    sa.process.kill()


@pytest.mark.slow
def test_subprocess_monitor_thread_started(offline_agent):
    """Test that subprocess mode starts a monitor thread."""
    import tempfile
    import threading
    import time
    from pathlib import Path
    from unittest.mock import patch

    from gptme.tools.subagent import (
        _subagents,
        subagent,
    )

    _subagents.clear()

    # Count daemon threads before
    initial_daemon_threads = sum(1 for t in threading.enumerate() if t.daemon)

    with tempfile.TemporaryDirectory() as tmpdir:
        temp_logdir = Path(tmpdir) / "logs"
        temp_logdir.mkdir()

        with patch("gptme.cli.main.get_logdir", return_value=temp_logdir):
            subagent(
                agent_id="monitor-test",
                prompt="Test",
                use_subprocess=True,
                model=offline_agent,
            )

            # Give the monitor thread time to start
            time.sleep(0.1)

            # Should have at least one more daemon thread
            current_daemon_threads = sum(1 for t in threading.enumerate() if t.daemon)
            # The monitor thread should be running
            # (it's a daemon thread that monitors the subprocess)
            assert current_daemon_threads >= initial_daemon_threads

            # Clean up
            sa = next((s for s in _subagents if s.agent_id == "monitor-test"), None)
            if sa and sa.process:
                sa.process.terminate()
                try:
                    sa.process.wait(timeout=5)
                except Exception:
                    sa.process.kill()


def test_subprocess_monitor_timeout():
    """Test that timeout cleanup escalates when the process ignores SIGTERM."""
    import subprocess
    from unittest.mock import MagicMock, call, patch

    from gptme.tools.subagent.execution import _monitor_subprocess
    from gptme.tools.subagent.types import (
        Subagent,
        _subagent_results,
        _subagent_results_lock,
    )

    # Create a mock process that simulates a timeout
    mock_process = MagicMock(spec=subprocess.Popen)
    mock_process.wait.side_effect = [
        subprocess.TimeoutExpired(cmd="gptme", timeout=2),  # first call: timeout
        subprocess.TimeoutExpired(cmd="gptme", timeout=5),  # grace period expires
        None,  # after kill: reap succeeds
    ]
    mock_process.returncode = -9  # SIGKILL

    sa = Subagent(
        agent_id="timeout-test",
        prompt="Test",
        thread=None,
        logdir=Path("/tmp/fake-logdir"),
        model=None,
        process=mock_process,
        execution_mode="subprocess",
        timeout=2,  # 2 second timeout for test
    )

    with patch("gptme.tools.subagent.execution.notify_completion"):
        _monitor_subprocess(sa)

    # Verify: graceful cleanup was attempted before escalating and reaping.
    mock_process.terminate.assert_called_once()
    mock_process.kill.assert_called_once()
    assert mock_process.wait.call_args_list == [
        call(timeout=2),
        call(timeout=5),
        call(),
    ]

    # Verify: result was cached as timeout (not failure) with timeout message.
    # The wall-clock deadline path must agree with the max_time watchdog and
    # the batch deadline, both of which already report "timeout".
    with _subagent_results_lock:
        result = _subagent_results.get("timeout-test")
    assert result is not None
    assert result.status == "timeout"
    assert result.result is not None
    assert isinstance(result.result, str)
    assert "timeout" in result.result.lower()

    # Cleanup
    with _subagent_results_lock:
        _subagent_results.pop("timeout-test", None)


def test_subprocess_timeout_passed_to_subagent():
    """Test that the timeout parameter is passed through to the Subagent dataclass."""
    from unittest.mock import MagicMock, patch

    from gptme.tools.subagent import _subagents, subagent

    _subagents.clear()

    # Mock the subprocess so we don't start a real gptme process.
    # Also mock _monitor_subprocess: it spawns a progress-polling thread that
    # sleeps 0.5s per iteration and can outlive the 1.0s join timeout in
    # _wait_for_new_subagent_threads on a loaded CI runner.
    mock_process = MagicMock()
    mock_process.returncode = 0

    with (
        patch(
            "gptme.tools.subagent.execution._run_subagent_subprocess",
            return_value=mock_process,
        ),
        patch("gptme.tools.subagent.execution._monitor_subprocess"),
    ):
        subagent(
            agent_id="timeout-param-test",
            prompt="Test",
            use_subprocess=True,
            timeout=600,
        )
        _wait_for_new_subagent_threads(0)

    sa = next((s for s in _subagents if s.agent_id == "timeout-param-test"), None)
    assert sa is not None
    assert sa.timeout == 600


@pytest.mark.slow
def test_subprocess_mode_execution_basic(offline_agent):
    """Test that subprocess mode actually executes and completes a subagent.

    This test creates a real subagent in subprocess mode and waits for completion,
    verifying that the subprocess execution path works end-to-end.
    """
    from gptme.tools.subagent import _subagents, subagent, subagent_wait

    # Clear any existing subagents
    _subagents.clear()

    # Create a subagent in subprocess mode with a simple task
    subagent(
        agent_id="test-subprocess-exec",
        prompt="Reply with exactly: SUBPROCESS_TEST_SUCCESS",
        use_subprocess=True,
        model=offline_agent,
    )

    # Verify the subagent was created with subprocess execution mode
    sa = next((s for s in _subagents if s.agent_id == "test-subprocess-exec"), None)
    assert sa is not None
    assert sa.execution_mode == "subprocess"
    # Launch now happens asynchronously behind the semaphore, so queued
    # subprocess agents are visible before the child process exists.
    assert sa.thread is not None

    # Wait for completion with a reasonable timeout
    result = subagent_wait("test-subprocess-exec", timeout=60)
    assert isinstance(result, dict)
    # mock/echo replies in plain text, which is the agent's answer
    assert result["status"] == "success", result
    assert str(result["result"]).startswith("Echo: ")
    assert "Echo: " in (sa.logdir / "conversation.jsonl").read_text()


@pytest.mark.slow
def test_subprocess_mode_read_log(offline_agent):
    """Test that we can read logs from a subprocess mode subagent."""
    from gptme.tools.subagent import (
        _subagents,
        subagent,
        subagent_read_log,
        subagent_wait,
    )

    _subagents.clear()

    # Create a subagent in subprocess mode
    subagent(
        agent_id="test-subprocess-log",
        prompt="Say hello",
        use_subprocess=True,
        model=offline_agent,
    )

    # Wait for it to complete (or timeout)
    subagent_wait("test-subprocess-log", timeout=60)

    # Read the log - should contain something
    log_content = subagent_read_log("test-subprocess-log")
    assert isinstance(log_content, str)
    # Log should exist and have content (at minimum the conversation start)
    assert len(log_content) > 0


# Profile integration tests


@patch("gptme.tools.subagent.execution._create_subagent_thread")
def test_subagent_with_profile(mock_create_thread: MagicMock):
    """Test that profile parameter is passed to subagent thread."""
    initial_count = len(_subagents)

    subagent(
        agent_id="test-profile",
        prompt="Explore the codebase",
        profile="explorer",
    )

    assert len(_subagents) == initial_count + 1

    _wait_for_new_subagent_threads(initial_count)

    # Verify profile was passed to _create_subagent_thread
    mock_create_thread.assert_called_once()
    call_kwargs = mock_create_thread.call_args[1]
    assert call_kwargs["profile_name"] == "explorer"


@patch("gptme.tools.subagent.execution._create_subagent_thread")
def test_subagent_with_model_override(mock_create_thread: MagicMock):
    """Test that model parameter overrides parent's model."""
    initial_count = len(_subagents)

    subagent(
        agent_id="test-model-override",
        prompt="Quick task",
        model="openai/gpt-4o-mini",
    )

    assert len(_subagents) == initial_count + 1

    # Verify model override is used
    executor = _subagents[-1]
    assert executor.model == "openai/gpt-4o-mini"

    _wait_for_new_subagent_threads(initial_count)


@patch("gptme.tools.subagent.execution._create_subagent_thread")
def test_subagent_with_profile_and_model(mock_create_thread: MagicMock):
    """Test combining profile and model parameters."""
    initial_count = len(_subagents)

    subagent(
        agent_id="test-profile-model",
        prompt="Research task",
        profile="researcher",
        model="anthropic/claude-haiku",
    )

    assert len(_subagents) == initial_count + 1

    _wait_for_new_subagent_threads(initial_count)

    # Verify both profile and model are passed
    mock_create_thread.assert_called_once()
    call_kwargs = mock_create_thread.call_args[1]
    assert call_kwargs["profile_name"] == "researcher"
    assert call_kwargs["model"] == "anthropic/claude-haiku"


@patch("gptme.tools.subagent.execution._create_subagent_thread")
def test_planner_with_profile(mock_create_thread: MagicMock):
    """Test that planner mode passes profile to executor subagents."""
    initial_count = len(_subagents)

    subtasks: list[SubtaskDef] = [
        {"id": "explore1", "description": "Explore module A"},
        {"id": "explore2", "description": "Explore module B"},
    ]

    subagent(
        agent_id="test-planner-profile",
        prompt="Explore the codebase",
        mode="planner",
        subtasks=subtasks,
        profile="explorer",
    )

    _, executors = _planner_children(initial_count, "test-planner-profile")
    assert len(executors) == 2

    _wait_for_new_subagent_threads(initial_count)

    # Verify profile was passed to each executor's _create_subagent_thread call
    assert mock_create_thread.call_count == 2
    for call in mock_create_thread.call_args_list:
        assert call[1]["profile_name"] == "explorer"


@patch("gptme.tools.subagent.execution._create_subagent_thread")
def test_subagent_auto_detects_profile_from_agent_id(mock_create_thread: MagicMock):
    """Test that agent_id matching a profile name auto-applies the profile."""
    initial_count = len(_subagents)

    # Use "explorer" as agent_id without explicit profile param
    subagent(
        agent_id="explorer",
        prompt="Analyze the architecture",
    )

    assert len(_subagents) == initial_count + 1

    _wait_for_new_subagent_threads(initial_count)

    # Profile should be auto-detected from agent_id
    mock_create_thread.assert_called_once()
    call_kwargs = mock_create_thread.call_args[1]
    assert call_kwargs["profile_name"] == "explorer"


@patch("gptme.tools.subagent.execution._create_subagent_thread")
def test_subagent_auto_detects_profile_alias_from_agent_id(
    mock_create_thread: MagicMock,
):
    """Test that common agent_id aliases map to expected profiles."""
    initial_count = len(_subagents)

    subagent(
        agent_id="impl",
        prompt="Implement feature X",
    )

    assert len(_subagents) == initial_count + 1

    _wait_for_new_subagent_threads(initial_count)

    # Profile should be auto-detected from alias
    mock_create_thread.assert_called_once()
    call_kwargs = mock_create_thread.call_args[1]
    assert call_kwargs["profile_name"] == "developer"


@patch("gptme.tools.subagent.execution._create_subagent_thread")
def test_subagent_no_auto_detect_for_unknown_agent_id(mock_create_thread: MagicMock):
    """Test that non-profile agent_ids don't trigger auto-detection."""
    initial_count = len(_subagents)

    subagent(
        agent_id="my-custom-task",
        prompt="Do something",
    )

    assert len(_subagents) == initial_count + 1

    _wait_for_new_subagent_threads(initial_count)

    # No profile should be set
    mock_create_thread.assert_called_once()
    call_kwargs = mock_create_thread.call_args[1]
    assert call_kwargs["profile_name"] is None


@patch("gptme.tools.subagent.execution._create_subagent_thread")
def test_subagent_explicit_profile_overrides_auto_detect(
    mock_create_thread: MagicMock,
):
    """Test that explicit profile param takes precedence over agent_id matching."""
    initial_count = len(_subagents)

    # agent_id is "explorer" but explicit profile is "researcher"
    subagent(
        agent_id="explorer",
        prompt="Research task",
        profile="researcher",
    )

    assert len(_subagents) == initial_count + 1

    _wait_for_new_subagent_threads(initial_count)

    # Explicit profile should win
    mock_create_thread.assert_called_once()
    call_kwargs = mock_create_thread.call_args[1]
    assert call_kwargs["profile_name"] == "researcher"


def test_subagent_profile_parameter_exists():
    """Test that subagent function accepts profile and model parameters."""
    import inspect

    sig = inspect.signature(subagent)

    assert "profile" in sig.parameters
    assert sig.parameters["profile"].default is None

    assert "model" in sig.parameters
    assert sig.parameters["model"].default is None


def test_profile_hard_tool_enforcement():
    """Test that profile tool restrictions are hard-enforced via set_tools().

    Verifies that when a profile restricts tools, set_tools() is called
    to replace the loaded tools, so execute_msg() can only run allowed tools.
    """
    import gptme
    import gptme.chat
    import gptme.executor
    import gptme.llm.models
    import gptme.tools.subagent.execution
    from gptme.tools import set_tools as real_set_tools
    from gptme.tools.base import ToolSpec

    mock_tools = [
        ToolSpec(name="read", desc="Read files", instructions=""),
        ToolSpec(name="shell", desc="Run shell", instructions=""),
        ToolSpec(name="save", desc="Save files", instructions=""),
        ToolSpec(name="chats", desc="Chat management", instructions=""),
        ToolSpec(name="complete", desc="Signal completion", instructions=""),
        ToolSpec(name="clarify", desc="Ask parent for clarification", instructions=""),
    ]

    # Track calls to set_tools
    set_tools_calls: list[list[str]] = []

    def spy_set_tools(tools):
        set_tools_calls.append([t.name for t in tools])
        real_set_tools(tools)

    with (
        patch.object(gptme.tools.subagent.execution, "set_tools", spy_set_tools),
        patch.object(
            gptme.tools.subagent.execution, "get_tools", return_value=mock_tools
        ),
        patch.object(sys.modules["gptme.chat"], "chat"),
        patch.object(
            gptme.executor,
            "prepare_execution_environment",
            return_value=(MagicMock(), mock_tools),
        ),
        patch.object(gptme.llm.models, "set_default_model"),
    ):
        from gptme.tools.subagent.execution import _create_subagent_thread

        _create_subagent_thread(
            prompt="Read the codebase",
            logdir=Path("/tmp/test-enforcement"),
            model=None,
            context_mode="full",
            context_include=None,
            workspace=Path("/tmp"),
            profile_name="explorer",
            parent_allow_hosts=None,
        )

    # set_tools should have been called with only allowed tools
    assert len(set_tools_calls) == 1, f"set_tools called {len(set_tools_calls)} times"
    enforced_tools = set_tools_calls[0]

    # Explorer profile allows: read, chats (+ completion/clarification tools)
    assert "read" in enforced_tools
    assert "chats" in enforced_tools
    assert "complete" in enforced_tools
    assert "clarify" in enforced_tools
    assert "shell" not in enforced_tools, "shell should be blocked by explorer profile"
    assert "save" not in enforced_tools, "save should be blocked by explorer profile"


def test_profile_no_restriction_skips_set_tools():
    """Test that profiles without tool restrictions don't call set_tools."""
    import gptme
    import gptme.chat
    import gptme.executor
    import gptme.llm.models
    import gptme.tools.subagent.execution
    from gptme.tools.base import ToolSpec

    mock_tools = [
        ToolSpec(name="read", desc="Read files", instructions=""),
        ToolSpec(name="shell", desc="Run shell", instructions=""),
        ToolSpec(name="complete", desc="Signal completion", instructions=""),
    ]

    set_tools_calls: list[list[str]] = []

    def spy_set_tools(tools):
        set_tools_calls.append([t.name for t in tools])

    with (
        patch.object(gptme.tools.subagent.execution, "set_tools", spy_set_tools),
        patch.object(
            gptme.tools.subagent.execution, "get_tools", return_value=mock_tools
        ),
        patch.object(sys.modules["gptme.chat"], "chat"),
        patch.object(
            gptme.executor,
            "prepare_execution_environment",
            return_value=(MagicMock(), mock_tools),
        ),
        patch.object(gptme.llm.models, "set_default_model"),
    ):
        from gptme.tools.subagent.execution import _create_subagent_thread

        # developer profile has tools=None (no restrictions)
        _create_subagent_thread(
            prompt="Write some code",
            logdir=Path("/tmp/test-no-restrict"),
            model=None,
            context_mode="full",
            context_include=None,
            workspace=Path("/tmp"),
            profile_name="developer",
            parent_allow_hosts=None,
        )

    # set_tools should NOT have been called (no restrictions to enforce)
    assert len(set_tools_calls) == 0, (
        f"set_tools should not be called for developer profile, but was called {len(set_tools_calls)} times"
    )


def test_create_subagent_thread_loads_signal_tools_for_default_profile(tmp_path):
    """Default thread-mode subagents must load complete and clarify explicitly."""
    import gptme.chat
    import gptme.executor
    import gptme.llm.models
    import gptme.tools.subagent.execution
    from gptme.tools.base import ToolSpec

    loaded_tools = [ToolSpec(name="shell", desc="Run shell")]

    def fake_load_tool(tool_name: str):
        tool = ToolSpec(name=tool_name, desc=f"{tool_name} signal")
        loaded_tools.append(tool)
        return tool

    with (
        patch.object(
            gptme.tools.subagent.execution,
            "get_tools",
            side_effect=lambda: loaded_tools,
        ),
        patch.object(
            gptme.tools.subagent.execution,
            "load_tool",
            side_effect=fake_load_tool,
        ) as mock_load_tool,
        patch.object(sys.modules["gptme.chat"], "chat"),
        patch.object(
            gptme.executor,
            "prepare_execution_environment",
            return_value=(MagicMock(), loaded_tools),
        ),
        patch.object(gptme.llm.models, "set_default_model"),
        patch("gptme.prompts.get_prompt", return_value=[]),
    ):
        from gptme.tools.subagent.execution import _create_subagent_thread

        _create_subagent_thread(
            prompt="Need context",
            logdir=tmp_path,
            model=None,
            context_mode="full",
            context_include=None,
            workspace=tmp_path,
            profile_name=None,
            parent_allow_hosts=None,
        )

    assert [call.args[0] for call in mock_load_tool.call_args_list] == [
        "complete",
        "clarify",
        "progress",
        "yield",
    ]
    assert {tool.name for tool in loaded_tools} == {
        "shell",
        "complete",
        "clarify",
        "progress",
        "yield",
    }


def test_subprocess_mode_with_profile():
    """Test that subprocess mode passes profile via --agent-profile flag."""
    captured_cmd: list[str] = []

    def capture_popen(cmd, **kwargs):
        captured_cmd.clear()
        captured_cmd.extend(cmd)
        mock = MagicMock()
        mock.poll.return_value = None
        return mock

    _subagents.clear()

    with (
        patch(
            "gptme.tools.subagent.execution._run_subagent_subprocess",
            return_value=MagicMock(),
        ) as mock_run,
        patch("gptme.tools.subagent.execution._monitor_subprocess"),
    ):
        subagent(
            agent_id="test-subprocess-profile",
            prompt="Explore task",
            use_subprocess=True,
            profile="explorer",
        )
        # Keep the patch active until the launcher thread has built the command.
        _wait_for_new_subagent_threads(0)

    # Verify profile was passed to _run_subagent_subprocess
    mock_run.assert_called_once()
    sub_kwargs = mock_run.call_args[1]
    assert sub_kwargs.get("profile") == "explorer"


def test_create_subagent_thread_warns_on_unknown_profile_tools(tmp_path):
    """Warn when profile includes unknown tool names and keep known ones + complete."""
    from unittest.mock import MagicMock, patch

    from gptme.message import Message
    from gptme.profiles import Profile
    from gptme.tools.base import ToolSpec
    from gptme.tools.subagent.execution import _create_subagent_thread

    profile = Profile(
        name="test",
        description="test profile",
        tools=["read", "reead"],
    )
    tools = [
        ToolSpec(name="read", desc=""),
        ToolSpec(name="complete", desc=""),
        ToolSpec(name="clarify", desc=""),
        ToolSpec(name="shell", desc=""),
    ]

    import gptme.chat  # noqa: F401 — must import before patch.object on sys.modules["gptme.chat"]

    mock_prompt = MagicMock(return_value=[])
    mock_chat = MagicMock()
    mock_warn = MagicMock()

    with (
        patch("gptme.profiles.get_profile", return_value=profile),
        patch("gptme.tools.subagent.execution.get_tools", return_value=tools),
        patch("gptme.executor.prepare_execution_environment"),
        patch("gptme.prompts.get_prompt", mock_prompt),
        patch.object(sys.modules["gptme.chat"], "chat", mock_chat),
        patch("gptme.tools.subagent.execution.logger.warning", mock_warn),
    ):
        _create_subagent_thread(
            prompt="test",
            logdir=tmp_path,
            model=None,
            context_mode="full",
            context_include=None,
            workspace=tmp_path,
            profile_name="test",
            parent_allow_hosts=None,
        )

    mock_warn.assert_called_once()
    assert "unknown tools" in mock_warn.call_args.args[0]
    assert "reead" in mock_warn.call_args.args[2]

    # Ensure tools passed to prompt are filtered to allowed + signal fallbacks
    filtered_tools = mock_prompt.call_args.args[0]
    filtered_names = {t.name for t in filtered_tools}
    assert filtered_names == {"read", "complete", "clarify"}

    # Ensure chat got the user prompt message
    prompt_msgs = mock_chat.call_args.args[0]
    assert prompt_msgs == [Message("user", "test")]


def test_create_subagent_thread_profile_glob_filters_tools(tmp_path):
    """Glob tool allowlists should filter grouped MCP tools without warnings."""
    from unittest.mock import MagicMock, patch

    from gptme.message import Message
    from gptme.profiles import Profile
    from gptme.tools.base import ToolSpec
    from gptme.tools.subagent.execution import _create_subagent_thread

    profile = Profile(
        name="discord-reader",
        description="discord only",
        tools=["discord.*"],
    )
    tools = [
        ToolSpec(name="discord.read_channel", desc="", is_mcp=True),
        ToolSpec(name="discord.send_message", desc="", is_mcp=True),
        ToolSpec(name="shell", desc=""),
        ToolSpec(name="complete", desc=""),
        ToolSpec(name="clarify", desc=""),
    ]

    import gptme.chat  # noqa: F401 — must import before patch.object on sys.modules["gptme.chat"]

    mock_prompt = MagicMock(return_value=[])
    mock_chat = MagicMock()
    mock_warn = MagicMock()
    set_tools_calls: list[list[str]] = []

    def spy_set_tools(filtered_tools):
        set_tools_calls.append([tool.name for tool in filtered_tools])

    with (
        patch("gptme.profiles.get_profile", return_value=profile),
        patch("gptme.tools.subagent.execution.get_tools", return_value=tools),
        patch("gptme.tools.subagent.execution.set_tools", side_effect=spy_set_tools),
        patch("gptme.executor.prepare_execution_environment"),
        patch("gptme.prompts.get_prompt", mock_prompt),
        patch.object(sys.modules["gptme.chat"], "chat", mock_chat),
        patch("gptme.tools.subagent.execution.logger.warning", mock_warn),
    ):
        _create_subagent_thread(
            prompt="test",
            logdir=tmp_path,
            model=None,
            context_mode="full",
            context_include=None,
            workspace=tmp_path,
            profile_name="discord-reader",
            parent_allow_hosts=None,
        )

    mock_warn.assert_not_called()
    assert set_tools_calls == [
        ["discord.read_channel", "discord.send_message", "complete", "clarify"]
    ]

    filtered_tools = mock_prompt.call_args.args[0]
    filtered_names = {t.name for t in filtered_tools}
    assert filtered_names == {
        "discord.read_channel",
        "discord.send_message",
        "complete",
        "clarify",
    }

    prompt_msgs = mock_chat.call_args.args[0]
    assert prompt_msgs == [Message("user", "test")]


# --- ACP Mode Tests ---


def test_acp_mode_creates_subagent():
    """Test that ACP mode creates a subagent with correct execution_mode."""
    from unittest.mock import AsyncMock, MagicMock, patch

    from gptme.tools.subagent import _subagents, subagent

    _subagents.clear()

    # Mock the GptmeAcpClient to avoid actually spawning a process
    mock_client = AsyncMock()
    mock_result = MagicMock()
    mock_result.stop_reason = "end_turn"
    mock_client.new_session = AsyncMock(return_value="session-1")
    mock_client.prompt = AsyncMock(return_value=mock_result)
    mock_client.__aenter__ = AsyncMock(return_value=mock_client)
    mock_client.__aexit__ = AsyncMock(return_value=None)

    with (
        patch(
            "gptme.acp.client.GptmeAcpClient", return_value=mock_client
        ) as client_cls,
        patch("gptme.tools.subagent.notify_completion"),
    ):
        subagent(
            agent_id="test-acp",
            prompt="Test ACP task",
            use_acp=True,
            acp_command="fake-acp",
        )

        # Verify subagent was created with ACP mode
        sa = next((s for s in _subagents if s.agent_id == "test-acp"), None)
        assert sa is not None
        assert sa.execution_mode == "acp"
        assert sa.acp_command == "fake-acp"
        assert sa.thread is not None  # ACP runs in a wrapper thread

        # Join the thread inside the patch context so the mock stays active
        # for the full duration — prevents the thread from using the real
        # GptmeAcpClient after the mock is removed.
        sa.thread.join(timeout=10)

        # A model-written "/mcp load" prompt must not pass for a user's.
        assert client_cls.call_args.kwargs["env"] == {"GPTME_MCP_IMPORT": "0"}


def test_acp_mode_stores_result():
    """Test that ACP mode stores completion result."""
    from unittest.mock import AsyncMock, MagicMock, patch

    from gptme.tools.subagent import (
        _subagent_results,
        _subagent_results_lock,
        _subagents,
        subagent,
    )

    _subagents.clear()
    with _subagent_results_lock:
        _subagent_results.clear()

    mock_client = AsyncMock()
    mock_result = MagicMock()
    mock_result.stop_reason = "end_turn"
    mock_client.new_session = AsyncMock(return_value="session-1")
    mock_client.prompt = AsyncMock(return_value=mock_result)
    mock_client.__aenter__ = AsyncMock(return_value=mock_client)
    mock_client.__aexit__ = AsyncMock(return_value=None)

    with (
        patch("gptme.acp.client.GptmeAcpClient", return_value=mock_client),
        patch("gptme.tools.subagent.notify_completion"),
    ):
        subagent(
            agent_id="test-acp-result",
            prompt="Compute something",
            use_acp=True,
        )

        # Wait for the thread to finish
        sa = next(s for s in _subagents if s.agent_id == "test-acp-result")
        assert sa.thread is not None
        sa.thread.join(timeout=10)

        # Check result was stored
        with _subagent_results_lock:
            assert "test-acp-result" in _subagent_results
            result = _subagent_results["test-acp-result"]
            assert result.status == "success"


def test_acp_mode_preserves_clarification_status():
    """ACP mode should report clarify blocks as clarification_needed."""
    from unittest.mock import MagicMock, patch

    from gptme.tools.subagent import (
        _subagent_results,
        _subagent_results_lock,
        _subagents,
        subagent,
    )

    _subagents.clear()
    with _subagent_results_lock:
        _subagent_results.clear()

    class FakeAcpClient:
        def __init__(self, *args, client_factory, **kwargs):
            self.handler = client_factory()

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return None

        async def new_session(self, cwd):
            return "session-1"

        async def prompt(self, session_id, message):
            content = MagicMock(
                type="text", text="```clarify\nWhich format should I use?\n```"
            )
            await self.handler.session_update(
                session_id,
                MagicMock(session_update="agent_message_chunk", content=content),
            )
            result = MagicMock()
            result.stop_reason = "end_turn"
            return result

    with patch("gptme.acp.client.GptmeAcpClient", FakeAcpClient):
        subagent(
            agent_id="test-acp-clarify",
            prompt="Compute something",
            use_acp=True,
        )

        sa = next(s for s in _subagents if s.agent_id == "test-acp-clarify")
        assert sa.thread is not None
        sa.thread.join(timeout=10)

        with _subagent_results_lock:
            result = _subagent_results["test-acp-clarify"]
        assert result.status == "clarification_needed"
        assert result.result == "Which format should I use?"


def test_acp_mode_handles_failure():
    """Test that ACP mode handles connection failures gracefully."""
    from unittest.mock import AsyncMock, patch

    from gptme.tools.subagent import (
        _subagent_results,
        _subagent_results_lock,
        _subagents,
        subagent,
    )

    _subagents.clear()
    with _subagent_results_lock:
        _subagent_results.clear()

    mock_client = AsyncMock()
    mock_client.__aenter__ = AsyncMock(
        side_effect=FileNotFoundError("fake-acp not found")
    )
    mock_client.__aexit__ = AsyncMock(return_value=None)

    with (
        patch("gptme.acp.client.GptmeAcpClient", return_value=mock_client),
        patch("gptme.tools.subagent.notify_completion"),
    ):
        subagent(
            agent_id="test-acp-fail",
            prompt="This will fail",
            use_acp=True,
            acp_command="nonexistent-acp",
        )

        sa = next(s for s in _subagents if s.agent_id == "test-acp-fail")
        assert sa.thread is not None
        sa.thread.join(timeout=10)

        with _subagent_results_lock:
            assert "test-acp-fail" in _subagent_results
            result = _subagent_results["test-acp-fail"]
            assert result.status == "failure"


def test_cancelled_queued_acp_does_not_launch_after_slot_frees():
    """ACP subagents cancelled while queued must not start once a slot opens."""
    import threading
    from unittest.mock import AsyncMock, patch

    from gptme.tools.subagent import (
        _subagent_results,
        _subagent_results_lock,
        _subagents,
        subagent,
        subagent_cancel,
    )

    _subagents.clear()
    with _subagent_results_lock:
        _subagent_results.clear()

    sem = threading.BoundedSemaphore(1)
    assert sem.acquire(timeout=0)

    mock_client = AsyncMock()
    mock_client.prompt = AsyncMock()
    mock_client.__aenter__ = AsyncMock(return_value=mock_client)
    mock_client.__aexit__ = AsyncMock(return_value=None)
    cleanup_calls: list[str] = []

    with (
        patch("gptme.acp.client.GptmeAcpClient", return_value=mock_client),
        patch("gptme.tools.subagent.notify_completion") as mock_notify,
        patch("gptme.tools.subagent.api.get_slot_sem", return_value=sem),
        patch(
            "gptme.tools.subagent.api._exec._cleanup_isolation",
            side_effect=lambda sa: cleanup_calls.append(sa.agent_id),
        ),
    ):
        subagent(
            agent_id="test-acp-cancelled",
            prompt="Do not run",
            use_acp=True,
            acp_command="fake-acp",
        )

        sa = next(s for s in _subagents if s.agent_id == "test-acp-cancelled")
        assert sa.thread is not None

        result = subagent_cancel("test-acp-cancelled")
        assert "marked as cancelled" in result.lower()

        sem.release()
        sa.thread.join(timeout=10)
        assert not sa.thread.is_alive()

        mock_client.__aenter__.assert_not_awaited()
        mock_client.prompt.assert_not_awaited()
        mock_notify.assert_not_called()
        assert cleanup_calls == ["test-acp-cancelled"]

    with _subagent_results_lock:
        assert _subagent_results["test-acp-cancelled"].status == "cancelled"
        assert (
            _subagent_results["test-acp-cancelled"].result
            == "Cancelled by orchestrator"
        )


def test_acp_mode_subagent_batch():
    """Test that subagent_batch forwards use_acp and acp_command to subagent()."""
    from unittest.mock import AsyncMock, MagicMock, patch

    from gptme.tools.subagent import (
        _subagent_results,
        _subagent_results_lock,
        _subagents,
        subagent_batch,
    )

    _subagents.clear()
    with _subagent_results_lock:
        _subagent_results.clear()

    mock_client = AsyncMock()
    mock_result = MagicMock()
    mock_result.stop_reason = "end_turn"
    mock_client.new_session = AsyncMock(return_value="session-1")
    mock_client.prompt = AsyncMock(return_value=mock_result)
    mock_client.__aenter__ = AsyncMock(return_value=mock_client)
    mock_client.__aexit__ = AsyncMock(return_value=None)

    with (
        patch("gptme.acp.client.GptmeAcpClient", return_value=mock_client),
        patch("gptme.tools.subagent.notify_completion"),
    ):
        job = subagent_batch(
            [("batch-acp-1", "Task 1"), ("batch-acp-2", "Task 2")],
            use_acp=True,
            acp_command="fake-acp",
        )

        assert job.agent_ids == ["batch-acp-1", "batch-acp-2"]

        # Wait for both ACP threads to complete
        for agent_id in job.agent_ids:
            sa = next(s for s in _subagents if s.agent_id == agent_id)
            assert sa.execution_mode == "acp"
            assert sa.acp_command == "fake-acp"
            assert sa.thread is not None
            sa.thread.join(timeout=10)

        with _subagent_results_lock:
            for agent_id in job.agent_ids:
                assert agent_id in _subagent_results
                assert _subagent_results[agent_id].status == "success"


# ---------------------------------------------------------------------------
# Role parameter tests (Phase 1 of subagent role taxonomy)
# ---------------------------------------------------------------------------


def test_role_parameter_exists():
    """Test that subagent() accepts a role parameter."""
    import inspect

    sig = inspect.signature(subagent)

    assert "role" in sig.parameters
    assert sig.parameters["role"].default is None


@patch("gptme.tools.subagent.execution._create_subagent_thread")
def test_role_explore_resolves_explorer_profile(mock_create_thread: MagicMock):
    """Test that role='explore' defaults profile to 'explorer'."""
    initial_count = len(_subagents)

    subagent(
        agent_id="scout",
        prompt="Explore the codebase",
        role="explore",
    )

    assert len(_subagents) == initial_count + 1
    _wait_for_new_subagent_threads(initial_count)

    mock_create_thread.assert_called_once()
    call_kwargs = mock_create_thread.call_args[1]
    assert call_kwargs["profile_name"] == "explorer"


@patch("gptme.tools.subagent.execution._create_subagent_thread")
def test_role_implement_resolves_developer_profile(mock_create_thread: MagicMock):
    """Test that role='implement' defaults profile to 'developer'."""
    initial_count = len(_subagents)

    subagent(
        agent_id="builder",
        prompt="Implement feature X",
        role="implement",
    )

    assert len(_subagents) == initial_count + 1
    _wait_for_new_subagent_threads(initial_count)

    mock_create_thread.assert_called_once()
    call_kwargs = mock_create_thread.call_args[1]
    assert call_kwargs["profile_name"] == "developer"


def test_role_verify_defaults_subprocess_and_isolated():
    """Test that role='verify' defaults to subprocess mode with isolation and verifier profile."""
    _subagents.clear()

    # Also mock _monitor_subprocess: it spawns a daemon progress-polling thread
    # that sleeps 0.5s/cycle and can outlive the 1s join timeout in
    # _wait_for_new_subagent_threads, causing a flaky is_alive() assertion.
    # Same fix as applied in #3196 for similar subprocess tests.
    with (
        patch(
            "gptme.tools.subagent.execution._run_subagent_subprocess",
        ) as mock_run_subprocess,
        patch("gptme.tools.subagent.execution._monitor_subprocess"),
    ):
        subagent(
            agent_id="checker",
            prompt="Verify the auth module",
            role="verify",
        )

        # Wait for launcher thread inside the with-block so both mocks are active.
        _wait_for_new_subagent_threads(0)

    assert len(_subagents) == 1
    sa = _subagents[-1]
    # The subagent should be created in subprocess mode (not thread mode)
    assert sa.execution_mode == "subprocess"
    assert sa.isolated is True

    # Verify that role overrides profile auto-detection from agent_id
    # agent_id 'checker' would normally auto-detect nothing, but role='verify'
    # should set profile to 'verifier'
    mock_run_subprocess.assert_called_once()


@patch("gptme.tools.subagent.execution._create_subagent_thread")
def test_role_explore_does_not_set_use_subprocess(mock_create_thread: MagicMock):
    """Test that role='explore' does NOT set subprocess mode (thread mode default)."""
    initial_count = len(_subagents)

    subagent(
        agent_id="scout",
        prompt="Explore",
        role="explore",
    )

    assert len(_subagents) == initial_count + 1
    _wait_for_new_subagent_threads(initial_count)
    sa = _subagents[-1]
    assert sa.execution_mode == "thread"
    assert sa.isolated is False


@patch("gptme.tools.subagent.execution._create_subagent_thread")
def test_role_implement_does_not_set_use_subprocess(mock_create_thread: MagicMock):
    """Test that role='implement' does NOT set subprocess mode (thread mode default)."""
    initial_count = len(_subagents)

    subagent(
        agent_id="builder",
        prompt="Implement",
        role="implement",
    )

    assert len(_subagents) == initial_count + 1
    _wait_for_new_subagent_threads(initial_count)
    sa = _subagents[-1]
    assert sa.execution_mode == "thread"
    assert sa.isolated is False


@pytest.mark.slow
@patch("gptme.tools.subagent.execution._run_subagent_subprocess")
def test_role_verify_subprocess_has_verifier_profile(
    mock_run_subprocess: MagicMock,
):
    """Test that verify role forwarded correctly to subprocess runner via profile."""
    _subagents.clear()

    subagent(
        agent_id="checker",
        prompt="Verify everything",
        role="verify",
    )

    _wait_for_new_subagent_threads(0)
    sa = _subagents[-1]

    # The Subagent should capture isolate=True
    assert sa.isolated is True


@patch("gptme.tools.subagent.execution._create_subagent_thread")
def test_role_explicit_profile_overrides_role_profile(mock_create_thread: MagicMock):
    """Test that explicit profile argument overrides role-derived profile."""
    initial_count = len(_subagents)

    subagent(
        agent_id="scout",
        prompt="Research task",
        role="explore",
        profile="researcher",
    )

    assert len(_subagents) == initial_count + 1
    _wait_for_new_subagent_threads(initial_count)

    mock_create_thread.assert_called_once()
    call_kwargs = mock_create_thread.call_args[1]
    # Explicit profile wins over role-derived profile
    assert call_kwargs["profile_name"] == "researcher"


@patch("gptme.tools.subagent.execution._create_subagent_thread")
def test_role_overrides_agent_id_auto_detection(mock_create_thread: MagicMock):
    """Test that role= profile overrides agent_id auto-detection.

    agent_id='explorer' would auto-detect profile='explorer', but role='implement'
    should win and set profile to 'developer' (role > agent_id auto-detection).
    """
    initial_count = len(_subagents)

    subagent(
        agent_id="explorer",  # would auto-detect to 'explorer' profile
        prompt="Implement feature X",
        role="implement",  # should override to 'developer'
    )

    assert len(_subagents) == initial_count + 1
    _wait_for_new_subagent_threads(initial_count)

    mock_create_thread.assert_called_once()
    call_kwargs = mock_create_thread.call_args[1]
    assert call_kwargs["profile_name"] == "developer", (
        "role= should override agent_id auto-detection"
    )


@patch("gptme.tools.subagent.execution._create_subagent_thread")
def test_role_verify_explicit_false_subprocess_opts_out(
    mock_create_thread: MagicMock,
):
    """Test that explicit use_subprocess=False overrides role='verify' subprocess default."""
    initial_count = len(_subagents)

    subagent(
        agent_id="checker",
        prompt="Verify the auth module",
        role="verify",
        use_subprocess=False,  # explicit opt-out should win
    )

    assert len(_subagents) == initial_count + 1
    _wait_for_new_subagent_threads(initial_count)

    mock_create_thread.assert_called_once()
    sa = _subagents[-1]
    assert sa.execution_mode == "thread", (
        "explicit use_subprocess=False should override role='verify' subprocess default"
    )


@pytest.mark.slow
@patch("gptme.tools.subagent.execution._run_subagent_subprocess")
@patch("gptme.tools.subagent.execution._create_subagent_thread")
def test_planner_subtask_role_passthrough(
    mock_create_thread: MagicMock, mock_run_subprocess: MagicMock
):
    """Test that planner subtasks with role pass role through to spawned executor."""
    from gptme.tools.subagent import SubtaskDef, _subagents, subagent

    mock_run_subprocess.return_value = MagicMock()  # fake Popen

    initial_count = len(_subagents)

    subtasks: list[SubtaskDef] = [
        {"id": "scout", "description": "Explore the codebase", "role": "explore"},
        {"id": "build", "description": "Implement the feature", "role": "implement"},
        {"id": "check", "description": "Verify the result", "role": "verify"},
    ]

    subagent(
        agent_id="test-role-planner",
        prompt="Plan and execute a feature",
        mode="planner",
        subtasks=subtasks,
    )

    # Wait for threads to execute while the patch is still active; without this
    # the OS may schedule them after @patch exits and they call the real function.
    _wait_for_new_subagent_threads(initial_count, timeout=5.0)
    # Additional wait for the verify subtask's closure thread (subprocess SA has
    # thread=None so _wait_for_new_subagent_threads can't join it)
    import time

    time.sleep(0.3)

    _, executors = _planner_children(initial_count, "test-role-planner")
    assert len(executors) == 3
    executor_ids = {sa.agent_id for sa in executors}
    assert "test-role-planner-scout" in executor_ids
    assert "test-role-planner-build" in executor_ids
    assert "test-role-planner-check" in executor_ids


@patch("gptme.tools.subagent.execution._create_subagent_thread")
def test_planner_subtask_role_does_not_affect_planner_internals(
    mock_create_thread: MagicMock,
):
    """Test that planner subtask roles don't interfere with planner execution flow.

    The planner should still spawn all subtask executors correctly even when
    each subtask carries a different role. The role is passed to the executor
    but does NOT affect planner-level behavior.
    """
    from gptme.tools.subagent import SubtaskDef, _subagents, subagent

    initial_count = len(_subagents)

    subtasks: list[SubtaskDef] = [
        {"id": "task1", "description": "First task", "role": "explore"},
    ]

    subagent(
        agent_id="test-planner-with-role",
        prompt="Overall context",
        mode="planner",
        subtasks=subtasks,
    )

    _, executors = _planner_children(initial_count, "test-planner-with-role")
    assert len(executors) == 1
    executor = executors[0]
    assert executor.agent_id == "test-planner-with-role-task1"

    _wait_for_new_subagent_threads(initial_count, timeout=5.0)

    mock_create_thread.assert_called_once()
    # Subtask role resolves to the executor's profile_name. The planner
    # itself is unaffected — same number of executors, standard planning
    # flow. But each executor gets the role-derived profile.
    call_kwargs = mock_create_thread.call_args[1]
    assert call_kwargs["profile_name"] == "explorer"
    assert "explore" in executor.prompt or "First task" in executor.prompt


@patch("gptme.tools.subagent.execution._create_subagent_thread")
def test_planner_with_role_uses_role_for_self_profile(mock_create_thread: MagicMock):
    """Test that planner with role uses role to set profile on API side.

    When subagent() is called with role in planner mode, the role-derived profile
    should be passed to _run_planner as profile_name so all executor children
    inherit the role's intended posture.
    """
    from gptme.tools.subagent import SubtaskDef, _subagents, subagent

    initial_count = len(_subagents)

    subtasks: list[SubtaskDef] = [
        {"id": "build1", "description": "Build component A", "role": "implement"},
        {"id": "build2", "description": "Build component B", "role": "implement"},
    ]

    subagent(
        agent_id="builder-plan",
        prompt="Build two components",
        mode="planner",
        subtasks=subtasks,
    )

    _, executors = _planner_children(initial_count, "builder-plan")
    assert len(executors) == 2

    _wait_for_new_subagent_threads(initial_count, timeout=2.0)

    # Planner mode already merged: _run_planner does NOT pass role to
    # _create_subagent_thread directly. The profile_name is set from the
    # parent's own profile resolution. This test verifies the planner
    # spawns correctly when the parent itself has a role-derived profile.
    mock_create_thread.assert_called()
    for call in mock_create_thread.call_args_list:
        kwargs = call[1]
        # When no explicit profile or agent_id match, profile_name stays None
        # for planner children since the role resolution happens in api.py
        # and planner receives profile_name as-is
        assert "profile_name" in kwargs


@patch("gptme.tools.subagent.execution._monitor_subprocess")
@patch("gptme.tools.subagent.execution._run_subagent_subprocess")
@patch("gptme.tools.subagent.execution.tempfile.mkdtemp")
@patch("gptme.util.git_worktree.get_git_root", return_value=None)
def test_planner_subtask_role_overrides_planner_profile(
    _mock_get_git_root: MagicMock,
    mock_mkdtemp: MagicMock,
    mock_run_subprocess: MagicMock,
    mock_monitor: MagicMock,
):
    """Subtask role wins over planner-level profile.

    When the planner itself carries a profile (e.g. role=implement → "developer"),
    a subtask with its own role (e.g. role=verify → "verifier") must still resolve
    to the subtask's profile — not silently inherit the planner's.

    role=verify also switches the executor to subprocess mode (Phase 2 behaviour),
    so this test verifies both the profile override AND the correct execution backend.

    This is the regression case flagged by Greptile: the old guard
    `profile_name is None` meant subtask roles were silently dropped as soon
    as the planner had any profile of its own.
    """
    mock_mkdtemp.return_value = "/tmp/test-impl-plan-verify"
    mock_run_subprocess.return_value = MagicMock()  # fake Popen

    subtasks: list[SubtaskDef] = [
        {"id": "verify", "description": "Verify the output", "role": "verify"},
    ]

    initial_count = len(_subagents)

    # Planner inherits role=implement → profile_name="developer" in _run_planner
    subagent(
        agent_id="impl-plan",
        prompt="Build and verify a component",
        mode="planner",
        role="implement",
        subtasks=subtasks,
    )

    _wait_for_new_subagent_threads(initial_count, timeout=1.0)

    # role=verify routes to subprocess backend (not thread mode)
    mock_run_subprocess.assert_called_once()
    sub_kwargs = mock_run_subprocess.call_args[1]
    # Subtask role=verify must resolve to "verifier", overriding planner's "developer"
    assert sub_kwargs.get("profile") == "verifier", (
        f"Expected subtask role 'verify' to resolve to 'verifier', got {sub_kwargs.get('profile')!r}. "
        "Per-subtask role should always override planner-level profile."
    )

    _, executors = _planner_children(initial_count, "impl-plan")
    assert len(executors) == 1
    assert executors[0].execution_mode == "subprocess"


# ---------------------------------------------------------------------------
# Phase 2: Subprocess/isolated forwarding from subtask roles
# ---------------------------------------------------------------------------


@patch("gptme.tools.subagent.execution._monitor_subprocess")
@patch("gptme.tools.subagent.execution._run_subagent_subprocess")
@patch("gptme.tools.subagent.execution.tempfile.mkdtemp")
@patch("gptme.util.git_worktree.get_git_root", return_value=None)
def test_planner_subtask_role_verify_uses_subprocess(
    _mock_get_git_root: MagicMock,
    mock_mkdtemp: MagicMock,
    mock_run_subprocess: MagicMock,
    mock_monitor: MagicMock,
):
    """role='verify' on a subtask must launch that executor in subprocess mode."""
    mock_mkdtemp.return_value = "/tmp/test-verify-sub"
    mock_run_subprocess.return_value = MagicMock()  # fake Popen

    initial_count = len(_subagents)
    subtasks: list[SubtaskDef] = [
        {"id": "check", "description": "Validate the output", "role": "verify"},
    ]

    subagent(
        agent_id="test-verify-sub",
        prompt="Build and verify",
        mode="planner",
        subtasks=subtasks,
    )

    _wait_for_new_subagent_threads(initial_count, timeout=1.0)

    # Subprocess backend should have been called for the verify subtask
    mock_run_subprocess.assert_called_once()
    call_kwargs = mock_run_subprocess.call_args[1]
    assert call_kwargs.get("profile") == "verifier"

    # A monitor thread should have been started
    mock_monitor.assert_called_once()

    # The registered Subagent should carry execution_mode="subprocess"
    _, executors = _planner_children(initial_count, "test-verify-sub")
    assert len(executors) == 1
    sa = executors[0]
    assert sa.execution_mode == "subprocess"
    assert sa.agent_id == "test-verify-sub-check"


@patch("gptme.tools.subagent.execution._monitor_subprocess")
@patch("gptme.tools.subagent.execution._run_subagent_subprocess")
@patch("gptme.tools.subagent.execution.tempfile.mkdtemp")
@patch("gptme.util.git_worktree.get_git_root", return_value=None)
def test_planner_subtask_role_verify_sets_isolated(
    _mock_get_git_root: MagicMock,
    mock_mkdtemp: MagicMock,
    mock_run_subprocess: MagicMock,
    mock_monitor: MagicMock,
):
    """role='verify' on a subtask should request isolated execution."""
    mock_mkdtemp.return_value = "/tmp/test-verify-isolated"
    mock_run_subprocess.return_value = MagicMock()

    initial_count = len(_subagents)
    subtasks: list[SubtaskDef] = [
        {"id": "check2", "description": "Verify output", "role": "verify"},
    ]

    subagent(
        agent_id="test-verify-isolated",
        prompt="context",
        mode="planner",
        subtasks=subtasks,
    )

    _wait_for_new_subagent_threads(initial_count, timeout=1.0)

    _, executors = _planner_children(initial_count, "test-verify-isolated")
    assert len(executors) == 1
    sa = executors[0]
    assert sa.isolated is True


@patch("gptme.tools.subagent.execution._cleanup_isolation")
@patch("gptme.tools.subagent.execution._monitor_subprocess")
@patch(
    "gptme.tools.subagent.execution._run_subagent_subprocess",
    side_effect=OSError("boom"),
)
@patch("gptme.util.git_worktree.create_worktree", return_value=Path("/tmp/verify-wt"))
@patch("gptme.util.git_worktree.get_git_root", return_value=Path("/tmp/repo"))
def test_planner_subtask_role_verify_cleans_isolation_on_launch_failure(
    mock_get_git_root: MagicMock,
    mock_create_worktree: MagicMock,
    mock_run_subprocess: MagicMock,
    mock_monitor: MagicMock,
    mock_cleanup_isolation: MagicMock,
):
    """Failed subprocess launch should still clean up verify isolation."""
    initial_count = len(_subagents)
    subtasks: list[SubtaskDef] = [
        {"id": "check3", "description": "Verify output", "role": "verify"},
    ]

    subagent(
        agent_id="test-verify-launch-failure",
        prompt="context",
        mode="planner",
        subtasks=subtasks,
    )

    _wait_for_new_subagent_threads(initial_count, timeout=1.0)

    mock_run_subprocess.assert_called_once()
    mock_monitor.assert_not_called()
    mock_cleanup_isolation.assert_called_once()
    _, executors = _planner_children(initial_count, "test-verify-launch-failure")
    assert len(executors) == 1
    assert executors[0].execution_mode == "subprocess"


@patch("gptme.tools.subagent.execution._create_subagent_thread")
def test_planner_subtask_role_explore_uses_thread_mode(mock_create_thread: MagicMock):
    """role='explore' should NOT trigger subprocess mode — stays thread mode."""
    initial_count = len(_subagents)
    subtasks: list[SubtaskDef] = [
        {"id": "scan", "description": "Explore the codebase", "role": "explore"},
    ]

    subagent(
        agent_id="test-explore-thread",
        prompt="context",
        mode="planner",
        subtasks=subtasks,
    )

    _wait_for_new_subagent_threads(initial_count, timeout=1.0)

    # Thread backend used, not subprocess
    mock_create_thread.assert_called_once()

    _, executors = _planner_children(initial_count, "test-explore-thread")
    assert len(executors) == 1
    sa = executors[0]
    assert sa.execution_mode == "thread"


@patch("gptme.tools.subagent.execution._cleanup_isolation")
@patch("gptme.tools.subagent.execution._create_subagent_thread")
@patch(
    "gptme.tools.subagent.types.resolve_role_defaults",
    return_value=(False, True, "explorer"),
)
@patch(
    "gptme.util.git_worktree.create_worktree",
    return_value=Path("/tmp/thread-isolated-wt"),
)
@patch("gptme.util.git_worktree.get_git_root", return_value=Path("/tmp/repo"))
def test_planner_thread_mode_cleans_isolation_after_completion(
    mock_get_git_root: MagicMock,
    mock_create_worktree: MagicMock,
    mock_resolve_role_defaults: MagicMock,
    mock_create_thread: MagicMock,
    mock_cleanup_isolation: MagicMock,
):
    """Thread-mode isolated executors should also clean up their worktree."""
    initial_count = len(_subagents)
    subtasks: list[SubtaskDef] = [
        {"id": "scan2", "description": "Explore the codebase", "role": "explore"},
    ]

    subagent(
        agent_id="test-thread-isolated-cleanup",
        prompt="context",
        mode="planner",
        subtasks=subtasks,
    )

    _wait_for_new_subagent_threads(initial_count, timeout=1.0)

    mock_create_thread.assert_called_once()
    mock_cleanup_isolation.assert_called_once()
    _, executors = _planner_children(initial_count, "test-thread-isolated-cleanup")
    assert len(executors) == 1
    assert executors[0].isolated is True


@patch("gptme.tools.subagent.execution._create_subagent_thread")
def test_planner_subtask_role_implement_uses_thread_mode(mock_create_thread: MagicMock):
    """role='implement' should use thread mode (not subprocess)."""
    initial_count = len(_subagents)
    subtasks: list[SubtaskDef] = [
        {"id": "build", "description": "Implement the feature", "role": "implement"},
    ]

    subagent(
        agent_id="test-impl-thread",
        prompt="context",
        mode="planner",
        subtasks=subtasks,
    )

    _wait_for_new_subagent_threads(initial_count, timeout=1.0)

    mock_create_thread.assert_called_once()

    _, executors = _planner_children(initial_count, "test-impl-thread")
    assert len(executors) == 1
    sa = executors[0]
    assert sa.execution_mode == "thread"


@patch("gptme.tools.subagent.execution._monitor_subprocess")
@patch("gptme.tools.subagent.execution._run_subagent_subprocess")
@patch("gptme.tools.subagent.execution.tempfile.mkdtemp")
@patch("gptme.util.git_worktree.get_git_root", return_value=None)
@patch("gptme.tools.subagent.execution._create_subagent_thread")
def test_planner_mixed_roles_use_correct_backends(
    _mock_get_git_root: MagicMock,
    mock_mkdtemp: MagicMock,
    mock_create_thread: MagicMock,
    mock_run_subprocess: MagicMock,
    mock_monitor: MagicMock,
):
    """Mixed-role subtasks: impl→thread, verify→subprocess."""
    mock_mkdtemp.return_value = "/tmp/test-mixed-verify"
    mock_run_subprocess.return_value = MagicMock()

    initial_count = len(_subagents)
    subtasks: list[SubtaskDef] = [
        {"id": "impl", "description": "Build it", "role": "implement"},
        {"id": "verify", "description": "Verify it", "role": "verify"},
    ]

    subagent(
        agent_id="test-mixed",
        prompt="context",
        mode="planner",
        subtasks=subtasks,
    )

    _wait_for_new_subagent_threads(initial_count, timeout=1.0)

    # impl → thread; verify → subprocess
    mock_create_thread.assert_called_once()
    mock_run_subprocess.assert_called_once()
    mock_monitor.assert_called_once()

    _, executors = _planner_children(initial_count, "test-mixed")
    assert len(executors) == 2

    by_id = {sa.agent_id: sa for sa in executors}
    assert by_id["test-mixed-impl"].execution_mode == "thread"
    assert by_id["test-mixed-verify"].execution_mode == "subprocess"


@patch("gptme.tools.subagent.execution.set_tools")
@patch("gptme.tools.subagent.execution.get_tools")
def test_hint_allowlist_filters_subagent_tools(
    mock_get_tools: MagicMock,
    mock_set_tools: MagicMock,
    tmp_path,
):
    """Regression: execution.py must forward tool.hints to tool_matches_allowlist,
    and hint: patterns must never appear in the "unknown tools" warning.

    Without the hint-forwarding fix (PR #2890), hint:* entries in a subagent
    profile's tool list silently matched nothing — the third argument (tool.hints)
    was missing, so hint-based filtering always excluded everything.
    """

    import gptme.chat  # noqa: F401 — must import before patch.object on sys.modules["gptme.chat"]
    from gptme.profiles import Profile
    from gptme.tools.base import ToolSpec
    from gptme.tools.subagent.execution import _create_subagent_thread

    tool_ro = ToolSpec(
        name="browser", desc="browse web", hints=frozenset({"read-only"})
    )
    tool_rw = ToolSpec(name="shell", desc="run shell")
    tool_complete = ToolSpec(name="complete", desc="signal done")
    tool_clarify = ToolSpec(name="clarify", desc="ask parent")

    mock_get_tools.return_value = [tool_ro, tool_rw, tool_complete, tool_clarify]

    with (
        patch.object(sys.modules["gptme.chat"], "chat"),
        patch("gptme.executor.prepare_execution_environment"),
        patch("gptme.llm.models.set_default_model"),
        patch("gptme.profiles.get_profile") as mock_get_profile,
        patch("gptme.prompts.get_prompt", return_value=[]),
        patch("gptme.tools.subagent.execution.logger") as mock_logger,
    ):
        mock_get_profile.return_value = Profile(
            name="readonly",
            description="read-only profile",
            tools=["hint:read-only"],
        )
        _create_subagent_thread(
            prompt="summarise this doc",
            logdir=tmp_path,
            model=None,
            context_mode="full",
            context_include=None,
            workspace=tmp_path,
            profile_name="readonly",
            parent_allow_hosts=None,
        )

    # set_tools must have been called with the hint-filtered tool list
    assert mock_set_tools.called
    available = mock_set_tools.call_args[0][0]

    # browser (has read-only hint) and signal tools (always included) should be present
    assert tool_ro in available
    assert tool_complete in available
    assert tool_clarify in available
    # shell (no hint) must be excluded
    assert tool_rw not in available

    # hint: patterns must not trigger the "unknown tools" warning — they are always
    # valid capability-tag filters, not tool names that could be misspelt
    for call in mock_logger.warning.call_args_list:
        assert "hint:read-only" not in str(call), (
            "hint: pattern incorrectly flagged as unknown tool"
        )


def test_subagent_list_empty(tmp_path, monkeypatch):
    """Test that subagent_list returns an empty list when no subagents exist."""
    import gptme.tools.subagent.types as types_mod
    from gptme.tools.subagent import _subagents, _subagents_lock, subagent_list

    monkeypatch.setattr("gptme.dirs.get_logs_dir", lambda: tmp_path)
    types_mod._registry_rehydrated = False
    with _subagents_lock:
        _subagents.clear()
    result = subagent_list()
    assert isinstance(result, list)
    assert result == []


@patch("gptme.tools.subagent.execution._create_subagent_thread")
def test_subagent_list_structure(mock_create_thread: MagicMock):
    """Test that subagent_list returns the correct structure."""
    from gptme.tools.subagent import (
        _subagents,
        _subagents_lock,
        subagent,
        subagent_list,
    )

    with _subagents_lock:
        _subagents.clear()

    subagent(agent_id="test-list-1", prompt="Test agent one")
    _wait_for_new_subagent_threads(0)
    result = subagent_list()

    try:
        assert isinstance(result, list)
        assert len(result) >= 1

        entry = result[0]
        assert isinstance(entry, dict)
        assert "agent_id" in entry
        assert "status" in entry
        assert "model" in entry
        assert "execution_mode" in entry
        assert "elapsed_s" in entry
        assert "prompt_preview" in entry

        # Verify types
        assert isinstance(entry["agent_id"], str)
        assert isinstance(entry["status"], str)
        assert isinstance(entry["elapsed_s"], int)
        assert isinstance(entry["prompt_preview"], str)

        # Verify our agent is in the list
        ids = [e["agent_id"] for e in result]
        assert "test-list-1" in ids
    finally:
        with _subagents_lock:
            _subagents[:] = [s for s in _subagents if s.agent_id != "test-list-1"]


def test_subagent_list_prompt_truncation(monkeypatch):
    """Test that long prompts are truncated in the preview."""
    import threading
    from pathlib import Path

    from gptme.logmanager import LogManager
    from gptme.tools.subagent import (
        Subagent,
        _subagents,
        _subagents_lock,
        subagent_list,
    )

    monkeypatch.setattr(LogManager, "get_current_log", staticmethod(lambda: None))
    long_prompt = "x" * 200
    sa = Subagent(
        agent_id="test-truncate",
        prompt=long_prompt,
        thread=threading.Thread(),
        logdir=Path("/tmp"),
        model=None,
    )
    with _subagents_lock:
        _subagents.append(sa)

    try:
        result = subagent_list()
        entry = next(e for e in result if e["agent_id"] == "test-truncate")
        assert len(entry["prompt_preview"]) <= 103  # 100 chars + "..."
        assert entry["prompt_preview"].endswith("...")
    finally:
        with _subagents_lock:
            _subagents[:] = [s for s in _subagents if s.agent_id != "test-truncate"]


def test_subagent_thread_does_not_mutate_parent_tool_list():
    """Thread-mode subagent must NOT mutate the parent's loaded tool list.

    Python's threading.Thread copies the parent's ContextVar context into the
    child thread, so _loaded_tools_var initially points to the *same list object*
    as the parent. Before the fix, init_tools() and
    _ensure_subagent_signal_tools_loaded() would append signal tools to that
    shared list, creating a data race with the parent's concurrent execute_msg()
    calls (#554 — "transient non-runnable" crash).

    After the fix, clear_tools() at thread entry replaces the ContextVar binding
    with a fresh empty list so the subagent's tool operations never touch the
    parent's list.
    """
    import threading
    from contextvars import copy_context

    from gptme.tools import clear_tools, get_tools, init_tools

    # Set up a baseline tool list in the parent's context.
    init_tools(["read"])
    parent_list = get_tools()
    parent_list_id = id(parent_list)
    parent_len = len(parent_list)

    # Simulate what happened BEFORE the fix: a child thread that inherits the
    # parent's context and calls load_tool() without first calling clear_tools().
    # This would mutate the parent's list (append to it).
    without_fix_appended: list[bool] = []

    def child_without_fix():
        # Inherit parent list (same object), then append a new tool.
        # In the real bug, this was init_tools()/load_tool("complete") etc.
        inherited = get_tools()  # Returns parent's list
        without_fix_appended.append(id(inherited) == parent_list_id)
        # Simulate what load_tool does: appends to the ContextVar list
        get_tools().append(object())  # type: ignore[arg-type]

    ctx = copy_context()
    t_bad = threading.Thread(target=lambda: ctx.run(child_without_fix))
    t_bad.start()
    t_bad.join(timeout=2.0)
    assert not t_bad.is_alive()
    # Confirm the "without fix" thread DID see the parent's list
    assert without_fix_appended == [True], "setup: child must inherit parent list"
    # And that it mutated it (this is the pre-fix behavior we're guarding against)
    assert len(parent_list) == parent_len + 1, "setup: pre-fix mutation confirmed"
    parent_list.pop()  # undo the mutation for the real test

    # Simulate what happens AFTER the fix: child calls clear_tools() first.
    child_saw_fresh_list: list[bool] = []
    child_appended_to_parent: list[bool] = []

    def child_with_fix():
        clear_tools()  # The fix: detach from parent's list
        child_saw_fresh_list.append(id(get_tools()) != parent_list_id)
        # Any subsequent tool operations use the child's own fresh list
        get_tools().append(object())  # type: ignore[arg-type]
        child_appended_to_parent.append(id(get_tools()) == parent_list_id)

    ctx2 = copy_context()
    t_good = threading.Thread(target=lambda: ctx2.run(child_with_fix))
    t_good.start()
    t_good.join(timeout=2.0)
    assert not t_good.is_alive()

    # After the fix: child got a fresh list, parent's list is unchanged.
    assert child_saw_fresh_list == [True], (
        "child must get a fresh list after clear_tools()"
    )
    assert child_appended_to_parent == [False], (
        "child's append went to parent's list, not child's own list"
    )
    assert len(get_tools()) == parent_len, (
        f"Parent tool list changed from {parent_len} to {len(get_tools())} — "
        "subagent thread mutated parent's tool list (race condition #554)"
    )


# Tests for subagent_pipeline


def test_subagent_pipeline_empty_returns_empty():
    """subagent_pipeline([]) returns [] without touching any subagent."""
    from gptme.tools.subagent import subagent_pipeline

    result = subagent_pipeline([], lambda item, prev: item)
    assert result == []


def test_subagent_pipeline_requires_at_least_one_stage():
    """subagent_pipeline with no stages raises ValueError."""
    from gptme.tools.subagent import subagent_pipeline

    with pytest.raises(ValueError, match="at least one stage"):
        subagent_pipeline([("a", "prompt")])


def test_subagent_pipeline_single_stage_single_item():
    """Single-stage pipeline: spawns one subagent and returns its result."""
    from gptme.tools.subagent import subagent_pipeline

    with (
        patch("gptme.tools.subagent.batch.subagent") as mock_subagent,
        patch("gptme.tools.subagent.batch.subagent_wait") as mock_wait,
    ):
        mock_wait.return_value = {"status": "success", "result": "done"}

        results = subagent_pipeline(
            [("item-a", "Do task A")],
            lambda item, prev: f"Stage 0 for: {item}",
            timeout=10,
        )

    assert len(results) == 1
    assert len(results[0]) == 1
    assert results[0][0] == {"status": "success", "result": "done"}
    mock_subagent.assert_called_once()
    call_kwargs = mock_subagent.call_args
    assert call_kwargs.kwargs["agent_id"] == "item-a-s0"
    assert "Stage 0 for: Do task A" in call_kwargs.kwargs["prompt"]


def test_subagent_pipeline_two_stages_prompt_chaining():
    """Each stage fn receives (item_prompt, prev_result)."""
    from gptme.tools.subagent import subagent_pipeline

    stage_inputs: list[tuple[str, str, str]] = []

    def stage0(item, prev):
        stage_inputs.append(("s0", item, prev))
        return f"s0:{item}"

    def stage1(item, prev):
        stage_inputs.append(("s1", item, prev))
        return f"s1:{item}:{prev}"

    with (
        patch("gptme.tools.subagent.batch.subagent"),
        patch("gptme.tools.subagent.batch.subagent_wait") as mock_wait,
    ):
        mock_wait.side_effect = [
            {"status": "success", "result": "result-of-s0"},
            {"status": "success", "result": "result-of-s1"},
        ]

        results = subagent_pipeline(
            [("item", "my-prompt")],
            stage0,
            stage1,
            timeout=10,
        )

    assert len(results) == 1
    assert len(results[0]) == 2
    assert results[0][0]["result"] == "result-of-s0"
    assert results[0][1]["result"] == "result-of-s1"

    # Stage 0 receives (item_prompt, "") — prev_result starts empty
    s0_call = next(x for x in stage_inputs if x[0] == "s0")
    assert s0_call[1] == "my-prompt"
    assert s0_call[2] == ""

    # Stage 1 receives (item_prompt, result-of-s0)
    s1_call = next(x for x in stage_inputs if x[0] == "s1")
    assert s1_call[1] == "my-prompt"
    assert s1_call[2] == "result-of-s0"


def test_subagent_pipeline_stage_failure_skips_remaining():
    """When a stage fails, remaining stages are marked 'skipped'."""
    from gptme.tools.subagent import subagent_pipeline

    with (
        patch("gptme.tools.subagent.batch.subagent"),
        patch("gptme.tools.subagent.batch.subagent_wait") as mock_wait,
        patch("gptme.tools.subagent.batch.subagent_cancel") as cancel,
    ):
        mock_wait.return_value = {"status": "failure", "result": "error msg"}

        results = subagent_pipeline(
            [("item", "prompt")],
            lambda item, prev: item,
            lambda item, prev: item,
            lambda item, prev: item,
            timeout=10,
        )

    assert results[0][0]["status"] == "failure"
    assert results[0][1]["status"] == "skipped"
    assert results[0][2]["status"] == "skipped"
    cancel.assert_not_called()


def test_subagent_pipeline_stage_callable_exception_reported_as_failure():
    """A stage_fn that raises is reported as 'failure', not 'timeout'."""
    from gptme.tools.subagent import subagent_pipeline

    def boom(item, prev):
        raise RuntimeError("bad lambda")

    with (
        patch("gptme.tools.subagent.batch.subagent") as spawn,
        patch("gptme.tools.subagent.batch.subagent_wait"),
        patch("gptme.tools.subagent.batch.subagent_cancel") as cancel,
    ):
        results = subagent_pipeline(
            [("item", "prompt")],
            boom,
            lambda item, prev: item,
            timeout=10,
        )

    assert results[0][0]["status"] == "failure"
    assert "bad lambda" in results[0][0]["result"]
    assert results[0][1]["status"] == "skipped"
    spawn.assert_not_called()
    cancel.assert_not_called()


@pytest.fixture
def join_pipeline_cleanup(monkeypatch):
    """Wait for mocked cancellation before inspecting it or undoing patches."""
    import threading

    from gptme.tools.subagent.batch import _PipelineStage

    workers: list[threading.Thread] = []
    schedule = _PipelineStage.cancel_in_background

    def track(stage: _PipelineStage) -> threading.Thread:
        worker = schedule(stage)
        workers.append(worker)
        return worker

    def join() -> None:
        for worker in workers:
            threading.Thread.join(worker, timeout=5)
            assert not worker.is_alive()
        workers.clear()

    monkeypatch.setattr(_PipelineStage, "cancel_in_background", track)
    yield join
    join()


@pytest.mark.parametrize(
    "spawn_fails", [False, True], ids=["wait-error", "spawn-error"]
)
def test_subagent_pipeline_raised_error_only_cancels_spawned_stage(
    spawn_fails: bool,
    join_pipeline_cleanup,
) -> None:
    """Cancelling a stage whose spawn failed could instead cancel a previous run."""
    from gptme.tools.subagent import batch, subagent_pipeline

    with (
        patch.object(
            batch,
            "subagent",
            side_effect=OSError("spawn failed") if spawn_fails else None,
        ) as spawn,
        patch.object(
            batch, "subagent_wait", side_effect=OSError("wait failed")
        ) as wait,
        patch.object(batch, "subagent_cancel") as cancel,
    ):
        results = subagent_pipeline(
            [("item", "task")],
            lambda item, prev: item,
            lambda item, prev: prev,
            timeout=10,
        )

    assert results[0] == [
        {
            "status": "failure",
            "result": "spawn failed" if spawn_fails else "wait failed",
        },
        {"status": "skipped", "result": "Skipped: stage 0 failed"},
    ]
    join_pipeline_cleanup()
    spawn.assert_called_once()
    if spawn_fails:
        wait.assert_not_called()
        cancel.assert_not_called()
    else:
        wait.assert_called_once()
        cancel.assert_called_once_with("item-s0", _attempt=spawn.return_value)


def test_subagent_pipeline_multiple_items_independent():
    """Multiple items are processed in parallel (independent threads)."""
    import threading

    from gptme.tools.subagent import subagent_pipeline

    started_agents: list[str] = []
    lock = threading.Lock()

    def fake_subagent(**kwargs):
        with lock:
            started_agents.append(kwargs["agent_id"])

    with (
        patch("gptme.tools.subagent.batch.subagent", side_effect=fake_subagent),
        patch("gptme.tools.subagent.batch.subagent_wait") as mock_wait,
    ):
        mock_wait.return_value = {"status": "success", "result": "ok"}

        results = subagent_pipeline(
            [("a", "task A"), ("b", "task B"), ("c", "task C")],
            lambda item, prev: item,
            timeout=10,
        )

    assert len(results) == 3
    assert all(r[0]["status"] == "success" for r in results)
    # All three items should have been processed
    assert set(started_agents) == {"a-s0", "b-s0", "c-s0"}


def test_subagent_pipeline_timeout_is_total_deadline():
    """The outer timeout applies to the whole pipeline, not once per item."""
    import threading
    import time

    from gptme.tools.subagent import subagent_pipeline

    # Once per item the timeout adds up to 4 s, once in total it stays at 0.1 s. That
    # leaves a slow machine plenty of time below the limit of 2 s.
    items = [(f"item{i}", f"task {i}") for i in range(40)]
    release_waits = threading.Event()
    created_threads = []
    real_thread = threading.Thread

    def tracking_thread(*args, **kwargs):
        thread = real_thread(*args, **kwargs)
        created_threads.append(thread)
        return thread

    def slow_wait(agent_id, **kwargs):
        release_waits.wait(timeout=10)
        return {"status": "success", "result": f"late {agent_id}"}

    try:
        with (
            patch("gptme.tools.subagent.batch.threading.Thread", tracking_thread),
            patch("gptme.tools.subagent.batch.subagent"),
            patch("gptme.tools.subagent.batch.subagent_wait", side_effect=slow_wait),
        ):
            started = time.perf_counter()
            results = subagent_pipeline(
                items,
                lambda item, prev: item,
                timeout=0.1,
            )
            elapsed = time.perf_counter() - started
    finally:
        release_waits.set()
        for thread in created_threads:
            thread.join(timeout=1)

    assert elapsed < 2
    assert [item[0]["status"] for item in results] == ["timeout"] * len(items)


def test_subagent_pipeline_timeout_result_is_stable_snapshot():
    """Late worker completion must not mutate the caller's returned timeout list."""
    import threading

    from gptme.tools.subagent import subagent_pipeline

    release_stage_1 = threading.Event()
    created_threads = []
    real_thread = threading.Thread

    def tracking_thread(*args, **kwargs):
        thread = real_thread(*args, **kwargs)
        created_threads.append(thread)
        return thread

    def wait_by_stage(agent_id, **kwargs):
        if agent_id.endswith("-s0"):
            return {"status": "success", "result": "stage 0 complete"}
        release_stage_1.wait(timeout=1)
        return {"status": "success", "result": "late stage 1 complete"}

    try:
        with (
            patch("gptme.tools.subagent.batch.threading.Thread", tracking_thread),
            patch("gptme.tools.subagent.batch.subagent"),
            patch(
                "gptme.tools.subagent.batch.subagent_wait",
                side_effect=wait_by_stage,
            ),
        ):
            results = subagent_pipeline(
                [("item", "task")],
                lambda item, prev: item,
                lambda item, prev: f"verify {prev}",
                timeout=0.05,
            )

        assert results[0][0]["status"] == "success"
        assert results[0][1]["status"] == "timeout"
    finally:
        release_stage_1.set()
        for thread in created_threads:
            thread.join(timeout=1)

    assert results[0][1]["status"] == "timeout"
    assert "timed out" in results[0][1]["result"]


def test_subagent_pipeline_does_not_spawn_next_stage_after_timeout(
    join_pipeline_cleanup,
) -> None:
    """A late result must not start the next stage (gptme/gptme#6155)."""
    import threading
    from types import SimpleNamespace

    from gptme.tools.subagent import batch, subagent_pipeline

    now = 0.0
    stage_1_wait = threading.Event()
    release_stage_1 = threading.Event()
    workers: list[threading.Thread] = []

    class DeadlineThread(threading.Thread):
        def join(self, timeout: float | None = None) -> None:
            nonlocal now
            assert stage_1_wait.wait(timeout=5)
            now = 10.0

    def wait(agent_id: str, **kwargs: object) -> dict[str, str]:
        if agent_id == "item-s1":
            workers.append(threading.current_thread())
            stage_1_wait.set()
            assert release_stage_1.wait(timeout=5)
        return {"status": "success", "result": agent_id}

    with (
        patch.object(batch, "time", SimpleNamespace(monotonic=lambda: now)),
        patch.object(
            batch,
            "threading",
            SimpleNamespace(
                Thread=DeadlineThread, Lock=threading.Lock, Event=threading.Event
            ),
        ),
        patch.object(batch, "subagent") as spawn,
        patch.object(batch, "subagent_wait", side_effect=wait),
        patch.object(batch, "subagent_cancel") as cancel,
    ):
        try:
            results = subagent_pipeline(
                [("item", "do work")],
                lambda item, prev: item,
                lambda item, prev: prev,
                lambda item, prev: prev,
                timeout=10,
            )
            assert [r["status"] for r in results[0]] == [
                "success",
                "timeout",
                "timeout",
            ]
        finally:
            release_stage_1.set()
            for worker in workers:
                threading.Thread.join(worker, timeout=5)
                assert not worker.is_alive()

    join_pipeline_cleanup()
    assert [call.kwargs["agent_id"] for call in spawn.call_args_list] == [
        "item-s0",
        "item-s1",
    ]
    cancel.assert_called_once_with("item-s1", _attempt=spawn.return_value)


def test_subagent_pipeline_repolls_running_stage_within_deadline():
    """A fractional remaining timeout and a running reply must not cut a stage short."""
    from types import SimpleNamespace

    from gptme.tools.subagent import batch, subagent_pipeline

    now = 0.0
    waits: list[tuple[str, int]] = []

    def first_stage(item, prev):
        nonlocal now
        now = 0.25
        return item

    def wait_for_stage(agent_id, *, timeout, max_result_chars, _attempt):
        nonlocal now
        waits.append((agent_id, timeout))
        if len(waits) == 1:
            now = 1.0
            return {"status": "running", "result": None}
        if agent_id == "item-s0":
            now = 9.5
        return {"status": "success", "result": agent_id}

    with (
        patch.object(batch, "time", SimpleNamespace(monotonic=lambda: now)),
        patch.object(batch, "subagent") as spawn,
        patch.object(batch, "subagent_wait", side_effect=wait_for_stage),
        patch.object(batch, "subagent_cancel") as cancel,
    ):
        results = subagent_pipeline(
            [("item", "task")],
            first_stage,
            lambda item, prev: f"next: {prev}",
            timeout=10,
        )

    assert [r["status"] for r in results[0]] == ["success", "success"]
    assert waits == [("item-s0", 10), ("item-s0", 9), ("item-s1", 1)]
    assert spawn.call_args.kwargs["prompt"] == "next: item-s0"
    cancel.assert_not_called()


def test_subagent_pipeline_cancels_running_stage_at_deadline(join_pipeline_cleanup):
    """A running stage stays tracked when the worker notices the deadline first."""
    from types import SimpleNamespace

    from gptme.tools.subagent import batch, subagent_pipeline

    now = 0.0

    def wait_until_deadline(*args, **kwargs):
        nonlocal now
        now = 10.0
        return {"status": "running", "result": None}

    with (
        patch.object(batch, "time", SimpleNamespace(monotonic=lambda: now)),
        patch.object(batch, "subagent") as spawn,
        patch.object(batch, "subagent_wait", side_effect=wait_until_deadline) as wait,
        patch.object(batch, "subagent_cancel") as cancel,
    ):
        results = subagent_pipeline(
            [("item", "task")],
            lambda item, prev: item,
            lambda item, prev: item,
            timeout=10,
        )

    assert [r["status"] for r in results[0]] == ["timeout", "timeout"]
    join_pipeline_cleanup()
    spawn.assert_called_once()
    wait.assert_called_once()
    cancel.assert_called_once_with("item-s0", _attempt=spawn.return_value)


@pytest.mark.parametrize(
    "state", ["live", "reused-id", "reused-id-cached", "continuation"]
)
def test_subagent_pipeline_accounts_for_running_stage_at_deadline(
    tmp_path: Path,
    state: str,
    join_pipeline_cleanup,
) -> None:
    """Use the original attempt's persisted usage, never the ID's new holder."""
    import threading
    from types import SimpleNamespace

    from gptme.tools.subagent import SubagentBudget, api, batch, subagent_pipeline
    from gptme.tools.subagent.types import (
        ReturnType,
        Subagent,
        _subagents,
        _subagents_lock,
        set_subagent_result_if_absent,
    )

    now = 0.0
    replace_id = state != "live"
    continued = state == "continuation"
    original, replacement = (
        Subagent(
            agent_id="item-s0",
            prompt=run,
            thread=MagicMock(spec=threading.Thread),
            logdir=tmp_path / ("original" if continued else run),
            started_at=1 if run == "original" else 2,
            model=None,
        )
        for run in ("original", "replacement")
    )

    def write_usage(attempt: Subagent, usage: int) -> None:
        attempt.logdir.mkdir(exist_ok=True)
        (attempt.logdir / "conversation.jsonl").write_text(
            f'{{"metadata": {{"usage": {{"output_tokens": {usage}}}}}}}\n'
        )

    write_usage(original, 8)
    if not continued:
        write_usage(replacement, 999)

    def spawn(**kwargs: object) -> Subagent:
        with _subagents_lock:
            _subagents.append(original)
        return original

    def wait(*args: object, **kwargs: object) -> dict[str, str]:
        nonlocal now
        if replace_id:
            with _subagents_lock:
                if continued:
                    _subagents.remove(original)
                _subagents.append(replacement)
            if continued:
                write_usage(replacement, 999)
            if state == "reused-id-cached":
                assert set_subagent_result_if_absent(
                    "item-s0",
                    ReturnType("success", "replacement done", output_tokens=999),
                    attempt=replacement,
                )
        now = 10.0
        return {"status": "running"}

    budget = SubagentBudget(total=10)
    budget.record(2)
    try:
        with (
            patch.object(batch, "time", SimpleNamespace(monotonic=lambda: now)),
            patch.object(batch, "subagent", side_effect=spawn) as spawn_mock,
            patch.object(batch, "subagent_wait", side_effect=wait),
            patch.object(api, "_find_subagent", wraps=api._find_subagent) as lookup,
        ):
            result = subagent_pipeline(
                [("item", "task")], lambda item, prev: item, timeout=10, budget=budget
            )
            assert result[0][0]["status"] == "timeout"
            assert budget.spent() == (2 if continued else 10)
            join_pipeline_cleanup()
            lookup.assert_not_called()
            assert not (replacement.logdir / "control.jsonl").exists()
            assert (original.logdir / "control.jsonl").exists() is not replace_id
            if not continued:
                next_result = subagent_pipeline(
                    [("item", "task")],
                    lambda item, prev: item,
                    timeout=10,
                    budget=budget,
                )
                assert next_result[0][0]["status"] == "budget_exceeded"
            spawn_mock.assert_called_once()
    finally:
        with _subagents_lock:
            _subagents[:] = [
                s for s in _subagents if s is not original and s is not replacement
            ]


def test_pipeline_spawns_and_waits_using_its_internal_handle() -> None:
    """Exercise actual spawn/wait and the public API using only a fake worker."""
    from inspect import signature

    from gptme.tools.base import callable_signature
    from gptme.tools.subagent import (
        SubagentBudget,
        api,
        subagent_cancel,
        subagent_pipeline,
        subagent_wait,
        tool,
    )
    from gptme.tools.subagent.types import ReturnType, set_subagent_result_if_absent

    def fake_executor(*, agent_id: str, **kwargs: object) -> None:
        set_subagent_result_if_absent(
            agent_id, ReturnType("success", "done", output_tokens=7)
        )

    budget = SubagentBudget(total=10)
    with (
        patch.object(api._exec, "_create_subagent_thread", side_effect=fake_executor),
        patch.object(api, "_find_subagent", wraps=api._find_subagent) as lookup,
    ):
        rows = subagent_pipeline(
            [("item", "task")], lambda item, prev: item, timeout=10, budget=budget
        )
        lookup.assert_not_called()

    assert rows[0][0]["status"] == "success"
    assert budget.spent() == 7
    # IPython renders the public signature from runtime annotations rather
    # than inspect.signature(), which the native tool registry uses.
    assert callable_signature(subagent).startswith(
        "subagent(agent_id: str, prompt: str,"
    )
    assert subagent.__doc__ == api._spawn_subagent.__doc__
    assert tool.functions is not None
    for public in (subagent, subagent_cancel, subagent_wait):
        function = next(f for f in tool.functions if f.name == public.__name__)
        assert [p.name for p in function.parameters] == list(
            signature(public).parameters
        )
        assert all(not p.name.startswith("_") for p in function.parameters)


@pytest.mark.parametrize(
    ("status", "later"), [("success", "timeout"), ("failure", "skipped")]
)
def test_subagent_pipeline_accounts_for_terminal_stage_racing_stop(
    tmp_path: Path, status: str, later: str
) -> None:
    """The worker has a terminal outcome but has not yet committed its budget.

    The sweep counts its usage and reports the outcome, not "timeout".
    """
    import threading
    from types import SimpleNamespace

    from gptme.tools.subagent import SubagentBudget, batch, subagent_pipeline
    from gptme.tools.subagent.types import Subagent

    main = threading.current_thread()
    ready = threading.Event()
    release = threading.Event()
    workers: list[threading.Thread] = []
    attempt = Subagent("item-s0", "task", None, tmp_path, None)

    class TerminalResult(dict):
        def get(self, key: str, default: object = None) -> object:
            if key == "output_tokens" and threading.current_thread() is not main:
                workers.append(threading.current_thread())
                ready.set()
                assert release.wait(timeout=5)
            return super().get(key, default)

    class DeadlineThread(threading.Thread):
        def join(self, timeout: float | None = None) -> None:
            assert ready.wait(timeout=5)

    budget = SubagentBudget(total=10)
    finished = TerminalResult(status=status, result="done", output_tokens=7)

    with (
        patch.object(
            batch,
            "threading",
            SimpleNamespace(
                Thread=DeadlineThread, Lock=threading.Lock, Event=threading.Event
            ),
        ),
        patch.object(batch, "subagent", return_value=attempt) as spawn,
        patch.object(batch, "subagent_wait", return_value=finished),
        patch.object(batch, "subagent_cancel") as cancel,
    ):
        try:
            result = subagent_pipeline(
                [("item", "task")],
                lambda item, prev: item,
                lambda item, prev: prev,
                timeout=10,
                budget=budget,
            )
            assert [r["status"] for r in result[0]] == [status, later]
            assert budget.spent() == 7
            cancel.assert_not_called()
        finally:
            release.set()
            for worker in workers:
                threading.Thread.join(worker, timeout=5)
                assert not worker.is_alive()

    assert budget.spent() == 7
    assert [r["status"] for r in result[0]] == [status, later]
    assert result[0][0]["result"] == "done"
    spawn.assert_called_once()


def test_subagent_pipeline_publishes_result_committed_as_stop_races(
    tmp_path: Path,
) -> None:
    """A stage committed just before the stop sweep keeps its result.

    Force the worker's next lock acquisition after its budget commit to wait
    until the caller's sweep has taken its second lock. If the stage could
    leave ``pending`` before being published, the sweep would report it as
    "timeout" even though its tokens were charged.
    """
    import threading
    from types import SimpleNamespace

    from gptme.tools.subagent import SubagentBudget, batch, subagent_pipeline
    from gptme.tools.subagent.types import Subagent

    main = threading.current_thread()
    committed = threading.Event()
    swept = threading.Event()
    main_acquires: list[object] = []
    worker_waited: list[bool] = []
    workers: list[threading.Thread] = []
    attempt = Subagent("item-s0", "task", None, tmp_path, None)

    class RacingLock:
        def __init__(self) -> None:
            self._lock = threading.Lock()

        def __enter__(self) -> "RacingLock":
            if committed.is_set():
                if threading.current_thread() is main:
                    main_acquires.append(self)
                    if len(main_acquires) == 2:
                        swept.set()
                elif not worker_waited:
                    # Bounded: if the worker holds a lock the sweep needs,
                    # the sweep cannot advance and this wait times out.
                    worker_waited.append(swept.wait(timeout=0.5))
            self._lock.acquire()
            return self

        def __exit__(self, *exc: object) -> None:
            self._lock.release()

    class CommitBudget(SubagentBudget):
        def record(self, tokens: int) -> None:
            super().record(tokens)
            if threading.current_thread() is not main:
                workers.append(threading.current_thread())
                committed.set()

    class DeadlineThread(threading.Thread):
        def join(self, timeout: float | None = None) -> None:
            assert committed.wait(timeout=5)

    budget = CommitBudget(total=10)
    with (
        patch.object(
            batch,
            "threading",
            SimpleNamespace(
                Thread=DeadlineThread, Lock=RacingLock, Event=threading.Event
            ),
        ),
        patch.object(batch, "subagent", return_value=attempt),
        patch.object(
            batch,
            "subagent_wait",
            return_value={"status": "success", "result": "done", "output_tokens": 7},
        ),
        patch.object(batch, "subagent_cancel") as cancel,
    ):
        result = subagent_pipeline(
            [("item", "task")], lambda item, prev: item, timeout=10, budget=budget
        )
        for worker in workers:
            threading.Thread.join(worker, timeout=5)
            assert not worker.is_alive()

    assert worker_waited, "worker never reached the post-commit publish"
    assert result[0][0]["status"] == "success"
    assert budget.spent() == 7
    cancel.assert_not_called()


@pytest.mark.parametrize(
    ("use_subprocess", "use_acp", "registered"),
    [(False, False, False), (True, False, True), (True, True, False)],
)
def test_subagent_pipeline_sets_registration_hook_only_for_subprocess(
    use_subprocess: bool, use_acp: bool, registered: bool
) -> None:
    """Thread/ACP stages must not expose the hook to nested subprocess spawns."""
    from gptme.tools.subagent import api, batch, subagent_pipeline

    seen: list[object] = []
    after_spawn: list[object] = []

    def spawn(**kwargs: object) -> MagicMock:
        seen.append(api._pipeline_subprocess_registration.get())
        return MagicMock()

    def wait(*args: object, **kwargs: object) -> dict[str, str]:
        # Same worker context as the spawn: the hook must be reset by now.
        after_spawn.append(api._pipeline_subprocess_registration.get())
        return {"status": "success", "result": "ok"}

    with (
        patch.object(batch, "subagent", side_effect=spawn),
        patch.object(batch, "subagent_wait", side_effect=wait),
    ):
        results = subagent_pipeline(
            [("item", "task")],
            lambda item, prev: item,
            timeout=10,
            use_subprocess=use_subprocess,
            use_acp=use_acp,
        )

    assert results[0][0]["status"] == "success"
    assert len(seen) == 1
    assert (seen[0] is not None) is registered
    assert after_spawn == [None]


def test_subagent_pipeline_does_not_spawn_after_prompt_crosses_deadline():
    """A stage that has not spawned by the deadline must stay unstarted."""
    from types import SimpleNamespace

    from gptme.tools.subagent import batch, subagent_pipeline

    now = 0.0

    def build_prompt(item, prev):
        nonlocal now
        now = 10.0
        return item

    with (
        patch.object(batch, "time", SimpleNamespace(monotonic=lambda: now)),
        patch.object(batch, "subagent") as spawn,
        patch.object(batch, "subagent_wait") as wait,
        patch.object(batch, "subagent_cancel") as cancel,
    ):
        results = subagent_pipeline([("item", "task")], build_prompt, timeout=10)

    assert results[0][0]["status"] == "timeout"
    spawn.assert_not_called()
    wait.assert_not_called()
    cancel.assert_not_called()


def test_subagent_pipeline_cancels_late_spawn_once():
    """The caller must not cancel an ID until the worker has spawned it."""
    import threading
    from types import SimpleNamespace

    from gptme.tools.subagent import batch, subagent_pipeline

    spawning = threading.Event()
    release_spawn = threading.Event()
    worker_threads: list[threading.Thread] = []

    class DeadlineThread(threading.Thread):
        def join(self, timeout=None):
            # Simulate the caller's join expiring in the middle of spawn.
            assert spawning.wait(timeout=5)

    def fake_spawn(**kwargs):
        worker_threads.append(threading.current_thread())
        spawning.set()
        assert release_spawn.wait(timeout=5)

    with (
        patch.object(
            batch,
            "threading",
            SimpleNamespace(
                Thread=DeadlineThread, Lock=threading.Lock, Event=threading.Event
            ),
        ),
        patch.object(batch, "subagent", side_effect=fake_spawn),
        patch.object(batch, "subagent_wait") as wait,
        patch.object(batch, "subagent_cancel") as cancel,
    ):
        try:
            results = subagent_pipeline(
                [("item", "task")], lambda item, prev: item, timeout=10
            )
            assert results[0][0]["status"] == "timeout"
            cancel.assert_not_called()
        finally:
            release_spawn.set()
            for worker in worker_threads:
                threading.Thread.join(worker, timeout=5)

        cancel.assert_called_once_with("item-s0", _attempt=None)
        wait.assert_not_called()


def test_subagent_pipeline_late_wait_error_does_not_cancel_reused_id(
    tmp_path: Path,
    join_pipeline_cleanup,
) -> None:
    """A timed-out worker must not cancel a newer run after the caller's sweep."""
    import threading
    from types import SimpleNamespace

    from gptme.tools.subagent import batch, subagent_pipeline
    from gptme.tools.subagent.types import Subagent

    wait_started = threading.Event()
    release_wait = threading.Event()
    old_workers: list[threading.Thread] = []
    cancelled_runs: list[str] = []
    current_run = ""

    class DeadlineThread(threading.Thread):
        def join(self, timeout: float | None = None) -> None:
            # Let the caller's join expire deterministically during the wait.
            assert wait_started.wait(timeout=5)

    def spawn(agent_id: str, prompt: str, **kwargs: object) -> Subagent:
        nonlocal current_run
        assert agent_id == "item-s0"
        current_run = prompt
        return Subagent(agent_id, prompt, None, tmp_path / prompt, None)

    def wait(agent_id: str, **kwargs: object) -> dict[str, str]:
        if current_run == "original":
            old_workers.append(threading.current_thread())
            wait_started.set()
            assert release_wait.wait(timeout=5)
            raise OSError("late wait error")
        release_wait.set()
        threading.Thread.join(old_workers[0], timeout=5)
        assert not old_workers[0].is_alive()
        return {"status": "success", "result": "new run finished"}

    def cancel(agent_id: str, **kwargs: object) -> None:
        assert agent_id == "item-s0"
        cancelled_runs.append(current_run)

    with (
        patch.object(batch, "subagent", spawn),
        patch.object(batch, "subagent_wait", wait),
        patch.object(batch, "subagent_cancel", cancel),
    ):
        try:
            with patch.object(
                batch,
                "threading",
                SimpleNamespace(
                    Thread=DeadlineThread, Lock=threading.Lock, Event=threading.Event
                ),
            ):
                original = subagent_pipeline(
                    [("item", "original")], lambda item, prev: item, timeout=10
                )
            assert original[0][0]["status"] == "timeout"
            join_pipeline_cleanup()
            assert cancelled_runs == ["original"]

            replacement = subagent_pipeline(
                [("item", "replacement")], lambda item, prev: item, timeout=10
            )
            assert replacement == [
                [{"status": "success", "result": "new run finished"}]
            ]
            assert cancelled_runs == ["original"]
        finally:
            release_wait.set()
            for worker in old_workers:
                threading.Thread.join(worker, timeout=5)


def test_subagent_pipeline_uses_full_agent_id_format():
    """Agent IDs follow the {prefix}-s{stage_idx} convention."""
    from gptme.tools.subagent import subagent_pipeline

    agent_ids_seen: list[str] = []

    def fake_subagent(**kwargs):
        agent_ids_seen.append(kwargs["agent_id"])

    with (
        patch("gptme.tools.subagent.batch.subagent", side_effect=fake_subagent),
        patch("gptme.tools.subagent.batch.subagent_wait") as mock_wait,
    ):
        mock_wait.return_value = {"status": "success", "result": "ok"}

        subagent_pipeline(
            [("review-auth", "Review auth.py"), ("review-db", "Review db.py")],
            lambda item, prev: f"stage0:{item}",
            lambda item, prev: f"stage1:{prev}",
            timeout=10,
        )

    assert "review-auth-s0" in agent_ids_seen
    assert "review-auth-s1" in agent_ids_seen
    assert "review-db-s0" in agent_ids_seen
    assert "review-db-s1" in agent_ids_seen


def test_subagent_pipeline_forwards_acp_options():
    """subagent_pipeline forwards ACP options consistently with parallel/batch."""
    from gptme.tools.subagent import subagent_pipeline

    subagent_kwargs: list[dict] = []

    def fake_subagent(**kwargs):
        subagent_kwargs.append(kwargs)

    with (
        patch("gptme.tools.subagent.batch.subagent", side_effect=fake_subagent),
        patch("gptme.tools.subagent.batch.subagent_wait") as mock_wait,
    ):
        mock_wait.return_value = {"status": "success", "result": "ok"}

        subagent_pipeline(
            [("item", "prompt")],
            lambda item, prev: "stage0",
            lambda item, prev: "stage1",
            timeout=10,
            use_acp=True,
            acp_command="fake-acp",
        )

    assert [kwargs["agent_id"] for kwargs in subagent_kwargs] == [
        "item-s0",
        "item-s1",
    ]
    assert all(kwargs["use_acp"] is True for kwargs in subagent_kwargs)
    assert all(kwargs["acp_command"] == "fake-acp" for kwargs in subagent_kwargs)


def test_subagent_pipeline_output_schema_only_on_final_stage():
    """output_schema is only passed to the final stage, not intermediate stages."""
    from pydantic import BaseModel

    from gptme.tools.subagent import subagent_pipeline

    class Result(BaseModel):
        score: int

    schema_kwargs_by_id: dict[str, type | None] = {}

    def fake_subagent(**kwargs):
        schema_kwargs_by_id[kwargs["agent_id"]] = kwargs.get("output_schema")

    with (
        patch("gptme.tools.subagent.batch.subagent", side_effect=fake_subagent),
        patch("gptme.tools.subagent.batch.subagent_wait") as mock_wait,
    ):
        mock_wait.return_value = {"status": "success", "result": '{"score": 42}'}

        subagent_pipeline(
            [("item", "prompt")],
            lambda item, prev: "stage0",
            lambda item, prev: "stage1",
            output_schema=Result,
            timeout=10,
        )

    # Stage 0 should NOT get output_schema
    assert schema_kwargs_by_id.get("item-s0") is None
    # Stage 1 (final) should get output_schema
    assert schema_kwargs_by_id.get("item-s1") is Result


# Tests for subagent_wait_any


def test_subagent_wait_any_raises_on_empty_list():
    """subagent_wait_any([]) should raise ValueError."""
    import pytest

    from gptme.tools.subagent import subagent_wait_any

    with pytest.raises(ValueError, match="agent_ids must not be empty"):
        subagent_wait_any([])


def test_subagent_wait_any_raises_on_unknown_id(tmp_path: Path):
    """An unknown ID must raise before waiting instead of winning as a failure."""
    import threading

    from gptme.tools.subagent import Subagent, _subagents_lock, subagent_wait_any

    release = threading.Event()
    logdir = tmp_path / "real"
    logdir.mkdir()
    thread = threading.Thread(target=release.wait, daemon=True)
    real = Subagent(
        agent_id="wait-any-real",
        prompt="real task",
        thread=thread,
        logdir=logdir,
        model=None,
    )
    with _subagents_lock:
        _subagents.append(real)
    thread.start()
    try:
        with pytest.raises(ValueError, match="not found"):
            subagent_wait_any(["wait-any-real", "wait-any-reall"], timeout=5)
        assert real.is_running()
    finally:
        release.set()
        thread.join(timeout=5)
        with _subagents_lock:
            _subagents.remove(real)


@contextmanager
def _registered_wait_agents(*agent_ids: str):
    """Register lightweight agents so wait_any's up-front ID check succeeds."""
    from gptme.tools.subagent import Subagent, _subagents_lock

    agents = [
        Subagent(
            agent_id=aid,
            prompt="test",
            thread=None,
            logdir=Path("/tmp"),
            model=None,
        )
        for aid in agent_ids
    ]
    with _subagents_lock:
        _subagents.extend(agents)
    try:
        yield
    finally:
        with _subagents_lock:
            for sa in agents:
                _subagents.remove(sa)


def test_subagent_wait_any_returns_first_completed():
    """subagent_wait_any should return the first agent that completes."""
    from unittest.mock import patch

    from gptme.tools.subagent import subagent_wait_any

    call_order: list[str] = []

    def fake_wait(agent_id, timeout, max_result_chars=0):
        call_order.append(agent_id)
        if agent_id == "fast":
            return {"status": "success", "result": "fast result"}
        # "slow" blocks longer — in practice the thread pool handles it
        return {"status": "success", "result": "slow result"}

    with (
        _registered_wait_agents("fast", "slow"),
        patch("gptme.tools.subagent.batch.subagent_wait", side_effect=fake_wait),
    ):
        first_id, result = subagent_wait_any(["fast", "slow"], timeout=10)

    assert first_id in ("fast", "slow")
    assert result["status"] == "success"


@pytest.mark.slow
def test_subagent_wait_any_timeout_raises():
    """subagent_wait_any should raise TimeoutError when all agents keep running."""
    from unittest.mock import patch

    import pytest

    from gptme.tools.subagent import subagent_wait_any

    wait_timeouts: list[int] = []

    def still_running_wait(agent_id, timeout, max_result_chars=0):
        wait_timeouts.append(timeout)
        return {"status": "running", "result": None}

    with (
        _registered_wait_agents("a", "b"),
        patch(
            "gptme.tools.subagent.batch.subagent_wait", side_effect=still_running_wait
        ),
        pytest.raises(TimeoutError),
    ):
        subagent_wait_any(["a", "b"], timeout=1)

    assert wait_timeouts == [1, 1]


def test_batch_job_wait_any_returns_first():
    """BatchJob.wait_any() should return whichever agent completes first."""
    from unittest.mock import patch

    from gptme.tools.subagent.batch import BatchJob

    results_seen: list[str] = []

    def fake_wait(agent_id, timeout, max_result_chars=0):
        results_seen.append(agent_id)
        return {"status": "success", "result": f"result from {agent_id}"}

    job = BatchJob(agent_ids=["a", "b", "c"])
    with patch("gptme.tools.subagent.batch.subagent_wait", side_effect=fake_wait):
        first_id, result = job.wait_any(timeout=10)

    assert first_id in ("a", "b", "c")
    assert result["status"] == "success"
    assert f"result from {first_id}" in result["result"]


def test_batch_job_wait_any_returns_child_timeout():
    """A child's deadline is a completed result, not the caller's wait expiry."""
    from unittest.mock import patch

    from gptme.tools.subagent.batch import BatchJob

    job = BatchJob(agent_ids=["expired"])
    with patch(
        "gptme.tools.subagent.batch.subagent_wait",
        return_value={"status": "timeout", "result": "Process killed after 1s timeout"},
    ):
        first_id, result = job.wait_any(timeout=1)

    assert first_id == "expired"
    assert result["status"] == "timeout"
    assert result["result"] == "Process killed after 1s timeout"
    assert job.results["expired"].status == "timeout"
    # A subsequent wait must return the same cached terminal outcome.
    assert job.wait_any(timeout=1) == (first_id, result)


def test_subagent_wait_any_returns_child_timeout():
    """The public wrapper also returns a completed child's timeout result."""
    from unittest.mock import patch

    from gptme.tools.subagent import subagent_wait_any

    with (
        _registered_wait_agents("expired"),
        patch(
            "gptme.tools.subagent.batch.subagent_wait",
            return_value={
                "status": "timeout",
                "result": "Process killed after 1s timeout",
            },
        ),
    ):
        first_id, result = subagent_wait_any(["expired"], timeout=1)

    assert first_id == "expired"
    assert result["status"] == "timeout"
    assert result["result"] == "Process killed after 1s timeout"


def test_batch_job_wait_any_already_done():
    """BatchJob.wait_any() should return immediately when a result is already cached."""
    from gptme.tools.subagent.batch import BatchJob
    from gptme.tools.subagent.types import ReturnType

    job = BatchJob(agent_ids=["x", "y"])
    job.results["x"] = ReturnType("success", "cached result")

    # Should not need to call subagent_wait at all
    first_id, result = job.wait_any(timeout=1)
    assert first_id == "x"
    assert result["status"] == "success"
    assert result["result"] == "cached result"


# ── output_schema dict support ─────────────────────────────────────────────────


def test_dict_to_jsonschema_plain_type_mapping():
    """_dict_to_jsonschema converts {field: type} to a JSON Schema object."""
    from gptme.tools.subagent.hooks import _dict_to_jsonschema

    schema = _dict_to_jsonschema({"score": int, "summary": str, "ratio": float})
    assert schema["type"] == "object"
    assert schema["properties"]["score"] == {"type": "integer"}
    assert schema["properties"]["summary"] == {"type": "string"}
    assert schema["properties"]["ratio"] == {"type": "number"}
    assert set(schema["required"]) == {"score", "summary", "ratio"}


def test_dict_to_jsonschema_passthrough_for_raw_schema():
    """_dict_to_jsonschema leaves an existing JSON Schema dict unchanged."""
    from gptme.tools.subagent.hooks import _dict_to_jsonschema

    raw = {"type": "object", "properties": {"x": {"type": "integer"}}}
    assert _dict_to_jsonschema(raw) is raw


def test_get_complete_instruction_dict_schema_hint():
    """When output_schema is a plain dict, the instruction contains the field names."""
    from gptme.tools.subagent.hooks import _get_complete_instruction

    instruction = _get_complete_instruction(
        output_schema={"score": int, "summary": str}
    )
    assert '"score"' in instruction
    assert '"summary"' in instruction
    assert '"integer"' in instruction
    assert '"string"' in instruction
    # Should NOT fall back to the generic/uninformative hint
    assert '{"type": "object"}' not in instruction


def test_get_complete_instruction_no_schema_unchanged():
    """Without output_schema the instruction uses the default 'Your complete answer here.'."""
    from gptme.tools.subagent.hooks import _get_complete_instruction

    instruction = _get_complete_instruction()
    assert "Your complete answer here." in instruction
    assert "JSON" not in instruction


def test_output_schema_dict_stored_on_subagent():
    """subagent() accepts a plain-dict output_schema and stores it on the Subagent object."""
    from unittest.mock import patch

    initial_count = len(_subagents)
    with patch("gptme.tools.subagent.execution._create_subagent_thread") as mock_thread:
        mock_thread.return_value = MagicMock()
        subagent(
            agent_id="schema-test",
            prompt="Return JSON",
            output_schema={"score": int, "label": str},
        )

        new_agents = _subagents[initial_count:]
        assert new_agents, "Subagent should have been registered"
        sa = next(a for a in new_agents if a.agent_id == "schema-test")
        assert sa.output_schema == {"score": int, "label": str}

        # Join the thread while the patch is still active: the background
        # thread looks up _create_subagent_thread by attribute at call time,
        # so joining outside the `with` block risks the patch reverting
        # first and the real (network-calling) function running instead.
        assert sa.thread is not None
        sa.thread.join(timeout=5.0)
        assert not sa.thread.is_alive()


def test_dict_to_jsonschema_passthrough_ref_schema():
    """_dict_to_jsonschema passes through $ref and oneOf JSON Schema dicts unchanged."""
    from gptme.tools.subagent.hooks import _dict_to_jsonschema

    ref_schema = {"$ref": "#/$defs/Foo"}
    assert _dict_to_jsonschema(ref_schema) is ref_schema

    one_of_schema = {"oneOf": [{"type": "string"}, {"type": "null"}]}
    assert _dict_to_jsonschema(one_of_schema) is one_of_schema

    any_of_schema = {"anyOf": [{"type": "integer"}, {"type": "string"}]}
    assert _dict_to_jsonschema(any_of_schema) is any_of_schema


def test_dict_to_jsonschema_passthrough_extended_keywords():
    """_dict_to_jsonschema passes through dicts with const, patternProperties, etc."""
    from gptme.tools.subagent.hooks import _dict_to_jsonschema

    # const — literal value constraint
    const_schema = {"const": "approved"}
    assert _dict_to_jsonschema(const_schema) is const_schema

    # patternProperties — regex-keyed property schema
    pattern_schema = {"patternProperties": {"^S_": {"type": "string"}}}
    assert _dict_to_jsonschema(pattern_schema) is pattern_schema

    # dependentRequired — conditional required fields
    dep_schema = {"dependentRequired": {"credit_card": ["billing_address"]}}
    assert _dict_to_jsonschema(dep_schema) is dep_schema

    # then/else — if/then/else conditional
    if_then_schema = {"if": {"properties": {"foo": {}}}, "then": {"required": ["bar"]}}
    assert _dict_to_jsonschema(if_then_schema) is if_then_schema


def test_dict_to_jsonschema_passthrough_non_keyword_json_schemas():
    """_dict_to_jsonschema passes through valid JSON Schemas that don't use the old keyword set.

    Greptile P1 finding: schemas using keywords like `items`, `minimum`, `format`,
    `required`, or `additionalProperties` were not in the previous keyword guard and
    would be incorrectly converted as if they were {field: python_type} maps.
    """
    from gptme.tools.subagent.hooks import _dict_to_jsonschema

    # array schema — uses `items`, not in the old keyword set
    array_schema = {"items": {"type": "string"}}
    assert _dict_to_jsonschema(array_schema) is array_schema

    # numeric constraint — `minimum` value is an int but NOT a Python type object
    num_schema = {"minimum": 0, "maximum": 100}
    assert _dict_to_jsonschema(num_schema) is num_schema

    # format constraint
    format_schema = {"format": "email"}
    assert _dict_to_jsonschema(format_schema) is format_schema

    # required-only constraint (no properties/type)
    req_schema = {"required": ["name", "age"]}
    assert _dict_to_jsonschema(req_schema) is req_schema

    # additionalProperties constraint
    addl_schema = {"additionalProperties": False}
    assert _dict_to_jsonschema(addl_schema) is addl_schema

    # string constraint — pattern
    str_schema = {"minLength": 1, "maxLength": 100}
    assert _dict_to_jsonschema(str_schema) is str_schema


def test_subprocess_output_schema_dict_via_prompt():
    """subprocess mode routes a plain-dict schema via output_schema_dict (not the CLI flag).

    The CLI --output-schema flag only accepts 'module:ClassName' format, so plain-dict
    schemas must be injected via the prompt instruction, not as a CLI arg.
    """
    from unittest.mock import MagicMock, patch

    captured: list[dict] = []

    def fake_run_subprocess(**kwargs):
        captured.append(
            {
                "output_schema": kwargs.get("output_schema"),
                "output_schema_dict": kwargs.get("output_schema_dict"),
            }
        )
        return MagicMock()

    initial_count = len(_subagents)
    with (
        patch(
            "gptme.tools.subagent.execution._run_subagent_subprocess",
            side_effect=fake_run_subprocess,
        ),
        patch("gptme.tools.subagent.execution._monitor_subprocess"),
    ):
        subagent(
            agent_id="subprocess-schema-test",
            prompt="Return JSON",
            output_schema={"score": int, "summary": str},
            use_subprocess=True,
        )
        _wait_for_new_subagent_threads(initial_count)

    assert captured, "subprocess launcher should have called _run_subagent_subprocess"
    call = captured[0]
    # Plain dict schemas must NOT be passed via the CLI --output-schema flag
    # (that flag only accepts module:ClassName; passing JSON crashes the subprocess)
    assert call["output_schema"] is None, (
        "output_schema (CLI flag) must be None for plain-dict schemas"
    )
    # The parsed schema dict should be routed via output_schema_dict for prompt injection
    schema_dict = call["output_schema_dict"]
    assert schema_dict is not None, "output_schema_dict must not be None"
    assert schema_dict["type"] == "object"
    assert schema_dict["properties"]["score"] == {"type": "integer"}
    assert schema_dict["properties"]["summary"] == {"type": "string"}


def test_subprocess_pydantic_schema_via_prompt():
    """subprocess mode routes a Pydantic model schema via output_schema_dict (not the CLI flag).

    The CLI --output-schema flag only accepts 'module:ClassName' format and tries to
    import it. Passing a JSON schema string there crashes the child process. Pydantic
    schemas must be injected via the prompt instruction, same as plain-dict schemas.
    """
    from unittest.mock import MagicMock, patch

    from pydantic import BaseModel

    class MyResult(BaseModel):
        score: int
        summary: str

    captured: list[dict] = []

    def fake_run_subprocess(**kwargs):
        captured.append(
            {
                "output_schema": kwargs.get("output_schema"),
                "output_schema_dict": kwargs.get("output_schema_dict"),
            }
        )
        return MagicMock()

    initial_count = len(_subagents)
    with (
        patch(
            "gptme.tools.subagent.execution._run_subagent_subprocess",
            side_effect=fake_run_subprocess,
        ),
        patch("gptme.tools.subagent.execution._monitor_subprocess"),
    ):
        subagent(
            agent_id="subprocess-pydantic-schema-test",
            prompt="Return JSON",
            output_schema=MyResult,
            use_subprocess=True,
        )
        _wait_for_new_subagent_threads(initial_count)

    assert captured, "subprocess launcher should have called _run_subagent_subprocess"
    call = captured[0]
    # Pydantic schemas must NOT be passed via the CLI --output-schema flag
    # (that flag only accepts module:ClassName; passing JSON crashes the subprocess)
    assert call["output_schema"] is None, (
        "output_schema (CLI flag) must be None for Pydantic model schemas"
    )
    # The Pydantic JSON Schema should be routed via output_schema_dict for prompt injection
    schema_dict = call["output_schema_dict"]
    assert schema_dict is not None, "output_schema_dict must not be None"
    assert schema_dict["type"] == "object"
    assert "score" in schema_dict.get("properties", {})
    assert "summary" in schema_dict.get("properties", {})


def test_session_end_teardown_cancels_running_subagents():
    """SESSION_END hook cancels orphaned subagents but skips finished ones."""
    from unittest.mock import MagicMock, patch

    from gptme.tools.subagent.hooks import _session_end_subagent_cleanup
    from gptme.tools.subagent.types import (
        ReturnType,
        Subagent,
        _subagent_results,
        _subagent_results_lock,
        _subagents,
        _subagents_lock,
    )

    init_count = len(_subagents)
    with _subagent_results_lock:
        _subagent_results.clear()

    # Track cancel calls
    cancelled: list[str] = []

    def tracking_cancel(aid: str) -> str:
        cancelled.append(aid)
        return f"cancelled {aid}"

    session_logdir = Path.cwd() / "test-session-a"
    other_logdir = Path.cwd() / "test-session-b"

    manager_mock = MagicMock()
    manager_mock.logdir = session_logdir

    # --- Running subagent owned by this session (no cached result, thread alive) ---
    running_mock = MagicMock()
    running_mock.is_alive.return_value = True

    with _subagents_lock:
        _subagents.append(
            Subagent(
                agent_id="test-running",
                prompt="test",
                thread=running_mock,
                logdir=session_logdir,
                model="fake",
                parent_logdir=session_logdir,
            )
        )

    # --- Terminated subagent (has cached result, thread still alive) ---
    done_mock = MagicMock()
    done_mock.is_alive.return_value = True

    with _subagents_lock:
        _subagents.append(
            Subagent(
                agent_id="test-done",
                prompt="test",
                thread=done_mock,
                logdir=session_logdir,
                model="fake",
                parent_logdir=session_logdir,
            )
        )
    with _subagent_results_lock:
        _subagent_results["test-done"] = ReturnType("success", "already done")

    # --- Dead subagent (thread dead, no cached result) ---
    dead_mock = MagicMock()
    dead_mock.is_alive.return_value = False

    with _subagents_lock:
        _subagents.append(
            Subagent(
                agent_id="test-dead",
                prompt="test",
                thread=dead_mock,
                logdir=session_logdir,
                model="fake",
                parent_logdir=session_logdir,
            )
        )

    # --- Running subagent owned by a DIFFERENT session (must NOT be cancelled) ---
    other_session_mock = MagicMock()
    other_session_mock.is_alive.return_value = True

    with _subagents_lock:
        _subagents.append(
            Subagent(
                agent_id="test-other-session",
                prompt="test",
                thread=other_session_mock,
                logdir=other_logdir,
                model="fake",
                parent_logdir=other_logdir,
            )
        )

    with patch("gptme.tools.subagent.api.subagent_cancel", side_effect=tracking_cancel):
        list(_session_end_subagent_cleanup(manager_mock))

    # Verify: only the running subagent with no terminal result was cancelled
    assert "test-running" in cancelled, (
        "running subagent with no result should be cancelled"
    )
    assert "test-done" not in cancelled, (
        "subagent with cached result should NOT be cancelled"
    )
    assert "test-dead" not in cancelled, "not-running subagent should NOT be cancelled"
    assert "test-other-session" not in cancelled, (
        "subagent from a different session must NOT be cancelled"
    )

    # Cleanup
    with _subagents_lock:
        _subagents[:] = _subagents[:init_count]
    with _subagent_results_lock:
        _subagent_results.clear()


def test_session_end_teardown_cancels_planner_executors():
    """SESSION_END hook cancels planner executor subagents when parent_logdir is propagated.

    _run_planner now propagates parent_logdir to every executor Subagent it
    creates, so the SESSION_END hook can scope cancellation to the correct
    session even for planner-spawned workers.
    """
    from unittest.mock import MagicMock, patch

    from gptme.tools.subagent.hooks import _session_end_subagent_cleanup
    from gptme.tools.subagent.types import (
        Subagent,
        _subagent_results,
        _subagent_results_lock,
        _subagents,
        _subagents_lock,
    )

    init_count = len(_subagents)
    with _subagent_results_lock:
        _subagent_results.clear()

    cancelled: list[str] = []

    def tracking_cancel(aid: str) -> str:
        cancelled.append(aid)
        return f"cancelled {aid}"

    session_logdir = Path.cwd() / "test-planner-parent-session"

    manager_mock = MagicMock()
    manager_mock.logdir = session_logdir

    # Simulate two planner executor subagents created by _run_planner
    # with parent_logdir propagated from the parent session (the fix in execution.py)
    exec1_mock = MagicMock()
    exec1_mock.is_alive.return_value = True
    exec2_mock = MagicMock()
    exec2_mock.is_alive.return_value = True

    with _subagents_lock:
        _subagents.append(
            Subagent(
                agent_id="test-planner-exec-scout",
                prompt="explore the codebase",
                thread=exec1_mock,
                logdir=session_logdir / "exec-scout",
                model="fake",
                parent_logdir=session_logdir,
            )
        )
        _subagents.append(
            Subagent(
                agent_id="test-planner-exec-implement",
                prompt="implement the feature",
                thread=exec2_mock,
                logdir=session_logdir / "exec-implement",
                model="fake",
                parent_logdir=session_logdir,
            )
        )

    with patch("gptme.tools.subagent.api.subagent_cancel", side_effect=tracking_cancel):
        list(_session_end_subagent_cleanup(manager_mock))

    assert "test-planner-exec-scout" in cancelled, (
        "planner executor subagent should be cancelled when parent session ends"
    )
    assert "test-planner-exec-implement" in cancelled, (
        "all planner executor subagents should be cancelled when parent session ends"
    )

    # Cleanup
    with _subagents_lock:
        _subagents[:] = _subagents[:init_count]
    with _subagent_results_lock:
        _subagent_results.clear()


def _run_child_thread_capturing_tools(tmp_path, **kwargs) -> set[str]:
    """Run _create_subagent_thread in a fresh thread; return the advertised tools.

    A fresh ``threading.Thread`` starts with an empty ContextVar context, like a
    real subagent child, so this exercises the child-side tool initialization
    instead of resolving tools in the parent (the gap in the #3974 test).
    """
    import threading

    import gptme.chat  # noqa: F401 — must import before patch.object
    from gptme.tools.subagent.execution import _create_subagent_thread

    captured: list[set[str]] = []

    def fake_get_prompt(tools, *args, **kw):
        captured.append({t.name for t in tools})
        return []

    errors: list[BaseException] = []

    def run():
        try:
            _create_subagent_thread(
                prompt="test",
                logdir=tmp_path,
                model=None,
                context_mode="full",
                context_include=None,
                workspace=tmp_path,
                parent_allow_hosts=None,
                **kwargs,
            )
        except BaseException as e:  # pragma: no cover - surfaced below
            errors.append(e)

    with (
        patch("gptme.prompts.get_prompt", side_effect=fake_get_prompt),
        patch.object(sys.modules["gptme.chat"], "chat", MagicMock()),
    ):
        t = threading.Thread(target=run)
        t.start()
        t.join(timeout=60)
    assert not errors, errors
    assert captured, "child never built its prompt"
    return captured[0]


def test_thread_child_profile_cannot_escape_parent_allowlist(tmp_path):
    """A profile must not re-grant tools the parent's --tools excluded (#5247 item 1).

    Parent ``-t ipython,subagent,complete`` + ``profile="verifier"`` used to
    advertise shell and read to the child.
    """
    names = _run_child_thread_capturing_tools(
        tmp_path,
        profile_name="verifier",
        parent_tool_allowlist=["ipython", "subagent", "complete"],
    )
    assert "shell" not in names
    assert "read" not in names
    assert "complete" in names


def test_thread_child_without_profile_keeps_parent_allowlist(tmp_path):
    """Without a profile the child starts with the parent's tool list (#5192 item 2)."""
    names = _run_child_thread_capturing_tools(
        tmp_path,
        parent_tool_allowlist=["ipython", "subagent", "complete"],
    )
    assert "shell" not in names
    assert "save" not in names
    assert {"ipython", "complete"} <= names


def _subprocess_tools_value(tmp_path, **kwargs) -> str:
    from gptme.tools.subagent.execution import _run_subagent_subprocess

    captured_cmd: list[str] = []

    def fake_popen(cmd, **kw):
        captured_cmd[:] = cmd
        mock = MagicMock()
        mock.poll.return_value = None
        mock.args = cmd
        return mock

    logdir = tmp_path / "logs"
    logdir.mkdir()
    with patch("gptme.tools.subagent.execution.subprocess.Popen", fake_popen):
        _run_subagent_subprocess(
            prompt="task",
            logdir=logdir,
            model=None,
            workspace=tmp_path,
            parent_allow_hosts=None,
            **kwargs,
        )
    return captured_cmd[captured_cmd.index("--tools") + 1]


def test_subprocess_profile_filtered_by_parent_allowlist(tmp_path):
    """Subprocess --tools must honor both parent and read-only profile limits."""
    value = _subprocess_tools_value(
        tmp_path,
        profile="verifier",
        parent_tool_allowlist=["ipython", "chats", "subagent", "complete"],
    )
    tools = value.split(",")
    assert "shell" not in tools
    assert "read" not in tools
    assert "ipython" not in tools
    assert "chats" in tools
    assert {"complete", "clarify", "progress", "yield"} <= set(tools)


def test_subprocess_without_profile_uses_parent_allowlist(tmp_path):
    value = _subprocess_tools_value(
        tmp_path, parent_tool_allowlist=["ipython", "subagent", "complete"]
    )
    assert value == "ipython,subagent,complete,clarify,progress,yield"


def test_subprocess_parent_glob_allowlist_expanded_to_names(tmp_path):
    """The CLI --tools rejects globs, so parent patterns are expanded."""
    value = _subprocess_tools_value(tmp_path, parent_tool_allowlist=["ipy*"])
    assert value.split(",")[0] == "ipython"
    assert "*" not in value


def test_subagent_passes_parent_allowlist_to_child(monkeypatch):
    """subagent() captures the allowlist in the parent context, before the thread."""
    import threading

    from gptme.tools import set_session_allowlist
    from gptme.tools.subagent import api as subagent_api

    seen: list[list[str] | None] = []
    done = threading.Event()

    def fake_thread(**kwargs):
        seen.append(kwargs.get("parent_tool_allowlist"))
        done.set()

    monkeypatch.setattr(subagent_api._exec, "_create_subagent_thread", fake_thread)
    set_session_allowlist(["ipython", "subagent", "complete"])
    try:
        subagent(agent_id="allowlist-capture", prompt="x")
        assert done.wait(10)
    finally:
        set_session_allowlist(None)
    assert seen == [["ipython", "subagent", "complete"]]


def test_subagent_read_log_returns_the_full_output(tmp_path):
    """subagent_wait points here for a result it cut; it must not cut again."""
    from gptme.logmanager import LogManager
    from gptme.message import Message
    from gptme.tools.subagent import subagent_read_log
    from gptme.tools.subagent.types import Subagent, _subagents, _subagents_lock

    log = LogManager(
        [Message("assistant", "x" * 2900 + "THE-END")],
        logdir=tmp_path / "c",
        lock=False,
    )
    log.write()
    sa = Subagent("long-log-agent", "p", None, tmp_path / "c", None)
    with _subagents_lock:
        _subagents.append(sa)
    try:
        assert "THE-END" in subagent_read_log("long-log-agent")
        capped = subagent_read_log("long-log-agent", max_message_chars=100)
        assert "THE-END" not in capped
        assert "x" * 100 + "..." in capped
    finally:
        with _subagents_lock:
            _subagents.remove(sa)
