"""Tests for subagent worktree isolation contract (issue #3190).

Covers:
- subagent(..., isolation="worktree") API
- subagent_parallel([...], isolation="worktree") fan-out
- Automatic cleanup on success and failure
- Smart cleanup: branch preserved when changes exist, removed when unchanged
- Concurrent agents don't clobber each other (isolation guarantee)

Unit-style — mocks the LLM/execution layer; no real API calls needed.
"""

import importlib
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

import gptme.tools.subagent.api as subagent_api
import gptme.tools.subagent.execution as subagent_execution
from gptme.tools.subagent.api import subagent
from gptme.tools.subagent.batch import subagent_parallel
from gptme.tools.subagent.types import (
    ReturnType,
    Subagent,
    _subagent_results,
    _subagent_results_lock,
    _subagents,
    _subagents_lock,
)

# ---------------------------------------------------------------------------
# Helpers / fixtures
# ---------------------------------------------------------------------------


@pytest.fixture(autouse=True)
def reset_subagent_state():
    """Clear global subagent state between tests."""
    with _subagents_lock:
        _subagents.clear()
    with _subagent_results_lock:
        _subagent_results.clear()
    yield
    with _subagents_lock:
        _subagents.clear()
    with _subagent_results_lock:
        _subagent_results.clear()


@pytest.fixture
def git_repo(tmp_path: Path) -> Path:
    """Minimal git repository for testing."""
    repo = tmp_path / "repo"
    repo.mkdir()
    subprocess.run(["git", "init"], cwd=repo, capture_output=True, check=True)
    subprocess.run(
        ["git", "config", "user.email", "test@test.com"],
        cwd=repo,
        capture_output=True,
        check=True,
    )
    subprocess.run(
        ["git", "config", "user.name", "Test"],
        cwd=repo,
        capture_output=True,
        check=True,
    )
    subprocess.run(
        ["git", "checkout", "-b", "main"],
        cwd=repo,
        capture_output=True,
        check=True,
    )
    (repo / "README.md").write_text("# Test\n")
    subprocess.run(["git", "add", "."], cwd=repo, capture_output=True, check=True)
    subprocess.run(
        ["git", "commit", "--no-verify", "-m", "init"],
        cwd=repo,
        capture_output=True,
        check=True,
    )
    return repo


def _patch_subagent_env(monkeypatch, tmp_path):
    """Patch the minimal set of imports so subagent() can run without real LLM/CLI."""
    cli_main = importlib.import_module("gptme.cli.main")
    llm_models = importlib.import_module("gptme.llm.models")

    monkeypatch.setattr(cli_main, "get_logdir", lambda name: tmp_path / name)
    monkeypatch.setattr(llm_models, "get_default_model", lambda: None)
    monkeypatch.setattr(
        subagent_execution, "_create_subagent_thread", lambda **kw: None
    )
    monkeypatch.setattr(subagent_api, "notify_completion", lambda *a, **kw: None)


def _wait_for_agent(agent_id: str, timeout: float = 5.0) -> None:
    with _subagents_lock:
        sa = next((s for s in _subagents if s.agent_id == agent_id), None)
    if sa and sa.thread:
        sa.thread.join(timeout=timeout)


@pytest.mark.parametrize("deadline_delta", [None, -60, 3600])
@pytest.mark.parametrize("retain_worktree", [False, True])
@pytest.mark.parametrize("string_mode", [False, True], ids=["isolated", "isolation"])
def test_planner_inherits_isolation(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    git_repo: Path,
    string_mode: bool,
    retain_worktree: bool,
    deadline_delta: int | None,
) -> None:
    """Planner children preserve the parent tree and report their output branches."""
    import re
    import time

    from gptme.logmanager import Log
    from gptme.message import Message
    from gptme.tools.subagent.api import (
        subagent_continue,
        subagent_release,
        subagent_status,
        subagent_wait,
    )

    # Test-repository commits must not depend on the operator's global Git hooks.
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", str(tmp_path / "gitconfig"))
    _patch_subagent_env(monkeypatch, tmp_path)
    workspaces: list[Path] = []

    def write_output(**kwargs: object) -> None:
        workspace = Path(str(kwargs["workspace"]))
        workspaces.append(workspace)
        (workspace / "child.txt").write_text("child output\n")
        subprocess.run(["git", "add", "child.txt"], cwd=workspace, check=True)
        subprocess.run(
            ["git", "commit", "-qm", "save child output"], cwd=workspace, check=True
        )
        logdir = Path(str(kwargs["logdir"]))
        logdir.mkdir(parents=True, exist_ok=True)
        Log([Message("assistant", "```complete\nchild output saved\n```")]).write_jsonl(
            logdir / "conversation.jsonl"
        )

    monkeypatch.setattr(subagent_execution, "_create_subagent_thread", write_output)
    deadline = None if deadline_delta is None else time.time() + deadline_delta
    subagent(
        "planner-isolation",
        "write output",
        mode="planner",
        execution_mode="sequential",
        isolated=None if string_mode else True,
        isolation="worktree" if string_mode else None,
        retain_worktree=retain_worktree,
        retention_deadline=deadline,
        workdir=git_repo,
        subtasks=[
            {"id": "first", "description": "write a file"},
            {"id": "second", "description": "write another file"},
        ],
    )

    assert len(workspaces) == 2
    assert len(set(workspaces)) == 2
    assert all(ws.resolve() != git_repo.resolve() for ws in workspaces)
    assert not (git_repo / "child.txt").exists()
    with _subagents_lock:
        children = [
            sa for sa in _subagents if sa.agent_id.startswith("planner-isolation-")
        ]
    assert len(children) == 2
    for child in children:
        assert child.isolated is True
        assert child.isolation_mode == ("worktree" if string_mode else None)
        assert child.base_workdir == git_repo
        assert child.worktree_path is not None
        assert child.retain_worktree is retain_worktree
        assert child.retention_deadline == deadline
        assert child.worktree_path.exists() is retain_worktree
        if retain_worktree:
            if deadline_delta is not None and deadline_delta < 0:
                with pytest.raises(ValueError, match="retained workspace has expired"):
                    subagent_continue(child.agent_id, "must not run after expiry")
            else:
                assert child.continuation_blocker() is None
    branches = subprocess.check_output(
        ["git", "branch", "--format=%(refname:short)", "--list", "subagent-*"],
        cwd=git_repo,
        text=True,
    ).splitlines()
    assert len(branches) == 2
    reported_branches = set()
    for child in children:
        assert child.worktree_path is not None
        for result in (subagent_wait(child.agent_id), subagent_status(child.agent_id)):
            assert result["status"] == "success"
            assert "child output saved" in result["result"]
            if retain_worktree:
                branch = subprocess.check_output(
                    ["git", "branch", "--show-current"],
                    cwd=child.worktree_path,
                    text=True,
                ).strip()
                assert branch.startswith(f"subagent-{child.agent_id}-")
                reported_branches.add(branch)
                continue
            match = re.search(r"git merge (subagent-\S+)", result["result"])
            assert match is not None, result["result"]
            assert match[1].startswith(f"subagent-{child.agent_id}-")
            reported_branches.add(match[1])
        if retain_worktree:
            assert subagent_release(child.agent_id)["status"] == "cleanup_required"
            assert child.worktree_path.exists()
            released = subagent_release(child.agent_id, force=True)
            assert released["status"] == "released"
            assert released["preserved"] in reported_branches
            assert not child.worktree_path.exists()
    assert reported_branches == set(branches)
    for branch in reported_branches:
        assert (
            subprocess.check_output(
                ["git", "show", f"{branch}:child.txt"], cwd=git_repo, text=True
            )
            == "child output\n"
        )


@pytest.mark.parametrize("release_previous", [False, True])
@pytest.mark.parametrize("retain_worktree", [False, True])
@pytest.mark.parametrize("string_mode", [False, True], ids=["isolated", "isolation"])
def test_planner_repeated_ids_execute_new_attempt(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    git_repo: Path,
    string_mode: bool,
    retain_worktree: bool,
    release_previous: bool,
) -> None:
    """A second public planner call executes and can release its own isolated output."""
    from gptme.logmanager import Log
    from gptme.message import Message
    from gptme.tools.subagent.api import (
        subagent_release,
        subagent_status,
        subagent_wait,
    )

    monkeypatch.setenv("GIT_CONFIG_GLOBAL", str(tmp_path / "gitconfig"))
    _patch_subagent_env(monkeypatch, tmp_path)
    workspaces: list[Path] = []

    def write_output(**kwargs: object) -> None:
        workspace = Path(str(kwargs["workspace"]))
        workspaces.append(workspace)
        output = f"attempt {len(workspaces)}"
        (workspace / "output.txt").write_text(output)
        subprocess.run(["git", "add", "output.txt"], cwd=workspace, check=True)
        subprocess.run(["git", "commit", "-qm", output], cwd=workspace, check=True)
        logdir = Path(str(kwargs["logdir"]))
        logdir.mkdir(parents=True, exist_ok=True)
        Log([Message("assistant", f"```complete\n{output}\n```")]).write_jsonl(
            logdir / "conversation.jsonl"
        )

    monkeypatch.setattr(subagent_execution, "_create_subagent_thread", write_output)
    results = []
    for attempt in (1, 2):
        subagent(
            "repeat-planner",
            "write output again",
            mode="planner",
            execution_mode="sequential",
            isolated=None if string_mode else True,
            isolation="worktree" if string_mode else None,
            retain_worktree=retain_worktree,
            workdir=git_repo,
            subtasks=[{"id": "t", "description": "write output"}],
        )
        assert len(workspaces) == attempt
        for result in (
            subagent_wait("repeat-planner-t"),
            subagent_status("repeat-planner-t"),
        ):
            assert result["status"] == "success"
            assert f"attempt {attempt}" in result["result"]
            if not retain_worktree:
                assert "git merge subagent-repeat-planner-t-" in result["result"]
        results.append(result["result"])
        if retain_worktree and (release_previous or attempt == 2):
            assert subagent_release("repeat-planner-t")["status"] == "cleanup_required"
            released = subagent_release("repeat-planner-t", force=True)
            assert released["status"] == "released"
            assert released["preserved"].startswith("subagent-repeat-planner-t-")
            assert not workspaces[-1].exists()
        elif not retain_worktree:
            assert not workspaces[-1].exists()
    if retain_worktree and not release_previous:
        # Releasing the current child must not remove the earlier attempt's output.
        assert workspaces[0].exists()
        subprocess.run(
            ["git", "worktree", "remove", str(workspaces[0])], cwd=git_repo, check=True
        )
    assert results[0] != results[1]
    assert workspaces[0] != workspaces[1]
    assert not (git_repo / "output.txt").exists()


@pytest.mark.slow
@pytest.mark.parametrize("string_mode", [False, True], ids=["isolated", "isolation"])
def test_repeated_planner_subprocess_cancel_reports_branch(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    git_repo: Path,
    string_mode: bool,
) -> None:
    """Cancel the second verify child after its CLI commits real isolated output."""
    import sys
    import time

    from gptme.tools.subagent.api import (
        subagent_cancel,
        subagent_status,
        subagent_wait,
    )

    monkeypatch.setenv("GIT_CONFIG_GLOBAL", str(tmp_path / "gitconfig"))
    _patch_subagent_env(monkeypatch, tmp_path)
    processes: list[subprocess.Popen] = []
    workspaces: list[Path] = []

    def launch(**kwargs: object) -> subprocess.Popen:
        workspace = Path(str(kwargs["workspace"]))
        workspaces.append(workspace)
        # Substitute only the model-driven CLI: registration, monitor, cancellation,
        # worktree cleanup and result reporting all run their production paths.
        script = (
            "from pathlib import Path; import subprocess, time; "
            "Path('output.txt').write_text('saved output'); "
            "subprocess.run(['git', 'add', 'output.txt'], check=True); "
            "subprocess.run(['git', 'commit', '-qm', 'save output'], check=True); "
            "Path('ready').touch(); "
            f"time.sleep({60 if len(workspaces) == 2 else 0})"
        )
        process = subprocess.Popen([sys.executable, "-c", script], cwd=workspace)
        processes.append(process)
        return process

    monkeypatch.setattr(subagent_execution, "_run_subagent_subprocess", launch)
    try:
        for attempt in (1, 2):
            subagent(
                "repeat-verify",
                "verify output",
                mode="planner",
                execution_mode="sequential" if attempt == 1 else "parallel",
                isolated=None if string_mode else True,
                isolation="worktree" if string_mode else None,
                workdir=git_repo,
                subtasks=[{"id": "t", "description": "verify", "role": "verify"}],
            )
        child = subagent_api._find_subagent("repeat-verify-t")
        assert child is not None and child.thread is not None
        assert child.workdir is not None
        deadline = time.monotonic() + 10
        while not (child.workdir / "ready").exists() and time.monotonic() < deadline:
            time.sleep(0.01)
        assert (child.workdir / "ready").exists()
        branch = subprocess.check_output(
            ["git", "branch", "--show-current"], cwd=child.workdir, text=True
        ).strip()
        assert subagent_cancel(child.agent_id).endswith("cancelled.")
        child.thread.join(timeout=10)
        assert not child.thread.is_alive()
        assert not child.workdir.exists()
        for result in (subagent_wait(child.agent_id), subagent_status(child.agent_id)):
            assert result["status"] == "cancelled"
            assert f"git merge {branch}" in result["result"]
        assert (
            subprocess.check_output(
                ["git", "show", f"{branch}:output.txt"], cwd=git_repo, text=True
            )
            == "saved output"
        )
        assert not (git_repo / "output.txt").exists()
    finally:
        for process in processes:
            if process.poll() is None:
                process.kill()
            process.wait(timeout=10)
        with _subagents_lock:
            children = list(_subagents)
        for child in children:
            if child.thread is not None:
                child.thread.join(timeout=10)


@pytest.mark.slow
@pytest.mark.parametrize("role", [None, "verify"], ids=["thread", "subprocess"])
def test_retained_planner_continuation_preserves_effort(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, git_repo: Path, role: str | None
) -> None:
    """A public continuation uses the planner's explicit effort, not the default."""
    import sys
    from typing import BinaryIO

    from gptme.logmanager import Log
    from gptme.message import Message
    from gptme.tools.subagent.api import (
        subagent_continue,
        subagent_release,
        subagent_wait,
    )
    from gptme.tools.subagent.types import SubtaskDef

    monkeypatch.setenv("GIT_CONFIG_GLOBAL", str(tmp_path / "gitconfig"))
    monkeypatch.setenv("GPTME_THINKING_EFFORT", "high")
    _patch_subagent_env(monkeypatch, tmp_path)
    efforts: list[object] = []

    def execute(**kwargs: object) -> None:
        efforts.append(kwargs.get("reasoning_effort"))
        logdir = Path(str(kwargs["logdir"]))
        logdir.mkdir(parents=True, exist_ok=True)
        Log([Message("assistant", "```complete\nfinished\n```")]).write_jsonl(
            logdir / "conversation.jsonl"
        )

    def launch(
        *, writer_lease: BinaryIO | None = None, **kwargs: object
    ) -> subprocess.Popen:
        execute(**kwargs)
        if writer_lease is not None:
            writer_lease.close()
        return subprocess.Popen([sys.executable, "-c", "pass"])

    monkeypatch.setattr(subagent_execution, "_create_subagent_thread", execute)
    monkeypatch.setattr(subagent_execution, "_run_subagent_subprocess", launch)
    task: SubtaskDef = {"id": "t", "description": "produce output"}
    if role:
        task["role"] = "verify"
    subagent(
        "effort-planner",
        "produce output",
        mode="planner",
        execution_mode="sequential",
        isolation="worktree",
        retain_worktree=True,
        reasoning_effort="low",
        workdir=git_repo,
        subtasks=[task],
    )
    assert subagent_wait("effort-planner-t")["status"] == "success"
    subagent_continue("effort-planner-t", "follow up")
    child = subagent_api._find_subagent("effort-planner-t")
    assert child is not None and child.thread is not None
    child.thread.join(timeout=10)
    assert not child.thread.is_alive()
    assert subagent_wait(child.agent_id)["status"] == "success"
    assert subagent_release(child.agent_id)["status"] == "released"
    assert efforts == ["low", "low"]
    assert child.reasoning_effort == "low"


@pytest.mark.parametrize("outcome", ["success", "failure", "timeout"])
def test_planner_reports_non_git_output(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, outcome: str
) -> None:
    """Preserved fallback paths reach wait/status, including cached error outcomes."""
    from gptme.logmanager import Log
    from gptme.message import Message
    from gptme.tools.subagent.api import subagent_status, subagent_wait

    workspace = tmp_path / "not-git"
    workspace.mkdir()
    _patch_subagent_env(monkeypatch, tmp_path)

    def write_output(**kwargs: object) -> None:
        child_workspace = Path(str(kwargs["workspace"]))
        (child_workspace / "output.txt").write_text("recover this work")
        if outcome == "failure":
            raise RuntimeError("executor failed after writing")
        if outcome == "timeout":
            with _subagent_results_lock:
                _subagent_results["fallback-t1"] = ReturnType("timeout", "timed out")
            return
        logdir = Path(str(kwargs["logdir"]))
        logdir.mkdir(parents=True, exist_ok=True)
        Log([Message("assistant", "```complete\nsaved\n```")]).write_jsonl(
            logdir / "conversation.jsonl"
        )

    monkeypatch.setattr(subagent_execution, "_create_subagent_thread", write_output)
    subagent(
        "fallback",
        "preserve output",
        mode="planner",
        subtasks=[{"id": "t1", "description": "write output"}],
        isolated=True,
        workdir=workspace,
    )
    child = next(s for s in _subagents if s.agent_id == "fallback-t1")
    assert child.worktree_path is not None
    for result in (subagent_wait(child.agent_id), subagent_status(child.agent_id)):
        assert result["status"] == outcome
        assert f"isolated workspace {str(child.worktree_path)!r}" in result["result"]
        assert {
            "success": "saved",
            "failure": "executor failed",
            "timeout": "timed out",
        }[outcome] in result["result"]
    assert (child.worktree_path / "output.txt").read_text() == "recover this work"
    assert not (workspace / "output.txt").exists()


# ---------------------------------------------------------------------------
# isolation="worktree" parameter validation
# ---------------------------------------------------------------------------


def test_isolation_worktree_enables_isolated_flag(monkeypatch, tmp_path, git_repo):
    """isolation='worktree' sets isolated=True and isolation_mode='worktree'."""
    git_worktree = importlib.import_module("gptme.util.git_worktree")
    created: list[Path] = []

    monkeypatch.setattr(git_worktree, "get_git_root", lambda _: git_repo)

    def _mock_create_worktree(repo_path, branch_name=None, worktree_base=None):
        created.append(branch_name)
        return tmp_path / "wts" / (branch_name or "wt")

    monkeypatch.setattr(git_worktree, "create_worktree", _mock_create_worktree)
    monkeypatch.setattr(subagent_execution, "_cleanup_isolation", lambda sa: None)
    _patch_subagent_env(monkeypatch, tmp_path)

    subagent("iso-test", "do something", isolation="worktree", workdir=git_repo)
    _wait_for_agent("iso-test")

    with _subagents_lock:
        sa = next((s for s in _subagents if s.agent_id == "iso-test"), None)

    assert sa is not None
    assert sa.isolated is True, "isolated must be True when isolation='worktree'"
    assert sa.isolation_mode == "worktree", "isolation_mode must be 'worktree'"
    assert created, "create_worktree should have been called"


def test_isolation_unknown_value_raises():
    """isolation with an unsupported string raises ValueError immediately."""
    with pytest.raises(ValueError, match="Unknown isolation mode"):
        subagent("bad-iso", "task", isolation="container")  # type: ignore[arg-type]


def test_isolation_none_does_not_create_worktree(monkeypatch, tmp_path):
    """Default (no isolation) never calls create_worktree."""
    git_worktree = importlib.import_module("gptme.util.git_worktree")
    create_calls: list = []

    def _noop_create_worktree(*a, **kw):
        create_calls.append(1)
        return tmp_path

    monkeypatch.setattr(git_worktree, "create_worktree", _noop_create_worktree)
    monkeypatch.setattr(subagent_execution, "_cleanup_isolation", lambda sa: None)
    _patch_subagent_env(monkeypatch, tmp_path)

    subagent("no-iso", "do something")
    _wait_for_agent("no-iso")

    assert not create_calls, "No worktree should be created without isolation parameter"


# ---------------------------------------------------------------------------
# subagent_parallel isolation="worktree" fan-out
# ---------------------------------------------------------------------------


def test_subagent_parallel_isolation_worktree_creates_per_agent_worktree(
    monkeypatch, tmp_path, git_repo
):
    """subagent_parallel(isolation='worktree') gives each agent its own worktree."""
    git_worktree = importlib.import_module("gptme.util.git_worktree")
    created: list[str] = []

    def fake_create(repo_path, branch_name=None, worktree_base=None):
        created.append(branch_name or "unnamed")
        wt = tmp_path / "wts" / (branch_name or "unnamed")
        wt.mkdir(parents=True, exist_ok=True)
        return wt

    monkeypatch.setattr(git_worktree, "get_git_root", lambda _: git_repo)
    monkeypatch.setattr(git_worktree, "create_worktree", fake_create)
    monkeypatch.setattr(subagent_execution, "_cleanup_isolation", lambda sa: None)
    _patch_subagent_env(monkeypatch, tmp_path)

    # Patch subagent_wait so the parallel call doesn't block waiting for real work
    monkeypatch.setattr(
        "gptme.tools.subagent.batch.subagent_wait",
        lambda agent_id, **kw: {"status": "success", "result": "done"},
    )

    tasks = [("agent-x", "task x"), ("agent-y", "task y")]
    subagent_parallel(tasks, isolation="worktree", workdir=git_repo)
    # The mocked wait above returns before the real workers finish persisting.
    for agent_id, _ in tasks:
        _wait_for_agent(agent_id)

    assert len(created) == len(tasks), (
        f"Expected {len(tasks)} worktrees created, got {len(created)}"
    )
    # Branch names should be distinct
    assert len(set(created)) == len(tasks), (
        "Each agent should get a distinct worktree branch"
    )


# ---------------------------------------------------------------------------
# Automatic cleanup contract
# ---------------------------------------------------------------------------


def test_cleanup_called_after_thread_completes(monkeypatch, tmp_path, git_repo):
    """_cleanup_isolation is called when the thread finishes normally."""
    git_worktree = importlib.import_module("gptme.util.git_worktree")
    cleanup_calls: list[str] = []

    monkeypatch.setattr(git_worktree, "get_git_root", lambda _: git_repo)
    monkeypatch.setattr(
        git_worktree,
        "create_worktree",
        lambda repo, branch_name=None, worktree_base=None: (
            tmp_path / "wts" / (branch_name or "wt")
        ),
    )

    def recording_cleanup(sa):
        cleanup_calls.append(sa.agent_id)

    monkeypatch.setattr(subagent_execution, "_cleanup_isolation", recording_cleanup)
    _patch_subagent_env(monkeypatch, tmp_path)

    subagent("cleanup-agent", "do something", isolation="worktree", workdir=git_repo)
    _wait_for_agent("cleanup-agent")

    assert "cleanup-agent" in cleanup_calls, (
        "_cleanup_isolation was not called after subagent thread completed"
    )


def test_cleanup_called_when_thread_raises(monkeypatch, tmp_path, git_repo):
    """_cleanup_isolation is called even when the subagent thread raises an exception."""
    git_worktree = importlib.import_module("gptme.util.git_worktree")
    cleanup_calls: list[str] = []

    monkeypatch.setattr(git_worktree, "get_git_root", lambda _: git_repo)
    monkeypatch.setattr(
        git_worktree,
        "create_worktree",
        lambda repo, branch_name=None, worktree_base=None: (
            tmp_path / "wts" / (branch_name or "wt")
        ),
    )
    monkeypatch.setattr(
        subagent_execution,
        "_create_subagent_thread",
        lambda **kw: (_ for _ in ()).throw(RuntimeError("simulated subagent failure")),
    )
    monkeypatch.setattr(subagent_api, "notify_completion", lambda *a, **kw: None)

    cli_main = importlib.import_module("gptme.cli.main")
    llm_models = importlib.import_module("gptme.llm.models")
    monkeypatch.setattr(cli_main, "get_logdir", lambda name: tmp_path / name)
    monkeypatch.setattr(llm_models, "get_default_model", lambda: None)

    def recording_cleanup(sa):
        cleanup_calls.append(sa.agent_id)

    monkeypatch.setattr(subagent_execution, "_cleanup_isolation", recording_cleanup)

    subagent("exc-agent", "will fail", isolation="worktree", workdir=git_repo)
    _wait_for_agent("exc-agent")

    assert "exc-agent" in cleanup_calls, (
        "_cleanup_isolation was not called after subagent thread raised"
    )


# ---------------------------------------------------------------------------
# Smart cleanup — branch preserved vs deleted based on changes
# ---------------------------------------------------------------------------


def _make_repo(tmp_path: Path, name: str) -> Path:
    """Create a minimal git repo with one commit."""
    repo = tmp_path / name
    repo.mkdir()
    for cmd in [
        ["git", "init"],
        ["git", "config", "user.email", "t@t.com"],
        ["git", "config", "user.name", "T"],
        ["git", "checkout", "-b", "main"],
    ]:
        subprocess.run(cmd, cwd=repo, capture_output=True, check=True)
    (repo / "README.md").write_text("init\n")
    subprocess.run(["git", "add", "."], cwd=repo, capture_output=True, check=True)
    subprocess.run(
        ["git", "commit", "--no-verify", "-m", "init"],
        cwd=repo,
        capture_output=True,
        check=True,
    )
    return repo


def test_smart_cleanup_preserves_branch_when_worktree_has_changes(tmp_path):
    """isolation_mode='worktree': branch kept (and returned) when worktree has changes."""
    from gptme.tools.subagent.types import Subagent
    from gptme.util.git_worktree import create_worktree

    repo = _make_repo(tmp_path, "repo-dirty")
    wt = create_worktree(
        repo, branch_name="dirty-agent-wt", worktree_base=tmp_path / "wts"
    )

    # Dirty the worktree (uncommitted change)
    (wt / "output.txt").write_text("agent result\n")

    sa = Subagent(
        agent_id="dirty-agent",
        prompt="task",
        thread=None,
        logdir=tmp_path / "log",
        model=None,
        isolated=True,
        isolation_mode="worktree",
        worktree_path=wt,
        repo_path=repo,
    )

    preserved = subagent_execution._cleanup_isolation(sa)

    assert not wt.exists(), "Working tree directory should be removed"
    assert preserved == "dirty-agent-wt", (
        "Branch name should be returned when changes exist"
    )

    result = subprocess.run(
        ["git", "branch", "--list", "dirty-agent-wt"],
        cwd=repo,
        capture_output=True,
        text=True,
        check=False,
    )
    assert "dirty-agent-wt" in result.stdout, "Branch should still exist in the repo"

    # Cleanup the preserved branch
    subprocess.run(
        ["git", "branch", "-D", "dirty-agent-wt"],
        cwd=repo,
        capture_output=True,
        check=False,
    )


def test_smart_cleanup_removes_branch_when_worktree_is_clean(tmp_path):
    """isolation_mode='worktree': branch and directory removed when worktree is unchanged."""
    from gptme.tools.subagent.types import Subagent
    from gptme.util.git_worktree import create_worktree

    repo = _make_repo(tmp_path, "repo-clean")
    wt = create_worktree(
        repo, branch_name="clean-agent-wt", worktree_base=tmp_path / "wts"
    )

    sa = Subagent(
        agent_id="clean-agent",
        prompt="task",
        thread=None,
        logdir=tmp_path / "log",
        model=None,
        isolated=True,
        isolation_mode="worktree",
        worktree_path=wt,
        repo_path=repo,
    )

    preserved = subagent_execution._cleanup_isolation(sa)

    assert not wt.exists(), "Working tree directory should be removed"
    assert preserved is None, "No branch should be preserved when worktree is clean"

    result = subprocess.run(
        ["git", "branch", "--list", "clean-agent-wt"],
        cwd=repo,
        capture_output=True,
        text=True,
        check=False,
    )
    assert "clean-agent-wt" not in result.stdout, (
        "Branch should be deleted (no changes)"
    )


def test_legacy_isolated_bool_uses_smart_cleanup(tmp_path):
    """isolated=True without isolation_mode uses smart cleanup: dir removed, branch preserved if changed."""
    from gptme.tools.subagent.types import Subagent
    from gptme.util.git_worktree import create_worktree

    repo = _make_repo(tmp_path, "repo-legacy")
    wt = create_worktree(repo, branch_name="legacy-wt", worktree_base=tmp_path / "wts")

    # Make the worktree dirty (uncommitted changes)
    (wt / "file.txt").write_text("changed\n")

    sa = Subagent(
        agent_id="legacy-agent",
        prompt="task",
        thread=None,
        logdir=tmp_path / "log",
        model=None,
        isolated=True,
        isolation_mode=None,  # legacy: no string mode — smart cleanup applies (dir removed, branch kept if changed)
        worktree_path=wt,
        repo_path=repo,
    )

    preserved = subagent_execution._cleanup_isolation(sa)

    # Directory is always removed regardless of changes.
    assert not wt.exists(), "Working tree directory should be removed"
    # Branch is preserved when there are local changes so the orchestrator can recover the work.
    assert preserved == "legacy-wt", (
        "Legacy isolated=True now uses smart cleanup: branch preserved if changed"
    )

    result = subprocess.run(
        ["git", "branch", "--list", "legacy-wt"],
        cwd=repo,
        capture_output=True,
        text=True,
        check=False,
    )
    assert "legacy-wt" in result.stdout, (
        "Branch should be retained when worktree had local changes"
    )


# ---------------------------------------------------------------------------
# Isolation guarantee: concurrent agents don't clobber each other
# ---------------------------------------------------------------------------


def test_concurrent_worktrees_are_isolated(tmp_path):
    """Files written by agent A are not visible in agent B's worktree."""
    from gptme.util.git_worktree import cleanup_worktree, create_worktree

    repo = _make_repo(tmp_path, "repo-concurrent")
    base = tmp_path / "wts"

    wt_a = create_worktree(repo, branch_name="agent-a", worktree_base=base)
    wt_b = create_worktree(repo, branch_name="agent-b", worktree_base=base)

    try:
        (wt_a / "a_output.txt").write_text("from A\n")
        (wt_b / "b_output.txt").write_text("from B\n")

        assert not (wt_a / "b_output.txt").exists(), "A should not see B's file"
        assert not (wt_b / "a_output.txt").exists(), "B should not see A's file"
        assert not (repo / "a_output.txt").exists(), "Main repo unaffected by A"
        assert not (repo / "b_output.txt").exists(), "Main repo unaffected by B"
    finally:
        cleanup_worktree(wt_a, repo)
        cleanup_worktree(wt_b, repo)


# ---------------------------------------------------------------------------
# Preserved branch must reach the caller even when the normal completion
# path loses a caching race, or never caches at all before cleanup runs.
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("registry", ["single", "reused", "superseded"])
def test_subprocess_monitor_patches_branch_when_result_already_cached(
    tmp_path, registry
):
    """Subprocess mode: a preserved branch is patched onto a result that a
    timeout/cancel watchdog already cached before cleanup completed.

    Regression test for a Greptile P1 finding: previously the subprocess
    monitor discarded ``preserved_branch`` when ``set_subagent_result_if_absent``
    lost the race, unlike the thread-mode fallback.
    """
    from dataclasses import replace
    from unittest.mock import MagicMock

    from gptme.tools.subagent.types import Subagent

    repo = _make_repo(tmp_path, "repo-subprocess-race")
    from gptme.util.git_worktree import create_worktree

    wt = create_worktree(
        repo, branch_name="subprocess-race-wt", worktree_base=tmp_path / "wts"
    )
    (wt / "output.txt").write_text("agent result\n")  # dirty the worktree

    mock_proc = MagicMock()
    mock_proc.wait.return_value = 0
    mock_proc.returncode = 0

    sa = Subagent(
        agent_id="subprocess-race",
        prompt="task",
        thread=None,
        logdir=tmp_path / "log",
        model=None,
        process=mock_proc,
        execution_mode="subprocess",
        isolated=True,
        isolation_mode="worktree",
        worktree_path=wt,
        repo_path=repo,
    )
    with _subagents_lock:
        if registry == "reused":
            _subagents.append(replace(sa))
        _subagents.append(sa)
        if registry == "superseded":
            _subagents.append(replace(sa))

    # Simulate the timeout/cancel watchdog winning the cache race before
    # _monitor_subprocess reaches its own set_subagent_result_if_absent call.
    with _subagent_results_lock:
        _subagent_results["subprocess-race"] = ReturnType(
            "timeout", "Auto-cancelled after 5s (max_time exceeded)"
        )

    subagent_execution._monitor_subprocess(sa)

    assert not wt.exists(), "Worktree directory should still be cleaned up"
    with _subagent_results_lock:
        result = _subagent_results["subprocess-race"]
    assert result.status == "timeout", "Cached status should be left untouched"
    assert result.result is not None
    if registry == "superseded":
        assert result.result == "Auto-cancelled after 5s (max_time exceeded)"
    else:
        assert "Changes preserved on branch" in result.result, (
            "Preserved branch must be patched onto the already-cached result"
        )
        assert "subprocess-race-wt" in result.result


def test_acp_cleanup_patches_branch_onto_cached_result(tmp_path, monkeypatch):
    """ACP mode: a preserved worktree branch is patched onto the cached result.

    Regression test for a Greptile P1 finding: the ACP path runs
    ``_cleanup_isolation()`` from a ``finally`` block after the result has
    already been cached, and previously discarded the returned branch name.
    """
    import gptme.acp.client as acp_client

    cli_main = importlib.import_module("gptme.cli.main")
    logdir = tmp_path / "subagent-acp-branch"
    monkeypatch.setattr(cli_main, "get_logdir", lambda name: logdir)

    repo = _make_repo(tmp_path, "repo-acp-branch")

    class FakeRunResult:
        stop_reason = "end_turn"

    class FakeAcpClient:
        def __init__(self, *args, on_update=None, **kwargs):
            self.on_update = on_update

        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc, tb):
            return None

        async def new_session(self, cwd):
            self.cwd = cwd
            return "session-1"

        async def prompt(self, session_id, message):
            # Simulate the agent leaving uncommitted work in its worktree.
            (Path(self.cwd) / "output.txt").write_text("acp agent result\n")
            return FakeRunResult()

    monkeypatch.setattr(acp_client, "GptmeAcpClient", FakeAcpClient)

    subagent_api.subagent(
        "acp-branch",
        "test prompt",
        use_acp=True,
        isolation="worktree",
        workdir=str(repo),
    )

    with _subagents_lock:
        sa = next(s for s in _subagents if s.agent_id == "acp-branch")
    assert sa.thread is not None
    sa.thread.join(timeout=5)
    assert not sa.thread.is_alive()

    with _subagent_results_lock:
        result = _subagent_results["acp-branch"]
    assert result.status == "success"
    assert result.result is not None
    assert "Changes preserved on branch" in result.result, (
        "Preserved branch must be patched onto the ACP result after cleanup"
    )
    assert "subagent-acp-branch-" in result.result
    assert sa.worktree_path is not None
    assert not sa.worktree_path.exists(), "Worktree directory should be cleaned up"


def test_update_subagent_result_with_branch_skips_structured_results():
    """update_subagent_result_with_branch() must not corrupt a JSON result string.

    Regression test for a Greptile P1 finding: appending human-readable branch
    text to a cached ``output_schema`` result (a JSON string) would make it
    fail to parse for callers.
    """
    from gptme.tools.subagent.types import update_subagent_result_with_branch

    with _subagent_results_lock:
        _subagent_results["schema-agent"] = ReturnType(
            "success", '{"summary": "done", "score": 5}'
        )

    update_subagent_result_with_branch(
        "schema-agent", "subagent-schema-agent-abc123", has_output_schema=True
    )

    with _subagent_results_lock:
        result = _subagent_results["schema-agent"]
    assert result.result == '{"summary": "done", "score": 5}', (
        "Structured result must be left untouched, not amended with branch text"
    )

    # Without output_schema, the branch is patched in as before.
    update_subagent_result_with_branch(
        "schema-agent", "subagent-schema-agent-abc123", has_output_schema=False
    )
    with _subagent_results_lock:
        result = _subagent_results["schema-agent"]
    assert "Changes preserved on branch" in (result.result or "")


# ---------------------------------------------------------------------------
# Non-git isolation directory preservation (gptme/gptme#4555 slice)
# ---------------------------------------------------------------------------


def _fake_isolated_subagent(path: Path):
    """Minimal stand-in exposing only the fields _cleanup_isolation reads."""
    from types import SimpleNamespace

    return SimpleNamespace(
        agent_id="tempdir-isolation",
        isolated=True,
        worktree_path=path,
        repo_path=None,
        isolation_mode=None,
    )


def test_cleanup_preserves_non_empty_non_git_isolation(tmp_path: Path):
    """Work written into a non-git isolation dir must not be deleted silently.

    ``_run_planner()`` falls back to ``tempfile.mkdtemp()`` when the workspace is
    not a git repo (or ``create_worktree`` fails) and builds the Subagent without
    ``isolation_mode``, so cleanup used to remove the directory outright — taking
    the child's output with it and telling the caller nothing.
    """
    isolated = tmp_path / "isolation"
    isolated.mkdir()
    artifact = isolated / "result.md"
    artifact.write_text("unpublished work\n", encoding="utf-8")

    preserved = subagent_execution._cleanup_isolation(_fake_isolated_subagent(isolated))

    assert preserved == str(isolated), "cleanup must report the preserved path"
    assert artifact.exists(), "child output must survive cleanup"
    assert artifact.read_text() == "unpublished work\n"


def test_cleanup_removes_empty_non_git_isolation(tmp_path: Path):
    """An empty non-git isolation dir is still cleaned up (no directory leak)."""
    isolated = tmp_path / "isolation"
    isolated.mkdir()

    preserved = subagent_execution._cleanup_isolation(_fake_isolated_subagent(isolated))

    assert preserved is None
    assert not isolated.exists()


def test_preserved_notice_distinguishes_path_from_branch():
    """A preserved path must not be rendered as a branch to merge."""
    from gptme.tools.subagent.types import preserved_notice

    path_notice = preserved_notice("/tmp/subagent-x-123")
    assert "isolated workspace" in path_notice
    assert "git merge" not in path_notice

    branch_notice = preserved_notice("subagent-x-abc123")
    assert "Changes preserved on branch" in branch_notice
    assert "git merge subagent-x-abc123" in branch_notice


def test_worktree_creation_failure_preserves_fallback_output(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, git_repo: Path
) -> None:
    """A failed worktree launch must treat the fallback as a non-git directory."""
    git_worktree = importlib.import_module("gptme.util.git_worktree")
    _patch_subagent_env(monkeypatch, tmp_path)
    fallback = tmp_path / "fallback"
    fallback.mkdir()
    monkeypatch.setattr("tempfile.mkdtemp", lambda **kw: str(fallback))
    monkeypatch.setattr(git_worktree, "get_git_root", lambda _: git_repo)

    def fail_worktree(*args: object, **kwargs: object) -> Path:
        raise RuntimeError("worktree unavailable")

    def write_output(**kwargs: object) -> None:
        (fallback / "result.txt").write_text("saved work\n")

    monkeypatch.setattr(git_worktree, "create_worktree", fail_worktree)
    monkeypatch.setattr(subagent_execution, "_create_subagent_thread", write_output)

    subagent("fallback-output", "write output", isolation="worktree", workdir=git_repo)
    _wait_for_agent("fallback-output")

    assert (fallback / "result.txt").read_text() == "saved work\n"
    with _subagent_results_lock:
        result = _subagent_results["fallback-output"]
    assert str(fallback) in (result.result or "")
    assert "git merge" not in (result.result or "")


@pytest.mark.parametrize("cancel_wins", [False, True])
def test_thread_failure_reports_preserved_workspace(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, cancel_wins: bool
) -> None:
    """Execution failure must report saved work, even after a cancellation race."""
    git_worktree = importlib.import_module("gptme.util.git_worktree")
    _patch_subagent_env(monkeypatch, tmp_path)
    isolated = tmp_path / "isolated"
    isolated.mkdir()
    monkeypatch.setattr("tempfile.mkdtemp", lambda **kw: str(isolated))
    monkeypatch.setattr(git_worktree, "get_git_root", lambda _: None)

    def write_then_fail(**kwargs: object) -> None:
        (isolated / "result.txt").write_text("partial work\n")
        if cancel_wins:
            with _subagent_results_lock:
                _subagent_results["failure-output"] = ReturnType(
                    "timeout", "Cancelled after deadline"
                )
        raise RuntimeError("model request failed")

    monkeypatch.setattr(subagent_execution, "_create_subagent_thread", write_then_fail)
    subagent("failure-output", "write output", isolated=True, workdir=tmp_path)
    _wait_for_agent("failure-output")

    assert (isolated / "result.txt").read_text() == "partial work\n"
    with _subagent_results_lock:
        result = _subagent_results["failure-output"]
    assert result.status == ("timeout" if cancel_wins else "failure")
    assert str(isolated) in (result.result or "")
    assert ("Cancelled after deadline" if cancel_wins else "model request failed") in (
        result.result or ""
    )


@pytest.fixture
def unfinished(tmp_path, git_repo, monkeypatch):
    """An isolated subagent that edited files and committed none of them."""
    from gptme.util.git_worktree import create_worktree

    monkeypatch.setenv("GIT_CONFIG_GLOBAL", str(tmp_path / "gitconfig"))
    worktree = create_worktree(
        git_repo, branch_name="sub-1", worktree_base=tmp_path / "wts"
    )
    (worktree / "README.md").write_text("# Edited\n")
    (worktree / "new.py").write_text("x = 1\n")
    hooks = git_repo / ".git" / "hooks"
    hooks.mkdir(exist_ok=True)
    (hooks / "pre-commit").write_text("#!/bin/sh\nexit 1\n")
    (hooks / "pre-commit").chmod(0o755)
    return Subagent(
        agent_id="a",
        prompt="test",
        thread=None,
        logdir=tmp_path / "log",
        model=None,
        isolated=True,
        worktree_path=worktree,
        repo_path=git_repo,
    )


def _git(cwd: Path, *args: str) -> str:
    return subprocess.run(
        ["git", *args], cwd=cwd, capture_output=True, text=True, check=True
    ).stdout


def test_uncommitted_work_is_on_the_branch_the_notice_names(unfinished, git_repo):
    """The folder was deleted with the work, and the notice said it was preserved."""
    branch = subagent_execution._cleanup_isolation(unfinished)
    assert branch == "sub-1"
    assert not unfinished.worktree_path.exists()

    _git(git_repo, "merge", "--ff-only", branch)
    assert (git_repo / "new.py").read_text() == "x = 1\n"
    assert (git_repo / "README.md").read_text() == "# Edited\n"


@pytest.mark.parametrize("change", ["modified", "added", "deleted", "staged only"])
def test_cleanup_preserves_index_before_working_tree(
    unfinished: Subagent, git_repo: Path, change: str
) -> None:
    """Both versions survive cleanup, including an addition or deletion in the index."""
    worktree = unfinished.worktree_path
    assert worktree is not None
    if change == "added":
        path = worktree / "new.py"
    else:
        path = worktree / "README.md"
    if change == "deleted":
        path.unlink()
        _git(worktree, "add", "--", path.name)
    else:
        path.write_text("staged version\n")
        _git(worktree, "add", "--", path.name)
    staged_tree = _git(worktree, "write-tree").strip()
    initial_head = _git(worktree, "rev-parse", "HEAD").strip()
    if change == "staged only":
        # No second commit should be needed when everything is already staged.
        _git(worktree, "add", "-A")
        staged_tree = _git(worktree, "write-tree").strip()
    else:
        path.write_text("working-tree version\n")

    branch = subagent_execution._cleanup_isolation(unfinished)
    assert branch == "sub-1"
    assert not worktree.exists()
    saved_trees = _git(
        git_repo, "log", "--format=%T", f"{initial_head}..{branch}"
    ).splitlines()
    assert staged_tree in saved_trees
    assert len(saved_trees) == (1 if change == "staged only" else 2)
    _git(git_repo, "merge", "--ff-only", branch)
    assert (git_repo / path.name).read_text() == (
        "staged version\n" if change == "staged only" else "working-tree version\n"
    )


@pytest.mark.parametrize(
    "also_new", [False, True], ids=["removed only", "and a new file"]
)
def test_staged_removal_is_not_added_again(
    tmp_path: Path,
    git_repo: Path,
    monkeypatch: pytest.MonkeyPatch,
    also_new: bool,
) -> None:
    """``git rm`` is saved, then cleanup must not ``git add`` that path again.

    The staged commit removes the path from the index. Adding the same
    pathspec afterwards fails, so cleanup used to keep the folder even though
    the deletion was already on the branch.
    """
    from gptme.util.git_worktree import create_worktree

    monkeypatch.setenv("GIT_CONFIG_GLOBAL", str(tmp_path / "gitconfig"))
    worktree = create_worktree(
        git_repo, branch_name="sub-1", worktree_base=tmp_path / "wts"
    )
    _git(worktree, "rm", "README.md")
    if also_new:
        (worktree / "new.py").write_text("x = 1\n")
    agent = Subagent(
        agent_id="a",
        prompt="test",
        thread=None,
        logdir=tmp_path / "log",
        model=None,
        isolated=True,
        worktree_path=worktree,
        repo_path=git_repo,
    )

    assert subagent_execution._cleanup_isolation(agent) == "sub-1"
    assert not worktree.exists()
    saved = set(_git(git_repo, "ls-tree", "-r", "--name-only", "sub-1").split())
    assert "README.md" not in saved
    assert ("new.py" in saved) is also_new


@pytest.mark.parametrize(
    "why",
    ["other branch", "detached", "no identity", "filter", "conflict", "repository"],
)
def test_work_that_cannot_be_committed_keeps_the_folder(
    unfinished, monkeypatch, tmp_path, why
):
    worktree = unfinished.worktree_path
    ran = tmp_path / "filter-ran"
    if why == "other branch":
        _git(worktree, "switch", "-q", "-c", "elsewhere")
    elif why == "detached":
        _git(worktree, "checkout", "-q", "--detach")
    elif why == "conflict":
        no_hooks = ("-c", "core.hooksPath=/dev/null")
        _git(worktree, *no_hooks, "commit", "-q", "-m", "mine", "README.md")
        git_repo = unfinished.repo_path
        (git_repo / "README.md").write_text("other\n")
        _git(git_repo, *no_hooks, "commit", "-q", "-m", "theirs", "README.md")
        with pytest.raises(subprocess.CalledProcessError):
            _git(worktree, "merge", "main")
    elif why == "repository":
        _git(worktree, "clone", "-q", str(unfinished.repo_path), "vendor")
    elif why == "filter":
        (worktree / ".gitattributes").write_text("*.py filter=x\n")
        _git(worktree, "config", "filter.x.clean", f"touch '{ran.as_posix()}'; cat")
    else:
        for name in ("GIT_AUTHOR_NAME", "GIT_COMMITTER_NAME"):
            monkeypatch.setenv(name, "")

    assert subagent_execution._cleanup_isolation(unfinished) == str(worktree)
    assert (worktree / "new.py").read_text() == "x = 1\n"
    assert not ran.exists()
    saved = _git(worktree, "ls-tree", "-r", "--name-only", "sub-1")
    assert "new.py" not in saved  # no half-finished commit either


def test_forced_release_still_discards_uncommitted_work(unfinished, git_repo):
    subagent_execution._cleanup_isolation_forced(unfinished)
    assert not unfinished.worktree_path.exists()
    assert "new.py" not in _git(git_repo, "ls-tree", "-r", "--name-only", "sub-1")


@pytest.mark.parametrize("operation", ["merge", "cherry-pick", "revert"])
def test_cleanup_leaves_an_unfinished_operation_unfinished(
    unfinished: Subagent, git_repo: Path, operation: str
) -> None:
    """A conflict-free `--no-commit` operation was completed by cleanup (#8237)."""
    from gptme.tools.subagent.types import preserved_notice

    worktree = unfinished.worktree_path
    assert worktree is not None
    no_hooks = ("-c", "core.hooksPath=/dev/null")
    (git_repo / "other.txt").write_text("other\n")
    _git(git_repo, "add", "other.txt")
    _git(git_repo, *no_hooks, "commit", "-q", "-m", "theirs")
    if operation == "merge":
        _git(worktree, "merge", "--no-ff", "--no-commit", "main")
        waiting = "MERGE_HEAD"
    elif operation == "cherry-pick":
        # A clean `--no-commit` pick leaves nothing in progress; a resolved
        # conflict does.
        (worktree / "other.txt").write_text("mine\n")
        _git(worktree, "add", "other.txt")
        _git(worktree, *no_hooks, "commit", "-q", "-m", "mine", "other.txt")
        with pytest.raises(subprocess.CalledProcessError):
            _git(worktree, "cherry-pick", "main")
        (worktree / "other.txt").write_text("resolved\n")
        _git(worktree, "add", "other.txt")
        waiting = "CHERRY_PICK_HEAD"
    else:
        _git(worktree, "cherry-pick", "main")
        _git(worktree, "revert", "--no-commit", "HEAD")
        waiting = "REVERT_HEAD"
    head = _git(worktree, "rev-parse", "HEAD")

    kept = subagent_execution._cleanup_isolation(unfinished)

    assert kept == str(worktree)
    _git(worktree, "rev-parse", "--verify", "--quiet", waiting)
    assert _git(worktree, "rev-parse", "HEAD") == head  # nothing was committed
    assert (worktree / "new.py").read_text() == "x = 1\n"
    notice = preserved_notice(kept)
    assert f"A {operation} is still in progress there" in notice
    assert f"git {operation} --abort" in notice


@pytest.mark.parametrize("operation", ["merge", "cherry-pick", "rebase"])
def test_cleanup_keeps_clean_unfinished_operation(
    tmp_path: Path, git_repo: Path, monkeypatch: pytest.MonkeyPatch, operation: str
) -> None:
    """A clean index does not mean an operation's state can be discarded."""
    from gptme.tools.subagent.types import preserved_notice
    from gptme.util.git_worktree import create_worktree, has_uncommitted_changes

    monkeypatch.setenv("GIT_CONFIG_GLOBAL", str(tmp_path / "gitconfig"))
    worktree = create_worktree(
        git_repo, branch_name="sub-1", worktree_base=tmp_path / "wts"
    )
    (git_repo / "other.txt").write_text("theirs\n")
    _git(git_repo, "add", "other.txt")
    _git(git_repo, "commit", "-qm", "theirs")
    if operation == "merge":
        _git(worktree, "merge", "-s", "ours", "--no-commit", "main")
        waiting = "MERGE_HEAD"
    else:
        (worktree / "other.txt").write_text("mine\n")
        _git(worktree, "add", "other.txt")
        _git(worktree, "commit", "-qm", "mine")
        if operation == "cherry-pick":
            with pytest.raises(subprocess.CalledProcessError):
                _git(worktree, "cherry-pick", "main")
            # Resolve the add/add conflict to the version already in HEAD.
            _git(worktree, "checkout", "--ours", "other.txt")
            _git(worktree, "add", "other.txt")
            waiting = "CHERRY_PICK_HEAD"
        else:
            # A real interactive rebase stops at edit with detached HEAD and
            # an empty porcelain status, even after rewriting the commit.
            _git(git_repo, "checkout", "-qb", "unrelated", "main~1")
            (git_repo / "base.txt").write_text("new base\n")
            _git(git_repo, "add", "base.txt")
            _git(git_repo, "commit", "-qm", "new base")
            editor = tmp_path / "edit-todo.py"
            editor.write_text(
                "import pathlib, sys\n"
                "p = pathlib.Path(sys.argv[1])\n"
                "p.write_text(p.read_text().replace('pick ', 'edit ', 1))\n"
            )
            monkeypatch.setenv("GIT_SEQUENCE_EDITOR", f'"{sys.executable}" "{editor}"')
            _git(worktree, "rebase", "-i", "unrelated")
            assert _git(worktree, "rev-parse", "HEAD") != _git(
                worktree, "rev-parse", "sub-1"
            )
            waiting = "rebase-merge"
    assert not has_uncommitted_changes(worktree)
    admin = Path(_git(worktree, "rev-parse", "--absolute-git-dir").strip())
    assert (admin / waiting).exists()
    head = _git(worktree, "rev-parse", "HEAD")
    branch_head = _git(worktree, "rev-parse", "sub-1")
    agent = Subagent(
        agent_id="clean-operation",
        prompt="test",
        thread=None,
        logdir=tmp_path / "log",
        model=None,
        isolated=True,
        isolation_mode="worktree",
        worktree_path=worktree,
        repo_path=git_repo,
    )

    kept = subagent_execution._cleanup_isolation(agent)

    assert kept == str(worktree)
    assert worktree.exists()
    assert (admin / waiting).exists()
    assert _git(worktree, "rev-parse", "HEAD") == head
    assert _git(worktree, "rev-parse", "sub-1") == branch_head
    assert not has_uncommitted_changes(worktree)
    notice = preserved_notice(kept)
    assert f"A {operation} is still in progress there" in notice
    assert f"git {operation} --abort" in notice


@pytest.mark.slow
@pytest.mark.parametrize(
    ("subject", "contents"),
    [
        ("Staged work of a subagent, saved by gptme", "staged files"),
        ("Uncommitted work of a subagent, saved by gptme", "working files"),
    ],
)
def test_notice_attributes_rebased_save_to_retained_head(
    tmp_path: Path,
    git_repo: Path,
    monkeypatch: pytest.MonkeyPatch,
    subject: str,
    contents: str,
) -> None:
    """An edit-stop rewrites the save commit without moving the owned branch."""
    from gptme.tools.subagent.types import preserved_notice
    from gptme.util.git_worktree import create_worktree

    monkeypatch.setenv("GIT_CONFIG_GLOBAL", str(tmp_path / "gitconfig"))
    worktree = create_worktree(
        git_repo, branch_name="sub-1", worktree_base=tmp_path / "wts"
    )
    (worktree / "saved.txt").write_text("saved work\n")
    _git(worktree, "add", "saved.txt")
    _git(worktree, "commit", "-qm", subject)
    branch_head = _git(worktree, "rev-parse", "sub-1")
    (git_repo / "base.txt").write_text("new base\n")
    _git(git_repo, "add", "base.txt")
    _git(git_repo, "commit", "-qm", "new base")
    editor = tmp_path / "edit-todo.py"
    editor.write_text(
        "import pathlib, sys\n"
        "p = pathlib.Path(sys.argv[1])\n"
        "p.write_text(p.read_text().replace('pick ', 'edit ', 1))\n"
    )
    monkeypatch.setenv("GIT_SEQUENCE_EDITOR", f'"{sys.executable}" "{editor}"')
    _git(worktree, "rebase", "-i", "main")
    head = _git(worktree, "rev-parse", "HEAD")
    assert head != branch_head
    assert _git(worktree, "status", "--porcelain") == ""
    agent = Subagent(
        agent_id="rebased-save",
        prompt="test",
        thread=None,
        logdir=tmp_path / "log",
        model=None,
        isolated=True,
        isolation_mode="worktree",
        worktree_path=worktree,
        repo_path=git_repo,
    )

    kept = subagent_execution._cleanup_isolation(agent)

    assert kept == str(worktree)
    assert _git(worktree, "rev-parse", "HEAD") == head
    assert _git(worktree, "rev-parse", "sub-1") == branch_head
    notice = preserved_notice(kept)
    sha = _git(worktree, "rev-parse", "--short", "HEAD").strip()
    assert f"retained worktree's HEAD: {sha} ({contents})" in notice
    assert "committed part of the work to branch 'sub-1'" not in notice
    assert "git rebase --continue" in notice
    assert "git rebase --abort" in notice


def test_cleanup_reports_work_when_git_pointer_was_deleted(
    unfinished: Subagent,
) -> None:
    """A child can remove .git without making its edited output disposable."""
    from gptme.tools.subagent.types import preserved_notice

    worktree = unfinished.worktree_path
    assert worktree is not None
    (worktree / ".git").unlink()

    kept = subagent_execution._cleanup_isolation(unfinished)

    assert kept == str(worktree)
    assert (worktree / "README.md").read_text() == "# Edited\n"
    assert (worktree / "new.py").read_text() == "x = 1\n"
    assert "Work preserved in isolated workspace" in preserved_notice(kept)


def test_notice_for_conflicting_recreated_merge_names_enclosing_rebase(
    unfinished: Subagent,
    git_repo: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """--rebase-merges can leave both MERGE_HEAD and rebase-merge present."""
    from gptme.tools.subagent.types import preserved_notice

    monkeypatch.setenv("GIT_CONFIG_GLOBAL", str(tmp_path / "gitconfig"))
    _git(git_repo, "config", "core.hooksPath", str(tmp_path / "no-hooks"))
    worktree = unfinished.worktree_path
    assert worktree is not None
    _git(worktree, "add", "-A")
    _git(worktree, "commit", "-qm", "mine")
    _git(git_repo, "checkout", "-qb", "side")
    (git_repo / "README.md").write_text("# Side\n")
    _git(git_repo, "add", "README.md")
    _git(git_repo, "commit", "-qm", "side")
    with pytest.raises(subprocess.CalledProcessError):
        _git(worktree, "merge", "--no-ff", "side")
    (worktree / "README.md").write_text("# Resolved\n")
    _git(worktree, "add", "README.md")
    _git(worktree, "commit", "-qm", "resolved merge")
    _git(git_repo, "checkout", "-qb", "new-base", "main")
    (git_repo / "base.txt").write_text("new base\n")
    _git(git_repo, "add", "base.txt")
    _git(git_repo, "commit", "-qm", "new base")
    with pytest.raises(subprocess.CalledProcessError):
        _git(worktree, "rebase", "--rebase-merges", "new-base")
    admin = Path(_git(worktree, "rev-parse", "--absolute-git-dir").strip())
    assert (admin / "MERGE_HEAD").exists()
    assert (admin / "rebase-merge").is_dir()
    head = _git(worktree, "rev-parse", "HEAD")

    kept = subagent_execution._cleanup_isolation(unfinished)

    assert kept == str(worktree)
    assert (admin / "MERGE_HEAD").exists()
    assert (admin / "rebase-merge").is_dir()
    assert _git(worktree, "rev-parse", "HEAD") == head
    notice = preserved_notice(kept)
    assert "A rebase is still in progress there" in notice
    assert "git rebase --continue" in notice
    assert "git rebase --abort" in notice
    assert "git merge --abort" not in notice


@pytest.mark.skipif(
    sys.platform == "win32" or os.geteuid() == 0,
    reason="needs a file its owner can't read",
)
def test_notice_names_the_commit_saved_before_saving_failed(
    unfinished: Subagent, git_repo: Path
) -> None:
    """The staged files were on the branch, and the notice didn't say so (#8237)."""
    from gptme.tools.subagent.types import preserved_notice

    worktree = unfinished.worktree_path
    assert worktree is not None
    _git(worktree, "add", "README.md")
    (worktree / "secret.txt").write_text("x\n")
    (worktree / "secret.txt").chmod(0)  # `git add -A` can't read it
    head = _git(worktree, "rev-parse", "HEAD").strip()

    try:
        kept = subagent_execution._cleanup_isolation(unfinished)
    finally:
        (worktree / "secret.txt").chmod(0o644)

    assert kept == str(worktree)
    saved = _git(git_repo, "log", "--format=%h %s", f"{head}..sub-1").splitlines()
    assert len(saved) == 1
    sha, _, subject = saved[0].partition(" ")
    assert subject == "Staged work of a subagent, saved by gptme"
    assert _git(git_repo, "show", "sub-1:README.md") == "# Edited\n"
    assert (worktree / "new.py").read_text() == "x = 1\n"
    notice = preserved_notice(kept)
    assert f"branch 'sub-1': {sha} (staged files)" in notice
    assert "only in this folder" in notice


def test_notice_for_a_plain_folder_says_nothing_about_git(tmp_path: Path) -> None:
    from gptme.tools.subagent.types import preserved_notice

    folder = tmp_path / "plain"
    folder.mkdir()
    assert preserved_notice(str(folder)) == (
        f"\n\nWork preserved in isolated workspace {str(folder)!r}"
    )


@pytest.mark.parametrize(
    ("files", "expected"),
    [
        ({"rebase-apply/applying": ""}, ("am", "git am --continue", "git am --abort")),
        (
            {"sequencer/todo": "revert 1234abc subject\n"},
            ("revert", "git revert --continue", "git revert --abort"),
        ),
        (
            {"sequencer/todo": "pick 1234abc subject\n"},
            ("cherry-pick", "git cherry-pick --continue", "git cherry-pick --abort"),
        ),
    ],
)
def test_unfinished_operation_names_the_command_that_continues_it(
    unfinished: Subagent, files: dict[str, str], expected: tuple[str, str, str]
) -> None:
    from gptme.util.git_worktree import unfinished_operation

    worktree = unfinished.worktree_path
    assert worktree is not None
    admin = Path(_git(worktree, "rev-parse", "--absolute-git-dir").strip())
    for name, content in files.items():
        (admin / name).parent.mkdir(parents=True, exist_ok=True)
        (admin / name).write_text(content)
    assert unfinished_operation(worktree) == expected
    assert subagent_execution._cleanup_isolation(unfinished) == str(worktree)


@pytest.fixture
def lfs_subagent(tmp_path, git_repo, monkeypatch):
    """An isolated subagent in a repository with three git-lfs files."""
    if shutil.which("git-lfs") is None:
        pytest.skip("git-lfs is not installed")
    from gptme.util.git_worktree import create_worktree

    monkeypatch.setenv("GIT_CONFIG_GLOBAL", str(tmp_path / "gitconfig"))
    _git(git_repo, "lfs", "install", "--local")
    _git(git_repo, "lfs", "track", "*.bin")
    for i in range(3):
        (git_repo / f"f{i}.bin").write_bytes(os.urandom(100_000 + i))
    _git(git_repo, "add", "-A")
    _git(git_repo, "commit", "-q", "--no-verify", "-m", "lfs files")
    worktree = create_worktree(
        git_repo, branch_name="sub-1", worktree_base=tmp_path / "wts"
    )
    return Subagent(
        agent_id="a",
        prompt="test",
        thread=None,
        logdir=tmp_path / "log",
        model=None,
        isolated=True,
        worktree_path=worktree,
        repo_path=git_repo,
    )


def _touch_lfs_files(worktree: Path) -> None:
    # A new mtime makes git compare contents, as it does for a file checked out
    # in the same second the index was written, but every time.
    for path in worktree.glob("*.bin"):
        os.utime(path, (path.stat().st_atime, path.stat().st_mtime + 5))


@pytest.mark.parametrize("touched", [False, True], ids=["checked out", "touched"])
def test_unchanged_lfs_files_leave_nothing_behind(
    lfs_subagent: Subagent, git_repo: Path, touched: bool
) -> None:
    """With filters off git reads each real file as a change to its pointer."""
    from gptme.util.git_worktree import has_uncommitted_changes

    worktree = lfs_subagent.worktree_path
    assert worktree is not None
    if touched:
        _touch_lfs_files(worktree)
    assert not has_uncommitted_changes(worktree)

    assert subagent_execution._cleanup_isolation(lfs_subagent) is None
    assert not worktree.exists()
    assert "sub-1" not in _git(git_repo, "branch", "--list")


def test_edits_beside_lfs_files_are_committed_without_them(
    lfs_subagent: Subagent, git_repo: Path
) -> None:
    worktree = lfs_subagent.worktree_path
    assert worktree is not None
    _touch_lfs_files(worktree)
    (worktree / "README.md").write_text("# Edited\n")
    (worktree / "new.py").write_text("x = 1\n")

    assert subagent_execution._cleanup_isolation(lfs_subagent) == "sub-1"
    assert not worktree.exists()
    changed = _git(git_repo, "diff", "--name-only", "main", "sub-1").split()
    assert changed == ["README.md", "new.py"]  # the pointers were not replaced


@pytest.mark.parametrize("change", ["content", "staged", "executable"])
def test_changed_lfs_file_keeps_the_folder(
    lfs_subagent: Subagent, git_repo: Path, change: str
) -> None:
    worktree = lfs_subagent.worktree_path
    assert worktree is not None
    _touch_lfs_files(worktree)
    if change == "executable":
        if sys.platform == "win32":
            pytest.skip("no executable bit")
        (worktree / "f0.bin").chmod(0o755)
    else:
        (worktree / "f0.bin").write_bytes(b"changed")
    if change == "staged":
        _git(worktree, "add", "f0.bin")  # with the filter: a new pointer

    assert subagent_execution._cleanup_isolation(lfs_subagent) == str(worktree)
    if change != "executable":
        assert (worktree / "f0.bin").read_bytes() == b"changed"
    assert _git(git_repo, "rev-parse", "sub-1") == _git(git_repo, "rev-parse", "main")


def _blob(cwd: Path, rev: str) -> bytes:
    return subprocess.run(
        ["git", "show", rev], cwd=cwd, capture_output=True, check=True
    ).stdout


@pytest.mark.parametrize(
    "drop",
    ["untrack", "edit"],
    ids=["git lfs untrack", "edit .gitattributes"],
)
def test_dropping_lfs_keeps_the_file_bytes(
    lfs_subagent: Subagent, git_repo: Path, drop: str
) -> None:
    """Once ``filter=lfs`` is gone, a pointer match is a real change.

    Cleanup runs ``git status`` with filters off, so each git-lfs file looks
    modified. Dropping it as unchanged used to commit only ``.gitattributes``
    and delete the worktree. The branch then stored the pointer with no LFS
    attribute, and a checkout yielded the pointer text.
    """
    worktree = lfs_subagent.worktree_path
    assert worktree is not None
    _touch_lfs_files(worktree)
    raw = {
        name: (worktree / name).read_bytes() for name in ("f0.bin", "f1.bin", "f2.bin")
    }
    if drop == "untrack":
        # The command a subagent runs. It deletes the ``*.bin`` line.
        _git(worktree, "lfs", "untrack", "*.bin")
    else:
        (worktree / ".gitattributes").write_text("# no longer lfs\n")

    assert subagent_execution._cleanup_isolation(lfs_subagent) == "sub-1"
    assert not worktree.exists()
    changed = _git(git_repo, "diff", "--name-only", "main", "sub-1").split()
    assert changed == [".gitattributes", "f0.bin", "f1.bin", "f2.bin"]
    assert "filter=lfs" not in _git(git_repo, "show", "sub-1:.gitattributes")
    for name, content in raw.items():
        assert _blob(git_repo, f"sub-1:{name}") == content
