"""Exercise the SWE-bench runner with real repositories and a deterministic agent."""

import json
import os
import subprocess
from pathlib import Path

import pytest

from gptme.eval.agents import Agent
from gptme.eval.swebench.evaluate import run_swebench_evaluation
from gptme.eval.types import Files
from gptme.util.git_cmd import GIT_CMD


def _git(repo: Path, *args: str) -> str:
    return subprocess.run(
        [GIT_CMD, *args],
        cwd=repo,
        env={**os.environ, "GIT_CONFIG_GLOBAL": os.devnull, "GIT_CONFIG_NOSYSTEM": "1"},
        check=True,
        capture_output=True,
        text=True,
    ).stdout


def _repository(path: Path, *, first: bool) -> Path:
    path.mkdir()
    _git(path, "init", "--initial-branch=master")
    _git(path, "config", "user.name", "Eval Test")
    _git(path, "config", "user.email", "eval@example.com")
    (path / "shared.py").write_text("first base\n" if first else "second base\n")
    (path / ".gitignore").write_text("ignored.txt\n")
    if first:
        (path / "first_only.py").write_text("only in the first checkout\n")
        (path / "ignored.txt").write_text("ignored in the first checkout\n")
    _git(path, "add", ".")
    _git(path, "commit", "-m", "test: create repository fixture")
    return path


@pytest.mark.slow
@pytest.mark.parametrize("same_repository", [False, True])
@pytest.mark.parametrize("fail_first", [False, True])
def test_runner_isolates_instance_workspaces_and_logs(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    same_repository: bool,
    fail_first: bool,
) -> None:
    """An earlier checkout, agent output, or error must not contaminate the next."""
    (tmp_path / "logs").mkdir()
    monkeypatch.setattr("gptme.eval.agents.get_logs_dir", lambda: tmp_path / "logs")
    first_repo = _repository(tmp_path / "first", first=True)
    second_repo = _repository(tmp_path / "second", first=False)
    if same_repository:
        # Two commits in the same project: the second removes a tracked file.
        _git(first_repo, "rm", "first_only.py")
        (first_repo / "shared.py").write_text("second base\n")
        _git(first_repo, "add", "shared.py")
        _git(first_repo, "commit", "-m", "test: second base commit")
        _git(first_repo, "checkout", "HEAD~1")

    instances = {
        f"project__repo-{i}": {
            "instance_id": f"project__repo-{i}",
            "problem_statement": str(i),
            "expected_spans": {"shared.py": []},
        }
        for i in (1, 2)
    }
    monkeypatch.setattr(
        "gptme.eval.swebench.evaluate.load_instances", lambda *_: instances
    )

    def setup(instance: dict, _base: str | None) -> Path:
        if instance["problem_statement"] == "1":
            return first_repo
        if same_repository:
            _git(first_repo, "checkout", "master")
            # Keep the source cache pristine, as setup_swebench_repo does.
            (first_repo / "ignored.txt").unlink(missing_ok=True)
            return first_repo
        return second_repo

    monkeypatch.setattr("gptme.eval.swebench.evaluate.setup_swebench_repo", setup)
    observed: list[tuple[Path, Path, set[str], str]] = []

    class EditingAgent(Agent):
        def act(self, files: Files | None, prompt: str) -> Files:
            assert self.model == "test-model"
            assert self.tool_format == "tool"
            assert self.tools == ["shell"]
            assert self.system_prompt == "configured prompt"
            assert self.include_user_context is True
            assert self.use_docker is True
            observed.append(
                (
                    self.workspace_dir,
                    self.log_dir,
                    {p.name for p in self.workspace_dir.iterdir()},
                    (self.workspace_dir / "shared.py").read_text(),
                )
            )
            with (self.log_dir / "conversation.jsonl").open("a") as log:
                log.write(json.dumps({"instance": prompt}) + "\n")
            (self.workspace_dir / "shared.py").write_text(f"patch {prompt}\n")
            (self.workspace_dir / "agent-output.txt").write_text(prompt)
            if prompt == "1" and fail_first:
                raise RuntimeError("first instance failed after writing files")
            return {}

    agent = EditingAgent(
        model="test-model",
        tool_format="tool",
        tools=["shell"],
        system_prompt="configured prompt",
        include_user_context=True,
        use_docker=True,
    )
    original_paths = (agent.workspace_dir, agent.log_dir)
    (agent.workspace_dir / "caller-owned.txt").write_text("leave me alone\n")
    results, predictions_path = run_swebench_evaluation(
        agent, output_dir=tmp_path / "output"
    )

    assert [r.status for r in results] == [
        "error" if fail_first else "success",
        "success",
    ]
    assert len(observed) == 2
    first_workspace, first_log, _, first_base = observed[0]
    second_workspace, second_log, second_files, second_base = observed[1]
    assert first_workspace != second_workspace
    assert first_log != second_log
    assert first_base == "first base\n"
    assert second_base == "second base\n"
    assert (
        not {"first_only.py", "ignored.txt", "agent-output.txt", "caller-owned.txt"}
        & second_files
    )
    for result, (workspace, log_dir, _, _), prompt in zip(
        results, observed, ("1", "2"), strict=True
    ):
        assert result.workspace_dir == workspace
        assert result.log_dir == log_dir
        assert (workspace / "shared.py").read_text() == f"patch {prompt}\n"
        assert (log_dir / "conversation.jsonl").read_text() == (
            json.dumps({"instance": prompt}) + "\n"
        )
    predictions = [
        json.loads(line) for line in predictions_path.read_text().splitlines()
    ]
    assert [p["instance_id"] for p in predictions] == list(instances)
    assert "-second base\n+patch 2" in predictions[1]["model_patch"]
    assert "first_only.py" not in predictions[1]["model_patch"]
    assert (agent.workspace_dir, agent.log_dir) == original_paths
    assert list(agent.workspace_dir.iterdir()) == [
        agent.workspace_dir / "caller-owned.txt"
    ]
    assert (agent.workspace_dir / "caller-owned.txt").read_text() == "leave me alone\n"
    assert not (agent.log_dir / "conversation.jsonl").exists()

    resumed, _ = run_swebench_evaluation(
        agent, output_dir=tmp_path / "output", resume=True
    )
    assert resumed == []
    assert len(observed) == 2

    # Retrying the identical instance must retain the previous attempt's artifacts.
    from gptme.eval.swebench.evaluate import evaluate_instance

    retry, _ = evaluate_instance(agent, instances["project__repo-2"], None)
    assert retry.status == "success"
    assert retry.workspace_dir not in {first_workspace, second_workspace}
    assert retry.log_dir not in {first_log, second_log}
    assert (second_workspace / "shared.py").read_text() == "patch 2\n"
    assert (second_log / "conversation.jsonl").read_text() == (
        json.dumps({"instance": "2"}) + "\n"
    )


@pytest.mark.slow
@pytest.mark.parametrize("how", ["working tree", "staged", "committed", "nested repo"])
def test_patch_has_every_change_of_the_agent(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, how: str
) -> None:
    """The patch must apply to the base commit and give the agent's files."""
    (tmp_path / "logs").mkdir()
    monkeypatch.setattr("gptme.eval.agents.get_logs_dir", lambda: tmp_path / "logs")
    repo = _repository(tmp_path / "repo", first=True)
    monkeypatch.setattr(
        "gptme.eval.swebench.evaluate.setup_swebench_repo", lambda *_: repo
    )

    class EditingAgent(Agent):
        def act(self, files: Files | None, prompt: str) -> Files:
            (self.workspace_dir / "shared.py").write_text("import helper\n")
            (self.workspace_dir / "ignored.txt").write_text("changed\n")
            if how == "nested repo":
                # `git add` refuses this one; the edit above must still be there.
                (self.workspace_dir / "scratch").mkdir()
                _git(self.workspace_dir / "scratch", "init")
                return {}
            (self.workspace_dir / "helper.py").write_text("name = 'Zürich'\n")
            (self.workspace_dir / "logo.bin").write_bytes(b"\x00\xff\x00")
            if how != "working tree":
                _git(self.workspace_dir, "add", ".")
            if how == "committed":
                _git(self.workspace_dir, "commit", "-m", "fix: add helper")
            return {}

    from gptme.eval.swebench.evaluate import evaluate_instance

    instance = {
        "instance_id": "project__repo-1",
        "problem_statement": "add a helper",
        "expected_spans": {"shared.py": []},
    }
    result, patch = evaluate_instance(EditingAgent(model="test-model"), instance, None)

    assert result.status == "success"
    assert [case.passed for case in result.results] == [True]
    assert "ignored.txt" not in patch
    (tmp_path / "model.patch").write_text(patch, encoding="utf-8")
    _git(repo, "apply", str(tmp_path / "model.patch"))
    assert (repo / "shared.py").read_text() == "import helper\n"
    if how != "nested repo":
        assert (repo / "helper.py").read_text(encoding="utf-8") == "name = 'Zürich'\n"
        assert (repo / "logo.bin").read_bytes() == b"\x00\xff\x00"
