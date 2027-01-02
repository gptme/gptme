"""Runs that never reached a model, and where eval results are kept."""

from pathlib import Path
from unittest.mock import patch

import pytest
from click.testing import CliRunner

from gptme import dirs
from gptme.dirs import get_eval_results_dir
from gptme.eval import main as eval_entry
from gptme.eval import trends
from gptme.eval.leaderboard import aggregate_results, load_results
from gptme.eval.main import _get_commit_hash, write_results
from gptme.eval.types import CaseResult, EvalResult, ModelConfig

CONFIG = ModelConfig(model="openai/gpt-4o", tool_format="markdown")


def _result(name="hello", *, status="success", passed=True, steps=1, tokens=5):
    return EvalResult(
        name=name,
        status=status,
        results=[CaseResult("check", passed, 0.1)] if status == "success" else [],
        timings={"gen": 1.0, "run": 0.0, "eval": 0.0},
        gen_stdout="",
        gen_stderr="",
        run_stdout="",
        run_stderr="",
        log_dir=Path("/tmp/log"),
        workspace_dir=Path("/tmp/workspace"),
        num_steps=steps,
        tokens_output=tokens,
    )


def _no_key(name="hello"):
    return _result(name, status="error", steps=0, tokens=0)


def _run(results, **others):
    import importlib

    module = importlib.import_module("gptme.eval.main")
    with (
        patch.object(
            module, "run_evals", return_value={CONFIG: results} | others.get("more", {})
        ),
        patch.object(module, "write_results"),
    ):
        return CliRunner().invoke(eval_entry, ["hello", "-m", "openai/gpt-4o@markdown"])


def test_run_without_any_model_reply_fails():
    result = _run([_no_key(), _no_key("prime100")])
    assert result.exit_code == 1
    assert "nothing was tested" in result.output


def test_a_silent_model_is_named_when_another_one_answered():
    """Our nightly run had a rejected key for months; one line of it was green."""
    other = ModelConfig(model="anthropic/claude-haiku-4-5", tool_format="tool")
    result = _run([_result()], more={other: [_no_key(), _no_key("prime100")]})
    assert result.exit_code == 0
    assert "no reply from anthropic/claude-haiku-4-5@tool." in result.output


@pytest.mark.parametrize(
    "results",
    [
        [_no_key(), _result()],
        [_result(passed=False)],
        [_result(status="error")],  # the model answered, then the run broke
        [_result(status="timeout", steps=0, tokens=0)],
    ],
)
def test_run_with_something_tested_still_exits_zero(results):
    assert _run(results).exit_code == 0


def test_run_without_key_does_not_replace_earlier_scores(tmp_path, monkeypatch):
    names = ["hello", "hello-patch", "hello-ask", "prime100"]
    monkeypatch.setenv("EVAL_RESULTS_DIR", str(tmp_path))
    write_results({CONFIG: [_result(n) for n in names]})
    (run,) = tmp_path.iterdir()
    run.rename(tmp_path / "20260101_000000Z")
    write_results({CONFIG: [_no_key(n) for n in names]})

    (row,) = aggregate_results(load_results(tmp_path))
    assert (row["total_passed"], row["total_tests"]) == (4, 4)
    assert all(r["passed"] for r in trends.load_all_results(tmp_path))


def test_model_failures_and_old_files_still_count(tmp_path, monkeypatch):
    monkeypatch.setenv("EVAL_RESULTS_DIR", str(tmp_path))
    write_results({CONFIG: [_result(status="error"), _result("b", passed=False)]})
    assert [r["passed"] for r in load_results(tmp_path)] == [False, False]

    old = tmp_path / "20250101_000000Z"
    old.mkdir()
    (old / "eval_results.csv").write_text(
        "Model,Tool Format,Test,Passed\nopenai/gpt-4o,markdown,old,false\n"
    )
    assert len(load_results(tmp_path)) == 3


def test_results_dir(tmp_path, monkeypatch):
    monkeypatch.delenv("EVAL_RESULTS_DIR", raising=False)
    monkeypatch.chdir(tmp_path)
    checkout = tmp_path / "checkout"
    checkout.mkdir()
    (checkout / "pyproject.toml").write_text('[project]\nname = "gptme"\n')
    monkeypatch.setattr(dirs, "_PACKAGE_PARENT", checkout)
    assert get_eval_results_dir() == checkout / "eval_results"

    site_packages = tmp_path / "venv" / "site-packages"
    monkeypatch.setattr(dirs, "_PACKAGE_PARENT", site_packages)
    assert get_eval_results_dir() == tmp_path / "eval_results"
    assert trends.build_parser().parse_args([]).results_dir == get_eval_results_dir()

    monkeypatch.setenv("EVAL_RESULTS_DIR", str(tmp_path / "mine"))
    assert get_eval_results_dir() == tmp_path / "mine"


def test_installed_gptme_does_not_report_the_surrounding_repos_commit(monkeypatch):
    # This test file's folder is in a git repo, but is not a gptme checkout.
    monkeypatch.setattr(dirs, "_PACKAGE_PARENT", Path(__file__).parent)
    from importlib.metadata import version

    assert _get_commit_hash() == f"v{version('gptme')}"


def test_dspy_quick_test_rejects_a_missing_prompt_file():
    pytest.importorskip("dspy")
    from gptme.eval.dspy.cli import cli

    result = CliRunner().invoke(cli, ["quick-test", "--prompt-files", "nope.txt"])
    assert result.exit_code == 2
    assert "nope.txt" in result.output
