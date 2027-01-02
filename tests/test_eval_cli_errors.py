"""What `gptme-eval` says when it can't do what was asked."""

import importlib
from pathlib import Path
from unittest.mock import patch

import pytest
from click.testing import CliRunner

pytest.importorskip("tabulate")

# `gptme.eval.main` the attribute is the Click command, not the module.
eval_module = importlib.import_module("gptme.eval.main")


class _NoKeys:
    def get_env(self, _key, default=None):
        return default


@pytest.fixture
def run(tmp_path, monkeypatch):
    """Run the CLI with no API key; it must fail with a message, not a traceback."""
    monkeypatch.chdir(tmp_path)

    def invoke(*args: str) -> str:
        with (
            patch.object(eval_module, "get_config", _NoKeys),
            patch.object(eval_module, "run_evals") as run_evals,
        ):
            result = CliRunner().invoke(eval_module.main, list(args))
        run_evals.assert_not_called()
        assert isinstance(result.exception, SystemExit), repr(result.exception)
        assert result.exit_code != 0
        return " ".join(result.output.split())

    return invoke


@pytest.mark.parametrize("args", [(), ("hello",)])
def test_no_model_is_an_error_not_an_empty_success(run, args):
    output = run(*args)
    assert "No model to evaluate" in output
    assert "Results saved" not in output


@pytest.mark.parametrize("args", [(), ("hello",)])
@pytest.mark.parametrize("direct_key", [False, True])
def test_openrouter_only_key_keeps_a_usable_default(
    args: tuple[str, ...],
    direct_key: bool,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Both CLI invocations still reach evaluation with an OpenRouter-only key."""
    monkeypatch.chdir(tmp_path)

    class OpenRouterOnly:
        def get_env(self, key: str, default: str | None = None) -> str | None:
            if key == "OPENROUTER_API_KEY" or (direct_key and key == "OPENAI_API_KEY"):
                return "test-key"
            return default

    with (
        patch.object(eval_module, "get_config", OpenRouterOnly),
        patch.object(
            eval_module, "run_evals", side_effect=RuntimeError("stop before network")
        ) as run_evals,
    ):
        result = CliRunner().invoke(eval_module.main, list(args))

    run_evals.assert_called_once()
    assert str(result.exception) == "stop before network"
    configs = run_evals.call_args.args[1]
    expected = (
        [("openai/gpt-6-luna", fmt) for fmt in ("tool", "markdown", "xml")]
        if direct_key
        else [("openrouter/openai/gpt-4o-mini", "tool")]
    )
    assert [(config.model, config.tool_format) for config in configs] == expected


def test_blank_anthropic_workflow_key_adds_no_default_models(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The eval workflow writes an empty key to both env and config.toml."""
    from gptme.config import Config, load_user_config

    monkeypatch.chdir(tmp_path)
    for key in ("OPENAI_API_KEY", "ANTHROPIC_API_KEY", "GEMINI_API_KEY"):
        monkeypatch.setenv(key, "")
        monkeypatch.setenv(f"GPTME_{key}", "")
    config_path = tmp_path / "config.toml"
    config_path.write_text('[env]\nANTHROPIC_API_KEY = ""\n')
    config = Config(user=load_user_config(str(config_path)))
    assert not config.get_env("ANTHROPIC_API_KEY")
    with (
        patch.object(eval_module, "get_config", return_value=config),
        patch.object(eval_module, "run_evals") as run_evals,
    ):
        result = CliRunner().invoke(eval_module.main, ["hello"])
    run_evals.assert_not_called()
    assert result.exit_code == 2
    assert "No model to evaluate" in result.output


def test_unknown_eval_names_the_closest_one(run):
    output = run("helo", "-m", "mock/echo")
    assert "'helo' not found" in output
    assert "Did you mean 'hello'?" in output
    assert "--list" in output


def test_missing_results_file(run, tmp_path):
    assert "Results file 'nope.csv' not found" in run("nope.csv")
    (tmp_path / "dir.csv").mkdir()
    assert "Results file 'dir.csv' is not a file" in run("dir.csv")


@pytest.mark.parametrize("content", ["", "a,b\n1,2\n"])
@pytest.mark.parametrize("count", [1, 2])
def test_csv_that_is_not_a_results_file(run, tmp_path, content, count):
    names = [f"other{i}.csv" for i in range(count)]
    for name in names:
        (tmp_path / name).write_text(content)
    assert "'other0.csv' is not a gptme-eval results file" in run(*names)


@pytest.mark.parametrize("bad_row", ["m,hello,true,n/a,1,1", "m,hello,true"])
def test_damaged_row_names_the_file_and_line(run, tmp_path, bad_row):
    header = "Model,Test,Passed,Generation Time,Run Time,Eval Time"
    (tmp_path / "good.csv").write_text(f"{header}\nm,hello,true,1,1,1\n")
    (tmp_path / "cut.csv").write_text(f"{header}\nm,hello,true,1,1,1\n{bad_row}\n")
    assert "Can't read 'cut.csv', line 3:" in run("good.csv", "cut.csv")


@pytest.mark.parametrize(
    ("cases", "message"),
    [
        (b"Case,Passed,Duration\nc,true,n/a\n", "line 2:"),
        (b"Case,Passed,Duration\nc,true\n", "line 2:"),
        (b"Case,Passed\nc,true\n", "missing columns: Duration"),
        (b"\xff\xfe", "missing columns: Case, Duration, Passed"),
    ],
)
def test_damaged_cases_file_is_the_one_named(run, tmp_path, cases, message):
    (tmp_path / "eval_results.csv").write_text(
        "Model,Tool Format,Test,Passed,Generation Time,Run Time,Eval Time\n"
        "m,tool,hello,true,1,1,1\n"
    )
    case_dir = tmp_path / "m" / "tool" / "hello"
    case_dir.mkdir(parents=True)
    (case_dir / "cases.csv").write_bytes(cases)
    output = run("eval_results.csv")
    assert "cases.csv'" in output
    assert "eval_results.csv" not in output
    assert message in output


@pytest.mark.parametrize(
    ("name", "content", "message"),
    [
        ("with-dash.py", "tests = []", "not a usable Python module name"),
        ("no_tests_2346.py", "x = 1", "must define a 'tests' list"),
    ],
)
def test_unusable_eval_module(run, tmp_path, name, content, message):
    (tmp_path / name).write_text(content)
    assert message in run("-m", "mock/echo", "--eval-module", name)
