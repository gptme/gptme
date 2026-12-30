"""Tests for the gptme-eval tool-efficiency (tool-call count) metric."""

import csv
from pathlib import Path
from typing import Literal

from gptme.eval.main import (
    print_model_results_table,
    read_results_from_csv,
    write_results,
)
from gptme.eval.run import count_tool_calls
from gptme.eval.types import EvalResult, ModelConfig
from gptme.message import Message
from gptme.tools import init_tools


def test_count_tool_calls_counts_runnable_assistant_tooluses():
    """count_tool_calls counts runnable tool-uses in assistant messages only."""
    init_tools()

    messages = [
        Message("system", "You are a helpful assistant."),
        Message("user", "List the files and then read main.py."),
        # assistant turn with one runnable shell tool-use
        Message("assistant", "Sure, listing files:\n\n```shell\nls -la\n```"),
        # tool output is a system message — not an assistant turn, not counted
        Message("system", "```stdout\nmain.py\n```"),
        # assistant turn with another runnable tool-use
        Message("assistant", "Now reading it:\n\n```shell\ncat main.py\n```"),
        # assistant turn with prose only — no tool-use
        Message("assistant", "The file defines a single function."),
    ]

    assert count_tool_calls(messages) == 2


def test_count_tool_calls_loads_agent_tools_in_unloaded_worker():
    """execute() counts in a worker that never loads tools or sets a format.

    Without the agent's format and tools, every local eval reported 0 calls,
    native or markdown. Counting must not leak tool state into the caller.
    """
    import contextvars

    from gptme.tools import clear_tools, get_tools

    native = [
        Message("user", "Write hello.py"),
        Message(
            "assistant",
            '\n@save(call_1): {"path": "hello.py", "content": "print(1)"}',
        ),
        Message("assistant", '\n@shell(call_2): {"command": "python3 hello.py"}'),
    ]
    markdown = [
        Message("assistant", "```save hello.py\nprint(1)\n```"),
        Message("assistant", "```shell\npython3 hello.py\n```"),
    ]

    def in_unloaded_worker() -> tuple[int, int, int, int]:
        clear_tools()
        counts = (
            count_tool_calls(native),
            count_tool_calls(native, tool_format="tool", tools=["save", "shell"]),
            count_tool_calls(markdown, tool_format="markdown", tools=["save", "shell"]),
            len(get_tools()),
        )
        return counts

    unloaded, native_n, markdown_n, leaked = contextvars.copy_context().run(
        in_unloaded_worker
    )
    assert unloaded == 0
    assert native_n == 2
    assert markdown_n == 2
    assert leaked == 0


def test_count_tool_calls_empty():
    """No messages (e.g. a log that failed to load) yields zero."""
    assert count_tool_calls([]) == 0


def _make_result(
    tool_calls: int | None = None,
    *,
    status: Literal["success", "error", "timeout"] = "success",
) -> EvalResult:
    kwargs: dict = {}
    if tool_calls is not None:
        kwargs["tool_calls"] = tool_calls
    return EvalResult(
        name="hello",
        status=status,
        results=[],
        timings={"gen": 1.0, "run": 0.5, "eval": 0.1},
        gen_stdout="",
        gen_stderr="",
        run_stdout="",
        run_stderr="",
        log_dir=Path("/tmp/log"),
        workspace_dir=Path("/tmp/ws"),
        **kwargs,
    )


def test_evalresult_to_dict_includes_tool_calls():
    """EvalResult serializes the tool_calls field; default is 0."""
    assert _make_result().to_dict()["tool_calls"] == 0
    assert _make_result(tool_calls=4).to_dict()["tool_calls"] == 4


def test_write_results_persists_tool_calls_roundtrip(tmp_path, monkeypatch):
    """CSV persistence should preserve tool_calls for replayed results."""
    monkeypatch.setenv("EVAL_RESULTS_DIR", str(tmp_path))

    config = ModelConfig(model="test-model", tool_format="tool")
    write_results({config: [_make_result(tool_calls=4)]})

    csv_path = next(tmp_path.glob("*/eval_results.csv"))
    with open(csv_path, encoding="utf-8", newline="") as f:
        row = next(csv.DictReader(f))
    assert row["Tool Calls"] == "4"

    model_results = read_results_from_csv(str(csv_path))
    assert model_results[config][0].tool_calls == 4


def test_print_model_results_table_hides_tool_calls_for_error_rows(capsys):
    """Error rows should show the status marker instead of a fake 0tc metric."""
    config = ModelConfig(model="test-model", tool_format="tool")
    print_model_results_table({config: [_make_result(tool_calls=4, status="error")]})

    output = capsys.readouterr().out
    assert "error" in output
    assert "/4tc" not in output


def test_count_tool_calls_survives_unloadable_tools():
    """A tools list the worker cannot load must not raise from the metric.

    Before the containment, a bad allowlist name made init_tools raise out of
    execute() after all checks had run, turning a passing eval into an error.
    Counting is best-effort: fall back to parsing with whatever loaded.
    """
    import contextvars

    from gptme.tools import clear_tools, get_tools

    native = [
        Message(
            "assistant",
            '\n@save(call_1): {"path": "hello.py", "content": "print(1)"}',
        ),
    ]

    def in_unloaded_worker() -> tuple[int, int, int]:
        clear_tools()
        before = count_tool_calls(native)
        with_tool = count_tool_calls(
            native, tool_format="tool", tools=["no-such-tool-exists"]
        )
        return before, with_tool, len(get_tools())

    before, with_tool, tools_after = contextvars.copy_context().run(in_unloaded_worker)
    # Unloaded caller context cannot parse native calls (0), and the failed
    # load degrades to the same parse instead of raising.
    assert before == 0
    assert with_tool == 0
    # No tools leaked into the caller's context.
    assert tools_after == 0
