"""Tests for gptme-util batch command."""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import time
from contextvars import copy_context
from types import SimpleNamespace

import pytest
from click.testing import CliRunner

from gptme.cli import cmd_batch
from gptme.cli.util import main as util_main
from gptme.tools import clear_tools


def _patch_monotonic(monkeypatch, *values: float) -> None:
    """Give cmd_batch an isolated clock without patching the global module.

    Patching ``time.monotonic`` globally exhausts a short iterator and crashes
    pytest-xdist's multiprocessing logger (``timeout = deadline - time.monotonic()``).
    """
    real_monotonic = time.monotonic
    seq = iter(values)
    fake_time = SimpleNamespace(monotonic=lambda: next(seq))
    monkeypatch.setattr(cmd_batch, "time", fake_time)
    assert time.monotonic is real_monotonic


def _jsonl(output: str) -> list[dict]:
    return [json.loads(line) for line in output.splitlines() if line.strip()]


def test_batch_skips_empty_stdin_lines(monkeypatch):
    calls: list[dict] = []

    def fake_run_one_prompt(**kwargs):
        calls.append(kwargs)
        return {
            "index": kwargs["index"],
            "prompt": kwargs["prompt"],
            "exit_reason": "done",
            "tokens": 0,
            "duration_s": 0.0,
            "tool_calls": 0,
        }

    monkeypatch.setattr(cmd_batch, "_run_one_prompt", fake_run_one_prompt)

    runner = CliRunner()
    result = runner.invoke(
        util_main,
        [
            "batch",
            "--jsonl-only",
            "--model",
            "test/model",
            "--max-turns",
            "3",
            "--timeout",
            "7",
        ],
        input="first\n\n  \nsecond\n",
    )

    assert result.exit_code == 0, result.output
    assert _jsonl(result.output) == [
        {
            "duration_s": 0.0,
            "exit_reason": "done",
            "index": 0,
            "prompt": "first",
            "tokens": 0,
            "tool_calls": 0,
        },
        {
            "duration_s": 0.0,
            "exit_reason": "done",
            "index": 1,
            "prompt": "second",
            "tokens": 0,
            "tool_calls": 0,
        },
    ]
    assert [call["model"] for call in calls] == ["test/model", "test/model"]
    assert [call["max_turns"] for call in calls] == [3, 3]
    assert [call["timeout"] for call in calls] == [7.0, 7.0]


def test_batch_empty_input_outputs_no_records(monkeypatch):
    monkeypatch.setattr(
        cmd_batch,
        "_run_one_prompt",
        lambda **_kwargs: (_ for _ in ()).throw(AssertionError("should not run")),
    )

    runner = CliRunner()
    result = runner.invoke(util_main, ["batch"], input="\n \n")

    assert result.exit_code == 0, result.output
    assert result.output == ""


@pytest.mark.parametrize("bad_model", ["", " ", "   ", "\t"])
def test_batch_empty_model_rejected_before_child_spawn(monkeypatch, bad_model):
    monkeypatch.setattr(
        cmd_batch,
        "_run_one_prompt",
        lambda **_kwargs: (_ for _ in ()).throw(AssertionError("should not run")),
    )

    runner = CliRunner()
    result = runner.invoke(
        util_main,
        ["batch", "--model", bad_model],
        input="hello\n",
    )

    assert result.exit_code != 0
    assert "Model name cannot be empty." in result.output


@pytest.mark.parametrize("bad_model", ["openai/", "/gpt-4o", "/", "openrouter//gpt-4o"])
def test_batch_model_rejects_empty_path_components(monkeypatch, bad_model):
    monkeypatch.setattr(
        cmd_batch,
        "_run_one_prompt",
        lambda **_kwargs: (_ for _ in ()).throw(AssertionError("should not run")),
    )

    runner = CliRunner()
    result = runner.invoke(
        util_main,
        ["batch", "--model", bad_model],
        input="hello\n",
    )

    assert result.exit_code != 0
    assert "Model path components cannot be empty" in result.output


def test_run_one_prompt_reports_embedded_null_prompt():
    record = cmd_batch._run_one_prompt(
        index=0,
        prompt="hello\0world",
        model="test/model",
        max_turns=1,
        timeout=1,
    )

    assert record == {
        "duration_s": pytest.approx(0, abs=0.1),
        "error": "embedded null byte",
        "exit_reason": "error",
        "index": 0,
        "prompt": "hello\0world",
        "returncode": None,
        "tokens": 0,
        "tool_calls": 0,
    }


def test_summarize_child_output_counts_tokens_and_max_turns():
    stdout = "\n".join(
        [
            json.dumps(
                {
                    "type": "message",
                    "role": "assistant",
                    "content": "hello",
                    "metadata": {
                        "usage": {
                            "input_tokens": 10,
                            "output_tokens": 5,
                            "cache_read_tokens": 2,
                            "cache_creation_tokens": 1,
                        }
                    },
                }
            ),
            json.dumps(
                {
                    "type": "system",
                    "content": "ignored content",
                    "metadata": {"usage": {"input_tokens": 3}},
                }
            ),
            json.dumps(
                {
                    "type": "message",
                    "role": "system",
                    "content": "Stopped: reached max steps limit (1)",
                    "metadata": {"max_steps_stop": True},
                }
            ),
        ]
    )

    record = cmd_batch._summarize_child_output(
        index=4,
        prompt="do it",
        duration_s=1.23456,
        returncode=0,
        stdout=stdout,
        stderr="",
    )

    assert record == {
        "duration_s": 1.235,
        "exit_reason": "max_turns",
        "index": 4,
        "prompt": "do it",
        "tokens": 21,
        "tool_calls": 0,
    }


def test_summarize_child_output_reports_error_tail():
    record = cmd_batch._summarize_child_output(
        index=0,
        prompt="bad",
        duration_s=0.5,
        returncode=2,
        stdout="not json\n",
        stderr="first line\nlast line\n",
    )

    assert record["exit_reason"] == "error"
    assert record["returncode"] == 2
    assert record["error"] == "last line"


def test_usage_tokens_handles_missing_usage():
    """Usage key=None should return 0 tokens."""
    assert cmd_batch._usage_tokens({"usage": None}) == 0
    assert cmd_batch._usage_tokens({}) == 0


def test_usage_tokens_handles_non_int_values():
    """Non-int token values should be skipped."""
    record = {"usage": {"input_tokens": "10", "output_tokens": 5}}
    assert cmd_batch._usage_tokens(record) == 5


def test_iter_json_events_skips_non_dict_and_invalid():
    lines = [
        json.dumps({"type": "message"}),
        "not json at all",
        json.dumps("just a string, not a dict"),
        "",
        json.dumps(["a list"]),
        json.dumps({"type": "system"}),
    ]
    events = list(cmd_batch._iter_json_events("\n".join(lines)))
    assert len(events) == 2
    assert events[0]["type"] == "message"
    assert events[1]["type"] == "system"


def test_summarize_child_output_error_no_stderr():
    """Non-zero exit but no stderr — still reports error, no error key."""
    record = cmd_batch._summarize_child_output(
        index=0,
        prompt="crash",
        duration_s=1.0,
        returncode=1,
        stdout="",
        stderr="",
    )
    assert record["exit_reason"] == "error"
    assert record["returncode"] == 1
    assert "error" not in record


def test_summarize_child_output_counts_tool_calls():
    """_count_tool_calls should detect ToolUse blocks in content."""
    # Simulate a message that contains tool-use markers
    content_with_tools = (
        "Let me check that.\n\n"
        "```shell\nls\n```\n\n"
        "Now I'll save.\n\n"
        "```save test.txt\nhello\n```"
    )
    count = cmd_batch._count_tool_calls(content_with_tools)
    # ToolUse.iter_from_content parses fenced code blocks as tool calls
    assert count == 2


def test_run_one_prompt_invokes_child_process(monkeypatch):
    calls = []

    def fake_run(cmd, **kwargs):
        calls.append((cmd, kwargs))
        stdout = json.dumps({"type": "message", "content": "done"}) + "\n"
        return subprocess.CompletedProcess(cmd, 0, stdout=stdout, stderr=""), False

    monkeypatch.setattr(cmd_batch, "_run_child", fake_run)
    monkeypatch.setattr(cmd_batch.sys, "executable", "/usr/bin/python-test")
    _patch_monotonic(monkeypatch, 10.0, 12.25)

    record = cmd_batch._run_one_prompt(
        index=2,
        prompt="--help",
        model="test/model",
        max_turns=4,
        timeout=9.5,
    )

    assert record == {
        "duration_s": 2.25,
        "exit_reason": "done",
        "index": 2,
        "prompt": "--help",
        "tokens": 0,
        "tool_calls": 0,
    }
    assert len(calls) == 1
    cmd, kwargs = calls[0]
    assert cmd == [
        "/usr/bin/python-test",
        "-P",
        "-m",
        "gptme",
        "--non-interactive",
        "--output-format",
        "json",
        "--no-stream",
        "--model",
        "test/model",
        "--",
        "--help",
    ]
    assert kwargs["timeout"] == 9.5
    assert kwargs["env"]["GPTME_MAX_STEPS"] == "4"


def test_run_one_prompt_reports_timeout(monkeypatch):
    """What the prompt used before it was stopped still counts."""
    answer = {
        "type": "message",
        "role": "assistant",
        "content": "Waiting.",
        "metadata": {"usage": {"input_tokens": 100, "output_tokens": 10}},
    }

    def fake_run(cmd, **kwargs):
        stdout = json.dumps(answer) + "\n"
        return subprocess.CompletedProcess(cmd, 143, stdout, "killed\n"), True

    monkeypatch.setattr(cmd_batch, "_run_child", fake_run)
    _patch_monotonic(monkeypatch, 1.0, 4.4567)

    record = cmd_batch._run_one_prompt(
        index=1,
        prompt="slow",
        model=None,
        max_turns=2,
        timeout=2.5,
    )

    assert record == {
        "duration_s": 3.457,
        "error": "timed out after 2.5s",
        "exit_reason": "timeout",
        "index": 1,
        "prompt": "slow",
        "returncode": None,
        "tokens": 110,
        "tool_calls": 0,
    }


def test_batch_without_jsonl_only_outputs_progress(monkeypatch):
    """--jsonl-only off (default) emits stderr progress."""

    def fake_run_one_prompt(**kwargs):
        return {
            "index": kwargs["index"],
            "prompt": kwargs["prompt"],
            "exit_reason": "done",
            "tokens": 0,
            "duration_s": 0.5,
            "tool_calls": 0,
        }

    monkeypatch.setattr(cmd_batch, "_run_one_prompt", fake_run_one_prompt)

    runner = CliRunner()
    result = runner.invoke(
        util_main, ["batch", "--model", "test/model"], input="hello\n"
    )

    assert result.exit_code == 0, result.output
    progress_output = (
        result.stderr if result.stderr_bytes is not None else result.output
    )
    assert "[1/1]" in progress_output
    assert "done" in progress_output
    assert "0.5s" in progress_output


@pytest.mark.skipif(sys.platform == "win32", reason="Windows has no SIGTERM handler")
def test_timeout_lets_the_child_stop_its_own_command(tmp_path):
    """gptme's shell runs in its own session: only gptme itself can end it."""
    child = tmp_path / "child.py"
    child.write_text(
        "import signal, subprocess, sys, time\n"
        "job = subprocess.Popen(['sleep', '60'], start_new_session=True,\n"
        "    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)\n"
        "def stop(*_):\n"
        "    job.kill(); job.wait(); sys.exit(143)\n"
        "signal.signal(signal.SIGTERM, stop)\n"
        "print(job.pid, flush=True)\n"
        "time.sleep(60)\n",
        encoding="utf-8",
    )

    result, timed_out = cmd_batch._run_child(
        [sys.executable, str(child)], env=os.environ.copy(), timeout=3
    )

    assert timed_out
    with pytest.raises(ProcessLookupError):
        os.kill(int(result.stdout), 0)


@pytest.mark.skipif(sys.platform == "win32", reason="Windows has no SIGTERM handler")
def test_timeout_kills_a_child_that_ignores_the_request(monkeypatch):
    monkeypatch.setattr(cmd_batch, "STOP_GRACE_S", 0.3)
    code = (
        "import signal, time; signal.signal(signal.SIGTERM, signal.SIG_IGN);"
        "print('ready', flush=True); time.sleep(60)"
    )
    started = time.monotonic()

    result, timed_out = cmd_batch._run_child(
        [sys.executable, "-c", code], env=os.environ.copy(), timeout=2
    )

    assert (timed_out, result.returncode) == (True, -9)
    assert result.stdout == "ready\n"
    assert time.monotonic() - started < 20


@pytest.mark.skipif(sys.platform == "win32", reason="Windows has no SIGTERM handler")
@pytest.mark.parametrize("ignores_sigterm", [False, True])
def test_timeout_does_not_wait_for_what_the_child_left_running(
    monkeypatch, ignores_sigterm
):
    """A server the child started holds the pipes open after the child is gone."""
    monkeypatch.setattr(cmd_batch, "STOP_GRACE_S", 0.3)
    code = (
        "import signal, subprocess, time\n"
        "job = subprocess.Popen(['sleep', '30'], start_new_session=True)\n"
        f"if {ignores_sigterm}: signal.signal(signal.SIGTERM, signal.SIG_IGN)\n"
        "print(job.pid, flush=True)\n"
        "time.sleep(30)\n"
    )
    started = time.monotonic()

    result, timed_out = cmd_batch._run_child(
        [sys.executable, "-c", code], env=os.environ.copy(), timeout=2
    )
    took = time.monotonic() - started

    os.kill(int(result.stdout), signal.SIGKILL)  # what it printed is kept
    assert timed_out
    assert took < 15


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX sleep")
def test_a_finished_child_is_not_waited_for_any_longer():
    code = (
        "import subprocess\n"
        "print(subprocess.Popen(['sleep', '30'], start_new_session=True).pid)\n"
    )

    started = time.monotonic()

    result, timed_out = cmd_batch._run_child(
        [sys.executable, "-c", code], env=os.environ.copy(), timeout=20
    )
    took = time.monotonic() - started

    os.kill(int(result.stdout), signal.SIGKILL)
    assert (timed_out, result.returncode) == (False, 0)
    assert took < 15


@pytest.mark.skipif(sys.platform == "win32", reason="Windows has no SIGTERM handler")
def test_ctrl_c_lets_the_child_stop_its_own_command(tmp_path, monkeypatch):
    ready, stopped = tmp_path / "ready", tmp_path / "stopped"
    code = (
        "import pathlib, signal, sys, time\n"
        "def stop(*_):\n"
        f"    pathlib.Path({str(stopped)!r}).touch(); sys.exit(143)\n"
        "signal.signal(signal.SIGTERM, stop)\n"
        f"pathlib.Path({str(ready)!r}).touch()\n"
        "time.sleep(30)\n"
    )

    wait = subprocess.Popen.wait

    def interrupted(process, timeout=None):
        if timeout != 20:
            return wait(process, timeout)
        while not ready.exists():
            time.sleep(0.05)
        raise KeyboardInterrupt

    monkeypatch.setattr(subprocess.Popen, "wait", interrupted)
    with pytest.raises(KeyboardInterrupt):
        cmd_batch._run_child(
            [sys.executable, "-c", code], env=os.environ.copy(), timeout=20
        )
    assert stopped.exists()


NO_KEY = """\
· Skipping all confirmation prompts.
· WARNING  Unknown model openai/gpt-x: using metadata from another
· ERROR    Fatal error occurred
· ERROR    Environment variable OPENAI_API_KEY not set in env/config or
           credentials.toml
· ERROR      at
           /home/user/.local/share/uv/tools/gptme/lib/python3.12/site-packages/g
           ptme/llm/llm_openai.py:197 in _get_provider_api_key
"""
NO_PROVIDER = """\
· Skipping all confirmation prompts.
· ERROR    No provider configured, couldn't auto-detect model.

           Or set an API key:
             export OPENAI_API_KEY='sk-...'

           Full guide: https://gptme.org/docs/getting-started.html
"""


@pytest.mark.parametrize(
    ("stderr", "expected"),
    [
        (
            NO_KEY,
            "Environment variable OPENAI_API_KEY not set in env/config or credentials.toml",
        ),
        (NO_PROVIDER, "No provider configured, couldn't auto-detect model."),
        (
            "· ERROR    A tool failed earlier\nError: --model: Unknown provider: x\n",
            "Error: --model: Unknown provider: x",
        ),
        (
            "· ERROR    A tool failed earlier\n"
            "Traceback (most recent call last):\n"
            '  File "x.py", line 1, in <module>\n'
            "ValueError: boom\n",
            "ValueError: boom",
        ),
        (
            "· ERROR    Fatal error occurred\n"
            "· ERROR    attempt to bind 127.0.0.1:8080 in use\n",
            "attempt to bind 127.0.0.1:8080 in use",
        ),
        ("\n \n", None),
    ],
)
def test_error_is_the_reason_not_the_last_line(stderr, expected):
    assert cmd_batch._error_from_stderr(stderr) == expected


def test_error_does_not_depend_on_where_the_location_is_folded():
    location = "/opt/gptme/llm/llm_openai.py:197 in _get_provider_api_key"
    for fold in range(1, len(location)):
        stderr = (
            "· ERROR    No API key\n· ERROR      at\n"
            f"           {location[:fold]}\n           {location[fold:]}\n"
        )
        assert cmd_batch._error_from_stderr(stderr) == "No API key", fold


@pytest.mark.parametrize(
    ("tool_format", "content"),
    [
        ("markdown", "Listing.\n\n```shell\nls\n```"),
        ("tool", 'Listing.\n@shell(call_1): {"command": "ls"}'),
        ("xml", "<tool-use><shell>ls</shell></tool-use>"),
    ],
)
def test_tool_calls_are_counted_without_loaded_tools(tool_format, content):
    """gptme-util loads no tools, so the count was always 0 outside of pytest."""
    messages = [
        {"role": "user", "content": content},
        {
            "role": "assistant",
            "content": content,
            "metadata": {"tool_format": tool_format},
        },
        {"role": "system", "content": f"Ran it. Output:\n\n{content}"},
    ]

    def summarize() -> dict:
        clear_tools()
        return cmd_batch._summarize_child_output(
            index=0,
            prompt="go",
            duration_s=1.0,
            returncode=0,
            stdout="\n".join(json.dumps({"type": "message", **m}) for m in messages),
            stderr="",
        )

    # The tool registry is context-local: a copy keeps it from later tests.
    record = copy_context().run(summarize)

    assert record["tool_calls"] == 1
