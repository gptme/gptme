"""Batch runner for gptme utility CLI."""

from __future__ import annotations

import contextlib
import json
import os
import re
import subprocess
import sys
import time
from typing import TYPE_CHECKING, Any

import click

if TYPE_CHECKING:
    from collections.abc import Iterable
    from typing import TextIO

    from ..tools.base import ToolFormat

# How long a timed-out child gets to stop its own commands before it is killed.
STOP_GRACE_S = 10.0


def _read_prompts(stdin: TextIO) -> list[str]:
    return [prompt for line in stdin if (prompt := line.strip())]


def _usage_tokens(metadata: dict[str, Any]) -> int:
    usage = metadata.get("usage")
    if not isinstance(usage, dict):
        return 0

    token_keys = (
        "input_tokens",
        "output_tokens",
        "cache_read_tokens",
        "cache_creation_tokens",
    )
    total = 0
    for key in token_keys:
        value = usage.get(key, 0)
        if isinstance(value, int):
            total += value
    return total


def _validate_model_param(
    ctx: click.Context, param: click.Parameter, value: str | None
) -> str | None:
    """Reject empty --model before spawning child gptme sessions."""
    if value is None:
        return value

    model = value.strip()
    if not model:
        raise click.BadParameter("Model name cannot be empty.", ctx=ctx, param=param)
    if "/" in model and any(part == "" for part in model.split("/")):
        raise click.BadParameter(
            "Model path components cannot be empty. Use 'provider/model' or a bare provider name.",
            ctx=ctx,
            param=param,
        )
    return value


def _iter_json_events(stdout: str) -> Iterable[dict[str, Any]]:
    for line in stdout.splitlines():
        if not line.strip():
            continue
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(event, dict):
            yield event


def _count_tool_calls(content: str, tool_format: ToolFormat | None = None) -> int:
    from ..tools import ToolUse, get_tools, init_tools  # fmt: skip

    # Parsing recognises only loaded tools, and gptme-util loads none by itself.
    # MCP calls are not counted: that would start every MCP server here as well.
    if not get_tools():
        init_tools(include_mcp=False)
    return sum(
        1
        for _tooluse in ToolUse.iter_from_content(
            content, tool_format_override=tool_format
        )
    )


_LOG_RECORD_RE = re.compile(r"\S+ (DEBUG|INFO|WARNING|ERROR|CRITICAL) +(.*)")


def _error_from_stderr(stderr: str) -> str | None:
    """The reason a child gives for failing, as one line.

    A fatal error is logged as its message, then where it was raised, both
    wrapped at the console width: the last line of stderr is not the reason.
    """
    records: list[tuple[str, str]] = []
    lines = [line.rstrip() for line in stderr.splitlines()]
    last_line = next((line.strip() for line in reversed(lines) if line), None)
    in_headline = False
    for line in lines:
        if match := _LOG_RECORD_RE.match(line):
            records.append((match[1], match[2].strip()))
            in_headline = True
        elif not line:
            in_headline = False  # what follows is advice, not the reason
        elif not line.startswith(" "):
            # Not a log record, such as Click's "Error: ..." or a traceback.
            records.append(("", line))
            in_headline = False
        elif in_headline:
            level, text = records[-1]
            records[-1] = (level, f"{text} {line.strip()}".strip())

    if not records or records[-1][0] not in ("ERROR", "CRITICAL"):
        return last_line
    errors = [text for level, text in records if level in ("ERROR", "CRITICAL")]
    # The path can be folded anywhere, also inside its line number.
    if (
        len(errors) > 1
        and errors[-1].startswith("at ")
        and re.search(r"\.py:\d+in\S+$", "".join(errors[-1].split()))
    ):
        errors.pop()
    return errors[-1] or last_line


def _summarize_child_output(
    *,
    index: int,
    prompt: str,
    duration_s: float,
    returncode: int,
    stdout: str,
    stderr: str,
) -> dict[str, Any]:
    tokens = 0
    tool_calls = 0
    exit_reason = "done" if returncode == 0 else "error"

    for event in _iter_json_events(stdout):
        metadata = event.get("metadata")
        if isinstance(metadata, dict):
            tokens += _usage_tokens(metadata)

        if event.get("type") != "message":
            continue

        # Batch starts the same-version child, whose chat loop tags step stops.
        # Do not infer control flow from legacy display text or tool results.
        # A stop followed by a child failure must still report the failure.
        if (
            returncode == 0
            and event.get("role") == "system"
            and not event.get("call_id")
            and isinstance(metadata, dict)
            and metadata.get("max_steps_stop") is True
        ):
            exit_reason = "max_turns"

        # Prompts and tool output can contain code blocks that nobody called.
        content = event.get("content")
        if event.get("role") == "assistant" and isinstance(content, str):
            tool_format = (
                metadata.get("tool_format") if isinstance(metadata, dict) else None
            )
            tool_calls += _count_tool_calls(content, tool_format)

    record: dict[str, Any] = {
        "index": index,
        "prompt": prompt,
        "exit_reason": exit_reason,
        "tokens": tokens,
        "duration_s": round(duration_s, 3),
        "tool_calls": tool_calls,
    }
    if returncode != 0:
        record["returncode"] = returncode
        if error := _error_from_stderr(stderr):
            record["error"] = error
    return record


def _as_text(output: str | bytes | None) -> str:
    # TimeoutExpired holds bytes also when the pipes were opened as text.
    if isinstance(output, bytes):
        return output.decode("utf-8", errors="replace")
    return output or ""


def _run_child(
    cmd: list[str], *, env: dict[str, str], timeout: float
) -> tuple[subprocess.CompletedProcess[str], bool]:
    """Run ``cmd``, returning its result and whether it timed out.

    ``subprocess.run`` kills the child on timeout. That leaves the command its
    shell tool was running alive, next to the prompts that follow, so ask the
    child to stop first: it then ends its own commands.
    """
    with subprocess.Popen(
        cmd,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=env,
    ) as process:
        timed_out = False
        try:
            try:
                stdout, stderr = process.communicate(timeout=timeout)
            except subprocess.TimeoutExpired:
                # Something it left running can hold the pipes of a child that
                # has long finished: that is no timeout.
                timed_out = process.poll() is None
                process.terminate()
                try:
                    stdout, stderr = process.communicate(
                        timeout=STOP_GRACE_S if timed_out else 0
                    )
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
                    try:
                        stdout, stderr = process.communicate(timeout=1)
                    except subprocess.TimeoutExpired as expired:
                        # Something it started still holds the pipes open.
                        # Don't wait for that: keep what was read until now.
                        stdout = _as_text(expired.stdout)
                        stderr = _as_text(expired.stderr)
        except BaseException:
            # Ctrl-C: it has to end its own commands here too.
            process.terminate()
            try:
                with contextlib.suppress(subprocess.TimeoutExpired):
                    process.wait(timeout=STOP_GRACE_S)
            finally:
                process.kill()
            raise
    result = subprocess.CompletedProcess(cmd, process.returncode, stdout, stderr)
    return result, timed_out


def _run_one_prompt(
    *,
    index: int,
    prompt: str,
    model: str | None,
    max_turns: int,
    timeout: float,
) -> dict[str, Any]:
    env = os.environ.copy()
    env["GPTME_MAX_STEPS"] = str(max_turns)

    cmd = [
        sys.executable,
        "-m",
        "gptme",
        "--non-interactive",
        "--output-format",
        "json",
        "--no-stream",
    ]
    if model is not None:
        cmd.extend(["--model", model])
    cmd.extend(["--", prompt])

    start = time.monotonic()
    try:
        completed, timed_out = _run_child(cmd, env=env, timeout=timeout)
    except (OSError, ValueError) as error:
        duration_s = time.monotonic() - start
        return {
            "index": index,
            "prompt": prompt,
            "exit_reason": "error",
            "tokens": 0,
            "duration_s": round(duration_s, 3),
            "tool_calls": 0,
            "error": str(error),
            "returncode": None,
        }

    duration_s = time.monotonic() - start
    record = _summarize_child_output(
        index=index,
        prompt=prompt,
        duration_s=duration_s,
        returncode=completed.returncode,
        stdout=completed.stdout,
        stderr=completed.stderr,
    )
    if timed_out:
        record["exit_reason"] = "timeout"
        record["error"] = f"timed out after {timeout:g}s"
        record["returncode"] = None
    return record


@click.command("batch")
@click.option(
    "--model",
    default=None,
    callback=_validate_model_param,
    help="Model override for every prompt.",
)
@click.option(
    "--max-turns",
    default=20,
    show_default=True,
    type=click.IntRange(min=1),
    help="Maximum gptme response/tool steps per prompt.",
)
@click.option(
    "--timeout",
    default=120.0,
    show_default=True,
    type=click.FloatRange(min=0.1),
    help="Per-prompt timeout in seconds.",
)
@click.option(
    "--jsonl-only",
    is_flag=True,
    help="Suppress progress output on stderr.",
)
def batch_cmd(
    model: str | None,
    max_turns: int,
    timeout: float,
    jsonl_only: bool,
) -> None:
    """Run stdin prompts as fresh non-interactive gptme sessions."""
    prompts = _read_prompts(sys.stdin)

    for index, prompt in enumerate(prompts):
        record = _run_one_prompt(
            index=index,
            prompt=prompt,
            model=model,
            max_turns=max_turns,
            timeout=timeout,
        )
        click.echo(json.dumps(record, sort_keys=True))
        if not jsonl_only:
            click.echo(
                f"[{index + 1}/{len(prompts)}] "
                f"{record['exit_reason']} ({record['duration_s']:.1f}s)",
                err=True,
            )
