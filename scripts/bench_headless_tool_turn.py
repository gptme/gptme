#!/usr/bin/env python3
"""Benchmark a complete headless gptme tool turn against a local streaming stub.

The startup benchmark times ``gptme '/exit'``; it cannot see latency *between*
inference requests, a redundant completion turn, or a tokenizer download on the
first tool result. This benchmark runs a fresh ``gptme -n`` process per sample
against an in-process OpenAI-compatible stub (gptme/gptme#6315):

* the stub serves a model catalog advertising ``parallel_tool_calls`` and
  streams native tool calls (SSE), so no provider credentials or external
  inference are involved;
* the first response asks for three ``read`` calls on three fixture files, the
  second returns plain final text, and a third request (the default headless
  mode's completion turn) is answered with a ``complete`` call;
* every other connection to the outside goes through an *egress trap*
  (``HTTP(S)_PROXY``) that records and refuses it, so a missing tokenizer
  vocabulary cannot silently turn the offline benchmark into a download.

Scenarios (each sample is a fresh process with fresh, temporary state):

    control         plain-text answer, no tool calls     -> 1 inference request
    tools-default   3 reads, answer, completion turn     -> 3 inference requests
    tools-answer    same with ``--stop-on-answer``       -> 2 inference requests

Request counts, the exact stage sequence, tool results and final output are
hard assertions. Timings are reported as medians only; there are deliberately
no timing thresholds until runner variance is understood.

Each sample also reports the gptme process's CPU seconds and peak memory (read
per child from ``wait4``, so no sample inherits an earlier one's maximum).
``--max-peak-rss-mb`` fails the run when any measured sample (warmups excluded)
peaks above the limit, and
``--compare-to`` prints an earlier report's medians next to this run's. Memory
is stable to a few MB between runs, which is why it has a limit and CPU does
not.

    python scripts/bench_headless_tool_turn.py --samples 5 --output headless.json

Phases:

1. *cold setup* (measured separately): compile bytecode for the gptme package
   and load the tokenizer into a fresh cache, network permitted.
2. *offline check*: an isolated run with an empty tokenizer cache must hit the
   egress trap (proves the trap would catch a download), unless
   ``--skip-offline-check``.
3. *samples*: isolated runs with the vetted cache copied read-only,
   ``PYTHONDONTWRITEBYTECODE=1`` and zero permitted egress.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import platform
import shutil
import signal
import stat
import statistics
import subprocess
import sys
import sysconfig
import tempfile
import threading
import time
from dataclasses import asdict, dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

MODEL_ID = "bench/headless-stub"
MODEL = f"openrouter/{MODEL_ID}"
STUB_KEY = "bench-stub-not-a-secret"
FINAL_MARKER = "BENCH-FINAL-ANSWER"
FIXTURES = {
    "alpha.txt": "alpha fixture token BENCH-ALPHA-7f3a\n",
    "beta.txt": "beta fixture token BENCH-BETA-91c2\n",
    "gamma.txt": "gamma fixture token BENCH-GAMMA-04de\n",
}
FIXTURE_TOKENS = ["BENCH-ALPHA-7f3a", "BENCH-BETA-91c2", "BENCH-GAMMA-04de"]
PROMPT = "Read alpha.txt, beta.txt and gamma.txt and report the token in each."
CONTROL_PROMPT = "Say hello."

# Env vars a developer machine may set that would leak credentials or redirect
# traffic. The child env is built from an allowlist, so these are dropped
# anyway; listed for the assertion that none are forwarded.
_ENV_PASSTHROUGH = ("PATH", "LANG", "LC_ALL", "TZ", "SYSTEMROOT", "TMPDIR")


@dataclass(frozen=True)
class Scenario:
    name: str
    tools: bool
    stop_on_answer: bool
    # The exact stub stage served for each inference request, in order.
    expected_stages: tuple[str, ...]

    @property
    def expected_inference(self) -> int:
        return len(self.expected_stages)


SCENARIOS = {
    s.name: s
    for s in (
        Scenario(
            "control", tools=False, stop_on_answer=True, expected_stages=("answer",)
        ),
        Scenario(
            "tools-default",
            tools=True,
            stop_on_answer=False,
            expected_stages=("tools", "answer", "complete"),
        ),
        Scenario(
            "tools-answer",
            tools=True,
            stop_on_answer=True,
            expected_stages=("tools", "answer"),
        ),
    )
}


# --------------------------------------------------------------------------- stub
@dataclass
class Request:
    kind: str  # catalog | inference | auxiliary | unexpected
    method: str
    path: str
    arrived: float
    done: float = 0.0
    stage: str = ""
    tool_results: list[str] = field(default_factory=list)
    tool_call_ids: list[str | None] = field(default_factory=list)


class StubState:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.scenario: Scenario | None = None
        self.requests: list[Request] = []

    def reset(self, scenario: Scenario) -> None:
        with self.lock:
            self.scenario = scenario
            self.requests = []

    def record(self, req: Request) -> None:
        with self.lock:
            self.requests.append(req)


def _catalog() -> dict:
    return {
        "object": "list",
        "data": [
            {
                "id": MODEL_ID,
                "name": "Headless benchmark stub",
                "context_length": 128_000,
                "top_provider": {"max_completion_tokens": 4096},
                "pricing": {"prompt": "0", "completion": "0"},
                "architecture": {"input_modalities": ["text"]},
                "supported_parameters": ["tools", "tool_choice", "parallel_tool_calls"],
            }
        ],
    }


def _message_text(content) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(
            part.get("text", "") for part in content if isinstance(part, dict)
        )
    return ""


def _plan(body: dict, scenario: Scenario) -> tuple[str, list[str]]:
    """Decide the next stub reply from the conversation so far.

    Returns (stage, tool_results seen). Stages: ``tools`` (emit three reads),
    ``answer`` (final text), ``complete`` (emit a complete call).
    """
    messages = body.get("messages", [])
    tool_results = [
        _message_text(m.get("content")) for m in messages if m.get("role") == "tool"
    ]
    answered = any(
        m.get("role") == "assistant" and FINAL_MARKER in _message_text(m.get("content"))
        for m in messages
    )
    if answered:
        return "complete", tool_results
    if scenario.tools and not tool_results:
        return "tools", tool_results
    return "answer", tool_results


def _chunk(delta: dict, finish: str | None = None) -> dict:
    return {
        "id": "chatcmpl-bench",
        "object": "chat.completion.chunk",
        "created": 0,
        "model": MODEL_ID,
        "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
    }


def _tool_call(index: int, call_id: str, name: str, args: dict) -> dict:
    return {
        "index": index,
        "id": call_id,
        "type": "function",
        "function": {"name": name, "arguments": json.dumps(args)},
    }


def _reply_chunks(stage: str) -> list[dict]:
    if stage == "tools":
        chunks = [_chunk({"role": "assistant", "content": ""})]
        for i, fname in enumerate(FIXTURES):
            call = _tool_call(i, f"call_read_{i}", "read", {"path": fname})
            # split arguments over two deltas, as real providers stream them
            args = call["function"]["arguments"]
            head = dict(call, function={"name": "read", "arguments": args[:5]})
            tail = {"index": i, "function": {"arguments": args[5:]}}
            chunks += [_chunk({"tool_calls": [head]}), _chunk({"tool_calls": [tail]})]
        return [*chunks, _chunk({}, "tool_calls")]
    if stage == "complete":
        call = _tool_call(0, "call_complete_0", "complete", {})
        return [
            _chunk({"role": "assistant", "content": ""}),
            _chunk({"tool_calls": [call]}),
            _chunk({}, "tool_calls"),
        ]
    text = f"{FINAL_MARKER}: " + ", ".join(FIXTURE_TOKENS)
    return [
        _chunk({"role": "assistant", "content": ""}),
        _chunk({"content": text[:20]}),
        _chunk({"content": text[20:]}),
        _chunk({}, "stop"),
    ]


_USAGE = {"prompt_tokens": 100, "completion_tokens": 20, "total_tokens": 120}


def make_stub_handler(state: StubState) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format, *args):
            pass

        def _json(self, code: int, payload: dict) -> None:
            data = json.dumps(payload).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
            self.wfile.flush()

        # Each request is recorded on arrival, before any response byte is
        # written: a client may return (or exit) as soon as it has read the
        # response, so recording afterwards could race the reader.
        def do_GET(self) -> None:
            catalog = self.path.rstrip("/").endswith("/models")
            req = Request(
                "catalog" if catalog else "unexpected",
                "GET",
                self.path,
                time.monotonic(),
            )
            state.record(req)
            if catalog:
                self._json(200, _catalog())
            else:
                self._json(404, {"error": "unexpected path"})
            req.done = time.monotonic()

        def do_POST(self) -> None:
            arrived = time.monotonic()
            length = int(self.headers.get("Content-Length") or 0)
            raw = self.rfile.read(length) or b"{}"
            # Path check first, then parse: a POST that is not JSON is an
            # unexpected request to count, not a handler crash.
            scenario = state.scenario
            body = None
            if self.path.endswith("/chat/completions") and scenario is not None:
                try:
                    body = json.loads(raw)
                except ValueError:
                    pass
            if scenario is None or not isinstance(body, dict):
                req = Request("unexpected", "POST", self.path, arrived)
                state.record(req)
                self._json(404, {"error": "unexpected request"})
                req.done = time.monotonic()
                return
            # Main-loop requests carry tool schemas (when tools are enabled)
            # and stream; auxiliary work (naming, summaries) does not.
            main = bool(body.get("stream")) and (
                bool(body.get("tools")) or not scenario.tools
            )
            kind = "inference" if main else "auxiliary"
            stage, results = _plan(body, scenario)
            req = Request(kind, "POST", self.path, arrived, stage=stage)
            req.tool_results = results
            req.tool_call_ids = [
                m.get("tool_call_id")
                for m in body.get("messages", [])
                if m.get("role") == "tool"
            ]
            if not main:
                stage = "auxiliary"
                req.stage = stage
            state.record(req)
            if not main:
                self._json(
                    200,
                    {
                        "id": "chatcmpl-bench-aux",
                        "object": "chat.completion",
                        "created": 0,
                        "model": MODEL_ID,
                        "choices": [
                            {
                                "index": 0,
                                "message": {
                                    "role": "assistant",
                                    "content": "benchmark-run",
                                },
                                "finish_reason": "stop",
                            }
                        ],
                        "usage": _USAGE,
                    },
                )
            else:
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Connection", "close")
                self.end_headers()
                chunks = _reply_chunks(stage)
                usage: dict = dict(_chunk({}), choices=[], usage=_USAGE)
                for c in [*chunks, usage]:
                    self.wfile.write(f"data: {json.dumps(c)}\n\n".encode())
                    self.wfile.flush()
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()
                self.close_connection = True
            req.done = time.monotonic()

    return Handler


# --------------------------------------------------------------------------- egress trap
class EgressTrap:
    """An HTTP(S) proxy that records every connection attempt and refuses it."""

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.attempts: list[str] = []
        trap = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, format, *args):
                pass

            def _refuse(self) -> None:
                with trap.lock:
                    trap.attempts.append(f"{self.command} {self.path}")
                self.send_response(403, "benchmark egress blocked")
                self.send_header("Content-Length", "0")
                self.send_header("Connection", "close")
                self.end_headers()
                self.close_connection = True

            do_CONNECT = do_GET = do_POST = do_HEAD = _refuse

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def take(self) -> list[str]:
        with self.lock:
            attempts, self.attempts = self.attempts, []
        return attempts


# --------------------------------------------------------------------------- runner
def gptme_command(args: argparse.Namespace) -> list[str]:
    if args.gptme:
        exe = args.gptme
        # Each child runs with cwd set to its temporary workspace, where a
        # relative path like ``.venv/bin/gptme`` no longer exists. Anchor any
        # path with a directory component to the caller's cwd; a bare name
        # keeps its ordinary PATH lookup. join, not abspath: normalizing
        # ``link/..`` lexically could name a different file than the kernel
        # (and the caller's shell) would resolve.
        if os.sep in exe or (os.altsep and os.altsep in exe):
            exe = os.path.join(os.getcwd(), exe)
        return [exe]
    exe = Path(sys.executable).with_name("gptme")
    if exe.exists():
        return [str(exe)]
    return [sys.executable, "-m", "gptme"]


def child_env(
    root: Path, stub_url: str, trap_url: str, tiktoken_cache: Path, *, offline: bool
) -> dict[str, str]:
    env = {k: os.environ[k] for k in _ENV_PASSTHROUGH if k in os.environ}
    home = root / "home"
    for d in (home, root / "config", root / "data", root / "cache", root / "state"):
        d.mkdir(parents=True, exist_ok=True)
    env.update(
        HOME=str(home),
        XDG_CONFIG_HOME=str(root / "config"),
        XDG_DATA_HOME=str(root / "data"),
        XDG_CACHE_HOME=str(root / "cache"),
        XDG_STATE_HOME=str(root / "state"),
        LLM_PROXY_URL=stub_url,
        LLM_PROXY_API_KEY=STUB_KEY,
        TIKTOKEN_CACHE_DIR=str(tiktoken_cache),
        PYTHONUNBUFFERED="1",
        GPTME_CHECK_UPDATES="false",
        NO_COLOR="1",
        TERM="dumb",
    )
    if offline:
        env.update(
            HTTP_PROXY=trap_url,
            HTTPS_PROXY=trap_url,
            http_proxy=trap_url,
            https_proxy=trap_url,
            ALL_PROXY=trap_url,
            all_proxy=trap_url,
            NO_PROXY="127.0.0.1",
            no_proxy="127.0.0.1",
            PYTHONDONTWRITEBYTECODE="1",
        )
    return env


@dataclass(frozen=True)
class Usage:
    """What the gptme process (and anything it waited for) cost the machine."""

    cpu_user_s: float | None = None
    cpu_sys_s: float | None = None
    peak_rss_mb: float | None = None

    @property
    def cpu_s(self) -> float | None:
        if self.cpu_user_s is None or self.cpu_sys_s is None:
            return None
        return round(self.cpu_user_s + self.cpu_sys_s, 4)


def rss_mb(ru_maxrss: int, platform_name: str | None = None) -> float:
    """``ru_maxrss`` is KiB on Linux and bytes on macOS."""
    divisor = 1024 * 1024 if (platform_name or sys.platform) == "darwin" else 1024
    return round(ru_maxrss / divisor, 1)


def run_measured(
    cmd: list[str],
    *,
    cwd: Path,
    env: dict[str, str],
    timeout: float,
) -> tuple[int, str, Usage]:
    """Run ``cmd`` like ``subprocess.run`` and also return its CPU and peak RSS.

    ``subprocess`` discards the rusage that ``wait4`` returns, so the child is
    reaped here. ``RUSAGE_CHILDREN`` would be a running maximum over every earlier
    sample; ``wait4`` is per child. Output goes to a file so no reader thread is
    needed while polling. Without ``wait4`` (Windows) usage is all ``None``.

    On Linux the peak is never below the caller's own size: the child starts as a
    copy of it and exec keeps the high-water mark. This script stays far smaller
    than gptme; a caller that does not would read its own memory here.
    """
    with tempfile.TemporaryFile() as out:
        proc = subprocess.Popen(
            cmd,
            cwd=cwd,
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=out,
            stderr=subprocess.STDOUT,
        )
        timed_out = False
        usage = Usage()
        if not hasattr(os, "wait4"):
            try:
                returncode = proc.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                proc.kill()
                returncode = proc.wait()
                timed_out = True
            except BaseException:  # interrupted: leave no child behind
                proc.kill()
                proc.wait()
                raise
        else:
            # A blocking wait4 in a helper thread reaps at the true exit time;
            # polling with WNOHANG would add 0-10 ms to every sample's wall and
            # shutdown time.
            reaped: list[tuple[int, int, Any]] = []
            reap_error: list[BaseException] = []

            def reap() -> None:
                try:
                    reaped.append(os.wait4(proc.pid, 0))
                except BaseException as e:  # surfaced on the caller's thread
                    reap_error.append(e)

            def kill_and_reap() -> None:
                try:
                    # Not proc.kill(): it polls, and could reap the child that
                    # the helper thread is waiting for.
                    os.kill(proc.pid, signal.SIGKILL)
                except ProcessLookupError:  # exited just now; already reaped
                    pass
                reaper.join()

            reaper = threading.Thread(target=reap, daemon=True)
            reaper.start()
            try:
                reaper.join(timeout)
            except BaseException:  # interrupted: leave no child behind
                if reaper.is_alive():
                    kill_and_reap()
                raise
            if reaper.is_alive():
                timed_out = True
                kill_and_reap()
            if reap_error:
                raise reap_error[0]
            _, status, ru = reaped[0]
            proc.returncode = os.waitstatus_to_exitcode(status)  # Popen never waited
            returncode = proc.returncode
            usage = Usage(
                cpu_user_s=round(ru.ru_utime, 4),
                cpu_sys_s=round(ru.ru_stime, 4),
                peak_rss_mb=rss_mb(ru.ru_maxrss),
            )
        out.seek(0)
        text = out.read().decode(errors="replace")
    if timed_out:
        return -1, f"TIMEOUT after {timeout}s\n{text}", usage
    return returncode, text, usage


@dataclass
class Sample:
    scenario: str
    returncode: int
    wall_s: float
    launch_to_first_inference_s: float | None
    first_response_to_next_request_s: float | None
    answer_to_completion_request_s: float | None
    time_to_final_answer_s: float | None
    shutdown_s: float | None
    inference_requests: int
    auxiliary_requests: int
    catalog_requests: int
    unexpected_requests: int
    egress_attempts: int
    egress_targets: list[str]
    failures: list[str]
    cpu_s: float | None = None
    cpu_user_s: float | None = None
    cpu_sys_s: float | None = None
    peak_rss_mb: float | None = None


def run_sample(
    args: argparse.Namespace,
    scenario: Scenario,
    state: StubState,
    trap: EgressTrap,
    stub_url: str,
    tiktoken_cache: Path,
    *,
    offline: bool = True,
) -> tuple[Sample, str]:
    with tempfile.TemporaryDirectory(prefix="gptme-bench-headless-") as tmp:
        root = Path(tmp)
        workspace = root / "workspace"
        workspace.mkdir()
        for name, content in FIXTURES.items():
            (workspace / name).write_text(content, encoding="utf-8")
        env = child_env(root, stub_url, trap.url, tiktoken_cache, offline=offline)
        cmd = [
            *gptme_command(args),
            "-n",
            "--model",
            MODEL,
            "--tool-format",
            "tool",
            "--tools",
            "read" if scenario.tools else "none",
        ]
        if scenario.stop_on_answer:
            cmd.append("--stop-on-answer")
        cmd += ["--", PROMPT if scenario.tools else CONTROL_PROMPT]

        state.reset(scenario)
        trap.take()
        t0 = time.monotonic()
        returncode, output, usage = run_measured(
            cmd, cwd=workspace, env=env, timeout=args.timeout
        )
        t_exit = time.monotonic()
        log_text = "".join(
            p.read_text(errors="replace", encoding="utf-8")
            for p in root.rglob("conversation.jsonl")
        )

    # A handler stamps ``done`` just after its last write; give a straggler a
    # moment. An interrupted response may remain unset after the deadline;
    # gap() excludes those timestamps rather than reporting clock-sized gaps.
    deadline = time.monotonic() + 2
    while True:
        with state.lock:
            reqs = list(state.requests)
        if all(r.done for r in reqs) or time.monotonic() > deadline:
            break
        time.sleep(0.01)
    egress = trap.take()
    inference = sorted(
        (r for r in reqs if r.kind == "inference"), key=lambda r: r.arrived
    )
    by_kind = {
        k: sum(r.kind == k for r in reqs)
        for k in ("auxiliary", "catalog", "unexpected")
    }

    failures: list[str] = []
    if returncode != 0:
        failures.append(f"exit code {returncode}")
    stages = [r.stage for r in inference]
    if len(inference) != scenario.expected_inference:
        failures.append(
            f"expected {scenario.expected_inference} inference requests, "
            f"got {len(inference)} ({stages})"
        )
    elif stages != list(scenario.expected_stages):
        # The right count is not enough: e.g. resending the tool-result payload
        # instead of the completion request is ``tools, answer, answer``.
        failures.append(
            f"expected inference stages {list(scenario.expected_stages)}, got {stages}"
        )
    if by_kind["unexpected"]:
        failures.append(f"{by_kind['unexpected']} unexpected stub requests")
    if offline and egress:
        failures.append(f"egress attempted: {egress}")
    if scenario.tools and len(inference) >= 2:
        results = inference[1].tool_results
        if len(results) != len(FIXTURES):
            failures.append(f"expected {len(FIXTURES)} tool results, got {results}")
        call_ids = inference[1].tool_call_ids
        expected_ids = [f"call_read_{i}" for i in range(len(FIXTURES))]
        if sorted(call_id or "" for call_id in call_ids) != sorted(expected_ids):
            failures.append(f"expected tool call IDs {expected_ids}, got {call_ids}")
        # Match by call ID, not response order: parallel reads may finish in
        # any order, but each result must carry its own fixture's token.
        for call_id, token in zip(expected_ids, FIXTURE_TOKENS):
            matches = [r for cid, r in zip(call_ids, results) if cid == call_id]
            if len(matches) != 1 or token not in matches[0]:
                failures.append(f"tool result {call_id} missing {token}")
    answer_req = next((r for r in inference if r.stage == "answer"), None)
    if answer_req is None:
        failures.append("no final-answer request served")
    if FINAL_MARKER not in output and FINAL_MARKER not in log_text:
        failures.append("final answer missing from output and log")

    def gap(a: float | None, b: float | None) -> float | None:
        return None if not a or not b else round(b - a, 4)

    sample = Sample(
        scenario=scenario.name,
        returncode=returncode,
        wall_s=round(t_exit - t0, 4),
        launch_to_first_inference_s=gap(
            t0, inference[0].arrived if inference else None
        ),
        first_response_to_next_request_s=(
            gap(inference[0].done, inference[1].arrived)
            if len(inference) >= 2
            else None
        ),
        answer_to_completion_request_s=(
            gap(answer_req.done, inference[-1].arrived)
            if answer_req is not None and inference[-1].stage == "complete"
            else None
        ),
        time_to_final_answer_s=gap(t0, answer_req.done if answer_req else None),
        shutdown_s=gap(inference[-1].done if inference else None, t_exit),
        cpu_s=usage.cpu_s,
        cpu_user_s=usage.cpu_user_s,
        cpu_sys_s=usage.cpu_sys_s,
        peak_rss_mb=usage.peak_rss_mb,
        inference_requests=len(inference),
        auxiliary_requests=by_kind["auxiliary"],
        catalog_requests=by_kind["catalog"],
        unexpected_requests=by_kind["unexpected"],
        egress_attempts=len(egress),
        egress_targets=sorted(set(egress)),
        failures=failures,
    )
    return sample, output


def compile_bytecode() -> float:
    """Warm bytecode regardless of how the tokenizer cache is supplied."""
    # Located, not imported: this process has to stay small (see run_measured).
    spec = importlib.util.find_spec("gptme")
    assert spec is not None and spec.origin is not None

    # The measured runs set PYTHONDONTWRITEBYTECODE, so anything not compiled
    # here would be recompiled in memory on every sample. uv does not compile
    # on install, and gptme itself may be an editable install outside purelib.
    pkg = Path(spec.origin).parent
    purelib = sysconfig.get_paths()["purelib"]
    t0 = time.monotonic()
    # Some vendored test files in dependencies fail to compile; that is fine.
    subprocess.run(
        [sys.executable, "-m", "compileall", "-q", "-j", "0", str(pkg), purelib],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        check=False,
    )
    return round(time.monotonic() - t0, 4)


def cold_setup(args: argparse.Namespace, cache: Path) -> dict:
    """Compile gptme bytecode and fetch the tokenizer (network permitted)."""
    bytecode_compile_s = compile_bytecode()
    t1 = time.monotonic()
    env = dict(os.environ, TIKTOKEN_CACHE_DIR=str(cache))
    code = (
        "from gptme.util.tokens import get_tokenizer;"
        f"enc = get_tokenizer({MODEL!r});"
        "assert enc is not None, 'tokenizer unavailable';"
        "print(enc.name)"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    t2 = time.monotonic()
    if proc.returncode != 0:
        raise SystemExit(f"tokenizer warmup failed:\n{proc.stdout}{proc.stderr}")
    files = sorted(p.name for p in cache.iterdir())
    if not files:
        raise SystemExit("tokenizer warmup left the cache empty")
    return {
        "bytecode_compile_s": bytecode_compile_s,
        "tokenizer_warm_s": round(t2 - t1, 4),
        "encoding": proc.stdout.strip(),
        "tokenizer_cache_files": files,
    }


def make_read_only(src: Path, dst: Path) -> None:
    shutil.copytree(src, dst)
    for p in [*dst.rglob("*"), dst]:
        mode = p.stat().st_mode
        p.chmod(mode & ~(stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH))


def summarize(samples: list[Sample]) -> dict:
    keys = [
        "launch_to_first_inference_s",
        "first_response_to_next_request_s",
        "answer_to_completion_request_s",
        "time_to_final_answer_s",
        "shutdown_s",
        "wall_s",
    ]
    out: dict[str, float | int | list[int] | None] = {"samples": len(samples)}
    for k in keys:
        values = [getattr(s, k) for s in samples if getattr(s, k) is not None]
        out[f"{k}_median"] = round(statistics.median(values), 4) if values else None
    cpu = [s.cpu_s for s in samples if s.cpu_s is not None]
    rss = [s.peak_rss_mb for s in samples if s.peak_rss_mb is not None]
    out["cpu_s_median"] = round(statistics.median(cpu), 3) if cpu else None
    out["peak_rss_mb_median"] = round(statistics.median(rss), 1) if rss else None
    out["peak_rss_mb_max"] = max(rss) if rss else None
    for k in ("inference_requests", "auxiliary_requests", "catalog_requests"):
        out[k] = sorted({getattr(s, k) for s in samples})
    return out


def memory_failures(samples: list[dict], limit_mb: float) -> list[str]:
    """One failure per scenario whose highest sample went over ``limit_mb``.

    A sample with no reading (no ``wait4`` on this system) is not a failure:
    the gate is there to catch growth, and says nothing when it cannot see.
    """
    worst: dict[str, float] = {}
    for sample in samples:
        rss = sample.get("peak_rss_mb")
        if rss is not None:
            name = sample["scenario"]
            worst[name] = max(worst.get(name, 0.0), rss)
    return [
        f"{name}: peak memory {rss:.1f} MB is over the {limit_mb:g} MB limit"
        for name, rss in worst.items()
        if rss > limit_mb
    ]


def load_comparison(path: Path) -> dict | None:
    """An earlier report's scenarios for the comparison table, or None.

    A stale, truncated or hand-edited artifact degrades to no comparison
    instead of failing the run.
    """
    try:
        earlier = json.loads(path.read_text(encoding="utf-8"))
        scenarios = earlier["scenarios"]
        if not isinstance(scenarios, dict) or not all(
            isinstance(v, dict) for v in scenarios.values()
        ):
            raise ValueError("'scenarios' is not a mapping of mappings")
        commit = earlier.get("commit")
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as e:
        print(f"could not read {path}: {e}", file=sys.stderr)
        return None
    return {
        "label": f"the earlier run ({str(commit)[:10]})"
        if commit
        else "the earlier run",
        "scenarios": scenarios,
    }


def markdown(report: dict) -> str:
    def fmt(v, digits: int = 3) -> str:
        if not isinstance(v, (int, float)) or isinstance(v, bool):
            return "–"  # None, or junk from a hand-edited comparison report
        return f"{v:.{digits}f}"

    lines = [
        "### Headless tool-turn benchmark (medians, seconds)",
        "",
        (
            "| scenario | launch→1st req | 1st resp→next req "
            "| answer→completion req | →final answer | shutdown | wall "
            "| inference/aux reqs |"
        ),
        "|---|---|---|---|---|---|---|---|",
    ]
    for name, s in report["scenarios"].items():
        lines.append(
            f"| {name} | {fmt(s['launch_to_first_inference_s_median'])} "
            f"| {fmt(s['first_response_to_next_request_s_median'])} "
            f"| {fmt(s['answer_to_completion_request_s_median'])} "
            f"| {fmt(s['time_to_final_answer_s_median'])} "
            f"| {fmt(s['shutdown_s_median'])} | {fmt(s['wall_s_median'])} "
            f"| {s['inference_requests']}/{s['auxiliary_requests']} |"
        )
    lines += [
        "",
        "### Cost of the gptme process (CPU seconds, peak memory in MB)",
        "",
        "| scenario | CPU median | peak RSS median | peak RSS max | limit |",
        "|---|---|---|---|---|",
    ]
    limit = report.get("max_peak_rss_mb")
    for name, s in report["scenarios"].items():
        lines.append(
            f"| {name} | {fmt(s['cpu_s_median'])} "
            f"| {fmt(s['peak_rss_mb_median'], 1)} | {fmt(s['peak_rss_mb_max'], 1)} "
            f"| {'–' if limit is None else limit} |"
        )
    last = report.get("compared_to")
    if last:
        lines += ["", f"Same numbers on {last['label']}:", ""]
        lines += ["| scenario | CPU median | peak RSS median |", "|---|---|---|"]
        for name, s in last["scenarios"].items():
            lines.append(
                f"| {name} | {fmt(s.get('cpu_s_median'))} "
                f"| {fmt(s.get('peak_rss_mb_median'), 1)} |"
            )
    cold = report["cold_setup"]
    lines += [
        "",
        (
            f"Cold setup (separate): bytecode compile "
            f"{cold['bytecode_compile_s']:.3f}s, tokenizer warm "
            f"{cold['tokenizer_warm_s']:.3f}s ({cold['encoding']})."
        ),
    ]
    check = report.get("offline_check")
    if check:
        lines.append(
            f"Offline check: empty tokenizer cache hit the egress trap "
            f"{check['egress_attempts']} time(s) "
            f"({', '.join(check['egress_targets'])}) — trap verified."
        )
    return "\n".join(lines) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--samples", type=int, default=5)
    ap.add_argument("--warmup", type=int, default=1, help="unmeasured runs/scenario")
    ap.add_argument(
        "--scenario",
        action="append",
        choices=sorted(SCENARIOS),
        help="run only these scenarios (default: all)",
    )
    ap.add_argument("--gptme", help="gptme executable (default: next to python)")
    ap.add_argument("--timeout", type=float, default=120.0)
    ap.add_argument("--output", type=Path, help="write the JSON report here")
    ap.add_argument("--markdown", type=Path, help="append a markdown summary here")
    ap.add_argument(
        "--tiktoken-cache",
        type=Path,
        help="pre-populated tokenizer cache (skips the networked warmup)",
    )
    ap.add_argument(
        "--max-peak-rss-mb",
        type=float,
        help="fail when any measured sample's process peaks above this many MB of memory",
    )
    ap.add_argument(
        "--compare-to",
        type=Path,
        help="JSON report of an earlier run; its CPU and memory medians are "
        "printed next to this run's (reported only, never a failure)",
    )
    ap.add_argument("--skip-offline-check", action="store_true")
    ap.add_argument("-v", "--verbose", action="store_true")
    args = ap.parse_args()

    scenarios = [SCENARIOS[n] for n in (args.scenario or SCENARIOS)]
    state = StubState()
    stub = ThreadingHTTPServer(("127.0.0.1", 0), make_stub_handler(state))
    stub_url = f"http://127.0.0.1:{stub.server_address[1]}/v1"
    threading.Thread(target=stub.serve_forever, daemon=True).start()
    trap = EgressTrap()

    with tempfile.TemporaryDirectory(prefix="gptme-bench-cache-") as cache_tmp:
        cache_root = Path(cache_tmp)
        warm = cache_root / "warm"
        if args.tiktoken_cache:
            shutil.copytree(args.tiktoken_cache, warm)
            cold = {
                "bytecode_compile_s": compile_bytecode(),
                "tokenizer_warm_s": 0.0,
                "encoding": "provided",
                "tokenizer_cache_files": sorted(p.name for p in warm.iterdir()),
            }
        else:
            warm.mkdir()
            cold = cold_setup(args, warm)
        vetted = cache_root / "vetted"
        make_read_only(warm, vetted)
        report: dict = {
            "benchmark": "headless-tool-turn",
            "model": MODEL,
            "python": platform.python_version(),
            "platform": platform.platform(),
            # Which commit a stored report is about, for the history of artifacts.
            "commit": os.environ.get("GITHUB_SHA"),
            "run_id": os.environ.get("GITHUB_RUN_ID"),
            "cold_setup": cold,
            "scenarios": {},
            "samples": [],
            "warmups": [],
        }
        failures: list[str] = []

        if not args.skip_offline_check:
            empty = cache_root / "empty"
            empty.mkdir()
            empty.chmod(0o555)
            # Always a tool scenario: the tokenizer loads on the first tool result.
            sample, output = run_sample(
                args, SCENARIOS["tools-answer"], state, trap, stub_url, empty
            )
            report["offline_check"] = {
                "egress_attempts": sample.egress_attempts,
                "egress_targets": sample.egress_targets,
            }
            if sample.egress_attempts == 0:
                failures.append(
                    "offline check: an empty tokenizer cache produced no egress "
                    "attempt, so the trap cannot prove the vetted cache is used"
                )

        for scenario in scenarios:
            for i in range(args.warmup):
                sample, output = run_sample(
                    args, scenario, state, trap, stub_url, vetted
                )
                report["warmups"].append(asdict(sample))
                if sample.failures:
                    failures += [
                        f"{scenario.name} warmup[{i}]: {f}" for f in sample.failures
                    ]
                    print(output[-4000:], file=sys.stderr)
            samples = []
            for i in range(args.samples):
                sample, output = run_sample(
                    args, scenario, state, trap, stub_url, vetted
                )
                samples.append(sample)
                report["samples"].append(asdict(sample))
                if args.verbose:
                    print(json.dumps(asdict(sample)), file=sys.stderr)
                if sample.failures:
                    failures += [f"{scenario.name}[{i}]: {f}" for f in sample.failures]
                    print(output[-4000:], file=sys.stderr)
            report["scenarios"][scenario.name] = summarize(samples)
        for p in [*vetted.rglob("*"), vetted]:
            p.chmod(p.stat().st_mode | stat.S_IWUSR)  # let tempdir cleanup work
        empty = cache_root / "empty"
        if empty.exists():
            empty.chmod(0o755)

    stub.shutdown()
    trap.server.shutdown()
    if args.max_peak_rss_mb is not None:
        report["max_peak_rss_mb"] = args.max_peak_rss_mb
        failures += memory_failures(report["samples"], args.max_peak_rss_mb)
    if args.compare_to and args.compare_to.is_file():
        compared = load_comparison(args.compare_to)
        if compared:
            report["compared_to"] = compared
    report["failures"] = failures
    text = json.dumps(report, indent=2)
    if args.output:
        args.output.write_text(text + "\n", encoding="utf-8")
    md = markdown(report)
    if args.markdown:
        with args.markdown.open("a", encoding="utf-8") as f:
            f.write(md)
    print(md)
    if failures:
        print("FAILURES:\n  " + "\n  ".join(failures), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
