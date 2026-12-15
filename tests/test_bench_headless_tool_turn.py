"""Tests for the headless tool-turn benchmark fixture (gptme/gptme#6315).

The full benchmark launches gptme processes and runs in the Benchmark
workflow; these tests pin the stub's protocol and the egress trap so a fixture
regression fails fast instead of surfacing as a confusing count mismatch.
"""

import argparse
import importlib.util
import json
import subprocess
import sys
import threading
import time
from http.server import ThreadingHTTPServer
from pathlib import Path

import pytest
import requests

_SPEC = importlib.util.spec_from_file_location(
    "bench_headless_tool_turn",
    Path(__file__).parent.parent / "scripts" / "bench_headless_tool_turn.py",
)
assert _SPEC and _SPEC.loader
bench = importlib.util.module_from_spec(_SPEC)
sys.modules["bench_headless_tool_turn"] = bench  # dataclasses resolve the module
_SPEC.loader.exec_module(bench)

TOOLS = bench.SCENARIOS["tools-default"]
CONTROL = bench.SCENARIOS["control"]


def _tool_msg(text: str) -> dict:
    return {"role": "tool", "tool_call_id": "x", "content": text}


def test_plan_walks_tools_answer_complete() -> None:
    user = {"role": "user", "content": bench.PROMPT}
    assert bench._plan({"messages": [user]}, TOOLS)[0] == "tools"

    results = [_tool_msg(t) for t in bench.FIXTURE_TOKENS]
    stage, seen = bench._plan({"messages": [user, *results]}, TOOLS)
    assert stage == "answer"
    assert seen == bench.FIXTURE_TOKENS

    answer = {"role": "assistant", "content": f"{bench.FINAL_MARKER}: done"}
    nudge = {"role": "user", "content": "Are you done?"}
    msgs = [user, *results, answer, nudge]
    assert bench._plan({"messages": msgs}, TOOLS)[0] == "complete"

    # the tool-less control answers immediately
    assert bench._plan({"messages": [user]}, CONTROL)[0] == "answer"


def _reassemble(chunks: list[dict]) -> tuple[str, dict[int, dict]]:
    text = ""
    calls: dict[int, dict] = {}
    for c in chunks:
        delta = c["choices"][0]["delta"]
        text += delta.get("content") or ""
        for tc in delta.get("tool_calls", []):
            call = calls.setdefault(tc["index"], {"name": "", "arguments": ""})
            fn = tc.get("function", {})
            call["name"] += fn.get("name", "")
            call["arguments"] += fn.get("arguments", "")
    return text, calls


def test_reply_chunks_stream_three_parallel_reads() -> None:
    chunks = bench._reply_chunks("tools")
    _, calls = _reassemble(chunks)
    assert [calls[i]["name"] for i in sorted(calls)] == ["read"] * 3
    paths = [json.loads(calls[i]["arguments"])["path"] for i in sorted(calls)]
    assert paths == list(bench.FIXTURES)
    assert chunks[-1]["choices"][0]["finish_reason"] == "tool_calls"


def test_reply_chunks_answer_and_complete() -> None:
    text, calls = _reassemble(bench._reply_chunks("answer"))
    assert text.startswith(bench.FINAL_MARKER)
    assert all(t in text for t in bench.FIXTURE_TOKENS)
    assert not calls

    _, calls = _reassemble(bench._reply_chunks("complete"))
    assert [c["name"] for c in calls.values()] == ["complete"]


@pytest.fixture
def stub():
    state = bench.StubState()
    server = ThreadingHTTPServer(("127.0.0.1", 0), bench.make_stub_handler(state))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        yield state, f"http://127.0.0.1:{server.server_address[1]}/v1"
    finally:
        server.shutdown()
        server.server_close()


def test_stub_serves_catalog_and_classifies_requests(stub) -> None:
    state, url = stub
    state.reset(TOOLS)

    catalog = requests.get(f"{url}/models", timeout=5).json()
    (model,) = catalog["data"]
    assert model["id"] == bench.MODEL_ID
    assert "parallel_tool_calls" in model["supported_parameters"]

    body = {
        "model": bench.MODEL_ID,
        "stream": True,
        "tools": [{"type": "function", "function": {"name": "read"}}],
        "messages": [{"role": "user", "content": bench.PROMPT}],
    }
    resp = requests.post(f"{url}/messages/chat/completions", json=body, timeout=5)
    events = [
        line.removeprefix("data: ")
        for line in resp.text.splitlines()
        if line.startswith("data: ")
    ]
    assert events[-1] == "[DONE]"
    _, calls = _reassemble([json.loads(e) for e in events[:-1] if '"choices": [{' in e])
    assert len(calls) == 3

    # non-streaming tool-less work (e.g. naming) is auxiliary, not inference
    aux = requests.post(
        f"{url}/chat/completions",
        json={"model": bench.MODEL_ID, "messages": body["messages"]},
        timeout=5,
    )
    assert aux.json()["choices"][0]["message"]["content"]

    requests.get(f"{url}/elsewhere", timeout=5)
    # Requests are recorded on arrival, so the list is complete once the
    # client has its response; ``done`` is stamped just after the last write.
    with state.lock:
        kinds = [r.kind for r in state.requests]
    assert kinds == ["catalog", "inference", "auxiliary", "unexpected"]
    deadline = time.monotonic() + 5
    while not all(r.done for r in state.requests) and time.monotonic() < deadline:
        time.sleep(0.01)
    assert all(r.done >= r.arrived for r in state.requests)


def test_egress_trap_records_and_refuses() -> None:
    trap = bench.EgressTrap()
    try:
        proxies = {"http": trap.url, "https": trap.url}
        with pytest.raises(requests.exceptions.ProxyError):
            requests.get("https://example.invalid/vocab", proxies=proxies, timeout=5)
        resp = requests.get("http://example.invalid/x", proxies=proxies, timeout=5)
        assert resp.status_code == 403
        attempts = trap.take()
        assert attempts[0] == "CONNECT example.invalid:443"
        assert attempts[1].startswith("GET http://example.invalid/x")
        assert trap.take() == []
    finally:
        trap.server.shutdown()
        trap.server.server_close()


def test_child_env_has_no_inherited_credentials(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "sk-real")
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-real")
    env = bench.child_env(
        tmp_path, "http://stub/v1", "http://trap", tmp_path / "tk", offline=True
    )
    assert not {k for k in env if k.endswith("_API_KEY")} - {"LLM_PROXY_API_KEY"}
    assert env["LLM_PROXY_API_KEY"] == bench.STUB_KEY
    assert env["HTTPS_PROXY"] == env["https_proxy"] == "http://trap"
    assert env["PYTHONDONTWRITEBYTECODE"] == "1"
    assert env["HOME"].startswith(str(tmp_path))


def test_summarize_reports_medians_and_count_sets() -> None:
    def sample(wall: float, n: int):
        return bench.Sample(
            scenario="x",
            returncode=0,
            wall_s=wall,
            launch_to_first_inference_s=wall / 2,
            first_response_to_next_request_s=None,
            answer_to_completion_request_s=None,
            time_to_final_answer_s=wall,
            shutdown_s=0.1,
            inference_requests=n,
            auxiliary_requests=0,
            catalog_requests=1,
            unexpected_requests=0,
            egress_attempts=0,
            egress_targets=[],
            failures=[],
        )

    out = bench.summarize([sample(1.0, 2), sample(3.0, 2), sample(2.0, 2)])
    assert out["wall_s_median"] == 2.0
    assert out["first_response_to_next_request_s_median"] is None
    assert out["inference_requests"] == [2]


@pytest.mark.slow
@pytest.mark.parametrize(
    "scenario", list(bench.SCENARIOS.values()), ids=lambda s: s.name
)
def test_timeout_during_answer_does_not_report_unset_timestamps(
    tmp_path, monkeypatch, stub, scenario
) -> None:
    state, url = stub
    release = threading.Event()
    original_chunks = bench._reply_chunks

    def stalled_chunks(stage):
        release.wait(timeout=10)
        return original_chunks(stage)

    monkeypatch.setattr(bench, "_reply_chunks", stalled_chunks)
    body = {
        "stream": True,
        "messages": [{"role": "user", "content": bench.CONTROL_PROMPT}],
    }
    if scenario.tools:
        body["tools"] = [{"type": "function", "function": {"name": "read"}}]
        body["messages"] = [
            {"role": "user", "content": bench.PROMPT},
            *[_tool_msg(t) for t in bench.FIXTURE_TOKENS],
        ]
    child = tmp_path / "gptme"
    child.write_text(
        f"#!{sys.executable}\n"
        "import json, os, urllib.request\n"
        f"body = json.dumps({body!r}).encode()\n"
        "request = urllib.request.Request(\n"
        "    os.environ['LLM_PROXY_URL'] + '/chat/completions', data=body,\n"
        "    headers={'Content-Type': 'application/json'})\n"
        "urllib.request.urlopen(request).read()\n"
    )
    child.chmod(0o755)
    trap = bench.EgressTrap()
    try:
        args = argparse.Namespace(gptme=str(child), timeout=1)
        sample, output = bench.run_sample(
            args, scenario, state, trap, url, tmp_path / "cache"
        )
        assert "TIMEOUT" in output
        assert sample.returncode == -1
        assert sample.inference_requests == 1
        assert state.requests[0].done == 0.0
        assert sample.launch_to_first_inference_s is not None
        assert sample.time_to_final_answer_s is None
        assert sample.shutdown_s is None
        assert bench.summarize([sample])["shutdown_s_median"] is None
    finally:
        release.set()
        trap.server.shutdown()
        trap.server.server_close()


@pytest.mark.slow
@pytest.mark.parametrize("provided_cache", [False, True])
def test_main_compiles_bytecode_even_with_provided_cache(
    tmp_path, monkeypatch, provided_cache
) -> None:
    cache = tmp_path / "tokenizer"
    cache.mkdir()
    (cache / "vocab").write_text("cached tokenizer")
    output = tmp_path / "report.json"
    argv = [
        "bench",
        "--samples",
        "0",
        "--warmup",
        "0",
        "--skip-offline-check",
        "--output",
        str(output),
    ]
    if provided_cache:
        argv += ["--tiktoken-cache", str(cache)]
    monkeypatch.setattr(sys, "argv", argv)
    commands = []
    original_run = subprocess.run

    def setup_process(cmd, **kwargs):
        if cmd[0] != sys.executable:
            return original_run(cmd, **kwargs)
        commands.append(cmd)
        if "-c" in cmd:
            Path(kwargs["env"]["TIKTOKEN_CACHE_DIR"], "vocab").write_text("cached")
            return subprocess.CompletedProcess(
                cmd, 0, stdout="cl100k_base\n", stderr=""
            )
        time.sleep(0.01)
        return subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr(bench.subprocess, "run", setup_process)
    assert bench.main() == 0
    report = json.loads(output.read_text())
    assert len([cmd for cmd in commands if "compileall" in cmd]) == 1
    assert report["cold_setup"]["bytecode_compile_s"] > 0
    assert len([cmd for cmd in commands if "-c" in cmd]) == (not provided_cache)
