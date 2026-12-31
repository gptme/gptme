"""Tests for the headless tool-turn benchmark fixture (gptme/gptme#6315).

The full benchmark launches gptme processes and runs in the Benchmark
workflow; these tests pin the stub's protocol and the egress trap so a fixture
regression fails fast instead of surfacing as a confusing count mismatch.
"""

import argparse
import importlib.util
import json
import os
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


_PROXY_VARS = ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY")
_NO_PROXY_VARS = ("NO_PROXY", "no_proxy")


@pytest.fixture
def local_http(monkeypatch):
    """A requests session for parent-side loopback traffic to the stub.

    The benchmark child gets an isolated environment from ``child_env``; the
    test process does not, so a developer or CI proxy (``HTTP_PROXY`` without a
    loopback ``NO_PROXY``) would otherwise route stub requests to the proxy.
    The fixture also installs such a hostile environment so the isolation is
    exercised on every run, not only on proxied machines.
    """
    dead_proxy = "http://127.0.0.1:9"
    for var in _PROXY_VARS:
        monkeypatch.setenv(var, dead_proxy)
        monkeypatch.setenv(var.lower(), dead_proxy)
    for var in _NO_PROXY_VARS:
        monkeypatch.delenv(var, raising=False)
    session = requests.Session()
    session.trust_env = False
    with session:
        yield session


def test_local_http_ignores_inherited_proxies(local_http) -> None:
    # The hostile environment is really in effect for the default client ...
    url = "http://127.0.0.1:1/v1/models"
    assert requests.utils.get_environ_proxies(url)["http"] == "http://127.0.0.1:9"
    # ... and the local session does not consult it.
    settings = local_http.merge_environment_settings(url, {}, None, None, None)
    assert settings["proxies"] == {}


def test_stub_serves_catalog_and_classifies_requests(stub, local_http) -> None:
    state, url = stub
    state.reset(TOOLS)

    catalog = local_http.get(f"{url}/models", timeout=5).json()
    (model,) = catalog["data"]
    assert model["id"] == bench.MODEL_ID
    assert "parallel_tool_calls" in model["supported_parameters"]

    body = {
        "model": bench.MODEL_ID,
        "stream": True,
        "tools": [{"type": "function", "function": {"name": "read"}}],
        "messages": [{"role": "user", "content": bench.PROMPT}],
    }
    resp = local_http.post(f"{url}/messages/chat/completions", json=body, timeout=5)
    events = [
        line.removeprefix("data: ")
        for line in resp.text.splitlines()
        if line.startswith("data: ")
    ]
    assert events[-1] == "[DONE]"
    _, calls = _reassemble([json.loads(e) for e in events[:-1] if '"choices": [{' in e])
    assert len(calls) == 3

    # non-streaming tool-less work (e.g. naming) is auxiliary, not inference
    aux = local_http.post(
        f"{url}/chat/completions",
        json={"model": bench.MODEL_ID, "messages": body["messages"]},
        timeout=5,
    )
    assert aux.json()["choices"][0]["message"]["content"]

    local_http.get(f"{url}/elsewhere", timeout=5)
    # Requests are recorded on arrival, so the list is complete once the
    # client has its response; ``done`` is stamped just after the last write.
    with state.lock:
        kinds = [r.kind for r in state.requests]
    assert kinds == ["catalog", "inference", "auxiliary", "unexpected"]
    deadline = time.monotonic() + 5
    while not all(r.done for r in state.requests) and time.monotonic() < deadline:
        time.sleep(0.01)
    assert all(r.done >= r.arrived for r in state.requests)


def test_stub_counts_non_json_post_as_unexpected(stub, local_http) -> None:
    state, url = stub
    state.reset(TOOLS)

    for path in ("/chat/completions", "/elsewhere"):
        resp = local_http.post(f"{url}{path}", data=b"not json", timeout=5)
        assert resp.status_code == 404
    with state.lock:
        kinds = [r.kind for r in state.requests]
    assert kinds == ["unexpected", "unexpected"]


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


@pytest.mark.parametrize(
    ("given", "expected"),
    [
        ("gptme", "gptme"),  # bare name: left for PATH lookup
        (".venv/bin/gptme", "{cwd}/.venv/bin/gptme"),
        ("./gptme", "{cwd}/./gptme"),
        # not normalized lexically: if ``link`` is a symlink, ``..`` must be
        # resolved by the kernel from its target, as the caller's shell would
        ("link/../gptme", "{cwd}/link/../gptme"),
        ("/opt/bin/gptme", "/opt/bin/gptme"),
    ],
)
def test_gptme_command_anchors_paths_to_caller_cwd(
    tmp_path, monkeypatch, given, expected
) -> None:
    monkeypatch.chdir(tmp_path)
    cmd = bench.gptme_command(argparse.Namespace(gptme=given))
    assert cmd == [expected.format(cwd=tmp_path)]


def _write_control_child(path: Path) -> None:
    """A stand-in gptme that answers the control scenario via the stub."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        f"#!{sys.executable}\n"
        "import json, os, urllib.request\n"
        "body = {'stream': True, 'messages': [\n"
        f"    {{'role': 'user', 'content': {bench.CONTROL_PROMPT!r}}}]}}\n"
        "request = urllib.request.Request(\n"
        "    os.environ['LLM_PROXY_URL'] + '/chat/completions',\n"
        "    data=json.dumps(body).encode(),\n"
        "    headers={'Content-Type': 'application/json'})\n"
        "urllib.request.urlopen(request).read()\n"
        f"print({bench.FINAL_MARKER!r})\n",
        encoding="utf-8",
    )
    path.chmod(0o755)


@pytest.mark.slow
@pytest.mark.parametrize("form", ["relative", "absolute", "path-lookup"])
def test_main_runs_gptme_given_relative_absolute_or_bare(
    tmp_path, monkeypatch, form
) -> None:
    # gptme/gptme#6329: each child runs with cwd set to a temporary workspace,
    # so a caller-relative --gptme used to raise FileNotFoundError.
    caller = tmp_path / "repo"
    child = caller / ".venv" / "bin" / "gptme-bench-stub"
    _write_control_child(child)
    monkeypatch.chdir(caller)
    monkeypatch.setattr(bench, "compile_bytecode", lambda: 0.0)
    gptme = {
        "relative": ".venv/bin/gptme-bench-stub",
        "absolute": str(child),
        "path-lookup": "gptme-bench-stub",
    }[form]
    if form == "path-lookup":
        monkeypatch.setenv("PATH", f"{child.parent}{os.pathsep}{os.environ['PATH']}")
    cache = tmp_path / "tokenizer"
    cache.mkdir()
    output = tmp_path / "report.json"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "bench",
            "--samples",
            "1",
            "--warmup",
            "0",
            "--scenario",
            "control",
            "--gptme",
            gptme,
            "--tiktoken-cache",
            str(cache),
            "--skip-offline-check",
            "--output",
            str(output),
        ],
    )
    assert bench.main() == 0
    report = json.loads(output.read_text())
    assert not report["failures"]
    assert [s["returncode"] for s in report["samples"]] == [0]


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
            Path(kwargs["env"]["TIKTOKEN_CACHE_DIR"], "vocab").write_text(
                "cached", encoding="utf-8"
            )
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


@pytest.mark.slow
@pytest.mark.parametrize("scenario", list(bench.SCENARIOS))
@pytest.mark.parametrize("first_run", ["success", "exit", "egress"])
def test_main_validates_warmups_without_measuring_them(
    tmp_path, monkeypatch, scenario, first_run
) -> None:
    cache = tmp_path / "tokenizer"
    cache.mkdir()
    monkeypatch.setattr(bench, "compile_bytecode", lambda: 0.0)
    counter = tmp_path / "invocations"
    results = [
        dict(_tool_msg(token), tool_call_id=f"call_read_{i}")
        for i, token in enumerate(bench.FIXTURE_TOKENS)
    ]
    child = tmp_path / "gptme"
    child.write_text(
        f"#!{sys.executable}\n"
        "import json, os, sys, urllib.request\n"
        "from pathlib import Path\n"
        f"counter = Path({str(counter)!r})\n"
        "n = int(counter.read_text()) if counter.exists() else 0\n"
        "counter.write_text(str(n + 1))\n"
        f"if n == 0 and {first_run!r} == 'exit':\n"
        "    print('warmup-only exit', flush=True)\n"
        "    sys.exit(7)\n"
        f"if n == 0 and {first_run!r} == 'egress':\n"
        "    try:\n"
        "        urllib.request.urlopen('http://example.invalid/warmup').read()\n"
        "    except Exception:\n"
        "        pass\n"
        f"scenario = {scenario!r}\n"
        "body = {'stream': True, 'messages': [\n"
        f"    {{'role': 'user', 'content': {bench.CONTROL_PROMPT!r}}}]}}\n"
        "if scenario != 'control':\n"
        "    body['tools'] = [{'type': 'function', 'function': {'name': 'read'}}]\n"
        f"    body['messages'][0]['content'] = {bench.PROMPT!r}\n"
        "def send():\n"
        "    request = urllib.request.Request(\n"
        "        os.environ['LLM_PROXY_URL'] + '/chat/completions',\n"
        "        data=json.dumps(body).encode(),\n"
        "        headers={'Content-Type': 'application/json'})\n"
        "    urllib.request.urlopen(request).read()\n"
        "send()\n"
        "if scenario != 'control':\n"
        f"    body['messages'] += {results!r}\n"
        "    send()\n"
        "if scenario == 'tools-default':\n"
        "    body['messages'].append({'role': 'assistant',\n"
        f"                             'content': {bench.FINAL_MARKER!r}}})\n"
        "    send()\n"
        f"print({bench.FINAL_MARKER!r})\n"
    )
    child.chmod(0o755)
    output = tmp_path / "report.json"
    # The workflow supplies --samples 5 and uses the default one warmup.
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "bench",
            "--samples",
            "5",
            "--output",
            str(output),
            "--gptme",
            str(child),
            "--scenario",
            scenario,
            "--tiktoken-cache",
            str(cache),
            "--skip-offline-check",
        ],
    )
    assert bench.main() == (0 if first_run == "success" else 1)
    report = json.loads(output.read_text())
    assert counter.read_text() == "6"
    assert len(report["samples"]) == 5
    assert report["scenarios"][scenario] == bench.summarize(
        [bench.Sample(**s) for s in report["samples"]]
    )
    assert all(not s["failures"] for s in report["samples"])
    assert len(report["warmups"]) == 1
    warmup = report["warmups"][0]
    if first_run == "success":
        assert not report["failures"]
        assert not warmup["failures"]
    else:
        assert report["failures"]
        assert all(f.startswith(f"{scenario} warmup[0]:") for f in report["failures"])
        expected = "exit code 7" if first_run == "exit" else "egress attempted:"
        assert any(expected in f for f in warmup["failures"])


@pytest.mark.slow
@pytest.mark.parametrize("scenario", ["tools-default", "tools-answer"])
@pytest.mark.parametrize(
    "result_mode",
    ["valid", "reordered", "merged", "swapped", "duplicate-id", "missing-id"],
)
def test_run_sample_validates_each_tool_call_result(
    tmp_path, stub, scenario, result_mode
) -> None:
    state, url = stub
    results = [
        {"role": "tool", "tool_call_id": f"call_read_{i}", "content": token}
        for i, token in enumerate(bench.FIXTURE_TOKENS)
    ]
    if result_mode == "reordered":
        results.reverse()
    elif result_mode == "merged":
        for i, result in enumerate(results):
            result["content"] = " ".join(bench.FIXTURE_TOKENS) if i == 0 else ""
    elif result_mode == "swapped":
        results[0]["content"], results[1]["content"] = (
            results[1]["content"],
            results[0]["content"],
        )
    elif result_mode == "duplicate-id":
        results[1]["tool_call_id"] = results[0]["tool_call_id"]
    elif result_mode == "missing-id":
        del results[1]["tool_call_id"]

    # Use a real child and HTTP payloads, not synthesized Request records:
    # exercise extraction by make_stub_handler as well as run_sample's checks.
    child = tmp_path / "gptme"
    child.write_text(
        f"#!{sys.executable}\n"
        "import json, os, urllib.request\n"
        "body = {'stream': True,\n"
        "        'tools': [{'type': 'function', 'function': {'name': 'read'}}],\n"
        f"        'messages': [{{'role': 'user', 'content': {bench.PROMPT!r}}}]}}\n"
        "def send():\n"
        "    request = urllib.request.Request(\n"
        "        os.environ['LLM_PROXY_URL'] + '/chat/completions',\n"
        "        data=json.dumps(body).encode(),\n"
        "        headers={'Content-Type': 'application/json'})\n"
        "    urllib.request.urlopen(request).read()\n"
        "send()\n"
        f"body['messages'] += {results!r}\n"
        "send()\n"
        f"if {scenario!r} == 'tools-default':\n"
        "    body['messages'].append({'role': 'assistant',\n"
        f"                             'content': {bench.FINAL_MARKER!r}}})\n"
        "    send()\n"
        f"print({bench.FINAL_MARKER!r})\n"
    )
    child.chmod(0o755)
    trap = bench.EgressTrap()
    try:
        sample, output = bench.run_sample(
            argparse.Namespace(gptme=str(child), timeout=10),
            bench.SCENARIOS[scenario],
            state,
            trap,
            url,
            tmp_path / "cache",
        )
        assert sample.returncode == 0, output
        assert sample.inference_requests == bench.SCENARIOS[scenario].expected_inference
        assert sample.egress_attempts == sample.unexpected_requests == 0
        assert bench.FINAL_MARKER in output
        if result_mode in ("valid", "reordered"):
            assert not sample.failures
        else:
            assert sample.failures
            assert all("tool" in f for f in sample.failures)
    finally:
        trap.server.shutdown()
        trap.server.server_close()


def test_scenarios_declare_stage_sequences() -> None:
    stages = {n: s.expected_stages for n, s in bench.SCENARIOS.items()}
    assert stages == {
        "control": ("answer",),
        "tools-default": ("tools", "answer", "complete"),
        "tools-answer": ("tools", "answer"),
    }
    assert all(
        s.expected_inference == len(s.expected_stages) for s in bench.SCENARIOS.values()
    )


@pytest.mark.slow
@pytest.mark.parametrize(
    ("scenario", "payloads", "valid"),
    [
        ("control", ["initial"], True),
        # answers a completion turn that never had an answer to complete
        ("control", ["answered"], False),
        ("tools-answer", ["initial", "results"], True),
        # the tool-call request was never served; results arrive anyway
        ("tools-answer", ["results", "results"], False),
        ("tools-default", ["initial", "results", "answered"], True),
        # gptme/gptme#6328: the second payload is repeated without retaining
        # the assistant answer, so the completion request never occurs
        ("tools-default", ["initial", "results", "results"], False),
        # completion before the final answer
        ("tools-default", ["initial", "answered", "results"], False),
    ],
    ids=lambda v: "-".join(v) if isinstance(v, list) else str(v),
)
def test_run_sample_validates_stage_sequence(
    tmp_path, stub, scenario, payloads, valid
) -> None:
    state, url = stub
    tools = bench.SCENARIOS[scenario].tools
    user = {"role": "user", "content": bench.PROMPT if tools else bench.CONTROL_PROMPT}
    results = (
        [
            {"role": "tool", "tool_call_id": f"call_read_{i}", "content": token}
            for i, token in enumerate(bench.FIXTURE_TOKENS)
        ]
        if tools
        else []
    )
    answer = {"role": "assistant", "content": f"{bench.FINAL_MARKER}: done"}
    messages = {
        "initial": [user],
        "results": [user, *results],
        "answered": [user, *results, answer],
    }
    bodies = []
    for name in payloads:
        body: dict = {"stream": True, "messages": messages[name]}
        if tools:
            body["tools"] = [{"type": "function", "function": {"name": "read"}}]
        bodies.append(body)

    # Real child and HTTP payloads, so the stub's stage planning is exercised.
    child = tmp_path / "gptme"
    child.write_text(
        f"#!{sys.executable}\n"
        "import json, os, urllib.request\n"
        f"for body in {bodies!r}:\n"
        "    request = urllib.request.Request(\n"
        "        os.environ['LLM_PROXY_URL'] + '/chat/completions',\n"
        "        data=json.dumps(body).encode(),\n"
        "        headers={'Content-Type': 'application/json'})\n"
        "    urllib.request.urlopen(request).read()\n"
        f"print({bench.FINAL_MARKER!r})\n"
    )
    child.chmod(0o755)
    trap = bench.EgressTrap()
    try:
        sample, output = bench.run_sample(
            argparse.Namespace(gptme=str(child), timeout=10),
            bench.SCENARIOS[scenario],
            state,
            trap,
            url,
            tmp_path / "cache",
        )
        assert sample.returncode == 0, output
        assert sample.inference_requests == bench.SCENARIOS[scenario].expected_inference
        assert sample.egress_attempts == sample.unexpected_requests == 0
        assert bench.FINAL_MARKER in output
        stage_failures = [f for f in sample.failures if "inference stages" in f]
        if valid:
            assert not sample.failures
        else:
            assert len(stage_failures) == 1, sample.failures
    finally:
        trap.server.shutdown()
        trap.server.server_close()


# --- CPU and memory of the gptme process ------------------------------------

_posix_only = pytest.mark.skipif(
    not hasattr(os, "wait4"), reason="needs os.wait4 (not on Windows)"
)


@_posix_only
def test_run_measured_reads_the_childs_own_memory_and_cpu(tmp_path: Path) -> None:
    """Each call reports its own child: a big one earlier must not leak into a
    small one later (``RUSAGE_CHILDREN`` would keep the running maximum).

    Measured from a fresh process, as the script does. On Linux a child's peak
    starts at the size of the process that launched it, and a pytest worker that
    has run a few thousand tests is several hundred MB.
    """
    driver = f"""
import dataclasses, importlib.util, json, os, sys
from pathlib import Path

spec = importlib.util.spec_from_file_location("bench", {str(bench.__file__)!r})
bench = importlib.util.module_from_spec(spec)
sys.modules["bench"] = bench
spec.loader.exec_module(bench)

big = "b = bytearray(300 * 1024 * 1024); b[::4096] = b'x' * len(b[::4096])"
burn = "import time\\nwhile time.process_time() < 0.5: pass"
results = []
for code in (big + "; print('ok')", burn):
    returncode, output, usage = bench.run_measured(
        [sys.executable, "-c", code], cwd=Path.cwd(), env=dict(os.environ), timeout=60
    )
    results.append([returncode, output.strip(), usage.peak_rss_mb, usage.cpu_s])
print(json.dumps(results))
"""
    done = subprocess.run(
        [sys.executable, "-c", driver],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=150,
        check=False,
    )
    assert done.returncode == 0, done.stderr
    grew, small = json.loads(done.stdout)

    assert grew[:2] == [0, "ok"]
    assert grew[2] > 300
    assert small[0] == 0
    assert small[2] < 200
    assert small[3] >= 0.3


def test_compiling_bytecode_does_not_import_gptme_here() -> None:
    """The benchmark's own size is the floor of every peak it measures on Linux."""
    driver = f"""
import importlib.util, subprocess, sys

spec = importlib.util.spec_from_file_location("bench", {str(bench.__file__)!r})
bench = importlib.util.module_from_spec(spec)
sys.modules["bench"] = bench
spec.loader.exec_module(bench)
subprocess.run = lambda cmd, **kwargs: print(cmd[-2])
bench.compile_bytecode()
print("gptme" in sys.modules)
"""
    done = subprocess.run(
        [sys.executable, "-c", driver],
        capture_output=True,
        text=True,
        timeout=60,
        check=True,
    )
    compiled, imported = done.stdout.splitlines()
    assert (Path(compiled) / "__init__.py").is_file()
    assert imported == "False"


@_posix_only
def test_run_measured_stops_the_child_when_interrupted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Ctrl-C during a sample must not leave gptme running in a deleted workspace."""
    pid_file = tmp_path / "pid"
    real_join = threading.Thread.join

    def interrupted_join(self: threading.Thread, timeout: float | None = None) -> None:
        if timeout is None:
            return real_join(self)
        deadline = time.monotonic() + 30
        while not (pid_file.exists() and pid_file.read_text()):
            assert time.monotonic() < deadline
            time.sleep(0.01)
        raise KeyboardInterrupt

    monkeypatch.setattr(threading.Thread, "join", interrupted_join)
    code = (
        "import os, pathlib, time; "
        "pathlib.Path('pid').write_text(str(os.getpid())); time.sleep(60)"
    )
    with pytest.raises(KeyboardInterrupt):
        bench.run_measured(
            [sys.executable, "-c", code],
            cwd=tmp_path,
            env=dict(os.environ),
            timeout=60,
        )
    pid = int(pid_file.read_text())
    try:
        with pytest.raises(ProcessLookupError):
            os.kill(pid, 0)
    finally:
        try:
            os.kill(pid, 9)
        except ProcessLookupError:
            pass


@_posix_only
def test_run_measured_reports_exit_code_output_and_timeout(tmp_path: Path) -> None:
    code, output, _ = bench.run_measured(
        [
            sys.executable,
            "-c",
            "import sys; print('out'); print('err', file=sys.stderr); sys.exit(3)",
        ],
        cwd=tmp_path,
        env=dict(os.environ),
        timeout=60,
    )
    assert code == 3
    assert "out" in output and "err" in output

    start = time.monotonic()
    code, output, _ = bench.run_measured(
        [
            sys.executable,
            "-c",
            "import time; print('started', flush=True); time.sleep(60)",
        ],
        cwd=tmp_path,
        env=dict(os.environ),
        timeout=1,
    )
    assert code == -1
    assert output.startswith("TIMEOUT after 1")
    assert "started" in output
    assert time.monotonic() - start < 30


@_posix_only
def test_run_measured_reaps_at_exit_without_polling(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Polling wait4(WNOHANG) with a sleep adds 0-10 ms to every sample's wall time."""

    def no_poll(_: float) -> None:
        raise AssertionError("run_measured must block in wait4, not poll with sleep")

    monkeypatch.setattr(bench.time, "sleep", no_poll)
    code, _, usage = bench.run_measured(
        [sys.executable, "-c", "import time; time.sleep(0.3)"],
        cwd=tmp_path,
        env=dict(os.environ),
        timeout=60,
    )
    assert code == 0
    assert usage.peak_rss_mb is not None


def test_load_comparison_reads_a_good_report_and_skips_a_broken_one(
    tmp_path: Path,
) -> None:
    good = tmp_path / "good.json"
    good.write_text(
        json.dumps({"commit": "abcdef0123456789", "scenarios": {"control": {}}})
    )
    loaded = bench.load_comparison(good)
    assert loaded == {
        "label": "the earlier run (abcdef0123)",
        "scenarios": {"control": {}},
    }
    for text in (
        "not json",
        "[]",
        json.dumps({"scenarios": []}),
        json.dumps({"scenarios": {"control": 3}}),
        json.dumps({"commit": "x"}),
    ):
        bad = tmp_path / "bad.json"
        bad.write_text(text)
        assert bench.load_comparison(bad) is None, text


def test_markdown_survives_junk_metrics_in_the_comparison(tmp_path: Path) -> None:
    earlier = tmp_path / "earlier.json"
    earlier.write_text(
        json.dumps(
            {
                "scenarios": {
                    "control": {"cpu_s_median": "broken", "peak_rss_mb_median": []}
                }
            }
        )
    )
    compared = bench.load_comparison(earlier)
    assert compared is not None
    report = {
        "scenarios": {},
        "cold_setup": {
            "bytecode_compile_s": 0.0,
            "tokenizer_warm_s": 0.0,
            "encoding": "x",
        },
        "compared_to": compared,
    }
    assert "| control | – | – |" in bench.markdown(report)


def test_rss_is_kib_on_linux_and_bytes_on_macos() -> None:
    assert bench.rss_mb(143_360, "linux") == 140.0
    assert bench.rss_mb(150_994_944, "darwin") == 144.0


def _sample(scenario: str, rss: float | None) -> dict:
    return {"scenario": scenario, "peak_rss_mb": rss}


def test_memory_gate_fails_only_the_scenarios_over_the_limit() -> None:
    samples = [
        _sample("control", 140.0),
        _sample("control", 251.0),  # one bad sample is enough
        _sample("tools-answer", 200.0),
        _sample("tools-default", None),  # no reading: neither pass nor fail
    ]
    failures = bench.memory_failures(samples, 250)
    assert failures == ["control: peak memory 251.0 MB is over the 250 MB limit"]
    assert bench.memory_failures(samples, 300) == []


def test_summarize_and_markdown_report_cpu_and_memory() -> None:
    def sample(cpu: float, rss: float):
        return bench.Sample(
            scenario="x",
            returncode=0,
            wall_s=1.0,
            launch_to_first_inference_s=0.5,
            first_response_to_next_request_s=None,
            answer_to_completion_request_s=None,
            time_to_final_answer_s=1.0,
            shutdown_s=0.1,
            inference_requests=1,
            auxiliary_requests=0,
            catalog_requests=1,
            unexpected_requests=0,
            egress_attempts=0,
            egress_targets=[],
            failures=[],
            cpu_s=cpu,
            peak_rss_mb=rss,
        )

    summary = bench.summarize(
        [sample(1.0, 130.0), sample(2.0, 150.0), sample(3.0, 140.0)]
    )
    assert summary["cpu_s_median"] == 2.0
    assert summary["peak_rss_mb_median"] == 140.0
    assert summary["peak_rss_mb_max"] == 150.0

    # a platform without wait4 reports no numbers rather than zeros
    blank = bench.summarize(
        [bench.Sample(**{**sample(1, 1).__dict__, "cpu_s": None, "peak_rss_mb": None})]
    )
    assert blank["cpu_s_median"] is None and blank["peak_rss_mb_max"] is None

    report = {
        "scenarios": {"control": summary},
        "cold_setup": {
            "bytecode_compile_s": 1.0,
            "tokenizer_warm_s": 1.0,
            "encoding": "e",
        },
        "max_peak_rss_mb": 250,
        "compared_to": {
            "label": "the earlier run (0264a94b10)",
            "scenarios": {"control": summary},
        },
    }
    md = bench.markdown(report)
    assert "| control | 2.000 | 140.0 | 150.0 | 250 |" in md
    assert "Same numbers on the earlier run (0264a94b10)" in md
