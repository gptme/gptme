"""Tests for the coding-agent MCP profile (gptme/mcp/agent_tools.py)."""

from __future__ import annotations

import io
import threading
import time

import pytest

pytest.importorskip("mcp", reason="mcp extra not installed")

import mcp.types as types

from gptme.mcp import agent_tools
from gptme.mcp.agent_tools import (
    HARD_MAX_TOKENS,
    MAX_OUTPUT_CHARS,
    MAX_PROMPT_CHARS,
    execute_ask_model,
    execute_search_chats,
)
from gptme.mcp.server import AGENT_PROFILE_TOOLS, PROFILES, GptmeMCPServer


def _out(gen) -> str:
    return "\n".join(m.content for m in gen)


def test_profiles() -> None:
    assert PROFILES["agent"] == ["ask_model", "search_chats"]
    assert "shell" not in PROFILES["agent"]
    assert PROFILES["default"] == ["shell", "ipython", "save", "append", "read"]


def test_agent_profile_loads_without_builtin_tools() -> None:
    server = GptmeMCPServer(tool_names=AGENT_PROFILE_TOOLS)
    server._init_tools()
    assert sorted(t.name for t in server._loaded_tools) == ["ask_model", "search_chats"]


def test_ask_model_returns_answer_and_model(monkeypatch) -> None:
    seen: dict[str, object] = {}

    def fake(prompt, model, system, max_tokens):
        seen.update(prompt=prompt, model=model, max_tokens=max_tokens)
        return "mock/echo", "42"

    monkeypatch.setattr(agent_tools, "_ask_model", fake)
    out = _out(
        execute_ask_model(None, None, {"prompt": "meaning?", "model": "mock/echo"})
    )
    assert out == "[mock/echo]\n42"
    assert seen["model"] == "mock/echo"


def test_ask_model_clamps_tokens(monkeypatch) -> None:
    seen: dict[str, object] = {}
    monkeypatch.setattr(
        agent_tools,
        "_ask_model",
        lambda p, m, s, t: seen.setdefault("t", t) and ("m", "ok"),
    )
    _out(execute_ask_model(None, None, {"prompt": "x", "max_tokens": "999999"}))
    assert seen["t"] == HARD_MAX_TOKENS


def test_ask_model_truncates_output(monkeypatch) -> None:
    monkeypatch.setattr(
        agent_tools, "_ask_model", lambda *a: ("m", "a" * (MAX_OUTPUT_CHARS + 500))
    )
    out = _out(execute_ask_model(None, None, {"prompt": "x"}))
    assert "[truncated: 500 more characters]" in out
    assert len(out) < MAX_OUTPUT_CHARS + 200


def test_ask_model_rejects_oversized_and_empty_prompt() -> None:
    assert "limit" in _out(
        execute_ask_model(None, None, {"prompt": "a" * (MAX_PROMPT_CHARS + 1)})
    )
    assert "required" in _out(execute_ask_model(None, None, {"prompt": "  "}))


def test_ask_model_rejects_non_numeric_bound() -> None:
    out = _out(execute_ask_model(None, None, {"prompt": "x", "timeout": "soon"}))
    assert out.startswith("Error:")


def test_ask_model_times_out(monkeypatch) -> None:
    release = threading.Event()
    monkeypatch.setattr(agent_tools, "_ask_model", lambda *a: release.wait(10))
    start = time.monotonic()
    try:
        out = _out(execute_ask_model(None, None, {"prompt": "x", "timeout": "1"}))
    finally:
        release.set()
    assert "did not answer within 1s" in out
    assert time.monotonic() - start < 2.5


def test_ask_model_reports_provider_errors(monkeypatch) -> None:
    def boom(*a):
        raise RuntimeError("no key")

    monkeypatch.setattr(agent_tools, "_ask_model", boom)
    assert "RuntimeError: no key" in _out(
        execute_ask_model(None, None, {"prompt": "x"})
    )


def test_ask_model_propagated_timeout_is_not_reported_as_wall_clock(
    monkeypatch,
) -> None:
    # ``socket.timeout`` is an alias of the builtin ``TimeoutError`` since 3.10, so a
    # transport timeout must not be mistaken for the wall-clock budget expiring.
    def boom(*a):
        raise TimeoutError("connect timed out")

    monkeypatch.setattr(agent_tools, "_ask_model", boom)
    out = _out(execute_ask_model(None, None, {"prompt": "x"}))
    assert "did not answer within" not in out
    assert "TimeoutError: connect timed out" in out


def test_ask_model_treats_stringified_null_as_absent(monkeypatch) -> None:
    seen: dict[str, object] = {}

    def fake(prompt, model, system, max_tokens):
        seen.update(prompt=prompt, model=model, system=system, max_tokens=max_tokens)
        return "m", "ok"

    monkeypatch.setattr(agent_tools, "_ask_model", fake)
    out = _out(
        execute_ask_model(
            None,
            None,
            {"prompt": "x", "model": "None", "max_tokens": "None", "system": "null"},
        )
    )
    assert out == "[m]\nok"
    assert seen == {"prompt": "x", "model": None, "system": None, "max_tokens": 2000}
    # A null prompt is missing, not the literal string "None".
    assert "required" in _out(execute_ask_model(None, None, {"prompt": "None"}))


def test_ask_model_end_to_end_with_mock_provider() -> None:
    out = _out(execute_ask_model(None, None, {"prompt": "hello", "model": "mock/echo"}))
    assert out.startswith("[mock/echo]"), out


def test_search_chats_captures_stdout_and_bounds_results(monkeypatch) -> None:
    calls: dict[str, object] = {}

    def fake(query, max_results=5, **kw):
        calls.update(query=query, max_results=max_results)
        print("1. conv (1 matches)")

    monkeypatch.setattr("gptme.tools.chats.search_chats", fake)
    out = _out(execute_search_chats(None, None, {"query": "q", "max_results": "500"}))
    assert out == "1. conv (1 matches)"
    assert calls == {"query": "q", "max_results": agent_tools.HARD_MAX_RESULTS}
    assert "required" in _out(execute_search_chats(None, None, {}))


@pytest.mark.parametrize("query", ["None", "null"])
def test_search_chats_accepts_literal_null_like_queries(monkeypatch, query) -> None:
    seen: dict[str, object] = {}

    def fake(query_arg, max_results=5, **kw):
        seen["query"] = query_arg
        print("match")

    monkeypatch.setattr("gptme.tools.chats.search_chats", fake)
    out = _out(execute_search_chats(None, None, {"query": query}))
    assert seen["query"] == query
    assert out == "match"


def test_capture_stream_reports_not_a_tty() -> None:
    class FakeTty(io.StringIO):
        def isatty(self) -> bool:
            return True

    buffer = io.StringIO()
    stream = agent_tools._ThreadFilteredStream(buffer, FakeTty())
    assert stream.isatty() is False


def test_search_chats_ignores_other_threads_output(monkeypatch) -> None:
    started = threading.Event()
    printed = threading.Event()

    def noise() -> None:
        started.wait(5)
        print("orphan noise")
        printed.set()

    def fake(query, max_results=5, **kw):
        started.set()
        # Make the other thread write while this call's capture is active.
        assert printed.wait(5)
        print("search result")

    monkeypatch.setattr("gptme.tools.chats.search_chats", fake)
    noise_thread = threading.Thread(target=noise, daemon=True)
    noise_thread.start()
    out = _out(execute_search_chats(None, None, {"query": "q"}))
    noise_thread.join(5)
    assert out == "search result", out


@pytest.mark.asyncio
async def test_call_tool_through_server_does_not_spawn_shell(monkeypatch) -> None:
    monkeypatch.setattr(agent_tools, "_ask_model", lambda *a: ("m", "pong"))
    server = GptmeMCPServer(tool_names=AGENT_PROFILE_TOOLS)
    server._init_tools()
    req = types.CallToolRequest(
        method="tools/call",
        params=types.CallToolRequestParams(
            name="ask_model", arguments={"prompt": "ping"}
        ),
    )
    result = await server._server.request_handlers[types.CallToolRequest](req)
    assert isinstance(result.root, types.CallToolResult)
    assert any("pong" in c.text for c in result.root.content if hasattr(c, "text"))
    assert server._shell_session is None


def test_ask_model_system_counts_toward_input_limit() -> None:
    out = _out(
        execute_ask_model(
            None, None, {"prompt": "x", "system": "s" * (MAX_PROMPT_CHARS + 1)}
        )
    )
    assert "limit" in out


@pytest.mark.parametrize("bad", ["inf", "-inf", "1e400", "nan"])
def test_ask_model_rejects_non_finite_bound(bad: str) -> None:
    out = _out(execute_ask_model(None, None, {"prompt": "x", "max_tokens": bad}))
    assert out.startswith("Error: expected a number")


def test_ask_model_timeout_does_not_block_interpreter_exit(monkeypatch) -> None:
    release = threading.Event()
    monkeypatch.setattr(agent_tools, "_ask_model", lambda *a: release.wait(10))
    try:
        _out(execute_ask_model(None, None, {"prompt": "x", "timeout": "1"}))
        worker = next(t for t in threading.enumerate() if t.name == "ask_model")
        assert worker.daemon
    finally:
        release.set()


def test_util_mcp_serve_accepts_profile() -> None:
    from click.testing import CliRunner

    from gptme.cli.cmd_mcp import mcp_serve

    assert "--profile" in CliRunner().invoke(mcp_serve, ["--help"]).output
