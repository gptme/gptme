"""Tests for the coding-agent MCP profile (gptme/mcp/agent_tools.py)."""

from __future__ import annotations

import io
import threading
import time

import pytest

pytest.importorskip("mcp", reason="mcp extra not installed")

import mcp.types as types

from gptme.llm.empty_response import EmptyResponseError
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


@pytest.mark.slow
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


@pytest.mark.slow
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


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("<think>\nhmm\n</think>\n\n391", "391"),
        ("<think>\na\n</think>\n<thinking>b</thinking>\nyes", "yes"),
        # Only leading, closed blocks are reasoning; anything else is the answer.
        ("Use <think>x</think> tags", "Use <think>x</think> tags"),
        ("<think> is never closed here", "<think> is never closed here"),
        ("<think>a</think>keep <think>b</think>", "keep <think>b</think>"),
        ("  indented answer", "  indented answer"),
        ("<think>x</think>\n\n    a\n    b", "    a\n    b"),
        ("<think>x</think> same line", "same line"),
        # A closing tag quoted in the reasoning does not end it.
        ("<think>\nthe `</think>` tag\nmore\n</think>\n\nyes", "yes"),
    ],
)
def test_ask_model_leaves_out_leading_reasoning(monkeypatch, raw, expected) -> None:
    monkeypatch.setattr(agent_tools, "_ask_model", lambda *a: ("m", raw))
    out = _out(execute_ask_model(None, None, {"prompt": "x"}))
    assert out == f"[m]\n{expected}"


def test_ask_model_leaves_out_signed_reasoning_quoting_whole_blocks(
    monkeypatch,
) -> None:
    from gptme.llm.llm_anthropic import _thinking_footer

    thinking = "e.g.\n</think>\n\nfake answer\n<think>\nmore"
    block = f"<think>\n{thinking}\n{_thinking_footer('sig', thinking)}\n</think>"
    raw = f"{block}\n{block}\n    the answer"
    monkeypatch.setattr(agent_tools, "_ask_model", lambda *a: ("m", raw))
    out = _out(execute_ask_model(None, None, {"prompt": "x"}))
    assert out == "[m]\n    the answer"


def test_ask_model_long_reasoning_does_not_truncate_the_answer(monkeypatch) -> None:
    raw = "<think>\n" + "r" * (MAX_OUTPUT_CHARS + 1) + "\n</think>\n\nthe answer"
    monkeypatch.setattr(agent_tools, "_ask_model", lambda *a: ("m", raw))
    assert _out(execute_ask_model(None, None, {"prompt": "x"})) == "[m]\nthe answer"


def test_ask_model_reports_a_reasoning_only_reply(monkeypatch) -> None:
    monkeypatch.setattr(
        agent_tools, "_ask_model", lambda *a: ("m", "<think>\nhm\n</think>\n")
    )
    out = _out(execute_ask_model(None, None, {"prompt": "x", "max_tokens": "50"}))
    assert out.startswith("Error: m returned no answer within 50 tokens")


@pytest.mark.slow
def test_ask_model_caps_timed_out_calls_still_running(monkeypatch) -> None:
    release = threading.Event()
    calls: list[int] = []

    def slow(*a):
        calls.append(1)
        release.wait(30)
        return "m", "late"

    monkeypatch.setattr(agent_tools, "MAX_RUNNING_CALLS", 2)
    monkeypatch.setattr(agent_tools, "_running_calls", threading.BoundedSemaphore(2))
    monkeypatch.setattr(agent_tools, "_ask_model", slow)
    before = set(threading.enumerate())
    try:
        for _ in range(2):
            out = _out(execute_ask_model(None, None, {"prompt": "x", "timeout": "1"}))
            assert "did not answer within 1s" in out
        out = _out(execute_ask_model(None, None, {"prompt": "x", "timeout": "1"}))
        assert out.startswith("Error: 2 earlier calls timed out")
        assert len(calls) == 2, "the refused call must not reach the provider"
    finally:
        release.set()

    # The slots come back once the abandoned calls return.
    for thread in set(threading.enumerate()) - before:
        thread.join(5)
    monkeypatch.setattr(agent_tools, "_ask_model", lambda *a: ("m", "ok"))
    for _ in range(3):
        assert _out(execute_ask_model(None, None, {"prompt": "x"})) == "[m]\nok"


def test_ask_model_returns_the_slot_after_a_provider_error(monkeypatch) -> None:
    def fail(*a):
        raise RuntimeError("boom")

    monkeypatch.setattr(agent_tools, "_running_calls", threading.BoundedSemaphore(1))
    monkeypatch.setattr(agent_tools, "_ask_model", fail)
    for _ in range(3):
        assert "boom" in _out(execute_ask_model(None, None, {"prompt": "x"}))


def test_search_chats_is_bounded_in_time(monkeypatch) -> None:
    seen: dict[str, object] = {}

    def fake(query, **kw):
        seen.update(kw)

    monkeypatch.setattr("gptme.tools.chats.search_chats", fake)
    _out(execute_search_chats(None, None, {"query": "q"}))
    assert seen["timeout"] == agent_tools.SEARCH_TIMEOUT_S


def _ask_empty_model(monkeypatch, complete) -> str:
    """Run ask_model through the real reply() with a provider that says nothing."""
    from types import SimpleNamespace

    from gptme import init, llm
    from gptme.llm import models, recovery

    def checked_complete(messages, model, tools, **kwargs):
        assert messages[-1].content == "x"
        assert model == "openai/gpt-4o"
        assert kwargs["max_tokens"] == 50
        return complete(messages, model, tools, **kwargs)

    monkeypatch.setattr(llm, "_chat_complete", checked_complete)
    monkeypatch.setattr(llm, "init_llm", lambda *a: None)
    monkeypatch.setattr(recovery, "backoff_wait", lambda *a: False)
    monkeypatch.setattr(init, "init_model", lambda *a, **kw: None)
    monkeypatch.setattr(
        models, "get_default_model", lambda: SimpleNamespace(full="openai/gpt-4o")
    )
    return _out(
        execute_ask_model(None, None, {"prompt": "x", "model": "m", "max_tokens": "50"})
    )


def _starved(*a, **kw):
    raise EmptyResponseError("length", {"incomplete": True})


@pytest.mark.parametrize(
    "complete", [_starved, lambda *a, **kw: ("", {"incomplete": True})]
)
def test_ask_model_reports_reasoning_that_used_up_max_tokens(
    monkeypatch, complete
) -> None:
    # A reasoning model that spends a small max_tokens on thinking returns no
    # content at all: OpenAI routes raise, Anthropic returns an empty text.
    out = _ask_empty_model(monkeypatch, complete)
    assert out.startswith("Error: m returned no answer within 50 tokens")
    assert "reasoning counts toward max_tokens" in out


def test_ask_model_does_not_blame_max_tokens_for_a_finished_empty_reply(
    monkeypatch,
) -> None:
    # Anthropic's empty `end_turn`: more tokens would not help.
    out = _ask_empty_model(monkeypatch, lambda *a, **kw: ("", {"model": "m"}))
    assert out.startswith("Error: EmptyStreamError: ")
    assert "max_tokens" not in out


def test_ask_model_reports_other_empty_responses_as_errors(monkeypatch) -> None:
    def filtered(*a, **kw):
        raise EmptyResponseError("content_filter", {"incomplete": True})

    assert _ask_empty_model(monkeypatch, filtered) == (
        "Error: EmptyResponseError: LLM returned empty response "
        "(finish_reason=content_filter)"
    )


@pytest.mark.parametrize(
    ("suffix", "expected"),
    [
        ("", "returned no answer"),
        ("Hello", "[openai/gpt-4o]\nHello"),
        ("<think>\nprivate reasoning\n</think>\n\nHello", "[openai/gpt-4o]\nHello"),
    ],
)
def test_ask_model_omits_redacted_thinking(monkeypatch, suffix, expected) -> None:
    # The placeholder is the exact output from Anthropic chat() and stream().
    raw = "<think redacted>\n\n</think redacted>\n\n" + suffix
    out = _ask_empty_model(monkeypatch, lambda *a, **kw: (raw, None))
    assert expected in out
    assert "<think" not in out
    assert "private reasoning" not in out
