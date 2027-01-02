"""A reply that the user stops, or that breaks off, keeps the text shown so far.

Ctrl-C and Stop used to drop the whole reply from the conversation, although it
stayed on the screen, so "what did you just write?" had no answer.
"""

import asyncio
import importlib
from pathlib import Path

import httpx
import pytest

from gptme import llm
from gptme.constants import (
    INTERRUPT_CONTENT,
    INTERRUPTED_SUFFIX,
    LLM_REQUEST_FAILED_PREFIX,
)
from gptme.llm._degeneration import DegenerationDetected
from gptme.llm.partial_reply import partial_reply
from gptme.logmanager import LogManager
from gptme.message import Message
from gptme.tools import ToolUse, init_tools
from gptme.tools.base import set_tool_format
from gptme.util.content import extract_content_summary

chat = importlib.import_module("gptme.chat")  # gptme.chat is also a function

MODEL = "mock/echo"

MARKDOWN = (
    "First I look.\n\n```shell\nls -la\n```\n\nThen I save.\n\n```save a.txt\nhi\n```\n"
)
XML = "First I look.\n\n<tool-use>\n<shell>ls -la</shell>\n</tool-use>\n\nDone.\n"
NATIVE = 'First I look.\n\n@shell(call-1): {"command": "ls -la"}\n@shell(call-2): {"command": "pwd"}\n'
THINKING = "<think>\nMaybe ```shell\nls\n```\n</think>\n\n" + MARKDOWN
PLAIN_FENCE = "Use this:\n\n```js\nlet a = 1\n```\n\nAnd run:\n\n```shell\nls\n```\n"
NESTED = "````md\n```shell\nls\n```\n````\n\nText.\n\n```shell\nls\n```\n"


@pytest.fixture(autouse=True)
def _tools():
    init_tools(allowlist=["shell", "save"])
    yield
    set_tool_format("markdown")


@pytest.mark.parametrize(
    ("reply", "tool_format"),
    [
        (MARKDOWN, "markdown"),
        (THINKING, "markdown"),
        (PLAIN_FENCE, "markdown"),
        (NESTED, "markdown"),
        (XML, "xml"),
        (NATIVE, "tool"),
        (MARKDOWN, "tool"),
    ],
)
def test_no_prefix_keeps_a_tool_call(reply, tool_format):
    """Stopped at any character: shown text only, and nothing that could run."""
    for end in range(len(reply) + 1):
        kept = partial_reply(reply[:end], tool_format)
        if kept is None:
            continue
        assert kept.content.endswith(INTERRUPTED_SUFFIX)
        text = kept.content.removesuffix(INTERRUPTED_SUFFIX)
        assert reply.startswith(text)
        assert not list(ToolUse.iter_from_content(kept.content, tool_format))
        assert "<tool-use>" not in text
        assert "@shell(" not in text
        assert kept.metadata is not None
        assert kept.metadata["tool_format"] == tool_format


# How the Anthropic stream shows reasoning that the provider hides.
REDACTED = "<think redacted>\nabc=\n</think redacted>\n\n"


@pytest.mark.parametrize(
    ("shown", "tool_format", "expected"),
    [
        ("Once upon a ti", "markdown", "Once upon a ti"),
        ("Text\n```js\nlet a", "markdown", "Text\n```js\nlet a"),
        ("Text\n\n```shell\nrm -rf /", "markdown", "Text"),
        ("Text\n\n```she", "markdown", "Text"),
        ("Text\n\n```shell\ncat <<EOF\nhi", "markdown", "Text"),
        ("Text\n<tool-use>\n<shell>ls", "xml", "Text"),
        ("Text\n@shell(call-1): {", "tool", "Text"),
        ("Text\n@shell(cal", "tool", "Text"),
        ("Hi\n<think>\nhm", "markdown", "Hi"),
        ("<think>\nhm\n</think>\n\nHi", "markdown", "<think>\nhm\n</think>\n\nHi"),
        (f"{REDACTED}Hi", "markdown", f"{REDACTED}Hi"),
        (REDACTED, "markdown", None),
        ("<think>\nhm", "markdown", None),
        ("<think>\nhm\n</think>\n", "markdown", None),
        ("```shell\nls", "markdown", None),
        ("", "markdown", None),
    ],
)
def test_partial_reply(shown, tool_format, expected):
    kept = partial_reply(shown, tool_format)
    if expected is None:
        assert kept is None
    else:
        assert kept is not None
        assert kept.content == expected + INTERRUPTED_SUFFIX


def test_a_failure_does_not_replace_the_stop(monkeypatch):
    def fail(*args):
        raise ValueError("cannot parse")

    monkeypatch.setattr(ToolUse, "iter_from_content", fail)
    assert partial_reply("Some text", "markdown") is None


def test_mark_is_left_out_of_summaries():
    assert extract_content_summary("A story" + INTERRUPTED_SUFFIX) == "A story"


def _stream_then_stop(
    monkeypatch, *chunks: str, error: BaseException | None = None
) -> None:
    def gen():
        yield from chunks
        raise error or KeyboardInterrupt

    monkeypatch.setattr(
        llm, "_stream", lambda *a, **kw: llm._StreamWithMetadata(gen(), MODEL)
    )


@pytest.mark.parametrize(
    ("chunks", "saved"),
    [
        (("Once upon ", "a time"), "Once upon a time" + INTERRUPTED_SUFFIX),
        (("Look:\n\n", "```shell\nrm -rf x"), "Look:" + INTERRUPTED_SUFFIX),
        ((), None),
    ],
)
def test_ctrl_c_keeps_shown_text(tmp_path: Path, monkeypatch, chunks, saved):
    """The CLI turn, with the real step() and recovery scope."""
    manager = LogManager([Message("user", "a story")], logdir=tmp_path, lock=False)
    _stream_then_stop(monkeypatch, *chunks)

    assert chat._process_message_conversation(manager, True, "markdown", MODEL)

    log = LogManager.load(tmp_path, lock=False).log
    expected = ["a story", *([saved] if saved else []), INTERRUPT_CONTENT]
    assert [m.content for m in log if not m.hide] == expected
    assert chat._should_prompt_for_input(log)


def test_model_sees_the_stopped_reply(tmp_path: Path, monkeypatch):
    manager = LogManager([Message("user", "a story")], logdir=tmp_path, lock=False)
    _stream_then_stop(monkeypatch, "Once upon a time")
    chat._process_message_conversation(manager, True, "markdown", MODEL)
    manager.append(Message("user", "what did you just write?"))
    sent: list[Message] = []

    def stream(messages, *args, **kwargs):
        sent.extend(messages)

        def gen():
            yield "A story."
            return {"model": MODEL}

        return llm._StreamWithMetadata(gen(), MODEL)

    monkeypatch.setattr(llm, "_stream", stream)
    chat._process_message_conversation(manager, True, "markdown", MODEL)

    assert ("assistant", "Once upon a time" + INTERRUPTED_SUFFIX) in [
        (m.role, m.content) for m in sent
    ]


@pytest.mark.asyncio
async def test_tui_ctrl_c_keeps_shown_text(tmp_path: Path, monkeypatch):
    pytest.importorskip("textual")
    from gptme.tui.app import AssistantMessage, GptmeApp

    manager = LogManager([Message("user", "a story")], logdir=tmp_path, lock=False)
    app = GptmeApp(manager, workspace=tmp_path, tool_format="markdown")
    _stream_then_stop(monkeypatch, "Once upon a time\n", "\n```shell\nrm -rf x")
    monkeypatch.setattr("gptme.tui.app.trigger_hook", lambda *a, **kw: [])
    monkeypatch.setattr(app, "_restore_terminal", lambda: None)
    saved = "Once upon a time" + INTERRUPTED_SUFFIX

    async with app.run_test() as pilot:
        await asyncio.to_thread(app._generation_body)
        await pilot.pause()
        assert [w.content for w in app.query(AssistantMessage)] == [saved]

    log = LogManager.load(tmp_path, lock=False).log
    assert [m.content for m in log] == ["a story", saved, INTERRUPT_CONTENT]


def _break_off(monkeypatch, *chunks: str, error: Exception | None = None) -> None:
    """A stream that fails after ``chunks``, without the usual retries."""
    monkeypatch.setenv("GPTME_TEST_MAX_RETRIES", "1")
    error = error or httpx.RemoteProtocolError("peer closed connection")
    _stream_then_stop(monkeypatch, *chunks, error=error)


def _run_loop(manager: LogManager, *, interactive: bool) -> None:
    chat._run_chat_loop(
        manager,
        prompt_queue=[Message("user", "a story")],
        stream=True,
        tool_format="markdown",
        model=MODEL,
        interactive=interactive,
        logdir=manager.logdir,
    )


@pytest.mark.parametrize(
    ("chunks", "error", "saved"),
    [
        (("Once upon ", "a time"), None, "Once upon a time" + INTERRUPTED_SUFFIX),
        (("Look:\n\n", "```shell\nrm -rf x"), None, "Look:" + INTERRUPTED_SUFFIX),
        ((), None, None),
        (("la la la la",), DegenerationDetected("host", 0.95), None),
    ],
)
def test_provider_error_keeps_shown_text(
    tmp_path: Path, monkeypatch, chunks, error, saved
):
    manager = LogManager([], logdir=tmp_path, lock=False)
    _break_off(monkeypatch, *chunks, error=error)
    monkeypatch.setattr(chat, "_get_user_input", lambda *a, **kw: None)

    _run_loop(manager, interactive=True)

    log = [m for m in LogManager.load(tmp_path, lock=False).log if not m.hide]
    assert [m.content for m in log[:-1]] == ["a story", *([saved] if saved else [])]
    assert log[-1].content.startswith(LLM_REQUEST_FAILED_PREFIX)


def test_headless_provider_error_leaves_the_prompt_open(tmp_path: Path, monkeypatch):
    """A saved half reply would count as the answer when the run is resumed."""
    manager = LogManager([], logdir=tmp_path, lock=False)
    _break_off(monkeypatch, "Once upon a time")

    with pytest.raises(httpx.RemoteProtocolError):
        _run_loop(manager, interactive=False)

    log = LogManager.load(tmp_path, lock=False).log
    assert [m.role for m in log if not m.hide] == ["user"]
    assert not chat._should_prompt_for_input(log)


@pytest.mark.asyncio
async def test_tui_provider_error_keeps_shown_text(tmp_path: Path, monkeypatch):
    pytest.importorskip("textual")
    from gptme.tui.app import AssistantMessage, GptmeApp

    manager = LogManager([Message("user", "a story")], logdir=tmp_path, lock=False)
    app = GptmeApp(manager, workspace=tmp_path, tool_format="markdown")
    _break_off(monkeypatch, "Once upon a time\n", "\nThere was")
    monkeypatch.setattr("gptme.tui.app.trigger_hook", lambda *a, **kw: [])
    monkeypatch.setattr(app, "_restore_terminal", lambda: None)
    saved = "Once upon a time\n\nThere was" + INTERRUPTED_SUFFIX

    async with app.run_test() as pilot:
        await asyncio.to_thread(app._generation_body)
        await app._generation_done()
        await pilot.pause()
        assert [w.content for w in app.query(AssistantMessage)] == [saved]
        assert app._can_resume()  # an empty Enter tries again

    log = LogManager.load(tmp_path, lock=False).log
    assert [m.content for m in log[:-1]] == ["a story", saved]
    assert log[-1].content.startswith(LLM_REQUEST_FAILED_PREFIX)


@pytest.mark.parametrize(
    ("attempts", "saved"),
    [
        (["Once upon", "There was"], "There was" + INTERRUPTED_SUFFIX),
        (["Once upon", ""], None),
    ],
)
def test_only_the_last_attempt_is_kept(tmp_path: Path, monkeypatch, attempts, saved):
    """A retry took the earlier text off the screen."""
    manager = LogManager([], logdir=tmp_path, lock=False)
    left = iter(attempts)

    def gen():
        if text := next(left):
            yield text
        raise httpx.RemoteProtocolError("peer closed connection")

    monkeypatch.setenv("GPTME_TEST_MAX_RETRIES", str(len(attempts)))
    monkeypatch.setattr("gptme.llm.recovery.backoff_wait", lambda *a, **kw: False)
    monkeypatch.setattr(
        llm, "_stream", lambda *a, **kw: llm._StreamWithMetadata(gen(), MODEL)
    )
    monkeypatch.setattr(chat, "_get_user_input", lambda *a, **kw: None)

    _run_loop(manager, interactive=True)

    assert next(left, None) is None
    log = [m for m in LogManager.load(tmp_path, lock=False).log if not m.hide]
    assert [m.content for m in log[1:-1]] == ([saved] if saved else [])


def _break_off_then_stop_in_the_wait(monkeypatch, *chunks: str) -> None:
    """The connection drops, and Ctrl+C comes while gptme waits to try again."""

    def wait(*args, **kwargs):
        raise KeyboardInterrupt

    monkeypatch.setenv("GPTME_LLM_MAX_RETRIES", "2")
    monkeypatch.setattr("gptme.llm.recovery.backoff_wait", wait)
    _stream_then_stop(
        monkeypatch,
        *chunks,
        error=httpx.RemoteProtocolError("peer closed connection"),
    )


@pytest.mark.parametrize(
    ("chunks", "saved"),
    [
        (("Once upon a time",), "Once upon a time" + INTERRUPTED_SUFFIX),
        ((), None),
    ],
)
def test_ctrl_c_before_a_retry_keeps_shown_text(
    tmp_path: Path, monkeypatch, chunks, saved
):
    manager = LogManager([Message("user", "a story")], logdir=tmp_path, lock=False)
    _break_off_then_stop_in_the_wait(monkeypatch, *chunks)

    assert chat._process_message_conversation(manager, True, "markdown", MODEL)

    log = LogManager.load(tmp_path, lock=False).log
    expected = ["a story", *([saved] if saved else []), INTERRUPT_CONTENT]
    assert [m.content for m in log if not m.hide] == expected


@pytest.mark.asyncio
async def test_tui_ctrl_c_before_a_retry_keeps_shown_text(tmp_path: Path, monkeypatch):
    pytest.importorskip("textual")
    from gptme.tui.app import AssistantMessage, GptmeApp

    manager = LogManager([Message("user", "a story")], logdir=tmp_path, lock=False)
    app = GptmeApp(manager, workspace=tmp_path, tool_format="markdown")
    _break_off_then_stop_in_the_wait(monkeypatch, "Once upon a time\n")
    monkeypatch.setattr("gptme.tui.app.trigger_hook", lambda *a, **kw: [])
    monkeypatch.setattr(app, "_restore_terminal", lambda: None)
    saved = "Once upon a time" + INTERRUPTED_SUFFIX

    async with app.run_test() as pilot:
        await asyncio.to_thread(app._generation_body)
        await pilot.pause()
        assert [w.content for w in app.query(AssistantMessage)] == [saved]

    log = LogManager.load(tmp_path, lock=False).log
    assert [m.content for m in log] == ["a story", saved, INTERRUPT_CONTENT]


@pytest.mark.asyncio
async def test_tui_own_fault_is_not_logged_as_a_provider_error(tmp_path, monkeypatch):
    pytest.importorskip("textual")
    from gptme.tui.app import GptmeApp

    manager = LogManager([Message("user", "a story")], logdir=tmp_path, lock=False)
    app = GptmeApp(manager, workspace=tmp_path, tool_format="markdown")
    _break_off(monkeypatch, "Once upon a time\n")

    def broken(token: str) -> None:
        raise ValueError("a bug in the display")

    monkeypatch.setattr(app, "_on_token", broken)
    monkeypatch.setattr("gptme.tui.app.trigger_hook", lambda *a, **kw: [])
    monkeypatch.setattr(app, "_restore_terminal", lambda: None)

    async with app.run_test():
        await asyncio.to_thread(app._generation_body)

    assert [m.content for m in manager.log] == ["a story"]
