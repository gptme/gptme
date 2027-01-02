"""An empty reply after the last tool result ends a headless turn.

Without `complete` the run ends; with it, auto_reply_hook treats it as a reply
without tools.

gpt-6.1-sol answers "nothing left to do" with an empty message. Without the
`complete` tool, replaying that request repeated the empty answer up to the
recovery budget and then failed the run, although its work was done.
"""

import importlib
from unittest.mock import MagicMock, Mock

import pytest

from gptme import llm
from gptme.llm import EmptyStreamError, recovery
from gptme.llm.empty_response import EmptyResponseError
from gptme.logmanager import Log
from gptme.message import Message, MessageMetadata
from gptme.tools import init_tools

AFTER_TOOL = [
    Message("user", "write pick.json"),
    Message("assistant", "```shell\necho saved > pick.json\n```\n"),
    Message("system", "Ran command: saved"),
]


@pytest.fixture
def offline(monkeypatch):
    chat = importlib.import_module("gptme.chat")
    monkeypatch.setattr(llm, "init_llm", lambda *a: None)
    monkeypatch.setattr(llm, "is_output_quiet", lambda: True)
    monkeypatch.setattr(
        llm, "get_model", lambda *a: Mock(supports_parallel_tool_calls=False)
    )
    monkeypatch.setattr(chat, "prepare_messages", lambda messages, *a, **kw: messages)
    monkeypatch.delenv("GPTME_TEST_MAX_RETRIES", raising=False)
    monkeypatch.setattr(recovery, "get_max_retries", lambda: 3)
    monkeypatch.setattr(recovery, "backoff_wait", lambda *a: False)
    calls: list[int] = []
    finish: dict = {}

    def stream(messages, model, tools, **kwargs):
        calls.append(len(messages))

        def gen():
            yield from ()
            return {"model": model, **finish}

        return llm._StreamWithMetadata(gen(), model)

    monkeypatch.setattr(llm, "_stream", stream)
    chat._test_finish = finish  # type: ignore[attr-defined]
    return chat, calls


def _run_step(
    chat,
    messages,
    headless: bool,
    output_schema: type | None = None,
    stream: bool = True,
):
    token = chat._headless_run.set(headless)
    try:
        return list(
            chat.step(
                list(messages),
                stream=stream,
                model="openai/gpt-4o",
                output_schema=output_schema,
            )
        )
    finally:
        chat._headless_run.reset(token)


def test_headless_without_complete_ends_after_one_request(offline):
    chat, calls = offline
    init_tools(allowlist=["shell"])

    msgs = _run_step(chat, AFTER_TOOL, headless=True)

    assert len(calls) == 1
    # A hidden stop marker, not an empty assistant message: a resume must
    # return to the prompt instead of generating again.
    assert [m.role for m in msgs] == ["system"]
    assert msgs[0].ui_only and msgs[0].hide
    assert msgs[0].metadata == {"session_stop_outcome": "completed"}
    assert chat._should_prompt_for_input(Log(AFTER_TOOL + msgs))


@pytest.mark.parametrize(
    "finish",
    [
        {"native_finish_reason": "MALFORMED_RESPONSE"},
        {"incomplete": True},
    ],
)
def test_failed_empty_reply_is_still_an_error(offline, finish):
    """A malformed or cut-off response is not the model ending its turn."""
    chat, calls = offline
    init_tools(allowlist=["shell"])
    chat._test_finish.update(finish)

    with pytest.raises(EmptyStreamError):
        _run_step(chat, AFTER_TOOL, headless=True)


def test_new_prompt_after_tool_turn_is_still_an_error(offline):
    """A newer prompt (here followed by a STEP_PRE-style notice) needs an answer."""
    chat, calls = offline
    init_tools(allowlist=["shell"])
    messages = AFTER_TOOL + [
        Message("user", "now summarise it"),
        Message("system", "workspace agent notice"),
    ]

    with pytest.raises(EmptyStreamError):
        _run_step(chat, messages, headless=True)

    assert len(calls) > 1


def test_checkpoint_tool_steps_still_owe_the_checkpoint(offline):
    """Autocompaction asked for a checkpoint; the model saved state with tools
    but has not written the checkpoint, so an empty reply stays an error."""
    chat, calls = offline
    init_tools(allowlist=["shell"])
    messages = AFTER_TOOL + [
        Message(
            "user",
            "Write a checkpoint of your progress.",
            metadata={"compaction_checkpoint_view": "main"},
        ),
        Message("assistant", "```shell\necho state > notes.md\n```\n"),
        Message("system", "Ran command: state"),
    ]

    with pytest.raises(EmptyStreamError):
        _run_step(chat, messages, headless=True)

    assert len(calls) > 1


def test_multi_step_tool_turn_ends_on_empty_reply(offline):
    chat, calls = offline
    init_tools(allowlist=["shell"])
    messages = AFTER_TOOL + [
        Message("assistant", "```shell\ncat pick.json\n```\n"),
        Message("system", "Ran command: saved"),
    ]

    msgs = _run_step(chat, messages, headless=True)

    assert len(calls) == 1
    assert msgs[0].metadata == {"session_stop_outcome": "completed"}


def test_structured_output_request_keeps_replaying(offline):
    """An empty reply cannot satisfy an `output_schema` request.

    Ending the run here would return silent success with no schema-conforming
    answer, so the empty reply must stay a provider error.
    """
    from pydantic import BaseModel

    class Pick(BaseModel):
        summary: str

    chat, calls = offline
    init_tools(allowlist=["shell"])

    with pytest.raises(EmptyStreamError):
        _run_step(chat, AFTER_TOOL, headless=True, output_schema=Pick)

    assert len(calls) > 1


NUDGE = Message(
    "user",
    "<system>No tool call detected in last message. Did you mean to finish?</system>",
    metadata={"harness_nudge": True},
)
MARKER = Message("system", "", ui_only=True, hide=True, metadata={"empty_reply": True})


def test_complete_tool_loaded_ends_turn_without_completing(offline):
    """`gptme -n` always loads `complete`: the empty reply used to be replayed
    until the recovery budget failed the run (gptme/gptme#7024). The turn now
    ends (TURN_POST still checks its edits) and auto_reply_hook decides."""
    chat, calls = offline
    init_tools(allowlist=["shell", "complete"])

    msgs = _run_step(chat, AFTER_TOOL, headless=True)

    assert len(calls) == 1
    # No completed outcome: `complete` and its verifier have not run.
    assert [m.metadata for m in msgs] == [{"empty_reply": True}]


@pytest.mark.parametrize(
    "notice", [[], [Message("system", "workspace agent notice")]], ids=["", "notice"]
)
def test_empty_answer_to_an_auto_reply_nudge_ends_turn(offline, notice):
    chat, calls = offline
    init_tools(allowlist=["shell", "complete"])

    msgs = _run_step(chat, AFTER_TOOL + [MARKER, NUDGE] + notice, headless=True)

    assert len(calls) == 1
    assert [m.metadata for m in msgs] == [{"empty_reply": True}]


def test_user_text_matching_the_nudge_is_not_a_nudge(offline):
    """Only a harness-tagged nudge counts; a user can type the same text."""
    chat, calls = offline
    init_tools(allowlist=["shell", "complete"])
    typed = Message("user", NUDGE.content)

    with pytest.raises(EmptyStreamError):
        _run_step(chat, AFTER_TOOL + [typed], headless=True)

    assert len(calls) > 1


def test_auto_reply_hook_treats_empty_reply_as_reply_without_tools():
    """Empty replies get the same nudges and two-nudge exit as text replies,
    so the run never ends as completed without `complete` and its verifier."""
    from gptme.tools.complete import SessionCompleteException, auto_reply_hook

    def hook(messages):
        manager = MagicMock()
        manager.log = Log(messages)
        return list(auto_reply_hook(manager, interactive=False, prompt_queue=None))

    assert hook(AFTER_TOOL) == []  # a pending tool call is not nudged
    (first,) = hook(AFTER_TOOL + [MARKER])
    assert "use the `complete` tool" in first.content
    (second,) = hook(AFTER_TOOL + [MARKER, first, MARKER])
    with pytest.raises(SessionCompleteException):
        hook(AFTER_TOOL + [MARKER, first, MARKER, second, MARKER])


@pytest.mark.parametrize("nudges", [0, 2], ids=["killed-early", "after-two-nudges"])
def test_resume_after_an_empty_reply_asks_for_input(nudges):
    """The marker ends the turn like a text reply does: reopening the chat must
    not generate against the stale tool result or nudge."""
    from gptme.chat import _should_prompt_for_input

    ended = AFTER_TOOL + [MARKER] + [NUDGE, MARKER] * nudges
    assert _should_prompt_for_input(Log(ended))
    # What comes after the marker owes a reply: the nudge itself, or a new prompt.
    assert not _should_prompt_for_input(Log(ended + [NUDGE]))
    assert not _should_prompt_for_input(Log(ended + [Message("user", "go on")]))


def test_interactive_keeps_replaying(offline):
    chat, calls = offline
    init_tools(allowlist=["shell"])

    with pytest.raises(EmptyStreamError):
        _run_step(chat, AFTER_TOOL, headless=False)

    assert len(calls) > 1


def test_empty_first_reply_is_still_an_error(offline):
    chat, calls = offline
    init_tools(allowlist=["shell"])

    with pytest.raises(EmptyStreamError):
        _run_step(chat, [Message("user", "write pick.json")], headless=True)

    assert len(calls) > 1


@pytest.mark.parametrize("interactive", [False, True])
def test_flag_is_scoped_to_the_chat_loop(monkeypatch, interactive):
    """The loop sets the flag for its body and resets it even when it raises."""
    chat = importlib.import_module("gptme.chat")
    seen: list[bool] = []

    def inner(*_a, **_kw):
        seen.append(chat._headless_run.get())
        raise RuntimeError("loop failed")

    monkeypatch.setattr(chat, "_run_chat_loop_inner", inner)
    token = chat._headless_run.set(interactive)  # the opposite of the loop's value
    try:
        with pytest.raises(RuntimeError):
            chat._run_chat_loop(Mock(), [], False, interactive=interactive)
        assert seen == [not interactive]
        assert chat._headless_run.get() is interactive
    finally:
        chat._headless_run.reset(token)


def _mock_manager(tmp_path, messages):
    manager = Mock(current_branch="main", current_view=None)
    manager.log = Log(list(messages))
    manager.workspace = tmp_path
    manager.logdir = tmp_path
    manager.append.side_effect = lambda msg: setattr(
        manager, "log", manager.log.append(msg)
    )
    return manager


def test_headless_loop_ends_on_marker_but_waits_for_background_job(
    tmp_path, monkeypatch
):
    """Through the real headless loop: the flag is on inside step() and reset
    after, and an empty-reply end still lets a background shell job finish."""
    import shlex
    import sys

    from gptme.hooks import current_conversation_id, get_registry, set_registry
    from gptme.hooks.registry import HookRegistry
    from gptme.logmanager import LogManager
    from gptme.tools import clear_tools, shell_background
    from gptme.tools.subagent.drain import DRAIN_TIMEOUT_ENV

    chat = importlib.import_module("gptme.chat")
    monkeypatch.setenv("GPTME_USER_CONFIG", str(tmp_path / "no-config.toml"))
    monkeypatch.delenv("GPTME_MAX_STEPS", raising=False)
    monkeypatch.setenv(DRAIN_TIMEOUT_ENV, "0.1")
    previous_registry = get_registry()
    set_registry(HookRegistry())
    clear_tools()
    init_tools(["subagent"], include_mcp=False)
    monkeypatch.setenv("GPTME_SHELL_MEMORY_GUARD", "false")
    manager = LogManager(list(AFTER_TOOL[:-1]), logdir=tmp_path / "conv", lock=False)
    headless: list[bool] = []
    jobs = []

    def step(*_a, **_kw):
        headless.append(chat._headless_run.get())
        if len(headless) == 1:
            command = (
                f"{shlex.quote(sys.executable)} -c "
                "'import time; time.sleep(0.3); print(654321)'"
            )
            jobs.append(shell_background.start_background_job(command))
            yield Message(
                "system",
                "Model ended the turn with an empty reply.",
                ui_only=True,
                hide=True,
                metadata={"session_stop_outcome": "completed"},
            )
        else:
            yield Message("assistant", "done")

    monkeypatch.setattr(chat, "step", step)
    monkeypatch.setattr(chat, "get_default_model", lambda: None)
    monkeypatch.setattr(chat, "_run_post_tool_compaction", lambda *_a: False)
    token = current_conversation_id.set(manager.chat_id)
    shell_background.reset_background_jobs()
    try:
        chat._run_chat_loop(
            manager,
            [AFTER_TOOL[-1]],
            False,
            interactive=False,
            logdir=manager.logdir,
        )
    finally:
        current_conversation_id.reset(token)
        shell_background.reset_background_jobs()
        set_registry(previous_registry)

    assert headless and all(headless)
    assert chat._headless_run.get() is False
    assert jobs[0].process.poll() == 0, "background job was killed"
    # The completion notice repeats the command; the output is its own line.
    assert any("654321" in m.content.splitlines() for m in manager.log)


def test_turn_ends_once_on_the_empty_reply_marker(monkeypatch, tmp_path):
    """The loop must not regenerate from the previous turn's tool call."""
    chat = importlib.import_module("gptme.chat")
    manager = _mock_manager(tmp_path, AFTER_TOOL)
    steps: list[int] = []

    def step(*args, **kwargs):
        steps.append(1)
        yield Message(
            "system",
            "Model ended the turn with an empty reply.",
            ui_only=True,
            hide=True,
            metadata={"session_stop_outcome": "completed"},
        )

    monkeypatch.setattr(chat, "step", step)
    monkeypatch.setattr(chat, "trigger_hook", lambda *args, **kwargs: [])
    monkeypatch.setattr(chat, "_run_post_tool_compaction", lambda manager: False)
    monkeypatch.setattr(chat, "maybe_start_auto_naming", lambda *args: None)

    interrupted = chat._process_message_conversation(
        manager, stream=False, tool_format="markdown", model="openai/gpt-4o"
    )

    assert steps == [1]
    assert interrupted is False
    assert manager.log[-1].metadata == {"session_stop_outcome": "completed"}


def _drain(gen):
    out = []
    try:
        while True:
            out.append(next(gen))
    except StopIteration as stop:
        return "".join(out), stop.value


@pytest.mark.parametrize("finish_reason", ["length", "content_filter"])
def test_chat_completions_cutoff_is_not_a_normal_finish(monkeypatch, finish_reason):
    from types import SimpleNamespace

    from gptme.llm import llm_openai

    chunk = SimpleNamespace(
        usage=None,
        choices=[
            SimpleNamespace(
                finish_reason=finish_reason,
                model_extra={},
                delta=SimpleNamespace(
                    reasoning_content=None, reasoning=None, content="", tool_calls=None
                ),
            )
        ],
    )
    client = SimpleNamespace(
        chat=SimpleNamespace(
            completions=SimpleNamespace(create=Mock(return_value=[chunk]))
        )
    )
    monkeypatch.setattr(llm_openai, "get_client", lambda provider: client)
    monkeypatch.setattr(llm_openai, "_is_proxy", lambda client: False)
    monkeypatch.setattr(llm_openai, "_should_use_responses_api", lambda *a: False)

    monkeypatch.setattr(llm_openai, "_resolve_reasoning_effort", lambda *a: "high")

    text, metadata = _drain(
        llm_openai.stream([Message("user", "hi")], "openai/gpt-4o", None)
    )

    assert text == ""
    assert not EmptyStreamError("openai/gpt-4o", metadata).normal_finish
    # The request metadata fallback still runs for a cut-off without usage.
    assert metadata.get("reasoning_effort") == "high"


def test_chat_completions_stop_is_a_normal_finish(monkeypatch):
    from types import SimpleNamespace

    from gptme.llm import llm_openai

    chunk = SimpleNamespace(
        usage=None,
        choices=[
            SimpleNamespace(
                finish_reason="stop",
                model_extra={},
                delta=SimpleNamespace(
                    reasoning_content=None, reasoning=None, content="", tool_calls=None
                ),
            )
        ],
    )
    client = SimpleNamespace(
        chat=SimpleNamespace(
            completions=SimpleNamespace(create=Mock(return_value=[chunk]))
        )
    )
    monkeypatch.setattr(llm_openai, "get_client", lambda provider: client)
    monkeypatch.setattr(llm_openai, "_is_proxy", lambda client: False)
    monkeypatch.setattr(llm_openai, "_should_use_responses_api", lambda *a: False)

    _, metadata = _drain(
        llm_openai.stream([Message("user", "hi")], "openai/gpt-4o", None)
    )

    assert EmptyStreamError("openai/gpt-4o", metadata).normal_finish


@pytest.mark.parametrize(
    ("terminal", "normal"),
    [
        (
            {
                "type": "response.incomplete",
                "response": {"incomplete_details": {"reason": "max_output_tokens"}},
            },
            False,
        ),
        ({"type": "response.completed", "response": {}}, True),
    ],
    ids=["incomplete", "completed"],
)
def test_subscription_incomplete_is_not_a_normal_finish(monkeypatch, terminal, normal):
    import json

    from gptme.llm import llm_openai_subscription as subscription

    class _Response:
        status_code = 200

        def iter_lines(self):
            yield f"data: {json.dumps(terminal)}".encode()

        def close(self):
            pass

    monkeypatch.setattr(
        subscription,
        "get_auth",
        lambda: subscription.SubscriptionAuth(
            access_token="test-token",
            refresh_token=None,
            account_id="test-account",
            expires_at=9_999_999_999.0,
        ),
    )
    monkeypatch.setenv("GPTME_SUBSCRIPTION_STREAM_RETRIES", "0")
    monkeypatch.setattr(
        subscription._http_session, "post", Mock(return_value=_Response())
    )

    text, metadata = _drain(subscription.stream([Message("user", "hello")], "gpt-5.4"))

    assert text == ""
    assert EmptyStreamError("gpt-5.4", metadata).normal_finish is normal


@pytest.mark.parametrize(
    ("usage", "normal"),
    [
        # gpt-5.6 zero-chunk glitch (tests/test_llm_empty_stream.py): billed
        # visible output that never streamed must be replayed, not end the turn.
        ({"output_tokens": 166}, False),
        ({"output_tokens": 800, "reasoning_tokens": 200}, False),
        # Reasoning-only output with no message is the model saying nothing.
        ({"output_tokens": 300, "reasoning_tokens": 300}, True),
        ({"output_tokens": 0}, True),
        ({"input_tokens": 50}, True),
        (None, True),
    ],
    ids=["unsplit", "visible", "reasoning-only", "zero", "no-output", "no-usage"],
)
def test_billed_visible_output_is_not_a_normal_finish(usage, normal):
    metadata: MessageMetadata = (
        {"model": "gpt-5.6"} if usage is None else {"usage": usage}
    )
    assert EmptyStreamError("gpt-5.6", metadata).normal_finish is normal


def test_billed_blank_reply_that_arrived_is_a_normal_finish():
    """Billed output that streamed as whitespace is not lost output.

    A provider can bill a trailing newline after the last tool result. That
    reply did arrive, so replaying it only repeats the same blank answer.
    """
    metadata: MessageMetadata = {"usage": {"output_tokens": 3}}

    assert EmptyStreamError("gpt-5.6", metadata).normal_finish is False
    assert (
        EmptyStreamError("gpt-5.6", metadata, received_output=True).normal_finish
        is True
    )


EMPTY_MESSAGE: MessageMetadata = {
    "empty_message": True,
    "usage": {"output_tokens": 4, "reasoning_tokens": 0},
}


@pytest.mark.parametrize("headless", [True, False])
def test_empty_message_after_a_tool_result_ends_the_turn(offline, headless):
    """ChatGPT bills 4 tokens for its empty message. It arrived, so the turn is
    over in a chat too, where the user already sees what the tool printed."""
    chat, calls = offline
    init_tools(allowlist=["shell"])
    chat._test_finish.update(EMPTY_MESSAGE)

    msgs = _run_step(chat, AFTER_TOOL, headless=headless)

    assert len(calls) == 1
    # Back at the prompt is not a finished run: a chat records no outcome.
    ended = {"session_stop_outcome": "completed"} if headless else {"empty_reply": True}
    assert [m.metadata for m in msgs] == [ended]
    assert msgs[0].ui_only and msgs[0].hide
    assert chat._should_prompt_for_input(Log(AFTER_TOOL + msgs))


def test_leaving_a_chat_after_an_empty_message_records_no_finished_run(offline):
    from gptme.tools.complete import session_end_metadata_hook

    chat, _ = offline
    init_tools(allowlist=["shell"])
    chat._test_finish.update(EMPTY_MESSAGE)
    manager = MagicMock(logdir=None)
    manager.history_log.messages = AFTER_TOOL + _run_step(chat, AFTER_TOOL, False)

    assert list(session_end_metadata_hook(manager)) == []


def test_reply_is_read_in_the_format_it_was_written_in():
    """The server's step has no tool format in the context, only in the reply."""
    from gptme.chat import _empty_reply_ends_turn

    init_tools(allowlist=["shell"])
    call = '\n@shell(call_1): {"command": "echo saved"}'
    metadata: MessageMetadata = {"tool_format": "tool"}
    reply = Message("assistant", call, metadata=metadata)

    assert _empty_reply_ends_turn([AFTER_TOOL[0], reply, AFTER_TOOL[2]], arrived=True)


def test_compaction_does_not_resume_a_turn_that_ended_empty():
    from gptme.tools.autocompact.hook import _owes_model_response

    assert _owes_model_response(AFTER_TOOL)
    assert not _owes_model_response(AFTER_TOOL + [MARKER])
    # A prompt after the empty reply is owed an answer again.
    newer = [Message("user", "and now?"), Message("system", "context from a hook")]
    assert _owes_model_response(AFTER_TOOL + [MARKER, *newer])


@pytest.mark.parametrize("headless", [True, False])
def test_empty_message_to_a_prompt_is_one_error(offline, headless):
    """The prompt is owed an answer, but the same request gets the same one."""
    chat, calls = offline
    init_tools(allowlist=["shell"])
    chat._test_finish.update(EMPTY_MESSAGE)

    with pytest.raises(EmptyStreamError):
        _run_step(chat, [Message("user", "write pick.json")], headless=headless)

    assert len(calls) == 1


def test_empty_message_that_billed_a_whole_reply_is_lost_output(offline):
    chat, calls = offline
    init_tools(allowlist=["shell"])
    chat._test_finish.update(EMPTY_MESSAGE, usage={"output_tokens": 166})

    with pytest.raises(EmptyStreamError) as excinfo:
        _run_step(chat, AFTER_TOOL, headless=True)

    assert excinfo.value.lost_output
    assert len(calls) == 1


def _message(text: str | None = "", status: str = "completed") -> dict:
    content = [] if text is None else [{"type": "output_text", "text": text}]
    return {"type": "message", "id": "msg_1", "status": status, "content": content}


def _closing_events(done: dict | None, output: list[dict], opened: int = 1):
    """The events of a gpt-6-astra reply that streamed no delta."""
    events: list[dict] = [{"type": "response.created", "response": {}}]
    events += [
        {
            "type": "response.output_item.added",
            "output_index": index,
            "item": _message(None, "in_progress"),
        }
        for index in range(opened)
    ]
    if done is not None:
        events.append(
            {"type": "response.output_item.done", "output_index": 0, "item": done}
        )
    usage = {"input_tokens": 50, "output_tokens": 4}
    response = {"status": "completed", "output": output, "usage": usage}
    return [*events, {"type": "response.completed", "response": response}]


BROKEN_CALL = {
    "type": "function_call",
    "call_id": "call_1",
    "name": "shell",
    "arguments": "{",
}


@pytest.mark.parametrize(
    ("done", "output", "empty"),
    [
        (_message(), [_message()], True),
        # The backend can leave the output out of the closing event.
        (_message(), [], True),
        (None, [_message()], True),
        (None, [], False),
        (_message(None), [_message(None)], False),
        (_message(status="incomplete"), [], False),
        (_message("the answer"), [], False),
        (_message(), [_message(), BROKEN_CALL], False),
    ],
    ids=[
        "chatgpt",
        "closed-only",
        "terminal-only",
        "never-closed",
        "no-text-part",
        "cut-off",
        "text-lost",
        "rejected-call",
    ],
)
@pytest.mark.parametrize("provider", ["openai", "openai-subscription"])
def test_only_a_closed_empty_message_counts_as_arrived(
    monkeypatch, provider, done, output, empty
):
    import json

    from gptme.llm import llm_openai
    from gptme.llm import llm_openai_subscription as subscription

    events = _closing_events(done, output)
    messages = [Message("user", "hello")]
    if provider == "openai":
        client = MagicMock()
        client.responses.create.return_value = iter(events)
        monkeypatch.setattr(llm_openai, "get_client", lambda provider: client)
        monkeypatch.setattr(llm_openai, "_is_proxy", lambda client: False)
        monkeypatch.setattr(llm_openai, "_should_use_responses_api", lambda *a: True)
        gen = llm_openai.stream(messages, "openai/gpt-5.4", None)
    else:
        response = Mock(status_code=200)
        response.iter_lines.return_value = [
            f"data: {json.dumps(event)}".encode() for event in events
        ]
        auth = subscription.SubscriptionAuth("token", None, "account", 9_999_999_999.0)
        monkeypatch.setattr(subscription, "get_auth", lambda: auth)
        monkeypatch.setattr(
            subscription._http_session, "post", Mock(return_value=response)
        )
        gen = subscription.stream(messages, "gpt-5.4")

    text, metadata = _drain(gen)

    assert text == ""
    error = EmptyStreamError("gpt-5.4", metadata)
    assert error.empty_message is empty
    assert error.normal_finish is empty


def test_message_that_was_opened_and_never_closed_may_have_held_the_answer():
    from gptme.llm.openai_responses import _stream_responses_events

    for opened, calls in ((1, 1), (2, 0)):
        seen = Mock()
        events = _closing_events(_message(), [], opened)
        assert not list(_stream_responses_events(events, empty_message_callback=seen))
        assert seen.call_count == calls


def _raise_empty(metadata):
    raise EmptyResponseError("stop", metadata)


@pytest.mark.parametrize(
    "complete",
    [
        pytest.param(lambda *a, **kw: _raise_empty({"model": "m"}), id="openai"),
        pytest.param(lambda *a, **kw: ("", {"model": "m"}), id="anthropic"),
    ],
)
def test_no_stream_ends_on_an_empty_reply_like_streaming(
    offline, monkeypatch, complete
):
    """OpenAI routes raised and failed the run; Anthropic kept an empty message."""
    chat, _ = offline
    init_tools(allowlist=["shell"])
    monkeypatch.setattr(llm, "_chat_complete", complete)

    msgs = _run_step(chat, AFTER_TOOL, headless=True, stream=False)

    assert [m.metadata for m in msgs] == [{"session_stop_outcome": "completed"}]


@pytest.mark.parametrize(
    "metadata",
    [
        {"incomplete": True},
        {"native_finish_reason": "MALFORMED_RESPONSE"},
        {"usage": {"output_tokens": 50}},
    ],
)
def test_no_stream_failed_empty_reply_is_still_an_error(offline, monkeypatch, metadata):
    chat, _ = offline
    init_tools(allowlist=["shell"])
    monkeypatch.setattr(llm, "_chat_complete", lambda *a, **kw: _raise_empty(metadata))

    with pytest.raises(EmptyStreamError):
        _run_step(chat, AFTER_TOOL, headless=True, stream=False)
