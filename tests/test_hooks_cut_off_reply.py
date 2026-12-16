"""Tests for the cut_off_reply hook (gptme/gptme#6382)."""

import logging
from unittest.mock import MagicMock

import pytest

from gptme.hooks.cut_off_reply import cut_off_reply_hook, is_cut_off_nudge
from gptme.message import Message
from gptme.tools.complete import auto_reply_hook

CUT_OFF = "I'll write the game.\n\n```shell\ncat > game.js << 'EOF'\nfunction loop() {\n  draw("


@pytest.fixture(autouse=True)
def _tools():
    from gptme.tools import init_tools

    init_tools(allowlist=["complete", "save", "shell"])


def _manager(messages: list[Message]) -> MagicMock:
    manager = MagicMock()
    manager.log.messages = messages
    return manager


def _run(messages, **kwargs) -> list:
    kwargs.setdefault("interactive", True)
    kwargs.setdefault("prompt_queue", [])
    return list(cut_off_reply_hook(_manager(messages), **kwargs))


def test_yes_mode_queues_one_continuation(caplog):
    with caplog.at_level(logging.WARNING):
        out = _run(
            [Message("user", "build it"), Message("assistant", CUT_OFF)],
            no_confirm=True,
        )
    assert len(out) == 1
    nudge = out[0]
    assert nudge.role == "user" and nudge.quiet
    assert is_cut_off_nudge(nudge)
    assert "no closing fence" in nudge.content
    assert nudge.content.endswith("</system>")
    assert "cut off" in caplog.text


def test_yes_mode_second_cut_off_only_warns(caplog):
    first = _run(
        [Message("user", "build it"), Message("assistant", CUT_OFF)],
        no_confirm=True,
    )
    with caplog.at_level(logging.WARNING):
        out = _run(
            [
                Message("user", "build it"),
                Message("assistant", CUT_OFF),
                first[0],
                Message("assistant", CUT_OFF),
            ],
            no_confirm=True,
        )
    assert out == []
    assert "Ask the model to continue" in caplog.text


def test_without_yes_warns_without_queueing(caplog):
    with caplog.at_level(logging.WARNING):
        out = _run([Message("user", "build it"), Message("assistant", CUT_OFF)])
    assert out == []
    assert "cut off" in caplog.text


def test_trailing_system_messages_are_skipped():
    out = _run(
        [
            Message("user", "build it"),
            Message("assistant", CUT_OFF),
            Message("system", "token usage: ..."),
        ],
        no_confirm=True,
    )
    assert len(out) == 1


def test_provider_incomplete_prose_reply_is_continued(caplog):
    reply = Message(
        "assistant",
        "Here is the plan: first",
        metadata={"incomplete": True, "model": "openrouter/deepseek/x"},
    )
    with caplog.at_level(logging.WARNING):
        out = _run([Message("user", "plan"), reply], no_confirm=True)
    assert len(out) == 1
    assert "output token limit" in out[0].content
    assert "GPTME_MAX_TOKENS" in caplog.text


@pytest.mark.parametrize(
    "content",
    [
        "All done, the file is saved.",
        "```save a.txt\nhello\n```",
        # an open fence inside closed reasoning is not a cut-off tool call
        "<think>\n```shell\nls\n</think>\nNothing to do.",
    ],
)
def test_finished_replies_are_ignored(content, caplog):
    with caplog.at_level(logging.WARNING):
        out = _run(
            [Message("user", "go"), Message("assistant", content)], no_confirm=True
        )
    assert out == []
    assert "cut off" not in caplog.text


def test_non_interactive_and_queued_prompts_are_left_alone():
    msgs = [Message("user", "build it"), Message("assistant", CUT_OFF)]
    assert _run(msgs, interactive=False, no_confirm=True) == []
    assert _run(msgs, prompt_queue=[Message("user", "next")], no_confirm=True) == []


def test_complete_interactive_nudge_defers_to_this_hook():
    """With `complete` loaded in interactive -y, a cut-off reply is nudged once."""
    manager = _manager([Message("user", "build it"), Message("assistant", CUT_OFF)])
    assert (
        list(
            auto_reply_hook(manager, interactive=True, prompt_queue=[], no_confirm=True)
        )
        == []
    )


def test_registered_by_default():
    from gptme.hooks import HookType, clear_hooks, get_hooks, init_hooks

    clear_hooks()
    try:
        init_hooks(interactive=True, no_confirm=True)
        names = [h.name for h in get_hooks(HookType.LOOP_CONTINUE)]
        assert "cut_off_reply" in names
    finally:
        clear_hooks()
